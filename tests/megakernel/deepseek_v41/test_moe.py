# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Interpret-mode checks of the MoE sublayer (router, plan, shared and routed
experts, all-reduce) against its plain-JAX reference."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.megakernel.deepseek_v41.kernels import (
    experts,
    moe,
    tp_weights,
)

from .helpers import interpret_params
from .references import collectives as collectives_ref
from .references import experts as experts_ref
from .references import moe as moe_ref

pytestmark = pytest.mark.cpu_test

RANKS = 8
# Bound on the relative L2 distance of the routed partials from their FP64
# value on the same FP8 rows.
FP64_REL_L2 = 0.05


def _spec(rows, layout, *, topk=6, experts_n=16, rowmax="local", split=4):
    # A 1280-wide routed intermediate gives TP slices of 320 (split 4) or 160
    # (split 8) columns: a gate/up tail of 64 + 64 or 32 + 32 lanes; the shared
    # expert keeps its 288 columns per rank (last tile 32 + 32).
    return moe.MoESpec(
        rows=rows,
        layout=layout,
        hidden=1024,
        experts=experts_n,
        topk=topk,
        intermediate=1536,
        logical=1280,
        shared=2304,
        split=split,
        slots=2 if layout == "tp" else 3,
        shared_rowmax=rowmax,
    )


def _stock_weights(rng, spec):
    """Random stock-format arrays of one layer."""
    e, h, i, s = spec.experts, spec.hidden, spec.intermediate, spec.shared
    codes13 = rng.integers(0, 16, (e, h, 2 * i)).astype(np.uint8)
    codes13[:, :, spec.logical : i] = 0
    codes13[:, :, i + spec.logical :] = 0
    codes2 = rng.integers(0, 16, (e, i, h)).astype(np.uint8)
    codes2[:, spec.logical :] = 0
    w1s = (rng.uniform(0.5, 1, (e, h // 512, 2 * i)) * 2.0**-9).astype(np.float32)
    w2s = (rng.uniform(0.5, 1, (e, i // 512, h)) * 2.0**-9).astype(np.float32)
    routed = (
        codes13.view(jnp.float4_e2m1fn),
        w1s,
        codes2.view(jnp.float4_e2m1fn),
        w2s,
    )

    def fp8(shape):
        return np.asarray((rng.standard_normal(shape) * 64).astype(jnp.float8_e4m3fn))

    shared = (
        fp8((h, 2 * s)),
        (rng.uniform(0.5, 1, 2 * s) * 2.0**-11).astype(np.float32),
        fp8((s, h)),
        (rng.uniform(0.5, 1, h) * 2.0**-11).astype(np.float32),
    )
    router = (
        (rng.standard_normal((e, h)) * 0.05).astype(jnp.bfloat16),
        (rng.standard_normal(e) * 0.1).astype(np.float32),
    )
    return router, shared, routed


def _check_routed_exact(spec, mesh, x, valid, router, shared, routed, rows):
    """The routed part of the partials against its FP64 value: the kernel run
    with the shared expert's scales zeroed, so its partials hold the routed
    terms only, summed over the ranks."""
    w13, s13, w2, s2 = shared
    no_shared = (w13, np.zeros_like(s13), w2, np.zeros_like(s2))
    call = moe.moe_call(mesh, spec, 1, 1, interpret=interpret_params())
    partial = call(
        jnp.array([1], jnp.int32),
        jnp.array([valid], jnp.int32),
        jnp.asarray(x),
        *_kernel_arrays(spec, router, no_shared, routed),
    )[4]
    got = np.asarray(partial).reshape(RANKS, spec.rows_p, spec.hidden)
    got = got[:, :rows].astype(np.float64).sum(0)
    route_w, route_i = moe_ref.reference_route(spec, jnp.asarray(x), *router, valid)
    w, ids = np.asarray(route_w)[:rows], np.asarray(route_i)[:rows]
    exact = np.zeros((rows, spec.hidden))
    for e in np.unique(ids[ids < spec.experts]):
        weight = np.where(ids == e, w, 0.0).sum(axis=1)
        stock = tuple(a[e] for a in routed)
        exact += experts_ref.exact_term(spec.expert_spec, x[:rows], weight, *stock)
    error = np.linalg.norm(got - exact) / np.linalg.norm(exact)
    assert error < FP64_REL_L2, error


def _kernel_arrays(spec, router, shared, routed):
    """The kernel's per-rank arrays (one layer), in MoESpec.shapes order: kernel
    rank r holds stock shard spec.shard(r), the EP weights and scales in the
    spec's storage forms."""
    es = spec.expert_spec
    rw, rb = moe.pack_router(*router)
    shards = [spec.shard(r) for r in range(RANKS)]
    blobs = [moe.pack_shared(spec, p, *shared) for p in shards]
    w13, w1s, w2, w2s = routed
    if spec.layout == "ep":
        local = es.local_experts

        def part(a, p):
            return a[p * local : (p + 1) * local]

        parts = {
            "x_w13": [experts.pack_fp4(part(w13, p), spec.ep_words) for p in shards],
            "x_w2": [experts.pack_fp4(part(w2, p), spec.ep_words) for p in shards],
        }
        if spec.ep_scale_layout == "blocked":
            parts["x_w1s"] = [part(w1s, p)[:, :, None] for p in shards]
            parts["x_w2s"] = [part(w2s, p)[:, :, None] for p in shards]
        else:
            parts["x_w1s"] = [
                experts.pad_scale_rows(part(w1s, p), es.gate_up_scale_rows)
                for p in shards
            ]
            parts["x_w2s"] = [
                experts.pad_scale_rows(part(w2s, p), es.down_scale_rows) for p in shards
            ]
    else:
        local = es.local_experts

        def group(p):
            lo = p // es.split * local
            return (a[lo : lo + local] for a in routed)

        parts = {"x_w": [experts.pack_tp(es, p, *group(p)) for p in shards]}
    arrays = {
        "router_w": jnp.asarray(rw)[None],
        "router_b": jnp.asarray(rb)[None],
        "shared_w13": jnp.stack([b[0] for b in blobs])[:, None],
        "shared_s13": jnp.stack([b[1] for b in blobs])[:, None],
        "shared_w2": jnp.stack([b[2] for b in blobs])[:, None],
        "shared_s2": jnp.stack([b[3] for b in blobs])[:, None],
    }
    arrays |= {k: jnp.asarray(np.stack(v))[:, None] for k, v in parts.items()}
    return [arrays[name] for name in spec.shapes(1)]


@pytest.mark.parametrize(
    "rows,layout,topk,rowmax,experts_n",
    [
        (1, "tp", 6, "local", 16),
        (8, "tp", 6, "local", 16),
        (6, "tp", 6, "local", 16),
        (12, "tp", 6, "local", 16),
        (16, "ep", 6, "local", 16),
        (40, "ep", 6, "local", 16),
        (8, "tp", 3, "local", 16),
        (24, "ep", 3, "local", 16),
        (4, "tp", 6, "global", 16),
        (40, "ep", 6, "global", 16),
        # Past one lane tile of routes, the all-reduce in two row pieces, and
        # experts with more rows than one visit holds.
        (200, "ep", 6, "local", 8),
        # Four 80-row all-reduce pieces (three would not split 320 rows).
        (320, "ep", 3, "local", 8),
        # Gathered by 8-row tiles: experts of at most four tiles, of up to
        # eight, and of more (several visits); every row of 31 tiles.
        (56, "tp", 2, "local", 48),
        (96, "tp", 3, "local", 16),
        (248, "tp", 2, "local", 48),
    ],
)
def test_moe_matches_reference(rows, layout, topk, rowmax, experts_n):
    if jax.device_count() < RANKS:
        pytest.skip(f"needs {RANKS} devices")
    rng = np.random.default_rng(rows + 100 * topk)
    spec = _spec(rows, layout, topk=topk, rowmax=rowmax, experts_n=experts_n)
    router, shared, routed = _stock_weights(rng, spec)
    x = np.zeros((spec.rows_p, spec.hidden), jnp.bfloat16)
    x[:rows] = rng.standard_normal((rows, spec.hidden)).astype(jnp.bfloat16)
    valid = rows - 1 if rows > 4 else rows
    mesh = Mesh(np.array(jax.devices()[:RANKS]), ("x",))
    call = moe.moe_call(mesh, spec, 1, 1, interpret=interpret_params())
    out, ids, weights, visits, partial = call(
        jnp.array([1], jnp.int32),
        jnp.array([valid], jnp.int32),
        jnp.asarray(x),
        *_kernel_arrays(spec, router, shared, routed),
    )
    want_w, want_i = moe_ref.reference_route(spec, jnp.asarray(x), *router, valid)
    ids = np.asarray(ids).reshape(RANKS, spec.rows_p, -1)
    weights = np.asarray(weights).reshape(RANKS, spec.rows_p, -1)
    for r in range(RANKS):
        np.testing.assert_array_equal(ids[r, :, :topk], np.asarray(want_i))
        np.testing.assert_array_equal(weights[r, :, :topk], np.asarray(want_w))
    picks = np.asarray(want_i)
    want = moe_ref.reference_partials(
        spec, jnp.asarray(x), router, shared, routed, valid
    )
    got = np.asarray(partial).reshape(RANKS, spec.rows_p, spec.hidden)
    scale = np.abs(want).max()
    if layout == "tp":
        _check_routed_exact(spec, mesh, x, valid, router, shared, routed, rows)
    # Evaluated on the TPU the plain-JAX reference itself moves by a few
    # percent from its CPU value: expert-TP is held to FP64 there.
    if layout == "ep" or jax.devices()[0].platform != "tpu":
        for r in range(RANKS):
            # An FP32 ulp of accumulation order can flip a BF16 or FP8
            # rounding of an intermediate and move a few outputs by one step:
            # allow a few.
            off = (
                np.abs(got[r, :rows] - want[r, :rows])
                > 1e-5 * np.abs(want[r, :rows]) + 1e-6 * scale
            )
            assert off.mean() < 5e-3, off.mean()
            np.testing.assert_allclose(
                got[r, :rows], want[r, :rows], rtol=2e-3, atol=2e-3 * scale
            )
    # The output is the all-reduce of the kernel's own partials, bit for bit.
    expected = np.asarray(
        collectives_ref.reference_all_reduce(got[:, :rows], spec.algorithm).astype(
            jnp.float32
        )
    )
    out = np.asarray(out.astype(jnp.float32)).reshape(RANKS, rows, spec.hidden)
    for r in range(RANKS):
        np.testing.assert_array_equal(out[r], expected)
    # One visit per distinct local expert (plus overflow visits of full ones).
    es = spec.expert_spec
    visits = np.asarray(visits).reshape(RANKS, 8, -1)[:, 0, 0]
    for r in range(RANKS):
        local = picks[picks < spec.experts]
        group = r if layout == "ep" else r // es.split
        local = local[local // es.local_experts == group]
        distinct = len(np.unique(local))
        if spec.dense_feed:
            assert visits[r] == distinct
        elif layout == "tp":
            tiles = [len(np.unique(np.nonzero(picks == e)[0] // 8)) for e in set(local)]
            assert visits[r] == sum(-(-t // moe.TP_BIG_TILES) for t in tiles)
        else:
            counts = np.bincount(local, minlength=spec.experts)
            assert visits[r] == sum(-(-c // spec.visit_rows) for c in counts if c)


@pytest.mark.parametrize(
    "rows,pieces", [(96, 1), (192, 1), (240, 2), (288, 2), (320, 4), (384, 3)]
)
def test_all_reduce_pieces(rows, pieces):
    """Past the whole-reduce rows: the fewest even pieces of whole sublane
    tiles, each at most AR_PIECE_ROWS rows."""
    spec = moe.MoESpec(rows=rows)
    assert spec.ar_pieces == pieces
    size = rows // pieces
    assert size * pieces == rows and size % 8 == 0
    assert pieces == 1 or size <= moe.AR_PIECE_ROWS


# The serving device order: TP rank t sits on device (0, 1, 4, 5, 6, 7, 2, 3)[t],
# so kernel rank r holds stock shard SHARDS[r].
SHARDS = (0, 1, 6, 7, 2, 3, 4, 5)


@pytest.mark.parametrize("rows,layout", [(16, "ep"), (40, "ep"), (8, "tp"), (96, "tp")])
def test_gmm_forms_and_shard_order_match_identity(rows, layout):
    """EP read from the stock GMM forms (u8 rows, 4-D scales) and any rank to
    shard order give each rank the partial of its shard, bit for bit."""
    if jax.device_count() < RANKS:
        pytest.skip(f"needs {RANKS} devices")
    rng = np.random.default_rng(rows + 7)
    base = _spec(rows, layout)
    router, shared, routed = _stock_weights(rng, base)
    x = np.zeros((base.rows_p, base.hidden), jnp.bfloat16)
    x[:rows] = rng.standard_normal((rows, base.hidden)).astype(jnp.bfloat16)
    mesh = Mesh(np.array(jax.devices()[:RANKS]), ("x",))
    forms = {"shard_of_rank": SHARDS}
    if layout == "ep":
        forms |= {"ep_words": "u8", "ep_scale_layout": "blocked"}
    partials = []
    for spec in (base, dataclasses.replace(base, **forms)):
        call = moe.moe_call(mesh, spec, 1, 1, interpret=interpret_params())
        out = call(
            jnp.array([1], jnp.int32),
            jnp.array([rows], jnp.int32),
            jnp.asarray(x),
            *_kernel_arrays(spec, router, shared, routed),
        )
        partials.append(np.asarray(out[4]).reshape(RANKS, base.rows_p, base.hidden))
    for r in range(RANKS):
        np.testing.assert_array_equal(partials[1][r], partials[0][SHARDS[r]])


@pytest.mark.parametrize("rows", [1, 8, 12, 48])
def test_tp_pipelined_visits_match_one_at_a_time(rows):
    """Expert-TP visits pipelined two at a time give the loop's partials bit for
    bit (the ring depth does not enter the numerics)."""
    if jax.device_count() < RANKS:
        pytest.skip(f"needs {RANKS} devices")
    rng = np.random.default_rng(rows + 11)
    base = _spec(rows, "tp")
    router, shared, routed = _stock_weights(rng, base)
    x = np.zeros((base.rows_p, base.hidden), jnp.bfloat16)
    x[:rows] = rng.standard_normal((rows, base.hidden)).astype(jnp.bfloat16)
    mesh = Mesh(np.array(jax.devices()[:RANKS]), ("x",))
    partials = []
    for spec in (dataclasses.replace(base, slots=3, debug=("no_pipeline",)), base):
        call = moe.moe_call(mesh, spec, 1, 1, interpret=interpret_params())
        out = call(
            jnp.array([1], jnp.int32),
            jnp.array([rows], jnp.int32),
            jnp.asarray(x),
            *_kernel_arrays(spec, router, shared, routed),
        )
        partials.append(np.asarray(out[4]))
    np.testing.assert_array_equal(partials[1], partials[0])


@pytest.mark.parametrize("rows,topk", [(56, 2), (96, 3), (256, 2)])
def test_tp_tile_visits_match_dense_feed(rows, topk, monkeypatch):
    """Expert-TP visits gathered by 8-row tiles give the dense feed's partials
    (up to the order of the FP32 sums)."""
    if jax.device_count() < RANKS:
        pytest.skip(f"needs {RANKS} devices")
    rng = np.random.default_rng(rows + 17)
    base = dataclasses.replace(_spec(rows, "tp"), topk=topk)
    router, shared, routed = _stock_weights(rng, base)
    x = np.zeros((base.rows_p, base.hidden), jnp.bfloat16)
    x[:rows] = rng.standard_normal((rows, base.hidden)).astype(jnp.bfloat16)
    mesh = Mesh(np.array(jax.devices()[:RANKS]), ("x",))
    partials = []
    for dense_max in (rows, moe.TP_DENSE_MAX):
        monkeypatch.setattr(moe, "TP_DENSE_MAX", dense_max)
        spec = dataclasses.replace(base)
        assert spec.dense_feed == (dense_max == rows)
        call = moe.moe_call(mesh, spec, 1, 1, interpret=interpret_params())
        out = call(
            jnp.array([1], jnp.int32),
            jnp.array([rows], jnp.int32),
            jnp.asarray(x),
            *_kernel_arrays(spec, router, shared, routed),
        )
        partials.append(np.asarray(out[4]))
        monkeypatch.undo()
    scale = np.abs(partials[0]).max()
    np.testing.assert_allclose(partials[1], partials[0], rtol=0, atol=1e-5 * scale)


@pytest.mark.parametrize("rows,layout", [(48, "ep"), (96, "ep"), (96, "tp")])
def test_phase_scopes_match_static_scratch(rows, layout):
    """The front and the visits on shared VMEM (and any ring depth) give the
    static scratch's output and partials bit for bit."""
    if jax.device_count() < RANKS:
        pytest.skip(f"needs {RANKS} devices")
    rng = np.random.default_rng(rows + 13)
    gmm = {"ep_words": "u8", "ep_scale_layout": "blocked", "shard_of_rank": SHARDS}
    base = dataclasses.replace(_spec(rows, layout), **gmm)
    router, shared, routed = _stock_weights(rng, base)
    x = np.zeros((base.rows_p, base.hidden), jnp.bfloat16)
    x[:rows] = rng.standard_normal((rows, base.hidden)).astype(jnp.bfloat16)
    mesh = Mesh(np.array(jax.devices()[:RANKS]), ("x",))
    outs = []
    for spec in (base, dataclasses.replace(base, phase_scoped=True, slots=5)):
        call = moe.moe_call(mesh, spec, 1, 1, interpret=interpret_params())
        out = call(
            jnp.array([3], jnp.int32),
            jnp.array([rows - 6], jnp.int32),
            jnp.asarray(x),
            *_kernel_arrays(spec, router, shared, routed),
        )
        outs.append([np.asarray(out[i].astype(jnp.float32)) for i in (0, 4)])
    for a, b in zip(*outs):
        np.testing.assert_array_equal(a, b)
    static, scoped = (
        dataclasses.replace(base, phase_scoped=p).vmem_bytes() for p in (False, True)
    )
    assert scoped < static


def _stock_gmm(spec, routed):
    """The stock EP GMM arrays of one layer stacked by kernel rank (rank r holds
    stock shard spec.shard(r)): u8 rows of two FP4 values, 4-D block scales."""
    w13, w1s, w2, w2s = routed
    local = spec.experts // RANKS
    per_rank = []
    for r in range(RANKS):
        part = slice(spec.shard(r) * local, (spec.shard(r) + 1) * local)
        per_rank.append(
            (
                experts.pack_fp4(w13[part], "u8"),
                w1s[part][:, :, None],
                experts.pack_fp4(w2[part], "u8"),
                w2s[part][:, :, None],
            )
        )
    return [np.stack([arrays[i] for arrays in per_rank]) for i in range(4)]


@pytest.mark.parametrize("split", [4, 8])
def test_built_tp_weights_match_host_pack(split):
    """Expert-TP blobs built on the devices from the stock GMM arrays (in the
    serving rank-to-shard order) equal pack_tp's host blobs, and a TP MoE layer
    on them gives the host-packed layer's output bit for bit."""
    if jax.device_count() < RANKS:
        pytest.skip(f"needs {RANKS} devices")
    rng = np.random.default_rng(5)
    spec = dataclasses.replace(_spec(8, "tp", split=split), shard_of_rank=SHARDS)
    router, shared, routed = _stock_weights(rng, spec)
    mesh = Mesh(np.array(jax.devices()[:RANKS]), ("x",))
    sharding = NamedSharding(mesh, P("x"))
    stock = [jax.device_put(a, sharding) for a in _stock_gmm(spec, routed)]
    built = np.asarray(tp_weights.layer_fn(mesh, spec, "x")(*stock))
    host = _kernel_arrays(spec, router, shared, routed)
    names = list(spec.shapes(1))
    np.testing.assert_array_equal(built, np.asarray(host[names.index("x_w")])[:, 0])
    device = list(host)
    device[names.index("x_w")] = jnp.asarray(built)[:, None]
    x = np.zeros((spec.rows_p, spec.hidden), jnp.bfloat16)
    x[:8] = rng.standard_normal((8, spec.hidden)).astype(jnp.bfloat16)
    call = moe.moe_call(mesh, spec, 1, 1, interpret=interpret_params())
    outs = [
        call(jnp.array([1], jnp.int32), jnp.array([8], jnp.int32), jnp.asarray(x), *w)
        for w in (host, device)
    ]
    for got, want in zip(outs[1], outs[0]):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


@pytest.mark.parametrize("rows", [200])
def test_scoped_whole_all_reduce_matches_pieces(rows):
    """One whole all-reduce call on buffers scoped after the visits (handshake,
    one slot) gives the pieced all-reduce's output bit for bit (same mesh2d
    tree)."""
    if jax.device_count() < RANKS:
        pytest.skip(f"needs {RANKS} devices")
    rng = np.random.default_rng(rows + 3)
    base = _spec(rows, "ep", experts_n=8)
    router, shared, routed = _stock_weights(rng, base)
    x = np.zeros((base.rows_p, base.hidden), jnp.bfloat16)
    x[:rows] = rng.standard_normal((rows, base.hidden)).astype(jnp.bfloat16)
    mesh = Mesh(np.array(jax.devices()[:RANKS]), ("x",))
    outs = []
    for spec in (base, dataclasses.replace(base, ar_scoped=True)):
        assert spec.all_reduce_spec.algorithm == "mesh2d"
        call = moe.moe_call(mesh, spec, 1, 1, interpret=interpret_params())
        out = call(
            jnp.array([2], jnp.int32),
            jnp.array([rows], jnp.int32),
            jnp.asarray(x),
            *_kernel_arrays(spec, router, shared, routed),
        )
        outs.append([np.asarray(o.astype(jnp.float32)) for o in (out[0], out[4])])
    assert dataclasses.replace(base, ar_scoped=True).ar_pieces == 1 < base.ar_pieces
    np.testing.assert_array_equal(outs[1][0], outs[0][0])
    np.testing.assert_array_equal(outs[1][1], outs[0][1])


def _owner_rows(rows, group):
    """Owner o's step rows: the rows of requests b % 8 == o, in order."""
    requests = rows // group
    return [
        [b * group + j for b in range(requests) if b % RANKS == o for j in range(group)]
        for o in range(RANKS)
    ]


@pytest.mark.parametrize("rows,group", [(48, 6), (192, 6), (64, 1)])
def test_owned_rows_match_replicated(rows, group):
    """Owner rows in, the all-gather, the layer, the reduce-scatter: each
    owner's output rows are the replicated layer's rows bit for bit (the
    all-reduce's tree: hier below 96 rows, mesh2d from 96)."""
    if jax.device_count() < RANKS:
        pytest.skip(f"needs {RANKS} devices")
    rng = np.random.default_rng(rows + group)
    base = _spec(rows, "ep", experts_n=8)
    router, shared, routed = _stock_weights(rng, base)
    x = rng.standard_normal((rows, base.hidden)).astype(jnp.bfloat16)
    mesh = Mesh(np.array(jax.devices()[:RANKS]), ("x",))
    arrays = _kernel_arrays(base, router, shared, routed)
    xr = np.zeros((base.rows_p, base.hidden), jnp.bfloat16)
    xr[:rows] = x
    rep = moe.moe_call(mesh, base, 1, 1, interpret=interpret_params())(
        jnp.array([2], jnp.int32),
        jnp.array([rows], jnp.int32),
        jnp.asarray(xr),
        *arrays,
    )
    want = np.asarray(rep[0].astype(jnp.float32)).reshape(RANKS, rows, base.hidden)[0]
    owned = dataclasses.replace(base, owned=True)
    per = rows // RANKS
    order = _owner_rows(rows, group)
    xo = np.concatenate([x[o] for o in order])
    got = moe.moe_call(mesh, owned, 1, 1, interpret=interpret_params())(
        jnp.array([2], jnp.int32), jnp.array([per], jnp.int32), jnp.asarray(xo), *arrays
    )
    got = np.asarray(got[0].astype(jnp.float32)).reshape(RANKS, per, base.hidden)
    for o in range(RANKS):
        np.testing.assert_array_equal(got[o], want[order[o]])
