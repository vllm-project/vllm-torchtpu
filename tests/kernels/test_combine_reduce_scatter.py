# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""kernels/collectives/combine_reduce_scatter.py on 8 CPU devices: the fused
call in interpret mode bit for bit against the chain it replaces
(tc_combine_shared, then the qar_reduce_scatter kernel), fault arms the
equality must reject, the work order, and a deviceless tpu7x 2x2x1 compile."""

import dataclasses
import os
import types

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.collectives import combine_reduce_scatter as crs  # noqa: E402
from vllm_torchtpu.kernels.collectives import qar_all_reduce as qar  # noqa: E402
from vllm_torchtpu.kernels.collectives import qar_reduce_scatter as qrs  # noqa: E402
from vllm_torchtpu.kernels.megablox import tc_combine as K  # noqa: E402

E, LOCAL, TOPK, KS = 128, 16, 4, 384


@dataclasses.dataclass(frozen=True)
class _Dev:
    id: int
    coords: tuple
    core_on_chip: int


def _devices():
    """tpu7x id layout (id = 2 * chip + core, chips x-major)."""
    return [_Dev(i, ((i // 2) % 2, (i // 2) // 2, 0), i % 2) for i in range(8)]


@pytest.fixture
def tpu7x(monkeypatch):
    # Mosaic tiling queries the TPU generation even in interpret mode.
    from jax._src import tpu_info

    monkeypatch.setattr(tpu_info, "get_device_kind", lambda: "TPU7x")
    monkeypatch.setattr(tpu_info, "get_num_device_cores", lambda: 1)


def _rank_inputs(r, t, h, seed, crowded, extra=0, layers=0):
    """Rank r's combine operands (experts [16 r, 16 r + 16) local); rows past
    the GMM's written prefix are NaN. `crowded`: the first token block routes
    all its picks locally (more than two contraction chunks). `extra` empty
    trailing groups (replica slots); `layers` > 0: the shared weight and
    scale as [layers, ...] stacks."""
    rng = np.random.default_rng(seed + r)
    ids = np.argsort(rng.random((t, E)), axis=1)[:, :TOPK]
    if crowded:
        ids[: K.TOKEN_BLOCK] = (
            LOCAL * r + np.argsort(rng.random((K.TOKEN_BLOCK, LOCAL)), axis=1)[:, :TOPK]
        )
    lid = ids - LOCAL * r
    valid = (lid >= 0) & (lid < LOCAL)
    keys = np.where(valid.reshape(-1), lid.reshape(-1), LOCAL)
    order = np.argsort(keys, kind="stable")
    pos = np.empty_like(order)
    pos[order] = np.arange(order.size)
    gs = np.bincount(lid[valid], minlength=LOCAL)[:LOCAL].astype(np.int32)
    gs = np.concatenate([gs, np.zeros(extra, np.int32)])
    y = (rng.standard_normal((t * TOPK, h)) * 3).astype(np.float32)
    y[int(valid.sum()) :] = np.nan
    w = rng.uniform(0.05, 1, (t, TOPK)).astype(np.float32)
    act = (rng.standard_normal((t, KS)) * 2).astype(np.float32)
    lead = (layers,) if layers else ()
    ws = rng.standard_normal(lead + (KS, h)).astype(np.float32) * 0.05
    scale = 2.0 ** rng.integers(-3, 3, size=lead + (h,)).astype(np.float32)
    return [
        y,
        pos.astype(np.int32),
        w.reshape(-1),
        valid.reshape(-1),
        gs,
        act,
        ws,
        scale,
    ]


_DTYPES = [
    jnp.bfloat16,
    jnp.int32,
    jnp.bfloat16,
    jnp.bool_,
    jnp.int32,
    jnp.bfloat16,
    jnp.float8_e4m3fn,
    jnp.bfloat16,
]


def _args(t, h, seed, crowded=False, extra=0, layers=0):
    per = [_rank_inputs(r, t, h, seed, crowded, extra, layers) for r in range(8)]
    dtypes = list(_DTYPES)
    if layers:
        dtypes[7] = jnp.float32  # tc_combine_shared's stacked scale
    return [
        jnp.asarray(np.concatenate([p[i] for p in per])).astype(dt)
        for i, dt in enumerate(dtypes)
    ]


def _run(body, args):
    if len(jax.devices()) < 8:
        pytest.skip("needs 8 devices (XLA_FLAGS host device count)")
    mesh = Mesh(np.array(jax.devices()[:8]), ("x",))
    f = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(P("x"),) * (len(args) + 1),
            out_specs=P("x"),
            check_vma=False,
        )
    )
    rank = jnp.arange(8, dtype=jnp.int32).reshape(8, 1)
    return np.asarray(f(*args, rank).astype(jnp.float32))


def _chain(tab, parts, routed_scale=1.0, layer=None):
    """The served chain: tc_combine_shared (fallback=False), then the
    qar_reduce_scatter kernel, both in interpret mode."""

    def chain(y, pos, w, v, gs, act, ws, sc, r):
        out = K.tc_combine_shared(
            y,
            pos,
            w,
            v,
            gs,
            act,
            ws,
            sc,
            topk=TOPK,
            routed_scale=routed_scale,
            fallback=False,
            interpret=True,
            layer=layer,
        )
        return qrs.reduce_scatter(
            out, r[0], tab, interpret=pltpu.InterpretParams(), parts=parts
        )

    return chain


def _fused(tab, parts, routed_scale=1.0, layer=None):
    def fused(y, pos, w, v, gs, act, ws, sc, r):
        return crs.combine_reduce_scatter(
            y,
            pos,
            w,
            v,
            gs,
            act,
            ws,
            sc,
            r[0],
            tab,
            topk=TOPK,
            routed_scale=routed_scale,
            parts=parts,
            interpret=pltpu.InterpretParams(),
            layer=None if layer is None else jnp.full((1,), layer, jnp.int32),
        )

    return fused


@pytest.mark.parametrize(
    "t,h,parts,routed_scale,crowded,extra",
    [
        (4096, 512, 4, 1.0, False, 0),  # chunk 512: 4 parts fall back to 2
        (4096, 512, 2, 2.0, True, 0),  # routed scale; a block of > 2 chunks
        (8192, 1536, 4, 1.0, False, 0),  # chunk 1024: 4 parts; 768-lane tiles
        (8192, 1536, 2, 1.0, False, 2),  # two parts of two blocks; replica groups
        (4096, 3072, 4, 1.0, False, 0),  # 1536-lane ring tiles
        (8192, 6144, 4, 1.0, False, 0),  # served hidden: 2 column tiles per half
    ],
)
def test_fused_matches_chain_bitwise(tpu7x, t, h, parts, routed_scale, crowded, extra):
    args = _args(t, h, t + h, crowded, extra)
    tab = qrs.layout_table(_devices())
    want = _run(_chain(tab, parts, routed_scale), args)
    got = _run(_fused(tab, parts, routed_scale), args)
    assert np.isfinite(want).all()
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("t,h,parts", [(4096, 1536, 4), (8192, 512, 2)])
def test_fused_stacked_layer_matches_chain_bitwise(tpu7x, t, h, parts):
    """The MK backbone's stacked shared operands (fp8 [L, Ks, H], f32 [L, H]
    scales, read at the layer row) give the stacked chain's bits."""
    args = _args(t, h, 5 + t, layers=3)
    tab = qrs.layout_table(_devices())
    want = _run(_chain(tab, parts, layer=jnp.full((1,), 2, jnp.int32)), args)
    got = _run(_fused(tab, parts, layer=2), args)
    np.testing.assert_array_equal(got, want)
    # The row matters: another layer's weights give other bits.
    other = _run(_fused(tab, parts, layer=1), args)
    assert not np.array_equal(other, want)


def _ulp_quant(a):
    """qar's quantize with scales one f32 ulp larger: a fault the bitwise
    check must see."""
    q, s = qar._quant_tile(a)
    s = jnp.nextafter(s, jnp.inf)
    b = a.reshape(s.shape[0], qar.QROWS, -1)
    q = jnp.clip(jnp.round(b / s[:, None, :]), -127.0, 127.0)
    return q.reshape(a.shape).astype(jnp.int8), s


def _swapped_deq(q, s):
    """Dequantize that adds in another order downstream: deq + 0 in bf16."""
    return qar._deq_tile(q, s).astype(jnp.bfloat16).astype(jnp.float32)


def _ulp_routes(rows, w, topk):
    """One route slot's weights one bf16 ulp up."""
    r, ws = K._routes_by_slot(rows, w, topk)
    ws = list(ws)
    ws[1] = jnp.nextafter(ws[1].astype(jnp.bfloat16), jnp.bfloat16(np.inf)).astype(
        ws[1].dtype
    )
    return r, ws


@pytest.mark.parametrize(
    "fault",
    [
        ("qar", dict(_quant_tile=_ulp_quant, _deq_tile=qar._deq_tile)),
        ("qar", dict(_quant_tile=qar._quant_tile, _deq_tile=_swapped_deq)),
        ("tc", dict(_routes_by_slot=_ulp_routes)),
    ],
    ids=["ring_scale_ulp", "ring_deq_bf16", "combine_weight_ulp"],
)
def test_fault_arms_are_caught(tpu7x, monkeypatch, fault):
    """A one-ulp change in the ring's scales, a bf16 round in its dequantize,
    or a one-ulp change in one routing slot's weights changes the output: the
    bitwise check above can fail."""
    t, h, parts = 4096, 512, 2
    args = _args(t, h, 11)
    tab = qrs.layout_table(_devices())
    want = _run(_chain(tab, parts), args)
    name, attrs = fault
    mod = qar if name == "qar" else K
    patched = types.SimpleNamespace(**{**vars(mod), **attrs})
    monkeypatch.setattr(crs, name, patched)
    crs._fused_call.cache_clear()
    try:
        got = _run(_fused(tab, parts), args)
    finally:
        crs._fused_call.cache_clear()
    assert np.isfinite(got).all()
    assert not np.array_equal(got, want)


def test_work_order_covers_every_item_once():
    """Each (token block, column half) is combined exactly once, before the
    d2d leg or ring tiles that read it; a unit's own rows (held in VMEM, two
    units deep) are read by its ring tiles before the unit two later replaces
    them, and every ring tile has a grid step of its own."""
    for t, parts in [(4096, 2), (4096, 4), (8192, 4), (8192, 2)]:
        nh = crs.row_parts(t // 8, parts)
        bpp = t // 8 // nh // K.TOKEN_BLOCK
        tab = qrs.layout_table(_devices())
        for me in range(8):
            blocks, half, own_rows = crs.schedule(jnp.int32(me), tab, t, nh)
            seen = set(zip(np.asarray(blocks).tolist(), np.asarray(half).tolist()))
            assert len(seen) == len(half) == 2 * t // K.TOKEN_BLOCK
        units, order, d2d_after, ring_after = crs._items(nh, bpp)
        nc = 3072 // crs.ring_cols(3072)
        steps, grid = crs.tile_steps(nh, bpp, nc)
        assert len(set(steps)) == len(steps) == len(units) * bpp * nc
        assert grid == max(steps) + 1
        own_rows = np.asarray(own_rows)

        def own_of(j, units=units, order=order):
            i, hf = units[j]
            return [
                k
                for k, it in enumerate(order)
                if not it[1] and it[2] == hf and it[0] in (-1 - i, 1 + i)
            ]

        for j, u in enumerate(units):
            own = own_of(j)
            assert max(own) == ring_after[u] and d2d_after[u] < min(own)
            assert sorted((order[k][4], own_rows[k]) for k in own) == [
                (d, (j % 2) * bpp + b) for d in range(2) for b in range(bpp)
            ]
            mine = steps[j * bpp * nc : (j + 1) * bpp * nc]
            assert min(mine) > ring_after[u]
            if j + 2 < len(units):
                assert max(mine) < min(own_of(j + 2))


def test_supported_at_served_shapes():
    """The served SP steps (4096 / 8192 tokens, hidden 6144, the 16 native
    slots the combine plans for above the replica route cap, Ks 384 e4m3) fit
    at 2 and 4 parts; steps whose rank chunk is not whole 256-row tiles do
    not, nor shapes tc_combine_shared does not take (18 slots)."""
    for t in (4096, 8192):
        for parts in (2, 4):
            assert crs.supported(
                t, 6144, TOPK, LOCAL, jnp.bfloat16, KS, jnp.float8_e4m3fn, parts
            ), (t, parts)
    assert not crs.supported(
        8192, 6144, TOPK, LOCAL + 2, jnp.bfloat16, KS, jnp.float8_e4m3fn, 4
    )
    for t in (3072, 5120, 1024):
        assert not crs.supported(
            t, 6144, TOPK, LOCAL, jnp.bfloat16, KS, jnp.float8_e4m3fn
        )


def test_send_bufs_at_served_shapes():
    args = (6144, TOPK, LOCAL, KS, jnp.float8_e4m3fn)
    assert [crs.send_bufs(t, *args, parts=4) for t in (4096, 8192)] == [8, 8]


def _compile(t, parts, experts, stacked):
    from jax.experimental import topologies
    from jax.sharding import NamedSharding

    try:
        topo = topologies.get_topology_desc("tpu7x:2x2x1", "tpu")
    except Exception as e:  # no libtpu
        pytest.skip(f"no deviceless tpu7x topology: {e}")
    h, layers = 6144, 60
    devs = topo.devices
    tab = qrs.layout_table(devs)
    mesh = Mesh(np.array(devs), ("x",))

    def body(y, pos, w, v, gs, act, ws, sc, layer, r):
        return crs.combine_reduce_scatter(
            y,
            pos,
            w,
            v,
            gs,
            act,
            ws,
            sc,
            r[0],
            tab,
            topk=TOPK,
            parts=parts,
            layer=layer if stacked else None,
        )

    f = jax.jit(
        jax.shard_map(
            body, mesh=mesh, in_specs=(P("x"),) * 10, out_specs=P("x"), check_vma=False
        )
    )
    sh = NamedSharding(mesh, P("x"))
    lead = (layers,) if stacked else ()
    shapes = [
        ((t * TOPK, h), jnp.bfloat16),
        ((t * TOPK,), jnp.int32),
        ((t * TOPK,), jnp.bfloat16),
        ((t * TOPK,), jnp.bool_),
        ((experts,), jnp.int32),
        ((t, KS), jnp.bfloat16),
        (lead + (KS, h), jnp.float8_e4m3fn),
        (lead + (h,), jnp.float32 if stacked else jnp.bfloat16),
        ((1,), jnp.int32),
        ((1,), jnp.int32),
    ]
    specs = [
        jax.ShapeDtypeStruct((8 * s[0],) + s[1:], d, sharding=sh) for s, d in shapes
    ]
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        return f.lower(*specs).compile()


@pytest.mark.parametrize(
    "t,parts,experts,stacked",
    [
        (4096, 4, LOCAL, True),
        (8192, 4, LOCAL, True),
        (8192, 2, LOCAL, False),
        (4096, 4, LOCAL, False),
    ],
)
def test_compiles_for_tpu7x(t, parts, experts, stacked):
    """Mosaic lowers the fused call for 8 TensorCores (deviceless tpu7x
    2x2x1, the serving shard_map, hidden 6144, e4m3 shared weight, stacked
    as the MK backbone holds it or per layer)."""
    _compile(t, parts, experts, stacked)
