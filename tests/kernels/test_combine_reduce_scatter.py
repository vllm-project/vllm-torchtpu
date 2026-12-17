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
call in interpret mode bit for bit against tc_combine_shared followed by the
qar_reduce_scatter reference, and a deviceless tpu7x 2x2x1 compile."""

import dataclasses
import os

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


def _rank_inputs(r, t, h, seed, crowded, extra=0):
    """Rank r's combine operands (experts [16 r, 16 r + 16) local); rows past
    the GMM's written prefix are NaN. `crowded`: the first token block routes
    all its picks locally (more than two contraction chunks)."""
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
    gs = np.concatenate([gs, np.zeros(extra, np.int32)])  # empty trailing groups
    y = (rng.standard_normal((t * TOPK, h)) * 3).astype(np.float32)
    y[int(valid.sum()) :] = np.nan
    w = rng.uniform(0.05, 1, (t, TOPK)).astype(np.float32)
    act = (rng.standard_normal((t, KS)) * 2).astype(np.float32)
    ws = rng.standard_normal((KS, h)).astype(np.float32) * 0.05
    scale = 2.0 ** rng.integers(-3, 3, size=(h,)).astype(np.float32)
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


def _run(body, args):
    if len(jax.devices()) < 8:
        pytest.skip("needs 8 devices (XLA_FLAGS host device count)")
    mesh = Mesh(np.array(jax.devices()[:8]), ("x",))
    f = jax.jit(
        jax.shard_map(
            body, mesh=mesh, in_specs=(P("x"),) * 9, out_specs=P("x"), check_vma=False
        )
    )
    rank = jnp.arange(8, dtype=jnp.int32).reshape(8, 1)
    return np.asarray(f(*args, rank).astype(jnp.float32))


@pytest.mark.parametrize(
    "t,h,parts,routed_scale,crowded,wire,extra",
    [
        (4096, 512, 2, 1.0, False, "int8", 0),  # chunk 512: two parts of one block
        (4096, 512, 2, 2.0, True, "int8", 0),  # routed scale; a block of > 2 chunks
        (6144, 512, 4, 1.0, False, "int8", 0),  # chunk 768: three parts of one block
        (8192, 1536, 4, 1.0, False, "int8", 0),  # chunk 1024: 4 parts; 768-lane tiles
        (8192, 1536, 2, 1.0, False, "int8", 0),  # two parts of two blocks
        (4096, 3072, 2, 1.0, False, "int8", 0),  # 1536-lane ring tiles
        (4096, 512, 2, 2.0, True, "e4m3", 0),
        (6144, 512, 4, 1.0, False, "e4m3", 0),
        (8192, 1536, 4, 1.0, False, "e4m3", 0),
        (3072, 512, 4, 1.0, False, "e4m3", 0),  # chunk 384: padded to 512 rows
        (3072, 1536, 2, 2.0, True, "int8", 0),
        (3328, 512, 4, 1.0, False, "e4m3", 0),  # chunk 416: real + pad rows per scale
        (4096, 512, 2, 1.0, False, "e4m3", 2),  # two trailing (replica) groups
        (4096, 2048, 4, 1.0, False, "e4m3", 0),  # 2 column tiles (served layout)
        (8192, 2048, 4, 1.0, False, "e4m3", 0),  # 4 parts x 2 column tiles
    ],
)
def test_fused_matches_chain_bitwise(
    tpu7x, t, h, parts, routed_scale, crowded, wire, extra
):
    per = [_rank_inputs(r, t, h, t + h, crowded, extra) for r in range(8)]
    args = [
        jnp.asarray(np.concatenate([p[i] for p in per])).astype(d)
        for i, d in enumerate(_DTYPES)
    ]
    tab = qrs.layout_table(_devices())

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
        )
        return qrs.reduce_scatter_ref(
            out, r[0], tab, qar.ppermute_exchange("x", tab), crs.SCALE_ROWS, wire
        )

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
            wire=wire,
        )

    want = _run(chain, args)
    got = _run(fused, args)
    assert np.isfinite(want).all()
    np.testing.assert_array_equal(got, want)


def test_fused_zero_narrow_bf16_shared_is_the_routed_chain(tpu7x):
    """The local shared expert's steps hand the fused call a zero [T, 128]
    activation and a zero bf16 [128, H] weight (the unstaged bf16 branch at
    the narrowest shared width): it gives tc_combine's routed rows reduce-
    scattered, bit for bit."""
    t, h, ks, wire = 4096, 512, 128, "e4m3"
    per = [_rank_inputs(r, t, h, 3 + t, False) for r in range(8)]
    for p in per:
        p[5] = np.zeros((t, ks), np.float32)
        p[6] = np.zeros((ks, h), np.float32)
    dtypes = _DTYPES[:6] + [jnp.bfloat16, jnp.bfloat16]
    args = [
        jnp.asarray(np.concatenate([p[i] for p in per])).astype(d)
        for i, d in enumerate(dtypes)
    ]
    tab = qrs.layout_table(_devices())

    def chain(y, pos, w, v, gs, act, ws, sc, r):
        out = K.tc_combine(y, pos, w, v, gs, topk=TOPK, fallback=False, interpret=True)
        return qrs.reduce_scatter_ref(
            out, r[0], tab, qar.ppermute_exchange("x", tab), crs.SCALE_ROWS, wire
        )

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
            parts=2,
            interpret=pltpu.InterpretParams(),
            wire=wire,
        )

    want = _run(chain, args)
    got = _run(fused, args)
    assert np.isfinite(want).all()
    np.testing.assert_array_equal(got, want)


def test_ring_scale_rows_error(tpu7x):
    """The ring's SCALE_ROWS-row scales against qar_reduce_scatter's 32-row
    ones, both against an f64 sum of the ranks' combine outputs."""
    t, h = 4096, 3072
    per = [_rank_inputs(r, t, h, t + h, False) for r in range(8)]
    args = [
        jnp.asarray(np.concatenate([p[i] for p in per])).astype(d)
        for i, d in enumerate(_DTYPES)
    ]
    tab = qrs.layout_table(_devices())

    def comb(y, pos, w, v, gs, act, ws, sc, r):
        return K.tc_combine_shared(
            y, pos, w, v, gs, act, ws, sc, topk=TOPK, fallback=False, interpret=True
        )

    outs = _run(comb, args)
    exact = outs.astype(np.float64).reshape(8, t, h).sum(0)

    def rel(rows):
        def body(x, r):
            return qrs.reduce_scatter_ref(
                x, r[0], tab, qar.ppermute_exchange("x", tab), rows
            )

        mesh = Mesh(np.array(jax.devices()[:8]), ("x",))
        f = jax.shard_map(
            body, mesh=mesh, in_specs=(P("x"),) * 2, out_specs=P("x"), check_vma=False
        )
        got = np.asarray(f(jnp.asarray(outs), jnp.arange(8, dtype=jnp.int32)))
        got = got.astype(np.float64)
        return np.linalg.norm(got - exact) / np.linalg.norm(exact)

    base, wide = rel(qrs.QROWS), rel(crs.SCALE_ROWS)
    assert wide < 0.01
    assert wide < 1.2 * base, (wide, base)


def test_ring_wire_error(tpu7x):
    """The e4m3 ring's error against an f64 sum of the ranks' combine outputs
    (3.07% rel L2 here, int8 0.75%): 3 mantissa bits per value, re-rounded at
    each of the 3 ring steps, against int8's 1/127 of each block's absmax."""
    t, h = 4096, 3072
    per = [_rank_inputs(r, t, h, t + h, False) for r in range(8)]
    args = [
        jnp.asarray(np.concatenate([p[i] for p in per])).astype(d)
        for i, d in enumerate(_DTYPES)
    ]
    tab = qrs.layout_table(_devices())

    def comb(y, pos, w, v, gs, act, ws, sc, r):
        return K.tc_combine_shared(
            y, pos, w, v, gs, act, ws, sc, topk=TOPK, fallback=False, interpret=True
        )

    outs = _run(comb, args)
    exact = outs.astype(np.float64).reshape(8, t, h).sum(0)
    mesh = Mesh(np.array(jax.devices()[:8]), ("x",))

    def rel(wire):
        def body(x, r):
            return qrs.reduce_scatter_ref(
                x, r[0], tab, qar.ppermute_exchange("x", tab), crs.SCALE_ROWS, wire
            )

        f = jax.shard_map(
            body, mesh=mesh, in_specs=(P("x"),) * 2, out_specs=P("x"), check_vma=False
        )
        got = np.asarray(f(jnp.asarray(outs), jnp.arange(8, dtype=jnp.int32)))
        got = got.astype(np.float64)
        assert np.isfinite(got).all()
        return np.linalg.norm(got - exact) / np.linalg.norm(exact)

    int8, e4m3 = rel("int8"), rel("e4m3")
    assert int8 < 0.01
    assert int8 < e4m3 < 0.035, (e4m3, int8)


def test_e4m3_quantize_saturates_not_nan():
    """A block whose bf16-rounded scale rounds down still converts its absmax
    to +-448 (e4m3fn has no inf: an unclipped overflow is NaN)."""
    # absmax / 448 = 1 + 2^-9 rounds down to the bf16 1.0, so absmax / s > 448.
    a = jnp.full((64, 128), 1.0, jnp.float32).at[0].set(448.0 * (1 + 2.0**-9))
    q, s = qrs.quantize(a, 64, "e4m3")
    assert q.dtype == jnp.float8_e4m3fn
    deq = np.asarray(qrs.dequantize(q, s, 64))
    assert np.isfinite(deq).all()
    np.testing.assert_allclose(deq, np.asarray(a), rtol=2.0**-4)


def test_work_order_covers_every_item_once():
    """Each (token block, column half) is combined exactly once, before the
    d2d leg or ring tiles that read it; a unit's own rows (held in VMEM, two
    units deep) are read by its ring tiles before the unit two later replaces
    them, and every ring tile has a grid step of its own."""
    for t, parts in [(4096, 2), (6144, 4), (8192, 4), (8192, 2)]:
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


def test_supported():
    for t in (4096, 6144, 8192):
        for parts in (2, 4):
            assert crs.supported(
                t, 6144, TOPK, LOCAL, jnp.bfloat16, KS, jnp.float8_e4m3fn, parts=parts
            )
    # Chunks of part of a token block run padded to whole blocks.
    assert crs.supported(3072, 6144, TOPK, LOCAL, jnp.bfloat16, KS, jnp.float8_e4m3fn)
    assert [crs.padded_tokens(t) for t in (1024, 2048, 3072, 6144)] == [
        2048,
        2048,
        4096,
        6144,
    ]
    # Not whole rows per rank, and a pad past 1.5x the step (1024 -> 2048).
    for t in (3076, 1024):
        assert not crs.supported(
            t, 6144, TOPK, LOCAL, jnp.bfloat16, KS, jnp.float8_e4m3fn
        )


def test_send_bufs_fall_back_where_vmem_is_short():
    """Served steps (4 parts) take 8 send buffers; 8192 tokens at 2 parts
    holds two units of 512 own rows and falls back to 4."""
    args = (6144, TOPK, LOCAL, KS, jnp.float8_e4m3fn)
    assert [crs.send_bufs(t, *args, parts=4) for t in (4096, 6144, 8192)] == [8, 8, 8]
    assert crs.send_bufs(8192, *args, parts=2) == 4


def test_row_parts_fall_back_to_whole_tiles():
    """The default 4 parts: 4096 / 6144 / 8192-token steps run 2 / 3 / 4."""
    assert [crs.row_parts(t // 8, 4) for t in (4096, 6144, 8192)] == [2, 3, 4]


@pytest.mark.parametrize(
    "t,parts,wire,experts",
    [
        (4096, 4, "int8", LOCAL),
        (6144, 4, "int8", LOCAL),
        (8192, 4, "int8", LOCAL),
        (8192, 2, "int8", LOCAL),
        (4096, 4, "e4m3", LOCAL),
        (6144, 4, "e4m3", LOCAL),
        (8192, 4, "e4m3", LOCAL),
        (3072, 4, "e4m3", LOCAL),
        (8192, 4, "e4m3", LOCAL + 2),  # replica slots in the combine
    ],
)
def test_compiles_for_tpu7x(t, parts, wire, experts):
    """Mosaic lowers the fused call for 8 TensorCores (deviceless tpu7x
    2x2x1, the serving shard_map, hidden 6144, e4m3 shared weight) at the
    row parts each served bucket runs (2, 3 and 4 at the default)."""
    from jax.experimental import topologies
    from jax.sharding import NamedSharding

    try:
        topo = topologies.get_topology_desc("tpu7x:2x2x1", "tpu")
    except Exception as e:  # no libtpu
        pytest.skip(f"no deviceless tpu7x topology: {e}")
    h = 6144
    devs = topo.devices
    tab = qrs.layout_table(devs)
    mesh = Mesh(np.array(devs), ("x",))

    def body(y, pos, w, v, gs, act, ws, sc, r):
        return crs.combine_reduce_scatter(
            y, pos, w, v, gs, act, ws, sc, r[0], tab, topk=TOPK, parts=parts, wire=wire
        )

    f = jax.jit(
        jax.shard_map(
            body, mesh=mesh, in_specs=(P("x"),) * 9, out_specs=P("x"), check_vma=False
        )
    )
    sh = NamedSharding(mesh, P("x"))
    shapes = [
        (t * TOPK, h),
        (t * TOPK,),
        (t * TOPK,),
        (t * TOPK,),
        (experts,),
        (t, KS),
        (KS, h),
        (h,),
        (1,),
    ]
    specs = [
        jax.ShapeDtypeStruct((8 * s[0],) + s[1:], d, sharding=sh)
        for s, d in zip(shapes, _DTYPES + [jnp.int32])
    ]
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        f.lower(*specs).compile()


@pytest.mark.parametrize("seed,remote", [(7, 0), (8, 0), (9, 1), (10, 7)])
def test_window_plan_covers_routes_inside_x(seed, remote):
    """Every route's buffer row reads its own x row, windows stay inside x
    (all-local routing: runs end at x's last row), and the windows past the
    GMM's written rows are each block's last (the kernel masks them walking
    back from the end). `remote`: experts on other ranks per local one."""
    t, rows = 1024, 1024 * TOPK
    rng = np.random.default_rng(seed)
    expert = rng.integers(0, LOCAL * (1 + remote), size=rows)
    valid = expert < LOCAL
    keys = np.where(valid, expert, LOCAL)
    order = np.lexsort((np.arange(rows), keys))
    pos = np.empty(rows, np.int32)
    pos[order] = np.arange(rows)
    gs = np.bincount(expert[valid], minlength=LOCAL).astype(np.int32)
    wins, counts, row = crs.window_plan(
        jnp.asarray(pos), jnp.asarray(valid), jnp.asarray(gs), t, TOPK, rows
    )
    nb, maxt = t // K.TOKEN_BLOCK, K.max_tiles(K.TOKEN_BLOCK, TOPK, LOCAL)
    wins = np.asarray(wins).reshape(nb, maxt) * crs._WINDOW_ALIGN
    counts, row = np.asarray(counts), np.asarray(row).reshape(nb, -1)
    valid_rows = int(gs.sum())
    for b in range(nb):
        w = wins[b, : counts[b]]
        assert (w >= 0).all() and (w + K.TILE_ROWS <= rows).all()
        past = w + K.TILE_ROWS > valid_rows
        assert not past.any() or past[np.argmax(past) :].all()
        r, live = row[b], valid.reshape(nb, -1)[b]
        src = w[r[live] // K.TILE_ROWS] + r[live] % K.TILE_ROWS
        np.testing.assert_array_equal(src, pos.reshape(nb, -1)[b][live])
