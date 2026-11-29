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
"""QSA attention over compacted KV: per block of 32 query rows, only the union of the
rows' selected 4-token groups is gathered (one DMA per group) and attended, instead of
every 512-token tile any row of a 256-row block touches. Under scattered selection that
tile union covers nearly the whole context; the group union is ~3x (131k) to ~5x (254k)
smaller.

Metadata (per block of ROWS rows, compact_meta): the cache rows of the sorted union and
the rows' open tail groups, one row-bit mask per union group (bit r: row r selected it),
the tail tile's per-key masks, and the union sizes.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import cast

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from vllm_torchtpu.kernels.qwen38 import config as C
from vllm_torchtpu.kernels.qwen38.baseline_kernels import rpa_utils as utils
from vllm_torchtpu.kernels.qwen38.baseline_kernels.block_sparse_gqa_prefill import (
    _row_sum,
)

ROWS = 32  # query rows per block: one bit each in a 32-bit key mask
KVT = 512  # keys per gathered tile
GT = KVT // C.COMPRESS  # groups per tile
LANES = 16  # SparseCore vector lanes
LOG2E = 1.4426950408889634
TPS = 2  # tiles per loop step: their units pipeline into each other
AHEAD = (
    2  # steps of KV tiles in flight: a step's DMAs land behind the next step's compute
)
CAP = ROWS * C.TOPK_BLOCKS  # union capacity: at most TOPK_BLOCKS selected groups a row


def _meta_body(
    sel_hbm,
    ng_hbm,
    ids_hbm,
    qm_hbm,
    cnt_hbm,
    flags,
    ids_v,
    qm_v,
    rows_v,
    vec_v,
    *,
    k: int,
    nblk: int,
    batch: int,
):
    blk = lax.axis_index("core") * 16 + lax.axis_index("subcore")
    lane = lax.broadcasted_iota(jnp.int32, (LANES,), 0)

    @pl.when(blk < nblk)
    def _():
        pltpu.sync_copy(ng_hbm, vec_v)
        ng16 = (vec_v[...][0] + LANES - 1) // LANES

        def zero(i):
            flags[pl.ds(i * LANES, LANES)] = jnp.zeros((LANES,), jnp.int32)

        plsc.parallel_loop(0, ng16, unroll=8)(zero)

        for r0 in range(0, ROWS, batch):
            pltpu.sync_copy(sel_hbm.at[pl.ds((blk * ROWS + r0) * k, batch * k)], rows_v)
            for r in range(batch):
                bit = jnp.full(
                    (LANES,), jnp.left_shift(jnp.int32(1), r0 + r), jnp.int32
                )

                def mark(c, r=r, bit=bit):
                    v = rows_v[pl.ds(r * k + c * LANES, LANES)]
                    ok = v >= 0
                    plsc.addupdate_scatter(flags, (jnp.where(ok, v, 0),), bit, mask=ok)

                plsc.parallel_loop(0, k // LANES, unroll=4)(mark)

        # woff saturates at CAP; the count stays exact (callers check it).
        def scan(i: jax.Array, woff: jax.Array) -> jax.Array:
            f = flags[pl.ds(i * LANES, LANES)]
            hit = f != 0
            at = jnp.minimum(woff, CAP)
            plsc.store_compressed(
                ids_v.at[pl.ds(at, LANES)], i * LANES + lane, mask=hit
            )
            plsc.store_compressed(qm_v.at[pl.ds(at, LANES)], f, mask=hit)
            return woff + plsc.all_reduce_population_count(hit)[0]

        n = cast(
            jax.Array,
            plsc.parallel_loop(0, ng16, unroll=2, carry=jnp.int32(0))(
                scan  # pyrefly: ignore[bad-argument-type]
            ),
        )
        pltpu.sync_copy(ids_v.at[pl.ds(0, CAP)], ids_hbm.at[pl.ds(blk * CAP, CAP)])
        pltpu.sync_copy(qm_v.at[pl.ds(0, CAP)], qm_hbm.at[pl.ds(blk * CAP, CAP)])
        vec_v[...] = jnp.full((LANES,), n, jnp.int32)
        pltpu.sync_copy(vec_v, cnt_hbm.at[pl.ds(blk * LANES, LANES)])


def union_sc(
    sel: jax.Array, n_groups: jax.Array, groups: int
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """SparseCore: per block of ROWS rows of sel [T, k] (-1 empty, row entries distinct,
    all below n_groups <= groups), the ascending union of the selected groups ids [nb,
    CAP], each one's row-bit mask qm [nb, CAP] (entries past counts unspecified) and
    counts [nb] (> CAP: overflow)."""
    t, k = sel.shape
    nblk = t // ROWS
    if t % ROWS or k % LANES or nblk > 32 or groups % LANES:
        raise ValueError(
            f"union_sc: {t} rows of {k} must form at most 32 blocks of {ROWS}"
        )
    batch = 4
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core", subcore_axis_name="subcore", num_cores=2, num_subcores=16
    )
    ng = jnp.full((LANES,), n_groups, jnp.int32)

    def i32(n: int) -> jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct((n,), jnp.int32)

    union: Callable[..., object] = pl.kernel(
        functools.partial(_meta_body, k=k, nblk=nblk, batch=batch),
        out_type=(i32(nblk * CAP), i32(nblk * CAP), i32(nblk * LANES)),
        mesh=mesh,
        scratch_types=(
            pltpu.VMEM((groups,), jnp.int32),
            pltpu.VMEM((CAP + LANES,), jnp.int32),
            pltpu.VMEM((CAP + LANES,), jnp.int32),
            pltpu.VMEM((batch * k,), jnp.int32),
            pltpu.VMEM((LANES,), jnp.int32),
        ),
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True, needs_layout_passes=False
        ),
        name=f"qsa_union_sc_b{nblk}_k{k}",
    )
    ids, qm, cnt = cast(
        tuple[jax.Array, jax.Array, jax.Array], union(sel.reshape(-1), ng)
    )
    return ids.reshape(nblk, CAP), qm.reshape(nblk, CAP), cnt.reshape(nblk, LANES)[:, 0]


def compact_meta(
    ids: jax.Array,
    qm: jax.Array,
    counts: jax.Array,
    lengths: jax.Array,
    row0: int | jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Kernel metadata from a union over a contiguous cache window starting at row row0:
    src [nb, CAP + 128] the cache row of each gathered group (padding: group 0), then
    the tail tile's (row r's open group at keys 4r .. 4r + 3; group 0 when it has no
    token); qm [nb, CAP / 128, 128] per tile; tail [nb, 2, 512] the tail tile's key
    masks and an empty (padding) tile's. Every gathered row is a written KV row."""
    nblk, cap = ids.shape
    live = jnp.arange(cap, dtype=jnp.int32)[None] < counts[:, None]
    ln = lengths.reshape(nblk, ROWS)

    def row_of(g: jax.Array) -> jax.Array:
        return row0 + g * C.COMPRESS

    tail = jnp.pad(
        jnp.where(ln % C.COMPRESS != 0, ln // C.COMPRESS, 0), ((0, 0), (0, GT - ROWS))
    )
    ids_x = row_of(jnp.concatenate([jnp.where(live, ids, 0), tail], axis=1))
    key = jnp.arange(KVT, dtype=jnp.int32)
    row = key // C.COMPRESS
    open_n = jnp.pad(ln % C.COMPRESS, ((0, 0), (0, GT - ROWS)))[
        :, row
    ]  # open-group tokens
    tail_ok = (row[None] < ROWS) & (key[None] % C.COMPRESS < open_n)
    tail_qm = jnp.where(
        tail_ok, jnp.left_shift(jnp.int32(1), jnp.minimum(row, ROWS - 1))[None], 0
    )
    tail_x = jnp.stack([tail_qm, jnp.zeros_like(tail_qm)], axis=1)
    return ids_x, jnp.where(live, qm, 0).reshape(nblk, cap // GT, GT), tail_x


def _attn_kernel(
    cnt_ref,
    ids_hbm,
    q_ref,
    qm_ref,
    tail_ref,
    cache_ref,
    gate_ref,
    out_ref,
    flag_ref,
    ids_s,
    ids_sem,
    kv,
    sems,
    mass_ref,
    acc_ref,
    p_ref,
    expand_ref,
    *,
    cap: int,
    sm_scale: float,
):
    b = pl.program_id(0)
    nb = pl.num_programs(0)
    slot = b % 2
    hd, hpk = C.HD, C.NQ // C.NKV
    rows = ROWS * hpk

    capx = cap + GT

    def ids_copy(blk, s):
        return pltpu.make_async_copy(
            ids_hbm.at[pl.ds(blk * capx, capx)],
            ids_s.at[pl.ds(s * capx, capx)],
            ids_sem.at[s],
        )

    pl.when(b == 0)(lambda: ids_copy(b, slot).start())
    ids_copy(b, slot).wait()
    pl.when(b + 1 < nb)(lambda: ids_copy(b + 1, 1 - slot).start())

    nt = (cnt_ref[b] + GT - 1) // GT
    n_tiles = nt + 1  # the tail tile last

    def fetch(
        t, buf, lo=0, hi=GT
    ):  # past the last tile: the tail tile's rows (drained at the end)
        base = slot * capx + jnp.where(t < nt, t * GT, cap)
        for j in range(lo, hi):  # two DMA queues (priorities 0 / 1) issue in parallel
            dst = kv.at[buf, pl.ds(j * C.COMPRESS, C.COMPRESS)]
            pltpu.make_async_copy(
                cache_ref.at[pl.ds(ids_s[base + j], C.COMPRESS)], dst, sems.at[buf]
            ).start(priority=j % 2)

    def wait(buf):
        pltpu.make_async_copy(
            cache_ref.at[pl.ds(0, KVT)], kv.at[buf], sems.at[buf]
        ).wait()

    q = (
        jnp.stack([q_ref[:, pl.ds(h * hd, hd)] for h in range(C.NQ)], 0)
        .reshape(C.NKV, hpk, ROWS, hd)
        .astype(jnp.float8_e4m3fn)
    )
    score_scale = sm_scale * LOG2E
    mass_ref[...] = jnp.zeros(mass_ref.shape, jnp.float32)
    acc_ref[...] = jnp.zeros(acc_ref.shape, jnp.float32)
    shift = lax.broadcasted_iota(jnp.int32, (ROWS, 1), 0)

    def decode(kv_ref):
        words = kv_ref.bitcast(jnp.uint32).reshape(-1, hd)
        kvs = []
        for head_axis in range(kv_ref.shape[1]):
            w = utils.strided_load(
                words, head_axis, KVT * kv_ref.shape[1], kv_ref.shape[1]
            )
            kvs.extend(
                utils.convert_to_target_bitwidth(
                    w, target_bitwidth=8, kv_dtype=kv_ref.dtype
                )
            )
        return kvs[: C.NKV]

    # Group bits -> key bits on the MXU: [ROWS, 128] 0/1 @ expand [128, KVT], key k <-
    # group k // 4.
    expand_ref[...] = (
        lax.broadcasted_iota(jnp.int32, (GT, KVT), 1) // C.COMPRESS
        == lax.broadcasted_iota(jnp.int32, (GT, KVT), 0)
    ).astype(jnp.float32)

    def visible_of(t):  # [ROWS, KVT]
        g = qm_ref[0, pl.ds(jnp.minimum(t, cap // GT - 1), 1), :]  # [1, GT]
        bits = ((g >> shift) & 1).astype(jnp.float32)
        compact = lax.dot(bits, expand_ref[...], preferred_element_type=jnp.float32)
        tl = tail_ref[0, pl.ds(jnp.where(t == nt, 0, 1), 1), :]  # [1, KVT]
        # select before the compare: a select of two bool matrices has no Mosaic layout
        return jnp.where(t < nt, compact, ((tl >> shift) & 1).astype(jnp.float32)) > 0

    def flush(slot_, head, value):
        acc_ref[head] = acc_ref[head] + lax.dot(
            p_ref[slot_],
            value,
            dimension_numbers=(([1], [0]), ([], [])),
            preferred_element_type=jnp.float32,
        )

    def compute(t0, phase, chunks):
        """Tiles t0 .. t0 + TPS - 1 as one unit sequence: each unit's P.V issues after
        the next unit's softmax, across tiles too. chunks[u] (DMA starts) follow unit
        u's QK (all up front they delay the compute more)."""
        pending: tuple[int, int, jax.Array] | None = None
        unit = 0
        for dt in range(TPS):
            t = t0 + dt
            visible = visible_of(t)
            row_visible = jnp.broadcast_to(visible[None], (hpk, ROWS, KVT)).reshape(
                rows, KVT
            )
            for head, (key, value) in enumerate(decode(kv.at[phase * TPS + dt])):
                score = (
                    lax.dot(
                        q[head].reshape(rows, hd),
                        key,
                        dimension_numbers=(([1], [1]), ([], [])),
                        preferred_element_type=jnp.float32,
                    )
                    * score_scale
                )
                if unit < len(chunks):
                    chunks[unit]()
                p16 = jnp.exp2(
                    jnp.where(
                        row_visible,
                        score.astype(jnp.bfloat16),
                        jnp.asarray(-jnp.inf, jnp.bfloat16),
                    )
                )
                p_ref[unit % 2] = p16
                mass_ref[head, :] = mass_ref[head, :] + _row_sum(p16, True)
                if pending is not None:
                    flush(*pending)
                pending = (unit % 2, head, value)
                unit += 1
        assert pending is not None
        flush(*pending)

    # A step computes TPS tiles while the next AHEAD steps' tiles are in flight. DMA
    # starts do not co-issue with vector work (the scheduler keeps them apart), so their
    # scalar cost adds. Step i uses the buffers of phase i % P; the phases are unrolled
    # so buffer addresses are static.
    P = 1 + AHEAD
    for t in range(AHEAD * TPS):
        fetch(t, t)

    def step(i, phase):
        t0 = i * TPS
        for dt in range(TPS):
            wait(phase * TPS + dt)
        units = TPS * C.NKV
        bounds = [GT * TPS * u // units for u in range(units + 1)]
        nxt, nbuf = t0 + AHEAD * TPS, ((phase + AHEAD) % P) * TPS
        chunks = [
            functools.partial(
                fetch, nxt + lo // GT, nbuf + lo // GT, lo % GT, lo % GT + hi - lo
            )
            for lo, hi in zip(bounds, bounds[1:])
        ]
        compute(t0, phase, chunks)

    steps = (n_tiles + TPS - 1) // TPS
    groups = steps // P

    def group(g, _):
        for phase in range(P):
            step(g * P + phase, phase)
        return None

    lax.fori_loop(0, groups, group, None)
    for phase in range(P - 1):
        pl.when(groups * P + phase < steps)(
            functools.partial(step, groups * P + phase, phase)
        )
    for a in range(AHEAD):  # the fetches past the last step
        for dt in range(TPS):
            wait(((steps + a) % P) * TPS + dt)

    bad = jnp.zeros((rows,), jnp.bool_)
    for head in range(C.NKV):
        mass = mass_ref[head, :]
        bad = bad | jnp.logical_not(jnp.isfinite(mass)) | (mass == 0)
        o = acc_ref[head] * (1.0 / jnp.where(mass == 0, 1, mass))[:, None]
        for i in range(hpk):
            cols = pl.ds((head * hpk + i) * hd, hd)
            oi = o[i * ROWS : (i + 1) * ROWS].astype(jnp.bfloat16).astype(jnp.float32)
            gi = jax.nn.sigmoid(gate_ref[:, cols].astype(jnp.float32))
            out_ref[:, cols] = (oi * gi).astype(out_ref.dtype)
    flag_ref[...] = jnp.broadcast_to(jnp.max(bad.astype(jnp.int32)), flag_ref.shape)


def compact_attention(
    q8: jax.Array,
    gate: jax.Array,
    src: jax.Array,
    qm_x: jax.Array,
    tail_x: jax.Array,
    counts: jax.Array,
    cache: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Gated FOS V2 attention (the paired-pages kernel's default numerics) over
    compact_meta's src / qm_x: q8 [T, NQ * HD] bf16 fp8-rounded queries, gate like q8,
    cache [pages, page, 1, 4, HD] fp8. Returns (bf16(bf16(o) * sigmoid(gate)) [T, NQ *
    HD], per-block flags: nonzero where a row's softmax mass overflowed or vanished)."""
    t, width = q8.shape
    pages, page = cache.shape[:2]
    nblk, capx = src.shape
    cap = capx - GT
    if (
        t != nblk * ROWS
        or width != C.NQ * C.HD
        or cache.shape[2:] != (1, C.KV_SLOTS, C.HD)
    ):
        raise ValueError(
            f"compact_attention: q {q8.shape}, src {src.shape}, cache {cache.shape}"
        )
    rows = ROWS * (C.NQ // C.NKV)
    blk = pl.BlockSpec((ROWS, width), lambda b, *_: (b, 0))
    return pl.pallas_call(
        functools.partial(_attn_kernel, cap=cap, sm_scale=C.HD**-0.5),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(nblk,),
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                blk,
                pl.BlockSpec((1, cap // GT, GT), lambda b, *_: (b, 0, 0)),
                pl.BlockSpec((1, 2, KVT), lambda b, *_: (b, 0, 0)),
                pl.BlockSpec(memory_space=pltpu.HBM),
                blk,
            ],
            out_specs=[blk, pl.BlockSpec((8, 128), lambda b, *_: (b, 0))],
            scratch_shapes=[
                pltpu.SMEM((2 * capx,), jnp.int32),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.VMEM(((1 + AHEAD) * TPS, KVT, 1, C.KV_SLOTS, C.HD), cache.dtype),
                pltpu.SemaphoreType.DMA(((1 + AHEAD) * TPS,)),
                pltpu.VMEM((C.NKV, rows), jnp.float32),
                pltpu.VMEM((C.NKV, rows, C.HD), jnp.float32),
                pltpu.VMEM((C.NKV, rows, KVT), jnp.bfloat16),
                pltpu.VMEM((GT, KVT), jnp.float32),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=48 * 1024**2,
            disable_bounds_checks=True,
        ),
        out_shape=[
            jax.ShapeDtypeStruct((t, width), jnp.bfloat16),
            jax.ShapeDtypeStruct((nblk * 8, 128), jnp.int32),
        ],
        name="qsa_compact_attention",
    )(
        counts,
        src.reshape(-1),
        q8,
        qm_x,
        tail_x,
        cache.reshape(pages * page, 1, C.KV_SLOTS, C.HD),
        gate,
    )


def scattered(
    sel: jax.Array, groups: int, min_tiles: int, sample: int = 8
) -> jax.Array:
    """Whether `sample` evenly spaced rows of sel (-1 empty) together touch at least
    min_tiles distinct 512-token tiles of the groups-group window: the tile kernel's
    256-row blocks then walk at least that many tiles, while a compact block never
    exceeds CAP / 128 + 2 tiles."""
    rows = sel[:: sel.shape[0] // sample].reshape(-1)
    tile = jnp.where(rows >= 0, rows // GT, -1)
    words = jnp.arange(
        -(-groups // GT // 32), dtype=jnp.int32
    )  # tile bitmap, 32 tiles a word
    bits = jnp.where(
        tile[None] // 32 == words[:, None], jnp.left_shift(1, tile % 32)[None], 0
    )
    hit = lax.reduce(bits, jnp.int32(0), lax.bitwise_or, (1,))
    return jnp.sum(lax.population_count(hit)) >= min_tiles


def attend(
    q8: jax.Array,
    gate: jax.Array,
    sel: jax.Array,
    lengths: jax.Array,
    cache: jax.Array,
    row0: int | jax.Array,
    groups: int,
    exact: Callable[[], jax.Array],
) -> jax.Array:
    """Gated QSA attention of rows q8 / gate [T, NQ * HD] (T // ROWS blocks) over their
    selections sel [T, k] (-1 empty) and open tail groups (lengths [T]), cache [pages,
    page, 1, 4, HD] fp8 with the layer's window (groups groups) at row row0; exact() is
    the tile kernel's exact path, run when a row's FOS V2 mass breaks."""
    ids, qm, cnt = union_sc(sel, jnp.max(lengths) // C.COMPRESS + 1, groups)
    src, qm_x, tail_x = compact_meta(ids, qm, cnt, lengths, row0)
    y, flags = compact_attention(q8, gate, src, qm_x, tail_x, cnt, cache)
    y = jnp.where(jnp.any(cnt > CAP), jnp.nan, y).astype(
        y.dtype
    )  # a row past TOPK_BLOCKS
    return lax.cond(jnp.any(flags != 0), lambda _: exact(), lambda _: y, None)
