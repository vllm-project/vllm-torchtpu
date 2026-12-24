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
"""The MoE TensorCore combine with the shared expert's down projection
(megablox/tc_combine.tc_combine_shared) and the row reduce-scatter of its
output (qar_reduce_scatter.reduce_scatter) in one Pallas call, so the
combine's MXU work runs while the reduce-scatter's DMAs are in flight.

Run back to back, the two kernels serialize: the links idle during the
combine, and the TensorCore mostly waits on the ring during the
reduce-scatter. Here the combine runs item by item (a token block's routed
rows and shared product for one column half), one item per grid step, in the
order the ring reads them: the sibling's rows of the next ring unit, then
this core's rows of the current one. A sibling item goes from its staging
slot straight to the sibling's d2d receive rows (the d2d leg of
qar_reduce_scatter, one item at a time); this core's own rows of a ring unit
stay in VMEM (two units deep). The combine output never goes to HBM.

The ring step of a unit runs one (256-row, up to 1536-lane) tile per grid
step, beside the next unit's combine items: each step starts the local
copies of the next tile's HBM inputs (the sibling's pair partial, the
previous step's int8 and scales), dequantizes, adds and requantizes its own
tile and sends it to the ring neighbour straight from VMEM, then runs its
combine item while the copies land.

Every element's arithmetic is the two kernels': the combine's buffer rows
are tc_combine's (tc._plan tiles, so the same MXU products per contraction
chunk) with its roundings, and the ring is qar_reduce_scatter's (same pair
sum order, int8 with one f32 absmax scale per (32 rows, lane), qar's
quantize / dequantize), so the result equals tc_combine_shared followed by
qrs.reduce_scatter bit for bit.
"""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.collectives import qar_all_reduce as qar
from vllm_torchtpu.kernels.collectives import qar_reduce_scatter as qrs
from vllm_torchtpu.kernels.megablox import tc_combine as tc

BF16, F32, I8 = jnp.bfloat16, jnp.float32, jnp.int8
TB = tc.TOKEN_BLOCK
_N = 8
_MESH = pl.DeviceIdType.MESH
_TILE_ROWS = tc.TILE_ROWS
_CHUNK_ROWS = 256
# weights_of builds the one-hot in bf16, exact for row offsets up to 256.
assert _CHUNK_ROWS <= 256
_TILES_PER_CHUNK = _CHUNK_ROWS // _TILE_ROWS
_N_CHUNK = 256  # output columns per MXU product / store (tc_combine's)
_FUSED_MAX_CHUNKS = 2
# Row tiles per item whose DMAs start straight-line (more take a loop).
_ISSUE_UNROLL = 16
# ystage slots before the own-row slots (the sibling items' double buffer).
_OWN_SLOT0 = 2
_VMEM_LIMIT_BYTES = 60 * 1024 * 1024
_FP8_WEIGHTS = (jnp.float8_e4m3fn, jnp.float8_e5m2)
# Ring tile send buffers (a tile's send is waited that many tiles later), the
# first that fits VMEM: 8 keeps the TensorCore from waiting on sends the
# links have not finished.
_SEND_BUFS = (8, 4)
# Ring tile width: a tile costs a fixed ~20 DMA starts and waits on the
# TensorCore, so wider tiles (fewer per unit) win while VMEM holds them.
_RING_COLS = 1536
assert TB == qrs.TILE, "a ring tile is one combine token block"
# f32 scale rows of one ring tile (qrs.QROWS rows per scale).
_SR = qrs.TILE // qrs.QROWS


def ring_cols(w: int) -> int:
    """Ring tile width (lanes) for a column half of w."""
    return _RING_COLS if w % _RING_COLS == 0 else qrs.col_block(w)


def row_parts(cr: int, want: int) -> int:
    """Row parts of a chunk of cr rows: `want` if it splits the chunk into
    whole ring tiles, else the first of 2, 3, 1 that does (the per-row math
    is the same for any, as qrs.halves)."""
    if want < 1:
        raise ValueError(f"row parts {want} must be at least 1")
    for nh in (want, 2, 3, 1):
        if cr % (nh * qrs.TILE) == 0:
            return nh
    raise ValueError(f"chunk rows {cr} are not whole {qrs.TILE}-row tiles")


def _vmem_bytes(
    num_tokens: int,
    hidden: int,
    topk: int,
    num_experts: int,
    shared_k: int,
    fp8: bool,
    nh: int,
    nob: int,
) -> int:
    """The call's VMEM scratch; `supported` leaves 4 MiB of the limit for
    the compiler's temporaries (the ring tile body's f32 values)."""
    w = hidden // 2
    tiles = tc.max_tiles(TB, topk, num_experts)
    wb = ring_cols(w)
    tile = qrs.TILE * wb
    stile = _SR * wb * 4  # a tile's f32 scales
    bpp = num_tokens // _N // nh // TB
    return (
        2 * tiles * _TILE_ROWS * w * 2  # double-buffered routed row tiles
        + TB * w * 4  # f32 accumulator (blocks of > 2 chunks)
        + (_OWN_SLOT0 + 4 * bpp) * TB * w * 2  # staging + own rows of two units
        + shared_k * hidden * (3 if fp8 else 2)  # resident bf16 weight (+ fp8 stage)
        + 2 * TB * shared_k * 2  # activation blocks
        + hidden * 4  # f32 scale row
        + 2
        * 2
        * (tile * (2 + 1) + stile)  # ring tile inputs: bf16 partials, int8 + scales
        + nob * 2 * (tile + stile)  # int8 sends and their scales
        + 2 * 2 * tile * 2  # bf16 final rows
    )


def supported(
    num_tokens: int,
    hidden: int,
    topk: int,
    num_experts: int,
    dtype,
    shared_k: int,
    weight_dtype=BF16,
    parts: int = 2,
) -> bool:
    """Shapes the fused call takes: tc_combine_shared's (the chain it
    replaces), each rank's chunk in whole ring tiles, and its own VMEM at
    `parts` row parts (`_vmem_bytes`: one column half of the tiles)."""
    if not tc.supported_shared(
        num_tokens, hidden, topk, num_experts, dtype, shared_k, weight_dtype
    ):
        return False
    if num_tokens % (_N * TB) or hidden % (2 * 256):
        return False
    w = hidden // 2
    if w // ring_cols(w) > 4:  # at most one ring tile per grid step (tile_steps)
        return False
    return (
        send_bufs(num_tokens, hidden, topk, num_experts, shared_k, weight_dtype, parts)
        > 0
    )


def send_bufs(
    num_tokens: int,
    hidden: int,
    topk: int,
    num_experts: int,
    shared_k: int,
    weight_dtype,
    parts: int,
) -> int:
    """The ring tile send buffers the call takes (_SEND_BUFS), 0 if none fit."""
    fp8 = weight_dtype in _FP8_WEIGHTS
    nh = row_parts(num_tokens // _N, parts)
    for nob in _SEND_BUFS:
        vmem = _vmem_bytes(
            num_tokens, hidden, topk, num_experts, shared_k, fp8, nh, nob
        )
        if vmem <= _VMEM_LIMIT_BYTES - 4 * 2**20:
            return nob
    return 0


@dataclasses.dataclass(frozen=True)
class RowScatter:
    """The static half of a fused combine reduce-scatter (hashable, for jit
    static arguments): the mesh's qrs.layout_table rows and the row parts."""

    table: tuple[tuple[int, ...], ...]
    parts: int

    @classmethod
    def of(cls, tab: np.ndarray, parts: int) -> "RowScatter":
        return cls(tuple(tuple(int(v) for v in row) for row in tab), parts)

    def tab(self) -> np.ndarray:
        return np.asarray(self.table, np.int32)


def _items(nh: int, bpp: int):
    """Static work order. A unit (ring step i, row part hf) reads, per
    direction d, its rows of chunk pos + rel(i, d) of this core ("own") and,
    over d2d, the sibling's rows of the same chunk of the sibling's core
    ("sib": this core produces them). Items are (rel, sib, hf, sub, d); the
    order puts each unit's sib items one unit ahead of its own items, so the
    sibling's d2d has a unit's combine time to land."""
    units = [(i, hf) for i in range(4) for hf in range(nh)]

    def items(u, sib):
        i, hf = u
        return [
            ((-1 - i, 1 + i)[d], sib, hf, sub, d)
            for d in range(2)
            for sub in range(bpp)
        ]

    order, d2d_after, ring_after = [], {}, {}
    order += items(units[0], True)
    d2d_after[units[0]] = len(order) - 1
    for j, u in enumerate(units):
        order += items(u, False)
        ring_after[u] = len(order) - 1
        if j + 1 < len(units):
            order += items(units[j + 1], True)
            d2d_after[units[j + 1]] = len(order) - 1
    return units, order, d2d_after, ring_after


def _unit_of(item, nh):
    rel, _, hf, _, d = item
    i = -rel - 1 if d == 0 else rel - 1
    return i * nh + hf


def tile_steps(nh: int, bpp: int, nc: int):
    """Grid step of each ring tile (unit-major, then row tile, then column
    tile): a unit's tiles run one per step from the step after its last own
    item, beside the next unit's combine items; the last unit's run after
    the last item (tail steps). Returns (steps, grid size)."""
    units, order, _, ring_after = _items(nh, bpp)
    ipu = 4 * bpp  # items between two units' last own items
    ntile = bpp * nc
    assert ntile <= ipu, (ntile, ipu)
    steps = []
    for u in units:
        steps += [ring_after[u] + 1 + t * ipu // ntile for t in range(ntile)]
    return steps, max(steps) + 1


def schedule(tab: np.ndarray, num_tokens: int, nh: int):
    """int32 [8, K] token block of each rank's work items, [K] column half
    and [K] own-row block of each item: an item of this core's own rows of a
    ring unit gives its block within the VMEM own-row buffer (two units
    deep), else -1. Static: every rank's blocks, so the kernel indexes its
    own by its mesh index (no per-call glue)."""
    cr = num_tokens // _N
    th = cr // nh
    bpp, bpc = th // TB, cr // TB
    _, order, _, _ = _items(nh, bpp)
    blocks = np.zeros((_N, len(order)), np.int32)
    for me in range(_N):
        pos, core = tab[qrs.POS, me], tab[qrs.CORE, me]
        for k, (rel, sib, hf, sub, _) in enumerate(order):
            c = 1 - core if sib else core
            chunk = tab[qrs.OWNER, (pos + rel + 8) % 4 * 2 + c]
            blocks[me, k] = chunk * bpc + hf * (th // TB) + sub
    half = np.array([it[4] for it in order], np.int32)
    own = np.array(
        [-1 if it[1] else (_unit_of(it, nh) % 2) * bpp + it[3] for it in order],
        np.int32,
    )
    return blocks, half, own


@functools.cache
def _fused_call(
    t: int,
    h: int,
    nh: int,
    ks: int,
    maxt: int,
    topk: int,
    routed_scale: float,
    w_dtype,
    w_dt,
    nob: int,
    table: tuple[tuple[int, ...], ...],
    interpret=None,
):
    cr = t // _N
    w = h // 2
    wb = ring_cols(w)
    nc = w // wb
    th = cr // nh
    bpp = th // TB
    nt = th // qrs.TILE
    assert nt == bpp
    sr = _SR
    nbuf = 3 * 2 * nh
    units, order, _, _ = _items(nh, bpp)
    assert len(order) == 2 * (t // TB)
    K = len(order)
    NU = len(units)
    ntile = nt * nc
    G = NU * ntile  # ring tiles
    GS = 3 * nh * ntile  # tiles of steps 0-2 (they send)
    steps, KG = tile_steps(nh, bpp, nc)
    tab = np.asarray(table, np.int32)
    sched, half, own = schedule(tab, t, nh)
    tstep = np.full((KG + 1,), -1, np.int32)
    for g, s in enumerate(steps):
        tstep[s] = g
    convert_w = w_dtype in _FP8_WEIGHTS
    # Sibling items: row of the sibling's recv each lands at, its index.
    sibrow = np.full((K,), -1, np.int32)
    sibidx = np.zeros((K,), np.int32)
    n_sib = 0
    for kk, it in enumerate(order):
        if it[1]:
            ju = _unit_of(it, nh)
            i_, hf_ = units[ju]
            s_ = (qrs._CW_SLOT, qrs._CC_SLOT)[it[4]][i_]
            sibrow[kk] = s_ * cr + hf_ * th + it[3] * TB
            sibidx[kk] = n_sib
            n_sib += 1
    assert n_sib == NU * 2 * bpp

    def kernel(
        tiles_ref,
        count_ref,
        valid_rows_ref,
        rank_ref,
        tab_ref,
        sched_ref,
        half_ref,
        own_ref,
        layer_ref,
        tstep_ref,
        sibrow_ref,
        sibidx_ref,
        row_ref,
        w_ref,
        x_hbm,
        act_ref,
        ws_hbm,
        wscale_hbm,
        out,
        recv,
        rq,
        rs,
        buf,
        acc,
        sems,
        ystage,
        ws_vmem,
        ws_sem,
        wscale_v,
        *rest,
    ):
        ws_stage = rest[0] if convert_w else None
        (
            sib_send,
            sib_recv,
            rs_send,
            rs_recv,
            rbuf,
            pq,
            ps,
            pf_sem,
            obuf,
            osc,
            fbuf,
            fsem,
        ) = rest[1:] if convert_w else rest
        k = pl.program_id(0)
        kc = jnp.minimum(k, K - 1)
        me = rank_ref[0]
        sib = tab_ref[qrs.SIB, me]
        peer = (tab_ref[qrs.CW_NEXT, me], tab_ref[qrs.CW_PREV, me])
        layer = layer_ref[0]

        def remote(src, dst, ssem, rsem, dev):
            return pltpu.make_async_remote_copy(
                src, dst, ssem, rsem, device_id=(dev,), device_id_type=_MESH
            )

        def sib_copy(item, par):
            """Sibling item `item` from its staging slot straight to the
            sibling's recv rows (the d2d leg, one item at a time)."""
            return remote(
                ystage.at[par],
                recv.at[
                    pl.ds(pl.multiple_of(sibrow_ref[item], TB), TB),
                    pl.ds(pl.multiple_of(half_ref[item] * w, 128), w),
                ],
                sib_send.at[sibidx_ref[item]],
                sib_recv.at[sibidx_ref[item]],
                sib,
            )

        def sib_wait(m_):
            return pltpu.make_async_copy(
                ystage.at[0], recv.at[pl.ds(0, TB), pl.ds(0, w)], sib_recv.at[m_]
            )

        # ---- ring tiles: tile g of unit g // ntile (step i, part hf), row
        # tile r, column tile c; its sends per direction d: q, then scales.
        def tile_of(g):
            ju = g // ntile
            tj = g % ntile
            return ju // nh, ju % nh, tj // nc, tj % nc

        def sel(i, vals):
            v = jnp.int32(vals[3])
            for n in (2, 1, 0):
                v = jnp.where(i == n, vals[n], v)
            return v

        def jslot(i, d, hf):
            return (i * 2 + d) * nh + hf

        def qs_rows(j, r):
            """A ring tile's int8 rows and f32 scale rows in rq / rs (the
            layout of qar_reduce_scatter's per-slot buffers)."""
            return (
                pl.ds(pl.multiple_of(j * th + r * qrs.TILE, qrs.TILE), qrs.TILE),
                pl.ds(pl.multiple_of((j * nt + r) * sr, sr), sr),
            )

        def ring_copies(g, d, i, hf, r, c):
            qrows, srows = qs_rows(jslot(i, d, hf), r)
            m = (g * 2 + d) * 2
            ob = lax.rem(g, nob)
            cols = pl.ds(c * wb, wb)
            return (
                remote(
                    obuf.at[ob, d],
                    rq.at[qrows, cols],
                    rs_send.at[m],
                    rs_recv.at[m],
                    peer[d],
                ),
                remote(
                    osc.at[ob, d],
                    rs.at[srows, cols],
                    rs_send.at[m + 1],
                    rs_recv.at[m + 1],
                    peer[d],
                ),
            )

        def prefetch_copies(g, i, hf, r, c):
            """Local DMAs of tile g's HBM inputs into its slot: the sibling's
            pair partial (d2d), then the previous step's payload and scales."""
            sl = lax.rem(g, 2)
            rows = lambda s: pl.ds(  # noqa: E731
                pl.multiple_of(s * cr + hf * th + r * qrs.TILE, qrs.TILE), qrs.TILE
            )
            cps = [
                pltpu.make_async_copy(
                    recv.at[rows(sel(i, qrs._CW_SLOT)), pl.ds(c * wb, wb)],
                    rbuf.at[sl, 0],
                    pf_sem.at[sl],
                ),
                pltpu.make_async_copy(
                    recv.at[rows(sel(i, qrs._CC_SLOT)), pl.ds(w + c * wb, wb)],
                    rbuf.at[sl, 1],
                    pf_sem.at[sl],
                ),
            ]
            prev = []
            for d in range(2):
                qrows, srows = qs_rows(jslot(i - 1, d, hf), r)
                cols = pl.ds(c * wb, wb)
                prev += [
                    pltpu.make_async_copy(
                        rq.at[qrows, cols], pq.at[sl, d], pf_sem.at[sl]
                    ),
                    pltpu.make_async_copy(
                        rs.at[srows, cols], ps.at[sl, d], pf_sem.at[sl]
                    ),
                ]
            return cps, prev

        def prefetch(g):
            i, hf, r, c = tile_of(g)
            cps, prev = prefetch_copies(g, i, hf, r, c)

            @pl.when(g % ntile == 0)  # a unit's first tile: its d2d rows
            def _():
                ju = g // ntile
                for e in range(2 * bpp):
                    sib_wait(ju * 2 * bpp + e).wait_recv()

            for cp in cps:
                cp.start()

            @pl.when(i > 0)
            def _():
                gp = g - nh * ntile  # the same tile of the previous step
                for d in range(2):
                    for cp in ring_copies(gp, d, i - 1, hf, r, c):
                        cp.wait_recv()
                for cp in prev:
                    cp.start()

        def out_copy(gg, d):
            _, hf_, r_, c_ = tile_of(gg)
            return pltpu.make_async_copy(
                fbuf.at[lax.rem(gg, 2), d],
                out.at[
                    pl.ds(pl.multiple_of(hf_ * th + r_ * qrs.TILE, qrs.TILE), qrs.TILE),
                    pl.ds(d * w + c_ * wb, wb),
                ],
                fsem.at[lax.rem(gg, 2)],
            )

        def process(g):
            i, hf, r, c = tile_of(g)
            sl = lax.rem(g, 2)
            cps, prev = prefetch_copies(g, i, hf, r, c)
            for cp in cps:
                cp.wait()

            @pl.when(i > 0)
            def _():
                for cp in prev:
                    cp.wait()

            own = lax.rem(g // ntile, 2) * bpp + r

            def acc_of(d, with_prev):
                # qar_reduce_scatter's order: own + pair partial, then + deq(prev).
                a = ystage[_OWN_SLOT0 + d * 2 * bpp + own, :, pl.ds(c * wb, wb)].astype(
                    F32
                ) + rbuf[sl, d].astype(F32)
                if with_prev:
                    a = a + qar._deq_tile(pq[sl, d], ps[sl, d])
                return a

            @pl.when((g >= nob) & (g - nob < GS))
            def _():
                gq = g - nob
                i2, hf2, r2, c2 = tile_of(gq)
                for d in range(2):
                    for cp in ring_copies(gq, d, i2, hf2, r2, c2):
                        cp.wait_send()

            def send_body(with_prev):
                ob = lax.rem(g, nob)
                for d in range(2):
                    q, s = qar._quant_tile(acc_of(d, with_prev))
                    obuf[ob, d] = q
                    osc[ob, d] = s
                for d in range(2):
                    for cp in ring_copies(g, d, i, hf, r, c):
                        cp.start()

            @pl.when(i == 0)
            def _():
                send_body(False)

            @pl.when((i > 0) & (i < 3))
            def _():
                send_body(True)

            @pl.when(i == 3)
            def _():
                @pl.when(g - 2 >= GS)
                def _():
                    for d in range(2):
                        out_copy(g - 2, d).wait()

                for d in range(2):
                    fbuf[sl, d] = acc_of(d, True).astype(BF16)
                for d in range(2):
                    out_copy(g, d).start()

        # ---- the prefetch of the next step's ring tile (overlaps this step)
        g_next = tstep_ref[k + 1]

        @pl.when(g_next >= 0)
        def _():
            prefetch(g_next)

        # ---- this step's ring tile, before the step's combine item so its
        # sends reach the links one combine earlier. It reads the own rows of
        # a unit whose last own item was the previous step's.
        g_now = tstep_ref[k]

        @pl.when(g_now >= 0)
        def _():
            process(g_now)

        # ---- the combine of item k (token block sched[k], column half half[k])
        def shared_copies():
            """This layer's shared down weight, per column half, and its
            scale row (tc_combine_shared's stacked operands)."""
            dst = ws_vmem if ws_stage is None else ws_stage
            cols = [pl.ds(d * w, w) for d in range(2)]
            return [
                pltpu.make_async_copy(
                    ws_hbm.at[layer, :, cols[d]], dst.at[d], ws_sem.at[d]
                )
                for d in range(2)
            ] + [
                pltpu.make_async_copy(
                    wscale_hbm.at[pl.ds(layer, 1), cols[d]],
                    wscale_v.at[d],
                    ws_sem.at[2 + d],
                )
                for d in range(2)
            ]

        @pl.when(k == 0)
        def _():
            for c in shared_copies():
                c.start()

        def tile_copy(item, i, parity):
            blk = sched_ref[me * K + item]
            t_ = tiles_ref[blk * maxt + i]
            cols = pl.ds(pl.multiple_of(half_ref[item] * w, 128), w)
            return pltpu.make_async_copy(
                x_hbm.at[
                    pl.ds(pl.multiple_of(t_ * _TILE_ROWS, _TILE_ROWS), _TILE_ROWS), cols
                ],
                buf.at[
                    parity,
                    pl.ds(pl.multiple_of(i * _TILE_ROWS, _TILE_ROWS), _TILE_ROWS),
                ],
                sems.at[parity],
            )

        def issue(item):
            parity = item % 2
            count = count_ref[sched_ref[me * K + item]]

            def body4(gg, c):
                for u_ in range(4):
                    tile_copy(item, gg * 4 + u_, parity).start()
                return c

            def body(i, c):
                tile_copy(item, i, parity).start()
                return c

            lax.fori_loop(0, count // 4, body4, 0)
            lax.fori_loop(count // 4 * 4, count, body, 0)

        @pl.when(k == 0)
        def _():
            issue(0)

        def issue_flat(item):
            # issue(item) for its first _ISSUE_UNROLL tiles as straight-line
            # predicated starts whose SMEM reads all come first: in a loop, each
            # start's DMA descriptor stores order the next start's reads.
            nxt = jnp.minimum(item, K - 1)
            blk = sched_ref[me * K + nxt]
            count = jnp.where(item < K, count_ref[blk], 0)
            cols = pl.ds(pl.multiple_of(half_ref[nxt] * w, 128), w)
            par = item % 2
            firsts = [tiles_ref[blk * maxt + i] for i in range(_ISSUE_UNROLL)]
            for i, t_ in enumerate(firsts):

                @pl.when(i < count)
                def _(i=i, t_=t_):
                    x0 = pl.multiple_of(t_ * _TILE_ROWS, _TILE_ROWS)
                    pltpu.make_async_copy(
                        x_hbm.at[pl.ds(x0, _TILE_ROWS), cols],
                        buf.at[par, pl.ds(i * _TILE_ROWS, _TILE_ROWS)],
                        sems.at[par],
                    ).start()

            @pl.when(count > _ISSUE_UNROLL)
            def _():
                def body(i, c):
                    tile_copy(nxt, i, par).start()
                    return c

                lax.fori_loop(_ISSUE_UNROLL, count, body, 0)

        issue_flat(k + 1)

        blk = sched_ref[me * K + kc]
        d = half_ref[kc]
        parity = k % 2
        n = count_ref[blk]

        @pl.when(k < K)
        def _():
            def wait_tiles(m):
                def body(i, c):
                    pltpu.make_async_copy(
                        x_hbm.at[pl.ds(0, m * _TILE_ROWS), pl.ds(0, w)],
                        buf.at[parity, pl.ds(0, m * _TILE_ROWS)],
                        sems.at[parity],
                    ).wait()
                    return c

                return body

            lax.fori_loop(0, n // _TILES_PER_CHUNK, wait_tiles(_TILES_PER_CHUNK), 0)
            lax.fori_loop(0, n % _TILES_PER_CHUNK, wait_tiles(1), 0)
            n_chunks = -(-n // _TILES_PER_CHUNK)

            def zero_tile(i, c):
                start = pl.multiple_of(i * _TILE_ROWS, _TILE_ROWS)
                buf[parity, pl.ds(start, _TILE_ROWS), :] = jnp.zeros(
                    (_TILE_ROWS, w), buf.dtype
                )
                return c

            # tc_combine's masking of the tile that straddles the end of the
            # GMM's valid prefix (its copies are a suffix of the buffer).
            valid_rows = valid_rows_ref[0]
            edge = valid_rows // _TILE_ROWS
            edge_rows = valid_rows % _TILE_ROWS

            def is_edge(i):
                return (i >= 0) & (tiles_ref[blk * maxt + jnp.maximum(i, 0)] == edge)

            def mask_edge(i):
                start = pl.multiple_of(i * _TILE_ROWS, _TILE_ROWS)
                tile = buf[parity, pl.ds(start, _TILE_ROWS), :]
                row = lax.broadcasted_iota(jnp.int32, (_TILE_ROWS, 1), 0)
                buf[parity, pl.ds(start, _TILE_ROWS), :] = jnp.where(
                    row < edge_rows, tile, jnp.zeros_like(tile)
                )
                return i - 1

            @pl.when(edge_rows != 0)
            def _():
                lax.while_loop(is_edge, mask_edge, n - 1)

            @pl.when(k == 0)
            def _():
                for c in shared_copies():
                    c.wait()
                if ws_stage is not None:
                    # Exact: bf16 holds every fp8 value, as the unfused graph's cast.
                    for dd in range(2):
                        for k0 in range(0, ks, 32):
                            ws_vmem[dd, k0 : k0 + 32, :] = ws_stage[
                                dd, k0 : k0 + 32, :
                            ].astype(BF16)

            p_dtype = BF16 if w_ref.dtype == BF16 else F32
            lane = lax.broadcasted_iota(jnp.int32, (1, _CHUNK_ROWS), 1)
            route_rows, route_w = tc._routes_by_slot(row_ref[...], w_ref[...], topk)
            groups = row_ref.shape[0]
            per_group = route_rows[0].shape[0]

            def weights_of(c):
                # bf16 weights build the one-hot in bf16 (tc_combine builds
                # it in f32 and casts: the same values): row offsets in
                # [0, 256) are exact in bf16, the others round to values
                # outside it, and the weights are bf16 values.
                bf = p_dtype == BF16
                parts = []
                for gg in range(groups):
                    p = jnp.zeros((per_group, _CHUNK_ROWS), p_dtype)
                    for j in range(topk):
                        local = route_rows[j][:, gg : gg + 1] - c * _CHUNK_ROWS
                        wj = route_w[j][:, gg : gg + 1].astype(p_dtype)
                        if bf:
                            hit = local.astype(BF16) == lane.astype(BF16)
                        else:
                            hit = local == lane
                        p = jnp.where(hit, wj, p)
                    parts.append(p)
                return jnp.concatenate(parts, axis=0)

            def rows_of(c, cols=slice(None), masked=False):
                start = pl.multiple_of(c * _CHUNK_ROWS, _CHUNK_ROWS)
                xs = buf[parity, pl.ds(start, _CHUNK_ROWS), cols]
                if masked:
                    row = lax.broadcasted_iota(jnp.int32, (_CHUNK_ROWS, 1), 0)
                    live = row < n * _TILE_ROWS - c * _CHUNK_ROWS
                    xs = jnp.where(live, xs, jnp.zeros_like(xs))
                return xs.astype(p_dtype)

            # Own items land in their ring unit's slot, sibling items in the
            # staging slot their d2d send reads.
            yslot = jnp.where(
                own_ref[kc] >= 0, _OWN_SLOT0 + d * 2 * bpp + own_ref[kc], parity
            )

            def output_pass(routed):
                # tc_combine_shared's roundings: out = bf16(bf16(routed) *
                # routed_scale + bf16(act @ W) * bf16(w_scale)).
                act = act_ref[...]
                for n0 in range(0, w, _N_CHUNK):
                    sl = slice(n0, n0 + _N_CHUNK)
                    s = jnp.dot(act, ws_vmem[d, :, sl], preferred_element_type=F32)
                    ws_s = wscale_v[d, :, sl].astype(BF16)
                    s = s.astype(BF16) * ws_s
                    r = routed(sl).astype(BF16)
                    if routed_scale != 1.0:
                        r = r * jnp.asarray(routed_scale, BF16)
                    ystage[yslot, :, sl] = (r.astype(F32) + s.astype(F32)).astype(BF16)

            for ncs in range(1, _FUSED_MAX_CHUNKS + 1):

                @pl.when(n_chunks == ncs)
                def _(*, ncs=ncs):
                    ps_ = [weights_of(c) for c in range(ncs)]

                    def routed(cols):
                        xs = [rows_of(c, cols, masked=c == ncs - 1) for c in range(ncs)]
                        r = jnp.dot(ps_[0], xs[0], preferred_element_type=F32)
                        for c in range(1, ncs):
                            r += jnp.dot(ps_[c], xs[c], preferred_element_type=F32)
                        return r

                    output_pass(routed)

            @pl.when((n_chunks == 0) | (n_chunks > _FUSED_MAX_CHUNKS))
            def _():
                lax.fori_loop(n, n_chunks * _TILES_PER_CHUNK, zero_tile, 0)

                def chunk(c, carry):
                    p = weights_of(c)
                    xs = rows_of(c)

                    @pl.when(c == 0)
                    def _():
                        acc[...] = jnp.dot(p, xs, preferred_element_type=F32)

                    @pl.when(c > 0)
                    def _():
                        acc[...] += jnp.dot(p, xs, preferred_element_type=F32)

                    return carry

                lax.fori_loop(0, n_chunks, chunk, 0)

                @pl.when(n_chunks == 0)
                def _():
                    acc[...] = jnp.zeros_like(acc)

                output_pass(lambda cols: acc[:, cols])

            @pl.when(k == 0)
            def _():
                barrier = pltpu.get_barrier_semaphore()
                for dv in range(_N):
                    pl.semaphore_signal(
                        barrier, 1, device_id=(dv,), device_id_type=_MESH
                    )
                pl.semaphore_wait(barrier, _N)

            @pl.when(own_ref[k] < 0)
            def _():
                sib_copy(k, parity).start()

        prev_item = kc - jnp.where(k < K, 1, 0)

        @pl.when((k > 0) & (k <= K) & (own_ref[prev_item] < 0))
        def _():
            sib_copy(prev_item, 1 - parity).wait_send()

        @pl.when(k == KG - 1)
        def _():
            for gg in range(max(GS, G - 2), G):
                for dd in range(2):
                    out_copy(jnp.int32(gg), dd).wait()
            for gs in range(max(0, G - nob), GS):
                i2, hf2, r2, c2 = tile_of(jnp.int32(gs))
                for dd in range(2):
                    for cp in ring_copies(jnp.int32(gs), dd, i2, hf2, r2, c2):
                        cp.wait_send()

    groups = TB * topk // 128
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)

    def blk_of(k, r):  # r: the scalar prefetch refs (r[3] the rank, r[5] the blocks)
        return r[5][r[3][0] * K + jnp.minimum(k, K - 1)]

    in_specs = [
        pl.BlockSpec((None, groups, 128), lambda k, *r: (blk_of(k, r), 0, 0)),
        pl.BlockSpec((None, groups, 128), lambda k, *r: (blk_of(k, r), 0, 0)),
        pl.BlockSpec(memory_space=pl.ANY),
        pl.BlockSpec((TB, ks), lambda k, *r: (blk_of(k, r), 0)),
        pl.BlockSpec(memory_space=pl.ANY),
        pl.BlockSpec(memory_space=pl.ANY),
    ]
    outs = (
        jax.ShapeDtypeStruct((cr, h), BF16),  # out
        jax.ShapeDtypeStruct((4 * cr, h), BF16),  # recv (d2d)
        jax.ShapeDtypeStruct((nbuf * th, w), I8),  # rq
        jax.ShapeDtypeStruct((nbuf * th // qrs.QROWS, w), F32),  # rs
    )
    scratch = [
        pltpu.VMEM((2, maxt * _TILE_ROWS, w), BF16),
        pltpu.VMEM((TB, w), F32),
        pltpu.SemaphoreType.DMA((2,)),
        # staging slots, then own rows of two ring units per column half
        pltpu.VMEM((_OWN_SLOT0 + 4 * bpp, TB, w), BF16),
        pltpu.VMEM((2, ks, w), BF16),
        pltpu.SemaphoreType.DMA((4,)),
        pltpu.VMEM((2, 1, w), F32),  # the scale row, per column half
    ]
    if convert_w:
        scratch.append(pltpu.VMEM((2, ks, w), w_dtype))
    scratch += [
        pltpu.SemaphoreType.DMA((n_sib,)),
        pltpu.SemaphoreType.DMA((n_sib,)),
        pltpu.SemaphoreType.DMA((4 * G,)),
        pltpu.SemaphoreType.DMA((4 * G,)),
        pltpu.VMEM((2, 2, qrs.TILE, wb), BF16),  # rbuf: sibling partial tiles
        pltpu.VMEM((2, 2, qrs.TILE, wb), I8),  # pq
        pltpu.VMEM((2, 2, sr, wb), F32),  # ps
        pltpu.SemaphoreType.DMA((2,)),  # pf_sem
        pltpu.VMEM((nob, 2, qrs.TILE, wb), I8),  # obuf
        pltpu.VMEM((nob, 2, sr, wb), F32),  # osc
        pltpu.VMEM((2, 2, qrs.TILE, wb), BF16),  # fbuf: final rows
        pltpu.SemaphoreType.DMA((2,)),  # fsem
    ]
    kw = {} if interpret is None else dict(interpret=interpret)
    call = pl.pallas_call(
        kernel,
        out_shape=outs,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=12,
            grid=(KG,),
            in_specs=in_specs,
            out_specs=[hbm] * len(outs),
            scratch_shapes=scratch,
        ),
        # No has_side_effects: the used output keeps the call alive under the
        # serving shard_map (as qar_reduce_scatter).
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
            collective_id=qrs.COLLECTIVE_ID,
        ),
        name=f"combine_rs-t_{t}-h_{h}-nh_{nh}",
        **kw,
    )

    def run(tiles, counts, valid_rows, rank, layer, *args):
        return call(
            tiles,
            counts,
            valid_rows,
            rank,
            jnp.asarray(tab),
            jnp.asarray(sched.reshape(-1)),
            jnp.asarray(half),
            jnp.asarray(own),
            layer,
            jnp.asarray(tstep),
            jnp.asarray(sibrow),
            jnp.asarray(sibidx),
            *args,
        )

    return run


def combine_reduce_scatter(
    x: jax.Array,
    pos: jax.Array,
    weights: jax.Array,
    valid: jax.Array,
    group_sizes: jax.Array,
    shared_act: jax.Array,
    shared_w: jax.Array,
    shared_scale: jax.Array,
    me: jax.Array,
    tab: np.ndarray,
    *,
    topk: int,
    routed_scale: float = 1.0,
    parts: int = 2,
    layer: jax.Array | None = None,
    interpret=None,
) -> jax.Array:
    """qrs.reduce_scatter(tc_combine_shared(x, ..., fallback=False,
    layer=layer), me, tab, parts=parts) in one call, bit for bit: rank me's
    [T / 8, H] rows of the sum over ranks of each rank's combine + shared
    down projection. Call under shard_map over the 1-D mesh `tab`
    (qrs.layout_table) describes; `supported` must hold. The routes come
    from a stable sort by expert (no gather fallback).

    `shared_w` [Ks, H] and `shared_scale` [H], or with `layer` (int32 [1],
    tc_combine_shared's stacked form) the stacks [L, Ks, H] (fp8) and
    [L, H] f32 read at that row in place."""
    num_tokens = pos.shape[0] // topk
    h = x.shape[1]
    num_experts = group_sizes.shape[0]
    shared_k = shared_act.shape[1]
    if layer is None:
        shared_w = shared_w[None]
        # f32 (exact) so both forms take one scale path; the kernel casts it to
        # bf16 where tc_combine_shared does.
        shared_scale = shared_scale.astype(F32).reshape(1, h)
        layer = jnp.zeros((1,), jnp.int32)
    elif shared_w.dtype not in _FP8_WEIGHTS or shared_scale.dtype != F32:
        raise ValueError(
            f"stacked shared_w / shared_scale must be fp8 / f32, got "
            f"{shared_w.dtype} / {shared_scale.dtype}"
        )
    if not supported(
        num_tokens, h, topk, num_experts, x.dtype, shared_k, shared_w.dtype, parts
    ):
        raise ValueError(
            f"combine_reduce_scatter does not take T={num_tokens}, H={h}, "
            f"topk={topk}, E={num_experts}, Ks={shared_k}"
        )
    nb = num_tokens // TB
    maxt = tc.max_tiles(TB, topk, num_experts)
    tiles, counts, rows = tc._plan(
        pos.astype(jnp.int32), valid, group_sizes, num_tokens, topk, TB
    )
    if x.shape[0] % _TILE_ROWS:
        x = jnp.pad(x, ((0, _TILE_ROWS - x.shape[0] % _TILE_ROWS), (0, 0)))
    valid_rows = jnp.sum(group_sizes, dtype=jnp.int32)[None]
    w = weights.reshape(nb, -1, 128)
    if w.dtype != BF16:
        w = w.astype(F32)
    ws = shared_w if shared_w.dtype in _FP8_WEIGHTS else shared_w.astype(BF16)
    nh = row_parts(num_tokens // _N, parts)
    rank = me.reshape(1).astype(jnp.int32)
    call = _fused_call(
        num_tokens,
        h,
        nh,
        shared_k,
        maxt,
        topk,
        float(routed_scale),
        ws.dtype,
        w.dtype,
        send_bufs(num_tokens, h, topk, num_experts, shared_k, shared_w.dtype, parts),
        tuple(tuple(int(v) for v in row) for row in np.asarray(tab)),
        interpret,
    )
    return call(
        tiles,
        counts,
        valid_rows,
        rank,
        layer.reshape(1).astype(jnp.int32),
        rows,
        w,
        x,
        shared_act.astype(BF16),
        ws,
        shared_scale,
    )[0]
