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
this core's rows of the current one. A sibling item goes from the staging
buffer straight to the sibling's d2d receive rows (the d2d leg of
qar_reduce_scatter, one item at a time); this core's own rows of a ring unit
stay in VMEM (two units deep). The combine output never goes to HBM.

The ring step of a unit runs one (256-row, up to 1536-lane) tile per grid
step, beside the next unit's combine items: each step starts the local copies of
the next tile's HBM inputs (the sibling's pair partial, the previous step's
int8 and scales), dequantizes, adds and requantizes its own tile and sends it
to the ring neighbour straight from VMEM, then runs its combine item while the
copies land. So the ring's copies hide under the combine's MXU work instead of
blocking the TensorCore between items, and each send leaves a combine
earlier. Every element's arithmetic is the two kernels' (same combine
roundings, same ring order), except that the ring's
int8 carries one scale per SCALE_ROWS rows instead of qar_reduce_scatter's 32:
qrs.reduce_scatter_ref(..., scale_rows=SCALE_ROWS) is its exact reference.

The ring payload (`wire`, WIRES) is int8 or e4m3: the same bytes and scales,
e4m3 rounding each value to 3 mantissa bits relative to itself instead of to
1/127 of its block's absmax (qrs.quantize).
"""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.collectives import qar_reduce_scatter as qrs
from vllm_torchtpu.kernels.megablox import tc_combine as tc

BF16, F32 = jnp.bfloat16, jnp.float32
TB = tc.TOKEN_BLOCK
_N = 8
_MESH = pl.DeviceIdType.MESH
_TILE_ROWS = tc.TILE_ROWS
_CHUNK_ROWS = 256
# weights_of builds the one-hot in bf16, exact for row offsets up to 256.
assert _CHUNK_ROWS <= 256
_TILES_PER_CHUNK = _CHUNK_ROWS // _TILE_ROWS
_N_CHUNK = 256  # output columns per MXU product / store
_FUSED_MAX_CHUNKS = 2
# Row windows per item whose DMAs start straight-line (more take a loop).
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
# Rows per ring scale. The ring's link time follows its bytes, and 64-row
# scales are 1/32 of the int8 bytes instead of 1/16: 252.4 -> 246.9 us at
# T=8192 (H=6144, 8 TensorCores); rel L2 against an f64 sum 0.685% -> 0.755%.
SCALE_ROWS = 64
WIRES = tuple(qrs.WIRE_DTYPES)
# A tile's bf16 scales, packed two to a u32 word with the lane halves stacked
# on rows, fill one 8-row u32 tile: [_SCALE_TILE_ROWS, ring_cols / 4].
_SCALE_TILE_ROWS = 2 * qrs.TILE // SCALE_ROWS
assert _SCALE_TILE_ROWS == 8


def _quant_tile(a: jax.Array, wire: str) -> tuple[jax.Array, jax.Array]:
    """f32 [TILE, wb] -> 8-bit [TILE, wb], u32 [8, wb / 4] packed scales."""
    q, sc = qrs.quantize(a, SCALE_ROWS, wire)
    pk = qrs._pack(sc)  # [TILE / SCALE_ROWS, wb / 2]
    hw = pk.shape[1] // 2
    return q, jnp.concatenate([pk[:, :hw], pk[:, hw:]], axis=0)


def _deq_tile(q: jax.Array, pk: jax.Array) -> jax.Array:
    g = pk.shape[0] // 2
    return qrs.dequantize(
        q, qrs._unpack(jnp.concatenate([pk[:g], pk[g:]], axis=1)), SCALE_ROWS
    )


def ring_cols(w: int) -> int:
    """Ring tile width (lanes) for a column half of w."""
    return _RING_COLS if w % _RING_COLS == 0 else qrs.col_block(w)


def row_parts(cr: int, want: int) -> int:
    """Row parts of a chunk of cr rows: `want` if it splits the chunk into
    whole ring tiles, else the first of 2, 3, 1 that does."""
    if want < 1:
        raise ValueError(f"row parts {want} must be at least 1")
    for nh in (want, 2, 3, 1):
        if cr % (nh * qrs.TILE) == 0:
            return nh
    raise ValueError(f"chunk rows {cr} are not whole {qrs.TILE}-row tiles")


# Routed rows load as _TILE_ROWS-row windows that start on any _WINDOW_ALIGN-row
# boundary (the HBM tile of bf16 rows), so a token block's rows of one expert
# take fewer windows than with _TILE_ROWS-aligned tiles: fewer rows to load and
# contract.
_WINDOW_ALIGN = 8


def window_plan(pos, valid, group_sizes, num_tokens: int, topk: int, x_rows: int):
    """tc._plan with windows: per block, the x windows to load (their first
    row / _WINDOW_ALIGN, in buffer order) and their count, and each route's
    row in the block's buffer (-1: not a local route). x_rows: x's rows, a
    multiple of _TILE_ROWS (no window reads past them)."""
    num_experts = group_sizes.shape[0]
    nb = num_tokens // TB
    ends = jnp.cumsum(group_sizes)
    expert = jnp.sum(pos[:, None] >= ends[None, :], axis=1, dtype=jnp.int32)
    valid = valid & (expert < num_experts)
    eid = jnp.arange(num_experts, dtype=jnp.int32)
    hit = valid[:, None] & (expert[:, None] == eid[None, :])
    hit = hit.reshape(nb, TB * topk, num_experts)
    pos_b = pos.reshape(nb, TB * topk, 1)
    lo = jnp.min(jnp.where(hit, pos_b, jnp.int32(2**30)), axis=1)  # [nb, E]
    hi = jnp.max(jnp.where(hit, pos_b + 1, 0), axis=1)
    present = hi > 0
    first = lo // _WINDOW_ALIGN
    nwin = jnp.where(present, -(-(hi - first * _WINDOW_ALIGN) // _TILE_ROWS), 0)
    # A run that ends near x's last row starts its windows early enough that
    # the last one ends at x_rows (a multiple of _TILE_ROWS, so nwin holds).
    first = jnp.where(
        present, jnp.minimum(first, (x_rows - _TILE_ROWS * nwin) // _WINDOW_ALIGN), 0
    )
    win_end = jnp.cumsum(nwin, axis=1)
    win_off = win_end - nwin
    total = win_end[:, -1]
    maxt = tc.max_tiles(TB, topk, num_experts)
    slot = jnp.arange(maxt, dtype=jnp.int32)
    slot_expert = jnp.minimum(
        jnp.sum(slot[None, :, None] >= win_end[:, None, :], axis=2, dtype=jnp.int32),
        num_experts - 1,
    )
    # One-hot contractions over the local experts: gathers on these small
    # axes lower to slow XLA gathers (as tc._plan).
    slot_hot = slot_expert[..., None] == eid  # [nb, maxt, E]

    def per_slot(v):
        return jnp.sum(jnp.where(slot_hot, v[:, None, :], 0), axis=2)

    step = _TILE_ROWS // _WINDOW_ALIGN
    windows = per_slot(first) + step * (slot[None, :] - per_slot(win_off))
    windows = jnp.where(slot[None, :] < total[:, None], windows, 0)
    shift = win_off * _TILE_ROWS - first * _WINDOW_ALIGN  # [nb, E]
    row = jnp.sum(jnp.where(hit, shift[:, None, :], 0), axis=2) + pos.reshape(nb, -1)
    row = jnp.where(valid.reshape(nb, -1), row, -1)
    return (
        windows.reshape(-1).astype(jnp.int32),
        total.astype(jnp.int32),
        row.reshape(nb, -1, 128).astype(jnp.int32),
    )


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
    tile = qrs.TILE * ring_cols(w)
    th = num_tokens // _N // nh
    return (
        2 * tiles * _TILE_ROWS * w * 2  # double-buffered routed row tiles
        + TB * w * 4  # f32 accumulator (blocks of > 2 chunks)
        + 2 * TB * w * 2  # output staging (ystage's first _OWN_SLOT0 slots)
        + shared_k * hidden * (3 if fp8 else 2)  # resident bf16 weight (+ fp8 stage)
        + 2 * TB * shared_k * 2  # activation blocks
        + 2 * 2 * th * w * 2  # own rows of two ring units (ystage's other slots)
        + 2 * 2 * tile * (2 + 1)  # ring tile inputs: bf16 partials, 8-bit previous
        + (nob * 2 + 2 * 2 * 2) * tile  # 8-bit sends, bf16 final rows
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
    """Shapes the fused call takes: tc_combine_shared's at `padded_tokens`
    (each rank's chunk in whole ring tiles, at most 1.5x the step), and its
    VMEM at `parts` row parts (`_vmem_bytes`: one column half of the tiles,
    where tc_combine_shared's budget prices the full width)."""
    if num_tokens % _N or 2 * padded_tokens(num_tokens) > 3 * num_tokens:
        return False
    num_tokens = padded_tokens(num_tokens)
    if not tc.shapes_supported(num_tokens, hidden, topk, num_experts, dtype):
        return False
    if shared_k % 128 or hidden % (2 * 256):
        return False
    w = hidden // 2
    if w // ring_cols(w) > 4:  # at most one ring tile per grid step (tile_steps)
        return False
    return (
        send_bufs(num_tokens, hidden, topk, num_experts, shared_k, weight_dtype, parts)
        > 0
    )


def padded_tokens(num_tokens: int) -> int:
    """Tokens the fused call runs for a step of num_tokens: each rank's
    chunk of num_tokens / 8 rows rounded up to whole token blocks (one ring
    tile each). The pad rows route nowhere and reduce to zeros."""
    return _N * (-(-(num_tokens // _N) // TB) * TB)


def _pad_chunks(a: jax.Array, num_tokens: int, per_token: int) -> jax.Array:
    """Token-major a ([num_tokens * per_token, ...]) with each rank's chunk
    zero-padded to padded_tokens(num_tokens) / 8 tokens."""
    cr, cp = num_tokens // _N, padded_tokens(num_tokens) // _N
    b = a.reshape((_N, cr * per_token) + a.shape[1:])
    pad = [(0, 0), (0, (cp - cr) * per_token)] + [(0, 0)] * (a.ndim - 1)
    return jnp.pad(b, pad).reshape((_N * cp * per_token,) + a.shape[1:])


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
    num_tokens = padded_tokens(num_tokens)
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
    static arguments): the mesh's qrs.layout_table rows, the row parts and
    the ring payload (WIRES)."""

    table: tuple[tuple[int, ...], ...]
    parts: int
    wire: str = "int8"

    @classmethod
    def of(cls, tab: np.ndarray, parts: int, wire: str = "int8") -> "RowScatter":
        if wire not in WIRES:
            raise ValueError(f"wire {wire!r} not in {WIRES}")
        return cls(tuple(tuple(int(v) for v in row) for row in tab), parts, wire)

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


def schedule(me: jax.Array, tab: np.ndarray, num_tokens: int, nh: int):
    """int32 [K] token block, [K] column half and [K] own-row block of each
    work item: an item of this core's own rows of a ring unit gives its block
    within the VMEM own-row buffer (two units deep), else -1."""
    cr = num_tokens // _N
    th = cr // nh
    bpp, bpc = th // TB, cr // TB
    _, order, _, _ = _items(nh, bpp)
    t = jnp.asarray(tab)
    me = me.reshape(()).astype(jnp.int32)
    pos, core = t[qrs.POS, me], t[qrs.CORE, me]
    blocks = []
    for rel, sib, hf, sub, _ in order:
        c = 1 - core if sib else core
        chunk = t[qrs.OWNER, lax.rem(pos + rel + 8, 4) * 2 + c]
        blocks.append(chunk * bpc + hf * (th // TB) + sub)
    half = np.array([it[4] for it in order], np.int32)
    own = np.array(
        [-1 if it[1] else (_unit_of(it, nh) % 2) * bpp + it[3] for it in order],
        np.int32,
    )
    return jnp.stack(blocks).astype(jnp.int32), jnp.asarray(half), jnp.asarray(own)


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
    x_rows: int,
    w_dt,
    nob: int,
    interpret=None,
    wire: str = "int8",
):
    rdt = qrs.WIRE_DTYPES[wire]
    cr = t // _N
    w = h // 2
    wb = ring_cols(w)
    nc = w // wb
    th = cr // nh
    bpp = th // TB
    nt = th // qrs.TILE
    assert nt == bpp
    sr = _SCALE_TILE_ROWS
    sw = wb // 4
    nbuf = 3 * 2 * nh
    units, order, _, _ = _items(nh, bpp)
    assert len(order) == 2 * (t // TB)
    K = len(order)
    NU = len(units)
    ntile = nt * nc
    G = NU * ntile  # ring tiles
    GS = 3 * nh * ntile  # tiles of steps 0-2 (they send)
    steps, KG = tile_steps(nh, bpp, nc)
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
        tstep_ref,
        sibrow_ref,
        sibidx_ref,
        row_ref,
        w_ref,
        x_hbm,
        act_ref,
        ws_hbm,
        wscale_ref,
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

        def remote(src, dst, ssem, rsem, dev):
            return pltpu.make_async_remote_copy(
                src, dst, ssem, rsem, device_id=(dev,), device_id_type=_MESH
            )

        def sib_copy(item, par):
            """Sibling item `item` from the staging buffer straight to the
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

        def ring_copies(g, d, i, hf, r, c):
            j = jslot(i, d, hf)
            m = (g * 2 + d) * 2
            ob = lax.rem(g, nob)
            qrows = pl.ds(pl.multiple_of(j * th + r * qrs.TILE, qrs.TILE), qrs.TILE)
            srows = pl.ds(pl.multiple_of((j * nt + r) * sr, sr), sr)
            return (
                remote(
                    obuf.at[ob, d],
                    rq.at[qrows, pl.ds(c * wb, wb)],
                    rs_send.at[m],
                    rs_recv.at[m],
                    peer[d],
                ),
                remote(
                    osc.at[ob, d],
                    rs.at[srows, pl.ds(c * sw, sw)],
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
                j = jslot(i - 1, d, hf)
                qrows = pl.ds(pl.multiple_of(j * th + r * qrs.TILE, qrs.TILE), qrs.TILE)
                srows = pl.ds(pl.multiple_of((j * nt + r) * sr, sr), sr)
                prev += [
                    pltpu.make_async_copy(
                        rq.at[qrows, pl.ds(c * wb, wb)], pq.at[sl, d], pf_sem.at[sl]
                    ),
                    pltpu.make_async_copy(
                        rs.at[srows, pl.ds(c * sw, sw)], ps.at[sl, d], pf_sem.at[sl]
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
                a = ystage[_OWN_SLOT0 + d * 2 * bpp + own, :, pl.ds(c * wb, wb)].astype(
                    F32
                ) + rbuf[sl, d].astype(F32)
                if with_prev:
                    a = a + _deq_tile(pq[sl, d], ps[sl, d])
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
                    q, s = _quant_tile(acc_of(d, with_prev), wire)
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
        def ws_copies():
            dst = ws_vmem if ws_stage is None else ws_stage
            return [
                pltpu.make_async_copy(
                    ws_hbm.at[:, pl.ds(d * w, w)], dst.at[d], ws_sem.at[d]
                )
                for d in range(2)
            ]

        @pl.when(k == 0)
        def _():
            for c in ws_copies():
                c.start()

        def tile_copy(item, i, parity):
            blk = sched_ref[item]
            t_ = tiles_ref[blk * maxt + i]
            cols = pl.ds(pl.multiple_of(half_ref[item] * w, 128), w)
            x0 = pl.multiple_of(t_ * _WINDOW_ALIGN, _WINDOW_ALIGN)
            return pltpu.make_async_copy(
                x_hbm.at[pl.ds(x0, _TILE_ROWS), cols],
                buf.at[
                    parity,
                    pl.ds(pl.multiple_of(i * _TILE_ROWS, _TILE_ROWS), _TILE_ROWS),
                ],
                sems.at[parity],
            )

        def issue(item):
            parity = item % 2
            count = count_ref[sched_ref[item]]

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
            # issue(item) for its first _ISSUE_UNROLL windows as straight-line
            # predicated starts whose SMEM reads all come first: in a loop, each
            # start's DMA descriptor stores order the next start's reads.
            nxt = jnp.minimum(item, K - 1)
            blk = sched_ref[nxt]
            count = jnp.where(item < K, count_ref[blk], 0)
            cols = pl.ds(pl.multiple_of(half_ref[nxt] * w, 128), w)
            par = item % 2
            firsts = [tiles_ref[blk * maxt + i] for i in range(_ISSUE_UNROLL)]
            for i, t_ in enumerate(firsts):

                @pl.when(i < count)
                def _(i=i, t_=t_):
                    x0 = pl.multiple_of(t_ * _WINDOW_ALIGN, _WINDOW_ALIGN)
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

        blk = sched_ref[kc]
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

            valid_rows = valid_rows_ref[0]

            def window_row(i):
                return tiles_ref[blk * maxt + jnp.maximum(i, 0)] * _WINDOW_ALIGN

            # The windows that reach past the GMM's written rows are a block's
            # last (window_plan's end clamp moves a start back by at most one
            # _WINDOW_ALIGN step, and only for runs that end at x's last row).
            def is_edge(i):
                return (i >= 0) & (window_row(i) + _TILE_ROWS > valid_rows)

            def mask_edge(i):
                start = pl.multiple_of(i * _TILE_ROWS, _TILE_ROWS)
                tile = buf[parity, pl.ds(start, _TILE_ROWS), :]
                row = lax.broadcasted_iota(jnp.int32, (_TILE_ROWS, 1), 0)
                buf[parity, pl.ds(start, _TILE_ROWS), :] = jnp.where(
                    row < valid_rows - window_row(i), tile, jnp.zeros_like(tile)
                )
                return i - 1

            lax.while_loop(is_edge, mask_edge, n - 1)

            @pl.when(k == 0)
            def _():
                for c in ws_copies():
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
                # bf16 weights build the one-hot in bf16, half the vregs of
                # f32: row offsets in [0, 256) are exact in bf16, the others
                # round to values outside it, and the weights are bf16 values.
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
                # routed_scale + bf16(act @ W) * w_scale).
                act = act_ref[...]
                for n0 in range(0, w, _N_CHUNK):
                    sl = slice(n0, n0 + _N_CHUNK)
                    s = jnp.dot(act, ws_vmem[d, :, sl], preferred_element_type=F32)
                    s = s.astype(BF16) * wscale_ref[d, :, sl]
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

    def blk_of(k, r):
        return r[5][jnp.minimum(k, K - 1)]

    in_specs = [
        pl.BlockSpec((None, groups, 128), lambda k, *r: (blk_of(k, r), 0, 0)),
        pl.BlockSpec((None, groups, 128), lambda k, *r: (blk_of(k, r), 0, 0)),
        pl.BlockSpec(memory_space=pl.ANY),
        pl.BlockSpec((TB, ks), lambda k, *r: (blk_of(k, r), 0)),
        pl.BlockSpec(memory_space=pl.ANY),
        pl.BlockSpec((2, 1, w), lambda k, *r: (0, 0, 0)),
    ]
    outs = (
        jax.ShapeDtypeStruct((cr, h), BF16),  # out
        jax.ShapeDtypeStruct((4 * cr, h), BF16),  # recv (d2d)
        jax.ShapeDtypeStruct((nbuf * th, w), rdt),  # rq
        jax.ShapeDtypeStruct((nbuf * nt * sr, w // 4), jnp.uint32),  # rs
    )
    scratch = [
        pltpu.VMEM((2, maxt * _TILE_ROWS, w), BF16),
        pltpu.VMEM((TB, w), F32),
        pltpu.SemaphoreType.DMA((2,)),
        # staging slots, then own rows of two ring units per column half
        pltpu.VMEM((_OWN_SLOT0 + 4 * bpp, TB, w), BF16),
        pltpu.VMEM((2, ks, w), BF16),
        pltpu.SemaphoreType.DMA((2,)),
    ]
    if convert_w:
        scratch.append(pltpu.VMEM((2, ks, w), w_dtype))
    scratch += [
        pltpu.SemaphoreType.DMA((n_sib,)),
        pltpu.SemaphoreType.DMA((n_sib,)),
        pltpu.SemaphoreType.DMA((4 * G,)),
        pltpu.SemaphoreType.DMA((4 * G,)),
        pltpu.VMEM((2, 2, qrs.TILE, wb), BF16),  # rbuf: sibling partial tiles
        pltpu.VMEM((2, 2, qrs.TILE, wb), rdt),  # pq
        pltpu.VMEM((2, 2, sr, sw), jnp.uint32),  # ps
        pltpu.SemaphoreType.DMA((2,)),  # pf_sem
        pltpu.VMEM((nob, 2, qrs.TILE, wb), rdt),  # obuf
        pltpu.VMEM((nob, 2, sr, sw), jnp.uint32),  # osc
        pltpu.VMEM((2, 2, qrs.TILE, wb), BF16),  # fbuf: final rows
        pltpu.SemaphoreType.DMA((2,)),  # fsem
    ]
    kw = {} if interpret is None else dict(interpret=interpret)
    call = pl.pallas_call(
        kernel,
        out_shape=outs,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=11,
            grid=(KG,),
            in_specs=in_specs,
            out_specs=[hbm] * len(outs),
            scratch_shapes=scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
            collective_id=qrs.COLLECTIVE_ID,
        ),
        name=f"combine_rs-t_{t}-h_{h}-nh_{nh}" + ("" if wire == "int8" else f"-{wire}"),
        **kw,
    )

    def run(*args):
        return call(
            *args[:8],
            jnp.asarray(tstep),
            jnp.asarray(sibrow),
            jnp.asarray(sibidx),
            *args[8:],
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
    interpret=None,
    wire: str = "int8",
) -> jax.Array:
    """qrs.reduce_scatter(tc_combine_shared(x, ..., fallback=False), me, tab,
    parts=parts) in one call: rank me's [T / 8, H] rows of the sum over ranks
    of each rank's combine + shared down projection. Call under shard_map
    over the 1-D mesh `tab` (qrs.layout_table) describes; `supported` must
    hold. The routes come from a stable sort by expert (no gather fallback).
    `wire`: the ring's payload (WIRES). A step whose T / 8 rows are not whole
    token blocks runs at `padded_tokens`, each rank's chunk padded with
    tokens that route nowhere."""
    num_tokens = pos.shape[0] // topk
    h = x.shape[1]
    num_experts = group_sizes.shape[0]
    if not supported(
        num_tokens,
        h,
        topk,
        num_experts,
        x.dtype,
        shared_act.shape[1],
        shared_w.dtype,
        parts,
    ):
        raise ValueError(
            f"combine_reduce_scatter does not take T={num_tokens}, H={h}, "
            f"topk={topk}, E={num_experts}, Ks={shared_act.shape[1]}"
        )
    rows_out = num_tokens // _N
    if padded_tokens(num_tokens) != num_tokens:
        pos = _pad_chunks(pos, num_tokens, topk)
        weights = _pad_chunks(weights, num_tokens, topk)
        valid = _pad_chunks(valid, num_tokens, topk)
        shared_act = _pad_chunks(shared_act, num_tokens, 1)
        num_tokens = padded_tokens(num_tokens)
    nb = num_tokens // TB
    maxt = tc.max_tiles(TB, topk, num_experts)
    if x.shape[0] % _TILE_ROWS:
        x = jnp.pad(x, ((0, _TILE_ROWS - x.shape[0] % _TILE_ROWS), (0, 0)))
    tiles, counts, rows = window_plan(
        pos.astype(jnp.int32), valid, group_sizes, num_tokens, topk, x.shape[0]
    )
    valid_rows = jnp.sum(group_sizes, dtype=jnp.int32)[None]
    w = weights.reshape(nb, -1, 128)
    if w.dtype != BF16:
        w = w.astype(F32)
    ws = shared_w if shared_w.dtype in _FP8_WEIGHTS else shared_w.astype(BF16)
    wscale = shared_scale.astype(BF16).reshape(2, 1, h // 2)
    nh = row_parts(num_tokens // _N, parts)
    sched, half, own = schedule(me, tab, num_tokens, nh)
    rank = me.reshape(1).astype(jnp.int32)
    call = _fused_call(
        num_tokens,
        h,
        nh,
        shared_act.shape[1],
        maxt,
        topk,
        float(routed_scale),
        ws.dtype,
        x.shape[0],
        w.dtype,
        send_bufs(
            num_tokens, h, topk, num_experts, shared_act.shape[1], shared_w.dtype, parts
        ),
        interpret,
        wire,
    )
    return call(
        tiles,
        counts,
        valid_rows,
        rank,
        jnp.asarray(tab),
        sched,
        half,
        own,
        rows,
        w,
        x,
        shared_act.astype(BF16),
        ws,
        wscale,
    )[0][:rows_out]
