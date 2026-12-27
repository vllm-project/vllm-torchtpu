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
"""Row reduce-scatter of a large bf16 [T, H] over the 8 TensorCores of a
tpu7x 2x2x1 with an int8 payload on the chip-to-chip links: rank r gets the
sum of rows [r T/8, (r + 1) T/8) of every rank's x.

The reduce-scatter half of qar_all_reduce.py, with rows as the scattered
dimension. A bf16 reduce-scatter of this size is bound by the ICI links, so
its time is its bytes; this one sends half of them:

1. d2d, bf16: each core sends its sibling core the row chunks owned by the
   ranks with the sibling's core index (4 of the 8), on the on-package link;
   the pair's sum is formed in f32 when it is used.
2. ICI ring reduce-scatter, int8: the cores with the same core index on the 4
   chips form a ring (x, y, x, y links). Every chunk's columns split into a
   clockwise and a counter-clockwise half, so both of a chip's links carry
   traffic. Each of 3 ring steps sends int8 with one absmax scale per
   (32 rows, lane), rounded to bf16 and sent two to a 32-bit word (1/16 of
   the int8 bytes, against 1/8 for f32); the receiver dequantizes, adds its
   own f32 pair partial and requantizes. After the third step each rank adds its own partial to
   what it received (in f32) and writes its bf16 rows: no all-gather.

One fused Pallas call. The rows of each chunk split into two halves that run
the same steps interleaved, so one half's remote DMA is in flight while the
other half's dequantize / add / quantize (an emit_pipeline over 256-row tiles)
runs. Every ring step has its own receive buffer, so no credits are needed.
The d2d leg is copied per (chunk slot, column half), in the order the ring
steps read it, one (step, part) group in flight at a time: the ring's first
send waits for one group, not the whole leg. The first unit (step 0, part 0)
and the last part's steps 2 and 3 run per column tile, which shortens the
ring's fill and its tail.
Error: ~0.5% rel L2 per call against an f64 sum (bf16: ~0.2%); the bf16
scales add ~1% of that (0.759% -> 0.765% on the tests' heavy-tailed rows).

payload="e4m3": the ring steps send float8_e4m3fn with one absmax / 448
scale per (32 rows, lane), the scale rounded to bf16 and packed as for int8
(same bytes, same steps; partial sums stay in f32). A floating-point
payload with 3 mantissa bits: ~2.9% rel L2 per call, against ~0.8% for
int8. Not an integer reduce-scatter.
"""

import functools
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.collectives import qar_all_reduce as qar

BF16, F32, I8, U32 = jnp.bfloat16, jnp.float32, jnp.int8, jnp.uint32
E4M3 = jnp.float8_e4m3fn
E4M3_MAX = 448.0
PAYLOADS = ("int8", "e4m3")
COLLECTIVE_ID = qar.COLLECTIVE_ID
QROWS = qar.QROWS
TILE = 256  # rows per pipeline tile (8 f32 scale rows)
_MESH = pl.DeviceIdType.MESH
_N = 8
# Rows of the layout table: qar's five, then OWNER[pos * 2 + core] = the mesh
# index of the core `core` on the chip at ring position `pos`.
SIB, CW_NEXT, CW_PREV, POS, CORE, OWNER = range(6)
# The d2d leg's 4 chunk slots, in the order the ring needs them: chunk
# pos + _REL[s] (ring positions mod 4) of the receiver's core index.
_REL = (-1, 1, 2, 0)
# Slot of the own-partial chunk used at ring step i (3 = the final add):
# clockwise uses chunk pos - 1 - i, counter-clockwise pos + 1 + i.
_CW_SLOT = (0, 2, 1, 3)
_CC_SLOT = (1, 2, 0, 3)


def layout_table(devices: Sequence) -> np.ndarray:
    """int32 [6, 8]: qar_all_reduce.layout_table plus the OWNER row."""
    tab = qar.layout_table(devices)
    own = np.zeros((1, _N), np.int32)
    for i in range(_N):
        own[0, tab[POS, i] * 2 + tab[CORE, i]] = i
    return np.concatenate([tab, own]).astype(np.int32)


def chunk_rows(rows: int) -> int:
    """Rows per rank chunk the kernel runs on (padded to whole tiles)."""
    cr = rows // _N
    return -(-cr // TILE) * TILE


def col_block(w: int) -> int:
    """Pipeline tile width (lanes) for a direction's column half of w: a
    multiple of 256, so a tile's scales pack into whole 128-lane words."""
    for wb in (768, 512, 256):
        if w % wb == 0:
            return wb
    raise ValueError(f"column half {w} is not a multiple of 256")


_HI = np.uint32(0xFFFF0000)
# Adding it to |y| <= 127 rounds y to an integer, ties to even (f32 addition
# rounds to nearest even), and leaves that integer in the low mantissa bits.
_RNE = np.float32(1.5 * 2**23)


def quantize(a: jax.Array, rows: int = QROWS) -> tuple[jax.Array, jax.Array]:
    """f32 [T, W] -> int8 [T, W], scales [T / rows, W]: absmax / 127 rounded
    to the nearest bf16 (kept in f32), so the receiver's dequantize is exact.
    q is round-half-even(clip(a / s)), rounded by one add (_RNE) and taken
    from the int32 bits, not by round, truncate and convert."""
    t, w = a.shape
    b = a.reshape(t // rows, rows, w)
    s = jnp.max(jnp.abs(b), axis=1) / 127.0
    s = jnp.where(s == 0, 1.0, s)
    u = lax.bitcast_convert_type(s, U32)
    u = (u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) & _HI
    s = lax.bitcast_convert_type(u, F32)
    y = jnp.clip(b / s[:, None, :], -127.0, 127.0) + _RNE
    q = lax.bitcast_convert_type(y, jnp.int32).astype(I8)
    return q.reshape(t, w), s


def _bf16_round(s: jax.Array) -> jax.Array:
    """f32 -> the nearest bf16 value (ties to even), kept in f32."""
    u = lax.bitcast_convert_type(s, U32)
    u = (u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) & _HI
    return lax.bitcast_convert_type(u, F32)


def quantize_e4m3(a: jax.Array, rows: int = QROWS) -> tuple[jax.Array, jax.Array]:
    """f32 [T, W] -> e4m3 [T, W], scales [T / rows, W]: absmax / 448 rounded
    to the nearest bf16 (kept in f32, packed like the int8 scales), q =
    e4m3(clip(a / s, +-448)) (the clip covers a scale rounded down)."""
    t, w = a.shape
    b = a.reshape(t // rows, rows, w)
    s = jnp.max(jnp.abs(b), axis=1) / E4M3_MAX
    s = jnp.where(s == 0, 1.0, s)
    s = _bf16_round(s)
    q = jnp.clip(b / s[:, None, :], -E4M3_MAX, E4M3_MAX).astype(E4M3)
    return q.reshape(t, w), s


def _quantizer(payload: str):
    """The quantize function and wire dtype of a ring payload."""
    if payload == "int8":
        return quantize, I8
    if payload == "e4m3":
        return quantize_e4m3, E4M3
    raise ValueError(f"qar_reduce_scatter payload {payload!r} not in {PAYLOADS}")


def dequantize(q: jax.Array, s: jax.Array, rows: int = QROWS) -> jax.Array:
    t, w = q.shape
    return (q.reshape(t // rows, rows, w).astype(F32) * s[:, None, :]).reshape(t, w)


def _pack(s: jax.Array) -> jax.Array:
    """bf16-valued f32 [r, w] -> u32 [r, w / 2]: lane k holds lane k's bf16
    bits high and lane k + w / 2's low."""
    hw = s.shape[1] // 2
    u = lax.bitcast_convert_type(s, U32)
    return (u[:, :hw] & _HI) | (u[:, hw:] >> np.uint32(16))


def _unpack(p: jax.Array) -> jax.Array:
    return jnp.concatenate([lax.bitcast_convert_type(p & _HI, F32),
                            lax.bitcast_convert_type(p << np.uint32(16), F32)], axis=1)


def _quant_tile(a, payload: str = "int8"):
    q, s = _quantizer(payload)[0](a)
    return q, _pack(s)


def _step_body(with_prev: bool, final: bool, payload: str = "int8"):
    _quantizer(payload)

    def body(*refs):
        x_cw, r_cw, x_cc, r_cc = refs[:4]
        rest = refs[4:]
        a_cw = x_cw[...].astype(F32) + r_cw[...].astype(F32)
        a_cc = x_cc[...].astype(F32) + r_cc[...].astype(F32)
        if with_prev:
            pq_cw, ps_cw, pq_cc, ps_cc = rest[:4]
            rest = rest[4:]
            a_cw = a_cw + qar._deq_tile(pq_cw[...], _unpack(ps_cw[...]))
            a_cc = a_cc + qar._deq_tile(pq_cc[...], _unpack(ps_cc[...]))
        if final:
            o_cw, o_cc = rest
            o_cw[...] = a_cw.astype(o_cw.dtype)
            o_cc[...] = a_cc.astype(o_cc.dtype)
        else:
            q_cw, s_cw, q_cc, s_cc = rest
            q_cw[...], s_cw[...] = _quant_tile(a_cw, payload)
            q_cc[...], s_cc[...] = _quant_tile(a_cc, payload)

    return body


@functools.cache
def _fused_call(cr: int, h: int, nh: int, interpret=None, payload: str = "int8"):
    """x [8 cr, h] bf16 -> this rank's reduced chunk [cr, h] (first output);
    the ring steps send `payload` (PAYLOADS)."""
    wire = _quantizer(payload)[1]
    if h % (2 * 256):
        raise ValueError(f"hidden {h} must split into 2 halves of 256-lane tiles")
    if cr % (nh * TILE):
        raise ValueError(f"chunk rows {cr} must be a multiple of {nh} x {TILE}")
    w = h // 2
    wb = col_block(w)
    nc = w // wb  # column tiles per direction
    th = cr // nh  # rows per half
    nt = th // TILE  # row tiles per half
    ct = cr // TILE  # row tiles per chunk
    sr = TILE // QROWS
    sw = wb // 2  # packed scale lanes per column tile
    nbuf = 3 * 2 * nh  # (step, direction, half)
    # Units (ring step, part) in program order; each runs as column pieces
    # (first tile, tiles): one per column tile for the units that bound the
    # ring's fill and tail, else one piece of all tiles.
    units = [(i, hf) for i in range(4) for hf in range(nh)]
    split = {(0, 0), (2, nh - 1), (3, nh - 1)}

    def pieces(u):
        return [(c, 1) for c in range(nc)] if u in split else [(0, nc)]

    # One d2d copy per (unit, piece, direction) and one ring copy pair per
    # (unit, piece, direction) of steps 0-2, each with its own semaphores.
    d2d_keys = [(u, p, d) for u in units for p in pieces(u) for d in range(2)]
    ring_keys = [(u, p, d) for u in units if u[0] < 3 for p in pieces(u) for d in range(2)]
    d2d_idx = {k: n for n, k in enumerate(d2d_keys)}
    ring_idx = {k: n for n, k in enumerate(ring_keys)}

    def slot(i, d, hf):
        return (i * 2 + d) * nh + hf

    def kernel(rank_ref, tab_ref, x_ref, out, recv, sq, ss, rq, rs,
               d2d_send, d2d_recv, rs_send, rs_recv):
        me = rank_ref[0]
        core = tab_ref[CORE, me]
        pos = tab_ref[POS, me]
        sib = tab_ref[SIB, me]
        peer = (tab_ref[CW_NEXT, me], tab_ref[CW_PREV, me])
        barrier = pltpu.get_barrier_semaphore()
        for dv in range(_N):
            pl.semaphore_signal(barrier, 1, device_id=(dv,), device_id_type=_MESH)
        pl.semaphore_wait(barrier, _N)

        def owner(k, c):
            return tab_ref[OWNER, lax.rem(k + 8, 4) * 2 + c]

        def remote(src, dst, ssem, rsem, dev):
            return pltpu.make_async_remote_copy(src, dst, ssem, rsem, device_id=(dev,),
                                                device_id_type=_MESH)

        # 1. d2d: the sibling's partial of the slot and column half a ring
        # step reads (direction d: clockwise half 0, counter-clockwise half 1).
        def d2d(key):
            (i, hf), (c0, nb), d = key
            s = (_CW_SLOT, _CC_SLOT)[d][i]
            src = owner(pos + _REL[s], 1 - core) * cr + hf * th
            cols = pl.ds(d * w + c0 * wb, nb * wb)
            n = d2d_idx[key]
            return remote(x_ref.at[pl.ds(pl.multiple_of(src, TILE), th), cols],
                          recv.at[pl.ds(s * cr + hf * th, th), cols],
                          d2d_send.at[n], d2d_recv.at[n], sib)

        d2ds = [d2d(k) for k in d2d_keys]
        sends = list(d2ds)
        for c in d2ds[:2]:
            c.start()

        def tile(rb, cb):
            return pl.BlockSpec((TILE, wb), lambda r, c: (rb + r, cb + c))

        def qspec(j, c0):
            return pl.BlockSpec((TILE, wb), lambda r, c: (j * nt + r, c0 + c))

        def sspec(j, c0):
            return pl.BlockSpec((sr, sw), lambda r, c: (j * nt + r, c0 + c))

        ring, waited = {}, set()
        # 2. ring reduce-scatter, interleaved over the halves.
        for i, hf in units:
            for c0, nb in pieces((i, hf)):
                n = d2d_idx[((i, hf), (c0, nb), 0)]
                for c in d2ds[n:n + 2]:
                    c.wait_recv()
                for c in d2ds[n + 2:n + 4]:  # the next group behind this one
                    c.start()
                if i > 0:  # the previous step's copies of these columns
                    for pc0, pnb in pieces((i - 1, hf)):
                        k = ((i - 1, hf), (pc0, pnb))
                        if pc0 < c0 + nb and c0 < pc0 + pnb and k not in waited:
                            waited.add(k)
                            for d in range(2):
                                for c in ring[k + (d,)]:
                                    c.wait_recv()
                xb_cw = owner(pos - 1 - i, core) * ct + hf * nt
                xb_cc = owner(pos + 1 + i, core) * ct + hf * nt
                in_specs = [tile(xb_cw, c0), tile(_CW_SLOT[i] * ct + hf * nt, c0),
                            tile(xb_cc, nc + c0), tile(_CC_SLOT[i] * ct + hf * nt, nc + c0)]
                args = [x_ref, recv, x_ref, recv]
                if i > 0:
                    for d in range(2):
                        j = slot(i - 1, d, hf)
                        in_specs += [qspec(j, c0), sspec(j, c0)]
                        args += [rq, rs]
                if i < 3:
                    out_specs, outs = [], []
                    for d in range(2):
                        j = slot(i, d, hf)
                        out_specs += [qspec(j, c0), sspec(j, c0)]
                        outs += [sq, ss]
                else:
                    out_specs = [tile(hf * nt, c0), tile(hf * nt, nc + c0)]
                    outs = [out, out]
                pltpu.emit_pipeline(_step_body(i > 0, i == 3, payload), grid=(nt, nb),
                                    in_specs=in_specs, out_specs=out_specs)(*args, *outs)
                if i < 3:
                    for d in range(2):
                        j = slot(i, d, hf)
                        m = ring_idx[((i, hf), (c0, nb), d)]
                        qs = (pl.ds(j * th, th), pl.ds(c0 * wb, nb * wb))
                        ssl = (pl.ds(j * (th // QROWS), th // QROWS), pl.ds(c0 * sw, nb * sw))
                        pair = (remote(sq.at[qs], rq.at[qs], rs_send.at[2 * m],
                                       rs_recv.at[2 * m], peer[d]),
                                remote(ss.at[ssl], rs.at[ssl], rs_send.at[2 * m + 1],
                                       rs_recv.at[2 * m + 1], peer[d]))
                        for c in pair:
                            c.start()
                        ring[((i, hf), (c0, nb), d)] = pair
                        sends += list(pair)
        for c in sends:
            c.wait_send()

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    outs = (
        jax.ShapeDtypeStruct((cr, h), BF16),                     # out
        jax.ShapeDtypeStruct((4 * cr, h), BF16),                 # recv (d2d)
        jax.ShapeDtypeStruct((nbuf * th, w), wire),              # sq
        jax.ShapeDtypeStruct((nbuf * th // QROWS, w // 2), U32),  # ss (packed)
        jax.ShapeDtypeStruct((nbuf * th, w), wire),              # rq
        jax.ShapeDtypeStruct((nbuf * th // QROWS, w // 2), U32),  # rs (packed)
    )
    kw = {} if interpret is None else dict(interpret=interpret)
    return pl.pallas_call(
        kernel,
        out_shape=outs,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[hbm],
            out_specs=[hbm] * len(outs),
            scratch_shapes=[
                pltpu.SemaphoreType.DMA((len(d2d_keys),)),
                pltpu.SemaphoreType.DMA((len(d2d_keys),)),
                pltpu.SemaphoreType.DMA((2 * len(ring_keys),)),
                pltpu.SemaphoreType.DMA((2 * len(ring_keys),)),
            ],
        ),
        # No has_side_effects: under the serving shard_map (torch_tpu jax_op)
        # the SPMD partitioner refuses a side-effecting custom call without a
        # sharding; the used output keeps the call alive (as qar_all_reduce).
        compiler_params=pltpu.CompilerParams(collective_id=COLLECTIVE_ID),
        name=f"qrs_fused-cr_{cr}-h_{h}-nh_{nh}" + ("" if payload == "int8" else f"-{payload}"),
        **kw,
    )


def _pad_chunks(x: jax.Array, cr: int, crp: int) -> jax.Array:
    if crp == cr:
        return x
    h = x.shape[1]
    return jnp.pad(x.reshape(_N, cr, h), ((0, 0), (0, crp - cr), (0, 0))).reshape(_N * crp, h)


def halves(crp: int, want: int = 2) -> int:
    """Row parts the fused call interleaves for a padded chunk of crp rows:
    `want` (1, 2 or 4) if the chunk splits into that many whole tiles, else
    the most of 2, 1 that do. More parts overlap more of each part's compute
    with the other parts' transfers; the per-row math is the same."""
    if want not in (1, 2, 4):
        raise ValueError(f"halves {want} must be 1, 2 or 4")
    for nh in (want, 2, 1):
        if nh <= want and crp % (nh * TILE) == 0:
            return nh
    return 1


def reduce_scatter(x: jax.Array, me: jax.Array, tab: np.ndarray, interpret=None,
                   parts: int = 2, payload: str = "int8") -> jax.Array:
    """Row reduce-scatter (TPU; `interpret` for CPU tests): bf16 x [rows, h]
    per rank -> rank me's chunk [rows / 8, h] of the sum. Call under
    shard_map over the 1-D mesh whose order `tab` (layout_table) describes.
    `parts`: row parts interleaved per chunk (`halves`); same bits for any.
    `payload`: the ring steps' wire format, "int8" or "e4m3" (PAYLOADS)."""
    _quantizer(payload)
    rows, h = x.shape
    if rows % _N:
        raise ValueError(f"rows {rows} must be a multiple of {_N}")
    cr = rows // _N
    crp = chunk_rows(rows)
    nh = halves(crp, parts)
    x = _pad_chunks(x.astype(BF16), cr, crp)
    rank = me.reshape(1).astype(jnp.int32)
    out = _fused_call(crp, h, nh, interpret, payload)(rank, jnp.asarray(tab), x)[0]
    return out[:cr]


def reduce_scatter_ref(
    x: jax.Array, me: jax.Array, tab: np.ndarray, exchange, scale_rows: int = QROWS,
    payload: str = "int8",
) -> jax.Array:
    """The same steps and rounding over `exchange` (qar.ppermute_exchange on
    CPU), with one ring scale per (scale_rows rows, lane): the reference for
    the fused call (and for combine_reduce_scatter at its SCALE_ROWS).
    `payload`: as `reduce_scatter`."""
    quant = _quantizer(payload)[0]
    rows, h = x.shape
    cr = rows // _N
    crp = chunk_rows(rows)
    w = h // 2
    xr = _pad_chunks(x.astype(BF16), cr, crp).reshape(_N, crp, h)
    tab_j = jnp.asarray(tab)
    me = me.reshape(()).astype(jnp.int32)
    core, pos = tab_j[CORE, me], tab_j[POS, me]

    def owner(k, c):
        return tab_j[OWNER, ((k + 8) % 4) * 2 + c]

    recv = exchange([xr[owner(pos + _REL[s], 1 - core)] for s in range(4)], [SIB] * 4)
    prev = None
    for i in range(4):
        x_cw = xr[owner(pos - 1 - i, core)][:, :w]
        x_cc = xr[owner(pos + 1 + i, core)][:, w:]
        a_cw = x_cw.astype(F32) + recv[_CW_SLOT[i]][:, :w].astype(F32)
        a_cc = x_cc.astype(F32) + recv[_CC_SLOT[i]][:, w:].astype(F32)
        if prev is not None:
            a_cw = a_cw + dequantize(prev[0], prev[1], scale_rows)
            a_cc = a_cc + dequantize(prev[2], prev[3], scale_rows)
        if i == 3:
            return jnp.concatenate([a_cw, a_cc], axis=1).astype(BF16)[:cr]
        q_cw, s_cw = quant(a_cw, scale_rows)
        q_cc, s_cc = quant(a_cc, scale_rows)
        prev = exchange([q_cw, s_cw, q_cc, s_cc], [CW_NEXT, CW_NEXT, CW_PREV, CW_PREV])
