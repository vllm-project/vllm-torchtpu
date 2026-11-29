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
"""MoE routing in one TensorCore kernel (Pallas): router dot, softmax, top-k and every
per-pair position the dispatch and combine need, before the routing exchange.

A token's picks map to distinct slots (slot_of is injective per source), so a pair's
rank among this shard's pairs on its slot, in (token, pick) order, is the exclusive
prefix count of the token-by-expert pick matrix down the tokens, read at its expert.
Sorted-list place, arrival row and arrival mirror element are that rank plus per-slot
tables of this shard's own counts; only the mirror element also needs other shards'
counts (mirror_positions, after the exchange).
Picks match the baseline select on scores, except that a NaN row picks experts 0..topk-1
(the baseline picks expert 0 topk times; such a chunk is poisoned anyway).
"""

from __future__ import annotations

import functools
from typing import NamedTuple, cast

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from q38jax.baseline_kernels.moe.host import interpret_params
from q38jax.layout import DIAG_XOR

LANES = 128
ROWS = 256  # tokens per block
NEG = -3.0e38  # the baseline select's NaN score
INT_MIN = -(2**31)
HI = -65536  # 0xFFFF0000
_NT = (((1,), (1,)), ((), ()))
# Output lanes of the i32 result: (sorted-list place, arrival row, mirror element -
# other shards' part, slot) of pick j at lane 10 * field + j (topk <= 10).
SORT, POS, MIRROR, SLOT = 0, 1, 2, 3
FIELD = 10
OUT_LANES = 4 * FIELD


class Route(NamedTuple):
    """route_tokens' outputs, token-major [t, ...]."""

    weights: (
        jax.Array
    )  # f32 [t, 16]: router scores of the picks (lanes < topk), lane topk: 1 if
    # the row routes (finite scores), else 0
    pairs: jax.Array  # i32 [t, OUT_LANES]: the FIELD-lane fields above
    counts: jax.Array  # i32 [1, slots]: this shard's pairs per slot


def _orderable(v: jax.Array) -> jax.Array:
    """bf16-valued f32 -> i32 whose order is the value's (high 16 bits; -0 as +0)."""
    b = lax.bitcast_convert_type(v + 0.0, jnp.int32)
    return jnp.where(b < 0, b ^ 0x7FFFFFFF, b) & HI


def _value(k: jax.Array) -> jax.Array:
    """Inverse of _orderable."""
    return lax.bitcast_convert_type(
        jnp.where(k < 0, (k | 0xFFFF) ^ 0x7FFFFFFF, k), jnp.float32
    )


def slot_of(
    e: jax.Array, me: jax.Array, *, e_total: int, ep: int, diag: int
) -> jax.Array:
    """Slot of expert e picked on source device me under diag copies (layout.moe_diag):
    the copy on me's chip, else (both one hop away) the one e's parity names; experts
    past diag stay home.
    Slots are device-major, each device's g own experts then its diag copies."""
    if not diag:
        return e
    g = e_total // ep
    sh = g.bit_length() - 1
    home = jnp.right_shift(e, sh)
    mate = home ^ DIAG_XOR

    def chip(d):
        return jnp.right_shift(d, 1)

    near = jnp.where(
        chip(me) == chip(home),
        home,
        jnp.where((chip(me) == chip(mate)) | ((e & 1) == 1), mate, home),
    )
    eg = e & (g - 1)
    dev = jnp.where(eg < diag, near, home)
    return dev * (g + diag) + jnp.where(dev == home, 0, g) + eg


def _digits(v: jax.Array, n: int, base_bits: int) -> list[jax.Array]:
    """Non-negative i32 v -> n f32 digits, the last one unmasked (bf16-exact while <=
    256)."""
    d = [jnp.right_shift(v, base_bits * i) for i in range(n)]
    return [
        (x if i == n - 1 else x & ((1 << base_bits) - 1)).astype(jnp.float32)
        for i, x in enumerate(d)
    ]


def _rows8(rows: list[jax.Array], width: int) -> jax.Array:
    """[1, width] rows stacked into an [8, width] bf16 MXU operand (zero padded)."""
    sub = lax.broadcasted_iota(jnp.int32, (8, width), 0)
    out = jnp.zeros((8, width), jnp.float32)
    for i, r in enumerate(rows):
        out = jnp.where(sub == i, r, out)
    return out.astype(jnp.bfloat16)


def _lane_max(x: jax.Array) -> jax.Array:
    """Row max of [R, n * 128]: elementwise over the 128-lane chunks, then one lane
    reduction."""
    c = x[:, :LANES]
    for i in range(1, x.shape[1] // LANES):
        c = jnp.maximum(c, x[:, i * LANES : (i + 1) * LANES])
    return jnp.max(c, axis=1, keepdims=True)


def _sort_desc(k: list[jax.Array]) -> list[jax.Array]:
    """Elementwise descending sort of 4 arrays (sorting network)."""
    if len(k) != 4:
        raise ValueError(f"_sort_desc: {len(k)} chunks, expects 4 (512 experts)")
    k = list(k)
    for a, b in ((0, 1), (2, 3), (0, 2), (1, 3), (1, 2)):
        k[a], k[b] = jnp.maximum(k[a], k[b]), jnp.minimum(k[a], k[b])
    return k


def _select_exact(
    sc: jax.Array, lane_e: jax.Array, lane: jax.Array, topk: int
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """The baseline select on f32 scores [R, E] (max, then lowest expert at it); NaN
    reads as NEG and a picked expert as -inf, so a NaN row picks experts 0, 1, ...
    Returns (scores, experts) at lanes < topk and the picked mask."""
    e = sc.shape[1]
    x = jnp.where(jnp.isnan(sc), NEG, sc)
    w = jnp.zeros(lane.shape, jnp.float32)
    idx = jnp.zeros(lane.shape, jnp.int32)
    for j in range(topk):
        m = jnp.max(x, axis=1, keepdims=True)
        i = jnp.min(jnp.where(x == m, lane_e, e), axis=1, keepdims=True)
        x = jnp.where(lane_e == i, -jnp.inf, x)
        w = jnp.where(lane == j, m, w)
        idx = jnp.where(lane == j, i, idx)
    return w, idx, x == -jnp.inf


def _route_kernel(
    sc_ref,
    x_hbm,
    w_hbm,
    wo_ref,
    po_ref,
    cnt_ref,
    xb,
    wb,
    v_scr,
    idx_scr,
    pk_scr,
    sems,
    *,
    topk: int,
    e_total: int,
    ep: int,
    diag: int,
    slots: int,
    shift: int,
):
    li, me = sc_ref[0], sc_ref[1]
    t = xb.shape[0]
    e = e_total
    nb = t // ROWS
    wcp = pltpu.make_async_copy(w_hbm.at[li], wb, sems.at[0])
    wcp.start()
    xcp = [
        pltpu.make_async_copy(
            x_hbm.at[pl.ds(b * ROWS, ROWS)],
            xb.at[pl.ds(b * ROWS, ROWS)],
            sems.at[1 + b],
        )
        for b in range(nb)
    ]
    for c in xcp:
        c.start()
    lane_e = lax.broadcasted_iota(jnp.int32, (1, e), 1)
    lane = lax.broadcasted_iota(jnp.int32, (ROWS, LANES), 1)
    tri = (
        lax.broadcasted_iota(jnp.int32, (ROWS, ROWS), 0)
        > lax.broadcasted_iota(jnp.int32, (ROWS, ROWS), 1)
    ).astype(jnp.bfloat16)
    ones = jnp.ones((8, ROWS), jnp.bfloat16)
    carry = jnp.zeros((1, e), jnp.float32)
    wcp.wait()

    # Pass 1: picks, scores and each pick's rank before its block (v_scr: in-block
    # exclusive count + the earlier blocks' counts, per expert). Picks key on the bf16
    # logit (one reduction a pick); the scores of the top topk + 1 by logit must then
    # strictly fall wherever the logits do, else two distinct logits share a score and
    # the block redoes the baseline's select on scores.
    for b in range(nb):
        xcp[b].wait()
        r = pl.ds(b * ROWS, ROWS)
        logits = jnp.dot(xb[r, :], wb[...], preferred_element_type=jnp.float32)
        logits = logits.astype(jnp.bfloat16).astype(jnp.float32)
        m = _lane_max(logits)
        ex = jnp.exp(logits - m)
        s = jnp.sum(ex, axis=1, keepdims=True)
        # NaN / inf logits: every score NaN, the row picks experts 0, 1, ...
        bad = s != s
        key = jnp.where(bad, INT_MIN, _orderable(logits)) | (0xFFFF - lane_e)
        # Keys are distinct (expert in the low bits). Each lane sorts its e / 128 keys
        # once; a pick reduces the lane heads and pops the winning lane.
        heads = _sort_desc(
            [key[:, c * LANES : (c + 1) * LANES] for c in range(e // LANES)]
        )
        kk = jnp.zeros((ROWS, LANES), jnp.int32)
        picked: jax.Array | None = None
        for j in range(topk + 1):
            km = jnp.max(heads[0], axis=1, keepdims=True)
            kk = jnp.where(lane == j, km, kk)
            if j == topk - 1:
                picked = key >= km
            if j < topk:
                hit = heads[0] == km
                heads = [
                    jnp.where(hit, nx, h) for h, nx in zip(heads, heads[1:] + [INT_MIN])
                ]
        lv = _value(kk & HI)
        w = jnp.exp(lv - m) / s

        def nxt(a):
            return pltpu.roll(a, LANES - 1, 1)

        tie = (lane < topk) & (w == nxt(w)) & (lv != nxt(lv)) & jnp.logical_not(bad)
        ok = jnp.where(bad, 0.0, 1.0)
        wo_ref[r, :] = jnp.where(lane < topk, w, jnp.where(lane == topk, ok, 0.0))[
            :, : wo_ref.shape[1]
        ]
        idx_scr[r, :] = 0xFFFF - (kk & 0xFFFF)
        assert picked is not None
        pk_scr[...] = jnp.where(picked, 1.0, 0.0).astype(jnp.bfloat16)

        @pl.when(jnp.max(jnp.where(tie, 1, 0)) > 0)
        def _(ex=ex, s=s, r=r, ok=ok):
            we, ie, picked = _select_exact(ex / s, lane_e, lane, topk)
            wo_ref[r, :] = jnp.where(lane < topk, we, jnp.where(lane == topk, ok, 0.0))[
                :, : wo_ref.shape[1]
            ]
            idx_scr[r, :] = ie
            pk_scr[...] = jnp.where(picked, 1.0, 0.0).astype(jnp.bfloat16)

        pk = pk_scr[...]
        v_scr[r, :] = jnp.dot(tri, pk, preferred_element_type=jnp.float32) + carry
        carry = carry + jnp.dot(ones, pk, preferred_element_type=jnp.float32)[0:1]

    # Per-slot tables of this shard's counts (slot order), then read at each expert's
    # slot.
    slot_e = slot_of(lane_e, me, e_total=e_total, ep=ep, diag=diag)  # [1, e]
    pt = (lax.broadcasted_iota(jnp.int32, (slots, e), 0) == slot_e).astype(jnp.bfloat16)
    ce = carry.astype(jnp.int32)
    cs = lax.dot_general(
        _rows8(_digits(ce, 2, 5), e), pt, _NT, preferred_element_type=jnp.float32
    )  # [8, slots]
    cnt = (cs[0:1] + 32 * cs[1:2]).astype(jnp.int32)
    cnt_ref[...] = cnt
    aligned = (cnt + 1) & -2
    upper = (
        lax.broadcasted_iota(jnp.int32, (slots, slots), 0)
        < lax.broadcasted_iota(jnp.int32, (slots, slots), 1)
    ).astype(jnp.bfloat16)
    z = jnp.dot(
        _rows8(_digits(cnt, 2, 5) + _digits(aligned, 2, 5), slots),
        upper,
        preferred_element_type=jnp.float32,
    )
    start = (z[0:1] + 32 * z[1:2]).astype(jnp.int32)
    recv = (z[2:3] + 32 * z[3:4]).astype(jnp.int32)
    lane_s = lax.broadcasted_iota(jnp.int32, (1, slots), 1)
    mterm = jnp.left_shift(jnp.right_shift(recv, shift) + 2 * lane_s, shift)
    # Tables at each expert's slot (one-hot MXU dot of base-256 digits): place | arrival
    # row packed in one word, and the mirror element's own-count part.
    tab = [_digits(start, 2, 8), _digits(recv, 2, 8), _digits(mterm, 3, 8)]
    de = jnp.dot(
        _rows8([d for f in tab for d in f], slots),
        pt,
        preferred_element_type=jnp.float32,
    )  # [8, e]

    def num(r0: int, n: int) -> jax.Array:
        return cast(
            jax.Array, sum(de[r0 + k : r0 + k + 1] * float(256**k) for k in range(n))
        )

    sp_e = jnp.left_shift(num(0, 2).astype(jnp.int32), 16) | num(2, 2).astype(jnp.int32)
    mi_e = num(4, 3).astype(jnp.int32)

    # Pass 2: each pick's rank (pass 1's count at its expert) and tables, by lane
    # gathers: lane j of a row reads lane idx_j of the row's 128-expert chunk idx_j //
    # 128.
    def gather(src, lo, hi):
        out = jnp.zeros(lo.shape, src.dtype)
        for c in range(e // LANES):
            chunk = jnp.broadcast_to(src[:, c * LANES : (c + 1) * LANES], lo.shape)
            out = jnp.where(hi == c, jnp.take_along_axis(chunk, lo, axis=1), out)
        return out

    for b in range(nb):
        r = pl.ds(b * ROWS, ROWS)
        idx = idx_scr[r, :]
        lo, hi = idx & (LANES - 1), jnp.right_shift(idx, 7)
        rank = gather(v_scr[r, :], lo, hi).astype(jnp.int32)
        sp = gather(sp_e, lo, hi)
        srt = rank + jnp.right_shift(sp, 16)
        pos = rank + (sp & 0xFFFF)
        mir = rank + gather(mi_e, lo, hi)
        slot = slot_of(idx, me, e_total=e_total, ep=ep, diag=diag)
        out = jnp.where(lane < FIELD, srt, 0)
        for f, val in ((POS, pos), (MIRROR, mir), (SLOT, slot)):
            out = jnp.where(
                (lane >= f * FIELD) & (lane < (f + 1) * FIELD),
                pltpu.roll(val, f * FIELD, 1),
                out,
            )
        po_ref[r, :] = out[:, :OUT_LANES]


def route_tokens(
    x: jax.Array,
    w_router: jax.Array,
    layer: int | jax.Array,
    me: jax.Array,
    *,
    topk: int,
    ep: int,
    diag: int,
    slots: int,
    tile_m: int,
) -> Route:
    """Router scores, top-k picks and their positions for x [t, hidden] bf16 against
    layer-stacked router weights w_router [L, hidden, E] (layer indexed in the
    kernel)."""
    t, hidden = x.shape
    e_total = w_router.shape[-1]
    g = e_total // ep
    if (
        t % ROWS
        or not 0 < topk <= FIELD
        or e_total != 4 * LANES
        or g & (g - 1)
        or tile_m & (tile_m - 1)
        or slots != e_total + ep * diag
        or t > 1 << 12
    ):
        raise ValueError(
            f"route_tokens: x {x.shape}, router {w_router.shape}, topk {topk}, "
            f"slots {slots}, diag {diag}, tile_m {tile_m}"
        )
    sc = jnp.stack([jnp.asarray(layer, jnp.int32), jnp.asarray(me, jnp.int32)])
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pl.ANY)
    wo, po, cnt = pl.pallas_call(
        functools.partial(
            _route_kernel,
            topk=topk,
            e_total=e_total,
            ep=ep,
            diag=diag,
            slots=slots,
            shift=tile_m.bit_length() - 1,
        ),
        in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM), hbm, hbm],
        out_specs=[vmem, vmem, vmem],
        out_shape=[
            jax.ShapeDtypeStruct((t, 16), jnp.float32),
            jax.ShapeDtypeStruct((t, OUT_LANES), jnp.int32),
            jax.ShapeDtypeStruct((1, slots), jnp.int32),
        ],
        scratch_shapes=[
            pltpu.VMEM((t, hidden), jnp.bfloat16),
            pltpu.VMEM((hidden, e_total), jnp.bfloat16),
            pltpu.VMEM((t, e_total), jnp.float32),
            pltpu.VMEM((t, LANES), jnp.int32),
            pltpu.VMEM((ROWS, e_total), jnp.bfloat16),
            pltpu.SemaphoreType.DMA((1 + t // ROWS,)),
        ],
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=48 * 1024 * 1024),
        name="moe_route",
        interpret=interpret_params(),
    )(sc, x.astype(jnp.bfloat16), w_router)
    return Route(wo, po, cnt)


def _mirror_kernel(po_ref, add_ref, o_ref, *, limit: int):
    add = add_ref[...]  # [1, slots]
    slots = add.shape[1]
    rows = po_ref.shape[0]
    for r0 in range(0, rows, 64):
        p = po_ref[r0 : r0 + 64, :]  # [64, OUT_LANES]
        p = jnp.concatenate([p, jnp.zeros((64, LANES - OUT_LANES), jnp.int32)], axis=1)
        slot = pltpu.roll(p, LANES - FIELD, 1)  # slot lanes onto the mirror lanes
        lo = slot & (LANES - 1)
        hi = jnp.right_shift(slot, 7)
        got = jnp.zeros((64, LANES), jnp.int32)
        for c in range(slots // LANES):
            tbl = jnp.broadcast_to(add[:, c * LANES : (c + 1) * LANES], (64, LANES))
            got = jnp.where(hi == c, jnp.take_along_axis(tbl, lo, axis=1), got)
        mir = jnp.minimum(p + got, limit)
        o_ref[r0 : r0 + 64, :] = pltpu.roll(mir, LANES - MIRROR * FIELD, 1)[
            :, : o_ref.shape[1]
        ]


def mirror_positions(pairs: jax.Array, add: jax.Array, limit: int) -> jax.Array:
    """Arrival mirror elements min(pairs' mirror field + add[slot], limit), i32 [t,
    FIELD]; add [slots] i32 is the part of each slot's mirror offset set by other
    shards' counts."""
    t = pairs.shape[0]
    slots = add.shape[0]
    if slots % LANES or t % 64 or pairs.shape[1] != OUT_LANES:
        raise ValueError(f"mirror_positions: pairs {pairs.shape}, add {add.shape}")
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        functools.partial(_mirror_kernel, limit=limit),
        in_specs=[vmem, vmem],
        out_specs=vmem,
        out_shape=jax.ShapeDtypeStruct((t, FIELD), jnp.int32),
        name="moe_mirror_pos",
        interpret=interpret_params(),
    )(pairs, add.reshape(1, slots).astype(jnp.int32))
