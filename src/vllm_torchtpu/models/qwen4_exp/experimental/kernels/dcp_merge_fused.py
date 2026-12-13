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
"""Fused compressed-DCP pair merge threshold, tie cut and keep mask kernel.

``dcp_select.merge_threshold`` (``from_scores``) + ``dcp_select.keep_mask`` run
as several XLA fusions per QSA layer plus, on a row whose top-k boundary is
tied past its quota, a 31-step ``fori_loop`` over every row. This kernel takes
the same operands -- the DCP ranks' gathered local lists and the SparseCore
top-k's (slots, picked raw bits) over them -- and writes the same result: the
kept group ids (``-1`` dropped) of one rank's list (``compressed_dcp_own_blocks``)
or of every rank's list (``compressed_dcp_blocks`` before its sort). The tie
bisection runs inside the kernel only on 8-row groups that hold an ambiguous
row. Integer arithmetic only, the same formulas: bit-identical by construction.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from .. import envs
from .dcp_select import ALL_TIES, EMPTY
from .sparsecore_topk import BITS_NEG_INF, KEY_NEG_INF

_BIG = jnp.iinfo(jnp.int32).max
_INT_MIN = jnp.iinfo(jnp.int32).min
SUB = 8  # rows per tie-bisection group (one sublane tile)


def _monotone(bits):
    return jnp.bitwise_xor(bits, jnp.bitwise_and(jnp.right_shift(bits, 31), 0x7FFFFFFF))


def _row_sum(mask):
    return jnp.sum(mask.astype(jnp.int32), axis=1, keepdims=True)


def _count_lanemajor(mask):
    return jnp.sum(jnp.sum(mask.astype(jnp.int32), axis=0), axis=0, keepdims=True)


def _kernel(
    rank_ref,
    bits_ref,
    pos_ref,
    slots_ref,
    picked_ref,
    out_ref,
    thr_ref,
    cut_ref,
    *,
    d,
    k,
    rows,
    own,
    sort_out=False,
):
    """One block of ``rows`` rows. bits / pos [d, rows, w]; slots / picked
    [rows, k]; out [rows, w] (own), [rows, k] (sort_out), or [d, rows, w]."""
    thr_key, full, quota, ambiguous = _threshold(
        bits_ref, pos_ref, slots_ref, picked_ref, d=d, k=k, rows=rows
    )
    thr_ref[...] = thr_key
    cut_ref[...] = jnp.zeros((rows, 1), jnp.int32)
    _ties(bits_ref, pos_ref, cut_ref, thr_key, quota, ambiguous, d=d, rows=rows)
    _keep(
        rank_ref,
        bits_ref,
        pos_ref,
        out_ref,
        cut_ref,
        thr_key,
        full,
        ambiguous,
        d=d,
        k=k,
        own=own,
        sort_out=sort_out,
    )


def _threshold(bits_ref, pos_ref, slots_ref, picked_ref, *, d, k, rows):
    neg_inf = jnp.int32(BITS_NEG_INF)
    slots = slots_ref[...]
    taken = slots >= 0
    thr_key = jnp.min(
        jnp.where(taken, _monotone(picked_ref[...]), _BIG), axis=1, keepdims=True
    )
    full = _row_sum(taken) >= k
    strict = jnp.zeros((rows, 1), jnp.int32)
    tied = jnp.zeros((rows, 1), jnp.int32)
    for r in range(d):
        pos = pos_ref[r]
        filled = pos != EMPTY
        key = _monotone(jnp.where(filled, bits_ref[r], neg_inf))
        strict = strict + _row_sum(filled & (key > thr_key))
        tied = tied + _row_sum(filled & (key == thr_key))
    quota = k - strict
    ambiguous = full & (tied > quota)
    return thr_key, full, quota, ambiguous


def _threshold_tc_lanemajor(bits_ref, pos_ref, skey_ref, *, d, k, rows):
    """Exact TensorCore VMEM radix threshold when ``w % SUB == 0`` and
    ``rows % 128 == 0`` (rows placed on the 128 lanes so the 32-step binary
    search uses intra-lane reductions instead of cross-lane reductions)."""
    neg_inf = jnp.int32(BITS_NEG_INF)
    key_neg_inf = jnp.int32(KEY_NEG_INF)
    int_min = jnp.int32(_INT_MIN)
    w_r8 = bits_ref.shape[2] // SUB
    nvalid = jnp.zeros((1, rows), jnp.int32)
    for r in range(d):
        pos = pos_ref[r]
        filled = pos != EMPTY
        key = _monotone(jnp.where(filled, bits_ref[r], neg_inf))
        valid = filled & (key > key_neg_inf)
        skey_ref[r * w_r8 : (r + 1) * w_r8] = (
            jnp.where(valid, key, int_min).T.reshape(w_r8, SUB, rows)
        )
        v_t = valid.T.reshape(w_r8, SUB, rows).astype(jnp.int32)
        nvalid = nvalid + jnp.sum(jnp.sum(v_t, axis=0), axis=0, keepdims=True)
    nvalid_rm = nvalid.T
    full = nvalid_rm >= k

    def bit(i, ans):
        cand = jnp.bitwise_or(ans, jnp.left_shift(jnp.int32(1), 31 - i))
        thr = jnp.bitwise_xor(cand, int_min)
        ge = (skey_ref[...] >= thr[None]).astype(jnp.int32)
        cnt = jnp.sum(jnp.sum(ge, axis=0), axis=0, keepdims=True)
        return jnp.where(cnt >= k, cand, ans)

    ans = jax.lax.fori_loop(0, 32, bit, jnp.zeros((1, rows), jnp.int32))
    kth = jnp.bitwise_xor(ans, int_min)
    sk_all = skey_ref[...]
    strict = jnp.sum(
        jnp.sum((sk_all > kth[None]).astype(jnp.int32), axis=0),
        axis=0,
        keepdims=True,
    ).T
    tied = jnp.sum(
        jnp.sum((sk_all == kth[None]).astype(jnp.int32), axis=0),
        axis=0,
        keepdims=True,
    ).T
    thr_key = kth.T
    quota = k - strict
    ambiguous = full & (tied > quota)
    return thr_key, full, quota, ambiguous


def _threshold_tc_rowmajor(bits_ref, pos_ref, skey_ref, *, d, k, rows):
    """Exact TensorCore VMEM radix threshold for arbitrary ``(d, rows, w)``."""
    neg_inf = jnp.int32(BITS_NEG_INF)
    key_neg_inf = jnp.int32(KEY_NEG_INF)
    int_min = jnp.int32(_INT_MIN)
    nvalid = jnp.zeros((rows, 1), jnp.int32)
    for r in range(d):
        pos = pos_ref[r]
        filled = pos != EMPTY
        key = _monotone(jnp.where(filled, bits_ref[r], neg_inf))
        valid = filled & (key > key_neg_inf)
        nvalid = nvalid + _row_sum(valid)
        skey_ref[r] = jnp.where(valid, key, int_min)
    full = nvalid >= k

    def bit(i, ans):
        cand = jnp.bitwise_or(ans, jnp.left_shift(jnp.int32(1), 31 - i))
        thr = jnp.bitwise_xor(cand, int_min)
        cnt = jnp.zeros((rows, 1), jnp.int32)
        for r in range(d):
            cnt = cnt + _row_sum(skey_ref[r] >= thr)
        return jnp.where(cnt >= k, cand, ans)

    ans = jax.lax.fori_loop(0, 32, bit, jnp.zeros((rows, 1), jnp.int32))
    thr_key = jnp.bitwise_xor(ans, int_min)
    strict = jnp.zeros((rows, 1), jnp.int32)
    tied = jnp.zeros((rows, 1), jnp.int32)
    for r in range(d):
        sk = skey_ref[r]
        strict = strict + _row_sum(sk > thr_key)
        tied = tied + _row_sum(sk == thr_key)
    quota = k - strict
    ambiguous = full & (tied > quota)
    return thr_key, full, quota, ambiguous


def _kernel_tc(
    rank_ref,
    bits_ref,
    pos_ref,
    out_ref,
    thr_ref,
    cut_ref,
    skey_ref,
    *,
    d,
    k,
    rows,
    own,
    sort_out=False,
    lanemajor=False,
):
    """Pure-TensorCore fused DCP threshold + tie bisection + keep/sort kernel."""
    thr_fn = _threshold_tc_lanemajor if lanemajor else _threshold_tc_rowmajor
    thr_key, full, quota, ambiguous = thr_fn(
        bits_ref, pos_ref, skey_ref, d=d, k=k, rows=rows
    )
    thr_ref[...] = thr_key
    cut_ref[...] = jnp.zeros((rows, 1), jnp.int32)
    _ties(bits_ref, pos_ref, cut_ref, thr_key, quota, ambiguous, d=d, rows=rows)
    _keep(
        rank_ref,
        bits_ref,
        pos_ref,
        out_ref,
        cut_ref,
        thr_key,
        full,
        ambiguous,
        d=d,
        k=k,
        own=own,
        sort_out=sort_out,
    )


def _ties(bits_ref, pos_ref, cut_ref, thr_key, quota, ambiguous, *, d, rows):
    neg_inf = jnp.int32(BITS_NEG_INF)

    # The quota-th smallest tied position, one bit at a time, on the 8-row
    # groups that hold an ambiguous row only (dcp_select.merge_threshold's
    # lowest_ties on those rows; other rows keep cut 0, unused).
    amb_i = ambiguous.astype(jnp.int32)
    for g in range(rows // SUB):
        lo = g * SUB
        amb_g = amb_i[lo : lo + SUB]
        quota_g = quota[lo : lo + SUB]
        thr_g = thr_key[lo : lo + SUB]

        @pl.when(jnp.max(amb_g) > 0)
        def _bisect(lo=lo, quota_g=quota_g, thr_g=thr_g):
            tied_masks = []
            for r in range(d):
                pos = pos_ref[r, pl.ds(lo, SUB), :]
                filled = pos != EMPTY
                key = _monotone(
                    jnp.where(filled, bits_ref[r, pl.ds(lo, SUB), :], neg_inf)
                )
                tied_masks.append((filled & (key == thr_g), pos))

            def bit(i, cut):
                trial = cut + jnp.left_shift(jnp.int32(1), 30 - i)
                below = jnp.zeros((SUB, 1), jnp.int32)
                for tmask, pos in tied_masks:
                    below = below + _row_sum(tmask & (pos < trial))
                return jnp.where(below < quota_g, trial, cut)

            cut_ref[pl.ds(lo, SUB), :] = jax.lax.fori_loop(
                0, 31, bit, jnp.zeros((SUB, 1), jnp.int32)
            )


def _keep(
    rank_ref,
    bits_ref,
    pos_ref,
    out_ref,
    cut_ref,
    thr_key,
    full,
    ambiguous,
    *,
    d,
    k=0,
    own,
    sort_out=False,
):
    neg_inf = jnp.int32(BITS_NEG_INF)
    thr_pos = jnp.where(ambiguous, cut_ref[...], ALL_TIES)
    thr_pos = jnp.where(full, thr_pos, ALL_TIES)
    # keep_mask's threshold key: monotone(thr_val bits), thr_val bits =
    # monotone(thr_key) when full else -inf; monotone is an involution.
    thr = jnp.where(full, thr_key, _monotone(neg_inf))

    def kept(pos, bits):
        key = _monotone(bits)
        return (pos != EMPTY) & ((key > thr) | ((key == thr) & (pos <= thr_pos)))

    if own:
        # The rank's own list only (a dynamic leading-axis read).
        rank = rank_ref[0]
        pos = pos_ref[rank]
        out_ref[...] = jnp.where(kept(pos, bits_ref[rank]), pos, -1)
        return
    if sort_out:
        from .fused_dcp_blocks import _sort

        parts = [
            jnp.where(kept(pos_ref[r], bits_ref[r]), pos_ref[r], EMPTY).T
            for r in range(d)
        ]
        flat = jnp.concatenate(parts, axis=0)
        total = int(flat.shape[0])
        n_pow2 = max(SUB, 1 << (total - 1).bit_length())
        if n_pow2 != total:
            flat = jnp.pad(
                flat, ((0, n_pow2 - total), (0, 0)), constant_values=EMPTY
            )
        rows = int(thr.shape[0])
        srt = _sort(flat.reshape(n_pow2 // SUB, SUB, rows))
        first = srt.reshape(n_pow2, rows)[:k]
        out_ref[...] = jnp.where(first == EMPTY, -1, first).T
        return
    for r in range(d):
        pos = pos_ref[r]
        out_ref[r] = jnp.where(kept(pos, bits_ref[r]), pos, EMPTY)


def _write_kept(
    rank_ref,
    bits_ref,
    pos_ref,
    out_ref,
    thr,
    thr_pos,
    *,
    d,
    k=0,
    own,
    sort_out=False,
):
    def kept(pos, bits):
        key = _monotone(bits)
        return (pos != EMPTY) & ((key > thr) | ((key == thr) & (pos <= thr_pos)))

    if own:
        rank = rank_ref[0]
        pos = pos_ref[rank]
        out_ref[...] = jnp.where(kept(pos, bits_ref[rank]), pos, -1)
        return
    if sort_out:
        from .fused_dcp_blocks import _sort

        parts = [
            jnp.where(kept(pos_ref[r], bits_ref[r]), pos_ref[r], EMPTY).T
            for r in range(d)
        ]
        flat = jnp.concatenate(parts, axis=0)
        total = int(flat.shape[0])
        n_pow2 = max(SUB, 1 << (total - 1).bit_length())
        if n_pow2 != total:
            flat = jnp.pad(
                flat, ((0, n_pow2 - total), (0, 0)), constant_values=EMPTY
            )
        rows = int(thr.shape[0])
        srt = _sort(flat.reshape(n_pow2 // SUB, SUB, rows))
        first = srt.reshape(n_pow2, rows)[:k]
        out_ref[...] = jnp.where(first == EMPTY, -1, first).T
        return
    for r in range(d):
        pos = pos_ref[r]
        out_ref[r] = jnp.where(kept(pos, bits_ref[r]), pos, EMPTY)


def _kernel_tc_lanemajor_fast(
    rank_ref,
    bits_ref,
    pos_ref,
    out_ref,
    skey_ref,
    *,
    d,
    k,
    rows,
    own,
    sort_out=False,
):
    """Scratch-lean pure-TC lane-major 2-bit radix threshold + register tie cut."""
    neg_inf = jnp.int32(BITS_NEG_INF)
    key_neg_inf = jnp.int32(KEY_NEG_INF)
    int_min = jnp.int32(_INT_MIN)
    w_r8 = bits_ref.shape[2] // SUB
    nvalid = jnp.zeros((1, rows), jnp.int32)
    for r in range(d):
        pos = pos_ref[r]
        filled = pos != EMPTY
        key = _monotone(jnp.where(filled, bits_ref[r], neg_inf))
        valid = filled & (key > key_neg_inf)
        sk_r = jnp.where(valid, key, int_min).T.reshape(w_r8, SUB, rows)
        skey_ref[r * w_r8 : (r + 1) * w_r8] = sk_r
        nvalid = nvalid + _count_lanemajor(sk_r > int_min)
    full = nvalid >= k

    def step2(s, ans):
        sh = 30 - 2 * s
        b_lo = jnp.left_shift(jnp.int32(1), sh)
        b_hi = jnp.left_shift(jnp.int32(1), sh + 1)
        c1 = jnp.bitwise_or(ans, b_lo)
        c2 = jnp.bitwise_or(ans, b_hi)
        c3 = jnp.bitwise_or(c2, b_lo)
        t1 = jnp.bitwise_xor(c1, int_min)[None]
        t2 = jnp.bitwise_xor(c2, int_min)[None]
        t3 = jnp.bitwise_xor(c3, int_min)[None]
        sk = skey_ref[...]
        n1 = _count_lanemajor(sk >= t1)
        n2 = _count_lanemajor(sk >= t2)
        n3 = _count_lanemajor(sk >= t3)
        out = jnp.where(n1 >= k, c1, ans)
        out = jnp.where(n2 >= k, c2, out)
        return jnp.where(n3 >= k, c3, out)

    ans = jax.lax.fori_loop(0, 16, step2, jnp.zeros((1, rows), jnp.int32))
    kth = jnp.bitwise_xor(ans, int_min)
    sk_all = skey_ref[...]
    strict = _count_lanemajor(sk_all > kth[None])
    tied = _count_lanemajor(sk_all == kth[None])
    quota = k - strict
    ambiguous = full & (tied > quota)

    def lowest_ties():
        maxp = jnp.int32(0)
        for r in range(d):
            sk_r = skey_ref[r * w_r8 : (r + 1) * w_r8]
            p_t = pos_ref[r].T.reshape(w_r8, SUB, rows)
            is_tie = ambiguous[None] & (sk_r == kth[None])
            maxp = jnp.maximum(maxp, jnp.max(jnp.where(is_tie, p_t, 0)))
            skey_ref[r * w_r8 : (r + 1) * w_r8] = jnp.where(is_tie, p_t, EMPTY)
        nb = sum((maxp >= jnp.int32(1 << b)).astype(jnp.int32) for b in range(31))

        def tie_bit(i, cut):
            trial = cut + jnp.left_shift(jnp.int32(1), 30 - i)
            below = _count_lanemajor(skey_ref[...] < trial[None])
            return jnp.where(below < quota, trial, cut)

        return jax.lax.fori_loop(31 - nb, 31, tie_bit, jnp.zeros((1, rows), jnp.int32))

    cut = jax.lax.cond(
        jnp.max(ambiguous.astype(jnp.int32)) > 0,
        lowest_ties,
        lambda: jnp.zeros((1, rows), jnp.int32),
    )
    thr_pos = jnp.where(full & ambiguous, cut, ALL_TIES).T
    thr = jnp.where(full, kth, _monotone(neg_inf)).T
    _write_kept(
        rank_ref,
        bits_ref,
        pos_ref,
        out_ref,
        thr,
        thr_pos,
        d=d,
        k=k,
        own=own,
        sort_out=sort_out,
    )


def _kernel_tc_rowmajor_fast(
    rank_ref,
    bits_ref,
    pos_ref,
    out_ref,
    skey_ref,
    *,
    d,
    k,
    rows,
    own,
    sort_out=False,
):
    """Scratch-lean pure-TC row-major 2-bit radix threshold + register tie cut."""
    neg_inf = jnp.int32(BITS_NEG_INF)
    key_neg_inf = jnp.int32(KEY_NEG_INF)
    int_min = jnp.int32(_INT_MIN)
    nvalid = jnp.zeros((rows, 1), jnp.int32)
    for r in range(d):
        pos = pos_ref[r]
        filled = pos != EMPTY
        key = _monotone(jnp.where(filled, bits_ref[r], neg_inf))
        valid = filled & (key > key_neg_inf)
        nvalid = nvalid + _row_sum(valid)
        skey_ref[r] = jnp.where(valid, key, int_min)
    full = nvalid >= k

    def step2(s, ans):
        sh = 30 - 2 * s
        b_lo = jnp.left_shift(jnp.int32(1), sh)
        b_hi = jnp.left_shift(jnp.int32(1), sh + 1)
        c1 = jnp.bitwise_or(ans, b_lo)
        c2 = jnp.bitwise_or(ans, b_hi)
        c3 = jnp.bitwise_or(c2, b_lo)
        t1 = jnp.bitwise_xor(c1, int_min)
        t2 = jnp.bitwise_xor(c2, int_min)
        t3 = jnp.bitwise_xor(c3, int_min)
        n1 = jnp.zeros((rows, 1), jnp.int32)
        n2 = jnp.zeros((rows, 1), jnp.int32)
        n3 = jnp.zeros((rows, 1), jnp.int32)
        for r in range(d):
            sk = skey_ref[r]
            n1 = n1 + _row_sum(sk >= t1)
            n2 = n2 + _row_sum(sk >= t2)
            n3 = n3 + _row_sum(sk >= t3)
        out = jnp.where(n1 >= k, c1, ans)
        out = jnp.where(n2 >= k, c2, out)
        return jnp.where(n3 >= k, c3, out)

    ans = jax.lax.fori_loop(0, 16, step2, jnp.zeros((rows, 1), jnp.int32))
    thr_key = jnp.bitwise_xor(ans, int_min)
    strict = jnp.zeros((rows, 1), jnp.int32)
    tied = jnp.zeros((rows, 1), jnp.int32)
    for r in range(d):
        sk = skey_ref[r]
        strict = strict + _row_sum(sk > thr_key)
        tied = tied + _row_sum(sk == thr_key)
    quota = k - strict
    ambiguous = full & (tied > quota)

    def lowest_ties():
        maxp = jnp.int32(0)
        for r in range(d):
            p_r = pos_ref[r]
            is_tie = ambiguous & (skey_ref[r] == thr_key)
            maxp = jnp.maximum(maxp, jnp.max(jnp.where(is_tie, p_r, 0)))
            skey_ref[r] = jnp.where(is_tie, p_r, EMPTY)
        nb = sum((maxp >= jnp.int32(1 << b)).astype(jnp.int32) for b in range(31))

        def tie_bit(i, cut):
            trial = cut + jnp.left_shift(jnp.int32(1), 30 - i)
            below = jnp.zeros((rows, 1), jnp.int32)
            for r in range(d):
                below = below + _row_sum(skey_ref[r] < trial)
            return jnp.where(below < quota, trial, cut)

        return jax.lax.fori_loop(31 - nb, 31, tie_bit, jnp.zeros((rows, 1), jnp.int32))

    cut = jax.lax.cond(
        jnp.max(ambiguous.astype(jnp.int32)) > 0,
        lowest_ties,
        lambda: jnp.zeros((rows, 1), jnp.int32),
    )
    thr_pos = jnp.where(full & ambiguous, cut, ALL_TIES)
    thr = jnp.where(full, thr_key, _monotone(neg_inf))
    _write_kept(
        rank_ref,
        bits_ref,
        pos_ref,
        out_ref,
        thr,
        thr_pos,
        d=d,
        k=k,
        own=own,
        sort_out=sort_out,
    )


def _block_rows(t):
    """Rows per grid step: whole 8-row tiles, at most 144."""
    best = SUB
    for rows in range(SUB, min(t, 144) + 1, SUB):
        if t % rows == 0:
            best = rows
    return best


@functools.partial(jax.jit, static_argnames=("k", "own", "sort_out", "interpret"))
def fused_merge_keep(
    bits_pair,
    pos_pair,
    slots,
    picked,
    rank,
    *,
    k,
    own,
    sort_out=False,
    interpret=False,
):
    """``bits_pair`` int32 [D, T, w] (f32 score bits of the D ranks' local
    lists), ``pos_pair`` int32 [D, T, w] (global group ids, ``EMPTY`` unfilled),
    ``slots`` / ``picked`` int32 [T, k] (the SparseCore top-k over the rows'
    ``D * w`` filled-masked bits: kept slots, ``-1`` padded, and their raw bits),
    ``rank`` int32 [1].

    ``own``: int32 [T, w], rank ``rank``'s list with dropped entries -1
    (``compressed_dcp_own_blocks``). ``sort_out`` (with ``not own``): int32
    [T, k] ascending kept group ids, ``-1`` padded (``compressed_dcp_blocks``
    sorted in VMEM). Otherwise int32 [D, T, w], every list with dropped entries
    ``EMPTY`` (``compressed_dcp_blocks``' ``kept``)."""
    if own and sort_out:
        raise ValueError("sort_out only applies to global (own=False) DCP merge")
    d, t, w = bits_pair.shape
    if t % SUB:
        pad = SUB - t % SUB
        bits_pair = jnp.pad(bits_pair, ((0, 0), (0, pad), (0, 0)))
        pos_pair = jnp.pad(pos_pair, ((0, 0), (0, pad), (0, 0)), constant_values=EMPTY)
        slots = jnp.pad(slots, ((0, pad), (0, 0)), constant_values=-1)
        picked = jnp.pad(picked, ((0, pad), (0, 0)))
    tp = bits_pair.shape[1]
    rows = _block_rows(tp)
    grid = (tp // rows,)
    lists = pl.BlockSpec((d, rows, w), lambda i, rank: (0, i, 0))
    sel = pl.BlockSpec((rows, k), lambda i, rank: (i, 0))
    if own:
        out_spec = pl.BlockSpec((rows, w), lambda i, rank: (i, 0))
        out_shape = jax.ShapeDtypeStruct((tp, w), jnp.int32)
        mode_tag = "own"
    elif sort_out:
        out_spec = pl.BlockSpec((rows, k), lambda i, rank: (i, 0))
        out_shape = jax.ShapeDtypeStruct((tp, k), jnp.int32)
        mode_tag = "sorted"
    else:
        out_spec = pl.BlockSpec((d, rows, w), lambda i, rank: (0, i, 0))
        out_shape = jax.ShapeDtypeStruct((d, tp, w), jnp.int32)
        mode_tag = "all"
    interp = pltpu.InterpretParams() if (interpret is True and sort_out) else interpret
    out = pl.pallas_call(
        functools.partial(_kernel, d=d, k=k, rows=rows, own=own, sort_out=sort_out),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=grid,
            in_specs=[lists, lists, sel, sel],
            out_specs=out_spec,
            scratch_shapes=[
                pltpu.VMEM((rows, 1), jnp.int32),
                pltpu.VMEM((rows, 1), jnp.int32),
            ],
        ),
        out_shape=out_shape,
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interp,
        name=f"qwen4_dcp_fused_merge_d{d}_t{t}_w{w}_k{k}_{mode_tag}",
    )(jnp.asarray(rank, jnp.int32).reshape(1), bits_pair, pos_pair, slots, picked)
    return out[:t] if (own or sort_out) else out[:, :t]


@functools.partial(
    jax.jit, static_argnames=("k", "own", "sort_out", "interpret", "fast_vmem")
)
def fused_merge_keep_tc(
    bits_pair,
    pos_pair,
    rank,
    *,
    k,
    own,
    sort_out=False,
    interpret=False,
    fast_vmem=False,
):
    """Pure-TensorCore variant of :func:`fused_merge_keep` that computes the
    exact top-``k`` threshold directly in VMEM without ``_gathered_rows`` or
    SparseCore ``sparsecore_topk`` launch/synchronization."""
    if own and sort_out:
        raise ValueError("sort_out only applies to global (own=False) DCP merge")
    d, t, w = bits_pair.shape
    if t % SUB:
        pad = SUB - t % SUB
        bits_pair = jnp.pad(bits_pair, ((0, 0), (0, pad), (0, 0)))
        pos_pair = jnp.pad(pos_pair, ((0, 0), (0, pad), (0, 0)), constant_values=EMPTY)
    tp = bits_pair.shape[1]
    rows = _block_rows(tp)
    grid = (tp // rows,)
    lists = pl.BlockSpec((d, rows, w), lambda i, rank: (0, i, 0))
    if own:
        out_spec = pl.BlockSpec((rows, w), lambda i, rank: (i, 0))
        out_shape = jax.ShapeDtypeStruct((tp, w), jnp.int32)
        mode_tag = "own"
    elif sort_out:
        out_spec = pl.BlockSpec((rows, k), lambda i, rank: (i, 0))
        out_shape = jax.ShapeDtypeStruct((tp, k), jnp.int32)
        mode_tag = "sorted"
    else:
        out_spec = pl.BlockSpec((d, rows, w), lambda i, rank: (0, i, 0))
        out_shape = jax.ShapeDtypeStruct((d, tp, w), jnp.int32)
        mode_tag = "all"
    lanemajor = (w % SUB == 0) and (rows % 128 == 0)
    skey_shape = (d * (w // SUB), SUB, rows) if lanemajor else (d, rows, w)
    interp = pltpu.InterpretParams() if interpret is True else interpret
    if fast_vmem:
        kernel_fn = functools.partial(
            _kernel_tc_lanemajor_fast if lanemajor else _kernel_tc_rowmajor_fast,
            d=d,
            k=k,
            rows=rows,
            own=own,
            sort_out=sort_out,
        )
        scratch_shapes = [pltpu.VMEM(skey_shape, jnp.int32)]
        kernel_name = f"qwen4_dcp_fused_merge_tc_fast_d{d}_t{t}_w{w}_k{k}_{mode_tag}"
    else:
        kernel_fn = functools.partial(
            _kernel_tc,
            d=d,
            k=k,
            rows=rows,
            own=own,
            sort_out=sort_out,
            lanemajor=lanemajor,
        )
        scratch_shapes = [
            pltpu.VMEM((rows, 1), jnp.int32),
            pltpu.VMEM((rows, 1), jnp.int32),
            pltpu.VMEM(skey_shape, jnp.int32),
        ]
        kernel_name = f"qwen4_dcp_fused_merge_tc_d{d}_t{t}_w{w}_k{k}_{mode_tag}"
    out = pl.pallas_call(
        kernel_fn,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=grid,
            in_specs=[lists, lists],
            out_specs=out_spec,
            scratch_shapes=scratch_shapes,
        ),
        out_shape=out_shape,
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interp,
        name=kernel_name,
    )(jnp.asarray(rank, jnp.int32).reshape(1), bits_pair, pos_pair)
    return out[:t] if (own or sort_out) else out[:, :t]


def _gathered_rows(vals_pair, pos_pair):
    """merge_threshold's SparseCore operand: [T, D * w] raw bits, -inf unfilled."""
    d, t, w = vals_pair.shape
    vals = jnp.moveaxis(vals_pair, 0, 1).reshape(t, d * w)
    pos = jnp.moveaxis(pos_pair, 0, 1).reshape(t, d * w)
    return jnp.where(
        pos != EMPTY, jax.lax.bitcast_convert_type(vals, jnp.int32), BITS_NEG_INF
    )


def _sc_topk_scores(bits, k):
    from .sparsecore_topk import sparsecore_topk

    return sparsecore_topk(bits, k, write_empty_rows=True, return_scores=True)


def fused_dcp_keep(
    vals_pair,
    pos_pair,
    k,
    rank=None,
    *,
    topk=None,
    sort_out=False,
    tc_threshold=False,
    fast_vmem=None,
    interpret=False,
):
    """VLLM_TPU_QSA_DCP_FUSED_MERGE form of ``dcp_select.merge_threshold``
    (``from_scores``) + ``keep_mask``: the same SparseCore top-k over the
    pair's rows for the threshold value (or pure-TensorCore VMEM radix threshold
    when ``tc_threshold=True`` and ``topk is None``), then one kernel. ``rank``
    given: ``compressed_dcp_own_blocks``' result (int32 [T, w], -1 dropped);
    ``sort_out=True``: sorted int32 [T, k] (``-1`` padded); else the kept ids
    of every list (int32 [D, T, w], ``EMPTY`` dropped)."""
    bits_pair = jax.lax.bitcast_convert_type(vals_pair, jnp.int32)
    own = rank is not None
    rank_arr = jnp.asarray(0 if rank is None else rank, jnp.int32).reshape(-1)[:1]
    use_fast_vmem = (
        bool(envs.VLLM_TPU_QSA_DCP_FAST_VMEM)
        if fast_vmem is None
        else bool(fast_vmem)
    )
    if tc_threshold and topk is None:
        return fused_merge_keep_tc(
            bits_pair,
            pos_pair.astype(jnp.int32),
            rank_arr,
            k=k,
            own=own,
            sort_out=sort_out,
            interpret=interpret,
            fast_vmem=use_fast_vmem,
        )
    topk = topk or _sc_topk_scores
    slots, picked = topk(_gathered_rows(vals_pair, pos_pair), k)
    return fused_merge_keep(
        bits_pair,
        pos_pair.astype(jnp.int32),
        slots.astype(jnp.int32),
        picked.astype(jnp.int32),
        rank_arr,
        k=k,
        own=own,
        sort_out=sort_out,
        interpret=interpret,
    )
