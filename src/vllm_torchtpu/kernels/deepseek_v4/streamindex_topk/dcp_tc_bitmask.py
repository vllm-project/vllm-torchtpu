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
"""DCP global top-k winner bitmasks on the TensorCore.

A drop-in for `sparsecore_topk.sparsecore_topk_dcp_bitmask` at decode sizes:
the same input (rank-major flat candidate scores), the same lane-packed bitmask
words, the same winners. Every candidate stays resident in VMEM while a
per-token threshold search counts keys against it, so the call needs no
SparseCore launch; at decode the TensorCore has nothing else to run while it
waits on that launch.

Selection, per token: the `k` largest keys above the `-inf` key, ties at the
threshold taken in flat (rank-major, then slot) order; every key above `-inf`
when there are at most `k`. This is what the SparseCore kernel's radix walk
selects.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.deepseek_v4.sparsecore_topk import KEY_NEG_INF, MONO_MASK

_SUB = 8
_LANE = 128
_TILE = _SUB * _LANE
# Bit `bit` of mask word `w` marks candidate `(w // 16) * 512 + bit * 16 + w % 16`
# of its (rank, token): the SparseCore's 16-lane packing.
_WORD_LANES = 16
_MASK_WORDS = 64
_INT_MIN = np.int32(-(2**31))
_INT_MAX = np.int32(2**31 - 1)
# Search steps between the all-tokens-done checks; each check is a reduction to
# a scalar the loop branches on.
_STEPS_PER_CHECK = 4
# Tokens per rank: every candidate of every token stays in VMEM, and the
# kernel body is unrolled per tile.
_MAX_TOKENS = 2 * _SUB


def _cdiv(a: int, c: int) -> int:
    return -(-a // c)


def tc_bitmask_fits(b: int, dcp_size: int, k: int, slot_words: int) -> bool:
    """Whether `tc_topk_dcp_bitmask` supports these sizes: decode buckets (at
    most `_MAX_TOKENS` tokens per rank) at DCP <= 8, whose fully unrolled body
    stays small; a subset of `bitmask_a2a_fits`."""
    return (
        1 <= b <= _MAX_TOKENS
        and dcp_size in (2, 4, 8)
        and k == 32 * _MASK_WORDS
        and slot_words % _TILE == 0
        # b <= _MAX_TOKENS = 2 * _SUB rows fill one output tile.
        and slot_words >= _TILE
    )


def _tree_sum(parts):
    while len(parts) > 1:  # pairwise, so the adds are independent
        parts = [a + c for a, c in zip(parts[::2], parts[1::2])] + (
            [parts[-1]] if len(parts) % 2 else []
        )
    return parts[0]


def _lane_reduce(fn, v):
    return jnp.broadcast_to(fn(v, axis=1, keepdims=True), (_SUB, _LANE))


def _kernel(x_ref, o_ref, key_ref, word_ref, stat_ref, *, b, dcp, k, slot_words):
    """Grid step r loads rank r's candidates; the last step selects and writes.

    x_ref: rank r's block of the flat scores, row `t * chunks + c` holding its
    candidates `[128 c, 128 c + 128)` of token t. key_ref: every rank's
    monotone keys with tokens on sublanes, tile `(r, c, g)` holding tokens
    `[8 g, 8 g + 8)` (padding tokens get the smallest key). stat_ref: per
    token group, the running largest key, smallest valid key and valid count.
    """
    chunks = k // _LANE
    groups = _cdiv(b, _SUB)
    sub = lax.broadcasted_iota(jnp.int32, (_SUB, _LANE), 0)
    r = pl.program_id(0)

    def stat(i, g):
        return stat_ref.at[pl.ds((3 * g + i) * _SUB, _SUB), :]

    @pl.when(r == 0)
    def _():
        for g in range(groups):
            stat(0, g)[...] = jnp.full((_SUB, _LANE), _INT_MIN, jnp.int32)
            stat(1, g)[...] = jnp.full((_SUB, _LANE), _INT_MAX, jnp.int32)
            stat(2, g)[...] = jnp.zeros((_SUB, _LANE), jnp.int32)

    def bits(v):
        return v if v.dtype == jnp.int32 else lax.bitcast_convert_type(v, jnp.int32)

    hi = [stat(0, g)[...] for g in range(groups)]
    lo = [stat(1, g)[...] for g in range(groups)]
    n_valid = [stat(2, g)[...] for g in range(groups)]
    for c in range(chunks):
        for g in range(groups):
            rows = min(_SUB, b - g * _SUB)
            base = g * _SUB * chunks + c
            if rows == _SUB:
                x = bits(x_ref[pl.ds(base, _SUB, stride=chunks), :])
            else:
                x = jnp.full((_SUB, _LANE), _INT_MIN, jnp.int32)
                for s in range(rows):
                    x = jnp.where(
                        sub == s, bits(x_ref[pl.ds(base + s * chunks, 1), :]), x
                    )
            key = jnp.bitwise_xor(
                x, jnp.bitwise_and(jnp.right_shift(x, 31), jnp.int32(MONO_MASK))
            )
            if rows < _SUB:
                key = jnp.where(sub < rows, key, _INT_MIN)
            off = pl.multiple_of(((r * chunks + c) * groups + g) * _SUB, _SUB)
            key_ref[pl.ds(off, _SUB), :] = key
            valid = key > KEY_NEG_INF
            hi[g] = jnp.maximum(hi[g], key)
            lo[g] = jnp.minimum(lo[g], jnp.where(valid, key, _INT_MAX))
            n_valid[g] = n_valid[g] + valid.astype(jnp.int32)
    for g in range(groups):
        stat(0, g)[...] = hi[g]
        stat(1, g)[...] = lo[g]
        stat(2, g)[...] = n_valid[g]

    @pl.when(r == dcp - 1)
    def _():
        gates, thresh, need, partial = _thresholds(
            key_ref, hi, lo, n_valid, b=b, dcp=dcp, k=k
        )
        _write_masks(
            o_ref,
            key_ref,
            word_ref,
            gates,
            thresh,
            need,
            partial,
            b=b,
            dcp=dcp,
            k=k,
            slot_words=slot_words,
        )


def _tiles(key_ref, g, *, b, dcp, k, ranks=None):
    chunks, groups = k // _LANE, _cdiv(b, _SUB)
    return [
        key_ref[pl.ds(((r * chunks + c) * groups + g) * _SUB, _SUB), :]
        for r in (range(dcp) if ranks is None else ranks)
        for c in range(chunks)
    ]


def _row_count(parts):  # (8, 128) per-token counts, equal across lanes
    return _lane_reduce(jnp.sum, _tree_sum(parts))


def _thresholds(key_ref, hi, lo, n_valid, *, b, dcp, k):
    """Per token group: the gate (select `key > gate`), the threshold key T, how
    many ties at T to take, and whether ties at T must be split.

    T is the largest t with count(key >= t) >= k (the k-th largest key), built
    MSB first on the unsigned image `t ^ INT_MIN` of the signed keys, from the
    bits the token's valid keys all share. A token is done once count(key >= t)
    == k (t then splits the keys exactly) or when it has at most k valid keys
    (it keeps them all).
    """
    groups = _cdiv(b, _SUB)
    tiles = functools.partial(_tiles, key_ref, b=b, dcp=dcp, k=k)

    keep_all, ans, done, spread = [], [], [], []
    for g in range(groups):
        keep_all.append(_lane_reduce(jnp.sum, n_valid[g]) <= k)
        lo_u = jnp.bitwise_xor(_lane_reduce(jnp.min, lo[g]), _INT_MIN)
        hi_u = jnp.bitwise_xor(_lane_reduce(jnp.max, hi[g]), _INT_MIN)
        free = jnp.bitwise_xor(lo_u, hi_u)
        for s in (1, 2, 4, 8, 16):  # every bit at or below the first that differs
            free = jnp.bitwise_or(free, lax.shift_right_logical(free, s))
        free = jnp.where(keep_all[g], 0, free)
        ans.append(jnp.bitwise_and(lo_u, jnp.bitwise_not(free)))
        done.append(keep_all[g].astype(jnp.int32))
        spread.append(lax.shift_right_logical(free, 1))
    # 2**(m - 1) - 1 for the widest token's m free bits.
    top = jnp.max(functools.reduce(jnp.bitwise_or, spread))
    first_bit = jnp.int32(0)
    for p in range(31):
        first_bit = first_bit + (lax.shift_right_logical(top, p) > 0).astype(jnp.int32)

    def step(bit, ans, done):
        one = jnp.where(bit >= 0, jnp.left_shift(jnp.int32(1), jnp.maximum(bit, 0)), 0)
        new_ans, new_done = [], []
        for g in range(groups):
            cand = jnp.bitwise_or(ans[g], one)
            t = jnp.bitwise_xor(cand, _INT_MIN)
            cnt = _row_count([(v >= t).astype(jnp.int32) for v in tiles(g)])
            new_ans.append(jnp.where(cnt >= k, cand, ans[g]))
            new_done.append(jnp.maximum(done[g], (cnt == k).astype(jnp.int32)))
        return tuple(new_ans), tuple(new_done)

    def cond(carry):
        bit, _, done = carry
        return jnp.logical_and(bit >= 0, jnp.min(_tree_sum(list(done))) < groups)

    def body(carry):  # steps past bit 0 change nothing
        bit, ans, done = carry
        for _ in range(_STEPS_PER_CHECK):
            ans, done = step(bit, ans, done)
            bit = bit - 1
        return bit, ans, done

    _, ans, _ = lax.while_loop(cond, body, (first_bit, tuple(ans), tuple(done)))

    gates, thresh, need, partial = [], [], [], []
    for g in range(groups):
        t = jnp.bitwise_xor(ans[g], _INT_MIN)
        c_gt = _row_count([(v > t).astype(jnp.int32) for v in tiles(g)])
        c_ge = _row_count([(v >= t).astype(jnp.int32) for v in tiles(g)])
        part = jnp.logical_and(jnp.logical_not(keep_all[g]), c_ge > k)
        # key > gate: every valid key; or every key >= t (t > -inf here); or,
        # with ties to split, the keys above t (ties added in order).
        gates.append(jnp.where(keep_all[g], KEY_NEG_INF, jnp.where(part, t, t - 1)))
        thresh.append(t)
        need.append((k - c_gt).astype(jnp.float32))
        partial.append(part)
    return gates, thresh, need, partial


def _write_masks(
    o_ref, key_ref, word_ref, gates, thresh, need, partial, *, b, dcp, k, slot_words
):
    chunks, groups = k // _LANE, _cdiv(b, _SUB)
    lane = lax.broadcasted_iota(jnp.int32, (_SUB, _LANE), 1)
    upper = (
        lax.broadcasted_iota(jnp.int32, (_LANE, _LANE), 0)
        <= lax.broadcasted_iota(jnp.int32, (_LANE, _LANE), 1)
    ).astype(jnp.float32)
    # Candidate `j = 128 c + l` is bit `8 * (c % 4) + l // 16` of word
    # `(c // 4) * 16 + l % 16`.
    shifts = [8 * q + lane // _WORD_LANES for q in range(4)]
    tile_rows = slot_words // _TILE

    def ties_before(g, r):  # ties at the threshold in the ranks before r
        if r == 0:
            return jnp.zeros((_SUB, _LANE), jnp.float32)
        eq = [
            (v == thresh[g]).astype(jnp.float32)
            for v in _tiles(key_ref, g, b=b, dcp=dcp, k=k, ranks=range(r))
        ]
        return _row_count(eq)

    def write(with_ties: bool):
        for r in range(dcp):
            for g in range(groups):
                carry = ties_before(g, r) if with_ties else None
                words = jnp.zeros((_SUB, _LANE), jnp.int32)
                for v in range(chunks // 4):
                    packed = jnp.zeros((_SUB, _LANE), jnp.int32)
                    for q in range(4):
                        off = ((r * chunks + 4 * v + q) * groups + g) * _SUB
                        key = key_ref[pl.ds(off, _SUB), :]
                        sel = key > gates[g]
                        if with_ties:
                            assert carry is not None  # set above with ties
                            eq = key == thresh[g]
                            # Inclusive rank of each tie in flat order.
                            rank = carry + jnp.dot(
                                eq.astype(jnp.float32),
                                upper,
                                preferred_element_type=jnp.float32,
                            )
                            take = jnp.logical_and(eq, rank <= need[g])
                            sel = jnp.logical_or(sel, jnp.logical_and(partial[g], take))
                            carry = jnp.broadcast_to(
                                rank[:, _LANE - 1 :], (_SUB, _LANE)
                            )
                        packed = jnp.bitwise_or(
                            packed, jnp.left_shift(sel.astype(jnp.int32), shifts[q])
                        )
                    for s in (64, 32, 16):  # OR the lanes congruent mod 16
                        packed = jnp.bitwise_or(packed, pltpu.roll(packed, s, 1))
                    words = jnp.where(lane // _WORD_LANES % 4 == v, packed, words)
                word_ref[pl.ds(g * _SUB, _SUB), :] = words
            # Two tokens' 64 words per 128-lane row: token 2i on the left half.
            for t in range(tile_rows):
                even = word_ref[pl.ds(2 * t * _SUB, _SUB, stride=2), :]
                odd = word_ref[pl.ds(2 * t * _SUB + 1, _SUB, stride=2), :]
                o_ref[pl.ds((r * tile_rows + t) * _SUB, _SUB), :] = jnp.where(
                    lane < _LANE // 2, even, odd
                )

    word_ref[...] = jnp.zeros(word_ref.shape, jnp.int32)
    any_partial = _tree_sum([p.astype(jnp.int32) for p in partial])
    lax.cond(
        jnp.sum(any_partial) > 0,
        functools.partial(write, True),
        functools.partial(write, False),
    )


@functools.partial(jax.jit, static_argnames=("k", "num_rows", "dcp_size", "slot_words"))
def tc_topk_dcp_bitmask(
    scores: jax.Array,  # f32 (or its i32 bits)[dcp_size * num_rows * k], rank-major
    k: int,
    *,
    num_rows: int,
    dcp_size: int,
    slot_words: int,
) -> jax.Array:  # i32[dcp_size * slot_words]
    """`sparsecore_topk_dcp_bitmask` on the TensorCore, bit-identical winners.

    Words past each rank's `num_rows * k / 32` are zero (the SparseCore kernel
    leaves them unwritten; no consumer reads them).
    """
    b = num_rows
    if not tc_bitmask_fits(b, dcp_size, k, slot_words):
        raise ValueError(
            f"tc bitmask unsupported for b={b}, dcp_size={dcp_size}, k={k},"
            f" slot_words={slot_words}"
        )
    if scores.shape != (dcp_size * b * k,):
        raise ValueError(
            f"Expected scores shape {(dcp_size * b * k,)}, got {scores.shape}"
        )
    if scores.dtype not in (jnp.float32, jnp.int32):
        raise ValueError(f"Expected f32 scores or their i32 bits, got {scores.dtype}")
    groups = _cdiv(b, _SUB)
    seg_rows = b * k // _LANE
    out = pl.pallas_call(
        functools.partial(_kernel, b=b, dcp=dcp_size, k=k, slot_words=slot_words),
        out_shape=jax.ShapeDtypeStruct(
            (dcp_size * slot_words // _LANE, _LANE), jnp.int32
        ),
        grid=(dcp_size,),
        in_specs=[pl.BlockSpec((seg_rows, _LANE), lambda r: (r, 0))],
        out_specs=pl.BlockSpec(
            (dcp_size * slot_words // _LANE, _LANE), lambda r: (0, 0)
        ),
        scratch_shapes=[
            pltpu.VMEM((dcp_size * k // _LANE * groups * _SUB, _LANE), jnp.int32),
            pltpu.VMEM((slot_words // _TILE * 2 * _SUB, _LANE), jnp.int32),
            pltpu.VMEM((3 * groups * _SUB, _LANE), jnp.int32),
        ],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        name=f"tc_topk_bitmask_b{b}_d{dcp_size}_k{k}",
    )(scores.reshape(-1, _LANE))  # a free view of the flat scores
    return out.reshape(-1)
