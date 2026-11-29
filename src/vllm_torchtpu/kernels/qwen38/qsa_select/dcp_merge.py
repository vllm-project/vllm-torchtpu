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
"""Exact global top-k of a DCP pair's local top-k lists, one TensorCore Pallas kernel.

Every global winner is in its owner's local list, so the pair's 2k candidates hold
the global top-k. Order is raw f32-bit order (-0.0 below +0.0), ties toward the lower
group id, as the SparseCore top-k.

Per row tile of TR rows (rows on lanes, the 2*k candidates on sublanes):
  1. key = monotone f32-bit key; invalid (unfilled or <= -inf key) -> INT_MIN
  2. radix select below the bits an exact [lo, hi] bracket shares: kth = k-th
     largest key over valid
  3. strict/tied counts -> quota; ambiguous rows -> binary search on pos for
     the quota-th smallest tied pos (lower group id wins), only if any row
     of the tile is ambiguous
  4. each list's winners in list order, -1 elsewhere (a key <= KEY_NEG_INF is
     never taken).
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EMPTY = int(np.iinfo(np.int32).max)
ALL_TIES = EMPTY - 1
INT_MIN = int(np.iinfo(np.int32).min)
BITS_NEG_INF = int(np.array(-np.inf, np.float32).view(np.int32))
KEY_NEG_INF = int(np.int32(BITS_NEG_INF) ^ np.int32(0x7FFFFFFF))
SUB = 8


def _mono(bits):
    return jnp.bitwise_xor(bits, jnp.bitwise_and(jnp.right_shift(bits, 31), 0x7FFFFFFF))


def _count(mask):
    # mask (R8, 8, L) bool -> (1, L) int32 counts over the candidate axes
    m = mask.astype(jnp.int32)
    return jnp.sum(jnp.sum(m, axis=0), axis=0, keepdims=True)


def _kernel(vals_ref, pos_ref, out_ref, *, k):
    d, tr, w = vals_ref.shape
    parts_b, parts_p = [], []
    for r in range(d):
        parts_b.append(pltpu.bitcast(vals_ref[r], jnp.int32).T)  # (w, tr)
        parts_p.append(pos_ref[r].T)
    bits = jnp.concatenate(parts_b, axis=0).reshape(d * w // SUB, SUB, tr)
    pos = jnp.concatenate(parts_p, axis=0).reshape(d * w // SUB, SUB, tr)
    filled = pos != EMPTY
    key = _mono(bits)  # keep_mask's key (filled entries)
    valid = filled & (key > KEY_NEG_INF)
    skey = jnp.where(valid, key, INT_MIN)

    # 2. k-th largest skey: unsigned-space binary search from the MSB.
    def bit(i, ans):
        cand = ans | jnp.left_shift(jnp.int32(1), 31 - i)
        thr = jnp.bitwise_xor(cand, INT_MIN)
        c = _count(skey >= thr[None])
        return jnp.where(c >= k, cand, ans)

    # kth lies in [lo, hi] (lo: min of a list of k valid keys; hi: max). lo steps to the
    # next key if that keeps count >= k; the search then skips the bits lo, hi share.
    nvalid = _count(valid)
    per = w // SUB
    lo = jnp.full((1, tr), INT_MIN, jnp.int32)
    for r in range(d):
        v_r, k_r = valid[r * per : (r + 1) * per], skey[r * per : (r + 1) * per]
        mn = jnp.min(jnp.min(jnp.where(v_r, k_r, EMPTY), axis=0), axis=0, keepdims=True)
        lo = jnp.where(_count(v_r) >= k, jnp.maximum(lo, mn), lo)
    hi = jnp.max(jnp.max(skey, axis=0), axis=0, keepdims=True)
    above = jnp.where(skey > lo[None], skey, EMPTY)
    nxt = jnp.min(jnp.min(above, axis=0), axis=0, keepdims=True)
    step = (nxt <= hi) & (_count(skey >= nxt[None]) >= k)
    lo = jnp.where(step, nxt, lo)
    hi = jnp.where(
        step & (nvalid >= k), hi, lo
    )  # short rows keep every key: kth unused
    ul = jnp.bitwise_xor(lo, INT_MIN)
    common = jax.lax.clz(jnp.bitwise_xor(ul, jnp.bitwise_xor(hi, INT_MIN)))
    low = jnp.where(common >= 32, 0, jax.lax.shift_right_logical(jnp.int32(-1), common))
    ans = jax.lax.fori_loop(jnp.min(common), 32, bit, ul & ~low)
    kth = jnp.bitwise_xor(ans, INT_MIN)  # (1, tr)
    full = nvalid >= k
    strict = filled & (key > kth[None])
    tied = filled & (key == kth[None])
    quota = k - _count(strict)
    ambiguous = full & (_count(tied) > quota)

    def lowest_ties():
        q = quota

        def tbit(i, cut):
            trial = cut + jnp.left_shift(jnp.int32(1), 30 - i)
            below = _count(tied & (pos < trial[None]))
            return jnp.where(below < q, trial, cut)

        # bits above the largest tied position can never be taken: skip them (exact).
        maxp = jnp.max(jnp.where(tied, pos, 0))
        nb = sum((maxp >= (1 << b)).astype(jnp.int32) for b in range(31))
        return jax.lax.fori_loop(31 - nb, 31, tbit, jnp.zeros((1, tr), jnp.int32))

    cut = jax.lax.cond(
        jnp.any(ambiguous), lowest_ties, lambda: jnp.zeros((1, tr), jnp.int32)
    )
    thr_pos = jnp.where(ambiguous & full, cut, ALL_TIES)
    fullb = jnp.broadcast_to(full[None], key.shape)
    keep_full = (key > kth[None]) | ((key == kth[None]) & (pos <= thr_pos[None]))
    keep = filled & (
        (fullb & keep_full) | (jnp.logical_not(fullb) & (key >= KEY_NEG_INF))
    )
    # The winners of every list in list order (-1 elsewhere), [tr, d * w].
    out_ref[...] = jnp.where(keep, pos, -1).reshape(d * w, tr).T


@functools.partial(jax.jit, static_argnames=("block_topk", "tr"))
def dcp_keep_lists(vals_pair, pos_pair, block_topk, *, tr=128):
    """Exact top-block_topk merge of d lists: [t, d * w], list r's
    winners at columns [r * w, (r + 1) * w) in its list order, -1 elsewhere. Ascending
    lists stay ascending runs (block_sparse_gqa_prefill selection_runs=d)."""
    d, t, w = vals_pair.shape
    if t % tr:
        raise ValueError(f"rows {t} must be a multiple of {tr}")
    return pl.pallas_call(
        functools.partial(_kernel, k=block_topk),
        grid=(t // tr,),
        in_specs=[
            pl.BlockSpec((d, tr, w), lambda i: (0, i, 0)),
            pl.BlockSpec((d, tr, w), lambda i: (0, i, 0)),
        ],
        out_specs=pl.BlockSpec((tr, d * w), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((t, d * w), jnp.int32),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
    )(vals_pair, pos_pair)
