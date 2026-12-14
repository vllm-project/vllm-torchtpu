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
"""QSA decode indexer on the TensorCore: score, exact top-K, compaction (no scalar
loop).

Stock semantics (`kernels/qwen4_exp`, `streamindex_topk` decode path):

  iq      = index_rope(gemma_norm(mixed @ W_idx[:, :512] per head, idx_q_ln))   [rows,
  4, 128]
  score_g = sum_h relu(iq_h . ck_g) * 128^-0.5     over complete groups g < n_vis = len
  // 4
  sel     = top-K of score (ties -> lower group id); n_vis <= K selects every visible
  group

Selection (measured exact on every row, ~2 µs/row): bisection on the f32
bit pattern with per-row counts as a vector, a tie-break bisection on ids, then
compaction
by matmuls: in-row ranks `P = sel @ U`, row offsets `O = c @ Us`, the row of output slot
j by
a compare-and-count, that row's ranks by a one-hot matmul, the lane by another count.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from vllm_torchtpu.megakernel.core.ops import BF16, F32, I32, rmsnorm
from vllm_torchtpu.megakernel.core.ops import round_bf16 as rnd

IDX_HEADS, IDX_DIM = 4, 128


def _next_toward(x: jax.Array, up: jax.Array, bitcast: Any) -> jax.Array:
    """`nextafter(x, +inf if up else -inf)` for finite nonzero f32 `x`, by bit
    arithmetic."""
    b = bitcast(x, I32)
    pos = (
        x > 0
    )  # magnitude grows toward +inf for x > 0 (logic ops: Mosaic rejects bool selects)
    inc = (pos & up) | (~pos & ~up)
    return bitcast(jnp.where(inc, b + 1, b - 1), F32)


def fma_bf16(a: jax.Array, b: jax.Array, c: jax.Array, bitcast: Any) -> jax.Array:
    """Stock `_fma`: BF16 of the exact `a * b + c` (two-sum residual breaks BF16
    ties).
    """
    product = a * b
    high = product + c
    z = high - product
    residual = (product - (high - z)) + (c - z)
    tie = (bitcast(high, I32) & 0xFFFF) == 0x8000
    adj = jnp.where(
        tie & (residual != 0), _next_toward(high, residual > 0, bitcast), high
    )
    return rnd(adj)


def index_rope(
    x: jax.Array, cos: jax.Array, sin: jax.Array, rot: int, bitcast: Any
) -> jax.Array:
    """Stock `index_rope`: `[B(a c - B(b s)), B(a s + B(b c)), x[rot:]]` on rows
    of `x`.
    """
    half = rot // 2
    a, b = x[:, :half], x[:, half:rot]
    y1 = fma_bf16(a, cos, -rnd(b * sin), bitcast)
    y2 = fma_bf16(a, sin, rnd(b * cos), bitcast)
    return jnp.concatenate((y1, y2, x[:, rot:]), axis=-1)


def index_query(
    y: jax.Array, iqn: jax.Array, cos, sin, rot: int, eps: float, bitcast
) -> list:
    """Per head `[rows, 128]` BF16-valued queries from the projection `y [rows,
    >=512]`.
    """
    out = []
    for h in range(IDX_HEADS):
        q = rmsnorm(y[:, h * IDX_DIM : (h + 1) * IDX_DIM], iqn, eps, zero_centered=True)
        out.append(index_rope(q, cos, sin, rot, bitcast))
    return out


def score_rows(qr: jax.Array, ck: jax.Array) -> jax.Array:
    """`[T, G]` scores of `T` rows: `qr [T*4, 128]` (row-major over heads), `ck [G,
    128]`."""
    st = jax.lax.dot_general(
        qr, ck, (((1,), (1,)), ((), ())), preferred_element_type=F32
    )
    T = qr.shape[0] // IDX_HEADS
    return (jnp.maximum(st, 0.0) * IDX_DIM**-0.5).reshape(T, IDX_HEADS, -1).sum(axis=1)


def thresholds(
    bits: jax.Array,
    ids: jax.Array,
    nv: jax.Array,
    K: int,
    G: int,
    *,
    fast: bool = False,
    tie_skip: bool = False,
    early_exit: tuple = (),
):
    """Per-row `(thr, tmax)` [R, 1, 1] for bit patterns `bits [R, S, 128]` (-1 =
    invisible).

    `fast` (VLLM_TPU_MK_INDEXER_FAST_THR, when `S = bits.shape[1] <= 1023`): packs
    three 10-bit per-lane counters into `int32` to cut `S`-reductions to 15+1
    (radix-4, 2 bits/step, vs 31 plain or 46 un-packed radix-2), fuses
    `(bits > thr)` and `(bits == thr)` into one reduction, skips the tie search
    via `lax.cond` unless a row truncates a tie, and uses radix-4 packed tie
    bisection. Bit-exact against the plain passes.

    Plain passes only (`fast` off or not applicable), VLLM_TPU_MK_QSA_THR_FAST:
    `tie_skip`: the id bisection runs only when some row's tie at `thr` is truncated
    (`tmax` reads `t` only then). `early_exit = (bit, every)`: the value passes from
    `bit` down run in a `while_loop` (`every` passes per trip) that stops once every
    row over `K` has `cnt(bits >= lo) == K`: `{bits >= lo}` is then exactly the top-K
    set, no tie is truncated (`tmax = G`), and the compaction's `b >= lo` selects the
    same groups in the same order as `b >= thr`. Both: same selection as the plain
    passes."""
    cnt = lambda m: jnp.sum(m.astype(I32), axis=(1, 2), keepdims=True)  # noqa: E731
    over = nv > K
    use_fast = bool(fast) and bits.shape[1] <= 1023
    lo = jnp.zeros(nv.shape, I32)
    if use_fast:
        # Three 10-bit counters per int32 lane (`S <= 1023` guarantees no carry and
        # bits 30/31 stay 0 so there is no signed overflow).
        for b in range(29, -1, -2):
            c1 = lo | (1 << b)
            c2 = lo | (2 << b)
            c3 = lo | (3 << b)
            w = (
                (bits >= c1).astype(I32)
                + ((bits >= c2).astype(I32) << 10)
                + ((bits >= c3).astype(I32) << 20)
            )
            s1 = jnp.sum(w, axis=1, keepdims=True)
            n1 = jnp.sum(s1 & 0x3FF, axis=2, keepdims=True)
            n2 = jnp.sum((s1 >> 10) & 0x3FF, axis=2, keepdims=True)
            n3 = jnp.sum(s1 >> 20, axis=2, keepdims=True)
            lo = jnp.where(
                n3 >= K, c3, jnp.where(n2 >= K, c2, jnp.where(n1 >= K, c1, lo))
            )
        lo = jnp.where(cnt(bits >= (lo | 1)) >= K, lo | 1, lo)
    elif early_exit:
        lo = _value_passes_early(bits, cnt, over, K, *early_exit)
    else:
        for b in range(30, -1, -1):
            cand = lo | (1 << b)
            lo = jnp.where(cnt(bits >= cand) >= K, cand, lo)
    thr = jnp.where(over, lo, 0)
    eq = bits == thr
    if use_fast:
        s_ge = jnp.sum(
            (bits > thr).astype(I32) + (eq.astype(I32) << 10),
            axis=1,
            keepdims=True,
        )
        need = K - jnp.sum(s_ge & 0x3FF, axis=2, keepdims=True)
        eq_cnt = jnp.sum((s_ge >> 10) & 0x3FF, axis=2, keepdims=True)
        nb = int(G - 1).bit_length()

        def ties_fast() -> jax.Array:
            t = jnp.zeros(nv.shape, I32)
            top = nb
            if top % 2:
                cand = t | (1 << (top - 1))
                t = jnp.where(cnt(eq & (ids < cand)) < need, cand, t)
                top -= 1
            for b in range(top - 2, -1, -2):
                c1 = t | (1 << b)
                c2 = t | (2 << b)
                c3 = t | (3 << b)
                w = (
                    (eq & (ids < c1)).astype(I32)
                    + ((eq & (ids < c2)).astype(I32) << 10)
                    + ((eq & (ids < c3)).astype(I32) << 20)
                )
                s1 = jnp.sum(w, axis=1, keepdims=True)
                n1 = jnp.sum(s1 & 0x3FF, axis=2, keepdims=True)
                n2 = jnp.sum((s1 >> 10) & 0x3FF, axis=2, keepdims=True)
                n3 = jnp.sum(s1 >> 20, axis=2, keepdims=True)
                t = jnp.where(
                    n3 < need,
                    c3,
                    jnp.where(n2 < need, c2, jnp.where(n1 < need, c1, t)),
                )
            return t

        trunc = over & (eq_cnt > need)
        t = jax.lax.cond(
            jnp.max(trunc.astype(I32)) > 0,
            ties_fast,
            lambda: jnp.zeros(nv.shape, I32),
        )
        return thr, jnp.where(trunc, t, G)
    need = K - cnt(bits > thr)

    def ties() -> jax.Array:
        t = jnp.zeros(nv.shape, I32)
        for b in range(int(G - 1).bit_length() - 1, -1, -1):
            cand = t | (1 << b)
            t = jnp.where(cnt(eq & (ids < cand)) < need, cand, t)
        return t

    if not (tie_skip or early_exit):  # the original trace order: ties, then tmax
        t = ties()
        return thr, jnp.where(over & (cnt(eq) > need), t, G)
    trunc = over & (cnt(eq) > need)
    if tie_skip:
        t = jax.lax.cond(
            jnp.max(trunc.astype(I32)) > 0, ties, lambda: jnp.zeros(nv.shape, I32)
        )
    else:
        t = ties()
    return thr, jnp.where(trunc, t, G)


def _exact_top(n_ge: jax.Array, K: int) -> jax.Array:
    """Early-exit test of a row: its `{bits >= lo}` holds exactly `K` groups."""
    return n_ge == K


def _value_passes_early(bits, cnt, over, K: int, bit: int, every: int) -> jax.Array:
    """`thresholds`' value bisection (`lo`): static passes above `bit`, then a
    `while_loop` of `every` passes per trip from `bit` down that stops when no row over
    `K` is pending. A row that is done and keeps going only moves `lo` up toward its
    K-th value (same top-K set), so the stop granularity does not change the
    selection."""
    assert 0 <= bit <= 30 and every >= 1 and (bit + 1) % every == 0, (bit, every)
    lo = jnp.zeros(over.shape, I32)
    n_ge = jnp.full(over.shape, -1, I32)  # unknown count: never "done"
    for b in range(30, bit, -1):
        cand = lo | (1 << b)
        n = cnt(bits >= cand)
        lo, n_ge = jnp.where(n >= K, cand, lo), jnp.where(n >= K, n, n_ge)

    def cond(c: Any) -> Any:
        b, _, n_ge = c
        pending = over & jnp.logical_not(_exact_top(n_ge, K))
        return (b >= 0) & (jnp.max(pending.astype(I32)) > 0)

    def body(c: Any) -> Any:
        b, lo, n_ge = c
        for i in range(every):
            cand = lo | jnp.left_shift(jnp.int32(1), b - i)
            n = cnt(bits >= cand)
            lo, n_ge = jnp.where(n >= K, cand, lo), jnp.where(n >= K, n, n_ge)
        return b - every, lo, n_ge

    return jax.lax.while_loop(cond, body, (jnp.int32(bit), lo, n_ge))[1]


def compact_row(b, th, tm, nv, K: int, consts: tuple) -> jax.Array:
    """Selected group ids of one row as a lane-major `[1, K]` int32 (slots past the
    count: 0).

    `b [S, 128]` bit patterns (-1 = invisible), `th / tm / nv` `[1, 1]`.
    """
    U, Us, jcol, srow, lid = consts
    S = b.shape[0]
    ov = nv > K
    sel = (ov & ((b > th) | ((b == th) & (lid <= tm)))) | (~ov & (b >= 0))
    P = jnp.dot(sel.astype(F32).astype(BF16), U, preferred_element_type=F32)
    c_row = jnp.transpose(jnp.broadcast_to(P[:, 127:128], (S, 128)))[0:1, :]
    O_row = exclusive_prefix(c_row, Us)
    E_row = O_row + c_row
    jf = jcol.astype(F32)
    r_j = jnp.sum((E_row <= jf).astype(I32), axis=1, keepdims=True)
    oh = srow == r_j
    Pg = jnp.dot(
        oh.astype(F32).astype(BF16), P.astype(BF16), preferred_element_type=F32
    )
    O_rj = jnp.sum(jnp.where(oh, O_row, 0.0), axis=1, keepdims=True)
    lane_j = jnp.sum((Pg <= jf - O_rj).astype(I32), axis=1, keepdims=True)
    # Slots past the row's count hold group 0, so DMAs issued for them stay in bounds.
    idc = jnp.where(jcol < jnp.minimum(nv, K), r_j * 128 + lane_j, 0).astype(F32)
    return jnp.transpose(jnp.broadcast_to(idc, (K, 128)))[0:1, :].astype(I32)


def exclusive_prefix(c_row: jax.Array, us: jax.Array) -> jax.Array:
    """Exclusive prefix sum `[1, S]` of the per-sublane-row counts `c_row [1, S]` (each
    <= 128,
    exact in BF16): one `[1, 128] x [128, 128]` strict-triangular matmul per 128-lane
    chunk plus
    the running total of the chunks before it (f32 integers: exact). Replaces the `[S,
    S]` strict
    triangle, whose VMEM grows with S^2 (0.5 MiB at S = 512, 262K contexts). An S that
    is not a
    multiple of 128 (small test / 32K-cap shapes) keeps the one `[S, S]` matmul."""
    S = c_row.shape[1]
    if S % 128:
        si = jax.lax.broadcasted_iota(I32, (S, S), 0)
        sj = jax.lax.broadcasted_iota(I32, (S, S), 1)
        return jnp.dot(
            c_row.astype(BF16), (si < sj).astype(BF16), preferred_element_type=F32
        )
    out, carry = [], jnp.zeros((1, 1), F32)
    for c in range(c_row.shape[1] // 128):
        x = c_row[:, c * 128 : (c + 1) * 128]
        out.append(jnp.dot(x.astype(BF16), us, preferred_element_type=F32) + carry)
        carry = carry + jnp.sum(x, axis=1, keepdims=True)
    return out[0] if len(out) == 1 else jnp.concatenate(out, axis=1)


def compact_consts(S: int, K: int) -> tuple:
    li = jax.lax.broadcasted_iota(I32, (128, 128), 0)
    lj = jax.lax.broadcasted_iota(I32, (128, 128), 1)
    return (
        (li <= lj).astype(BF16),
        (li < lj).astype(BF16),  # 128-lane strict triangle of `exclusive_prefix`
        jax.lax.broadcasted_iota(I32, (K, 1), 0),
        jax.lax.broadcasted_iota(I32, (1, S), 1),
        jax.lax.broadcasted_iota(I32, (S, 128), 0) * 128
        + jax.lax.broadcasted_iota(I32, (S, 128), 1),
    )


# ---------------------------------------------------------------- reference
def topk_reference(scores: np.ndarray, nvis: int, K: int) -> list[int]:
    """Stock selection: top-K by score, ties to the lower id, over ids < nvis."""
    s = np.asarray(scores[:nvis], np.float32)
    return np.lexsort((np.arange(nvis), -s))[:K].tolist()
