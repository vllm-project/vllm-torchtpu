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
"""EP-sharded exact candidate sampling and rejection verification in JAX.

Under ``TPU_DP_VOCAB_PARALLEL``, the LM head is sharded over all
``EP = DP * TP`` ranks (``ep_rank = dp_rank * TP + tp_rank``), so each rank
projects ``[DP * R, V_shard]`` local logits for every DP engine's ``R`` rows.
Gathering full ``[R, V]`` logits over EP transfers ``R * V * 2`` bytes per rank
and runs full-vocab bisection, softmax, and RNG on every step.

Instead, each EP rank extracts:
  1. Per-row exact local greedy ``(max_raw, argmax)``;
  2. Per-row exact temperature-scaled ``(max_scaled, sum_exp)``;
  3. Per-row exact top-``kc`` raw logits, their column IDs, and the shard's
     ``kc``-th largest logit (an exact upper bound on every omitted token).

A single tiny EP ``all_to_all`` exchanges these summaries (~100-230 KB vs
14.9 MB at ``R=48, V=154880``). Each rank reconstructs the exact global softmax
normalizer ``Z`` across all ``V`` tokens and evaluates exact global
probabilities ``p_i = exp(x_i - M) / Z`` on the ``W = EP * kc`` merged
candidates, then checks exactness per row:
  - greedy (``T <= SAMPLING_EPS``): always exact (uses exact global argmax);
  - ``top_k > 0``: exact iff ``top_k <= W`` and the ``top_k``-th candidate
    strictly exceeds the maximum unseen shard boundary ``B_x``;
  - ``top_k <= 0, top_p < 1.0``: exact iff the probability mass of candidates
    strictly above ``B_p = exp(B_x - M) / Z`` is at least ``top_p + margin``
    and the ``top_p`` cutoff ``tau_p > B_p`` (so zero tokens outside the
    candidates survive ``top_p`` masking, and any omitted draft token has exact
    post-mask probability ``0``);
  - ``pure_temp`` (``top_k <= 0, top_p >= 1.0``), any ``+inf``/``NaN`` logit, or
    any row failing the check: all EP ranks synchronously enter the in-program
    ``lax.cond`` full-vocab fallback, guaranteeing 100% lossless mathematical
    equivalence on every input distribution without host synchronization.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

MASKED_LOGIT_VALUE = -1e12
SAMPLING_EPS = 1e-5
_INT32_MAX = (1 << 31) - 1
_HEADER_WORDS = 6
_TOPP_EXACT_MARGIN = 1e-5
_INVALID_BF16_ORDER_KEY = -(1 << 15)


def default_candidates_per_shard(ep_size: int, shard_vocab: int) -> int:
    """Derives per-shard candidate count ``kc`` from EP size and shard width.

    Targets ~512 merged candidates at small EP (EP<=8, e.g. 64/shard on EP8)
    and ~1024 merged candidates at large EP (EP>=16, e.g. 32/shard on EP32),
    clamped to ``shard_vocab``.
    """
    target_total = 1024 if ep_size >= 16 else 512
    kc = max(16, min(128, target_total // max(ep_size, 1)))
    return min(kc, shard_vocab)


def _ep_all_to_all(
    send: jax.Array,
    axis_name: str,
    ep_order: tuple[int, ...] | None,
) -> jax.Array:
    """``lax.all_to_all`` indexed by logical EP rank even when the EP mesh is
    ordered by physical TPU device ID (``ep_order != identity``)."""
    ep_size = send.shape[0]
    identity = ep_order is None or ep_order == tuple(range(ep_size))
    if identity:
        return lax.all_to_all(send, axis_name, split_axis=0, concat_axis=0, tiled=False)
    assert ep_order is not None
    order_arr = jnp.asarray(ep_order, dtype=jnp.int32)
    inv_order = [0] * ep_size
    for mesh_idx, ep_rank in enumerate(ep_order):
        inv_order[ep_rank] = mesh_idx
    inv_arr = jnp.asarray(inv_order, dtype=jnp.int32)
    # Mesh slot m belongs to ep_rank = ep_order[m].
    recv_mesh = lax.all_to_all(
        send[order_arr], axis_name, split_axis=0, concat_axis=0, tiled=False
    )
    return recv_mesh[inv_arr]


def _extract_shard_topk_bf16_radix(
    local_bf16: jax.Array,
    valid_col: jax.Array,
    kc: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Exact 3-stage BF16 4-bit radix top-``kc`` over ``[rows, shard_vocab]``.

    Uses 128-lane and 16-sublane block maxima with MXU-friendly one-hot gathers
    and exact 4-pass 4-bit radix selection over BF16 order keys. Masked or
    non-finite slots receive sentinel key ``-32768`` (strictly below
    ``order_key(bf16.min) = -32640``) so valid ``bf16.min`` entries never
    collide with ``-inf``/padding. Guarantees every omitted finite element in
    the shard is ``<= boundary``.
    """
    rows, width0 = local_bf16.shape
    lanes = 128
    sub = 16
    pad = (-width0) % lanes
    # Replace masked / non-finite entries with finite bf16.min in the value
    # array so the MXU one-hot chunk gather never computes 0.0 * (-inf) = NaN,
    # while tracking exact validity separately via sentinel order key -32768.
    bf16_min = jnp.asarray(jnp.finfo(jnp.bfloat16).min, dtype=jnp.bfloat16)
    finite_valid = valid_col & jnp.isfinite(local_bf16)
    x = jnp.where(finite_valid, local_bf16, bf16_min)
    if pad:
        x = jnp.pad(x, ((0, 0), (0, pad)), constant_values=bf16_min)
        v = jnp.pad(finite_valid, ((0, 0), (0, pad)), constant_values=False)
    else:
        v = finite_valid
    width = width0 + pad

    def order_key(a: jax.Array, mask: jax.Array) -> jax.Array:
        bits = lax.bitcast_convert_type(a, jnp.int16).astype(jnp.int32)
        key = jnp.where(bits < 0, bits ^ 0x7FFF, bits)
        return jnp.where(mask, key, _INVALID_BF16_ORDER_KEY)

    def kth_key(keys: jax.Array, k: int) -> jax.Array:
        t = jnp.full(keys.shape[:-1], _INVALID_BF16_ORDER_KEY, jnp.int32)
        digits = 1 + lax.broadcasted_iota(
            jnp.int32, (1,) * (keys.ndim - 1) + (15,), keys.ndim - 1
        )
        for shift in (12, 8, 4, 0):
            trial = t[..., None] + (digits << shift)
            cnt = jnp.sum(
                (keys[..., None, :] >= trial[..., None]).astype(jnp.int32), axis=-1
            )
            t = t + (jnp.sum((cnt >= k).astype(jnp.int32), axis=-1) << shift)
        return t

    def cumsum01(a: jax.Array) -> jax.Array:
        n = a.shape[-1]
        i = lax.broadcasted_iota(jnp.int32, (n, n), 0)
        j = lax.broadcasted_iota(jnp.int32, (n, n), 1)
        upper = (i <= j).astype(jnp.bfloat16)
        return jnp.dot(
            a.astype(jnp.bfloat16), upper, preferred_element_type=jnp.float32
        ).astype(jnp.int32)

    def select_top(keys: jax.Array, k: int) -> jax.Array:
        t = kth_key(keys, k)[:, None]
        above = keys > t
        need = k - jnp.sum(above.astype(jnp.int32), axis=-1, keepdims=True)
        tie = keys == t
        chosen = above | (tie & (cumsum01(tie.astype(jnp.int32)) <= need))
        slot = cumsum01(chosen.astype(jnp.int32)) - 1
        slots = lax.broadcasted_iota(jnp.int32, (1, k, 1), 1)
        return chosen[:, None, :] & (slot[:, None, :] == slots)

    def pick_i32(oh: jax.Array, vals: jax.Array, fill: int) -> jax.Array:
        return jnp.max(jnp.where(oh, vals[:, None, :], fill), axis=-1)

    def pick_bf16(oh: jax.Array, vals: jax.Array) -> jax.Array:
        return jnp.max(jnp.where(oh, vals[:, None, :], bf16_min), axis=-1)

    def pick_bool(oh: jax.Array, mask: jax.Array) -> jax.Array:
        return jnp.any(oh & mask[:, None, :], axis=-1)

    def gather_chunks(oh: jax.Array, chunks: jax.Array) -> jax.Array:
        return jnp.einsum(
            "rkm,rmc->rkc",
            oh.astype(jnp.bfloat16),
            chunks,
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)

    m1 = width // lanes
    per = lanes // sub
    x1 = x.reshape(rows, m1, lanes)
    k_all = order_key(x, v).reshape(rows, m1, per, sub)
    sub_max = jnp.max(k_all, axis=-1)
    chunk_max = jnp.max(sub_max, axis=-1)
    if m1 > kc:
        oh1 = select_top(chunk_max, kc)
        chunk1 = pick_i32(oh1, lax.broadcasted_iota(jnp.int32, (rows, m1), 1), -1)
        s1 = gather_chunks(oh1, x1)
        s1_sub_max = jnp.take_along_axis(sub_max, chunk1[:, :, None], axis=1)
    else:
        chunk1 = lax.broadcasted_iota(jnp.int32, (rows, m1), 1)
        s1 = x1
        s1_sub_max = sub_max

    m2 = s1.shape[1] * per
    x2 = s1.reshape(rows, m2, sub)
    oh2 = select_top(s1_sub_max.reshape(rows, m2), kc)
    chunk2 = pick_i32(oh2, lax.broadcasted_iota(jnp.int32, (rows, m2), 1), -1)
    s2 = gather_chunks(oh2, x2).reshape(rows, kc * sub)
    parent = jnp.max(
        jnp.where(
            (chunk2 // per)[:, :, None]
            == lax.broadcasted_iota(jnp.int32, (1, 1, s1.shape[1]), 2),
            chunk1[:, None, :],
            -1,
        ),
        axis=-1,
    )
    base = parent * lanes + (chunk2 % per) * sub
    pos2 = (base[:, :, None] + lax.broadcasted_iota(jnp.int32, (1, 1, sub), 2)).reshape(
        rows, kc * sub
    )
    safe_pos2 = jnp.clip(pos2, 0, width0 - 1)
    sv2 = (
        (pos2 >= 0)
        & (pos2 < width0)
        & jnp.take_along_axis(
            jnp.broadcast_to(finite_valid, (rows, width0)), safe_pos2, axis=-1
        )
    )

    oh3 = select_top(order_key(s2, sv2), kc)
    vals = pick_bf16(oh3, s2).astype(jnp.float32)
    cols = pick_i32(oh3, pos2, -1)
    valid_entry = (cols >= 0) & (cols < width0) & pick_bool(oh3, sv2)
    local_cols = jnp.where(valid_entry, cols, -1)
    vals = jnp.where(valid_entry, vals, -jnp.inf)
    boundary = jnp.min(vals, axis=-1)
    return vals, local_cols, boundary


def _extract_shard_topk(
    local_f32: jax.Array,
    valid_col: jax.Array,
    kc: int,
    local_raw: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Extracts exact top-``kc`` ``(vals, local_cols, boundary)`` per row.

    ``local_cols`` holds ``0..shard_vocab-1`` for valid entries and ``-1`` for
    columns past ``vocab_end`` or padding. ``boundary`` is an exact upper bound
    on every omitted element in the shard (``-inf`` when ``shard_vocab <= kc``).
    """
    rows, shard_vocab = local_f32.shape
    if shard_vocab <= kc:
        cols = lax.broadcasted_iota(jnp.int32, (rows, shard_vocab), 1)
        local_cols = jnp.where(valid_col & jnp.isfinite(local_f32), cols, -1)
        boundary = jnp.full((rows,), -jnp.inf, dtype=jnp.float32)
        return local_f32, local_cols, boundary

    if local_raw is not None and local_raw.dtype == jnp.bfloat16 and kc <= 64:
        m1 = (shard_vocab + 127) // 128
        m2 = min(m1, kc) * 8
        if shard_vocab >= 512 and m2 > kc:
            return _extract_shard_topk_bf16_radix(local_raw, valid_col, kc)

    block_size = 32 if shard_vocab < 8192 else 64
    num_blocks = (shard_vocab + block_size - 1) // block_size
    if shard_vocab <= kc * block_size or num_blocks <= kc:
        vals, idx = lax.top_k(local_f32, kc)
        idx = idx.astype(jnp.int32)
    else:
        pad = num_blocks * block_size - shard_vocab
        if pad:
            padded = jnp.pad(local_f32, ((0, 0), (0, pad)), constant_values=-jnp.inf)
        else:
            padded = local_f32
        blocks = padded.reshape(rows, num_blocks, block_size)
        block_max = jnp.max(blocks, axis=-1)
        _, top_blocks = lax.top_k(block_max, kc)
        gathered = jnp.take_along_axis(blocks, top_blocks[:, :, None], axis=1).reshape(
            rows, kc * block_size
        )
        vals, sub_idx = lax.top_k(gathered, kc)
        orig_block = jnp.take_along_axis(top_blocks, sub_idx // block_size, axis=1)
        idx = (orig_block * block_size + (sub_idx % block_size)).astype(jnp.int32)

    valid_entry = (idx < shard_vocab) & jnp.isfinite(vals)
    # Also ensure entries past vocab_end (already -inf) carry -1 id.
    local_cols = jnp.where(valid_entry, idx, -1)
    boundary = jnp.min(vals, axis=-1)
    return vals, local_cols, boundary


def _f32_to_i32(x: jax.Array) -> jax.Array:
    return lax.bitcast_convert_type(x.astype(jnp.float32), jnp.int32)


def _i32_to_f32(x: jax.Array) -> jax.Array:
    return lax.bitcast_convert_type(x.astype(jnp.int32), jnp.float32)


def _pack_bf16_col(vals_f32: jax.Array, local_cols: jax.Array) -> jax.Array:
    """Packs ``(bf16_val, u16_local_col)`` into one ``int32`` per candidate.

    Valid columns occupy ``0..65534``; invalid/padding entries encode ``65535``.
    """
    bf16_u16 = lax.bitcast_convert_type(
        vals_f32.astype(jnp.bfloat16), jnp.uint16
    ).astype(jnp.uint32)
    col_u16 = jnp.where(local_cols >= 0, local_cols, 0xFFFF).astype(jnp.uint32)
    return ((bf16_u16 << jnp.uint32(16)) | col_u16).astype(jnp.int32)


def _unpack_bf16_col(
    packed: jax.Array, vocab_starts: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Unpacks ``[R, EP, kc]`` int32 into ``(vals_f32, global_ids_i32)``."""
    u = packed.astype(jnp.uint32)
    bf16_u16 = (u >> jnp.uint32(16)).astype(jnp.uint16)
    vals = lax.bitcast_convert_type(bf16_u16, jnp.bfloat16).astype(jnp.float32)
    col_u16 = (u & jnp.uint32(0xFFFF)).astype(jnp.int32)
    global_ids = jnp.where(col_u16 == 0xFFFF, -1, vocab_starts[:, :, None] + col_u16)
    return vals, global_ids


def _argmax_lowest_id(scores: jax.Array, ids: jax.Array) -> jax.Array:
    """Token ID of the row maximum, breaking ties to the lowest token ID."""
    best = jnp.max(scores, axis=-1, keepdims=True)
    return jnp.min(jnp.where(scores == best, ids, _INT32_MAX), axis=-1)


def _gumbel_noise(key: jax.Array, shape: tuple[int, ...]) -> jax.Array:
    """Standard Gumbel(0, 1) noise clamped away from 0 and 1 for finite scores."""
    fi = jnp.finfo(jnp.float32)
    u = jnp.clip(
        jax.random.uniform(key, shape, dtype=jnp.float32),
        float(fi.tiny),
        float(1.0 - fi.eps),
    )
    return -jnp.log(-jnp.log(u))


def _jax_int32_bsearch(batch_shape: tuple[int, ...], predicate) -> jax.Array:
    current = jnp.zeros(batch_shape, jnp.int32)
    zero = jnp.zeros_like(current)
    sign_bit = jnp.full_like(current, -(1 << 31))
    current = current | jnp.where(predicate(current), sign_bit, zero)
    for i in range(31):
        bit = jnp.full_like(current, 1 << (30 - i))
        current = current | jnp.where(predicate(current | bit), zero, bit)
    return current


def _jax_monotonic_bits(x: jax.Array) -> jax.Array:
    non_sign = jnp.full_like(x, (1 << 31) - 1)
    return x ^ jnp.where(x < 0, non_sign, jnp.zeros_like(x))


def _jax_topk_kept(logits: jax.Array, top_k: jax.Array) -> jax.Array:
    """Exact full-vocab top-k kept mask matching ``top_k_top_p.topk_mask``."""

    def int32_pred(x: jax.Array) -> jax.Array:
        exp_bits = jnp.full_like(x, (1 << 31) - (1 << 23))
        bits = _jax_monotonic_bits(x)
        is_finite = (bits & exp_bits) != exp_bits
        th = lax.bitcast_convert_type(bits, jnp.float32)
        neg_th = (-th)[..., None]
        count_gt = jnp.sum((logits > neg_th).astype(jnp.int32), axis=-1)
        return jnp.where(is_finite, count_gt >= top_k, bits >= 0)

    res = _jax_int32_bsearch(logits.shape[:-1], int32_pred)
    cutoff = -lax.bitcast_convert_type(_jax_monotonic_bits(res), jnp.float32)
    return logits >= cutoff[..., None]


def _jax_prob_radix_threshold(
    probs: jax.Array, p: jax.Array, bits_per_step: int = 2
) -> jax.Array:
    """Exact 2-bit radix threshold search over ``probs`` in ``[0.0, 1.0]``."""
    zero = jnp.zeros_like(probs)
    current = jnp.zeros(probs.shape[:-1], dtype=jnp.int32)
    shift = 30
    while shift > 0:
        step = min(bits_per_step, shift)
        shift -= step
        trials = (1 << step) - 1
        best_d = jnp.zeros_like(current)
        for d in range(1, trials + 1):
            trial = lax.bitcast_convert_type(
                current | jnp.int32(d << shift), jnp.float32
            )[..., None]
            mass = jnp.sum(jnp.where(probs >= trial, probs, zero), axis=-1)
            best_d = best_d + (mass >= p).astype(jnp.int32)
        current = current | (best_d << jnp.int32(shift))
    return lax.bitcast_convert_type(current, jnp.float32)


def _full_vocab_sample(
    full_logits: jax.Array,
    greedy_id: jax.Array,
    temperatures: jax.Array,
    top_k: jax.Array,
    top_p: jax.Array,
    row_draft_ids: jax.Array,
    key: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Exact full-vocab fallback matching ``top_k_top_p`` + ``rejection_sampler``."""
    rows, vocab_size = full_logits.shape
    is_greedy = temperatures <= SAMPLING_EPS
    safe_t = jnp.where(is_greedy, 1.0, temperatures)
    scaled = full_logits.astype(jnp.float32) / safe_t[:, None]

    has_topk = top_k > 0
    has_topp = top_p < 1.0
    is_posinf = jnp.isposinf(scaled)
    has_posinf = jnp.any(is_posinf, axis=-1)
    finite_scaled = jnp.isfinite(scaled)

    kept_k = lax.cond(
        jnp.any(has_topk & ~is_greedy),
        lambda x: jnp.where(
            has_topk[:, None], finite_scaled & _jax_topk_kept(x, top_k), finite_scaled
        ),
        lambda _: finite_scaled,
        scaled,
    )
    any_kept_k = jnp.any(kept_k, axis=-1, keepdims=True)
    safe_masked = jnp.where(any_kept_k, jnp.where(kept_k, scaled, -jnp.inf), 0.0)
    probs = jnp.where(any_kept_k, jax.nn.softmax(safe_masked, axis=-1), 0.0)

    def _apply_topp(
        pr_and_kept: tuple[jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array]:
        pr, kept_in = pr_and_kept
        th = _jax_prob_radix_threshold(pr, top_p)[:, None]
        kept_out = jnp.where(has_topp[:, None], kept_in & (pr >= th), kept_in)
        kept_pr = jnp.where(kept_out, pr, 0.0)
        denom = jnp.sum(kept_pr, axis=-1, keepdims=True)
        tiny = float(jnp.finfo(jnp.float32).tiny)
        norm_pr = jnp.where(denom > 0.0, kept_pr / jnp.maximum(denom, tiny), pr)
        return norm_pr, kept_out

    target_probs, kept_mask = lax.cond(
        jnp.any(has_topp & ~is_greedy),
        _apply_topp,
        lambda pair: pair,
        (probs, kept_k),
    )

    # Preserve +inf dominance when any logit overflows to +inf instead of
    # letting softmax(+inf) produce NaN or dropping the +inf token.
    posinf_cnt = jnp.maximum(
        jnp.sum(is_posinf.astype(jnp.float32), axis=-1, keepdims=True), 1.0
    )
    posinf_probs = is_posinf.astype(jnp.float32) / posinf_cnt
    target_probs = jnp.where(has_posinf[:, None], posinf_probs, target_probs)
    kept_mask = jnp.where(has_posinf[:, None], is_posinf, kept_mask)
    base_scores = jnp.where(has_posinf[:, None], 0.0, scaled)

    k_sample, k_rec = jax.random.split(key)

    # Log-space Gumbel-max (masked entries = -inf) is mathematically identical
    # to exponential-race on target_probs and immune to float32 FTZ underflow.
    any_kept = jnp.any(kept_mask, axis=-1)
    gumbel_s = _gumbel_noise(k_sample, (rows, vocab_size))
    s_scores = jnp.where(kept_mask, base_scores + gumbel_s, -jnp.inf)
    sampled_full = jnp.argmax(s_scores, axis=-1).astype(jnp.int32)
    sampled_token = jnp.where(is_greedy | ~any_kept, greedy_id, sampled_full)

    valid_draft = row_draft_ids >= 0
    safe_draft = jnp.maximum(row_draft_ids, 0)
    draft_prob = jnp.where(
        valid_draft,
        target_probs[jnp.arange(rows), safe_draft],
        0.0,
    )

    cols = lax.broadcasted_iota(jnp.int32, (1, vocab_size), 1)
    is_draft = (cols == safe_draft[:, None]) & valid_draft[:, None]
    rec_kept = kept_mask & ~is_draft
    has_mass = jnp.any(rec_kept, axis=-1)
    gumbel_r = _gumbel_noise(k_rec, (rows, vocab_size))
    r_scores = jnp.where(rec_kept, base_scores + gumbel_r, -jnp.inf)
    rec_full = jnp.argmax(r_scores, axis=-1).astype(jnp.int32)
    recovered_token = jnp.where(is_greedy | ~has_mass, greedy_id, rec_full)
    return sampled_token, draft_prob, recovered_token


def ep_candidate_sample_local(
    local_logits: jax.Array,
    all_temps: jax.Array,
    vocab_start: jax.Array,
    vocab_end: jax.Array,
    temperatures: jax.Array,
    top_k: jax.Array,
    top_p: jax.Array,
    row_draft_ids: jax.Array,
    rng_seed: jax.Array,
    *,
    axis_name: str,
    dp_size: int,
    tp_size: int,
    vocab_size: int,
    kc: int,
    ep_order: tuple[int, ...] | None = None,
    force_full: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Per-rank body inside ``jax.shard_map`` over the EP mesh.

    Args:
      local_logits: ``[DP * R, V_shard]`` bf16 or f32 logits projected onto
        this EP rank's vocabulary shard.
      all_temps: ``[DP * R]`` float32 temperatures gathered across DP.
      vocab_start: scalar int32 start index of this rank's vocab shard.
      vocab_end: scalar int32 exclusive end index of this rank's valid vocab.
      temperatures: ``[R]`` float32 temperatures for this DP engine's rows.
      top_k: ``[R]`` int32 top-k per row (``<= 0`` disables top-k).
      top_p: ``[R]`` float32 top-p per row (``>= 1.0`` disables top-p).
      row_draft_ids: ``[R]`` int32 draft token ID at each target row, or ``-1``
        for plain/bonus/padding rows.
      rng_seed: ``[2]`` int32 random seed shared by TP ranks of this DP engine.

    Returns:
      ``(sampled_tokens [R] i32, draft_probs [R] f32, recovered_tokens [R] i32,
      greedy_tokens [R] i32, used_fast_path [] i32)``.
    """
    ep_size = dp_size * tp_size
    total_rows, shard_vocab = local_logits.shape
    rows = total_rows // dp_size
    vocab_start = vocab_start.reshape(()).astype(jnp.int32)
    vocab_end = vocab_end.reshape(()).astype(jnp.int32)

    cols = lax.broadcasted_iota(jnp.int32, (1, shard_vocab), 1)
    valid_col = (vocab_start + cols) < vocab_end
    local_f32 = jnp.where(valid_col, local_logits.astype(jnp.float32), -jnp.inf)

    # 1. Per-shard exact greedy (max_raw, argmax) and scaled softmax stats.
    shard_max_raw = jnp.max(local_f32, axis=-1)
    shard_argmax = vocab_start + jnp.argmax(local_f32, axis=-1).astype(jnp.int32)

    all_greedy = all_temps <= SAMPLING_EPS
    all_safe_t = jnp.where(all_greedy, 1.0, all_temps)
    scaled_local = local_f32 / all_safe_t[:, None]
    shard_max_scaled = shard_max_raw / all_safe_t
    finite_max = jnp.isfinite(shard_max_scaled)
    shifted = jnp.where(
        finite_max[:, None],
        scaled_local - jnp.where(finite_max, shard_max_scaled, 0.0)[:, None],
        -jnp.inf,
    )
    shard_sum_exp = jnp.sum(jnp.exp(shifted), axis=-1)

    # 2. Per-shard exact top-kc candidates + upper bound on omitted tokens.
    eff_kc = min(kc, shard_vocab)
    cand_vals, local_cols, shard_boundary = _extract_shard_topk(
        local_f32, valid_col, eff_kc, local_raw=local_logits
    )

    # Pack into ONE int32 EP all_to_all payload.
    use_packed_bf16 = local_logits.dtype == jnp.bfloat16 and shard_vocab <= 65535
    vstart_col = jnp.full((total_rows, 1), vocab_start, dtype=jnp.int32)
    header = jnp.concatenate(
        [
            _f32_to_i32(shard_boundary)[:, None],
            _f32_to_i32(shard_max_raw)[:, None],
            shard_argmax[:, None],
            _f32_to_i32(shard_max_scaled)[:, None],
            _f32_to_i32(shard_sum_exp)[:, None],
            vstart_col,
        ],
        axis=-1,
    )  # [DP * R, 6]
    if use_packed_bf16:
        cand_payload = _pack_bf16_col(cand_vals, local_cols)  # [DP * R, eff_kc]
    else:
        global_cols = jnp.where(local_cols >= 0, vocab_start + local_cols, -1)
        cand_payload = jnp.concatenate(
            [_f32_to_i32(cand_vals), global_cols], axis=-1
        )  # [DP * R, 2 * eff_kc]
    packet = jnp.concatenate([header, cand_payload], axis=-1)  # [DP * R, P]
    pkt_width = packet.shape[-1]

    # Route engine d's rows identically to every TP rank t of engine d.
    send = jnp.broadcast_to(
        packet.reshape(dp_size, 1, rows, pkt_width),
        (dp_size, tp_size, rows, pkt_width),
    ).reshape(ep_size, rows, pkt_width)
    recv = _ep_all_to_all(send, axis_name, ep_order)  # [EP, R, P]
    recv = recv.transpose(1, 0, 2)  # [R, EP, P]

    r_boundary = _i32_to_f32(recv[:, :, 0])
    r_max_raw = _i32_to_f32(recv[:, :, 1])
    r_argmax = recv[:, :, 2]
    r_max_scaled = _i32_to_f32(recv[:, :, 3])
    r_sum_exp = _i32_to_f32(recv[:, :, 4])
    r_vstart = recv[:, :, 5]

    if use_packed_bf16:
        c_vals, c_ids = _unpack_bf16_col(recv[:, :, _HEADER_WORDS:], r_vstart)
    else:
        c_vals = _i32_to_f32(recv[:, :, _HEADER_WORDS : _HEADER_WORDS + eff_kc])
        c_ids = recv[:, :, _HEADER_WORDS + eff_kc :]

    width = ep_size * eff_kc
    c_vals = c_vals.reshape(rows, width)
    c_ids = c_ids.reshape(rows, width)

    # 3. Exact global greedy argmax (lowest EP rank / lowest token id on ties).
    row_idx = jnp.arange(rows)
    best_shard = jnp.argmax(r_max_raw, axis=-1)
    greedy_id = r_argmax[row_idx, best_shard]

    # 4. Exact global softmax normalizer (M, Z) across all V tokens.
    is_greedy = temperatures <= SAMPLING_EPS
    safe_t = jnp.where(is_greedy, 1.0, temperatures)
    global_m = jnp.max(r_max_scaled, axis=-1)
    m_safe = jnp.where(jnp.isfinite(global_m), global_m, 0.0)
    finite_shard = jnp.isfinite(r_max_scaled)
    global_z = jnp.sum(
        jnp.where(
            finite_shard,
            r_sum_exp
            * jnp.exp(
                jnp.where(finite_shard, r_max_scaled - m_safe[:, None], -jnp.inf)
            ),
            0.0,
        ),
        axis=-1,
    )
    z_safe = jnp.maximum(global_z, float(jnp.finfo(jnp.float32).tiny))

    # 5. Candidate sorting, exact top-k / top-p masking, and exactness check.
    x_cand = c_vals / safe_t[:, None]
    neg_x_sorted, ids_sorted = lax.sort((-x_cand, c_ids), dimension=-1, num_keys=2)
    x_sorted = -neg_x_sorted
    finite_x = jnp.isfinite(x_sorted) & (ids_sorted >= 0)
    p_sorted = jnp.where(
        finite_x,
        jnp.exp(jnp.where(finite_x, x_sorted - m_safe[:, None], -jnp.inf))
        / z_safe[:, None],
        0.0,
    )

    b_raw = jnp.max(r_boundary, axis=-1)
    b_x = b_raw / safe_t
    b_p = jnp.where(
        jnp.isfinite(b_x),
        jnp.exp(jnp.where(jnp.isfinite(b_x), b_x - m_safe, -jnp.inf)) / z_safe,
        0.0,
    )

    has_topk = top_k > 0
    has_topp = top_p < 1.0

    # top_k (> 0), optionally followed by top_p (< 1.0).
    k_idx = jnp.clip(top_k - 1, 0, width - 1)
    cutoff_k = x_sorted[row_idx, k_idx]
    exact_k = (top_k <= width) & (cutoff_k > b_x)
    kept_k = (x_sorted >= cutoff_k[:, None]) & finite_x
    any_kept_k = jnp.any(kept_k, axis=-1, keepdims=True)
    safe_logits_k = jnp.where(any_kept_k, jnp.where(kept_k, x_sorted, -jnp.inf), 0.0)
    p_after_k = jnp.where(any_kept_k, jax.nn.softmax(safe_logits_k, axis=-1), 0.0)
    cs_k = jnp.cumsum(p_after_k, axis=-1)
    ge_pk = cs_k >= top_p[:, None]
    first_pk = jnp.argmax(ge_pk, axis=-1)
    tau_pk = p_after_k[row_idx, first_pk]
    kept_kp = kept_k & (p_after_k >= tau_pk[:, None]) & (p_after_k > 0.0)
    kept_for_topk = jnp.where(has_topp[:, None], kept_kp, kept_k)
    row_exact_topk = exact_k & (~has_topp | jnp.any(ge_pk, axis=-1))

    # top_p only (top_k <= 0, top_p < 1.0): exact global probabilities p_sorted.
    # Conservative fixed margin avoids falling below f32 reduction noise near 1.0.
    strict_above = (x_sorted > b_x[:, None]) & (p_sorted > b_p[:, None])
    strict_mass = jnp.sum(jnp.where(strict_above, p_sorted, 0.0), axis=-1)
    cs_p = jnp.cumsum(p_sorted, axis=-1)
    ge_p = cs_p >= top_p[:, None]
    first_p = jnp.argmax(ge_p, axis=-1)
    tau_p = p_sorted[row_idx, first_p]
    kept_p = (p_sorted >= tau_p[:, None]) & (p_sorted > 0.0) & finite_x
    row_exact_topp = (
        (strict_mass >= top_p + _TOPP_EXACT_MARGIN)
        & jnp.any(ge_p, axis=-1)
        & (tau_p > b_p)
    )

    # Fall back to full vocab whenever any shard saw +inf or NaN (either in raw
    # logits or after temperature scaling) so non-finite entries are never lost.
    no_nan_posinf = jnp.all(
        (jnp.isfinite(r_max_raw) | (r_max_raw == -jnp.inf))
        & (jnp.isfinite(r_max_scaled) | (r_max_scaled == -jnp.inf)),
        axis=-1,
    )
    all_vocab_in_cands = jnp.all(~jnp.isfinite(r_boundary), axis=-1)
    row_exact = (
        jnp.where(
            is_greedy,
            True,
            jnp.where(
                has_topk,
                row_exact_topk,
                jnp.where(has_topp, row_exact_topp, all_vocab_in_cands),
            ),
        )
        & no_nan_posinf
    )
    kept_mask = jnp.where(
        has_topk[:, None],
        kept_for_topk,
        jnp.where(has_topp[:, None], kept_p, finite_x),
    )

    # 6. Fast-path candidate sampling & rejection probabilities on [R, W].
    key = jax.random.fold_in(
        jax.random.fold_in(jax.random.key(0), rng_seed[0]), rng_seed[1]
    )
    k_cand, k_full = jax.random.split(key)
    k_s, k_r = jax.random.split(k_cand)

    any_kept = jnp.any(kept_mask, axis=-1)
    safe_kept_logits = jnp.where(
        any_kept[:, None], jnp.where(kept_mask, x_sorted, -jnp.inf), 0.0
    )
    cand_probs = jnp.where(
        any_kept[:, None], jax.nn.softmax(safe_kept_logits, axis=-1), 0.0
    )

    # Log-space Gumbel-max (masked = -inf) avoids float32 FTZ underflow on
    # peaked low-temperature distributions and never picks padding (-1).
    gumbel_s = _gumbel_noise(k_s, (rows, width))
    s_scores = jnp.where(kept_mask, x_sorted + gumbel_s, -jnp.inf)
    sampled_cand = _argmax_lowest_id(s_scores, ids_sorted)
    fast_sampled = jnp.where(is_greedy | ~any_kept, greedy_id, sampled_cand)

    valid_draft = row_draft_ids >= 0
    is_draft = (ids_sorted == row_draft_ids[:, None]) & valid_draft[:, None]
    fast_draft_prob = jnp.sum(jnp.where(is_draft, cand_probs, 0.0), axis=-1)

    rec_kept = kept_mask & ~is_draft
    has_mass = jnp.any(rec_kept, axis=-1)
    gumbel_r = _gumbel_noise(k_r, (rows, width))
    r_scores = jnp.where(rec_kept, x_sorted + gumbel_r, -jnp.inf)
    rec_cand = _argmax_lowest_id(r_scores, ids_sorted)
    fast_recovered = jnp.where(is_greedy | ~has_mass, greedy_id, rec_cand)

    # 7. Synchronize exactness across all EP ranks (4-byte scalar reduction).
    local_exact = jnp.all(row_exact).astype(jnp.int32)
    global_exact = lax.pmin(local_exact, axis_name) != 0
    if force_full:
        global_exact = jnp.bool_(False)

    def _fast_branch():
        return fast_sampled, fast_draft_prob, fast_recovered, jnp.int32(1)

    def _full_branch():
        send_full = jnp.broadcast_to(
            local_logits.reshape(dp_size, 1, rows, shard_vocab),
            (dp_size, tp_size, rows, shard_vocab),
        ).reshape(ep_size, rows, shard_vocab)
        recv_full = _ep_all_to_all(send_full, axis_name, ep_order)
        full_logits = recv_full.transpose(1, 0, 2).reshape(rows, ep_size * shard_vocab)[
            :, :vocab_size
        ]
        f_sampled, f_draft_prob, f_recovered = _full_vocab_sample(
            full_logits,
            greedy_id,
            temperatures,
            top_k,
            top_p,
            row_draft_ids,
            k_full,
        )
        return f_sampled, f_draft_prob, f_recovered, jnp.int32(0)

    out_sampled, out_draft_prob, out_recovered, used_fast = lax.cond(
        global_exact, _fast_branch, _full_branch
    )
    return out_sampled, out_draft_prob, out_recovered, greedy_id, used_fast


def ep_candidate_sample(
    *operands: jax.Array,
    mesh: Mesh,
    axis_name: str,
    dp_size: int,
    tp_size: int,
    vocab_size: int,
    kc: int,
    ep_order: tuple[int, ...] | None = None,
    force_full: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Global-view ``jax.shard_map`` entry over the EP mesh."""
    spec = P(axis_name)
    local_fn = functools.partial(
        ep_candidate_sample_local,
        axis_name=axis_name,
        dp_size=dp_size,
        tp_size=tp_size,
        vocab_size=vocab_size,
        kc=kc,
        ep_order=ep_order,
        force_full=force_full,
    )

    def body(*args: jax.Array):
        outs = local_fn(*(a[0] for a in args))
        return tuple(o[None] for o in outs)

    return jax.shard_map(
        body,
        mesh=mesh,
        in_specs=(spec,) * len(operands),
        out_specs=(spec,) * 5,
        check_vma=False,
    )(*operands)
