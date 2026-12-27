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
"""EP-sharded exact distributed sampling and rejection verification in JAX.

Under ``TPU_DP_VOCAB_PARALLEL``, the LM head is sharded across all
``EP = DP * TP`` ranks (``ep_rank = dp_rank * TP + tp_rank``), so each rank
projects ``[DP * R, V_shard]`` local logits for every DP engine's ``R`` rows.
Gathering full ``[R, V]`` logits over EP transfers ``R * V * 2`` bytes per rank
and duplicates the ``[DP * R, V]`` vocabulary across TP ranks.

Instead, every EP rank performs exact sampling directly over its local
``[DP * R, V_shard]`` shard without ever gathering full-vocab logits:
  1. Optional exact distributed ``top_k`` cutoff search over monotone logit
     order keys (skipped via ``lax.cond`` when no non-greedy row sets
     ``top_k > 0``);
  2. Exact global maximum ``M`` across EP via a single ``lax.pmax``, followed
     by local unnormalized softmax weights ``w = exp(x / T - M)``;
  3. Optional exact distributed ``top_p`` threshold search across EP
     (piggybacking the partition sum ``Z`` and ``+inf`` count into round 1):
     for ``bfloat16`` logits, the monotonicity of ``w(x)`` in the 16-bit
     ``bfloat16`` logit key reduces the search to 6 tiny ``lax.psum`` rounds
     (1-bit sign + 5 × 3-bit radix) with zero approximation; ``float32``
     logits use an exact 30-bit radix search over ``w in [0, 1]``;
  4. Single-pass local log-space Gumbel-max over ``[DP * R, V_shard]``
     (immune to float32 FTZ underflow at low temperature), computing each
     shard's best recovery token and merging the single draft column in O(1)
     for the unmasked sampled token;
  5. One tiny EP ``all_to_all`` of 8 scalars per row (``[EP, R, 8]`` int32)
     delivers identical per-shard summaries to every TP rank of each DP
     engine, guaranteeing bitwise TP parity and exact lowest-ID tie-breaking
     across every input distribution (peaked, skewed, uniform, ``pure_temp``,
     ``+inf``/``NaN``, and low-temperature FTZ).
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

SAMPLING_EPS = 1e-5
_INT32_MAX = (1 << 31) - 1
# IEEE-754 total-order key bounds for non-NaN [-inf, +inf].
_BF16_NEGINF_KEY = 0x007F
_BF16_POSINF_KEY = 0xFF80
_F32_NEGINF_KEY = 0x007FFFFF
_F32_POSINF_KEY = 0xFF800000
# 16-bit BF16 radix schedule: 1-bit sign piggybacked with Z and +inf count in
# round 1, followed by five 3-bit (7-trial) passes that fit comfortably in
# vector registers without spilling.
_BF16_RADIX_SCHEDULE: tuple[int, ...] = (1, 3, 3, 3, 3, 3)
_F32_TOPK_RADIX_SCHEDULE: tuple[int, ...] = (4, 4, 4, 4, 4, 4, 4, 4)
_F32_TOPP_RADIX_SCHEDULE: tuple[int, ...] = (2, 4, 4, 4, 4, 4, 4, 4)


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
    recv_mesh = lax.all_to_all(
        send[order_arr], axis_name, split_axis=0, concat_axis=0, tiled=False
    )
    return recv_mesh[inv_arr]


def _f32_to_i32(x: jax.Array) -> jax.Array:
    return lax.bitcast_convert_type(x.astype(jnp.float32), jnp.int32)


def _i32_to_f32(x: jax.Array) -> jax.Array:
    return lax.bitcast_convert_type(x.astype(jnp.int32), jnp.float32)


def _u16_key_to_bf16(u: jax.Array) -> jax.Array:
    """Inverse of IEEE-754 ``bfloat16`` total-order key, clamped to [-inf, +inf]."""
    u_clamped = jnp.clip(u, _BF16_NEGINF_KEY, _BF16_POSINF_KEY).astype(jnp.uint16)
    bits = jnp.where(
        (u_clamped & jnp.uint16(0x8000)) != 0,
        u_clamped ^ jnp.uint16(0x8000),
        ~u_clamped,
    )
    return lax.bitcast_convert_type(bits, jnp.bfloat16)


def _u32_key_to_f32(u: jax.Array) -> jax.Array:
    """Inverse of IEEE-754 ``float32`` total-order key, clamped to [-inf, +inf]."""
    u_clamped = jnp.clip(
        u, jnp.uint32(_F32_NEGINF_KEY), jnp.uint32(_F32_POSINF_KEY)
    ).astype(jnp.uint32)
    bits = jnp.where(
        (u_clamped & jnp.uint32(0x80000000)) != 0,
        u_clamped ^ jnp.uint32(0x80000000),
        ~u_clamped,
    )
    return lax.bitcast_convert_type(bits, jnp.float32)


def _gumbel_noise(key: jax.Array, shape: tuple[int, ...]) -> jax.Array:
    """Standard Gumbel(0, 1) noise clamped away from 0 and 1 for finite scores."""
    fi = jnp.finfo(jnp.float32)
    u = jnp.clip(
        jax.random.uniform(key, shape, dtype=jnp.float32),
        float(fi.tiny),
        float(1.0 - fi.eps),
    )
    return -jnp.log(-jnp.log(u))


def _dist_topk_cutoff_bf16(
    local_bf16: jax.Array,
    finite_valid: jax.Array,
    all_topk: jax.Array,
    axis_name: str,
) -> jax.Array:
    """Exact distributed ``top_k`` cutoff over ``bfloat16`` logits across EP."""
    n_rows = local_bf16.shape[0]
    cur = jnp.zeros((n_rows,), dtype=jnp.int32)
    shift = 16
    for bits in _BF16_RADIX_SCHEDULE:
        shift -= bits
        trials = (1 << bits) - 1
        local_cnts = []
        for d in range(1, trials + 1):
            th = _u16_key_to_bf16(cur | jnp.int32(d << shift))[:, None]
            cnt = jnp.sum(
                (finite_valid & (local_bf16 >= th)).astype(jnp.int32), axis=-1
            )
            local_cnts.append(cnt)
        global_cnts = lax.psum(jnp.stack(local_cnts, axis=-1), axis_name)
        best_d = jnp.sum((global_cnts >= all_topk[:, None]).astype(jnp.int32), axis=-1)
        cur = cur | (best_d << jnp.int32(shift))
    return _u16_key_to_bf16(cur).astype(jnp.float32)


def _dist_topk_cutoff_f32(
    local_f32: jax.Array,
    finite_valid: jax.Array,
    all_topk: jax.Array,
    axis_name: str,
) -> jax.Array:
    """Exact distributed ``top_k`` cutoff over ``float32`` logits across EP."""
    n_rows = local_f32.shape[0]
    cur = jnp.zeros((n_rows,), dtype=jnp.uint32)
    shift = 32
    for bits in _F32_TOPK_RADIX_SCHEDULE:
        shift -= bits
        trials = (1 << bits) - 1
        local_cnts = []
        for d in range(1, trials + 1):
            th = _u32_key_to_f32(cur | jnp.uint32(d << shift))[:, None]
            cnt = jnp.sum((finite_valid & (local_f32 >= th)).astype(jnp.int32), axis=-1)
            local_cnts.append(cnt)
        global_cnts = lax.psum(jnp.stack(local_cnts, axis=-1), axis_name)
        best_d = jnp.sum((global_cnts >= all_topk[:, None]).astype(jnp.int32), axis=-1)
        cur = cur | (best_d.astype(jnp.uint32) << jnp.uint32(shift))
    return _u32_key_to_f32(cur)


def _dist_topp_threshold_bf16(
    local_bf16: jax.Array,
    w: jax.Array,
    posinf_cnt_local: jax.Array,
    all_topp: jax.Array,
    axis_name: str,
) -> tuple[jax.Array, jax.Array]:
    """Exact distributed ``top_p`` cutoff over ``bfloat16`` logits across EP.

    Round 1 piggybacks the total unnormalized weight sum ``Z`` and ``+inf``
    count into the same ``lax.psum`` so no separate partition reduction is
    needed. Returns ``(cutoff_raw_f32 [N], global_posinf_cnt [N])``.
    """
    n_rows = local_bf16.shape[0]
    zero_w = jnp.zeros_like(w)
    cur = jnp.zeros((n_rows,), dtype=jnp.int32)
    shift = 16
    global_posinf = jnp.zeros((n_rows,), dtype=jnp.float32)
    target_w = jnp.zeros((n_rows,), dtype=jnp.float32)

    for r_idx, bits in enumerate(_BF16_RADIX_SCHEDULE):
        shift -= bits
        trials = (1 << bits) - 1
        local_masses = []
        if r_idx == 0:
            local_masses.append(jnp.sum(w, axis=-1))
        for d in range(1, trials + 1):
            th = _u16_key_to_bf16(cur | jnp.int32(d << shift))[:, None]
            mass = jnp.sum(jnp.where(local_bf16 >= th, w, zero_w), axis=-1)
            local_masses.append(mass)
        if r_idx == 0:
            local_masses.append(posinf_cnt_local.astype(jnp.float32))
        reduced = lax.psum(jnp.stack(local_masses, axis=-1), axis_name)
        if r_idx == 0:
            global_z = reduced[:, 0]
            global_posinf = reduced[:, -1]
            trial_masses = reduced[:, 1:-1]
            target_w = all_topp * global_z
        else:
            trial_masses = reduced
        best_d = jnp.sum((trial_masses >= target_w[:, None]).astype(jnp.int32), axis=-1)
        cur = cur | (best_d << jnp.int32(shift))
    return _u16_key_to_bf16(cur).astype(jnp.float32), global_posinf


def _dist_topp_threshold_f32(
    w: jax.Array,
    posinf_cnt_local: jax.Array,
    all_topp: jax.Array,
    axis_name: str,
) -> tuple[jax.Array, jax.Array]:
    """Exact distributed ``top_p`` threshold over ``float32`` weights in [0, 1].

    Returns ``(tau_w [N], global_posinf_cnt [N])``.
    """
    n_rows = w.shape[0]
    zero_w = jnp.zeros_like(w)
    cur = jnp.zeros((n_rows,), dtype=jnp.int32)
    shift = 30
    global_posinf = jnp.zeros((n_rows,), dtype=jnp.float32)
    target_w = jnp.zeros((n_rows,), dtype=jnp.float32)

    for r_idx, bits in enumerate(_F32_TOPP_RADIX_SCHEDULE):
        shift -= bits
        trials = (1 << bits) - 1
        local_masses = []
        if r_idx == 0:
            local_masses.append(jnp.sum(w, axis=-1))
        for d in range(1, trials + 1):
            th = lax.bitcast_convert_type(cur | jnp.int32(d << shift), jnp.float32)[
                :, None
            ]
            mass = jnp.sum(jnp.where(w >= th, w, zero_w), axis=-1)
            local_masses.append(mass)
        if r_idx == 0:
            local_masses.append(posinf_cnt_local.astype(jnp.float32))
        reduced = lax.psum(jnp.stack(local_masses, axis=-1), axis_name)
        if r_idx == 0:
            global_z = reduced[:, 0]
            global_posinf = reduced[:, -1]
            trial_masses = reduced[:, 1:-1]
            target_w = all_topp * global_z
        else:
            trial_masses = reduced
        best_d = jnp.sum((trial_masses >= target_w[:, None]).astype(jnp.int32), axis=-1)
        cur = cur | (best_d << jnp.int32(shift))
    return lax.bitcast_convert_type(cur, jnp.float32), global_posinf


def ep_vocab_sample_local(
    local_logits: jax.Array,
    all_meta: jax.Array,
    vocab_start: jax.Array,
    vocab_end: jax.Array,
    ep_rank: jax.Array,
    *,
    axis_name: str,
    dp_size: int,
    tp_size: int,
    ep_order: tuple[int, ...] | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Per-rank body inside ``jax.shard_map`` over the EP mesh.

    Args:
      local_logits: ``[DP * R, V_shard]`` bf16 or f32 logits projected onto
        this EP rank's vocabulary shard.
      all_meta: ``[DP * R, 6]`` int32 packed DP-gathered sampling metadata:
        columns 0..3 hold ``(temps_bits, top_k, top_p_bits, row_draft_ids)``,
        and columns 4..5 hold each DP engine's 2-word ``rng_seed``.
      vocab_start: scalar int32 start index of this rank's valid vocab shard.
      vocab_end: scalar int32 exclusive end index of this rank's valid vocab.
      ep_rank: scalar int32 logical EP rank of this shard (``0..EP-1``).

    Returns:
      ``(sampled_tokens [R] i32, draft_probs [R] f32, recovered_tokens [R] i32,
      greedy_tokens [R] i32, used_fast_path [] i32)``.
    """
    ep_size = dp_size * tp_size
    total_rows, shard_vocab = local_logits.shape
    rows = total_rows // dp_size
    vocab_start = vocab_start.reshape(()).astype(jnp.int32)
    vocab_end = vocab_end.reshape(()).astype(jnp.int32)
    logical_ep_rank = ep_rank.reshape(()).astype(jnp.int32)
    dp_rank = logical_ep_rank // tp_size

    all_temps = _i32_to_f32(all_meta[:, 0])
    all_topk = all_meta[:, 1]
    all_topp = _i32_to_f32(all_meta[:, 2])
    all_drafts = all_meta[:, 3]
    all_seeds = all_meta.reshape(dp_size, rows, 6)[:, 0, 4:6]

    cols = lax.broadcasted_iota(jnp.int32, (1, shard_vocab), 1)
    valid_col = (vocab_start + cols) < vocab_end
    local_f32 = jnp.where(valid_col, local_logits.astype(jnp.float32), -jnp.inf)

    # 1. Exact per-shard greedy (max_raw, argmax) over raw logits.
    shard_max_raw = jnp.max(local_f32, axis=-1)
    shard_argmax = vocab_start + jnp.argmax(local_f32, axis=-1).astype(jnp.int32)

    all_is_greedy = all_temps <= SAMPLING_EPS
    all_safe_t = jnp.where(all_is_greedy, 1.0, all_temps)
    scaled = local_f32 / all_safe_t[:, None]
    is_posinf = valid_col & jnp.isposinf(scaled)
    finite_scaled = valid_col & jnp.isfinite(scaled)
    local_posinf_cnt = jnp.sum(is_posinf.astype(jnp.int32), axis=-1)

    all_has_topk = all_topk > 0
    all_has_topp = all_topp < 1.0
    is_bf16 = local_logits.dtype == jnp.bfloat16

    # 2. Optional exact distributed top-k (returns only [total_rows] cutoff).
    def _run_topk(_: None) -> jax.Array:
        if is_bf16:
            return _dist_topk_cutoff_bf16(
                local_logits, finite_scaled, all_topk, axis_name
            )
        return _dist_topk_cutoff_f32(local_f32, finite_scaled, all_topk, axis_name)

    cutoff_k = lax.cond(
        jnp.any(all_has_topk & ~all_is_greedy),
        _run_topk,
        lambda _: jnp.full((total_rows,), -jnp.inf, dtype=jnp.float32),
        None,
    )
    kept_k = finite_scaled & (~all_has_topk[:, None] | (local_f32 >= cutoff_k[:, None]))

    # 3. Exact global max M over kept_k finite scaled logits.
    shard_max_finite = jnp.max(jnp.where(kept_k, scaled, -jnp.inf), axis=-1)
    global_m = lax.pmax(shard_max_finite, axis_name)
    m_safe = jnp.where(jnp.isfinite(global_m), global_m, 0.0)
    w = jnp.where(
        kept_k,
        jnp.exp(jnp.where(kept_k, scaled - m_safe[:, None], -jnp.inf)),
        0.0,
    )

    # 4. Optional exact distributed top-p (returns only [total_rows] scalars).
    # For BF16, return the raw logit cutoff directly and compare against
    # local_f32 (same as cutoff_k) rather than re-computing exp(cutoff/T - M),
    # avoiding 1D div vs 2D reciprocal-mul ULP drift on non-power-of-2
    # temperatures and preserving top_p == 0.0 (+inf cutoff -> empty mask).
    def _run_topp(_: None) -> tuple[jax.Array, jax.Array]:
        if is_bf16:
            return _dist_topp_threshold_bf16(
                local_logits, w, local_posinf_cnt, all_topp, axis_name
            )
        return _dist_topp_threshold_f32(w, local_posinf_cnt, all_topp, axis_name)

    def _skip_topp(_: None) -> tuple[jax.Array, jax.Array]:
        gpi = lax.psum(local_posinf_cnt.astype(jnp.float32), axis_name)
        default_th = -jnp.inf if is_bf16 else 0.0
        return jnp.full((total_rows,), default_th, dtype=jnp.float32), gpi

    topp_th, global_posinf = lax.cond(
        jnp.any(all_has_topp & ~all_is_greedy),
        _run_topp,
        _skip_topp,
        None,
    )

    # 5. Reconstruct kept mask with +inf dominance override.
    has_posinf = global_posinf > 0.0
    topp_pass = (local_f32 >= topp_th[:, None]) if is_bf16 else (w >= topp_th[:, None])
    kept_topp = kept_k & (~all_has_topp[:, None] | topp_pass)
    kept_mask = jnp.where(has_posinf[:, None], is_posinf, kept_topp)
    eff_w = jnp.where(
        has_posinf[:, None],
        is_posinf.astype(jnp.float32),
        jnp.where(kept_topp, w, 0.0),
    )
    base_scores = jnp.where(has_posinf[:, None], 0.0, scaled - m_safe[:, None])

    # Reduction-based draft weight avoids 2D dynamic gather and HBM spills.
    valid_draft = all_drafts >= 0
    draft_in_shard = (
        valid_draft & (all_drafts >= vocab_start) & (all_drafts < vocab_end)
    )
    local_draft_col = jnp.where(draft_in_shard, all_drafts - vocab_start, -1)
    is_draft_col = cols == local_draft_col[:, None]
    local_denom_w = jnp.sum(eff_w, axis=-1)
    local_draft_w = jnp.sum(jnp.where(is_draft_col, eff_w, 0.0), axis=-1)

    # 6. Single-pass local log-space Gumbel-max (immune to float32 FTZ underflow).
    # Each shard folds the DP engine's seed with its logical EP rank so shards
    # draw independent Gumbel variates; broadcasting the shard summary identically
    # to both TP ranks of each DP engine guarantees bitwise TP parity.
    def _dp_gumbel(seed_dp: jax.Array) -> jax.Array:
        k = jax.random.fold_in(
            jax.random.fold_in(
                jax.random.key(0, impl="rbg"), seed_dp[0].astype(jnp.uint32)
            ),
            seed_dp[1].astype(jnp.uint32),
        )
        k = jax.random.fold_in(k, logical_ep_rank.astype(jnp.uint32))
        return _gumbel_noise(k, (rows, shard_vocab))

    gumbel = jax.vmap(_dp_gumbel)(all_seeds).reshape(total_rows, shard_vocab)
    scores = jnp.where(kept_mask, base_scores + gumbel, -jnp.inf)
    rec_scores = jnp.where(is_draft_col, -jnp.inf, scores)

    r_best_score = jnp.max(rec_scores, axis=-1)
    r_best_col = jnp.argmax(rec_scores, axis=-1).astype(jnp.int32)
    r_best_id = jnp.where(
        jnp.isfinite(r_best_score), vocab_start + r_best_col, _INT32_MAX
    )

    # Merge the single draft column in O(1) to obtain the unmasked sample
    # without materializing scores or running a second Gumbel pass.
    draft_score = jnp.max(jnp.where(is_draft_col, scores, -jnp.inf), axis=-1)
    draft_wins = (draft_score > r_best_score) | (
        (draft_score == r_best_score)
        & jnp.isfinite(draft_score)
        & (all_drafts < r_best_id)
    )
    s_best_score = jnp.where(draft_wins, draft_score, r_best_score)
    s_best_id = jnp.where(draft_wins, all_drafts, r_best_id)

    # 7. Final EP all_to_all of 8 scalars per row ([EP, R, 8] int32).
    packet = jnp.stack(
        [
            _f32_to_i32(shard_max_raw),
            shard_argmax,
            _f32_to_i32(s_best_score),
            s_best_id,
            _f32_to_i32(r_best_score),
            r_best_id,
            _f32_to_i32(local_denom_w),
            _f32_to_i32(local_draft_w),
        ],
        axis=-1,
    )
    send = jnp.broadcast_to(
        packet.reshape(dp_size, 1, rows, 8), (dp_size, tp_size, rows, 8)
    ).reshape(ep_size, rows, 8)
    recv = _ep_all_to_all(send, axis_name, ep_order).transpose(1, 0, 2)  # [R, EP, 8]

    r_max_raw = _i32_to_f32(recv[:, :, 0])
    r_argmax = recv[:, :, 1]
    r_s_score = _i32_to_f32(recv[:, :, 2])
    r_s_id = recv[:, :, 3]
    r_r_score = _i32_to_f32(recv[:, :, 4])
    r_r_id = recv[:, :, 5]
    r_denom_w = _i32_to_f32(recv[:, :, 6])
    r_draft_w = _i32_to_f32(recv[:, :, 7])

    row_idx = jnp.arange(rows)
    best_g_shard = jnp.argmax(r_max_raw, axis=-1)
    greedy_id = r_argmax[row_idx, best_g_shard]
    my_is_greedy = lax.dynamic_slice(all_is_greedy, (dp_rank * rows,), (rows,))

    # Lowest-ID tie-broken global argmax across EP shards.
    s_max = jnp.max(r_s_score, axis=-1, keepdims=True)
    any_s = jnp.isfinite(s_max[:, 0])
    s_id = jnp.min(jnp.where(r_s_score == s_max, r_s_id, _INT32_MAX), axis=-1)
    sampled_token = jnp.where(my_is_greedy | ~any_s, greedy_id, s_id)

    r_max = jnp.max(r_r_score, axis=-1, keepdims=True)
    any_r = jnp.isfinite(r_max[:, 0])
    r_id = jnp.min(jnp.where(r_r_score == r_max, r_r_id, _INT32_MAX), axis=-1)
    recovered_token = jnp.where(my_is_greedy | ~any_r, greedy_id, r_id)

    denom = jnp.sum(r_denom_w, axis=-1)
    draft_w_sum = jnp.sum(r_draft_w, axis=-1)
    tiny = float(jnp.finfo(jnp.float32).tiny)
    draft_prob = jnp.where(denom > 0.0, draft_w_sum / jnp.maximum(denom, tiny), 0.0)

    return sampled_token, draft_prob, recovered_token, greedy_id, jnp.int32(1)


def ep_vocab_sample(
    *operands: jax.Array,
    mesh: Mesh,
    axis_name: str,
    dp_size: int,
    tp_size: int,
    ep_order: tuple[int, ...] | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Global-view ``jax.shard_map`` entry over the EP mesh."""
    spec = P(axis_name)
    local_fn = functools.partial(
        ep_vocab_sample_local,
        axis_name=axis_name,
        dp_size=dp_size,
        tp_size=tp_size,
        ep_order=ep_order,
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
