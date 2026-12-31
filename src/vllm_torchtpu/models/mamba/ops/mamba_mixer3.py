# Copyright (c) 2026, Dao AI Lab, Goombalab.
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
"""JAX/Pallas implementation of the Mamba-3 Mixer core for TPU.

Adapted from the Mamba-3 selective state space layer in ``state-spaces/mamba``
(Apache-2.0; heavy-tail ``A`` discretization, exponential-trapezoidal carry,
data-dependent continuous 2D RoPE on ``B``/``C``, and MIMO channel-rank
projections ``mimo_x``/``mimo_o``/``mimo_z``) with TPU serving adaptations:
  - Ragged batching over packed token streams using ``prepare_mamba_batch_metadata``
    and linear-pass ``token_sequence_ids``.
  - Per-sequence boundary auxiliary cache ``aux_state`` storing ``(prev_x, prev_k,
    prev_angle)`` gathered and scattered strictly over active non-empty requests.
  - Shared Pallas/JAX ``ssd_minimal_discrete_hybrid(..., strict_causal=True,
    mimo_rank=r)`` for multi-token prefill sequences combined with a compacted
    1-token decode path.
  - Replicated single-device ``shard_map`` execution per TPU worker process
    (multiprocess tensor parallelism runs in PyTorch).
"""

from __future__ import annotations

import functools
import math
from enum import StrEnum
from typing import NamedTuple

import jax
import jax.numpy as jnp

from vllm_torchtpu.kernels.ssd_scan import (
    PackedSSD3Prefill,
    is_supported_by_ssd3_fused_pallas,
    ssd3_decode_inplace_pallas,
    ssd3_fused_ragged_prefill_pallas,
)
from vllm_torchtpu.layers.core.mamba_utils import (
    clip_query_start_loc,
    token_sequence_ids,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.mamba.ops.mamba_utils import (
    TPU_SSD_BLOCK_LEN,
    MambaBatchMetadata,
    broadcast_groups_to_heads,
    gather_active_mamba_states,
    jax_gated_rms_norm,
    pack_active_chunk_initial_states,
    pack_ragged_ssm_chunks,
    prepare_mamba_batch_metadata,
    run_replicated_shard_map,
    scatter_mamba_states,
)
from vllm_torchtpu.models.mamba.ops.ssd_scan import ssd_minimal_discrete_hybrid

logger = init_logger(__name__)

_TWO_PI = float(2.0 * math.pi)
_INV_TWO_PI = float(1.0 / (2.0 * math.pi))
_PREFILL_TOK_ALIGN = 8
_ANGLE_SCAN_BLOCK_SIZE = 128


class Mamba3SsdBackend(StrEnum):
    """Execution backend for Mamba-3 SSD recurrence and prefill."""

    HYBRID = "hybrid"
    FUSED = "fused"


def _wrap_2pi(x: jax.Array) -> jax.Array:
    """Branchless float32 modulo ``2 * pi`` strictly in ``[0, 2*pi)``."""
    w = x - _TWO_PI * jnp.floor(x * _INV_TWO_PI)
    w = jnp.where(w < 0.0, w + _TWO_PI, w)
    return jnp.where((w <= 0.0) | (w >= _TWO_PI), jnp.zeros_like(w), w)


def _compute_trapezoidal_scale(
    gamma: jax.Array,
    beta: jax.Array,
    effective_query_start_loc: jax.Array,
    *,
    max_reqs: int,
) -> jax.Array:
    """Compute per-token trapezoidal weight ``gamma + beta_next`` per sequence."""
    num_tokens = gamma.shape[0]
    token_indices = jnp.arange(num_tokens, dtype=jnp.int32)
    seq_id = token_sequence_ids(effective_query_start_loc, num_tokens, max_reqs)
    seq_end_for_token = effective_query_start_loc[seq_id + 1]
    is_last_token_in_seq = token_indices == (seq_end_for_token - 1)
    beta_shifted = jnp.pad(beta[1:], ((0, 1), (0, 0)))
    return gamma + jnp.where(is_last_token_in_seq[:, None], 0.0, beta_shifted)


def jax_heavy_tail_activation(x: jax.Array) -> jax.Array:
    """Upstream ``mamba_ssm.modules.mamba3.heavy_tail_activation`` in float32."""
    x_f32 = x.astype(jnp.float32)
    neg = jnp.minimum(x_f32, 0.0)
    pos = jnp.maximum(x_f32, 0.0)
    return pos + jnp.reciprocal(1.0 - neg)


def jax_rms_norm_per_feature(
    x: jax.Array,
    weight: jax.Array,
    eps: float = 1e-5,
) -> jax.Array:
    """Apply RMSNorm over the trailing ``d_state`` axis for ``B`` and ``C``."""
    x_f32 = x.astype(jnp.float32)
    variance = jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True)
    return (x_f32 * jax.lax.rsqrt(variance + eps) * weight.astype(jnp.float32)).astype(
        x.dtype
    )


def _rotate_pairs_siso(
    x: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    num_rope_angles: int,
) -> jax.Array:
    """Apply 2D rotary embedding to interleaved pairs ``(2i, 2i+1)`` for SISO."""
    num_tokens, num_heads, d_state = x.shape
    rot_dim = 2 * num_rope_angles
    x_rot_part = x[..., :rot_dim].reshape(num_tokens, num_heads, num_rope_angles, 2)
    x0 = x_rot_part[..., 0].astype(jnp.float32)
    x1 = x_rot_part[..., 1].astype(jnp.float32)
    xo0 = x0 * cos - x1 * sin
    xo1 = x0 * sin + x1 * cos
    rotated = jnp.stack([xo0, xo1], axis=-1).reshape(num_tokens, num_heads, rot_dim)
    rotated = rotated.astype(x.dtype)
    if rot_dim < d_state:
        return jnp.concatenate([rotated, x[..., rot_dim:]], axis=-1)
    return rotated


def _rotate_split_half_mimo(
    x: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    num_rope_angles: int,
) -> jax.Array:
    """Apply 2D split-half rotary embedding across rank channels for MIMO."""
    half = x.shape[-1] // 2
    x0 = x[..., :num_rope_angles].astype(jnp.float32)
    x_mid = x[..., num_rope_angles:half]
    x1 = x[..., half : half + num_rope_angles].astype(jnp.float32)
    x_tail = x[..., half + num_rope_angles :]
    xo0 = (x0 * cos - x1 * sin).astype(x.dtype)
    xo1 = (x0 * sin + x1 * cos).astype(x.dtype)
    return jnp.concatenate([xo0, x_mid, xo1, x_tail], axis=-1)


def _project_and_norm_qkv(
    j_projected_states: jax.Array,
    j_B_norm_weight: jax.Array,
    j_C_norm_weight: jax.Array,
    j_B_bias: jax.Array,
    j_C_bias: jax.Array,
    *,
    num_heads: int,
    head_dim: int,
    n_groups: int,
    d_state: int,
    r: int,
    is_mimo: bool,
    rms_norm_eps: float,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Split projected states and compute RMS-normalized Q/K pre-rotations."""
    num_tokens = j_projected_states.shape[0]
    local_intermediate = num_heads * head_dim
    local_bc = r * n_groups * d_state

    s1 = local_intermediate
    s2 = s1 + local_intermediate
    s3 = s2 + local_bc
    s4 = s3 + local_bc
    s5 = s4 + num_heads
    s6 = s5 + num_heads
    s7 = s6 + num_heads
    (
        z_raw,
        v_raw,
        B_raw,
        C_raw,
        dd_dt,
        dd_A,
        trap_raw,
        angle_raw,
    ) = jnp.split(
        j_projected_states,
        [s1, s2, s3, s4, s5, s6, s7],
        axis=-1,
    )

    v = v_raw.reshape(num_tokens, num_heads, head_dim)
    # Upstream Mamba3 packs B and C as `(b, l, r * g * n)` (`r` outer, `g` middle).
    if is_mimo:
        B_unpacked = B_raw.reshape(num_tokens, r, n_groups, d_state).transpose(
            0, 2, 1, 3
        )
        C_unpacked = C_raw.reshape(num_tokens, r, n_groups, d_state).transpose(
            0, 2, 1, 3
        )
    else:
        B_unpacked = B_raw.reshape(num_tokens, n_groups, d_state)
        C_unpacked = C_raw.reshape(num_tokens, n_groups, d_state)

    B_grouped = jax_rms_norm_per_feature(B_unpacked, j_B_norm_weight, eps=rms_norm_eps)
    C_grouped = jax_rms_norm_per_feature(C_unpacked, j_C_norm_weight, eps=rms_norm_eps)

    B_normed = broadcast_groups_to_heads(B_grouped, num_heads)
    C_normed = broadcast_groups_to_heads(C_grouped, num_heads)
    q_pre = C_normed + j_C_bias.astype(C_normed.dtype)[None, ...]
    k_pre = B_normed + j_B_bias.astype(B_normed.dtype)[None, ...]
    return z_raw, v, q_pre, k_pre, dd_dt, dd_A, trap_raw, angle_raw


def _segmented_angle_cumsum(
    step_angles: jax.Array,
    is_seq_start: jax.Array,
) -> jax.Array:
    """Compute segmented cumulative 2D RoPE angles modulo ``2 * pi``.

    Converts step angles to centered turns in ``[-0.5, 0.5)`` so wrapping modulo
    1.0 is exact and partial sums stay small, then runs a 2-level block-128
    prefix sum: each block of up to ``_ANGLE_SCAN_BLOCK_SIZE`` tokens uses an
    FP32 lower-triangular matmul followed by intra-block segment subtraction and
    fractional wrap, avoiding the ``2 * log2(T)`` major-axis HBM ``pad`` passes
    of a flat ``jax.lax.associative_scan`` on long prefill chunks. Only the
    ``T // 128`` block summaries participate in the inter-block scan.
    """
    num_tokens, num_heads, num_angles = step_angles.shape
    if num_tokens <= 1:
        return step_angles

    def _frac(x: jax.Array) -> jax.Array:
        return x - jnp.floor(x)

    def _seg_turn_combine(
        left: tuple[jax.Array, jax.Array],
        right: tuple[jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array]:
        u_l, r_l = left
        u_r, r_r = right
        combined_turn = jnp.where(r_r[:, None, None], u_r, _frac(u_l + u_r))
        return combined_turn, r_l | r_r

    turns_raw = step_angles * _INV_TWO_PI
    turns = turns_raw - jnp.round(turns_raw)

    if num_tokens <= _ANGLE_SCAN_BLOCK_SIZE:
        pos = jnp.arange(num_tokens, dtype=jnp.int32)
        reset_pos = jnp.where(is_seq_start, pos, jnp.int32(-1))
        last_reset = jax.lax.cummax(reset_pos, axis=0)
        tril = jnp.tril(jnp.ones((num_tokens, num_tokens), dtype=jnp.float32))
        cs_raw = jnp.einsum(
            "ij,jha->iha",
            tril,
            turns,
            precision=jax.lax.Precision.HIGHEST,
        )
        has_prior = last_reset > 0
        prior_idx = jnp.maximum(last_reset - 1, 0)
        prior_val = cs_raw[prior_idx]
        seg_turns = _frac(
            jnp.where(has_prior[:, None, None], cs_raw - prior_val, cs_raw)
        )
        return _wrap_2pi(seg_turns * _TWO_PI)

    block = _ANGLE_SCAN_BLOCK_SIZE
    pad_len = (-num_tokens) % block
    t_pad = num_tokens + pad_len
    num_blocks = t_pad // block
    if pad_len > 0:
        padded_turns = jnp.pad(turns, ((0, pad_len), (0, 0), (0, 0)))
        padded_reset = jnp.pad(is_seq_start, ((0, pad_len),), constant_values=False)
    else:
        padded_turns = turns
        padded_reset = is_seq_start

    blk_turns = padded_turns.reshape(num_blocks, block, num_heads, num_angles)
    blk_reset = padded_reset.reshape(num_blocks, block)

    pos = jnp.arange(block, dtype=jnp.int32)
    reset_pos = jnp.where(blk_reset, pos[None, :], jnp.int32(-1))
    last_reset = jax.lax.cummax(reset_pos, axis=1)
    tril = jnp.tril(jnp.ones((block, block), dtype=jnp.float32))
    cs_raw = jnp.einsum(
        "ij,mjha->miha",
        tril,
        blk_turns,
        precision=jax.lax.Precision.HIGHEST,
    )
    has_prior = last_reset > 0
    prior_idx = jnp.maximum(last_reset - 1, 0)
    prior_val = jnp.take_along_axis(cs_raw, prior_idx[:, :, None, None], axis=1)
    local_seg = _frac(
        jnp.where(has_prior[:, :, None, None], cs_raw - prior_val, cs_raw)
    )

    blk_end = local_seg[:, -1, :, :]
    blk_has_reset = jnp.any(blk_reset, axis=1)
    scanned_end, _ = jax.lax.associative_scan(
        _seg_turn_combine, (blk_end, blk_has_reset), axis=0
    )
    carry_in = jnp.concatenate(
        [jnp.zeros((1, num_heads, num_angles), dtype=jnp.float32), scanned_end[:-1]],
        axis=0,
    )
    needs_carry = last_reset < 0
    out_blk = jnp.where(
        needs_carry[:, :, None, None],
        _frac(local_seg + carry_in[:, None, :, :]),
        local_seg,
    )
    out_turns = out_blk.reshape(t_pad, num_heads, num_angles)[:num_tokens]
    return _wrap_2pi(out_turns * _TWO_PI)


def _discretize_and_apply_rope(
    v: jax.Array,
    q_pre: jax.Array,
    k_pre: jax.Array,
    dd_dt: jax.Array,
    dd_A: jax.Array,
    trap_raw: jax.Array,
    angle_raw: jax.Array,
    j_dt_bias: jax.Array,
    j_mimo_x: jax.Array | None,
    prev_angle_seqs: jax.Array,
    effective_query_start_loc: jax.Array,
    seq_start_tokens: jax.Array,
    valid_init_seq: jax.Array,
    *,
    max_reqs: int,
    num_rope_angles: int,
    A_floor: float,
    is_mimo: bool,
    skip_angle_scan: jax.Array | None = None,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Compute trapezoidal discretization and segmented cumulative 2D RoPE."""
    num_tokens = v.shape[0]

    A = jnp.minimum(-jax_heavy_tail_activation(dd_A), -A_floor)
    dt = jax.nn.softplus(dd_dt.astype(jnp.float32) + j_dt_bias.astype(jnp.float32))
    adt = A * dt
    trap = jax.nn.sigmoid(trap_raw.astype(jnp.float32))
    gamma = dt * trap
    beta = dt * (1.0 - trap)

    token_indices = jnp.arange(num_tokens, dtype=jnp.int32)
    seq_id = token_sequence_ids(effective_query_start_loc, num_tokens, max_reqs)
    seq_start_for_token = effective_query_start_loc[seq_id]

    angle_delta = (
        jnp.tanh(angle_raw.astype(jnp.float32))[:, None, :] * jnp.pi * dt[:, :, None]
    )
    seeded_prev_angles = jnp.where(valid_init_seq[:, None, None], prev_angle_seqs, 0.0)
    angle_init_offsets = (
        jnp.zeros_like(angle_delta)
        .at[seq_start_tokens]
        .add(seeded_prev_angles, mode="drop")
    )
    step_angles = _wrap_2pi(angle_delta + angle_init_offsets)
    is_seq_start = token_indices == seq_start_for_token

    def _run_seg_scan(_: None) -> jax.Array:
        return _segmented_angle_cumsum(step_angles, is_seq_start)

    if skip_angle_scan is None:
        angle_cumsum = _run_seg_scan(None)
    else:
        angle_cumsum = jax.lax.cond(
            skip_angle_scan, lambda _: step_angles, _run_seg_scan, operand=None
        )
    cos = jnp.cos(angle_cumsum)
    sin = jnp.sin(angle_cumsum)

    scale = _compute_trapezoidal_scale(
        gamma, beta, effective_query_start_loc, max_reqs=max_reqs
    )

    if is_mimo:
        if j_mimo_x is None:
            raise ValueError("j_mimo_x is required when is_mimo=True.")
        cos_mimo = cos[:, :, None, :]
        sin_mimo = sin[:, :, None, :]
        q_rot = _rotate_split_half_mimo(q_pre, cos_mimo, sin_mimo, num_rope_angles)
        k_rot = _rotate_split_half_mimo(k_pre, cos_mimo, sin_mimo, num_rope_angles)
        k_scaled = (k_rot.astype(jnp.float32) * scale[:, :, None, None]).astype(v.dtype)
        X_scan = (
            v[:, :, None, :].astype(jnp.float32)
            * j_mimo_x[None, ...].astype(jnp.float32)
        ).astype(v.dtype)
    else:
        q_rot = _rotate_pairs_siso(q_pre, cos, sin, num_rope_angles)
        k_rot = _rotate_pairs_siso(k_pre, cos, sin, num_rope_angles)
        k_scaled = (k_rot.astype(jnp.float32) * scale[:, :, None]).astype(v.dtype)
        X_scan = v

    return X_scan, q_rot, k_rot, k_scaled, adt, gamma, beta, angle_cumsum


def _augment_initial_states_trapezoidal(
    init_states_compact: jax.Array,
    prev_x_compact: jax.Array,
    prev_k_compact: jax.Array,
    beta: jax.Array,
    safe_start_tokens: jax.Array,
    valid_init_compact: jax.Array,
    *,
    num_heads: int,
    head_dim: int,
    d_state: int,
    r: int,
    is_mimo: bool,
) -> jax.Array:
    """Add cross-step trapezoidal tail ``beta_start * outer(prev_x, prev_k)``."""
    k_cap = valid_init_compact.shape[0]
    beta_at_seq_start = beta[safe_start_tokens]

    if is_mimo:
        prev_x_r = prev_x_compact.reshape(k_cap, num_heads, r, head_dim)
        prev_k_r = prev_k_compact.reshape(k_cap, num_heads, r, d_state)
        # Preserve float32 accuracy for cross-step trapezoidal state carry.
        trap_tail = (
            jnp.einsum(
                "shrp,shrn->shpn",
                prev_x_r,
                prev_k_r,
                precision=jax.lax.Precision.HIGHEST,
                preferred_element_type=jnp.float32,
            )
            * beta_at_seq_start[:, :, None, None]
        )
    else:
        trap_tail = (
            prev_x_compact[:, :, :, None]
            * prev_k_compact[:, :, None, :]
            * beta_at_seq_start[:, :, None, None]
        )

    return jnp.where(
        valid_init_compact[:, None, None, None],
        init_states_compact + trap_tail,
        0.0,
    )


def _eval_single_token_decode(
    X_scan: jax.Array,
    k_scaled: jax.Array,
    q_rot: jax.Array,
    adt: jax.Array,
    init_states_augmented: jax.Array,
    safe_start_tokens: jax.Array,
    compact_is_decode: jax.Array,
    *,
    is_mimo: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Evaluate single-token sequences over the ``k_cap`` compacted rows."""
    num_tokens = X_scan.shape[0]
    adt_0 = adt[safe_start_tokens]
    decay_0 = jnp.exp(adt_0)
    S_decayed_1tok = init_states_augmented * decay_0[:, :, None, None]
    X_0 = X_scan[safe_start_tokens]
    B_0 = k_scaled[safe_start_tokens]
    C_0 = q_rot[safe_start_tokens]

    # Preserve float32 state carry and readout accuracy on decode contractions.
    if is_mimo:
        Y_scan_1tok = jnp.einsum(
            "shrn,shpn->shrp",
            C_0.astype(jnp.float32),
            S_decayed_1tok,
            precision=jax.lax.Precision.HIGHEST,
            preferred_element_type=jnp.float32,
        )
        kv_0 = jnp.einsum(
            "shrp,shrn->shpn",
            X_0.astype(jnp.float32),
            B_0.astype(jnp.float32),
            precision=jax.lax.Precision.HIGHEST,
            preferred_element_type=jnp.float32,
        )
    else:
        Y_scan_1tok = jnp.einsum(
            "shn,shpn->shp",
            C_0.astype(jnp.float32),
            S_decayed_1tok,
            precision=jax.lax.Precision.HIGHEST,
            preferred_element_type=jnp.float32,
        )
        kv_0 = (
            X_0.astype(jnp.float32)[:, :, :, None]
            * B_0.astype(jnp.float32)[:, :, None, :]
        )
    new_rec_1tok = S_decayed_1tok + kv_0
    decode_tok_indices = jnp.where(compact_is_decode, safe_start_tokens, num_tokens)
    return Y_scan_1tok, new_rec_1tok, decode_tok_indices


def _run_ragged_ssd3_scan(
    X_scan: jax.Array,
    k_scaled: jax.Array,
    q_rot: jax.Array,
    adt: jax.Array,
    query_start_loc: jax.Array,
    distribution: jax.Array,
    init_states_augmented: jax.Array,
    valid_init_compact: jax.Array,
    compact_ids: jax.Array,
    compact_valid: jax.Array,
    compact_is_decode: jax.Array,
    num_nonempty_seqs: jax.Array,
    Y_scan_1tok: jax.Array,
    new_rec_1tok: jax.Array,
    decode_tok_indices: jax.Array,
    *,
    num_heads: int,
    head_dim: int,
    chunk_size: int,
    r: int,
    is_mimo: bool,
    compute_dtype: jax.typing.DTypeLike,
    interpret: bool,
) -> tuple[jax.Array, jax.Array]:
    """Run hybrid Pallas/JAX SSD scan on prefill sequences and merge decodes."""
    num_tokens = X_scan.shape[0]
    max_reqs = query_start_loc.shape[0] - 1
    (
        X_c,
        B_c,
        C_c,
        decay_c,
        reset_mask,
        last_chunk_indices,
        active_chunk_seq,
        padded_indices_valid,
    ) = pack_ragged_ssm_chunks(
        X_scan,
        k_scaled,
        q_rot,
        adt,
        query_start_loc,
        distribution,
        chunk_size,
        compute_dtype=compute_dtype,
        skip_single_token_seqs=True,
    )
    num_chunks_total = X_c.shape[0]
    active_chunk_compact = compact_valid & active_chunk_seq[compact_ids]
    init_h_per_seq = pack_active_chunk_initial_states(
        init_states_augmented,
        active_chunk_compact,
        jnp.any(valid_init_compact & active_chunk_compact),
        num_active=num_nonempty_seqs,
        max_chunk_seqs=min(max_reqs, max(1, num_tokens // 2)),
    )
    Y_c, new_rec_chunk = ssd_minimal_discrete_hybrid(
        X_c,
        decay_c,
        B_c,
        C_c,
        last_chunk_indices[compact_ids],
        init_h_per_seq,
        reset_mask,
        strict_causal=True,
        mimo_rank=r,
        interpret=interpret,
    )
    valid_c = padded_indices_valid // chunk_size
    valid_l = padded_indices_valid % chunk_size
    if is_mimo:
        Y_scan_chunk = (
            Y_c.reshape(num_chunks_total, num_heads, chunk_size, r, head_dim)[
                valid_c, :, valid_l
            ]
        ).astype(jnp.float32)
    else:
        Y_scan_chunk = Y_c[valid_c, :, valid_l, :].astype(jnp.float32)

    Y_scan_merged = Y_scan_chunk.at[decode_tok_indices].set(Y_scan_1tok, mode="drop")
    new_rec_merged = jnp.where(
        compact_is_decode[:, None, None, None], new_rec_1tok, new_rec_chunk
    )
    return Y_scan_merged, new_rec_merged


def _apply_mamba3_diag_skip_and_gate(
    Y_scan: jax.Array,
    v: jax.Array,
    X_scan: jax.Array,
    q_pre: jax.Array,
    k_pre: jax.Array,
    gamma: jax.Array,
    z_raw: jax.Array,
    j_D: jax.Array,
    j_mimo_x: jax.Array | None,
    j_mimo_o: jax.Array | None,
    j_mimo_z: jax.Array | None,
    *,
    num_heads: int,
    head_dim: int,
    is_mimo: bool,
    output_dtype: jax.typing.DTypeLike,
) -> tuple[jax.Array, jax.Array | None]:
    """Apply analytical trapezoidal diagonal, ``D`` skip, and MIMO rank-gating."""
    num_tokens = v.shape[0]
    local_intermediate = num_heads * head_dim

    if is_mimo:
        if j_mimo_x is None or j_mimo_o is None or j_mimo_z is None:
            raise ValueError(
                "j_mimo_x, j_mimo_o, and j_mimo_z are required when is_mimo=True."
            )
        # Keep analytical MIMO trapezoidal diagonal contractions in float32.
        qk_pre = jnp.einsum(
            "thrn,thsn->thrs",
            q_pre,
            k_pre,
            precision=jax.lax.Precision.HIGHEST,
            preferred_element_type=jnp.float32,
        )
        psi_contract = jnp.einsum(
            "thrs,hsp->thrp",
            qk_pre,
            j_mimo_x.astype(jnp.float32),
            precision=jax.lax.Precision.HIGHEST,
            preferred_element_type=jnp.float32,
        )
        diag = (
            gamma[:, :, None, None]
            * v[:, :, None, :].astype(jnp.float32)
            * psi_contract
        )
        d_skip = j_D.astype(jnp.float32)[None, :, None, None] * X_scan.astype(
            jnp.float32
        )
        Y_full = Y_scan + diag + d_skip

        z_reshaped = z_raw.reshape(num_tokens, num_heads, 1, head_dim).astype(
            jnp.float32
        )
        gated = Y_full * jax.nn.silu(
            z_reshaped * j_mimo_z[None, ...].astype(jnp.float32)
        )
        Y_combined = jnp.sum(
            gated * j_mimo_o[None, ...].astype(jnp.float32), axis=2
        ).reshape(num_tokens, local_intermediate)
        return Y_combined.astype(output_dtype), None

    qk_dot_gamma = (
        jnp.sum(q_pre.astype(jnp.float32) * k_pre.astype(jnp.float32), axis=-1) * gamma
    )
    diag_plus_d = (j_D.astype(jnp.float32)[None, :] + qk_dot_gamma)[
        :, :, None
    ] * v.astype(jnp.float32)
    Y_final = (
        (Y_scan + diag_plus_d)
        .reshape(num_tokens, local_intermediate)
        .astype(output_dtype)
    )
    return Y_final, z_raw


def _update_mamba3_states(
    aux_state: jax.Array,
    recurrent_state: jax.Array,
    new_recurrent_states: jax.Array,
    X_scan: jax.Array,
    k_rot: jax.Array,
    angle_cumsum: jax.Array,
    compact_slots: jax.Array,
    compact_ids: jax.Array,
    effective_query_start_loc: jax.Array,
    compact_valid_slot: jax.Array,
    num_nonempty_seqs: jax.Array,
    *,
    num_heads: int,
    dim_x_aux: int,
    dim_k_aux: int,
) -> tuple[jax.Array, jax.Array]:
    """Scatter updated recurrent and boundary auxiliary states for active rows."""
    num_tokens = X_scan.shape[0]
    k_cap = compact_ids.shape[0]

    updated_recurrent_state = scatter_mamba_states(
        recurrent_state,
        compact_slots,
        compact_valid_slot,
        new_recurrent_states,
        num_active=num_nonempty_seqs,
    )

    last_token_indices = jnp.clip(
        effective_query_start_loc[compact_ids + 1] - 1,
        0,
        jnp.maximum(num_tokens - 1, 0),
    )
    new_prev_x = (
        X_scan[last_token_indices]
        .reshape(k_cap, num_heads, dim_x_aux)
        .astype(aux_state.dtype)
    )
    new_prev_k = (
        k_rot[last_token_indices]
        .reshape(k_cap, num_heads, dim_k_aux)
        .astype(aux_state.dtype)
    )
    new_prev_angle = angle_cumsum[last_token_indices].astype(aux_state.dtype)
    new_aux_for_seqs = jnp.concatenate(
        [new_prev_x, new_prev_k, new_prev_angle], axis=-1
    )
    updated_aux_state = scatter_mamba_states(
        aux_state,
        compact_slots,
        compact_valid_slot,
        new_aux_for_seqs,
        num_active=num_nonempty_seqs,
    )
    return updated_aux_state, updated_recurrent_state


class Mamba3PackedPrefill(NamedTuple):
    """Caller-side prefill bundle pairing kernel inputs with unpack metadata."""

    kernel_inputs: PackedSSD3Prefill
    active_prefill_seq: jax.Array  # (num_seqs,) bool
    valid_prefill_tok: jax.Array  # (num_tokens,) bool
    tok_c: jax.Array  # (num_tokens,) int32
    tok_l: jax.Array  # (num_tokens,) int32


def pack_ragged_ssd3_prefill(
    v: jax.Array,
    k_rot: jax.Array,
    q_rot: jax.Array,
    adt: jax.Array,
    w: jax.Array,
    gamma: jax.Array,
    z_raw: jax.Array | None,
    query_start_loc: jax.Array,
    distribution: jax.Array,
    state_indices: jax.Array,
    valid_state_slot: jax.Array,
    has_initial_state: jax.Array,
    chunk_size: int,
    *,
    is_mimo: bool,
    mimo_rank: int,
    compute_dtype: jax.typing.DTypeLike,
    tok_align: int = _PREFILL_TOK_ALIGN,
) -> Mamba3PackedPrefill:
    """Pack ragged prefill sequences (``q_len > 1``) into aligned buffers."""
    num_tokens, H, P = v.shape
    if query_start_loc.ndim != 1 or query_start_loc.shape[0] < 2:
        raise ValueError(
            "Expected 1D query_start_loc with length >= 2, "
            f"got {query_start_loc.shape}."
        )
    if state_indices.ndim != 1 or state_indices.shape[0] <= 0:
        raise ValueError(
            f"Expected positive 1D state_indices, got {state_indices.shape}."
        )
    # Match `prepare_mamba_batch_metadata`: bound sequences by the per-request
    # metadata length so oversized `query_start_loc` buffers cannot index past
    # `state_indices` / `valid_state_slot` / `has_initial_state`.
    num_seqs = min(query_start_loc.shape[0] - 1, state_indices.shape[0])
    qsl = query_start_loc[: num_seqs + 1]
    seq_state_indices = state_indices[:num_seqs]
    seq_valid_state_slot = valid_state_slot[:num_seqs]
    seq_has_initial_state = has_initial_state[:num_seqs]
    R = mimo_rank if is_mimo else 1
    N = k_rot.shape[-1]
    block_len = chunk_size * R

    num_valid_seqs, effective_qsl, seq_lengths = clip_query_start_loc(qsl, distribution)
    last_valid_loc = effective_qsl[-1]
    prefill_lens = jnp.where(seq_lengths > 1, seq_lengths, 0)
    active_prefill_seq = (jnp.arange(num_seqs, dtype=jnp.int32) < num_valid_seqs) & (
        prefill_lens > 0
    )

    padded_lens = ((prefill_lens + tok_align - 1) // tok_align) * tok_align
    seq_pack_start = jnp.cumsum(
        jnp.concatenate([jnp.zeros((1,), dtype=jnp.int32), padded_lens])
    )[:-1]
    max_active_prefill = min(num_seqs, max(1, num_tokens // 2))
    max_packed_aligned = (
        (num_tokens + max_active_prefill * (tok_align - 1) + tok_align - 1) // tok_align
    ) * tok_align
    t_pad = max_packed_aligned + chunk_size

    seq_num_chunks = (prefill_lens + chunk_size - 1) // chunk_size
    chunk_start_loc = jnp.cumsum(
        jnp.concatenate([jnp.zeros((1,), dtype=jnp.int32), seq_num_chunks])
    )
    num_active_chunks = chunk_start_loc[-1]
    max_chunks = max(
        1, (num_tokens + max_active_prefill * (chunk_size - 1)) // chunk_size
    )

    c_idx = jnp.arange(max_chunks, dtype=jnp.int32)
    c_seq = jnp.minimum(
        jnp.searchsorted(chunk_start_loc[1:], c_idx, side="right"),
        num_seqs - 1,
    )
    local_chunk = c_idx - chunk_start_loc[c_seq]
    is_active_c = c_idx < num_active_chunks

    num_active_prefill_seqs = jnp.sum(active_prefill_seq.astype(jnp.int32))
    is_single_prefill = num_active_prefill_seqs == 1
    first_prefill_seq = jnp.argmax(active_prefill_seq)
    single_start = jnp.where(
        is_single_prefill, effective_qsl[first_prefill_seq], jnp.int32(0)
    )
    single_sub_shift = single_start % tok_align
    single_aligned_start = single_start - single_sub_shift

    chunk_tok_start_general = jnp.where(
        is_active_c, seq_pack_start[c_seq] + local_chunk * chunk_size, jnp.int32(0)
    )
    chunk_tok_start_single = jnp.where(
        is_active_c, single_aligned_start + local_chunk * chunk_size, jnp.int32(0)
    )
    chunk_tok_start = jnp.where(
        is_single_prefill, chunk_tok_start_single, chunk_tok_start_general
    )
    chunk_valid_len = jnp.where(
        is_active_c,
        jnp.clip(prefill_lens[c_seq] - local_chunk * chunk_size, 0, chunk_size),
        jnp.int32(0),
    )
    chunk_is_start = (is_active_c & (local_chunk == 0)).astype(jnp.int32)
    chunk_has_init = (
        is_active_c
        & (local_chunk == 0)
        & seq_has_initial_state[c_seq]
        & seq_valid_state_slot[c_seq]
    ).astype(jnp.int32)
    seq_ord = jnp.cumsum(active_prefill_seq.astype(jnp.int32)) - 1
    chunk_init_idx = jnp.where(
        is_active_c,
        jnp.clip(seq_ord[c_seq], 0, max_active_prefill - 1),
        jnp.int32(0),
    )
    is_last_chunk = is_active_c & (local_chunk == (seq_num_chunks[c_seq] - 1))
    chunk_out_slot = jnp.where(
        is_last_chunk & seq_valid_state_slot[c_seq],
        seq_state_indices[c_seq],
        jnp.int32(-1),
    )

    tok_idx = jnp.arange(num_tokens, dtype=jnp.int32)
    tok_seq = token_sequence_ids(effective_qsl, num_tokens, num_seqs)
    valid_prefill_tok = (tok_idx < last_valid_loc) & (prefill_lens[tok_seq] > 0)
    tok_in_seq = tok_idx - effective_qsl[tok_seq]

    pack_pos = jnp.where(
        valid_prefill_tok, seq_pack_start[tok_seq] + tok_in_seq, jnp.int32(t_pad)
    )
    tok_c_raw = chunk_start_loc[tok_seq] + (tok_in_seq // chunk_size)
    tok_c = jnp.where(valid_prefill_tok, tok_c_raw, jnp.int32(max_chunks))
    tok_l = tok_in_seq % chunk_size

    is_identity_pack = jnp.all(jnp.where(valid_prefill_tok, pack_pos == tok_idx, True))
    use_contiguous_streams = is_single_prefill | is_identity_pack
    stream_sub_shift = jnp.where(is_single_prefill, single_sub_shift, jnp.int32(0))
    stream_pad_right = (t_pad - num_tokens) + (tok_align - 1)

    if is_mimo:
        assert z_raw is not None
        z_3d = z_raw.reshape(num_tokens, H, P)

        def _pack_mimo_contiguous(
            _: None,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            v_h = jnp.swapaxes(v, 0, 1).astype(compute_dtype)
            v_ext = jnp.pad(v_h, ((0, 0), (0, stream_pad_right), (0, 0)))
            v_p = jax.lax.dynamic_slice(v_ext, (0, stream_sub_shift, 0), (H, t_pad, P))

            k_h = jnp.swapaxes(k_rot, 0, 1).astype(compute_dtype)
            k_ext = jnp.pad(k_h, ((0, 0), (0, stream_pad_right), (0, 0), (0, 0)))
            b_p = jax.lax.dynamic_slice(
                k_ext, (0, stream_sub_shift, 0, 0), (H, t_pad, R, N)
            ).reshape(H, t_pad * R, N)

            q_h = jnp.swapaxes(q_rot, 0, 1).astype(compute_dtype)
            q_ext = jnp.pad(q_h, ((0, 0), (0, stream_pad_right), (0, 0), (0, 0)))
            c_p = jax.lax.dynamic_slice(
                q_ext, (0, stream_sub_shift, 0, 0), (H, t_pad, R, N)
            ).reshape(H, t_pad * R, N)

            z_h = jnp.swapaxes(z_3d, 0, 1).astype(compute_dtype)
            z_ext = jnp.pad(z_h, ((0, 0), (0, stream_pad_right), (0, 0)))
            z_p = jax.lax.dynamic_slice(z_ext, (0, stream_sub_shift, 0), (H, t_pad, P))
            return v_p, b_p, c_p, z_p

        def _pack_mimo_scatter(
            _: None,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            v_p = (
                jnp.zeros((H, t_pad, P), dtype=compute_dtype)
                .at[:, pack_pos, :]
                .set(jnp.swapaxes(v, 0, 1).astype(compute_dtype), mode="drop")
            )
            b_p = (
                jnp.zeros((H, t_pad, R, N), dtype=compute_dtype)
                .at[:, pack_pos, :, :]
                .set(jnp.swapaxes(k_rot, 0, 1).astype(compute_dtype), mode="drop")
                .reshape(H, t_pad * R, N)
            )
            c_p = (
                jnp.zeros((H, t_pad, R, N), dtype=compute_dtype)
                .at[:, pack_pos, :, :]
                .set(jnp.swapaxes(q_rot, 0, 1).astype(compute_dtype), mode="drop")
                .reshape(H, t_pad * R, N)
            )
            z_p = (
                jnp.zeros((H, t_pad, P), dtype=compute_dtype)
                .at[:, pack_pos, :]
                .set(jnp.swapaxes(z_3d, 0, 1).astype(compute_dtype), mode="drop")
            )
            return v_p, b_p, c_p, z_p

        v_packed, B_packed, C_packed, z_packed_arr = jax.lax.cond(
            use_contiguous_streams,
            _pack_mimo_contiguous,
            _pack_mimo_scatter,
            operand=None,
        )
        z_packed: jax.Array | None = z_packed_arr
    else:

        def _pack_siso_contiguous(
            _: None,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            v_h = jnp.swapaxes(v, 0, 1).astype(compute_dtype)
            v_ext = jnp.pad(v_h, ((0, 0), (0, stream_pad_right), (0, 0)))
            v_p = jax.lax.dynamic_slice(v_ext, (0, stream_sub_shift, 0), (H, t_pad, P))

            k_h = jnp.swapaxes(k_rot, 0, 1).astype(compute_dtype)
            k_ext = jnp.pad(k_h, ((0, 0), (0, stream_pad_right), (0, 0)))
            b_p = jax.lax.dynamic_slice(k_ext, (0, stream_sub_shift, 0), (H, t_pad, N))

            q_h = jnp.swapaxes(q_rot, 0, 1).astype(compute_dtype)
            q_ext = jnp.pad(q_h, ((0, 0), (0, stream_pad_right), (0, 0)))
            c_p = jax.lax.dynamic_slice(q_ext, (0, stream_sub_shift, 0), (H, t_pad, N))
            return v_p, b_p, c_p

        def _pack_siso_scatter(
            _: None,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            v_p = (
                jnp.zeros((H, t_pad, P), dtype=compute_dtype)
                .at[:, pack_pos, :]
                .set(jnp.swapaxes(v, 0, 1).astype(compute_dtype), mode="drop")
            )
            b_p = (
                jnp.zeros((H, t_pad, N), dtype=compute_dtype)
                .at[:, pack_pos, :]
                .set(jnp.swapaxes(k_rot, 0, 1).astype(compute_dtype), mode="drop")
            )
            c_p = (
                jnp.zeros((H, t_pad, N), dtype=compute_dtype)
                .at[:, pack_pos, :]
                .set(jnp.swapaxes(q_rot, 0, 1).astype(compute_dtype), mode="drop")
            )
            return v_p, b_p, c_p

        v_packed, B_packed, C_packed = jax.lax.cond(
            use_contiguous_streams,
            _pack_siso_contiguous,
            _pack_siso_scatter,
            operand=None,
        )
        z_packed = None

    # Pack per-chunk scalars with 0.0 on padded tail positions; the kernel also
    # zero-masks stream tensors beyond `chunk_valid_len` before contractions so
    # adjacent sequences in the same DMA window cannot poison valid rows.
    def _pack_scalars_scatter(
        _: None,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return (
            jnp.zeros((max_chunks, H, chunk_size), dtype=jnp.float32)
            .at[tok_c, :, tok_l]
            .set(adt.astype(jnp.float32), mode="drop"),
            jnp.zeros((max_chunks, H, chunk_size), dtype=jnp.float32)
            .at[tok_c, :, tok_l]
            .set(w.astype(jnp.float32), mode="drop"),
            jnp.zeros((max_chunks, H, chunk_size), dtype=jnp.float32)
            .at[tok_c, :, tok_l]
            .set(gamma.astype(jnp.float32), mode="drop"),
        )

    if num_tokens >= chunk_size and num_tokens % chunk_size == 0:
        n_tok_chunks = num_tokens // chunk_size
        chunk_pad_tail = max_chunks - n_tok_chunks

        def _pack_one_scalar_contiguous(arr: jax.Array) -> jax.Array:
            masked = jnp.where(valid_prefill_tok[:, None], arr.astype(jnp.float32), 0.0)
            ext = jnp.pad(masked, ((0, num_tokens), (0, 0)))
            shifted = jax.lax.dynamic_slice(ext, (single_start, 0), (num_tokens, H))
            chunked = shifted.reshape(n_tok_chunks, chunk_size, H).transpose(0, 2, 1)
            if chunk_pad_tail > 0:
                return jnp.pad(chunked, ((0, chunk_pad_tail), (0, 0), (0, 0)))
            return chunked

        def _pack_scalars_contiguous(
            _: None,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            return (
                _pack_one_scalar_contiguous(adt),
                _pack_one_scalar_contiguous(w),
                _pack_one_scalar_contiguous(gamma),
            )

        adt_q, w_q, gamma_q = jax.lax.cond(
            is_single_prefill,
            _pack_scalars_contiguous,
            _pack_scalars_scatter,
            operand=None,
        )
    else:
        adt_q, w_q, gamma_q = _pack_scalars_scatter(None)

    if is_mimo and R > 1:
        adt_z = jnp.zeros((max_chunks, H, chunk_size, R - 1), dtype=jnp.float32)
        adt_c = jnp.concatenate([adt_q[..., None], adt_z], axis=-1).reshape(
            max_chunks, H, block_len
        )
        w_c = jnp.broadcast_to(w_q[..., None], (max_chunks, H, chunk_size, R)).reshape(
            max_chunks, H, block_len
        )
        gamma_c = jnp.broadcast_to(
            gamma_q[..., None], (max_chunks, H, chunk_size, R)
        ).reshape(max_chunks, H, block_len)
    else:
        adt_c = adt_q
        w_c = w_q
        gamma_c = gamma_q

    return Mamba3PackedPrefill(
        kernel_inputs=PackedSSD3Prefill(
            v_packed=v_packed,
            B_packed=B_packed,
            C_packed=C_packed,
            adt_c=adt_c,
            w_c=w_c,
            gamma_c=gamma_c,
            z_packed=z_packed,
            chunk_tok_start=chunk_tok_start,
            chunk_is_start=chunk_is_start,
            chunk_has_init=chunk_has_init,
            chunk_init_idx=chunk_init_idx,
            chunk_out_slot=chunk_out_slot,
            num_active_chunks=num_active_chunks,
            chunk_valid_len=chunk_valid_len,
        ),
        active_prefill_seq=active_prefill_seq,
        valid_prefill_tok=valid_prefill_tok,
        tok_c=tok_c,
        tok_l=tok_l,
    )


def _finalize_decode_output(
    Y_1tok_with_diag: jax.Array,
    X_0: jax.Array,
    z_raw: jax.Array,
    safe_start_tokens: jax.Array,
    j_D: jax.Array,
    j_mimo_o: jax.Array | None,
    j_mimo_z: jax.Array | None,
    *,
    num_heads: int,
    head_dim: int,
    is_mimo: bool,
    output_dtype: jax.typing.DTypeLike,
) -> jax.Array:
    """Add ``D`` skip and (for MIMO) apply ``silu(z * mimo_z) * mimo_o``."""
    if is_mimo:
        if j_mimo_o is None or j_mimo_z is None:
            raise ValueError("j_mimo_o and j_mimo_z are required when is_mimo=True.")
        k_cap = Y_1tok_with_diag.shape[0]
        y_full = Y_1tok_with_diag + j_D.astype(jnp.float32)[
            None, :, None, None
        ] * X_0.astype(jnp.float32)
        z_0 = (
            z_raw[safe_start_tokens]
            .reshape(k_cap, num_heads, 1, head_dim)
            .astype(jnp.float32)
        )
        gated = y_full * jax.nn.silu(z_0 * j_mimo_z[None, ...].astype(jnp.float32))
        y_comb = jnp.sum(gated * j_mimo_o[None, ...].astype(jnp.float32), axis=2)
        return y_comb.astype(output_dtype)

    y_full = Y_1tok_with_diag[:, :, 0, :] + j_D.astype(jnp.float32)[
        None, :, None
    ] * X_0[:, :, 0, :].astype(jnp.float32)
    return y_full.astype(output_dtype)


def _update_aux_state(
    aux_state: jax.Array,
    X_last: jax.Array,
    k_rot_last: jax.Array,
    angle_last: jax.Array,
    compact_slots: jax.Array,
    compact_valid_slot: jax.Array,
    num_nonempty_seqs: jax.Array,
    *,
    num_heads: int,
    dim_x_aux: int,
    dim_k_aux: int,
) -> jax.Array:
    """Scatter updated boundary auxiliary states for active rows."""
    k_cap = compact_slots.shape[0]
    new_prev_x = X_last.reshape(k_cap, num_heads, dim_x_aux).astype(aux_state.dtype)
    new_prev_k = k_rot_last.reshape(k_cap, num_heads, dim_k_aux).astype(aux_state.dtype)
    new_prev_angle = angle_last.astype(aux_state.dtype)
    new_aux_for_seqs = jnp.concatenate(
        [new_prev_x, new_prev_k, new_prev_angle], axis=-1
    )
    return scatter_mamba_states(
        aux_state,
        compact_slots,
        compact_valid_slot,
        new_aux_for_seqs,
        num_active=num_nonempty_seqs,
    )


def _run_fused_ssd3_mixer3(
    v: jax.Array,
    z_raw: jax.Array,
    q_rot: jax.Array,
    k_rot: jax.Array,
    adt: jax.Array,
    gamma: jax.Array,
    beta: jax.Array,
    prev_x_seqs: jax.Array,
    prev_k_seqs: jax.Array,
    recurrent_state: jax.Array,
    j_D: jax.Array,
    j_mimo_x: jax.Array | None,
    j_mimo_o: jax.Array | None,
    j_mimo_z: jax.Array | None,
    state_indices: jax.Array,
    query_start_loc: jax.Array,
    distribution: jax.Array,
    meta: MambaBatchMetadata,
    compact_ids: jax.Array,
    compact_slots: jax.Array,
    compact_safe_slots: jax.Array,
    compact_valid_slot: jax.Array,
    valid_init_compact: jax.Array,
    compact_is_decode: jax.Array,
    safe_start_tokens: jax.Array,
    no_prefill_seqs: jax.Array,
    *,
    max_reqs: int,
    num_heads: int,
    head_dim: int,
    d_state: int,
    chunk_size: int,
    r: int,
    is_mimo: bool,
    output_dtype: jax.typing.DTypeLike,
    interpret: bool,
) -> tuple[jax.Array, jax.Array]:
    """Execute fused in-place decode and single-kernel ragged prefill."""
    num_tokens = v.shape[0]
    k_cap = compact_ids.shape[0]
    local_intermediate = num_heads * head_dim
    decode_tok_indices = jnp.where(compact_is_decode, safe_start_tokens, num_tokens)

    def _run_decode_inplace(rec_in: jax.Array) -> tuple[jax.Array, jax.Array]:
        if is_mimo:
            if j_mimo_x is None:
                raise ValueError("j_mimo_x is required when is_mimo=True.")
            X_0 = (
                v[safe_start_tokens][:, :, None, :].astype(jnp.float32)
                * j_mimo_x[None, ...].astype(jnp.float32)
            ).astype(v.dtype)
            k_rot_0 = k_rot[safe_start_tokens]
            q_rot_0 = q_rot[safe_start_tokens]
        else:
            X_0 = v[safe_start_tokens][:, :, None, :]
            k_rot_0 = k_rot[safe_start_tokens][:, :, None, :]
            q_rot_0 = q_rot[safe_start_tokens][:, :, None, :]

        prev_x_0 = prev_x_seqs.reshape(k_cap, num_heads, r, head_dim)
        prev_k_0 = prev_k_seqs.reshape(k_cap, num_heads, r, d_state)
        exp_adt_0 = jnp.exp(adt[safe_start_tokens])
        gamma_0 = gamma[safe_start_tokens]
        beta_0 = beta[safe_start_tokens]

        rec_out, Y_1tok_with_diag = ssd3_decode_inplace_pallas(
            rec_in,
            X_0,
            k_rot_0,
            q_rot_0,
            prev_x_0,
            prev_k_0,
            exp_adt_0,
            gamma_0,
            beta_0,
            compact_slots,
            compact_valid_slot,
            valid_init_compact,
            compact_is_decode,
            meta.num_nonempty_seqs,
            interpret=interpret,
        )
        Y_1tok_final = _finalize_decode_output(
            Y_1tok_with_diag,
            X_0,
            z_raw,
            safe_start_tokens,
            j_D,
            j_mimo_o,
            j_mimo_z,
            num_heads=num_heads,
            head_dim=head_dim,
            is_mimo=is_mimo,
            output_dtype=output_dtype,
        )
        return rec_out, Y_1tok_final

    def _pure_decode_branch(rec_in: jax.Array) -> tuple[jax.Array, jax.Array]:
        rec_out, Y_1tok_final = _run_decode_inplace(rec_in)
        y_zeros = jnp.zeros((num_tokens, num_heads, head_dim), dtype=output_dtype)
        y_merged = y_zeros.at[decode_tok_indices].set(Y_1tok_final, mode="drop")
        return y_merged.reshape(num_tokens, local_intermediate), rec_out

    def _general_ragged_branch(rec_in: jax.Array) -> tuple[jax.Array, jax.Array]:
        has_decodes = jnp.any(compact_is_decode)
        rec_after_dec, Y_1tok_final = jax.lax.cond(
            has_decodes,
            _run_decode_inplace,
            lambda r_st: (
                r_st,
                jnp.zeros((k_cap, num_heads, head_dim), dtype=output_dtype),
            ),
            operand=rec_in,
        )

        w = _compute_trapezoidal_scale(
            gamma, beta, meta.effective_query_start_loc, max_reqs=max_reqs
        )
        packed = pack_ragged_ssd3_prefill(
            v,
            k_rot,
            q_rot,
            adt,
            w,
            gamma,
            z_raw if is_mimo else None,
            query_start_loc[: max_reqs + 1],
            distribution,
            state_indices,
            meta.valid_state_slot,
            meta.has_initial_state,
            chunk_size,
            is_mimo=is_mimo,
            mimo_rank=r,
            compute_dtype=v.dtype,
        )

        active_prefill_compact = (
            meta.compact_valid & packed.active_prefill_seq[compact_ids]
        )
        valid_init_prefill = valid_init_compact & active_prefill_compact
        has_init_prefill = jnp.any(valid_init_prefill)
        init_states_prefill = gather_active_mamba_states(
            rec_after_dec,
            compact_safe_slots,
            valid_init_prefill,
            num_active=meta.num_nonempty_seqs,
        )
        init_states_aug = jax.lax.cond(
            has_init_prefill,
            lambda s_in: _augment_initial_states_trapezoidal(
                s_in,
                prev_x_seqs,
                prev_k_seqs,
                beta,
                safe_start_tokens,
                valid_init_prefill,
                num_heads=num_heads,
                head_dim=head_dim,
                d_state=d_state,
                r=r,
                is_mimo=is_mimo,
            ),
            lambda s_in: s_in,
            operand=init_states_prefill,
        )
        init_h_per_seq = pack_active_chunk_initial_states(
            init_states_aug,
            active_prefill_compact,
            has_init_prefill,
            num_active=meta.num_nonempty_seqs,
            max_chunk_seqs=min(max_reqs, max(1, num_tokens // 2)),
        )

        Y_out_chunks, rec_out = ssd3_fused_ragged_prefill_pallas(
            packed.kernel_inputs,
            j_D,
            j_mimo_x if is_mimo else None,
            j_mimo_o if is_mimo else None,
            j_mimo_z if is_mimo else None,
            init_h_per_seq,
            rec_after_dec,
            chunk_size=chunk_size,
            mimo_rank=r,
            is_mimo=is_mimo,
            num_tokens_bucket=num_tokens,
            interpret=interpret,
        )

        def _unpack_gather(y_chunks: jax.Array) -> jax.Array:
            safe_c = jnp.where(packed.valid_prefill_tok, packed.tok_c, jnp.int32(0))
            safe_l = jnp.where(packed.valid_prefill_tok, packed.tok_l, jnp.int32(0))
            return jnp.where(
                packed.valid_prefill_tok[:, None, None],
                y_chunks[safe_c, :, safe_l, :].astype(output_dtype),
                jnp.zeros((), dtype=output_dtype),
            )

        if num_tokens >= chunk_size and num_tokens % chunk_size == 0:
            n_tok_chunks = num_tokens // chunk_size
            is_single_prefill = (
                jnp.sum(packed.active_prefill_seq.astype(jnp.int32)) == 1
            )
            first_prefill_seq = jnp.argmax(packed.active_prefill_seq)
            single_start = jnp.where(
                is_single_prefill,
                meta.effective_query_start_loc[first_prefill_seq],
                jnp.int32(0),
            )

            def _unpack_contiguous(y_chunks: jax.Array) -> jax.Array:
                y_flat = (
                    y_chunks[:n_tok_chunks]
                    .transpose(0, 2, 1, 3)
                    .reshape(num_tokens, num_heads, head_dim)
                    .astype(output_dtype)
                )
                y_ext = jnp.pad(y_flat, ((num_tokens, 0), (0, 0), (0, 0)))
                y_shifted = jax.lax.dynamic_slice(
                    y_ext,
                    (num_tokens - single_start, 0, 0),
                    (num_tokens, num_heads, head_dim),
                )
                return jnp.where(
                    packed.valid_prefill_tok[:, None, None],
                    y_shifted,
                    jnp.zeros((), dtype=output_dtype),
                )

            Y_prefill = jax.lax.cond(
                is_single_prefill,
                _unpack_contiguous,
                _unpack_gather,
                operand=Y_out_chunks,
            )
        else:
            Y_prefill = _unpack_gather(Y_out_chunks)
        Y_merged = Y_prefill.at[decode_tok_indices].set(Y_1tok_final, mode="drop")
        return Y_merged.reshape(num_tokens, local_intermediate), rec_out

    if num_tokens <= 1:
        return _pure_decode_branch(recurrent_state)
    return jax.lax.cond(
        no_prefill_seqs,
        _pure_decode_branch,
        _general_ragged_branch,
        operand=recurrent_state,
    )


def run_jax_mamba_mixer3_local(
    j_projected_states: jax.Array,
    aux_state: jax.Array,
    recurrent_state: jax.Array,
    j_B_norm_weight: jax.Array,
    j_C_norm_weight: jax.Array,
    j_B_bias: jax.Array,
    j_C_bias: jax.Array,
    j_D: jax.Array,
    j_dt_bias: jax.Array,
    j_norm_weight: jax.Array | None,
    j_mimo_x: jax.Array | None,
    j_mimo_o: jax.Array | None,
    j_mimo_z: jax.Array | None,
    state_indices: jax.Array,
    query_start_loc: jax.Array,
    distribution: jax.Array,
    seq_lens: jax.Array,
    *,
    num_heads: int,
    head_dim: int,
    n_groups: int,
    d_state: int,
    num_rope_angles: int,
    chunk_size: int,
    is_mimo: bool = False,
    mimo_rank: int = 1,
    A_floor: float = 1e-4,
    rms_norm_eps: float = 1e-5,
    apply_rms_norm: bool = True,
    ssd_backend: Mamba3SsdBackend | str = Mamba3SsdBackend.HYBRID,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run local per-rank Mamba-3 mixer over a ragged batch."""
    r = mimo_rank if is_mimo else 1
    num_tokens = j_projected_states.shape[0]
    max_reqs = seq_lens.shape[0]
    num_slots = recurrent_state.shape[0]
    resolved_backend = Mamba3SsdBackend(ssd_backend)

    use_fused = False
    effective_chunk_size = chunk_size
    if resolved_backend is Mamba3SsdBackend.FUSED:
        if is_supported_by_ssd3_fused_pallas(
            num_heads=num_heads,
            head_dim=head_dim,
            d_state=d_state,
            chunk_size=chunk_size,
            mimo_rank=r,
            is_mimo=is_mimo,
            input_dtype=j_projected_states.dtype,
            rec_dtype=recurrent_state.dtype,
            interpret=interpret,
        ):
            use_fused = True
        else:
            logger.warning_once(
                "MambaMixer3: TPU_MAMBA3_SSD_BACKEND=fused is unsupported for "
                "num_heads=%d head_dim=%d d_state=%d chunk_size=%d "
                "is_mimo=%s mimo_rank=%d input_dtype=%s rec_dtype=%s; falling "
                "back to hybrid SSD-3 backend.",
                num_heads,
                head_dim,
                d_state,
                chunk_size,
                is_mimo,
                r,
                j_projected_states.dtype,
                recurrent_state.dtype,
            )
            if TPU_SSD_BLOCK_LEN % r == 0:
                effective_chunk_size = TPU_SSD_BLOCK_LEN // r

    meta = prepare_mamba_batch_metadata(
        query_start_loc,
        seq_lens,
        distribution,
        state_indices,
        num_tokens=num_tokens,
        num_slots=num_slots,
    )
    # Unlike Mamba-2 (where `ragged_causal_conv1d` splits decode vs prefill at
    # `distribution[0]`), Mamba-3 evaluates every 1-token sequence in
    # `_eval_single_token_decode` regardless of `distribution[0]`, so the
    # chunked SSD-3 scan can be skipped whenever no active request has `q_len > 1`.
    no_prefill_seqs = ~jnp.any(meta.is_prefill_seq)

    compact_ids = meta.compact_seq_ids
    compact_slots = state_indices[compact_ids]
    compact_safe_slots = meta.safe_state_indices[compact_ids]
    compact_valid_slot = meta.compact_valid & meta.valid_state_slot[compact_ids]
    valid_init_compact = compact_valid_slot & meta.has_initial_state[compact_ids]
    compact_is_decode = meta.compact_valid & meta.is_decode_seq[compact_ids]
    safe_start_tokens = jnp.clip(
        meta.effective_query_start_loc[compact_ids],
        0,
        jnp.maximum(num_tokens - 1, 0),
    )
    seq_start_tokens = jnp.where(meta.compact_valid, safe_start_tokens, num_tokens)

    z_raw, v, q_pre, k_pre, dd_dt, dd_A, trap_raw, angle_raw = _project_and_norm_qkv(
        j_projected_states,
        j_B_norm_weight,
        j_C_norm_weight,
        j_B_bias,
        j_C_bias,
        num_heads=num_heads,
        head_dim=head_dim,
        n_groups=n_groups,
        d_state=d_state,
        r=r,
        is_mimo=is_mimo,
        rms_norm_eps=rms_norm_eps,
    )

    dim_x_aux = r * head_dim
    dim_k_aux = r * d_state
    aux_for_seqs = gather_active_mamba_states(
        aux_state,
        compact_safe_slots,
        valid_init_compact,
        num_active=meta.num_nonempty_seqs,
    )
    prev_x_seqs = aux_for_seqs[..., :dim_x_aux]
    prev_k_seqs = aux_for_seqs[..., dim_x_aux : dim_x_aux + dim_k_aux]
    prev_angle_seqs = aux_for_seqs[..., dim_x_aux + dim_k_aux :]

    X_scan, q_rot, k_rot, k_scaled, adt, gamma, beta, angle_cumsum = (
        _discretize_and_apply_rope(
            v,
            q_pre,
            k_pre,
            dd_dt,
            dd_A,
            trap_raw,
            angle_raw,
            j_dt_bias,
            j_mimo_x,
            prev_angle_seqs,
            meta.effective_query_start_loc,
            seq_start_tokens,
            valid_init_compact,
            max_reqs=max_reqs,
            num_rope_angles=num_rope_angles,
            A_floor=A_floor,
            is_mimo=is_mimo,
            skip_angle_scan=no_prefill_seqs if use_fused else None,
        )
    )

    if use_fused:
        Y_final, updated_recurrent_state = _run_fused_ssd3_mixer3(
            v,
            z_raw,
            q_rot,
            k_rot,
            adt,
            gamma,
            beta,
            prev_x_seqs,
            prev_k_seqs,
            recurrent_state,
            j_D,
            j_mimo_x,
            j_mimo_o,
            j_mimo_z,
            state_indices,
            query_start_loc,
            distribution,
            meta,
            compact_ids,
            compact_slots,
            compact_safe_slots,
            compact_valid_slot,
            valid_init_compact,
            compact_is_decode,
            safe_start_tokens,
            no_prefill_seqs,
            max_reqs=max_reqs,
            num_heads=num_heads,
            head_dim=head_dim,
            d_state=d_state,
            chunk_size=effective_chunk_size,
            r=r,
            is_mimo=is_mimo,
            output_dtype=j_projected_states.dtype,
            interpret=interpret,
        )
        last_token_indices = jnp.clip(
            meta.effective_query_start_loc[compact_ids + 1] - 1,
            0,
            jnp.maximum(num_tokens - 1, 0),
        )
        if is_mimo:
            if j_mimo_x is None:
                raise ValueError("j_mimo_x is required when is_mimo=True.")
            X_last = (
                v[last_token_indices][:, :, None, :].astype(jnp.float32)
                * j_mimo_x[None, ...].astype(jnp.float32)
            ).astype(v.dtype)
        else:
            X_last = v[last_token_indices]
        updated_aux_state = _update_aux_state(
            aux_state,
            X_last,
            k_rot[last_token_indices],
            angle_cumsum[last_token_indices],
            compact_slots,
            compact_valid_slot,
            meta.num_nonempty_seqs,
            num_heads=num_heads,
            dim_x_aux=dim_x_aux,
            dim_k_aux=dim_k_aux,
        )
        gate_for_norm = None if is_mimo else z_raw
    else:
        init_states_compact = gather_active_mamba_states(
            recurrent_state,
            compact_safe_slots,
            valid_init_compact,
            num_active=meta.num_nonempty_seqs,
        )
        init_states_augmented = _augment_initial_states_trapezoidal(
            init_states_compact,
            prev_x_seqs,
            prev_k_seqs,
            beta,
            safe_start_tokens,
            valid_init_compact,
            num_heads=num_heads,
            head_dim=head_dim,
            d_state=d_state,
            r=r,
            is_mimo=is_mimo,
        )

        Y_scan_1tok, new_rec_1tok, decode_tok_indices = _eval_single_token_decode(
            X_scan,
            k_scaled,
            q_rot,
            adt,
            init_states_augmented,
            safe_start_tokens,
            compact_is_decode,
            is_mimo=is_mimo,
        )

        def _pure_decode_branch(_: None) -> tuple[jax.Array, jax.Array]:
            y_zeros = jnp.zeros(X_scan.shape, dtype=jnp.float32)
            y_scan_out = y_zeros.at[decode_tok_indices].set(Y_scan_1tok, mode="drop")
            return y_scan_out, new_rec_1tok

        def _general_ragged_branch(_: None) -> tuple[jax.Array, jax.Array]:
            return _run_ragged_ssd3_scan(
                X_scan,
                k_scaled,
                q_rot,
                adt,
                query_start_loc,
                distribution,
                init_states_augmented,
                valid_init_compact,
                compact_ids,
                meta.compact_valid,
                compact_is_decode,
                meta.num_nonempty_seqs,
                Y_scan_1tok,
                new_rec_1tok,
                decode_tok_indices,
                num_heads=num_heads,
                head_dim=head_dim,
                chunk_size=effective_chunk_size,
                r=r,
                is_mimo=is_mimo,
                compute_dtype=v.dtype,
                interpret=interpret,
            )

        if num_tokens <= 1:
            Y_scan, new_recurrent_states = _pure_decode_branch(None)
        else:
            Y_scan, new_recurrent_states = jax.lax.cond(
                no_prefill_seqs,
                _pure_decode_branch,
                _general_ragged_branch,
                operand=None,
            )

        Y_final, gate_for_norm = _apply_mamba3_diag_skip_and_gate(
            Y_scan,
            v,
            X_scan,
            q_pre,
            k_pre,
            gamma,
            z_raw,
            j_D,
            j_mimo_x,
            j_mimo_o,
            j_mimo_z,
            num_heads=num_heads,
            head_dim=head_dim,
            is_mimo=is_mimo,
            output_dtype=j_projected_states.dtype,
        )

        updated_aux_state, updated_recurrent_state = _update_mamba3_states(
            aux_state,
            recurrent_state,
            new_recurrent_states,
            X_scan,
            k_rot,
            angle_cumsum,
            compact_slots,
            compact_ids,
            meta.effective_query_start_loc,
            compact_valid_slot,
            meta.num_nonempty_seqs,
            num_heads=num_heads,
            dim_x_aux=dim_x_aux,
            dim_k_aux=dim_k_aux,
        )

    if apply_rms_norm:
        Y_out = jax_gated_rms_norm(
            x=Y_final,
            gate=gate_for_norm,
            weight=j_norm_weight,
            eps=rms_norm_eps,
            n_groups=n_groups,
        )
    else:
        Y_out = Y_final.astype(j_projected_states.dtype)

    return updated_aux_state, updated_recurrent_state, Y_out


def run_jax_mamba_mixer3(
    j_projected_states: jax.Array,
    aux_state: jax.Array,
    recurrent_state: jax.Array,
    j_B_norm_weight: jax.Array,
    j_C_norm_weight: jax.Array,
    j_B_bias: jax.Array,
    j_C_bias: jax.Array,
    j_D: jax.Array,
    j_dt_bias: jax.Array,
    j_norm_weight: jax.Array | None,
    j_mimo_x: jax.Array | None,
    j_mimo_o: jax.Array | None,
    j_mimo_z: jax.Array | None,
    state_indices: jax.Array,
    query_start_loc: jax.Array,
    distribution: jax.Array,
    seq_lens: jax.Array,
    *,
    mesh: jax.sharding.Mesh,
    num_heads: int,
    head_dim: int,
    n_groups: int,
    d_state: int,
    num_rope_angles: int,
    chunk_size: int = TPU_SSD_BLOCK_LEN,
    is_mimo: bool = False,
    mimo_rank: int = 1,
    A_floor: float = 1e-4,
    rms_norm_eps: float = 1e-5,
    apply_rms_norm: bool = True,
    ssd_backend: Mamba3SsdBackend | str = Mamba3SsdBackend.HYBRID,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run Mamba-3 mixer over the worker's single-device TPU mesh."""
    local_fn = functools.partial(
        run_jax_mamba_mixer3_local,
        num_heads=num_heads,
        head_dim=head_dim,
        n_groups=n_groups,
        d_state=d_state,
        num_rope_angles=num_rope_angles,
        chunk_size=chunk_size,
        is_mimo=is_mimo,
        mimo_rank=mimo_rank,
        A_floor=A_floor,
        rms_norm_eps=rms_norm_eps,
        apply_rms_norm=apply_rms_norm,
        ssd_backend=ssd_backend,
        interpret=interpret,
    )
    return run_replicated_shard_map(
        local_fn,
        mesh,
        j_projected_states,
        aux_state,
        recurrent_state,
        j_B_norm_weight,
        j_C_norm_weight,
        j_B_bias,
        j_C_bias,
        j_D,
        j_dt_bias,
        j_norm_weight,
        j_mimo_x,
        j_mimo_o,
        j_mimo_z,
        state_indices,
        query_start_loc,
        distribution,
        seq_lens,
    )
