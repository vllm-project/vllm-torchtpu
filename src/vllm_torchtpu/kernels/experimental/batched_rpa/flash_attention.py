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

import math

import jax
import jax.numpy as jnp
from jax import lax

from vllm_torchtpu.kernels.experimental.batched_rpa import configs, utils
from vllm_torchtpu.kernels.experimental.batched_rpa.schedule import SmemWrapper

_LOG2_E = 1.0 / math.log(2.0)
# Exact power-of-two scale (2^8 = 256 <= E4M3 max 448) maps softmax P in [0, 1]
# to [0, 256], avoiding E4M3 subnormal/underflow under strong attention sinks.
_FP8_P_LOG2_SHIFT = 8.0
_FP8_P_SCALE = 256.0


def flash_attention_qk_softmax(
    step: jax.Array,
    q: jax.Array,  # [B, KV, TQ, H]
    k: jax.Array,  # [B, KV, S, H] or [B, KV, H, S]
    m_prev: jax.Array,  # [KV, TQ, 128]
    l_prev: jax.Array,  # [KV, TQ, 128]
    is_last_k: SmemWrapper,  # [steps, B]
    *,
    custom_mask: list[jax.Array] | None,
    cfgs: configs.RpaConfigs,
    bq_start: int,
    k_scale: jax.Array | float | None = None,  # [B, KV, S]
    carry_only: bool = False,
):
    """Flash attention kernel."""
    b, k_heads, tq, h_size = q.shape

    use_log2_fp8_softmax = cfgs.use_log2_fp8_softmax

    if cfgs.serve.scale_q is not None or cfgs.use_fp8_compute:
        if cfgs.serve.scale_q is not None and float(cfgs.serve.scale_q) != 1.0:
            q = q / cfgs.serve.scale_q
        if q.dtype != k.dtype:
            if jnp.issubdtype(k.dtype, jnp.floating):
                dtype_info = jnp.finfo(k.dtype)
                q = jnp.clip(q, min=float(dtype_info.min), max=float(dtype_info.max))
            q = q.astype(k.dtype)

    if cfgs.serve.kv_layout == configs.KVLayout.SEQ_ALONG_LANE:
        s = k.shape[-1]
        qk = lax.dot(
            q.reshape(-1, tq, h_size),
            k.reshape(-1, h_size, s),
            dimension_numbers=(([2], [1]), ([0], [0])),
            preferred_element_type=jnp.float32,
        )
    else:
        s = k.shape[-2]
        qk = lax.dot(
            q.reshape(-1, tq, h_size),
            k.reshape(-1, s, h_size),
            dimension_numbers=(([2], [2]), ([0], [0])),
            preferred_element_type=jnp.float32,
        )
    qk = qk.reshape(b, k_heads, tq, s)

    # Fuse scalar multipliers (sm_scale, static scale_q, static k_scale, and
    # optional log2(e)) into a single FP32 VPU multiply on qk.
    scalar_scale = float(cfgs.model.sm_scale)
    if use_log2_fp8_softmax:
        scalar_scale *= _LOG2_E
    if cfgs.serve.scale_q is not None:
        scalar_scale *= float(cfgs.serve.scale_q)
    scalar_k_scale = isinstance(k_scale, (int, float))
    if scalar_k_scale:
        scalar_scale *= float(k_scale)

    if scalar_scale != 1.0:
        qk *= scalar_scale
    if k_scale is not None and not scalar_k_scale:
        qk *= k_scale

    # Masks without a query dimension ([KV, 1, S]: the key-position-only
    # CACHE_ONLY masks) select on the f32 scores in the same pass as the
    # scaling, before the convert. Without a soft cap only: it must see the
    # unmasked scores.
    key_only_mask = (
        custom_mask is not None
        and cfgs.model.soft_cap is None
        and custom_mask[0].shape[-2] == 1
    )
    if key_only_mask:
        assert custom_mask is not None
        qk = jnp.where(jnp.stack(custom_mask, axis=0), qk, cfgs.model.mask_value)

    # We convert to the output dtype after scaling, because especially for very
    # low precision, we want to have 32-bit scale factors and do scaling in fp32.
    qk = qk.astype(cfgs.serve.dtype_out)

    if cfgs.model.soft_cap is not None:
        qk = cfgs.model.soft_cap * jnp.tanh(qk / cfgs.model.soft_cap)

    if custom_mask is not None and not key_only_mask:
        qk_masked = []
        for b_idx in range(cfgs.block.batch_size):
            mask_b = custom_mask[b_idx]
            qk_masked.append(jnp.where(mask_b, qk[b_idx], cfgs.model.mask_value))
        qk = jnp.stack(qk_masked, axis=0)

    m_curr = jnp.max(qk, axis=-1, keepdims=True)

    alpha_list = []
    m_next_list = []

    exp_fn = jnp.exp2 if use_log2_fp8_softmax else jnp.exp
    for b_idx in range(cfgs.block.batch_size):
        m_curr_b = m_curr[b_idx]
        m_next_b = jnp.maximum(m_prev, m_curr_b)
        alpha_b = exp_fn(m_prev - m_next_b)
        alpha_list.append(alpha_b)
        m_next_list.append(m_next_b)
        m_prev = (
            m_next_b
            if carry_only
            else jnp.where(is_last_k[step, b_idx], -jnp.inf, m_next_b)
        )

    m_next = jnp.stack(m_next_list, axis=0)
    qk_shifted = qk - utils.broadcast_minor(m_next, qk.shape)
    if use_log2_fp8_softmax:
        # Add +8.0 after (qk - m_next) <= 0 rather than subtracting from m_next,
        # so large BF16 m_next (e.g. 2064 where ULP=16) cannot round m_next - 8
        # down and push the peak past E4M3 max (448). Both l and o scale by 256x
        # and cancel identically in the final o / l division.
        p = jnp.exp2(qk_shifted + jnp.asarray(_FP8_P_LOG2_SHIFT, dtype=qk.dtype))
    else:
        p = exp_fn(qk_shifted)
    p_rowsum = jnp.sum(p, axis=-1, keepdims=True, dtype=cfgs.serve.dtype_out)

    l_next_list = []
    for b_idx in range(cfgs.block.batch_size):
        l_next_b = alpha_list[b_idx] * l_prev + p_rowsum[b_idx]
        l_next_list.append(l_next_b)
        if cfgs.fuse_accum and not carry_only:
            # Reset with a select rather than relying on alpha == 0 (since
            # 0 * NaN == NaN). Note: these NaNs are not produced by this kernel
            # itself; they are observed mid-batch during decode when a corrupted
            # MTP draft writes NaN into one sequence's KV cache, which would
            # otherwise leak into every subsequent sequence in the batch. The
            # normal/default prefill path (`not cfgs.fuse_accum`) is unaffected
            # and skips this select to avoid extra vector ops across `bq_c`
            # query chunks.
            l_prev = jnp.where(is_last_k[step, b_idx], 0.0, l_next_b)
        else:
            l_prev = l_next_b

    l_next = jnp.stack(l_next_list, axis=0)

    return p, alpha_list, m_next, l_next, m_prev, l_prev


def flash_attention_pv(
    p: jax.Array,  # [B, KV, TQ, S]
    v: jax.Array,  # [B, KV, S, H] or [B, KV, H, S]
    alpha_list: list[jax.Array],  # B * [KV, TQ, 128]
    o_prev: jax.Array,  # [KV, TQ, H]
    step: jax.Array,
    is_last_k: SmemWrapper,  # [steps, B]
    cfgs: configs.RpaConfigs,
    v_scale: jax.Array | None = None,  # [B, KV, S]
    carry_only: bool = False,
):
    """Flash attention kernel."""
    b, k_heads, tq, s = p.shape

    # Because we sum along the sequence dimension in this matmul, we must do the
    # per-token scaling before the matmul. Therefore, there is separate logic
    # here for per-token and per-tensor scaling, unlike the qk matmul.
    if cfgs.serve.per_token_scale:
        assert v_scale is not None
        v_sc = v_scale[:, :, jnp.newaxis, :]
        # We can scale p or v, and because p will be smaller especially for decode
        # workflows, we scale p to save some time.
        p = p.astype(v_sc.dtype) * v_sc

    use_fp8_pv = cfgs.use_fp8_compute
    p_folded_in_softmax = cfgs.use_log2_fp8_softmax
    if use_fp8_pv:
        if not p_folded_in_softmax:
            p = (p * jnp.asarray(_FP8_P_SCALE, dtype=p.dtype)).astype(v.dtype)
        else:
            p = p.astype(v.dtype)

    if cfgs.serve.kv_layout == configs.KVLayout.SEQ_ALONG_LANE:
        h_size = v.shape[-2]
        pv = lax.dot(
            p.reshape(-1, tq, s),
            v.reshape(-1, h_size, s),
            dimension_numbers=(([2], [2]), ([0], [0])),
            preferred_element_type=jnp.float32,
        )
    else:
        h_size = v.shape[-1]
        pv = lax.dot(
            p.reshape(-1, tq, s),
            v.reshape(-1, s, h_size),
            dimension_numbers=(([2], [1]), ([0], [0])),
            preferred_element_type=jnp.float32,
        )
    v_scale_scalar = (
        float(cfgs.serve.scale_v)
        if not cfgs.serve.per_token_scale and cfgs.serve.scale_v is not None
        else 1.0
    )
    if use_fp8_pv and not p_folded_in_softmax:
        v_scale_scalar /= _FP8_P_SCALE
    if v_scale_scalar != 1.0:
        pv = pv * v_scale_scalar
    pv = pv.astype(cfgs.serve.dtype_out).reshape(b, k_heads, tq, h_size)

    o_next_list = []
    for b_idx in range(cfgs.block.batch_size):
        alpha_b = utils.broadcast_minor(alpha_list[b_idx], o_prev.shape)
        o_next_b = alpha_b * o_prev + pv[b_idx]
        o_next_list.append(o_next_b)
        if cfgs.fuse_accum and not carry_only:
            # Same select reset as l_prev in flash_attention_qk_softmax.
            o_prev = jnp.where(is_last_k[step, b_idx], 0.0, o_next_b)
        else:
            o_prev = o_next_b
    o_next = jnp.stack(o_next_list, axis=0)

    return o_next, o_prev


def compute_lse(
    batch_m: jax.Array,
    batch_l: jax.Array,
    cfgs: configs.RpaConfigs,
) -> jax.Array:
    """Computes natural-log unscaled LSE from running softmax (m, l) state."""
    if cfgs.use_log2_fp8_softmax:
        # batch_m is in log2 units and batch_l is scaled by _FP8_P_SCALE;
        # convert once per sequence back to unscaled natural-log LSE.
        ln2 = jnp.asarray(math.log(2.0), dtype=jnp.float32)
        log_p_scale = jnp.asarray(math.log(_FP8_P_SCALE), dtype=jnp.float32)
        return (
            batch_m.astype(jnp.float32) * ln2
            + jnp.log(jnp.maximum(batch_l.astype(jnp.float32), 1e-9))
            - log_p_scale
        )
    return batch_m + jnp.log(jnp.maximum(batch_l, 1e-9))
