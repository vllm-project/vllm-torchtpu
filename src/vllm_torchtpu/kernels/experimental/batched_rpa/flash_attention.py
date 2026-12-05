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


def flash_attention_qk_softmax(
    step: jax.Array,
    q: jax.Array,  # [B, KV, TQ, H]
    k: jax.Array,  # [B, KV, S, H] or [B, KV, H, S]
    m_prev: jax.Array,  # [KV, TQ, 128]
    l_prev: jax.Array,  # [KV, TQ, 128]
    is_last_k: SmemWrapper,  # [steps, B]
    *,
    custom_mask: list[jax.Array],
    cfgs: configs.RpaConfigs,
    bq_start: int,
    k_scale: jax.Array | float | None = None,  # [B, KV, S]
):
    """Flash attention kernel."""
    b, k_heads, tq, h_size = q.shape

    is_decode = cfgs.mode == configs.RpaCase.DECODE
    use_fp8_pv = cfgs.serve.use_fp8_pv(is_decode)
    p_scale = float(cfgs.serve.fp8_p_scale)
    # Require an exact power-of-two p_scale for the log2 shift so
    # log2(p_scale) is exact in BF16 and cannot round up past E4M3 max (448).
    p_scale_is_pow2 = p_scale > 0.0 and math.log2(p_scale).is_integer()
    use_log2_fp8_softmax = (
        use_fp8_pv
        and p_scale_is_pow2
        and cfgs.model.soft_cap is None
        and not cfgs.serve.return_lse
        and not cfgs.serve.per_token_scale
    )

    q_scale_dyn = None
    if cfgs.serve.scale_q is not None:
        if float(cfgs.serve.scale_q) != 1.0:
            q = q / cfgs.serve.scale_q
        if jnp.issubdtype(k.dtype, jnp.floating):
            dtype_info = jnp.finfo(k.dtype)
            minval = float(dtype_info.min)
            maxval = float(dtype_info.max)
            q = jnp.clip(q, min=minval, max=maxval)
        q = q.astype(k.dtype)
    elif cfgs.serve.use_fp8_qk(is_decode):
        q_mode = (cfgs.serve.fp8_q_mode or "dynamic").strip().lower()
        dtype_info = jnp.finfo(k.dtype)
        minval = float(dtype_info.min)
        maxval = float(dtype_info.max)
        if q_mode == "static1":
            q = jnp.clip(q, min=minval, max=maxval).astype(k.dtype)
        elif q_mode == "dynamic":
            # Keep per-row Q scaling in Q's native dtype (e.g. BF16) to minimize
            # VPU cycles and fuse q_scale * sm_scale into one FP32 QK multiply.
            q_abs_max = jnp.max(jnp.abs(q), axis=-1, keepdims=True)
            q_scale_q = q_abs_max * jnp.asarray(1.0 / maxval, dtype=q.dtype)
            q_scale_safe = jnp.where(
                q_scale_q == 0, jnp.asarray(1.0, dtype=q.dtype), q_scale_q
            )
            q_scale_inv = jnp.where(
                q_scale_q == 0,
                jnp.asarray(0.0, dtype=q.dtype),
                jnp.asarray(1.0, dtype=q.dtype) / q_scale_safe,
            )
            q = (q * q_scale_inv).astype(k.dtype)
            q_scale_dyn = q_scale_q.astype(jnp.float32)
        else:
            raise ValueError(
                f"Unsupported batched_rpa fp8_q_mode={cfgs.serve.fp8_q_mode!r}"
            )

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

    if q_scale_dyn is not None:
        qk *= q_scale_dyn * scalar_scale
    elif scalar_scale != 1.0:
        qk *= scalar_scale
    if k_scale is not None and not scalar_k_scale:
        qk *= k_scale

    # We convert to the output dtype after scaling, because especially for very
    # low precision, we want to have 32-bit scale factors and do scaling in fp32.
    qk = qk.astype(cfgs.serve.dtype_out)

    if cfgs.model.soft_cap is not None:
        qk = cfgs.model.soft_cap * jnp.tanh(qk / cfgs.model.soft_cap)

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
        m_prev = jnp.where(is_last_k[step, b_idx], -jnp.inf, m_next_b)

    m_next = jnp.stack(m_next_list, axis=0)
    if use_log2_fp8_softmax and float(cfgs.serve.fp8_p_scale) != 1.0:
        # Fold fp8_p_scale directly into m_next via log2 shift (e.g. -8.0 for
        # 256x). Both l_next and o_next scale by fp8_p_scale and cancel exactly
        # in the final o / l division, avoiding both P * scale and PV / scale
        # VPU passes on every KV tile.
        p_log2_shift = jnp.asarray(
            math.log2(float(cfgs.serve.fp8_p_scale)), dtype=m_next.dtype
        )
        p = jnp.exp2(qk - utils.broadcast_minor(m_next - p_log2_shift, qk.shape))
    else:
        p = exp_fn(qk - utils.broadcast_minor(m_next, qk.shape))
    p_rowsum = jnp.sum(p, axis=-1, keepdims=True, dtype=cfgs.serve.dtype_out)

    l_next_list = []
    for b_idx in range(cfgs.block.batch_size):
        l_next_b = alpha_list[b_idx] * l_prev + p_rowsum[b_idx]
        l_next_list.append(l_next_b)
        if cfgs.fuse_accum:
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

    is_decode = cfgs.mode == configs.RpaCase.DECODE
    use_fp8_pv = cfgs.serve.use_fp8_pv(is_decode)
    p_scale = float(cfgs.serve.fp8_p_scale)
    p_scale_is_pow2 = p_scale > 0.0 and math.log2(p_scale).is_integer()
    p_folded_in_softmax = (
        use_fp8_pv
        and p_scale_is_pow2
        and cfgs.model.soft_cap is None
        and not cfgs.serve.return_lse
        and not cfgs.serve.per_token_scale
    )
    if use_fp8_pv:
        if not p_folded_in_softmax and p_scale != 1.0:
            p = (p * jnp.asarray(p_scale, dtype=p.dtype)).astype(v.dtype)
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
    if use_fp8_pv:
        v_s = float(cfgs.serve.scale_v) if cfgs.serve.scale_v is not None else 1.0
        combined_v_scale = (
            v_s if p_folded_in_softmax else (v_s / float(cfgs.serve.fp8_p_scale))
        )
        if combined_v_scale != 1.0:
            pv = pv * combined_v_scale
        pv = pv.astype(cfgs.serve.dtype_out).reshape(b, k_heads, tq, h_size)
    else:
        pv = pv.astype(cfgs.serve.dtype_out).reshape(b, k_heads, tq, h_size)

        if (
            not cfgs.serve.per_token_scale
            and cfgs.serve.scale_v is not None
            and float(cfgs.serve.scale_v) != 1.0
        ):
            pv *= cfgs.serve.scale_v

    o_next_list = []
    for b_idx in range(cfgs.block.batch_size):
        alpha_b = utils.broadcast_minor(alpha_list[b_idx], o_prev.shape)
        o_next_b = alpha_b * o_prev + pv[b_idx]
        o_next_list.append(o_next_b)
        if cfgs.fuse_accum:
            # Same select reset as l_prev in flash_attention_qk_softmax.
            o_prev = jnp.where(is_last_k[step, b_idx], 0.0, o_next_b)
        else:
            o_prev = o_next_b
    o_next = jnp.stack(o_next_list, axis=0)

    return o_next, o_prev
