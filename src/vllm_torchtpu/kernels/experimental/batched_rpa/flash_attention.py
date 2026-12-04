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

"""Pallas FlashAttention inner-loop primitives for Batched Ragged Paged Attention.

Implements tiled QK^T matmul, online softmax rescaling, and PV accumulation
over the KV cache in VMEM, optionally with the matmuls run natively in the fp8
KV dtype (no dequantization of K or V).
"""

import math
from typing import cast

import jax
import jax.numpy as jnp
from jax import lax

from vllm_torchtpu.kernels.experimental.batched_rpa import configs, utils
from vllm_torchtpu.kernels.experimental.batched_rpa.schedule import SmemWrapper


def _native_fp8(cfgs: configs.RpaConfigs) -> configs.NativeFp8:
    """The kernel's native fp8 matmuls: the DECODE modes in DECODE, the
    prefill modes in PREFILL and MIXED."""
    if cfgs.mode == configs.RpaCase.DECODE:
        return cfgs.serve.native_fp8
    return cfgs.serve.native_fp8_prefill


# The softmax weights are at most 1. The static PV path casts p * P_SCALE
# to fp8, so the PV accumulator carries the factor, and the final division
# by l (which sums the unscaled weights) removes it. A power of two keeps the
# product exact in bf16 and below the e4m3 maximum.
P_SCALE = 256.0


def static_pv(cfgs: configs.RpaConfigs) -> bool:
    """Whether PV takes fp8 weights at the static scale P_SCALE.

    `configs.ServingConfigs` rejects a STATIC PV with per-token V scales,
    which multiply p before the cast and can push it past the fp8 range.
    """
    return _native_fp8(cfgs).pv is configs.Fp8Operand.STATIC


def decode_exp2(cfgs: configs.RpaConfigs) -> bool:
    """Whether this kernel's softmax runs in base 2 (`ServingConfigs.decode_exp2`).

    Softmax is invariant to the base change in exact arithmetic. Where the
    scale is folded into q, log2(e) * sm_scale is cast to q's dtype and
    q * scale is rounded again: for a bf16 q at head_dim 256 the scale
    0.09016844 becomes 0.09033203, so the scores are scaled 0.18% more than
    on the base-e path. On the f32 score multiply (no fold) only the last
    bits change. Off for calls that return the LSE or use soft_cap; the
    wrapper logs each once.
    """
    return (
        cfgs.serve.decode_exp2
        and cfgs.mode == configs.RpaCase.DECODE
        and cfgs.model.soft_cap is None
        and not cfgs.serve.return_lse
    )


def p_prescaled(cfgs: configs.RpaConfigs) -> bool:
    """Whether the softmax weights leave the exponential already times P_SCALE.

    With the base-2 decode softmax and the static fp8 PV, log2(P_SCALE) is
    subtracted from the row max before the exponential, so the weights, l
    and the accumulator all carry the factor and the separate multiply of
    the weights (and of l in `calculate_and_store_out`) is not needed.
    """
    return decode_exp2(cfgs) and static_pv(cfgs)


# Weight of the low fp8 half in a split (hi + lo / _SPLIT_LO) quantization.
_SPLIT_LO = 16.0


def _quantize_rows(
    x: jax.Array, dtype: jnp.dtype, split: bool = False
) -> tuple[jax.Array, jax.Array]:
    """Quantizes x to fp8 `dtype` with one dynamic scale per row (last axis).

    Returns the quantized array and the f32 row scales (keepdims), such that
    x ~= x_q * scale. Rows of zeros get scale 1 (and stay zeros).

    With `split`, also quantizes the rounding residual and stacks it under the
    high part along axis -2: x ~= (hi + lo / _SPLIT_LO) * scale, which keeps
    about 7 mantissa bits (bf16-like) with e4m3 at the cost of doubling the
    matmul's LHS rows, which are nearly free in decode (16 of the MXU's rows
    are used). e4m3's largest residual times _SPLIT_LO is 256, inside its
    range; with e5m2 it can exceed the range, so `ServingConfigs` refuses
    SPLIT with an e5m2 KV cache.
    """
    x = x.astype(jnp.float32)
    fp8_max = float(jnp.finfo(dtype).max)
    amax = jnp.max(jnp.abs(x), axis=-1, keepdims=True)
    scale = amax * (1.0 / fp8_max)
    scale = jnp.where(scale > 0, scale, 1.0)
    x_s = jnp.clip(x * (1.0 / scale), -fp8_max, fp8_max)
    x_q = x_s.astype(dtype)
    if split:
        resid = (x_s - x_q.astype(jnp.float32)) * _SPLIT_LO
        x_q = jnp.concatenate([x_q, resid.astype(dtype)], axis=-2)
    return x_q, scale


def _merge_split(y: jax.Array, rows: int) -> jax.Array:
    """Combines a matmul over split (hi; lo) LHS rows: [..., 2*rows, N]."""
    return y[..., :rows, :] + y[..., rows:, :] * (1.0 / _SPLIT_LO)


def vpu_diet_enabled() -> bool:
    """Whether to take the score-tile VPU savings (scale folding, mask skip).

    Always on; a function so tests can compare it with the plain path. Both
    paths give the same bits: the mask skip is exact, and the scale is folded
    into q only when `q_folded_scale` finds sm_scale and k_scale each a power
    of two (sm_scale=1/16, k_scale=1 for head_dim 256). Any other scale takes
    the plain path's multiplies, one factor at a time.
    """
    return True


def _is_power_of_two(x: float) -> bool:
    return x > 0.0 and math.isfinite(x) and math.frexp(x)[0] == 0.5


def q_folded_scale(cfgs: configs.RpaConfigs) -> float | None:
    """Returns the static qk scale if it can be folded into q exactly.

    Scaling a bf16/f32 q by a power of two only changes its exponent, so
    dot(q * s, k) is bit-identical to dot(q, k) * s while touching a
    [TQ, head_dim] tile instead of the [TQ, bkv] f32 score tile. The plain
    path multiplies the score tile by sm_scale and then by k_scale, rounding
    after each, so the fold equals it only when each factor is a power of two
    (a power-of-two product of two other factors does not round the same).
    """
    serve = cfgs.serve
    if serve.scale_q is not None or serve.per_token_scale:
        return None
    if jnp.dtype(serve.dtype_q) not in (
        jnp.dtype(jnp.bfloat16),
        jnp.dtype(jnp.float32),
    ):
        return None
    factors = [float(cfgs.model.sm_scale)]
    if serve.scale_k is not None:
        factors.append(float(serve.scale_k))
    if not all(_is_power_of_two(f) for f in factors):
        return None
    return math.prod(factors)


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
    dma_q: SmemWrapper | None = None,
):
    """Flash attention kernel.

    `custom_mask=None` means every score in the tile is visible (the caller
    proved the KV block lies entirely below the causal diagonal), so the
    mask select is skipped.
    """
    b, k_heads, tq, h_size = q.shape

    diet = vpu_diet_enabled()
    row_scale = None
    qk_operand = _native_fp8(cfgs).qk
    native_qk = qk_operand is not configs.Fp8Operand.OFF
    static_qk = qk_operand is configs.Fp8Operand.STATIC
    split_qk = qk_operand is configs.Fp8Operand.SPLIT
    use_exp2 = decode_exp2(cfgs)
    base_scale = math.log2(math.e) if use_exp2 else 1.0
    folded_scale = q_folded_scale(cfgs) if (diet and not native_qk) else None
    if folded_scale is not None and folded_scale * base_scale != 1.0:
        q = q * jnp.asarray(folded_scale * base_scale, dtype=q.dtype)

    if static_qk:
        fp8_max = float(jnp.finfo(k.dtype).max)
        q = jnp.clip(q, -fp8_max, fp8_max).astype(k.dtype)
    elif native_qk:
        q, row_scale = _quantize_rows(q, k.dtype, split=split_qk)
    elif cfgs.serve.scale_q is not None:
        q = q / cfgs.serve.scale_q
        if jnp.issubdtype(k.dtype, jnp.floating):
            dtype_info = jnp.finfo(k.dtype)
            minval = float(dtype_info.min)
            maxval = float(dtype_info.max)
            q = jnp.clip(q, min=minval, max=maxval)
        q = q.astype(k.dtype)

    q_rows = 2 * tq if split_qk else tq
    if cfgs.serve.kv_layout == configs.KVLayout.SEQ_ALONG_LANE:
        s = k.shape[-1]
        qk = lax.dot(
            q.reshape(-1, q_rows, h_size),
            k.reshape(-1, h_size, s),
            dimension_numbers=(([2], [1]), ([0], [0])),
            preferred_element_type=jnp.float32,
        )
    else:
        s = k.shape[-2]
        qk = lax.dot(
            q.reshape(-1, q_rows, h_size),
            k.reshape(-1, s, h_size),
            dimension_numbers=(([2], [2]), ([0], [0])),
            preferred_element_type=jnp.float32,
        )
    if split_qk:
        qk = _merge_split(qk, tq)
    qk = qk.reshape(b, k_heads, tq, s)

    if native_qk:
        # Native QK: the static factors (and the q row scales) scale the
        # [TQ, S] f32 tile in one multiply; a per-token k_scale is only
        # [B, KV, 1, S].
        scale = float(cfgs.model.sm_scale) * base_scale
        if isinstance(k_scale, (int, float)):
            scale *= float(k_scale)
        elif k_scale is not None and row_scale is None:
            k_scale = k_scale * scale
            scale = 1.0
        if row_scale is not None:
            qk *= row_scale.reshape(b, k_heads, tq, 1) * scale
        elif scale != 1.0:
            qk *= scale
        if k_scale is not None and not isinstance(k_scale, (int, float)):
            qk *= k_scale
    elif folded_scale is None:
        qk *= cfgs.model.sm_scale * base_scale
        if cfgs.serve.scale_q is not None:
            qk *= cfgs.serve.scale_q
        if k_scale is not None:
            qk *= k_scale

    # We convert to the output dtype after scaling, because especially for very
    # low precision, we want to have 32-bit scale factors and do scaling in fp32.
    qk = qk.astype(cfgs.serve.dtype_out)

    if cfgs.model.soft_cap is not None:
        qk = cfgs.model.soft_cap * jnp.tanh(qk / cfgs.model.soft_cap)

    if custom_mask is not None:
        qk_masked = []
        for b_idx in range(cfgs.block.batch_size):
            mask_b = custom_mask[b_idx]
            qk_masked.append(jnp.where(mask_b, qk[b_idx], cfgs.model.mask_value))
        qk = jnp.stack(qk_masked, axis=0)

    _exp = jnp.exp2 if use_exp2 else jnp.exp
    m_curr = jnp.max(qk, axis=-1, keepdims=True)

    alpha_list = []
    m_next_list = []

    for b_idx in range(cfgs.block.batch_size):
        m_curr_b = m_curr[b_idx]
        m_next_b = jnp.maximum(m_prev, m_curr_b)
        alpha_b = _exp(m_prev - m_next_b)
        alpha_list.append(alpha_b)
        m_next_list.append(m_next_b)
        reset_m = is_last_k[step, b_idx] != 0
        if dma_q is not None:
            reset_m = jnp.logical_or(reset_m, bq_start >= dma_q[step, b_idx, 1])
        m_prev = jnp.where(reset_m, -jnp.inf, m_next_b)

    m_next = jnp.stack(m_next_list, axis=0)
    m_shift = m_next
    if p_prescaled(cfgs):
        m_shift = m_next - jnp.asarray(math.log2(P_SCALE), m_next.dtype)
    p = _exp(qk - utils.broadcast_minor(m_shift, qk.shape))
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
    v_scale: jax.Array | float | None = None,  # [B, KV, S]
):
    """Flash attention kernel."""
    b, k_heads, tq, s = p.shape

    # Because we sum along the sequence dimension in this matmul, we must do the
    # per-token scaling before the matmul. Therefore, there is separate logic
    # here for per-token and per-tensor scaling, unlike the qk matmul.
    if cfgs.serve.per_token_scale:
        assert v_scale is not None
        v_sc = cast("jax.Array", v_scale)[:, :, jnp.newaxis, :]
        # We can scale p or v, and because p will be smaller especially for decode
        # workflows, we scale p to save some time.
        p = p.astype(v_sc.dtype) * v_sc

    p_row_scale = None
    pv_operand = _native_fp8(cfgs).pv
    native_pv = pv_operand is not configs.Fp8Operand.OFF
    split_pv = pv_operand is configs.Fp8Operand.SPLIT
    if p_prescaled(cfgs):
        p = p.astype(v.dtype)
    elif static_pv(cfgs):
        p = (p * jnp.asarray(P_SCALE, p.dtype)).astype(v.dtype)
    elif native_pv:
        p, p_row_scale = _quantize_rows(p, v.dtype, split=split_pv)
    p_rows = 2 * tq if split_pv else tq

    if cfgs.serve.kv_layout == configs.KVLayout.SEQ_ALONG_LANE:
        h_size = v.shape[-2]
        pv = lax.dot(
            p.reshape(-1, p_rows, s),
            v.reshape(-1, h_size, s),
            dimension_numbers=(([2], [2]), ([0], [0])),
            preferred_element_type=jnp.float32,
        )
    else:
        h_size = v.shape[-1]
        pv = lax.dot(
            p.reshape(-1, p_rows, s),
            v.reshape(-1, s, h_size),
            dimension_numbers=(([2], [1]), ([0], [0])),
            preferred_element_type=jnp.float32,
        )
    if split_pv:
        pv = _merge_split(pv, tq)
    if p_row_scale is not None:
        pv = pv * p_row_scale.reshape(-1, tq, 1)
    pv = pv.astype(cfgs.serve.dtype_out).reshape(b, k_heads, tq, h_size)

    if not cfgs.serve.per_token_scale and cfgs.serve.scale_v is not None:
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
