# SPDX-License-Identifier: Apache-2.0

"""TorchTPU binding for shifted mHC with fused input RMS."""

from typing import Any, cast

import jax
import jax.numpy as jnp
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.deepseek_v41.mhc import shifted_post_pre_rms

_post_pre_rms_op = None
_ffn_entry_op = None


def _post_pre_rms_jax(
    x: jax.Array,
    flat: jax.Array,
    post: jax.Array,
    comb: jax.Array,
    weight: jax.Array,
    scale: jax.Array,
    base: jax.Array,
    pre: jax.Array,
    norm_weight: jax.Array,
    rms_eps: float,
    pre_eps: float,
    sinkhorn_eps: float,
    post_multiplier: float,
    repeats: int,
    norm_eps: float,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    tokens, mult = pre.shape
    dim = flat.shape[1] // mult
    pad = -tokens % 16
    if (
        pad
        and envs.TPU_DEEPSEEK_V41_MHC_PAD_SMALL_T
        and shifted_post_pre_rms.is_supported_shape(tokens + pad, mult, dim)
    ):
        return _padded_post_pre_rms(
            pad, x, flat, post, comb, weight, scale, base, pre, norm_weight,
            rms_eps, pre_eps, sinkhorn_eps, post_multiplier, repeats, norm_eps,
        )
    padded = -(-tokens // 16) * 16
    if padded != tokens and _kernel_admits(padded, mult, dim):
        # Rows are independent: zero rows (DSpark's 40-row draft bucket) run
        # the kernel at the next whole 16-token tile and are sliced off.
        def zero_pad(a):
            return jnp.pad(a, ((0, padded - tokens),) + ((0, 0),) * (a.ndim - 1))

        outputs = _post_pre_rms_jax(
            zero_pad(x.reshape(tokens, -1)),
            zero_pad(flat),
            zero_pad(post),
            zero_pad(comb),
            weight,
            scale,
            base,
            zero_pad(pre),
            norm_weight,
            rms_eps,
            pre_eps,
            sinkhorn_eps,
            post_multiplier,
            repeats,
            norm_eps,
        )
        return cast(
            tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
            tuple(out[:tokens] for out in outputs),
        )
    if not _kernel_admits(tokens, mult, dim):
        from vllm_torchtpu.models.vllm.deepseek_v41.common.mhc import (
            delayed_post_pre_flat_jax,
        )

        residual, next_post, next_comb, value, next_pre = delayed_post_pre_flat_jax(
            x,
            flat,
            post,
            comb,
            weight,
            scale,
            base,
            pre,
            rms_eps,
            pre_eps,
            sinkhorn_eps,
            post_multiplier,
            repeats,
        )
        normalized = value.astype(jnp.float32) * jax.lax.rsqrt(
            jnp.mean(jnp.square(value.astype(jnp.float32)), axis=-1, keepdims=True)
            + norm_eps
        )
        value = (normalized * norm_weight.astype(jnp.float32)).astype(value.dtype)
        return residual, next_post, next_comb, value, next_pre
    return shifted_post_pre_rms.shifted_post_pre_rms(
        x.reshape(flat.shape[0], -1).astype(flat.dtype),
        flat,
        post,
        comb,
        weight,
        scale,
        base,
        pre,
        rms_eps=rms_eps,
        hc_pre_eps=pre_eps,
        hc_sinkhorn_eps=sinkhorn_eps,
        hc_post_mult_value=post_multiplier,
        sinkhorn_repeat=repeats,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        **_gate_layout(),
    )


def _padded_post_pre_rms(
    pad, x, flat, post, comb, weight, scale, base, pre, norm_weight,
    rms_eps, pre_eps, sinkhorn_eps, post_multiplier, repeats, norm_eps,
):
    """The fused kernel on ``pad`` zero rows appended, real rows returned.

    Decode buckets (4 or 8 tokens) are not a multiple of 16, so without this
    they take the unfused JAX fallback, which XLA emits as dozens of small
    ops per layer (the 20 Sinkhorn iterations among them). Every token is
    mixed independently, so the zero rows do not change the real rows' math;
    a zero row stays finite (RMS of zeros with a positive epsilon is zero).
    The real rows get the kernel's rounding, which is the rounding every
    prefill step already uses.
    """
    tokens = pre.shape[0]

    def rows(a):
        return jnp.pad(a, ((0, pad),) + ((0, 0),) * (a.ndim - 1))

    out = shifted_post_pre_rms.shifted_post_pre_rms(
        rows(x.reshape(flat.shape[0], -1).astype(flat.dtype)),
        rows(flat),
        rows(post),
        rows(comb),
        weight,
        scale,
        base,
        rows(pre),
        rms_eps=rms_eps,
        hc_pre_eps=pre_eps,
        hc_sinkhorn_eps=sinkhorn_eps,
        hc_post_mult_value=post_multiplier,
        sinkhorn_repeat=repeats,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        **_gate_layout(),
    )
    return tuple(o[:tokens] for o in out)


def _kernel_admits(tokens: int, mult: int, dim: int) -> bool:
    return shifted_post_pre_rms.is_supported_shape(tokens, mult, dim) and (
        tokens % 32 == 0 or envs.TPU_DEEPSEEK_V41_MHC_SHIFTED_T16
    )


def _gate_layout() -> dict:
    layout: dict = {"early_prep": envs.TPU_DEEPSEEK_V41_MHC_EARLY_PREP}
    if envs.TPU_DEEPSEEK_V41_MHC_FUSED_GATES:
        layout["unpadded_gates"] = True
        layout["fused_gates"] = True
        layout["gate_input_mode"] = shifted_post_pre_rms.GateInputMode.HBM
    elif envs.TPU_DEEPSEEK_V41_MHC_RESIDENT_GATES:
        layout["unpadded_gates"] = True
        layout["gate_input_mode"] = shifted_post_pre_rms.GateInputMode.COMPILER
    return layout


def initialize_shifted_mhc() -> None:
    global _post_pre_rms_op
    if _post_pre_rms_op is not None:
        return
    from jax.sharding import PartitionSpec as P
    from torch_tpu._internal import pallas

    from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
        get_pallas_op_mesh,
    )

    _post_pre_rms_op = pallas.jax_op(
        "pallas::deepseek_v41_v2_shifted_post_pre_rms",
        _post_pre_rms_jax,
        mesh=get_pallas_op_mesh(),
        input_partition_specs=cast(
            tuple[tuple[str, ...], ...], (P(),) * 9 + (None,) * 6
        ),
    )

    def fake(x, flat, post, comb, weight, scale, base, pre, *args):
        tokens, mult = pre.shape
        return (
            torch.empty_like(flat),
            scale.new_empty((tokens, mult, 1)),
            scale.new_empty((tokens, mult, mult)),
            flat.new_empty((tokens, flat.shape[1] // mult)),
            scale.new_empty((tokens, mult)),
        )

    _post_pre_rms_op.register_fake(fake)


def get_shifted_post_pre_rms_op() -> Any:
    assert _post_pre_rms_op is not None
    return _post_pre_rms_op


def _ffn_entry_jax(
    o: jax.Array,
    wa: jax.Array,
    sa: jax.Array,
    wb: jax.Array,
    sb: jax.Array,
    flat: jax.Array,
    post: jax.Array,
    comb: jax.Array,
    weight: jax.Array,
    scale: jax.Array,
    base: jax.Array,
    pre: jax.Array,
    norm_weight: jax.Array,
    rms_eps: float,
    pre_eps: float,
    sinkhorn_eps: float,
    post_multiplier: float,
    repeats: int,
    norm_eps: float,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """wo_b(wo_a(o)) then the FFN's shifted mHC with fused RMS, in the row
    ranges ffn_entry_ranges gives this token count (a static shape here, so
    the torch graph never branches on it).

    Each range's output projection and mHC are their own calls, so the
    range's FFN input exists, and its expert dispatch can start, before the
    next range is projected. The residual of every range is written in place
    into one buffer; the per-row results are the whole batch's, bit for bit.
    One range is the attention's own projection and the mHC op, unchanged.
    """
    from vllm_torchtpu.kernels.deepseek_v41 import output_projection

    tokens = pre.shape[0]
    ranges = ffn_entry_ranges(tokens)
    if ranges == 1:
        from vllm_torchtpu.models.vllm.deepseek_v41.v2.csa2_adapter import (
            _project_out,
        )

        return _post_pre_rms_jax(
            _project_out(o, wa, sa, wb, sb),
            flat,
            post,
            comb,
            weight,
            scale,
            base,
            pre,
            norm_weight,
            rms_eps,
            pre_eps,
            sinkhorn_eps,
            post_multiplier,
            repeats,
            norm_eps,
        )
    rows = tokens // ranges
    residual = None
    outs = []
    for r in range(ranges):
        start = r * rows
        x = output_projection.fused_output_projection(
            o, wa, sa.reshape(-1), wb, sb, row_start=start, rows=rows
        )
        residual, *rest = shifted_post_pre_rms.shifted_post_pre_rms(
            x,
            flat,
            post[start : start + rows],
            comb[start : start + rows],
            weight,
            scale,
            base,
            pre[start : start + rows],
            rms_eps=rms_eps,
            hc_pre_eps=pre_eps,
            hc_sinkhorn_eps=sinkhorn_eps,
            hc_post_mult_value=post_multiplier,
            sinkhorn_repeat=repeats,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            row_start=start,
            residual_out=residual,
            **_gate_layout(),
        )
        outs.append(rest)
    post_mix, comb_mix, value, next_pre = (
        jnp.concatenate(parts) for parts in zip(*outs, strict=True)
    )
    return residual, post_mix, comb_mix, value, next_pre


def ffn_entry_ranges(tokens: int) -> int:
    """Row ranges the FFN is entered in at this many tokens (1 = whole):
    the fused EP v2 dispatch chunks, whose all-gathers the ranges feed one
    by one, where every range is a token count the fused output projection
    takes."""
    from vllm_torchtpu.kernels.deepseek_v41 import output_projection
    from vllm_torchtpu.kernels.quantized_matmul.tuned_block_sizes import (
        get_tpu_version,
    )
    from vllm_torchtpu.layers.adapter.fused_moe_ep import prefill_dispatch_chunks

    ranges = prefill_dispatch_chunks(tokens)
    if ranges > 1 and (
        tokens // ranges < output_projection.TWO_TILE_MIN or get_tpu_version() != 7
    ):
        return 1
    return ranges


def initialize_ffn_entry() -> None:
    global _ffn_entry_op
    if _ffn_entry_op is not None:
        return
    from jax.sharding import PartitionSpec as P
    from torch_tpu._internal import pallas

    from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
        get_pallas_op_mesh,
    )

    _ffn_entry_op = pallas.jax_op(
        "pallas::deepseek_v41_v2_ffn_entry_ranges",
        _ffn_entry_jax,
        mesh=get_pallas_op_mesh(),
        input_partition_specs=cast(
            tuple[tuple[str, ...], ...], (P(),) * 13 + (None,) * 6
        ),
    )

    def fake(o, wa, sa, wb, sb, flat, post, comb, weight, scale, base, pre, *args):
        tokens, mult = pre.shape
        return (
            torch.empty_like(flat),
            scale.new_empty((tokens, mult, 1)),
            scale.new_empty((tokens, mult, mult)),
            flat.new_empty((tokens, flat.shape[1] // mult)),
            scale.new_empty((tokens, mult)),
        )

    _ffn_entry_op.register_fake(fake)


def get_ffn_entry_op() -> Any:
    assert _ffn_entry_op is not None
    return _ffn_entry_op
