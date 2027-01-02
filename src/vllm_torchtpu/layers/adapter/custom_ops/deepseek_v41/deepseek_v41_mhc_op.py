# SPDX-License-Identifier: Apache-2.0

"""TorchTPU binding for shifted mHC with fused input RMS."""

from typing import Any, cast

import jax
import jax.numpy as jnp
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.deepseek_v41.mhc import shifted_post_pre_rms
from vllm_torchtpu.kernels.fused_moe.v2.kernel import rowquant_fp8

_post_pre_rms_op = None
_ffn_entry_op = None

# Decode-size seams take x and the gates wherever their producers left them:
# at these sizes an eviction to HBM right before the call is not hidden.
_VMEM_SEAM_MAX_TOKENS = 128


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
    padded = -(-tokens // 16) * 16
    if padded != tokens and _kernel_admits(padded, mult, dim):
        # Rows are independent: zero rows (DSpark's 40-row draft bucket) run
        # the kernel at the next whole 16-token tile and are sliced off.
        def pad(a):
            return jnp.pad(a, ((0, padded - tokens),) + ((0, 0),) * (a.ndim - 1))

        outputs = _post_pre_rms_jax(
            pad(x.reshape(tokens, -1)),
            pad(flat),
            pad(post),
            pad(comb),
            weight,
            scale,
            base,
            pad(pre),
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
        unpinned_seam_inputs=flat.shape[0] <= _VMEM_SEAM_MAX_TOKENS,
        **_gate_layout(),
    )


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
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """wo_b(wo_a(o)) then the FFN's shifted mHC with fused RMS, in the row
    ranges ffn_entry_ranges gives this token count (a static shape here, so
    the torch graph never branches on it).

    Each range's output projection and mHC are their own calls, so the
    range's FFN input exists, and its expert dispatch can start, before the
    next range is projected. The residual and value of every range are written
    in place into one buffer each; the per-row results are the whole batch's,
    bit for bit. One range is the attention's own projection and the mHC op,
    unchanged.

    After the mHC op's five results come the value's rows as the expert
    dispatch sends them (rowquant_fp8): FP8 rows [T, D/128, 128] and f32 row
    scales [T, 1].
    """
    from vllm_torchtpu.kernels.deepseek_v41 import output_projection

    tokens = pre.shape[0]
    ranges = ffn_entry_ranges(tokens)
    if ranges == 1:
        from vllm_torchtpu.models.vllm.deepseek_v41.v2.csa2_adapter import (
            _project_out,
        )

        out = _post_pre_rms_jax(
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
        rows_fp8, row_scales = rowquant_fp8(out[3])
        return *out, rows_fp8.reshape(tokens, -1, 128), row_scales
    rows = tokens // ranges
    batch_out: tuple[jax.Array, ...] = ()
    outs = []
    for r in range(ranges):
        start = r * rows
        x = output_projection.fused_output_projection(
            o, wa, sa.reshape(-1), wb, sb, row_start=start, rows=rows
        )
        out = shifted_post_pre_rms.shifted_post_pre_rms(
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
            batch_out=batch_out,
            **_gate_layout(),
        )
        batch_out = (out[0], out[3])
        outs.append(out[1:3] + out[4:])
    residual, value = batch_out
    post_mix, comb_mix, next_pre, rows_fp8, row_scales = (
        jnp.concatenate(parts) for parts in zip(*outs, strict=True)
    )
    return residual, post_mix, comb_mix, value, next_pre, rows_fp8, row_scales[:, None]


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
        dim = flat.shape[1] // mult
        return (
            torch.empty_like(flat),
            scale.new_empty((tokens, mult, 1)),
            scale.new_empty((tokens, mult, mult)),
            flat.new_empty((tokens, dim)),
            scale.new_empty((tokens, mult)),
            flat.new_empty((tokens, dim // 128, 128), dtype=torch.float8_e4m3fn),
            scale.new_empty((tokens, 1)),
        )

    _ffn_entry_op.register_fake(fake)


def get_ffn_entry_op() -> Any:
    assert _ffn_entry_op is not None
    return _ffn_entry_op
