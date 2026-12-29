# SPDX-License-Identifier: Apache-2.0

"""TorchTPU binding for shifted mHC with fused input RMS."""

from typing import Any, cast

import jax
import jax.numpy as jnp
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.deepseek_v41.mhc import shifted_post_pre_rms

_post_pre_rms_op = None

# Decode-size seams take x and the gates wherever their producers left them:
# at these sizes an eviction to HBM right before the call is not hidden.
_VMEM_SEAM_MAX_TOKENS = 128
# Up to this many tokens the seam writes its residual and value in place into
# VMEM outputs. At 128 rows a 5.2 MB VMEM residual output measured slower.
_VMEM_OUTPUT_MAX_TOKENS = 64
# The routed-row quantizer reads the value (the MoE input) only in whole blocks
# of this many rows (push_fused_moe/rowquant.BLOCK_ROWS), and the fused shared
# expert only at 512/1024 rows: at those sizes it is handed on in their row
# tiles. Apart from the decode sizes below, a measured variant that also
# re-tiled the 320-row draft seam slowed its router dot (twin j-ff6c5f5f).
_PREFILL_ROW_BLOCK = 256
# Decode steps (16 or 32 rows a rank) run the one-kernel shared expert, a
# Pallas reader of the value: handed on in its row tiles too. The size stands
# in for "decode with the one-kernel shared expert".
_DECODE_ROW_TILED = (16, 32)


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
    outputs = shifted_post_pre_rms.shifted_post_pre_rms(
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
        vmem_outputs=flat.shape[0] <= _VMEM_OUTPUT_MAX_TOKENS,
        **_gate_layout(),
    )
    if tokens % _PREFILL_ROW_BLOCK and tokens not in _DECODE_ROW_TILED:
        return outputs
    residual, next_post, next_comb, value, next_pre = outputs
    value = shifted_post_pre_rms.in_pallas_row_tiles(value)
    return residual, next_post, next_comb, value, next_pre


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
