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
"""Model-independent pre-MLP fused RMSNorm + dynamic FP8 quantization adapter.

Imports of JAX, Pallas, TorchTPU, and vLLM layers are deferred to the functions
that need them so default runs pay nothing at import time.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear

logger = init_logger(__name__)

# Speculative drafter / MTP modules are traced once across token counts rather
# than per backbone compile_sizes bucket; keep them on the stock unfused path.
_DRAFTER_PREFIXES = ("draft_model.", "mtp.", "eagle_head.")

# Set on an armed `RMSNorm` OOT instance so `forward_oot` passes `x` through
# to the paired `MergedColumnParallelLinear`, which runs the fused op inside
# `VllmFp8LinearMethodTPU.apply`.
_FUSED_RMSNORM_SKIP_ATTR = "_tpu_fused_rmsnorm_fp8_skip"

# The fused op, built once by `register_op` outside torch.compile tracing.
_ops: dict[str, Any] = {}

# The `RMSNorm.register_oot` subclass, registered once by `register_rms_norm_oot`.
_oot_rms_norm_cls: type | None = None


def register_op() -> None:
    """Builds and caches `pallas::fused_rmsnorm_fp8_matmul` once."""
    if _ops:
        return

    from torch_tpu._internal import pallas

    from vllm_torchtpu.kernels.rmsnorm_fp8 import fused_rmsnorm_fp8_matmul

    def _fake(
        x: torch.Tensor,
        gamma: torch.Tensor,
        w_q: torch.Tensor,
        w_s: torch.Tensor,
        eps: float = 1e-6,
        gamma_offset: float = 0.0,
        w8a16_max_rows: int = 0,
        vmem_capacity_bytes: int = 0,
    ) -> torch.Tensor:
        del gamma, w_s, eps, gamma_offset, w8a16_max_rows, vmem_capacity_bytes
        return torch.empty(x.shape[0], w_q.shape[-1], dtype=x.dtype, device=x.device)

    op = pallas.jax_op("pallas::fused_rmsnorm_fp8_matmul", fused_rmsnorm_fp8_matmul)
    op.register_fake(_fake)
    _ops["matmul"] = op


def register_rms_norm_oot() -> type:
    """Registers an OOT `RMSNorm` subclass that skips armed pre-MLP norms.

    Must run before the model is constructed so vLLM's `CustomOp` registry
    instantiates this subclass for `RMSNorm`. Unarmed instances delegate
    straight to `forward_native`.
    """
    global _oot_rms_norm_cls
    if _oot_rms_norm_cls is not None:
        return _oot_rms_norm_cls

    from vllm.model_executor.layers.layernorm import RMSNorm

    @RMSNorm.register_oot
    class TpuFusedRMSNorm(RMSNorm):
        def forward_oot(  # pyrefly: ignore[bad-override]
            self,
            x: torch.Tensor,
            residual: torch.Tensor | None = None,
        ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
            if getattr(self, _FUSED_RMSNORM_SKIP_ATTR, False) and residual is None:
                return x
            return self.forward_native(x, residual)

    _oot_rms_norm_cls = TpuFusedRMSNorm
    return TpuFusedRMSNorm


def _is_fusible_input(x: torch.Tensor) -> bool:
    # Nothing here depends on the token count, so TorchDynamo traces one graph
    # for all buckets. The kernel picks Pallas or XLA per bucket.
    return x.device.type == "tpu" and x.dtype == torch.bfloat16 and x.ndim >= 2


def _validate_fp8_quant_config(
    proj: MergedColumnParallelLinear,
    quant_method: Any,
) -> str | None:
    """Returns a rejection reason if `quant_method` is not per-channel/tensor FP8."""
    if quant_method.online_fp8:
        policy = quant_method.online_fp8_policy
        if policy is not None and policy.weight_scheme == "per_block":
            return (
                f"online FP8 weight_scheme={policy.weight_scheme!r} "
                "(requires per-channel or per-tensor FP8)"
            )
    else:
        desired_dtype, requant_dtype, requant_block_size, blockwise_kernel = (
            quant_method._linear_quant_config
        )
        if requant_dtype != torch.float8_e4m3fn:
            return f"REQUANTIZE_WEIGHT_DTYPE={desired_dtype!r} (requires float8_e4m3fn)"
        if requant_block_size is not None or blockwise_kernel:
            return (
                f"block-scaled FP8 (requant_block_size={requant_block_size}, "
                f"enable_quantized_matmul_kernel={blockwise_kernel})"
            )
    if getattr(proj, "_tpu_keep_vllm_weight_layout", False):
        return "weight kept in vLLM layout instead of canonical (k, n)"
    return None


def arm_norm_and_proj(
    norm: RMSNorm,
    proj: MergedColumnParallelLinear,
    vmem_capacity_bytes: int,
) -> bool:
    """Pairs an already-loaded `RMSNorm` and `MergedColumnParallelLinear`.

    Called post-load (after `process_weights_after_loading` and LoRA wrapping),
    when weight dtypes, scales, and layouts are final. Armed `norm` instances
    pass `x` through in `forward_oot`, and `VllmFp8LinearMethodTPU.apply` runs
    `pallas::fused_rmsnorm_fp8_matmul` via `FUSED_RMSNORM_FP8_ATTR`.
    """
    from vllm import ir
    from vllm.model_executor.layers.linear import (
        ColumnParallelLinear,
        MergedColumnParallelLinear,
    )

    from vllm_torchtpu.kernels.rmsnorm_fp8 import (
        FP8_RMSNORM_MIN_TOKENS,
        select_block_m,
    )
    from vllm_torchtpu.layers.adapter.ir_ops import TPU_IR_PROVIDER
    from vllm_torchtpu.layers.adapter.linear_common import (
        KEEP_VLLM_LAYOUT_ATTR,
        WEIGHT_FLIPPED_ATTR,
        quantized_matmul,
    )
    from vllm_torchtpu.layers.adapter.quantization.fp8 import (
        FUSED_RMSNORM_FP8_ATTR,
        VllmFp8LinearMethodTPU,
    )

    if getattr(norm, _FUSED_RMSNORM_SKIP_ATTR, False) or hasattr(
        proj, FUSED_RMSNORM_FP8_ATTR
    ):
        return False

    name = getattr(proj, "prefix", "") or type(proj).__name__

    def _reject(reason: str) -> bool:
        logger.warning_once(
            "tpu_fused_rmsnorm_fp8: keeping unfused RMSNorm+Linear on %s (%s)",
            name,
            reason,
        )
        return False

    if _oot_rms_norm_cls is None or type(norm) is not _oot_rms_norm_cls:
        return _reject(
            f"norm is {type(norm).__name__}, expected registered OOT RMSNorm"
        )
    if not norm.has_weight or norm.variance_size_override is not None:
        return _reject("RMSNorm has no weight or uses variance_size_override")
    if norm._forward_method != norm.forward_oot:
        return _reject("RMSNorm does not dispatch to forward_oot")
    if type(proj) is not MergedColumnParallelLinear:
        return _reject(
            f"projection is {type(proj).__name__}, expected MergedColumnParallelLinear"
        )
    if MergedColumnParallelLinear.forward is not ColumnParallelLinear.forward:
        return _reject("MergedColumnParallelLinear.forward was replaced")
    if proj.prefix.startswith(_DRAFTER_PREFIXES):
        return _reject(f"drafter prefix {proj.prefix!r}")
    if proj.gather_output:
        return _reject("gather_output=True")

    # --kernel-config can put `native` first, which rounds at different points
    # than the fused kernel does.
    rms_priority = ir.ops.rms_norm.get_priority()
    if rms_priority[:1] != [TPU_IR_PROVIDER]:
        return _reject(
            f"rms_norm IR priority is {','.join(rms_priority)}; needs "
            f"{TPU_IR_PROVIDER!r} first"
        )

    quant_method = proj.quant_method
    if not isinstance(quant_method, VllmFp8LinearMethodTPU):
        return _reject(f"quant_method is {type(quant_method).__name__}, not FP8")

    quant_err = _validate_fp8_quant_config(proj, quant_method)
    if quant_err is not None:
        return _reject(quant_err)

    if getattr(proj, KEEP_VLLM_LAYOUT_ATTR, False) or not getattr(
        proj, WEIGHT_FLIPPED_ATTR, False
    ):
        return _reject("weight is not in flipped (k, n) runtime layout")

    weight = proj.weight
    weight_scale = getattr(proj, "weight_scale", None)
    if (
        weight is None
        or not isinstance(weight, torch.Tensor)
        or weight_scale is None
        or not isinstance(weight_scale, torch.Tensor)
        or weight.ndim != 2
        or weight.dtype != torch.float8_e4m3fn
        or weight_scale.ndim != 1
        or weight_scale.shape[0] not in (1, weight.shape[1])
        or not weight_scale.is_floating_point()
    ):
        weight_desc = (
            "missing"
            if weight is None or not isinstance(weight, torch.Tensor)
            else f"shape={tuple(weight.shape)}, dtype={weight.dtype}"
        )
        scale_desc = (
            "missing"
            if weight_scale is None or not isinstance(weight_scale, torch.Tensor)
            else f"shape={tuple(weight_scale.shape)}, dtype={weight_scale.dtype}"
        )
        return _reject(
            f"unsupported post-load weight/scale layout "
            f"(weight {weight_desc}; scale {scale_desc})"
        )

    if (
        norm.weight.ndim != 1
        or norm.weight.shape[0] != weight.shape[0]
        or norm.weight.dtype not in (torch.bfloat16, torch.float32)
    ):
        return _reject(
            f"unsupported norm weight (shape={tuple(norm.weight.shape)}, "
            f"dtype={norm.weight.dtype})"
        )

    if (
        select_block_m(
            FP8_RMSNORM_MIN_TOKENS, norm.weight.shape[0], vmem_capacity_bytes
        )
        is None
    ):
        return _reject(
            f"hidden size {norm.weight.shape[0]} cannot be tiled in VMEM "
            f"({vmem_capacity_bytes} bytes)"
        )

    register_op()
    eps = float(norm.variance_epsilon)

    def _fused_apply(
        x: torch.Tensor,
        w: torch.Tensor,
        w_scale: torch.Tensor,
        w8a16_max_rows: int,
    ) -> torch.Tensor:
        if not _is_fusible_input(x):
            if not torch.compiler.is_compiling():
                logger.info_once(
                    "Falling back to unfused pre-MLP RMSNorm+Linear on %s "
                    "(device=%s, dtype=%s, shape=%s)",
                    name,
                    x.device.type,
                    x.dtype,
                    tuple(x.shape),
                )
            normed = norm.forward_native(x)
            assert isinstance(normed, torch.Tensor)
            return quantized_matmul(
                normed,
                w,
                w_scale,
                w8a16_max_rows=w8a16_max_rows,
            )
        out = _ops["matmul"](
            x if x.ndim == 2 else x.reshape(-1, x.shape[-1]),
            norm.weight,
            w,
            w_scale,
            eps,
            0.0,  # gamma_offset: vLLM's RMSNorm multiplies by the weight as is.
            int(w8a16_max_rows),
            vmem_capacity_bytes,
        )
        return out if x.ndim == 2 else out.reshape(*x.shape[:-1], out.shape[-1])

    setattr(norm, _FUSED_RMSNORM_SKIP_ATTR, True)
    setattr(proj, FUSED_RMSNORM_FP8_ATTR, _fused_apply)
    logger.info_once(
        "Armed TPU fused Pallas RMSNorm+FP8 pre-MLP projection (first seen on %s)",
        name,
    )
    return True
