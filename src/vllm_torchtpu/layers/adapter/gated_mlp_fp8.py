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
"""Model-independent fused gated-MLP activation + dynamic FP8 quant adapter.

Imports of JAX, Pallas, TorchTPU, and vLLM layers are deferred to the functions
that need them so default runs pay nothing at import time.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    import torch.nn as nn
    from vllm.model_executor.layers.linear import RowParallelLinear

logger = init_logger(__name__)

# Speculative drafter / MTP modules are traced once across token counts rather
# than per backbone compile_sizes bucket; keep them on the stock unfused path.
_DRAFTER_PREFIXES = ("draft_model.", "mtp.", "eagle_head.")

# Set on an armed MLP module so its patched forward passes `gate_up` straight
# to `down_proj`, which runs the fused op inside `VllmFp8LinearMethodTPU.apply`.
FUSED_GATED_MLP_ARMED_ATTR = "_tpu_fused_gated_mlp_fp8_armed"

# The fused op, built once by `register_op` outside torch.compile tracing.
_ops: dict[str, Any] = {}


def register_op() -> None:
    """Builds and caches `pallas::fused_gated_act_fp8_matmul` once."""
    if _ops:
        return

    from torch_tpu._internal import pallas

    from vllm_torchtpu.kernels.gated_mlp_fp8 import fused_gated_act_fp8_matmul

    def _fake(
        gate_up: torch.Tensor,
        w_q: torch.Tensor,
        w_s: torch.Tensor,
        act_kind: int = 0,
        w8a16_max_rows: int = 0,
        vmem_capacity_bytes: int = 0,
    ) -> torch.Tensor:
        del w_s, act_kind, w8a16_max_rows, vmem_capacity_bytes
        return torch.empty(
            gate_up.shape[0], w_q.shape[-1], dtype=gate_up.dtype, device=gate_up.device
        )

    op = pallas.jax_op("pallas::fused_gated_act_fp8_matmul", fused_gated_act_fp8_matmul)
    op.register_fake(_fake)
    _ops["matmul"] = op


def resolve_act_kind(act_fn: Any) -> int | None:
    """Return `GatedActivationKind` int for supported vLLM gated activations."""
    from vllm.model_executor.layers.activation import GeluAndMul, SiluAndMul

    from vllm_torchtpu.kernels.gated_mlp_fp8 import GatedActivationKind

    if (
        isinstance(act_fn, GeluAndMul)
        and getattr(act_fn, "approximate", None) == "tanh"
    ):
        return int(GatedActivationKind.GELU_TANH)
    if isinstance(act_fn, SiluAndMul):
        return int(GatedActivationKind.SILU)
    return None


def _is_fusible_input(x: torch.Tensor) -> bool:
    # Nothing here depends on the token count, so TorchDynamo traces one graph
    # for all buckets. The kernel picks Pallas or XLA per bucket.
    return x.device.type == "tpu" and x.dtype == torch.bfloat16 and x.ndim >= 2


def arm_mlp(
    mlp: nn.Module,
    down_proj: RowParallelLinear,
    vmem_capacity_bytes: int,
) -> bool:
    """Pairs an already-loaded gated MLP and its FP8 `RowParallelLinear` `down_proj`.

    Called post-load (after `process_weights_after_loading` and LoRA wrapping),
    when weight dtypes, scales, and layouts are final. Armed `mlp` instances
    pass `gate_up` straight to `down_proj`, and `VllmFp8LinearMethodTPU.apply`
    runs `pallas::fused_gated_act_fp8_matmul` via `FUSED_GATED_MLP_FP8_ATTR`
    whenever input width is `2 * weight.shape[0]`.
    """
    from vllm.model_executor.layers.linear import RowParallelLinear

    from vllm_torchtpu.kernels.gated_mlp_fp8 import FP8_MIN_TOKENS, select_block_m
    from vllm_torchtpu.layers.adapter.linear_common import (
        WEIGHT_FLIPPED_ATTR,
        quantized_matmul,
    )
    from vllm_torchtpu.layers.adapter.quantization.fp8 import (
        FUSED_GATED_MLP_FP8_ATTR,
        VllmFp8LinearMethodTPU,
    )

    if getattr(mlp, FUSED_GATED_MLP_ARMED_ATTR, False) or hasattr(
        down_proj, FUSED_GATED_MLP_FP8_ATTR
    ):
        return False

    name = getattr(down_proj, "prefix", "") or type(down_proj).__name__

    def _reject(reason: str) -> bool:
        logger.warning_once(
            "tpu_fused_gated_mlp_fp8: keeping unfused gated MLP on %s (%s)",
            name,
            reason,
        )
        return False

    act_fn = getattr(mlp, "act_fn", None)
    act_kind = resolve_act_kind(act_fn)
    if act_kind is None or not callable(act_fn):
        return _reject(f"unsupported act_fn {type(act_fn).__name__}")

    if not isinstance(down_proj, RowParallelLinear) or hasattr(down_proj, "base_layer"):
        return _reject(
            f"down_proj is {type(down_proj).__name__}, "
            "expected non-LoRA RowParallelLinear"
        )
    if down_proj.prefix.startswith(_DRAFTER_PREFIXES):
        return _reject(f"drafter prefix {down_proj.prefix!r}")

    quant_method = down_proj.quant_method
    if not isinstance(quant_method, VllmFp8LinearMethodTPU):
        return _reject(f"quant_method is {type(quant_method).__name__}, not FP8")

    quant_err = quant_method.canonical_fp8_xla_rejection_reason(down_proj)
    if quant_err is not None:
        return _reject(quant_err)

    if not getattr(down_proj, WEIGHT_FLIPPED_ATTR, False):
        return _reject("weight is not in flipped (k, n) runtime layout")

    weight = down_proj.weight
    weight_scale = getattr(down_proj, "weight_scale", None)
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
        return _reject("unsupported post-load weight/scale layout")

    if select_block_m(FP8_MIN_TOKENS, weight.shape[0], vmem_capacity_bytes) is None:
        return _reject(
            f"intermediate size {weight.shape[0]} cannot be tiled in VMEM "
            f"({vmem_capacity_bytes} bytes)"
        )

    register_op()

    def _fused_apply(
        gate_up: torch.Tensor,
        w: torch.Tensor,
        w_scale: torch.Tensor,
        w8a16_max_rows: int,
    ) -> torch.Tensor:
        if not _is_fusible_input(gate_up):
            if not torch.compiler.is_compiling():
                logger.info_once(
                    "Falling back to unfused gated MLP on %s "
                    "(device=%s, dtype=%s, shape=%s)",
                    name,
                    gate_up.device.type,
                    gate_up.dtype,
                    tuple(gate_up.shape),
                )
            act = act_fn(gate_up)
            return quantized_matmul(
                act,
                w,
                w_scale,
                w8a16_max_rows=w8a16_max_rows,
            )
        out = _ops["matmul"](
            gate_up if gate_up.ndim == 2 else gate_up.reshape(-1, gate_up.shape[-1]),
            w,
            w_scale,
            act_kind,
            int(w8a16_max_rows),
            vmem_capacity_bytes,
        )
        return (
            out
            if gate_up.ndim == 2
            else out.reshape(*gate_up.shape[:-1], out.shape[-1])
        )

    setattr(down_proj, FUSED_GATED_MLP_FP8_ATTR, _fused_apply)
    setattr(mlp, FUSED_GATED_MLP_ARMED_ATTR, True)
    logger.info_once(
        "Armed TPU fused Pallas gated-MLP FP8 down projection (first seen on %s)",
        name,
    )
    return True
