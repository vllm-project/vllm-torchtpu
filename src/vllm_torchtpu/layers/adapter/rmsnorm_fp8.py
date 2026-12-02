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
"""Fuses Gemma 4's pre-MLP RMSNorm and dynamic FP8 quantization into gate_up_proj.

Imports of JAX, Pallas, TorchTPU and vLLM layers are deferred to the functions
that need them, so a run with ``TPU_FUSED_RMSNORM_FP8`` unset only pays for the
flag check.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

import torch

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import ModelConfig
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear

logger = init_logger(__name__)

# Speculative drafter / MTP modules are traced once across token counts rather
# than per backbone compile_sizes bucket; keep them on the stock unfused path.
_DRAFTER_PREFIXES = ("draft_model.", "mtp.", "eagle_head.")
# vLLM's model tag while the target model is built; drafters use other tags.
_BACKBONE_MODEL_TAG = "backbone"

# The fused op, built once by `_register_op` outside torch.compile tracing.
_ops: dict[str, Any] = {}


def _register_op() -> None:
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


def _is_fusible_input(x: torch.Tensor) -> bool:
    # Nothing here depends on the token count, so TorchDynamo traces one graph
    # for all buckets. The kernel picks Pallas or XLA per bucket.
    return x.device.type == "tpu" and x.dtype == torch.bfloat16 and x.ndim >= 2


def _bind_norm_and_proj(
    norm: RMSNorm,
    proj: MergedColumnParallelLinear,
    vmem_capacity_bytes: int,
) -> bool:
    """Moves ``norm`` into ``proj.forward`` when the pair can use the fused op.

    Everything fixed when the layer is built is checked here, once. The bound
    forward only checks its input and the weight layout.
    """
    from vllm import ir
    from vllm.compilation import backends as vllm_compilation_backends
    from vllm.config import get_current_vllm_config_or_none
    from vllm.model_executor.layers.layernorm import RMSNorm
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
    )
    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU

    quant_method = proj.quant_method
    if (
        type(norm) is not RMSNorm
        or not norm.has_weight
        or norm.variance_size_override is not None
        or type(proj) is not MergedColumnParallelLinear
        or MergedColumnParallelLinear.forward is not ColumnParallelLinear.forward
        # Already bound, or another patch owns this instance's forward.
        or "forward" in norm.__dict__
        or "forward" in proj.__dict__
        or proj.prefix.startswith(_DRAFTER_PREFIXES)
        or proj.gather_output
        or not isinstance(quant_method, VllmFp8LinearMethodTPU)
        or norm.weight.ndim != 1
        or select_block_m(
            FP8_RMSNORM_MIN_TOKENS, norm.weight.shape[0], vmem_capacity_bytes
        )
        is None
    ):
        return False
    # --kernel-config can put `native` first, which rounds at different points
    # than the kernel does.
    if ir.ops.rms_norm.get_priority()[:1] != [TPU_IR_PROVIDER]:
        logger.info_once(
            "TPU_FUSED_RMSNORM_FP8: keeping unfused RMSNorm+Linear because the "
            "rms_norm IR priority is %s; it needs %r first",
            ",".join(ir.ops.rms_norm.get_priority()),
            TPU_IR_PROVIDER,
        )
        return False
    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is not None and vllm_config.lora_config is not None:
        # LoRA wraps gate_up_proj after the model is built and calls
        # quant_method.apply on the base layer, not proj.forward. With the norm
        # deferred, neither the base projection nor the LoRA branch would get
        # normalized input.
        logger.warning_once(
            "TPU_FUSED_RMSNORM_FP8=1 is ignored because LoRA is enabled: LoRA "
            "layers bypass the fused gate_up_proj forward, so the unfused "
            "RMSNorm+Linear path is kept"
        )
        return False
    # Drafters load under their own model tag and are traced once across token
    # counts; their linears do not always carry a _DRAFTER_PREFIXES prefix.
    if vllm_compilation_backends.model_tag != _BACKBONE_MODEL_TAG:
        logger.info_once(
            "TPU_FUSED_RMSNORM_FP8: keeping unfused RMSNorm+Linear for model "
            "tag %r; only the %r model is fused",
            vllm_compilation_backends.model_tag,
            _BACKBONE_MODEL_TAG,
        )
        return False

    eps = float(norm.variance_epsilon)
    orig_norm_fwd = norm.forward
    orig_proj_fwd = proj.forward

    def _deferred_norm_forward(x: torch.Tensor) -> torch.Tensor:
        return x

    def _fused_proj_forward(x: torch.Tensor) -> Any:
        # Load-time FP8 quantization registers weight_scale and flips the
        # weight to (k, n) after the layer is built.
        weight_scale = getattr(proj, "weight_scale", None)
        if not (
            _is_fusible_input(x)
            and norm.weight.dtype in (torch.bfloat16, torch.float32)
            and weight_scale is not None
            and getattr(proj, WEIGHT_FLIPPED_ATTR, False)
            and not getattr(proj, KEEP_VLLM_LAYOUT_ATTR, False)
            and proj.weight.dtype == torch.float8_e4m3fn
            and proj.weight.ndim == 2
            and proj.weight.shape[0] == x.shape[-1]
            and weight_scale.ndim == 1
            and weight_scale.shape[0] in (1, proj.weight.shape[1])
            and weight_scale.is_floating_point()
        ):
            if not torch.compiler.is_compiling():
                logger.info_once(
                    "Falling back to unfused pre-MLP RMSNorm+Linear on %s "
                    "(device=%s, dtype=%s, shape=%s)",
                    proj.prefix or type(proj).__name__,
                    x.device.type,
                    x.dtype,
                    tuple(x.shape),
                )
            return orig_proj_fwd(orig_norm_fwd(x))

        out = _ops["matmul"](
            x if x.ndim == 2 else x.reshape(-1, x.shape[-1]),
            norm.weight,
            proj.weight,
            weight_scale,
            eps,
            0.0,  # gamma_offset: vLLM's RMSNorm multiplies by the weight as is.
            int(quant_method.w8a16_max_rows),
            vmem_capacity_bytes,
        )
        if x.ndim != 2:
            out = out.reshape(*x.shape[:-1], out.shape[-1])
        # The rest of ColumnParallelLinear.forward.
        if proj.bias is not None and not proj.skip_bias_add:
            out = out + proj.bias
        if not proj.return_bias:
            return out
        return out, (proj.bias if proj.skip_bias_add else None)

    norm.forward = _deferred_norm_forward  # type: ignore[method-assign]
    proj.forward = _fused_proj_forward  # type: ignore[method-assign]
    logger.info_once(
        "Bound TPU fused Pallas RMSNorm+FP8 pre-MLP projection (first seen on %s)",
        proj.prefix or type(proj).__name__,
    )
    return True


def maybe_patch_rmsnorm_fp8(model_config: ModelConfig | None = None) -> bool | None:
    """Binds Gemma 4's ``pre_feedforward_layernorm`` to ``mlp.gate_up_proj`` on v7x.

    Gemma 4 is the only model listed because it is the only one this has been
    measured on. ``Gemma4DecoderLayer.forward`` calls the norm once and passes
    its output straight to ``Gemma4MLP``, whose forward calls ``gate_up_proj``
    once on that input; binding relies on both.
    """
    if not envs.TPU_FUSED_RMSNORM_FP8:
        return None
    if model_config is None:
        return False
    model_type = model_config.hf_text_config.model_type
    if model_type != "gemma4_text":
        logger.warning_once(
            "TPU_FUSED_RMSNORM_FP8=1 is ignored for model type %r: only Gemma 4 "
            "is supported, so the unfused path is kept",
            model_type,
        )
        return False

    from vllm import envs as vllm_envs

    if vllm_envs.VLLM_BATCH_INVARIANT:
        logger.warning_once(
            "TPU_FUSED_RMSNORM_FP8=1 is ignored because VLLM_BATCH_INVARIANT=1: "
            "the fused kernel is not bit-identical to unfused RMSNorm + FP8 "
            "quantization, so the unfused path is kept"
        )
        return None

    import jax.experimental.pallas.tpu as pltpu

    from vllm_torchtpu import tpu_info

    chip_version = tpu_info.get_chip_version()
    if chip_version != pltpu.ChipVersion.TPU_7X:
        logger.warning_once(
            "TPU_FUSED_RMSNORM_FP8=1 is ignored on chip %s: the fused "
            "RMSNorm+FP8 kernel only supports TPU v7x, so the unfused path is kept",
            chip_version,
        )
        return None

    from vllm.model_executor.models.gemma4 import Gemma4DecoderLayer

    orig_init = Gemma4DecoderLayer.__init__
    if getattr(orig_init, "_tpu_fused_rmsnorm_fp8", False):
        return None
    # A patch that replaces the forward can feed gate_up_proj without going
    # through its forward (dense sequence parallelism calls its quant method),
    # which would skip the deferred norm.
    forward = Gemma4DecoderLayer.forward
    if forward.__module__ != Gemma4DecoderLayer.__module__:
        logger.warning_once(
            "TPU_FUSED_RMSNORM_FP8=1 is ignored because %s replaced "
            "Gemma4DecoderLayer.forward, so the unfused path is kept",
            forward.__module__,
        )
        return None

    # Query static chip VMEM once outside Dynamo tracing so the compiled forward
    # path sees a plain integer constant rather than calling into tpu_info.
    vmem_capacity_bytes = int(
        pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1).vmem_capacity_bytes
    )
    _register_op()

    @functools.wraps(orig_init)
    def _patched_init(self: Gemma4DecoderLayer, *args: Any, **kwargs: Any) -> None:
        orig_init(self, *args, **kwargs)
        # Skip subclasses with their own forward and forwards replaced later.
        if type(self).forward is forward:
            _bind_norm_and_proj(
                self.pre_feedforward_layernorm,
                self.mlp.gate_up_proj,
                vmem_capacity_bytes,
            )

    _patched_init._tpu_fused_rmsnorm_fp8 = True  # type: ignore[attr-defined]
    Gemma4DecoderLayer.__init__ = _patched_init  # type: ignore[method-assign]
    logger.info("Applied TPU patch: Gemma 4 pre-MLP RMSNorm+FP8 fusion.")
    return None
