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
"""Norms whose fp32 weight multiplier is built once after loading.

Upstream ``GemmaRMSNorm`` multiplies by ``weight.float() + 1.0`` and
``RMSNormGated`` by ``weight.float()``, both computed inside ``forward``, so a
compiled TPU step re-derives every norm's multiplier from its bf16 parameter
on every forward. XLA materializes it as a separate small fusion per norm
whenever it has more than one consumer (e.g. a norm followed by dynamic fp8
quantization reads it for the amax and again for the scaled output).

The TPU subclasses keep the bf16 ``weight`` parameter as upstream defines it
(checkpoint loading and weight-sync manifests address it unchanged) and add a
non-persistent fp32 ``f32_weight`` buffer holding the exact multiplier the
upstream forward computes. Their ``process_weights_after_loading`` fills it;
vLLM's ``finalize_model_weights`` runs that hook at the end of every load,
reload and weight update. It is computed on the device, as the upstream
forward computes it, so the values are bit-identical.
"""

import torch
from vllm import ir
from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNormGated
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8DynamicTokenSym,
)

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# The non-persistent buffer holding a norm's prepared multiplier; AOT export lays
# it out as a weight.
F32_WEIGHT_BUFFER = "f32_weight"


class _PreparedF32Weight:
    """An fp32 copy of ``weight + weight_offset``, built after loading."""

    weight: torch.nn.Parameter
    f32_weight: torch.Tensor | None
    # What the upstream forward adds to ``weight.float()``.
    weight_offset: float

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        assert isinstance(self, torch.nn.Module)
        self.register_buffer(F32_WEIGHT_BUFFER, None, persistent=False)

    def process_weights_after_loading(self) -> None:
        if hasattr(super(), "process_weights_after_loading"):
            # pyrefly: ignore[not-callable]
            super().process_weights_after_loading()
        # An fp32 weight with no offset is aliased, not copied: same values.
        f32_weight = self.weight.detach().float()
        if self.weight_offset:
            f32_weight = f32_weight + self.weight_offset
        self.f32_weight = f32_weight

    def _get_f32_weight(self) -> torch.Tensor:
        if self.f32_weight is None:
            raise RuntimeError(
                f"{type(self).__name__}.f32_weight was never built: "
                "process_weights_after_loading must run after the weights load."
            )
        return self.f32_weight


@CustomOp.register_oot(name="GemmaRMSNorm")
class TpuGemmaRMSNorm(_PreparedF32Weight, GemmaRMSNorm):
    """``GemmaRMSNorm`` multiplying by a prepared fp32 ``1 + weight``.

    With TPU_FUSED_ADD_RMSNORM_MAX_ROWS set, the residual form runs as one
    op (kernels/fused_add_rmsnorm.py) with the ``tpu`` IR provider's rounding
    points: steps of at most that many rows in a VMEM-resident Pallas call.
    """

    weight_offset = 1.0

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.fused_add_op = None
        self.fused_add_fp8_op = None
        if envs.TPU_FUSED_ADD_RMSNORM_MAX_ROWS or envs.TPU_ADD_RMSNORM_FP8_MAX_ROWS:
            # Deferred: the custom_ops package imports this module.
            from vllm_torchtpu.layers.adapter.custom_ops import fused_add_rmsnorm_op

            eps = self.variance_epsilon
            if envs.TPU_FUSED_ADD_RMSNORM_MAX_ROWS:
                self.fused_add_op = fused_add_rmsnorm_op.build_fused_add_rmsnorm_op(
                    eps, envs.TPU_FUSED_ADD_RMSNORM_MAX_ROWS
                )
            if envs.TPU_ADD_RMSNORM_FP8_MAX_ROWS:
                # Keyed by write_y: the op without the normed rows.
                self.fused_add_fp8_op = {
                    write_y: fused_add_rmsnorm_op.build_fused_add_rmsnorm_fp8_op(
                        eps, envs.TPU_ADD_RMSNORM_FP8_MAX_ROWS, write_y
                    )
                    for write_y in (False, True)
                }

    def forward_native(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        weight = self._get_f32_weight()
        if residual is None:
            return ir.ops.rms_norm(x, weight, self.variance_epsilon)
        if self.fused_add_op is not None:
            shape = x.shape
            out, residual = self.fused_add_op(
                x.reshape(-1, shape[-1]), residual.reshape(-1, shape[-1]), weight
            )
            return out.view(shape), residual.view(shape)
        return ir.ops.fused_add_rms_norm(x, residual, weight, self.variance_epsilon)

    forward_oot = forward_native
    forward_tpu = forward_native

    def forward_fused(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None,
        linear: torch.nn.Module | None,
        *,
        write_y: bool = False,
    ) -> tuple[QuantizedActivation | None, torch.Tensor | None, torch.Tensor]:
        """`forward` with the consumer `linear`'s per-row FP8 input
        quantization fused in (TPU_ADD_RMSNORM_FP8_MAX_ROWS), when `linear`
        takes pre-quantized per-token FP8 and there is a residual.

        Returns the quantized normed activation (or None), the normed
        activation (when the quantized one is None, or when ``write_y``; else
        None) and the residual (``x`` when ``residual`` is None), the
        contract of vLLM's fused-norm producers.
        """
        key = None if linear is None else get_input_quant_key(linear)
        if (
            self.fused_add_fp8_op is None
            or residual is None
            or key != kFp8DynamicTokenSym
        ):
            if residual is None:
                return None, self(x), x
            return None, *self(x, residual)
        shape = x.shape
        *ys, residual, q, scale = self.fused_add_fp8_op[write_y](
            x.reshape(-1, shape[-1]),
            residual.reshape(-1, shape[-1]),
            self._get_f32_weight(),
        )
        qa = QuantizedActivation(
            # FP8 bits as uint8, the form the TPU FP8 linear's
            # pre-quantized matmul takes.
            data=q,
            scale=scale,
            orig_dtype=x.dtype,
            orig_shape=shape,
            quant_key=key,
        )
        return qa, ys[0].view(shape) if write_y else None, residual.view(shape)


@CustomOp.register_oot(name="RMSNormGated")
class TpuRMSNormGated(_PreparedF32Weight, RMSNormGated):
    """``RMSNormGated`` multiplying by a prepared fp32 ``weight``."""

    weight_offset = 0.0

    def forward_native(
        self, x: torch.Tensor, z: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self.forward_static(
            x,
            z,
            self._get_f32_weight(),
            self.eps,
            x.dtype,
            group_size=self.group_size,
            norm_before_gate=self.norm_before_gate,
            activation=self.activation,
        )

    forward_oot = forward_native
    forward_tpu = forward_native
