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
"""RMSNorm variants whose FP32 weight is derived once per weight load.

Upstream ``GemmaRMSNorm`` computes ``weight.float() + 1.0`` and
``RMSNormGated`` computes ``weight.float()`` inside ``forward``. Parameters
are runtime inputs of the compiled step, so XLA cannot fold either: every
step runs one small fusion per norm. These subclasses keep the checkpoint
``weight`` as it is and derive the FP32 tensor in
``process_weights_after_loading``, which vLLM runs after every load and
reload. The arithmetic is unchanged.
"""

import torch
from vllm import ir
from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNormGated

# Buffers holding a weight derived from `weight` (read by experimental export).
GEMMA_WEIGHT_BUFFER = "weight_plus_one"
GATED_WEIGHT_BUFFER = "weight_fp32"


@CustomOp.register_oot(name="GemmaRMSNorm")
class TpuGemmaRMSNorm(GemmaRMSNorm):
    """``GemmaRMSNorm`` reading a load-time FP32 ``1 + weight``."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__(hidden_size, eps)
        # Derived from `weight`, not a checkpoint entry: kept out of state dicts.
        self.register_buffer(GEMMA_WEIGHT_BUFFER, self._derive(), persistent=False)

    def _derive(self) -> torch.Tensor:
        return self.weight.float() + 1.0

    def process_weights_after_loading(self) -> None:
        self.weight_plus_one = self._derive()

    def forward_native(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        weight = self.weight_plus_one
        if residual is None:
            return ir.ops.rms_norm(x, weight, self.variance_epsilon)
        return ir.ops.fused_add_rms_norm(x, residual, weight, self.variance_epsilon)

    forward_oot = forward_native
    forward_tpu = forward_native


@CustomOp.register_oot(name="RMSNormGated")
class TpuRMSNormGated(RMSNormGated):
    """``RMSNormGated`` reading a load-time FP32 copy of ``weight``."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Derived from `weight`, not a checkpoint entry: kept out of state dicts.
        self.register_buffer(GATED_WEIGHT_BUFFER, self._derive(), persistent=False)

    def _derive(self) -> torch.Tensor:
        # clone: an fp32 `weight.float()` is the parameter itself.
        return self.weight.float().clone()

    def process_weights_after_loading(self) -> None:
        self.weight_fp32 = self._derive()

    def forward_native(
        self, x: torch.Tensor, z: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self.forward_static(
            x,
            z,
            self.weight_fp32,
            self.eps,
            x.dtype,
            group_size=self.group_size,
            norm_before_gate=self.norm_before_gate,
            activation=self.activation,
        )

    forward_oot = forward_native
    forward_tpu = forward_native
