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
"""``RMSNorm`` whose FP32 weight is derived once per weight load.

The ``tpu`` RMSNorm providers (``ir_ops.py``) multiply by
``weight.to(float32)``. Parameters are runtime inputs of the compiled step, so
XLA cannot fold that cast: every step runs one small convert per norm before
the first layer. This subclass derives the FP32 copy in
``process_weights_after_loading``, which vLLM runs after every load and reload,
and hands it to the providers; the arithmetic is unchanged.
"""

import torch
from vllm import ir
from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.layers.layernorm import RMSNorm

from vllm_torchtpu.layers.adapter.ir_ops import TPU_IR_PROVIDER

# Buffer holding the FP32 copy of `weight` (read by experimental export).
RMS_NORM_WEIGHT_BUFFER = "weight_fp32"


def _tpu_providers_first() -> bool:
    """Whether both RMSNorm IR ops dispatch to the ``tpu`` provider, which
    casts the weight to FP32 itself; ``native`` multiplies in the weight dtype."""
    return all(
        op.get_priority()[:1] == [TPU_IR_PROVIDER]
        for op in (ir.ops.rms_norm, ir.ops.fused_add_rms_norm)
    )


@CustomOp.register_oot(name="RMSNorm")
class TpuRMSNorm(RMSNorm):
    """``RMSNorm`` reading a load-time FP32 copy of ``weight``."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Derived from `weight`, not a checkpoint entry: kept out of state dicts.
        self.register_buffer(RMS_NORM_WEIGHT_BUFFER, None, persistent=False)

    def process_weights_after_loading(self) -> None:
        derive = (
            self.has_weight
            and self.weight.dtype != torch.float32
            and _tpu_providers_first()
        )
        self.weight_fp32 = self.weight.detach().float() if derive else None

    def _norm_weight(self) -> torch.Tensor:
        return self.weight_fp32 if self.weight_fp32 is not None else self.weight.data

    def forward_native(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            return ir.ops.rms_norm(
                x,
                self._norm_weight() if self.pass_weight else None,
                self.variance_epsilon,
                self.variance_size_override,
            )
        return ir.ops.fused_add_rms_norm.maybe_inplace(
            x,
            residual,
            self._norm_weight() if self.pass_weight_add else None,
            self.variance_epsilon,
            self.variance_size_override,
        )

    forward_oot = forward_native
    forward_tpu = forward_native
