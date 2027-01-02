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
"""Device-side image normalization without per-channel broadcasts on TPU.

With ``mm_device_do_normalize``, upstream ``FusedMMInputNorm`` computes
``x * weight + bias`` with ``(C,)`` weight and bias broadcast over
``(patches, C, L)``. Gemma 4 passes channel-last pixels as ``(pixels, 3)``,
so on TPU XLA materializes the weight and bias as full-size fp32 tensors whose
minor dimension of 3 pads to 128 lanes.

When every channel has the same weight and bias (Gemma 4 only rescales by
1/255), this override multiplies by one scalar weight and adds one scalar
bias instead: the same fp32 arithmetic for every element, so a bit-identical
output, with nothing per channel left to broadcast.
"""

import torch
from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.layers.fusion.mm_input_norm import FusedMMInputNorm


@CustomOp.register_oot(name="FusedMMInputNorm")
class TpuFusedMMInputNorm(FusedMMInputNorm):
    """``FusedMMInputNorm`` with scalar weight and bias when channels agree."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.uniform = bool(
            (self.weight == self.weight[0]).all() and (self.bias == self.bias[0]).all()
        )
        self.register_buffer("scalar_weight", self.weight[:1].clone(), persistent=False)
        self.register_buffer("scalar_bias", self.bias[:1].clone(), persistent=False)

    def forward_native(  # pyrefly: ignore[bad-override]
        self, pixel_values: torch.Tensor, visual_dtype: torch.dtype
    ) -> torch.Tensor:
        # Also replaces the native path: compiled graphs may dispatch to
        # ``forward_native`` when custom ops are disabled.
        return self.forward_oot(pixel_values, visual_dtype)

    def forward_oot(  # pyrefly: ignore[bad-override]
        self, pixel_values: torch.Tensor, visual_dtype: torch.dtype
    ) -> torch.Tensor:
        if not self.uniform:
            return super().forward_native(pixel_values, visual_dtype)
        # Called only for its checks: raises on a bad layout or shape exactly
        # as upstream does.
        self._unpack(pixel_values)
        y = pixel_values * self.scalar_weight + self.scalar_bias
        return y.to(visual_dtype)

    forward_tpu = forward_oot  # pyrefly: ignore[bad-override]
