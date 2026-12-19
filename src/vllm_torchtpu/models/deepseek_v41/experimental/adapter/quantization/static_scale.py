# Copyright 2025 Google LLC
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
# Copied from src/vllm_torchtpu/layers/core/quantization.py
# at commit e1f83adb291c56d5a862f172a9c0ff88d3c03039
# (the code the DeepSeek-V4.1 agentx server was measured with). Temporary copy:
# graduation merges it back into
# src/vllm_torchtpu/layers/core/quantization.py.
"""`materialize_static_scale`, the load-time scale helper of the V4.1 copies."""

import torch


def materialize_static_scale(scale: torch.Tensor) -> torch.Tensor:
    """Materialize a static scale in its logical shape during weight loading.

    TorchTPU can retain a higher-rank physical buffer after clone or copy.
    A one-time CPU transfer removes that view, avoiding per-step device copies.
    This helper must not run in the inference path.
    """
    return scale.cpu().contiguous().to(device=scale.device)
