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
"""Kernel A: the post-attention MoE block of a MiniMax-M3 decode layer in one Pallas call per rank
(TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS)."""
from vllm_torchtpu.kernels.experimental.mega_moe.kernel import MAX_ROWS, mega_moe, supported, vmem_bytes

__all__ = ["MAX_ROWS", "mega_moe", "supported", "vmem_bytes"]
