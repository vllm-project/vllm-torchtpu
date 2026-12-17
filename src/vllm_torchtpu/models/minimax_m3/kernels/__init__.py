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
"""TPU Pallas kernels for MiniMax-M3.1-Flash."""

from vllm_torchtpu.models.minimax_m3.kernels.msa_prefill import (
    pallas_prefill_sparse_attn,
)

__all__ = ["pallas_prefill_sparse_attn"]
