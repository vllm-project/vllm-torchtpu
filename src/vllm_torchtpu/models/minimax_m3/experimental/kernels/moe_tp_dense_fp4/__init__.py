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
"""TP-sliced fp4 decode MoE, dense over tokens and sparse over hit experts.

Caller: `moe_tp_dense.tp_dense_routed`, for MoE steps of up to
TPU_MOE_TP_DENSE_FP4_MAX_TOKENS tokens (the `agentx-c4` profile sets 24,
with TPU_MOE_TP_DENSE_FP4_BD2); off in the default profile.
"""

from vllm_torchtpu.models.minimax_m3.experimental.kernels.moe_tp_dense_fp4.kernel import (
    pack,
    reference,
    tp_dense_moe,
    tp_dense_moe_packed,
)

__all__ = ["pack", "reference", "tp_dense_moe", "tp_dense_moe_packed"]
