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
"""Fused MoE decode kernel (routed + shared experts + all-reduce in one call)."""

from .fused_moe_decode_kernel import (
    Q_BLOCK,
    fused_moe_decode,
    fused_moe_decode_from_logits,
    plan_weight_ring,
    vmem_bytes,
)

__all__ = [
    "Q_BLOCK",
    "fused_moe_decode",
    "fused_moe_decode_from_logits",
    "plan_weight_ring",
    "vmem_bytes",
]
