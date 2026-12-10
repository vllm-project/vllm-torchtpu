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
"""Canonical Ragged All-to-All expert-parallel exchange and owner combine.

Tokens are replicated across TP ranks of each DP engine, and each TP rank
exchanges only within its DP column so each token travels only to peers hosting
at least one of its routed experts. Capacity-bounded exchanges size buffers and
route plans to a multiple of the uniform mean and fall back via ``jax.lax.cond``
to the full-size exchange on overflow, keeping outputs invariant to capacity.

With ``owner_combine=True`` and block-scaled weights admitted by
``scatter_moe_supported`` (delegating to ``mlp_scatter_supported``), each rank
scatters route outputs to token owners and runs the fused owner-combine tail
(including optional shared-expert partials) inside ``fused_moe_scatter_planned``.
Unadmitted shapes or unscaled bfloat16 experts fall back cleanly to
``fused_moe_func`` with return partials and ``owner_tp_sum``.

Provenance: adapted from vllm-project/vllm-torchtpu#2821 (Yin Lin).
"""

from __future__ import annotations

from vllm_torchtpu.layers.core.ragged_a2a.capacity import exchange_capacity
from vllm_torchtpu.layers.core.ragged_a2a.exchange import (
    ragged_a2a_moe,
    ragged_a2a_moe_local,
)
from vllm_torchtpu.layers.core.ragged_a2a.types import (
    DP_AXIS,
    MAX_PACKED_SLOTS,
    MAX_RAGGED_A2A_TOPK,
    ROUTE_ORDER_BITS,
    TP_AXIS,
    RaggedA2AConfig,
    RaggedA2AInputs,
    RaggedA2AMesh,
    RaggedA2AWeights,
    packed_slots_fit,
)

__all__ = [
    "DP_AXIS",
    "MAX_PACKED_SLOTS",
    "MAX_RAGGED_A2A_TOPK",
    "ROUTE_ORDER_BITS",
    "TP_AXIS",
    "RaggedA2AConfig",
    "RaggedA2AInputs",
    "RaggedA2AMesh",
    "RaggedA2AWeights",
    "exchange_capacity",
    "packed_slots_fit",
    "ragged_a2a_moe",
    "ragged_a2a_moe_local",
]
