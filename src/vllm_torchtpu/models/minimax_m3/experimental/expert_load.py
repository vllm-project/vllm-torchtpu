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
"""MiniMax M3 expert placement for weight loading: the served reference's
static expert permutations (TPU_MOE_EXPERT_PERMUTATION,
VLLM_TPU_MOE_EXPERT_PERMUTATION) and redundant experts
(VLLM_TPU_MOE_REDUNDANT_EXPERTS). They need the shared weight loader to take
a model expert-load policy (`MiniMaxExpertLoadPolicy`), which it does not
yet, so setting one fails at load instead of loading the wrong experts."""

from contextlib import AbstractContextManager
from typing import Any

from vllm_torchtpu.models.minimax_m3.experimental import (
    envs,
    moe_permutation,
    moe_permute,
)


class MiniMaxExpertLoadPolicy:
    def skip_expert_tensor(
        self, name: str, expert_id: int, local_expert_ids: set[int]
    ) -> bool:
        if moe_permute.ENABLED:
            # Statically permuted layers keep their own per-layer expert set.
            skip = moe_permute.skip_expert_tensor(name, expert_id)
            if skip is not None:
                return skip
            return expert_id not in local_expert_ids
        # Local ids are slots; a permuted layer loads expert e into its slot
        # (TPU_MOE_EXPERT_PERMUTATION; identity when unset).
        return moe_permutation.slot(name, expert_id) not in local_expert_ids

    def keeps_all_experts(self) -> bool:
        # Redundant slots may need foreign logical experts; do not filter.
        return bool(envs.VLLM_TPU_MOE_REDUNDANT_EXPERTS)

    def loading(self, model: Any) -> AbstractContextManager[None]:
        return moe_permute.loading(model)

    def widen_external_filter(self) -> None:
        # A launcher's own linear expert filter would drop experts that a
        # static permutation moved onto this rank.
        moe_permute.widen_external_filter()

    def note_write(self, layer, local_id, result, expert_id, weight_name, shard_id):
        """Record a written expert of a statically permuted layer (install
        checks that every permuted-local slot was written)."""
        if local_id == -1 or result is False:
            return
        if moe_permute.ENABLED:
            moe_permute.note_write(layer, expert_id, weight_name, shard_id)


def register() -> None:
    if (
        moe_permute.ENABLED
        or moe_permutation.ENABLED
        or envs.VLLM_TPU_MOE_REDUNDANT_EXPERTS
    ):
        raise NotImplementedError(
            "MiniMax M3 static expert permutations and redundant experts "
            "(TPU_MOE_EXPERT_PERMUTATION, VLLM_TPU_MOE_EXPERT_PERMUTATION, "
            "VLLM_TPU_MOE_REDUNDANT_EXPERTS) need a model expert-load policy "
            "in the weight loader, which vllm-torchtpu does not offer yet; unset them."
        )
