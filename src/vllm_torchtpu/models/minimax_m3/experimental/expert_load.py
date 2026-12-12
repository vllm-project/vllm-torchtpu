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
"""MiniMax M3 expert placement for weight loading.

Redundant experts (VLLM_TPU_MOE_REDUNDANT_EXPERTS) need no loader hook:
``moe_redundant`` turns the EP weight filter off whenever the flag is set,
so every rank reads every expert and keeps its native and replica ones. A
static expert permutation (TPU_MOE_EXPERT_PERMUTATION,
VLLM_TPU_MOE_EXPERT_PERMUTATION) without redundant experts would need the
filter to fetch each rank's permuted experts, which the shared loader does
not offer, so it fails at load instead of loading the wrong experts."""

from vllm_torchtpu.models.minimax_m3.experimental import (
    envs,
    moe_permutation,
    moe_permute,
)


def register() -> None:
    if envs.VLLM_TPU_MOE_REDUNDANT_EXPERTS:
        return
    if moe_permute.ENABLED or moe_permutation.ENABLED:
        raise NotImplementedError(
            "MiniMax M3 static expert permutations (TPU_MOE_EXPERT_PERMUTATION, "
            "VLLM_TPU_MOE_EXPERT_PERMUTATION) need redundant experts "
            "(VLLM_TPU_MOE_REDUNDANT_EXPERTS) to load: without them the EP "
            "weight filter would skip the experts permuted onto this rank."
        )
