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
"""Configures upstream EAGLE prefix-cache block retention."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_torchtpu import envs

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def apply_eagle_block_drop_override(vllm_config: VllmConfig) -> None:
    """Propagates VLLM_TPU_DISABLE_EAGLE_BLOCK_DROP into SpeculativeConfig."""
    speculative_config = vllm_config.speculative_config
    if speculative_config is not None and envs.VLLM_TPU_DISABLE_EAGLE_BLOCK_DROP:
        speculative_config.disable_eagle_block_drop = True


def clear_eagle_block_drop(kv_cache_manager) -> None:
    """Clear every EAGLE drop flag in a built KV cache manager.

    ``use_eagle=False`` only turns off the coordinator's "flag every group"
    fallback. Groups that ``_annotate_eagle_groups`` marked (DSpark,
    DeepseekV4) would still drop a block, so this clears them too.
    """
    kv_cache_manager.use_eagle = False
    coordinator = kv_cache_manager.coordinator
    if hasattr(coordinator, "eagle_group_ids"):
        coordinator.eagle_group_ids = set()
    for manager in coordinator.single_type_managers:
        manager.use_eagle = False
    groups = getattr(coordinator, "attention_groups", None)
    if groups:
        coordinator.attention_groups = [g._replace(use_eagle=False) for g in groups]
