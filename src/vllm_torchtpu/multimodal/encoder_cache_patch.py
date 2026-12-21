# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Opt-in async-scheduling floor for vLLM's multimodal `encoder_cache_size`.

In vLLM 0.34.0, `SchedulerConfig.encoder_cache_size` is not a CLI flag
(`Field(init=False)`), and `compute_mm_encoder_budget()` sizes the encoder cache
to `max(scheduler_config.encoder_cache_size, max_tokens_per_mm_item)` (for
example 16,384 tokens on Qwen3.5). Under `--async-scheduling`, `EngineCore`
keeps two batches in flight (`max_concurrent_batches = pp_size + 1 = 2`) and
frees a batch's encoder cache slots only in `update_from_output()`. When a
single video item uses more than half of `encoder_cache_size` (e.g., 11,520 >
16,384 / 2), the scheduler cannot admit the next video while the current step
runs on TPU, eliminating async overlap.

When `VLLM_TPU_MIN_ENCODER_CACHE_MULTIPLIER > 1` (default `1`, disabled),
patching `compute_mm_encoder_budget` on `_ENGINE` (so `EngineCore` and every
worker's `MultiModalBudget` observe the exact same cache size) floors
`encoder_cache_size` at `VLLM_TPU_MIN_ENCODER_CACHE_MULTIPLIER *
max(max_num_batched_tokens, max_tokens_per_mm_item)` when
`scheduler_config.async_scheduling` is enabled. `encoder_compute_budget` is
left unchanged so profiling batch sizes are not inflated, and text-only models
or `async_scheduling=False` are untouched.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from vllm.v1.core import encoder_cache_manager

from vllm_torchtpu import envs

# TODO(vllm-project/vllm): Remove this patch once vLLM sizes `encoder_cache_size`
# for `max_concurrent_batches` under async scheduling or exposes a CLI flag.
UPSTREAM_COMPUTE_MM_ENCODER_BUDGET = encoder_cache_manager.compute_mm_encoder_budget


def _compute_mm_encoder_budget_with_async_floor(
    scheduler_config: Any,
    mm_max_toks_per_item: Mapping[str, int],
) -> tuple[int, int]:
    """Compute encoder budgets, flooring `encoder_cache_size` for async overlap."""
    encoder_compute_budget, encoder_cache_size = UPSTREAM_COMPUTE_MM_ENCODER_BUDGET(
        scheduler_config, mm_max_toks_per_item
    )
    if encoder_cache_size > 0 and bool(
        getattr(scheduler_config, "async_scheduling", False)
    ):
        multiplier = envs.VLLM_TPU_MIN_ENCODER_CACHE_MULTIPLIER
        if multiplier > 1:
            max_tokens_per_mm_item = max(mm_max_toks_per_item.values())
            single_batch_floor = max(
                int(getattr(scheduler_config, "max_num_batched_tokens", 0)),
                max_tokens_per_mm_item,
            )
            encoder_cache_size = max(
                encoder_cache_size, multiplier * single_batch_floor
            )
    return encoder_compute_budget, encoder_cache_size


def patch_encoder_cache_async_floor() -> None:
    """Install and refresh the async-overlap `encoder_cache_size` floor."""
    if envs.VLLM_TPU_MIN_ENCODER_CACHE_MULTIPLIER <= 1:
        return
    import sys

    encoder_cache_manager.compute_mm_encoder_budget = (
        _compute_mm_encoder_budget_with_async_floor
    )
    encoder_budget = sys.modules.get("vllm.multimodal.encoder_budget")
    if encoder_budget is not None:
        encoder_budget.compute_mm_encoder_budget = (  # type: ignore[attr-defined]
            _compute_mm_encoder_budget_with_async_floor
        )
