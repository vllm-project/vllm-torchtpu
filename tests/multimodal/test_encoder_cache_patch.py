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
"""Unit tests for opt-in async-scheduling floor on `encoder_cache_size`."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from vllm.multimodal import encoder_budget
from vllm.v1.core import encoder_cache_manager

from vllm_torchtpu.multimodal import encoder_cache_patch


@pytest.fixture(autouse=True)
def _restore_compute_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    orig_mgr = encoder_cache_manager.compute_mm_encoder_budget
    orig_budget = getattr(encoder_budget, "compute_mm_encoder_budget", orig_mgr)
    monkeypatch.setattr(encoder_cache_manager, "compute_mm_encoder_budget", orig_mgr)
    monkeypatch.setattr(
        encoder_budget, "compute_mm_encoder_budget", orig_budget, raising=False
    )


def _sched_config(
    *,
    max_num_batched_tokens: int = 8192,
    encoder_cache_size: int = 8192,
    async_scheduling: bool | None = True,
    disable_chunked_mm_input: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        max_num_batched_tokens=max_num_batched_tokens,
        max_num_encoder_input_tokens=max_num_batched_tokens,
        encoder_cache_size=encoder_cache_size,
        async_scheduling=async_scheduling,
        disable_chunked_mm_input=disable_chunked_mm_input,
    )


@pytest.mark.parametrize("env_val", [None, "0", "1"])
def test_default_off_skips_patch_and_keeps_stock_sizing(
    monkeypatch: pytest.MonkeyPatch,
    env_val: str | None,
) -> None:
    """When VLLM_TPU_MIN_ENCODER_CACHE_MULTIPLIER is unset (default 1) or <= 1,
    the installer returns early without patching vLLM and stock sizing holds."""
    if env_val is None:
        monkeypatch.delenv("VLLM_TPU_MIN_ENCODER_CACHE_MULTIPLIER", raising=False)
    else:
        monkeypatch.setenv("VLLM_TPU_MIN_ENCODER_CACHE_MULTIPLIER", env_val)

    upstream = encoder_cache_patch.UPSTREAM_COMPUTE_MM_ENCODER_BUDGET
    encoder_cache_patch.patch_encoder_cache_async_floor()

    assert encoder_cache_manager.compute_mm_encoder_budget is upstream
    assert encoder_budget.compute_mm_encoder_budget is upstream
    cfg = _sched_config(
        max_num_batched_tokens=8192,
        encoder_cache_size=8192,
        async_scheduling=True,
    )
    assert encoder_budget.compute_mm_encoder_budget(
        cfg, {"image": 16384, "video": 12288}
    ) == (16384, 16384)


def test_opt_in_async_scheduling_floors_encoder_cache_for_long_videos(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With VLLM_TPU_MIN_ENCODER_CACHE_MULTIPLIER=2 (max_mm_item=16384,
    batched=8192): cache rises 16384 -> 32768 so two 11,520-token videos
    overlap, while compute budget stays 16384."""
    monkeypatch.setenv("VLLM_TPU_MIN_ENCODER_CACHE_MULTIPLIER", "2")
    encoder_cache_patch.patch_encoder_cache_async_floor()

    cfg = _sched_config(
        max_num_batched_tokens=8192,
        encoder_cache_size=8192,
        async_scheduling=True,
    )
    compute, cache = encoder_budget.compute_mm_encoder_budget(
        cfg, {"image": 16384, "video": 12288}
    )
    assert compute == 16384
    assert cache == 32768
    # Two concurrent 11,520-token 128f / 720p videos fit simultaneously.
    assert cache >= 2 * 11520


def test_opt_in_async_scheduling_floors_small_image_model_to_2x_batched_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_TPU_MIN_ENCODER_CACHE_MULTIPLIER", "2")
    encoder_cache_patch.patch_encoder_cache_async_floor()

    cfg = _sched_config(
        max_num_batched_tokens=8192,
        encoder_cache_size=8192,
        async_scheduling=True,
    )
    compute, cache = encoder_cache_manager.compute_mm_encoder_budget(
        cfg, {"image": 1024}
    )
    assert compute == 8192
    assert cache == 16384


@pytest.mark.parametrize("async_scheduling", [False, None])
def test_sync_scheduling_keeps_stock_encoder_cache_size(
    monkeypatch: pytest.MonkeyPatch,
    async_scheduling: bool | None,
) -> None:
    monkeypatch.setenv("VLLM_TPU_MIN_ENCODER_CACHE_MULTIPLIER", "2")
    encoder_cache_patch.patch_encoder_cache_async_floor()

    cfg = _sched_config(
        max_num_batched_tokens=8192,
        encoder_cache_size=8192,
        async_scheduling=async_scheduling,
    )
    compute, cache = encoder_cache_manager.compute_mm_encoder_budget(
        cfg, {"image": 16384, "video": 12288}
    )
    assert compute == 16384
    assert cache == 16384


def test_text_only_or_disabled_modalities_unaffected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_TPU_MIN_ENCODER_CACHE_MULTIPLIER", "2")
    encoder_cache_patch.patch_encoder_cache_async_floor()
    cfg = _sched_config(async_scheduling=True)
    assert encoder_cache_manager.compute_mm_encoder_budget(cfg, {}) == (0, 0)


def test_env_multiplier_controls_floor_and_preserves_larger_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_TPU_MIN_ENCODER_CACHE_MULTIPLIER", "2")
    encoder_cache_patch.patch_encoder_cache_async_floor()
    cfg = _sched_config(
        max_num_batched_tokens=8192,
        encoder_cache_size=8192,
        async_scheduling=True,
    )

    monkeypatch.setenv("VLLM_TPU_MIN_ENCODER_CACHE_MULTIPLIER", "1")
    assert encoder_cache_manager.compute_mm_encoder_budget(cfg, {"image": 16384}) == (
        16384,
        16384,
    )

    monkeypatch.setenv("VLLM_TPU_MIN_ENCODER_CACHE_MULTIPLIER", "3")
    assert encoder_cache_manager.compute_mm_encoder_budget(cfg, {"image": 16384}) == (
        16384,
        49152,
    )

    # Already-larger explicit encoder_cache_size is preserved.
    monkeypatch.setenv("VLLM_TPU_MIN_ENCODER_CACHE_MULTIPLIER", "2")
    large_cfg = _sched_config(
        max_num_batched_tokens=8192,
        encoder_cache_size=65536,
        async_scheduling=True,
    )
    assert encoder_cache_manager.compute_mm_encoder_budget(
        large_cfg, {"image": 16384}
    ) == (16384, 65536)


def test_patch_is_idempotent_and_rebinds_encoder_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_TPU_MIN_ENCODER_CACHE_MULTIPLIER", "2")
    encoder_cache_patch.patch_encoder_cache_async_floor()
    encoder_cache_patch.patch_encoder_cache_async_floor()
    fn = encoder_cache_patch._compute_mm_encoder_budget_with_async_floor
    assert encoder_cache_manager.compute_mm_encoder_budget is fn
    assert encoder_budget.compute_mm_encoder_budget is fn
