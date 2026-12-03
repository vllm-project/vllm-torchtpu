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
"""The Qwen3.8-Flash runner steps (runner/steps.py) on the stock runner."""

import dataclasses
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from vllm_torchtpu import model_features
from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.models.qwen4_exp.experimental import plan
from vllm_torchtpu.models.qwen4_exp.experimental.inputs import Qwen4ExpAdapter
from vllm_torchtpu.models.qwen4_exp.experimental.runner.steps import (
    RunnerSteps,
    SkipUnchangedTokenPaddingState,
)
from vllm_torchtpu.runner import model_adapters
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


@pytest.fixture(autouse=True)
def _served_padding_flag(monkeypatch):
    """The served token padding switch the padding tests follow."""
    monkeypatch.setenv("VLLM_TPU_TOKEN_PADDING_REUSE", "1")


def _steps(**runner_attrs):
    s = RunnerSteps()
    s.runner = SimpleNamespace(**runner_attrs)
    s._init_runner_steps()
    return s


def test_steps_override_only_hook_points():
    """No copied runner method: every public hook the steps define is a
    `ModelHooks` hook, and nothing they define shadows a runner method."""
    hooks = {n for n in vars(model_adapters.ModelHooks) if not n.startswith("__")}
    for name in vars(RunnerSteps):
        if name.startswith("__"):
            continue
        if not name.startswith("_"):
            assert name in hooks, name
        assert name in hooks or not hasattr(TPUModelRunner, name), name


def test_adapter_carries_the_steps():
    assert issubclass(Qwen4ExpAdapter, RunnerSteps)
    assert issubclass(Qwen4ExpAdapter, model_adapters.ModelAdapter)


def test_shared_features_cover_the_reference_runner_changes(monkeypatch):
    """Every runner change the reference runner copy carried is a
    SharedFeatures field, mapped from its environment variable or always
    on, and the answer is a valid `SharedFeatures`."""
    fields = set(plan.SHARED_FEATURES) | set(plan.ALWAYS_SHARED_FEATURES)
    for name in (
        "fused_read_offset_update",  # #2605
        "draft_before_prev_copy_wait",  # #2722
        "spec_seed_rows_compiled",  # #2607
        "sampling_params_reuse",  # #2609
        "spec_tail_compiled",  # #2650
        "stage_timing_needs_sink",  # #2723
        "steady_decode_metadata",
        "direct_dispatch",
    ):
        assert name in fields, name
    known = {f.name for f in dataclasses.fields(model_features.SharedFeatures)}
    assert fields <= known
    for var in plan.SHARED_FEATURES.values():
        monkeypatch.delenv(var, raising=False)
    off = plan.shared_features(None)
    assert not any(off[f] for f in plan.SHARED_FEATURES)
    assert all(off[f] for f in plan.ALWAYS_SHARED_FEATURES)
    for var in plan.SHARED_FEATURES.values():
        monkeypatch.setenv(var, "1")
    on = plan.shared_features(None)
    assert all(on[f] for f in plan.SHARED_FEATURES)
    model_features.SharedFeatures(**on)


# --- #2651: token padding mask upload skip -----------------------------------


def test_padding_mask_reuse_skips_unchanged_rows():
    state = SkipUnchangedTokenPaddingState.create(8, "cpu")
    state.update(3, 8)
    assert state.local_padding_mask.tolist() == [False] * 3 + [True] * 5
    state.local_padding_mask[0] = True  # a skipped write leaves this alone
    state.update(3, 8)
    assert state.local_padding_mask[0]
    state.update(2, 8)
    assert state.local_padding_mask.tolist() == [False] * 2 + [True] * 6
    state.update(3, 8)
    assert state.local_padding_mask.tolist() == [False] * 3 + [True] * 5


@pytest.mark.parametrize("with_state", [False, True])
def test_on_load_swaps_in_the_skipping_padding_state(with_state):
    mask = torch.zeros(8, dtype=torch.bool)
    state = (
        token_padding.TokenPaddingState(local_padding_mask=mask) if with_state else None
    )
    try:
        s = _steps(_token_padding_state=state)
        s.on_load(s.runner)
        got = s.runner._token_padding_state
        if with_state:
            assert isinstance(got, SkipUnchangedTokenPaddingState)
            assert got.local_padding_mask is mask
            assert token_padding._padding_state is got
        else:
            assert got is None
    finally:
        token_padding.set_padding_state(None)


def test_on_load_keeps_the_shared_padding_state_without_reuse(monkeypatch):
    monkeypatch.setenv("VLLM_TPU_TOKEN_PADDING_REUSE", "0")
    state = token_padding.TokenPaddingState(
        local_padding_mask=torch.zeros(8, dtype=torch.bool)
    )
    try:
        s = _steps(_token_padding_state=state)
        s.on_load(s.runner)
        assert s.runner._token_padding_state is state
    finally:
        token_padding.set_padding_state(None)


# --- VLLM_TPU_MAMBA_TAIL_FOLD: prefill checkpoint units -----------------------


def test_tail_fold_units_stay_off_without_the_switch(monkeypatch):
    monkeypatch.setenv("VLLM_TPU_MAMBA_TAIL_FOLD", "0")
    s = _steps(_prefill_ckpt_units=None)
    s.on_kv_cache_config(s.runner, mock.MagicMock())
    assert s.runner._prefill_ckpt_units is None


def test_tail_fold_units_keep_the_shared_units(monkeypatch):
    monkeypatch.setenv("VLLM_TPU_MAMBA_TAIL_FOLD", "1")
    units = object()
    s = _steps(_prefill_ckpt_units=units)
    s.on_kv_cache_config(s.runner, mock.MagicMock())
    assert s.runner._prefill_ckpt_units is units
