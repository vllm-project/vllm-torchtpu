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
"""Unit tests for GuardEvalSkipper disarm fallback and raiden_staging safety."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import pytest
import torch

from vllm_torchtpu.runner import host_path


def test_call_with_skip_guard_fallback_disarms_and_retries():
    calls = []
    stances = []

    def fake_set_stance(stance, *, skip_guard_eval_unsafe=False):
        stances.append((stance, skip_guard_eval_unsafe))

    skipper = host_path.GuardEvalSkipper(quiet_steps=1)
    with (
        mock.patch.object(torch.compiler, "set_stance", side_effect=fake_set_stance),
        mock.patch.object(host_path, "_dynamo_graph_count", return_value=7),
    ):
        assert skipper.step() is False  # baseline count recorded
        assert skipper.step() is True   # 1 quiet step -> armed
        assert skipper.armed is True
        assert host_path._ACTIVE_SKIPPER is skipper

        def flaky(x):
            calls.append(x)
            if len(calls) == 1:
                raise RuntimeError(
                    f"{host_path.SKIP_GUARD_MISS}. Warm up more inputs."
                )
            return x * 2

        out = host_path.call_with_skip_guard_fallback("raiden_staging.pack", flaky, 21)
        assert out == 42
        assert calls == [21, 21]
        assert skipper.armed is False
        assert host_path._ACTIVE_SKIPPER is None
        assert stances == [("default", True), ("default", False)]


def test_call_with_skip_guard_fallback_propagates_other_runtime_errors():
    def bad():
        raise RuntimeError("unrelated failure")

    with pytest.raises(RuntimeError, match="unrelated failure"):
        host_path.call_with_skip_guard_fallback("other", bad)


def test_guard_skipper_does_not_tick_on_zero_token_steps():
    runner_src = (
        Path(host_path.__file__).resolve().parent / "tpu_runner.py"
    ).read_text()
    start = runner_src.index("def execute_model(")
    body = runner_src[start : start + 2500]
    zero_tok_idx = body.index("scheduler_output.total_num_scheduled_tokens == 0")
    step_idx = body.index("self._guard_eval_skipper.step()")
    assert step_idx > zero_tok_idx, (
        "_guard_eval_skipper.step() must run AFTER zero-token kv_connector_no_forward return"
    )
