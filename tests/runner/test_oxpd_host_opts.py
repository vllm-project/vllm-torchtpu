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
"""CPU unit tests for the L6 fence-skip lever (runner/l6_fskip.py)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import torch

from vllm_torchtpu import envs
from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.core import l6_ab
from vllm_torchtpu.runner import l6_fskip
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


def test_l6_fence_skip_flag_default_off_and_compile_ignored(monkeypatch):
    monkeypatch.delenv("VLLM_TPU_L6_FENCE_SKIP", raising=False)
    assert "VLLM_TPU_L6_FENCE_SKIP" in envs.environment_variables
    assert "VLLM_TPU_L6_FENCE_SKIP" in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    assert envs.VLLM_TPU_L6_FENCE_SKIP == ""


def test_l6_fence_skip_off_and_on(monkeypatch):
    monkeypatch.delenv("VLLM_TPU_L6_FENCE_SKIP", raising=False)
    l6_ab._resolve()
    l6_ab.begin_step()
    l6_fskip.S.n = 0
    assert l6_fskip.skip() is False
    l6_fskip.S.n = 3
    assert l6_fskip.skip() is False
    assert l6_fskip.S.n == 0

    # Enabled ON (an L6 lever, read per step): skips iff the chunk was carried
    # and S.n == 0; both counters reset at every record site.
    monkeypatch.setenv("VLLM_TPU_L6_FENCE_SKIP", "1")
    l6_ab._resolve()
    l6_ab.begin_step()
    l6_fskip.S.n = 0
    assert l6_fskip.skip() is False  # not carried
    l6_fskip.S.carried = True
    l6_fskip.S.n = 0
    assert l6_fskip.skip() is True
    assert l6_fskip.S.carried is False
    l6_fskip.S.carried = True
    l6_fskip.S.n = 1
    assert l6_fskip.skip() is False
    assert l6_fskip.S.n == 0
    assert l6_fskip.S.carried is False

    recorded = []

    class FakeEvent:
        def record(self):
            recorded.append(self)

    fake_tpu = SimpleNamespace(Event=FakeEvent)
    monkeypatch.setattr(torch, "tpu", fake_tpu, raising=False)

    runner = SimpleNamespace(
        _unfenced_h2d_sources=[],
        _fenced_h2d_sources=[],
        _input_staging_fence=None,
    )
    l6_fskip.S.n = 0
    l6_fskip.S.carried = True
    TPUModelRunner._record_input_staging_fence(runner)
    assert recorded == []
    assert runner._input_staging_fence is None

    cb = Mock()
    runner._unfenced_h2d_sources.append((torch.zeros(1), cb))
    l6_fskip.S.n = 0
    l6_fskip.S.carried = True
    TPUModelRunner._record_input_staging_fence(runner)
    assert len(recorded) == 1
    assert runner._input_staging_fence is recorded[0]
    assert runner._unfenced_h2d_sources == []
    assert len(runner._fenced_h2d_sources) == 1
    assert l6_ab._state["counts"] == {
        "fskip.skip": 2,
        "fskip.rec_up": 2,
        "fskip.rec_nocarry": 1,
    }
    monkeypatch.delenv("VLLM_TPU_L6_FENCE_SKIP")
    l6_ab._resolve()
