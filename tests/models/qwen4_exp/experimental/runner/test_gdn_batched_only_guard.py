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
"""VLLM_TPU_GDN_DECODE_BATCHED_ONLY: Qwen38Runner rejects the serving steps the
BATCHED kernel alone cannot compute, and lets warm-up steps through."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from vllm_torchtpu.core import l6_ab as _l6_ab
from vllm_torchtpu.models.qwen4_exp.experimental import gdn_batched_only
from vllm_torchtpu.models.qwen4_exp.experimental.runner.runner import Qwen38Runner


def _batch(req_ids):
    return SimpleNamespace(num_reqs=len(req_ids), req_ids=list(req_ids))


def _step(tokens):
    return SimpleNamespace(num_scheduled_tokens=dict(tokens))


def test_decode_and_verify_steps_pass():
    batch = _batch(["a", "b", "c"])
    gdn_batched_only.check_step(batch, _step({"a": 1, "b": 4, "c": 4}), 3)


def test_prefill_or_mixed_step_raises():
    batch = _batch(["a", "b", "c"])
    with pytest.raises(RuntimeError, match=r"1 prefill/mixed request\(s\) of 3"):
        gdn_batched_only.check_step(batch, _step({"a": 1, "b": 4, "c": 900}), 2)


class _Stop(Exception):
    """Raised once execute_model reaches _dp_coordinated_step."""


def _runner(num_windowed, warmup_done):
    runner = object.__new__(Qwen38Runner)
    runner.execute_model_state = None
    runner._adaptive_verification = None
    runner._mtp_prefill_only = False
    runner._routed_experts = None
    runner.scheduler_config = SimpleNamespace(async_scheduling=False)
    runner.speculative_config = None
    runner._pre_async_results = None
    runner.most_model_len = None
    runner.input_batch = SimpleNamespace(
        num_reqs=2,
        req_ids=["r0", "r1"],
        num_computed_tokens_cpu=np.array([10, 0], dtype=np.int32),
        num_prompt_tokens=np.array([5, 512], dtype=np.int32),
    )
    runner.warmup_done = warmup_done
    runner._update_states = MagicMock()
    runner._reorder_batch_for_rpa = MagicMock(return_value=(1, num_windowed))
    runner._count_input_chunks = MagicMock(return_value=(1, 2))
    runner._any_decode = MagicMock(return_value=True)
    runner._dp_local_prompt_logprob_rows = MagicMock(return_value=0)
    runner._dp_coordinated_step = MagicMock(side_effect=_Stop())
    so = SimpleNamespace(
        total_num_scheduled_tokens=513,
        scheduled_new_reqs=[],
        finished_req_ids=set(),
        scheduled_cached_reqs=SimpleNamespace(resumed_req_ids=[]),
        preempted_req_ids=[],
        num_scheduled_tokens={"r0": 1, "r1": 512},
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        aux_output_connector_metadata=None,
    )
    return runner, so


@pytest.fixture
def env(monkeypatch):
    monkeypatch.delenv(gdn_batched_only.ENV, raising=False)
    monkeypatch.setattr(_l6_ab, "ACTIVE", False)
    return monkeypatch


def test_execute_model_off_never_checks(env):
    runner, so = _runner(num_windowed=1, warmup_done=True)
    with pytest.raises(_Stop):
        Qwen38Runner.execute_model.__wrapped__(runner, so)


def test_execute_model_on_rejects_a_serving_prefill_step(env):
    env.setenv(gdn_batched_only.ENV, "1")
    runner, so = _runner(num_windowed=1, warmup_done=True)
    with pytest.raises(RuntimeError, match="'r1': 512 tokens"):
        Qwen38Runner.execute_model.__wrapped__(runner, so)


def test_execute_model_on_passes_warmup_and_decode_steps(env):
    env.setenv(gdn_batched_only.ENV, "1")
    runner, so = _runner(num_windowed=1, warmup_done=False)
    with pytest.raises(_Stop):
        Qwen38Runner.execute_model.__wrapped__(runner, so)
    runner, so = _runner(num_windowed=2, warmup_done=True)
    with pytest.raises(_Stop):
        Qwen38Runner.execute_model.__wrapped__(runner, so)


def test_knob_read_once_per_runner(env):
    runner = object.__new__(Qwen38Runner)
    assert runner._gdn_batched_only() is False
    env.setenv(gdn_batched_only.ENV, "1")
    assert runner._gdn_batched_only() is False
    assert object.__new__(Qwen38Runner)._gdn_batched_only() is True
