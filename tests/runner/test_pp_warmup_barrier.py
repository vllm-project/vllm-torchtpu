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
"""CPU tests for pipeline-parallel warmup barriers."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from vllm_torchtpu.runner import tpu_runner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


@pytest.mark.parametrize("enabled", [False, True])
def test_handoff_warmup_barrier_respects_env(monkeypatch, enabled):
    monkeypatch.setattr(tpu_runner.envs, "TPU_PP_WARMUP_BARRIER", enabled)
    cpu_group = object()
    barriers = []
    syncs = []

    runner = object.__new__(TPUModelRunner)
    runner._pp_handoff = object()
    runner.num_tokens_paddings = [16, 32]
    runner.num_reqs_max_model_len = 1
    runner.max_num_blocks_per_req = 1
    runner.most_model_len = None
    runner._dummy_run = lambda *_a, **_kw: None

    with (
        patch.object(
            tpu_runner, "synchronize_device", side_effect=lambda: syncs.append(1)
        ),
        patch.object(
            tpu_runner,
            "get_world_group",
            return_value=SimpleNamespace(cpu_group=cpu_group),
        ),
        patch.object(
            tpu_runner.dist,
            "barrier",
            side_effect=lambda group=None: barriers.append(group),
        ),
    ):
        runner._warmup_handoff_forwards()

    if enabled:
        assert barriers == [cpu_group]
        # One sync inside _pp_warmup_barrier + one at end of _warmup_handoff_forwards.
        assert len(syncs) == 2
    else:
        assert barriers == []
        assert len(syncs) == 1


@pytest.mark.parametrize("enabled", [False, True])
def test_mtp_prefill_warmup_barrier_runs_per_prompt_length(monkeypatch, enabled):
    monkeypatch.setattr(tpu_runner.envs, "SPEC_WARMUP", True)
    monkeypatch.setattr(tpu_runner.envs, "TPU_PP_MTP_WARMUP_BARRIER", enabled)
    cpu_group = object()
    events = []

    runner = object.__new__(TPUModelRunner)
    runner.enforce_eager = False
    runner.speculative_config = object()
    runner.parallel_config = SimpleNamespace(
        pipeline_parallel_size=4, prefill_context_parallel_size=1
    )
    runner.max_model_len = 1024
    runner.scheduler_config = SimpleNamespace(max_num_batched_tokens=512)
    runner.num_tokens_paddings = [64, 128, 256]
    runner.num_xla_graphs = 0
    runner._precompile_timed = lambda _name: nullcontext()
    runner._warmup_one_mtp_prefill = lambda P, quiet=False: (
        events.append(("warmup", P)) or True
    )

    with (
        patch.object(tpu_runner, "_suspend_kv_transfer_group", nullcontext),
        patch.object(tpu_runner, "synchronize_device"),
        patch.object(
            tpu_runner,
            "get_world_group",
            return_value=SimpleNamespace(cpu_group=cpu_group),
        ),
        patch.object(
            tpu_runner.dist,
            "barrier",
            side_effect=lambda group=None: events.append(("barrier", group)),
        ),
    ):
        runner._warmup_mtp_prefill()

    if enabled:
        assert events == [
            ("barrier", cpu_group),
            ("warmup", 64),
            ("barrier", cpu_group),
            ("warmup", 128),
            ("barrier", cpu_group),
            ("warmup", 256),
        ]
    else:
        assert events == [("warmup", 64), ("warmup", 128), ("warmup", 256)]
