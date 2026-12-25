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
"""CPU tests for pipeline-parallel startup warmup barriers."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from vllm_torchtpu import envs
from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.runner import tpu_runner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

PADDINGS = [64, 128, 256]


def _make_mtp_runner(events, pp=4, fail_at=None):
    def warmup_one(P, quiet=False):
        events.append(("warmup", P, quiet))
        return fail_at != P

    runner = object.__new__(TPUModelRunner)
    runner.enforce_eager = False
    runner.speculative_config = object()
    runner.parallel_config = SimpleNamespace(
        pipeline_parallel_size=pp, prefill_context_parallel_size=1
    )
    runner.max_model_len = 1024
    runner.scheduler_config = SimpleNamespace(max_num_batched_tokens=512)
    runner.num_tokens_paddings = list(PADDINGS)
    runner.num_xla_graphs = 0
    runner._precompile_timed = lambda _name: nullcontext()
    runner._warmup_one_mtp_prefill = warmup_one
    return runner


@pytest.mark.parametrize("enabled", [False, True])
def test_handoff_warmup_barrier_respects_env(monkeypatch, enabled):
    if enabled:
        monkeypatch.setenv("TPU_PP_WARMUP_BARRIER", "1")
    else:
        monkeypatch.delenv("TPU_PP_WARMUP_BARRIER", raising=False)
        assert envs.TPU_PP_WARMUP_BARRIER is False

    cpu_group = object()
    events = []

    runner = object.__new__(TPUModelRunner)
    runner._pp_handoff = object()
    runner.num_tokens_paddings = [16, 32]
    runner.num_reqs_max_model_len = 1
    runner.max_num_blocks_per_req = 1
    runner.most_model_len = None
    runner._dummy_run = lambda num_tokens, *_a, through_handoff=False, **_kw: (
        events.append(("dummy", num_tokens, through_handoff))
    )

    with (
        patch.object(
            tpu_runner,
            "synchronize_device",
            side_effect=lambda: events.append(("sync",)),
        ),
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
        runner._warmup_handoff_forwards()

    if enabled:
        assert events == [
            ("sync",),
            ("barrier", cpu_group),
            ("dummy", 16, True),
            ("dummy", 32, True),
            ("sync",),
        ]
    else:
        assert events == [
            ("dummy", 16, True),
            ("dummy", 32, True),
            ("sync",),
        ]


@pytest.mark.parametrize("enabled", [False, True])
def test_mtp_prefill_warmup_barrier_runs_per_prompt_length(monkeypatch, enabled):
    monkeypatch.setenv("SPEC_WARMUP", "1")
    if enabled:
        monkeypatch.setenv("TPU_PP_MTP_WARMUP_BARRIER", "1")
    else:
        monkeypatch.delenv("TPU_PP_MTP_WARMUP_BARRIER", raising=False)
        assert envs.TPU_PP_MTP_WARMUP_BARRIER is False

    cpu_group = object()
    events = []
    runner = _make_mtp_runner(events)

    with (
        patch.object(tpu_runner, "_suspend_kv_transfer_group", nullcontext),
        patch.object(
            tpu_runner,
            "synchronize_device",
            side_effect=lambda: events.append(("sync",)),
        ),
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
            e
            for P in PADDINGS
            for e in (("sync",), ("barrier", cpu_group), ("warmup", P, False))
        ]
    else:
        assert events == [("warmup", P, False) for P in PADDINGS]


def test_handoff_barrier_flag_alone_does_not_affect_mtp_warmup(monkeypatch):
    monkeypatch.setenv("SPEC_WARMUP", "1")
    monkeypatch.setenv("TPU_PP_WARMUP_BARRIER", "1")
    monkeypatch.delenv("TPU_PP_MTP_WARMUP_BARRIER", raising=False)

    events = []
    runner = _make_mtp_runner(events)

    with (
        patch.object(tpu_runner, "_suspend_kv_transfer_group", nullcontext),
        patch.object(
            tpu_runner,
            "synchronize_device",
            side_effect=lambda: events.append(("sync",)),
        ),
        patch.object(
            tpu_runner,
            "get_world_group",
            return_value=SimpleNamespace(cpu_group=object()),
        ),
        patch.object(
            tpu_runner.dist,
            "barrier",
            side_effect=lambda group=None: events.append(("barrier", group)),
        ),
    ):
        runner._warmup_mtp_prefill()

    assert [e for e in events if e[0] == "barrier"] == []


def test_mtp_prefill_warmup_no_barrier_without_pipeline(monkeypatch):
    monkeypatch.setenv("SPEC_WARMUP", "1")
    monkeypatch.setenv("TPU_PP_MTP_WARMUP_BARRIER", "1")

    events = []
    runner = _make_mtp_runner(events, pp=1)

    with (
        patch.object(tpu_runner, "_suspend_kv_transfer_group", nullcontext),
        patch.object(
            tpu_runner,
            "synchronize_device",
            side_effect=lambda: events.append(("sync",)),
        ),
        patch.object(
            tpu_runner,
            "get_world_group",
            return_value=SimpleNamespace(cpu_group=object()),
        ),
        patch.object(
            tpu_runner.dist,
            "barrier",
            side_effect=lambda group=None: events.append(("barrier", group)),
        ),
    ):
        runner._warmup_mtp_prefill()

    assert events == [("warmup", P, True) for P in PADDINGS]


def test_mtp_prefill_warmup_barrier_refuses_on_failed_prompt(monkeypatch):
    monkeypatch.setenv("SPEC_WARMUP", "1")
    monkeypatch.setenv("TPU_PP_MTP_WARMUP_BARRIER", "1")

    cpu_group = object()
    events = []
    runner = _make_mtp_runner(events, fail_at=128)

    with (
        patch.object(tpu_runner, "_suspend_kv_transfer_group", nullcontext),
        patch.object(
            tpu_runner,
            "synchronize_device",
            side_effect=lambda: events.append(("sync",)),
        ),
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
        pytest.raises(RuntimeError, match="MTP prefill warmup failed at P=128"),
    ):
        runner._warmup_mtp_prefill()

    assert events == [
        ("sync",),
        ("barrier", cpu_group),
        ("warmup", 64, False),
        ("sync",),
        ("barrier", cpu_group),
        ("warmup", 128, False),
    ]


def test_pp_warmup_barrier_log_lines(monkeypatch):
    lines = []
    runner = object.__new__(TPUModelRunner)

    with (
        patch.object(tpu_runner, "synchronize_device"),
        patch.object(
            tpu_runner,
            "get_world_group",
            return_value=SimpleNamespace(cpu_group=object()),
        ),
        patch.object(tpu_runner.dist, "barrier"),
        patch.object(
            tpu_runner,
            "logger",
            SimpleNamespace(info=lambda fmt, *args: lines.append(fmt % args)),
        ),
    ):
        runner._pp_warmup_barrier()
        runner._pp_warmup_barrier("MTP prefill warmup P=16")

    assert lines[0].startswith("Pipeline hand-off warmup barrier: waited ")
    assert lines[1].startswith("Pipeline MTP prefill warmup P=16 barrier: waited ")
    assert all(line.endswith(" s for the other stages") for line in lines)


@pytest.mark.parametrize(
    "var_name", ["TPU_PP_WARMUP_BARRIER", "TPU_PP_MTP_WARMUP_BARRIER"]
)
def test_warmup_barrier_envs_registered_and_compile_neutral(monkeypatch, var_name):
    assert var_name in envs.environment_variables
    assert var_name in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    monkeypatch.delenv(var_name, raising=False)
    off = tpu_compiler._tpu_compile_env_factors()
    monkeypatch.setenv(var_name, "1")
    on = tpu_compiler._tpu_compile_env_factors()
    assert var_name not in off
    assert on == off
