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
"""Unit tests for vLLM core/frontend host-stage Perfetto monkey-patching."""

from __future__ import annotations

import asyncio
import contextlib
import io
import os
import sys
from types import ModuleType, SimpleNamespace

import pytest

from vllm_torchtpu import envs, patch_registry
from vllm_torchtpu.tracing import vllm_core_host_stage as core_hs


def _install_fake_vllm(monkeypatch):
    """Register minimal fake vllm.v1.* modules covering all _TARGETS."""
    created: dict[str, ModuleType] = {}
    for mod_name in (
        "vllm",
        "vllm.v1",
        "vllm.v1.engine",
        "vllm.v1.engine.core",
        "vllm.v1.engine.input_processor",
        "vllm.v1.engine.output_processor",
        "vllm.v1.engine.core_client",
        "vllm.v1.core",
        "vllm.v1.core.sched",
        "vllm.v1.core.sched.scheduler",
        "vllm.v1.executor",
        "vllm.v1.executor.multiproc_executor",
        "vllm.v1.executor.uniproc_executor",
        "vllm.v1.executor.abstract",
    ):
        mod = ModuleType(mod_name)
        monkeypatch.setitem(sys.modules, mod_name, mod)
        created[mod_name] = mod

    class EngineCore:
        def step(self):
            return "step_ok"

        def step_with_batch_queue(self):
            sched = created["vllm.v1.core.sched.scheduler"].Scheduler()
            exe = created["vllm.v1.executor.multiproc_executor"].MultiprocExecutor()
            sched.schedule()
            exe.execute_model()
            sched.update_from_output()
            return "bq_ok"

        def post_step(self, executed):
            return executed

        def preprocess_add_request(self, req):
            return f"pre:{req}"

    class EngineCoreProc(EngineCore):
        def _handle_client_request(self, req_type, req):
            return (req_type, req)

        def _send_msg_tracking_payload(self, sock, bufs):
            return len(bufs)

    class Scheduler:
        def schedule(self, throttle_prefills=False):
            return "sched_out"

        def get_grammar_bitmask(self, out):
            return "bitmask"

        def update_from_output(self, sched_out=None, model_out=None):
            return "updated"

    class Executor:
        def execute_model(self, *args, **kwargs):
            return "base_exec"

        def sample_tokens(self, *args, **kwargs):
            return "base_sample"

    class MultiprocExecutor(Executor):
        def execute_model(self, *args, **kwargs):
            return "mp_exec"

        def sample_tokens(self, *args, **kwargs):
            return "mp_sample"

    class UniProcExecutor(Executor):
        def execute_model(self, *args, **kwargs):
            return "uni_exec"

        def sample_tokens(self, *args, **kwargs):
            return "uni_sample"

    class InputProcessor:
        def process_inputs(self, prompt):
            return f"tok:{prompt}"

    class OutputProcessor:
        def process_outputs(self, outputs):
            return f"detok:{outputs}"

    class AsyncMPClient:
        def _send_input(self, req_type, req):
            return f"async_send:{req}"

    class SyncMPClient:
        def _send_input(self, req_type, req):
            return f"sync_send:{req}"

    created["vllm.v1.engine.core"].EngineCore = EngineCore
    created["vllm.v1.engine.core"].EngineCoreProc = EngineCoreProc
    created["vllm.v1.core.sched.scheduler"].Scheduler = Scheduler
    created["vllm.v1.executor.abstract"].Executor = Executor
    created["vllm.v1.executor.multiproc_executor"].MultiprocExecutor = (
        MultiprocExecutor
    )
    created["vllm.v1.executor.uniproc_executor"].UniProcExecutor = UniProcExecutor
    created["vllm.v1.engine.input_processor"].InputProcessor = InputProcessor
    created["vllm.v1.engine.output_processor"].OutputProcessor = OutputProcessor
    created["vllm.v1.engine.core_client"].AsyncMPClient = AsyncMPClient
    created["vllm.v1.engine.core_client"].SyncMPClient = SyncMPClient
    return created


@pytest.mark.parametrize("env_value", [None, "0", "false"])
def test_disabled_patches_nothing(monkeypatch, env_value):
    if env_value is None:
        monkeypatch.delenv("TPU_HOST_STAGE_PERFETTO", raising=False)
    else:
        monkeypatch.setenv("TPU_HOST_STAGE_PERFETTO", env_value)
    mods = _install_fake_vllm(monkeypatch)
    orig_step = mods["vllm.v1.engine.core"].EngineCore.step

    assert core_hs.install_vllm_core_host_stage_patches() == 0
    assert mods["vllm.v1.engine.core"].EngineCore.step is orig_step
    assert not getattr(orig_step, core_hs._PATCH_MARKER, False)


def test_enabled_wraps_targets_emits_without_pid_and_ignores_rank0_only(monkeypatch):
    monkeypatch.setenv("TPU_HOST_STAGE_PERFETTO", "1")
    # RANK0_ONLY must NOT suppress vLLM core or frontend spans.
    monkeypatch.setenv("TPU_HOST_STAGE_PERFETTO_RANK0_ONLY", "1")
    mods = _install_fake_vllm(monkeypatch)

    ts_counter = iter(range(1_000_000, 100_000_000, 1_000_000))
    mono_counter = iter(range(0, 100_000_000, 5_000))
    monkeypatch.setattr(
        core_hs,
        "time",
        SimpleNamespace(
            time_ns=lambda: next(ts_counter),
            perf_counter_ns=lambda: next(mono_counter),
        ),
    )
    lines: list[str] = []
    patched = core_hs.install_vllm_core_host_stage_patches(sink=lines.append)
    assert patched == len(core_hs._TARGETS)
    # Idempotent: calling again patches nothing new.
    assert core_hs.install_vllm_core_host_stage_patches(sink=lines.append) == 0

    pid = os.getpid()
    core_proc = mods["vllm.v1.engine.core"].EngineCoreProc()
    assert core_proc.step_with_batch_queue() == "bq_ok"
    assert core_proc.preprocess_add_request("r1") == "pre:r1"
    assert core_proc._send_msg_tracking_payload(None, [b"a", b"b"]) == 2
    assert mods["vllm.v1.engine.input_processor"].InputProcessor().process_inputs(
        "hi"
    ) == "tok:hi"
    assert mods["vllm.v1.engine.core_client"].AsyncMPClient()._send_input(
        "ADD", "r1"
    ) == "async_send:r1"
    assert mods["vllm.v1.engine.output_processor"].OutputProcessor().process_outputs(
        "o"
    ) == "detok:o"
    uniproc = mods["vllm.v1.executor.uniproc_executor"].UniProcExecutor()
    assert uniproc.execute_model() == "uni_exec"
    assert uniproc.sample_tokens() == "uni_sample"

    # Never emit pid= so tracegen.go keeps default <processName>:host grouping.
    assert all("pid=" not in line for line in lines)
    assert [line.split()[1] for line in lines] == [
        "name=sched_schedule",
        "name=exec_execute_model",
        "name=sched_update_from_output",
        "name=core_step_batch_queue",
        "name=core_preprocess_add_request",
        "name=zmq_core_send_output",
        "name=frontend_input_process",
        "name=zmq_client_send_input",
        "name=frontend_output_process",
        "name=exec_execute_model",
        "name=exec_sample_tokens",
    ]
    assert f"rank=core tid=EngineCore-{pid}\n" in lines[0]
    assert f"rank=core tid=EngineCore-{pid}\n" in lines[3]
    assert f"rank=core tid=EngineCore-input-io-{pid}\n" in lines[4]
    assert f"rank=core tid=EngineCore-output-io-{pid}\n" in lines[5]
    assert f"rank=frontend tid=AsyncLLM-{pid}\n" in lines[6]
    assert f"rank=frontend tid=AsyncLLM-{pid}\n" in lines[7]
    assert f"rank=frontend tid=AsyncLLM-{pid}\n" in lines[8]
    assert f"rank=core tid=EngineCore-{pid}\n" in lines[9]
    assert f"rank=core tid=EngineCore-{pid}\n" in lines[10]


def test_exception_still_emits_span_and_propagates(monkeypatch):
    monkeypatch.setenv("TPU_HOST_STAGE_PERFETTO", "1")
    mods = _install_fake_vllm(monkeypatch)

    def boom(self):
        raise RuntimeError("sched failed")

    mods["vllm.v1.core.sched.scheduler"].Scheduler.schedule = boom
    lines: list[str] = []
    core_hs.install_vllm_core_host_stage_patches(sink=lines.append)

    with pytest.raises(RuntimeError, match="sched failed"):
        mods["vllm.v1.core.sched.scheduler"].Scheduler().schedule()

    assert len(lines) == 1
    assert lines[0].startswith("host-stage: name=sched_schedule ")
    assert f"rank=core tid=EngineCore-{os.getpid()}\n" in lines[0]


def test_async_and_descriptor_targets_and_dynamic_stderr(monkeypatch):
    mod = ModuleType("_fake_async_vllm_mod")
    monkeypatch.setitem(sys.modules, mod.__name__, mod)

    class Demo:
        @staticmethod
        def stat_fn(x):
            return x + 1

        async def coro_fn(self, x):
            return x * 2

    mod.Demo = Demo
    t_stat = core_hs._CorePatchTarget(
        mod.__name__, "Demo", "stat_fn", "demo_stat", "core", "Demo"
    )
    t_coro = core_hs._CorePatchTarget(
        mod.__name__, "Demo", "coro_fn", "demo_coro", "frontend", "DemoAsync"
    )
    assert core_hs._patch_target(t_stat, None) is True
    assert core_hs._patch_target(t_stat, None) is False  # idempotent
    assert core_hs._patch_target(t_coro, None) is True
    assert core_hs._patch_target(t_coro, None) is False  # idempotent

    buf = io.StringIO()
    with contextlib.redirect_stderr(buf):
        assert Demo.stat_fn(4) == 5
        assert asyncio.run(Demo().coro_fn(6)) == 12

    emitted = buf.getvalue().splitlines()
    assert len(emitted) == 2
    assert emitted[0].startswith("host-stage: name=demo_stat ")
    assert emitted[1].startswith("host-stage: name=demo_coro ")


def test_missing_modules_do_not_raise(monkeypatch):
    monkeypatch.setenv("TPU_HOST_STAGE_PERFETTO", "1")
    missing = core_hs._CorePatchTarget(
        "_nonexistent_vllm_module_xyz", "Foo", "bar", "s", "core", "T"
    )
    assert core_hs._patch_target(missing, None) is False


def test_patch_registry_registers_core_host_stage_patch():
    assert envs.TPU_HOST_STAGE_PERFETTO_RANK0_ONLY is True
    entries = [
        p
        for p in patch_registry.PATCHES
        if p.target.endswith(":install_vllm_core_host_stage_patches")
    ]
    assert len(entries) == 1
    assert "engine_core" in entries[0].stages
    assert "platform_activation" in entries[0].stages
