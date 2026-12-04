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
"""The pipeline's engine side lands in a spawned engine-core process.

Run as a script, this file launches an engine core the way vLLM does:
vLLM's ``CoreEngineProcManager`` starts ``EngineCoreProc.run_engine_core``
under ``spawn`` with the engine's ``VllmConfig``, after the parent's platform
stage. The child imports this file as ``__mp_main__``, which replaces the
``EngineCoreProc`` constructor, the step after vLLM's entry point that would
build the executor, with a probe that records what the child has installed.
"""

import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

_REPORT = "TPU_TEST_ENGINE_CORE_REPORT"
_STAGES = 8
_FLAGS = {
    "TPU_PP_HANDOFF": "buffered",
    "TPU_PP_EARLY_LOAD_COMPLETION": "1",
    "TPU_RAIDEN_SCHEDULER_COMPLETION": "1",
}


@pytest.fixture(scope="module")
def child(tmp_path_factory):
    report = tmp_path_factory.mktemp("engine_core") / "report.json"
    source = Path(__file__).resolve().parents[2] / "src"
    pythonpath = os.pathsep.join(
        filter(None, [str(source), os.environ.get("PYTHONPATH")])
    )
    env = dict(
        os.environ,
        **_FLAGS,
        PYTHONPATH=pythonpath,
        JAX_PLATFORMS="cpu",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        VLLM_CONFIGURE_LOGGING="1",
        VLLM_LOGGING_LEVEL="INFO",
        **{_REPORT: str(report)},
    )
    result = subprocess.run(
        [sys.executable, __file__],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout[-6000:] + result.stderr[-6000:]
    return json.loads(report.read_text())


def test_the_engine_core_child_runs_the_tpu_entry_point(child):
    assert child["pid"] != child["parent_pid"]
    assert "_run_engine_core_with_tpu_patches" in child["stack"]
    assert child["engine_core_stage"]


def test_the_engine_core_child_installs_the_buffered_engine_side(child):
    from vllm_torchtpu.distributed import pp_engine

    extra = pp_engine.buffered_extra_steps(_STAGES)
    assert child["steps_in_flight"] == _STAGES + extra
    assert child["ring_chunks"] == pp_engine.rpc_ring_chunks(_STAGES, extra)
    assert child["message_queue_chunks"] == child["ring_chunks"]


def test_the_engine_core_child_installs_the_flagged_engine_core_hooks(child):
    assert child["early_load_completion"]
    assert child["scheduler_completion"]


def test_the_engine_core_child_logs_the_buffered_install(child):
    assert any(
        "PP buffered: engine side installed" in line for line in child["vllm_log"]
    )


class _Lines(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines: list[str] = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def _stack() -> list[str]:
    frame = sys._getframe()
    names = []
    while frame is not None:
        names.append(frame.f_code.co_name)
        frame = frame.f_back
    return names


def _probe(self, *args, vllm_config, **kwargs):
    """Stands in for ``EngineCoreProc.__init__``: record and exit."""
    from vllm.config import VllmConfig
    from vllm.distributed.device_communicators.shm_broadcast import MessageQueue
    from vllm.v1.engine.core import EngineCore

    from vllm_torchtpu import patch_registry
    from vllm_torchtpu.distributed import pp_engine

    queue = MessageQueue(1, 1, max_chunk_bytes=1024)
    report = {
        "pid": os.getpid(),
        "parent_pid": os.getppid(),
        "stack": _stack(),
        "engine_core_stage": "vllm_torchtpu:_patch_vllm_hybrid_pcp_block_sizes"
        in patch_registry._applied,
        "steps_patch": bool(getattr(VllmConfig, "_tpu_pp_steps_patch", False)),
        "steps_in_flight": vllm_config.max_concurrent_batches,
        "ring_chunks": pp_engine._ring_chunks_needed,
        "message_queue_chunks": queue.buffer.max_chunks,
        "early_load_completion": bool(
            getattr(EngineCore, "_tpu_pp_early_load_patch", False)
        ),
        "scheduler_completion": bool(
            getattr(EngineCore, "_tpu_raiden_completion_patch", False)
        ),
        "vllm_log": _LINES.lines,
    }
    del queue
    Path(os.environ[_REPORT]).write_text(json.dumps(report))
    raise SystemExit(0)


def _launch() -> int:
    """Launch one engine core as ``vllm serve`` and ``LLM`` do."""
    from unittest.mock import patch

    from vllm.config import DeviceConfig, ParallelConfig, SchedulerConfig, VllmConfig
    from vllm.platforms import current_platform
    from vllm.v1.engine.utils import CoreEngineProcManager
    from vllm.v1.executor.multiproc_executor import MultiprocExecutor

    from vllm_torchtpu import patch_registry

    def platform_stage(cls, vllm_config):
        # The platform's config check needs a model; keep its first step,
        # the platform stage, which installs the engine-core entry point.
        patch_registry.apply("platform_activation")

    with patch.object(
        type(current_platform), "check_and_update_config", classmethod(platform_stage)
    ):
        vllm_config = VllmConfig(
            parallel_config=ParallelConfig(
                pipeline_parallel_size=_STAGES, numa_bind=False
            ),
            scheduler_config=SchedulerConfig(
                max_model_len=1024, is_encoder_decoder=False, async_scheduling=False
            ),
            device_config=DeviceConfig(device="cpu"),
        )
    manager = CoreEngineProcManager(
        local_engine_count=1,
        start_index=0,
        local_start_index=0,
        vllm_config=vllm_config,
        local_client=True,
        handshake_address="ipc:///tmp/tpu-test-unused-handshake",
        executor_class=MultiprocExecutor,
        log_stats=False,
    )
    try:
        process = manager.processes[0]
        process.join(300)
        return 1 if process.exitcode is None else process.exitcode
    finally:
        manager.shutdown()


if __name__ == "__mp_main__":
    from vllm.v1.engine.core import EngineCoreProc

    _LINES = _Lines()
    logging.getLogger("vllm").addHandler(_LINES)
    EngineCoreProc.__init__ = _probe


if __name__ == "__main__":
    sys.exit(_launch())
