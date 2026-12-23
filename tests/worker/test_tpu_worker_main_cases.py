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
"""Main's test cases for `test_tpu_worker.py` that the submitted version
of that file does not carry.

Kept beside it unchanged (both sides kept); the helpers and imports are main's.
"""

import multiprocessing
import os
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config import ParallelConfig
from vllm.v1.engine.core import EngineCoreProc
from vllm.v1.pool.late_interaction_runner import LateInteractionRunner

import vllm_torchtpu as plugin
from vllm_torchtpu import patch_registry, utils
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.worker.tpu_worker import (
    TPUWorker,
)

_POD_DEVICE_PATHS = "/dev/vfio/461,/dev/vfio/463,/dev/vfio/460,/dev/vfio/462"


_INIT_DEVICE_ENV_KEYS = (
    "ALLOW_MULTIPLE_LIBTPU_LOAD",
    "DEBUG_TPU_LOCAL_RANK_OFFSET",
    "LOCAL_RANK",
    "LOCAL_WORLD_SIZE",
    "MASTER_ADDR",
    "MASTER_PORT",
    "RANK",
    "TORCH_TPU_DP_MASTER_ADDR",
    "TORCH_TPU_DP_MASTER_PORT",
    "TORCH_TPU_DP_SIZE",
    "TORCH_TPU_SLICE_LOCAL_RANK",
    "TORCH_TPU_SLICE_LOCAL_WORLD_SIZE",
    "TORCH_TPU_SLICE_RANK",
    "TORCH_TPU_SLICE_WORLD_SIZE",
    "TORCH_TPU_SLICEBUILDER_ADDRESSES",
    "TORCH_TPU_TOPOLOGY",
    "TPU_LOCAL_RANK_OFFSET",
    "TPU_VISIBLE_CHIPS",
    "TPU_VISIBLE_DEVICE_PATHS",
    "TPU_VISIBLE_DEVICES",
    "WORLD_SIZE",
)


@contextmanager
def _init_device_patches():
    """Lets TPUWorker.init_device run on the CPU; yields the mocked
    init_distributed_environment."""
    with (
        patch(
            "vllm.platforms.current_platform",
            MagicMock(get_worker_distributed_backend=MagicMock(return_value="gloo")),
        ),
        patch(
            "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._get_tpu_topology",
            return_value="1,1,1",
        ),
        patch(
            "vllm_torchtpu.worker.tpu_worker.set_current_vllm_config",
            side_effect=lambda _: nullcontext(),
        ),
        patch(
            "vllm_torchtpu.worker.tpu_worker.init_distributed_environment"
        ) as init_distributed_environment,
        patch(
            "vllm_torchtpu.worker.tpu_worker.pcp_topology_order",
            side_effect=lambda *_, **__: nullcontext(),
        ),
        patch("vllm_torchtpu.worker.tpu_worker.ensure_model_parallel_initialized"),
        patch(
            "vllm_torchtpu.worker.tpu_worker.get_pp_group",
            return_value=SimpleNamespace(is_first_rank=True, is_last_rank=True),
        ),
        patch("vllm_torchtpu.worker.tpu_worker.TPUModelRunner"),
        patch("vllm_torchtpu.worker.tpu_worker.vllm_utils.report_usage_stats"),
    ):
        yield init_distributed_environment


def _make_vllm_config(profiler_torch_dir=None):
    """Build a minimal mock VllmConfig for TPUWorker.__init__."""
    cfg = MagicMock()
    cfg.model_config.dtype = torch.bfloat16
    cfg.cache_config.cache_dtype = "auto"
    cfg.parallel_config.pipeline_parallel_size = 1
    cfg.parallel_config.prefill_context_parallel_size = 1
    cfg.parallel_config.decode_context_parallel_size = 1
    cfg.parallel_config.data_parallel_index = 0
    cfg.lora_config = None
    cfg.speculative_config = None
    cfg.compilation_config.compile_ranges_endpoints = []
    cfg.profiler_config.torch_profiler_dir = profiler_torch_dir
    cfg.additional_config = {}
    cfg.weight_transfer_config = None
    return cfg


def _build_worker(vllm_config, rank=0):
    """Construct a TPUWorker with heavy side-effects mocked out."""
    # envs is deliberately not patched: __init__ reads nothing from it, and
    # profile() must see the real USE_PHASED_PROFILER that tests monkeypatch.
    with (
        patch("vllm_torchtpu.patch_registry.apply"),
        patch(
            "vllm_torchtpu.worker.tpu_worker.WorkerBase.__init__",
            return_value=None,
        ),
    ):
        worker = TPUWorker.__new__(TPUWorker)
        # Set attributes that WorkerBase.__init__ would normally set.
        worker.vllm_config = vllm_config
        worker.model_config = vllm_config.model_config
        worker.cache_config = vllm_config.cache_config
        worker.parallel_config = vllm_config.parallel_config
        worker.compilation_config = vllm_config.compilation_config
        worker.rank = rank
        worker.local_rank = 0

        # Now call __init__ (WorkerBase.__init__ is a no-op mock).
        worker.__init__(
            vllm_config=vllm_config,
            local_rank=0,
            rank=rank,
            distributed_init_method="tcp://127.0.0.1:29500",
            is_driver_worker=True,
        )
        return worker


def _warmup_worker(
    *,
    capture_model=None,
    megakernel=None,
    register_kv_connector_caches=None,
    additional_config=None,
    **worker_attrs,
):
    """Build a stand-in worker for compile_or_warm_up_model tests (CPU pinning off)."""
    runner = SimpleNamespace(
        capture_model=(lambda: None) if capture_model is None else capture_model,
        _megakernel=megakernel,
    )
    if register_kv_connector_caches is not None:
        runner.register_kv_connector_caches = register_kv_connector_caches
    return SimpleNamespace(
        model_runner=runner,
        compilation_config=SimpleNamespace(compilation_time=0.0),
        vllm_config=SimpleNamespace(
            additional_config={} if additional_config is None else additional_config
        ),
        **worker_attrs,
    )


def _worker_with_late_interaction_entries():
    """A worker whose runner holds one query in each late-interaction cache."""
    runner = TPUModelRunner.__new__(TPUModelRunner)
    runner.late_interaction_runner = LateInteractionRunner(enable_flash=False)
    late = runner.late_interaction_runner
    late._query_cache["query"] = torch.zeros(1)
    late._query_uses["query"] = 1
    late._doc_query_keys["doc"] = "query"
    worker = TPUWorker.__new__(TPUWorker)
    worker.model_runner = runner
    return worker, runner, late


def _ep_dp_worker(monkeypatch, dp_size, expert_parallel, local, peer):
    """Build a TPUWorker whose MIN reduce across DP engines returns at most peer."""
    budget = utils.HbmBudget(total_limit=0, total_used=0, cap=0, available=local)
    monkeypatch.setattr(utils, "compute_hbm_budget", lambda *_: budget)
    monkeypatch.setenv("TORCH_TPU_DP_SIZE", str(dp_size))
    cpu_group = object()
    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_dp_group",
        lambda: SimpleNamespace(cpu_group=cpu_group),
    )

    def all_reduce(t, op, group):
        assert (op, group) == (torch.distributed.ReduceOp.MIN, cpu_group)
        t.clamp_(max=peer)

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    worker = TPUWorker.__new__(TPUWorker)
    worker.local_rank = 0
    worker.cache_config = SimpleNamespace(
        kv_cache_memory_bytes=None,
        resolved_gpu_memory_utilization=0.9,
        num_gpu_blocks_override=None,
    )
    worker.parallel_config = SimpleNamespace(
        data_parallel_size=1, enable_expert_parallel=expert_parallel
    )
    worker.vllm_config = SimpleNamespace(kv_transfer_config=None)
    worker.devices = []
    worker.model_runner = MagicMock(is_pooling_model=False, model_adapter=None)
    # No KV connector, no LoRA and no buffered hand-off, so nothing is reserved.
    worker.model_runner.post_profile_hbm_reserves.return_value = utils.HbmReserves(
        kv_connector=0,
        lora_slot_write=0,
        pp_handoff=0,
        routed_experts=0,
    )
    return worker


def test_determine_available_memory_reserves_the_megakernel(monkeypatch):
    """The megakernel's compiled steps and bind buffers are allocated at
    capture_model, after profile_run, so the KV cache leaves room for them."""
    worker = _ep_dp_worker(
        monkeypatch, dp_size=1, expert_parallel=False, local=7 * utils.GBYTES, peer=0
    )
    worker.model_runner.post_profile_hbm_reserves.return_value = utils.HbmReserves(
        kv_connector=0,
        lora_slot_write=0,
        pp_handoff=0,
        routed_experts=0,
        megakernel=utils.GBYTES,
    )

    assert worker.determine_available_memory() == 6 * utils.GBYTES


def _world(monkeypatch, world_size, peer_pinned=1):
    """Initialized model parallelism with a world group of `world_size` ranks
    whose MIN reduce returns at most `peer_pinned`. Returns the groups reduced."""
    world = SimpleNamespace(world_size=world_size, cpu_group="world")
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(
        "vllm_torchtpu.worker.tpu_worker.model_parallel_is_initialized", lambda: True
    )
    monkeypatch.setattr(
        "vllm_torchtpu.worker.tpu_worker.get_world_group", lambda: world
    )
    reduced = []

    def all_reduce(t, op, group):
        assert op == torch.distributed.ReduceOp.MIN
        reduced.append(group)
        t.clamp_(max=peer_pinned)

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    return reduced


def _pinned_worker():
    worker = TPUWorker.__new__(TPUWorker)
    worker.cache_config = SimpleNamespace(num_gpu_blocks_override=49965)
    return worker


@pytest.mark.parametrize("with_megakernel", [False, True])
def test_warmup_calls_the_megakernel_on_warmup_done_after_capture_model(
    with_megakernel,
):
    """The megakernel's post-warmup hook runs once, after capture_model (the
    stock precompile and the draft warmups)."""
    events = []
    worker = _warmup_worker(
        capture_model=lambda: events.append("capture"),
        megakernel=(
            SimpleNamespace(on_warmup_done=lambda r: events.append(("done", r)))
            if with_megakernel
            else None
        ),
    )
    runner = worker.model_runner
    with (
        patch("vllm_torchtpu.worker.tpu_worker.freeze_gc_heap"),
        patch("vllm_torchtpu.worker.tpu_worker._drop_traced_module_refs"),
        patch("vllm_torchtpu.worker.tpu_worker.maybe_attach_gc_debug_callback"),
    ):
        TPUWorker.compile_or_warm_up_model(worker)
    assert events == (["capture", ("done", runner)] if with_megakernel else ["capture"])


_original_engine_run = EngineCoreProc.run_engine_core


_PARENT_MARKER = "parent_process_only"


def _check_engine_patches():
    from vllm.v1.core import kv_cache_utils
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine import core

    assert _PARENT_MARKER not in patch_registry._applied
    expected = {p.target for p in patch_registry.PATCHES if "engine_core" in p.stages}
    assert expected <= patch_registry._applied
    assert (
        core.resolve_kv_cache_block_sizes is kv_cache_utils.resolve_kv_cache_block_sizes
    )
    assert Scheduler._mamba_block_aligned_split._tpu_scheduler_block_size_patch
    assert EngineCoreProc.run_engine_core is plugin._run_engine_core_with_tpu_patches
    assert EngineCoreProc._tpu_original_run_engine_core is _original_engine_run
    wrapper = Scheduler.__init__
    patch_registry.apply("engine_core")
    assert Scheduler.__init__ is wrapper


def _engine_init(self, connection, *, engine_index, vllm_config):
    _check_engine_patches()
    assert engine_index == 0
    connection.send(("engine_core", os.getpid()))
    connection.close()
    raise SystemExit(0)


def _worker_entry(connection):
    from vllm.config.compilation import CompilationConfig

    from vllm_torchtpu.worker.tpu_worker import TPUWorker, WorkerBase

    assert _PARENT_MARKER not in patch_registry._applied
    assert not any(
        "worker_init" in p.stages and p.target in patch_registry._applied
        for p in patch_registry.PATCHES
    )

    def before_worker_base(self, **kwargs):
        _check_engine_patches()
        assert (
            "vllm_torchtpu:_patch_vllm_disable_compile_ranges"
            in patch_registry._applied
        )
        assert CompilationConfig.get_compile_ranges(None) == []
        wrapper = CompilationConfig.get_compile_ranges
        patch_registry.apply("worker_init")
        assert CompilationConfig.get_compile_ranges is wrapper
        connection.send(("worker_init", os.getpid()))
        connection.close()
        raise SystemExit(0)

    with patch.object(WorkerBase, "__init__", before_worker_base):
        TPUWorker(
            vllm_config=None,
            local_rank=0,
            rank=0,
            distributed_init_method="tcp://127.0.0.1:29500",
        )


if __name__ == "__mp_main__":
    # The constructor is the boundary preceding executor and TPU initialization.
    EngineCoreProc.__init__ = _engine_init


def _run_spawn_probes():
    patch_registry.apply("platform_activation")
    patch_registry._applied.add(_PARENT_MARKER)
    context = multiprocessing.get_context("spawn")
    processes = []
    connections = []
    try:
        for stage, target in (
            ("engine_core", EngineCoreProc.run_engine_core),
            ("worker_init", _worker_entry),
        ):
            parent, child = context.Pipe(duplex=False)
            kwargs = {}
            if stage == "engine_core":
                kwargs["vllm_config"] = SimpleNamespace(
                    model_config=None, parallel_config=ParallelConfig(numa_bind=False)
                )
            process = context.Process(target=target, args=(child,), kwargs=kwargs)
            process.start()
            child.close()
            processes.append(process)
            connections.append((stage, parent))
        for process, (stage, parent) in zip(processes, connections):
            assert parent.poll(60), f"{stage} did not reach its entrypoint"
            actual_stage, pid = parent.recv()
            assert actual_stage == stage and pid != os.getpid()
            process.join(10)
            assert process.exitcode == 0, (stage, process.exitcode)
            print(f"PASS: spawned {stage} applied real patches", flush=True)
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(5)
        for _, connection in connections:
            connection.close()


if __name__ == "__main__":
    _run_spawn_probes()
