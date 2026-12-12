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
"""Tests for TPUWorker"""

import multiprocessing
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config import ParallelConfig
from vllm.v1.engine.core import EngineCoreProc

import vllm_torchtpu as plugin
from vllm_torchtpu import patch_registry, utils
from vllm_torchtpu.worker import tpu_worker as tpu_worker_module
from vllm_torchtpu.worker.tpu_worker import (
    TPUWorker,
    _configure_tpu_process_env,
    _hbm_stage_label,
    _log_hbm_after_warm_up,
)


def test_configure_tpu_process_env_sets_world_size_only_for_multiple_ranks(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "8")

    _configure_tpu_process_env(rank=0, local_rank=0, world_size=1, local_world_size=1)

    assert os.environ["RANK"] == "0"
    assert os.environ["LOCAL_RANK"] == "0"
    assert os.environ["LOCAL_WORLD_SIZE"] == "1"
    assert "WORLD_SIZE" not in os.environ

    _configure_tpu_process_env(rank=1, local_rank=1, world_size=8, local_world_size=8)

    assert os.environ["RANK"] == "1"
    assert os.environ["LOCAL_RANK"] == "1"
    assert os.environ["LOCAL_WORLD_SIZE"] == "8"
    assert os.environ["WORLD_SIZE"] == "8"


def _make_vllm_config(profiler_torch_dir=None):
    """Build a minimal mock VllmConfig for TPUWorker.__init__."""
    cfg = MagicMock()
    cfg.model_config.dtype = torch.bfloat16
    cfg.cache_config.cache_dtype = "auto"
    cfg.parallel_config.pipeline_parallel_size = 1
    cfg.compilation_config.compile_ranges_endpoints = []
    cfg.profiler_config.torch_profiler_dir = profiler_torch_dir
    cfg.additional_config = {}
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


class TestProfilerDir:
    """Verify profiler_config.torch_profiler_dir logic."""

    def test_uses_profiler_config_when_set(self):
        """profiler_config.torch_profiler_dir is used when set."""
        cfg = _make_vllm_config(profiler_torch_dir="/config/profiler/dir")
        worker = _build_worker(cfg)
        assert worker.profile_dir == "/config/profiler/dir"

    def test_every_rank_captures(self):
        """A worker only sees its own chips, so all ranks must capture."""
        cfg = _make_vllm_config(profiler_torch_dir="/config/profiler/dir")
        worker = _build_worker(cfg, rank=3)
        assert worker.profile_dir == "/config/profiler/dir"

    def test_no_profiler_when_not_set(self):
        """profile_dir is None when config is not set."""
        cfg = _make_vllm_config(profiler_torch_dir=None)
        worker = _build_worker(cfg)
        assert worker.profile_dir is None


class TestProfileDispatchesToPhasedProfiler:
    """USE_PHASED_PROFILER makes profile() arm/disarm TPUModelRunner's phase
    profiler instead of opening a worker-owned profiler context."""

    def test_start_arms_the_model_runners_phased_profiler(self, monkeypatch):
        monkeypatch.setenv("USE_PHASED_PROFILER", "true")
        cfg = _make_vllm_config(profiler_torch_dir="/config/profiler/dir")
        worker = _build_worker(cfg)
        worker.model_runner = MagicMock()

        worker.profile(is_start=True)

        worker.model_runner.start_phased_profiling.assert_called_once_with(
            None, profiler_kwargs=None
        )
        worker.model_runner.stop_phased_profiling.assert_not_called()
        assert worker.profile_context is None

    def test_start_forwards_the_profile_prefix(self, monkeypatch):
        """The prefix must not be dropped just because this is a phased run."""
        monkeypatch.setenv("USE_PHASED_PROFILER", "true")
        cfg = _make_vllm_config(profiler_torch_dir="/config/profiler/dir")
        worker = _build_worker(cfg)
        worker.model_runner = MagicMock()

        worker.profile(is_start=True, profile_prefix="decode")

        worker.model_runner.start_phased_profiling.assert_called_once_with(
            "decode", profiler_kwargs=None
        )

    def test_start_forwards_profiler_kwargs(self, monkeypatch):
        """profiler_kwargs must be forwarded to start_phased_profiling."""
        monkeypatch.setenv("USE_PHASED_PROFILER", "true")
        cfg = _make_vllm_config(profiler_torch_dir="/config/profiler/dir")
        worker = _build_worker(cfg)
        worker.model_runner = MagicMock()
        kwargs = {"host_tracer_level": 2}

        worker.profile(is_start=True, profile_prefix="decode", profiler_kwargs=kwargs)

        worker.model_runner.start_phased_profiling.assert_called_once_with(
            "decode", profiler_kwargs=kwargs
        )

    def test_stop_disarms_the_model_runners_phased_profiler(self, monkeypatch):
        monkeypatch.setenv("USE_PHASED_PROFILER", "true")
        cfg = _make_vllm_config(profiler_torch_dir="/config/profiler/dir")
        worker = _build_worker(cfg)
        worker.model_runner = MagicMock()

        worker.profile(is_start=False)

        worker.model_runner.stop_phased_profiling.assert_called_once_with()
        worker.model_runner.start_phased_profiling.assert_not_called()


class TestProfileCaptureAndMerge:
    """Standard torch_profiler_dir flow: per-rank capture, merged run dir."""

    @staticmethod
    def _make_worker(profile_dir, rank, world_size):
        cfg = _make_vllm_config(profiler_torch_dir=str(profile_dir))
        worker = _build_worker(cfg, rank=rank)
        # init_device() normally derives these from the TPU rank binding.
        worker.profile_rank = rank
        worker.profile_world_size = world_size
        return worker

    @staticmethod
    def _stage_capture(worker, filename, content):
        """Stand in for the xprof trace handler writing on profiler exit."""
        ts_dir = Path(worker.profile_capture_dir) / "plugins" / "profile" / "pt_ts"
        ts_dir.mkdir(parents=True)
        (ts_dir / filename).write_text(content)

    def _run_profile_cycle(self, workers, filename="t1v-n-host-w-0.xplane.pb"):
        """Drive one start/stop cycle on every rank; return their run ts."""
        with patch("vllm_torchtpu.worker.tpu_worker.torch.profiler"):
            for worker in workers:
                worker.profile(is_start=True)
            canonical_ts = [w.profile_canonical_ts for w in workers]
            for worker in workers:
                self._stage_capture(worker, filename, f"rank_{worker.profile_rank}")
            for worker in workers:
                worker.profile(is_start=False)
        return canonical_ts

    def test_single_rank_capture_is_merged_into_run_dir(self, tmp_path):
        worker = self._make_worker(tmp_path, rank=0, world_size=1)

        with patch("vllm_torchtpu.worker.tpu_worker.torch.profiler"):
            worker.profile(is_start=True)
            capture_dir = Path(worker.profile_capture_dir)
            canonical_ts = worker.profile_canonical_ts
            assert capture_dir == tmp_path / "rank_0"
            self._stage_capture(worker, "t1v-n-host-w-0.xplane.pb", "trace")
            worker.profile(is_start=False)

        dst = tmp_path / "plugins" / "profile" / canonical_ts
        assert (dst / "t1v-n-host-w-0.xplane.pb").read_text() == "trace"
        assert not (capture_dir / "plugins").exists()
        # The marker is dropped once the run it describes is merged.
        assert not list(tmp_path.glob(".canonical_ts_*"))

    def test_all_ranks_merge_into_one_run_dir(self, tmp_path):
        workers = [
            self._make_worker(tmp_path, rank=rank, world_size=4) for rank in range(4)
        ]

        canonical_ts = set(self._run_profile_cycle(workers))

        # Every rank agreed on rank 0's run directory...
        assert len(canonical_ts) == 1
        dst = tmp_path / "plugins" / "profile" / canonical_ts.pop()
        # ...and same-named per-host xplane files did not collide.
        for rank in range(4):
            assert (dst / f"rank{rank}_t1v-n-host-w-0.xplane.pb").read_text() == (
                f"rank_{rank}"
            )

    def test_back_to_back_runs_get_separate_run_dirs(self, tmp_path):
        workers = [
            self._make_worker(tmp_path, rank=rank, world_size=2) for rank in range(2)
        ]

        first_ts = self._run_profile_cycle(workers, filename="first.xplane.pb")[0]
        # The second cycle must not reuse the first cycle's marker; force a
        # distinct timestamp so the two runs are distinguishable.
        with patch("vllm_torchtpu.profiler_trace.datetime") as mock_dt:
            mock_dt.datetime.now.return_value.strftime.return_value = (
                "2026_05_06_04_47_36"
            )
            second_ts = self._run_profile_cycle(workers, filename="second.xplane.pb")

        assert second_ts == ["2026_05_06_04_47_36"] * 2
        assert second_ts[0] != first_ts
        profiles = tmp_path / "plugins" / "profile"
        assert (profiles / first_ts / "rank0_first.xplane.pb").exists()
        assert (profiles / second_ts[0] / "rank1_second.xplane.pb").exists()

    def test_profile_prefix_scopes_the_run_dir(self, tmp_path):
        worker = self._make_worker(tmp_path, rank=0, world_size=1)

        with patch("vllm_torchtpu.worker.tpu_worker.torch.profiler"):
            worker.profile(is_start=True, profile_prefix="decode")
            canonical_ts = worker.profile_canonical_ts
            assert Path(worker.profile_capture_dir) == (tmp_path / "decode" / "rank_0")
            self._stage_capture(worker, "t1v-n-host-w-0.xplane.pb", "trace")
            # The merge follows the run the capture was started under, so a
            # stop that forgets the prefix still lands in the right place.
            worker.profile(is_start=False)

        dst = tmp_path / "decode" / "plugins" / "profile" / canonical_ts
        assert (dst / "t1v-n-host-w-0.xplane.pb").read_text() == "trace"

    def test_stop_without_start_is_a_noop(self, tmp_path):
        worker = self._make_worker(tmp_path, rank=0, world_size=1)

        with patch("vllm_torchtpu.worker.tpu_worker.torch.profiler"):
            worker.profile(is_start=False)

        assert not list(tmp_path.iterdir())


def test_initialize_from_config_updates_num_gpu_blocks():
    worker = TPUWorker.__new__(TPUWorker)
    worker.cache_config = MagicMock(num_gpu_blocks=None)
    worker.vllm_config = MagicMock()
    worker.model_runner = MagicMock()
    kv_cache_config = MagicMock(num_blocks=2048)

    with patch("vllm_torchtpu.worker.tpu_worker.ensure_kv_transfer_initialized"):
        worker.initialize_from_config(kv_cache_config)

    assert worker.cache_config.num_gpu_blocks == 2048
    worker.model_runner.initialize_kv_cache.assert_called_once_with(kv_cache_config)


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
    worker.cache_config = SimpleNamespace(
        kv_cache_memory_bytes=None, gpu_memory_utilization=0.9
    )
    worker.parallel_config = SimpleNamespace(
        data_parallel_size=1, enable_expert_parallel=expert_parallel
    )
    worker.vllm_config = SimpleNamespace(kv_transfer_config=None)
    worker.devices = []
    worker.model_runner = MagicMock(is_pooling_model=False)
    # No buffered pipeline hand-off, so no buffers are reserved for it.
    worker.model_runner.pp_handoff_hbm_reserve_bytes.return_value = 0
    return worker


@pytest.mark.parametrize(
    "dp_size, expert_parallel, coupled",
    [(2, True, True), (1, True, False), (2, False, False)],
)
def test_determine_available_memory_is_min_across_ep_dp(
    monkeypatch, dp_size, expert_parallel, coupled
):
    """EP-coupled DP engines bake their KV extent into the compiled programs,
    so they must all size the cache from the smallest per-engine budget."""
    local, peer = 7 * utils.GBYTES, 6 * utils.GBYTES
    worker = _ep_dp_worker(monkeypatch, dp_size, expert_parallel, local, peer)

    assert worker.determine_available_memory() == (peer if coupled else local)


def test_determine_available_memory_fails_on_every_ep_dp_engine(monkeypatch):
    """An engine whose own budget fits still fails when a coupled peer's does not."""
    worker = _ep_dp_worker(
        monkeypatch, dp_size=2, expert_parallel=True, local=utils.GBYTES, peer=0
    )

    with pytest.raises(ValueError, match="gpu-memory-utilization"):
        worker.determine_available_memory()


@patch("vllm_torchtpu.worker.tpu_worker.get_pp_group")
@patch("vllm_torchtpu.worker.tpu_worker.get_tensor_model_parallel_rank", return_value=3)
@patch("vllm_torchtpu.worker.tpu_worker.get_kv_transfer_group")
@patch("vllm_torchtpu.worker.tpu_worker.has_kv_transfer_group", return_value=True)
def test_kv_connector_handshake_metadata_uses_pp_tp_rank_key(
    _has_group, get_group, _get_tp_rank, get_pp_group
):
    metadata = object()
    get_group.return_value.get_handshake_metadata.return_value = metadata
    get_pp_group.return_value.rank_in_group = 2
    worker = TPUWorker.__new__(TPUWorker)

    assert worker.get_kv_connector_handshake_metadata() == {(2, 3): metadata}


def test_model_load_stage_precedes_runner(monkeypatch):
    events = []
    config = object()
    monkeypatch.setattr(
        patch_registry, "apply", lambda stage, **kwargs: events.append((stage, kwargs))
    )
    worker = SimpleNamespace(
        model_config=config,
        model_runner=SimpleNamespace(load_model=lambda: events.append("load")),
    )
    TPUWorker.load_model(worker)
    assert events == [("model_load", {"model_config": config}), "load"]


@pytest.mark.parametrize("managed_by_vllm, runtime_threads", [(True, 1), (False, 2)])
def test_warmup_restores_runtime_threads_without_overriding_user_choice(
    monkeypatch, managed_by_vllm, runtime_threads
):
    from vllm.utils.torch_utils import OMP_NUM_THREADS_SET_BY_VLLM

    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    if managed_by_vllm:
        monkeypatch.setenv(OMP_NUM_THREADS_SET_BY_VLLM, "1")
    else:
        monkeypatch.delenv(OMP_NUM_THREADS_SET_BY_VLLM, raising=False)

    warmup_threads = []

    def capture_model():
        warmup_threads.append(torch.get_num_threads())

    worker = SimpleNamespace(
        model_runner=SimpleNamespace(capture_model=capture_model),
        compilation_config=SimpleNamespace(compilation_time=0.0),
        devices=[],
        rank=0,
        profile_rank=0,
    )
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        with (
            patch(
                "vllm_torchtpu.worker.tpu_worker.CacheArtifactManager.clear"
            ) as clear_cache,
            patch(
                "vllm_torchtpu.worker.tpu_worker._drop_traced_module_refs"
            ) as drop_refs,
            patch("vllm_torchtpu.worker.tpu_worker.freeze_gc_heap") as freeze,
            patch(
                "vllm_torchtpu.worker.tpu_worker.maybe_attach_gc_debug_callback"
            ) as gc_debug,
            patch(
                "vllm_torchtpu.worker.tpu_worker._release_free_host_heap"
            ) as release_heap,
        ):
            result = TPUWorker.compile_or_warm_up_model(worker)
        clear_cache.assert_called_once_with()
        drop_refs.assert_called_once_with()
        freeze.assert_called_once_with()
        gc_debug.assert_called_once_with()
        release_heap.assert_called_once_with()
        assert warmup_threads == [2]
        assert torch.get_num_threads() == runtime_threads
        assert result.language_model == worker.compilation_config.compilation_time
        assert result.encoder == 0.0
    finally:
        torch.set_num_threads(previous_threads)


def test_warmup_drops_traced_module_refs_before_freezing_heap():
    calls = []
    worker = SimpleNamespace(
        model_runner=SimpleNamespace(capture_model=lambda: None),
        compilation_config=SimpleNamespace(compilation_time=0.0),
        devices=[],
        rank=0,
        profile_rank=0,
    )
    with (
        patch("vllm_torchtpu.worker.tpu_worker.set_torch_threads_for_runtime"),
        patch(
            "vllm_torchtpu.worker.tpu_worker.CacheArtifactManager.clear",
            side_effect=lambda: calls.append("clear"),
        ),
        patch(
            "vllm_torchtpu.worker.tpu_worker._drop_traced_module_refs",
            side_effect=lambda: calls.append("drop"),
        ),
        patch(
            "vllm_torchtpu.worker.tpu_worker.freeze_gc_heap",
            side_effect=lambda: calls.append("freeze"),
        ),
        patch("vllm_torchtpu.worker.tpu_worker.maybe_attach_gc_debug_callback"),
        patch(
            "vllm_torchtpu.worker.tpu_worker._release_free_host_heap",
            side_effect=lambda: calls.append("release"),
        ),
    ):
        TPUWorker.compile_or_warm_up_model(worker)
    assert calls == ["clear", "drop", "freeze", "release"]


def test_load_model_releases_free_host_heap():
    worker = SimpleNamespace(
        model_config=SimpleNamespace(),
        model_runner=SimpleNamespace(load_model=MagicMock()),
    )
    with (
        patch("vllm_torchtpu.patch_registry.apply"),
        patch(
            "vllm_torchtpu.worker.tpu_worker._release_free_host_heap"
        ) as release_heap,
    ):
        TPUWorker.load_model(worker)
    worker.model_runner.load_model.assert_called_once_with()
    release_heap.assert_called_once_with()


def test_real_patch_entrypoints_in_spawned_processes():
    import subprocess
    import sys

    probe = Path(__file__).resolve()
    source = probe.parents[2] / "src"
    pythonpath = os.pathsep.join(
        filter(None, [str(source), os.environ.get("PYTHONPATH")])
    )
    env = dict(os.environ, PYTHONPATH=pythonpath, JAX_PLATFORMS="tpu")
    result = subprocess.run(
        [sys.executable, str(probe)],
        env=env,
        capture_output=True,
        text=True,
        timeout=150,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS: spawned engine_core applied real patches" in result.stdout
    assert "PASS: spawned worker_init applied real patches" in result.stdout


_original_engine_run = EngineCoreProc.run_engine_core
_PARENT_MARKER = "parent_process_only"


def _check_engine_patches(stage="engine_core"):
    """The engine_core patches `stage` applies in this process. A worker gets
    only those that also run at worker_init; engine-core-only patches (e.g.
    the prompt token array) patch nothing a worker uses."""
    from vllm.v1.core import kv_cache_utils
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine import core

    assert _PARENT_MARKER not in patch_registry._applied
    expected = {
        p.target
        for p in patch_registry.PATCHES
        if "engine_core" in p.stages and stage in p.stages
    }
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
        _check_engine_patches("worker_init")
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
                    parallel_config=ParallelConfig(numa_bind=False)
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


def test_log_hbm_after_warm_up_logs_in_use_free_and_limit_per_device(monkeypatch):
    gib = utils.GBYTES
    info = {"tpu:0": (2 * gib, 96 * gib), "tpu:1": (gib // 2, 96 * gib)}
    monkeypatch.setattr(
        tpu_worker_module.torch.accelerator,
        "get_memory_info",
        lambda device: info[device],
    )
    monkeypatch.setattr(tpu_worker_module, "_optional_memory_fields", lambda device: [])
    log = MagicMock()
    monkeypatch.setattr(tpu_worker_module, "logger", log)

    _log_hbm_after_warm_up(["tpu:0", "tpu:1"], rank=7, label="pp=7/8 | tpu_rank=7")

    assert log.warning.call_count == 0
    lines = [c.args[0] % c.args[1:] for c in log.info.call_args_list]
    assert lines == [
        (
            "HBM after warm-up | rank=7 | pp=7/8 | tpu_rank=7 | device=tpu:0 | "
            "in_use=94.000 GiB | free=2.000 GiB | limit=96.000 GiB"
        ),
        (
            "HBM after warm-up | rank=7 | pp=7/8 | tpu_rank=7 | device=tpu:1 | "
            "in_use=95.500 GiB | free=0.500 GiB | limit=96.000 GiB"
        ),
    ]


def test_log_hbm_after_warm_up_adds_the_allocator_fields_the_runtime_reports(
    monkeypatch,
):
    gib = utils.GBYTES
    monkeypatch.setattr(
        tpu_worker_module.torch.accelerator,
        "get_memory_info",
        lambda device: (gib, 96 * gib),
    )
    monkeypatch.setattr(
        tpu_worker_module,
        "_optional_memory_fields",
        lambda device: [
            ("memory_reserved", 9 * gib),
            ("max_memory_allocated", 97 * gib // 2),
        ],
    )
    log = MagicMock()
    monkeypatch.setattr(tpu_worker_module, "logger", log)

    _log_hbm_after_warm_up(["tpu"], rank=0, label="pp=0/8 | tpu_rank=0")

    line = log.info.call_args.args[0] % log.info.call_args.args[1:]
    assert line.endswith(
        "| limit=96.000 GiB | memory_reserved=9.000 GiB | "
        "max_memory_allocated=48.500 GiB"
    )


def test_optional_memory_fields_skips_what_the_runtime_lacks_or_refuses(
    monkeypatch,
):
    gib = utils.GBYTES
    accel = tpu_worker_module.torch.accelerator
    for name in tpu_worker_module._HBM_OPTIONAL_FIELDS:
        monkeypatch.delattr(accel, name, raising=False)
    monkeypatch.setattr(accel, "memory_reserved", lambda device: 2 * gib, raising=False)

    def refuse(device):
        raise RuntimeError("not supported on this backend")

    monkeypatch.setattr(accel, "max_memory_reserved", refuse, raising=False)

    assert tpu_worker_module._optional_memory_fields("tpu") == [
        ("memory_reserved", 2 * gib)
    ]


def test_log_hbm_after_warm_up_warns_and_continues_when_info_is_unavailable(
    monkeypatch,
):
    gib = utils.GBYTES

    def get_memory_info(device):
        if device == "tpu:0":
            raise RuntimeError("no memory info")
        return (gib, 96 * gib)

    monkeypatch.setattr(
        tpu_worker_module.torch.accelerator, "get_memory_info", get_memory_info
    )
    monkeypatch.setattr(tpu_worker_module, "_optional_memory_fields", lambda device: [])
    log = MagicMock()
    monkeypatch.setattr(tpu_worker_module, "logger", log)

    _log_hbm_after_warm_up(["tpu:0", "tpu:1"], rank=0, label="pp=?")

    assert log.warning.call_count == 1
    assert "memory info unavailable" in log.warning.call_args.args[0]
    assert log.info.call_count == 1
    assert log.info.call_args.args[3] == "tpu:1"


def test_hbm_stage_label_reads_the_pp_group(monkeypatch):
    monkeypatch.setattr(
        tpu_worker_module,
        "get_pp_group",
        lambda: SimpleNamespace(rank_in_group=7, world_size=8),
    )
    assert _hbm_stage_label(23) == "pp=7/8 | tpu_rank=23"

    def no_group():
        raise AssertionError("pipeline model parallel group is not initialized")

    monkeypatch.setattr(tpu_worker_module, "get_pp_group", no_group)
    assert _hbm_stage_label(None) == "pp=? | tpu_rank=None"


def test_compile_or_warm_up_model_logs_hbm_as_its_last_step(monkeypatch):
    order = []
    worker = TPUWorker.__new__(TPUWorker)
    worker.devices = ["tpu"]
    worker.rank = 3
    worker.profile_rank = 11
    worker.speculative_config = None
    worker.model_runner = SimpleNamespace(capture_model=lambda: order.append("capture"))
    worker.compilation_config = SimpleNamespace(compilation_time=0.0)
    monkeypatch.setattr(
        tpu_worker_module, "set_torch_threads_for_runtime", lambda: None
    )
    monkeypatch.setattr(
        tpu_worker_module, "maybe_attach_gc_debug_callback", lambda: None
    )
    monkeypatch.setattr(
        tpu_worker_module, "freeze_gc_heap", lambda: order.append("freeze")
    )
    monkeypatch.setattr(
        tpu_worker_module, "_release_free_host_heap", lambda: order.append("release")
    )
    monkeypatch.setattr(
        tpu_worker_module,
        "get_pp_group",
        lambda: SimpleNamespace(rank_in_group=3, world_size=8),
    )
    monkeypatch.setattr(
        tpu_worker_module,
        "_log_hbm_after_warm_up",
        lambda devices, rank, label: order.append(("hbm", tuple(devices), rank, label)),
    )

    worker.compile_or_warm_up_model()

    assert order == [
        "capture",
        "freeze",
        "release",
        ("hbm", ("tpu",), 3, "pp=3/8 | tpu_rank=11"),
    ]


if __name__ == "__main__":
    _run_spawn_probes()
