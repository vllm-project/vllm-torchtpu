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

import gc
import multiprocessing
import os
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, create_autospec, patch

import pytest
import torch
from functorch.compile import make_boxed_func
from torch._dynamo.backends.common import aot_autograd
from torch._dynamo.utils import counters as dynamo_counters
from vllm.config import ParallelConfig
from vllm.v1.engine.core import EngineCoreProc
from vllm.v1.pool.late_interaction_runner import LateInteractionRunner

import vllm_torchtpu as plugin
from vllm_torchtpu import patch_registry, utils
from vllm_torchtpu.runner.routed_experts import RoutedExpertsCapture
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.worker.tpu_worker import (
    TPUWorker,
    _configure_tpu_process_env,
    _drop_traced_module_refs,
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

    def test_stop_frees_capture_results_left_in_cycles(self, tmp_path):
        """Stopping collects, so a capture's cyclic garbage does not wait for
        the next full collection."""
        worker = self._make_worker(tmp_path, rank=0, world_size=1)
        results_refs = []

        class _Results:
            pass

        def exit_leaving_a_cycle(*args):
            results = _Results()
            results.self_ref = results
            results_refs.append(weakref.ref(results))

        # With automatic collection off, only an explicit collection can free
        # the cycle; assert before turning it back on.
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            with patch("vllm_torchtpu.worker.tpu_worker.torch.profiler") as profiler:
                profiler.profile.return_value.__exit__.side_effect = (
                    exit_leaving_a_cycle
                )
                worker.profile(is_start=True)
                self._stage_capture(worker, "t1v-n-host-w-0.xplane.pb", "trace")
                worker.profile(is_start=False)

            assert len(results_refs) == 1
            assert results_refs[0]() is None
        finally:
            if gc_was_enabled:
                gc.enable()


def test_drop_traced_module_refs_frees_compile_time_graphs(monkeypatch):
    """aot_autograd's convenience methods keep the traced graph alive; dropping
    only those three attributes frees it while preserving other attributes."""
    monkeypatch.setitem(dynamo_counters["aot_autograd"], "ok", 0)

    class _Affine(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.randn(4, 4), requires_grad=False)

        def forward(self, x):
            return (x @ self.w + 1,)

    graph = torch.fx.symbolic_trace(_Affine())
    graph_ref = weakref.ref(graph)
    x = torch.randn(2, 4)
    with torch.no_grad():
        compiled = aot_autograd(fw_compiler=lambda gm, _: make_boxed_func(gm.forward))(
            graph, [x]
        )
    assert dynamo_counters["aot_autograd"]["ok"] > 0
    expected = compiled(x)[0]
    del graph
    gc.collect()
    # Nothing but aot_autograd's convenience methods holds the graph now.
    assert graph_ref() is not None

    # Unrelated nn.Module-holding attributes on the compiled forwards and
    # matching attribute names on non-aot_module_simplified functions must stay.
    unrelated = torch.nn.Linear(2, 2)
    compiled.extra_module = unrelated
    compiled.extra_method = unrelated.forward
    compiled.__wrapped__.extra_method = unrelated.forward

    def _decoy() -> None:
        return None

    for attr in ("zero_grad", "named_parameters", "named_buffers"):
        _decoy.__dict__[attr] = getattr(unrelated, attr)

    _drop_traced_module_refs()
    gc.collect()

    assert graph_ref() is None
    for fn in (compiled, compiled.__wrapped__):
        for attr in ("zero_grad", "named_parameters", "named_buffers"):
            assert attr not in fn.__dict__
    for attr in ("zero_grad", "named_parameters", "named_buffers"):
        assert _decoy.__dict__[attr] == getattr(unrelated, attr)
    assert compiled.extra_module is unrelated
    assert compiled.extra_method == unrelated.forward
    assert compiled.__wrapped__.extra_method == unrelated.forward
    assert torch.equal(compiled(x)[0], expected)


def test_drop_traced_module_refs_skips_heap_scan_without_aot_compiles(monkeypatch):
    """Skip gc.get_objects() when no fresh aot_autograd compiles ran."""
    monkeypatch.setitem(dynamo_counters["aot_autograd"], "ok", 0)

    with patch("vllm_torchtpu.worker.tpu_worker.gc.get_objects") as get_objects:
        _drop_traced_module_refs()

    get_objects.assert_not_called()


def test_compile_or_warm_up_drops_traced_modules_before_freezing_the_heap():
    """The dropped graphs must still be collectable when the heap is frozen."""
    worker = SimpleNamespace(
        model_runner=SimpleNamespace(capture_model=lambda: None),
        compilation_config=SimpleNamespace(compilation_time=0.0),
    )
    calls = []

    with (
        patch(
            "vllm_torchtpu.worker.tpu_worker._drop_traced_module_refs",
            side_effect=lambda: calls.append("drop"),
        ),
        patch(
            "vllm_torchtpu.worker.tpu_worker.freeze_gc_heap",
            side_effect=lambda: calls.append("freeze"),
        ),
        patch("vllm_torchtpu.worker.tpu_worker.maybe_attach_gc_debug_callback"),
    ):
        TPUWorker.compile_or_warm_up_model(worker)

    assert calls == ["drop", "freeze"]


def test_reset_encoder_cache_delegates_to_model_runner():
    worker = TPUWorker.__new__(TPUWorker)
    worker.model_runner = MagicMock()

    worker.reset_encoder_cache()

    worker.model_runner.reset_encoder_cache.assert_called_once_with()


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


def test_reset_encoder_cache_clears_the_runner_caches():
    worker, runner, late = _worker_with_late_interaction_entries()
    runner.encoder_cache = {"mm_hash": torch.zeros(1)}

    worker.reset_encoder_cache()

    assert runner.encoder_cache == {}
    assert (late._query_cache, late._query_uses, late._doc_query_keys) == ({}, {}, {})


def test_reset_mm_cache_clears_the_runner_caches():
    # WorkerBase.reset_mm_cache finds the runner method by name and skips it
    # silently when it is missing, so call through the worker.
    worker, runner, late = _worker_with_late_interaction_entries()
    runner.mm_budget = MagicMock()

    worker.reset_mm_cache()

    runner.mm_budget.reset_cache.assert_called_once_with()
    assert (late._query_cache, late._query_uses, late._doc_query_keys) == ({}, {}, {})


def test_release_late_interaction_query_cache_reaches_the_runner():
    # Also found by name in WorkerBase.
    runner = TPUModelRunner.__new__(TPUModelRunner)
    runner.late_interaction_runner = MagicMock()
    worker = TPUWorker.__new__(TPUWorker)
    worker.model_runner = runner

    worker.release_late_interaction_query_cache(["query"])

    runner.late_interaction_runner.release_queries.assert_called_once_with(["query"])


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
        kv_cache_memory_bytes=None,
        resolved_gpu_memory_utilization=0.9,
        num_gpu_blocks_override=None,
    )
    worker.parallel_config = SimpleNamespace(
        data_parallel_size=1, enable_expert_parallel=expert_parallel
    )
    worker.vllm_config = SimpleNamespace(kv_transfer_config=None)
    worker.devices = []
    worker.model_runner = MagicMock(is_pooling_model=False)
    # No KV connector, no LoRA and no buffered hand-off, so nothing is reserved.
    worker.model_runner.post_profile_hbm_reserves.return_value = utils.HbmReserves(
        kv_connector=0, lora_slot_write=0, pp_handoff=0, routed_experts=0
    )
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


def test_determine_available_memory_leaves_room_for_lora_slot_write(monkeypatch):
    """An adapter swap holds HBM only while it runs, so profile_run misses it
    and the KV cache budget must leave it free."""
    worker = _ep_dp_worker(
        monkeypatch,
        dp_size=1,
        expert_parallel=False,
        local=7 * utils.GBYTES,
        peer=7 * utils.GBYTES,
    )
    worker.model_runner.post_profile_hbm_reserves.return_value = utils.HbmReserves(
        kv_connector=0, lora_slot_write=utils.GBYTES, pp_handoff=0, routed_experts=0
    )

    assert worker.determine_available_memory() == 6 * utils.GBYTES


def test_determine_available_memory_reserves_the_pp_hand_off_buffers(monkeypatch):
    """The buffered hand-off allocates its buffers after profile_run, so the KV
    cache leaves room for them."""
    worker = _ep_dp_worker(
        monkeypatch, dp_size=1, expert_parallel=False, local=7 * utils.GBYTES, peer=0
    )
    worker.model_runner.post_profile_hbm_reserves.return_value = utils.HbmReserves(
        kv_connector=0, lora_slot_write=0, pp_handoff=utils.GBYTES, routed_experts=0
    )

    assert worker.determine_available_memory() == 6 * utils.GBYTES


def test_out_of_memory_error_shows_the_lora_reserve(monkeypatch):
    """The used HBM is under the cap and only the LoRA reserve pushes the
    budget below zero, so the error must show the reserve and name the LoRA
    flags that shrink it."""
    worker = _ep_dp_worker(
        monkeypatch, dp_size=1, expert_parallel=False, local=0, peer=0
    )
    budget = utils.HbmBudget(
        total_limit=32 * utils.GBYTES,
        total_used=18 * utils.GBYTES,
        cap=19 * utils.GBYTES,
        available=utils.GBYTES,
    )
    monkeypatch.setattr(utils, "compute_hbm_budget", lambda *_: budget)
    worker.model_runner.post_profile_hbm_reserves.return_value = utils.HbmReserves(
        kv_connector=0,
        lora_slot_write=2 * utils.GBYTES,
        pp_handoff=0,
        routed_experts=0,
    )

    with pytest.raises(ValueError) as error:
        worker.determine_available_memory()

    message = str(error.value)
    assert "total_hbm_used_gb=18.0GiB" in message
    assert "lora_slot_write_hbm_gb=2.0GiB" in message
    assert "pp_handoff_hbm_reserve_gb=0.0GiB" in message
    assert "by 1.0GiB" in message
    assert "--max-loras" in message
    assert "--max-num-seqs" not in message


def test_out_of_memory_error_shows_the_routed_experts_reserve(monkeypatch):
    """Only the routed-experts reserve pushes the budget below zero, so the
    error must show it and the flags that shrink it."""
    worker = _ep_dp_worker(
        monkeypatch, dp_size=1, expert_parallel=False, local=0, peer=0
    )
    budget = utils.HbmBudget(
        total_limit=32 * utils.GBYTES,
        total_used=18 * utils.GBYTES,
        cap=19 * utils.GBYTES,
        available=utils.GBYTES,
    )
    monkeypatch.setattr(utils, "compute_hbm_budget", lambda *_: budget)
    worker.model_runner.post_profile_hbm_reserves.return_value = utils.HbmReserves(
        kv_connector=0,
        lora_slot_write=0,
        pp_handoff=0,
        routed_experts=2 * utils.GBYTES,
    )

    with pytest.raises(ValueError) as error:
        worker.determine_available_memory()

    message = str(error.value)
    assert "routed_experts_hbm_reserve_gb=2.0GiB" in message
    assert "by 1.0GiB" in message
    assert "--max-num-batched-tokens or --max-num-seqs" in message


def test_shutdown_stops_the_routed_experts_connector():
    """Shutdown closes the connector, whose writer thread would otherwise
    outlive the engine. A worker without capture, or one that failed before
    building its runner, also shuts down."""
    capture = create_autospec(RoutedExpertsCapture, instance=True)
    capturing = TPUModelRunner.__new__(TPUModelRunner)
    capturing._routed_experts = capture
    for runner in (capturing, TPUModelRunner.__new__(TPUModelRunner), None):
        worker = TPUWorker.__new__(TPUWorker)
        worker.model_runner = cast(Any, runner)
        worker.shutdown()

    capture.close.assert_called_once_with()


def test_determine_available_memory_profiles_an_unpinned_kv_cache(monkeypatch):
    worker = _ep_dp_worker(
        monkeypatch, dp_size=1, expert_parallel=False, local=utils.GBYTES, peer=0
    )

    assert worker.determine_available_memory() == utils.GBYTES
    worker.model_runner.profile_run.assert_called_once_with(
        worker.model_runner.max_num_tokens
    )


def test_determine_available_memory_skips_profiling_a_pinned_kv_cache(monkeypatch):
    """With num_gpu_blocks_override already set (e.g. --num-gpu-blocks-override),
    vLLM ignores the profiled budget, so no profile run."""
    worker = _ep_dp_worker(
        monkeypatch, dp_size=1, expert_parallel=False, local=utils.GBYTES, peer=0
    )
    worker.cache_config.num_gpu_blocks_override = 49965

    assert worker.determine_available_memory() == utils.GBYTES
    worker.model_runner.profile_run.assert_not_called()


def test_compact_mamba_kv_cache_is_sized_after_the_profile_run(monkeypatch):
    """Compact-mamba sizing leaves num_gpu_blocks_override unset in
    get_kv_cache_spec, so the profile run still happens, and sizes the attention
    pool after it, from the same budget the worker hands vLLM."""
    worker = _ep_dp_worker(
        monkeypatch, dp_size=1, expert_parallel=False, local=utils.GBYTES, peer=0
    )
    runner = worker.model_runner

    def budget(*_):
        # The profile run leaves half of the budget allocated.
        avail = utils.GBYTES // 2 if runner.profile_run.called else utils.GBYTES
        return utils.HbmBudget(total_limit=0, total_used=0, cap=0, available=avail)

    monkeypatch.setattr(utils, "compute_hbm_budget", budget)

    assert worker.determine_available_memory() == utils.GBYTES // 2
    sizing = runner.kv_cache_manager.size_compact_mamba_kv_cache
    sizing.assert_called_once_with(utils.GBYTES // 2)


def test_compact_mamba_kv_cache_is_sized_from_kv_cache_memory_bytes(monkeypatch):
    """kv_cache_memory_bytes fixes the budget without a profile run."""
    worker = _ep_dp_worker(
        monkeypatch, dp_size=1, expert_parallel=False, local=utils.GBYTES, peer=0
    )
    worker.cache_config.kv_cache_memory_bytes = 3 * utils.GBYTES

    assert worker.determine_available_memory() == 3 * utils.GBYTES
    worker.model_runner.profile_run.assert_not_called()
    sizing = worker.model_runner.kv_cache_manager.size_compact_mamba_kv_cache
    sizing.assert_called_once_with(3 * utils.GBYTES)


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


@pytest.mark.parametrize("peer_pinned, expected", [(1, True), (0, False)])
def test_kv_cache_size_pinned_is_agreed_across_the_world_group(
    monkeypatch, peer_pinned, expected
):
    """The profile run holds collectives: a rank skips it only if every rank
    of its world group does. That group is this engine's TP x PCP x PP ranks,
    plus the other DP engines only when EP couples them."""
    reduced = _world(monkeypatch, world_size=8, peer_pinned=peer_pinned)

    assert _pinned_worker()._kv_cache_size_pinned() is expected
    assert reduced == ["world"]


def test_kv_cache_size_pinned_needs_no_reduce_on_a_single_rank(monkeypatch):
    reduced = _world(monkeypatch, world_size=1)

    assert _pinned_worker()._kv_cache_size_pinned() is True
    assert reduced == []


def test_kv_cache_size_pinned_without_model_parallel_groups(monkeypatch):
    """torch.distributed can be left open (e.g. by an earlier test) without
    vLLM's model-parallel groups; the check then stays local."""
    reduced = _world(monkeypatch, world_size=8, peer_pinned=0)
    monkeypatch.setattr(
        "vllm_torchtpu.worker.tpu_worker.model_parallel_is_initialized", lambda: False
    )

    assert _pinned_worker()._kv_cache_size_pinned() is True
    assert reduced == []


def test_determine_available_memory_profiles_when_a_peer_is_not_pinned(
    monkeypatch,
):
    """This rank's KV size is pinned but a peer's is not: the peer must profile,
    and the profile run holds collectives, so this rank profiles too."""
    worker = _ep_dp_worker(
        monkeypatch, dp_size=1, expert_parallel=False, local=utils.GBYTES, peer=0
    )
    worker.cache_config.num_gpu_blocks_override = 49965
    reduced = _world(monkeypatch, world_size=8, peer_pinned=0)

    assert worker.determine_available_memory() == utils.GBYTES
    worker.model_runner.profile_run.assert_called_once_with(
        worker.model_runner.max_num_tokens
    )
    assert reduced == ["world"]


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


@pytest.mark.parametrize("managed_by_vllm, runtime_threads", [(True, 1), (False, 2)])
def test_load_model_patches_loads_releases_then_sets_runtime_threads(
    monkeypatch, managed_by_vllm, runtime_threads
):
    """Weights load at the startup thread count. The serving count is set
    after that, and a user's own OMP_NUM_THREADS is left as it is."""
    from vllm.utils.torch_utils import OMP_NUM_THREADS_SET_BY_VLLM

    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    if managed_by_vllm:
        monkeypatch.setenv(OMP_NUM_THREADS_SET_BY_VLLM, "1")
    else:
        monkeypatch.delenv(OMP_NUM_THREADS_SET_BY_VLLM, raising=False)
    events = []
    config = object()
    vllm_config = object()
    monkeypatch.setattr(
        patch_registry, "apply", lambda stage, **kwargs: events.append((stage, kwargs))
    )
    monkeypatch.setattr(
        "vllm_torchtpu.worker.tpu_worker._release_free_host_heap",
        lambda: events.append(("release", torch.get_num_threads())),
    )
    worker = SimpleNamespace(
        model_config=config,
        vllm_config=vllm_config,
        model_runner=SimpleNamespace(
            load_model=lambda: events.append(("load", torch.get_num_threads()))
        ),
    )
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        TPUWorker.load_model(worker)
        assert events == [
            ("model_load", {"model_config": config, "vllm_config": vllm_config}),
            ("load", 2),
            ("release", 2),
        ]
        assert torch.get_num_threads() == runtime_threads
    finally:
        torch.set_num_threads(previous_threads)


def test_warmup_freezes_heap_and_reports_compilation_time():
    capture_model = MagicMock()
    worker = SimpleNamespace(
        model_runner=SimpleNamespace(capture_model=capture_model),
        compilation_config=SimpleNamespace(compilation_time=0.0),
    )
    with (
        patch("vllm_torchtpu.worker.tpu_worker.freeze_gc_heap") as freeze,
        patch("vllm_torchtpu.worker.tpu_worker._drop_traced_module_refs") as drop,
        patch(
            "vllm_torchtpu.worker.tpu_worker.maybe_attach_gc_debug_callback"
        ) as gc_debug,
    ):
        result = TPUWorker.compile_or_warm_up_model(worker)
    capture_model.assert_called_once_with()
    drop.assert_called_once_with()
    freeze.assert_called_once_with()
    gc_debug.assert_called_once_with()
    assert result.language_model == worker.compilation_config.compilation_time
    assert result.encoder == 0.0


def test_precompile_timed_and_execute_dummy_batch_share_dynamo_trace():
    """A graph traced inside _precompile_timed is reused by an idle DP step.

    Both run under no_grad even when the caller has grad enabled, so Dynamo's
    grad mode guard matches and the graph is not traced again.
    """
    from torch._dynamo.testing import CompileCounter

    counter = CompileCounter()
    compiled_add = torch.compile(lambda x: x + 1, backend=counter, fullgraph=True)
    x = torch.zeros(4)
    grad_states = []

    def _run_dp_idle_pairing(_bucket, _num_chunks):
        grad_states.append(torch.is_grad_enabled())
        compiled_add(x)

    runner = SimpleNamespace(
        _dp_coordinated_step=lambda *_args: (16, 1),
        _run_dp_idle_pairing=_run_dp_idle_pairing,
        _update_num_xla_graphs=lambda _name: None,
    )
    with torch.enable_grad():
        with TPUModelRunner._precompile_timed(runner, "test_pass"):
            assert not torch.is_grad_enabled()
            compiled_add(x)
        TPUWorker.execute_dummy_batch(SimpleNamespace(model_runner=runner))
        assert torch.is_grad_enabled()
    assert grad_states == [False]
    assert counter.frame_count == 1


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


def test_release_free_host_heap_prefers_tcmalloc(monkeypatch):
    from vllm_torchtpu.worker import tpu_worker

    calls = []

    class FakeProcess:
        def MallocExtension_ReleaseFreeMemory(self):  # noqa: N802
            calls.append("tcmalloc")

        def malloc_trim(self, pad):
            calls.append("glibc")

    monkeypatch.setattr(tpu_worker.ctypes, "CDLL", lambda name: FakeProcess())
    tpu_worker._release_free_host_heap()
    assert calls == ["tcmalloc"]


def test_release_free_host_heap_falls_back_to_malloc_trim(monkeypatch):
    from vllm_torchtpu.worker import tpu_worker

    calls = []

    class FakeProcess:
        def malloc_trim(self, pad):
            calls.append(pad)

    monkeypatch.setattr(tpu_worker.ctypes, "CDLL", lambda name: FakeProcess())
    tpu_worker._release_free_host_heap()
    assert calls == [0]


def test_init_device_dense_dp_unified_slice_without_standalone_topology(monkeypatch):
    """Dense TP=1 DP workers on dual-core TPU bootstrap on the shared slice
    without calling _get_tpu_topology(1) or enabling EP lockstep sync."""
    from vllm_torchtpu.platforms.tpu_platform import TpuPlatform
    from vllm_torchtpu.worker import tpu_worker

    sb_addrs = ",".join(f"localhost:{20000 + i}" for i in range(8))
    monkeypatch.setattr(
        TpuPlatform, "_has_tpu_topology", classmethod(lambda cls, ws: ws != 1)
    )
    monkeypatch.setattr(
        TpuPlatform,
        "_get_tpu_topology",
        classmethod(
            lambda cls, ws: (_ for _ in ()).throw(
                AssertionError(f"unexpected _get_tpu_topology({ws}) call")
            )
        ),
    )

    pc = SimpleNamespace(
        world_size=1,
        local_world_size=1,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        data_parallel_size=8,
        data_parallel_size_local=8,
        data_parallel_index=3,
        data_parallel_rank=3,
        data_parallel_rank_local=3,
        data_parallel_master_ip="127.0.0.1",
        enable_expert_parallel=False,
    )
    cfg = _make_vllm_config()
    cfg.parallel_config = pc
    worker = _build_worker(cfg, rank=0)
    worker.distributed_init_method = "tcp://127.0.0.1:29500"
    worker.is_driver_worker = True
    worker.devices = [torch.device("cpu")]
    worker.model_runner_cls = MagicMock()

    mock_platform = MagicMock()
    mock_platform.get_worker_distributed_backend.return_value = "gloo"
    mock_pp = MagicMock(is_first_rank=True, is_last_rank=True)

    with (
        patch.dict(
            os.environ,
            {
                "TORCH_TPU_DP_SIZE": "8",
                "TORCH_TPU_DP_MASTER_ADDR": "127.0.0.1",
                "TORCH_TPU_DP_MASTER_PORT": "29501",
                "TORCH_TPU_SLICEBUILDER_ADDRESSES": sb_addrs,
                "TORCH_TPU_TOPOLOGY": "2,2,1,2",
            },
        ),
        patch("vllm.platforms.current_platform", mock_platform),
        patch.object(tpu_worker, "set_current_vllm_config"),
        patch.object(tpu_worker, "init_distributed_environment") as init_dist,
        patch.object(tpu_worker, "ensure_model_parallel_initialized"),
        patch.object(tpu_worker, "pcp_topology_order"),
        patch.object(tpu_worker, "get_pp_group", return_value=mock_pp),
        patch.object(tpu_worker.dist_utils, "get_node_id", return_value="0"),
        patch.object(tpu_worker.vllm_utils, "report_usage_stats"),
    ):
        os.environ.pop("ALLOW_MULTIPLE_LIBTPU_LOAD", None)
        worker.init_device()

        assert pc.data_parallel_size == 8
        assert pc.data_parallel_rank == 3
        assert utils.dp_engines_in_lockstep(pc) is False
        assert os.environ["RANK"] == "3"
        assert os.environ["LOCAL_RANK"] == "3"
        assert os.environ["WORLD_SIZE"] == "8"
        assert os.environ["LOCAL_WORLD_SIZE"] == "8"
        assert os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"] == sb_addrs
        assert os.environ["TORCH_TPU_TOPOLOGY"] == "2,2,1,2"
        assert "ALLOW_MULTIPLE_LIBTPU_LOAD" not in os.environ

    init_dist.assert_called_once_with(
        world_size=1,
        rank=0,
        local_rank=3,
        distributed_init_method="tcp://127.0.0.1:29500",
        backend="gloo",
    )


@pytest.mark.tpu_test
@pytest.mark.spawns_tpu_workers
@pytest.mark.timeout(1200)
def test_dense_dp_tp1_unified_slice_serves_requests():
    """Serve a small dense model with TP=1, DP=2 (EP off) on a dual-core TPU.

    Exercises the real unified-slice bootstrap path on a 2-device single-chip
    v7x host without mocking distributed initialization.
    """
    import contextlib
    import json
    import signal
    import socket
    import subprocess
    import sys
    import tempfile
    import time
    import urllib.error
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    from tests.tpu_release import wait_for_tpu_release
    from vllm_torchtpu.platforms import tpu_platform
    from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

    device_count = tpu_platform.hardware.get_tpu_device_count()
    if device_count < 2:
        pytest.skip(f"Dense DP TP=1 test needs >= 2 devices, found {device_count}")
    if TpuPlatform._has_tpu_topology(1):
        pytest.skip(
            "Host supports standalone world_size=1 topology; "
            "unified-slice fallback not exercised"
        )

    model_name = "Qwen/Qwen3-0.6B"
    tpu_init_race = "PjRtClient is not initialized"
    worker_start_failed = ("WorkerProc failed to start", "EngineCore failed to start")
    max_start_attempts = 2
    env = dict(
        os.environ,
        VLLM_ENGINE_READY_TIMEOUT_S="420",
        VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS="300",
    )

    class _ServeStartupError(RuntimeError):
        def __init__(self, message: str, retryable: bool):
            super().__init__(message)
            self.retryable = retryable

    def _stop_server(proc: subprocess.Popen) -> None:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=60)
        wait_for_tpu_release()

    def _start_once() -> tuple[subprocess.Popen, str, str]:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]

        base_url = f"http://127.0.0.1:{port}"
        cmd = [
            sys.executable,
            "-m",
            "vllm.entrypoints.cli.main",
            "serve",
            model_name,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--tensor-parallel-size",
            "1",
            "--data-parallel-size",
            "2",
            "--max-model-len",
            "128",
            "--max-num-batched-tokens",
            "32",
            "--max-num-seqs",
            "8",
            "--gpu-memory-utilization",
            "0.6",
        ]
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".log", prefix="vllm_serve_dense_dp_", delete=False
        ) as log_file:
            log_path = log_file.name
            proc = subprocess.Popen(
                cmd,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                env=env,
                text=True,
                start_new_session=True,
            )

        def _fail(reason: str) -> _ServeStartupError:
            _stop_server(proc)
            with open(log_path, errors="replace") as fh:
                text = fh.read()
            with contextlib.suppress(OSError):
                os.unlink(log_path)
            tail = "\n".join(text.splitlines()[-60:])
            return _ServeStartupError(
                f"{reason}:\n{tail}", retryable=tpu_init_race in text
            )

        try:
            deadline = time.monotonic() + 480.0
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise _fail(
                        f"vllm serve exited with {proc.returncode} during startup"
                    )
                with (
                    contextlib.suppress(urllib.error.URLError, OSError),
                    urllib.request.urlopen(f"{base_url}/health", timeout=5) as resp,
                ):
                    if resp.status == 200:
                        return proc, base_url, log_path
                with open(log_path, errors="replace") as fh:
                    log_text = fh.read()
                if any(marker in log_text for marker in worker_start_failed):
                    raise _fail("vllm serve worker failed to start")
                time.sleep(5)
            raise _fail("vllm serve did not become healthy")
        except _ServeStartupError:
            raise
        except BaseException:
            _stop_server(proc)
            with contextlib.suppress(OSError):
                os.unlink(log_path)
            raise

    server = None
    base_url = ""
    log_path = ""
    for attempt in range(1, max_start_attempts + 1):
        try:
            server, base_url, log_path = _start_once()
            break
        except _ServeStartupError as exc:
            if not exc.retryable or attempt == max_start_attempts:
                pytest.fail(str(exc))
    assert server is not None

    try:
        prompts = [
            "The capital of France is",
            "2 + 2 equals",
            "Water freezes at",
            "The largest planet in the solar system is",
        ]

        def _complete(prompt: str) -> str:
            payload = json.dumps(
                {
                    "model": model_name,
                    "prompt": prompt,
                    "max_tokens": 8,
                    "temperature": 0.0,
                }
            ).encode()
            req = urllib.request.Request(
                f"{base_url}/v1/completions",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = json.loads(resp.read().decode())
            return body["choices"][0]["text"]

        with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
            outputs = list(pool.map(_complete, prompts))

        assert len(outputs) == len(prompts)
        assert all(text.strip() for text in outputs), outputs

        with urllib.request.urlopen(f"{base_url}/metrics", timeout=30) as resp:
            metrics = resp.read().decode()
        assert 'engine="0"' in metrics
        assert 'engine="1"' in metrics
    finally:
        _stop_server(server)
        with contextlib.suppress(OSError):
            os.unlink(log_path)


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


if __name__ == "__main__":
    _run_spawn_probes()
