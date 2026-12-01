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
"""q38 STARTUP-1: #2685 (skip the profile run when the KV size is pinned),
behind VLLM_TPU_Q38_STARTUP_SKIP_PROFILE (default off), and its Ray V1
adoption. Adapted from Silky Arora's tests in tests/worker/test_tpu_worker.py
and tests/executors/test_tpu_multiproc_executor.py (2d1e762e43).

determine_available_memory is stopped right after the profile decision (the
budget call raises), so these tests do not depend on each form's budget code."""

import importlib.util
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

if importlib.util.find_spec("vllm_torchtpu.executors.worker_spawn") is None:
    pytest.skip("q38 STARTUP-1 port absent from this form", allow_module_level=True)

import torch

from vllm_torchtpu import utils
from vllm_torchtpu.worker.tpu_worker import TPUWorker

KEY = "VLLM_TPU_Q38_STARTUP_SKIP_PROFILE"


class _Stop(Exception):
    pass


def _world(monkeypatch, world_size, peer_pinned=1, initialized=True):
    """Model parallelism with a world group of `world_size` ranks whose MIN
    reduce returns at most `peer_pinned`. Returns the groups reduced."""
    world = SimpleNamespace(world_size=world_size, cpu_group="world")
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: initialized)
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


def _worker(monkeypatch, override):
    def stop(*args, **kwargs):
        raise _Stop

    monkeypatch.setattr(utils, "compute_hbm_budget", stop)
    worker = TPUWorker.__new__(TPUWorker)
    worker.cache_config = SimpleNamespace(
        kv_cache_memory_bytes=None,
        gpu_memory_utilization=0.9,
        num_gpu_blocks_override=override,
    )
    worker.devices = []
    worker.model_runner = MagicMock(is_pooling_model=False)
    return worker


def _profiled(worker):
    with pytest.raises(_Stop):
        worker.determine_available_memory()
    return worker.model_runner.profile_run.call_count


def test_key_off_profiles_a_pinned_kv_cache_like_the_parent(monkeypatch):
    """Off (the default): the parent form's code -- a profile run, and no
    pinned check or collective even though the KV size is pinned."""
    monkeypatch.delenv(KEY, raising=False)
    reduced = _world(monkeypatch, world_size=8, peer_pinned=1)
    worker = _worker(monkeypatch, override=49965)
    worker._kv_cache_size_pinned = MagicMock(side_effect=AssertionError("checked"))

    assert _profiled(worker) == 1
    worker.model_runner.profile_run.assert_called_once_with(
        worker.model_runner.max_num_tokens
    )
    assert reduced == []


def test_key_on_profiles_an_unpinned_kv_cache(monkeypatch):
    monkeypatch.setenv(KEY, "1")
    _world(monkeypatch, world_size=1)
    assert _profiled(_worker(monkeypatch, override=None)) == 1


def test_key_on_skips_profiling_a_pinned_kv_cache(monkeypatch):
    monkeypatch.setenv(KEY, "1")
    reduced = _world(monkeypatch, world_size=8, peer_pinned=1)

    assert _profiled(_worker(monkeypatch, override=49965)) == 0
    assert reduced == ["world"]


def test_key_on_profiles_when_a_peer_is_not_pinned(monkeypatch):
    """This rank's KV size is pinned but a peer's is not: the peer profiles,
    and the profile run holds collectives, so this rank profiles too."""
    monkeypatch.setenv(KEY, "1")
    reduced = _world(monkeypatch, world_size=8, peer_pinned=0)

    assert _profiled(_worker(monkeypatch, override=49965)) == 1
    assert reduced == ["world"]


def _pinned_worker():
    worker = TPUWorker.__new__(TPUWorker)
    worker.cache_config = SimpleNamespace(num_gpu_blocks_override=49965)
    return worker


@pytest.mark.parametrize("peer_pinned, expected", [(1, True), (0, False)])
def test_kv_cache_size_pinned_is_agreed_across_the_world_group(
    monkeypatch, peer_pinned, expected
):
    reduced = _world(monkeypatch, world_size=8, peer_pinned=peer_pinned)

    assert _pinned_worker()._kv_cache_size_pinned() is expected
    assert reduced == ["world"]


def test_kv_cache_size_pinned_needs_no_reduce_on_a_single_rank(monkeypatch):
    reduced = _world(monkeypatch, world_size=1)

    assert _pinned_worker()._kv_cache_size_pinned() is True
    assert reduced == []


def test_kv_cache_size_pinned_without_model_parallel_groups(monkeypatch):
    reduced = _world(monkeypatch, world_size=8, peer_pinned=0)
    monkeypatch.setattr(
        "vllm_torchtpu.worker.tpu_worker.model_parallel_is_initialized", lambda: False
    )

    assert _pinned_worker()._kv_cache_size_pinned() is True
    assert reduced == []


def test_min_over_group_reduces_min_over_the_group(monkeypatch):
    seen = []

    def all_reduce(t, op, group):
        seen.append((op, group))
        t.clamp_(max=3)

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    assert utils.min_over_group(7, "g") == 3
    assert seen == [(torch.distributed.ReduceOp.MIN, "g")]


_SPECS = [{"layer.0": object()}]


def _ray_v1_executor():
    pytest.importorskip("ray")
    from vllm.config import CacheConfig

    from vllm_torchtpu.executors.ray_distributed_executor import (
        RayDistributedExecutor,
    )

    executor = RayDistributedExecutor.__new__(RayDistributedExecutor)
    executor.vllm_config = MagicMock()
    executor.vllm_config.cache_config = MagicMock(spec=CacheConfig)
    executor.vllm_config.cache_config.num_gpu_blocks_override = None
    executor.vllm_config.parallel_config.world_size = 4
    executor.vllm_config.parallel_config.pipeline_parallel_size = 1
    executor.collective_rpc = MagicMock(return_value=[49966, 49965, 49967, 49965])
    return executor


@pytest.mark.parametrize("on", [False, True], ids=["key-off", "key-on"])
def test_ray_v1_executor_adopts_the_workers_override_only_with_the_key(
    monkeypatch, on
):
    """Silky's test_ray_v1_executor_copies_override_from_workers with the key
    on; off keeps the parent's Ray V1 path (no RPC, no override)."""
    from vllm.v1.executor.ray_executor import (
        RayDistributedExecutor as RayDistributedExecutorV1,
    )

    if on:
        monkeypatch.setenv(KEY, "1")
    else:
        monkeypatch.delenv(KEY, raising=False)
    executor = _ray_v1_executor()
    with patch.object(
        RayDistributedExecutorV1, "get_kv_cache_specs", return_value=_SPECS
    ):
        specs = executor.get_kv_cache_specs()

    assert specs is _SPECS
    if on:
        executor.collective_rpc.assert_called_once_with("get_num_gpu_blocks_override")
        assert executor.vllm_config.cache_config.num_gpu_blocks_override == 49965
    else:
        executor.collective_rpc.assert_not_called()
        assert executor.vllm_config.cache_config.num_gpu_blocks_override is None
