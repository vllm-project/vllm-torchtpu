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
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, call, create_autospec, patch

import pytest
import torch
from functorch.compile import make_boxed_func
from jax.experimental.pallas import tpu as pltpu
from torch._dynamo.backends.common import aot_autograd
from torch._dynamo.utils import counters as dynamo_counters
from vllm.config import ParallelConfig
from vllm.v1.engine.core import EngineCoreProc
from vllm.v1.pool.late_interaction_runner import LateInteractionRunner

import vllm_torchtpu as plugin
from vllm_torchtpu import patch_registry, tpu_info, utils
from vllm_torchtpu.distributed.pp_slices import PipelineSlices
from vllm_torchtpu.distributed.sequence_parallel import SequenceParallelLinear
from vllm_torchtpu.runner.model_adapters import ModelAdapter
from vllm_torchtpu.runner.routed_experts import RoutedExpertsCapture
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.worker import cpu_pinning, tpu_worker
from vllm_torchtpu.worker.tpu_worker import (
    TPUWorker,
    _configure_tpu_process_env,
    _drop_traced_module_refs,
    _reconcile_tpu_visible_device_paths,
)

# A bare-metal device plugin lists one VFIO path per chip (four on a tpu7x host).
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


@pytest.mark.parametrize("local_world_size", [2, 4, 8])
def test_reconcile_tpu_visible_device_paths_clears_for_multi_rank(
    monkeypatch, local_world_size
):
    monkeypatch.setenv("TPU_VISIBLE_DEVICE_PATHS", _POD_DEVICE_PATHS)
    with patch.object(tpu_worker.logger, "warning_once") as warn_mock:
        _reconcile_tpu_visible_device_paths(local_world_size)
        warn_mock.assert_called_once()
    assert "TPU_VISIBLE_DEVICE_PATHS" not in os.environ


def test_reconcile_tpu_visible_device_paths_keeps_single_rank_single_path(monkeypatch):
    for key in (
        "VLLM_TPU_DEVICE_ORDER",
        "TPU_LOCAL_RANK_OFFSET",
        "DEBUG_TPU_LOCAL_RANK_OFFSET",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("TPU_VISIBLE_DEVICE_PATHS", "/dev/vfio/0")
    _reconcile_tpu_visible_device_paths(1)
    assert os.environ["TPU_VISIBLE_DEVICE_PATHS"] == "/dev/vfio/0"


def test_reconcile_tpu_visible_device_paths_clears_tp1_with_multiple_paths(monkeypatch):
    for key in (
        "VLLM_TPU_DEVICE_ORDER",
        "TPU_LOCAL_RANK_OFFSET",
        "DEBUG_TPU_LOCAL_RANK_OFFSET",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("TPU_VISIBLE_DEVICE_PATHS", _POD_DEVICE_PATHS)
    with patch.object(tpu_worker.logger, "warning_once") as warn_mock:
        _reconcile_tpu_visible_device_paths(1)
        warn_mock.assert_called_once()
    assert "TPU_VISIBLE_DEVICE_PATHS" not in os.environ


@pytest.mark.parametrize(
    "env_key,env_val",
    [
        ("VLLM_TPU_DEVICE_ORDER", "1,0"),
        ("TPU_LOCAL_RANK_OFFSET", "2"),
        ("DEBUG_TPU_LOCAL_RANK_OFFSET", "1"),
    ],
)
def test_reconcile_tpu_visible_device_paths_clears_when_override_set(
    monkeypatch, env_key, env_val
):
    for key in (
        "VLLM_TPU_DEVICE_ORDER",
        "TPU_LOCAL_RANK_OFFSET",
        "DEBUG_TPU_LOCAL_RANK_OFFSET",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("TPU_VISIBLE_DEVICE_PATHS", "/dev/vfio/0")
    monkeypatch.setenv(env_key, env_val)
    with patch.object(tpu_worker.logger, "warning_once") as warn_mock:
        _reconcile_tpu_visible_device_paths(1)
        warn_mock.assert_called_once()
    assert "TPU_VISIBLE_DEVICE_PATHS" not in os.environ


def _unset_init_device_env(monkeypatch):
    """Unset what init_device reads and writes in os.environ, and have
    monkeypatch restore each variable after the test."""
    for key in _INIT_DEVICE_ENV_KEYS + ("VLLM_TPU_DEVICE_ORDER",):
        monkeypatch.setenv(key, os.environ.get(key, ""))
        monkeypatch.delenv(key)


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


def _init_device(pc, *, rank=0, local_rank=0):
    """Run TPUWorker.init_device for `pc` with the distributed setup and the
    model runner stubbed out."""
    worker = TPUWorker.__new__(TPUWorker)
    worker.vllm_config = MagicMock()
    worker.parallel_config = pc
    worker.rank = rank
    worker.local_rank = local_rank
    worker.distributed_init_method = "tcp://127.0.0.1:29500"
    worker.devices = [torch.device("cpu")]
    worker.is_driver_worker = True
    # Newer vLLM-TorchTPU builds the runner via `model_runner_cls`; stub both.
    worker.model_runner_cls = MagicMock()

    with _init_device_patches():
        worker.init_device()


@pytest.mark.parametrize(
    "case,device_paths,expect_cleared",
    [
        ("plain_single_rank", "/dev/vfio/0", False),
        ("plain_single_rank", _POD_DEVICE_PATHS, True),
        ("plain_multi_rank", _POD_DEVICE_PATHS, True),
        ("pcp_multi_rank", _POD_DEVICE_PATHS, True),
        ("ep_dp_multi_rank", _POD_DEVICE_PATHS, True),
        ("dense_dp_tp1_multi_replica", _POD_DEVICE_PATHS, True),
        ("dense_dp_tp1_single_local_replica", "/dev/vfio/0", False),
    ],
)
def test_init_device_reconciles_tpu_visible_device_paths_per_branch(
    monkeypatch, case, device_paths, expect_cleared
):
    """Verify init_device passes binding.slice_local_world_size to reconciliation."""
    _unset_init_device_env(monkeypatch)

    monkeypatch.setenv("TPU_VISIBLE_DEVICE_PATHS", device_paths)

    if case == "plain_single_rank":
        pc = ParallelConfig(tensor_parallel_size=1, numa_bind=False)
    elif case == "plain_multi_rank":
        pc = ParallelConfig(tensor_parallel_size=4, numa_bind=False)
    elif case == "pcp_multi_rank":
        pc = ParallelConfig(
            tensor_parallel_size=2,
            prefill_context_parallel_size=2,
            numa_bind=False,
        )
    elif case == "ep_dp_multi_rank":
        pc = ParallelConfig(
            tensor_parallel_size=2,
            data_parallel_size=4,
            data_parallel_size_local=4,
            enable_expert_parallel=True,
            numa_bind=False,
        )
        pc.data_parallel_index = 1
        monkeypatch.setenv("TORCH_TPU_DP_MASTER_PORT", "29600")
    elif case == "dense_dp_tp1_multi_replica":
        pc = ParallelConfig(
            tensor_parallel_size=1,
            data_parallel_size=8,
            data_parallel_size_local=8,
            enable_expert_parallel=False,
            numa_bind=False,
        )
        pc.data_parallel_index = 2
        monkeypatch.setenv("TORCH_TPU_DP_MASTER_PORT", "29600")
        monkeypatch.setenv(
            "TORCH_TPU_SLICEBUILDER_ADDRESSES",
            ",".join(f"localhost:{8070 + i}" for i in range(8)),
        )
    elif case == "dense_dp_tp1_single_local_replica":
        pc = ParallelConfig(
            tensor_parallel_size=1,
            data_parallel_size=2,
            data_parallel_size_local=1,
            enable_expert_parallel=False,
            numa_bind=False,
        )
        pc.data_parallel_index = 0
        monkeypatch.setenv("TORCH_TPU_DP_MASTER_PORT", "29600")
        monkeypatch.setenv("TORCH_TPU_SLICEBUILDER_ADDRESSES", "host0:8070,host1:8070")
    else:
        raise AssertionError(f"Unhandled case {case}")

    _init_device(pc)

    if expect_cleared:
        assert "TPU_VISIBLE_DEVICE_PATHS" not in os.environ
    else:
        assert os.environ["TPU_VISIBLE_DEVICE_PATHS"] == device_paths


def test_init_device_brings_a_worker_of_a_later_slice_up_in_its_slices_world(
    monkeypatch,
):
    """PP4 x TP2 over two slices of one host each, stages [2, 2]: engine
    rank 6, local rank 2 of host 1, binds as rank 2 of slice 1's world of
    four, joins it through init_slice, and keeps its engine rank for traces."""
    for key in _INIT_DEVICE_ENV_KEYS + ("VLLM_TPU_DEVICE_ORDER",):
        monkeypatch.setenv(key, os.environ.get(key, ""))
        monkeypatch.delenv(key)
    # As the worker spawn sets it for a host of four workers.
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    pc = ParallelConfig(
        pipeline_parallel_size=4,
        tensor_parallel_size=2,
        nnodes=2,
        node_rank=1,
        master_addr="10.0.0.1",
        distributed_executor_backend="mp",
        numa_bind=False,
    )
    worker = TPUWorker.__new__(TPUWorker)
    worker.vllm_config = MagicMock(
        parallel_config=pc, additional_config={"pp_slices": [2, 2]}
    )
    worker.parallel_config = pc
    worker.rank = 6
    worker.local_rank = 2
    worker.distributed_init_method = "tcp://10.0.0.1:29500"
    worker.devices = [torch.device("cpu")]
    worker.is_driver_worker = False
    worker.model_runner_cls = MagicMock()

    with (
        _init_device_patches() as init_distributed_environment,
        # Shadows the helper's patch so the test can read the call.
        patch(
            "vllm_torchtpu.worker.tpu_worker.ensure_model_parallel_initialized"
        ) as ensure_initialized,
        patch(
            "vllm_torchtpu.worker.tpu_worker.init_slice",
            # As init_slice does: slice 1 of stages [2, 2] holds two stages.
            side_effect=lambda *_, init_model_parallel, **__: init_model_parallel(2),
        ) as init_slice,
        patch("vllm_torchtpu.worker.tpu_worker.rendezvous_store", return_value="store"),
    ):
        worker.init_device()

    assert (os.environ["RANK"], os.environ["WORLD_SIZE"]) == ("2", "4")
    assert (worker.profile_rank, worker.profile_world_size) == (6, 8)
    layout = PipelineSlices(ranks=(4, 4), stages=4, nnodes=2)
    assert init_slice.call_args.args[1:] == (layout, 6, "store")
    assert init_slice.call_args.kwargs["local_rank"] == 2
    assert (
        init_slice.call_args.kwargs["init_distributed_environment"]
        is init_distributed_environment
    )
    init_distributed_environment.assert_not_called()
    # vLLM's groups span the slice's stages, not the whole pipeline's.
    assert ensure_initialized.call_args.kwargs["pipeline_model_parallel_size"] == 2


@pytest.mark.parametrize(("local_rank", "chip"), [(0, 7), (1, 5), (2, 6), (3, 4)])
def test_init_device_pins_a_dense_dp_replica_to_its_pci_ordered_chip(
    monkeypatch, local_rank, chip
):
    """DP2 x TP4 without EP on the 8-chip v6e host: the second replica's ranks
    take the second tray's chips in PCI address order, not chips 4..7."""
    _unset_init_device_env(monkeypatch)
    monkeypatch.setattr(
        tpu_info, "get_ordered_chip_ids", lambda: (2, 1, 3, 0, 7, 5, 6, 4)
    )
    monkeypatch.setattr(tpu_info, "get_chip_version", lambda: pltpu.ChipVersion.TPU_V6E)
    pc = ParallelConfig(
        tensor_parallel_size=4,
        data_parallel_size=2,
        data_parallel_size_local=2,
        enable_expert_parallel=False,
        numa_bind=False,
    )
    pc.data_parallel_index = 1
    monkeypatch.setenv("TORCH_TPU_DP_MASTER_PORT", "29600")
    monkeypatch.setenv(
        "TORCH_TPU_SLICEBUILDER_ADDRESSES",
        ",".join(f"localhost:{8070 + i}" for i in range(8)),
    )

    _init_device(pc, rank=local_rank, local_rank=local_rank)

    assert os.environ["TPU_VISIBLE_CHIPS"] == str(chip)
    assert os.environ["TPU_VISIBLE_DEVICES"] == str(chip)


# A chip order seen on a ct6e-standard-8t (2x4) pod, with libtpu's chip 0 on
# the second tray. TP4 at TPU_LOCAL_RANK_OFFSET=4 takes chips 4, 5, 0 and 7
# there.
_V6E_8T_CHIP_0_ON_TRAY_1_ORDER = (2, 1, 3, 6, 4, 5, 0, 7)


@pytest.mark.parametrize(
    ("tp_size", "local_rank", "offset", "chip"),
    [
        (1, 0, None, 2),
        (1, 0, 2, 3),
        (1, 0, 6, 0),
        # A worker past rank 0: positions 5 and 6 are chips 5 and 0.
        (2, 1, 5, 0),
    ],
)
def test_init_device_pins_an_engine_to_its_pci_ordered_chip(
    monkeypatch, tp_size, local_rank, offset, chip
):
    """An engine on part of the 8-chip v6e host, at position 0 or at the one
    DEBUG_TPU_LOCAL_RANK_OFFSET gives it: each worker takes the chip at its
    position of the PCI address order, a one-chip engine as one of several
    chips, so two servers at different positions share no chip."""
    _unset_init_device_env(monkeypatch)
    monkeypatch.setattr(
        tpu_info, "get_ordered_chip_ids", lambda: _V6E_8T_CHIP_0_ON_TRAY_1_ORDER
    )
    monkeypatch.setattr(tpu_info, "get_chip_version", lambda: pltpu.ChipVersion.TPU_V6E)
    if offset is not None:
        monkeypatch.setenv("DEBUG_TPU_LOCAL_RANK_OFFSET", str(offset))

    _init_device(
        ParallelConfig(tensor_parallel_size=tp_size, numa_bind=False),
        rank=local_rank,
        local_rank=local_rank,
    )

    assert os.environ["LOCAL_RANK"] == str(local_rank + (offset or 0))
    assert os.environ["TPU_VISIBLE_CHIPS"] == str(chip)
    assert os.environ["TPU_VISIBLE_DEVICES"] == str(chip)


def test_init_device_leaves_the_chip_to_a_set_device_order(monkeypatch):
    """VLLM_TPU_DEVICE_ORDER is used as given: init_device names no chip."""
    _unset_init_device_env(monkeypatch)
    monkeypatch.setattr(
        tpu_info, "get_ordered_chip_ids", lambda: _V6E_8T_CHIP_0_ON_TRAY_1_ORDER
    )
    monkeypatch.setattr(tpu_info, "get_chip_version", lambda: pltpu.ChipVersion.TPU_V6E)
    monkeypatch.setenv("VLLM_TPU_DEVICE_ORDER", "0,1,2,3,4,5,6,7")
    monkeypatch.setenv("DEBUG_TPU_LOCAL_RANK_OFFSET", "2")

    _init_device(ParallelConfig(tensor_parallel_size=1, numa_bind=False))

    assert "TPU_VISIBLE_CHIPS" not in os.environ
    assert "TPU_VISIBLE_DEVICES" not in os.environ


@pytest.mark.parametrize("name", ["TPU_VISIBLE_CHIPS", "TPU_VISIBLE_DEVICES"])
@pytest.mark.parametrize("offset", [None, 2])
def test_init_device_keeps_the_chip_a_one_rank_engine_was_started_with(
    monkeypatch, name, offset
):
    """A TP1 server started with its chip named, as a user does to put several
    one-chip servers on a host: init_device leaves that chip as it is, at any
    DEBUG_TPU_LOCAL_RANK_OFFSET, rather than move the server to the chip at
    its position of the PCI address order, where two such servers would
    meet."""
    _unset_init_device_env(monkeypatch)
    monkeypatch.setattr(
        tpu_info, "get_ordered_chip_ids", lambda: _V6E_8T_CHIP_0_ON_TRAY_1_ORDER
    )
    monkeypatch.setattr(tpu_info, "get_chip_version", lambda: pltpu.ChipVersion.TPU_V6E)
    monkeypatch.setenv(name, "5")
    if offset is not None:
        monkeypatch.setenv("DEBUG_TPU_LOCAL_RANK_OFFSET", str(offset))

    _init_device(ParallelConfig(tensor_parallel_size=1, numa_bind=False))

    chip_env = {
        chip_name: os.environ.get(chip_name)
        for chip_name in ("TPU_VISIBLE_CHIPS", "TPU_VISIBLE_DEVICES")
    }
    assert chip_env == {
        "TPU_VISIBLE_CHIPS": None,
        "TPU_VISIBLE_DEVICES": None,
        name: "5",
    }


def test_init_device_keeps_the_chip_the_spawn_named_for_an_ep_dp_worker(monkeypatch):
    """Expert-parallel DP: the spawn wrapper names the worker's chip before
    torch_tpu is imported, and init_device leaves it as it is."""
    _unset_init_device_env(monkeypatch)
    monkeypatch.setenv("TPU_VISIBLE_CHIPS", "5")
    monkeypatch.setenv("TPU_VISIBLE_DEVICES", "5")
    pc = ParallelConfig(
        tensor_parallel_size=2,
        data_parallel_size=4,
        data_parallel_size_local=4,
        enable_expert_parallel=True,
        numa_bind=False,
    )
    pc.data_parallel_index = 1
    monkeypatch.setenv("TORCH_TPU_DP_MASTER_PORT", "29600")

    _init_device(pc)

    assert os.environ["TPU_VISIBLE_CHIPS"] == "5"
    assert os.environ["TPU_VISIBLE_DEVICES"] == "5"


def test_init_device_preserves_ray_subhost_tpu_visible_chips(monkeypatch):
    """A sub-host Ray worker (dp_size=1, TP=2 on an 8-chip node) keeps the
    executor-assigned TPU_VISIBLE_CHIPS even though LOCAL_RANK starts at 0."""
    _unset_init_device_env(monkeypatch)
    monkeypatch.setattr(
        tpu_info, "get_ordered_chip_ids", lambda: _V6E_8T_CHIP_0_ON_TRAY_1_ORDER
    )
    monkeypatch.setattr(tpu_info, "get_chip_version", lambda: pltpu.ChipVersion.TPU_V6E)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.setenv("TPU_VISIBLE_CHIPS", "5")
    monkeypatch.setenv("TPU_VISIBLE_DEVICES", "5")
    pc = ParallelConfig(tensor_parallel_size=2, numa_bind=False)

    _init_device(pc, rank=1, local_rank=1)

    assert os.environ["LOCAL_RANK"] == "1"
    assert os.environ["LOCAL_WORLD_SIZE"] == "8"
    assert os.environ["TPU_VISIBLE_CHIPS"] == "5"
    assert os.environ["TPU_VISIBLE_DEVICES"] == "5"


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


def test_compile_or_warm_up_drops_traced_modules_before_freezing_the_heap():
    """The dropped graphs must still be collectable when the heap is frozen."""
    worker = _warmup_worker()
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
    worker.model_runner = MagicMock(is_pooling_model=False, model_adapter=None)
    # No KV connector, no LoRA and no buffered hand-off, so nothing is reserved.
    worker.model_runner.post_profile_hbm_reserves.return_value = utils.HbmReserves(
        kv_connector=0,
        lora_slot_write=0,
        pp_handoff=0,
        routed_experts=0,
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
        kv_connector=0,
        lora_slot_write=utils.GBYTES,
        pp_handoff=0,
        routed_experts=0,
    )

    assert worker.determine_available_memory() == 6 * utils.GBYTES


def test_determine_available_memory_reserves_the_pp_hand_off_buffers(monkeypatch):
    """The buffered hand-off allocates its buffers after profile_run, so the KV
    cache leaves room for them."""
    worker = _ep_dp_worker(
        monkeypatch, dp_size=1, expert_parallel=False, local=7 * utils.GBYTES, peer=0
    )
    worker.model_runner.post_profile_hbm_reserves.return_value = utils.HbmReserves(
        kv_connector=0,
        lora_slot_write=0,
        pp_handoff=utils.GBYTES,
        routed_experts=0,
    )

    assert worker.determine_available_memory() == 6 * utils.GBYTES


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


@pytest.mark.parametrize(
    "sized, expected",
    [
        # None keeps the measured budget (7 GiB minus the 1 GiB reserve).
        (None, 6),
        # The adapter's number is the budget as is.
        (5, 5),
        (20, 20),
    ],
)
def test_determine_available_memory_takes_the_model_adapter_budget(
    monkeypatch, sized, expected
):
    """A model adapter that owns its cache may size it itself; its number
    replaces the measured budget."""
    worker = _ep_dp_worker(
        monkeypatch, dp_size=1, expert_parallel=False, local=7 * utils.GBYTES, peer=0
    )
    worker.model_runner.post_profile_hbm_reserves.return_value = utils.HbmReserves(
        kv_connector=utils.GBYTES,
        lora_slot_write=0,
        pp_handoff=0,
        routed_experts=0,
    )

    class Adapter(ModelAdapter):
        bind_model = begin_step = prepare_inputs = dummy_run = None
        get_kv_cache_spec = initialize_kv_cache = None

        def kv_cache_memory_budget(self):
            return None if sized is None else sized * utils.GBYTES

    worker.model_runner.model_adapter = Adapter()

    assert worker.determine_available_memory() == expected * utils.GBYTES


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
    assert "draft_step_hbm_reserve_gb=0.0GiB" in message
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


@pytest.mark.parametrize(
    ("reserve", "hint"),
    [
        ("megakernel", "turning the megakernel off"),
        ("encoder_rows", "turning cudagraph_mm_encoder off"),
    ],
)
def test_out_of_memory_error_shows_the_capture_reserves(monkeypatch, reserve, hint):
    """Only the megakernel's or the encoder rows' reserve pushes the budget
    below zero, so the error must show it and the setting that shrinks it."""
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
        routed_experts=0,
        **{reserve: 2 * utils.GBYTES},
    )

    with pytest.raises(ValueError) as error:
        worker.determine_available_memory()

    message = str(error.value)
    assert f"{reserve}_hbm_reserve_gb=2.0GiB" in message
    assert "by 1.0GiB" in message
    assert hint in message
    assert "--max-loras" not in message


def test_determine_available_memory_logs_and_reserves_draft_step(monkeypatch):
    """The draft-step reserve is subtracted from available HBM and logged."""
    from tests.utils.logging import captured_report

    worker = _ep_dp_worker(
        monkeypatch, dp_size=1, expert_parallel=False, local=7 * utils.GBYTES, peer=0
    )
    worker.model_runner.post_profile_hbm_reserves.return_value = utils.HbmReserves(
        kv_connector=0,
        lora_slot_write=0,
        pp_handoff=0,
        routed_experts=0,
        draft_step=utils.GBYTES,
    )

    with captured_report() as logs:
        assert worker.determine_available_memory() == 6 * utils.GBYTES
    assert any("draft_step_hbm_reserve_gb=1.0GiB" in msg for msg in logs)


def test_out_of_memory_error_shows_the_draft_step_reserve(monkeypatch):
    """Only the draft-step reserve pushes the budget below zero."""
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
        routed_experts=0,
        draft_step=2 * utils.GBYTES,
    )

    with pytest.raises(ValueError) as error:
        worker.determine_available_memory()

    message = str(error.value)
    assert "draft_step_hbm_reserve_gb=2.0GiB" in message
    assert "by 1.0GiB" in message
    assert "num_speculative_tokens" in message


def test_out_of_memory_error_shows_the_draft_probs_reserve(monkeypatch):
    """Only probabilistic DSpark drafting's reserve pushes the budget below
    zero, so the error must show it and the settings that shrink it."""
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
        routed_experts=0,
        draft_probs=2 * utils.GBYTES,
    )

    with pytest.raises(ValueError) as error:
        worker.determine_available_memory()

    message = str(error.value)
    assert "draft_probs_hbm_reserve_gb=2.0GiB" in message
    assert "by 1.0GiB" in message
    assert 'draft_sample_method="greedy"' in message
    assert "or lowering --max-num-seqs" in message


def test_pcp_streaming_reserve_is_subtracted_logged_and_shown_on_oom(monkeypatch):
    """The interleaved PCP streaming reserve reduces available HBM and is logged."""
    from tests.utils.logging import captured_report

    worker = _ep_dp_worker(
        monkeypatch, dp_size=1, expert_parallel=False, local=7 * utils.GBYTES, peer=0
    )

    def mk(gb, routed=0):
        return utils.HbmReserves(0, 0, 0, routed, pcp_streaming=gb * utils.GBYTES)

    worker.model_runner.post_profile_hbm_reserves.return_value = mk(1)
    with captured_report() as logs:
        assert worker.determine_available_memory() == 6 * utils.GBYTES
    assert any("pcp_streaming_hbm_reserve_gb=1.0GiB" in msg for msg in logs)

    worker.model_runner.post_profile_hbm_reserves.return_value = mk(8)
    with pytest.raises(ValueError, match="pcp_streaming_hbm_reserve_gb=8.0GiB") as err:
        worker.determine_available_memory()
    assert "--max-num-batched-tokens" in str(err.value)

    worker.model_runner.post_profile_hbm_reserves.return_value = mk(8, utils.GBYTES)
    with pytest.raises(ValueError) as both_err:
        worker.determine_available_memory()
    assert str(both_err.value).count("--max-num-batched-tokens or --max-num-seqs") == 1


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


def test_shutdown_writes_the_routing_counts_even_when_that_fails(monkeypatch):
    """Shutdown rewrites the routing counts file with the routes since its
    last rewrite, after closing routed-experts capture; the base shutdown
    still runs when that write raises."""
    from vllm.v1.worker.worker_base import WorkerBase

    events = []

    def write(final=False):
        events.append(("write", final))
        raise RuntimeError("device lost")

    monkeypatch.setattr(tpu_worker.moe_routing_counts, "write", write)
    runner = SimpleNamespace(close_routed_experts=lambda: events.append("close"))
    worker = TPUWorker.__new__(TPUWorker)
    worker.model_runner = cast(Any, runner)
    with (
        patch.object(WorkerBase, "shutdown", side_effect=lambda: events.append("base")),
        pytest.raises(RuntimeError, match="device lost"),
    ):
        worker.shutdown()

    assert events == ["close", ("write", True), "base"]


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
    worker.model_runner = SimpleNamespace(has_pending_kv_connector_caches=False)

    assert worker.get_kv_connector_handshake_metadata() == {(2, 3): metadata}


@patch("vllm_torchtpu.worker.tpu_worker.get_pp_group")
@patch("vllm_torchtpu.worker.tpu_worker.get_tensor_model_parallel_rank", return_value=3)
@patch("vllm_torchtpu.worker.tpu_worker.get_kv_transfer_group")
@patch("vllm_torchtpu.worker.tpu_worker.has_kv_transfer_group", return_value=True)
def test_kv_connector_handshake_metadata_raises_while_registration_pending(
    _has_group, get_group, _get_tp_rank, get_pp_group
):
    """Fail fast at handshake time if deferred registration never ran."""
    metadata = object()
    get_group.return_value.get_handshake_metadata.return_value = metadata
    get_pp_group.return_value.rank_in_group = 2
    worker = TPUWorker.__new__(TPUWorker)
    worker.model_runner = SimpleNamespace(has_pending_kv_connector_caches=True)

    with pytest.raises(RuntimeError, match="register_kv_connector_caches"):
        worker.get_kv_connector_handshake_metadata()

    worker.model_runner.has_pending_kv_connector_caches = False
    assert worker.get_kv_connector_handshake_metadata() == {(2, 3): metadata}


def test_warmup_pins_cpus_only_when_the_config_turns_it_on(monkeypatch):
    applied = []
    monkeypatch.setattr(
        cpu_pinning, "apply", lambda *args, **_kwargs: applied.append(args)
    )

    def worker(pin, numa_bind=False):
        return _warmup_worker(
            additional_config={cpu_pinning.KEY: pin},
            speculative_config=None,
            parallel_config=SimpleNamespace(numa_bind=numa_bind),
            rank=3,
            local_rank=1,
        )

    with (
        patch("vllm_torchtpu.worker.tpu_worker.freeze_gc_heap"),
        patch("vllm_torchtpu.worker.tpu_worker.maybe_attach_gc_debug_callback"),
    ):
        TPUWorker.compile_or_warm_up_model(worker(False))
        assert applied == []
        # --numa-bind is the user's choice: no second pinning on top of it.
        TPUWorker.compile_or_warm_up_model(worker(True, True))
        assert applied == []
        TPUWorker.compile_or_warm_up_model(worker(True))
    assert applied == [(3, 1)]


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
    vllm_config = SimpleNamespace(weight_transfer_config=None)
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
    worker = _warmup_worker(capture_model=capture_model)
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


def test_warmup_starts_the_routing_counts_file_after_capture_model(monkeypatch):
    """The routing counts file starts after warm-up, so it leaves out the
    routes of the warm-up forwards."""
    events = []
    monkeypatch.setattr(
        tpu_worker.moe_routing_counts,
        "start_writing",
        lambda: events.append("start counts"),
    )
    worker = _warmup_worker(capture_model=lambda: events.append("capture"))
    with (
        patch("vllm_torchtpu.worker.tpu_worker.freeze_gc_heap"),
        patch("vllm_torchtpu.worker.tpu_worker._drop_traced_module_refs"),
        patch("vllm_torchtpu.worker.tpu_worker.maybe_attach_gc_debug_callback"),
    ):
        TPUWorker.compile_or_warm_up_model(worker)
    assert events == ["capture", "start counts"]


def test_pipeline_chunk_profile_is_left_out_of_the_routing_counts(monkeypatch):
    """The engine core profiles pipeline chunks after warm-up, once the
    routing counts file has started; the routes of the profile's forwards are
    left out of it."""
    events = []
    monkeypatch.setattr(
        tpu_worker.moe_routing_counts,
        "leave_out_counted",
        lambda: events.append("leave out"),
    )
    report = {"granularity": 256}

    def profile():
        events.append("profile")
        return report

    worker = TPUWorker.__new__(TPUWorker)
    worker.model_runner = cast(Any, SimpleNamespace(profile_pipeline_chunks=profile))
    assert worker.profile_pipeline_chunks() is report
    assert events == ["profile", "leave out"]


@pytest.mark.parametrize("read_fails", [False, True])
def test_failed_pipeline_chunk_profile_is_left_out_of_the_routing_counts(
    monkeypatch, read_fails
):
    """A pipeline chunk profile that raises after some forwards still leaves
    their routes out of the routing counts file; the profile's error
    propagates, also when reading the counts raises."""
    events = []

    def leave_out_counted():
        events.append("leave out")
        if read_fails:
            raise RuntimeError("device lost")

    monkeypatch.setattr(
        tpu_worker.moe_routing_counts, "leave_out_counted", leave_out_counted
    )

    def profile():
        events.append("profile")
        raise ValueError("bucket does not fit")

    worker = TPUWorker.__new__(TPUWorker)
    worker.model_runner = cast(Any, SimpleNamespace(profile_pipeline_chunks=profile))
    with pytest.raises(ValueError, match="bucket does not fit"):
        worker.profile_pipeline_chunks()
    assert events == ["profile", "leave out"]


@pytest.mark.parametrize(
    "pin_config, numa_bind, expected_mode",
    [
        ({"mode": "slice"}, True, None),
        ({"mode": "slice"}, False, "slice"),
        ({"mode": "core"}, False, "core"),
        (True, False, "numa"),
        (False, False, None),
        ({"mode": "off"}, False, None),
    ],
)
def test_warmup_cpu_pinning_branches(pin_config, numa_bind, expected_mode):
    from vllm_torchtpu.worker import cpu_pinning

    worker = _warmup_worker(
        additional_config={cpu_pinning.KEY: pin_config},
        parallel_config=SimpleNamespace(numa_bind=numa_bind),
        rank=2,
        local_rank=1,
    )
    applied: list[tuple[int, int, str]] = []
    with (
        patch("vllm_torchtpu.worker.tpu_worker.freeze_gc_heap"),
        patch("vllm_torchtpu.worker.tpu_worker._drop_traced_module_refs"),
        patch("vllm_torchtpu.worker.tpu_worker.maybe_attach_gc_debug_callback"),
        patch(
            "vllm_torchtpu.worker.cpu_pinning.apply",
            side_effect=lambda r, lr, options: applied.append((r, lr, options.mode)),
        ),
    ):
        TPUWorker.compile_or_warm_up_model(worker)
    if expected_mode is None:
        assert applied == []
    else:
        assert applied == [(2, 1, expected_mode)]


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


def _check_engine_patches(stage: patch_registry.Stage):
    from vllm.v1.core import kv_cache_utils
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine import core

    assert _PARENT_MARKER not in patch_registry._applied
    # Engine-core-only patches (e.g. opt-in wait-overlap hooks) do not run at
    # worker_init; require only engine_core patches registered for this stage.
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
    _check_engine_patches("engine_core")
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


def test_compile_or_warm_up_orders_heap_release_barrier_and_kv_connector_registration(
    monkeypatch,
):
    """Deferred KV connector registration runs after capture_model(),
    post-compile heap release, and a world CPU barrier, and before
    freeze_gc_heap()."""
    from vllm.distributed import parallel_state

    from vllm_torchtpu.worker import tpu_worker

    monkeypatch.delenv("VLLM_ELASTIC_EP_SCALE_UP_LAUNCH", raising=False)
    events: list[str] = []
    worker = _warmup_worker(
        capture_model=lambda: events.append("capture_model"),
        register_kv_connector_caches=lambda: events.append(
            "register_kv_connector_caches"
        ),
    )

    with (
        patch.object(
            tpu_worker.CacheArtifactManager,
            "clear",
            side_effect=lambda: events.append("cache_clear"),
        ),
        patch(
            "vllm_torchtpu.worker.tpu_worker._drop_traced_module_refs",
            side_effect=lambda: events.append("drop_traced_refs"),
        ),
        patch(
            "vllm_torchtpu.worker.tpu_worker.gc.collect",
            side_effect=lambda: events.append("gc_collect"),
        ),
        patch(
            "vllm_torchtpu.worker.tpu_worker._release_free_host_heap",
            side_effect=lambda: events.append("release_free_host_heap"),
        ),
        patch(
            "vllm_torchtpu.worker.tpu_worker.has_kv_transfer_group",
            return_value=True,
        ),
        patch.object(parallel_state, "_INNER_DP_WORLD", None),
        patch("torch.distributed.is_available", return_value=True),
        patch("torch.distributed.is_initialized", return_value=True),
        patch.object(
            parallel_state,
            "model_parallel_is_initialized",
            return_value=True,
        ),
        patch.object(
            parallel_state,
            "get_world_group",
            return_value=SimpleNamespace(
                world_size=8,
                cpu_timeout=None,
                barrier=lambda: events.append("cpu_barrier:True"),
            ),
        ),
        patch(
            "vllm_torchtpu.worker.tpu_worker.freeze_gc_heap",
            side_effect=lambda: events.append("freeze_gc_heap"),
        ),
        patch(
            "vllm_torchtpu.worker.tpu_worker.maybe_attach_gc_debug_callback",
            side_effect=lambda: events.append("gc_debug_callback"),
        ),
    ):
        TPUWorker.compile_or_warm_up_model(worker)

    assert events == [
        "capture_model",
        "cache_clear",
        "drop_traced_refs",
        "gc_collect",
        "release_free_host_heap",
        "cpu_barrier:True",
        "register_kv_connector_caches",
        "freeze_gc_heap",
        "gc_debug_callback",
        "release_free_host_heap",
    ]


@pytest.mark.parametrize(
    ("additional_config", "elastic_ep", "expect_eager"),
    [
        pytest.param({}, "0", False, id="default-deferred"),
        pytest.param(
            {"tpu_defer_kv_connector_init": True},
            "0",
            False,
            id="explicit-deferred",
        ),
        pytest.param(
            {"tpu_defer_kv_connector_init": False},
            "0",
            True,
            id="opt-out-eager",
        ),
        pytest.param(
            {"tpu_defer_kv_connector_init": True},
            "1",
            True,
            id="elastic-ep-scale-up-eager",
        ),
    ],
)
def test_initialize_from_config_defers_or_eagerly_registers_kv_connector(
    monkeypatch, additional_config, elastic_ep, expect_eager
):
    """initialize_from_config defers connector registration by default, but
    registers eagerly when opted out via additional_config or under
    VLLM_ELASTIC_EP_SCALE_UP_LAUNCH."""
    monkeypatch.setenv("VLLM_ELASTIC_EP_SCALE_UP_LAUNCH", elastic_ep)

    worker = TPUWorker.__new__(TPUWorker)
    worker.cache_config = MagicMock(num_gpu_blocks=None)
    worker.vllm_config = MagicMock(additional_config=additional_config)
    worker.model_runner = MagicMock()
    kv_cache_config = MagicMock(num_blocks=2048)

    with (
        patch("vllm_torchtpu.worker.tpu_worker.helper_cache.configure_if_enabled"),
        patch("vllm_torchtpu.worker.tpu_worker.ensure_kv_transfer_initialized"),
    ):
        worker.initialize_from_config(kv_cache_config)

    if expect_eager:
        assert worker.model_runner.mock_calls == [
            call.initialize_kv_cache(kv_cache_config),
            call.register_kv_connector_caches(),
        ]
    else:
        assert worker.model_runner.mock_calls == [
            call.initialize_kv_cache(kv_cache_config),
        ]


def test_defer_kv_connector_init_flag_defaults_and_rejects_non_bool():
    """tpu_defer_kv_connector_init defaults to True and rejects non-bool values."""
    from vllm_torchtpu.additional_config_flags import (
        DEFER_KV_CONNECTOR_INIT_KEY,
        defer_kv_connector_init_enabled,
    )

    assert defer_kv_connector_init_enabled(None) is True
    assert (
        defer_kv_connector_init_enabled(SimpleNamespace(additional_config={})) is True
    )
    assert (
        defer_kv_connector_init_enabled(
            SimpleNamespace(additional_config={DEFER_KV_CONNECTOR_INIT_KEY: False})
        )
        is False
    )
    with pytest.raises(ValueError, match=DEFER_KV_CONNECTOR_INIT_KEY):
        defer_kv_connector_init_enabled(
            SimpleNamespace(additional_config={DEFER_KV_CONNECTOR_INIT_KEY: "0"})
        )


@pytest.mark.parametrize(
    ("has_kv", "additional_config", "elastic_ep"),
    [
        pytest.param(False, {}, "0", id="no-kv-connector"),
        pytest.param(
            True,
            {"tpu_defer_kv_connector_init": False},
            "0",
            id="defer-disabled",
        ),
        pytest.param(
            True,
            {"tpu_defer_kv_connector_init": True},
            "1",
            id="elastic-ep-scale-up",
        ),
    ],
)
def test_compile_or_warm_up_skips_deferred_registration_when_inactive(
    monkeypatch, has_kv, additional_config, elastic_ep
):
    """Skip pre-registration GC, heap release, barrier, and registration when
    deferred KV connector initialization does not apply."""
    monkeypatch.setenv("VLLM_ELASTIC_EP_SCALE_UP_LAUNCH", elastic_ep)
    register_kv_connector_caches = MagicMock()
    worker = _warmup_worker(
        register_kv_connector_caches=register_kv_connector_caches,
        additional_config=additional_config,
    )

    with (
        patch("vllm_torchtpu.worker.tpu_worker._drop_traced_module_refs"),
        patch("vllm_torchtpu.worker.tpu_worker.gc.collect") as gc_collect,
        patch("vllm_torchtpu.worker.tpu_worker.freeze_gc_heap"),
        patch("vllm_torchtpu.worker.tpu_worker.maybe_attach_gc_debug_callback"),
        patch("vllm_torchtpu.worker.tpu_worker._release_free_host_heap") as release,
        patch(
            "vllm_torchtpu.worker.tpu_worker._barrier_before_kv_connector_registration"
        ) as barrier,
        patch(
            "vllm_torchtpu.worker.tpu_worker.has_kv_transfer_group",
            return_value=has_kv,
        ),
    ):
        TPUWorker.compile_or_warm_up_model(worker)

    gc_collect.assert_not_called()
    barrier.assert_not_called()
    register_kv_connector_caches.assert_not_called()
    release.assert_called_once_with()


if __name__ == "__mp_main__":
    # The constructor is the boundary preceding executor and TPU initialization.
    EngineCoreProc.__init__ = _engine_init


class TestRaidenRLWeightSync:
    """Verify TPUWorker WeightTransferEngine delegation and Raiden integration."""

    @staticmethod
    def _make_raiden_worker(tp_size: int = 2, *, with_engine: bool = True):
        from vllm.config.weight_transfer import WeightTransferConfig
        from vllm.distributed.weight_transfer.factory import (
            WeightTransferEngineFactory,
        )

        from vllm_torchtpu.platforms.tpu_platform import (
            _register_tpu_weight_transfer_engines,
        )

        _register_tpu_weight_transfer_engines()
        cfg = _make_vllm_config()
        cfg.parallel_config.tensor_parallel_size = tp_size
        cfg.parallel_config.data_parallel_size = 1
        cfg.parallel_config.data_parallel_rank = 0
        cfg.parallel_config.data_parallel_index = 0
        cfg.parallel_config.world_size = tp_size
        cfg.parallel_config.enable_expert_parallel = False
        cfg.parallel_config.enable_eplb = False
        cfg.parallel_config.eplb_config = None
        cfg.model_config.quantization = None
        cfg.model_config.hf_config = None
        cfg.additional_config = {}
        cfg.weight_transfer_config = (
            WeightTransferConfig(backend="raiden") if with_engine else None
        )
        worker = _build_worker(cfg)
        worker.model_runner = MagicMock()
        model = MagicMock()
        worker.model_runner.get_model.return_value = model
        if with_engine:
            worker.weight_transfer_engine = WeightTransferEngineFactory.create_engine(
                cfg.weight_transfer_config,
                cfg,
                torch.device("cpu"),
                model,
            )
        return cfg, worker

    def test_load_model_creates_weight_transfer_engine_from_factory(self):
        from vllm.config.weight_transfer import WeightTransferConfig
        from vllm.distributed.weight_transfer import WeightTransferEngineFactory

        from vllm_torchtpu.platforms import tpu_platform
        from vllm_torchtpu.weight_sync.raiden_worker_sync import (
            RAIDEN_WEIGHT_TRANSFER_BACKEND,
            RaidenWeightTransferEngine,
        )

        cfg, worker = self._make_raiden_worker(tp_size=1, with_engine=False)
        cfg.weight_transfer_config = WeightTransferConfig(backend="raiden")
        worker.devices = [torch.device("cpu")]

        # Simulate a freshly spawned worker process where check_and_update_config()
        # only ran in the parent driver/EngineCore process.
        fresh_registry = {
            k: v
            for k, v in WeightTransferEngineFactory._registry.items()
            if k != RAIDEN_WEIGHT_TRANSFER_BACKEND
        }
        with (
            patch.object(
                tpu_platform, "_tpu_weight_transfer_engines_registered", False
            ),
            patch.object(WeightTransferEngineFactory, "_registry", fresh_registry),
            patch("vllm_torchtpu.patch_registry.apply"),
            patch("vllm_torchtpu.worker.tpu_worker._release_free_host_heap"),
            patch("vllm_torchtpu.worker.tpu_worker.set_torch_threads_for_runtime"),
        ):
            worker.load_model()

        assert isinstance(worker.weight_transfer_engine, RaidenWeightTransferEngine)

    def test_unconfigured_worker_rejects_weight_transfer_rpcs(self):
        _, worker = self._make_raiden_worker(tp_size=1, with_engine=False)
        assert not worker.has_incomplete_weight_update()
        with pytest.raises(RuntimeError, match="weight_transfer_config"):
            worker.init_weight_transfer_engine({})
        with pytest.raises(RuntimeError, match="weight_transfer_config"):
            worker.start_weight_update()
        with pytest.raises(RuntimeError, match="weight_transfer_config"):
            worker.update_weights({"uuid": 1})
        with pytest.raises(RuntimeError, match="weight_transfer_config"):
            worker.finish_weight_update()
        with pytest.raises(RuntimeError, match="weight_transfer_config"):
            worker.get_weight_transfer_checksums()
        worker.shutdown_weight_transfer_engine()

    def test_non_raiden_weight_transfer_engine_fails_closed(self):
        from vllm.config.weight_transfer import WeightTransferConfig
        from vllm.distributed.weight_transfer import WeightTransferEngineFactory

        cfg, worker = self._make_raiden_worker(tp_size=1, with_engine=False)
        cfg.weight_transfer_config = WeightTransferConfig(backend="raiden")
        worker.devices = [torch.device("cpu")]
        other_engine = MagicMock()

        with (
            patch.object(
                WeightTransferEngineFactory,
                "create_engine",
                return_value=other_engine,
            ),
            patch("vllm_torchtpu.patch_registry.apply"),
            patch("vllm_torchtpu.worker.tpu_worker._release_free_host_heap"),
            patch("vllm_torchtpu.worker.tpu_worker.set_torch_threads_for_runtime"),
            pytest.raises(NotImplementedError, match="RaidenWeightTransferEngine"),
        ):
            worker.load_model()
        other_engine.shutdown.assert_called_once_with()

        # Delegators also reject non-Raiden engines instead of failing open.
        worker.weight_transfer_engine = other_engine
        with pytest.raises(NotImplementedError, match="RaidenWeightTransferEngine"):
            worker.init_weight_transfer_engine({})
        with pytest.raises(NotImplementedError, match="RaidenWeightTransferEngine"):
            worker.shutdown_weight_transfer_engine()
        with pytest.raises(NotImplementedError, match="RaidenWeightTransferEngine"):
            worker.has_incomplete_weight_update()
        with pytest.raises(NotImplementedError, match="RaidenWeightTransferEngine"):
            worker.get_weight_transfer_checksums()

    @pytest.mark.parametrize("rank, expected_uuid", [(0, 50), (1, 60)])
    def test_update_weights_list_indexes_by_dp_offset_and_rank(
        self, rank: int, expected_uuid: int
    ):
        cfg, worker = self._make_raiden_worker(tp_size=2)
        cfg.parallel_config.data_parallel_index = 1
        # Distinct from tp_size=2 so indexing by tp_size instead of world_size fails.
        cfg.parallel_config.world_size = 4
        worker.rank = rank
        fake_sync = MagicMock()
        fake_sync.auto_h2d = False
        worker.weight_transfer_engine._sync = fake_sync

        worker.start_weight_update()
        worker.update_weights([{"uuid": 10 * (i + 1)} for i in range(8)])
        fake_sync.h2d.assert_called_once_with(uuid=expected_uuid)
        worker.finish_weight_update()

    def test_lifecycle_rpcs_and_shutdown(self):
        from vllm_torchtpu.platforms.tpu_platform import TpuPlatform
        from vllm_torchtpu.runner.utils import HASH_IGNORED_ADDITIONAL_CONFIG_KEYS
        from vllm_torchtpu.weight_sync import raiden_worker_sync
        from vllm_torchtpu.weight_sync.weight_installer import ShardingCoords

        assert "TPU_RAIDEN_DATA_NICS" in TpuPlatform.additional_env_vars
        for legacy_env in (
            "RAIDEN_BIND_IP",
            "RAIDEN_PARALLELISM",
            "WEIGHT_SYNC_PARALLEL_H2H",
            "VERIFY_WEIGHTS",
        ):
            assert legacy_env not in TpuPlatform.additional_env_vars
        assert {
            raiden_worker_sync.RAIDEN_RL_AUTO_H2D_KEY,
            raiden_worker_sync.RAIDEN_RL_PARALLELISM_KEY,
            raiden_worker_sync.RAIDEN_RL_BIND_IP_KEY,
            raiden_worker_sync.RAIDEN_RL_VERIFY_WEIGHTS_KEY,
        } <= HASH_IGNORED_ADDITIONAL_CONFIG_KEYS

        _, worker = self._make_raiden_worker(tp_size=4)
        worker._dp_rank = 1
        worker._dp_size = 2

        assert not worker.has_incomplete_weight_update()
        with pytest.raises(RuntimeError, match="start_weight_update"):
            worker.update_weights({"uuid": 1})
        worker.finish_weight_update()
        assert not worker.has_incomplete_weight_update()

        fake_sync = MagicMock()
        fake_sync.auto_h2d = True
        fake_sync.matches_binding.return_value = True
        fake_sync.metadata_dict.return_value = {"unit": {"job_replica_id": "6"}}
        fake_sync.metrics.return_value = {"last_h2d_time_ms": 1.0}
        with (
            patch(
                "vllm_torchtpu.worker.tpu_worker.get_tensor_model_parallel_world_size",
                return_value=4,
            ),
            patch(
                "vllm_torchtpu.worker.tpu_worker.get_tensor_model_parallel_rank",
                return_value=2,
            ),
            patch(
                "vllm_torchtpu.weight_sync.raiden_worker_sync.RaidenWorkerSync",
                return_value=fake_sync,
            ) as mock_sync_cls,
        ):
            worker.init_weight_transfer_engine(
                {"worker_index": 0, "parallelism": 8, "job_name": "replica_0"}
            )

        mock_sync_cls.assert_called_once_with(
            job_name="replica_0",
            worker_index=0,
            coords=ShardingCoords(
                tp_rank=2,
                tp_size=4,
                dp_rank=1,
                dp_size=2,
                ep_rank=0,
                ep_size=1,
                moe_tp_rank=2,
                moe_tp_size=4,
            ),
            parallelism=8,
            bind_ip=None,
            auto_h2d=True,
        )
        assert worker.get_weight_transfer_metadata() == {
            "unit": {"job_replica_id": "6"}
        }

        worker.start_weight_update()
        fake_sync.check_bound_ptrs_unchanged.assert_called_once_with()
        assert worker.has_incomplete_weight_update()
        # Idempotent start_weight_update when already active does not raise.
        worker.start_weight_update()
        with pytest.raises(RuntimeError, match="weight update"):
            worker.shutdown_weight_transfer_engine()
        # auto_h2d=True refuses close without update_weights().
        with pytest.raises(RuntimeError, match="auto_h2d=True"):
            worker.finish_weight_update()

        worker.update_weights({"uuid": 5})
        fake_sync.h2d.assert_called_once_with(uuid=5)
        worker.finish_weight_update()
        assert not worker.has_incomplete_weight_update()

        # Per-rank list update_info indexes by dp_index * world_size + rank.
        worker.rank = 1
        worker.start_weight_update()
        worker.update_weights([{"uuid": 10}, {"uuid": 20}, {"uuid": 30}, {"uuid": 40}])
        fake_sync.h2d.assert_called_with(uuid=20)
        worker.finish_weight_update()

        assert worker.get_weight_transfer_metrics() == {"last_h2d_time_ms": 1.0}

        worker.shutdown_weight_transfer_engine()
        fake_sync.shutdown.assert_called_once()

    def test_init_uses_worker_dp_attrs_without_fallback(self):
        cfg, worker = self._make_raiden_worker(tp_size=2)
        cfg.parallel_config.data_parallel_index = 3
        fake_sync = MagicMock(
            metadata_dict=MagicMock(return_value={"unit": {"job_replica_id": "3"}})
        )
        with (
            patch(
                "vllm_torchtpu.worker.tpu_worker.get_tensor_model_parallel_world_size",
                return_value=2,
            ),
            patch(
                "vllm_torchtpu.worker.tpu_worker.get_tensor_model_parallel_rank",
                return_value=0,
            ),
            patch(
                "vllm_torchtpu.weight_sync.raiden_worker_sync.RaidenWorkerSync",
                return_value=fake_sync,
            ) as mock_single,
        ):
            worker.init_weight_transfer_engine(
                {"worker_index": 0, "parallelism": 4, "job_name": "rollout"}
            )
        assert mock_single.call_args.kwargs["coords"].dp_rank == 0
        assert mock_single.call_args.kwargs["coords"].dp_size == 1

        worker.shutdown_weight_transfer_engine()
        worker._dp_rank = 1
        worker._dp_size = 2
        with (
            patch(
                "vllm_torchtpu.worker.tpu_worker.get_tensor_model_parallel_world_size",
                return_value=2,
            ),
            patch(
                "vllm_torchtpu.worker.tpu_worker.get_tensor_model_parallel_rank",
                return_value=1,
            ),
            patch(
                "vllm_torchtpu.weight_sync.raiden_worker_sync.RaidenWorkerSync",
                return_value=fake_sync,
            ) as mock_multi,
        ):
            worker.init_weight_transfer_engine(
                {"worker_index": 0, "parallelism": 4, "job_name": "rollout"}
            )
        assert mock_multi.call_args.kwargs["coords"].dp_rank == 1
        assert mock_multi.call_args.kwargs["coords"].dp_size == 2

    def test_init_reads_additional_config_reuses_binding_and_handles_abort(self):
        from vllm_torchtpu.weight_sync import raiden_worker_sync

        cfg, worker = self._make_raiden_worker(tp_size=2)
        cfg.additional_config = {
            raiden_worker_sync.RAIDEN_RL_PARALLELISM_KEY: 8,
            raiden_worker_sync.RAIDEN_RL_AUTO_H2D_KEY: False,
            raiden_worker_sync.RAIDEN_RL_BIND_IP_KEY: "10.0.0.9",
            raiden_worker_sync.RAIDEN_RL_VERIFY_WEIGHTS_KEY: True,
        }

        class RMSNorm(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(
                    torch.ones(8, dtype=torch.bfloat16),
                    requires_grad=False,
                )

        model = torch.nn.Module()
        model.norm = RMSNorm()
        worker.model_runner.get_model.return_value = model
        worker.weight_transfer_engine.model = model

        ws_inst = MagicMock()
        ws_inst.num_shards = 1
        ws_inst.local_port = 19500
        ws_inst.listener_port = 29500
        ws_inst.get_local_endpoints.return_value = [
            {"endpoint": "10.0.0.1:19500", "shards": [0]}
        ]
        ws_cls = MagicMock(return_value=ws_inst)

        with (
            patch(
                "vllm_torchtpu.worker.tpu_worker.get_tensor_model_parallel_world_size",
                return_value=2,
            ),
            patch(
                "vllm_torchtpu.worker.tpu_worker.get_tensor_model_parallel_rank",
                return_value=0,
            ),
            patch.object(
                raiden_worker_sync,
                "_ws_lib",
                SimpleNamespace(WeightSynchronizer=ws_cls),
            ),
            patch.object(raiden_worker_sync, "_check_bindable"),
            patch("vllm_torchtpu.utils.synchronize_device"),
        ):
            worker.init_weight_transfer_engine({})
            first_sync = worker.weight_transfer_engine._sync
            assert first_sync is not None
            assert ws_cls.call_args.kwargs["parallelism"] == 8
            assert ws_cls.call_args.kwargs["auto_h2d"] is False
            assert ws_cls.call_args.kwargs["bind_ip"] == "10.0.0.9"
            # Re-binding with matching resolved config reuses the sync.
            worker.init_weight_transfer_engine({})
            assert worker.weight_transfer_engine._sync is first_sync
            assert ws_cls.call_count == 1
            ws_inst.shutdown.assert_not_called()

            # Pre-H2D abort without update_weights is allowed when auto_h2d=False.
            worker.start_weight_update()
            worker.finish_weight_update()
            assert not worker.has_incomplete_weight_update()

            # Checksums computed when additional_config verify_weights=True,
            # exposed via get_weight_transfer_checksums(), and update_weights
            # commits explicit sync.h2d().
            worker.start_weight_update()
            worker.update_weights({"uuid": 1})
            ws_inst.h2d.assert_called_once_with()
            checksums = worker.get_weight_transfer_checksums()
            assert checksums["__tensor_count__"] == 1
            assert checksums["norm.weight"] == pytest.approx(8.0)
            assert checksums["__grand_total__"] == pytest.approx(8.0)
            with pytest.raises(RuntimeError, match="active weight update"):
                worker.init_weight_transfer_engine({"parallelism": 4})
            worker.finish_weight_update()

            # Pointer drift fails in start_weight_update before session opens
            # and recovers after rebinding via init_weight_transfer_engine.
            old_ptr = model.norm.weight.data.data_ptr()
            model.norm.weight.data = model.norm.weight.data.clone()
            new_ptr = model.norm.weight.data.data_ptr()
            assert new_ptr != old_ptr
            with pytest.raises(RuntimeError, match="storage pointer changed"):
                worker.start_weight_update()
            assert not worker.has_incomplete_weight_update()
            ws_inst.bind_weights.assert_not_called()
            worker.init_weight_transfer_engine({})
            ws_inst.bind_weights.assert_called_once()
            rebound_ptrs = {
                t.data_ptr()
                for group in ws_inst.bind_weights.call_args.args[0]
                for t in group
            }
            assert new_ptr in rebound_ptrs
            assert old_ptr not in rebound_ptrs
            worker.start_weight_update()
            worker.update_weights({"uuid": 2})
            worker.finish_weight_update()

            # Explicit init_info overrides additional_config and recreates sync.
            worker.init_weight_transfer_engine(
                {"parallelism": 4, "auto_h2d": True, "verify_weights": False}
            )
            assert worker.weight_transfer_engine._sync is not first_sync
            assert ws_cls.call_args.kwargs["parallelism"] == 4
            assert ws_cls.call_args.kwargs["auto_h2d"] is True
            assert ws_cls.call_count == 2
            ws_inst.shutdown.assert_called_once()
            worker.start_weight_update()
            worker.update_weights({"uuid": 3})
            assert worker.get_weight_transfer_checksums() == {}
            worker.update_weights({"uuid": 4, "verify_weights": True})
            assert worker.get_weight_transfer_checksums()["__tensor_count__"] == 1
            worker.finish_weight_update()

    def test_init_cleans_up_on_failure_and_preserves_existing_on_rebind_error(self):
        _, worker = self._make_raiden_worker(tp_size=2)
        failing_sync = MagicMock()
        failing_sync.metadata_dict.side_effect = RuntimeError("meta failed")
        with (
            patch(
                "vllm_torchtpu.worker.tpu_worker.get_tensor_model_parallel_world_size",
                return_value=2,
            ),
            patch(
                "vllm_torchtpu.worker.tpu_worker.get_tensor_model_parallel_rank",
                return_value=0,
            ),
            patch(
                "vllm_torchtpu.weight_sync.raiden_worker_sync.RaidenWorkerSync",
                return_value=failing_sync,
            ) as mock_cls,
            pytest.raises(RuntimeError, match="meta failed"),
        ):
            worker.init_weight_transfer_engine(
                {
                    "job_name": "rollout",
                    "auto_h2d": False,
                    "bind_ip": "10.0.0.2",
                    "verify_weights": True,
                }
            )
        assert mock_cls.call_args.kwargs["auto_h2d"] is False
        assert mock_cls.call_args.kwargs["bind_ip"] == "10.0.0.2"
        failing_sync.shutdown.assert_called_once()
        assert worker.weight_transfer_engine._sync is None

        # Failed rebind on matching sync does not shut down the existing sync.
        existing = MagicMock()
        existing.matches_binding.return_value = True
        existing.bind.side_effect = RuntimeError("rebind failed")
        worker.weight_transfer_engine._sync = existing
        with (
            patch(
                "vllm_torchtpu.worker.tpu_worker.get_tensor_model_parallel_world_size",
                return_value=2,
            ),
            patch(
                "vllm_torchtpu.worker.tpu_worker.get_tensor_model_parallel_rank",
                return_value=0,
            ),
            pytest.raises(RuntimeError, match="rebind failed"),
        ):
            worker.init_weight_transfer_engine({})
        existing.shutdown.assert_not_called()

    def test_shutdown_releases_engine_and_calls_super_even_on_error(self):
        from vllm.v1.worker.worker_base import WorkerBase

        _, worker = self._make_raiden_worker(tp_size=2)
        fake_sync = MagicMock()
        worker.weight_transfer_engine._sync = fake_sync
        worker.start_weight_update()
        assert worker.has_incomplete_weight_update() is True

        with patch.object(WorkerBase, "shutdown") as mock_base_shutdown:
            worker.shutdown()

        fake_sync.shutdown.assert_called_once()
        worker.model_runner.close_routed_experts.assert_called_once_with()
        mock_base_shutdown.assert_called_once_with()
        assert worker.weight_transfer_engine is None
        assert worker.has_incomplete_weight_update() is False

        # Shutdown still calls close_routed_experts() and super().shutdown()
        # when engine.shutdown() raises.
        _, err_worker = self._make_raiden_worker(tp_size=1)
        err_sync = MagicMock()
        err_sync.shutdown.side_effect = RuntimeError("native close failed")
        err_worker.weight_transfer_engine._sync = err_sync
        err_worker.start_weight_update()
        with (
            patch.object(WorkerBase, "shutdown") as super_shutdown,
            pytest.raises(RuntimeError, match="native close failed"),
        ):
            err_worker.shutdown()
        err_worker.model_runner.close_routed_experts.assert_called_once_with()
        super_shutdown.assert_called_once_with()
        assert err_worker.weight_transfer_engine is None

    def test_init_rejects_serving_megakernel_and_default_parallelism(self):
        from vllm_torchtpu.megakernel.adapter import MegakernelUnsupported
        from vllm_torchtpu.weight_sync.raiden_worker_sync import (
            DEFAULT_RAIDEN_PARALLELISM,
        )

        _, mk_worker = self._make_raiden_worker(tp_size=2)
        mk_worker.model_runner._megakernel = SimpleNamespace(serving=True)
        with pytest.raises(MegakernelUnsupported, match="weight_update"):
            mk_worker.init_weight_transfer_engine({})

        # Sequence-parallel linears hold load-time replicas of the other
        # ranks' shards, which an in-place update would leave stale.
        _, sp_worker = self._make_raiden_worker(tp_size=2)
        sp_linear = SequenceParallelLinear.__new__(SequenceParallelLinear)
        torch.nn.Module.__init__(sp_linear)
        with (
            patch.object(
                sp_worker, "get_model", return_value=torch.nn.Sequential(sp_linear)
            ),
            pytest.raises(NotImplementedError, match="stale"),
        ):
            sp_worker.init_weight_transfer_engine({})

        _, worker = self._make_raiden_worker(tp_size=2)
        fake_sync = MagicMock()
        fake_sync.auto_h2d = False
        fake_sync.matches_binding.return_value = True
        fake_sync.metadata_dict.return_value = {"unit": {"job_replica_id": "0"}}
        with (
            patch(
                "vllm_torchtpu.worker.tpu_worker.get_tensor_model_parallel_world_size",
                return_value=2,
            ),
            patch(
                "vllm_torchtpu.worker.tpu_worker.get_tensor_model_parallel_rank",
                return_value=0,
            ),
            patch(
                "vllm_torchtpu.weight_sync.raiden_worker_sync.RaidenWorkerSync",
                return_value=fake_sync,
            ) as mock_cls,
        ):
            worker.init_weight_transfer_engine(
                {"job_name": "rollout", "parallelism": None}
            )
        assert mock_cls.call_args.kwargs["parallelism"] == DEFAULT_RAIDEN_PARALLELISM

    @pytest.mark.parametrize(
        "target, attr, value, match",
        [
            ("parallel", "pipeline_parallel_size", 2, "PP"),
            ("parallel", "prefill_context_parallel_size", 2, "PCP"),
            ("vllm", "lora_config", SimpleNamespace(max_loras=1), "LoRA"),
            (
                "vllm",
                "speculative_config",
                SimpleNamespace(method="mtp"),
                "Speculative",
            ),
        ],
    )
    def test_init_rejects_unsupported_modes(
        self, target: str, attr: str, value: object, match: str
    ):
        from vllm_torchtpu.weight_sync import raiden_worker_sync

        cfg, worker = self._make_raiden_worker(tp_size=2)
        setattr(cfg.parallel_config if target == "parallel" else cfg, attr, value)
        with (
            patch(
                "vllm_torchtpu.worker.tpu_worker.get_tensor_model_parallel_world_size",
                return_value=2,
            ),
            patch(
                "vllm_torchtpu.worker.tpu_worker.get_tensor_model_parallel_rank",
                return_value=0,
            ),
            patch.object(
                raiden_worker_sync,
                "_ws_lib",
                SimpleNamespace(WeightSynchronizer=MagicMock()),
            ),
            pytest.raises(NotImplementedError, match=match),
        ):
            worker.init_weight_transfer_engine({})

    def test_failed_update_weights_keeps_session_incomplete_until_retry_succeeds(self):
        _, worker = self._make_raiden_worker(tp_size=1)
        fake_sync = MagicMock()
        fake_sync.auto_h2d = False
        fake_sync.h2d.side_effect = [RuntimeError("dma timeout"), None]
        worker.weight_transfer_engine._sync = fake_sync

        worker.start_weight_update()
        with pytest.raises(RuntimeError, match="dma timeout"):
            worker.update_weights({"uuid": 1})
        assert worker.has_incomplete_weight_update()

        with pytest.raises(RuntimeError, match="failed update_weights"):
            worker.finish_weight_update()
        assert worker.has_incomplete_weight_update()

        # Subsequent successful update_weights clears the failure flag.
        worker.update_weights({"uuid": 2})
        worker.finish_weight_update()
        assert not worker.has_incomplete_weight_update()

    def test_delta_layers_forwarded_and_metrics_separate_from_checksums(self):
        _, worker = self._make_raiden_worker(tp_size=1)
        fake_sync = MagicMock()
        fake_sync.auto_h2d = False
        fake_sync.delta_enabled = False
        fake_sync.matches_binding.return_value = True
        fake_sync.checksums.return_value = {"__grand_total__": 1.0}
        fake_sync.metrics.return_value = {
            "last_h2d_time_ms": 2.5,
            "h2d_tail_ms": 2.5,
        }
        fake_sync.resolve_delta_layers.side_effect = ValueError("bad delta_layers")
        delta = {"model.norm.weight": {"capacity": 8, "trainer_shards": [1]}}
        with (
            patch(
                "vllm_torchtpu.worker.tpu_worker.get_tensor_model_parallel_world_size",
                return_value=1,
            ),
            patch(
                "vllm_torchtpu.worker.tpu_worker.get_tensor_model_parallel_rank",
                return_value=0,
            ),
            patch(
                "vllm_torchtpu.weight_sync.raiden_worker_sync.RaidenWorkerSync",
                return_value=fake_sync,
            ) as mock_cls,
        ):
            # Delta OFF: delta_layers is omitted from RaidenWorkerSync.
            worker.init_weight_transfer_engine({"job_name": "rollout"})
            assert "delta_layers" not in mock_cls.call_args.kwargs
            # Delta ON: delta_layers is forwarded to RaidenWorkerSync.
            worker.weight_transfer_engine._sync = None
            worker.init_weight_transfer_engine(
                {"job_name": "rollout", "delta_layers": delta}
            )
            assert mock_cls.call_args.kwargs["delta_layers"] == delta
            # Invalid re-init spec fails before tearing down the live binding.
            bad = {"x": {"capacity": 1}}
            with pytest.raises(ValueError, match="delta_layers"):
                worker.init_weight_transfer_engine(
                    {"job_name": "rollout", "delta_layers": bad}
                )
            fake_sync.resolve_delta_layers.assert_called_once_with(bad)
            fake_sync.shutdown.assert_not_called()

        # Checksums stay empty when verify_weights=False; metrics live on
        # get_weight_transfer_metrics().
        worker.start_weight_update()
        worker.update_weights({"uuid": 1})
        assert worker.get_weight_transfer_checksums() == {}
        assert worker.get_weight_transfer_metrics()["h2d_tail_ms"] == 2.5
        worker.update_weights({"uuid": 2, "verify_weights": True})
        assert worker.get_weight_transfer_checksums() == {"__grand_total__": 1.0}
        worker.finish_weight_update()

    def test_get_weight_mesh_shapes_is_read_only(self):
        from tests.weight_sync._fakes import Qwen2ForCausalLM
        from vllm_torchtpu.weight_sync import raiden_worker_sync

        cfg, worker = self._make_raiden_worker(tp_size=2, with_engine=False)
        model = Qwen2ForCausalLM(tp_size=2)
        worker.model_runner.get_model.return_value = model
        with (
            patch(
                "vllm_torchtpu.worker.tpu_worker.get_tensor_model_parallel_world_size",
                return_value=2,
            ),
            patch(
                "vllm_torchtpu.worker.tpu_worker.get_tensor_model_parallel_rank",
                return_value=1,
            ),
            patch.object(raiden_worker_sync, "_get_ws_lib") as mock_ws_lib,
        ):
            shapes = worker.get_weight_mesh_shapes()
        # Works without a configured engine and never touches tpu_sync.
        mock_ws_lib.assert_not_called()
        assert shapes["model.embed_tokens.weight"] == [2, 1]
        assert shapes["model.layers.0.self_attn.qkv_proj.weight"] == [1, 2]
        assert shapes["model.layers.0.input_layernorm.weight"] == [1]


class _SleepTestModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(4, 2, bias=False)
        self.head = torch.nn.Parameter(torch.arange(4, dtype=torch.float32))
        self.register_buffer("rotary", torch.ones(6, dtype=torch.float32))


def _make_sleep_worker(
    *,
    enable_sleep_mode: bool = True,
    preserve_patterns: list[str] | None = None,
    enable_nccl_comm_suspend: bool = False,
    draft_model: torch.nn.Module | None = None,
    kv_caches: list[torch.Tensor] | None = None,
) -> tuple[TPUWorker, _SleepTestModel, list[torch.Tensor]]:
    model = _SleepTestModel()
    caches = [torch.ones((2, 4))] if kv_caches is None else kv_caches

    worker = TPUWorker.__new__(TPUWorker)
    worker._sleep_state = None
    worker.model_config = SimpleNamespace(
        enable_sleep_mode=enable_sleep_mode,
        sleep_preserve_parameter_names=list(preserve_patterns or []),
        enable_nccl_comm_suspend=enable_nccl_comm_suspend,
    )
    worker.model_runner = SimpleNamespace(
        device=torch.device("cpu"),
        get_model=lambda: model,
        get_draft_model=lambda: draft_model,
        get_kv_cache_tensors=lambda: list(caches),
    )
    return worker, model, caches


@pytest.fixture
def fake_accelerator():
    """Patch torch.accelerator for CPU-host worker sleep tests."""
    gib = 2**30
    readings_iter = iter([(10 * gib, 16 * gib), (14 * gib, 16 * gib)])

    def _set_readings(readings: list[tuple[int, int]]) -> None:
        nonlocal readings_iter
        readings_iter = iter(readings)

    with (
        patch.object(torch.accelerator, "synchronize") as mock_sync,
        patch.object(
            torch.accelerator,
            "get_memory_info",
            side_effect=lambda: next(readings_iter),
        ) as mock_mem,
    ):
        yield SimpleNamespace(
            synchronize=mock_sync,
            get_memory_info=mock_mem,
            set_readings=_set_readings,
        )


class TestRunnerSleepAccessors:
    def test_get_draft_model_accepts_dflash_eagle3_and_subclasses(self) -> None:
        from vllm_torchtpu.runner.vllm_v1.spec_decode.ngram_proposer import (
            NgramProposer,
        )
        from vllm_torchtpu.spec_decode.dflash import DFlashProposer
        from vllm_torchtpu.spec_decode.eagle3 import Eagle3Proposer

        class _CustomEagle(Eagle3Proposer):
            pass

        draft = torch.nn.Linear(2, 2)
        runner = TPUModelRunner.__new__(TPUModelRunner)

        runner.drafter = None
        assert runner.get_draft_model() is None

        ngram = NgramProposer.__new__(NgramProposer)
        runner.drafter = ngram
        assert runner.get_draft_model() is None

        for cls in (DFlashProposer, Eagle3Proposer, _CustomEagle):
            proposer = cls.__new__(cls)
            proposer.draft_model = None
            runner.drafter = proposer
            assert runner.get_draft_model() is None

            proposer.draft_model = draft
            assert runner.get_draft_model() is draft

    def test_get_kv_cache_tensors_includes_bundle_raw_and_deduplicates(self) -> None:
        bundle = torch.zeros((2, 2, 4))
        view0 = bundle[:, 0]
        view1 = bundle[:, 1]
        raw = torch.zeros((2, 4))
        extra = torch.zeros((2, 4))

        runner = TPUModelRunner.__new__(TPUModelRunner)
        runner._kv_cache_bundle = bundle
        runner.kv_cache_raw_tensors = [raw]
        runner.kv_caches = [view0, view1, raw, extra, view0]

        assert [id(t) for t in runner.get_kv_cache_tensors()] == [
            id(bundle),
            id(raw),
            id(view0),
            id(view1),
            id(extra),
        ]

        runner._kv_cache_bundle = None
        assert [id(t) for t in runner.get_kv_cache_tensors()] == [
            id(raw),
            id(view0),
            id(view1),
            id(extra),
        ]


class TestTPUWorkerSleep:
    def test_flag_off_sleep_and_wake_up_are_noops(self, fake_accelerator) -> None:
        worker, model, caches = _make_sleep_worker(enable_sleep_mode=False)
        before_proj = model.proj.weight.detach().clone()

        with patch.object(tpu_worker.logger, "warning_once") as mock_warn:
            worker.sleep(level=1)
            worker.wake_up()
            worker.wake_up(tags=["weights"])

        mock_warn.assert_called_once()
        fake_accelerator.synchronize.assert_not_called()
        fake_accelerator.get_memory_info.assert_not_called()
        assert worker._sleep_state is None
        assert torch.equal(model.proj.weight, before_proj)
        assert caches[0].numel() == 8

    def test_level1_sleep_releases_and_logs(self, fake_accelerator) -> None:
        draft = _SleepTestModel()
        worker, model, caches = _make_sleep_worker(draft_model=draft)

        with patch.object(tpu_worker.logger, "info") as mock_info:
            worker.sleep(level=1)

        assert worker._sleep_state is not None
        assert fake_accelerator.synchronize.call_count == 2
        assert model.proj.weight.numel() == 0
        assert model.rotary.numel() == 0
        assert draft.proj.weight.numel() == 0
        assert caches[0].numel() == 0
        assert mock_info.call_args_list == [
            call(
                "TPU sleep swapped out %s GiB of weights (%s GiB backed up in CPU, "
                "%s GiB discarded).",
                "0.0",
                "0.0",
                "0.0",
            ),
            call(
                "Sleep mode freed %s GiB memory, %s GiB memory is still in use.",
                "4.0",
                "2.0",
            ),
        ]

    def test_level2_logs_distinct_total_backup_and_discarded_bytes(
        self, fake_accelerator
    ) -> None:
        worker, _, _ = _make_sleep_worker()
        # proj: 32 B + head: 16 B discarded = 48 B; rotary buffer: 24 B backed up.
        with (
            patch.object(tpu_worker, "format_gib", side_effect=lambda b: f"{b}B"),
            patch.object(tpu_worker.logger, "info") as mock_info,
        ):
            worker.sleep(level=2)

        assert mock_info.call_args_list[0] == call(
            "TPU sleep swapped out %s GiB of weights (%s GiB backed up in CPU, "
            "%s GiB discarded).",
            "72B",
            "24B",
            "48B",
        )

    def test_sleep_is_idempotent_while_asleep(self, fake_accelerator) -> None:
        worker, _, _ = _make_sleep_worker()
        worker.sleep(level=1)
        recorded_state = worker._sleep_state

        with patch.object(tpu_worker.logger, "warning") as mock_warn:
            worker.sleep(level=2)
        mock_warn.assert_called_once()
        assert fake_accelerator.synchronize.call_count == 2
        assert worker._sleep_state is recorded_state

    def test_wake_up_raises_not_implemented_while_asleep(
        self, fake_accelerator
    ) -> None:
        worker, _, _ = _make_sleep_worker()
        worker.sleep(level=1)

        with pytest.raises(NotImplementedError, match="wake_up"):
            worker.wake_up()

    def test_wake_up_while_awake_with_flag_on_is_noop_and_shutdown_clears_state(
        self, fake_accelerator
    ) -> None:
        worker, _, _ = _make_sleep_worker(enable_sleep_mode=True)
        worker.wake_up()
        worker.sleep(level=1)
        assert worker._sleep_state is not None

        worker.weight_transfer_engine = None
        worker.model_runner = None
        with patch.object(tpu_worker.WorkerBase, "shutdown"):
            worker.shutdown()
        assert worker._sleep_state is None

    def test_id_shared_target_and_draft_parameter_is_not_prefixed_with_draft(
        self, fake_accelerator
    ) -> None:
        draft = torch.nn.Module()
        worker, model, _ = _make_sleep_worker(
            preserve_patterns=["draft.*"], draft_model=draft
        )
        # Reusing the exact same nn.Parameter object deduplicates by id(), so
        # draft.* neither matches it nor triggers the draft discard warning.
        draft.register_parameter("shared_head", model.head)

        with patch.object(tpu_worker.logger, "warning_once") as mock_warn:
            worker.sleep(level=2)

        mock_warn.assert_not_called()
        assert worker._sleep_state is not None
        by_id = {
            id(v.tensor): rec for rec in worker._sleep_state.weights for v in rec.views
        }
        assert by_id[id(model.head)].host_backup is None

    def test_multi_region_storage_alias_fails_atomically(
        self, fake_accelerator
    ) -> None:
        worker, model, caches = _make_sleep_worker()
        base = torch.arange(8.0)
        model.register_parameter(
            "s0", torch.nn.Parameter(base[:4], requires_grad=False)
        )
        model.register_parameter(
            "s1", torch.nn.Parameter(base[4:], requires_grad=False)
        )
        before_proj = model.proj.weight.detach().clone()

        with pytest.raises(
            NotImplementedError, match="different regions, layouts, or dtypes"
        ):
            worker.sleep(level=1)

        assert worker._sleep_state is None
        assert torch.equal(model.proj.weight, before_proj)
        assert caches[0].numel() == 8

    @pytest.mark.parametrize("level", [0, 3])
    def test_non_level2_offloads_like_level1(
        self, fake_accelerator, level: int
    ) -> None:
        worker, _, _ = _make_sleep_worker()
        worker.sleep(level=level)

        assert worker._sleep_state is not None
        assert all(rec.host_backup is not None for rec in worker._sleep_state.weights)

    def test_level2_preserves_matched_globs_and_shared_storage(
        self, fake_accelerator
    ) -> None:
        draft = torch.nn.Module()
        worker, model, _ = _make_sleep_worker(
            preserve_patterns=["draft.*"], draft_model=draft
        )
        # Share storage with target head via a separate Parameter wrapper (MTP).
        draft.register_parameter(
            "shared_head", torch.nn.Parameter(model.head.data, requires_grad=False)
        )
        expected_head = model.head.detach().clone()

        with patch.object(tpu_worker.logger, "warning_once") as mock_warn:
            worker.sleep(level=2)

        mock_warn.assert_not_called()
        assert worker._sleep_state is not None
        by_id = {
            id(v.tensor): rec for rec in worker._sleep_state.weights for v in rec.views
        }
        assert by_id[id(model.proj.weight)].host_backup is None
        assert by_id[id(model.head)] is by_id[id(draft.shared_head)]
        assert by_id[id(model.head)].host_backup is not None
        assert torch.equal(by_id[id(model.head)].host_backup, expected_head)
        assert by_id[id(model.rotary)].host_backup is not None

    def test_level2_leaves_meta_and_empty_parameters_untouched(
        self, fake_accelerator
    ) -> None:
        worker, model, _ = _make_sleep_worker(preserve_patterns=["head", "meta_keep"])
        model.register_parameter(
            "meta_keep",
            torch.nn.Parameter(torch.empty(4, device="meta"), requires_grad=False),
        )
        model.register_parameter(
            "meta_drop",
            torch.nn.Parameter(torch.empty(4, device="meta"), requires_grad=False),
        )
        model.register_parameter(
            "empty_p",
            torch.nn.Parameter(torch.empty(0), requires_grad=False),
        )
        expected_head = model.head.detach().clone()

        worker.sleep(level=2)

        assert worker._sleep_state is not None
        by_id = {
            id(v.tensor): rec for rec in worker._sleep_state.weights for v in rec.views
        }
        assert model.proj.weight.numel() == 0
        assert by_id[id(model.proj.weight)].host_backup is None
        assert model.head.numel() == 0
        assert by_id[id(model.head)].host_backup is not None
        assert torch.equal(by_id[id(model.head)].host_backup, expected_head)
        assert model.meta_keep.device.type == "meta"
        assert model.meta_keep.shape == (4,)
        assert model.meta_drop.device.type == "meta"
        assert model.meta_drop.shape == (4,)
        assert model.empty_p.device.type == "cpu"
        assert model.empty_p.numel() == 0
        assert id(model.meta_keep) not in by_id
        assert id(model.meta_drop) not in by_id
        assert id(model.empty_p) not in by_id

    def test_level2_unmatched_glob_raises_atomically(self, fake_accelerator) -> None:
        worker, model, caches = _make_sleep_worker(preserve_patterns=["missing.*"])
        before = model.proj.weight.detach().clone()

        with pytest.raises(ValueError, match="No parameter matches sleep retention"):
            worker.sleep(level=2)

        assert worker._sleep_state is None
        assert torch.equal(model.proj.weight, before)
        assert caches[0].numel() == 8

    def test_level2_draft_glob_exempt_without_draft_model(
        self, fake_accelerator
    ) -> None:
        # "draft.*" is exempt when there is no draft model (matches gpu_worker.Worker).
        worker, model, _ = _make_sleep_worker(preserve_patterns=["draft.*"])
        worker.sleep(level=2)
        assert worker._sleep_state is not None
        by_id = {
            id(v.tensor): rec for rec in worker._sleep_state.weights for v in rec.views
        }
        assert by_id[id(model.proj.weight)].host_backup is None
        assert by_id[id(model.head)].host_backup is None
        assert by_id[id(model.rotary)].host_backup is not None

    def test_level2_warns_only_when_no_pattern_matches_draft(
        self, fake_accelerator
    ) -> None:
        draft = _SleepTestModel()
        worker, _, _ = _make_sleep_worker(preserve_patterns=["head"], draft_model=draft)
        with patch.object(tpu_worker.logger, "warning_once") as mock_warn:
            worker.sleep(level=2)
        mock_warn.assert_called_once()
        assert "draft model weights" in mock_warn.call_args[0][0]

        # When at least one draft parameter matches, gpu_worker.Worker does not warn.
        draft2 = _SleepTestModel()
        worker2, _, _ = _make_sleep_worker(
            preserve_patterns=["draft.head"], draft_model=draft2
        )
        gib = 2**30
        fake_accelerator.set_readings([(10 * gib, 16 * gib), (14 * gib, 16 * gib)])
        with patch.object(tpu_worker.logger, "warning_once") as mock_warn2:
            worker2.sleep(level=2)
        mock_warn2.assert_not_called()

    def test_nccl_comm_suspend_warns_once_and_sleeps(self, fake_accelerator) -> None:
        worker, model, _ = _make_sleep_worker(enable_nccl_comm_suspend=True)
        with patch.object(tpu_worker.logger, "warning_once") as mock_warn:
            worker.sleep(level=1)

        mock_warn.assert_called_once()
        assert "enable_nccl_comm_suspend" in mock_warn.call_args[0][0]
        assert worker._sleep_state is not None
        assert model.proj.weight.numel() == 0

    def test_negative_freed_bytes_warns_instead_of_raising(
        self, fake_accelerator
    ) -> None:
        gib = 2**30
        fake_accelerator.set_readings([(12 * gib, 16 * gib), (10 * gib, 16 * gib)])
        worker, model, _ = _make_sleep_worker()

        with patch.object(tpu_worker.logger, "warning") as mock_warn:
            worker.sleep(level=1)

        assert worker._sleep_state is not None
        assert model.proj.weight.numel() == 0
        mock_warn.assert_called_once_with(
            "Sleep mode observed negative freed memory (%s GiB); "
            "%s GiB memory is still in use.",
            "-2.0",
            "6.0",
        )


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
                    model_config=None,
                    parallel_config=ParallelConfig(numa_bind=False),
                    additional_config={},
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
