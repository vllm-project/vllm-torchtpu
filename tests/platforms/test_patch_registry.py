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
"""Checks staged patch execution without importing the TPU runtime."""

import contextlib
import importlib.util
import logging
import multiprocessing
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import get_args
from unittest.mock import Mock

import pytest
from vllm.config.parallel import ParallelConfig

import vllm_torchtpu.envs as envs
from vllm_torchtpu import _patch_sequence_parallel_moe_admission
from vllm_torchtpu.distributed.group_device import patch_group_coordinator_device

_REGISTRY_PATH = (
    Path(__file__).resolve().parents[2] / "src/vllm_torchtpu/patch_registry.py"
)


def _load_registry():
    name = "_test_tpu_patch_registry"
    spec = importlib.util.spec_from_file_location(name, _REGISTRY_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def registry(monkeypatch):
    module = _load_registry()
    callbacks = ModuleType("_test_patch_callbacks")
    monkeypatch.setitem(sys.modules, callbacks.__name__, callbacks)
    module.PATCHES = ()
    yield module, callbacks
    sys.modules.pop(module.__name__, None)


def _patch(registry, callbacks, name, stages, **kwargs):
    patch = registry.Patch(f"{callbacks.__name__}:{name}", stages, **kwargs)
    registry.PATCHES += (patch,)
    return patch


@contextlib.contextmanager
def captured_records(logger):
    """Collect the INFO records emitted on `logger`.

    Deliberately not pytest's `caplog`: vLLM's dictConfig sets
    `propagate=False` on the `vllm` logger, so records from its children never
    reach the root logger where `caplog` installs its handler. Any test that
    imports vLLM first leaves this one capturing nothing.
    """
    records: list[logging.LogRecord] = []
    handler = logging.Handler(logging.INFO)
    handler.emit = records.append
    old_level = logger.level
    # Another test may have raised the level or called logging.disable();
    # either drops the record before any handler runs.
    old_disable = logging.root.manager.disable
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logging.disable(logging.NOTSET)
    try:
        yield records
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
        logging.disable(old_disable)


def test_order_and_idempotence_across_stages(registry):
    reg, callbacks = registry
    seen = []
    callbacks.first = lambda: seen.append("first")
    callbacks.second = lambda: seen.append("second")
    callbacks.worker = lambda: seen.append("worker")
    _patch(reg, callbacks, "first", ("platform_activation", "worker_init"))
    _patch(reg, callbacks, "second", ("platform_activation", "engine_core"))
    _patch(reg, callbacks, "worker", ("worker_init",))
    with captured_records(reg._logger) as records:
        reg.apply("platform_activation")
        reg.apply("engine_core")
        reg.apply("worker_init")
        reg.apply("worker_init")
    assert seen == ["first", "second", "worker"]
    assert len(records) == 2


def test_failed_patch_retries_without_repeating_completed_patches(registry):
    reg, callbacks = registry
    callbacks.first = Mock()
    callbacks.failing = Mock(side_effect=[RuntimeError("unavailable"), None])
    callbacks.last = Mock()
    for name in ("first", "failing", "last"):
        _patch(reg, callbacks, name, ("worker_init",))
    with pytest.raises(RuntimeError, match="unavailable"):
        reg.apply("worker_init")
    callbacks.last.assert_not_called()
    reg.apply("worker_init")
    callbacks.first.assert_called_once_with()
    assert callbacks.failing.call_count == 2
    callbacks.last.assert_called_once_with()


def test_nonmatching_model_does_not_consume_patch(registry):
    reg, callbacks = registry
    callbacks.model = Mock(side_effect=lambda model_config: model_config.enabled)
    patch = _patch(
        reg,
        callbacks,
        "model",
        ("platform_activation", "model_load"),
        model_config=True,
    )
    reg.apply("platform_activation", model_config=SimpleNamespace(enabled=False))
    assert patch.target not in reg._applied
    config = SimpleNamespace(enabled=True)
    reg.apply("model_load", model_config=config)
    reg.apply("model_load", model_config=config)
    assert callbacks.model.call_count == 2
    callbacks.model.assert_called_with(model_config=config)


def test_refreshes_late_bindings_without_reinstalling(registry):
    reg, callbacks = registry
    callbacks.install = Mock()
    bindings = {}
    callbacks.refresh = lambda: bindings.update(late="patched")
    _patch(
        reg,
        callbacks,
        "install",
        ("platform_activation", "engine_core"),
        refresh=f"{callbacks.__name__}:refresh",
    )
    reg.apply("platform_activation")
    bindings["late"] = "original"
    reg.apply("engine_core")
    callbacks.install.assert_called_once_with()
    assert bindings["late"] == "patched"


def test_refresh_failure_does_not_reinstall_wrapper(registry):
    reg, callbacks = registry
    callbacks.install = Mock()
    callbacks.refresh = Mock(side_effect=[RuntimeError("refresh"), None])
    _patch(
        reg,
        callbacks,
        "install",
        ("engine_core",),
        refresh=f"{callbacks.__name__}:refresh",
    )
    reg.apply("engine_core")
    with pytest.raises(RuntimeError, match="refresh"):
        reg.apply("engine_core")
    reg.apply("engine_core")
    callbacks.install.assert_called_once_with()
    assert callbacks.refresh.call_count == 2


def test_import_reentry_preserves_order(registry):
    reg, callbacks = registry
    seen = []

    def first():
        seen.append("start")
        reg.apply("platform_activation")
        seen.append("end")

    callbacks.first = first
    callbacks.second = lambda: seen.append("second")
    _patch(reg, callbacks, "first", ("platform_activation",))
    _patch(reg, callbacks, "second", ("platform_activation",))
    reg.apply("platform_activation")
    assert seen == ["start", "end", "second"]


def test_concurrent_application_installs_once(registry):
    reg, callbacks = registry
    callbacks.install = Mock()
    _patch(reg, callbacks, "install", ("worker_init",))
    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(reg.apply, ["worker_init"] * 16))
    callbacks.install.assert_called_once_with()


def test_invalid_stage_is_rejected(registry):
    reg, _ = registry
    with pytest.raises(ValueError, match="Unknown TPU patch stage"):
        reg.apply("worker")


def test_every_declared_stage_is_accepted(registry):
    reg, callbacks = registry
    seen = []
    for stage in get_args(reg.Stage):
        setattr(callbacks, stage, lambda stage=stage: seen.append(stage))
        _patch(reg, callbacks, stage, (stage,))
        reg.apply(stage)
    assert seen == list(get_args(reg.Stage))


def test_vllm_config_is_forwarded_when_requested(registry):
    reg, callbacks = registry
    callbacks.with_cfg = Mock()
    callbacks.without_cfg = Mock()
    _patch(
        reg,
        callbacks,
        "with_cfg",
        ("platform_activation",),
        model_config=True,
        vllm_config=True,
    )
    _patch(
        reg,
        callbacks,
        "without_cfg",
        ("platform_activation",),
        model_config=True,
        vllm_config=False,
    )
    model_cfg = object()
    vllm_cfg = object()
    reg.apply("platform_activation", model_config=model_cfg, vllm_config=vllm_cfg)
    callbacks.with_cfg.assert_called_once_with(
        model_config=model_cfg, vllm_config=vllm_cfg
    )
    callbacks.without_cfg.assert_called_once_with(model_config=model_cfg)


def test_manifest_preserves_lifecycle_dependencies():
    reg = _load_registry()
    targets = [p.target for p in reg.PATCHES]
    assert len(targets) == len(set(targets))
    stages = {
        stage: [p.target.split(":")[-1] for p in reg.PATCHES if stage in p.stages]
        for stage in get_args(reg.Stage)
    }
    assert stages["import"] == ["_patch_jax_pallas_fori_lowering"]
    assert stages["pre_register"] == ["_patch_vllm_tpu_runner_validation"]
    assert stages["engine_core"] == [
        "_patch_vllm_hybrid_pcp_block_sizes",
        "_patch_vllm_dcp_fine_prefix_hits",
        "_patch_vllm_mamba_split_scheduler_block_size",
        "_patch_vllm_offloading_config_build",
        "_patch_vllm_offload_all_ranks_kv_bytes",
        "_patch_vllm_offload_fine_prefix_alignment",
        "_patch_vllm_hybrid_kv_load_failure_recovery",
        "_patch_vllm_abort_on_preemption",
        "_patch_vllm_raiden_pd_completion",
        "_patch_vllm_same_step_prefix_hits",
        "_patch_vllm_merge_multimodal_embeddings",
    ]
    assert stages["platform_activation"] == (
        stages["worker_init"] + stages["model_load"]
    )
    assert stages["model_load"] == [
        "maybe_patch_qwen3_vl",
        "maybe_patch_qwen3_vl_video_prompt",
        "maybe_patch_qwen3_next",
        "maybe_patch_qwen2",
        "maybe_patch_qwen3_5_attn_moe_overlap",
        "maybe_patch_gemma4_dense_sequence_parallel",
    ]
    gemma4_patch_entry = next(
        p
        for p in reg.PATCHES
        if p.target.endswith(":maybe_patch_gemma4_dense_sequence_parallel")
    )
    assert gemma4_patch_entry.vllm_config is True
    assert "patch_moe_expert_write_staging" in stages["worker_init"]


def test_plugin_import_sets_environment_before_jax():
    import os
    import subprocess

    source = _REGISTRY_PATH.parent.parent
    env = dict(os.environ, PYTHONPATH=str(source), JAX_PLATFORMS="tpu")
    env.pop("TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS", None)
    code = """
import builtins
import os
import sys
original_import = builtins.__import__
seen = []
def checked_import(name, *args, **kwargs):
    if name == "jax._src.pallas.mosaic":
        assert os.environ["TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS"] == "false"
        assert os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] == "0"
        assert "torch_tpu" not in sys.modules
        seen.append(name)
        raise ImportError("JAX unavailable")
    return original_import(name, *args, **kwargs)
builtins.__import__ = checked_import
import vllm_torchtpu
assert seen == ["jax._src.pallas.mosaic"]
assert "vllm" not in sys.modules
assert "torch_tpu" not in sys.modules
"""  # noqa: E501
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_fork_during_application_retains_completed_patches(registry):
    import os
    from threading import Event, Thread

    reg, callbacks = registry
    started = Event()
    release = Event()
    parent_pid = os.getpid()
    seen = []
    callbacks.completed = lambda: seen.append("completed")

    def pending():
        if os.getpid() == parent_pid:
            started.set()
            assert release.wait(10)
        seen.append("pending")

    callbacks.pending = pending
    _patch(reg, callbacks, "completed", ("worker_init",))
    _patch(reg, callbacks, "pending", ("worker_init",))
    context = multiprocessing.get_context("fork")
    parent, child = context.Pipe(duplex=False)

    def in_child():
        reg.apply("worker_init")
        reg.apply("worker_init")
        child.send(seen)
        child.close()

    thread = Thread(target=reg.apply, args=("worker_init",))
    process = context.Process(target=in_child)
    thread.start()
    try:
        assert started.wait(5)
        process.start()
        child.close()
        release.set()
        assert parent.poll(5), "Fork child is blocked on registry state"
        assert parent.recv() == ["completed", "pending"]
        process.join(5)
        assert process.exitcode == 0
    finally:
        release.set()
        thread.join(5)
        if process.pid is not None and process.is_alive():
            process.terminate()
            process.join(5)
        parent.close()
        child.close()
    assert seen == ["completed", "pending"]


def test_sequence_parallel_moe_admission(monkeypatch):
    # Save original property and guard flag so teardown restores them cleanly
    monkeypatch.setattr(
        ParallelConfig,
        "use_sequence_parallel_moe",
        ParallelConfig.use_sequence_parallel_moe,
    )
    if hasattr(ParallelConfig, "_tpu_no_sp_moe_patch"):
        monkeypatch.setattr(
            ParallelConfig,
            "_tpu_no_sp_moe_patch",
            ParallelConfig._tpu_no_sp_moe_patch,
        )
    else:
        monkeypatch.setattr(
            ParallelConfig,
            "_tpu_no_sp_moe_patch",
            False,
            raising=False,
        )

    # Case 1: envs.TPU_MOE_SEQUENCE_PARALLEL = False
    monkeypatch.setattr(envs, "TPU_MOE_SEQUENCE_PARALLEL", False)
    if hasattr(ParallelConfig, "_tpu_no_sp_moe_patch"):
        del ParallelConfig._tpu_no_sp_moe_patch
    _patch_sequence_parallel_moe_admission()
    cfg = Mock(
        enable_expert_parallel=True, tensor_parallel_size=8, data_parallel_size=1
    )
    assert not ParallelConfig.use_sequence_parallel_moe.fget(cfg)

    # Case 2: envs.TPU_MOE_SEQUENCE_PARALLEL = True
    monkeypatch.setattr(envs, "TPU_MOE_SEQUENCE_PARALLEL", True)
    if hasattr(ParallelConfig, "_tpu_no_sp_moe_patch"):
        del ParallelConfig._tpu_no_sp_moe_patch
    _patch_sequence_parallel_moe_admission()

    # EP=False, TP=8, DP=1 -> False
    cfg_no_ep = Mock(
        enable_expert_parallel=False, tensor_parallel_size=8, data_parallel_size=1
    )
    assert not ParallelConfig.use_sequence_parallel_moe.fget(cfg_no_ep)

    # EP=True, TP=1, DP=1 -> False
    cfg_tp1 = Mock(
        enable_expert_parallel=True, tensor_parallel_size=1, data_parallel_size=1
    )
    assert not ParallelConfig.use_sequence_parallel_moe.fget(cfg_tp1)

    # EP=True, TP=8, DP=2 -> False
    cfg_dp2 = Mock(
        enable_expert_parallel=True, tensor_parallel_size=8, data_parallel_size=2
    )
    assert not ParallelConfig.use_sequence_parallel_moe.fget(cfg_dp2)

    # EP=True, TP=8, DP=1 -> True
    cfg_sp = Mock(
        enable_expert_parallel=True, tensor_parallel_size=8, data_parallel_size=1
    )
    assert ParallelConfig.use_sequence_parallel_moe.fget(cfg_sp)


@pytest.mark.parametrize("use_device_communicator", [True, False])
def test_group_device_is_the_workers_own(monkeypatch, use_device_communicator):
    """Runs vLLM's own GroupCoordinator.__init__, with only torch.distributed
    and the platform stubbed, so a change in how upstream sets `device` or
    `device_communicator` shows up here."""
    import torch
    import vllm.platforms
    from vllm.distributed import parallel_state
    from vllm.distributed.parallel_state import GroupCoordinator

    monkeypatch.setattr(parallel_state, "_groups", {})
    monkeypatch.setattr(torch.distributed, "get_rank", lambda *args: 3)
    monkeypatch.setattr(
        torch.distributed, "new_group", lambda ranks, **kwargs: tuple(ranks)
    )

    class Communicator:
        def __init__(self, *, cpu_group, device, device_group, **kwargs):
            self.device = device

    platform = SimpleNamespace(
        device_name="cpu",
        is_cuda_alike=lambda: False,
        is_xpu=lambda: False,
        is_out_of_tree=lambda: True,
        is_tpu=lambda: False,
        is_cpu=lambda: False,
        use_custom_op_collectives=lambda: False,
        get_device_communicator_cls=lambda: "communicator",
    )
    monkeypatch.setattr(vllm.platforms, "current_platform", platform, raising=False)
    monkeypatch.setattr(
        parallel_state, "resolve_obj_by_qualname", lambda name: Communicator
    )

    # Start from upstream's own __init__, even if the patch is applied.
    upstream_init = getattr(
        GroupCoordinator.__init__, "__wrapped__", GroupCoordinator.__init__
    )
    monkeypatch.setattr(GroupCoordinator, "__init__", upstream_init)
    monkeypatch.setattr(
        GroupCoordinator, "_tpu_group_device_patch", False, raising=False
    )

    def make_group():
        return GroupCoordinator(
            group_ranks=[[0, 1], [2, 3]],
            local_rank=3,
            torch_distributed_backend="gloo",
            use_device_communicator=use_device_communicator,
            group_name="tp",
        )

    # Upstream names the device by local rank: the reason for the patch. If
    # this fails, upstream changed and the patch may no longer be needed.
    assert make_group().device == torch.device("cpu:3")

    patch_group_coordinator_device()
    group = make_group()
    assert group.device == torch.device("cpu")
    assert group.device.index is None
    assert group.ranks == [2, 3]
    if use_device_communicator:
        assert group.device_communicator.device == group.device
    else:
        assert group.device_communicator is None
    # A second application leaves the one wrapper in place.
    installed = GroupCoordinator.__init__
    patch_group_coordinator_device()
    assert GroupCoordinator.__init__ is installed
