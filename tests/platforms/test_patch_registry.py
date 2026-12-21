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

import importlib.util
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
from tests.log_capture import captured_records
from vllm_torchtpu import _patch_sequence_parallel_moe_admission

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
    assert stages["plugin_load"] == [
        "_patch_vllm_gqa_dcp_limit",
        "register_mamba3_config",
        "install_device_ids_patch",
    ]
    assert stages["pre_register"] == ["_patch_vllm_tpu_runner_validation"]
    assert stages["engine_core"] == [
        "_patch_vllm_hybrid_pcp_block_sizes",
        "_patch_vllm_dcp_fine_prefix_hits",
        "patch_internal_dcp_fine_prefix_hits",
        "_patch_vllm_mamba_split_scheduler_block_size",
        "patch_prompt_end_cut",
        "_patch_vllm_offloading_config_build",
        "_patch_vllm_offload_all_ranks_kv_bytes",
        "_patch_vllm_offload_fine_prefix_alignment",
        "_patch_vllm_hybrid_kv_load_failure_recovery",
        "_patch_vllm_abort_on_preemption",
        "_patch_vllm_raiden_pd_completion",
        "_patch_vllm_same_step_prefix_hits",
        "patch_scheduler",
        "patch_newreq_blkarr",
        "patch_spin_until_readable",
        "patch_mamba_checkpoint_free_order",
        "patch_divergent_hybrid_hits",
        "_patch_vllm_merge_multimodal_embeddings",
        "patch_mm_host_copies",
    ]
    assert stages["platform_activation"] == (
        stages["worker_init"] + stages["model_load"]
    )
    assert stages["model_load"] == [
        "maybe_patch_qwen3_vl",
        "maybe_patch_qwen3_vl_video_prompt",
        "maybe_patch_qwen3_vl_hf_text",
        "maybe_patch_qwen3_vl_budget_inputs",
        "maybe_patch_qwen3_vl_sequence_parallel_prefill",
        "maybe_patch_qwen3_vl_sequence_parallel_vision",
        "maybe_patch_qwen3_next",
        "maybe_patch_qwen2",
        "maybe_patch_qwen3_5_attn_moe_overlap",
        "maybe_patch_gemma4_dense_sequence_parallel",
        "maybe_patch_gemma4_mm_dp_encoder",
        "maybe_patch_bailing_moe_v3",
        "maybe_patch_gemma4_rmsnorm_fp8",
    ]
    gemma4_patch_entry = next(
        p
        for p in reg.PATCHES
        if p.target.endswith(":maybe_patch_gemma4_dense_sequence_parallel")
    )
    assert gemma4_patch_entry.vllm_config is True
    newreq_entry = next(
        p for p in reg.PATCHES if p.target.endswith(":patch_newreq_blkarr")
    )
    assert newreq_entry.vllm_config is True
    gemma4_dp_encoder_entry = next(
        p for p in reg.PATCHES if p.target.endswith(":maybe_patch_gemma4_mm_dp_encoder")
    )
    assert gemma4_dp_encoder_entry.target.startswith("vllm_torchtpu.models.gemma4.")
    assert gemma4_dp_encoder_entry.model_config is True
    assert gemma4_dp_encoder_entry.vllm_config is False
    gemma4_rmsnorm_entry = next(
        p for p in reg.PATCHES if p.target.endswith(":maybe_patch_gemma4_rmsnorm_fp8")
    )
    assert gemma4_rmsnorm_entry.model_config is True
    assert gemma4_rmsnorm_entry.vllm_config is True
    for name in ("sequence_parallel_prefill", "sequence_parallel_vision"):
        sp_entry = next(p for p in reg.PATCHES if p.target.endswith(name))
        assert sp_entry.model_config is True and sp_entry.vllm_config is True
    assert "patch_moe_expert_write_staging" in stages["worker_init"]
    assert "patch_runai_file_streamer_memory_limit" in stages["worker_init"]
    assert "patch_opencv_one_pass_decode" in stages["worker_init"]
    assert "patch_mm_host_copies" in stages["worker_init"]


def test_general_plugin_load_registers_model_directory_connectors():
    """register_layers (vLLM's general plugin load in every process) registers
    the built-in connectors and the ones a model directory's register() adds,
    without a VllmConfig."""
    import os
    import subprocess

    env = dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="0", JAX_PLATFORMS="cpu")
    code = """
import sys, types
import vllm_torchtpu.models as models
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm_torchtpu.distributed.kv_transfer import connector_names
from vllm_torchtpu.layers import register_layers
pkg = types.ModuleType('vllm_torchtpu.models._test_kv_model')
pkg.register = lambda: connector_names.register_supported_tpu_kv_connector(
    'TestModelConnector',
    module_path='vllm_torchtpu.distributed.kv_transfer.tpu_connector',
    class_name='TPURaidenConnector',
)
sys.modules[pkg.__name__] = pkg
models.MODEL_DIRECTORIES = (*models.MODEL_DIRECTORIES, '_test_kv_model')
assert 'TPURaidenConnector' not in KVConnectorFactory._registry
register_layers()
for name in ('TPURaidenConnector', 'TPUMultiConnector',
             'TPURaidenOffloadingConnector'):
    assert KVConnectorFactory.get_connector_class_by_name(name).__name__ == name
assert KVConnectorFactory.get_connector_class_by_name(
    'TestModelConnector').__name__ == 'TPURaidenConnector'
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_register_supported_tpu_kv_connector(monkeypatch):
    from vllm_torchtpu.distributed.kv_transfer import connector_names

    monkeypatch.setattr(
        connector_names,
        "_EXTRA_SUPPORTED_TPU_KV_CONNECTORS",
        set(connector_names._EXTRA_SUPPORTED_TPU_KV_CONNECTORS),
    )
    monkeypatch.setattr(
        connector_names,
        "_EXTRA_TPU_KV_CONNECTOR_SPECS",
        dict(connector_names._EXTRA_TPU_KV_CONNECTOR_SPECS),
    )
    name = "TestModelOwnedRaidenConnector"
    assert name not in connector_names.extra_supported_tpu_kv_connectors()
    connector_names.register_supported_tpu_kv_connector(name)
    connector_names.register_supported_tpu_kv_connector(name)
    assert name in connector_names.extra_supported_tpu_kv_connectors()
    assert isinstance(connector_names.extra_supported_tpu_kv_connectors(), frozenset)
    assert name not in connector_names.extra_tpu_kv_connector_specs()

    spec_name = "TestModelOwnedSpecConnector"
    connector_names.register_supported_tpu_kv_connector(
        spec_name,
        module_path="vllm_torchtpu.distributed.kv_transfer.tpu_connector",
        class_name="TPURaidenConnector",
    )
    assert spec_name in connector_names.extra_supported_tpu_kv_connectors()
    assert connector_names.extra_tpu_kv_connector_specs()[spec_name] == (
        "vllm_torchtpu.distributed.kv_transfer.tpu_connector",
        "TPURaidenConnector",
    )

    with pytest.raises(ValueError, match="module_path and class_name"):
        connector_names.register_supported_tpu_kv_connector(
            "BadConnectorOnlyModule", module_path="some.module"
        )
    with pytest.raises(ValueError, match="module_path and class_name"):
        connector_names.register_supported_tpu_kv_connector(
            "BadConnectorOnlyClass", class_name="SomeClass"
        )


def test_plugin_import_sets_environment_before_jax():
    import os
    import subprocess

    source = _REGISTRY_PATH.parent.parent
    env = dict(os.environ, PYTHONPATH=str(source), JAX_PLATFORMS="tpu")
    env.pop("TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS", None)
    code = """
import os
import sys
import vllm_torchtpu
assert os.environ["TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS"] == "false"
assert os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] == "0"
assert "jax" not in sys.modules
assert "vllm" not in sys.modules
assert "torch_tpu" not in sys.modules
"""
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

    # EP=True, TP=1, DP=2 -> False
    cfg_tp1_dp2 = Mock(
        enable_expert_parallel=True, tensor_parallel_size=1, data_parallel_size=2
    )
    assert not ParallelConfig.use_sequence_parallel_moe.fget(cfg_tp1_dp2)

    # EP=True, TP=4, DP=2 -> True
    cfg_tp4_dp2 = Mock(
        enable_expert_parallel=True, tensor_parallel_size=4, data_parallel_size=2
    )
    assert ParallelConfig.use_sequence_parallel_moe.fget(cfg_tp4_dp2)

    # EP=True, TP=8, DP=2 -> True
    cfg_tp8_dp2 = Mock(
        enable_expert_parallel=True, tensor_parallel_size=8, data_parallel_size=2
    )
    assert ParallelConfig.use_sequence_parallel_moe.fget(cfg_tp8_dp2)

    # EP=True, TP=4, DP=4 -> True
    cfg_tp4_dp4 = Mock(
        enable_expert_parallel=True, tensor_parallel_size=4, data_parallel_size=4
    )
    assert ParallelConfig.use_sequence_parallel_moe.fget(cfg_tp4_dp4)

    # EP=True, TP=8, DP=1 -> True
    cfg_sp = Mock(
        enable_expert_parallel=True, tensor_parallel_size=8, data_parallel_size=1
    )
    assert ParallelConfig.use_sequence_parallel_moe.fget(cfg_sp)
