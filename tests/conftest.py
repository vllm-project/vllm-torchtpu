# Copyright 2025 Google LLC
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
"""Shared pytest configuration for all tests."""

import os
import sys

# Keep TP collectives compiled in-graph (no graph break) for fullgraph TP.
os.environ.setdefault("TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS", "false")
os.environ.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "0")

# Forking after TorchTPU/JAX/PyTorch background threads have started can
# deadlock vLLM engine or worker subprocess startup. Set this before test
# modules import vLLM so every LLM test uses a clean spawned process.
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

# Disable vLLM background usage telemetry in tests to prevent background threads
# and IPC sockets from hanging multi-process worker teardown.
os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
os.environ.setdefault("VLLM_DO_NOT_TRACK", "1")

from types import SimpleNamespace

import pytest
import torch


def pytest_collection_modifyitems(items):
    """Run whole-slice worker-spawning tests before in-process TPU tests.

    Once the pytest process itself initializes the TPU runtime (any test that
    runs jax/torch_tpu in-process), a test that later spawns a fresh
    ``torch.distributed.run`` worker group can no longer bootstrap the slice:
    the workers fail with "PjRtClient is not initialized" and libtpu may tear
    down the whole session with SLICE_FAILURE_SW_INJECT_ERROR. libtpu exposes
    no release API, so the only safe ordering is spawn-first.

    Within each group, files run in path order, whatever order they were
    passed in. Tests that start an engine in a subprocess (tests/entrypoints)
    need the TPU free, so they must run before the in-process tests under
    tests/kernels and tests/layers, and a sharded run receives its files in
    the planner's order. The sort is stable, so tests within a file keep
    their order.
    """
    items.sort(
        key=lambda item: (
            0 if item.get_closest_marker("spawns_tpu_workers") else 1,
            item.nodeid.split("::")[0],
        )
    )


def pytest_addoption(parser):
    """Add --use-tpu command line option."""
    parser.addoption(
        "--use-tpu",
        action="store_true",
        default=True,
        help="Run tests on TPU device instead of CPU",
    )


@pytest.fixture(autouse=True)
def _reset_compile_cache_key_registry():
    """`compute_tpu_compilation_hash` marks the compile cache key registry as
    in use for the life of the process, so without this a test that registers
    a model directory passes or fails depending on what ran before it.

    Looked up in sys.modules rather than imported, so tests that never touch
    the compiler do not pay for (or depend on) its torch_tpu and vLLM imports;
    a module first imported during the test is restored to its import state.
    """
    name = "vllm_torchtpu.compilation.tpu_compiler"
    before = sys.modules.get(name)
    paths = dict(before._MODEL_CACHE_KEY_PATHS) if before else {}
    factors = dict(before._MODEL_ENV_FACTORS) if before else {}
    computed = before._COMPILE_HASH_COMPUTED if before else False
    yield
    tpu_compiler = sys.modules.get(name)
    if tpu_compiler is None:
        return
    tpu_compiler._MODEL_CACHE_KEY_PATHS.clear()
    tpu_compiler._MODEL_CACHE_KEY_PATHS.update(paths)
    tpu_compiler._MODEL_ENV_FACTORS.clear()
    tpu_compiler._MODEL_ENV_FACTORS.update(factors)
    tpu_compiler._COMPILE_HASH_COMPUTED = computed


@pytest.fixture(autouse=True)
def _reset_warning_once():
    """`warning_once` dedups by message for the life of the process, so without
    this a test passes or fails depending on what ran before it."""
    try:
        import vllm.logger
    except ImportError:
        yield
        return

    vllm.logger._print_warning_once.cache_clear()
    yield
    vllm.logger._print_warning_once.cache_clear()


@pytest.fixture(autouse=True)
def _empty_shared_mamba_ops():
    """Isolate the shared recurrent `pallas.jax_op` cache across tests."""
    mod_name = "vllm_torchtpu.layers.adapter.custom_ops.mamba_op_utils"
    mod = sys.modules.get(mod_name)
    if mod is not None:
        mod._shared_mamba_ops.clear()
    yield
    mod_after = sys.modules.get(mod_name)
    if mod_after is not None:
        mod_after._shared_mamba_ops.clear()


@pytest.fixture(autouse=True)
def _reset_ep_device_placement():
    """Any compile hash marks the EP placement key as read for the rest of the
    process, and `ep_device_ids` then raises on a placement it has not seen.
    Start every test with no placement recorded and the key unread.

    Resets directly instead of through `monkeypatch`: an autouse fixture that
    requests `monkeypatch` sets it up before every module fixture, so its undo
    would run after their teardown, while their patches are still in place."""

    def reset():
        ep_mesh = sys.modules.get("vllm_torchtpu.distributed.ep_mesh")
        if ep_mesh is not None:
            ep_mesh._GATHERED_DEVICE_IDS.clear()
            ep_mesh._PLACEMENT_KEY_READ = False

    reset()
    yield
    reset()


@pytest.fixture
def raiden_pd_env(monkeypatch):
    """Isolate Raiden P/D env vars and enable GLM admission by default.

    Defaults to ``TPU_RAIDEN_GLM_ADMISSION="1"`` so minimal single-chip unit
    tests pass startup validation without needing a multi-chip Qwen3.5
    topology. Returns a helper ``configure(**overrides)`` that clears all
    Raiden P/D and removed legacy KV env vars (plus cached ``envs``
    attributes) and applies ``overrides`` on top of
    ``TPU_USE_RAIDEN_KV_CACHE_MANAGER="1"``. Pass ``None`` as a value to leave
    a variable unset.
    """
    from vllm_torchtpu import envs as tpu_envs
    from vllm_torchtpu.distributed.kv_transfer.raiden_pd_validation import (
        _REMOVED_KV_TRANSFER_ENVS,
        RAIDEN_PD_ADMISSION_FLAGS,
    )

    managed = (
        "TPU_KV_RESHARD_TRANSPORT",
        "TPU_USE_RAIDEN_KV_CACHE_MANAGER",
        "TPU_RAIDEN_POOL_TAGS_PER_LAYER",
        *RAIDEN_PD_ADMISSION_FLAGS,
        *_REMOVED_KV_TRANSFER_ENVS,
    )

    def _configure(**overrides: str | None) -> None:
        for name in managed:
            monkeypatch.delenv(name, raising=False)
            monkeypatch.delitem(vars(tpu_envs), name, raising=False)
        env: dict[str, str | None] = {
            "TPU_USE_RAIDEN_KV_CACHE_MANAGER": "1",
            **overrides,
        }
        for name, value in env.items():
            monkeypatch.delitem(vars(tpu_envs), name, raising=False)
            if value is None:
                monkeypatch.delenv(name, raising=False)
            else:
                monkeypatch.setenv(name, value)

    _configure(TPU_RAIDEN_GLM_ADMISSION="1")
    return _configure


@pytest.fixture
def vllm_config_context():
    """Run backend helpers with the same resolved layout as worker startup."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.v1.attention.backends.utils import resolve_kv_cache_layout

    config = VllmConfig()
    resolve_kv_cache_layout(config, [["LBNHC", "LBHNC"]])
    with set_current_vllm_config(config):
        yield


@pytest.fixture
def tensor_parallel_group(monkeypatch):
    """A one-rank tensor-parallel group for building vLLM layers on the host."""
    from vllm.distributed import parallel_state

    group = SimpleNamespace(rank_in_group=0, world_size=1)
    monkeypatch.setattr(parallel_state, "_TP", group)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: group)
    monkeypatch.setattr(
        parallel_state, "get_tensor_model_parallel_world_size", lambda: 1
    )
    monkeypatch.setattr(parallel_state, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        "vllm.distributed.get_tensor_model_parallel_world_size", lambda: 1
    )
    monkeypatch.setattr("vllm.distributed.get_tensor_model_parallel_rank", lambda: 0)
    return group


@pytest.fixture(scope="module")
def dist_ctx():
    """Single-rank gloo world and model-parallel groups for one test module.

    Destroys only the groups this fixture created, so later test modules
    start without a default process group. Groups that already existed when
    the fixture ran stay in place.

    Defined here rather than in tests/models/vllm/conftest.py: pytest 9.1 drops
    a subdirectory conftest's fixtures when the file arguments go back into that
    directory after a file directly under tests/, and sharded CI passes files in
    any order.
    """
    import torch.distributed as dist
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        destroy_distributed_environment,
        destroy_model_parallel,
        ensure_model_parallel_initialized,
        init_distributed_environment,
    )
    from vllm.distributed.parallel_state import model_parallel_is_initialized

    owns_world = not dist.is_initialized()
    owns_model_parallel = False
    if owns_world:
        import portpicker

        port = portpicker.pick_unused_port()
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method=f"tcp://127.0.0.1:{port}",
            backend="gloo",
        )
    try:
        owns_model_parallel = not model_parallel_is_initialized()
        # GroupCoordinator construction consults the current vLLM config.
        with set_current_vllm_config(VllmConfig()):
            ensure_model_parallel_initialized(1, 1)
        yield
    finally:
        if owns_model_parallel:
            destroy_model_parallel()
        if owns_world:
            destroy_distributed_environment()


@pytest.fixture
def cpu_model_tests(monkeypatch):
    """Keep CPU-only model tests from opening the TPU.

    `import torch` loads torch_tpu through its backend entry point, so
    `torch.tpu` can be registered even on a host without chips. Each stub
    guards one way these tests would otherwise open the TPU:

    - `torch.accelerator`: Dynamo queries the current device while it traces
      CPU code; report no accelerator so it does not open a TPU client.
    - `torch.tpu.manual_seed_all`: `torch.manual_seed` also seeds every
      registered device backend, and torch_tpu's `manual_seed_all` opens the
      TPU.
    """
    tpu = getattr(torch, "tpu", None)
    if tpu is not None:
        monkeypatch.setattr(tpu, "manual_seed_all", lambda seed: None)
    if hasattr(torch, "accelerator"):
        monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
        monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
        monkeypatch.setattr(torch.accelerator, "device_count", lambda: 0)


@pytest.fixture
def make_fp8_experts(monkeypatch):
    """CPU `RoutedExperts` under `quant`, holding TP rank `tp_rank` of the experts."""
    # Here rather than in tests/layers/adapter/quantization/: see dist_ctx.

    def make(quant, shard_size, *, tp_size=2, tp_rank=1):
        from types import SimpleNamespace

        from vllm.config import set_current_vllm_config
        from vllm.model_executor.layers.fused_moe import RoutedExperts
        from vllm.model_executor.layers.fused_moe.config import (
            FusedMoEConfig,
            FusedMoEParallelConfig,
            MoEActivation,
            RoutingMethodType,
        )
        from vllm.model_executor.layers.fused_moe.expert_map_manager import (
            ExpertMapManager,
        )

        parallel = FusedMoEParallelConfig(
            tp_size=tp_size,
            pcp_size=1,
            dp_size=1,
            ep_size=1,
            tp_rank=tp_rank,
            pcp_rank=0,
            dp_rank=0,
            ep_rank=0,
            sp_size=1,
            use_ep=False,
            all2all_backend="allgather_reducescatter",
            enable_eplb=False,
        )
        config = FusedMoEConfig(
            num_experts=2,
            experts_per_token=1,
            hidden_dim=256,
            intermediate_size=tp_size * shard_size,
            num_local_experts=2,
            num_logical_experts=2,
            activation=MoEActivation.SILU,
            device=torch.device("cpu"),
            routing_method=RoutingMethodType.Renormalize,
            moe_parallel_config=parallel,
            in_dtype=torch.bfloat16,
        )
        expert_map = ExpertMapManager(
            max_num_batched_tokens=16,
            top_k=1,
            global_num_experts=2,
            num_redundant_experts=0,
            num_expert_group=None,
            moe_parallel_config=parallel,
            placement_strategy="linear",
            enable_eplb=False,
        )
        monkeypatch.setattr(
            "vllm.model_executor.layers.quantization.fp8."
            "get_tensor_model_parallel_world_size",
            lambda: tp_size,
        )
        monkeypatch.setattr(
            "vllm.distributed.get_tensor_model_parallel_world_size",
            lambda: tp_size,
        )
        quant.vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(enable_expert_parallel=False),
            model_config=SimpleNamespace(hf_config=SimpleNamespace(expert_dtype="fp8")),
        )
        with set_current_vllm_config(quant.vllm_config):
            return RoutedExperts(
                layer_name="model.layers.0.mlp.experts",
                params_dtype=torch.bfloat16,
                moe_config=config,
                quant_config=quant,
                expert_map_manager=expert_map,
            )

    return make


@pytest.fixture
def device(request):
    """Get the device to run tests on (CPU or TPU).

    Usage:
        pytest tests/ -v              # Run on CPU
        pytest tests/ -v --use-tpu    # Run on TPU
    """
    use_tpu = request.config.getoption("--use-tpu")
    if use_tpu:
        try:
            import torch_tpu  # noqa: F401

            return torch.device("tpu")
        except ImportError:
            pytest.skip("torch_tpu not available")
        except Exception as e:
            pytest.fail(f"TPU requested but failed to initialize: {e}")
    return torch.device("cpu")


def pytest_collection_finish(session):
    """Fail fast if collecting the suite claimed the accelerator.

    libtpu is process-exclusive. A PJRT client built in the pytest PARENT locks
    out every child, and vLLM's engine and workers run in spawned children (see
    VLLM_WORKER_MULTIPROC_METHOD above), so every engine-starting test in the
    run then dies with "pjrt client not initialized" -- far from the module
    that actually claimed the device.

    Collection is import-time, so anything evaluated at module scope counts:
    the usual culprit is a `pytest.mark.skipif(jax.device_count() < N)`, which
    builds a client to answer and does so even when the marker goes on to
    deselect every test in the file. Put that check in a fixture instead; a
    fixture runs at setup, after deselection.

    Checked here rather than left to CI because the failure is invisible to any
    run that does not collect the offending file and an engine test together.
    """
    if "jax" not in sys.modules:
        return
    from jax._src import xla_bridge

    if not xla_bridge.backends_are_initialized():
        return
    raise pytest.UsageError(
        "A JAX backend was initialized during test collection, which claims "
        "the TPU for this process and makes every spawned engine/worker child "
        "fail with 'pjrt client not initialized'. Some test module touches the "
        "accelerator at import time -- most often a module-level "
        "`jax.device_count()` in a `skipif`. Move it into a fixture. To find "
        "the module: bisect with `pytest --collect-only <subset>` and check "
        "`jax._src.xla_bridge.backends_are_initialized()` after each."
    )
