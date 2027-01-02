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

from collections.abc import Iterator
from types import SimpleNamespace

import pytest
import torch

from tests.cpu_memory import (
    _reclaim_cpu_jax_memory,
)


def _needs_no_chip(item):
    """Whether the test declares it runs on the host (``cpu_test``). A session
    of nothing but such tests runs with JAX pinned to the CPU."""
    return item.get_closest_marker("cpu_test") is not None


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


def _pin_jax_for_a_host_only_session(items):
    """Pin JAX to the CPU for a session of nothing but ``cpu_test`` tests.

    JAX raises rather than falling back to the CPU when the chips are busy,
    and the pin must not leak into a session with device tests (they would
    skip), so it is decided over the tests that will run: the caller,
    pytest_collection_finish, runs after every pytest_collection_modifyitems,
    including pytest's -m/-k deselection. jax reads JAX_PLATFORMS once, at
    import, so a loaded jax is updated as well.
    """
    if (
        items
        and not os.environ.get("JAX_PLATFORMS")
        and all(_needs_no_chip(item) for item in items)
    ):
        os.environ["JAX_PLATFORMS"] = "cpu"
        if "jax" in sys.modules:
            sys.modules["jax"].config.update("jax_platforms", "cpu")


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


@pytest.fixture(autouse=True, scope="module")
def _reclaim_cpu_memory_per_module() -> Iterator[None]:
    """Clear JAX's caches after every module when XLA:CPU is the only backend, so a
    CPU shard does not run out of JIT space. Root conftest because pytest 9.1 drops a
    subdirectory conftest's fixtures when the file arguments re-enter its directory."""
    yield
    _reclaim_cpu_jax_memory()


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
        tp_mesh = sys.modules.get("vllm_torchtpu.distributed.tp_mesh")
        if tp_mesh is not None:
            tp_mesh._MESH_CACHE.clear()

    reset()
    yield
    reset()


@pytest.fixture(autouse=True)
def _reset_model_all_reduce():
    """`install_model_all_reduce` keeps the installed all-reduce for the rest
    of the process, and the TPU compile cache key names it. Start and end
    every test with none installed.

    Resets directly instead of through `monkeypatch`, for the reason given in
    `_reset_ep_device_placement`."""

    def reset():
        comm = sys.modules.get("vllm_torchtpu.distributed.tpu_communicator")
        if comm is not None:
            comm._model_all_reduce = None

    reset()
    yield
    reset()


@pytest.fixture(autouse=True)
def _reset_model_features():
    """`model_features.configure` keeps the first config with a model for the
    rest of the process, and `TpuPlatform.check_and_update_config` and
    `TPUWorker.__init__` call it. Start and end every test with no features
    collected and no router top-k bound (`moe_routing.bind_router_topk`, which
    each MoE runner calls), so one test's config does not set another's
    features.

    Resets directly instead of through `monkeypatch`, for the reason given in
    `_reset_ep_device_placement`."""

    def reset():
        features = sys.modules.get("vllm_torchtpu.model_features")
        if features is not None:
            features.reset()
        routing = sys.modules.get("vllm_torchtpu.layers.adapter.moe_routing")
        if routing is not None:
            routing._softmax_select = None

    reset()
    yield
    reset()


@pytest.fixture(autouse=True)
def _reset_tpu_num_chips_override():
    """Start and end every test without a process-local tpu_num_chips override.

    Resets directly instead of through `monkeypatch`, for the reason given in
    `_reset_ep_device_placement`."""

    def reset():
        tpu_info_mod = sys.modules.get("vllm_torchtpu.tpu_info")
        if tpu_info_mod is not None:
            tpu_info_mod.reset_num_chips_override()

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
        "TPU_RAIDEN_TRANSFER_PARALLELISM",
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

    def make(quant, shard_size, *, tp_size=2, tp_rank=1, load_format=None):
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
            load_config=SimpleNamespace(load_format=load_format),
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
def aliasing_clone(monkeypatch):
    """Returns a function that makes `Tensor.clone` alias as torch_tpu may.

    torch_tpu may satisfy a clone of a view that covers its whole base by
    aliasing the base's buffer; CPU torch always copies. After the call, and
    for the rest of the test, such a clone returns a view of the same buffer;
    other clones still copy. Take expected values before the call.
    """
    real_clone = torch.Tensor.clone

    def clone(self, *args, **kwargs):
        base = self._base if self._base is not None else self
        if self.is_contiguous() and self.numel() == base.numel():
            return self.view(self.shape)
        return real_clone(self, *args, **kwargs)

    return lambda: monkeypatch.setattr(torch.Tensor, "clone", clone)


@pytest.fixture
def h2d_copies(monkeypatch):
    """Returns a function that records host-to-device copies.

    After `copies = h2d_copies("pkg/module.py")`, and for the rest of the
    test, `copies.staged` collects each upload that a source file whose path
    ends with that suffix makes through `stage_h2d_upload`, which keeps the
    host tensor alive until the copy completes. Of the copies that file makes
    itself, `copies.non_blocking` collects each `Tensor.to(<device>)` of a CPU
    tensor with `non_blocking=True`, and `copies.blocking` each one without it
    and each `torch.tensor(..., device=...)`; a `stage_h2d_upload` copy without
    `non_blocking=True` goes to `copies.blocking` as well. On torch_tpu 0.2.1
    and 0.3.0 a blocking copy waits for every program already queued on the
    device.
    """
    real_to = torch.Tensor.to
    real_tensor = torch.tensor
    staging = "vllm_torchtpu/layers/core/attention_metadata.py"

    def is_device(target):
        return isinstance(target, torch.device) or (
            isinstance(target, str) and target != "cpu"
        )

    def record(path):
        copies = SimpleNamespace(blocking=[], non_blocking=[], staged=[])

        def to(self, *args, **kwargs):
            if not torch.compiler.is_compiling() and (
                self.device.type == "cpu"
                and is_device(kwargs.get("device", args[0] if args else None))
            ):
                caller = sys._getframe(1).f_code
                if caller.co_name == "stage_h2d_upload" and caller.co_filename.endswith(
                    staging
                ):
                    if sys._getframe(2).f_code.co_filename.endswith(path):
                        if kwargs.get("non_blocking", False):
                            copies.staged.append(tuple(self.shape))
                        else:
                            copies.blocking.append(("staged", tuple(self.shape)))
                elif caller.co_filename.endswith(path):
                    if kwargs.get("non_blocking", False):
                        copies.non_blocking.append(("to", tuple(self.shape)))
                    else:
                        copies.blocking.append(("to", tuple(self.shape)))
            return real_to(self, *args, **kwargs)

        def tensor(*args, **kwargs):
            if (
                not torch.compiler.is_compiling()
                and is_device(kwargs.get("device"))
                and sys._getframe(1).f_code.co_filename.endswith(path)
            ):
                copies.blocking.append(("tensor", kwargs["device"]))
            return real_tensor(*args, **kwargs)

        monkeypatch.setattr(torch.Tensor, "to", to)
        monkeypatch.setattr(torch, "tensor", tensor)
        return copies

    return record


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


@pytest.fixture
def fp8_moe_runner_kit(monkeypatch):
    """CPU harness for vLLM `MoERunner`s over `VllmFp8MoEMethodTPU`.

    It patches the MoERunner module's forward-context, layer-registry and
    all-reduce hooks, the DP group, and `get_tpu_info` (a tpu7x chip). It
    returns a kit that builds the MoE config, quant method, stand-in routed
    experts and runner. Shared by the fused MoE decode and MoE TP decode tests,
    so a vLLM `MoERunner` change needs one edit here.
    """
    from types import SimpleNamespace

    import vllm.distributed.parallel_state as parallel_state
    from jax.experimental.pallas import tpu as pltpu
    from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
        FusedMoEMethodBase,
    )
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.model_executor.layers.fused_moe.runner import (
        moe_runner as moe_runner_mod,
    )
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    from vllm_torchtpu.layers.adapter import moe_routing
    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8MoEMethodTPU

    class _StandInRoutedExperts(torch.nn.Module):
        forward_monolithic = RoutedExperts.forward_monolithic

        def __init__(
            self,
            moe_config,
            quant_method,
            *,
            local_experts,
            global_experts,
            hidden,
            inter,
            scoring_func,
            use_grouped_topk,
            random_weights,
        ):
            super().__init__()
            self.moe_config = moe_config
            self.quant_method = quant_method
            self.global_num_experts = global_experts
            self.scoring_func = scoring_func
            self.renormalize = True
            self.use_grouped_topk = use_grouped_topk
            self.num_expert_group = 1
            self.topk_group = 1
            self.custom_routing_function = None
            self.capture_fn = None
            self._tpu_routing_counts = None
            self.routed_scaling_factor = 1.0
            self.expert_placement_strategy = "linear"
            f8 = torch.float8_e4m3fn

            def param(t):
                return torch.nn.Parameter(t, requires_grad=False)

            e = local_experts
            if random_weights:
                self.w13_weight = param(torch.randn(e, hidden, 2 * inter).to(f8))
                self.w2_weight = param(torch.randn(e, inter, hidden).to(f8))
                self.w13_weight_scale_inv = param(torch.rand(e, 1, 1, 2 * inter))
                self.w2_weight_scale_inv = param(torch.rand(e, 1, 1, hidden))
                self.e_score_correction_bias = param(torch.rand(global_experts) * 0.1)
            else:
                self.w13_weight = param(torch.zeros((e, hidden, 2 * inter), dtype=f8))
                self.w2_weight = param(torch.zeros((e, inter, hidden), dtype=f8))
                self.w13_weight_scale_inv = param(torch.ones((e, 1, 1, 2 * inter)))
                self.w2_weight_scale_inv = param(torch.ones((e, 1, 1, hidden)))
                self.e_score_correction_bias = None
            moe_routing.register_experts_start_buffer(self, device=torch.device("cpu"))

        def _ensure_moe_quant_config_init(self):
            pass

    class Kit:
        def __init__(self):
            self.layers = {}
            self.all_reduces = 0

        def all_reduce(self, t):
            self.all_reduces += 1
            return t

        @staticmethod
        def moe_config(
            *, use_ep, n_ranks, topk, hidden, in_dtype=None, skip_final_all_reduce=False
        ):
            par = SimpleNamespace(
                use_ep=use_ep,
                ep_size=n_ranks if use_ep else 1,
                ep_rank=0,
                tp_size=1 if use_ep else n_ranks,
                dp_size=1,
                pcp_size=1,
                enable_eplb=False,
                is_sequence_parallel=False,
                all2all_backend="allgather_reducescatter",
                use_fi_nvl_two_sided_kernels=False,
                use_all2all_kernels=False,
            )
            return SimpleNamespace(
                moe_parallel_config=par,
                experts_per_token=topk,
                in_dtype=in_dtype,
                is_sequence_parallel=False,
                skip_final_all_reduce=skip_final_all_reduce,
                tp_size=par.tp_size,
                ep_size=par.ep_size,
                ep_rank=0,
                dp_size=1,
                pcp_size=1,
                sp_size=1,
                hidden_dim=hidden,
                hidden_dim_unpadded=hidden,
            )

        @staticmethod
        def fp8_method(moe_config):
            qm = VllmFp8MoEMethodTPU.__new__(VllmFp8MoEMethodTPU)
            FusedMoEMethodBase.__init__(qm, moe_config)
            qm._tpu_activation_str = "silu"
            return qm

        @staticmethod
        def routed_experts(moe_config, quant_method, **kw):
            return _StandInRoutedExperts(moe_config, quant_method, **kw)

        def runner(
            self,
            name,
            moe_config,
            routed_experts,
            *,
            gate=None,
            shared_experts=None,
            routed_scaling_factor=1.0,
        ):
            runner = MoERunner(
                layer_name=name,
                moe_config=moe_config,
                router=SimpleNamespace(prepare_monolithic_logits=lambda logits: logits),
                routed_experts=routed_experts,
                gate=gate,
                shared_experts=shared_experts,
                routed_scaling_factor=routed_scaling_factor,
            )
            self.layers[name] = runner
            return runner

    kit = Kit()
    monkeypatch.setattr(
        pltpu,
        "get_tpu_info",
        lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1),
    )
    monkeypatch.setattr(moe_runner_mod, "get_current_vllm_config", lambda: None)
    monkeypatch.setattr(
        moe_runner_mod, "register_layer_for_moe_forward_op", lambda config, layer: None
    )
    monkeypatch.setattr(moe_runner_mod, "get_layer_from_name", kit.layers.__getitem__)
    monkeypatch.setattr(
        moe_runner_mod,
        "get_forward_context",
        lambda: SimpleNamespace(dp_metadata=None, all_moe_layers=None),
    )
    monkeypatch.setattr(moe_runner_mod, "is_forward_context_available", lambda: False)
    monkeypatch.setattr(
        moe_runner_mod, "tensor_model_parallel_all_reduce", kit.all_reduce
    )
    monkeypatch.setattr(
        parallel_state, "get_dp_group", lambda: SimpleNamespace(world_size=1)
    )
    return kit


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
    _pin_jax_for_a_host_only_session(session.items)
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


@pytest.fixture(autouse=True)
def _restore_sequence_parallel_step_form():
    """The runner records each step's sequence-parallel form in a module global
    (``sequence_parallel.set_active``), and a sequence-parallel MoE layer reads
    it for its padding mask. Restore it after every test, so a test that runs
    ``forward_model`` does not change what later tests read. Imports nothing:
    a module no test has loaded yet holds its default."""
    name = "vllm_torchtpu.layers.adapter.sequence_parallel"
    module = sys.modules.get(name)
    saved = True if module is None else module._ACTIVE
    yield
    module = sys.modules.get(name)
    if module is not None:
        module._ACTIVE = saved
