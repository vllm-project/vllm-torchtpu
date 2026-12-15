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
"""CPU-only precompilation entrypoint for vllm-torchtpu.

Usage:
    VLLM_CACHE_ROOT=/shared/cache TPU_ACCELERATOR_TYPE=tpu7x-8 \
    python -m vllm_torchtpu.tools.precompile \
        --model <model> --num-gpu-blocks-override 4096
"""

from __future__ import annotations

import contextlib
import os
import shutil
import tempfile
from collections.abc import Sequence

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

if envs.VLLM_TPU_COMPILE_ONLY:
    import torch as _torch

    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ.setdefault("TPU_SKIP_MDS_QUERY", "true")
    os.environ.setdefault("ALLOW_MULTIPLE_LIBTPU_LOAD", "1")
    try:
        _torch.device("tpu")
    except RuntimeError:
        _torch.utils.rename_privateuse1_backend("tpu")


def _build_parser():
    import contextlib

    from vllm.engine.arg_utils import EngineArgs
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    parser = FlexibleArgumentParser(
        prog="python -m vllm_torchtpu.tools.precompile",
        description="Populate vllm-torchtpu compile cache on a CPU-only host.",
    )
    EngineArgs.add_cli_args(parser)
    with contextlib.suppress(ImportError):
        from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

        pre_register = getattr(TpuPlatform, "pre_register_and_update", None)
        if callable(pre_register):
            pre_register(parser)
    parser.add_argument(
        "model_tag",
        nargs="?",
        default=None,
        help="Optional positional model name/path (as in `vllm serve`).",
    )
    parser.add_argument(
        "--target-tpu",
        type=str,
        default=None,
        help="Target TPU accelerator type (sets TPU_ACCELERATOR_TYPE).",
    )
    return parser


def _abstract_tpu_mesh_context(cfg):
    """Return a jax.sharding.use_abstract_mesh context for TPU_ACCELERATOR_TYPE."""
    import contextlib

    try:
        import jax.sharding as js
    except ImportError:
        return contextlib.nullcontext()

    target = (envs.TPU_ACCELERATOR_TYPE or "").lower()
    device_kind, num_cores = "TPU7x", 2
    for prefix, spec in (
        ("v7x", ("TPU7x", 2)),
        ("tpu7x", ("TPU7x", 2)),
        ("v7", ("TPU7", 2)),
        ("tpu7", ("TPU7", 2)),
        ("v6e", ("TPU v6e", 1)),
        ("v5p", ("TPU v5p", 2)),
        ("v5e", ("TPU v5e", 1)),
        ("v4", ("TPU v4", 2)),
    ):
        if target.startswith(prefix):
            device_kind, num_cores = spec
            break
    pc = getattr(cfg, "parallel_config", None)
    world = max(1, int(getattr(pc, "world_size_across_dp", 1) or 1))
    axis_type = getattr(getattr(js, "AxisType", None), "Auto", None)
    mesh_kwargs = {"axis_types": (axis_type,)} if axis_type is not None else {}
    mesh = js.AbstractMesh(
        (world,),
        ("tpu",),
        abstract_device=js.AbstractDevice(device_kind, num_cores, "tpu"),
        **mesh_kwargs,
    )
    return js.use_abstract_mesh(mesh)


def _disable_aot_function_save(worker) -> None:
    """Optionally skip saving Dynamo ``torch_aot_compile`` pickles on CPU.

    By default (``VLLM_TPU_COMPILE_ONLY_SAVE_AOT=1``) CPU precompile saves
    ``torch_aot_compile`` so live TPU serving skips Dynamo tracing completely
    (~105 s saved across 3 traces) and replays compiled TPU binaries directly
    via ``tpu_artifact_store``.  Set ``VLLM_TPU_COMPILE_ONLY_SAVE_AOT=0`` to
    prune ``torch_aot_compile`` when targeting live servers that have
    ``tpu_artifact_store`` disabled.
    """
    if envs.VLLM_TPU_COMPILE_ONLY_SAVE_AOT:
        return
    runner = getattr(worker, "model_runner", None)
    model = getattr(runner, "model", None)
    if model is None:
        return
    for mod in model.modules():
        if hasattr(mod, "save_aot_compiled_function"):
            mod.save_aot_compiled_function = lambda: None  # type: ignore[method-assign]


def _prune_cpu_aot_compile_dir() -> None:
    """Remove ``torch_aot_compile/`` when ``VLLM_TPU_COMPILE_ONLY_SAVE_AOT=0``."""
    if envs.VLLM_TPU_COMPILE_ONLY_SAVE_AOT:
        return
    with contextlib.suppress(Exception):
        import vllm.envs as vllm_envs

        aot_dir = os.path.join(
            vllm_envs.VLLM_CACHE_ROOT, "torch_compile_cache", "torch_aot_compile"
        )
        if os.path.isdir(aot_dir):
            shutil.rmtree(aot_dir, ignore_errors=True)


def _finalize_dummy_modules(worker) -> None:
    """Run finalize_weights() on modules skipped by DummyModelLoader."""
    import contextlib

    runner = getattr(worker, "model_runner", None)
    model = getattr(runner, "model", None)
    if model is None:
        return
    ctx = contextlib.nullcontext()
    with contextlib.suppress(ImportError):
        from vllm.config import set_current_vllm_config

        ctx = set_current_vllm_config(worker.vllm_config)
    with ctx:
        for mod in model.modules():
            if not hasattr(mod, "finalize_weights"):
                continue
            if hasattr(mod, "_loaded") and isinstance(mod._loaded, set):
                mod._loaded.update(dict(mod.named_parameters()))
                mod._loaded.update(
                    {
                        "ple_embedding.layer_multipliers",
                        "ple_embedding.ngram_heads_offsets",
                        "ple_embedding.ngram_heads_vocab_sizes",
                    }
                )
            for target in (mod, getattr(mod, "storage", None)):
                if (
                    target is not None
                    and hasattr(target, "_owned_ranges")
                    and hasattr(target, "shard_indices")
                ):
                    target._owned_ranges = [(0, target.shard_indices.num_org_elements)]
            mod.finalize_weights()


def _run_single_worker(
    rank: int,
    vllm_config,
    init_method: str,
    master_port: int,
) -> None:
    import copy

    from vllm.plugins import load_general_plugins

    try:
        from vllm.v1.core.kv_cache_planning import (
            get_global_kv_cache_groups,
            get_kv_cache_configs,
        )
    except ImportError:
        from vllm.v1.core.kv_cache_utils import get_kv_cache_configs

        get_global_kv_cache_groups = None  # type: ignore[assignment]

    from vllm_torchtpu.worker.tpu_worker import TPUWorker

    load_general_plugins()
    cfg = copy.deepcopy(vllm_config)
    pc = getattr(cfg, "parallel_config", None)
    per_engine_world = getattr(pc, "world_size", 1) if pc is not None else 1
    dp_size = getattr(pc, "data_parallel_size", 1) if pc is not None else 1
    local_rank = rank % per_engine_world
    if pc is not None:
        pc.rank = local_rank
        if dp_size > 1:
            dp_rank = rank // per_engine_world
            pc.data_parallel_rank = dp_rank
            pc.data_parallel_rank_local = dp_rank
            pc.data_parallel_index = dp_rank
            pc.data_parallel_master_ip = "127.0.0.1"
            pc.data_parallel_master_port = master_port
    cc = getattr(cfg, "cache_config", None)
    if cc is not None and getattr(cc, "gpu_memory_utilization", None) is None:
        cc.gpu_memory_utilization = 0.9

    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(per_engine_world * dp_size)
    worker = TPUWorker(
        vllm_config=cfg,
        local_rank=local_rank,
        rank=local_rank,
        distributed_init_method=init_method,
        is_driver_worker=(local_rank == 0),
    )
    try:
        import contextlib

        import numpy as np
        import torch
        from torch._subclasses.fake_tensor import (
            FakeTensor,
            FakeTensorMode,
            unset_fake_temporarily,
        )

        # InputBatch allocates CPU staging tensors and calls .numpy(); return a
        # zeroed numpy array so FakeTensorMode stays active for TPU buffers.
        _np_dtypes = {
            torch.float32: np.float32,
            torch.float16: np.float16,
            torch.int32: np.int32,
            torch.int64: np.int64,
            torch.int8: np.int8,
            torch.uint8: np.uint8,
            torch.bool: np.bool_,
        }

        def _safe_fake_dim(dim) -> int:
            if isinstance(dim, torch.SymInt):
                env = getattr(dim.node, "shape_env", None)
                val_map = (
                    getattr(env, "backed_var_to_val", None) if env is not None else None
                )
                if val_map is None and env is not None:
                    val_map = getattr(env, "var_to_val", {})
                hint = val_map.get(dim.node.expr) if val_map is not None else None
                return int(hint) if hint is not None else 1
            return int(dim)

        FakeTensor.numpy = lambda self: np.zeros(  # type: ignore[method-assign]
            tuple(_safe_fake_dim(s) for s in self.shape),
            dtype=_np_dtypes.get(self.dtype, np.float32),
        )
        FakeTensor.tolist = lambda self: self.numpy().tolist()  # type: ignore[method-assign]
        _orig_fake_item = FakeTensor.item
        FakeTensor.item = lambda self: (  # type: ignore[method-assign]
            _orig_fake_item(self) if torch.compiler.is_compiling() else 0
        )
        FakeTensor.__int__ = lambda self: int(self.item())  # type: ignore[method-assign]
        FakeTensor.__float__ = lambda self: float(self.item())  # type: ignore[method-assign]
        FakeTensor.__bool__ = lambda self: bool(self.item())  # type: ignore[method-assign]

        if hasattr(torch, "distributed") and hasattr(
            torch.distributed, "all_gather_object"
        ):
            _orig_all_gather_object = torch.distributed.all_gather_object

            def _compile_only_all_gather_object(*args, **kwargs):
                with unset_fake_temporarily():
                    return _orig_all_gather_object(*args, **kwargs)

            torch.distributed.all_gather_object = _compile_only_all_gather_object  # type: ignore[assignment]

        # DummyModelLoader creates torch.Generator(device="tpu:0"), which
        # requires PrivateUse1HooksInterface; FakeTensors need no random fill.
        with contextlib.suppress(ImportError):
            from vllm.model_executor.model_loader import dummy_loader, weight_utils

            weight_utils.initialize_single_dummy_weight = lambda *a, **kw: None  # type: ignore[assignment]
            dummy_loader.initialize_single_dummy_weight = lambda *a, **kw: None  # type: ignore[assignment]

        # base_loader.py calls torch.accelerator.empty_cache() after load_weights(),
        # which raises if the PrivateUse1 "tpu" backend has no DeviceAllocator.
        if hasattr(torch, "accelerator"):
            torch.accelerator.empty_cache = lambda: None  # type: ignore[assignment]
            torch.accelerator.synchronize = lambda *a, **kw: None  # type: ignore[assignment]
            torch.accelerator.get_memory_info = lambda *a, **kw: (96 << 30, 96 << 30)  # type: ignore[assignment]

        # Skip checkpoint sentinel check (torch.any on FakeTensor) for dummy weights.
        with contextlib.suppress(ImportError):
            from vllm.models.qwen4_exp.common.ngram_embedding import (
                Qwen4ExpPLEEmbeddingMethod,
                Qwen4ExpPLEFp8EmbeddingMethod,
            )

            Qwen4ExpPLEFp8EmbeddingMethod.process_weights_after_loading = (  # type: ignore[method-assign]
                Qwen4ExpPLEEmbeddingMethod.process_weights_after_loading
            )

        with contextlib.suppress(ImportError):
            from vllm.forward_context import DPMetadata

            _orig_dp_make = DPMetadata.make

            def _compile_only_dp_make(*args, **kwargs):
                with unset_fake_temporarily():
                    return _orig_dp_make(*args, **kwargs)

            DPMetadata.make = staticmethod(_compile_only_dp_make)  # type: ignore[method-assign]

        # Dynamo creates its own FakeTensorMode; suspend the outer FakeTensorMode
        # when Dynamo wraps preexisting FakeTensors into tx.fake_mode.
        with contextlib.suppress(ImportError):
            import torch._dynamo.variables.builder as _dynamo_builder

            _orig_wrap_to_fake = _dynamo_builder._wrap_to_fake_tensor_and_record_impl

            def _compile_only_wrap_to_fake(*args, **kwargs):
                with unset_fake_temporarily():
                    return _orig_wrap_to_fake(*args, **kwargs)

            _dynamo_builder._wrap_to_fake_tensor_and_record_impl = (  # type: ignore[assignment]
                _compile_only_wrap_to_fake
            )

        with contextlib.suppress(ImportError):
            from types import SimpleNamespace

            from torch.fx.experimental.symbolic_shapes import (
                ConstraintViolationError,
                ShapeEnv,
            )

            _orig_produce_guards = ShapeEnv.produce_guards_verbose

            def _compile_only_produce_guards(self, *args, **kwargs):
                try:
                    return _orig_produce_guards(self, *args, **kwargs)
                except ConstraintViolationError as e:
                    logger.warning(
                        "[precompile] ShapeEnv.produce_guards_verbose hit "
                        "ConstraintViolationError: %s",
                        e,
                    )
                    langs = kwargs.get("langs", ("python", "verbose_python"))
                    return [SimpleNamespace(exprs=[]) for _ in langs]

            ShapeEnv.produce_guards_verbose = _compile_only_produce_guards  # type: ignore[method-assign]

        with contextlib.suppress(ImportError):
            import torch._dynamo.backends.registry as _dynamo_reg

            from vllm_torchtpu.compilation.tpu_compiler import (
                _make_compile_only_stub,
            )

            def _compile_only_tpu_backend(gm, example_inputs):
                return _make_compile_only_stub(gm)

            _dynamo_reg._BACKENDS["tpu"] = _compile_only_tpu_backend

        with contextlib.suppress(ImportError):
            from vllm_torchtpu.compilation.cpu_aot_compiler import (
                install_compile_only_tpu_backend_stub,
            )
            from vllm_torchtpu.compilation.tpu_compiler import (
                _make_compile_only_stub,
            )

            install_compile_only_tpu_backend_stub(_make_compile_only_stub)

        # Warm einops's backend registry before Dynamo traces the model so
        # `einops._backends._type2backend` does not get captured as a
        # process-address external reference (`_<id>_c14`) in torch_aot_compile.
        with contextlib.suppress(Exception):
            import einops

            einops.rearrange(torch.zeros(1, 1), "a b -> b a")

        # Install target TPU info shim so pltpu.get_tpu_info() returns the
        # target chip's TpuInfo without holding an outer use_abstract_mesh
        # context (which collides with single-device shard_map ops).
        with contextlib.suppress(ImportError):
            from vllm_torchtpu.compilation.cpu_aot_compiler import (
                install_compile_only_tpu_info_shim,
            )

            install_compile_only_tpu_info_shim()

        worker.init_device()
        with FakeTensorMode(allow_non_fake_inputs=True):
            worker.load_model()
            _finalize_dummy_modules(worker)
            avail_bytes = worker.determine_available_memory()
            kv_specs = worker.get_kv_cache_spec()
            if get_global_kv_cache_groups is not None:
                global_groups = get_global_kv_cache_groups(cfg, [kv_specs])
                kv_configs = get_kv_cache_configs(
                    cfg, [kv_specs], [avail_bytes], global_groups
                )
            else:
                kv_configs = get_kv_cache_configs(cfg, [kv_specs], [avail_bytes])
            worker.initialize_from_config(kv_configs[0])
            _disable_aot_function_save(worker)
            times = worker.compile_or_warm_up_model()
        compilation_cfg = getattr(cfg, "compilation_config", None)
        logger.info(
            "CPU precompile rank=%d finished in %.2fs (blocks=%s, cache_dir=%s)",
            rank,
            times.language_model,
            kv_configs[0].num_blocks,
            getattr(compilation_cfg, "local_cache_dir", None)
            or getattr(compilation_cfg, "cache_dir", None),
        )
    finally:
        worker.shutdown()


def _spawn_worker_entry(
    rank: int, vllm_config, init_method: str, master_port: int
) -> None:
    import sys

    import torch

    os.environ["VLLM_TPU_COMPILE_ONLY"] = "1"
    os.environ.setdefault("ALLOW_MULTIPLE_LIBTPU_LOAD", "1")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    try:
        torch.device("tpu")
    except RuntimeError:
        torch.utils.rename_privateuse1_backend("tpu")
    _run_single_worker(rank, vllm_config, init_method, master_port)


def run_precompile(argv: Sequence[str] | None = None) -> None:
    """Run CPU-only tracing/lowering to populate the compile cache."""
    import socket

    import torch

    os.environ["VLLM_TPU_COMPILE_ONLY"] = "1"
    try:
        torch.device("tpu")
    except RuntimeError:
        torch.utils.rename_privateuse1_backend("tpu")
    parser = _build_parser()
    args, unknown = parser.parse_known_args(argv)
    if args.model_tag:
        args.model = args.model_tag
    if unknown:
        logger.info("Ignoring serve-only CLI flags: %s", unknown)
    if args.target_tpu:
        os.environ["TPU_ACCELERATOR_TYPE"] = args.target_tpu

    from vllm.engine.arg_utils import EngineArgs

    from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

    engine_args = EngineArgs.from_cli_args(args)
    vllm_config = engine_args.create_engine_config()
    additional = dict(vllm_config.additional_config or {})
    additional.setdefault("tpu_artifact_store", True)
    vllm_config.additional_config = additional
    TpuPlatform.check_and_update_config(vllm_config)

    pc = getattr(vllm_config, "parallel_config", None)
    total_world = getattr(pc, "world_size_across_dp", 1) if pc is not None else 1
    if total_world <= 1:
        with tempfile.TemporaryDirectory(prefix="vllm_tpu_precompile_") as tmpdir:
            init_file = os.path.join(tmpdir, "dist_init")
            _run_single_worker(0, vllm_config, f"file://{init_file}", 0)
        _prune_cpu_aot_compile_dir()
        return

    import torch.multiprocessing as mp

    # Share CPU-compiled executables across spawned ranks via peer replay so each
    # token bucket is XLA-compiled once per host instead of once per rank.
    # These env vars are ignored by compute_tpu_compilation_hash.
    pp_size = int(getattr(pc, "pipeline_parallel_size", 1) or 1)
    if envs.VLLM_TPU_COMPILE_ONLY_PEER_REPLAY and pp_size == 1:
        os.environ["TPU_PARALLEL_PRECOMPILE"] = "1"
        os.environ["TPU_PRECOMPILE_PEER_REPLAY"] = "1"
        os.environ["TPU_PRECOMPILE_BIGGEST_FIRST"] = "1"
        os.environ.setdefault("TPU_PRECOMPILE_PEER_WAIT_S", "3600")

    xla_flags = envs.XLA_FLAGS
    if "--xla_force_host_platform_device_count" not in xla_flags:
        os.environ["XLA_FLAGS"] = (
            f"{xla_flags} --xla_force_host_platform_device_count={total_world}".strip()
        )

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(
        _spawn_worker_entry,
        args=(vllm_config, f"tcp://127.0.0.1:{port}", port),
        nprocs=total_world,
        join=True,
    )
    _prune_cpu_aot_compile_dir()


def main() -> None:
    run_precompile()


if __name__ == "__main__":
    main()
