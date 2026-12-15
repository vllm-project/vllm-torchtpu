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
"""Zero-torch_tpu-change CPU-only AOT compilation for TPU7x/TPU targets.

Compiles Dynamo FX graphs on a CPU-only host (zero physical TPUs) into native
``BundledAOTAutogradResult`` cache entries containing real serialized
``xla::PjRtExecutable`` binaries loadable by unmodified ``torch_tpu`` on TPU
via ``TpuCompilerAdaptor.load()`` with zero on-TPU recompilations.

Pipeline (all using stock APIs already present in ``torch_tpu`` and ``jax``):
1. Run TorchTPU's exact ``aot_autograd`` + ``StaticCompiler`` FX passes inside
   ``_serialization_context(example_inputs, enable=True)`` so PyTorch produces
   a native ``BundledAOTAutogradResult``.
2. Trace the post-autograd FX graph over ``tpu_torch_compile.placeholder_like``
   tensors with ``tpu_torch_pallas`` hooked:
   - PyTorch/ATen segments lower via ``tpu_torch_compile.build_mlir()`` (no PJRT).
   - ``@jax_op`` / Pallas kernels are intercepted before C++ ``InjectCustomKernel``,
     deserialized from StableHLO bytecode, unwrapped from ``sdy.manual_computation``
     into local-view StableHLO (with explicit ``replica_groups``), and deduplicated.
   - Buffer donations (``donate_argnums`` / ``donated_inputs``) propagate to
     ``{jax.buffer_donor = true}`` on ``@main`` arguments so XLA aliases large
     buffers (such as the unified KV pool) in place.
3. Stitch all segment and custom-kernel functions into a single verified
   ``jaxlib.mlir.ir.Module`` and compile via JAX's ``CompileOnlyPyClient``
   (``jax.experimental.topologies.get_topology_desc``) using ``torch_tpu``'s
   exact ``CompileOptions`` and ``env_option_overrides``.
4. Strip the 1-varint-delimited ``pjrt_ifrt`` metadata prefix from
   ``exe.serialize()`` to recover raw ``xla::PjRtExecutable`` bytes, and wrap
   in ``_CpuAotCompiledArtifact`` whose ``__reduce__()`` emits
   ``torch_tpu``'s native ``_unpickle_compiled_executable``.
"""

from __future__ import annotations

import contextlib
import copy
import fcntl
import gc
import hashlib
import inspect
import os
import pickle
import re
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

import numpy as np
import torch.fx as fx

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Matches torch_tpu/csrc/common/compilation.cc:kTupleArgumentsThreshold.
_K_TUPLE_ARGUMENTS_THRESHOLD = 2000

# Matches torch_tpu/csrc/common/compilation.cc:SetTpuOptions.
_TORCH_TPU_DEFAULT_ENV_OVERRIDES: tuple[tuple[str, Any], ...] = (
    ("xla_jf_program_hbm_alignment_in_kib", 1),
    ("xla_tpu_autofdo", False),
    ("xla_tpu_enable_flash_attention", False),
    ("xla_tpu_vmem_scavenging_mode", "SAFE_IFF_KERNEL_REQUIRED"),
)

# Maps TPU_ACCELERATOR_TYPE prefix ->
# (device_kind, num_cores_per_chip, num_cores_per_device, topo_prefix).
# On dual-core non-Megacore chips (TPU7x, TPU7), each logical TpuDevice exposes
# num_cores=1 (1 TensorCore per logical device) while 2 logical devices share a
# physical chip (used for topology chip-count math: 8 devices -> 4 chips = 2x2x1).
_ACCELERATOR_SPECS: tuple[tuple[str, tuple[str, int, int, str]], ...] = (
    ("v7x", ("TPU7x", 2, 1, "tpu7x")),
    ("tpu7x", ("TPU7x", 2, 1, "tpu7x")),
    ("v7", ("TPU7", 2, 1, "tpu7")),
    ("tpu7", ("TPU7", 2, 1, "tpu7")),
    ("v6e", ("TPU v6e", 1, 1, "v6e")),
    ("v5p", ("TPU v5p", 2, 2, "v5p")),
    ("v5litepod", ("TPU v5e", 1, 1, "v5e")),
    ("v5e", ("TPU v5e", 1, 1, "v5e")),
    ("v4", ("TPU v4", 2, 2, "v4")),
)

_TOPOLOGY_CACHE: dict[tuple[str, tuple[int, ...]], Any] = {}
_TOPOLOGY_LOCK = threading.Lock()
_TPU_INFO_SHIM_SPEC: tuple[str, int] | None = None


# ---------------------------------------------------------------------------
# Target TPU topology, CompileOnlyPyClient, and CompileOptions
# ---------------------------------------------------------------------------


def target_tpu_device_spec(accelerator_type: str | None = None) -> tuple[str, int]:
    """Return ``(device_kind, num_cores_per_device)`` for ``TPU_ACCELERATOR_TYPE``."""
    target = (
        accelerator_type
        if accelerator_type is not None
        else (envs.TPU_ACCELERATOR_TYPE or "")
    ).lower()
    for prefix, (device_kind, _cpc, num_cores_per_dev, _topo) in _ACCELERATOR_SPECS:
        if target.startswith(prefix):
            return device_kind, num_cores_per_dev
    return "TPU7x", 1


def target_tpu_cores_per_chip(accelerator_type: str | None = None) -> int:
    """Return physical logical devices per chip for ``TPU_ACCELERATOR_TYPE``."""
    target = (
        accelerator_type
        if accelerator_type is not None
        else (envs.TPU_ACCELERATOR_TYPE or "")
    ).lower()
    for prefix, (_kind, cores_per_chip, _cpd, _topo) in _ACCELERATOR_SPECS:
        if target.startswith(prefix):
            return cores_per_chip
    return 2


def install_compile_only_tpu_info_shim(accelerator_type: str | None = None) -> None:
    """Make ``pltpu.get_tpu_info()`` return target TPU chip info without an active
    outer ``use_abstract_mesh`` context.

    Holding an outer ``use_abstract_mesh(size=world_size)`` across compilation
    causes JAX to reject single-device ``@jax_op``s whose internal JAX body
    calls ``jax.shard_map(..., mesh=Mesh('model': 1))``. Patching
    ``jax._src.tpu_info.{get_device_kind,get_num_device_cores}`` avoids holding
    any outer abstract mesh while returning the exact target TPU ``TpuInfo``.
    """
    global _TPU_INFO_SHIM_SPEC
    spec = target_tpu_device_spec(accelerator_type)
    if spec == _TPU_INFO_SHIM_SPEC:
        return
    try:
        from jax._src import mesh as mesh_lib
        from jax._src import tpu_info as jax_tpu_info
    except ImportError:
        return

    device_kind, num_cores_per_dev = spec

    def _compile_only_get_device_kind() -> str:
        abstract_device = mesh_lib.get_abstract_mesh().abstract_device
        if abstract_device is not None and abstract_device.platform == "tpu":
            return abstract_device.device_kind
        return device_kind

    def _compile_only_get_num_device_cores() -> int:
        abstract_device = mesh_lib.get_abstract_mesh().abstract_device
        if abstract_device is not None and abstract_device.platform == "tpu":
            return abstract_device.num_cores
        return num_cores_per_dev

    jax_tpu_info.get_device_kind = _compile_only_get_device_kind  # type: ignore[assignment]
    jax_tpu_info.get_num_device_cores = _compile_only_get_num_device_cores  # type: ignore[assignment]
    if hasattr(jax_tpu_info.get_tpu_info, "cache_clear"):
        jax_tpu_info.get_tpu_info.cache_clear()
    _TPU_INFO_SHIM_SPEC = spec


def _target_topology_prefix(accelerator_type: str | None = None) -> str:
    target = (
        accelerator_type
        if accelerator_type is not None
        else (envs.TPU_ACCELERATOR_TYPE or "")
    ).lower()
    for prefix, (_device_kind, _cpc, _cpd, topo_prefix) in _ACCELERATOR_SPECS:
        if target.startswith(prefix):
            return topo_prefix
    return "tpu7x"


def _parse_int_tuple(raw: str) -> tuple[int, ...] | None:
    parts = [p.strip() for p in re.split(r"[,xX]", raw.strip()) if p.strip()]
    if not parts:
        return None
    try:
        return tuple(int(p) for p in parts)
    except ValueError:
        return None


def resolve_topology_spec(
    *,
    accelerator_type: str | None = None,
    topology_env: str | None = None,
    chips_per_host_bounds_env: str | None = None,
    world_size: int | None = None,
) -> tuple[str, tuple[int, ...]]:
    """Resolve ``(topology_name, chips_per_host_bounds)`` for ``get_topology_desc``."""
    topo_prefix = _target_topology_prefix(accelerator_type)
    num_cores = target_tpu_cores_per_chip(accelerator_type)
    raw_topo = (topology_env if topology_env is not None else envs.TPU_TOPOLOGY).strip()
    raw_bounds = (
        chips_per_host_bounds_env
        if chips_per_host_bounds_env is not None
        else envs.TPU_CHIPS_PER_HOST_BOUNDS
    ).strip()

    is_3d = topo_prefix in ("tpu7x", "tpu7", "v5p", "v4")

    if raw_topo:
        topo_shape = raw_topo.split(":", 1)[-1]
        topo_dims = _parse_int_tuple(topo_shape)
    else:
        topo_dims = None

    bounds = _parse_int_tuple(raw_bounds) if raw_bounds else None

    if topo_dims is None:
        if bounds is not None:
            topo_dims = bounds
        else:
            ws = world_size or int(os.environ.get("WORLD_SIZE", "1") or "1")
            chips = max(1, (ws + num_cores - 1) // num_cores)
            if is_3d:
                if chips == 4:
                    topo_dims = (2, 2, 1)
                elif chips == 2:
                    topo_dims = (2, 1, 1)
                elif chips == 1:
                    topo_dims = (1, 1, 1)
                else:
                    topo_dims = (chips, 1, 1)
            else:
                if chips == 8:
                    topo_dims = (2, 4)
                elif chips == 4:
                    topo_dims = (2, 2)
                elif chips == 2:
                    topo_dims = (1, 2)
                else:
                    topo_dims = (1, 1)

    if bounds is None:
        bounds = topo_dims

    topo_name = f"{topo_prefix}:{'x'.join(str(d) for d in topo_dims)}"
    return topo_name, bounds


def get_compile_only_topology(
    *,
    accelerator_type: str | None = None,
    topology_env: str | None = None,
    chips_per_host_bounds_env: str | None = None,
    world_size: int | None = None,
) -> Any:
    """Return a cached JAX TPU ``DeviceTopology`` (with ``CompileOnlyPyClient``)."""
    topo_name, bounds = resolve_topology_spec(
        accelerator_type=accelerator_type,
        topology_env=topology_env,
        chips_per_host_bounds_env=chips_per_host_bounds_env,
        world_size=world_size,
    )
    key = (topo_name, bounds)
    with _TOPOLOGY_LOCK:
        cached = _TOPOLOGY_CACHE.get(key)
        if cached is not None:
            return cached
        os.environ.setdefault("TPU_SKIP_MDS_QUERY", "true")
        os.environ.setdefault("ALLOW_MULTIPLE_LIBTPU_LOAD", "1")
        from jax.experimental import topologies

        logger.info(
            "[CpuAotCompiler] Initializing CompileOnly topology %s "
            "(chips_per_host_bounds=%s)",
            topo_name,
            bounds,
        )
        topo = topologies.get_topology_desc(
            platform="tpu",
            topology_name=topo_name,
            chips_per_host_bounds=bounds,
        )
        _TOPOLOGY_CACHE[key] = topo
        return topo


def _parse_internal_xla_options_env() -> dict[str, str]:
    raw = envs.TORCH_TPU_INTERNAL_XLA_OPTIONS.strip()
    if not raw:
        return {}
    result: dict[str, str] = {}
    for token in raw.split():
        if "=" in token:
            k, v = token.split("=", 1)
            if k:
                result[k] = v
    return result


def build_compile_options(
    *,
    device_assignment: Sequence[int] | None,
    num_main_args: int,
    world_size: int = 1,
    extra_xla_options: Mapping[str, str] | None = None,
) -> Any:
    """Construct ``xc.CompileOptions`` matching ``compilation.cc``."""
    from jax._src.lib import xla_client as xc

    da_list = (
        [int(d) for d in device_assignment]
        if device_assignment
        else list(range(max(1, int(world_size))))
    )
    num_partitions = len(da_list)

    opts = xc.CompileOptions()
    ebo = opts.executable_build_options
    ebo.num_replicas = 1
    ebo.num_partitions = num_partitions
    ebo.use_spmd_partitioning = True
    ebo.use_shardy_partitioner = True
    ebo.device_assignment = xc.DeviceAssignment.create(
        np.asarray([da_list], dtype=np.int32)
    )

    if num_main_args > _K_TUPLE_ARGUMENTS_THRESHOLD:
        opts.parameter_is_tupled_arguments = True

    merged: dict[str, Any] = dict(_TORCH_TPU_DEFAULT_ENV_OVERRIDES)
    env_overrides = _parse_internal_xla_options_env()
    if extra_xla_options:
        env_overrides.update(extra_xla_options)

    for key, val in sorted(env_overrides.items()):
        if key == "xla_optimization_level":
            if hasattr(ebo, "optimization_level"):
                level_map = {"O0": 0, "O1": 1, "O2": 2, "O3": 3}
                if str(val).upper() in level_map:
                    ebo.optimization_level = level_map[str(val).upper()]
        elif key == "xla_memory_fitting_level":
            if hasattr(ebo, "memory_fitting_level"):
                level_map = {"O0": 0, "O1": 1, "O2": 2, "O3": 3}
                if str(val).upper() in level_map:
                    ebo.memory_fitting_level = level_map[str(val).upper()]
        else:
            merged[key] = str(val)

    opts.env_option_overrides = sorted(merged.items(), key=lambda kv: kv[0])
    return opts


# ---------------------------------------------------------------------------
# IFRT executable wire format unwrapping & native CompiledArtifact proxy
# ---------------------------------------------------------------------------


def strip_ifrt_header(ifrt_bytes: bytes) -> bytes:
    """Strip the 1-varint-delimited ``pjrt_ifrt`` header from ``exe.serialize()``.

    JAX's ``CompileOnlyPyClient`` serializes executables as:
      ``[varint len][SerializedXlaExecutableMetadata ("pjrt_ifrt")][raw PjRt]``
    whereas ``torch_tpu``'s ``load_serialized_executable()`` expects the raw
    ``xla::PjRtExecutable::SerializeExecutable()`` bytes directly.
    """
    if not ifrt_bytes:
        raise ValueError("Empty serialized executable bytes from CompileOnlyPyClient")
    length = 0
    shift = 0
    pos = 0
    n = len(ifrt_bytes)
    while True:
        if pos >= n:
            raise ValueError("Truncated varint in serialized IFRT executable")
        b = ifrt_bytes[pos]
        pos += 1
        length |= (b & 0x7F) << shift
        if not (b & 0x80):
            break
        shift += 7
        if shift > 63:
            raise ValueError("Overflow decoding varint in serialized IFRT executable")
    end = pos + length
    if end > n:
        raise ValueError(f"Truncated IFRT metadata header: need {end} bytes, got {n}")
    header = ifrt_bytes[pos:end]
    if b"pjrt_ifrt" not in header:
        raise ValueError(
            f"Unexpected IFRT header (missing 'pjrt_ifrt'): {header[:64]!r}"
        )
    return ifrt_bytes[end:]


def _build_unpickle_compiled_executable_args(
    raw_pjrt_bytes: bytes,
    reconstruct_fx_outputs_fn: Any,
    updates_default_generator_state: bool,
    dynamic_outputs: Sequence[bool] | None,
    unique_output_indices: Sequence[int] | None,
) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    """Build ``(_unpickle_compiled_executable, args)`` matching installed torch_tpu."""
    from torch_tpu._internal.compile.torch_tpu_compiled_executable import (
        _unpickle_compiled_executable,
    )

    all_args = (
        raw_pjrt_bytes,
        reconstruct_fx_outputs_fn,
        updates_default_generator_state,
        dynamic_outputs,
        unique_output_indices,
    )
    try:
        params = list(
            inspect.signature(_unpickle_compiled_executable).parameters.values()
        )
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
        if not has_varargs:
            return _unpickle_compiled_executable, all_args[: len(params)]
    except (TypeError, ValueError):
        pass
    return _unpickle_compiled_executable, all_args


def _make_cpu_aot_compiled_artifact_cls() -> type:
    """Lazily define ``_CpuAotCompiledArtifact(CompiledArtifact)``."""
    from torch_tpu._internal.compile.torch_tpu_compiled_executable import (
        CompiledArtifact,
    )

    class _CpuAotCompiledArtifact(CompiledArtifact):
        """CPU-compiled AOT artifact unpickling as TorchTpuCompiledExecutable."""

        def __init__(
            self,
            raw_pjrt_bytes: bytes,
            reconstruct_fx_outputs_fn: Any,
            updates_default_generator_state: bool = False,
            dynamic_outputs: Sequence[bool] | None = None,
            unique_output_indices: Sequence[int] | None = None,
        ) -> None:
            super().__init__()
            self._raw_pjrt_bytes = raw_pjrt_bytes
            self._reconstruct_fx_outputs_fn = reconstruct_fx_outputs_fn
            self._updates_default_generator_state = updates_default_generator_state
            self._dynamic_outputs = (
                list(dynamic_outputs) if dynamic_outputs is not None else None
            )
            self._unique_output_indices = (
                list(unique_output_indices)
                if unique_output_indices is not None
                else None
            )

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError(
                "_CpuAotCompiledArtifact cannot execute on a CPU-only host; "
                "deserialize on a TPU host via TpuCompilerAdaptor.load()."
            )

        def __deepcopy__(self, _memo: dict[int, Any]) -> Any:
            # Prevent copy.deepcopy (e.g. BundledAOTAutogradResult.pre_save) from
            # falling back to __reduce__ and invoking PJRT unpickling.
            return self

        def __reduce__(self) -> tuple[Callable[..., Any], tuple[Any, ...]]:
            return _build_unpickle_compiled_executable_args(
                self._raw_pjrt_bytes,
                self._reconstruct_fx_outputs_fn,
                self._updates_default_generator_state,
                self._dynamic_outputs,
                self._unique_output_indices,
            )

        def prepare_for_serialization(self) -> None:
            pass

        def post_compile(
            self,
            example_inputs: Sequence[Any],
            constants: Any,
            graph_kwargs: Any,
        ) -> None:
            pass

        def set_triton_bundle(self, triton_bundle: Any) -> None:
            pass

        def fingerprint(self) -> str:
            return hashlib.sha256(self._raw_pjrt_bytes).hexdigest()

    return _CpuAotCompiledArtifact


_CPU_AOT_ARTIFACT_CLS: type | None = None


def make_cpu_aot_compiled_artifact(
    raw_pjrt_bytes: bytes,
    reconstruct_fx_outputs_fn: Any,
    *,
    updates_default_generator_state: bool = False,
    dynamic_outputs: Sequence[bool] | None = None,
    unique_output_indices: Sequence[int] | None = None,
) -> Any:
    global _CPU_AOT_ARTIFACT_CLS
    if _CPU_AOT_ARTIFACT_CLS is None:
        _CPU_AOT_ARTIFACT_CLS = _make_cpu_aot_compiled_artifact_cls()
    return _CPU_AOT_ARTIFACT_CLS(
        raw_pjrt_bytes=raw_pjrt_bytes,
        reconstruct_fx_outputs_fn=reconstruct_fx_outputs_fn,
        updates_default_generator_state=updates_default_generator_state,
        dynamic_outputs=dynamic_outputs,
        unique_output_indices=unique_output_indices,
    )


class _CompileOnlySafeUnpickler(pickle.Unpickler):
    """Unpickler for CPU-only peer replay that avoids PJRT executable loading.

    Validates ``TpuCompilationHandle`` metadata (key, signature, fingerprint,
    was_wrapped) on CPU without calling ``load_serialized_executable``.
    """

    def find_class(self, module: str, name: str) -> Any:
        if (
            module == "torch_tpu._internal.compile.torch_tpu_compiled_executable"
            and name == "_unpickle_compiled_executable"
        ):
            return _compile_only_unpickle_stub
        return super().find_class(module, name)


def _compile_only_unpickle_stub(*args: Any) -> dict[str, Any]:
    raw_len = len(args[0]) if args and isinstance(args[0], (bytes, bytearray)) else 0
    return {"_cpu_aot_stub": True, "pjrt_bytes": raw_len}


def load_handle_without_pjrt(path: str) -> Any:
    """Unpickle a ``TpuCompilationHandle`` on CPU without loading PJRT executables."""
    with open(path, "rb") as f:
        return _CompileOnlySafeUnpickler(f).load()


# ---------------------------------------------------------------------------
# TorchTPU internal API adapters (single seam for upstreaming to torch_tpu)
# ---------------------------------------------------------------------------


def make_compile_only_pallas_device(
    device_id: int,
    process_index: int = 0,
    accelerator_type: str | None = None,
) -> Any:
    """Build a mock Pallas TPU device for CPU-only JAX meshes.

    Consolidates ``torch_tpu._internal.pallas._mock_device._PallasDevice``
    construction here so callers outside ``cpu_aot_compiler`` do not import
    ``torch_tpu._internal`` directly.
    """
    from torch_tpu._internal.pallas._mock_device import _PallasDevice

    device_kind, num_cores = target_tpu_device_spec(accelerator_type)
    return _PallasDevice(
        id=int(device_id),
        process_index=int(process_index),
        device_kind=device_kind,
        num_cores=num_cores,
    )


def install_compile_only_tpu_backend_stub(
    stub_factory: Callable[[fx.GraphModule], Callable[..., Any]],
) -> None:
    """Replace ``TpuBackend.__call__`` with a CPU compile-only stub.

    Consolidates ``torch_tpu._internal.compile._backend.TpuBackend`` patching
    so helper compilations bypassing ``TpuCompilerAdaptor`` do not invoke live
    PJRT on CPU-only hosts.
    """
    from torch_tpu._internal.compile._backend import TpuBackend

    TpuBackend.__call__ = lambda self, gm, example_inputs, **kw: stub_factory(gm)  # type: ignore[method-assign]


def export_fx_to_mlir_text(
    graph: fx.GraphModule,
    example_inputs: Sequence[Any],
) -> str:
    """Lower an FX graph to StableHLO MLIR text via ``torch_tpu`` export.

    Used by the optional ``VLLM_TPU_COMPILE_ONLY_AOT=0`` fallback path.
    Consolidates ``torch_tpu._internal.export.fx_to_mlir`` inside
    ``cpu_aot_compiler``.
    """
    from torch_tpu._internal import export as torch_tpu_export

    exported_mlir = torch_tpu_export.fx_to_mlir(
        copy.deepcopy(graph),
        list(example_inputs),
        build_mlir_module=True,
    )
    if exported_mlir is not None and exported_mlir.module is not None:
        return exported_mlir.serialize_text()
    return ""


# ---------------------------------------------------------------------------
# Cross-process CPU XLA compile concurrency slot limiter
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _xla_compile_slot() -> Iterator[None]:
    """Limit concurrent CPU XLA compilations across spawned DP workers to avoid OOM."""
    max_slots = envs.VLLM_TPU_COMPILE_ONLY_XLA_CONCURRENCY
    if max_slots <= 0:
        yield
        return

    lock_dir = os.path.join(tempfile.gettempdir(), "vllm_tpu_cpu_aot_locks")
    os.makedirs(lock_dir, exist_ok=True)
    acquired_fd: int | None = None
    slot_idx = 0
    try:
        while acquired_fd is None:
            for idx in range(max_slots):
                lock_path = os.path.join(lock_dir, f"slot_{idx}.lock")
                fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o666)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    acquired_fd = fd
                    slot_idx = idx
                    break
                except BlockingIOError:
                    os.close(fd)
            if acquired_fd is None:
                time.sleep(0.25)
        logger.debug(
            "[CpuAotCompiler] Acquired CPU XLA compile slot %d/%d", slot_idx, max_slots
        )
        yield
    finally:
        if acquired_fd is not None:
            with contextlib.suppress(OSError):
                fcntl.flock(acquired_fd, fcntl.LOCK_UN)
            with contextlib.suppress(OSError):
                os.close(acquired_fd)


# ---------------------------------------------------------------------------
# Compile stitched MLIR via JAX CompileOnlyPyClient -> raw PJRT executable
# ---------------------------------------------------------------------------


def compile_mlir_to_raw_pjrt_bytes(
    mlir_text: str,
    *,
    device_assignment: Sequence[int] | None = None,
    num_main_args: int = 0,
    extra_xla_options: Mapping[str, str] | None = None,
) -> tuple[bytes, Any]:
    """Compile local-view StableHLO MLIR on CPU via ``CompileOnlyPyClient``.

    Returns ``(raw_pjrt_bytes, compiled_memory_stats)``.
    """
    import jax
    from jax._src.lib import xla_client as xc
    from jaxlib.mlir import ir

    world_size = int(os.environ.get("WORLD_SIZE", "1") or "1")
    topo = get_compile_only_topology(world_size=world_size)
    opts = build_compile_options(
        device_assignment=device_assignment,
        num_main_args=num_main_args,
        world_size=world_size,
        extra_xla_options=extra_xla_options,
    )

    topo_devs = list(topo.devices)
    da_list = (
        [int(d) for d in device_assignment]
        if device_assignment
        else list(range(max(1, world_size)))
    )
    by_id = {int(d.id): d for d in topo_devs}
    if all(d in by_id for d in da_list):
        selected_devs = tuple(by_id[d] for d in da_list)
    else:
        selected_devs = tuple(topo_devs[: len(da_list)])

    client = topo_devs[0].client
    t0 = time.perf_counter()
    with _xla_compile_slot():
        with jax.interpreters.mlir.make_ir_context() as ctx:
            ir_mod = ir.Module.parse(mlir_text, context=ctx)
            exe = client.compile(ir_mod, xc.DeviceList(selected_devs), opts)
        mem_stats = None
        with contextlib.suppress(Exception):
            mem_stats = exe.get_compiled_memory_stats()
        ifrt_bytes = exe.serialize()
        del exe
    dt = time.perf_counter() - t0
    raw_pjrt_bytes = strip_ifrt_header(ifrt_bytes)
    del ifrt_bytes
    gc.collect()
    logger.info(
        "[CpuAotCompiler] XLA CPU AOT compile succeeded in %.2fs | "
        "partitions=%d | raw_pjrt=%.2f MiB | mem_stats=%s",
        dt,
        len(selected_devs),
        len(raw_pjrt_bytes) / (1024 * 1024),
        mem_stats,
    )
    return raw_pjrt_bytes, mem_stats
