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
import dataclasses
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
import torch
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

# Cache of deserialized + unwrapped custom kernel MLIR keyed by (name, fingerprint).
_KERNEL_RAW_CACHE: dict[tuple[str, str], bytes | str] = {}
_KERNEL_LOCAL_MLIR_CACHE: dict[tuple[str, str], str] = {}
_KERNEL_CACHE_LOCK = threading.Lock()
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
# MLIR deserialization, Shardy global->local unwrapping, and module stitching
# ---------------------------------------------------------------------------


def _parse_jax_mlir_module(serialized_or_text: bytes | str, ctx: Any) -> Any:
    """Parse ``lowered.mlir_module_serialized`` (portable bytecode) or MLIR text."""
    from jaxlib.mlir import ir

    if isinstance(serialized_or_text, str):
        return ir.Module.parse(serialized_or_text, context=ctx)
    if serialized_or_text.startswith(b"ML\xefR"):
        from jaxlib import _jax as xc

        return xc.mlir.deserialize_portable_artifact(serialized_or_text)
    return ir.Module.parse(serialized_or_text.decode("utf-8"), context=ctx)


def _parse_sdy_mesh_axes(mesh_op_str: str) -> list[tuple[str, int]]:
    match = re.search(r"<\[([^\]]*)\]>", mesh_op_str)
    if not match:
        return []
    return [
        (m.group(1), int(m.group(2)))
        for m in re.finditer(r'"([^"]+)"\s*=\s*(\d+)', match.group(1))
    ]


def _compute_replica_groups_from_mesh(
    mesh_axes: Sequence[tuple[str, int]],
    collective_axis_names: Sequence[str],
) -> np.ndarray:
    """Expand ``replica_group_mesh_axes`` into a 2-D int64 device-id matrix."""
    shape = [sz for _, sz in mesh_axes]
    total = int(np.prod(shape)) if shape else 1
    grid = np.arange(total, dtype=np.int64).reshape(shape)
    ax_set = set(collective_axis_names)
    ax_idx = [i for i, (an, _) in enumerate(mesh_axes) if an in ax_set]
    other_idx = [i for i in range(len(shape)) if i not in ax_idx]
    perm = other_idx + ax_idx
    trans = np.transpose(grid, perm)
    group_size = int(np.prod([shape[i] for i in ax_idx])) if ax_idx else 1
    return np.ascontiguousarray(trans.reshape(-1, group_size), dtype=np.int64)


def _strip_sharding_and_entry_attrs(func_op: Any, *, strip_donation: bool) -> None:
    """Remove sharding and optionally donation attrs from a ``func.func``."""
    from jaxlib.mlir import ir

    blocked_prefixes = ("sdy.", "mhlo.")
    blocked_exact = {"jax.result_info"}
    if strip_donation:
        blocked_exact.update({"tf.aliasing_output", "jax.buffer_donor"})

    def _clean_dict_array(attr_name: str) -> None:
        if attr_name not in func_op.attributes:
            return
        cleaned = []
        for d in func_op.attributes[attr_name]:
            kept = {
                a.name: a.attr
                for a in d
                if not a.name.startswith(blocked_prefixes)
                and a.name not in blocked_exact
            }
            cleaned.append(ir.DictAttr.get(kept))
        func_op.attributes[attr_name] = ir.ArrayAttr.get(cleaned)

    _clean_dict_array("arg_attrs")
    _clean_dict_array("res_attrs")


def _rewrite_ops_for_local_stablehlo(
    op: Any,
    meshes: Mapping[str, list[tuple[str, int]]],
) -> None:
    """Rewrite ``replica_group_mesh_axes`` to dense int64 and strip ``sdy.*``."""
    from jaxlib.mlir import ir

    if "replica_groups" in op.attributes:
        rg_str = str(op.attributes["replica_groups"])
        if "replica_group_mesh_axes" in rg_str:
            mm = re.search(r"mesh\s*=\s*@([^\s,>]+)", rg_str)
            if mm is None:
                raise ValueError(f"Could not parse mesh name from {rg_str}")
            m_name = mm.group(1)
            ax_names = re.findall(r'name\s*=\s*"([^"]+)"', rg_str)
            groups = _compute_replica_groups_from_mesh(meshes[m_name], ax_names)
            op.attributes["replica_groups"] = ir.DenseElementsAttr.get(groups)

    for attr_name in ("sdy.sharding", "sdy.sharding_rule", "mhlo.sharding"):
        if attr_name in op.attributes:
            del op.attributes[attr_name]

    for reg in op.regions:
        for blk in reg.blocks:
            for child in blk.operations:
                _rewrite_ops_for_local_stablehlo(child, meshes)


def unwrap_sdy_to_local_in_place(mod: Any) -> None:
    """Convert a global-view JAX MLIR module into local-view StableHLO in place.

    Mirrors ``torch_tpu/csrc/ops/custom_kernels.cc:PartitionGlobalToLocal`` for
    ``shard_map`` / ``sdy.manual_computation`` kernels without needing PJRT:
    - Propagates local tensor shapes across pre-/post-``sdy.manual_computation``
      elementwise ops (e.g. ``gating.astype(jnp.float32)``).
    - Inlines ``sdy.manual_computation`` body ops directly into ``@main``.
    - Rewrites ``#stablehlo.replica_group_mesh_axes`` to explicit dense
      ``replica_groups`` matrices.
    - Strips ``sdy.mesh`` ops and all ``sdy.*``/``mhlo.*`` sharding attributes.
    """
    from jaxlib.mlir import ir

    meshes: dict[str, list[tuple[str, int]]] = {}
    mesh_ops: list[Any] = []
    for op in list(mod.body.operations):
        if op.operation.name == "sdy.mesh":
            mesh_ops.append(op)
            sym = ir.StringAttr(op.attributes["sym_name"]).value
            meshes[sym] = _parse_sdy_mesh_axes(str(op))

    main_op = None
    for op in mod.body.operations:
        if (
            op.operation.name == "func.func"
            and ir.StringAttr(op.attributes["sym_name"]).value == "main"
        ):
            main_op = op
            break

    if main_op is not None:
        block = main_op.regions[0].blocks[0]
        mc_ops = [
            op
            for op in block.operations
            if op.operation.name == "sdy.manual_computation"
        ]
        if mc_ops:
            val_local_type: dict[Any, Any] = {}
            for mc in mc_ops:
                mc_block = mc.regions[0].blocks[0]
                for oper, barg in zip(mc.operands, mc_block.arguments):
                    val_local_type[oper] = barg.type
                mc_ret = list(mc_block.operations)[-1]
                for mc_res, ret_val in zip(mc.results, mc_ret.operands):
                    val_local_type[mc_res] = ret_val.type

            non_mc_ops = [
                op
                for op in block.operations
                if op.operation.name not in ("sdy.manual_computation", "func.return")
            ]

            # Backward pass: propagate local shapes to pre-mc ops & args.
            for op in reversed(non_mc_ops):
                if len(op.results) == 1 and op.results[0] in val_local_type:
                    res_lt = ir.RankedTensorType(val_local_type[op.results[0]])
                    for oper in op.operands:
                        if oper not in val_local_type and isinstance(
                            oper.type, ir.RankedTensorType
                        ):
                            orig_t = ir.RankedTensorType(oper.type)
                            if len(orig_t.shape) == len(res_lt.shape):
                                val_local_type[oper] = ir.RankedTensorType.get(
                                    res_lt.shape, orig_t.element_type
                                )

            # Forward pass: propagate local shapes through post-manual_computation ops.
            for op in non_mc_ops:
                if len(op.results) == 1 and op.results[0] not in val_local_type:
                    in_lts = [
                        val_local_type[oper]
                        for oper in op.operands
                        if oper in val_local_type
                    ]
                    if in_lts and isinstance(op.results[0].type, ir.RankedTensorType):
                        in_lt = ir.RankedTensorType(in_lts[0])
                        orig_r = ir.RankedTensorType(op.results[0].type)
                        if len(orig_r.shape) == len(in_lt.shape):
                            val_local_type[op.results[0]] = ir.RankedTensorType.get(
                                in_lt.shape, orig_r.element_type
                            )

            # Update @main arg types and non-mc op result types.
            new_in_types = []
            for arg in block.arguments:
                lt = val_local_type.get(arg, arg.type)
                arg.set_type(lt)
                new_in_types.append(lt)
            for op in non_mc_ops:
                if op.operation.name == "sdy.sharding_constraint":
                    op.results[0].replace_all_uses_with(op.operands[0])
                    op.erase()
                    continue
                for r in op.results:
                    if r in val_local_type:
                        r.set_type(val_local_type[r])

            # Inline each sdy.manual_computation body.
            for mc in mc_ops:
                mc_block = mc.regions[0].blocks[0]
                mc_ret = list(mc_block.operations)[-1]
                if mc_ret.operation.name != "sdy.return":
                    raise RuntimeError(
                        f"Expected sdy.return terminator, got {mc_ret.operation.name}"
                    )
                for oper, barg in zip(mc.operands, mc_block.arguments):
                    barg.replace_all_uses_with(oper)
                for inner_op in list(mc_block.operations)[:-1]:
                    inner_op.move_before(mc)
                for mc_res, ret_val in zip(mc.results, mc_ret.operands):
                    mc_res.replace_all_uses_with(ret_val)
                mc.erase()

            ret_op = list(block.operations)[-1]
            new_out_types = [v.type for v in ret_op.operands]
            main_op.attributes["function_type"] = ir.TypeAttr.get(
                ir.FunctionType.get(new_in_types, new_out_types)
            )

        _strip_sharding_and_entry_attrs(main_op, strip_donation=False)

    for op in mod.body.operations:
        _rewrite_ops_for_local_stablehlo(op, meshes)

    for mop in mesh_ops:
        mop.erase()

    for attr_name in (
        "mhlo.spmd_parameters_shardings",
        "mhlo.spmd_output_sharding",
    ):
        if attr_name in mod.operation.attributes:
            del mod.operation.attributes[attr_name]

    mod.operation.verify()


def _get_local_kernel_mlir(name: str, kernel_key: str) -> str:
    """Return cached local-view StableHLO text for a registered ``@jax_op``."""
    cache_key = (name, kernel_key)
    with _KERNEL_CACHE_LOCK:
        cached = _KERNEL_LOCAL_MLIR_CACHE.get(cache_key)
        if cached is not None:
            return cached
        raw = _KERNEL_RAW_CACHE.get(cache_key)
    if raw is None:
        raise KeyError(
            f"Custom kernel ({name!r}, {kernel_key!r}) was not captured in "
            "CPU AOT kernel registry"
        )
    import jax
    from jaxlib.mlir import ir

    with jax.interpreters.mlir.make_ir_context() as ctx, ir.Location.unknown():
        mod = _parse_jax_mlir_module(raw, ctx)
        unwrap_sdy_to_local_in_place(mod)
        local_text = mod.operation.get_asm(enable_debug_info=False)
    with _KERNEL_CACHE_LOCK:
        _KERNEL_LOCAL_MLIR_CACHE[cache_key] = local_text
    return local_text


def _sanitize_sym(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"fn_{cleaned}"
    return cleaned


def _alloc_unique_sym(base: str, used: set[str]) -> str:
    cand = _sanitize_sym(base)
    if cand not in used:
        used.add(cand)
        return cand
    i = 0
    while f"{cand}_{i}" in used:
        i += 1
    final = f"{cand}_{i}"
    used.add(final)
    return final


def _import_sub_module_funcs(
    sub_mod: Any,
    target_mod: Any,
    *,
    entry_sym_hint: str,
    used_symbols: set[str],
) -> tuple[str, list[Any], list[Any]]:
    """Move functions from ``sub_mod`` into ``target_mod`` with unique names.

    Returns ``(entry_sym_name, entry_input_types, entry_result_types)``.
    """
    from jaxlib.mlir import ir

    funcs = [op for op in sub_mod.body.operations if op.operation.name == "func.func"]
    if not funcs:
        raise ValueError(f"Sub-module for {entry_sym_hint!r} contains no func.func ops")

    entry_fn = None
    if len(funcs) == 1:
        entry_fn = funcs[0]
    else:
        for fn in funcs:
            if ir.StringAttr(fn.attributes["sym_name"]).value == "main":
                entry_fn = fn
                break
    if entry_fn is None:
        raise ValueError(
            f"Multi-function sub-module for {entry_sym_hint!r} has no @main"
        )

    entry_sym = _alloc_unique_sym(entry_sym_hint, used_symbols)
    rename_pairs: list[tuple[Any, str, str]] = []
    for fn in funcs:
        old_name = ir.StringAttr(fn.attributes["sym_name"]).value
        if fn == entry_fn:
            new_name = entry_sym
        else:
            new_name = _alloc_unique_sym(f"{entry_sym}__{old_name}", used_symbols)
        rename_pairs.append((fn, old_name, new_name))

    # First rename to temporary collision-free names inside sub_mod if any
    # target name happens to match another function's old name in sub_mod.
    old_names = {old for _, old, _ in rename_pairs}
    for idx, (fn, old_name, new_name) in enumerate(rename_pairs):
        if old_name == new_name:
            continue
        if new_name in old_names:
            tmp_name = f"__tmp_rename_{idx}_{new_name}"
            ir.SymbolTable.replace_all_symbol_uses(
                old_name, tmp_name, sub_mod.operation
            )
            fn.attributes["sym_name"] = ir.StringAttr.get(tmp_name)
            rename_pairs[idx] = (fn, tmp_name, new_name)

    for fn, old_name, new_name in rename_pairs:
        if old_name != new_name:
            ir.SymbolTable.replace_all_symbol_uses(
                old_name, new_name, sub_mod.operation
            )
            fn.attributes["sym_name"] = ir.StringAttr.get(new_name)

    entry_ftype = ir.FunctionType(
        ir.TypeAttr(entry_fn.attributes["function_type"]).value
    )
    entry_inputs = list(entry_ftype.inputs)
    entry_results = list(entry_ftype.results)

    # Move all functions into target_mod as private helpers, stripping entry-only attrs.
    for fn, _, _ in rename_pairs:
        _strip_sharding_and_entry_attrs(fn, strip_donation=True)
        fn.attributes["sym_visibility"] = ir.StringAttr.get("private")
        fn.operation.detach_from_parent()
        target_mod.body.append(fn.operation)

    return entry_sym, entry_inputs, entry_results


@dataclasses.dataclass
class _StitchedCallStep:
    """One function call inside the stitched ``@main``."""

    kind: str  # "seg" or "jax_op"
    mlir_text: str
    dedup_key: tuple[str, str] | None  # None for segments, (name, fp) for jax_ops
    sym_hint: str
    input_ids: list[int]
    output_ids: list[int]


def _torch_dtype_to_mlir_elem_type(dtype: torch.dtype) -> Any:
    from jaxlib.mlir import ir

    mapping = {
        torch.float32: lambda: ir.F32Type.get(),
        torch.float64: lambda: ir.F64Type.get(),
        torch.float16: lambda: ir.F16Type.get(),
        torch.bfloat16: lambda: ir.BF16Type.get(),
        torch.float8_e4m3fn: lambda: ir.Float8E4M3FNType.get(),
        torch.float8_e4m3fnuz: lambda: ir.Float8E4M3FNUZType.get(),
        torch.float8_e5m2: lambda: ir.Float8E5M2Type.get(),
        torch.float8_e5m2fnuz: lambda: ir.Float8E5M2FNUZType.get(),
        torch.float8_e8m0fnu: lambda: ir.Type.parse("f8E8M0FNU"),
        torch.float4_e2m1fn_x2: lambda: ir.Type.parse("f4E2M1FN"),
        torch.bool: lambda: ir.IntegerType.get_signless(1),
        torch.int8: lambda: ir.IntegerType.get_signless(8),
        torch.int16: lambda: ir.IntegerType.get_signless(16),
        torch.int32: lambda: ir.IntegerType.get_signless(32),
        torch.int64: lambda: ir.IntegerType.get_signless(64),
        torch.uint8: lambda: ir.IntegerType.get_unsigned(8),
        torch.uint16: lambda: ir.IntegerType.get_unsigned(16),
        torch.uint32: lambda: ir.IntegerType.get_unsigned(32),
        torch.uint64: lambda: ir.IntegerType.get_unsigned(64),
    }
    factory = mapping.get(dtype)
    if factory is None:
        raise NotImplementedError(f"Unsupported torch dtype for MLIR: {dtype}")
    return factory()


def _torch_tensor_to_mlir_type(tensor: torch.Tensor) -> Any:
    from jaxlib.mlir import ir

    shape = list(tensor.shape)
    if tensor.dtype == torch.float4_e2m1fn_x2 and shape:
        shape[-1] *= 2
    return ir.RankedTensorType.get(shape, _torch_dtype_to_mlir_elem_type(tensor.dtype))


def stitch_mlir_modules(
    *,
    main_arg_tensors: Sequence[torch.Tensor],
    steps: Sequence[_StitchedCallStep],
    main_output_ids: Sequence[int],
    donated_main_args: Sequence[int] = (),
    module_name: str | None = None,
) -> str:
    """Stitch segments and deduplicated ``@jax_op`` modules into one MLIR module."""
    import jax
    from jaxlib.mlir import ir
    from jaxlib.mlir.dialects import func as func_dialect

    with jax.interpreters.mlir.make_ir_context() as ctx, ir.Location.unknown():
        target_mod = ir.Module.create()
        if module_name:
            target_mod.operation.attributes["sym_name"] = ir.StringAttr.get(
                _sanitize_sym(module_name)
            )

        used_symbols: set[str] = {"main"}
        imported_by_key: dict[tuple[str, str], tuple[str, list[Any], list[Any]]] = {}
        resolved_steps: list[
            tuple[str, list[Any], list[Any], list[int], list[int]]
        ] = []

        for step in steps:
            if step.dedup_key is not None and step.dedup_key in imported_by_key:
                sym, in_tys, out_tys = imported_by_key[step.dedup_key]
            else:
                sub_mod = ir.Module.parse(step.mlir_text, context=ctx)
                sym, in_tys, out_tys = _import_sub_module_funcs(
                    sub_mod,
                    target_mod,
                    entry_sym_hint=step.sym_hint,
                    used_symbols=used_symbols,
                )
                if step.dedup_key is not None:
                    imported_by_key[step.dedup_key] = (sym, in_tys, out_tys)
            resolved_steps.append(
                (sym, in_tys, out_tys, step.input_ids, step.output_ids)
            )

        main_in_types = [_torch_tensor_to_mlir_type(t) for t in main_arg_tensors]

        # Build @main with placeholder return type first, then finalize after body.
        with ir.InsertionPoint(target_mod.body):
            # Determine output types by simulating SSA value types across steps.
            ssa_types: dict[int, Any] = {
                idx: ty for idx, ty in enumerate(main_in_types)
            }
            for _sym, _in_tys, out_tys, _in_ids, out_ids in resolved_steps:
                if len(out_tys) != len(out_ids):
                    raise RuntimeError(
                        f"MLIR stitch output arity mismatch for {_sym}: "
                        f"callee returns {len(out_tys)}, expected {len(out_ids)}"
                    )
                for oid, oty in zip(out_ids, out_tys):
                    ssa_types[oid] = oty
            main_out_types = [ssa_types[oid] for oid in main_output_ids]

            main_ftype = ir.FunctionType.get(main_in_types, main_out_types)
            main_func = func_dialect.FuncOp("main", main_ftype)
            main_func.attributes["sym_visibility"] = ir.StringAttr.get("public")

            donated_set = {
                int(i) for i in donated_main_args if 0 <= int(i) < len(main_in_types)
            }
            if donated_set:
                arg_attrs = [
                    ir.DictAttr.get(
                        {"jax.buffer_donor": ir.BoolAttr.get(True)}
                        if i in donated_set
                        else {}
                    )
                    for i in range(len(main_in_types))
                ]
                main_func.attributes["arg_attrs"] = ir.ArrayAttr.get(arg_attrs)

            entry_block = main_func.add_entry_block()
            ssa_vals: dict[int, Any] = {
                idx: arg for idx, arg in enumerate(entry_block.arguments)
            }

            with ir.InsertionPoint(entry_block):
                for sym, in_tys, out_tys, in_ids, out_ids in resolved_steps:
                    if len(in_tys) != len(in_ids):
                        raise RuntimeError(
                            f"MLIR stitch input arity mismatch for {sym}: "
                            f"callee expects {len(in_tys)}, got {len(in_ids)}"
                        )
                    call_operands = [ssa_vals[iid] for iid in in_ids]
                    call_op = func_dialect.CallOp(
                        out_tys,
                        ir.FlatSymbolRefAttr.get(sym),
                        call_operands,
                    )
                    for oid, res_val in zip(out_ids, call_op.results):
                        ssa_vals[oid] = res_val

                ret_operands = [ssa_vals[oid] for oid in main_output_ids]
                func_dialect.ReturnOp(ret_operands)

        target_mod.operation.verify()
        return target_mod.operation.get_asm(enable_debug_info=False)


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
