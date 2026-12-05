# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A persistent export cache for the megakernel's torch ops.

torch_tpu exports (traces and lowers) every op on its first call in a process
just to fingerprint the module and find the compiled executable. With
VLLM_XLA_CACHE_PATH set, ops built with an ``export_key`` (``megakernel.bridge``)
persist that call's serialized module, fingerprint and output shapes
under ``<VLLM_XLA_CACHE_PATH>/megakernel_export`` (keyed in ``_ExportCache._path``),
and later processes register the module straight from disk.

Ported from Inferact/google-vllm-torchtpu-agentx (k31p-agentx)
``src/vllm_torchtpu/megakernel/export_cache.py``, with the
cache directory renamed ``megakernel_export``.
"""

import contextlib
import hashlib
import os
import pathlib
import pickle
import time
from collections.abc import Callable
from typing import Any

import jax
import torch
from torch_tpu._internal.pallas import pallas as pallas_impl

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_EXPORT_ENV_PREFIXES = ("JAX_",)
_SOURCE_FINGERPRINT: str | None = None


def _source_fingerprint() -> str:
    global _SOURCE_FINGERPRINT
    if _SOURCE_FINGERPRINT is None:
        import importlib.metadata

        import vllm_torchtpu

        digest = hashlib.blake2b(digest_size=16)
        root = pathlib.Path(vllm_torchtpu.__file__).resolve().parent
        for path in sorted(root.rglob("*.py")):
            digest.update(str(path.relative_to(root)).encode())
            digest.update(path.read_bytes())
        for package in ("jax", "jaxlib", "torch_tpu", "libtpu"):
            try:
                version = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                version = "-"
            digest.update(f"{package}={version};".encode())
        _SOURCE_FINGERPRINT = digest.hexdigest()
    return _SOURCE_FINGERPRINT


def _process_rank() -> int:
    with contextlib.suppress(Exception):  # best effort
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return int(torch.distributed.get_rank())
    return int(jax.process_index())


class _ExportCache:
    """The persistent export cache of one op (see the module docstring)."""

    def __init__(self, root: pathlib.Path, export_key: str):
        self.root, self.export_key = root, export_key
        self.shared_rank: int | None = None

    def _path(self, op, args, kwargs, *, rank: int | None = None) -> pathlib.Path:
        """The entry of ``op`` on ``args``. The mesh enters as its shape, axis
        names and device ids relative to its smallest: a trace sees its devices
        by mesh position and relative placement (the ring tables), and the
        device assignment is bound at call time, so a mesh of the same pattern
        on other devices shares the entry."""
        if rank is None:
            rank = self.shared_rank
        if rank is None:
            rank = _process_rank()
        signature: list[object] = []
        for index, arg in enumerate(args):
            if index in op.static_argnums:
                signature.append(("static", repr(arg)))
            elif arg is None:
                signature.append(None)
            elif isinstance(arg, (list, tuple)):  # a Tensor[] argument
                signature.append(tuple((tuple(x.shape), str(x.dtype)) for x in arg))
            else:
                signature.append((tuple(arg.shape), str(arg.dtype)))
        env = sorted(
            (k, v) for k, v in os.environ.items() if k.startswith(_EXPORT_ENV_PREFIXES)
        )
        mesh = None
        if op.mesh:
            ids = [int(d.id) for d in op.mesh.devices.flat]
            mesh = (
                tuple(op.mesh.devices.shape),
                tuple(op.mesh.axis_names),
                tuple(i - min(ids) for i in ids),
            )
        key = repr(
            (
                op.name,
                self.export_key,
                signature,
                sorted((k, repr(v)) for k, v in kwargs.items()),
                repr(op.input_partition_specs),
                repr(op.output_partition_specs),
                tuple(op.donate_argnums),
                op.static_argnums,
                mesh,
                rank,
                _source_fingerprint(),
                env,
            )
        )
        digest = hashlib.blake2b(key.encode(), digest_size=16).hexdigest()
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in op.name)[:80]
        return self.root / f"{safe}-{digest}.pkl"

    def call(self, op, call, args, kwargs):
        kernel_key = pallas_impl._get_kernel_invocation_key(
            op.trace_key, args, kwargs, op.static_argnums
        )
        if kernel_key in op.output_shapes:
            return call(op, *args, **kwargs)
        path = self._path(op, args, kwargs)
        if self._load(op, kernel_key, path):
            return call(op, *args, **kwargs)
        op._recorded_export = None
        result = call(op, *args, **kwargs)
        lowered = op._recorded_export
        fingerprint = op.kernel_key_to_mlir_fingerprint.get(kernel_key)
        if lowered is not None and fingerprint is not None:
            try:
                self._store(path, fingerprint, lowered)
            except OSError as exc:
                logger.warning("export cache: could not store %s: %s", path, exc)
        return result

    def _load(self, op, kernel_key, path: pathlib.Path) -> bool:
        try:
            with open(path, "rb") as handle:
                entry = pickle.load(handle)
            module = (self.root / f"module-{entry['fingerprint']}.mlirbc").read_bytes()
        except (OSError, EOFError, pickle.UnpicklingError, KeyError):
            return False
        started = time.perf_counter()
        pallas_impl.tpu_torch_pallas.register_custom_kernel(
            op.name, entry["fingerprint"], serialized_mlir_module=module
        )
        # Sized from the op's output specs, as torch_tpu's own call sizes them.
        count = len(entry["outputs"])
        specs = (
            pallas_impl._normalize_output_partition_specs(
                op.output_partition_specs, count
            )
            or [None] * count
        )
        outputs = [
            pallas_impl.torch_placeholder(
                jax.core.ShapedArray(shape, dtype), mesh=op.mesh, partition_spec=spec
            )
            for (shape, dtype), spec in zip(entry["outputs"], specs, strict=True)
        ]
        op.kernel_key_to_mlir_fingerprint[kernel_key] = entry["fingerprint"]
        op.output_shapes[kernel_key] = (outputs, entry["out_tree"])
        logger.debug(
            "export cache: %s from %s (%.2f s)",
            op.name,
            path.name,
            time.perf_counter() - started,
        )
        return True

    def _store(self, path: pathlib.Path, fingerprint: str, lowered) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        outputs = [(tuple(aval.shape), aval.dtype) for aval in lowered.out_avals]
        module_path = self.root / f"module-{fingerprint}.mlirbc"
        if not module_path.exists():
            _atomic_write(module_path, bytes(lowered.mlir_module_serialized))
        _atomic_write(
            path,
            pickle.dumps(
                {
                    "fingerprint": fingerprint,
                    "outputs": outputs,
                    "out_tree": lowered.out_tree,
                }
            ),
        )


def _atomic_write(path: pathlib.Path, data: bytes) -> None:
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


_CACHED_CLASSES: dict[type, type] = {}


def _cached_class(cls: type) -> type:
    """``cls`` whose ``__call__`` goes through the op's export cache."""
    cached = _CACHED_CLASSES.get(cls)
    if cached is None:
        call = cls.__call__

        def __call__(self, *args, **kwargs):
            return self._export_cache.call(self, call, args, kwargs)

        cached = type(f"{cls.__name__}WithExportCache", (cls,), {"__call__": __call__})
        _CACHED_CLASSES[cls] = cached
    return cached


def hook(
    export_key: str | None, rank_invariant: bool = False
) -> Callable[[Any], None] | None:
    """The ``sharded_jax_op(configure_callable=...)`` hook that puts an op
    with ``export_key`` on the cache, or None when there is no key or no
    cache path (only an explicitly set, non-empty VLLM_XLA_CACHE_PATH: its
    default is a home directory; empty turns the cache off).
    ``rank_invariant``: the op traces to the same module on every worker,
    so the workers share one entry (whichever exports it first writes it)
    instead of each exporting its own."""
    import vllm.envs as vllm_envs

    if (
        not export_key
        or not vllm_envs.is_set("VLLM_XLA_CACHE_PATH")
        or not vllm_envs.VLLM_XLA_CACHE_PATH
    ):
        return None
    root = pathlib.Path(vllm_envs.VLLM_XLA_CACHE_PATH) / "megakernel_export"

    def configure(op) -> None:
        exported = op.exported

        def recording(*args, **kwargs):
            lowered = exported(*args, **kwargs)
            op._recorded_export = lowered
            return lowered

        op.exported = recording
        op._export_cache = _ExportCache(root, export_key)
        if rank_invariant:
            op._export_cache.shared_rank = 0
        op.__class__ = _cached_class(type(op))

    return configure
