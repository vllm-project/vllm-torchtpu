# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Running JAX/Pallas megakernels as torch ops inside vLLM's workers.

A megakernel is a pure JAX/Pallas SPMD program over every device; each worker
drives its own device through torch custom ops:

* :func:`kernel_mesh` is the mesh the ops run on, over every device in
  ascending device id (the order Mosaic resolves ``DeviceIdType.MESH`` peers
  in; see ``distributed/ep_mesh.py``), and this worker's position in it. A
  kernel's rank is that position, not vLLM's TP rank.
* :func:`register_op` wraps a ``shard_map`` body as a ``sharded_jax_op``,
  traced under ``spmd_safe_axis_index`` so the kernels' XLA-level
  ``lax.axis_index`` survives torch_tpu's SPMD compile;
  :func:`register_global_op` does the same for a global-view function.
* :func:`upload` / :func:`stream_to_device` turn per-rank host arrays into
  ``[1, ...]`` device tensors (the rank axis the op bodies strip).

No vLLM dependencies: the standalone tools use this module as serving does.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import inspect
import socket
import threading
import time
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import torch
from jax._src import core as jax_core
from jax._src import mesh as mesh_lib
from jax._src.pallas import core as pallas_core
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh

from vllm_torchtpu.distributed.sharded_jax_op import sharded_jax_op
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.megakernel import export_cache
from vllm_torchtpu.megakernel.config import get_active_kernel_config

logger = init_logger(__name__)

_MESH: dict[str, tuple[Mesh, int]] = {}
_STOCK_AXIS_INDEX = jax.lax.axis_index
_AXIS_INDEX_LOCK = threading.Lock()
_AXIS_INDEX_DEPTH = 0


def kernel_mesh(axis: str, world_size: int | None = None) -> tuple[Mesh, int]:
    """The mesh the ops run on (all devices in ascending id, on one axis
    named ``axis``) and this worker's position in it: its kernel rank, which
    need not be its vLLM TP rank. ``world_size``: the device count the
    program needs."""
    if axis in _MESH:
        return _MESH[axis]
    devices = sorted(jax.devices(), key=lambda d: int(d.id))
    if world_size is not None and len(devices) != world_size:
        raise RuntimeError(
            f"the megakernel needs all {world_size} TPU devices visible to "
            f"every worker; this worker sees {len(devices)}"
        )
    from torch_tpu._internal.distributed import tpu_distributed

    device_id = int(tpu_distributed.global_device_id())
    ids = [int(d.id) for d in devices]
    if device_id not in ids:
        raise RuntimeError(
            f"worker device {device_id} is not among the JAX devices {ids}"
        )
    position = ids.index(device_id)
    _MESH[axis] = (Mesh(np.asarray(devices), axis_names=(axis,)), position)
    if position == 0:
        logger.info("megakernel: kernel mesh '%s' over devices %s", axis, ids)
    return _MESH[axis]


@contextlib.contextmanager
def spmd_safe_axis_index():
    """Route XLA-level ``jax.lax.axis_index`` through Pallas while active.

    Outside a Pallas body ``axis_index`` lowers to an HLO ``partition-id``,
    which torch_tpu's SPMD partitioner rejects; such calls become a one-scalar
    Pallas kernel reading the device's position on the axis. Calls inside a
    Pallas kernel keep the stock primitive.
    """

    def axis_index(axis_name):
        # A Pallas kernel body is being traced (``tracing_grid_env`` sets
        # ``grid_context``) or lowered/interpreted (``grid_env`` pushes the
        # stack). jax 0.11 traces ``core_map`` kernels with neither, only
        # with their mesh axes bound next to those of the kernel meshes and
        # the enclosing ``shard_map``'s mesh (a pipeline stage's mesh is not
        # a kernel mesh).
        outer = set(_MESH) | set(mesh_lib.get_abstract_mesh().axis_names)
        if (
            pallas_core._pallas_tracing_env.grid_context is not None
            or pallas_core.current_grid_env() is not None
            or any(name not in outer for name in jax_core.get_axis_env().axis_names())
        ):
            return _STOCK_AXIS_INDEX(axis_name)

        def kernel(out_ref):
            out_ref[0] = _STOCK_AXIS_INDEX(axis_name).astype(jnp.int32)

        return pl.pallas_call(
            kernel,
            out_shape=jax.ShapeDtypeStruct((1,), jnp.int32),
            out_specs=pl.BlockSpec(memory_space=pltpu.SMEM),
            name="spmd_safe_axis_index",
        )()[0]

    global _AXIS_INDEX_DEPTH
    with _AXIS_INDEX_LOCK:
        if _AXIS_INDEX_DEPTH == 0:
            jax.lax.axis_index = axis_index
        _AXIS_INDEX_DEPTH += 1
    try:
        yield
    finally:
        with _AXIS_INDEX_LOCK:
            _AXIS_INDEX_DEPTH -= 1
            if _AXIS_INDEX_DEPTH == 0:
                jax.lax.axis_index = _STOCK_AXIS_INDEX


def _keyed_on_kernel_config(export_key: str | None) -> str | None:
    """``export_key`` with the active kernel config's key: its settings are
    baked into every trace."""
    config = get_active_kernel_config()
    if export_key is None or config is None:
        return export_key
    return f"{export_key}|config={config.key()}"


def register_op(
    name: str,
    mesh: Mesh,
    body: Callable[..., Any],
    in_specs: tuple,
    out_specs: tuple,
    donate_argnums: tuple[int, ...] = (),
    export_key: str | None = None,
) -> Any:
    """A torch custom op running ``shard_map(body)`` over ``mesh``.

    torch_tpu derives the op schema from annotated positional parameters, so
    the wrapper spells out one ``jax.Array`` parameter per input.
    ``export_key``: the static configuration ``body`` bakes into its trace,
    opting the op into the persistent export cache (``export_cache``).
    """
    mapped = jax.shard_map(
        body, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False
    )
    count = len(in_specs)

    def traced(*args):
        with spmd_safe_axis_index():
            return mapped(*args)

    params = ", ".join(f"a{i}: jax.Array" for i in range(count))
    call = ", ".join(f"a{i}" for i in range(count))
    returns = ", ".join("jax.Array" for _ in out_specs)
    namespace: dict[str, Any] = {"jax": jax, "_traced": traced}
    exec(  # noqa: S102 -- fixed template, no external input
        f"def op({params}) -> tuple[{returns}]:\n    return _traced({call})\n",
        namespace,
    )
    return sharded_jax_op(
        name,
        namespace["op"],
        mesh=mesh,
        input_partition_specs=in_specs,
        output_partition_specs=out_specs,
        donate_argnums=donate_argnums or None,
        configure_callable=export_cache.hook(_keyed_on_kernel_config(export_key)),
    )


def register_global_op(
    name: str,
    mesh: Mesh,
    fn: Callable[..., Any],
    in_specs: tuple,
    out_specs: tuple,
    donate_argnums: tuple[int, ...] = (),
    export_key: str | None = None,
) -> Any:
    """A torch custom op for a *global-view* JAX function over ``mesh``.

    ``fn`` sees global arrays (``in_specs`` say how each worker's tensor is
    its shard) and may call the kernels' own ``jit(shard_map(...))``
    programs; it is traced under ``spmd_safe_axis_index`` like :func:`register_op`.
    """
    count = len(in_specs)

    def traced(*args):
        with spmd_safe_axis_index():
            return fn(*args)

    params = ", ".join(f"a{i}: jax.Array" for i in range(count))
    call = ", ".join(f"a{i}" for i in range(count))
    returns = ", ".join("jax.Array" for _ in out_specs)
    namespace: dict[str, Any] = {"jax": jax, "_traced": traced}
    exec(  # noqa: S102 -- fixed template, no external input
        f"def op({params}) -> tuple[{returns}]:\n    return _traced({call})\n",
        namespace,
    )
    return sharded_jax_op(
        name,
        namespace["op"],
        mesh=mesh,
        input_partition_specs=in_specs,
        output_partition_specs=out_specs,
        donate_argnums=donate_argnums or None,
        configure_callable=export_cache.hook(_keyed_on_kernel_config(export_key)),
    )


# sha256 of the torch_tpu ``JaxCallable.__call__`` source (0.2.1.dev20261017150216)
# whose kernel call PreparedOp reproduces: another may add a step it skips.
_PREPARED_STOCK_CALL = (
    "fd357438431d75a46eda88265ecde070c894f46733800c9a122184bdf6451571"
)


@functools.cache
def _check_stock_call() -> None:
    from torch_tpu._internal.pallas import pallas as pallas_impl

    source = inspect.getsource(pallas_impl.JaxCallable.__call__)
    if hashlib.sha256(source.encode()).hexdigest() != _PREPARED_STOCK_CALL:
        raise RuntimeError(
            "torch_tpu's JaxCallable.__call__ changed: check that PreparedOp's "
            "call still makes the kernel call it makes, then update "
            "_PREPARED_STOCK_CALL"
        )


class PreparedOp:
    """A :func:`register_op` / :func:`register_global_op` op that reuses, for
    every later call with the operand shapes and dtypes of an earlier one,
    what torch's custom-op dispatch and torch_tpu's ``JaxCallable.__call__``
    derive anew on each call (argument binding, the kernel key string,
    operand flattening, aliasing checks), which grows with the operand count.
    The call it makes is the stock one: the same compiled kernel, operands,
    output placeholders and donations. Only for eager calls on plain
    tensors; compile-time calls go through the op itself. Prepared calls
    bypass torch's dispatcher, so host profiles and dispatch modes do not
    see them as torch ops.
    """

    def __init__(self, op: Any) -> None:
        _check_stock_call()
        self._op = op
        self._callable = op._init_fn  # the op's JaxCallable
        self._calls: dict[tuple, tuple] = {}

    def __call__(self, *args: torch.Tensor) -> Any:
        from torch_tpu._internal.pallas import pallas as pallas_impl

        signature = tuple((arg.shape, arg.dtype) for arg in args)
        prepared = self._calls.get(signature)
        kernels = pallas_impl.tpu_torch_pallas
        if prepared is None or not kernels.lookup_custom_kernel(*prepared[:2]):
            # The op registers its kernel and caches the call's placeholders.
            outputs = self._op(*args)
            self._calls[signature] = self._prepare(args)
            return outputs
        name, fingerprint, output_shapes, out_tree, donate, devices = prepared
        results = kernels.call_custom_kernel(
            name,
            fingerprint,
            inputs=list(args),
            output_shapes=output_shapes,
            donate_argnums=donate,
            device_assignment=devices,
        )
        return out_tree.unflatten(results)

    def _prepare(self, args: tuple) -> tuple:
        """The stock call's arguments for ``args``, from the caches the op's
        first call with their signature filled."""
        from torch_tpu._internal.pallas import pallas as pallas_impl

        op = self._callable
        if op.static_argnums or op.input_output_aliases:
            raise TypeError(f"{op.name}: static or aliased operands")
        if not all(
            isinstance(arg, torch.Tensor)
            and not (hasattr(arg, "_elem") and hasattr(arg, "_env"))
            for arg in args
        ):
            raise TypeError(f"{op.name}: an operand is not a plain tensor")
        key = pallas_impl._get_kernel_invocation_key(
            op.trace_key, list(args), {}, op.static_argnums
        )
        output_shapes, out_tree = op.output_shapes[key]
        return (
            op.name,
            op.kernel_key_to_mlir_fingerprint[key],
            output_shapes,
            out_tree,
            [i for i in range(len(args)) if i in op._donate_argnums_set],
            [int(d.id) for d in op.mesh.devices.flat],
        )


def operand_runs(
    in_specs: tuple, donate_argnums: tuple[int, ...] = ()
) -> list[tuple[int, int]]:
    """The maximal runs ``[start, end)`` of consecutive operands with one
    partition spec and donation: :func:`register_grouped_global_op` passes
    each as one list argument."""
    donated = set(donate_argnums)
    runs: list[tuple[int, int]] = []
    for i, spec in enumerate(in_specs):
        if runs:
            start = runs[-1][0]
            if in_specs[start] == spec and (start in donated) == (i in donated):
                runs[-1] = (start, i + 1)
                continue
        runs.append((i, i + 1))
    return runs


def register_grouped_global_op(
    name: str,
    mesh: Mesh,
    fn: Callable[..., Any],
    in_specs: tuple,
    out_specs: tuple,
    donate_argnums: tuple[int, ...] = (),
    export_key: str | None = None,
) -> Callable[..., Any]:
    """As :func:`register_global_op` for more operands than a Torch op schema
    holds (64): each of :func:`operand_runs` is one ``Tensor[]`` argument
    (torch_tpu applies its spec to every element and donates them together).
    The returned callable takes the operands flat, as ``fn`` does."""
    runs = operand_runs(in_specs, donate_argnums)
    donated = set(donate_argnums)

    def traced(*groups):
        with spmd_safe_axis_index():
            return fn(*(x for group in groups for x in group))

    params = ", ".join(f"a{i}: list[jax.Array]" for i in range(len(runs)))
    call = ", ".join(f"a{i}" for i in range(len(runs)))
    returns = ", ".join("jax.Array" for _ in out_specs)
    namespace: dict[str, Any] = {"jax": jax, "_traced": traced}
    exec(  # noqa: S102 -- fixed template, no external input
        f"def op({params}) -> tuple[{returns}]:\n    return _traced({call})\n",
        namespace,
    )
    op = sharded_jax_op(
        name,
        namespace["op"],
        mesh=mesh,
        input_partition_specs=tuple(in_specs[start] for start, _ in runs),
        output_partition_specs=out_specs,
        donate_argnums=tuple(g for g, (start, _) in enumerate(runs) if start in donated)
        or None,
        configure_callable=export_cache.hook(_keyed_on_kernel_config(export_key)),
    )

    def grouped(*operands):
        if len(operands) != len(in_specs):
            raise ValueError(
                f"{name}: {len(operands)} operands for {len(in_specs)} specs"
            )
        return op(*(list(operands[start:end]) for start, end in runs))

    return grouped


def upload(value: np.ndarray) -> torch.Tensor:
    """Host array -> ``[1, ...]`` device tensor (bf16 via its uint16 view)."""
    value = np.ascontiguousarray(value)
    if value.dtype.name == "bfloat16":
        tensor = torch.from_numpy(value.view(np.uint16)).view(torch.bfloat16)
    else:
        tensor = torch.from_numpy(value)
    return tensor.unsqueeze(0).to("tpu")


UPLOAD_THREADS = 4
UPLOAD_INFLIGHT_BYTES = 16 * 2**30


def _part_of(name: str) -> tuple[str, int, int] | None:
    if "@" not in name:
        return None
    family, part = name.split("@")
    index, count = part.split("/")
    return family, int(index), int(count)


def stream_to_device(iterator, store) -> dict[str, float]:
    """Upload every ``(group, name, array)`` the kernel's rank iterator yields
    and hand each device tensor to ``store(group, name, tensor)``.

    Uploads run concurrently on ``UPLOAD_THREADS`` threads with at most that
    many arrays and ``UPLOAD_INFLIGHT_BYTES`` of host buffers pending. Arrays
    named ``family@index/count`` (``rank_loader.iter_*_rank``'s expert files)
    are joined on the device along the layer axis once all parts are up; with
    the active kernel config's ``load_sync_joins`` the join is forced before
    the next array is queued (only uploads already in flight land ahead of it).
    Returns wall time, time blocked on the reader, time blocked on uploads
    and the GiB moved.
    """
    from concurrent.futures import ThreadPoolExecutor

    started = time.perf_counter()
    wait = upload_wait = 0.0
    total = 0
    pending: list[Any] = []  # (future, nbytes)
    parts: dict[tuple[str, str], dict[int, torch.Tensor]] = {}
    sync_joins = bool(getattr(get_active_kernel_config(), "load_sync_joins", False))

    def finish(future) -> None:
        group, name, tensor = future.result()
        part = _part_of(name)
        if part is None:
            store(group, name, tensor)
            return
        family, index, count = part
        collected = parts.setdefault((group, family), {})
        collected[index] = tensor
        if len(collected) == count:
            joined = torch.cat([collected[i] for i in range(count)], dim=1)
            del parts[(group, family)]
            collected.clear()
            if sync_joins:
                materialize(joined)
            store(group, family, joined)

    def drain(limit_count: int, limit_bytes: int) -> float:
        before = time.perf_counter()
        while pending and (
            len(pending) > limit_count or sum(n for _, n in pending) > limit_bytes
        ):
            future, _ = pending.pop(0)
            finish(future)
        return time.perf_counter() - before

    with ThreadPoolExecutor(UPLOAD_THREADS) as pool:
        it = iter(iterator)
        while True:
            before = time.perf_counter()
            try:
                group, name, value = next(it)
            except StopIteration:
                wait += time.perf_counter() - before
                break
            wait += time.perf_counter() - before
            nbytes = int(value.nbytes)
            total += nbytes
            upload_wait += drain(
                UPLOAD_THREADS - 1, max(0, UPLOAD_INFLIGHT_BYTES - nbytes)
            )
            pending.append(
                (
                    pool.submit(lambda g=group, n=name, v=value: (g, n, upload(v))),
                    nbytes,
                )
            )
            del value
        upload_wait += drain(0, 0)
    if parts:
        raise RuntimeError(f"megakernel weights: incomplete parts {sorted(parts)}")
    return {
        "wall": time.perf_counter() - started,
        "wait": wait,
        "upload": upload_wait,
        "gib": total / 2**30,
    }


def report_load_stats(label: str, position: int, stats: dict[str, float]) -> None:
    """Gather every rank's weight-load stats; mesh position 0 logs
    min/median/max (the default process group: one per device) and, per
    host, its mesh positions and slowest wall (one slow host gates a load)."""
    gathered: list[Any] = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(
        gathered, (position, stats, socket.gethostname())
    )
    if position != 0:
        return
    rows = sorted(gathered, key=lambda item: item[1]["wall"])
    hosts: dict[str, list[tuple[int, float]]] = {}
    for where, row, host in gathered:
        hosts.setdefault(host, []).append((where, row["wall"]))

    def spread(key):
        values = sorted(item[1][key] for item in rows)
        return f"{values[0]:.1f}/{values[len(values) // 2]:.1f}/{values[-1]:.1f}"

    logger.info(
        "K3 %s weights on %d ranks, min/median/max s: wall %s, "
        "read-wait %s, upload-wait %s; "
        "slowest rank at mesh position %d (%.1f GiB)",
        label,
        len(rows),
        spread("wall"),
        spread("wait"),
        spread("upload"),
        rows[-1][0],
        rows[-1][1]["gib"],
    )
    logger.info(
        "K3 %s weights per host (mesh positions: slowest wall s): %s",
        label,
        "; ".join(
            f"{host} {min(p for p, _ in items)}-{max(p for p, _ in items)}: "
            f"{max(w for _, w in items):.1f}"
            for host, items in sorted(hosts.items(), key=lambda kv: min(kv[1])[0])
        ),
    )


def materialize(tensor: torch.Tensor) -> None:
    """Force torch_tpu's lazy work up to ``tensor`` (a one-element read)."""
    tensor.reshape(-1)[:1].cpu()


def hbm(position: int) -> str:
    try:
        device = sorted(jax.devices(), key=lambda d: int(d.id))[position]
        stats = device.memory_stats() or {}
        return "{:.1f} GiB in use, peak {:.1f} of {:.1f}".format(
            stats.get("bytes_in_use", 0) / 2**30,
            stats.get("peak_bytes_in_use", 0) / 2**30,
            stats.get("bytes_limit", 0) / 2**30,
        )
    except Exception as exc:  # noqa: BLE001 -- diagnostics only
        return f"unavailable ({exc})"
