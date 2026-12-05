# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
* :func:`upload` turns a per-rank host array into a ``[1, ...]`` device
  tensor (the rank axis the op bodies strip).
* :func:`install` lets a tensor in pinned host memory reach the ops as a
  ``pinned_host`` operand (read in place by a kernel's ``pl.HOST`` operand).
  It overrides two torch_tpu/JAX functions process-wide, so importing this
  module changes nothing: the runner installs it before it builds a program.

The standalone benches use this module as serving does: it imports vLLM
only on use, for logging and for the export cache's path
(``export_cache.hook``).

Ported from Inferact/google-vllm-torchtpu-agentx (k31p-agentx)
``src/vllm_torchtpu/megakernel/bridge.py``, with the load
report no longer naming the model.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import torch
from jax._src import core as jax_core
from jax._src import mesh as mesh_lib
from jax._src.interpreters import mlir
from jax._src.pallas import core as pallas_core
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh
from torch_tpu._internal.compile.compiler import is_pinned_host_tensor
from torch_tpu._internal.pallas import pallas as pallas_impl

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


# The axes of the kernels' ``core_map`` meshes (the SparseCore kernels name
# theirs core / subcore): bound only while such a kernel body is traced.
CORE_MAP_AXES = frozenset({"core", "subcore"})


@contextlib.contextmanager
def spmd_safe_axis_index():
    """Route XLA-level ``jax.lax.axis_index`` through Pallas while active.

    Outside a Pallas body ``axis_index`` lowers to an HLO ``partition-id``,
    which torch_tpu's SPMD partitioner rejects; such calls become a one-scalar
    Pallas kernel reading the device's position on the axis. Calls inside a
    Pallas kernel keep the stock primitive; an XLA-level call under axes no
    kernel mesh names raises (the stock primitive would be a partition id).
    """

    def axis_index(axis_name):
        # A Pallas kernel body is being traced (``tracing_grid_env`` sets
        # ``grid_context``) or lowered/interpreted (``grid_env`` pushes the
        # stack). jax 0.11 traces ``core_map`` kernels with neither, only
        # with their mesh axes bound next to those of the kernel meshes and
        # the enclosing ``shard_map``'s mesh (a pipeline stage's mesh is not
        # a kernel mesh).
        if (
            pallas_core._pallas_tracing_env.grid_context is not None
            or pallas_core.current_grid_env() is not None
        ):
            return _STOCK_AXIS_INDEX(axis_name)
        outer = set(_MESH) | set(mesh_lib.get_abstract_mesh().axis_names)
        bound = set(jax_core.get_axis_env().axis_names())
        if bound - outer:
            if bound - outer <= CORE_MAP_AXES:
                return _STOCK_AXIS_INDEX(axis_name)
            # An XLA-level call under axes no kernel mesh names: the stock
            # primitive would lower to the partition id torch_tpu rejects.
            raise RuntimeError(
                f"axis_index({axis_name!r}) outside a Pallas kernel under the "
                f"axes {sorted(bound)}: kernel meshes {sorted(_MESH)}, "
                f"abstract mesh {mesh_lib.get_abstract_mesh().axis_names}"
            )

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


def _register(
    name: str,
    mesh: Mesh,
    fn: Callable[..., Any],
    in_specs: tuple,
    out_specs: tuple,
    *,
    donate_argnums: tuple[int, ...],
    export_key: str | None,
    list_args: tuple[int, ...],
    rank_invariant: bool,
) -> Any:
    """``fn`` as a ``sharded_jax_op``, traced under :func:`spmd_safe_axis_index`.

    torch_tpu derives the op schema from annotated positional parameters, so
    the wrapper spells out one ``jax.Array`` parameter per input, or one
    ``list[jax.Array]`` (a ``Tensor[]``) at the positions ``list_args``.
    """
    count = len(in_specs)

    def traced(*args):
        with spmd_safe_axis_index():
            return fn(*args)

    params = ", ".join(
        f"a{i}: list[jax.Array]" if i in list_args else f"a{i}: jax.Array"
        for i in range(count)
    )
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
        configure_callable=export_cache.hook(
            _keyed_on_kernel_config(export_key), rank_invariant
        ),
    )


def register_op(
    name: str,
    mesh: Mesh,
    body: Callable[..., Any],
    in_specs: tuple,
    out_specs: tuple,
    donate_argnums: tuple[int, ...] = (),
    export_key: str | None = None,
    list_args: tuple[int, ...] = (),
    rank_invariant: bool = False,
) -> Any:
    """A torch custom op running ``shard_map(body)`` over ``mesh``.

    ``list_args``: the inputs passed as a list of tensors (a ``Tensor[]``,
    its spec applying to every element; a torch schema takes at most 64
    arguments). ``export_key``: the static configuration ``body`` bakes into
    its trace, opting the op into the persistent export cache
    (``export_cache``); ``rank_invariant``: ``body`` reads nothing
    rank-specific at trace time, so the workers share one cache entry.
    """
    mapped = jax.shard_map(
        body, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False
    )
    return _register(
        name,
        mesh,
        mapped,
        in_specs,
        out_specs,
        donate_argnums=donate_argnums,
        export_key=export_key,
        list_args=list_args,
        rank_invariant=rank_invariant,
    )


def register_global_op(
    name: str,
    mesh: Mesh,
    fn: Callable[..., Any],
    in_specs: tuple,
    out_specs: tuple,
    donate_argnums: tuple[int, ...] = (),
    export_key: str | None = None,
    list_args: tuple[int, ...] = (),
    rank_invariant: bool = False,
) -> Any:
    """A torch custom op for a *global-view* JAX function over ``mesh``.

    ``fn`` sees global arrays (``in_specs`` say how each worker's tensor is
    its shard) and may call the kernels' own ``jit(shard_map(...))``
    programs. The other arguments as in :func:`register_op`.
    """
    return _register(
        name,
        mesh,
        fn,
        in_specs,
        out_specs,
        donate_argnums=donate_argnums,
        export_key=export_key,
        list_args=list_args,
        rank_invariant=rank_invariant,
    )


class FastOp:
    """``op`` (a :func:`register_op` op) called past torch's dispatcher and
    torch_tpu's per-call argument handling once its operands' shapes are
    known: the first call goes through the op (it registers the kernel), the
    next ones straight to ``call_custom_kernel`` with the kernel's
    fingerprint, output placeholders and donation indices from that call.
    The operands must keep the first call's shapes and dtypes (every
    decode op's do: one op per batch size and table width)."""

    def __init__(self, op: Any) -> None:
        self.op = op
        self._call: Callable[..., Any] | None = None

    def __call__(self, *args: Any) -> Any:
        if self._call is not None:
            return self._call(*args)
        out = self.op(*args)
        self._call = self._direct(args)
        return out

    def _direct(self, args: tuple) -> Callable[..., Any]:
        jc = self.op._init_fn
        norm, kwargs = jc._normalize_invocation_args(args, {})
        key = pallas_impl._get_kernel_invocation_key(
            jc.trace_key, norm, kwargs, jc.static_argnums
        )
        fingerprint = jc.kernel_key_to_mlir_fingerprint[key]
        output_shapes, out_tree = jc.output_shapes[key]
        donate, at = [], 0
        for i, arg in enumerate(args):
            count = len(arg) if isinstance(arg, (list, tuple)) else 1
            if i in jc._donate_argnums_set:
                donate += range(at, at + count)
            at += count
        devices = [int(d.id) for d in jc.mesh.devices.flat]
        kernel = pallas_impl.tpu_torch_pallas.call_custom_kernel
        name = jc.name

        def call(*operands: Any) -> Any:
            flat: list[torch.Tensor] = []
            for x in operands:
                if isinstance(x, (list, tuple)):
                    flat.extend(x)
                else:
                    flat.append(x)
            return out_tree.unflatten(
                kernel(
                    name,
                    fingerprint,
                    inputs=flat,
                    output_shapes=output_shapes,
                    donate_argnums=donate,
                    device_assignment=devices,
                )
            )

        return call


_STOCK_JAX_PLACEHOLDER = pallas_impl.jax_placeholder
_STOCK_WRAP_WITH_MEMORY_KIND = mlir.wrap_with_memory_kind


def _jax_placeholder(tensor, mesh=None, partition_spec=None):
    """torch_tpu's placeholder, keeping a pinned-host tensor's memory kind.

    torch_tpu's ``jax_op`` placeholders carry no memory kind, so a tensor in
    pinned host memory (``torch.ops.ao.offload``) would be declared a device
    operand; with its kind a kernel's ``pl.HOST`` operand reads it in place.
    """
    out = _STOCK_JAX_PLACEHOLDER(tensor, mesh=mesh, partition_spec=partition_spec)
    if (
        isinstance(out, jax.ShapeDtypeStruct)
        and out.sharding is not None
        and is_pinned_host_tensor(tensor)
    ):
        out = jax.ShapeDtypeStruct(
            out.shape, out.dtype, sharding=out.sharding.with_memory_kind("pinned_host")
        )
    return out


def _wrap_with_memory_kind(ctx, x, memory_kind, aval_out):
    """JAX's output placement annotation, dropped for device outputs.

    With a pinned-host operand JAX annotates every output's memory kind with
    a side-effecting custom call, which torch_tpu's SPMD partitioning
    refuses ("Side-effect ops cannot be replicated"); device placement is
    the default, so the annotation is only kept for host outputs.
    """
    if memory_kind == "device":
        return x
    return _STOCK_WRAP_WITH_MEMORY_KIND(ctx, x, memory_kind, aval_out)


def install() -> None:
    """Install the pinned-host operand support (:func:`_jax_placeholder`,
    :func:`_wrap_with_memory_kind`) process-wide. Idempotent; call it before
    building or tracing any op that takes a pinned-host tensor."""
    pallas_impl.jax_placeholder = _jax_placeholder
    mlir.wrap_with_memory_kind = _wrap_with_memory_kind


def upload(value: np.ndarray) -> torch.Tensor:
    """Host array -> ``[1, ...]`` device tensor (BF16 / FP8 via their bits)."""
    value = np.ascontiguousarray(value)
    if value.dtype.name == "bfloat16":
        tensor = torch.from_numpy(value.view(np.uint16)).view(torch.bfloat16)
    elif value.dtype.name == "float8_e4m3fn":
        tensor = torch.from_numpy(value.view(np.uint8)).view(torch.float8_e4m3fn)
    else:
        tensor = torch.from_numpy(value)
    return tensor.unsqueeze(0).to("tpu")


def materialize(tensor: torch.Tensor) -> None:
    """Force torch_tpu's lazy work up to ``tensor`` and wait for it. Not by
    reading an element: torch_tpu's copy of a view (``as_strided``) loads a
    program that reserves a temporary as large as the whole tensor (the
    expert-TP copy's blobs then need their size again in free HBM)."""
    from torch_tpu._internal.sync import synchronize

    synchronize([tensor], wait=True)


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
