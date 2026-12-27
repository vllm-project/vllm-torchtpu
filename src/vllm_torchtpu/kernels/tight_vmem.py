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
"""Smallest compiling ``vmem_limit_bytes`` for a pallas_call (TPU_TIGHT_VMEM=1).

On v7x a pallas_call's VMEM limit costs time even when the kernel does not use
the VMEM: a limit of 56 MiB or more adds ~2.5 us per call, and limits above
32 MiB add up to ~2.5 us more to a kernel with large scratch (measured with a
trivial and a DMA-only kernel, same body, only the limit changed). Kernels that
ask for 48 MiB or 0.9 x capacity "to be safe" pay this on every call.

`pallas_call` is a drop-in for `pl.pallas_call`. With TPU_TIGHT_VMEM=1 and a
limit above the smallest candidate, the first call per (kernel name, argument
shapes, limit) compiles the kernel alone at each smaller candidate limit, in
increasing order, and keeps the first that compiles. Only the limit changes,
so the kernel body, tiling and results are unchanged.

A kernel that communicates (remote DMA, a barrier) does not lower outside a
shard_map, so every candidate's probe fails and the call keeps its asked
limit; such a call passes `probe_mesh` ``(axis name, size)`` and its probes
compile inside a shard_map over that many devices (in a thread of their own:
the caller may be tracing inside its own shard_map).
"""

import concurrent.futures
import dataclasses
import math
import os
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_MIB = 1 << 20
_CANDIDATES = tuple(
    int(v) * _MIB
    for v in os.environ.get("TPU_TIGHT_VMEM_CANDIDATES_MIB", "32,40,48,52").split(",")
    if v
)
_picked: dict[Any, int] = {}


def _enabled() -> bool:
    return os.environ.get("TPU_TIGHT_VMEM", "0") not in ("", "0", "false", "False")


def _aval(a):
    return jax.ShapeDtypeStruct(a.shape, a.dtype) if hasattr(a, "shape") else a


def _itemsize_bits(dtype: Any) -> int:
    try:
        itemsize_bits = getattr(jax.dtypes, "itemsize_bits", None)
        if itemsize_bits is not None:
            return int(itemsize_bits(dtype))
    except Exception:  # noqa: BLE001
        pass
    return int(jnp.dtype(dtype).itemsize) * 8


def _vmem_itemsize_bytes(dtype: Any) -> int:
    # TPU Mosaic VMEM allocates at least 1 byte per element even for sub-byte
    # dtypes such as float4_e2m1fn / int4 (see gmm_decode_stream.vmem_bytes:
    # "fp4 takes a byte per element in VMEM").
    return max(1, (_itemsize_bits(dtype) + 7) // 8)


def _buffer_bytes(shape: Any, dtype: Any) -> int:
    if shape is None or dtype is None:
        return 0
    try:
        dims = [int(d) for d in shape]
        if any(d <= 0 for d in dims):
            return 0
        return math.prod(dims) * _vmem_itemsize_bytes(dtype)
    except Exception:  # noqa: BLE001
        return 0


def _is_vmem_space(space: Any) -> bool:
    if space is None:
        return False
    if space == pltpu.VMEM:
        return True
    return str(space).lower().endswith("vmem")


def _static_vmem_floor_bytes(kw: dict[str, Any], avals: Any) -> int:
    """Conservative lower bound on a pallas_call's VMEM footprint from explicit
    `pltpu.VMEM` scratch buffers and VMEM-resident BlockSpecs."""
    total = 0
    grid_spec = kw.get("grid_spec")
    scratch_shapes = getattr(grid_spec, "scratch_shapes", None)
    if scratch_shapes is None:
        scratch_shapes = kw.get("scratch_shapes")
    if scratch_shapes is not None:
        for leaf in jax.tree.leaves(scratch_shapes):
            if _is_vmem_space(getattr(leaf, "memory_space", None)):
                total += _buffer_bytes(
                    getattr(leaf, "shape", None), getattr(leaf, "dtype", None)
                )

    def _spec_bytes(specs: Any, ref_tree: Any, skip_prefix: int = 0) -> int:
        if specs is None or ref_tree is None:
            return 0
        spec_leaves = jax.tree.leaves(specs)
        ref_leaves = jax.tree.leaves(ref_tree)[skip_prefix:]
        subtotal = 0
        for spec, ref in zip(spec_leaves, ref_leaves):
            if not _is_vmem_space(getattr(spec, "memory_space", None)):
                continue
            dtype = getattr(ref, "dtype", None)
            block_shape = getattr(spec, "block_shape", None)
            if block_shape is None:
                shape = getattr(ref, "shape", None)
            else:
                shape = tuple(
                    d for d in block_shape if isinstance(d, int) and d > 0
                )
                if len(shape) != sum(1 for d in block_shape if d is not None):
                    continue
            subtotal += _buffer_bytes(shape, dtype)
        return subtotal

    in_specs = getattr(grid_spec, "in_specs", None)
    if in_specs is None:
        in_specs = kw.get("in_specs")
    num_scalar = int(getattr(grid_spec, "num_scalar_prefetch", 0) or 0)
    total += _spec_bytes(in_specs, avals, skip_prefix=num_scalar)

    out_specs = getattr(grid_spec, "out_specs", None)
    if out_specs is None:
        out_specs = kw.get("out_specs")
    total += _spec_bytes(out_specs, kw.get("out_shape"))
    return total


def _mesh(kw, probe_mesh):
    """`probe_mesh` ``(axis name, size)`` over the first ``size`` devices."""
    if probe_mesh is None:
        return None
    axis, size = probe_mesh
    devices = jax.devices()
    if len(devices) < size:
        raise ValueError(
            f"TPU_TIGHT_VMEM: {kw.get('name')} probes over {size} devices on "
            f"axis {axis!r}; this process has {len(devices)}"
        )
    return jax.sharding.Mesh(np.array(devices[:size]), (axis,))


def _probe(kernel, kw, compiler_params, mesh):
    """The pallas_call a candidate limit compiles: inside a shard_map over
    `mesh` for a kernel that communicates."""
    call = pl.pallas_call(kernel, compiler_params=compiler_params, **kw)
    if mesh is None:
        return call
    return lambda *a: jax.shard_map(
        call,
        mesh=mesh,
        in_specs=tuple(P() for _ in a),
        out_specs=P(),
        check_vma=False,
    )(*a)


def _compile(fn, avals, own_thread: bool) -> None:
    """Compiles ``fn`` at ``avals``; `own_thread`: in a thread of its own,
    whose trace state is fresh, for a probe over its own mesh called while the
    caller traces inside a shard_map."""
    if not own_thread:
        jax.jit(fn).lower(*avals).compile()
        return
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(lambda: jax.jit(fn).lower(*avals).compile()).result()


def _pick(kernel, kw, compiler_params, args, probe_mesh=None) -> int:
    limit = compiler_params.vmem_limit_bytes
    avals = jax.tree.map(_aval, args)
    key = (
        kw.get("name"),
        getattr(kernel, "func", kernel).__qualname__,
        str(jax.tree.structure(args)),
        tuple(
            (tuple(a.shape), str(a.dtype)) if hasattr(a, "shape") else repr(a)
            for a in jax.tree.leaves(avals)
        ),
        limit,
        probe_mesh,
    )
    if key in _picked:
        return _picked[key]
    floor = _static_vmem_floor_bytes(kw, avals)
    chosen = limit
    skipped = 0
    mesh = _mesh(kw, probe_mesh)
    for cand in _CANDIDATES:
        if cand >= limit:
            break
        if floor > 0 and cand <= floor:
            skipped += 1
            continue
        cp = dataclasses.replace(compiler_params, vmem_limit_bytes=cand)
        try:
            _compile(_probe(kernel, kw, cp, mesh), avals, mesh is not None)
        except Exception as e:  # noqa: BLE001 - VMEM OOM at this limit: try the next one
            if mesh is not None:
                logger.info(
                    "TPU_TIGHT_VMEM=1: %s does not compile at %d MiB: %s",
                    kw.get("name"),
                    cand // _MIB,
                    str(e).splitlines()[0][:300],
                )
            continue
        chosen = cand
        break
    _picked[key] = chosen
    if skipped:
        logger.info(
            "TPU_TIGHT_VMEM=1: %s vmem_limit %d -> %d MiB "
            "(static_vmem_floor=%.1f MiB, skipped=%d)",
            kw.get("name") or key[1],
            limit // _MIB,
            chosen // _MIB,
            floor / _MIB,
            skipped,
        )
    else:
        logger.info(
            "TPU_TIGHT_VMEM=1: %s vmem_limit %d -> %d MiB",
            kw.get("name") or key[1],
            limit // _MIB,
            chosen // _MIB,
        )
    return chosen


def pallas_call(kernel, *, compiler_params=None, probe_mesh=None, **kw):
    limit = getattr(compiler_params, "vmem_limit_bytes", None)
    if not _enabled() or limit is None or limit <= _CANDIDATES[0]:
        return pl.pallas_call(kernel, compiler_params=compiler_params, **kw)

    def run(*args):
        lim = _pick(kernel, kw, compiler_params, args, probe_mesh)
        cp = dataclasses.replace(compiler_params, vmem_limit_bytes=lim)
        return pl.pallas_call(kernel, compiler_params=cp, **kw)(*args)

    return run
