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

TPU_TIGHT_VMEM_CANDIDATES_MIB lists the candidate limits in increasing order
(the first that compiles is kept); TPU_TIGHT_VMEM_SKIP names pallas_calls that
keep the limit they ask for. Both split on ',' or ';'.

A kernel that communicates (remote DMA, a barrier) does not lower outside a
shard_map, so every candidate's probe fails and the call keeps its asked
limit; such a call passes `probe_mesh` ``(axis name, size)`` and its probes
compile inside a shard_map over that many devices (in a thread of their own:
the caller may be tracing inside its own shard_map).
"""

import concurrent.futures
import dataclasses
import os
import re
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


def _env_list(name: str, default: str = "") -> list[str]:
    # ";" also separates: a server env list (NAME=VALUE,NAME=VALUE) splits on ",".
    return [v for v in re.split(r"[,;]", os.environ.get(name, default)) if v]


_CANDIDATES = tuple(
    int(v) * _MIB for v in _env_list("TPU_TIGHT_VMEM_CANDIDATES_MIB", "32,40,48,52")
)
_SKIP = frozenset(_env_list("TPU_TIGHT_VMEM_SKIP"))
_picked: dict[Any, int] = {}


def _enabled() -> bool:
    return os.environ.get("TPU_TIGHT_VMEM", "0") not in ("", "0", "false", "False")


def _aval(a):
    return jax.ShapeDtypeStruct(a.shape, a.dtype) if hasattr(a, "shape") else a


def _variant(kernel, kw) -> str:
    """What else sets the call's VMEM need besides its arguments: its outputs,
    blocks, scratch and the kernel's bound arguments (one function, several
    variants)."""
    grid_spec = kw.get("grid_spec")

    def spec(name):
        return kw.get(name, getattr(grid_spec, name, None))

    def blocks(specs):
        return [
            (getattr(b, "block_shape", None), getattr(b, "memory_space", None))
            for b in jax.tree.leaves(specs, is_leaf=lambda x: hasattr(x, "block_shape"))
        ]

    return repr(
        (
            kw.get("out_shape"),
            blocks(spec("in_specs")),
            blocks(spec("out_specs")),
            spec("scratch_shapes"),
            getattr(kernel, "args", ()),
            sorted(getattr(kernel, "keywords", {}).items()),
        )
    )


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


def _is_semaphore(x) -> bool:
    return any(jnp.issubdtype(x.dtype, t) for t in (pl.semaphore, pltpu.dma_semaphore))


def _probe(kernel, kw, compiler_params, mesh):
    """The pallas_call a candidate limit compiles: inside a shard_map over
    `mesh` for a kernel that communicates. Semaphore outputs (a call that
    hands its DMA semaphores to the next call) cannot be a program's outputs:
    the probe drops them."""
    pallas = pl.pallas_call(kernel, compiler_params=compiler_params, **kw)

    def call(*a):
        return [o for o in jax.tree.leaves(pallas(*a)) if not _is_semaphore(o)]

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


def _pick(
    kernel, kw, compiler_params, args, probe_mesh=None, min_vmem_bytes: int = 0
) -> int:
    limit = compiler_params.vmem_limit_bytes
    avals = jax.tree.map(_aval, args)
    key = (
        kw.get("name"),
        getattr(kernel, "func", kernel).__qualname__,
        _variant(kernel, kw),
        str(jax.tree.structure(args)),
        tuple(
            (tuple(a.shape), str(a.dtype)) if hasattr(a, "shape") else repr(a)
            for a in jax.tree.leaves(avals)
        ),
        limit,
        probe_mesh,
        min_vmem_bytes,
    )
    if key in _picked:
        return _picked[key]
    chosen = limit
    mesh = _mesh(kw, probe_mesh)
    for cand in _CANDIDATES:
        if cand >= limit:
            break
        if min_vmem_bytes and cand < min_vmem_bytes:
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
    logger.info(
        "TPU_TIGHT_VMEM=1: %s vmem_limit %d -> %d MiB",
        kw.get("name") or key[1],
        limit // _MIB,
        chosen // _MIB,
    )
    return chosen


def pallas_call(
    kernel,
    *,
    compiler_params=None,
    probe_mesh=None,
    min_vmem_bytes: int = 0,
    **kw,
):
    limit = getattr(compiler_params, "vmem_limit_bytes", None)
    if (
        not _enabled()
        or compiler_params is None
        or limit is None
        or limit <= _CANDIDATES[0]
        or kw.get("name") in _SKIP
        or not any(min_vmem_bytes <= cand < limit for cand in _CANDIDATES)
    ):
        return pl.pallas_call(kernel, compiler_params=compiler_params, **kw)

    def run(*args):
        lim = _pick(kernel, kw, compiler_params, args, probe_mesh, min_vmem_bytes)
        cp = dataclasses.replace(compiler_params, vmem_limit_bytes=lim)
        return pl.pallas_call(kernel, compiler_params=cp, **kw)(*args)

    return run
