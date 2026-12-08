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
"""Scatter and gather of whole pages across many KV pools at once.

``pool.at[idx].set(pages)`` / ``pool[idx]`` cost one XLA op per pool, and a
scatter of a few rows into a large pool runs far below HBM bandwidth. Here
one ``pallas_call`` per group of pools walks the indices on its grid: each
step pipelines one page of every pool in the group through VMEM, so the cost
is the bytes moved plus one call per group. ``partial_kv_update`` holds the
one-pool scatter of the same shape, with a rank-2 path; these take pools of
rank >= 3 only.
"""

from collections.abc import Sequence

import jax
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Page bytes of the pools one call moves per grid step. VMEM holds four
# copies (input and output, double-buffered).
DEFAULT_GROUP_BYTES = 4 << 20
# Scoped VMEM beyond the page buffers. A tighter limit leaves XLA room to
# prefetch the page operands into VMEM ahead of the call, a copy that runs
# serially before it (57 us of a 437 us 8-pair unpack on tpu7x).
_VMEM_HEADROOM_BYTES = 16 << 20


def _page_bytes(pool) -> int:
    return int(np.prod(pool.shape[1:])) * pool.dtype.itemsize


def _groups(pools: Sequence[jax.Array], group_bytes: int) -> list[list[int]]:
    """Consecutive pools whose pages add up to at most `group_bytes` (a page
    larger than that is a group of its own)."""
    groups: list[list[int]] = [[]]
    size = 0
    for i, pool in enumerate(pools):
        page = _page_bytes(pool)
        if groups[-1] and size + page > group_bytes:
            groups.append([])
            size = 0
        groups[-1].append(i)
        size += page
    return groups


def _copy_kernel(num_pools: int, outs_from: int):
    def kernel(_indices_ref, *refs):
        pages, outs = refs[:num_pools], refs[outs_from:]
        for page, out in zip(pages, outs):
            out[...] = page[...]

    return kernel


def _check_rank(pools) -> None:
    for pool in pools:
        if pool.ndim < 3:
            raise ValueError(
                f"pool {pool.shape}: a one-row block of a rank-2 array breaks the "
                "TPU tiling rule; use partial_kv_update.pallas_scatter_slots"
            )


def _gather_group(pools, indices, interpret: bool):
    k = len(pools)

    def block(shape, index_map):
        rest = (0,) * (len(shape) - 1)
        return pl.BlockSpec(
            (1,) + tuple(shape[1:]), lambda i, s: (index_map(i, s),) + rest
        )

    vmem = 4 * sum(_page_bytes(p) for p in pools) + _VMEM_HEADROOM_BYTES
    n = indices.shape[0]
    return pl.pallas_call(
        _copy_kernel(k, outs_from=k),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(n,),
            in_specs=[block(p.shape, lambda i, s: s[i]) for p in pools],
            out_specs=[block(p.shape, lambda i, s: i) for p in pools],
        ),
        out_shape=[jax.ShapeDtypeStruct((n,) + p.shape[1:], p.dtype) for p in pools],
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=vmem),
        interpret=interpret,
    )(indices, *pools)


def gather_pages(
    pools: Sequence[jax.Array],
    indices: jax.Array,
    *,
    group_bytes: int = DEFAULT_GROUP_BYTES,
    interpret: bool = False,
) -> list[jax.Array]:
    """``[pool[indices] for pool in pools]``.

    pools:   arrays of shape ``(rows, *page)``, rank >= 3.
    indices: ``(n,)`` int32 rows.
    interpret: run the kernel in the Pallas interpreter (off TPU).
    """
    _check_rank(pools)
    out: list[jax.Array] = []
    for group in _groups(pools, group_bytes):
        out += _gather_group([pools[i] for i in group], indices, interpret)
    return out


def _scatter_group(pools, pages, indices, interpret: bool):
    k = len(pools)

    def block(shape, index_map):
        rest = (0,) * (len(shape) - 1)
        return pl.BlockSpec(
            (1,) + tuple(shape[1:]), lambda i, s: (index_map(i, s),) + rest
        )

    vmem = 4 * sum(_page_bytes(p) for p in pools) + _VMEM_HEADROOM_BYTES
    return pl.pallas_call(
        _copy_kernel(k, outs_from=2 * k),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(indices.shape[0],),
            in_specs=[block(p.shape, lambda i, s: i) for p in pools]
            # The pools: aliased with the outputs, never read.
            + [pl.BlockSpec(memory_space=pltpu.HBM)] * k,
            out_specs=[block(p.shape, lambda i, s: s[i]) for p in pools],
        ),
        out_shape=[jax.ShapeDtypeStruct(p.shape, p.dtype) for p in pools],
        input_output_aliases={1 + k + q: q for q in range(k)},
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=vmem),
        interpret=interpret,
    )(indices, *pages, *pools)


def scatter_pages(
    pools: Sequence[jax.Array],
    pages: Sequence[jax.Array],
    indices: jax.Array,
    *,
    group_bytes: int = DEFAULT_GROUP_BYTES,
    interpret: bool = False,
) -> list[jax.Array]:
    """``pools[p][indices[i]] = pages[p][i]`` for every pool, in place.

    pools:   arrays of shape ``(rows, *page)``, rank >= 3; aliased with the
             outputs.
    pages:   ``pages[p]`` of shape ``(len(indices), *pools[p].shape[1:])``.
    indices: ``(n,)`` int32 rows; a repeated index must carry equal pages.
    interpret: run the kernel in the Pallas interpreter (off TPU).
    """
    _check_rank(pools)
    if len(pools) != len(pages):
        raise ValueError(f"{len(pools)} pools but {len(pages)} page arrays")
    for pool, page in zip(pools, pages):
        if (
            page.dtype != pool.dtype
            or page.shape != (indices.shape[0],) + pool.shape[1:]
        ):
            raise ValueError(
                f"pages {page.shape} {page.dtype} do not fit pool {pool.shape} "
                f"{pool.dtype} at {indices.shape[0]} indices"
            )
    out = list(pools)
    for group in _groups(pools, group_bytes):
        res = _scatter_group(
            [pools[i] for i in group], [pages[i] for i in group], indices, interpret
        )
        for i, r in zip(group, res):
            out[i] = r
    return out
