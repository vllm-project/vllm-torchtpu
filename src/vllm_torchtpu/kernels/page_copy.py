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
"""Whole-page copies across many paged caches in one kernel.

`copy_pages` copies page `src[i]` of every pool to its page `dst[i]`, each
pool an array whose leading axis counts pages (a layer's KV cache, an
indexer's cache). Each page goes HBM to VMEM to HBM by DMA, every pool's in
flight together: measured on a v6e, that moved a 28 MB page set of 108 pools
in about 48 us (1.2 TB/s), where a direct HBM-to-HBM DMA of the same pages
took 450 us.
A pair whose source is its destination copies nothing, so a fixed number of
pairs can carry fewer copies, or none. The caller jits the call and donates
the pools (Hy4-Flash's `ops/page_copy.py`), so each output reuses its pool's
HBM.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.cost_estimate import estimate

# VMEM for Mosaic's own scratch on top of the pages, in bytes.
# `pltpu.get_tpu_info()` has no figure for it: 16 MiB is the margin the
# kernel's TPU test (`tests/kernels/test_page_copy.py`) compiles with, not a
# measured minimum.
_COMPILER_SCRATCH_BYTES = 16 * 1024 * 1024


def _kernel(src_ref, dst_ref, *refs, pairs: int, pools: int):
    # refs: the pools (aliased to the outputs), the outputs, a VMEM page per
    # pool, the semaphores.
    outs = refs[pools : 2 * pools]
    pages = refs[2 * pools : 3 * pools]
    sems = refs[3 * pools]
    for i in range(pairs):
        s, d = src_ref[i], dst_ref[i]

        @pl.when(s != d)
        def _copy(s=s, d=d):
            reads = [
                pltpu.make_async_copy(out.at[pl.ds(s, 1)], page, sems.at[0, p])
                for p, (out, page) in enumerate(zip(outs, pages))
            ]
            writes = [
                pltpu.make_async_copy(page, out.at[pl.ds(d, 1)], sems.at[1, p])
                for p, (out, page) in enumerate(zip(outs, pages))
            ]
            for read in reads:
                read.start()
            for read, write in zip(reads, writes):
                read.wait()
                write.start()
            for write in writes:
                write.wait()


def copy_pages(
    src: jax.Array, dst: jax.Array, *pools: jax.Array
) -> tuple[jax.Array, ...]:
    """`pools`, each with page `src[i]` copied to its page `dst[i]`.

    Args:
        src: `[pairs]` int32 source pages.
        dst: `[pairs]` int32 destination pages; a pair with `dst == src`
            copies nothing. Destinations must be distinct from every
            source of another pair.
        pools: arrays of at least two axes whose leading axis is the page.

    Returns:
        The pools, updated in place (each output aliases its input; the
        caller donates the pools).
    """
    (pairs,) = src.shape
    assert dst.shape == (pairs,), (src.shape, dst.shape)
    assert src.dtype == dst.dtype == jnp.int32, (src.dtype, dst.dtype)
    assert pools, "no pools to copy"
    for pool in pools:
        assert pool.ndim >= 2 and pool.shape[0] > 0, pool.shape
    page_bytes = sum(pool.dtype.itemsize * pool.size // pool.shape[0] for pool in pools)
    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    pages = [pltpu.VMEM((1, *pool.shape[1:]), pool.dtype) for pool in pools]
    return pl.pallas_call(
        functools.partial(_kernel, pairs=pairs, pools=len(pools)),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(),
            in_specs=[any_spec] * len(pools),
            out_specs=[any_spec] * len(pools),
            scratch_shapes=[*pages, pltpu.SemaphoreType.DMA((2, len(pools)))],
        ),
        # The pools stay in HBM: without it, in xprof traces on a v6e, XLA
        # moved those that fit into VMEM around the call, and back, for the
        # few pages it copies.
        out_shape=[pltpu.HBM(pool.shape, pool.dtype) for pool in pools],
        input_output_aliases={2 + p: p for p in range(len(pools))},
        cost_estimate=estimate(bytes_accessed=2 * pairs * page_bytes),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=page_bytes + _COMPILER_SCRATCH_BYTES
        ),
        name="copy_pages",
    )(src, dst, *pools)
