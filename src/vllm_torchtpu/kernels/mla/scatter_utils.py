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
"""SparseCore Pallas DMA scatter into a paged KV cache."""

import functools
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from vllm_torchtpu.kernels.mla import kv_cache_utils


class Plan(NamedTuple):
    """How one step's tokens are spread over the vector subcores.

    Tokens are cut into descriptor blocks of `lanes_per_block` lanes.
    `cores_per_block` subcores share a block, each owning `lanes_per_core`
    consecutive lanes of it, and the chip walks `steps_per_core` rounds.
    """

    lanes_per_block: int  # == num_lanes; forced by the SparseCore tiling
    cores_per_block: int  # subcores sharing one descriptor block
    num_cores: int  # vector subcores on the chip
    steps_per_core: int  # pipeline grid

    @property
    def lanes_per_core(self) -> int:
        return self.lanes_per_block // self.cores_per_block

    @property
    def blocks_per_round(self) -> int:
        return self.num_cores // self.cores_per_block

    @property
    def total_tokens(self) -> int:
        """Tokens the grid covers; the inputs must be padded to this."""
        return self.steps_per_core * self.blocks_per_round * self.lanes_per_block


def split_plan(num_tokens: int, num_lanes: int, num_cores: int) -> Plan:
    """Choose the token -> subcore mapping for a step of ``num_tokens``."""
    assert num_tokens > 0, f"num_tokens must be positive (got {num_tokens})"
    num_blocks = pl.cdiv(num_tokens, num_lanes)

    # Subcores left over once every block has an owner split a block's lanes
    # instead. Powers of two only, so the lanes divide evenly and a subcore's
    # (block, lane range) is a shift and a mask of its index.
    spare = min(num_cores // num_blocks, num_lanes)
    cores_per_block = 1 << (int(spare).bit_length() - 1) if spare > 0 else 1

    return Plan(
        lanes_per_block=num_lanes,
        cores_per_block=cores_per_block,
        num_cores=num_cores,
        steps_per_core=pl.cdiv(num_blocks, num_cores // cores_per_block),
    )


def _scatter_kernel(
    dst_hbm_ref: Any,
    *refs: Any,
    core_axis_name: str,
    subcore_axis_name: str,
    plan: Plan,
    tc_tiled: bool,
) -> None:
    """Copies row `i` of every source to row `dst[i]` of its cache.

    `refs` is the sources, then the caches in the same order, then one DMA
    semaphore per (cache, lane).
    """
    *refs, sem = refs
    num_caches = len(refs) // 2
    srcs, caches = refs[:num_caches], refs[num_caches:]
    core_index = lax.axis_index((core_axis_name, subcore_axis_name))

    if tc_tiled:
        srcs = [src.bitcast(jnp.int32) for src in srcs]
        caches = [cache.bitcast(jnp.int32) for cache in caches]
    num_rows = caches[0].shape[0]
    lanes = plan.lanes_per_block

    block_slot = core_index // plan.cores_per_block
    lane_group = lax.rem(core_index, plan.cores_per_block)

    def block_index(step):
        return step * plan.blocks_per_round + block_slot

    def body(dst_ref, *bufs):
        dst_rows = dst_ref[...]
        copies = []
        for i in range(lanes):
            dst = dst_rows[i]
            write = jnp.logical_and(dst >= 0, dst < num_rows)
            if plan.cores_per_block > 1:
                write = jnp.logical_and(write, lane_group == i // plan.lanes_per_core)
            row = jnp.clip(dst, 0, num_rows - 1)
            # One copy per cache: a token's rows are in flight together.
            row_copies = [
                pltpu.make_async_copy(
                    buf.at[pl.ds(i, 1)],
                    cache.at[pl.ds(row, 1)],
                    sem.at[k * lanes + i],
                )
                for k, (buf, cache) in enumerate(zip(bufs, caches))
            ]
            copies.append((write, row_copies))

            @pl.when(write)
            def _(row_copies=row_copies):
                for copy in row_copies:
                    copy.start()

        for write, row_copies in copies:

            @pl.when(write)
            def _(row_copies=row_copies):
                for copy in row_copies:
                    copy.wait()

    pltpu.emit_pipeline(
        body,
        grid=(plan.steps_per_core,),
        tiling=pltpu.Tiling.SPARSE_CORE,
        in_specs=(
            pl.BlockSpec((lanes,), lambda r: (block_index(r),)),
            *(
                pl.BlockSpec((lanes, src.shape[-1]), lambda r: (block_index(r), 0))
                for src in srcs
            ),
        ),
    )(dst_hbm_ref, *srcs)


def scatter_rows(
    cache: jax.Array,
    src: jax.Array,
    dst_rows: jax.Array,
    name: str = "scatter_kv_cache",
) -> jax.Array:
    """Writes one row of `src` per token into `cache`.

    `cache.dtype` selects the layout: uint32 is the native SparseCore cache, one
    word row per token; uint8 is the TensorCore-tiled cache, where the kernel
    folds WORD_BYTES uint8 rows into one word row.

    Args:
      cache: KV cache in HBM, any leading dims; flattened to one row per token.
      src: [num_tokens, row_width] tokens, same dtype as `cache`.
      dst_rows: [num_tokens] destination row; negative or out of range drops the
        token.
      name: Pallas kernel name, as it appears in a profile.

    Returns:
      The updated cache, same shape and dtype as `cache`.
    """
    (cache,) = scatter_rows_multi((cache,), (src,), dst_rows, name)
    return cache


def scatter_rows_multi(
    caches: tuple[jax.Array, ...],
    srcs: tuple[jax.Array, ...],
    dst_rows: jax.Array,
    name: str,
) -> tuple[jax.Array, ...]:
    """`scatter_rows` into several caches with one SparseCore program.

    Token `i` goes to row `dst_rows[i]` of every cache, so the caches must hold
    the same number of token rows (the nope and rope caches of one layer). The
    caches are the same as from one `scatter_rows` per cache: one program saves
    the later programs' launches and the idle gap between programs.

    Args:
      caches: KV caches in HBM, all uint32 or all uint8 (see `scatter_rows`).
      srcs: one [num_tokens, row_width] source per cache, in its dtype.
      dst_rows: [num_tokens] destination row, the same in every cache.
      name: Pallas kernel name, as it appears in a profile.

    Returns:
      The updated caches, same shapes and dtypes as `caches`.
    """
    assert len(caches) == len(srcs) > 0, (
        f"{len(caches)} caches for {len(srcs)} sources"
    )
    tc_tiled = caches[0].dtype == jnp.uint8
    assert tc_tiled or caches[0].dtype == jnp.uint32, (
        f"cache must be uint8 (TensorCore) or uint32 (SparseCore), got {caches[0].dtype}"
    )
    tc_row_bytes = kv_cache_utils.WORD_BYTES * kv_cache_utils.TILE_LANE_BYTES
    # A TC-tiled token is WORD_BYTES uint8 rows the kernel folds back into one.
    row_widths = []
    for cache, src in zip(caches, srcs):
        assert src.dtype == cache.dtype == caches[0].dtype, (
            f"src {src.dtype} / cache {cache.dtype} do not match {caches[0].dtype}"
        )
        assert src.shape[0] == dst_rows.shape[0], (
            f"{src.shape[0]} source rows for {dst_rows.shape[0]} dst_rows"
        )
        assert not tc_tiled or src.shape[-1] == tc_row_bytes, (
            f"TensorCore tiling folds exactly {kv_cache_utils.WORD_BYTES} rows, so a"
            f" token must be {tc_row_bytes}B (got {src.shape[-1]}B)"
        )
        row_widths.append(kv_cache_utils.TILE_LANE_BYTES if tc_tiled else src.shape[-1])
    token_rows = {cache.size // src.shape[-1] for cache, src in zip(caches, srcs)}
    assert len(token_rows) == 1, (
        f"the caches hold different token counts {token_rows}, so one dst_rows"
        " cannot address them all"
    )

    sc_info = pltpu.get_tpu_info().sparse_core
    assert sc_info is not None, "SparseCore info is missing."
    num_cores = sc_info.num_cores * sc_info.num_subcores
    plan = split_plan(dst_rows.shape[0], sc_info.num_lanes, num_cores)

    pad_tokens = plan.total_tokens - dst_rows.shape[0]
    if pad_tokens > 0:
        dst_rows = jnp.pad(
            dst_rows, (0, pad_tokens), constant_values=kv_cache_utils.SKIP_ROW
        )
        srcs = tuple(jnp.pad(src, ((0, pad_tokens), (0, 0))) for src in srcs)

    cache_refs = [
        jax.new_ref(cache.reshape(-1, width)) for cache, width in zip(caches, row_widths)
    ]

    vector_mesh = plsc.VectorSubcoreMesh(
        num_cores=sc_info.num_cores,
        num_subcores=sc_info.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    pl.kernel(
        functools.partial(
            _scatter_kernel,
            core_axis_name=vector_mesh.core_axis_name,
            subcore_axis_name=vector_mesh.subcore_axis_name,
            plan=plan,
            tc_tiled=tc_tiled,
        ),
        out_type=(),
        scratch_types=(
            pltpu.SemaphoreType.DMA((len(caches) * plan.lanes_per_block,)),
        ),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=tc_tiled,
            needs_layout_passes=True,
            disable_bounds_checks=True,
        ),
        mesh=vector_mesh,
        name=name,
    )(
        dst_rows,
        *(src.reshape(-1, width) for src, width in zip(srcs, row_widths)),
        *cache_refs,
    )

    return tuple(
        jax.freeze(ref).reshape(cache.shape) for ref, cache in zip(cache_refs, caches)
    )
