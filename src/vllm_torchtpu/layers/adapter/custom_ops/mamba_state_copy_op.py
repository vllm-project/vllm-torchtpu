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
"""Donating slot-to-slot copy for Mamba recurrent state arrays."""

import functools
import hashlib
from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import torch
from jax.experimental.pallas import tpu as pltpu
from torch_tpu._internal import pallas

from vllm_torchtpu.kernels import pool_adapters
from vllm_torchtpu.kernels.staging_dma import (
    DMA_UNIT_BYTES,
    DMA_VMEM_OVERHEAD_BYTES,
    DmaCopy,
    make_copy_dma_program,
    plan_dma_copies,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Bitcastable 1-byte and 4-byte dtypes accepted by `_dma_windows` in
# `staging_dma.py` (excludes `bool` and sub-byte packed types).
_COPY_DMA_ALLOWED_DTYPES = frozenset(
    {
        "int8",
        "uint8",
        "float8_e4m3fn",
        "float8_e5m2",
        "float8_e4m3fnuz",
        "float8_e5m2fnuz",
        "float32",
        "int32",
        "uint32",
    }
)

# --- Unified-pool block seeding (block-table-derived state indexing) ---
# The GDN state lives in the block containing the request's last computed
# token; when that block advances between scheduler steps (chunked-prefill
# boundary, decode crossing, prefix-cache resume) the new block must be
# seeded from the previous state block before the forward runs — the
# counterpart of upstream vLLM's ``preprocess_mamba`` block copies.


def _copy_fn(
    pool: jax.Array, src: jax.Array, dst: jax.Array
) -> tuple[jax.Array, jax.Array]:
    new_pool = pool_adapters.copy_blocks(pool, src, dst)
    return new_pool, src[0]


_copy_op = pallas.jax_op(
    "pallas::mamba_state_block_copy", _copy_fn, donate_argnums=(0,)
)


def _fake_copy(pool: torch.Tensor, src: torch.Tensor, dst: torch.Tensor):
    return torch.empty_like(pool), torch.empty((), dtype=src.dtype, device=src.device)


_copy_op.register_fake(_fake_copy)


@torch.compile(backend="tpu", fullgraph=True, dynamic=False)
def copy_mamba_state_blocks(
    pools: list[torch.Tensor], src: torch.Tensor, dst: torch.Tensor
) -> torch.Tensor | None:
    """``pool[dst[i]] = pool[src[i]]`` on every pool, as one program.

    A hybrid model's unified pool is split over several raw buffers, and a
    state-block advance must be mirrored on each of them with the same
    pairs; seeding them all from one program costs one dispatch per step
    instead of one per buffer.
    """
    marker = None
    for pool in pools:
        # Plain donation + copy_ writeback (aliased in-place by XLA).
        new_pool, marker = _copy_op(pool, src, dst)
        pool.copy_(new_pool)
    return marker


@dataclass(frozen=True)
class _CopyPoolGeometry:
    shape: tuple[int, ...]
    dtype: str
    itemsize: int

    def split(self, num_blocks: int) -> int:
        assert self.shape[0] % num_blocks == 0, (self.shape, num_blocks)
        return self.shape[0] // num_blocks


@dataclass(frozen=True)
class _CopyDmaLayout:
    pools: tuple[_CopyPoolGeometry, ...]
    row_bytes: int
    dma_plan: tuple[DmaCopy, ...]


def _compact_copy_pairs(
    src: jax.Array, dst: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Pack active (``src != dst``) copy pairs to the front in original order."""
    active = src != dst
    num_valid = jnp.sum(active, dtype=jnp.int32).reshape((1,))
    order = jnp.argsort(jnp.where(active, jnp.int32(0), jnp.int32(1)), stable=True)
    return src[order], dst[order], num_valid


def _plan_copy_dma_layout(
    geoms: tuple[tuple[tuple[int, ...], str, int], ...],
    vmem_capacity_bytes: int,
) -> _CopyDmaLayout | None:
    """Build a fused multi-pool DMA copy layout when all pools fit and align."""
    if len(geoms) <= 1:
        return None
    if any(
        not shape or any(d <= 0 for d in shape) or dtype not in _COPY_DMA_ALLOWED_DTYPES
        for shape, dtype, _ in geoms
    ):
        return None
    num_blocks = geoms[0][0][0]
    if any(shape[0] != num_blocks for shape, _, _ in geoms):
        return None
    max_row_units = (
        (vmem_capacity_bytes - DMA_VMEM_OVERHEAD_BYTES) // 2 // DMA_UNIT_BYTES
    )
    if max_row_units <= 0:
        return None
    max_row_bytes = max_row_units * DMA_UNIT_BYTES
    pool_geoms = tuple(
        _CopyPoolGeometry(shape=shape, dtype=dtype, itemsize=itemsize)
        for shape, dtype, itemsize in geoms
    )
    plan = plan_dma_copies(
        pool_geoms,
        num_blocks,
        max_row_bytes,
        wide=True,
        contiguous_leftover=True,
    )
    if not plan:
        return None
    row_bytes = max(c.unit + c.units for c in plan) * DMA_UNIT_BYTES
    return _CopyDmaLayout(pools=pool_geoms, row_bytes=row_bytes, dma_plan=plan)


@functools.cache
def _copy_dma_runner(
    geoms: tuple[tuple[tuple[int, ...], str, int], ...],
) -> Callable[[list[torch.Tensor], torch.Tensor, torch.Tensor], torch.Tensor] | None:
    """Return a compiled single-kernel DMA copy program for ``geoms``, or None."""
    layout = _plan_copy_dma_layout(geoms, pltpu.get_tpu_info().vmem_capacity_bytes)
    if layout is None:
        logger.info(
            "Dense KV CoW copy path: falling back to per-pool copy loop "
            "(%d pools ineligible for fused Pallas DMA or exceed VMEM budget)",
            len(geoms),
        )
        return None
    copy_fn = make_copy_dma_program(layout)
    sig = hashlib.sha256(repr(geoms).encode()).hexdigest()[:12]
    logger.info(
        "Dense KV CoW copy path: fused Pallas DMA, %d page DMAs per block "
        "across %d pools (%d-byte VMEM image)",
        len(layout.dma_plan),
        len(layout.pools),
        layout.row_bytes,
    )

    def _copy_dma_fn(
        pools: list[jax.Array], src: jax.Array, dst: jax.Array
    ) -> tuple[list[jax.Array], jax.Array]:
        src_c, dst_c, num_valid = _compact_copy_pairs(src, dst)
        return copy_fn(pools, src_c, dst_c, num_valid), src[0]

    copy_op = pallas.jax_op(
        f"pallas::pool_block_copy_dma_{sig}", _copy_dma_fn, donate_argnums=(0,)
    )

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def run_copy_dma(
        pools: list[torch.Tensor], src: torch.Tensor, dst: torch.Tensor
    ) -> torch.Tensor:
        new_pools, marker = copy_op(pools, src, dst)
        for pool, new_pool in zip(pools, new_pools):
            pool.copy_(new_pool)
        return marker

    return run_copy_dma


def copy_pool_blocks(
    pools: list[torch.Tensor], src: torch.Tensor, dst: torch.Tensor
) -> torch.Tensor | None:
    """Copy ``pool[dst[i]] = pool[src[i]]`` across every pool in ``pools``.

    Uses a single fused multi-pool Pallas DMA kernel on TPU when every pool
    has a DMA page form and the double-buffered VMEM row image fits, skipping
    padded ``src == dst`` no-op pairs. Falls back to the per-pool copy loop
    for single-pool or non-DMA geometries.
    """
    if len(pools) > 1 and all(pool.device.type == "tpu" for pool in pools):
        geoms = tuple(
            (
                tuple(int(d) for d in pool.shape),
                str(pool.dtype).removeprefix("torch."),
                pool.element_size(),
            )
            for pool in pools
        )
        runner = _copy_dma_runner(geoms)
        if runner is not None:
            return runner(pools, src, dst)
    return copy_mamba_state_blocks(pools, src, dst)


def _copy_step_budget_bytes() -> int:
    """Returns the per-step VMEM byte budget for `copy_blocks`.

    Half of the core's VMEM is left to the compiler and the rest is divided
    across four block buffers (double-buffered input and output). Evaluated at
    trace time: `get_tpu_info()` initializes the PJRT runtime.
    """
    return pltpu.get_tpu_info().vmem_capacity_bytes // 2 // 4


def _row_copy_step_rows(rows: int, kernel_block_bytes: int, budget_bytes: int) -> int:
    """Returns the largest divisor of `rows` whose blocks fit in `budget_bytes`."""
    fitting = [
        k
        for k in range(1, rows + 1)
        if rows % k == 0 and k * kernel_block_bytes <= budget_bytes
    ]
    if not fitting:
        raise ValueError(
            f"a kernel block of {kernel_block_bytes} bytes exceeds the "
            f"{budget_bytes}-byte VMEM step budget of the row copy"
        )
    return max(fitting)


@functools.cache
def _row_copy_fn(num_pools: int, split: int, step_rows: int):
    """Compiles the whole-row copy `pool[dst[i]] = pool[src[i]]` for one geometry.

    A manager row of the `(num_blocks, num_pools * split, *page)` pool packs
    `split` kernel blocks for each of the `num_pools` regions. Each
    `(src[i], dst[i])` pair expands into `steps` chunks of `step_rows` kernel
    blocks, copied through zero-copy bitcast views of the donated buffer.
    """
    rows = num_pools * split
    assert rows % step_rows == 0, (rows, step_rows)
    steps = rows // step_rows

    def _rows_fn(
        pool: jax.Array, src: jax.Array, dst: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        assert pool.shape[1] == rows, (pool.shape, rows)
        view = pool.reshape(pool.shape[0] * steps, step_rows, *pool.shape[2:])
        offsets = jnp.arange(steps, dtype=src.dtype)
        src_steps = (src[:, None] * steps + offsets).reshape(-1)
        dst_steps = (dst[:, None] * steps + offsets).reshape(-1)
        new_pool = pool_adapters.copy_blocks(view, src_steps, dst_steps)
        return new_pool.reshape(pool.shape), src[0]

    op = pallas.jax_op(
        f"pallas::mamba_state_row_copy_{num_pools}x{split}s{step_rows}",
        _rows_fn,
        donate_argnums=(0,),
    )

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def run(pool: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
        new_pool, marker = op(pool, src, dst)
        pool.copy_(new_pool)
        return marker

    return run


def copy_mamba_state_rows(
    pool: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, num_pools: int, split: int
) -> torch.Tensor:
    """Copies whole manager-block rows in place within the merged block-major pool.

    Each `(src[i], dst[i])` pair moves `num_pools * split` kernel blocks.
    """
    kernel_block_bytes = pool[0, 0].numel() * pool.element_size()
    step_rows = _row_copy_step_rows(
        num_pools * split, kernel_block_bytes, _copy_step_budget_bytes()
    )
    return _row_copy_fn(num_pools, split, step_rows)(pool, src, dst)
