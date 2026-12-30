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
"""Startup wiring of the shared feature `batched_rpa_kv_page_runs`
(`model_features.SharedFeatures`).

The batched RPA kernel of a model directory's batched RPA kernel module
(`batched_rpa_kernel_module`) can copy the kernel pages of a manager block
with one DMA when the block table and the pool keep them at consecutive
indices. This module checks that on each attention group's own block-table
expansion (and block-major remap) and hands every attention layer its pages
per manager block.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NoReturn

import numpy as np
import torch
from vllm.config import get_layers_from_vllm_config
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    EncoderOnlyAttentionSpec,
    KVCacheConfig,
)

from vllm_torchtpu.block_major_pool import BlockMajorPoolLayout, flat_kernel_ids
from vllm_torchtpu.kv_cache_materializer import MaterializedKVCache
from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackendImpl
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner.kernel_block_table import KernelBlockTable
from vllm_torchtpu.runner.vllm_v1.worker.block_table import BlockTable

if TYPE_CHECKING:
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

logger = init_logger(__name__)


def _refuse(why: str) -> NoReturn:
    raise NotImplementedError(f"batched_rpa_kv_page_runs: {why}")


def kv_page_runs(
    block_table: BlockTable,
    manager_block_size: int,
    kernel_block_size: int,
    num_blocks: int,
    pool_pages: int,
    bm_layout: BlockMajorPoolLayout | None = None,
    pool_index: int = 0,
) -> int:
    """Kernel pages per manager block of one attention group, checked on a
    probe row to sit at consecutive pool indices.

    The page runs read a manager block's kernel pages at consecutive indices
    of the pool the attention kernel addresses. This runs the group's own
    block-table expansion (and the block-major remap) on a probe row of
    scattered manager blocks, and checks that each manager block comes out as
    consecutive indices within a pool of `num_blocks` manager blocks of such
    pages.

    Args:
        block_table: the group's block table; its last row must be free.
        manager_block_size: tokens per manager (scheduler) block.
        kernel_block_size: tokens per kernel page.
        num_blocks: manager blocks in the pool.
        pool_pages: leading dimension of the attention-shaped pool the kernel
            addresses (of `kernel_view(pool)` when block-major).
        bm_layout: the merged block-major pool, or None.
        pool_index: the group's region in the merged pool.

    Raises:
        NotImplementedError: if a manager block's pages are not consecutive.
    """
    runs, rem = divmod(manager_block_size, kernel_block_size)
    if rem or runs < 2:
        _refuse(
            f"manager blocks of {manager_block_size} tokens do not span several "
            f"{kernel_block_size}-token kernel pages"
        )
    if not isinstance(block_table, KernelBlockTable):
        _refuse("the block table holds manager blocks, not kernel pages")
    if (block_table.block_size, block_table.blocks_per_kv_block) != (
        kernel_block_size,
        runs,
    ):
        _refuse(
            f"the block table maps manager blocks to {block_table.blocks_per_kv_block}"
            f" kernel pages of {block_table.block_size} tokens, not {runs} of "
            f"{kernel_block_size}"
        )
    row = len(block_table.num_blocks_per_row) - 1
    if block_table.num_blocks_per_row[row]:
        _refuse("the block table's probe row is in use")
    probe = list(dict.fromkeys([num_blocks - 1, 0, num_blocks // 2]))
    # One manager block at a time: a row of a short max_model_len may hold
    # fewer than the probed blocks, but always one.
    probed = []
    for block in probe:
        try:
            block_table.append_row([block], row)
            probed.append(np.array(block_table.get_numpy_array()[row, :runs]))
        finally:
            block_table.clear_row(row)
    pages = np.concatenate(probed)
    if bm_layout is not None:
        if bm_layout.split != runs:
            _refuse(
                f"the block-major pool splits manager blocks into {bm_layout.split}"
            )
        pages = flat_kernel_ids(
            torch.from_numpy(pages), pool_index, bm_layout.num_pools, bm_layout.split
        ).numpy()
        expected_pages = num_blocks * bm_layout.num_pools * runs
    else:
        expected_pages = num_blocks * runs
    if pool_pages != expected_pages:
        _refuse(f"the pool holds {pool_pages} kernel pages, not {expected_pages}")
    pages = pages.reshape(len(probe), runs)
    if not (
        np.array_equal(
            pages - pages[:, :1], np.broadcast_to(np.arange(runs), pages.shape)
        )
        and len(set(pages[:, 0].tolist())) == len(probe)
        and pages.min() >= 0
        and pages.max() < pool_pages
    ):
        _refuse(f"manager blocks {probe} map to kernel pages {pages.tolist()}")
    return runs


def bind_kv_page_runs(
    runner: TPUModelRunner,
    kv_cache_config: KVCacheConfig,
    kernel_block_size_by_gid: dict[int, int],
    materialized: MaterializedKVCache,
) -> None:
    """Hands every attention layer its kernel pages per manager block, then
    rebuilds the attention kernels.

    Refuses to start unless each attention group's block table and pool (with
    the block-major remap of the merged pool) keep the pages of the probed
    manager blocks at consecutive indices (`kv_page_runs`) and every attention
    layer runs the batched kernel on them. The platform has refused the
    configs that rule page runs out (`_validate_kv_page_runs_config`).
    """
    layout = materialized.bm_pool_layout
    layers = get_layers_from_vllm_config(runner.vllm_config, AttentionLayerBase)
    bound = 0
    for gid, group in enumerate(kv_cache_config.kv_cache_groups):
        spec = group.kv_cache_spec
        # Encoder-only layers keep no KV cache: no pool, no kernel pages.
        if not isinstance(spec, AttentionSpec) or isinstance(
            spec, EncoderOnlyAttentionSpec
        ):
            continue
        first = group.layer_names[0]
        pool = materialized.kv_caches[first]
        assert isinstance(pool, torch.Tensor), (first, type(pool))
        if pool.ndim == 4:
            # A shared packed pool page can hold several of the layer's pages,
            # whose ids the kernel entry scales.
            _refuse(f"layer {first} reads a shared packed KV pool")
        pool_pages = pool.shape[0] * (pool.shape[1] if layout else 1)
        runs = kv_page_runs(
            runner.input_batch.block_table[gid],
            spec.block_size,
            kernel_block_size_by_gid[gid],
            kv_cache_config.num_blocks,
            pool_pages,
            layout,
            layout.pool_index_by_layer[first] if layout else 0,
        )
        for name in group.layer_names:
            impl = getattr(layers.get(name), "impl", None)
            if not isinstance(impl, PallasAttentionBackendImpl):
                _refuse(
                    f"attention layer {name} does not run the batched RPA kernel "
                    f"({type(impl).__name__})"
                )
            impl.set_kv_run_pages(runs)
            bound += 1
        logger.info(
            "Batched RPA KV page runs: %d layers of KV cache group %d copy "
            "%d kernel pages of %d tokens per DMA",
            len(group.layer_names),
            gid,
            runs,
            kernel_block_size_by_gid[gid],
        )
    if not bound:
        _refuse("no attention layer to copy runs for")
    runner._initialize_attention_kernels(force=True)
