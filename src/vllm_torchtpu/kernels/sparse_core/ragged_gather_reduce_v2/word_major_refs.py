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
"""Kernel references of the word-major gather-reduce (``word_major_kernel``)."""

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce_v2 import (
    word_major_config as wm_config,
)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class IndexRef:
    # Per row partition, [first | end] output tile group of its run, each half
    # padded to the SIMD lanes (one vector load each).
    group_partitions: Any
    # Gather indices, -1 for invalid rows.
    indices: Any


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class DataRef:
    source: Any
    topk_weights: Any
    out: Any
    # Per subcore, its partition's row list (kernel outputs used as HBM
    # scratch; see WordMajorConfig.row_list_region_size): each valid row's slot
    # (-1 for padding), source row and weight.
    row_slots: Any
    row_sources: Any
    row_weights: Any


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class ScratchRef:
    partitions_vmem: Any
    # The row list window; the compaction's staging before that.
    slots_vmem: Any
    sources_vmem: Any
    weights_vmem: Any
    stage_vmem: Any
    zero_tile_vmem: Any
    in_indices_vmem: Any
    in_weights_vmem: Any
    # Per sub-chunk, its word rows' first rows, word rows and token row
    # counts (word_major_kernel._subchunk_kernel).
    word_lists_vmem: Any
    # The token sums of a word row of no specialized shape.
    acc_vmem: Any
    desc_smem: Any
    # The compaction's per-vector row list offsets.
    offsets_smem: Any
    state_smem: Any
    sem: Any

    @classmethod
    def create_scratch_types(cls, cfg: wm_config.WordMajorConfig) -> Any:
        num_simd_lanes = cfg.sc_info.num_lanes
        window = cfg.window_size + num_simd_lanes
        tile = (wm_config.TILE_GROUP_WORDS, cfg.col_chunk_size)
        return cls(
            partitions_vmem=pltpu.VMEM((2 * num_simd_lanes,), jnp.int32),
            slots_vmem=pltpu.VMEM((window,), jnp.int32),
            sources_vmem=pltpu.VMEM((window,), jnp.int32),
            weights_vmem=pltpu.VMEM((window,), jnp.float32),
            stage_vmem=pltpu.VMEM((wm_config.NUM_STAGE_SLOTS, *tile), jnp.uint32),
            zero_tile_vmem=pltpu.VMEM(tile, jnp.uint32),
            # The compaction's input chunks, double-buffered.
            in_indices_vmem=pltpu.VMEM((2, cfg.compact_in_chunk), jnp.int32),
            in_weights_vmem=pltpu.VMEM((2, cfg.compact_in_chunk), jnp.float32),
            word_lists_vmem=pltpu.VMEM((6, 2 * num_simd_lanes), jnp.int32),
            acc_vmem=pltpu.VMEM((2, cfg.col_chunk_size), jnp.float32),
            desc_smem=pltpu.SMEM((num_simd_lanes,), jnp.int32),
            offsets_smem=pltpu.SMEM(
                (cfg.compact_in_chunk // num_simd_lanes,), jnp.int32
            ),
            state_smem=pltpu.SMEM((16,), jnp.int32),
            # [0]: row list copies, [1]: zero tiles, [2 + slot]: tile-group
            # stage slots, then the two compaction input buffers.
            sem=pltpu.SemaphoreType.DMA((4 + wm_config.NUM_STAGE_SLOTS,)),
        )


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class KernelRefs:
    index: IndexRef
    data: DataRef
    scratch: ScratchRef
