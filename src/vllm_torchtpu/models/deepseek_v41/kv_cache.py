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
"""DeepSeek-V4.1 single-bank word-pool KV-cache planning, allocation, and overlay."""

from __future__ import annotations

import dataclasses
import math
from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
from torch import Tensor
from vllm.utils.math_utils import next_power_of_2, prev_power_of_2
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheSpec,
    MLAAttentionSpec,
)

from vllm_torchtpu.core.kv_cache_compat import (
    KVCacheLayerEntry,
    is_circular_buffer_entry,
    is_sliding_window_entry,
    replace_layer_spec,
    unwrap_layer_spec,
)
from vllm_torchtpu.layers.core.attention_metadata import stage_h2d_upload
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.deepseek_v41.kernels.cache import (
    ROPE_COMPANION_DIVISOR,
    ROW_BYTES,
    ROW_WORDS,
)
from vllm_torchtpu.utils import synchronize_tensors

if TYPE_CHECKING:
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

logger = init_logger(__name__)

type RawCachePool = Tensor


class DsV41CacheLayer(nn.Module):
    """Base marker class for DeepSeek-V4.1 layers bound to word-pool caches."""

    def bind_kv_cache(
        self,
        kv_cache: Any,
        *,
        raw_cache: RawCachePool | None = None,
        layout: tuple[tuple[int, ...], torch.dtype, int, int] | None = None,
        rope_pool: RawCachePool | None = None,
    ) -> None:
        raise NotImplementedError


SPARSECORE_MAX_TENSOR_BYTES: int = 16 << 30

# Both MLA and Indexer layers emit MLAAttentionSpec; suffix matching separates
# TensorCore-only Indexer caches (no 1:4 companion RoPE pool) without coupling
# to a specific cache dtype.
_INDEXER_SUFFIX: str = ".indexer.k_cache"
_MIN_MOSAIC_SUBLANES: int = 8
_MIN_MLA_STATES_FOR_ROPE_SUBLANES: int = _MIN_MOSAIC_SUBLANES * ROPE_COMPANION_DIVISOR
_TARGET_ROWS_PER_BLOCK: int = 64
_MAX_AUTO_MLA_BLOCK_SIZE: int = 256


@dataclass(frozen=True)
class _PendingLayerBinding:
    bound_cache: Tensor | tuple[Tensor, Tensor]
    raw_pool: RawCachePool
    layout: tuple[tuple[int, ...], torch.dtype, int, int]
    rope_pool: RawCachePool | None = None


def _exact_rows(num_bytes: int, context: str) -> int:
    if num_bytes <= 0 or num_bytes % ROW_BYTES != 0:
        raise ValueError(
            f"{context} must be a positive multiple of {ROW_BYTES} bytes, "
            f"got {num_bytes}"
        )
    return num_bytes // ROW_BYTES


def _mla_nope_rows(spec: MLAAttentionSpec, block_size: int | None = None) -> int:
    bs = spec.block_size if block_size is None else block_size
    num_states = bs // int(spec.tokens_per_state)
    # Use `head_size` (512B NoPE-only, uint8), not `state_content_size_bytes`
    # (640B = NoPE + 128B RoPE), since RoPE lives in a separate 1:4 pool.
    return _exact_rows(
        num_states * spec.head_size,
        f"MLA NoPE page size (block_size={bs}, "
        f"tokens_per_state={spec.tokens_per_state}, head_size={spec.head_size})",
    )


def _indexer_rows(spec: MLAAttentionSpec, block_size: int | None = None) -> int:
    bs = spec.block_size if block_size is None else block_size
    num_states = bs // int(spec.tokens_per_state)
    return _exact_rows(
        num_states * spec.state_content_size_bytes,
        f"Indexer page size (block_size={bs}, "
        f"tokens_per_state={spec.tokens_per_state}, "
        f"state_bytes={spec.state_content_size_bytes})",
    )


def _pack_homogeneous_bins(
    items: list[tuple[str, int]],
    max_rows_per_block: int,
) -> list[tuple[int, list[tuple[str, int, int]]]]:
    by_rows: dict[int, list[str]] = defaultdict(list)
    for name, item_rows in items:
        by_rows[item_rows].append(name)

    bins: list[tuple[int, list[tuple[str, int, int]]]] = []
    for item_rows in sorted(by_rows.keys(), reverse=True):
        names = by_rows[item_rows]
        max_items = max(1, max_rows_per_block // item_rows)
        cursor = 0
        while cursor < len(names):
            remaining = len(names) - cursor
            chunk_count = prev_power_of_2(min(remaining, max_items))
            placements = [
                (names[cursor + idx], item_rows, idx * item_rows)
                for idx in range(chunk_count)
            ]
            bins.append((chunk_count * item_rows, placements))
            cursor += chunk_count
    return bins


def _count_overlay_slots(pool_rows_per_block: list[int], req_rows: int) -> int:
    if req_rows <= 0:
        return 0
    return sum(
        rows // req_rows
        for rows in pool_rows_per_block
        if rows >= req_rows and rows % req_rows == 0
    )


def _collect_overlay_slots(
    non_rope_raw_pools: list[Tensor],
    req_rows: int,
) -> list[tuple[Tensor, int, int]]:
    slots: list[tuple[Tensor, int, int]] = []
    for raw_pool in non_rope_raw_pools:
        rows_per_block = int(raw_pool.shape[1])
        if rows_per_block >= req_rows and rows_per_block % req_rows == 0:
            for sub_idx in range(rows_per_block // req_rows):
                slots.append((raw_pool, rows_per_block, sub_idx * req_rows))
    return slots


def _min_non_rope_rows_per_block(
    mla_specs: list[tuple[str, MLAAttentionSpec]],
    idx_specs: list[tuple[str, MLAAttentionSpec]],
    mla_block_size: int,
    max_indexer_rows_per_block: int,
) -> list[int]:
    idx_items = [
        (name, _indexer_rows(spec, mla_block_size)) for name, spec in idx_specs
    ]
    idx_rows = [
        bin_rows
        for bin_rows, _ in _pack_homogeneous_bins(idx_items, max_indexer_rows_per_block)
    ]
    mla_items = [
        (name, _mla_nope_rows(spec, mla_block_size)) for name, spec in mla_specs
    ]
    # `num_blocks` is unknown here, so the 16 GiB SparseCore cap may prevent MLA
    # layers from merging up to 64 rows at allocation time. Assume the worst case
    # (cap = widest single MLA layer) so we never overestimate overlay slots.
    min_mla_cap = min(
        _TARGET_ROWS_PER_BLOCK,
        max((r for _, r in mla_items), default=_MIN_MOSAIC_SUBLANES),
    )
    mla_rows = [
        bin_rows for bin_rows, _ in _pack_homogeneous_bins(mla_items, min_mla_cap)
    ]
    return [*mla_rows, *idx_rows]


def _pad_group_specs_to_slot_cap[T: KVCacheLayerEntry](
    updated: dict[str, T],
    specs: list[tuple[str, Any]],
    slots: int,
    target_block_bytes: int,
) -> None:
    if not specs:
        return
    unpadded_bytes = specs[0][1].real_page_size_bytes
    if slots <= 0:
        for name, spec in specs:
            updated[name] = replace_layer_spec(
                updated[name],
                dataclasses.replace(
                    spec, page_size_padded=max(target_block_bytes, unpadded_bytes)
                ),
            )
        return
    if len(specs) > slots and target_block_bytes // unpadded_bytes > slots:
        min_padded_bytes = (target_block_bytes // (slots + 1)) + 1
        padded_bytes = min(
            target_block_bytes,
            ((min_padded_bytes + ROW_BYTES - 1) // ROW_BYTES) * ROW_BYTES,
        )
        for name, spec in specs:
            updated[name] = replace_layer_spec(
                updated[name], dataclasses.replace(spec, page_size_padded=padded_bytes)
            )


class DsV41KVCacheAllocator:
    """Plans and materializes single-bank ``int32[N, R, 128]`` KV pools for DSv4.1."""

    def __init__(self, runner: TPUModelRunner) -> None:
        self.runner = runner
        self._pending_bindings: dict[str, _PendingLayerBinding] = {}
        self._zero_src_by_bucket: dict[int, Tensor] = {}

    @staticmethod
    def prepare_kv_cache_specs[T: KVCacheLayerEntry](
        kv_cache_specs: dict[str, T],
        default_block_size: int,
    ) -> dict[str, T]:
        mla_specs: list[tuple[str, MLAAttentionSpec]] = []
        idx_specs: list[tuple[str, MLAAttentionSpec]] = []
        swa_specs: list[tuple[str, MLAAttentionSpec]] = []
        state_specs: list[tuple[str, AttentionSpec]] = []

        for name, entry in kv_cache_specs.items():
            spec = unwrap_layer_spec(entry)
            if is_circular_buffer_entry(entry) and isinstance(spec, AttentionSpec):
                state_specs.append((name, spec))
            elif is_sliding_window_entry(entry) and isinstance(spec, MLAAttentionSpec):
                swa_specs.append((name, spec))
            elif isinstance(spec, MLAAttentionSpec):
                if name.endswith(_INDEXER_SUFFIX):
                    idx_specs.append((name, spec))
                else:
                    mla_specs.append((name, spec))

        if not mla_specs and not idx_specs:
            return kv_cache_specs

        lcm_ratio = math.lcm(
            *(int(spec.tokens_per_state) for _, spec in (*mla_specs, *idx_specs))
        )
        # Keep mla_block_size a multiple of 32 * lcm_ratio so compressed RoPE
        # (1/4-row) and Indexer (1/2-row) pages each span at least
        # _MIN_MOSAIC_SUBLANES (8) rows, matching the paged cache kernel tile height.
        min_mla_bs = _MIN_MLA_STATES_FOR_ROPE_SUBLANES * lcm_ratio
        mla_bs = math.lcm(max(1, default_block_size), min_mla_bs)

        swa_rows = (
            max(
                _exact_rows(spec.real_page_size_bytes, f"SWA layer {name!r} page size")
                for name, spec in swa_specs
            )
            if swa_specs
            else 0
        )
        state_rows = (
            max(
                _exact_rows(
                    spec.real_page_size_bytes, f"State layer {name!r} page size"
                )
                for name, spec in state_specs
            )
            if state_specs
            else 0
        )
        # Cap Indexer bin height at 64 rows, or larger to fit one SWA/State page.
        max_indexer_rows_per_block = next_power_of_2(
            max(_TARGET_ROWS_PER_BLOCK, swa_rows, state_rows)
        )

        # Widen `mla_bs` on tiny configs until non-RoPE raw pools fit >= 1
        # SWA/State overlay slot. Here, "overlay" means SWA/State pages are
        # co-located inside the physical NoPE and Indexer pools rather than
        # allocating separate HBM tensors.
        initial_mla_bs = mla_bs
        while True:
            non_rope_rows = _min_non_rope_rows_per_block(
                mla_specs, idx_specs, mla_bs, max_indexer_rows_per_block
            )
            swa_slots = _count_overlay_slots(non_rope_rows, swa_rows)
            state_slots = _count_overlay_slots(non_rope_rows, state_rows)
            if (
                (swa_rows == 0 or swa_slots > 0)
                and (state_rows == 0 or state_slots > 0)
            ) or mla_bs * 2 > _MAX_AUTO_MLA_BLOCK_SIZE:
                break
            mla_bs *= 2

        if mla_bs != default_block_size:
            reasons: list[str] = []
            if initial_mla_bs != default_block_size:
                reasons.append("sublane/ratio alignment")
            if mla_bs != initial_mla_bs:
                reasons.append("SWA/State overlay-slot widening")
            logger.info_once(
                "DeepSeek-V4.1 MLA/Indexer block_size adjusted from %d to %d (%s).",
                default_block_size,
                mla_bs,
                " and ".join(reasons),
            )

        updated = dict(kv_cache_specs)
        for name, spec in (*mla_specs, *idx_specs):
            updated[name] = replace_layer_spec(
                updated[name],
                dataclasses.replace(spec, block_size=mla_bs, page_size_padded=None),
            )

        # `anchor_bytes` sums MLA NoPE + separate RoPE banks and Indexer pages,
        # so `anchor_bytes // real_page_size_bytes` overcounts usable overlay
        # slots. The padding step below uses `swa_slots` and `state_slots` from
        # `_min_non_rope_rows_per_block` so vLLM's `get_kv_cache_groups` caps
        # each SWA/State group to fit.
        anchor_bytes = sum(
            unwrap_layer_spec(updated[name]).page_size_bytes
            for name, _ in (*mla_specs, *idx_specs)
        )
        # If non-RoPE pools still cannot fit SWA/State, budget dedicated overflow
        # rows into `target_block_bytes` so vLLM accounts for their HBM.
        extra_swa_rows = swa_rows if (swa_rows > 0 and swa_slots == 0) else 0
        # If state did not fit in MLA/Indexer pools, first try overlaying it onto
        # the SWA overflow pool (matching initialize_kv_cache); only budget a
        # separate state overflow pool if it still does not fit.
        if (
            state_rows > 0
            and state_slots == 0
            and extra_swa_rows >= state_rows
            and extra_swa_rows % state_rows == 0
        ):
            state_slots = extra_swa_rows // state_rows
        extra_state_rows = state_rows if (state_rows > 0 and state_slots == 0) else 0
        target_block_bytes = (
            anchor_bytes + (extra_swa_rows + extra_state_rows) * ROW_BYTES
        )

        # Avoid > available slots per BLHNC group: excess same-group SWA/State
        # layers cannot share non-RoPE pools and would allocate unbudgeted HBM.
        _pad_group_specs_to_slot_cap(updated, swa_specs, swa_slots, target_block_bytes)
        _pad_group_specs_to_slot_cap(
            updated, state_specs, state_slots, target_block_bytes
        )

        return updated

    def _classify_layers(
        self,
        kv_cache_config: KVCacheConfig,
        per_layer_spec: Callable[[str], KVCacheSpec],
    ) -> tuple[
        list[tuple[str, MLAAttentionSpec]],
        list[tuple[str, MLAAttentionSpec]],
        list[list[tuple[str, MLAAttentionSpec]]],
        list[list[tuple[str, AttentionSpec]]],
    ]:
        mla_layers: list[tuple[str, MLAAttentionSpec]] = []
        idx_layers: list[tuple[str, MLAAttentionSpec]] = []
        swa_groups: list[list[tuple[str, MLAAttentionSpec]]] = []
        state_groups: list[list[tuple[str, AttentionSpec]]] = []

        for group in kv_cache_config.kv_cache_groups:
            swa_in_group: list[tuple[str, MLAAttentionSpec]] = []
            state_in_group: list[tuple[str, AttentionSpec]] = []
            is_state_group = is_circular_buffer_entry(group)
            is_swa_group = is_sliding_window_entry(group)
            for name in group.layer_names:
                if name in self.runner.shared_kv_cache_layers:
                    continue
                spec = per_layer_spec(name)
                if is_state_group and isinstance(spec, AttentionSpec):
                    state_in_group.append((name, spec))
                elif is_swa_group and isinstance(spec, MLAAttentionSpec):
                    swa_in_group.append((name, spec))
                elif isinstance(spec, MLAAttentionSpec):
                    if name.endswith(_INDEXER_SUFFIX):
                        idx_layers.append((name, spec))
                    else:
                        mla_layers.append((name, spec))
                else:
                    raise ValueError(
                        f"Unsupported DeepSeek-V4.1 KV cache layer {name!r}: {spec!r}"
                    )
            if swa_in_group:
                swa_groups.append(swa_in_group)
            if state_in_group:
                state_groups.append(state_in_group)

        return mla_layers, idx_layers, swa_groups, state_groups

    def initialize_kv_cache(
        self,
        kv_cache_config: KVCacheConfig,
        per_layer_spec: Callable[[str], KVCacheSpec],
        kv_caches: dict[str, Any],
    ) -> None:
        """Allocate and alias DeepSeek-V4.1's single-bank word-pool KV caches.

        vLLM plans DSv4.1's KV cache groups as a shared per-block byte slab,
        assuming MLA, Indexer, SWA, and Compressor State layers reuse the same
        physical block pool. TPU tensors cannot be arbitrary byte views into a
        single untyped slab, so the allocator rebuilds the layout from the specs
        using contiguous 3D ``int32`` word pools (``storage_offset == 0``), where
        each row holds ``ROW_WORDS = 128`` words (``ROW_BYTES = 512`` bytes):

            MLA NoPE          int32 (N, rows_per_block, 128)       512 B/state (fp8)
            MLA RoPE          int32 (N, rows_per_block // 4, 128)  128 B/state (bf16),
                                                                   1:4 companion pool
            Indexer k_cache   int32 (N, rows_per_block, 128)       256 B/state (bf16)
            SWA cache         aliased into non-RoPE pools          bf16 overlay
            Compressor state  aliased into non-RoPE pools          f32 ring overlay

        Bin packing & limits:

        - MLA NoPE and Indexer layers are homogeneously packed into power-of-two
          pools up to ``_TARGET_ROWS_PER_BLOCK = 64`` rows/block (widened for
          Indexer if needed to host one SWA/State page).
        - Each MLA NoPE pool is capped at ``SPARSECORE_MAX_TENSOR_BYTES`` (16 GiB)
          so SparseCore gathers stay within single-bank addressing limits; every
          MLA NoPE bin gets a matching 1:4 RoPE companion pool so ``csa_gather``
          shares one physical page table across NoPE and RoPE banks.
        - SWA and Compressor State groups overlay disjoint byte slices inside
          non-RoPE pools (zero extra HBM). Overflow pools are allocated only as a
          fallback; total allocated bytes/block are validated against vLLM's
          ``kv_cache_tensors[0].block_stride`` and per-group disjointness is
          enforced by ``_validate_group_disjointness``.

        All-zero ``null_block = 0`` invariant:

        - Every root pool is zero-initialized and bound with ``null_block=True``
          (writes mask out block 0). ``zero_block_ids`` clears newly allocated
          mixed-dtype attention/indexer/SWA blocks by copying block 0 onto target
          block IDs via precompiled ``8 * 4^k`` seed-copy buckets.
        - ``CircularBufferManager`` compressor ring blocks follow upstream vLLM's
          default (not zeroed on claim), because every cross-step ring read is
          guarded by ``torch.where`` and only reads slots written by the same
          request.
        """
        self._pending_bindings.clear()
        self._zero_src_by_bucket.clear()
        num_blocks = kv_cache_config.num_blocks
        device = self.runner.device
        mla_layers, idx_layers, swa_groups, state_groups = self._classify_layers(
            kv_cache_config, per_layer_spec
        )

        raw_tensors: list[Tensor] = []
        non_rope_raw_pools: list[Tensor] = []

        def _alloc_pool(rows_per_block: int) -> Tensor:
            pool = torch.zeros(
                (num_blocks, rows_per_block, ROW_WORDS),
                dtype=torch.int32,
                device=device,
            )
            raw_tensors.append(pool)
            return pool

        raw_max_sc_rows = SPARSECORE_MAX_TENSOR_BYTES // (
            max(num_blocks, 1) * ROW_BYTES
        )
        max_mla_rows_per_block = min(
            _TARGET_ROWS_PER_BLOCK, max(_MIN_MOSAIC_SUBLANES, raw_max_sc_rows)
        )

        max_swa_rows = max(
            (
                _exact_rows(spec.real_page_size_bytes, f"SWA layer {name!r} page size")
                for group in swa_groups
                for name, spec in group
            ),
            default=0,
        )
        max_state_rows = max(
            (
                _exact_rows(
                    spec.real_page_size_bytes, f"State layer {name!r} page size"
                )
                for group in state_groups
                for name, spec in group
            ),
            default=0,
        )
        max_indexer_rows_per_block = next_power_of_2(
            max(_TARGET_ROWS_PER_BLOCK, max_swa_rows, max_state_rows)
        )

        mla_packable = [(name, _mla_nope_rows(spec)) for name, spec in mla_layers]
        mla_spec_by_name = dict(mla_layers)
        if mla_packable:
            widest_name, widest_nope_rows = max(mla_packable, key=lambda item: item[1])
            if widest_nope_rows > raw_max_sc_rows:
                req_gib = (num_blocks * widest_nope_rows * ROW_BYTES) / (1 << 30)
                max_legal_blocks = SPARSECORE_MAX_TENSOR_BYTES // (
                    widest_nope_rows * ROW_BYTES
                )
                raise ValueError(
                    f"MLA layer {widest_name!r} requires {req_gib:.2f} GiB "
                    f"({num_blocks} blocks x {widest_nope_rows} rows), exceeding the "
                    f"16 GiB single-bank SparseCore limit "
                    f"(max_sc_rows={raw_max_sc_rows}); "
                    f"largest legal num_blocks is {max_legal_blocks} "
                    f"(pass --num-gpu-blocks-override={max_legal_blocks} or lower)"
                )

        mla_bins = _pack_homogeneous_bins(mla_packable, max_mla_rows_per_block)
        idx_spec_by_name = dict(idx_layers)
        idx_items = [(name, _indexer_rows(spec)) for name, spec in idx_layers]
        idx_bins = _pack_homogeneous_bins(idx_items, max_indexer_rows_per_block)

        # Defer RoPE allocation so `raw_tensors` groups all non-RoPE pools
        # before their companion RoPE pools.
        pending_rope_allocs: list[tuple[int, Tensor, list[tuple[str, int, int]]]] = []
        for rows_per_block, placements in mla_bins:
            nope_pool = _alloc_pool(rows_per_block)
            non_rope_raw_pools.append(nope_pool)
            pending_rope_allocs.append((rows_per_block, nope_pool, placements))

        for rows_per_block, placements in idx_bins:
            idx_pool = _alloc_pool(rows_per_block)
            non_rope_raw_pools.append(idx_pool)
            for name, _item_rows, row_offset in placements:
                spec = idx_spec_by_name[name]
                kv_caches[name] = idx_pool
                self._pending_bindings[name] = _PendingLayerBinding(
                    bound_cache=idx_pool,
                    raw_pool=idx_pool,
                    layout=(
                        (num_blocks, spec.num_states, spec.head_size),
                        torch.bfloat16,
                        rows_per_block * ROW_BYTES,
                        row_offset * ROW_BYTES,
                    ),
                )

        # Avoid pairing heterogeneous RoPE layers into one pool: csa_gather shares
        # one physical page table across NoPE and RoPE banks.
        for rows_per_block, nope_pool, placements in pending_rope_allocs:
            rope_pool = _alloc_pool(rows_per_block // ROPE_COMPANION_DIVISOR)
            for name, item_rows, row_offset in placements:
                spec = mla_spec_by_name[name]
                assert item_rows == _mla_nope_rows(spec)
                bound_pair = (nope_pool, rope_pool)
                kv_caches[name] = bound_pair
                self._pending_bindings[name] = _PendingLayerBinding(
                    bound_cache=bound_pair,
                    raw_pool=nope_pool,
                    layout=(
                        (num_blocks, spec.num_states, spec.head_size),
                        torch.uint8,
                        rows_per_block * ROW_BYTES,
                        row_offset * ROW_BYTES,
                    ),
                    rope_pool=rope_pool,
                )

        non_rope_raw_pools.sort(key=lambda t: t.shape[1], reverse=True)

        if swa_groups:
            first_swa_name, first_swa_spec = swa_groups[0][0]
            swa_rows = _exact_rows(
                first_swa_spec.real_page_size_bytes,
                f"SWA layer {first_swa_name!r} page size",
            )
            swa_slots = _collect_overlay_slots(non_rope_raw_pools, swa_rows)

            for group_layers in swa_groups:
                for pos, (name, spec) in enumerate(group_layers):
                    page_rows = _exact_rows(
                        spec.real_page_size_bytes, f"SWA layer {name!r} page size"
                    )
                    if page_rows == swa_rows:
                        # Fallback when non-RoPE pools have 0 slots (oversized
                        # block_size or SWA-only tests); not hit on standard
                        # DSv4.1 configs where non-RoPE pools fit every group.
                        while pos >= len(swa_slots):
                            overflow = _alloc_pool(page_rows)
                            non_rope_raw_pools.append(overflow)
                            swa_slots.append((overflow, page_rows, 0))
                        raw_pool, rows_per_block, row_offset = swa_slots[pos]
                    else:
                        # Fallback for heterogeneous SWA page sizes; not hit on
                        # DSv4.1 where all SWA layers share one spec.
                        overflow = _alloc_pool(page_rows)
                        non_rope_raw_pools.append(overflow)
                        raw_pool, rows_per_block, row_offset = overflow, page_rows, 0

                    kv_caches[name] = raw_pool
                    self._pending_bindings[name] = _PendingLayerBinding(
                        bound_cache=raw_pool,
                        raw_pool=raw_pool,
                        layout=(
                            (num_blocks, spec.block_size, spec.head_size),
                            torch.bfloat16,
                            rows_per_block * ROW_BYTES,
                            row_offset * ROW_BYTES,
                        ),
                    )

        if state_groups:
            first_state_name, first_state_spec = state_groups[0][0]
            state_rows = _exact_rows(
                first_state_spec.real_page_size_bytes,
                f"State layer {first_state_name!r} page size",
            )
            state_slots = _collect_overlay_slots(non_rope_raw_pools, state_rows)

            for group_layers in state_groups:
                for pos, (name, spec) in enumerate(group_layers):
                    req_rows = _exact_rows(
                        spec.real_page_size_bytes, f"State layer {name!r} page size"
                    )
                    if req_rows == state_rows:
                        # Same 0-slot / heterogeneous fallbacks as SWA above
                        # (not hit on standard DSv4.1 configs).
                        while pos >= len(state_slots):
                            overflow = _alloc_pool(req_rows)
                            non_rope_raw_pools.append(overflow)
                            state_slots.append((overflow, req_rows, 0))
                        raw_pool, rows_per_block, row_offset = state_slots[pos]
                    else:
                        overflow = _alloc_pool(req_rows)
                        non_rope_raw_pools.append(overflow)
                        raw_pool, rows_per_block, row_offset = overflow, req_rows, 0

                    kv_caches[name] = raw_pool
                    self._pending_bindings[name] = _PendingLayerBinding(
                        bound_cache=raw_pool,
                        raw_pool=raw_pool,
                        layout=(
                            (num_blocks, spec.block_size, spec.head_size),
                            spec.dtype,
                            rows_per_block * ROW_BYTES,
                            row_offset * ROW_BYTES,
                        ),
                    )

        if kv_cache_config.kv_cache_tensors:
            allocated_bytes_per_block = sum(
                int(t.shape[1]) * ROW_BYTES for t in raw_tensors
            )
            block_stride = kv_cache_config.kv_cache_tensors[0].block_stride
            if allocated_bytes_per_block > block_stride:
                raise ValueError(
                    f"DeepSeek-V4.1 allocated {allocated_bytes_per_block} bytes/block "
                    f"across {len(raw_tensors)} root pools, exceeding vLLM's "
                    f"budgeted block_stride ({block_stride} bytes/block)"
                )

        self._validate_group_disjointness(kv_cache_config)
        self.runner.kv_cache_raw_tensors = raw_tensors
        self.runner._kv_block_zeroer = self
        if raw_tensors:
            synchronize_tensors(raw_tensors)
        if raw_tensors and not self.runner.enforce_eager:
            self.runner._precompile_mamba_state_seed_copies()

        logger.info(
            "DeepSeek-V4.1 KV cache: %d contiguous root pools (%s rows/block) "
            "for %d layers (mla=%d, indexer=%d, swa=%d in %d group(s), "
            "state=%d in %d group(s)), num_blocks=%d",
            len(raw_tensors),
            [int(t.shape[1]) for t in raw_tensors],
            len(kv_caches),
            len(mla_layers),
            len(idx_layers),
            sum(len(g) for g in swa_groups),
            len(swa_groups),
            sum(len(g) for g in state_groups),
            len(state_groups),
            num_blocks,
        )

    def bind_paged_caches(self, forward_context: Mapping[str, Any]) -> None:
        if not self._pending_bindings:
            return
        for name, target in self.runner.shared_kv_cache_layers.items():
            if target in self._pending_bindings and name not in self._pending_bindings:
                self._pending_bindings[name] = self._pending_bindings[target]

        for name, binding in self._pending_bindings.items():
            layer = forward_context.get(name)
            if isinstance(layer, DsV41CacheLayer):
                layer.bind_kv_cache(
                    binding.bound_cache,
                    raw_cache=binding.raw_pool,
                    layout=binding.layout,
                    rope_pool=binding.rope_pool,
                )

    def zero_block_ids(self, block_ids: list[int]) -> None:
        raws = self.runner.kv_cache_raw_tensors
        if not block_ids or not raws:
            return
        split = self.runner._pool_block_split
        num_pool_blocks = int(raws[0].shape[0])
        dst_ids = [
            bid * split + sub
            for bid in block_ids
            if bid > 0
            for sub in range(split)
            if bid * split + sub < num_pool_blocks
        ]
        if not dst_ids:
            return
        if raws[0].device.type == "cpu":
            idx = torch.tensor(dst_ids, dtype=torch.long)
            for raw in raws:
                if int(raw[0].abs().max().item()) != 0:
                    raise RuntimeError(
                        "DSv4.1 KV pool null_block=0 must remain all-zero for "
                        "null-block seed zeroing"
                    )
                raw[idx] = raw[0].clone()
            return
        # Reuse runner's layout-agnostic block-copy program (named after Mamba
        # but valid on any `(num_blocks, ...)` pool list) at precompiled 8 * 4^k
        # bucket sizes: copy all-zero `null_block=0` onto `dst_ids`, padding
        # tail lanes with `0` (`block 0 -> block 0` is a harmless no-op).
        chunk_cap = self.runner._mamba_seed_copy_bucket_limit()
        for offset in range(0, len(dst_ids), chunk_cap):
            padded = self.runner._pad_to_bucket(
                dst_ids[offset : offset + chunk_cap], pad=0
            )
            bucket_len = len(padded)
            src_t = self._zero_src_by_bucket.get(bucket_len)
            if src_t is None:
                src_t = stage_h2d_upload(
                    self.runner, torch.zeros(bucket_len, dtype=torch.int32)
                )
                self._zero_src_by_bucket[bucket_len] = src_t
            dst_t = stage_h2d_upload(
                self.runner, torch.tensor(padded, dtype=torch.int32)
            )
            self.runner._copy_mamba_state_blocks(raws, src_t, dst_t)

    def _validate_group_disjointness(self, kv_cache_config: KVCacheConfig) -> None:
        for group in kv_cache_config.kv_cache_groups:
            intervals_by_pool: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
            for name in group.layer_names:
                if name in self.runner.shared_kv_cache_layers:
                    continue
                binding = self._pending_bindings[name]
                shape, dtype, _, offset_bytes = binding.layout
                page_bytes = shape[1] * shape[2] * dtype.itemsize
                pool_id = id(binding.raw_pool)
                start = offset_bytes
                end = offset_bytes + page_bytes
                for prev_start, prev_end, prev_name in intervals_by_pool[pool_id]:
                    if start < prev_end and prev_start < end:
                        raise ValueError(
                            f"DeepSeek-V4.1 KV overlay collision in group "
                            f"{group.layer_names}: {name!r} [{start}, {end}) "
                            f"overlaps {prev_name!r} [{prev_start}, {prev_end})"
                        )
                intervals_by_pool[pool_id].append((start, end, name))
