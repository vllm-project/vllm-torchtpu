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
"""Persistent 2-slot HBM gathered-KV pool for folded PP4 middle stages."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

import vllm_torchtpu.envs as envs  # experimental-env-read: GKV sharing toggle
from vllm_torchtpu.kernels.mla.kv_cache_utils import KVCacheType
from vllm_torchtpu.layers.adapter.attention import PallasMLAttentionBackend
from vllm_torchtpu.models.glm_loop.experimental.adapter.mla_common import (
    GkvSlotHandle,
)
from vllm_torchtpu.models.glm_loop.experimental.ops.gkv_slots import GATHERED_KV_SLOTS

# Each token's gathered KV stores 512B NoPE + 128B unpacked RoPE per top-k
# entry plus one int32 valid-length entry.
_GKV_BYTES_PER_TOPK_ENTRY = 640
_GKV_LENS_BYTES_PER_TOKEN = 4


class GlmLoopPP4GkvPool:
    """Owns persistent ping-pong gathered-KV HBM slots on PP1/PP2 middle stages.

    Allocates ``depth`` (1 or 2) disjoint ``GkvSlotHandle`` buffers after KV
    cache sizing, prebuilds the slot-export / slot-prefix Pallas ops eagerly
    outside ``torch.compile``, and hands out alternating slots across
    consecutive Phase-0 visits.
    """

    def __init__(
        self,
        *,
        source_mlas: Sequence[Any],
        target_mlas: Sequence[tuple[int, Any]],
        index_topk: int,
        enabled: bool = True,
    ) -> None:
        self._source_mlas: tuple[Any, ...] = tuple(source_mlas)
        self._target_mlas: tuple[tuple[int, Any], ...] = tuple(target_mlas)
        self._index_topk = int(index_topk)
        self._enabled = bool(enabled)
        self._slots: tuple[GkvSlotHandle, ...] = ()
        self._ops_spec: tuple[int, int] | None = None
        self._num_chunk_slots: int = 0
        self._chunk_cap: int = 0
        self._max_tokens: int = 0
        self._seq: int = 0

    @property
    def num_source_layers(self) -> int:
        return len(self._source_mlas)

    @property
    def slots(self) -> tuple[GkvSlotHandle, ...]:
        return self._slots

    @property
    def enabled(self) -> bool:
        return self._enabled and bool(
            envs.TPU_GLM_LOOP_SHARE_GATHER_KV  # experimental-env-read: GKV toggle
        )

    def reserve_bytes(
        self,
        *,
        max_tokens: int,
        depth: int,
        block_size: int,
        head_size: int,
        cache_dtype: str,
    ) -> int:
        """Exact HBM bytes reserved for ``depth`` persistent ping-pong slots."""
        if not (self.enabled and self._source_mlas and depth > 0 and max_tokens > 0):
            return 0
        if not PallasMLAttentionBackend.use_unified_sparse_kv_cache(
            block_size, head_size, cache_dtype
        ):
            return 0
        per_layer_bytes = max_tokens * (
            self._index_topk * _GKV_BYTES_PER_TOPK_ENTRY + _GKV_LENS_BYTES_PER_TOKEN
        )
        return depth * len(self._source_mlas) * per_layer_bytes

    def geometry(
        self, max_tokens: int
    ) -> tuple[int, int, int, int, torch.dtype] | None:
        """Return ``(num_layers, num_chunks, chunk_cap, topk, cache_dtype)`` or None."""
        if not (self.enabled and self._source_mlas):
            return None
        topk = self._index_topk
        if max_tokens <= 0 or topk % (GATHERED_KV_SLOTS * 4) != 0:
            return None
        cache_dtype: torch.dtype | None = None
        for mla in self._source_mlas:
            specs = getattr(mla, "mla_kv_spec", None)
            if (
                not specs
                or len(specs) != 1
                or specs[0].cache_type is not KVCacheType.UNIFIED
            ):
                return None
            if cache_dtype is None:
                cache_dtype = specs[0].torch_dtype
            elif specs[0].torch_dtype != cache_dtype:
                return None
        assert cache_dtype is not None
        if max_tokens >= 128 and max_tokens % GATHERED_KV_SLOTS == 0:
            num_chunks = GATHERED_KV_SLOTS
            chunk_cap = max_tokens // GATHERED_KV_SLOTS
        else:
            num_chunks = 1
            chunk_cap = max_tokens
        return len(self._source_mlas), num_chunks, chunk_cap, topk, cache_dtype

    def _ensure_slot_ops(self, num_chunks: int, chunk_cap: int) -> None:
        """Pre-build Cycle-0 export and Cycle-1 prefix slot ops outside compile."""
        spec = (num_chunks, chunk_cap)
        if self._ops_spec == spec:
            return
        for idx, mla in enumerate(self._source_mlas):
            prebuild = getattr(mla, "prebuild_slot_export_op", None)
            if callable(prebuild):
                prebuild(num_slot_chunks=num_chunks, layer_idx=idx, chunk_cap=chunk_cap)
        for idx, mla in self._target_mlas:
            prebuild = getattr(mla, "prebuild_slot_prefix_op", None)
            if callable(prebuild):
                prebuild(num_slot_chunks=num_chunks, layer_idx=idx, chunk_cap=chunk_cap)
        self._ops_spec = spec

    def allocate(self, max_tokens: int, num_slots: int, device: torch.device) -> int:
        """Allocate ``num_slots`` persistent ping-pong slots and arm layer ops."""
        if num_slots <= 0:
            self.release()
            return 0
        if (
            self._slots
            and len(self._slots) == num_slots
            and self._max_tokens == max_tokens
        ):
            return sum(
                t.numel() * t.element_size()
                for slot in self._slots
                for t in slot.to_flat()
            )
        geom = self.geometry(max_tokens)
        if geom is None:
            self.release()
            return 0
        num_layers, num_chunks, chunk_cap, topk, cache_dtype = geom
        self._ensure_slot_ops(num_chunks, chunk_cap)
        rows = num_layers * chunk_cap
        slots: list[GkvSlotHandle] = []
        for _ in range(num_slots):
            nope_bufs = tuple(
                torch.empty((rows, topk, 128), dtype=cache_dtype, device=device)
                for _ in range(num_chunks)
            )
            rope_bufs = tuple(
                torch.empty((rows, topk // 4, 128), dtype=cache_dtype, device=device)
                for _ in range(num_chunks)
            )
            lens_buf = torch.empty(
                (num_layers, max_tokens), dtype=torch.int32, device=device
            )
            slots.append(
                GkvSlotHandle(
                    nope_chunks=nope_bufs,
                    rope_chunks=rope_bufs,
                    kv_lens=lens_buf,
                    chunk_cap=chunk_cap,
                )
            )
        self._slots = tuple(slots)
        self._num_chunk_slots = num_chunks
        self._chunk_cap = chunk_cap
        self._max_tokens = max_tokens
        self._seq = 0
        return sum(
            t.numel() * t.element_size() for slot in self._slots for t in slot.to_flat()
        )

    def get(self, slot_idx: int | None) -> GkvSlotHandle | None:
        if slot_idx is None or not self._slots:
            return None
        return self._slots[slot_idx % len(self._slots)]

    def next_slot(self) -> tuple[int | None, GkvSlotHandle | None]:
        """Strictly alternate slots across consecutive Phase-0 visits."""
        if not self._slots:
            return None, None
        slot_idx = self._seq % len(self._slots)
        self._seq += 1
        return slot_idx, self._slots[slot_idx]

    def reset_sequence(self) -> None:
        self._seq = 0

    def release(self) -> None:
        self._slots = ()
        self._num_chunk_slots = 0
        self._chunk_cap = 0
        self._max_tokens = 0
        self._seq = 0
