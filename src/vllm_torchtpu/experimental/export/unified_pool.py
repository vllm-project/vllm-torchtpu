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
"""Unified hybrid page pool layout and byte-exact pack/unpack helpers.

Packs per-layer recurrent states (conv + SSM states) into physical pages of
the attention KV cache pool so hybrid models export only attention KV state
tensors (leading dimension ``num_blocks``) and share one physical page pool
between attention KV blocks and recurrent state slots.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence

import torch

from vllm_torchtpu.experimental.export import api, tpu_lowering

_MIN_SLICE_ALIGN_BYTES = 4


def _align_up(offset: int, alignment: int) -> int:
    return ((offset + alignment - 1) // alignment) * alignment


@dataclasses.dataclass(frozen=True)
class RecurrentTensorSlice:
    """Byte slice of one recurrent state tensor inside a unified slot."""

    tail_shape: tuple[int, ...]
    dtype: str
    byte_offset: int
    byte_length: int


@dataclasses.dataclass(frozen=True)
class UnifiedHybridPoolLayout:
    """Byte layout mapping recurrent state slots onto attention KV pages.

    One logical page spans block ``b`` across every attention KV cache tensor
    ``kv_0 .. kv_{A-1}`` (total ``kv_block_bytes`` per page). One recurrent
    state slot packs every recurrent layer's tensors with natural alignment
    into ``pages_per_slot = ceil(rec_slot_bytes / kv_block_bytes)`` pages.
    """

    kv_specs: tuple[api.ShapeDtypeStruct, ...]
    kv_layer_block_bytes: tuple[int, ...]
    kv_block_bytes: int
    recurrent_layers: tuple[tuple[RecurrentTensorSlice, ...], ...]
    rec_slot_bytes: int
    pages_per_slot: int
    slot_capacity_bytes: int

    @classmethod
    def from_specs(
        cls,
        kv_specs: Sequence[api.ShapeDtypeStruct],
        recurrent_layer_specs: Sequence[Sequence[api.ShapeDtypeStruct]],
    ) -> UnifiedHybridPoolLayout:
        """Computes the byte layout from per-layer KV and recurrent specs."""
        kv_tuple = tuple(kv_specs)
        if not kv_tuple:
            raise ValueError(
                "unified hybrid pool requires at least one paged KV attention layer"
            )
        if not recurrent_layer_specs:
            raise ValueError(
                "unified hybrid pool requires at least one recurrent layer"
            )

        kv_layer_bytes: list[int] = []
        for spec in kv_tuple:
            if len(spec.shape) < 2:
                raise ValueError(f"KV cache spec must have rank >= 2, got {spec.shape}")
            itemsize = tpu_lowering.torch_dtype(spec.dtype).itemsize
            kv_layer_bytes.append(math.prod(spec.shape[1:]) * itemsize)
        kv_block_bytes = sum(kv_layer_bytes)
        if kv_block_bytes <= 0:
            raise ValueError(f"KV block byte size must be > 0, got {kv_block_bytes}")

        offset = 0
        rec_layers: list[tuple[RecurrentTensorSlice, ...]] = []
        for layer_specs in recurrent_layer_specs:
            layer_slices: list[RecurrentTensorSlice] = []
            for spec in layer_specs:
                if len(spec.shape) < 2:
                    raise ValueError(
                        f"recurrent state spec must have rank >= 2, got {spec.shape}"
                    )
                dt = tpu_lowering.torch_dtype(spec.dtype)
                tail = tuple(spec.shape[1:])
                nbytes = math.prod(tail) * dt.itemsize
                align = max(_MIN_SLICE_ALIGN_BYTES, dt.itemsize)
                offset = _align_up(offset, align)
                layer_slices.append(
                    RecurrentTensorSlice(
                        tail_shape=tail,
                        dtype=tpu_lowering.dtype_name(dt),
                        byte_offset=offset,
                        byte_length=nbytes,
                    )
                )
                offset += nbytes
            rec_layers.append(tuple(layer_slices))

        rec_slot_bytes = offset
        pages_per_slot = max(1, math.ceil(rec_slot_bytes / kv_block_bytes))
        slot_capacity_bytes = pages_per_slot * kv_block_bytes
        return cls(
            kv_specs=kv_tuple,
            kv_layer_block_bytes=tuple(kv_layer_bytes),
            kv_block_bytes=kv_block_bytes,
            recurrent_layers=tuple(rec_layers),
            rec_slot_bytes=rec_slot_bytes,
            pages_per_slot=pages_per_slot,
            slot_capacity_bytes=slot_capacity_bytes,
        )

    def gather_recurrent_states(
        self,
        kv_caches: Sequence[torch.Tensor],
        slot_blocks: torch.Tensor,
    ) -> list[list[torch.Tensor]]:
        """Gathers ``[num_slots, P]`` physical pages and unpacks recurrent states.

        Args:
            kv_caches: Attention KV cache tensors ``[num_blocks, *kv_tail_i]``.
            slot_blocks: Physical block IDs ``[num_slots, P]`` in ``0..num_blocks-1``.

        Returns:
            Per-recurrent-layer list of local state tensors ``[num_slots, *tail]``.
        """
        num_slots = int(slot_blocks.shape[0])
        p = self.pages_per_slot
        flat_blocks = slot_blocks.reshape(-1).to(torch.int64)
        chunks: list[torch.Tensor] = []
        for kv, blk_bytes in zip(kv_caches, self.kv_layer_block_bytes, strict=True):
            gathered = torch.index_select(kv, 0, flat_blocks)
            chunks.append(
                gathered.reshape(num_slots * p, -1)
                .contiguous()
                .view(torch.uint8)
                .reshape(num_slots, p, blk_bytes)
            )
        slot_bytes = torch.cat(chunks, dim=2).reshape(
            num_slots, self.slot_capacity_bytes
        )
        states_by_layer: list[list[torch.Tensor]] = []
        for layer_slices in self.recurrent_layers:
            layer_tensors: list[torch.Tensor] = []
            for sl in layer_slices:
                dt = tpu_lowering.torch_dtype(sl.dtype)
                raw = slot_bytes[:, sl.byte_offset : sl.byte_offset + sl.byte_length]
                layer_tensors.append(
                    raw.contiguous().view(dt).reshape(num_slots, *sl.tail_shape)
                )
            states_by_layer.append(layer_tensors)
        return states_by_layer

    def scatter_recurrent_states(
        self,
        kv_caches: Sequence[torch.Tensor],
        slot_blocks: torch.Tensor,
        recurrent_states: Sequence[Sequence[torch.Tensor]],
    ) -> list[torch.Tensor]:
        """Packs updated recurrent states and scatters them into ``kv_caches``.

        Block 0 is preserved untouched (null/scratch guard): entries with
        ``slot_blocks == 0`` write back block 0's existing contents.
        """
        num_slots = int(slot_blocks.shape[0])
        p = self.pages_per_slot
        device = kv_caches[0].device
        parts: list[torch.Tensor] = []
        cursor = 0
        for layer_slices, layer_tensors in zip(
            self.recurrent_layers, recurrent_states, strict=True
        ):
            for sl, tensor in zip(layer_slices, layer_tensors, strict=True):
                if sl.byte_offset > cursor:
                    parts.append(
                        torch.zeros(
                            (num_slots, sl.byte_offset - cursor),
                            dtype=torch.uint8,
                            device=device,
                        )
                    )
                parts.append(
                    tensor.reshape(num_slots, -1).contiguous().view(torch.uint8)
                )
                cursor = sl.byte_offset + sl.byte_length
        if cursor < self.slot_capacity_bytes:
            parts.append(
                torch.zeros(
                    (num_slots, self.slot_capacity_bytes - cursor),
                    dtype=torch.uint8,
                    device=device,
                )
            )
        slot_bytes = torch.cat(parts, dim=1).reshape(num_slots, p, self.kv_block_bytes)
        kv_chunks = torch.split(slot_bytes, list(self.kv_layer_block_bytes), dim=2)
        flat_blocks = slot_blocks.reshape(-1).to(torch.int64)
        is_null = flat_blocks == 0

        updated_kvs: list[torch.Tensor] = []
        for kv, chunk, kv_spec, blk_bytes in zip(
            kv_caches, kv_chunks, self.kv_specs, self.kv_layer_block_bytes, strict=True
        ):
            kv_dt = tpu_lowering.torch_dtype(kv_spec.dtype)
            kv_tail = kv_spec.shape[1:]
            packed = (
                chunk.reshape(num_slots * p, blk_bytes)
                .contiguous()
                .view(kv_dt)
                .reshape(num_slots * p, *kv_tail)
            )
            mask = is_null.reshape([-1] + [1] * len(kv_tail))
            safe_packed = torch.where(mask, kv[:1], packed)
            updated_kvs.append(kv.index_put((flat_blocks,), safe_packed))
        return updated_kvs
