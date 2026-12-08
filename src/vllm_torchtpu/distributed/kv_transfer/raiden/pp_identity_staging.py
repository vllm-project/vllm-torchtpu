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
"""Decode-rank staging pool a PP identity unit registers in place of its stage pool."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import torch

MLA = "mla"
IDX = "idx"
ATTN_SUFFIX = ".self_attn.attn"
INDEXER_SUFFIX = ".self_attn.indexer.k_cache"


def decode_layer_kinds(
    num_layers: int, has_indexer: Callable[[int], bool]
) -> dict[str, str]:
    """Every cache the decode admits, by layer name in its sorted order."""
    kinds: dict[str, str] = {}
    for layer in range(num_layers):
        kinds[f"model.layers.{layer}{ATTN_SUFFIX}"] = MLA
        if has_indexer(layer):
            kinds[f"model.layers.{layer}{INDEXER_SUFFIX}"] = IDX
    return {name: kinds[name] for name in sorted(kinds)}


def glm_decode_layer_kinds(hf_config: Any) -> dict[str, str]:
    """``decode_layer_kinds`` for a GLM/DeepSeek-V3.2 config, MTP layers included."""
    from vllm_torchtpu.platforms.pp_validation import _skips_topk

    layers = int(hf_config.num_hidden_layers) + int(
        getattr(hf_config, "num_nextn_predict_layers", 0) or 0
    )
    return decode_layer_kinds(layers, lambda i: not _skips_topk(hf_config, i))


def _page_shape(tensor: Any) -> tuple[tuple[int, ...], torch.dtype]:
    return tuple(int(d) for d in tensor.shape[1:]), tensor.dtype


def class_page_shapes(
    stage_caches: Mapping[str, Any],
) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    """Page shape and dtype of nope, rope and the indexer in a stage.s caches."""
    shapes: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}
    for name, cache in stage_caches.items():
        parts = (
            {"nope": cache[0], "rope": cache[1]}
            if isinstance(cache, (list, tuple))
            else {"idx": cache}
        )
        for kind, tensor in parts.items():
            got = _page_shape(tensor)
            if shapes.setdefault(kind, got) != got:
                raise ValueError(
                    f"{name} {kind} page {got} differs from {shapes[kind]}"
                )
    if "nope" not in shapes or "rope" not in shapes:
        raise ValueError("the stage holds no MLA cache")
    return shapes


def check_stage_layers(
    stage_caches: Mapping[str, Any], kinds: Mapping[str, str]
) -> None:
    """Every stage cache must be a decode cache of the same kind."""
    for name, cache in stage_caches.items():
        want = kinds.get(name)
        got = MLA if isinstance(cache, (list, tuple)) else IDX
        if want != got:
            raise ValueError(
                f"stage cache {name} ({got}) is not a decode {got} cache"
                f" (decode has {want})"
            )


def staging_block_bytes(
    kinds: Mapping[str, str], shapes: Mapping[str, tuple[tuple[int, ...], torch.dtype]]
) -> int:
    """Bytes of one staging block summed over every decode pool."""

    def page(kind: str) -> int:
        shape, dtype = shapes[kind]
        n = 1
        for dim in shape:
            n *= dim
        return n * torch.empty((), dtype=dtype).element_size()

    total = 0
    for kind in kinds.values():
        total += page("nope") + page("rope") if kind == MLA else page("idx")
    return total


def staging_num_blocks(budget_bytes: int, block_bytes: int) -> int:
    """Blocks a byte budget buys; at least one."""
    blocks = int(budget_bytes) // int(block_bytes)
    if blocks < 1:
        raise ValueError(
            f"staging budget {budget_bytes} B holds no {block_bytes} B block"
        )
    return blocks


def allocate_staging(
    kinds: Mapping[str, str],
    shapes: Mapping[str, tuple[tuple[int, ...], torch.dtype]],
    num_blocks: int,
    device: torch.device | str,
) -> dict[str, Any]:
    """Zeroed staging caches shaped like the decode's ``named_kv_caches``."""
    if "idx" not in shapes and IDX in kinds.values():
        raise ValueError("the decode has indexer caches but no indexer page shape")

    def alloc(kind: str) -> torch.Tensor:
        shape, dtype = shapes[kind]
        return torch.zeros((num_blocks, *shape), dtype=dtype, device=device)

    return {
        name: (alloc("nope"), alloc("rope")) if kind == MLA else alloc("idx")
        for name, kind in kinds.items()
    }


class StagingLeases:
    """Free list of staging blocks leased per request."""

    def __init__(self, num_blocks: int):
        self.num_blocks = int(num_blocks)
        self._free = list(range(self.num_blocks - 1, -1, -1))
        self._held: dict[str, tuple[int, ...]] = {}

    @property
    def free_blocks(self) -> int:
        return len(self._free)

    def get(self, key: str) -> tuple[int, ...] | None:
        return self._held.get(key)

    def acquire(self, key: str, count: int) -> tuple[int, ...] | None:
        """Lease ``count`` blocks to ``key``; None when they do not fit."""
        held = self._held.get(key)
        if held is not None:
            if len(held) != count:
                raise ValueError(
                    f"{key} already leases {len(held)} blocks, not {count}"
                )
            return held
        if count <= 0 or count > len(self._free):
            return None
        blocks = tuple(self._free.pop() for _ in range(count))
        self._held[key] = blocks
        return blocks

    def release(self, key: str) -> None:
        blocks = self._held.pop(key, None)
        if blocks is not None:
            self._free.extend(reversed(blocks))
