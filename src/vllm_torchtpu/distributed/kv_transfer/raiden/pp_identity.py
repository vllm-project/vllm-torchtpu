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
"""Decode-rank pages built from PP x DCP stage pages for identity emulation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from .tags import TAG_DSA_IDX, TAG_MLA_NOPE, TAG_MLA_ROPE, class_tag


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def local_token_count(num_tokens: int, interleave: int, dcp: int, rank: int) -> int:
    """Tokens of a ``num_tokens`` request that DCP rank ``rank`` holds."""
    chunks = _cdiv(num_tokens, interleave)
    if rank >= chunks:
        return 0
    count = ((chunks - 1 - rank) // dcp + 1) * interleave
    if (chunks - 1) % dcp == rank:
        count -= chunks * interleave - num_tokens
    return count


def request_pages(num_tokens: int, page_tokens: int, dcp: int) -> int:
    """Pages per rank of a request: one per ``page_tokens * dcp`` scheduler block."""
    return _cdiv(num_tokens, page_tokens * dcp)


def decode_rank_token_map(
    num_tokens: int,
    *,
    interleave: int,
    src_dcp: int,
    src_rank: int,
    dst_dcp: int,
    dst_rank: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(decode-rank, stage-rank) local positions of every token of ``dst_rank``."""
    if num_tokens <= 0 or interleave <= 0:
        raise ValueError("num_tokens and interleave must be positive")
    if src_dcp <= 0 or dst_dcp <= 0 or dst_dcp % src_dcp:
        raise ValueError(f"dst_dcp {dst_dcp} must be a multiple of src_dcp {src_dcp}")
    if not 0 <= dst_rank < dst_dcp or dst_rank % src_dcp != src_rank:
        raise ValueError(
            f"decode rank {dst_rank} of {dst_dcp} is not held by stage rank "
            f"{src_rank} of {src_dcp}"
        )
    count = local_token_count(num_tokens, interleave, dst_dcp, dst_rank)
    dst_pos = torch.arange(count, dtype=torch.int64)
    tokens = (dst_pos // interleave * dst_dcp + dst_rank) * interleave
    tokens = tokens + dst_pos % interleave
    src_pos = tokens // (interleave * src_dcp) * interleave + tokens % interleave
    return dst_pos, src_pos


def _token_layout(tag: str, page_shape: Sequence[int], page_tokens: int) -> str:
    """How a page's elements map to tokens: ``rows`` or ``lanes``."""
    cls = class_tag(tag)
    if cls in (TAG_MLA_NOPE, TAG_MLA_ROPE) and len(page_shape) == 2:
        rows, words = page_shape
        if rows <= 0 or page_tokens % rows or words % (page_tokens // rows):
            raise ValueError(
                f"{tag} page {tuple(page_shape)} does not hold {page_tokens} "
                "whole tokens"
            )
        return "rows"
    if cls == TAG_DSA_IDX and len(page_shape) == 3 and page_shape[-1] == page_tokens:
        return "lanes"
    raise ValueError(
        f"no decode-rank page layout for {tag} page {tuple(page_shape)} at "
        f"{page_tokens} tokens per page"
    )


def pages_to_tokens(pages: torch.Tensor, tag: str, page_tokens: int) -> torch.Tensor:
    """[pages, *page] -> [pages * page_tokens, token_elems], one row per slot."""
    page_shape = tuple(pages.shape[1:])
    if _token_layout(tag, page_shape, page_tokens) == "rows":
        return pages.reshape(pages.shape[0] * page_tokens, -1)
    moved = pages.movedim(-1, 1)
    return moved.reshape(pages.shape[0] * page_tokens, -1)


def tokens_to_pages(
    tokens: torch.Tensor, tag: str, page_tokens: int, page_shape: Sequence[int]
) -> torch.Tensor:
    """Inverse of ``pages_to_tokens``."""
    page_shape = tuple(int(dim) for dim in page_shape)
    num_pages = tokens.shape[0] // page_tokens
    if _token_layout(tag, page_shape, page_tokens) == "rows":
        return tokens.reshape(num_pages, *page_shape)
    lanes = tokens.reshape(num_pages, page_tokens, *page_shape[:-1])
    return lanes.movedim(1, -1).contiguous()


def build_decode_rank_pages(
    src_pages: torch.Tensor,
    *,
    tag: str,
    num_tokens: int,
    page_tokens: int,
    interleave: int,
    src_dcp: int,
    src_rank: int,
    dst_dcp: int,
    dst_rank: int,
    fill: int = 0,
) -> torch.Tensor:
    """One layer's request pages of decode rank ``dst_rank``, padded with ``fill``."""
    num_src = request_pages(num_tokens, page_tokens, src_dcp)
    if src_pages.shape[0] != num_src:
        raise ValueError(
            f"{tag}: expected {num_src} source pages for {num_tokens} tokens, "
            f"got {src_pages.shape[0]}"
        )
    dst_pos, src_pos = decode_rank_token_map(
        num_tokens,
        interleave=interleave,
        src_dcp=src_dcp,
        src_rank=src_rank,
        dst_dcp=dst_dcp,
        dst_rank=dst_rank,
    )
    src_tokens = pages_to_tokens(src_pages, tag, page_tokens)
    num_dst = request_pages(num_tokens, page_tokens, dst_dcp)
    dst_tokens = torch.full(
        (num_dst * page_tokens, src_tokens.shape[1]),
        fill,
        dtype=src_tokens.dtype,
        device=src_tokens.device,
    )
    dst_tokens[dst_pos.to(src_tokens.device)] = src_tokens.index_select(
        0, src_pos.to(src_tokens.device)
    )
    return tokens_to_pages(dst_tokens, tag, page_tokens, src_pages.shape[1:])


def build_decode_rank_layers(
    stage_layers: Mapping[str, Any],
    *,
    num_tokens: int,
    page_tokens: int,
    interleave: int,
    src_dcp: int,
    src_rank: int,
    dst_dcp: int,
    dst_rank: int,
    fill: int = 0,
) -> dict[str, Any]:
    """``build_decode_rank_pages`` over each layer's (nope, rope) or indexer cache."""
    kwargs = dict(
        num_tokens=num_tokens,
        page_tokens=page_tokens,
        interleave=interleave,
        src_dcp=src_dcp,
        src_rank=src_rank,
        dst_dcp=dst_dcp,
        dst_rank=dst_rank,
        fill=fill,
    )
    out: dict[str, Any] = {}
    for name, cache in stage_layers.items():
        if isinstance(cache, (list, tuple)):
            nope, rope = cache
            out[name] = (
                build_decode_rank_pages(nope, tag=TAG_MLA_NOPE, **kwargs),
                build_decode_rank_pages(rope, tag=TAG_MLA_ROPE, **kwargs),
            )
        else:
            out[name] = build_decode_rank_pages(cache, tag=TAG_DSA_IDX, **kwargs)
    return out


def merge_stage_layers(stages: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """All stages' layers in the decode manifest's order (sorted layer name)."""
    merged: dict[str, Any] = {}
    for layers in stages:
        for name, cache in layers.items():
            if name in merged:
                raise ValueError(f"layer {name} is held by two stages")
            merged[name] = cache
    return {name: merged[name] for name in sorted(merged)}


def emulated_unit(stage: int, stage_dcp_rank: int, stage_dcp: int) -> int:
    """The decode rank (and transfer unit) a stage DCP rank stands in for."""
    return stage * stage_dcp + stage_dcp_rank
