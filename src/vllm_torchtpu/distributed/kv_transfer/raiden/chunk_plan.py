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
"""Chunked Stage-3 pull: one request's KV as N producer registrations.

A producer with chunking on publishes ``stage3_chunk_tokens`` (C) and
``stage3_chunk_count`` (N) next to the request's ``req_id``/``uuid``. Chunk
``k`` covers tokens ``[k*C, min((k+1)*C, num_tokens))`` and is registered on
every producer rank as a standalone request of that many tokens, keyed
``(f"{req_id}.c{k}", (uuid + k) & UUID_MASK)``; the base key is not
registered. The destination pulls each chunk into its own destination
blocks and reports the request once, after every chunk has landed.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from typing import Any

CHUNK_TOKENS_KEY = "stage3_chunk_tokens"
CHUNK_COUNT_KEY = "stage3_chunk_count"
UUID_MASK = (1 << 63) - 1


def chunk_req_id(req_id: str, k: int) -> str:
    return f"{req_id}.c{k}"


def chunk_uuid(uuid: int, k: int) -> int:
    return (int(uuid) + int(k)) & UUID_MASK


def has_chunk_params(params: Mapping[str, Any]) -> bool:
    return CHUNK_TOKENS_KEY in params or CHUNK_COUNT_KEY in params


def validate_chunk_params(
    params: Mapping[str, Any], *, num_tokens: int, block_tokens: int
) -> str | None:
    """Why ``params``' chunk keys are malformed, or None when they are valid
    (or absent)."""
    if not has_chunk_params(params):
        return None
    tokens, count = params.get(CHUNK_TOKENS_KEY), params.get(CHUNK_COUNT_KEY)
    if not all(type(v) is int for v in (tokens, count)):
        return f"{CHUNK_TOKENS_KEY}/{CHUNK_COUNT_KEY} must both be integers"
    if tokens <= 0 or tokens % block_tokens:
        return (
            f"{CHUNK_TOKENS_KEY}={tokens} must be a positive multiple of the "
            f"destination logical block ({block_tokens} tokens)"
        )
    if count < 2 or count != math.ceil(num_tokens / tokens):
        return (
            f"{CHUNK_COUNT_KEY}={count} must be ceil(num_tokens={num_tokens} / "
            f"{tokens}) and at least 2"
        )
    return None


@dataclasses.dataclass(frozen=True)
class Stage3Chunk:
    """One chunk of a request's pull.

    ``block0:block1`` index the destination block list of the pulled suffix
    (the scheduler drops the pages a prefix hit covers), ``skip_tokens`` is
    the chunk-relative prefix clip.
    """

    index: int
    req_id: str
    uuid: int
    tok0: int
    tok1: int
    skip_tokens: int
    block0: int
    block1: int

    @property
    def num_tokens(self) -> int:
        return self.tok1 - self.tok0


def plan_chunks(
    *,
    req_id: str,
    uuid: int,
    num_tokens: int,
    chunk_tokens: int,
    skip_tokens: int,
    block_tokens: int,
) -> tuple[list[Stage3Chunk], list[Stage3Chunk]]:
    """Split a pull into ``(pulled, skipped)`` chunks.

    A chunk wholly inside the ``skip_tokens`` prefix is skipped (the caller
    cancels its registration); the chunk holding the skip boundary is
    clipped chunk-relative.
    """
    if chunk_tokens <= 0 or chunk_tokens % block_tokens:
        raise ValueError(
            f"chunk_tokens={chunk_tokens} not a multiple of {block_tokens}"
        )
    if skip_tokens % block_tokens or not 0 <= skip_tokens < num_tokens:
        raise ValueError(f"skip_tokens={skip_tokens} outside [0, {num_tokens})")
    pulled: list[Stage3Chunk] = []
    skipped: list[Stage3Chunk] = []
    for k in range(math.ceil(num_tokens / chunk_tokens)):
        tok0 = k * chunk_tokens
        tok1 = min(tok0 + chunk_tokens, num_tokens)
        start = max(tok0, skip_tokens)
        chunk = Stage3Chunk(
            index=k,
            req_id=chunk_req_id(req_id, k),
            uuid=chunk_uuid(uuid, k),
            tok0=tok0,
            tok1=tok1,
            skip_tokens=start - tok0,
            block0=(start - skip_tokens) // block_tokens,
            block1=math.ceil((tok1 - skip_tokens) / block_tokens),
        )
        (skipped if tok1 <= skip_tokens else pulled).append(chunk)
    return pulled, skipped
