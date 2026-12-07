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

# Provenance: model-owned copy of
# src/vllm_torchtpu/kernels/deepseek_v4/streamindex_topk/components.py
#   (reference at 33ee547ba947, Qwen3.8 changes through
#   aeba164517e1a742ccf55a15bdac4bfa3e84f8d0).
#   Owned by models/qwen4_exp from this copy on.
"""Static components for reusing StreamIndex's DMA and scoring pipeline."""

from dataclasses import dataclass
from typing import Any, Protocol

import jax

from .config import KVLayout
from .metadata import MetadataRef


class KeyReader(Protocol):
    """Decode a DMA window into keys and per-position scales in VMEM."""

    @property
    def packing(self) -> int: ...

    def validate(self, cache: jax.Array, width: int, layout: KVLayout) -> None: ...

    def read(self, ref: Any, rows: int, width: int) -> tuple[jax.Array, jax.Array]: ...


class IndexSchedule(Protocol):
    """Define visible positions and the scalar-prefetch window per chunk."""

    def validate(self, compression_ratio: int) -> None: ...

    def positions(self, positions: jax.Array) -> jax.Array: ...

    def visible_lengths(self, lengths: jax.Array) -> jax.Array: ...

    def chunk_metadata(self, meta: MetadataRef, chunk_idx: int) -> MetadataRef: ...


@dataclass(frozen=True)
class StreamIndexComponents:
    """Explicit opt-in; omitted components preserve the original kernel path."""

    keys: KeyReader
    schedule: IndexSchedule
    # Score a multi-token query block one token at a time with the exact
    # single-token (decode) expression, sharing one KV stream and one q @ k
    # matmul per block. Each token's scores are then bit-identical to scoring
    # it alone as a one-token sequence, so a request's verify tokens can share
    # its compressed-key stream without changing any top-k selection. Meant
    # for small blocks (speculative verify); the blocked prefill layout is
    # bypassed.
    per_token_scores: bool = False
    # (expansion, stride, offset): each `page_indices` entry stands for
    # `expansion` consecutive kernel pages; kernel page k of a sequence reads
    # physical page entry[k // expansion] * stride + offset + k % expansion.
    # A caller whose pages are runs inside larger storage pages passes the
    # storage table instead of an expanded one, so the scalar-prefetched table
    # is `expansion` times smaller. (1, 1, 0) is the plain table.
    table_expansion: tuple[int, int, int] = (1, 1, 0)
    # With table_expansion and a KV block of whole entries: one DMA per entry
    # (its `expansion` kernel pages are consecutive) instead of one per page.
    coalesce_entries: bool = False
    # HEAD_ALONG_SUBLANE only: DMA just the first `key_lanes` lanes of every
    # storage row (0: the whole row). Keys narrower than their storage row
    # (e.g. 128-dim BF16 index keys in 256-lane pool rows) then move only
    # their real lanes; the lanes past `key_lanes` are never read. A multiple
    # of 128, at least the query width, at most the storage width.
    key_lanes: int = 0
    # With per_token_scores: the same per-token scores from a head-major q
    # block, whole-vreg head sums and a key block read by `keys.read_block`.
    dense_step: bool = False
    # Fetch only the groups of this many kernel pages of a KV block that hold
    # keys of its sequence (one sequence per tile; 0 fetches whole blocks).
    # The skipped keys are masked.
    tail_skip: int = 0
    # HEAD_ALONG_SUBLANE only: starting lane offset (multiple of 128) for
    # reading packed compressed keys from a slice `[key_lane_offset, key_lane_offset + key_lanes)`.
    key_lane_offset: int = 0
