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
"""Per-step attention metadata that Qwen4Exp layers read."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

from vllm.forward_context import get_forward_context, is_forward_context_available

if TYPE_CHECKING:
    import torch

# Suffix of the forward-context ``attn_metadata`` key under which a producer
# publishes a QSA layer's compact caches; see ``qsa_compact_cache_key``.
_QSA_COMPACT_CACHE_SUFFIX = ".qsa_compact_cache"


class StepAttnMetadata(Protocol):
    """Attention metadata fields that Qwen4Exp reads for one step."""

    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor
    block_tables: torch.Tensor
    request_distribution: torch.Tensor
    # int32 [num_reqs] raw-key ring slot of each request; None without sparse QSA.
    qsa_raw_ring_indices: torch.Tensor | None


@dataclass(frozen=True)
class QsaCompactCache:
    """One QSA layer's compact indexer caches for one step.

    When published under ``qsa_compact_cache_key(prefix)`` in the forward
    context's ``attn_metadata`` dict, overrides the runner-bound
    ``indexer.index_pool``/``indexer.raw_ring`` and
    ``metadata.qsa_raw_ring_indices`` for that step. Once the main KV pool is
    bound, runner-bound side caches are required if no override is published;
    only unbound profiling/warmup forwards run without side caches.

    Attributes:
        index_pool: bfloat16 ``[num_index_pages, blocks_per_page // 2, 2,
            index_head_dim]`` compressed indexer keys, updated in place.
        raw_ring: bfloat16 ``[num_ring_slots, ring_size, index_head_dim]``
            recent raw indexer keys, updated in place. ``ring_size`` must be a
            multiple of ``compress_ratio`` that covers the open block plus the
            speculative tokens of a step.
        raw_ring_indices: int ``[max_num_seqs]`` ring slot of each request
            row, stable for the request's lifetime.
        index_block_tables: Optional int index page tables. ``None`` reuses
            the main attention block tables, which requires one index page
            per main page.
        prefill_group_size: Optional static per-step override of the layer's
            tokamax ``prefill_group_size`` (>= 1), e.g. 1 on decode-only steps
            and a larger group on prefill or verify steps. ``None`` keeps the
            layer default.
    """

    index_pool: torch.Tensor
    raw_ring: torch.Tensor
    raw_ring_indices: torch.Tensor
    index_block_tables: torch.Tensor | None = None
    prefill_group_size: int | None = None


def qsa_compact_cache_key(prefix: str) -> str:
    """``attn_metadata`` key of the compact caches of QSA layer ``prefix``."""
    return prefix + _QSA_COMPACT_CACHE_SUFFIX


def read_qsa_compact_cache(prefix: str) -> QsaCompactCache | None:
    """Returns the compact caches published for ``prefix`` this step, if any."""
    if not is_forward_context_available():
        return None
    attn_metadata = get_forward_context().attn_metadata
    if not isinstance(attn_metadata, dict):
        return None
    entry = cast("dict[str, object]", attn_metadata).get(qsa_compact_cache_key(prefix))
    return entry if isinstance(entry, QsaCompactCache) else None


def read_num_valid_tokens(layer_name: str) -> torch.Tensor | None:
    """Returns the step's real token count as a 1-element int32 tensor.

    The runner fills padded request slots with the last query_start_loc
    entry, so that entry counts the real tokens. This keeps the count a
    forward input instead of the process-global token_padding state.
    """
    if not is_forward_context_available():
        return None
    attn_metadata = get_forward_context().attn_metadata
    if not isinstance(attn_metadata, dict) or layer_name not in attn_metadata:
        return None
    metadata = cast("dict[str, StepAttnMetadata]", attn_metadata)[layer_name]
    return metadata.query_start_loc[-1:]
