# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""TorchTPU custom-op bridges for the DeepSeek-V4.1 packed FP8 indexer."""

import dataclasses
from typing import Any, Protocol

import jax
import jax.numpy as jnp
import torch

from ..kernels.index_selection.fp8.cache import (
    PAGE_RECORDS,
    PAGE_ROWS,
    PackedFP8Layout,
    quantize_index_rows,
    read_fp8_records,
    write_fp8_records,
)
from .index_candidates import (
    can_gather_candidate_keys,
    prepare_candidate_keys,
    select_from_prepared_candidates,
    select_indices_and_blocks,
    should_skip_candidates,
    sparsecore_gather_tpu_info,
)

_ops: dict[str, Any] = {}


class IndexerKeyCache(Protocol):
    """K-cache handle identifying the layer group for stage-cache scoping."""

    prefix: str


class PackedFP8IndexCacheView(Protocol):
    """Minimal packed FP8 index-K cache interface required by the adapter."""

    banks: tuple[torch.Tensor, ...]
    layout: PackedFP8Layout

    def layout_args(self) -> tuple[int, ...]: ...


@dataclasses.dataclass(frozen=True)
class PackedFP8IndexCacheRows:
    """Standalone view over one or two int32[rows, 128] packed FP8 index banks."""

    banks: tuple[torch.Tensor, ...]
    layout: PackedFP8Layout

    def layout_args(self) -> tuple[int, ...]:
        return (
            self.layout.pages,
            self.layout.page_stride,
            self.layout.page_offset,
            self.layout.page_size,
        )

    def write(
        self, records: torch.Tensor, keys: torch.Tensor, after: torch.Tensor
    ) -> None:
        updated = _ops["write"](
            self.banks, records.int(), keys, after, self.layout_args()
        )
        for bank, new_bank in zip(self.banks, updated, strict=True):
            bank.copy_(new_bank)

    def read(self, records: torch.Tensor) -> torch.Tensor:
        return _ops["read"](self.banks, records.int(), self.layout_args())


class SparseMQAIndexer(torch.nn.Module):
    """Score full or candidate context after the model writes the K cache."""

    def __init__(
        self,
        k_cache: IndexerKeyCache,
        topk_tokens: int,
        candidate_blocks: torch.Tensor | None,
        candidate_block_size: int,
        *,
        candidate_source_layer: int | None,
        candidate_write: bool = False,
    ) -> None:
        super().__init__()
        if not isinstance(k_cache.prefix, str) or not k_cache.prefix:
            raise ValueError("k_cache.prefix must be a non-empty string")
        self.k_cache = k_cache
        self.topk_tokens = topk_tokens
        self.candidate_blocks = candidate_blocks
        self.candidate_block_size = candidate_block_size
        self.candidate_source_layer = candidate_source_layer
        self.candidate_write = candidate_write
        # Resolve hardware SparseCore availability once at module init so
        # forward() stays free of JAX backend probes under fullgraph compile.
        self._gather_tpu_info = sparsecore_gather_tpu_info()

    def forward(
        self,
        q: torch.Tensor,
        weights: torch.Tensor,
        cache: PackedFP8IndexCacheView,
        page_table: torch.Tensor,
        lengths: torch.Tensor,
        requests: torch.Tensor,
        *,
        candidates: torch.Tensor,
        batch_max: torch.Tensor,
        unordered: bool,
        score_width: int,
        stage_cache: dict[Any, Any] | None,
        query_start_loc: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rows follow ascending request IDs; any padding follows the last request."""
        topk = self.topk_tokens
        block_size = max(1, self.candidate_block_size)
        sparse_logits = self.candidate_blocks is not None and not self.candidate_write
        if (
            sparse_logits
            and stage_cache is not None
            and q.shape[0] > 0
            and candidates.shape[1] > 0
            and self._gather_tpu_info is not None
            and can_gather_candidate_keys(
                block_size,
                candidates.shape[1],
                score_width,
                cache.layout.page_size,
                tuple(bank.shape[0] for bank in cache.banks),
                q.shape[0],
                table_columns=page_table.shape[1],
                heads=q.shape[1],
                dim=q.shape[2],
                q_itemsize=q.element_size(),
                tpu_info=self._gather_tpu_info,
            )
        ):
            assert self.candidate_source_layer is not None
            prefix = self.k_cache.prefix
            key = (
                "packed_fp8_candidate_keys",
                prefix,
                stage_cache.get(("candidate_index_version", prefix), 0),
                self.candidate_source_layer,
                stage_cache.get(
                    ("candidate_publication", self.candidate_source_layer), 0
                ),
                # This cache lives within one batch. Hashing its symbolic row count
                # would force Dynamo to specialize the dynamic token dimension.
                candidates.shape[1],
                block_size,
                score_width,
                topk,
                cache.layout,
            )
            gathered_candidates = stage_cache.get(key)
            if gathered_candidates is None:
                gathered_candidates = _ops["prepare_candidates"](
                    cache.banks,
                    page_table.int(),
                    candidates.int(),
                    requests.int(),
                    batch_max.reshape(1).int(),
                    cache.layout_args(),
                    block_size,
                    score_width,
                    topk,
                )
                stage_cache[key] = gathered_candidates
            selected = _ops["select_prepared"](
                q,
                weights,
                lengths.flatten().int(),
                batch_max.reshape(1).int(),
                gathered_candidates,
                topk,
                block_size,
                unordered,
                score_width,
            )
            return selected, candidates
        if query_start_loc is None:
            # Padding requests (-1) trail the batch and count as the last request.
            last = page_table.shape[0] - 1
            owners = torch.where(requests >= 0, requests.clamp(max=last), last)
            bounds = torch.arange(last + 2, device=requests.device, dtype=owners.dtype)
            query_start_loc = (owners[:, None] < bounds).sum(0)
        selected, published = _ops["select"](
            q,
            cache.banks,
            page_table.int(),
            weights,
            lengths.flatten().int(),
            candidates.int(),
            requests.int(),
            batch_max.reshape(1).int(),
            query_start_loc.int(),
            cache.layout_args(),
            topk,
            block_size,
            self.candidate_write,
            sparse_logits,
            unordered,
            score_width,
        )
        return selected, published


def quantize_query(
    q: torch.Tensor,
    cos_sin: torch.Tensor,
    weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE with per-token cos_sin and FP8 quantization to indexer Q."""
    return _ops["quantize_query"](q, cos_sin, weights)


def register_indexer_ops() -> None:
    """Register once during model construction, before tracing forward."""
    if _ops:
        return

    def fake_query(q, cos_sin, weights):
        return torch.empty_like(q, dtype=torch.float8_e4m3fn), torch.empty_like(
            weights, dtype=torch.float32
        )

    def fake_write(banks, records, keys, after, layout):
        return tuple(torch.empty_like(bank) for bank in banks)

    def fake_read(banks, records, layout):
        return banks[0].new_empty((*records.shape, PAGE_RECORDS), dtype=torch.bfloat16)

    def fake_select(
        q,
        banks,
        page_table,
        weights,
        lengths,
        candidates,
        requests,
        batch_max,
        query_start_loc,
        layout_args,
        topk,
        block_size,
        candidate_write,
        sparse_logits,
        unordered,
        score_width,
    ):
        return q.new_empty(
            (q.shape[0], min(topk, score_width)), dtype=torch.int32
        ), torch.empty_like(candidates)

    def fake_prepare(
        banks, page_table, candidates, requests, batch_max, layout, block, width, topk
    ):
        tokens, count = candidates.shape
        key_pages = (2 * count * block + PAGE_RECORDS - 1) // PAGE_RECORDS
        return (
            banks[0].new_empty((tokens * key_pages * PAGE_ROWS, 128)),
            candidates.new_empty(candidates.shape),
            requests.new_empty((tokens + 1,)),
            requests.new_empty((tokens,), dtype=torch.bool),
            requests.new_empty((tokens, 2), dtype=torch.int32),
        )

    def fake_prepared(
        q,
        weights,
        lengths,
        batch_max,
        gathered_candidates,
        topk,
        candidate_block_size,
        unordered,
        context_width,
    ):
        return q.new_empty((q.shape[0], min(topk, context_width)), dtype=torch.int32)

    from torch_tpu._internal import pallas

    from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
        get_pallas_op_mesh,
        has_vllm_model_wrapper_context,
    )

    definitions = (
        ("quantize_query", _quantize_query, fake_query, ()),
        ("write", _write_index_k, fake_write, (0,)),
        ("read", _read_index_k, fake_read, ()),
        ("select", select_indices_and_blocks, fake_select, ()),
        ("prepare_candidates", _prepare_candidates, fake_prepare, ()),
        ("select_prepared", select_from_prepared_candidates, fake_prepared, ()),
    )
    mesh = get_pallas_op_mesh() if has_vllm_model_wrapper_context() else None
    registered = {}
    for name, function, fake, donate in definitions:
        op = pallas.jax_op(
            f"pallas::deepseek_v41_packed_fp8_{name}",
            function,
            donate_argnums=donate,
            mesh=mesh,
        )
        op.register_fake(fake)
        registered[name] = op
    _ops.update(registered)


def _quantize_query(
    q: jax.Array,
    cos_sin: jax.Array,
    weights: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    from vllm_torchtpu.kernels.deepseek_v4.rope import rope

    rotated = rope(q, cos_sin)
    values, scales, _ = quantize_index_rows(rotated)
    return values, weights.astype(jnp.float32) * scales


def _write_index_k(
    banks: tuple[jax.Array, ...],
    records: jax.Array,
    keys: jax.Array,
    after: jax.Array,
    layout: tuple[int, ...],
) -> tuple[jax.Array, ...]:
    # Order the donated in-place write strictly after the producer of `after`
    # finishes reading `banks`, preventing XLA from dropping the unused `after`
    # dependency and either copying the bank or overwriting live slots early.
    banks, _ = jax.lax.optimization_barrier((banks, after))
    return write_fp8_records(banks, records, keys, PackedFP8Layout(*layout))


def _prepare_candidates(
    banks: tuple[jax.Array, ...],
    page_table: jax.Array,
    candidates: jax.Array,
    requests: jax.Array,
    batch_max: jax.Array,
    layout: tuple[int, ...],
    block: int,
    width: int,
    topk: int,
) -> tuple[jax.Array, ...]:
    skip = should_skip_candidates(batch_max, width, topk)
    return prepare_candidate_keys(
        banks, page_table, candidates, requests, layout, block, width, skip=skip
    )


def _read_index_k(
    banks: tuple[jax.Array, ...],
    records: jax.Array,
    layout: tuple[int, ...],
) -> jax.Array:
    return read_fp8_records(banks, records, PackedFP8Layout(*layout))
