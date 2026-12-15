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
"""Torch ops of the ERNIE 5.5 DSA indexer: indexer K-cache append + top-k."""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import torch
from torch.tpu import pallas

from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import streamindex_topk
from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import (
    _resolve_indexer_kv_cache_mode,
    _streamidx_block_sizes,
    indexer_k_append,
)


def build_indexer_topk_op(k_cache_prefix: str, topk: int) -> Callable[..., tuple]:
    """``op(q_bytes, weights, cache, k_packed, seq_lens, page_indices, cu_q_lens,
    distribution) -> (topk_ids, topk_scores)``, both ``[T, topk]``.

    Appends this step's packed K rows to ``cache`` in place, then selects each
    token's ``topk`` highest-scoring request-local positions (causal), -1 /
    -inf in unfilled slots. Scores are returned so the caller can drop
    positions after the fact (the DSA window) and re-rank exactly.
    """

    def _topk_jax(
        q_bytes: jax.Array,  # uint8 view of fp8 q [T, H, D]
        weights: jax.Array,  # [T, H]
        cache_kv: jax.Array,
        k_packed: jax.Array,  # uint8 [T, D + 1]: fp8 k + e8m0 scale
        seq_lens: jax.Array,
        page_indices: jax.Array,
        cu_q_lens: jax.Array,
        distribution: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        writer, kv_layout = _resolve_indexer_kv_cache_mode(cache_kv, k_packed)
        cache_kv = indexer_k_append(
            cache_kv,
            k_packed,
            seq_lens,
            page_indices,
            cu_q_lens,
            writer=writer,
            kv_layout=kv_layout,
        )
        q = jax.lax.bitcast_convert_type(q_bytes, jnp.float8_e4m3fn)
        kv_pages_per_block, queries_per_block = _streamidx_block_sizes(
            q.shape[0], None, None, 0
        )
        ids, scores = streamindex_topk(
            q,
            weights,
            cache_kv,
            seq_lens,
            page_indices,
            cu_q_lens,
            distribution,
            k=topk,
            compression_ratio=1,
            num_kv_pages_per_block=kv_pages_per_block,
            num_queries_per_block=queries_per_block,
            kv_layout=kv_layout,
            return_scores=True,
        )
        # The SparseCore top-k hands scores back as their raw f32 bits.
        if scores.dtype == jnp.int32:
            scores = jax.lax.bitcast_convert_type(scores, jnp.float32)
        return cache_kv, ids, scores

    name = k_cache_prefix.replace(".", "_")
    jax_op = pallas.jax_op(
        f"pallas::ernie55_indexer_topk_{name}", _topk_jax, donate_argnums=(2,)
    )

    def _fake(q_bytes, weights, cache_kv, *args):
        rows = (q_bytes.shape[0], topk)
        return (
            torch.empty_like(cache_kv),
            torch.empty(rows, dtype=torch.int32, device=q_bytes.device),
            torch.empty(rows, dtype=torch.float32, device=q_bytes.device),
        )

    jax_op.register_fake(_fake)

    def op(*args: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        new_cache, ids, scores = jax_op(*args)
        args[2].copy_(new_cache)
        return ids, scores

    return op
