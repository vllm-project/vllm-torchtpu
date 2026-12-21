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
"""Segment-loop paged attention: the first, slow XLA path of
``ops/attention.py`` (one ``while`` step per few segments), kept as a
JAX-level oracle for the vectorized implementation."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from vllm_torchtpu.layers.core.mamba_utils import (
    clip_query_start_loc,
    token_sequence_ids,
)
from vllm_torchtpu.models.inkling2_mini.kernels.rel_sink_attention import (
    cache_tokens,
    cache_view,
    view_of_tokens,
)


def segment_loop_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    rel_states: jax.Array,
    rel_proj: jax.Array,
    sink: jax.Array,
    kv_cache: jax.Array,
    block_tables: jax.Array,
    seq_lens: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    *,
    sm_scale: float,
    sliding_window: int | None,
) -> tuple[jax.Array, jax.Array]:
    """Same contract as ``ops.attention.rel_sink_paged_attention``."""
    num_tokens, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    num_pages, page_size, _, packing, padded_dim = kv_cache.shape
    # By token: [pages, page_size, 2 * Hkv, D], head h's K and V at 2h, 2h + 1.
    kv_tokens = cache_tokens(cache_view(kv_cache, num_kv_heads))
    stride = kv_tokens.shape[0] // num_pages
    max_num_seqs = seq_lens.shape[0]
    pages_per_seq = block_tables.shape[0] // max_num_seqs
    rel_extent = rel_proj.shape[1]
    group = num_q_heads // num_kv_heads

    _, qsl, query_lens = clip_query_start_loc(query_start_loc, request_distribution)
    total_tokens = jnp.minimum(qsl[-1], num_tokens)
    token = jnp.arange(num_tokens, dtype=jnp.int32)
    sequence_ids = token_sequence_ids(qsl, num_tokens, max_num_seqs)
    positions = (seq_lens - query_lens)[sequence_ids] + token - qsl[sequence_ids]

    def page_of(seq: jax.Array, logical_page: jax.Array) -> jax.Array:
        logical_page = jnp.clip(logical_page, 0, pages_per_seq - 1)
        page = block_tables[seq * pages_per_seq + logical_page]
        return jnp.clip(page, 0, num_pages - 1)

    write_page = jnp.where(
        token < total_tokens, page_of(sequence_ids, positions // page_size), num_pages
    )
    rows = jnp.stack([k, v], axis=2).reshape(num_tokens, 2 * num_kv_heads, head_dim)
    kv_tokens = kv_tokens.at[write_page * stride, positions % page_size].set(
        jnp.pad(rows, ((0, 0), (0, 0), (0, padded_dim - head_dim))), mode="drop"
    )
    # A request's last group holds zeros past its tokens.
    last = token + 1 == qsl[sequence_ids + 1]
    for j in range(1, packing):
        tail = positions % page_size + j
        kv_tokens = kv_tokens.at[
            jnp.where(
                last & (positions % packing + j < packing),
                write_page * stride,
                num_pages * stride,
            ),
            tail,
        ].set(0, mode="drop")

    chunk = max(1, min(128, num_tokens // max_num_seqs))
    num_segments = -(-num_tokens // chunk) + max_num_seqs
    if sliding_window is None:
        window_pages = pages_per_seq
    else:
        span = sliding_window + chunk - 1
        window_pages = min(pages_per_seq, -(-(span + page_size - 1) // page_size))
    num_keys = window_pages * page_size

    is_start = (token < total_tokens) & (
        (token % chunk == 0) | (token == qsl[sequence_ids])
    )
    segment = jnp.cumsum(is_start.astype(jnp.int32)) - 1
    seg_count = segment[-1] + 1
    seg_start = (
        jnp.full((num_segments,), num_tokens, jnp.int32)
        .at[jnp.where(is_start, segment, num_segments)]
        .set(token, mode="drop")
    )
    seg_end = jnp.minimum(jnp.append(seg_start[1:], num_tokens), total_tokens)
    seg_len = jnp.maximum(seg_end - seg_start, 0)
    row = jnp.arange(chunk, dtype=jnp.int32)

    def attend_segment(start: jax.Array, length: jax.Array):
        first_token = jnp.minimum(start, num_tokens - 1)
        seq = sequence_ids[first_token]
        tokens = jnp.minimum(start + row, num_tokens - 1)
        live = row < length
        q_pos = positions[first_token] + row
        if sliding_window is None:
            first_page = jnp.int32(0)
        else:
            first_page = jnp.maximum(q_pos[0] - sliding_window + 1, 0) // page_size
        pages = page_of(seq, first_page + jnp.arange(window_pages, dtype=jnp.int32))
        kv = kv_tokens[pages * stride].reshape(num_keys, num_kv_heads, 2, padded_dim)
        kv = kv[..., :head_dim]
        dist = q_pos[:, None] - (first_page * page_size + jnp.arange(num_keys))
        allowed = live[:, None] & (dist >= 0)
        if sliding_window is not None:
            allowed &= dist < sliding_window
        qg = q[tokens].reshape(chunk, num_kv_heads, group, head_dim)
        logits = jnp.einsum(
            "cngd,knd->cngk", qg, kv[:, :, 0], preferred_element_type=jnp.float32
        ).reshape(chunk, num_q_heads, num_keys)
        rel_logits = jnp.einsum(
            "chr,re->che",
            rel_states[tokens].astype(jnp.float32),
            rel_proj.astype(jnp.float32),
            precision=jax.lax.Precision.HIGHEST,
        )
        bias = jnp.take_along_axis(
            rel_logits, jnp.clip(dist, 0, rel_extent - 1)[:, None, :], axis=2
        )
        logits = logits * sm_scale + jnp.where((dist < rel_extent)[:, None], bias, 0)
        logits = jnp.where(allowed[:, None], logits, jnp.finfo(jnp.float32).min)
        sink_logit = sink[tokens].astype(jnp.float32)
        top = jnp.maximum(logits.max(axis=-1), sink_logit)
        weights = jnp.exp(logits - top[..., None])
        denom = weights.sum(axis=-1) + jnp.exp(sink_logit - top)
        probs = (weights / denom[..., None]).astype(kv.dtype)
        out = jnp.einsum(
            "cngk,knd->cngd",
            probs.reshape(chunk, num_kv_heads, group, num_keys),
            kv[:, :, 1],
            preferred_element_type=jnp.float32,
        ).reshape(chunk, num_q_heads, head_dim)
        return jnp.where(live, start + row, num_tokens), out.astype(q.dtype)

    def body(i: jax.Array, out: jax.Array) -> jax.Array:
        rows, vals = attend_segment(seg_start[i], seg_len[i])
        return out.at[rows].set(vals, mode="drop")

    out = jax.lax.fori_loop(
        0, seg_count, body, jnp.zeros((num_tokens, num_q_heads, head_dim), q.dtype)
    )
    return out, view_of_tokens(kv_tokens, packing).reshape(kv_cache.shape)
