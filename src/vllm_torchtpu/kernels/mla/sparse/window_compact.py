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
"""Compact contiguous-window SWA-128 fast path for unified 576B SparseCore KV.

Handles single-request full 1024-token prefill chunks with causal sliding
window W=128 over a unified FP8 (512 NoPE + 64 RoPE) SparseCore KV cache.
All non-matching shapes, dtypes, scales, or dynamic batch layouts fall back
to the general gather-based sparse MLA path without modifying cache semantics.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import jax
import jax.numpy as jnp

_NOPE_DIM = 512
_ROPE_DIM = 64
_NUM_HEADS = 64
_PAGE_SIZE = 1024
_WINDOW_SIZE = 128
_TOKENS_FAST = 1024
_QUERY_TILE = 64
_GLM54_LOOP1_SM_SCALE = 0.0625
_PHYSICAL_ROWS_PER_PAGE = 1152
_PHYSICAL_WORDS_PER_ROW = 128
_WORDS_PER_TOKEN = 144
_GROUP_TOKENS = 8
_GROUP_PHYSICAL_ROWS = 9
# 127 historical tokens can span at most 17 8-token groups for any alignment.
_MAX_HISTORY_GROUPS = 17


def _fetch_history_fp8(
    kv_cache: jax.Array,
    block_table_2d: jax.Array,
    prefix_lens: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Read up to 127 prior FP8 tokens per sequence using contiguous 8-row groups."""
    batch = prefix_lens.shape[0]
    pos = prefix_lens[:, None] + jnp.arange(1 - _WINDOW_SIZE, 0, dtype=jnp.int32)
    first_group = jnp.maximum(pos[:, :1], 0) // _GROUP_TOKENS
    last_group = jnp.maximum(prefix_lens[:, None] - 1, 0) // _GROUP_TOKENS
    groups = jnp.minimum(
        first_group + jnp.arange(_MAX_HISTORY_GROUPS, dtype=jnp.int32),
        last_group,
    )
    groups_per_page = _PAGE_SIZE // _GROUP_TOKENS
    pages = block_table_2d[jnp.arange(batch)[:, None], groups // groups_per_page]
    row_start = (groups % groups_per_page) * _GROUP_PHYSICAL_ROWS
    rows = kv_cache[
        pages[..., None],
        row_start[..., None] + jnp.arange(_GROUP_PHYSICAL_ROWS, dtype=jnp.int32),
    ]
    packed = rows.reshape(batch, _MAX_HISTORY_GROUPS * _GROUP_TOKENS, _WORDS_PER_TOKEN)
    local_idx = jnp.maximum(pos, 0) - first_group * _GROUP_TOKENS
    words = packed[jnp.arange(batch)[:, None], local_idx]
    words = jnp.where(pos[..., None] >= 0, words, jnp.uint32(0))

    def _unpack_fp8(part: jax.Array) -> jax.Array:
        bands = [(part >> (8 * i)).astype(jnp.uint8) for i in range(4)]
        return jax.lax.bitcast_convert_type(
            jnp.concatenate(bands, axis=-1), jnp.float8_e4m3fn
        )

    return _unpack_fp8(words[..., :128]), _unpack_fp8(words[..., 128:])


def compact_swa128_stripe(
    kv_cache: jax.Array,
    ql_nope: jax.Array,
    q_pe: jax.Array,
    kv_c_normed: jax.Array,
    k_pe: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    *,
    sm_scale: float,
    query_tile: int = _QUERY_TILE,
) -> tuple[jax.Array, jax.Array]:
    """Compute causal SWA-128 attention and FP32 LSE over 64-row query stripes."""
    num_tokens = ql_nope.shape[0]
    batch = 1
    num_groups = num_tokens // query_tile
    prefix_lens = seq_lens[:batch] - num_tokens
    block_table_2d = block_tables.reshape((seq_lens.shape[0], -1))
    hist_nope, hist_rope = _fetch_history_fp8(kv_cache, block_table_2d, prefix_lens)

    k_count = _WINDOW_SIZE - 1 + query_tile
    stripe_ids = jnp.arange(num_groups, dtype=jnp.int32)[
        :, None
    ] * query_tile + jnp.arange(k_count, dtype=jnp.int32)

    def _gather_stripe_keys(past: jax.Array, incoming: jax.Array) -> jax.Array:
        current = incoming.reshape(batch, num_tokens, -1)
        seqs = jnp.concatenate((past, current), axis=1)
        all_blocks = seqs[:, stripe_ids, :].reshape(batch * num_groups, k_count, -1)
        return all_blocks.astype(jnp.bfloat16)

    k_nope = _gather_stripe_keys(hist_nope, kv_c_normed)
    k_rope = _gather_stripe_keys(hist_rope, k_pe)

    def _qk_scores(query: jax.Array, key: jax.Array) -> jax.Array:
        q_2d = query.reshape(batch * num_groups, query_tile * _NUM_HEADS, -1)
        return jnp.matmul(
            q_2d, key.swapaxes(-1, -2), preferred_element_type=jnp.float32
        )

    logits = (_qk_scores(ql_nope, k_nope) + _qk_scores(q_pe, k_rope)) * jnp.float32(
        sm_scale
    )
    logits = logits.reshape(batch, num_groups, query_tile, _NUM_HEADS, k_count)

    key_pos = jnp.arange(k_count, dtype=jnp.int32)[None, :]
    q_pos = jnp.arange(query_tile, dtype=jnp.int32)[:, None]
    causal = (key_pos >= q_pos) & (key_pos < q_pos + _WINDOW_SIZE)
    valid_key = (prefix_lens[:, None, None] + stripe_ids[None, :, :]) >= (
        _WINDOW_SIZE - 1
    )
    mask = causal[None, None, :, :] & valid_key[:, :, None, :]

    logits = jnp.where(mask[:, :, :, None, :], logits, jnp.float32(-jnp.inf))
    max_logits = logits.max(axis=-1, keepdims=True)
    exp_scores = jnp.exp(logits - max_logits)
    denom = exp_scores.sum(axis=-1, keepdims=True)
    lse = (
        (max_logits + jnp.log(denom))
        .reshape(num_tokens, _NUM_HEADS)
        .astype(jnp.float32)
    )
    probs = (
        (exp_scores / denom)
        .reshape(batch * num_groups, query_tile * _NUM_HEADS, k_count)
        .astype(jnp.bfloat16)
    )
    out = (
        jnp.matmul(probs, k_nope)
        .reshape(num_tokens, _NUM_HEADS, _NOPE_DIM)
        .astype(jnp.bfloat16)
    )
    return out, lse


def can_use_compact_swa128(
    ql_nope: jax.Array,
    q_pe: jax.Array,
    kv_c_normed: jax.Array,
    k_pe: jax.Array,
    kv_cache: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    *,
    page_size: int,
    window_size: int | None,
    skip_kv_update: bool,
    return_lse: bool,
    dequant_scale: float,
    sm_scale: float,
    dcp_size: int = 1,
) -> bool:
    """Static trace-time eligibility check (zero runtime cost on rejected shapes).

    Explicitly restricted to GLM-5.4 Loop1 single-rank replicated (DCP=1),
    SWA-128, unified 576B SparseCore KV cache (page_size=1024, T=1024).
    """
    if (
        dcp_size != 1
        or window_size != _WINDOW_SIZE
        or skip_kv_update
        or not return_lse
        or page_size != _PAGE_SIZE
        or dequant_scale != 1.0
        or not isinstance(sm_scale, (int, float))
        or not math.isfinite(sm_scale)
        or float(sm_scale) != _GLM54_LOOP1_SM_SCALE
    ):
        return False
    return (
        ql_nope.shape == (_TOKENS_FAST, _NUM_HEADS, _NOPE_DIM)
        and q_pe.shape == (_TOKENS_FAST, _NUM_HEADS, _ROPE_DIM)
        and kv_c_normed.shape == (_TOKENS_FAST, _NOPE_DIM)
        and k_pe.shape == (_TOKENS_FAST, _ROPE_DIM)
        and ql_nope.dtype == jnp.bfloat16
        and q_pe.dtype == jnp.bfloat16
        and kv_c_normed.dtype == jnp.float8_e4m3fn
        and k_pe.dtype == jnp.float8_e4m3fn
        and kv_cache.ndim == 3
        and kv_cache.shape[1:] == (_PHYSICAL_ROWS_PER_PAGE, _PHYSICAL_WORDS_PER_ROW)
        and kv_cache.dtype == jnp.uint32
        and seq_lens.ndim == 1
        and seq_lens.size > 0
        and block_tables.size > 0
        and block_tables.size % seq_lens.size == 0
        and query_start_loc.shape == (seq_lens.size + 1,)
        and request_distribution.shape == (3,)
    )


def compact_swa128_with_fallback(
    kv_cache: jax.Array,
    ql_nope: jax.Array,
    q_pe: jax.Array,
    kv_c_normed: jax.Array,
    k_pe: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    *,
    write_fn: Callable[..., jax.Array] | None,
    fallback_fn: Callable[..., tuple[jax.Array, ...]],
    sm_scale: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Runtime-guarded dispatch returning ``(out, lse, updated_kv_cache)``.

    When ``write_fn`` is ``None``, the caller has already updated ``kv_cache``
    in place before entering ``lax.cond`` so the conditional returns only the
    small ``(out, lse)`` tensors and never forces XLA to materialize a
    conditional copy of the full KV pool.
    """
    num_pages_per_seq = block_tables.size // seq_lens.shape[0]
    max_valid_seq = num_pages_per_seq * _PAGE_SIZE
    expected_cu = (
        jnp.minimum(jnp.arange(query_start_loc.size, dtype=query_start_loc.dtype), 1)
        * _TOKENS_FAST
    )
    use_fast = (
        (request_distribution[-1] == 1)
        & jnp.all(query_start_loc == expected_cu)
        & (seq_lens[0] >= _TOKENS_FAST)
        & (seq_lens[0] <= max_valid_seq)
    )

    if write_fn is None:

        def _fast_attend_only(
            c: jax.Array,
            q: jax.Array,
            qr: jax.Array,
            x: jax.Array,
            xr: jax.Array,
            s: jax.Array,
            bt: jax.Array,
            _cu: jax.Array,
            _dist: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            return compact_swa128_stripe(
                c,
                q,
                qr,
                x,
                xr,
                s,
                bt,
                sm_scale=sm_scale,
            )

        out, lse = jax.lax.cond(
            use_fast,
            _fast_attend_only,
            fallback_fn,
            kv_cache,
            ql_nope,
            q_pe,
            kv_c_normed,
            k_pe,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
        )
        return out, lse, kv_cache

    def _fast_branch(
        c: jax.Array,
        q: jax.Array,
        qr: jax.Array,
        x: jax.Array,
        xr: jax.Array,
        s: jax.Array,
        bt: jax.Array,
        cu: jax.Array,
        _dist: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        updated_cache = write_fn(c, x, xr, s, bt, cu)
        out, lse = compact_swa128_stripe(
            updated_cache,
            q,
            qr,
            x,
            xr,
            s,
            bt,
            sm_scale=sm_scale,
        )
        return out, lse, updated_cache

    return jax.lax.cond(
        use_fast,
        _fast_branch,
        fallback_fn,
        kv_cache,
        ql_nope,
        q_pe,
        kv_c_normed,
        k_pe,
        seq_lens,
        block_tables,
        query_start_loc,
        request_distribution,
    )
