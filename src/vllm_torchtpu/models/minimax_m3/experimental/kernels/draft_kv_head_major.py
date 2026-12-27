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
"""DSpark draft KV of a TP 1 prefill rank, stored head-major per page.

A TP 8 / DCP 8 decode keeps the draft's sliding-window KV sharded by head and
token (`layers/adapter/cp_draft_attention`): a decode page holds, for one KV
head, ``page_blocks = dcp // head_ranks`` blocks of 128 tokens, block after
block, each block's token-heads (K, V adjacent) in position order. With
``H`` draft KV heads and ``tp == dcp`` that is ``page_blocks == H``, and the
page has the RPA shape of ``H`` heads, which is also the page shape of a TP 1
rank holding all ``H`` heads.

A prefill producer never reads its draft KV (it only writes the context K/V
and hands it off), so it can store each page in the decode's order instead of
the RPA order: head ``h``'s 128 token-heads of the page's block at block slot
``h``. A (page, head) chunk then has the exact bytes of one block slot of the
decode page that owns it, and ships as one contiguous span
(`raiden.byte_spans.lower_head_major_dcp_spans`).
"""

import jax
import jax.numpy as jnp

from vllm_torchtpu.layers.adapter import cp_draft_attention as cpd


def write_head_major(
    kv_cache: jax.Array,
    key: jax.Array,
    value: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    cu_q_lens: jax.Array,
    *,
    k_scale: float | None = None,
    v_scale: float | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Write ``[T, H, D]`` context K/V into pages ``[P, S, words, p, D']``:
    token ``t`` of head ``h`` at token-head slot ``h * S + pos % S`` of page
    ``block_tables[seq, pos // S]`` (the slot order of a decode page holding
    ``H`` blocks of one head)."""
    from vllm_torchtpu.kernels.paged_write_runs import max_write_runs

    num_tokens, num_heads, _ = key.shape
    num_pages, page_size, words, packing, width = kv_cache.shape
    max_seqs = seq_lens.shape[0]
    tables = block_tables.reshape(max_seqs, -1)
    seq, pos, valid = cpd._token_layout(seq_lens, cu_q_lens, num_tokens)
    page = jnp.where(valid, cpd._token_pages(tables, seq, pos // page_size), num_pages)
    # Raises unless the page holds exactly H blocks of one head.
    halves = cpd._halves(kv_cache.shape[1:], num_heads)
    max_runs = max_write_runs(num_tokens, max_seqs, page_size)
    key = cpd._quantize(key, kv_cache.dtype, k_scale)
    value = cpd._quantize(value, kv_cache.dtype, v_scale)
    for h in range(num_heads):
        rows = cpd.token_head_rows(
            key[:, h : h + 1], value[:, h : h + 1], halves, kv_cache.shape[1:]
        )
        slot = h * page_size + pos % page_size
        if halves == 2:
            word_rows = kv_cache.reshape(num_pages, page_size * words, packing, width)
            # write_pairs takes per-layer tuples (one layer here).
            (word_rows,) = cpd.write_pairs(
                (word_rows,),
                (rows,),
                page,
                slot,
                max_runs=max_runs,
                interpret=interpret,
            )
        else:
            word_rows = kv_cache.reshape(
                num_pages, page_size * words, 1, packing, width
            )
            word_rows = cpd.write_runs(
                word_rows,
                rows.reshape(num_tokens, 1, packing, width),
                page,
                slot,
                max_runs=max_runs,
                interpret=interpret,
            )
        kv_cache = word_rows.reshape(kv_cache.shape)
    return kv_cache


def read_head_major(kv_cache: jax.Array, num_heads: int) -> jax.Array:
    """Inverse view for tests: ``[P, H, S, entries, D']`` token-head rows of
    head-major pages (``entries = 2`` K/V plus padding)."""
    num_pages, page_size, words, packing, width = kv_cache.shape
    halves = cpd._halves(kv_cache.shape[1:], num_heads)
    rows = kv_cache.reshape(
        num_pages, page_size * words * halves, packing // halves, width
    )
    return rows.reshape(num_pages, num_heads, page_size, packing // halves, width)
