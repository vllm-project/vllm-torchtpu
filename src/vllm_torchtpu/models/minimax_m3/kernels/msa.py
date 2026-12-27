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
"""MiniMax Sparse Attention (MSA) in JAX.

Per query token at position ``p`` and KV head ``h`` the lightning indexer
scores every causal-visible KV block ``b`` as ``max_{j in b} iq[p, h] . ik[j]``,
forces the local block ``p // block_size`` (and ``init_blocks`` leading
blocks) into the selection, and keeps the ``topk`` best blocks. Attention then
runs over the selected blocks only (`msa_attention.msa_sparse_attention`).
"""

import dataclasses
import functools
from collections.abc import Sequence

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.minimax_m3.kernels import (
    msa_attention,
    msa_fp4,
    msa_indexer,
    msa_select,
    msa_write,
)
from vllm_torchtpu.models.minimax_m3.kernels import page_table as page_table_lib

_DROPPED_PAGE = 2**30


def token_positions(
    num_tokens: int, seq_lens: jax.Array, cu_q_lens: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Per-token ``(sequence id, absolute position, is-real-token)``."""
    tok = jnp.arange(num_tokens, dtype=jnp.int32)
    seq_id = jnp.searchsorted(
        cu_q_lens[1:], tok, side="right", method="compare_all"
    ).astype(jnp.int32)
    seq_id = jnp.minimum(seq_id, seq_lens.shape[0] - 1)
    start = msa_indexer.lookup(cu_q_lens, seq_id)
    q_len = msa_indexer.lookup(cu_q_lens, seq_id + 1) - start
    pos = msa_indexer.lookup(seq_lens, seq_id) - q_len + (tok - start)
    valid = tok < cu_q_lens[-1]
    return seq_id, jnp.where(valid, pos, 0), valid


def _token_pages(
    block_tables_2d: jax.Array,
    seq_id: jax.Array,
    pos: jax.Array,
    valid: jax.Array,
    block_size: int,
) -> jax.Array:
    page = block_tables_2d[seq_id, pos // block_size]
    return jnp.where(valid, page, _DROPPED_PAGE)


def page_size(cache: jax.Array) -> int:
    """Tokens per page of a packed ``[pages, S / p, p, W]`` cache."""
    if msa_fp4.is_fp4(cache):
        return msa_fp4.page_tokens(cache)
    return cache.shape[1] * cache.shape[2]


def _cache_rows(cache: jax.Array, rows: jax.Array) -> jax.Array:
    if jnp.issubdtype(cache.dtype, jnp.floating) and jnp.finfo(cache.dtype).bits == 8:
        # e4m3fn has no inf: an out-of-range value would be stored as NaN and
        # poison every token attending its page (0 * NaN in p @ v).
        limit = float(jnp.finfo(cache.dtype).max)
        rows = jnp.clip(rows, -limit, limit)
    return rows.astype(cache.dtype)


def write_rows_xla(
    cache: jax.Array, rows: jax.Array, pages: jax.Array, pos: jax.Array
) -> jax.Array:
    """XLA scatter of one row per token; relayouts the whole cache on TPU.

    Kept as the reference for `write_rows`.
    """
    packing = cache.shape[2]
    slot = pos % page_size(cache)
    return cache.at[pages, slot // packing, slot % packing].set(
        _cache_rows(cache, rows), mode="drop"
    )


def write_caches(
    targets: Sequence[msa_write.Rows | msa_write.SlotValues],
    pages: jax.Array,
    pos: jax.Array,
    *,
    max_num_seqs: int | None = None,
    interpret: bool = False,
    layer: jax.Array | int | None = None,
    scale_share: int = 1,
) -> list[jax.Array]:
    """Write one row (or slot values) per token into each packed cache of
    `targets` in one `msa_write.write_runs` call; only the pages that
    receive rows are rewritten. A request's tokens must be consecutive with
    consecutive positions. `max_num_seqs` bounds the requests in the batch
    (default: one per token)."""
    num_tokens = pages.shape[0]
    view = (lambda c: c) if layer is None else (lambda c: jax.ShapeDtypeStruct(c.shape[1:], c.dtype))
    block_size = page_size(view(targets[0].cache))
    max_runs = msa_write.max_write_runs(
        num_tokens,
        num_tokens if max_num_seqs is None else max_num_seqs,
        block_size,
    )
    targets = [
        t
        if isinstance(t, msa_write.SlotValues) or msa_fp4.is_fp4(view(t.cache))
        else t._replace(rows=_cache_rows(t.cache, t.rows))
        for t in targets
    ]
    return msa_write.write_runs(
        targets,
        pages,
        pos % block_size,
        max_runs=max_runs,
        interpret=interpret,
        runs_in_kernel=_runs_in_kernel(num_tokens),
        layer=layer,
        scale_share=scale_share,
    )


def _runs_in_kernel(num_tokens: int) -> bool:
    from vllm_torchtpu import envs

    return 0 < num_tokens <= envs.TPU_MINIMAX_M3_MSA_WRITE_RUNS_IN_KERNEL_MAX_TOKENS


def write_rows(
    cache: jax.Array,
    rows: jax.Array,
    pages: jax.Array,
    pos: jax.Array,
    *,
    max_num_seqs: int | None = None,
    scales: jax.Array | None = None,
    interpret: bool = False,
) -> jax.Array:
    """`write_caches` of one cache (`msa_write.Rows`: `scales` only for a
    4-bit cache with folded scales)."""
    bits = 4 if msa_fp4.is_fp4(cache) else None
    return write_caches(
        [msa_write.Rows(cache, rows, bits, scales)],
        pages,
        pos,
        max_num_seqs=max_num_seqs,
        interpret=interpret,
    )[0]


def write_fp4(
    kv_cache: jax.Array,
    index_cache: jax.Array,
    scale_cache: jax.Array,
    k: jax.Array,
    v: jax.Array,
    index_k: jax.Array,
    pages: jax.Array,
    pos: jax.Array,
    *,
    max_num_seqs: int | None = None,
    interpret: bool = False,
    layer: jax.Array | int | None = None,
    scale_share: int = 1,
    kv_packed: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Rotate, quantize and write one step's K/V (``[T, G, D]``) and index keys
    (``[T, D]``) into 4-bit caches and their scale page (`msa_fp4`), in one
    `write_caches` call. `kv_packed`: the group KV all-gather in its 4-bit
    form (`msa_write.pack_kv4_rows`; K/V already rotated and quantized), in
    place of `k` / `v` (None); not with `layer`.

    Scale-page rows ``2h`` / ``2h + 1`` hold the K / V scales of head ``h``;
    the index-key scales are folded into the index pages' last word row
    (`msa_fp4.scales_in_page`). A `msa_fp4.SharedScales` view writes rows
    ``row0 + 2h`` / ``row0 + 2h + 1`` and comes back as a view.
    """
    scale_pages, row0 = msa_fp4.split_scales(scale_cache)
    view = (lambda c: c) if layer is None else (lambda c: jax.ShapeDtypeStruct(c.shape[1:], c.dtype))
    block_size = page_size(view(kv_cache))
    if kv_packed is not None:
        if layer is not None:
            raise NotImplementedError("kv_packed writes per-layer caches only")
        num_tokens = index_k.shape[0]
        kv_cache, index_cache, scale_cache = msa_write.write_fp4_packed_runs(
            kv_cache,
            index_cache,
            scale_pages,
            row0,
            kv_packed,
            index_k,
            pages,
            pos % block_size,
            max_runs=msa_write.max_write_runs(
                num_tokens,
                num_tokens if max_num_seqs is None else max_num_seqs,
                block_size,
            ),
            interpret=interpret,
        )
        return kv_cache, index_cache, msa_fp4.with_row0(scale_cache, row0)
    num_tokens, num_heads, _ = k.shape
    if _runs_in_kernel(num_tokens) and msa_write.fp4_fits(
        view(kv_cache), view(scale_pages), row0, k, v, index_k
    ):  # rotate and quantize in the write kernel
        kv_cache, index_cache, scale_cache = msa_write.write_fp4_runs(
            kv_cache,
            index_cache,
            scale_pages,
            row0,
            k,
            v,
            index_k,
            pages,
            pos % block_size,
            max_runs=msa_write.max_write_runs(
                num_tokens,
                num_tokens if max_num_seqs is None else max_num_seqs,
                block_size,
            ),
            interpret=interpret,
            layer=layer,
            scale_share=scale_share,
        )
        return kv_cache, index_cache, msa_fp4.with_row0(scale_cache, row0)
    rot = msa_fp4.rotate_write_keys  # XLA dot unless WRITE_ROT_MIN_TOKENS
    k_nib, k_scale = msa_fp4.quantize(rot(k))
    v_nib, v_scale = msa_fp4.quantize(rot(v))
    i_nib, i_scale = msa_fp4.quantize(rot(index_k))
    kv_rows = jnp.concatenate([k_nib, v_nib], axis=-1).reshape(num_tokens, -1)
    scales = jnp.stack([k_scale, v_scale], axis=-1).reshape(num_tokens, -1)  # [T, 2G]
    kv_cache, index_cache, scale_cache = write_caches(
        [
            msa_write.Rows(kv_cache, kv_rows, 4),
            msa_write.Rows(index_cache, i_nib, 4, i_scale),
            msa_write.SlotValues(scale_pages, scales, row0),
        ],
        pages,
        pos,
        max_num_seqs=max_num_seqs,
        interpret=interpret,
        layer=layer,
        scale_share=scale_share,
    )
    return kv_cache, index_cache, msa_fp4.with_row0(scale_cache, row0)


def sparse_attention(
    q: jax.Array,
    kv_cache: jax.Array,
    selected: jax.Array,
    block_tables_2d: jax.Array,
    seq_id: jax.Array,
    pos: jax.Array,
    token_pages: jax.Array,
    valid: jax.Array,
    *,
    sm_scale: float,
    scale_cache: jax.Array | None = None,
    interpret: bool = False,
) -> jax.Array:
    """GQA attention of every token over its selected blocks.

    With a 4-bit `kv_cache`, `q` must be rotated (`msa_fp4.rotate_queries`)
    and the output is in the rotated basis (`msa_fp4.unrotate_output`)."""
    if selected.shape[1] != 1:
        raise NotImplementedError(
            "MSA attention selects pages for one KV head per rank; got "
            f"{selected.shape[1]}. Use a tensor parallel size of at least "
            "num_key_value_heads."
        )
    block_size = page_size(kv_cache)
    selected = selected[:, 0]
    # Page keys (seq * pages_per_seq + block): the kernel translates them to
    # physical pages in its page fetch, which saves a [T, topk] gather of the
    # block table (0.87 ms per layer at T=8192 on the v14 twin, j-30e45a15).
    pages_per_seq = block_tables_2d.shape[1]
    keys = jnp.where(
        (selected >= 0) & valid[:, None], seq_id[:, None] * pages_per_seq + selected, -1
    )
    local_key = jnp.where(valid, seq_id * pages_per_seq + pos // block_size, -1)
    return msa_attention.msa_sparse_attention(
        q,
        kv_cache,
        keys,
        local_key,
        pos % block_size + 1,
        sm_scale=sm_scale,
        block_q=(
            msa_attention.SMALL_BATCH_BLOCK_Q
            if q.shape[0] <= msa_attention.SMALL_BATCH_TOKENS
            else msa_attention.DEFAULT_BLOCK_Q
        ),
        pages_per_step=msa_attention.DEFAULT_PAGES_PER_STEP,
        page_table=page_table_lib.prefetch(block_tables_2d, kv_cache.shape[0]),
        interpret=interpret,
        **_fp4_attention_kwargs(scale_cache),
    )


def _fp4_attention_kwargs(scale_cache: jax.Array | None) -> dict:
    """Scale-page inputs of the attention kernels for a 4-bit KV cache: one KV
    head per call, its K / V scales in scale-page rows 0 / 1."""
    if scale_cache is None:
        return {}
    pages, row0 = msa_fp4.split_scales(scale_cache)  # row0: a shared page's
    return dict(scale_cache=pages, k_scale_row=row0, v_scale_row=row0 + 1)


def _select_and_attend(
    q: jax.Array,
    kv_cache: jax.Array,
    scores: jax.Array,
    block_tables_2d: jax.Array,
    seq_id: jax.Array,
    pos: jax.Array,
    pages: jax.Array,
    valid: jax.Array,
    *,
    sm_scale: float,
    topk: int,
    init_blocks: int,
    local_blocks: int,
    interpret: bool,
    scale_cache: jax.Array | None = None,
) -> jax.Array:
    selected = msa_select.select_blocks(
        scores,
        pos,
        block_size=page_size(kv_cache),
        topk=topk,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        interpret=interpret,
    )
    return sparse_attention(
        q,
        kv_cache,
        selected,
        block_tables_2d,
        seq_id,
        pos,
        pages,
        valid,
        sm_scale=sm_scale,
        scale_cache=scale_cache,
        interpret=interpret,
    )


# Query rows of a decode request per index head: 1 + 7 speculative tokens.
_DECODE_ROWS = 8


def block_score_options(index_heads: int = 1) -> dict[str, int]:
    """The tile sizes the MSA forward scores blocks with, for query rows that
    fold `index_heads` heads per token. A transposed (folded 4-bit or fp8)
    decode tile holds one request's rows: its scoring costs per tile row, and 32-row
    tiles for one head's 8 rows ran the c48 / c64 DCP 2 decode indexer 7%
    slower, bit-identical results (bench j-74f8b992)."""
    return dict(
        block_q=msa_indexer.DEFAULT_BLOCK_Q,
        large_block_q=msa_indexer.DEFAULT_LARGE_BLOCK_Q,
        pages_per_step=msa_indexer.DEFAULT_PAGES_PER_STEP,
        small_pages_per_step=msa_indexer.DEFAULT_SMALL_PAGES_PER_STEP,
        transposed_tile_q=min(_DECODE_ROWS * index_heads, msa_indexer.DEFAULT_BLOCK_Q),
    )


def _block_scores(
    index_q,
    index_cache,
    seq_lens,
    block_tables,
    cu_q_lens,
    num_seqs,
    interpret,
    scale_cache=None,
    scale_row=None,
    index_heads=1,
    row_order=None,
    q_heads=None,
    loop=False,
    layer=None,
    post=None,
    post_args=(),
):
    """`index_q` must already be rotated for a 4-bit cache; its rows fold
    `index_heads` heads per token (`block_score_options`). `loop`: the small
    class by the gridless decode indexer (`block_scores(loop=True)`).
    `layer`: the index cache is an ``[L, ...]`` stack read at that row
    (pages with folded scales only)."""
    from vllm_torchtpu import envs

    extra = {} if row_order is None else {"row_order": row_order}
    if row_order is not None and envs.TPU_MINIMAX_M3_INDEXER_COL_LOOKUP:
        extra["col_lookup"] = True
    if q_heads is not None:
        extra["q_heads"] = q_heads
    if loop:
        extra["loop"] = True
    return msa_indexer.block_scores(
        index_q,
        index_cache,
        seq_lens,
        block_tables,
        cu_q_lens,
        num_seqs,
        **block_score_options(index_heads),
        scale_cache=scale_cache,
        scale_row=scale_row,
        interpret=interpret,
        **extra,
        **({} if layer is None else {"layer": layer}),
        **({} if post is None else {"post": post, "post_args": post_args}),
    )


def msa_forward(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    index_q: jax.Array,
    index_k: jax.Array,
    kv_cache: jax.Array,
    index_cache: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    *,
    sm_scale: float,
    topk: int,
    init_blocks: int,
    local_blocks: int,
    scale_cache: jax.Array | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, ...]:
    """Write this step's K/V and index keys, select blocks, attend.

    Shapes: ``q [T, Hq, D]``, ``k``/``v [T, 1, D]``, ``index_q [T, 1, D]``,
    ``index_k [T, D]``; caches in the packed layout ``[pages, S / p, p, W]``
    with rows ``[K | V]`` (``W = 2D``) and index keys (``W = D``). Returns
    ``(kv_cache, index_cache, out [T, Hq, D])``. With 4-bit caches
    (`msa_fp4`) pass their `scale_cache`; it is returned updated after
    `index_cache`.
    """
    num_tokens = q.shape[0]
    block_size = page_size(kv_cache)
    max_num_seqs = seq_lens.shape[0]
    block_tables_2d = block_tables.reshape(max_num_seqs, -1)
    seq_id, pos, valid = token_positions(num_tokens, seq_lens, cu_q_lens)
    pages = _token_pages(block_tables_2d, seq_id, pos, valid, block_size)

    fp4 = scale_cache is not None
    scale_row = None
    if fp4:
        kv_cache, index_cache, scale_cache = write_fp4(
            kv_cache,
            index_cache,
            scale_cache,
            k,
            v,
            index_k,
            pages,
            pos,
            max_num_seqs=max_num_seqs,
            interpret=interpret,
        )
        scale_row = msa_fp4.index_scale_row(k.shape[1])
        q = msa_fp4.rotate_queries(q)
        index_q = msa_fp4.rotate_queries(index_q)
    else:
        kv_cache, index_cache = write_caches(
            [
                msa_write.Rows(kv_cache, jnp.concatenate([k, v], axis=-1)[:, 0]),
                msa_write.Rows(index_cache, index_k),
            ],
            pages,
            pos,
            max_num_seqs=max_num_seqs,
            interpret=interpret,
        )

    scores = _block_scores(
        index_q,
        index_cache,
        seq_lens,
        block_tables,
        cu_q_lens,
        distribution[2],
        interpret,
        scale_cache,
        scale_row,
    )
    out = _select_and_attend(
        q,
        kv_cache,
        scores,
        block_tables_2d,
        seq_id,
        pos,
        pages,
        valid,
        sm_scale=sm_scale,
        topk=topk,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        interpret=interpret,
        scale_cache=scale_cache,
    )
    if fp4:
        return kv_cache, index_cache, scale_cache, msa_fp4.unrotate_output(out)
    return kv_cache, index_cache, out


# Index-cache sharding over the tensor-parallel group. Rank r of S keeps the
# index keys of the tokens at positions p with p % S == r, so its index cache
# holds block_size / S tokens per page. A block's score is a max over its
# tokens, so the max over ranks of each rank's per-page max is the exact
# block score. Every rank scores all S index heads on its keys; one
# all-to-all (outside JAX) brings each rank the S partials of its own head.


def write_index_shard(
    index_cache: jax.Array,
    index_k: jax.Array,
    pages: jax.Array,
    pos: jax.Array,
    valid: jax.Array,
    *,
    rank: int,
    shards: int,
    max_num_seqs: int,
    interpret: bool = False,
) -> jax.Array:
    """Write the index keys of this rank's tokens into its shard cache.

    The token at position ``p`` (``p % shards == rank``) lands at slot
    ``(p % block_size) // shards`` of its page. This rank's tokens are first
    compacted, so a request's rows stay consecutive with consecutive slots,
    as `msa_write.write_rows` needs.
    """
    num_tokens = index_k.shape[0]
    shard_page = page_size(index_cache)
    block_size = shard_page * shards
    # A request of q tokens owns at most ceil(q / shards) of them.
    size = min(num_tokens, num_tokens // shards + max_num_seqs)
    (idx,) = jnp.nonzero(
        valid & (pos % shards == rank), size=size, fill_value=num_tokens
    )
    take = jnp.minimum(idx, num_tokens - 1)
    own_pages = jnp.where(idx < num_tokens, pages[take], _DROPPED_PAGE)
    return msa_write.write_rows(
        index_cache,
        _cache_rows(index_cache, index_k[take]),
        own_pages,
        (pos[take] % block_size) // shards,
        max_runs=msa_write.max_write_runs(size, max_num_seqs, shard_page),
        interpret=interpret,
    )


def _fold_layout(
    num_tokens: int, num_heads: int, seq_lens: jax.Array, cu_q_lens: jax.Array
):
    """`fold_index_heads`' layout: each head's and token's folded row ``[H,
    T]``, and the cu table reader (`_fold_sources` inverts the rows)."""
    seq_id, _, valid = token_positions(num_tokens, seq_lens, cu_q_lens)
    tok = jnp.arange(num_tokens, dtype=jnp.int32)
    # ``lookup``: per-row reads of the small cu table by a one-hot sum. A
    # plain ``cu[idx]`` lowers to a compare/select chain over one scalar
    # operand per table entry: four such fusions cost ~17 us each in the c64
    # decode indexer (T 256, 33 entries; profile j-e26f1497).
    if "lookup" in index_fold_opt():
        cu = functools.partial(msa_indexer.lookup, cu_q_lens)
    else:
        cu = cu_q_lens.__getitem__
    cu_seq = cu(seq_id)
    q_len = cu(seq_id + 1) - cu_seq
    head = jnp.arange(num_heads, dtype=jnp.int32)[:, None]
    num_real = cu_q_lens[-1]
    rows = jnp.where(
        valid[None],
        num_heads * cu_seq[None] + head * q_len[None] + (tok - cu_seq)[None],
        # Padding tokens after the last request, one unique row each.
        num_heads * num_real + head * (num_tokens - num_real) + (tok - num_real)[None],
    )
    return rows, cu


def _fold_sources(num_tokens: int, num_heads: int, cu_q_lens: jax.Array, cu):
    """Folded row ``r``'s (token, head) ``[H * T]`` each, inverted from
    `_fold_layout`'s rows."""
    num_real = cu_q_lens[-1]
    r = jnp.arange(num_heads * num_tokens, dtype=jnp.int32)
    req = jnp.minimum(
        jnp.searchsorted(
            num_heads * cu_q_lens[1:], r, side="right", method="compare_all"
        ).astype(jnp.int32),
        cu_q_lens.shape[0] - 2,
    )
    cu_req = cu(req)
    off = r - num_heads * cu_req
    r_len = jnp.maximum(cu(req + 1) - cu_req, 1)
    pad = r >= num_heads * num_real
    pad_off = r - num_heads * num_real
    pad_len = jnp.maximum(num_tokens - num_real, 1)
    src_head = jnp.where(pad, pad_off // pad_len, off // r_len)
    src_tok = jnp.where(pad, num_real + pad_off % pad_len, cu_req + off % r_len)
    return src_tok, src_head


def fold_index_heads(
    index_q: jax.Array, seq_lens: jax.Array, cu_q_lens: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """``index_q [T, H, D]`` folded into query rows ``[H * T, D]`` (request
    ``s`` owns rows ``[H * cu[s], H * cu[s + 1])`` in (head, token) order),
    and each head's and token's row ``[H, T]``."""
    num_tokens, num_heads, head_dim = index_q.shape
    rows, cu = _fold_layout(num_tokens, num_heads, seq_lens, cu_q_lens)
    if "gather" in index_fold_opt():
        # The same rows by a gather: row r's (head, token), inverted from the
        # layout above (a scatter of the rows cost ~4 us per layer at c64).
        src_tok, src_head = _fold_sources(num_tokens, num_heads, cu_q_lens, cu)
        src = src_tok * num_heads + src_head
        flat = index_q.reshape(num_tokens * num_heads, head_dim)
        if "fold" in decode_glue_k25() and num_heads * num_tokens <= _K25_FOLD_MAX_ROWS:
            # A one-hot matmul instead of the row gather (1.6 us per scoring
            # layer at c64 T=128, j-4e1e4a31): every output row is one
            # product with 1 accumulated in f32, so the same bits.
            onehot = (
                src[:, None] == jnp.arange(src.shape[0], dtype=jnp.int32)[None, :]
            ).astype(flat.dtype)
            folded = jnp.dot(
                onehot, flat, preferred_element_type=jnp.float32
            ).astype(flat.dtype)
        else:
            folded = flat[src]
        return folded, rows
    folded = (
        jnp.zeros((num_heads * num_tokens, head_dim), index_q.dtype)
        .at[rows.reshape(-1)]
        .set(index_q.transpose(1, 0, 2).reshape(-1, head_dim))
    )
    return folded, rows


@functools.partial(
    jax.tree_util.register_dataclass,
    data_fields=["rows"],
    meta_fields=["num_tokens", "num_heads", "reps", "block_rows", "lane0", "rotate"],
)
@dataclasses.dataclass(frozen=True)
class HeadMajorQueries:
    """Index queries ``[T, H, 128]`` left head-major in a group gather's rows
    (TPU_MINIMAX_M3_HP_FOLD_HEAD_MAJOR): head ``h``'s token ``t`` is row
    ``(h * reps + t // (T / reps)) * block_rows + t % (T / reps)`` of
    ``rows [N, W]``, lanes ``[lane0, lane0 + 128)``. `fold_head_major` folds
    them straight from there, and with `rotate` applies `rotate_queries`."""

    rows: jax.Array
    num_tokens: int
    num_heads: int
    reps: int
    block_rows: int
    lane0: int
    rotate: bool = False

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.num_tokens, self.num_heads, 128)

    def source_rows(self, tok: jax.Array, head: jax.Array) -> jax.Array:
        part = self.num_tokens // self.reps
        return (head * self.reps + tok // part) * self.block_rows + tok % part

    def token_major(self) -> jax.Array:
        """The queries ``[T, H, 128]`` (rotated with `rotate`)."""
        tok = jnp.arange(self.num_tokens, dtype=jnp.int32)[:, None]
        head = jnp.arange(self.num_heads, dtype=jnp.int32)[None, :]
        x = self.lanes()[self.source_rows(tok, head)]
        return msa_fp4.rotate_queries(x) if self.rotate else x

    def lanes(self) -> jax.Array:
        """The query lanes of every gather row ``[N, 128]``."""
        return self.rows[:, self.lane0 : self.lane0 + 128]


# `_fold_segments`: folded rows per inner tile (32 f32 vregs a tile), and
# the most VMEM its one grid step may hold (staging, output, f32 copy).
_FOLD_TILE = 256
_FOLD_MAX_VMEM = 32 << 20


def _fold_segments_kernel(
    first_ref, count_ref, dst_ref, src_ref, len_ref, x_hbm, o_ref,
    x_bf16, x_f32, sem, *, parts, part, block_rows, lane0,
):  # fmt: skip
    """`_fold_segments`: copy the head-major query rows into VMEM (as f32,
    `_FOLD_TILE` rows of margin each side, so any shifted tile load stays in
    the buffer), then fill each folded tile from the segments that cross it
    by one dynamic-offset load each."""
    width = x_bf16.shape[1]
    copies = [
        pltpu.make_async_copy(
            x_hbm.at[pl.ds(b * block_rows, part), pl.ds(lane0, width)],
            x_bf16.at[pl.ds(b * part, part)],
            sem.at[0],
        )
        for b in range(parts)
    ]
    for c in copies:
        c.start()
    for c in copies:
        c.wait()
    chunk = _FOLD_TILE * 4
    for c in range(x_bf16.shape[0] // chunk):
        rows = pl.ds(_FOLD_TILE + c * chunk, chunk)
        x_f32[rows] = x_bf16[pl.ds(c * chunk, chunk)].astype(jnp.float32)
    row = jax.lax.broadcasted_iota(jnp.int32, (_FOLD_TILE, 1), 0)

    def tile(i, carry):
        tile0 = i * _FOLD_TILE

        def segment(k, acc):
            dst, length = dst_ref[k], len_ref[k]
            start = src_ref[k] + tile0 - dst + _FOLD_TILE
            y = x_f32[pl.ds(start, _FOLD_TILE)]
            take = (row + tile0 >= dst) & (row + tile0 < dst + length)
            return jnp.where(take, y, acc)

        first = first_ref[i]
        acc = jax.lax.fori_loop(
            first,
            first + count_ref[i],
            segment,
            jnp.zeros((_FOLD_TILE, width), jnp.float32),
        )
        o_ref[pl.ds(pl.multiple_of(tile0, _FOLD_TILE), _FOLD_TILE)] = acc.astype(
            o_ref.dtype
        )
        return carry

    jax.lax.fori_loop(0, o_ref.shape[0] // _FOLD_TILE, tile, 0)


def _fold_segments(
    queries: HeadMajorQueries, cu_q_lens: jax.Array, interpret: bool = False
) -> jax.Array:
    """`fold_index_heads`' rows of `HeadMajorQueries` by segment copies: a
    request's tokens of one head are consecutive both head-major (row ``h *
    T + t`` once the replica parts are packed together) and folded (from row
    ``H * cu[s] + h * q_len``), so the fold is ``2 * H * (seqs + 1)``
    segment copies (the padding tokens after the last request one more
    request), not a gather of every row."""
    num_tokens, num_heads, head_dim = queries.shape
    real = cu_q_lens[-1:]
    start = jnp.concatenate([cu_q_lens[:-1], real])
    length = jnp.concatenate([cu_q_lens[1:] - cu_q_lens[:-1], num_tokens - real])
    head = jnp.arange(num_heads, dtype=jnp.int32)[None, :]
    dst = (num_heads * start[:, None] + head * length[:, None]).reshape(-1)
    src = (head * num_tokens + start[:, None]).reshape(-1)
    seg_len = jnp.broadcast_to(length[:, None], (start.shape[0], num_heads)).reshape(-1)
    # Tile i's segments: those ending after its first row, starting before
    # its end (dst is ascending).
    tiles = num_heads * num_tokens // _FOLD_TILE
    tile0 = jnp.arange(tiles, dtype=jnp.int32) * _FOLD_TILE
    count = functools.partial(jnp.searchsorted, method="compare_all")
    first = count(dst + seg_len, tile0, side="right").astype(jnp.int32)
    last = count(dst, tile0 + _FOLD_TILE, side="left").astype(jnp.int32)
    parts = num_heads * queries.reps
    part = num_tokens // queries.reps
    rows = num_heads * num_tokens
    kernel = functools.partial(
        _fold_segments_kernel,
        parts=parts,
        part=part,
        block_rows=queries.block_rows,
        lane0=queries.lane0,
    )
    x = queries.rows
    if not interpret:
        # The kernel copies a lane window of a few of its rows: in VMEM XLA
        # copies the whole gather in ahead of it.
        x = pltpu.with_memory_space_constraint(x, pltpu.HBM)
    vmem = _fold_vmem_bytes(rows)
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=5,
            grid=(1,),
            in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
            out_specs=pl.BlockSpec((rows, head_dim), lambda i, *_: (0, 0)),
            scratch_shapes=[
                pltpu.VMEM((rows, head_dim), queries.rows.dtype),
                pltpu.VMEM((rows + 2 * _FOLD_TILE, head_dim), jnp.float32),
                pltpu.SemaphoreType.DMA((1,)),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct((rows, head_dim), queries.rows.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=vmem + (16 << 20),
        ),
        interpret=interpret,
        name="minimax_m3_msa_fold_segments",
    )(first, last - first, dst, src, seg_len, x)


def _fold_vmem_bytes(rows: int) -> int:
    """`_fold_segments`' VMEM: bf16 staging, two output buffers, the f32
    copy with its margins."""
    return rows * 128 * 2 * 3 + (rows + 2 * _FOLD_TILE) * 128 * 4


def fold_segments_ok(queries: HeadMajorQueries) -> bool:
    """Whether `_fold_segments` takes these queries: whole tiles of folded
    rows, whole conversion chunks, 128-lane aligned query lanes, and a fold
    that fits its VMEM bound."""
    num_tokens, num_heads, _ = queries.shape
    return (
        queries.rows.dtype == jnp.bfloat16
        and _fold_vmem_bytes(num_heads * num_tokens) <= _FOLD_MAX_VMEM
        and queries.lane0 + 128 <= queries.rows.shape[1]
        and (num_heads * num_tokens) % (4 * _FOLD_TILE) == 0
        and num_tokens % queries.reps == 0
        and (num_tokens // queries.reps) % 16 == 0
        and queries.block_rows % 16 == 0
        and queries.lane0 % 128 == 0
    )


def fold_head_major(
    queries: HeadMajorQueries,
    seq_lens: jax.Array,
    cu_q_lens: jax.Array,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """`fold_index_heads` of `HeadMajorQueries`, the same rows: segment
    copies from the gather's rows (`_fold_segments`; a gather where its
    tiling does not fit), no token-major copy first, then the rotation
    `rotate_queries` would apply to the token-major queries."""
    num_tokens, num_heads, _ = queries.shape
    rows, cu = _fold_layout(num_tokens, num_heads, seq_lens, cu_q_lens)
    if fold_segments_ok(queries):
        folded = _fold_segments(queries, cu_q_lens, interpret)
    else:
        src_tok, src_head = _fold_sources(num_tokens, num_heads, cu_q_lens, cu)
        folded = queries.lanes()[queries.source_rows(src_tok, src_head)]
    if queries.rotate:
        folded = msa_fp4.rotate_query_rows(folded, queries.shape)
    return folded, rows


_index_fold_logged = False
# K25 "fold": decode-sized folds only (the one-hot is rows x rows).
_K25_FOLD_MAX_ROWS = 512
_k25_logged = ""


def decode_glue_k25() -> frozenset:
    """`TPU_MINIMAX_M3_DECODE_GLUE_K25` tokens (read at trace time):
    ``merge``, ``fold``; see `envs`."""
    global _k25_logged
    from vllm_torchtpu import envs

    opt = envs.TPU_MINIMAX_M3_DECODE_GLUE_K25
    if opt and opt != _k25_logged:
        _k25_logged = opt
        init_logger(__name__).warning("TPU_MINIMAX_M3_DECODE_GLUE_K25=%s", opt)
    return frozenset(filter(None, opt.split("+")))


def index_fold_opt() -> str:
    """`TPU_MINIMAX_M3_INDEX_FOLD_OPT`: ``gather`` folds the index heads by a
    gather instead of a scatter, ``compose`` takes the unfolded scores from
    `block_scores`' own gather, ``lookup`` reads the cu table per row by a
    one-hot sum, ``heads`` scores uniform decode steps without folding
    (`partial_block_scores`; other steps fold per the other items);
    ``+``-joined. Same values
    either way."""
    global _index_fold_logged
    from vllm_torchtpu import envs

    opt = envs.TPU_MINIMAX_M3_INDEX_FOLD_OPT
    if opt and not _index_fold_logged:
        _index_fold_logged = True
        init_logger(__name__).warning("TPU_MINIMAX_M3_INDEX_FOLD_OPT=%s", opt)
    return opt


def partial_block_scores(
    index_q: jax.Array,
    index_cache: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    cu_q_lens: jax.Array,
    num_seqs: jax.Array,
    *,
    shards: int,
    interpret: bool = False,
    scale_cache: jax.Array | None = None,
    scale_row: int | None = None,
    loop: bool = False,
    layer: jax.Array | int | None = None,
    post=None,
    post_args: tuple = (),
) -> jax.Array:
    """``[H, T, P]`` per-page maxima of all ``H`` index heads over this
    rank's keys (``index_q [T, H, D]``; the cache holds ``1 / shards`` of
    each page's tokens). A 4-bit cache (unsharded) takes its scale cache and
    rotated `index_q`. `loop`: the folded rows' small class by the gridless
    decode indexer (`block_scores(loop=True)`, the same bits). `post`:
    return ``post(scores, *post_args)``, applied inside the indexer's decode
    conditional where the scores come from one (`block_scores(post=)`).

    The heads are folded into each request's query rows (request ``s`` owns
    rows ``[H * cu[s], H * cu[s + 1])`` in (head, token) order), so one
    `block_scores` call reads the shard's pages once per query tile.
    """
    num_heads, num_tokens = index_q.shape[1], index_q.shape[0]
    max_num_seqs = seq_lens.shape[0]
    tile = block_score_options(num_heads)["transposed_tile_q"]
    if (
        "heads" in index_fold_opt()
        and (scale_row is None or _heads_scales_in_page(index_cache))
        and tile == _DECODE_ROWS * num_heads
        and msa_indexer.heads_layout_supported(index_cache)
        and num_tokens % _DECODE_ROWS == 0
        and not msa_indexer.is_prefill_step(num_heads * num_tokens, max_num_seqs)
    ):
        if loop:
            raise NotImplementedError("loop: folded index heads only (no `heads`)")
        # Every request a decode request of _DECODE_ROWS tokens: one tile
        # each, whose scores the kernel writes in (head, token) order from
        # the unfolded queries (no head fold, no row gather; ``heads``).
        q_len = cu_q_lens[1:] - cu_q_lens[:-1]
        uniform = jnp.all(
            (q_len == _DECODE_ROWS) | (jnp.arange(max_num_seqs) >= num_seqs)
        )

        def heads():
            scores = _block_scores(
                index_q.reshape(num_heads * num_tokens, 1, -1),
                index_cache,
                -(-seq_lens // shards),
                block_tables,
                num_heads * cu_q_lens,
                num_seqs,
                interpret,
                scale_cache,
                scale_row,
                index_heads=num_heads,
                q_heads=index_q,
                layer=layer,
            )
            return scores if post is None else post(scores, *post_args)

        def folded():
            return _partial_block_scores_folded(
                index_q,
                index_cache,
                seq_lens,
                block_tables,
                cu_q_lens,
                num_seqs,
                shards=shards,
                interpret=interpret,
                scale_cache=scale_cache,
                scale_row=scale_row,
                layer=layer,
                post=post,
                post_args=post_args,
            )

        return jax.lax.cond(uniform, heads, folded)
    extra = {"loop": True} if loop else {}
    return _partial_block_scores_folded(
        index_q,
        index_cache,
        seq_lens,
        block_tables,
        cu_q_lens,
        num_seqs,
        shards=shards,
        interpret=interpret,
        scale_cache=scale_cache,
        scale_row=scale_row,
        layer=layer,
        post=post,
        post_args=post_args,
        **extra,
    )


_heads_scales_logged = False


def _heads_scales_in_page(index_cache: jax.Array) -> bool:
    """TPU_MINIMAX_M3_INDEX_HEADS_FOLDED_SCALES: a 4-bit index cache whose
    pages hold their own scales ignores the caller's scale row
    (`msa_indexer.class_plan`), so it does not bar the heads layout."""
    from vllm_torchtpu import envs

    global _heads_scales_logged
    ok = bool(envs.TPU_MINIMAX_M3_INDEX_HEADS_FOLDED_SCALES) and (
        msa_fp4.is_fp4(index_cache)
        and msa_fp4.scales_in_page(index_cache.shape[1], index_cache.dtype)
    )
    if ok and not _heads_scales_logged:
        _heads_scales_logged = True
        init_logger(__name__).warning(
            "TPU_MINIMAX_M3_INDEX_HEADS_FOLDED_SCALES: heads layout armed on a "
            "4-bit index cache with in-page scales (scale row ignored)."
        )
    return ok


def _partial_block_scores_folded(
    index_q,
    index_cache,
    seq_lens,
    block_tables,
    cu_q_lens,
    num_seqs,
    *,
    shards,
    interpret,
    scale_cache,
    scale_row,
    loop=False,
    layer=None,
    post=None,
    post_args=(),
):
    """`partial_block_scores` by folding the heads into query rows."""
    num_heads = index_q.shape[1]
    folded, rows = fold_index_heads(index_q, seq_lens, cu_q_lens)
    # block_scores counts a request's pages from its length and the cache's
    # tokens per page; a shard page holds block_size / shards tokens, so give
    # it ceil(len / shards) tokens: ceil(ceil(L / S) / (B / S)) = ceil(L / B).
    compose = "compose" in index_fold_opt()
    # `post` sees the [H, T', P] scores, inside block_scores' conditional.
    inner = functools.partial(_heads_post, post, num_heads) if post is not None and compose else None
    scores = _block_scores(
        folded[:, None],
        index_cache,
        -(-seq_lens // shards),
        block_tables,
        num_heads * cu_q_lens,
        num_seqs,
        interpret,
        scale_cache,
        scale_row,
        index_heads=num_heads,
        row_order=rows.reshape(-1) if compose else None,
        loop=loop,
        layer=layer,
        post=inner,
        post_args=post_args,
    )
    if inner is not None:
        return scores
    if compose:
        scores = scores.reshape(num_heads, -1, scores.shape[-1])
    else:
        scores = scores[rows, 0]
    return scores if post is None else post(scores, *post_args)


def _heads_post(post, num_heads, x, *args):
    return post(x.reshape(num_heads, -1, x.shape[-1]), *args)


def msa_write_and_score_sharded(
    k: jax.Array,
    v: jax.Array,
    index_q: jax.Array,
    index_k: jax.Array,
    kv_cache: jax.Array,
    index_cache: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    *,
    rank: int,
    shards: int,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """First half of the sharded forward: write K/V and this rank's index
    keys, score all heads on them. ``index_q [T, shards, D]`` holds every
    head (all-gathered). Returns ``(kv_cache, index_cache, partial
    [shards, T, P])``: rank ``r``'s block scores are the max over ranks of
    their ``partial[r]``."""
    num_tokens = k.shape[0]
    block_size = page_size(kv_cache)
    max_num_seqs = seq_lens.shape[0]
    block_tables_2d = block_tables.reshape(max_num_seqs, -1)
    seq_id, pos, valid = token_positions(num_tokens, seq_lens, cu_q_lens)
    pages = _token_pages(block_tables_2d, seq_id, pos, valid, block_size)
    kv_cache = write_rows(
        kv_cache,
        jnp.concatenate([k, v], axis=-1)[:, 0],
        pages,
        pos,
        max_num_seqs=max_num_seqs,
        interpret=interpret,
    )
    index_cache = write_index_shard(
        index_cache,
        index_k,
        pages,
        pos,
        valid,
        rank=rank,
        shards=shards,
        max_num_seqs=max_num_seqs,
        interpret=interpret,
    )
    partial = partial_block_scores(
        index_q,
        index_cache,
        seq_lens,
        block_tables,
        cu_q_lens,
        distribution[2],
        shards=shards,
        interpret=interpret,
    )
    return kv_cache, index_cache, partial


def msa_attend_sharded(
    q: jax.Array,
    kv_cache: jax.Array,
    scores: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    cu_q_lens: jax.Array,
    *,
    sm_scale: float,
    topk: int,
    init_blocks: int,
    local_blocks: int,
    interpret: bool = False,
) -> jax.Array:
    """Second half of the sharded forward: select over the combined
    ``scores [T, 1, P]`` of this rank's head and attend."""
    num_tokens = q.shape[0]
    block_size = page_size(kv_cache)
    max_num_seqs = seq_lens.shape[0]
    block_tables_2d = block_tables.reshape(max_num_seqs, -1)
    seq_id, pos, valid = token_positions(num_tokens, seq_lens, cu_q_lens)
    pages = _token_pages(block_tables_2d, seq_id, pos, valid, block_size)
    return _select_and_attend(
        q,
        kv_cache,
        scores,
        block_tables_2d,
        seq_id,
        pos,
        pages,
        valid,
        sm_scale=sm_scale,
        topk=topk,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        interpret=interpret,
    )
