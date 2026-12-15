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
"""MiniMax Sparse Attention (MSA) in plain JAX.

For a query token at position ``p`` and KV head ``h`` the lightning indexer
scores every causal-visible sparse block ``b`` (``block_size`` positions) as
``max_{j in b, j <= p} index_q[p, h] . index_k[j]``, forces the
``local_blocks`` blocks ending at ``p``'s own block into the selection and
keeps the ``topk_blocks`` best. The query heads of KV head ``h`` then attend
only to the selected blocks (causally inside ``p``'s own block). This follows
upstream vLLM's ``vllm/models/minimax_m3`` (``common/ops/index_topk.py``).

A token whose context has at most ``topk_blocks`` blocks selects all of them,
so its MSA output is the dense causal output: such tokens keep ``dense_out``
and only the others are recomputed here. Index keys are stored in the K slot
of KV head 0 of an attention-shaped pool that shares the main pool's block
table.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp

# Query tokens processed together when they belong to one request.
TOKEN_CHUNK = 512
# Context positions scored and attended per step of a loop over a context.
KV_TILE = 4096
# Tokens of several requests processed together; each reads its own pages.
MIXED_CHUNK = 64
# Context positions each of them scores per step of the loop.
MIXED_KV_TILE = 1024

_POOL_NDIM = 5
# The reference kernel scores NaN as a very low finite value.
_NAN_SCORE = -1e30
# Running-max floor of the online softmax: finite, so a tile with every
# logit masked contributes exp(-inf - floor) = 0 rather than NaN.
_MAX_FLOOR = -1e30


def msa_attention(
    *,
    q: jax.Array,
    index_q: jax.Array,
    index_k: jax.Array,
    dense_out: jax.Array,
    positions: jax.Array,
    query_start_loc: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    main_pool: jax.Array,
    index_pool: jax.Array,
    num_kv_heads: int,
    block_size: int,
    topk_blocks: int,
    local_blocks: int,
    scale: float,
    token_chunk: int = TOKEN_CHUNK,
    kv_tile: int = KV_TILE,
    mixed_chunk: int = MIXED_CHUNK,
    mixed_kv_tile: int = MIXED_KV_TILE,
) -> tuple[jax.Array, jax.Array]:
    """Writes ``index_k`` into ``index_pool`` and returns (output, index_pool).

    Shapes (per device): ``q``, ``dense_out`` [T, H, D]; ``index_q``
    [T, num_kv_heads, Di]; ``index_k`` [T, Di]; ``positions`` [T];
    ``query_start_loc`` [R + 1]; ``seq_lens`` [R]; ``block_tables``
    [R * pages_per_req]; pools [pages, page, groups, pack, width] whose page
    divides ``block_size``. The main pool already holds this step's K/V.
    """
    num_tokens, num_heads, _ = q.shape
    if dense_out.shape != q.shape:
        raise ValueError(f"dense_out {dense_out.shape} != q {q.shape}")
    if num_heads % num_kv_heads:
        raise ValueError(f"{num_heads} heads not divisible by {num_kv_heads}")
    if index_q.shape[:2] != (num_tokens, num_kv_heads):
        raise ValueError(f"index_q {index_q.shape} is not [T, {num_kv_heads}, Di]")
    if index_k.shape != (num_tokens, index_q.shape[-1]):
        raise ValueError(f"index_k {index_k.shape} is not [T, Di]")
    if kv_tile % block_size or mixed_kv_tile % block_size:
        raise ValueError(f"KV tiles must be multiples of {block_size}")
    if local_blocks < 1:
        raise NotImplementedError("MSA without a forced local block")
    mixed_chunk = min(mixed_chunk, num_tokens)
    # A whole number of mixed sub-chunks per chunk; padding fills the rest.
    token_chunk = min(token_chunk, -(-num_tokens // mixed_chunk) * mixed_chunk)
    token_chunk -= token_chunk % mixed_chunk
    # seq_lens only sizes the block table: positions come from `positions`.
    num_reqs = seq_lens.shape[0]
    request, valid = _token_requests(query_start_loc, num_tokens)
    index_rows = _PagedRows(index_pool, block_tables, num_reqs, block_size)
    # Padding tokens write into slot 0 of the null block.
    write_slots = jnp.where(valid, index_rows.slots(request, positions), 0)
    index_pool = _write_key_rows(index_pool, write_slots, index_k)
    # Positions below topk_blocks * block_size see at most topk_blocks blocks.
    sparse = valid & (positions >= topk_blocks * block_size)
    geometry = _Geometry(
        num_kv_heads=num_kv_heads,
        block_size=block_size,
        topk_blocks=topk_blocks,
        local_blocks=local_blocks,
        scale=scale,
    )
    out = jax.lax.cond(
        jnp.any(sparse),
        lambda: _sparse_attention(
            q=q,
            index_q=index_q,
            dense_out=dense_out,
            request=request,
            positions=positions,
            sparse=sparse,
            main_rows=_PagedRows(main_pool, block_tables, num_reqs, block_size),
            index_rows=_PagedRows(index_pool, block_tables, num_reqs, block_size),
            geometry=geometry,
            token_chunk=token_chunk,
            mixed_chunk=mixed_chunk,
            kv_tile=kv_tile,
            mixed_kv_tile=mixed_kv_tile,
        ),
        lambda: dense_out,
    )
    return out, index_pool


class _Geometry:
    """Static MSA parameters."""

    def __init__(
        self,
        *,
        num_kv_heads: int,
        block_size: int,
        topk_blocks: int,
        local_blocks: int,
        scale: float,
    ) -> None:
        self.num_kv_heads = num_kv_heads
        self.block_size = block_size
        self.topk_blocks = topk_blocks
        self.local_blocks = local_blocks
        self.scale = scale


def _sparse_attention(
    *,
    q: jax.Array,
    index_q: jax.Array,
    dense_out: jax.Array,
    request: jax.Array,
    positions: jax.Array,
    sparse: jax.Array,
    main_rows: _PagedRows,
    index_rows: _PagedRows,
    geometry: _Geometry,
    token_chunk: int,
    mixed_chunk: int,
    kv_tile: int,
    mixed_kv_tile: int,
) -> jax.Array:
    """MSA output where ``sparse``, ``dense_out`` elsewhere.

    Tokens go in chunks of ``token_chunk``. A chunk whose sparse tokens all
    belong to one request (a prefill chunk) shares its context reads: it is
    scored, then attended with an online softmax, over context tiles. Any
    other chunk (decode, or a request boundary) goes in sub-chunks of
    ``mixed_chunk`` tokens, each shared the same way when it holds one
    request; otherwise each of its tokens scores its own context's index
    keys and then reads only the pages of its selected blocks.
    """
    g = geometry
    num_tokens, num_heads, head_dim = q.shape

    def shared(
        req: jax.Array, pos: jax.Array, live: jax.Array, iq: jax.Array, qh: jax.Array
    ) -> jax.Array:
        selected = _select_blocks(index_rows, req, pos, live, iq, g, kv_tile)
        return _attend_tiles(main_rows, req, pos, live, qh, selected, g, kv_tile)

    def mixed(
        req: jax.Array, pos: jax.Array, live: jax.Array, iq: jax.Array, qh: jax.Array
    ) -> jax.Array:
        selected = _select_blocks(index_rows, req, pos, live, iq, g, mixed_kv_tile)
        return _attend_blocks(main_rows, req, pos, qh, selected, g)

    def same_request(req: jax.Array, live: jax.Array) -> tuple[jax.Array, jax.Array]:
        first = req[jnp.argmax(live)]
        return jnp.all(jnp.where(live, req == first, True)), first

    def sub_chunk(part: tuple[jax.Array, ...]) -> jax.Array:
        req, pos, live, iq, qh = part
        same, first = same_request(req, live)
        return jax.lax.cond(
            same,
            lambda: shared(first, pos, live, iq, qh),
            lambda: mixed(req, pos, live, iq, qh),
        )

    def run_chunk(
        _: None,
        chunk: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[None, jax.Array]:
        c_req, c_pos, c_sp, c_iq, c_q, c_dout = chunk
        same, first = same_request(c_req, c_sp)

        def several_requests() -> jax.Array:
            # Sub-chunks of one request (the rest of a prefill chunk) still
            # share their context reads.
            parts = tuple(
                x.reshape(-1, mixed_chunk, *x.shape[1:])
                for x in (c_req, c_pos, c_sp, c_iq, c_q)
            )
            return jax.lax.map(sub_chunk, parts).reshape(c_q.shape)

        def compute() -> jax.Array:
            out = jax.lax.cond(
                same, lambda: shared(first, c_pos, c_sp, c_iq, c_q), several_requests
            )
            return jnp.where(c_sp[:, None, None], out.astype(c_dout.dtype), c_dout)

        return None, jax.lax.cond(jnp.any(c_sp), compute, lambda: c_dout)

    pad = (-num_tokens) % token_chunk
    chunks = tuple(
        _pad_chunks(x, token_chunk, pad)
        for x in (request, positions, sparse, index_q, q, dense_out)
    )
    _, out = jax.lax.scan(run_chunk, None, chunks)
    return out.reshape(-1, num_heads, head_dim)[:num_tokens]


def _select_blocks(
    index_rows: _PagedRows,
    req: jax.Array,
    pos: jax.Array,
    live: jax.Array,
    iq: jax.Array,
    g: _Geometry,
    tile: int,
) -> jax.Array:
    """Top-k sparse block ids [C, Hk, K] of C tokens.

    ``req`` is one request for all C tokens (their context is read once) or
    one per token [C] (each token reads its own). A loop over the context's
    tiles up to the last live token writes every block's score; the top-k
    then runs once over all of them.
    """
    chunk = pos.shape[0]
    per_token = req.ndim == 1
    tile_blocks = tile // g.block_size
    num_blocks = math.ceil(index_rows.max_tokens / tile) * tile_blocks
    max_pos = jnp.max(jnp.where(live, pos, 0))
    dim = iq.shape[-1]

    def score_tile(step: jax.Array, scores: jax.Array) -> jax.Array:
        start = step * tile
        kpos = start + jnp.arange(tile, dtype=jnp.int32)
        keys = index_rows.read_span(req, start, tile, 0, dim)
        visible = kpos[None, :] <= pos[:, None]
        if per_token:
            # Zero rows past each token: unwritten slots may hold NaN.
            keys = jnp.where(visible[..., None], keys, 0).astype(iq.dtype)
            dots = jnp.einsum(
                "chd,ckd->chk", iq, keys, preferred_element_type=jnp.float32
            )
        else:
            keys = jnp.where((kpos <= max_pos)[:, None], keys, 0).astype(iq.dtype)
            dots = jnp.einsum(
                "chd,kd->chk", iq, keys, preferred_element_type=jnp.float32
            )
        dots = jnp.where(jnp.isnan(dots), _NAN_SCORE, dots)
        dots = jnp.where(visible[:, None, :], dots, -jnp.inf)
        block_scores = dots.reshape(
            chunk, g.num_kv_heads, tile_blocks, g.block_size
        ).max(axis=-1)
        return jax.lax.dynamic_update_slice_in_dim(
            scores, block_scores, step * tile_blocks, axis=2
        )

    scores = jnp.full((chunk, g.num_kv_heads, num_blocks), -jnp.inf, jnp.float32)
    scores = jax.lax.fori_loop(0, max_pos // tile + 1, score_tile, scores)
    bids = jnp.arange(num_blocks, dtype=jnp.int32)
    own_block = (pos // g.block_size)[:, None]
    local = (bids[None, :] <= own_block) & (bids[None, :] > own_block - g.local_blocks)
    scores = jnp.where(local[:, None, :], jnp.inf, scores)
    return _top_k_ids(scores, g.topk_blocks)


def _top_k_ids(scores: jax.Array, k: int) -> jax.Array:
    """Indices of the k largest scores on the last axis, ties to the lower
    index, by k passes of argmax (cheaper on TPU than a sort of the axis)."""
    ids = []
    lane = jnp.arange(scores.shape[-1], dtype=jnp.int32)
    for _ in range(k):
        best = jnp.argmax(scores, axis=-1).astype(jnp.int32)
        ids.append(best)
        scores = jnp.where(lane == best[..., None], -jnp.inf, scores)
    return jnp.stack(ids, axis=-1)


def _attend_tiles(
    main_rows: _PagedRows,
    req: jax.Array,
    pos: jax.Array,
    live: jax.Array,
    qh: jax.Array,
    selected: jax.Array,
    g: _Geometry,
    tile: int,
) -> jax.Array:
    """GQA attention [C, H, D] of C tokens of request ``req`` over their
    selected blocks: an online softmax over the context's tiles up to the
    last live token."""
    chunk, num_heads, head_dim = qh.shape
    group = num_heads // g.num_kv_heads
    tile_blocks = tile // g.block_size
    max_pos = jnp.max(jnp.where(live, pos, 0))
    qg = qh.reshape(chunk, g.num_kv_heads, group, head_dim)
    k_heads = jnp.arange(g.num_kv_heads) * 2

    def attend_tile(
        step: jax.Array, carry: tuple[jax.Array, jax.Array, jax.Array]
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        m, denom, acc = carry
        start = step * tile
        kpos = start + jnp.arange(tile, dtype=jnp.int32)
        bids = step * tile_blocks + jnp.arange(tile_blocks, dtype=jnp.int32)
        # [C, Hk, tile_blocks]: block chosen by the token's KV head.
        chosen = jnp.any(selected[..., None] == bids, axis=-2)
        written = (kpos <= max_pos)[:, None, None]
        # Zero rows past the context: unwritten pages may hold NaN.
        k = jnp.where(
            written, main_rows.read_span(req, start, tile, k_heads, head_dim), 0
        )
        v = jnp.where(
            written, main_rows.read_span(req, start, tile, k_heads + 1, head_dim), 0
        )
        logits = (
            jnp.einsum(
                "chgd,khd->chgk",
                qg,
                k.astype(qg.dtype),
                preferred_element_type=jnp.float32,
            )
            * g.scale
        )
        keep = jnp.repeat(chosen, g.block_size, axis=-1) & (
            kpos[None, None, :] <= pos[:, None, None]
        )
        logits = jnp.where(keep[:, :, None, :], logits, -jnp.inf)
        m_new = jnp.maximum(m, logits.max(axis=-1))
        p = jnp.exp(logits - m_new[..., None])
        alpha = jnp.exp(m - m_new)
        pv = jnp.einsum(
            "chgk,khd->chgd",
            p.astype(qg.dtype),
            v.astype(qg.dtype),
            preferred_element_type=jnp.float32,
        )
        return m_new, denom * alpha + p.sum(axis=-1), acc * alpha[..., None] + pv

    init = (
        jnp.full((chunk, g.num_kv_heads, group), _MAX_FLOOR, jnp.float32),
        jnp.zeros((chunk, g.num_kv_heads, group), jnp.float32),
        jnp.zeros((chunk, g.num_kv_heads, group, head_dim), jnp.float32),
    )
    _, denom, acc = jax.lax.fori_loop(0, max_pos // tile + 1, attend_tile, init)
    out = acc / jnp.where(denom > 0, denom, 1.0)[..., None]
    return out.reshape(chunk, num_heads, head_dim)


def _attend_blocks(
    main_rows: _PagedRows,
    req: jax.Array,
    pos: jax.Array,
    qh: jax.Array,
    selected: jax.Array,
    g: _Geometry,
) -> jax.Array:
    """GQA attention [C, H, D] of C tokens of any requests, each over the
    pages of its own selected blocks, read at once."""
    chunk, num_heads, head_dim = qh.shape
    group = num_heads // g.num_kv_heads
    # [C, Hk, K * block_size] context positions of the selected blocks.
    kpos = (
        selected[..., None] * g.block_size + jnp.arange(g.block_size, dtype=jnp.int32)
    ).reshape(chunk, g.num_kv_heads, -1)
    keep = kpos <= pos[:, None, None]
    k = jnp.stack(
        [
            main_rows.read_blocks(req, selected[:, h], 2 * h, head_dim)
            for h in range(g.num_kv_heads)
        ],
        axis=1,
    )
    v = jnp.stack(
        [
            main_rows.read_blocks(req, selected[:, h], 2 * h + 1, head_dim)
            for h in range(g.num_kv_heads)
        ],
        axis=1,
    )
    # Zero masked rows: unwritten slots may hold NaN.
    k = jnp.where(keep[..., None], k, 0).astype(qh.dtype)
    v = jnp.where(keep[..., None], v, 0).astype(qh.dtype)
    qg = qh.reshape(chunk, g.num_kv_heads, group, head_dim)
    logits = jnp.einsum("chgd,chkd->chgk", qg, k, preferred_element_type=jnp.float32)
    logits = jnp.where(keep[:, :, None, :], logits * g.scale, -jnp.inf)
    m = jnp.maximum(logits.max(axis=-1, keepdims=True), _MAX_FLOOR)
    p = jnp.exp(logits - m)
    denom = p.sum(axis=-1)
    out = jnp.einsum(
        "chgk,chkd->chgd", p.astype(qh.dtype), v, preferred_element_type=jnp.float32
    )
    out = out / jnp.where(denom > 0, denom, 1.0)[..., None]
    return out.reshape(chunk, num_heads, head_dim)


def _pad_chunks(x: jax.Array, chunk: int, pad: int) -> jax.Array:
    if pad:
        x = jnp.pad(x, ((0, pad),) + ((0, 0),) * (x.ndim - 1))
    return x.reshape(-1, chunk, *x.shape[1:])


def _token_requests(
    query_start_loc: jax.Array, num_tokens: int
) -> tuple[jax.Array, jax.Array]:
    """Each token's request and whether it is a real (unpadded) token."""
    num_reqs = query_start_loc.shape[0] - 1
    tokens = jnp.arange(num_tokens, dtype=jnp.int32)
    request = jnp.clip(
        jnp.searchsorted(query_start_loc[1:], tokens, side="right"), 0, num_reqs - 1
    ).astype(jnp.int32)
    return request, tokens < query_start_loc[num_reqs]


# `_token_requests`, `_PagedRows` and `_write_key_rows` started as copies of
# the helpers in models/qwen4_exp/kernels/qsa.py.


class _PagedRows:
    """Token rows of an attention-shaped pool [pages, page, h2/pack, pack, D].

    Head ``2h`` is the K of KV head h and ``2h + 1`` its V. Spans of context
    are read as whole pages, so the page must divide ``block_size``.
    """

    def __init__(
        self,
        pool: jax.Array,
        block_tables: jax.Array,
        num_reqs: int,
        block_size: int,
    ) -> None:
        if pool.ndim != _POOL_NDIM:
            raise NotImplementedError(
                f"MiniMax M3 MSA requires a 5-D NHD KV pool, got {pool.shape}."
            )
        self.pool = pool
        self.page_tokens = pool.shape[1]
        if block_size % self.page_tokens:
            raise NotImplementedError(
                f"MiniMax M3 MSA needs a KV page dividing its {block_size}-token "
                f"blocks, got {self.page_tokens}-token pages (set --block-size)."
            )
        self.pages_per_block = block_size // self.page_tokens
        self.tables = block_tables.reshape(num_reqs, -1)
        self.max_tokens = self.tables.shape[1] * self.page_tokens

    def slots(self, request: jax.Array, position: jax.Array) -> jax.Array:
        position = jnp.clip(position, 0, self.max_tokens - 1)
        page = self.tables[request, position // self.page_tokens]
        return page * self.page_tokens + position % self.page_tokens

    def _rows(self, pages: jax.Array, heads: int | jax.Array, dim: int) -> jax.Array:
        """Rows [..., pages * page, (heads,) dim] of ``pages`` [..., n]."""
        pack = self.pool.shape[3]
        heads = jnp.asarray(heads)
        # Gather token rows of the [tokens, groups, pack, D] view: gathers of
        # page slices, or of flat page rows, relayout the entire pool first.
        slots = pages[..., None] * self.page_tokens + jnp.arange(self.page_tokens)
        token_rows = self.pool.reshape(-1, *self.pool.shape[2:])
        whole = token_rows[slots]
        rows = whole[..., heads // pack, heads % pack, :dim]
        return rows.reshape(*pages.shape[:-1], -1, *rows.shape[pages.ndim + 1 :])

    def _pages(self, request: jax.Array, first: jax.Array, count: int) -> jax.Array:
        index = jnp.clip(first + jnp.arange(count), 0, self.tables.shape[1] - 1)
        if request.ndim:
            return self.tables[request[..., None], index]
        return self.tables[request, index]

    def read_span(
        self, request: jax.Array, start: jax.Array, length: int, heads, dim: int
    ) -> jax.Array:
        """Rows [(C,) length, (heads,) dim] of positions [start, start + length)
        of one request, or of each of C requests; ``start`` is page-aligned."""
        pages = self._pages(
            request, start // self.page_tokens, length // self.page_tokens
        )
        return self._rows(pages, heads, dim)

    def read_blocks(
        self, request: jax.Array, blocks: jax.Array, heads: int, dim: int
    ) -> jax.Array:
        """Rows [C, K * block_size, dim] of sparse blocks [C, K] of C requests."""
        per = self.pages_per_block
        columns = jnp.clip(
            blocks[..., None] * per + jnp.arange(per), 0, self.tables.shape[1] - 1
        )
        pages = self.tables[request[:, None, None], columns]
        return self._rows(pages.reshape(pages.shape[0], -1), heads, dim)


def _write_key_rows(pool: jax.Array, slots: jax.Array, keys: jax.Array) -> jax.Array:
    """Write ``keys`` [T, Di] into the K slot of KV head 0 at ``slots``."""
    width = pool.shape[-1]
    flat = pool.reshape(-1, *pool.shape[2:])
    rows = jnp.pad(keys, ((0, 0), (0, width - keys.shape[-1]))).astype(pool.dtype)
    return flat.at[slots, 0, 0].set(rows).reshape(pool.shape)
