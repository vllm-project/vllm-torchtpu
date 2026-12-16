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
"""Pure JAX kernel for Qwen4Exp QSA (query-selected sparse attention)."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp

# Chunk sizes bounding HBM/VMEM peak during tiled sparse attention.
SPARSE_TOKEN_BATCH = 64
_SPARSE_ATTN_BATCH = 8
SPARSE_BLOCK_TILE = 4096

_FP8_MAX = float(jnp.finfo(jnp.float8_e4m3fn).max)
_RAW_KEY_HEAD = 0
_POOLED_KEY_HEAD = 1
_Q_NDIM = 3
_COS_SIN_NDIM = 2
_POOL_NDIM = 5


def qsa_attention(
    *,
    q: jax.Array,
    index_q: jax.Array,
    raw_keys: jax.Array,
    dense_out: jax.Array,
    positions: jax.Array,
    query_start_loc: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    main_pool: jax.Array,
    index_pool: jax.Array,
    index_cos_sin: jax.Array,
    pooled_cos_sin: jax.Array,
    k_norm_weight: jax.Array,
    kv_scales: jax.Array,
    num_kv_heads: int,
    compress_ratio: int,
    topk_blocks: int,
    scale: float,
    norm_eps: float,
    token_batch: int = SPARSE_TOKEN_BATCH,
    block_tile: int = SPARSE_BLOCK_TILE,
) -> tuple[jax.Array, jax.Array]:
    """Plain-XLA QSA math; returns (output, updated index_pool)."""
    num_tokens, num_heads, head_dim, index_head_dim = _validate_qsa_inputs(
        q,
        index_q,
        raw_keys,
        dense_out,
        index_cos_sin,
        pooled_cos_sin,
        kv_scales,
        num_kv_heads=num_kv_heads,
    )
    num_reqs = seq_lens.shape[0]
    index_q = _rope(index_q, index_cos_sin)
    request, chunk_pos, valid = _token_requests(query_start_loc, num_tokens)
    index_pool = _update_index_pool(
        index_pool,
        block_tables,
        num_reqs=num_reqs,
        request=request,
        chunk_pos=chunk_pos,
        valid=valid,
        positions=positions,
        raw_keys=raw_keys,
        pooled_cos_sin=pooled_cos_sin,
        k_norm_weight=k_norm_weight,
        num_kv_heads=num_kv_heads,
        ratio=compress_ratio,
        index_head_dim=index_head_dim,
        norm_eps=norm_eps,
    )
    sparse = valid & (((positions + 1) // compress_ratio) > topk_blocks)
    out = jax.lax.cond(
        jnp.any(sparse),
        lambda: _run_sparse_attention(
            q=q,
            index_q=index_q,
            dense_out=dense_out,
            request=request,
            positions=positions,
            sparse=sparse,
            block_tables=block_tables,
            main_pool=main_pool,
            index_pool=index_pool,
            kv_scales=kv_scales,
            num_reqs=num_reqs,
            num_tokens=num_tokens,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            index_head_dim=index_head_dim,
            ratio=compress_ratio,
            topk_blocks=topk_blocks,
            scale=scale,
            token_batch=token_batch,
            block_tile=block_tile,
        ),
        lambda: dense_out,
    )
    return out, index_pool


def _validate_qsa_inputs(
    q: jax.Array,
    index_q: jax.Array,
    raw_keys: jax.Array,
    dense_out: jax.Array,
    index_cos_sin: jax.Array,
    pooled_cos_sin: jax.Array,
    kv_scales: jax.Array,
    *,
    num_kv_heads: int,
) -> tuple[int, int, int, int]:
    """Validates QSA tensor ranks/shapes and returns (T, H, D, index_D)."""
    if q.ndim != _Q_NDIM or dense_out.shape != q.shape:
        raise ValueError(
            f"q and dense_out must have matching 3-D shapes [T, H, D], got "
            f"{q.shape} and {dense_out.shape}."
        )
    num_tokens, num_heads, head_dim = q.shape
    if num_heads % num_kv_heads:
        raise ValueError(
            f"num_heads ({num_heads}) must be a multiple of "
            f"num_kv_heads ({num_kv_heads})."
        )
    if index_q.ndim != _Q_NDIM or index_q.shape[0] != num_tokens:
        raise ValueError(
            f"index_q must be [{num_tokens}, heads, index_head_dim], "
            f"got {index_q.shape}."
        )
    index_head_dim = index_q.shape[-1]
    if raw_keys.shape != (num_tokens, index_head_dim):
        raise ValueError(
            f"raw_keys must be [{num_tokens}, {index_head_dim}], got {raw_keys.shape}."
        )
    for name, rows in (
        ("index_cos_sin", index_cos_sin),
        ("pooled_cos_sin", pooled_cos_sin),
    ):
        if rows.ndim != _COS_SIN_NDIM or rows.shape[0] != num_tokens:
            raise ValueError(
                f"{name} must be [{num_tokens}, rotary_dim], got {rows.shape}."
            )
    if kv_scales.shape != (2,):
        raise ValueError(
            f"kv_scales must be [k_scale, v_scale], got {kv_scales.shape}."
        )
    return num_tokens, num_heads, head_dim, index_head_dim


def _update_index_pool(
    index_pool: jax.Array,
    block_tables: jax.Array,
    *,
    num_reqs: int,
    request: jax.Array,
    chunk_pos: jax.Array,
    valid: jax.Array,
    positions: jax.Array,
    raw_keys: jax.Array,
    pooled_cos_sin: jax.Array,
    k_norm_weight: jax.Array,
    num_kv_heads: int,
    ratio: int,
    index_head_dim: int,
    norm_eps: float,
) -> jax.Array:
    """Computes pooled block keys and writes raw + pooled rows into index_pool."""
    index_rows = _PagedRows(index_pool, block_tables, num_reqs)
    # Pooled key of the block ending at each position: earlier raw keys come
    # from this chunk or from the cache if the block started in an earlier step.
    cached = index_rows.read(
        index_rows.slots(request[:, None], positions[:, None] - jnp.arange(1, ratio)),
        _RAW_KEY_HEAD,
        index_head_dim,
    ).astype(raw_keys.dtype)
    shifted = jnp.stack(
        [jnp.roll(raw_keys, shift, axis=0) for shift in range(1, ratio)], axis=1
    )
    in_chunk = (chunk_pos[:, None] >= jnp.arange(1, ratio))[..., None]
    block = jnp.concatenate(
        [raw_keys[:, None], jnp.where(in_chunk, shifted, cached)], axis=1
    )
    pooled = block.astype(jnp.float32).mean(axis=1).astype(raw_keys.dtype)
    pooled = _rope(
        _rms_norm(pooled, k_norm_weight, norm_eps),
        pooled_cos_sin,
    )
    pooled = jnp.where(((positions + 1) % ratio == 0)[:, None], pooled, 0)
    # Padding tokens write into slot 0, the null block.
    write_slots = jnp.where(valid, index_rows.slots(request, positions), 0)
    return _write_index_rows(index_pool, write_slots, raw_keys, pooled, num_kv_heads)


def _topk_for_req(
    updated_index: _PagedRows,
    req: jax.Array,
    visible: jax.Array,
    iq: jax.Array,
    *,
    ratio: int,
    topk_blocks: int,
    tile_size: int,
    num_tiles: int,
    matmul_dtype: jnp.dtype,
    index_head_dim: int,
) -> jax.Array:
    """Shared pooled-key scan over block tiles for M tokens of one request."""
    iq_m = iq.astype(matmul_dtype)
    max_visible = jnp.max(visible)
    tile_offsets = jnp.arange(tile_size, dtype=jnp.int32)
    inv_sqrt_d = 1.0 / math.sqrt(index_head_dim)
    init = (
        jnp.full((iq.shape[0], topk_blocks), -jnp.inf, jnp.float32),
        jnp.zeros((iq.shape[0], topk_blocks), jnp.int32),
    )

    def scan_tile(
        carry: tuple[jax.Array, jax.Array], tile_idx: jax.Array
    ) -> tuple[tuple[jax.Array, jax.Array], None]:
        best_scores, best_ids = carry
        tile_start = tile_idx * tile_size

        def score_tile() -> tuple[jax.Array, jax.Array]:
            bids = tile_start + tile_offsets
            keys = updated_index.read(
                updated_index.slots(req, bids * ratio + ratio - 1),
                _POOLED_KEY_HEAD,
                index_head_dim,
            ).astype(matmul_dtype)
            keys = jnp.where((bids < max_visible)[:, None], keys, 0)
            dots = jnp.einsum(
                "mhd,bd->mhb",
                iq_m,
                keys,
                preferred_element_type=jnp.float32,
            )
            scores = jnp.maximum(dots, 0.0).sum(axis=1) * inv_sqrt_d
            scores = jnp.where(bids[None, :] < visible[:, None], scores, -jnp.inf)
            t_scores, t_local = jax.lax.top_k(scores, topk_blocks)
            all_scores = jnp.concatenate([best_scores, t_scores], axis=-1)
            all_ids = jnp.concatenate([best_ids, tile_start + t_local], axis=-1)
            m_scores, m_idx = jax.lax.top_k(all_scores, topk_blocks)
            return m_scores, jnp.take_along_axis(all_ids, m_idx, axis=-1)

        # Tiles past max(visible) are skipped without touching HBM.
        return (
            jax.lax.cond(tile_start < max_visible, score_tile, lambda: carry),
            None,
        )

    (_, top), _ = jax.lax.scan(scan_tile, init, jnp.arange(num_tiles, dtype=jnp.int32))
    return top


def _attend_one(
    args: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    *,
    main_rows: _PagedRows,
    kv_scales: jax.Array,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    ratio: int,
    scale: float,
    matmul_dtype: jnp.dtype,
) -> jax.Array:
    """Computes sparse GQA attention for one token over selected blocks + tail."""
    req, pos, top, qh = args
    group = num_heads // num_kv_heads
    k_heads = jnp.arange(num_kv_heads) * 2
    visible_blocks = (pos + 1) // ratio
    selected = (top[:, None] * ratio + jnp.arange(ratio)).reshape(-1)
    tail = visible_blocks * ratio + jnp.arange(ratio - 1)
    keep = jnp.concatenate([jnp.ones(selected.shape, bool), tail <= pos])
    slots = main_rows.slots(req, jnp.concatenate([selected, tail]))
    k = main_rows.read(slots, k_heads, head_dim)
    v = main_rows.read(slots, k_heads + 1, head_dim)
    # Zero masked tail slots so uninitialized fp8 NaNs cannot poison 0 * NaN.
    k = jnp.where(
        keep[:, None, None],
        (k.astype(jnp.float32) * kv_scales[0]).astype(matmul_dtype),
        0,
    )
    v = jnp.where(
        keep[:, None, None],
        (v.astype(jnp.float32) * kv_scales[1]).astype(matmul_dtype),
        0,
    )
    qg = qh.astype(matmul_dtype).reshape(num_kv_heads, group, head_dim)
    logits = jnp.where(
        keep,
        jnp.einsum("kgd,skd->kgs", qg, k, preferred_element_type=jnp.float32) * scale,
        -jnp.inf,
    )
    probs = jax.nn.softmax(logits, axis=-1).astype(matmul_dtype)
    return jnp.einsum(
        "kgs,skd->kgd", probs, v, preferred_element_type=jnp.float32
    ).reshape(num_heads, head_dim)


def _pad_chunks(arr: jax.Array, *, chunk_size: int, pad: int) -> jax.Array:
    if pad:
        arr = jnp.pad(arr, ((0, pad),) + ((0, 0),) * (arr.ndim - 1))
    return arr.reshape(-1, chunk_size, *arr.shape[1:])


def _run_sparse_attention(
    *,
    q: jax.Array,
    index_q: jax.Array,
    dense_out: jax.Array,
    request: jax.Array,
    positions: jax.Array,
    sparse: jax.Array,
    block_tables: jax.Array,
    main_pool: jax.Array,
    index_pool: jax.Array,
    kv_scales: jax.Array,
    num_reqs: int,
    num_tokens: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    index_head_dim: int,
    ratio: int,
    topk_blocks: int,
    scale: float,
    token_batch: int,
    block_tile: int,
) -> jax.Array:
    """Chunked tiled sparse attention replacing dense_out where sparse is True."""
    updated_index = _PagedRows(index_pool, block_tables, num_reqs)
    main_rows = _PagedRows(main_pool, block_tables, num_reqs)
    total_blocks = updated_index.max_tokens // ratio
    tile_size = min(max(block_tile, topk_blocks), total_blocks)
    num_tiles = math.ceil(total_blocks / tile_size)
    matmul_dtype = q.dtype
    chunk_size = min(num_tokens, token_batch)
    pad = (-num_tokens) % chunk_size

    def topk(req: jax.Array, visible: jax.Array, iq: jax.Array) -> jax.Array:
        return _topk_for_req(
            updated_index,
            req,
            visible,
            iq,
            ratio=ratio,
            topk_blocks=topk_blocks,
            tile_size=tile_size,
            num_tiles=num_tiles,
            matmul_dtype=matmul_dtype,
            index_head_dim=index_head_dim,
        )

    def attend(
        args: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> jax.Array:
        return _attend_one(
            args,
            main_rows=main_rows,
            kv_scales=kv_scales,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            ratio=ratio,
            scale=scale,
            matmul_dtype=matmul_dtype,
        )

    def one_tok(
        _: None,
        tok: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[None, jax.Array]:
        req, pos, iq, qh, sp, dout = tok

        def compute() -> jax.Array:
            top = topk(req, ((pos + 1) // ratio)[None], iq[None])[0]
            return attend((req, pos, top, qh)).astype(dense_out.dtype)

        return None, jax.lax.cond(sp, compute, lambda: dout)

    def run_chunk(
        _: None,
        chunk: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[None, jax.Array]:
        c_req, c_pos, c_iq, c_q, c_sp, c_dout = chunk

        def single_req() -> jax.Array:
            top = topk(c_req[0], (c_pos + 1) // ratio, c_iq)
            c_out = jax.lax.map(
                attend,
                (c_req, c_pos, top, c_q),
                batch_size=min(chunk_size, _SPARSE_ATTN_BATCH),
            )
            return jnp.where(c_sp[:, None, None], c_out.astype(dense_out.dtype), c_dout)

        def per_token() -> jax.Array:
            _, out = jax.lax.scan(
                one_tok, None, (c_req, c_pos, c_iq, c_q, c_sp, c_dout)
            )
            return out

        def compute_chunk() -> jax.Array:
            return jax.lax.cond(jnp.all(c_req == c_req[0]), single_req, per_token)

        return None, jax.lax.cond(jnp.any(c_sp), compute_chunk, lambda: c_dout)

    _, chunks_out = jax.lax.scan(
        run_chunk,
        None,
        (
            _pad_chunks(request, chunk_size=chunk_size, pad=pad),
            _pad_chunks(positions, chunk_size=chunk_size, pad=pad),
            _pad_chunks(index_q, chunk_size=chunk_size, pad=pad),
            _pad_chunks(q, chunk_size=chunk_size, pad=pad),
            _pad_chunks(sparse, chunk_size=chunk_size, pad=pad),
            _pad_chunks(dense_out, chunk_size=chunk_size, pad=pad),
        ),
    )
    return chunks_out.reshape(-1, num_heads, head_dim)[:num_tokens]


def _token_requests(
    query_start_loc: jax.Array, num_tokens: int
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Each token's request, its offset in the chunk, and whether it is real."""
    num_reqs = query_start_loc.shape[0] - 1
    tokens = jnp.arange(num_tokens, dtype=jnp.int32)
    request = jnp.clip(
        jnp.searchsorted(query_start_loc[1:], tokens, side="right"), 0, num_reqs - 1
    ).astype(jnp.int32)
    chunk_pos = tokens - query_start_loc[request]
    valid = tokens < query_start_loc[num_reqs]
    return request, chunk_pos, valid


class _PagedRows:
    """Token rows of an attention-shaped pool [pages, page, h2/pack, pack, D]."""

    def __init__(self, pool: jax.Array, block_tables: jax.Array, num_reqs: int) -> None:
        if pool.ndim != _POOL_NDIM:
            raise NotImplementedError(
                f"Qwen4Exp QSA requires a 5-D NHD KV pool, got {pool.shape}."
            )
        self.pool = pool
        self.page_tokens = pool.shape[1]
        self.tables = block_tables.reshape(num_reqs, -1)
        self.max_tokens = self.tables.shape[1] * self.page_tokens

    def slots(self, request: jax.Array, position: jax.Array) -> jax.Array:
        position = jnp.clip(position, 0, self.max_tokens - 1)
        page = self.tables[request, position // self.page_tokens]
        return page * self.page_tokens + position % self.page_tokens

    def read(self, slots: jax.Array, heads: int | jax.Array, dim: int) -> jax.Array:
        """Rows [..., (heads,) dim] at ``slots``; K of kv head h is 2h, V is 2h + 1."""
        pool = self.pool
        rows = pool.reshape(-1, *pool.shape[2:])[slots]
        pack = pool.shape[3]
        heads = jnp.asarray(heads)
        return rows[..., heads // pack, heads % pack, :dim]


def _write_index_rows(
    pool: jax.Array,
    slots: jax.Array,
    keys: jax.Array,
    values: jax.Array,
    num_kv_heads: int,
) -> jax.Array:
    """Write K = keys (head 0), V = values (head 1) to every kv head at slots."""
    num_tokens, dim = keys.shape
    groups, pack, width = pool.shape[2:]
    kv = jnp.stack([keys, values], axis=1)
    kv = jnp.tile(kv, (1, num_kv_heads, 1))
    kv = jnp.pad(kv, ((0, 0), (0, groups * pack - 2 * num_kv_heads), (0, width - dim)))
    # TODO(QSA): normalize_kv_cache_specs_for_tpu forces Attention caches to the
    # global kv_cache_dtype, so index_pool inherits unscaled fp8 under fp8 KV.
    # Keep index keys natively bf16 once a dedicated compact index spec lands.
    if pool.dtype == jnp.float8_e4m3fn:
        kv = jnp.clip(kv, -_FP8_MAX, _FP8_MAX)
    kv = kv.astype(pool.dtype).reshape(num_tokens, groups, pack, width)
    flat = pool.reshape(-1, groups, pack, width)
    return flat.at[slots].set(kv).reshape(pool.shape)


def _rms_norm(x: jax.Array, weight: jax.Array, eps: float) -> jax.Array:
    """GemmaRMSNorm in fp32: x / rms(x) * (1 + weight)."""
    x32 = x.astype(jnp.float32)
    x32 = x32 * jax.lax.rsqrt(jnp.mean(x32 * x32, axis=-1, keepdims=True) + eps)
    return (x32 * (1.0 + weight.astype(jnp.float32))).astype(x.dtype)


def _rope(x: jax.Array, cos_sin: jax.Array) -> jax.Array:
    """NeoX RoPE on the first ``cos_sin.shape[-1]`` dims using per-token rows."""
    rotary_dim = cos_sin.shape[-1]
    half = rotary_dim // 2
    cs = cos_sin.astype(jnp.float32)
    cos, sin = cs[:, :half], cs[:, half:]
    if x.ndim == _Q_NDIM:
        cos, sin = cos[:, None, :], sin[:, None, :]
    rot = x[..., :rotary_dim].astype(jnp.float32)
    x1, x2 = rot[..., :half], rot[..., half:]
    rot = jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)
    return jnp.concatenate([rot.astype(x.dtype), x[..., rotary_dim:]], axis=-1)
