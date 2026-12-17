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
"""Pure JAX kernel for Qwen4Exp QSA (query-selected sparse attention).

The indexer cache has the two parts of the experimental QSA op in ``tokamax``:

* ``index_pool``: compressed keys, ``bfloat16[num_index_pages,
  blocks_per_index_page // 2, 2, index_head_dim]``. Block ``b`` of a page lives
  at ``[page, b // 2, b % 2]``. Pages are addressed through
  ``index_block_tables``, or through the main ``block_tables`` when that is
  ``None`` (then ``blocks_per_index_page == page_size // compress_ratio``).
* ``raw_ring``: recent raw keys, ``bfloat16[num_ring_slots, ring_size,
  index_head_dim]``. Each request owns one ring slot and keeps the raw key of
  position ``p`` at ``p % ring_size``. Only the raw keys of a still-open block
  are read back, so ``ring_size`` is a multiple of ``compress_ratio`` that
  covers the open block plus any speculative tokens that may be rejected.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp

# Chunk sizes bounding HBM/VMEM peak during tiled sparse attention.
SPARSE_TOKEN_BATCH = 64
_SPARSE_ATTN_BATCH = 8
SPARSE_BLOCK_TILE = 4096

_Q_NDIM = 3
_COS_SIN_NDIM = 2
_MAIN_POOL_NDIM = 5
_INDEX_POOL_NDIM = 4
_RAW_RING_NDIM = 3
# Compressed keys of an index page are packed in pairs along the sublane axis.
_INDEX_POOL_PACKING = 2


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
    raw_ring: jax.Array,
    index_cos_sin: jax.Array,
    pooled_cos_sin: jax.Array,
    k_norm_weight: jax.Array,
    kv_scales: jax.Array,
    num_kv_heads: int,
    compress_ratio: int,
    topk_blocks: int,
    scale: float,
    norm_eps: float,
    raw_ring_indices: jax.Array | None = None,
    index_block_tables: jax.Array | None = None,
    token_batch: int = SPARSE_TOKEN_BATCH,
    block_tile: int = SPARSE_BLOCK_TILE,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Plain-XLA QSA math; returns (output, updated index_pool, updated raw_ring).

    ``raw_ring_indices`` is the ``int32[num_reqs]`` ring slot of each request;
    ``None`` uses slot ``r`` for request ``r``. ``index_block_tables`` are the
    page tables of ``index_pool``; ``None`` shares ``block_tables``.
    """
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
    main_rows = _PagedRows(main_pool, block_tables, num_reqs)
    _validate_index_pool(index_pool, index_head_dim)
    _validate_raw_ring(raw_ring, index_head_dim, compress_ratio)
    _validate_index_metadata(
        index_block_tables, raw_ring_indices, raw_ring, num_reqs=num_reqs
    )
    if index_block_tables is None:
        _validate_shared_index_tables(index_pool, main_pool, compress_ratio)
        index_block_tables = block_tables
    index_q = _rope(index_q, index_cos_sin)
    request, chunk_pos, valid = _token_requests(query_start_loc, num_tokens)
    index_pool, raw_ring = _update_index_cache(
        _IndexPages(index_pool, index_block_tables, num_reqs),
        raw_ring,
        raw_ring_indices,
        request=request,
        chunk_pos=chunk_pos,
        valid=valid,
        positions=positions,
        raw_keys=raw_keys,
        pooled_cos_sin=pooled_cos_sin,
        k_norm_weight=k_norm_weight,
        ratio=compress_ratio,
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
            main_rows=main_rows,
            updated_index=_IndexPages(index_pool, index_block_tables, num_reqs),
            kv_scales=kv_scales,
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
    return out, index_pool, raw_ring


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


def _validate_index_pool(index_pool: jax.Array, index_head_dim: int) -> None:
    """Requires a non-empty bfloat16 [pages, blocks // 2, 2, index_D] pool."""
    if (
        index_pool.ndim != _INDEX_POOL_NDIM
        or index_pool.shape[2:] != (_INDEX_POOL_PACKING, index_head_dim)
        or index_pool.shape[0] <= 0
        or index_pool.shape[1] <= 0
    ):
        raise ValueError(
            "index_pool must be a non-empty [num_index_pages, "
            f"blocks_per_index_page // {_INDEX_POOL_PACKING}, "
            f"{_INDEX_POOL_PACKING}, {index_head_dim}], got {index_pool.shape}."
        )
    if index_pool.dtype != jnp.bfloat16:
        raise ValueError(f"index_pool must be bfloat16, got {index_pool.dtype}.")


def _validate_shared_index_tables(
    index_pool: jax.Array, main_pool: jax.Array, ratio: int
) -> None:
    """Requires one index page per main page when block tables are shared."""
    num_pages, page_size = main_pool.shape[:2]
    if page_size % (ratio * _INDEX_POOL_PACKING):
        raise ValueError(
            "index_pool shares block_tables with main_pool, so the main page "
            f"size ({page_size}) must hold a multiple of {_INDEX_POOL_PACKING} "
            f"compressed blocks of compress_ratio={ratio} tokens."
        )
    if index_pool.shape[0] < num_pages:
        raise ValueError(
            "index_pool shares block_tables with main_pool, so it needs at "
            f"least {num_pages} pages, got {index_pool.shape[0]}."
        )
    blocks_per_page = page_size // ratio
    if _INDEX_POOL_PACKING * index_pool.shape[1] != blocks_per_page:
        raise ValueError(
            "index_pool shares block_tables with main_pool, so "
            f"blocks_per_index_page must be {blocks_per_page} (page_size // "
            f"compress_ratio), got {_INDEX_POOL_PACKING * index_pool.shape[1]}."
        )


def _validate_raw_ring(raw_ring: jax.Array, index_head_dim: int, ratio: int) -> None:
    """Requires a bfloat16 [slots, ring_size, index_D] ring, ring_size % ratio == 0."""
    if raw_ring.ndim != _RAW_RING_NDIM or raw_ring.shape[2] != index_head_dim:
        raise ValueError(
            f"raw_ring must be [num_ring_slots, ring_size, {index_head_dim}], "
            f"got {raw_ring.shape}."
        )
    if raw_ring.dtype != jnp.bfloat16:
        raise ValueError(f"raw_ring must be bfloat16, got {raw_ring.dtype}.")
    num_ring_slots, ring_size = raw_ring.shape[:2]
    if num_ring_slots <= 0 or ring_size <= 0 or ring_size % ratio:
        raise ValueError(
            "raw_ring needs num_ring_slots > 0 and ring_size a positive multiple "
            f"of compress_ratio={ratio}, got {raw_ring.shape}."
        )


def _validate_index_metadata(
    index_block_tables: jax.Array | None,
    raw_ring_indices: jax.Array | None,
    raw_ring: jax.Array,
    *,
    num_reqs: int,
) -> None:
    """Validates the optional index page tables and ring slot indices."""
    if index_block_tables is not None and (
        index_block_tables.dtype != jnp.int32
        or index_block_tables.size == 0
        or index_block_tables.size % num_reqs
    ):
        raise ValueError(
            f"index_block_tables must be int32 [{num_reqs}, index_pages_per_seq] "
            f"(or flattened), got {index_block_tables.dtype}"
            f"{list(index_block_tables.shape)}."
        )
    if raw_ring_indices is None:
        # Request ``r`` uses slot ``r``, so every request needs its own slot.
        if raw_ring.shape[0] < num_reqs:
            raise ValueError(
                f"raw_ring needs at least {num_reqs} slots when raw_ring_indices "
                f"is None, got {raw_ring.shape[0]}."
            )
    elif raw_ring_indices.shape != (num_reqs,) or raw_ring_indices.dtype != jnp.int32:
        raise ValueError(
            f"raw_ring_indices must be int32 [{num_reqs}], got "
            f"{raw_ring_indices.dtype}{list(raw_ring_indices.shape)}."
        )


def _update_index_cache(
    index: _IndexPages,
    raw_ring: jax.Array,
    raw_ring_indices: jax.Array | None,
    *,
    request: jax.Array,
    chunk_pos: jax.Array,
    valid: jax.Array,
    positions: jax.Array,
    raw_keys: jax.Array,
    pooled_cos_sin: jax.Array,
    k_norm_weight: jax.Array,
    ratio: int,
    norm_eps: float,
) -> tuple[jax.Array, jax.Array]:
    """Writes this step's completed compressed keys, then its recent raw keys.

    A valid token that completes a block (``(pos + 1) % ratio == 0``) pools the
    block's raw keys, which come from this step or, for positions written in
    earlier steps, from its ring slot. The ring is read before it is written.
    A block that needs earlier keys from a slot outside the ring is not
    written, rather than pooling another slot's keys.

    Returns:
        ``(index_pool, raw_ring)``, updated.
    """
    raw_k = raw_keys.astype(jnp.bfloat16)
    num_ring_slots = raw_ring.shape[0]
    ring_slots = _ring_slots(raw_ring_indices, request, num_ring_slots)
    groups, needs_ring = _raw_groups(
        raw_k,
        raw_ring,
        ring_slots,
        chunk_pos=chunk_pos,
        positions=positions,
        ratio=ratio,
    )
    pooled = _rope(
        _rms_norm(groups.astype(jnp.float32).mean(axis=1), k_norm_weight, norm_eps),
        pooled_cos_sin,
    )
    closes = (
        valid
        & ((positions + 1) % ratio == 0)
        # Blocks that straddle steps need a valid ring slot for earlier keys.
        & ((ring_slots < num_ring_slots) | ~needs_ring)
    )
    index_pool = index.write(
        request, positions // ratio, pooled.astype(jnp.bfloat16), closes
    )
    raw_ring = _write_ring(
        raw_ring, raw_k, ring_slots, request=request, valid=valid, positions=positions
    )
    return index_pool, raw_ring


def _ring_slots(
    raw_ring_indices: jax.Array | None, request: jax.Array, num_ring_slots: int
) -> jax.Array:
    """Each token's ring slot, or ``num_ring_slots`` if its request has none.

    Scatters with ``mode="drop"`` skip that out-of-range slot.
    """
    slots = request if raw_ring_indices is None else raw_ring_indices[request]
    return jnp.where((slots >= 0) & (slots < num_ring_slots), slots, num_ring_slots)


def _raw_groups(
    raw_k: jax.Array,
    raw_ring: jax.Array,
    ring_slots: jax.Array,
    *,
    chunk_pos: jax.Array,
    positions: jax.Array,
    ratio: int,
) -> tuple[jax.Array, jax.Array]:
    """Collects the ``ratio`` raw keys ending at each token.

    Keys of earlier tokens of this step are taken from ``raw_k``; older keys
    from the token's ring slot, which still holds them because the ring is
    only written after this read.

    Returns:
        ``(groups, needs_ring)``: bfloat16 ``[T, ratio, index_D]`` raw keys of
        positions ``pos - ratio + 1 .. pos`` (unspecified for incomplete
        groups), and ``bool[T]`` whether any of them comes from the ring.
    """
    num_ring_slots, ring_size = raw_ring.shape[:2]
    # The token's own key always comes from ``raw_k``; only the ``ratio - 1``
    # earlier positions (oldest first) may come from the ring.
    back = jnp.arange(ratio - 1, 0, -1, dtype=jnp.int32)
    in_step = chunk_pos[:, None] >= back
    token = jnp.arange(raw_k.shape[0], dtype=jnp.int32)[:, None]
    step_rows = raw_k[jnp.maximum(token - back, 0)]
    ring_rows = raw_ring[
        jnp.minimum(ring_slots, num_ring_slots - 1)[:, None],
        (positions[:, None] - back) % ring_size,
    ]
    earlier = jnp.where(in_step[..., None], step_rows, ring_rows)
    groups = jnp.concatenate([earlier, raw_k[:, None]], axis=1)
    return groups, ~jnp.all(in_step, axis=1)


def _write_ring(
    raw_ring: jax.Array,
    raw_k: jax.Array,
    ring_slots: jax.Array,
    *,
    request: jax.Array,
    valid: jax.Array,
    positions: jax.Array,
) -> jax.Array:
    """Writes the last ``ring_size`` raw keys of each request to its ring slot.

    Only a request's last ``ring_size`` tokens of this step are written, so the
    writes never collide. Writes to slots outside the ring are dropped.
    """
    num_ring_slots, ring_size = raw_ring.shape[:2]
    num_tokens = raw_k.shape[0]
    if ring_size >= num_tokens:
        in_tail = jnp.ones((num_tokens,), jnp.bool_)
    else:
        # Token ``t + ring_size`` (static shift) ends ``t``'s tail unless it
        # is a real token of the same request.
        next_valid = jnp.pad(valid[ring_size:], (0, ring_size))
        next_request = jnp.pad(request[ring_size:], (0, ring_size))
        in_tail = ~(next_valid & (next_request == request))
    write = valid & (positions >= 0) & in_tail
    slots = jnp.where(write, ring_slots, num_ring_slots)
    return raw_ring.at[slots, positions % ring_size].set(raw_k, mode="drop")


def _topk_for_req(
    updated_index: _IndexPages,
    req: jax.Array,
    visible: jax.Array,
    iq: jax.Array,
    *,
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
            keys = updated_index.read(req, bids).astype(matmul_dtype)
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
    main_rows: _PagedRows,
    updated_index: _IndexPages,
    kv_scales: jax.Array,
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
    total_blocks = updated_index.total_blocks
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
    """Token rows of the main KV pool [pages, page, h2/pack, pack, D]."""

    def __init__(self, pool: jax.Array, block_tables: jax.Array, num_reqs: int) -> None:
        if pool.ndim != _MAIN_POOL_NDIM:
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


class _IndexPages:
    """Compressed keys of an index pool [pages, blocks // 2, 2, index_D]."""

    def __init__(self, pool: jax.Array, tables: jax.Array, num_reqs: int) -> None:
        self.pool = pool
        self.blocks_per_page = _INDEX_POOL_PACKING * pool.shape[1]
        self.tables = tables.reshape(num_reqs, -1)
        self.total_blocks = self.tables.shape[1] * self.blocks_per_page

    def read(self, request: jax.Array, blocks: jax.Array) -> jax.Array:
        """bfloat16 keys [..., index_D] of logical ``blocks`` of ``request``.

        Blocks past the page table and page IDs outside the pool are clamped;
        callers mask them.
        """
        blocks = jnp.clip(blocks, 0, self.total_blocks - 1)
        pages = self.tables[request, blocks // self.blocks_per_page]
        pages = jnp.clip(pages, 0, self.pool.shape[0] - 1)
        return self.pool[self._key_index(pages, blocks)]

    def write(
        self, request: jax.Array, blocks: jax.Array, keys: jax.Array, mask: jax.Array
    ) -> jax.Array:
        """The pool with ``keys`` written at ``blocks`` where ``mask`` is set.

        Negative blocks, blocks past the page table and page IDs outside the
        pool are dropped.
        """
        num_pages, table_width = self.pool.shape[0], self.tables.shape[1]
        table_cols = blocks // self.blocks_per_page
        pages = self.tables[request, jnp.clip(table_cols, 0, table_width - 1)]
        in_bounds = (
            mask
            & (blocks >= 0)
            & (table_cols < table_width)
            & (pages >= 0)
            & (pages < num_pages)
        )
        # Page ``num_pages`` is out of range, so ``mode="drop"`` skips it.
        pages = jnp.where(in_bounds, pages, num_pages)
        index = self._key_index(pages, jnp.maximum(blocks, 0))
        return self.pool.at[index].set(keys, mode="drop")

    def _key_index(
        self, pages: jax.Array, blocks: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Pool index of ``blocks``: block ``b`` of a page is at ``[b // 2, b % 2]``."""
        offsets = blocks % self.blocks_per_page
        return pages, offsets // _INDEX_POOL_PACKING, offsets % _INDEX_POOL_PACKING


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
