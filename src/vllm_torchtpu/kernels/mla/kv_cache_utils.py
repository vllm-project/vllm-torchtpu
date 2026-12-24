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
"""Utilities for paged KV cache indexing and byte packing.

NOTE: Currently designed for 8-bit / FP8 KV caches (1 byte per element). We use
32-bit physical storage for SparseCore layout but the logical cache is still fp8
"""

import dataclasses
import enum

import jax
import jax.numpy as jnp
import torch
from torch_tpu._internal.pallas import pallas

# Both layouts store a token as 32-bit words: the native SparseCore cache holds
# them as uint32, the TensorCore-tiled cache as WORD_BYTES uint8 rows that
# `ref.bitcast(jnp.int32)` folds into one word row inside the kernel.
WORD_BYTES = 4
TILE_LANE_BYTES = 128  # lane width of a TensorCore tile, in bytes
# Minimum SparseCore indirect-gather width: 16 vector lanes of uint32 words.
SC_ROPE_ALIGN_BYTES = 16 * WORD_BYTES

# Sentinels for tokens that must not be written. JAX drops out-of-bounds
# scatters; the Pallas writers predicate on the sign instead.
OOB_PAGE = 2**30
SKIP_ROW = -1


class KVCacheLayout(enum.Enum):
    """Physical HBM layout of a paged KV cache.

    TENSORCORE: uint8, 2D-tiled. 4 sublanes fold into 32-bit words via hardware
    TC tiling.
    SPARSECORE: uint32, 1D-flat. The writer explicitly bit-packs `WORD_BYTES`
    byte bands into 32-bit words (pack_tokens) for native SC DMA.
    """

    SPARSECORE = "sparsecore"
    TENSORCORE = "tensorcore"


class KVCacheType(enum.Enum):
    """The type of a paged KV cache."""

    NOPE = "nope"
    ROPE = "rope"
    UNIFIED = "unified"


_LAYOUT_DTYPES = {
    KVCacheLayout.TENSORCORE: jnp.uint8,
    KVCacheLayout.SPARSECORE: jnp.uint32,
}


def align_to(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def _xla_unpadded_word_rows(rows: int) -> bool:
    """Whether `rows` 128-word rows per page avoid XLA `(8, 128)` tile padding."""
    return rows > 0 and (rows % 8 == 0 or (rows < 8 and (rows & (rows - 1)) == 0))


def get_dtype_bitwidth(dtype: jnp.dtype) -> int:
    return jax.dtypes.itemsize_bits(dtype)


def get_dtype_packing(dtype: jnp.dtype) -> int:
    bits = get_dtype_bitwidth(dtype)
    return 32 // bits


def get_kv_cache_shape(
    total_num_pages: int,
    page_size: int,
    kv_dim: int,
    kv_dtype: jnp.dtype | None = None,
    kv_packing: int | None = None,
) -> tuple[int, int, int, int]:
    """Computes padded 4D shape
    `(total_num_pages, page_size // kv_packing, kv_packing, kv_dim)`."""
    if kv_packing is None:
        assert kv_dtype is not None, "must pass kv_dtype if kv_packing is None"
        kv_packing = get_dtype_packing(kv_dtype)
    return (
        total_num_pages,
        align_to(page_size, kv_packing) // kv_packing,
        kv_packing,
        align_to(kv_dim, TILE_LANE_BYTES),
    )


@dataclasses.dataclass(frozen=True)
class SparseMLAKVCacheSpec:
    cache_type: KVCacheType
    layout: KVCacheLayout
    num_pages: int
    page_size: int
    head_dim: int
    kv_packing: int
    rope_dim: int = 0

    @classmethod
    def create(
        cls,
        cache_type: KVCacheType,
        layout: KVCacheLayout,
        num_pages: int,
        page_size: int,
        head_dim: int,
        kv_packing: int = 4,
        rope_dim: int = 0,
    ) -> "SparseMLAKVCacheSpec":
        """Builds a spec with the kernel's page/head-dim padding applied."""
        unpadded_head_dim = head_dim
        num_pages, packed_page_size, kv_packing, head_dim = get_kv_cache_shape(
            num_pages, page_size, head_dim, None, kv_packing
        )
        page_size = packed_page_size * kv_packing

        if cache_type is KVCacheType.UNIFIED:
            if layout is not KVCacheLayout.SPARSECORE:
                raise ValueError(
                    "Unified sparse-MLA KV cache requires KVCacheLayout.SPARSECORE, "
                    f"got {layout}"
                )
            head_dim = unpadded_head_dim
            if head_dim <= 0 or head_dim % WORD_BYTES != 0:
                raise ValueError(
                    f"Unified head_dim {head_dim} must be a positive multiple of "
                    f"{WORD_BYTES}"
                )
            if (
                rope_dim <= 0
                or rope_dim % SC_ROPE_ALIGN_BYTES != 0
                or rope_dim >= head_dim
            ):
                raise ValueError(
                    f"Unified rope_dim ({rope_dim}) must be a positive multiple of "
                    f"{SC_ROPE_ALIGN_BYTES} strictly less than head_dim ({head_dim})"
                )
            nope_dim = head_dim - rope_dim
            if nope_dim != WORD_BYTES * TILE_LANE_BYTES:
                raise ValueError(
                    f"Unified nope_dim ({nope_dim}) must equal "
                    f"{WORD_BYTES * TILE_LANE_BYTES}"
                )
            token_words = head_dim // WORD_BYTES
            page_words = page_size * token_words
            if page_words % TILE_LANE_BYTES != 0 or not _xla_unpadded_word_rows(
                page_words // TILE_LANE_BYTES
            ):
                raise ValueError(
                    f"Unified cache page_size={page_size}, head_dim={head_dim} "
                    f"({page_words} words) does not pack into unpadded "
                    f"(8, {TILE_LANE_BYTES}) XLA word rows"
                )
            return cls(
                cache_type=cache_type,
                layout=layout,
                num_pages=num_pages,
                page_size=page_size,
                head_dim=head_dim,
                kv_packing=kv_packing,
                rope_dim=rope_dim,
            )

        if cache_type is KVCacheType.ROPE and layout is KVCacheLayout.SPARSECORE:
            # Native SparseCore ROPE packs whole tokens into 128-word (512B)
            # rows at the 16-lane vector granularity (64B) rather than padding
            # each token to a 128B TensorCore lane row, whenever the resulting
            # per-page row count stays unpadded under XLA's (8, 128) HBM tile.
            row_bytes = WORD_BYTES * TILE_LANE_BYTES
            sc_head_dim = align_to(unpadded_head_dim, SC_ROPE_ALIGN_BYTES)
            if (
                0 < sc_head_dim <= TILE_LANE_BYTES
                and row_bytes % sc_head_dim == 0
                and page_size % (row_bytes // sc_head_dim) == 0
                and _xla_unpadded_word_rows(page_size // (row_bytes // sc_head_dim))
            ):
                head_dim = sc_head_dim

        if layout is KVCacheLayout.SPARSECORE:
            assert head_dim % WORD_BYTES == 0, (
                f"head_dim {head_dim} must be a multiple of {WORD_BYTES}"
            )
            if cache_type is KVCacheType.ROPE:
                row_bytes = WORD_BYTES * TILE_LANE_BYTES
                if (
                    head_dim > TILE_LANE_BYTES
                    or row_bytes % head_dim
                    or page_size % (row_bytes // head_dim)
                ):
                    raise ValueError(
                        f"SparseCore ROPE head_dim {head_dim} must not exceed "
                        f"{TILE_LANE_BYTES} or fail to divide {row_bytes}, and "
                        f"page_size {page_size} must hold whole {row_bytes}-byte rows"
                    )
        elif layout is KVCacheLayout.TENSORCORE and cache_type is KVCacheType.NOPE:
            assert head_dim == WORD_BYTES * TILE_LANE_BYTES, (
                f"NOPE TC head_dim {head_dim} must equal"
                f" {WORD_BYTES * TILE_LANE_BYTES}"
                f" ({WORD_BYTES * TILE_LANE_BYTES}B per token)"
            )

        return cls(
            cache_type=cache_type,
            layout=layout,
            num_pages=num_pages,
            page_size=page_size,
            head_dim=head_dim,
            kv_packing=kv_packing,
        )

    @property
    def jax_dtype(self) -> jax.typing.DTypeLike:
        return _LAYOUT_DTYPES[self.layout]

    @property
    def torch_dtype(self) -> torch.dtype:
        return pallas.JAX_TO_TORCH_DTYPE_MAP[jnp.dtype(self.jax_dtype)]

    @property
    def token_bytes(self) -> int:
        """Bytes reserved per token slot (assumes 1 byte/element for FP8)."""
        return self.head_dim

    @property
    def tokens_per_row(self) -> int:
        """Tokens sharing one `TILE_LANE_BYTES`-word row of a ROPE/SC cache."""
        return WORD_BYTES * TILE_LANE_BYTES // self.token_bytes

    @property
    def shape(self) -> tuple[int, ...]:
        if self.cache_type is KVCacheType.NOPE:
            if self.layout is KVCacheLayout.TENSORCORE:
                return (
                    self.num_pages,
                    self.page_size,
                    self.head_dim // TILE_LANE_BYTES,
                    TILE_LANE_BYTES,
                )
            return (self.num_pages, self.page_size, self.head_dim // WORD_BYTES)
        if self.cache_type is KVCacheType.ROPE:
            if self.layout is KVCacheLayout.TENSORCORE:
                return (
                    self.num_pages,
                    self.page_size // self.kv_packing,
                    self.kv_packing,
                    self.head_dim,
                )
            # `tokens_per_row` tokens of `head_dim // WORD_BYTES` words each
            # fill one 128-lane row, so the tiled HBM allocation carries no
            # per-token padding.
            return (
                self.num_pages,
                self.page_size // self.tokens_per_row,
                TILE_LANE_BYTES,
            )
        if self.cache_type is KVCacheType.UNIFIED:
            token_words = self.head_dim // WORD_BYTES
            return (
                self.num_pages,
                self.page_size * token_words // TILE_LANE_BYTES,
                TILE_LANE_BYTES,
            )
        raise ValueError(f"unsupported cache type {self.cache_type}")


def as_token_bytes(values: jax.Array, token_bytes: int) -> jax.Array:
    """`[num_tokens, n]` -> `[num_tokens, token_bytes]` uint8, zero-padded."""
    u8 = jax.lax.bitcast_convert_type(values, jnp.uint8).reshape(values.shape[0], -1)
    assert u8.shape[-1] <= token_bytes, (
        f"token is {u8.shape[-1]}B, more than the {token_bytes}B reserved for it"
    )
    pad = token_bytes - u8.shape[-1]
    return jnp.pad(u8, ((0, 0), (0, pad))) if pad else u8


def pack_tokens(values: jax.Array, token_bytes: int) -> jax.Array:
    """`[num_tokens, n]` -> `[num_tokens, token_bytes // WORD_BYTES]` uint32.

    Each word takes one byte from each of WORD_BYTES equal bands of the token,
    the same interleave `ref.bitcast(jnp.int32)` produces from uint8 rows.
    """
    assert token_bytes % WORD_BYTES == 0, (
        f"token_bytes ({token_bytes}) must be a multiple of {WORD_BYTES}"
    )
    u8 = as_token_bytes(values, token_bytes)
    bands = u8.reshape(u8.shape[0], WORD_BYTES, token_bytes // WORD_BYTES).astype(
        jnp.uint32
    )
    return bands[:, 0] | (bands[:, 1] << 8) | (bands[:, 2] << 16) | (bands[:, 3] << 24)


def pack_unified_tokens(
    kv_c_normed: jax.Array,
    k_pe: jax.Array,
    nope_bytes: int,
    rope_bytes: int,
) -> jax.Array:
    """Pack NOPE + ROPE latents into `[num_tokens, (nope + rope) // 4]` uint32."""
    return jnp.concatenate(
        [pack_tokens(kv_c_normed, nope_bytes), pack_tokens(k_pe, rope_bytes)],
        axis=-1,
    )


_SEARCHSORTED_MASK_MAX_ELEMS = 1 << 20


def _row_positions(
    num_tokens: int,
    seq_lens: jax.Array,
    query_start_loc: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Per-row `(token, sequence, global KV position, valid)`.

    `pos` counts back from `seq_lens`, which already includes this step's
    tokens, so a chunked-prefill continuation resumes at the right offset
    rather than at zero.

    Padded tokens index past the last sequence; `seq_id` is clamped so the
    gathers stay in bounds and `valid` is returned alongside so every caller
    masks them out the same way. Shared by the sharded and unsharded writers so
    they cannot drift into two different notions of where a row belongs.
    """
    num_seqs = seq_lens.shape[0]
    tok = jnp.arange(num_tokens, dtype=jnp.int32)
    boundaries = query_start_loc[1:]
    # On TPU, `jnp.searchsorted` lowers to a serial scalar-gather `while` loop.
    # For sorted integer `boundaries`, `searchsorted(boundaries, tok, side="right")`
    # is exact-equivalent to counting `boundaries <= tok` in a branchless vector
    # compare-and-sum, eliminating the while-loop across prefill, decode, and MTP.
    if num_tokens * num_seqs <= _SEARCHSORTED_MASK_MAX_ELEMS:
        seq_id = jnp.sum(boundaries[None, :] <= tok[:, None], axis=1, dtype=jnp.int32)
    else:
        seq_id = jnp.searchsorted(boundaries, tok, side="right").astype(jnp.int32)
    valid = tok < query_start_loc[-1]

    seq_id = jnp.minimum(seq_id, num_seqs - 1)
    q_len = query_start_loc[seq_id + 1] - query_start_loc[seq_id]
    pos = seq_lens[seq_id] - q_len + (tok - query_start_loc[seq_id])
    return tok, seq_id, pos, valid


def build_causal_window_indices(
    num_tokens: int,
    seq_lens: jax.Array,
    query_start_loc: jax.Array,
    window_size: int,
) -> jax.Array:
    """Build per-token causal sliding-window indices ``[pos, pos-1, ..., pos-(W-1)]``.

    Uses the exact same ``_row_positions`` rule as the KV cache writers so
    prefill, chunked prefill, and decode window lookups never drift from the
    written cache slots. Out-of-bounds positions (< 0) and padded tokens are
    masked with ``-1`` at the tail of each row (left-packed valid prefix).
    """
    _, _, pos, valid = _row_positions(num_tokens, seq_lens, query_start_loc)
    offsets = jnp.arange(0, -window_size, -1, dtype=jnp.int32)
    window = pos[:, None] + offsets[None, :]
    return jnp.where(valid[:, None] & (window >= 0), window, jnp.int32(-1))


def get_page_and_slot(
    num_tokens: int,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    page_size: int,
) -> tuple[jax.Array, jax.Array]:
    """Computes target (page, slot) in the paged KV cache for each token."""
    _, seq_id, pos, valid = _row_positions(num_tokens, seq_lens, query_start_loc)

    block_tables_2d = block_tables.reshape(seq_lens.shape[0], -1)
    max_pages_per_seq = block_tables_2d.shape[1]
    safe_page_idx = jnp.clip(pos // page_size, 0, max_pages_per_seq - 1)
    page = jnp.where(valid, block_tables_2d[seq_id, safe_page_idx], jnp.int32(OOB_PAGE))
    slot = jnp.where(valid, pos % page_size, 0)
    return page, slot


def get_dst_rows(
    num_tokens: int,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    page_size: int,
) -> jax.Array:
    """Computes flattened row indices for SparseCore scatter kernels."""
    page, slot = get_page_and_slot(
        num_tokens, seq_lens, block_tables, query_start_loc, page_size
    )
    return _dst_rows(page, slot, page_size)


def _dst_rows(page: jax.Array, slot: jax.Array, page_size: int) -> jax.Array:
    """(page, slot) -> flattened row, `SKIP_ROW` wherever `page` is `OOB_PAGE`."""
    return jnp.where(page < OOB_PAGE, page * page_size + slot, SKIP_ROW)


# ---------------------------------------------------------------------------
# Cache writers. The SparseCore Pallas kernel in `scatter.py` writes every
# layout it can express; the pure-jnp XLA scatter below covers the rest, and is
# the golden the kernel is checked against (no Pallas, so it runs on CPU).
# ---------------------------------------------------------------------------


def _scatter_rows(
    cache: jax.Array,
    spec: SparseMLAKVCacheSpec,
    values: jax.Array,
    page: jax.Array,
    slot: jax.Array,
) -> jax.Array:
    """Write each token's `values` into the (`page`, `slot`) it lands in."""
    if spec.layout is KVCacheLayout.TENSORCORE:
        src = as_token_bytes(values, spec.token_bytes)
        if spec.cache_type is KVCacheType.NOPE:
            return cache.at[page, slot].set(src.reshape(src.shape[0], *cache.shape[2:]))
        return cache.at[page, slot // spec.kv_packing, slot % spec.kv_packing].set(src)
    if spec.layout is KVCacheLayout.SPARSECORE:
        words = pack_tokens(values, spec.token_bytes)
        rows = cache.reshape(spec.num_pages, spec.page_size, -1)
        return rows.at[page, slot].set(words).reshape(cache.shape)

    raise ValueError(f"unsupported layout {spec.layout}")


def _check_inputs(
    kv_cache_nope: jax.Array,
    kv_cache_rope: jax.Array,
    kv_c_normed: jax.Array,
    nope_spec: SparseMLAKVCacheSpec,
    rope_spec: SparseMLAKVCacheSpec,
) -> None:
    """Assert the caches were allocated from the specs they are written with."""
    assert kv_c_normed.dtype == jnp.float8_e4m3fn, (
        f"sparse MLA kernel requires --kv-cache-dtype fp8 (got {kv_c_normed.dtype})"
    )
    assert kv_cache_nope.dtype == nope_spec.jax_dtype, (
        f"nope cache {kv_cache_nope.dtype} does not match its spec "
        f"{nope_spec.jax_dtype}"
    )
    assert kv_cache_rope.dtype == rope_spec.jax_dtype, (
        f"rope cache {kv_cache_rope.dtype} does not match its spec "
        f"{rope_spec.jax_dtype}"
    )
    assert kv_cache_nope.shape == nope_spec.shape, (
        f"nope cache {kv_cache_nope.shape} does not match its spec {nope_spec.shape}"
    )
    assert kv_cache_rope.shape == rope_spec.shape, (
        f"rope cache {kv_cache_rope.shape} does not match its spec {rope_spec.shape}"
    )
    assert nope_spec.page_size == rope_spec.page_size, (
        f"nope page size {nope_spec.page_size} != rope page size {rope_spec.page_size}"
    )


def update_sparse_mla_kv_cache(
    kv_cache_nope: jax.Array,
    kv_cache_rope: jax.Array,
    kv_c_normed: jax.Array,
    k_pe: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    *,
    nope_spec: SparseMLAKVCacheSpec,
    rope_spec: SparseMLAKVCacheSpec,
) -> tuple[jax.Array, jax.Array]:
    """Scatter this step's new MLA latents into the split sparse-MLA cache.

    Both nope layouts and rope/SPARSECORE go through the SparseCore Pallas
    writer. Rope/TENSORCORE falls back to the XLA scatter: its token is a single
    lane row, not the `WORD_BYTES` rows the TC sublane fold packs into a word.

    Args:
      kv_cache_nope: Nope cache, shaped and typed by `nope_spec`.
      kv_cache_rope: Rope cache, shaped and typed by `rope_spec`.
      kv_c_normed: This step's compressed KV latents (`[num_tokens, lkv_dim]`).
      k_pe: Decoupled RoPE keys (`[num_tokens, rope_dim]`).
      seq_lens: Per-sequence total KV length including the tokens being inserted
        in this step (`[num_seqs]`).
      block_tables: Flattened per-sequence-padded page table
        (`[num_seqs * pages_per_seq]`).
      query_start_loc: Cumulative new-token counts (`[num_seqs + 1]`).
      nope_spec: Layout descriptor the nope cache was allocated from.
      rope_spec: Layout descriptor the rope cache was allocated from.

    Returns:
      The updated (nope, rope) kv caches, same shapes/dtypes as the inputs.
    """
    _check_inputs(kv_cache_nope, kv_cache_rope, kv_c_normed, nope_spec, rope_spec)
    page, slot = get_page_and_slot(
        kv_c_normed.shape[0],
        seq_lens,
        block_tables,
        query_start_loc,
        nope_spec.page_size,
    )
    return _scatter_caches(
        kv_cache_nope,
        kv_cache_rope,
        kv_c_normed,
        k_pe,
        page,
        slot,
        nope_spec,
        rope_spec,
    )


def _scatter_caches(
    kv_cache_nope: jax.Array,
    kv_cache_rope: jax.Array,
    kv_c_normed: jax.Array,
    k_pe: jax.Array,
    page: jax.Array,
    slot: jax.Array,
    nope_spec: SparseMLAKVCacheSpec,
    rope_spec: SparseMLAKVCacheSpec,
) -> tuple[jax.Array, jax.Array]:
    """Write both caches at (`page`, `slot`), with Pallas wherever it can.

    Both nope layouts and rope/SPARSECORE go through the SparseCore Pallas
    writer; rope/TENSORCORE falls back to the XLA scatter. Shared by the
    unsharded and DCP writers, which differ only in how they derive
    (`page`, `slot`).
    """
    # Imported here, not at module scope: `scatter` imports this module back.
    from vllm_torchtpu.kernels.mla import scatter

    dst_rows = _dst_rows(page, slot, nope_spec.page_size)
    kv_cache_nope = scatter.scatter(
        kv_cache_nope, kv_c_normed, nope_spec, dst_rows=dst_rows
    )
    if rope_spec.layout is KVCacheLayout.SPARSECORE:
        kv_cache_rope = scatter.scatter(
            kv_cache_rope, k_pe, rope_spec, dst_rows=dst_rows
        )
    else:
        kv_cache_rope = _scatter_rows(kv_cache_rope, rope_spec, k_pe, page, slot)
    return kv_cache_nope, kv_cache_rope


def update_sparse_mla_kv_cache_jax(
    kv_cache_nope: jax.Array,
    kv_cache_rope: jax.Array,
    kv_c_normed: jax.Array,
    k_pe: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    *,
    nope_spec: SparseMLAKVCacheSpec,
    rope_spec: SparseMLAKVCacheSpec,
) -> tuple[jax.Array, jax.Array]:
    """Pure-XLA `update_sparse_mla_kv_cache`, for every layout.

    Needs no TPU, so it runs on CPU: this is the golden the SparseCore writer is
    checked against, and what `update_sparse_mla_kv_cache` falls back to for the
    layouts that writer cannot express. Same arguments and returns as it.
    """
    _check_inputs(kv_cache_nope, kv_cache_rope, kv_c_normed, nope_spec, rope_spec)
    page, slot = get_page_and_slot(
        kv_c_normed.shape[0],
        seq_lens,
        block_tables,
        query_start_loc,
        nope_spec.page_size,
    )
    return (
        _scatter_rows(kv_cache_nope, nope_spec, kv_c_normed, page, slot),
        _scatter_rows(kv_cache_rope, rope_spec, k_pe, page, slot),
    )


def update_sparse_mla_kv_cache_dcp(
    kv_cache_nope: jax.Array,
    kv_cache_rope: jax.Array,
    kv_c_normed: jax.Array,
    k_pe: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    dcp_rank: jax.Array,
    *,
    nope_spec: SparseMLAKVCacheSpec,
    rope_spec: SparseMLAKVCacheSpec,
    dcp_size: int,
    interleave_size: int,
) -> tuple[jax.Array, jax.Array]:
    """Scatter this step's MLA latents into a DCP position-sharded cache.

    The DCP twin of `update_sparse_mla_kv_cache`, and the reason DCP is cheap:
    under PCP the cache is replicated, so every rank must be handed *every*
    rank's new rows and the caller pays an all-gather to do it. Under DCP the
    queries are replicated, so `kv_c_normed`/`k_pe` are computed from a
    residual stream every rank already holds -- the rows are local to begin
    with and each rank simply masks its write down to the positions it owns.
    The all-gather disappears entirely rather than moving.

    Ownership is chunk-interleaved: a *virtual* page spans
    `page_size * dcp_size` positions, and rank `r` holds the
    `interleave_size`-sized chunk at offset `r * interleave_size` within each
    `dcp_size * interleave_size` cycle. `block_tables` therefore holds virtual
    page ordinals, resolved against this rank's own shard by
    `virtual % num_pages` -- the same resolution the readers do, which is what
    keeps the indexer cache, the latent cache and the top-k coordinates in one
    coordinate space and lets a global top-k index be handed to a rank as a
    plain local cache index.

    Rows owned by another rank are dropped by aiming them at an out-of-bounds
    page -- the same trick the unsharded scatter uses for padding, and it is
    why this needs no collective and no branch. The writes then go through the
    same SparseCore Pallas writer as the unsharded path, so the caches are
    updated in place in the layout the readers use.

    Must be called from inside a `shard_map`; `dcp_rank` is this shard's index
    along the DCP axis as traced data, so one compiled program serves every
    rank.

    Args:
      kv_cache_nope, kv_cache_rope: this rank's shards, shaped by the specs.
      kv_c_normed, k_pe: this step's rows, in request-major order. Identical on
        every rank; the mask, not the data, is what differs.
      seq_lens, block_tables, query_start_loc: global sequence coordinates,
        replicated. `block_tables` holds *virtual* page ordinals.
      dcp_rank: i32 scalar, this shard's DCP index.
      nope_spec, rope_spec: layout descriptors the shards were allocated from.
      dcp_size, interleave_size: the shard layout.

    Returns:
      The updated (nope, rope) shards, same shapes/dtypes as the inputs.
    """
    _check_inputs(kv_cache_nope, kv_cache_rope, kv_c_normed, nope_spec, rope_spec)
    page, slot = _get_dcp_page_and_slot(
        kv_c_normed.shape[0],
        seq_lens,
        block_tables,
        query_start_loc,
        dcp_rank,
        nope_spec=nope_spec,
        dcp_size=dcp_size,
        interleave_size=interleave_size,
    )
    return _scatter_caches(
        kv_cache_nope,
        kv_cache_rope,
        kv_c_normed,
        k_pe,
        page,
        slot,
        nope_spec,
        rope_spec,
    )


def update_sparse_mla_kv_cache_dcp_jax(
    kv_cache_nope: jax.Array,
    kv_cache_rope: jax.Array,
    kv_c_normed: jax.Array,
    k_pe: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    dcp_rank: jax.Array,
    *,
    nope_spec: SparseMLAKVCacheSpec,
    rope_spec: SparseMLAKVCacheSpec,
    dcp_size: int,
    interleave_size: int,
) -> tuple[jax.Array, jax.Array]:
    """Pure-XLA `update_sparse_mla_kv_cache_dcp`, for every layout.

    The DCP twin of `update_sparse_mla_kv_cache_jax`: runs on CPU, and is the
    golden the SparseCore DCP writer is checked against. Same arguments and
    returns as it.
    """
    _check_inputs(kv_cache_nope, kv_cache_rope, kv_c_normed, nope_spec, rope_spec)
    page, slot = _get_dcp_page_and_slot(
        kv_c_normed.shape[0],
        seq_lens,
        block_tables,
        query_start_loc,
        dcp_rank,
        nope_spec=nope_spec,
        dcp_size=dcp_size,
        interleave_size=interleave_size,
    )
    return (
        _scatter_rows(kv_cache_nope, nope_spec, kv_c_normed, page, slot),
        _scatter_rows(kv_cache_rope, rope_spec, k_pe, page, slot),
    )


def _check_unified_inputs(
    kv_cache: jax.Array,
    kv_c_normed: jax.Array,
    spec: SparseMLAKVCacheSpec,
) -> None:
    """Assert a unified sparse-MLA cache matches its spec."""
    assert spec.cache_type is KVCacheType.UNIFIED, (
        f"expected KVCacheType.UNIFIED, got {spec.cache_type}"
    )
    assert kv_c_normed.dtype == jnp.float8_e4m3fn, (
        f"sparse MLA kernel requires --kv-cache-dtype fp8 (got {kv_c_normed.dtype})"
    )
    assert kv_cache.dtype == spec.jax_dtype, (
        f"unified cache {kv_cache.dtype} does not match its spec {spec.jax_dtype}"
    )
    assert kv_cache.shape == spec.shape, (
        f"unified cache {kv_cache.shape} does not match its spec {spec.shape}"
    )


def _scatter_unified_rows(
    cache: jax.Array,
    spec: SparseMLAKVCacheSpec,
    kv_c_normed: jax.Array,
    k_pe: jax.Array,
    page: jax.Array,
    slot: jax.Array,
) -> jax.Array:
    """Pure-XLA unified scatter golden (runs on CPU and TPU)."""
    words = pack_unified_tokens(
        kv_c_normed, k_pe, spec.head_dim - spec.rope_dim, spec.rope_dim
    )
    rows = cache.reshape(spec.num_pages, spec.page_size, -1)
    return rows.at[page, slot].set(words).reshape(cache.shape)


def update_sparse_mla_unified_kv_cache(
    kv_cache: jax.Array,
    kv_c_normed: jax.Array,
    k_pe: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    *,
    spec: SparseMLAKVCacheSpec,
) -> jax.Array:
    """Scatter NOPE+ROPE latents into a unified SparseCore cache in one kernel."""
    from vllm_torchtpu.kernels.mla import scatter

    _check_unified_inputs(kv_cache, kv_c_normed, spec)
    dst_rows = get_dst_rows(
        kv_c_normed.shape[0], seq_lens, block_tables, query_start_loc, spec.page_size
    )
    return scatter.scatter_unified(kv_cache, kv_c_normed, k_pe, spec, dst_rows=dst_rows)


def update_sparse_mla_unified_kv_cache_jax(
    kv_cache: jax.Array,
    kv_c_normed: jax.Array,
    k_pe: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    *,
    spec: SparseMLAKVCacheSpec,
) -> jax.Array:
    """Pure-XLA golden for `update_sparse_mla_unified_kv_cache`."""
    _check_unified_inputs(kv_cache, kv_c_normed, spec)
    page, slot = get_page_and_slot(
        kv_c_normed.shape[0], seq_lens, block_tables, query_start_loc, spec.page_size
    )
    return _scatter_unified_rows(kv_cache, spec, kv_c_normed, k_pe, page, slot)


def update_sparse_mla_unified_kv_cache_dcp(
    kv_cache: jax.Array,
    kv_c_normed: jax.Array,
    k_pe: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    dcp_rank: jax.Array,
    *,
    spec: SparseMLAKVCacheSpec,
    dcp_size: int,
    interleave_size: int,
) -> jax.Array:
    """DCP single-kernel scatter into a unified SparseCore KV cache shard."""
    from vllm_torchtpu.kernels.mla import scatter

    _check_unified_inputs(kv_cache, kv_c_normed, spec)
    page, slot = _get_dcp_page_and_slot(
        kv_c_normed.shape[0],
        seq_lens,
        block_tables,
        query_start_loc,
        dcp_rank,
        nope_spec=spec,
        dcp_size=dcp_size,
        interleave_size=interleave_size,
    )
    dst_rows = _dst_rows(page, slot, spec.page_size)
    return scatter.scatter_unified(kv_cache, kv_c_normed, k_pe, spec, dst_rows=dst_rows)


def update_sparse_mla_unified_kv_cache_dcp_jax(
    kv_cache: jax.Array,
    kv_c_normed: jax.Array,
    k_pe: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    dcp_rank: jax.Array,
    *,
    spec: SparseMLAKVCacheSpec,
    dcp_size: int,
    interleave_size: int,
) -> jax.Array:
    """Pure-XLA golden for `update_sparse_mla_unified_kv_cache_dcp`."""
    _check_unified_inputs(kv_cache, kv_c_normed, spec)
    page, slot = _get_dcp_page_and_slot(
        kv_c_normed.shape[0],
        seq_lens,
        block_tables,
        query_start_loc,
        dcp_rank,
        nope_spec=spec,
        dcp_size=dcp_size,
        interleave_size=interleave_size,
    )
    return _scatter_unified_rows(kv_cache, spec, kv_c_normed, k_pe, page, slot)


def _get_dcp_page_and_slot(
    num_tokens: int,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    dcp_rank: jax.Array,
    *,
    nope_spec: SparseMLAKVCacheSpec,
    dcp_size: int,
    interleave_size: int,
) -> tuple[jax.Array, jax.Array]:
    """This rank's (page, slot) per token; `OOB_PAGE` for rows it does not own."""
    # `_check_inputs` asserts it equal to the rope page size, so one
    # (page, slot) addresses both caches.
    page_size = nope_spec.page_size
    if interleave_size % WORD_BYTES:
        raise ValueError(
            f"interleave_size={interleave_size} must be a multiple of "
            f"WORD_BYTES={WORD_BYTES}, or a rope tile -- which packs that many "
            "consecutive tokens into one word -- would straddle two ranks."
        )
    if page_size % interleave_size:
        raise ValueError(
            f"interleave_size={interleave_size} must divide "
            f"page_size={page_size}. Otherwise an interleave chunk straddles "
            "a page boundary and the local index a reader derives from the "
            "global position stops agreeing with the (page, slot) written "
            "here."
        )

    _, seq_id, pos, in_batch = _row_positions(num_tokens, seq_lens, query_start_loc)

    virtual_page_size = jnp.int32(page_size * dcp_size)
    cycle = jnp.int32(dcp_size * interleave_size)
    interleave = jnp.int32(interleave_size)
    offset = pos % virtual_page_size
    owner = (offset % cycle) // interleave
    slot = (offset // cycle) * interleave + (offset % interleave)

    # Virtual ordinal -> physical block in this rank's own shard, exactly as
    # the DCP readers resolve it.
    local_block_tables = jnp.mod(block_tables, jnp.int32(nope_spec.num_pages)).reshape(
        seq_lens.shape[0], -1
    )
    max_pages_per_seq = local_block_tables.shape[1]
    virtual_page = jnp.clip(pos // virtual_page_size, 0, max_pages_per_seq - 1)

    valid = jnp.logical_and(in_batch, owner == dcp_rank)
    page = jnp.where(
        valid, local_block_tables[seq_id, virtual_page], jnp.int32(OOB_PAGE)
    )
    return page, slot
