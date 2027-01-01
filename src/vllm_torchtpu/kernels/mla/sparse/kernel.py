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
"""TPU-Friendly MLA Ragged Paged Attention kernel - GLM5.2 DeepSeek Sparse Attention."""

import functools
from collections.abc import Callable
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.mla import kv_cache_utils
from vllm_torchtpu.kernels.mla.sparse import causal_dense, dsa_gather, native_sc_gather

DEFAULT_VMEM_LIMIT_BYTES = 100 * 1024 * 1024
TENSORCORE_CACHE_LAYOUT = "tensorcore"
SPARSECORE_CACHE_LAYOUT = "sparsecore"
DEFAULT_GATHER_AND_ATTENTION_CHUNK_SIZE = 64
DEFAULT_ATTENTION_KERNEL_BATCH_SIZE = 16
# Atoms the native SparseCore gather keeps in flight in its DMA ring; 0 serves
# the gather with its nested `emit_pipeline` instead.
DEFAULT_SPARSECORE_GATHER_RING_SLOTS = 4
# The native SparseCore gather's unit, which `topk_cap` must be a multiple of.
GATHER_ATOM_ROWS = native_sc_gather.OCCURRENCES_PER_ATOM
# Rows per indirect DMA of the NoPE-only DMA-ring gather, when they divide the
# chunk's rows (else GATHER_ATOM_ROWS).
NOPE_RING_ATOM_ROWS = 2 * GATHER_ATOM_ROWS
# NoPE-only attention fetches a batch's gathered rows as this many DMAs, each
# waited just before its first token, so compute starts after the first piece
# (decode chunks run one grid step; larger ones also prefetch the next batch).
NOPE_BKV_DMA_PIECES = 4
# Decode chunks' NoPE ring gather: from four live rows on, 3 ring slots of
# atoms of a row's top-k / 8 rows (272 at GLM-5.3's 2176, the widest that fit
# 3 slots in subcore VMEM) beat 4 slots of 128-row atoms; fewer rows keep the
# narrow atoms, which spread them over more owners. One tpu7x rank's gather,
# narrow vs wide: 16 rows 19.07 vs 16.44 us, 4 rows 7.76 vs 6.34; 2 rows 5.73
# vs 6.26, 1 row 4.62 vs 5.96.
NOPE_DECODE_WIDE_RING = (8, 3, 4)  # (atoms a row, ring slots, min live rows)
# NoPE-only chunks of at most this many tokens (decode, as the mHC decode
# seams) declare less VMEM than the default budget, which is more than the
# core has, and a cost estimate: XLA's memory-space assignment can then keep
# the weights of the projections after the attention (W_UV, o_proj) in VMEM
# across the call instead of reading them from HBM.
SMALL_CHUNK_VMEM_TOKENS = 64
# They declare the larger of their need (`_decode_nope_vmem_and_cost`) and the
# core's VMEM less this reserve: room for the projection weights (10 MiB per
# layer for GLM-5.3 at 8 heads, which this value is tuned for) but not for a
# 16-row chunk's gathered keys (17 MiB at topk 2176), which XLA otherwise
# copies into VMEM after the gather, an exposed DMA.
SMALL_CHUNK_VMEM_RESERVE_BYTES = 16 * 1024 * 1024
# A masked-dense step's SparseCore selection bitmap is built in this many row
# parts, each attended as soon as it is built.
MASKED_DENSE_BITMAP_PARTS = 2


def _decode_nope_vmem_and_cost(
    scratch_shapes: list[Any],
    *,
    chunk_size: int,
    num_q_heads: int,
    topk: int,
    head_dim: int,
    kv_row_bytes: int,
    q_row_bytes: int,
) -> tuple[int, pl.CostEstimate]:
    """(VMEM needed, cost estimate) of a decode NoPE attention call.

    The VMEM needed is the scratch plus what the kernel body keeps live per
    token: the unpacked gathered keys of the current and the previous token
    (``kv_row_bytes`` each) and their f32 ``[num_q_heads, topk]`` scores,
    probabilities and exponentials, plus 512 KiB. On tpu7x at 16-64 tokens the
    least margin that compiled was 2.5 MiB at 8 heads and 3 MiB at 32 heads
    (topk 2176), against 3.0 and 4.2 MiB from this rule.
    """
    scratch = sum(
        int(np.prod(s.shape)) * jnp.dtype(s.dtype).itemsize
        for s in scratch_shapes
        if s.memory_space == pltpu.VMEM
    )
    live = 2 * kv_row_bytes + 2 * 3 * num_q_heads * topk * 4 + 512 * 1024
    # Gathered keys in, queries in and outputs out; QK and PV matmuls.
    cost = pl.CostEstimate(
        flops=4 * chunk_size * num_q_heads * topk * head_dim,
        transcendentals=chunk_size * num_q_heads * topk,
        bytes_accessed=chunk_size * (kv_row_bytes + 2 * q_row_bytes),
    )
    return scratch + live, cost


def cdiv(a, b):
    assert b != 0
    return (a + b - 1) // b


def align_to(x, a):
    return cdiv(x, a) * a


def get_dtype_bitwidth(dtype):
    return jax.dtypes.itemsize_bits(dtype)


def get_dtype_packing(dtype):
    bits = get_dtype_bitwidth(dtype)
    return 32 // bits


def _largest_divisor(x: int, cap: int) -> int:
    """Largest divisor of ``x`` that is <= ``cap``."""
    for candidate in range(min(x, cap), 0, -1):
        if x % candidate == 0:
            return candidate
    return 1


_GATHER_PAGE_CHUNK = 128
# Token tiles of `prepare_gather_indices`, largest first.
PREPARE_GATHER_BLOCK_TOKENS = (64, 32, 16, 8)


def _floor_divmod_const(x: jax.Array, d: int) -> tuple[jax.Array, jax.Array]:
    """Computes exact integer `(x // d, x % d)` without hardware integer division.

    TPU vector units lack a native vector `idiv` instruction. This function
    emulates floor div/mod with maximum efficiency:
    - Powers of 2: Uses bitwise shift (`>>`) and bitmask (`&`).
    - Arbitrary integers: Uses a reciprocal float32 multiplication followed by
      a remainder refinement and a ±1 clamp to guarantee bit-exact results.

    Args:
        x: Input int32 tensor of arbitrary shape.
        d: Static positive integer divisor (must be > 0).

    Returns:
        A tuple `(quotient, remainder)` where `quotient = x // d` and
        `remainder = x % d`, both int32 arrays with exact floor semantics.
    """
    # Fast path: powers of 2 (e.g., page_size = 256) use bitwise operations.
    if d & (d - 1) == 0:
        shift = d.bit_length() - 1
        return lax.shift_right_arithmetic(x, jnp.int32(shift)), x & jnp.int32(d - 1)

    # General path: reciprocal float32 multiplication.
    inv = np.float32(1.0 / d)
    q = jnp.floor(x.astype(jnp.float32) * inv).astype(jnp.int32)
    r = x - q * jnp.int32(d)
    q2 = jnp.floor(r.astype(jnp.float32) * inv).astype(jnp.int32)
    q = q + q2
    r = r - q2 * jnp.int32(d)
    lo = r < 0
    q = jnp.where(lo, q - 1, q)
    r = jnp.where(lo, r + jnp.int32(d), r)
    hi = r >= d
    q = jnp.where(hi, q + 1, q)
    r = jnp.where(hi, r - jnp.int32(d), r)
    return q, r


def _capped_window_indices_kernel(
    live_windows_ref,  # i32[1] (scalar prefetch; sizes the grid)
    windows_ref,  # i32[block_tokens, padded_pps] page-table row per token
    topk_ref,  # i32[block_tokens, topk_cap] one window of the logical top-k
    out_ref,  # i32[block_tokens, topk_cap] its physical rows
    *,
    block_tokens: int,
    chunk_size: int,
    topk: int,
    topk_cap: int,
    page_size: int,
    pages_per_seq: int,
    total_num_pages: int,
    dead_atom_rows: int,
):
    """Translates logical top-k slots to physical memory rows for one tile.

    Executes on TPU vector cores for a single (window `w`, chunk `c`, tile `tb`).
    - Valid slots: looks up their physical page in the page table.
    - Empty slots (-1): hashes them to pseudo-random physical rows using primes
      to prevent memory bank conflicts on SparseCore during gathering."""
    del live_windows_ref
    w = pl.program_id(0)
    c = pl.program_id(1)
    tb = pl.program_id(2)
    idx = topk_ref[...]
    is_padding = idx == -1

    # 1. Translate logical index -> (logical sequence page, token offset within page).
    seq_page, token_offset = _floor_divmod_const(idx, page_size)
    logical = jnp.clip(seq_page, 0, pages_per_seq - 1)

    # 2. Look up the physical page from the sequence's page table.
    # Processed in chunks of _GATHER_PAGE_CHUNK to stay within vector register limits.
    page = jnp.zeros_like(logical)
    for pc in range(windows_ref.shape[1] // _GATHER_PAGE_CHUNK):
        window_chunk = windows_ref[
            :, pc * _GATHER_PAGE_CHUNK : (pc + 1) * _GATHER_PAGE_CHUNK
        ]
        local = logical - pc * _GATHER_PAGE_CHUNK
        gathered = jnp.take_along_axis(
            window_chunk, jnp.clip(local, 0, _GATHER_PAGE_CHUNK - 1), axis=1
        )
        page = jnp.where((local >= 0) & (local < _GATHER_PAGE_CHUNK), gathered, page)

    # 3. Handle empty padding slots (-1) with pseudo-random scattering.
    # If all -1s read row 0, SparseCore would bottleneck on memory bank 0.
    # Multiplying unique slot coordinates by large primes hashes -1s uniformly.
    row = (
        c * chunk_size
        + tb * block_tokens
        + lax.broadcasted_iota(jnp.int32, idx.shape, 0)
    )
    col = w * topk_cap + lax.broadcasted_iota(jnp.int32, idx.shape, 1)
    flat_element_index = row * topk + col

    _, scattered_page = _floor_divmod_const(
        flat_element_index * 104729, total_num_pages
    )
    _, scattered_offset = _floor_divmod_const(flat_element_index * 15485863, page_size)

    # Use the real page/offset for valid slots; use scattered values for -1 padding.
    page = jnp.where(is_padding, scattered_page, page)
    token_offset = jnp.where(is_padding, scattered_offset, token_offset)

    # 4. Write physical row (page * page_size + offset) straight into output layout.
    physical = page * page_size + token_offset
    if dead_atom_rows:
        # Runs of `dead_atom_rows` slots wholly at or past the row's live count
        # hold only padding: mark them -1 for the gather to skip.
        kv_len = jnp.sum((~is_padding).astype(jnp.int32), axis=1, keepdims=True)
        atom_start = col // dead_atom_rows * dead_atom_rows
        physical = jnp.where(atom_start < kv_len, physical, -1)
    out_ref[...] = physical


def prepare_capped_window_indices(
    topk_indices: jax.Array,  # i32[num_tokens, topk]
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    live_windows: jax.Array,  # i32[] in [1, topk // topk_cap]
    *,
    chunk_size: int,
    topk_cap: int,
    page_size: int,
    total_num_pages: int,
    block_tokens: int | None = None,
    dead_atom_rows: int = 0,
    num_live_tokens: jax.Array | None = None,
) -> jax.Array:
    """Launches the TPU kernel to translate logical slots to physical rows.

    This function configures and launches the `_capped_window_indices_kernel`.
    By sizing the Pallas grid dimension to `live_windows` (typically 1), it only
    translates slots for windows that will actually be read by the gather,
    leaving unneeded windows unwritten.

    Args:
        topk_indices: Shape [num_tokens, topk]. Logical token positions to gather.
        page_indices: Flattened page table mapping logical pages to physical pages.
        cu_q_lens: Cumulative query token count per sequence (ragged boundaries).
        live_windows: Scalar from `capped_live_windows` determining how many
          512-slot windows to translate (1 to 4).
        chunk_size: Attention chunk size (e.g. 256).
        topk_cap: Window capacity (e.g. 512).
        page_size: Tokens per physical page (e.g. 256).
        total_num_pages: Total physical cache pages allocated.
        block_tokens: Token sub-tile size inside each chunk (e.g. 16 or 32).
        dead_atom_rows: If nonzero (one window only), runs of this many slots
          wholly at or past a token's live-slot count are written as -1, which
          the NoPE ring gather skips (`skip_dead_atoms`).
        num_live_tokens: If given (one chunk only), only the token tiles
          holding rows below it are translated; later rows are left unwritten.

    Returns:
        Array of shape [num_chunks * num_windows * chunk_size, topk_cap]
        containing physical cache rows formatted directly in the layout
        expected by the downstream SparseCore gather.
    """
    num_tokens, topk = topk_indices.shape
    if num_tokens % chunk_size or topk % topk_cap:
        raise ValueError(
            f"num_tokens ({num_tokens}) and topk ({topk}) must be multiples of "
            f"chunk_size ({chunk_size}) and topk_cap ({topk_cap})"
        )
    if block_tokens is None:
        block_tokens = next((b for b in (32, 16, 8) if chunk_size % b == 0), chunk_size)
    if chunk_size % block_tokens:
        raise ValueError(
            f"block_tokens ({block_tokens}) must divide chunk_size ({chunk_size})"
        )
    num_windows = topk // topk_cap
    if dead_atom_rows and (num_windows != 1 or topk % dead_atom_rows):
        raise ValueError(
            f"dead_atom_rows ({dead_atom_rows}) needs one window whose width "
            f"({topk_cap}) it divides"
        )
    num_chunks = num_tokens // chunk_size
    blocks_per_chunk = chunk_size // block_tokens
    grid_blocks = blocks_per_chunk
    if num_live_tokens is not None:
        if num_chunks != 1:
            raise ValueError("num_live_tokens needs a single chunk")
        # At least one tile: no empty grid.
        grid_blocks = jnp.clip(
            (num_live_tokens + block_tokens - 1) // block_tokens, 1, blocks_per_chunk
        )
    max_num_seqs = cu_q_lens.shape[0] - 1
    pages_per_seq = page_indices.shape[0] // max_num_seqs

    # Align page table width to vector register boundaries (_GATHER_PAGE_CHUNK).
    padded_pps = align_to(pages_per_seq, _GATHER_PAGE_CHUNK)
    page_table = page_indices.reshape(max_num_seqs, pages_per_seq)
    if padded_pps != pages_per_seq:
        page_table = jnp.pad(page_table, ((0, 0), (0, padded_pps - pages_per_seq)))

    # Associate each token with its sequence ID to look up its page table row:
    # the sequence ends at or below the token, counted over [tokens, seqs]
    # (`jnp.repeat` lowers to a slow gather on TPU). Padding rows take the
    # last sequence, as `jnp.repeat` pads them.
    rows = jnp.arange(num_tokens, dtype=jnp.int32)
    seq_ids_segment = jnp.minimum(
        jnp.sum(rows[:, None] >= cu_q_lens[None, 1:], axis=1, dtype=jnp.int32),
        max_num_seqs - 1,
    )
    windows = page_table[seq_ids_segment]  # i32[num_tokens, padded_pps]

    def token_block(w, c, tb, lw):
        del w, lw
        return c * blocks_per_chunk + tb

    kernel = functools.partial(
        _capped_window_indices_kernel,
        block_tokens=block_tokens,
        chunk_size=chunk_size,
        topk=topk,
        topk_cap=topk_cap,
        page_size=page_size,
        pages_per_seq=pages_per_seq,
        total_num_pages=total_num_pages,
        dead_atom_rows=dead_atom_rows,
    )
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[
                # Spec 0: Page table for this token block
                pl.BlockSpec(
                    (block_tokens, padded_pps),
                    lambda w, c, tb, lw: (token_block(w, c, tb, lw), 0),
                ),
                # Spec 1: Top-k indices for this token block
                pl.BlockSpec(
                    (block_tokens, topk_cap),
                    lambda w, c, tb, lw: (token_block(w, c, tb, lw), w),
                ),
            ],
            # Direct-in-place write: places output straight into windowed chunk layout.
            out_specs=pl.BlockSpec(
                (block_tokens, topk_cap),
                lambda w, c, tb, lw: ((c * num_windows + w) * blocks_per_chunk + tb, 0),
            ),
            grid=(live_windows, num_chunks, grid_blocks),
        ),
        out_shape=jax.ShapeDtypeStruct(
            (num_chunks * num_windows * chunk_size, topk_cap), jnp.int32
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary", "arbitrary"),
            disable_bounds_checks=True,
        ),
        name="capped_window_indices",
    )(jnp.reshape(live_windows, (1,)).astype(jnp.int32), windows, topk_indices)


def capped_live_windows(
    kv_lens: jax.Array,  # i32[num_tokens]
    token_end: jax.Array,  # i32[]
    *,
    chunk_size: int,
    kernel_batch_size: int,
    topk_cap: int,
    num_windows: int,
) -> jax.Array:
    """Calculates how many `topk_cap` (512-slot) windows the capped path must process.

    Instead of blindly gathering all possible windows (e.g., 4 windows = 2,048 slots),
    this function inspects all active query tokens in the batch and finds the
    maximum number of windows required by any single token.

    Args:
        kv_lens: Array of shape [num_tokens] containing the number of valid KV
            cache entries each query token owns on this DCP rank.
        token_end: Scalar integer marking the end of real tokens in the buffer.
            Tokens at or beyond this index are padding.
        chunk_size: Token chunk size processed per attention loop step (e.g., 256).
        kernel_batch_size: Hardware execution tile size (e.g., 8 or 16 rows)
            processed together by the TPU vector units.
        topk_cap: Capacity of a single window (e.g., 512 slots).
        num_windows: Maximum number of windows possible (e.g., 4 for 2,048 slots).

    Returns:
        A scalar i32 in the range [1, num_windows].
        - 1 if all active tokens fit within the first window (<= topk_cap keys).
        - >1 only if at least one active token overflows into later windows.
        The window prep translates this many windows per chunk, and no chunk's
        gather reaches past them.
    """
    num_tokens = kv_lens.shape[0]

    # Map each token to its offset and start position within its chunk.
    local = np.arange(num_tokens, dtype=np.int32) % chunk_size
    start = np.arange(num_tokens, dtype=np.int32) - local

    # Count how many real tokens fall within each chunk before hitting token_end.
    valid_rows = jnp.clip(token_end - start, 0, chunk_size)

    # Round up valid rows to the hardware tile size (kernel_batch_size)
    # because TPU vector units execute complete tiles, not individual rows.
    grid_rows = (valid_rows + kernel_batch_size - 1) // kernel_batch_size
    grid_rows = grid_rows * kernel_batch_size

    # Compute windows needed per token:
    # - If inside the active hardware grid: ceil(kv_len / topk_cap).
    # - Outside it (padding, rows the grid never reaches): 1, so they never raise
    #   the bound.
    token_windows = jnp.where(
        local < grid_rows,
        (jnp.maximum(kv_lens, 1) + topk_cap - 1) // topk_cap,
        1,
    )

    # The worst case over all active tokens, clamped to [1, num_windows].
    return jnp.clip(jnp.max(token_windows), 1, num_windows).astype(jnp.int32)


def _attention_kernel(
    # Prefetch
    kv_lens_ref,  # [max_num_tokens] valid top-k count per query token
    start_end_seq_idx_ref,  # [2] (start_seq_idx, end_seq_idx)
    sem_ids_ref,  # [2] (bi_sem_idx, bo_sem_idx)
    # Input
    q_hbm_ref,  # [max_num_tokens, num_q_heads, head_dim]
    # [num_tokens, topk * WORD_BYTES, TILE_LANE_BYTES] (gathered, raw tiles)
    cache_kv_nope_hbm_ref,
    cache_kv_rope_hbm_ref,  # [num_tokens, topk, rope_dim] (gathered)
    # Output (+ scratch) refs are positional and their count depends on
    # `return_lse`, so they arrive packed and are unpacked below.
    *refs,
    sm_scale: float,
    k_scale: float = 1.0,
    batch_size: int = 1,
    preserve_suffix: bool = False,
    return_lse: bool = False,
    sparsecore_layout: bool = False,
    capped_windows: int | None = None,
    split_q: bool = False,
    lse_lane_dense: bool = False,
    bkv_pieces: int = 1,
    skip_empty_tail: bool = False,
):
    # Split-q mode (`split_q`): `q_hbm_ref` holds q_nope only and the rope
    # part arrives as a separate input `q_pe_hbm_ref` (first of `refs`), with
    # its own VMEM double buffer (last scratch ref). The two are joined and
    # zero-padded in VMEM, so the scores see exactly the operand the caller's
    # concat used to build. The output is q_nope's width and aliases it.
    #
    # Lane-dense lse (`lse_lane_dense`): `lse_hbm_ref` is f32[tokens, heads]
    # and the blse buffer f32[2, bsz, heads]; each token's [heads, 1] column
    # is moved to a row exactly (a masked max) before it is stored.

    # Paths with split_q and lase_lance_dense should be the default but kept
    # as False to maintain compatibility with existing code paths. Some clean up
    # work can be done later.
    #
    # Capped mode (`capped_windows` = W set, SparseCore layout only): the
    # gathered buffers hold W windows of `bkv_sz` rows per token, window-major
    # (`[W * chunk, bkv_sz, ...]`), and the pipelined body attends window 0
    # exactly like the uncapped path. Tokens with more than `bkv_sz` live rows
    # are recomputed over all their windows by an online-softmax fix-up with
    # double-buffered window DMAs (two-slot scratch trails the usual scratch).
    # NoPE-only (`cache_kv_rope_hbm_ref is None`, qk_rope_head_dim=0): no RoPE
    # input, VMEM buffers or DMAs; the key is the 512-wide latent alone.
    # `bkv_pieces` > 1 (NoPE-only) splits each batch's key fetch into that many
    # DMAs on semaphore rows past the four (five with lse) above, each waited
    # right before its first token.
    nope_only = cache_kv_rope_hbm_ref is None
    assert bkv_pieces == 1 or nope_only
    q_pe_hbm_ref = None
    bq_pe_x2_ref = None
    if split_q:
        q_pe_hbm_ref = refs[0]  # [max_num_tokens, num_q_heads, rope_dim]
        bq_pe_x2_ref = refs[-1]  # [2, bsz, num_q_heads, rope_dim]
        refs = refs[1:-1]
    fix_refs = None
    if capped_windows is not None:
        assert sparsecore_layout
        fix_refs = refs[-6:]
        refs = refs[:-6]
    if return_lse:
        (
            _lse_in_hbm_ref,  # aliased with lse_hbm_ref; never read
            o_hbm_ref,  # [max_num_tokens, num_q_heads, head_dim]
            lse_hbm_ref,  # f32[max_num_tokens, num_q_heads, 1]
            bkv_nope_x2_ref,  # [2, bsz, topk * WORD_BYTES, TILE_LANE_BYTES]
            bkv_rope_x2_ref,  # [2, bsz, topk, rope_dim]
            bq_x2_ref,  # [2, bsz, num_q_heads, head_dim]
            bo_x2_ref,  # [2, bsz, num_q_heads, head_dim]
            blse_x2_ref,  # f32[2, bsz, num_q_heads, 1]
            sems,  # [5 + key pieces, 2]
        ) = refs
    else:
        (
            o_hbm_ref,
            bkv_nope_x2_ref,
            bkv_rope_x2_ref,
            bq_x2_ref,
            bo_x2_ref,
            sems,  # [4 + key pieces, 2]
        ) = refs
        lse_hbm_ref = None
        blse_x2_ref = None

    assert q_hbm_ref.shape == o_hbm_ref.shape
    assert batch_size % bkv_pieces == 0
    piece_rows = batch_size // bkv_pieces
    piece_sem_row = 5 if return_lse else 4

    num_tokens, num_q_heads, head_dim = q_hbm_ref.shape
    # Width of the stored output (q_nope's in split-q mode, else head_dim).
    o_dim = head_dim
    if split_q:
        assert q_pe_hbm_ref is not None
        head_dim = align_to(head_dim + q_pe_hbm_ref.shape[-1], 128)
    nope_dim = kv_cache_utils.WORD_BYTES * kv_cache_utils.TILE_LANE_BYTES
    assert kv_lens_ref.shape[0] == num_tokens
    bkv_sz = (
        cache_kv_nope_hbm_ref.shape[1]
        if sparsecore_layout
        else cache_kv_nope_hbm_ref.shape[1] // kv_cache_utils.WORD_BYTES
    )

    q_dtype = q_hbm_ref.dtype
    q_packing = get_dtype_packing(q_dtype)
    # Validate against the KV dtype.
    assert o_hbm_ref.dtype == q_dtype

    assert head_dim % 128 == 0
    assert num_q_heads % q_packing == 0

    start_seq_idx = start_end_seq_idx_ref[0]
    end_seq_idx = start_end_seq_idx_ref[1]
    if preserve_suffix:
        prefix_end = start_end_seq_idx_ref[2]
    if skip_empty_tail:
        # Leaving out the last row needs one key DMA for the batch (no piece
        # semaphore left unwaited) and a batch of two (only its last row dead).
        assert not preserve_suffix and batch_size == 2 and bkv_pieces == 1
        live_end = start_end_seq_idx_ref[2]

    batch_start_seq_idx = start_seq_idx + pl.program_id(0) * batch_size
    batch_end_seq_idx = batch_start_seq_idx + batch_size - 1

    def attention_step1_qk_softmax(
        q,  # [num_q_heads, head_dim]
        kv,  # [bkv_sz, head_dim] <- Correspond to data from bkv_*_x2_ref
        kv_len,  # i32[] number of valid (non "-1") top-k rows in kv
    ):
        assert len(q.shape) == 2
        assert len(kv.shape) == 2
        assert q.shape[0] % num_q_heads == 0
        assert q.shape[1] == head_dim
        assert kv.shape == (bkv_sz, head_dim)

        # Single-block softmax: each query attends exactly one gathered kv
        # block, so no FlashAttention running-max/rescale state (GLM-5.2 DSA
        # has no SWA or sinks). The step1/step2 split only interleaves VPU
        # and MXU work across batch entries.
        s = jnp.einsum("nd,md->nm", q, kv, preferred_element_type=jnp.float32)
        s *= sm_scale
        if k_scale != 1.0:
            s *= k_scale

        # Mask scores past kv_len (the "-1" tail): zeroing the keys alone is
        # not enough -- a zeroed key still scores 0 and inflates the softmax
        # denominator whenever kv_len << topk.
        kv_span = lax.broadcasted_iota(jnp.int32, s.shape, 1)
        s = jnp.where(kv_span < kv_len, s, jnp.finfo(jnp.float32).min)

        m = jnp.max(s, axis=1, keepdims=True)
        p = jnp.exp(s - m)
        l_sum = jnp.sum(p, axis=1, keepdims=True)

        # `m` is needed only to reconstruct the log-sum-exp for a cross-shard
        # merge; the single-device path drops it.
        return p, l_sum, m

    def attention_step2_pv(
        p,
        kv,
        l_sum,
    ):
        pv = jnp.einsum("nm,md->nd", p, kv, preferred_element_type=jnp.float32)

        # We use `k_scale` for the PV step as well since MLA uses a shared
        # compressed latent for k/v and k_scale ~= v_scale.
        # TODO: Add a separate v_scale param and apply it to the
        # PV step.
        if k_scale != 1.0:
            pv *= k_scale

        out = (
            lax.div(pv, l_sum)
            if q_dtype == jnp.float32
            else (pv * pl.reciprocal(l_sum, approx=True)).astype(q_dtype)
        )
        return out

    def _async_copy(src, dst, sem, wait):
        cp = pltpu.make_async_copy(src, dst, sem)
        if wait:
            cp.wait()
        else:
            cp.start()

    def _bkv_piece_copy(seq_idx_start, bkv_sem_idx, piece):
        first = seq_idx_start - start_seq_idx + piece * piece_rows
        return pltpu.make_async_copy(
            cache_kv_nope_hbm_ref.at[pl.ds(first, piece_rows)],
            bkv_nope_x2_ref.at[bkv_sem_idx, pl.ds(piece * piece_rows, piece_rows)],
            sems.at[piece_sem_row + piece, bkv_sem_idx],
        )

    def _fetch_bkv_batch(seq_idx_start, bkv_sem_idx, *, wait=False):
        if bkv_pieces > 1:
            for piece in range(bkv_pieces):
                cp = _bkv_piece_copy(seq_idx_start, bkv_sem_idx, piece)
                if wait:
                    cp.wait()
                else:
                    cp.start()
            return
        sem_nope = sems.at[0, bkv_sem_idx]
        sem_rope = sems.at[3, bkv_sem_idx]

        bkv_nope_vmem_ref = bkv_nope_x2_ref.at[bkv_sem_idx, :]
        bkv_rope_vmem_ref = None if nope_only else bkv_rope_x2_ref.at[bkv_sem_idx, :]

        # The index into cache_kv_hbm_ref should be relative to the current
        # chunk.
        page_idx_start = seq_idx_start - start_seq_idx
        if not wait:
            _async_copy(
                cache_kv_nope_hbm_ref.at[pl.ds(page_idx_start, batch_size)],
                bkv_nope_vmem_ref,
                sem_nope,
                wait,
            )
            if not nope_only:
                _async_copy(
                    cache_kv_rope_hbm_ref.at[pl.ds(page_idx_start, batch_size)],
                    bkv_rope_vmem_ref,
                    sem_rope,
                    wait,
                )
        else:
            dst_nope = bkv_nope_vmem_ref
            _async_copy(src=dst_nope, dst=dst_nope, sem=sem_nope, wait=True)
            if not nope_only:
                dst_rope = bkv_rope_vmem_ref
                _async_copy(src=dst_rope, dst=dst_rope, sem=sem_rope, wait=True)

    def _fetch_bq_batch(seq_idx_start, bq_sem_idx, *, wait=False):
        sem = sems.at[1, bq_sem_idx]
        bq_vmem_ref = bq_x2_ref.at[bq_sem_idx, :]

        if not wait:
            _async_copy(
                q_hbm_ref.at[pl.ds(seq_idx_start, batch_size)],
                bq_vmem_ref,
                sem,
                wait,
            )
            if split_q:
                # Same semaphore; the waits below mirror both starts.
                _async_copy(
                    q_pe_hbm_ref.at[pl.ds(seq_idx_start, batch_size)],
                    bq_pe_x2_ref.at[bq_sem_idx, :],
                    sem,
                    wait,
                )
        else:
            _async_copy(src=bq_vmem_ref, dst=bq_vmem_ref, sem=sem, wait=True)
            if split_q:
                assert bq_pe_x2_ref is not None
                bq_pe_vmem_ref = bq_pe_x2_ref.at[bq_sem_idx, :]
                _async_copy(src=bq_pe_vmem_ref, dst=bq_pe_vmem_ref, sem=sem, wait=True)

    def _send_bo_batch(seq_idx_start, bo_sem_idx, *, wait=False):
        sem = sems.at[2, bo_sem_idx]
        vmem_ref = bo_x2_ref.at[bo_sem_idx, :]

        if preserve_suffix:
            # Split routing owns only the prefix, including in the last
            # rounded batch. Leave suffix queries untouched in HBM.
            rows = jnp.minimum(batch_size, prefix_end - seq_idx_start)
            _async_copy(
                vmem_ref.at[pl.ds(0, rows)],
                o_hbm_ref.at[pl.ds(seq_idx_start, rows)],
                sem,
                wait,
            )
            return

        if not wait:
            _async_copy(
                vmem_ref,
                o_hbm_ref.at[pl.ds(seq_idx_start, batch_size)],
                sem,
                wait,
            )
        else:
            _async_copy(src=vmem_ref, dst=vmem_ref, sem=sem, wait=True)

    def _send_blse_batch(seq_idx_start, bo_sem_idx, *, wait=False):
        assert blse_x2_ref is not None and lse_hbm_ref is not None
        sem = sems.at[4, bo_sem_idx]
        vmem_ref = blse_x2_ref.at[bo_sem_idx, :]

        if not wait:
            _async_copy(
                vmem_ref,
                lse_hbm_ref.at[pl.ds(seq_idx_start, batch_size)],
                sem,
                wait,
            )
        else:
            _async_copy(src=vmem_ref, dst=vmem_ref, sem=sem, wait=True)

    def start_fetch_bkv_batch(seq_idx_start, bkv_sem_idx):
        return _fetch_bkv_batch(seq_idx_start, bkv_sem_idx)

    def wait_fetch_bkv_batch(seq_idx_start, bkv_sem_idx):
        return _fetch_bkv_batch(seq_idx_start, bkv_sem_idx, wait=True)

    def start_fetch_bq_batch(seq_idx_start, bq_sem_idx):
        return _fetch_bq_batch(seq_idx_start, bq_sem_idx)

    def wait_fetch_bq_batch(seq_idx_start, bq_sem_idx):
        return _fetch_bq_batch(seq_idx_start, bq_sem_idx, wait=True)

    def start_send_bo_batch(seq_idx_start, bo_sem_idx):
        return _send_bo_batch(seq_idx_start, bo_sem_idx)

    def wait_send_bo_batch(seq_idx_start, bo_sem_idx):
        return _send_bo_batch(seq_idx_start, bo_sem_idx, wait=True)

    def load_bq(bq_sem_idx, batch_idx):
        q = bq_x2_ref.at[bq_sem_idx, batch_idx][...]
        if split_q:
            # The caller's concat + zero pad, rebuilt in VMEM.
            q = jnp.concatenate([q, bq_pe_x2_ref.at[bq_sem_idx, batch_idx][...]], -1)
            if q.shape[-1] < head_dim:
                q = jnp.pad(q, ((0, 0), (0, head_dim - q.shape[-1])))
        return q

    def store_blse(bo_sem_idx, batch_idx, lse_col):
        """Stores one token's f32[num_q_heads, 1] log-sum-exp column."""
        assert blse_x2_ref is not None
        if not lse_lane_dense:
            blse_x2_ref.at[bo_sem_idx, batch_idx][...] = lse_col
            return
        # Heads from sublanes to lanes, exactly: each column of the masked
        # [heads, heads] tile holds one live entry, the rest -inf.
        eye_shape = (num_q_heads, num_q_heads)
        eye = lax.broadcasted_iota(jnp.int32, eye_shape, 0) == (
            lax.broadcasted_iota(jnp.int32, eye_shape, 1)
        )
        row = jnp.max(
            jnp.where(eye, jnp.broadcast_to(lse_col, eye_shape), -jnp.inf),
            axis=0,
            keepdims=True,
        )
        tile_ref = blse_x2_ref.at[bo_sem_idx]  # [bsz, num_q_heads]
        if isinstance(batch_idx, int):
            tile_ref[pl.ds(batch_idx, 1), :] = row
        else:
            pick = lax.broadcasted_iota(jnp.int32, tile_ref.shape, 0) == batch_idx
            tile_ref[...] = jnp.where(pick, row, tile_ref[...])

    def rope_rows(bkv_sem_idx, batch_idx):
        if nope_only:
            return None
        return bkv_rope_x2_ref.at[bkv_sem_idx, batch_idx]

    def load_bkv(bkv_sem_idx, batch_idx):
        return unpack_bkv(
            bkv_nope_x2_ref.at[bkv_sem_idx, batch_idx],
            rope_rows(bkv_sem_idx, batch_idx),
            lambda: kv_lens_ref[batch_start_seq_idx + batch_idx],
        )

    def unpack_bkv(bkv_nope_ref, bkv_rope_ref, get_kv_len):
        bkv_nope = bkv_nope_ref[...]
        if bkv_rope_ref is None:
            # NoPE-only (qk_rope_head_dim=0, SparseCore layout): the key is the
            # latent alone, its "-1" tail (see below) zeroed on the packed rows.
            assert sparsecore_layout
            return kv_cache_utils.unpack_token_rows(bkv_nope, get_kv_len())
        if sparsecore_layout:
            # Native SC returns one uint32[128] row per token. Bitcasting
            # expands the packed byte lanes before folding them into the
            # logical 512-byte NOPE vector.
            bkv_nope = pltpu.bitcast(bkv_nope, jnp.uint8)
        bkv_nope = bkv_nope.reshape(bkv_sz, nope_dim)
        bkv_nope = pltpu.bitcast(bkv_nope, jnp.float8_e4m3fn)

        bkv_rope = bkv_rope_ref[...]
        if sparsecore_layout:
            # The native gather's delta-swap produces four-token grouped
            # uint32[128] rows. Expanding their byte lanes recovers one
            # contiguous 128-byte row per selected token.
            bkv_rope = pltpu.bitcast(bkv_rope, jnp.uint8)
            bkv_rope = bkv_rope.reshape(bkv_sz, 128)
        bkv_rope = pltpu.bitcast(bkv_rope, jnp.float8_e4m3fn)
        bkv = jnp.concatenate([bkv_nope, bkv_rope], axis=-1)

        # Pad kv (576) to q's 128-aligned head_dim (640); the padded dims are
        # no-ops in the einsums since q's padded dims are also zero.
        if bkv.shape[-1] < head_dim:
            bkv = jnp.pad(bkv, ((0, 0), (0, head_dim - bkv.shape[-1])))

        # Zero keys beyond kv_len: the "-1" tail is gathered from scattered
        # pages and can decode to fp8 NaN; score masking zeroes the weights,
        # but 0 * NaN = NaN in the PV einsum, so the data must be finite too.
        kv_len = get_kv_len()
        k_span = lax.broadcasted_iota(jnp.int32, bkv.shape, 0)
        bkv = jnp.where(k_span < kv_len, bkv, 0)
        return bkv

    def fixup_capped_overflow(bi_sem_idx, bo_sem_idx):
        """Recompute tokens with more than `bkv_sz` live rows (capped mode).

        The pipelined body attended only window 0 of such a token. This pass
        redoes it over windows `0 .. cdiv(kv_len, bkv_sz) - 1` with an online
        softmax: window 0 from the VMEM slot the body just read (the next
        batch prefetches into the other slot), window j >= 1 from gathered row
        `j * chunk + (seq - start)` into a two-slot scratch, the DMA of window
        j + 1 started before window j is computed. Overwrites the token's `bo`
        and `blse` entries before they are sent. Tokens within `bkv_sz` skip it.
        """
        assert fix_refs is not None and capped_windows is not None
        fix_nope_ref, fix_rope_ref, fix_m_ref, fix_l_ref, fix_acc_ref, fix_sems = (
            fix_refs
        )
        f32_min = jnp.finfo(jnp.float32).min
        chunk_rows = cache_kv_nope_hbm_ref.shape[0] // capped_windows

        def window_copies(local_idx, j, slot):
            row = j * chunk_rows + local_idx
            nope_copy = pltpu.make_async_copy(
                cache_kv_nope_hbm_ref.at[row],
                fix_nope_ref.at[slot],
                fix_sems.at[0, slot],
            )
            if nope_only:
                return (nope_copy,)
            return (
                nope_copy,
                pltpu.make_async_copy(
                    cache_kv_rope_hbm_ref.at[row],
                    fix_rope_ref.at[slot],
                    fix_sems.at[1, slot],
                ),
            )

        def accumulate(q, kv, rem):
            s = jnp.einsum("nd,md->nm", q, kv, preferred_element_type=jnp.float32)
            s *= sm_scale
            if k_scale != 1.0:
                s *= k_scale
            kv_span = lax.broadcasted_iota(jnp.int32, s.shape, 1)
            s = jnp.where(kv_span < rem, s, f32_min)
            m_prev = fix_m_ref[...]
            m_new = jnp.maximum(m_prev, jnp.max(s, axis=1, keepdims=True))
            p = jnp.exp(s - m_new)
            alpha = jnp.exp(m_prev - m_new)
            fix_l_ref[...] = alpha * fix_l_ref[...] + jnp.sum(p, axis=1, keepdims=True)
            fix_acc_ref[...] = alpha * fix_acc_ref[...] + jnp.einsum(
                "nm,md->nd", p, kv, preferred_element_type=jnp.float32
            )
            fix_m_ref[...] = m_new

        def fix_token(batch_idx, carry):
            seq_idx = batch_start_seq_idx + batch_idx
            kv_len = kv_lens_ref[seq_idx]

            @pl.when(kv_len > bkv_sz)
            def _fix():
                local_idx = seq_idx - start_seq_idx
                num_windows = cdiv(kv_len, bkv_sz)
                for cp in window_copies(local_idx, 1, 1):
                    cp.start()
                q = load_bq(bi_sem_idx, batch_idx)
                fix_m_ref[...] = jnp.full(fix_m_ref.shape, f32_min, jnp.float32)
                fix_l_ref[...] = jnp.zeros(fix_l_ref.shape, jnp.float32)
                fix_acc_ref[...] = jnp.zeros(fix_acc_ref.shape, jnp.float32)
                accumulate(
                    q,
                    unpack_bkv(
                        bkv_nope_x2_ref.at[bi_sem_idx, batch_idx],
                        rope_rows(bi_sem_idx, batch_idx),
                        lambda: kv_len,
                    ),
                    kv_len,
                )

                def window(j, window_carry):
                    slot = lax.rem(j, 2)

                    @pl.when(j + 1 < num_windows)
                    def _prefetch_next():
                        for cp in window_copies(local_idx, j + 1, 1 - slot):
                            cp.start()

                    for cp in window_copies(local_idx, j, slot):
                        cp.wait()
                    rem = kv_len - j * bkv_sz
                    kv = unpack_bkv(
                        fix_nope_ref.at[slot],
                        None if nope_only else fix_rope_ref.at[slot],
                        lambda: rem,
                    )
                    accumulate(q, kv, rem)
                    return window_carry

                lax.fori_loop(1, num_windows, window, 0)
                l_sum = fix_l_ref[...]
                pv = fix_acc_ref[...]
                if k_scale != 1.0:
                    pv *= k_scale
                out = (
                    lax.div(pv, l_sum)
                    if q_dtype == jnp.float32
                    else (pv * pl.reciprocal(l_sum, approx=True)).astype(q_dtype)
                )
                bo_x2_ref.at[bo_sem_idx, batch_idx][...] = out[:, :o_dim]
                if return_lse:
                    store_blse(bo_sem_idx, batch_idx, fix_m_ref[...] + jnp.log(l_sum))

            return carry

        lax.fori_loop(0, batch_size, fix_token, 0)

    def process():
        def get_next_seq_ids(seq_idx, bi_sem_idx):
            next_seq_idx = seq_idx + batch_size
            next_bi_sem_idx = lax.select(bi_sem_idx == 0, 1, 0)
            return next_seq_idx, next_bi_sem_idx

        bi_sem_idx = sem_ids_ref[0]
        next_seq_idx, next_bi_sem_idx = get_next_seq_ids(
            batch_start_seq_idx, bi_sem_idx
        )

        # Prefetch next seq
        @pl.when(next_seq_idx < end_seq_idx)
        def prefetch_next_seq():
            sem_ids_ref[0] = next_bi_sem_idx
            start_fetch_bq_batch(next_seq_idx, next_bi_sem_idx)
            start_fetch_bkv_batch(next_seq_idx, next_bi_sem_idx)

        bo_sem_idx = sem_ids_ref[1]
        sem_ids_ref[1] = lax.select(bo_sem_idx == 0, 1, 0)

        def write_blse(batch_idx, m, l_sum):
            # log-sum-exp in the *unshifted* frame, so a peer holding a
            # disjoint slice of the same token's top-k can merge with
            # o = sum_r softmax(lse_r) * o_r without knowing our max.
            if not return_lse:
                return
            store_blse(bo_sem_idx, batch_idx, m + jnp.log(l_sum))

        # Wait for cur blocks if not ready yet (key pieces: in the loop below)
        wait_fetch_bq_batch(batch_start_seq_idx, bi_sem_idx)
        if bkv_pieces == 1:
            wait_fetch_bkv_batch(batch_start_seq_idx, bi_sem_idx)

        @pl.when(pl.program_id(0) >= 2)
        def _wait_send():
            # This slot holds the transfer from two batches earlier.
            sent_start = (
                batch_start_seq_idx - 2 * batch_size
                if preserve_suffix
                else batch_start_seq_idx
            )
            wait_send_bo_batch(sent_start, bo_sem_idx)
            if return_lse:
                _send_blse_batch(batch_start_seq_idx, bo_sem_idx, wait=True)

        def attend_rows(rows):
            """The pipelined body over the batch's first `rows` rows."""
            prev_p = None
            prev_bkv = None
            prev_l_sum = None
            prev_m = None
            prev_out = None
            for batch_idx in range(rows):
                kv_len = kv_lens_ref[batch_start_seq_idx + batch_idx]
                if bkv_pieces > 1 and batch_idx % piece_rows == 0:
                    piece = batch_idx // piece_rows
                    _bkv_piece_copy(batch_start_seq_idx, bi_sem_idx, piece).wait()
                bkv = load_bkv(bi_sem_idx, batch_idx)
                bq = load_bq(bi_sem_idx, batch_idx)

                if prev_out is not None:
                    # Artificial dependency to force MXU/VPU interleaving by
                    # limiting LLO's QK runahead
                    # We use jnp.where to prevent XLA from optimizing the
                    # dependency away. prev_out won't be inf in practice.
                    bq = jnp.where(prev_out == jnp.inf, prev_out, bq)

                p, l_sum, m = attention_step1_qk_softmax(bq, bkv, kv_len)

                if prev_p is not None:
                    assert prev_bkv is not None
                    assert prev_l_sum is not None
                    out = attention_step2_pv(prev_p, prev_bkv, prev_l_sum)

                    # Store output from acc to bo.
                    bo_x2_ref.at[bo_sem_idx, batch_idx - 1][...] = out[:, :o_dim]
                    write_blse(batch_idx - 1, prev_m, prev_l_sum)
                    prev_out = out

                prev_p = p
                prev_bkv = bkv
                prev_l_sum = l_sum
                prev_m = m

            # end of pipelining loop
            out = attention_step2_pv(prev_p, prev_bkv, prev_l_sum)
            bo_x2_ref.at[bo_sem_idx, rows - 1][...] = out[:, :o_dim]
            write_blse(rows - 1, prev_m, prev_l_sum)

        if skip_empty_tail:
            # The grid rounds the live rows up to the batch: attend a last row
            # past them (ungathered) not at all, and store zeros for it.
            tail_live = batch_start_seq_idx + batch_size - 1 < live_end
            pl.when(tail_live)(lambda: attend_rows(batch_size))

            @pl.when(jnp.logical_not(tail_live))
            def _attend_without_tail():
                attend_rows(batch_size - 1)
                tail = bo_x2_ref.at[bo_sem_idx, batch_size - 1]
                tail[...] = jnp.zeros(tail.shape, tail.dtype)

        else:
            attend_rows(batch_size)
        if capped_windows is not None:
            fixup_capped_overflow(bi_sem_idx, bo_sem_idx)
        start_send_bo_batch(batch_start_seq_idx, bo_sem_idx)
        if return_lse:
            _send_blse_batch(batch_start_seq_idx, bo_sem_idx)

    ### ------- Kernel start ------- ###

    @pl.when(batch_start_seq_idx == start_seq_idx)
    def prologue():
        start_fetch_bq_batch(batch_start_seq_idx, 0)
        start_fetch_bkv_batch(batch_start_seq_idx, 0)

    process()

    @pl.when(batch_end_seq_idx == end_seq_idx - 1)
    def epilogue():
        # Partial stores must wait for the same byte count as their send.
        last_even = (pl.num_programs(0) - 1) // 2 * 2
        sent_start = start_seq_idx + last_even * batch_size if preserve_suffix else 0
        wait_send_bo_batch(sent_start, 0)
        if return_lse:
            _send_blse_batch(0, 0, wait=True)

        @pl.when(pl.num_programs(0) >= 2)
        def _wait_1():
            last_odd = (pl.num_programs(0) - 2) // 2 * 2 + 1
            sent_start = start_seq_idx + last_odd * batch_size if preserve_suffix else 0
            wait_send_bo_batch(sent_start, 1)
            if return_lse:
                _send_blse_batch(0, 1, wait=True)

    ### ------- Kernel end ------- ###


def _native_sc_gather(
    cache_kv_nope: jax.Array,
    cache_kv_rope: jax.Array | None,
    indices: jax.Array,
    *,
    wait_mode: str,
    ring_slots: int = 0,
    **kwargs: Any,
) -> tuple[jax.Array, jax.Array | None]:
    """Native-SC gather of (nope, rope) rows, or nope rows alone (rope None)."""
    if cache_kv_rope is None:
        return native_sc_gather.dsa_gather_native_sc_nope(
            cache_kv_nope, indices, **kwargs
        ), None
    return native_sc_gather.dsa_gather_native_sc(
        cache_kv_nope,
        cache_kv_rope,
        indices,
        wait_mode=wait_mode,
        ring_slots=ring_slots,
        **kwargs,
    )


def _nope_only_kernel_body(
    kernel_body: Callable[..., None],
    *,
    num_prefetch: int,
    return_lse: bool,
    capped: bool,
) -> Callable[..., None]:
    """Adapt `_attention_kernel` to a call without RoPE operand and scratch.

    The pallas_call passes no RoPE cache, RoPE VMEM double buffer or RoPE
    fix-up slot; this puts None in their positional slots.
    """
    # lse (in) + o + lse (out), or o alone, precede the scratch refs.
    num_io = 3 if return_lse else 1

    def body(*refs):
        refs = list(refs)
        head = refs[: num_prefetch + 2]  # prefetches, q, cache_kv_nope
        rest = refs[num_prefetch + 2 :]
        # bkv_nope double buffer, then the (absent) bkv_rope one.
        rest = rest[: num_io + 1] + [None] + rest[num_io + 1 :]
        if capped:
            # Fix-up refs: nope slot, (absent) rope slot, m, l, acc, sems.
            rest = rest[:-4] + [None] + rest[-4:]
        return kernel_body(*head, None, *rest)

    return body


def _chunk_kernel_batch_size(
    chunk_size: int,
    attention_kernel_batch_size: int,
    small_chunk_tokens: int,
    small_chunk_batch_size: int | None,
) -> tuple[bool, int]:
    """(is a small chunk, attention grid step) -- as `sparse_attention_chunk`."""
    small_chunk = small_chunk_tokens > 0 and chunk_size <= small_chunk_tokens
    batch_cap = attention_kernel_batch_size
    if small_chunk and small_chunk_batch_size is not None:
        batch_cap = small_chunk_batch_size
    return small_chunk, _largest_divisor(chunk_size, batch_cap)


def supports_split_q(q_nope: jax.Array, q_pe: jax.Array) -> bool:
    """Whether `(q_nope, q_pe)` satisfies the `q_pe=` split-Q kernel envelope."""
    return (
        q_nope.ndim == 3
        and q_pe.ndim == 3
        and q_pe.shape[:2] == q_nope.shape[:2]
        and q_pe.dtype == q_nope.dtype
        and q_nope.shape[-1] % 128 == 0
        and q_nope.shape[1] % get_dtype_packing(q_nope.dtype) == 0
    )


def prepare_q_inputs(
    q: jax.Array,  # [max_num_tokens, actual_num_q_heads, actual_head_dim],
):
    _, actual_num_q_heads, actual_head_dim = q.shape
    q_packing = get_dtype_packing(q.dtype)
    num_q_heads = align_to(actual_num_q_heads, q_packing)
    head_dim = align_to(actual_head_dim, 128)
    q = jnp.pad(
        q,
        (
            (0, 0),
            (0, num_q_heads - actual_num_q_heads),
            (0, head_dim - actual_head_dim),
        ),
        constant_values=0,
    )
    return q


def prepare_outputs(
    out,  # [max_num_tokens, num_q_heads, head_dim]
    actual_num_q_heads: int,
    actual_head_dim: int,
):
    return out[:, :actual_num_q_heads, :actual_head_dim]


# Main attention kernel for GLM-5.2 DSA (top-k gather and attention).
# The KV entries referenced by `topk_indices` (including the current batch's
# own tokens) must already be resident in the caches before this call;
# per-token kv_lens derive from the "-1" padding in `topk_indices`.
@functools.partial(
    jax.jit,
    static_argnames=(
        "sm_scale",
        "k_scale",
        "attention_kernel_batch_size",
        "gather_and_attention_chunk_size",
        "vmem_limit_bytes",
        "return_lse",
        "cache_layout",
        "sparsecore_atoms_per_batch",
        "sparsecore_gather_wait_mode",
        "sparsecore_gather_pipelined",
        "sparsecore_gather_ring_slots",
        "small_chunk_tokens",
        "small_chunk_batch_size",
        "small_chunk_live_gather",
        "small_chunk_gather_atoms",
        "live_gather_all_chunks",
        "topk_cap",
        "lse_lane_dense",
        "skip_dead_gather_atoms",
        "causal_dense_rows",
        "masked_dense_max_keys",
    ),
)
def sparse_ragged_paged_attention(
    q: jax.Array,  # [max_num_tokens, actual_num_q_heads, head_dim]
    # TensorCore: u8[pages, page_size, 4, 128].
    # SparseCore: u32[pages, page_size, 128].
    cache_kv_nope: jax.Array,
    # TensorCore: u8[pages, page_size/4, 4, 128].
    # SparseCore: u32[pages, page_size/tokens_per_row, 128].
    # None: NoPE-only attention (qk_rope_head_dim=0, SparseCore layout).
    cache_kv_rope: jax.Array | None,
    topk_indices: jax.Array,  # i32[max_num_tokens, csa_topk]
    page_indices: jax.Array | None,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]
    *,
    sm_scale: float = 1.0,
    k_scale: float = 1.0,
    # Kernel optimization params.
    gather_and_attention_chunk_size: int = (DEFAULT_GATHER_AND_ATTENTION_CHUNK_SIZE),
    attention_kernel_batch_size: int = DEFAULT_ATTENTION_KERNEL_BATCH_SIZE,
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
    return_lse: bool = False,
    cache_layout: str = TENSORCORE_CACHE_LAYOUT,
    sparsecore_atoms_per_batch: int = 16,
    sparsecore_gather_wait_mode: str = "overlap_rope",
    sparsecore_gather_pipelined: bool = True,
    sparsecore_gather_ring_slots: int = DEFAULT_SPARSECORE_GATHER_RING_SLOTS,
    small_chunk_tokens: int = 16,
    small_chunk_batch_size: int | None = 1,
    small_chunk_live_gather: bool = True,
    small_chunk_gather_atoms: int = 1,
    live_gather_all_chunks: bool = True,
    topk_cap: int | None = None,
    q_pe: jax.Array | None = None,
    lse_lane_dense: bool = False,
    skip_dead_gather_atoms: bool = False,
    causal_dense_rows: bool = False,
    masked_dense_max_keys: int = 0,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """MLA Ragged paged attention that supports mixed prefill and decode.

    Args:
      q: concatenated all sequences' queries.
      cache_kv_nope: the current kv cache for nope.
      cache_kv_rope: the current kv cache for rope, or None for NoPE-only
        attention (`qk_rope_head_dim=0`): `q` is then the latent query alone
        (no rope part, no `q_pe`) and keys are the NoPE rows alone. SparseCore
        layout only.
      topk_indices: for each query token, the indices of the top k key tokens to
        attend to.
      page_indices: flattened page indices look-up table by (seq_id, page_id).
      cu_q_lens: the cumulative sum of the effective query lengths. Similar to
        kv_lens, only the first num_seqs+1 values are valid.
      distribution: (i, j, k) represents that sequences[0:i] are decode-only,
        sequences[i:j] are chunked-prefill-only, and sequences[j:k] are mixed. The
        k is also the total number of sequences.
      sm_scale: the softmax scale which will be applied to the Q@K^T.
      k_scale: per-tensor dequantization scale for the fp8 nope cache.
      vmem_limit_bytes: the vmem limit for the pallas kernel.
      return_lse: also return the per-(token, head) log-sum-exp of the attention
        scores. Needed only when `topk_indices` holds a slice of a token's
        global top-k and the partial outputs of several ranks must be merged.
      cache_layout: Physical cache layout: ``"tensorcore"`` for tiled uint8
        caches or ``"sparsecore"`` for native uint32 caches. Both modes perform
        the same sparse attention computation.
      sparsecore_atoms_per_batch: Native SparseCore gather pipeline atoms per
        owner batch.
      sparsecore_gather_wait_mode: Whether native SparseCore NOPE output DMA
        overlaps ROPE work on the `emit_pipeline` path (ignored when the DMA
        ring path is active).
      sparsecore_gather_pipelined: Whether to pipeline native SparseCore gather
        serving on the `emit_pipeline` path (ignored when the DMA ring path is
        active).
      sparsecore_gather_ring_slots: Serve the native SparseCore gather with a
        DMA ring of this many atoms (`dsa_gather_native_sc(ring_slots=...)`,
        `dsa_gather_native_sc_nope_ring` when NoPE-only, which then also
        ignores the atom-count knobs below) instead of its nested
        `emit_pipeline`; 0 keeps the pipeline. Bit-identical output.
      small_chunk_tokens: Chunks of at most this many tokens (the decode
        bucket) take the small-chunk path below; 0 disables it. Full
        `gather_and_attention_chunk_size` prefill chunks are unaffected.
      small_chunk_batch_size: Attention grid step for small chunks, so the
        traced grid `cdiv(real tokens, batch)` walks real tokens only. None
        keeps `attention_kernel_batch_size`.
      small_chunk_live_gather: For small chunks on the SparseCore layout, bound
        the native SparseCore gather to the rows the attention grid reads,
        `[start_pos, batch_end) x topk`; the remaining rows stay unwritten.
        NoPE-only ring gathers at two rows a grid step (no lse) bound it to the
        live rows, `[start_pos, token_end) x topk`, and the kernel skips a
        batch's last row past them, storing zeros for it.
      small_chunk_gather_atoms: `atoms_per_batch` for that bounded gather.
      live_gather_all_chunks: Also bound the native SparseCore gather of
        larger chunks to `[start_pos, batch_end) x topk`, keeping
        `sparsecore_atoms_per_batch` (live granularity: one owner round).
        Fully dead chunks issue no gather; an all-live chunk traces the same
        grid length as the unbounded gather.
      topk_cap: SparseCore layout only (ignored otherwise; None disables).
        Gather and attend `topk_cap` top-k slots per token instead of `topk`,
        exactly: rows are prefix-packed, so a token with at most `topk_cap`
        live entries holds them all in its first window, and a token with more
        is recomputed in-kernel over all its `topk_cap`-slot windows (online
        softmax). The native gather is bounded to the chunk's live windows, so
        a chunk with no such token gathers `topk_cap` slots per row only. Must
        be a multiple of 64 dividing `topk`. Pays off when rows hold far fewer
        than `topk` live entries (DCP).
      q_pe: Split-q mode. `q` is then q_nope only, `[max_num_tokens,
        num_q_heads, nope]` with `nope` a multiple of 128 and `num_q_heads` a
        multiple of the dtype packing, and `q_pe` `[max_num_tokens,
        num_q_heads, rope]` its rope part. The kernel joins them in VMEM
        instead of the caller materialising a padded concat; the output
        aliases q_nope and is `nope` wide (the value part only). Same scores
        and output values.
      lse_lane_dense: With `return_lse`, carry the log-sum-exp as f32[tokens,
        heads] through the kernel instead of f32[tokens, heads, 1] (lane-padded
        tiles). Same values.
      skip_dead_gather_atoms: NoPE ring gather only (ignored otherwise): skip
        gather atoms wholly past a token's live top-k count instead of
        gathering their "-1" padding, which the attention zeroes and masks.
        Same output; pays off when rows hold far fewer than `topk` live
        entries (early prefill positions).
      causal_dense_rows: NoPE only, without `return_lse`, in whole chunks
        (ignored otherwise): the rows of a chunk past its last row that did
        not select every causal key skip the gather and attend their
        sequence's pages densely (`causal_dense`). Same keys and softmax,
        accumulated online across pages.
      masked_dense_max_keys: With `causal_dense_rows`, rows that selected only
        keys below this many qualify too, masked by a SparseCore-built
        selection bitmap (a multiple of 4096 keys: whole 128-word bitmap
        rows). 0 disables it.

    Returns:
      The output of attention, or `(output, lse)` when `return_lse` is set.
      `lse` is f32[max_num_tokens, actual_num_q_heads].
    """
    if cache_layout not in (TENSORCORE_CACHE_LAYOUT, SPARSECORE_CACHE_LAYOUT):
        raise ValueError(
            f"cache_layout must be {TENSORCORE_CACHE_LAYOUT!r} or "
            f"{SPARSECORE_CACHE_LAYOUT!r}, got {cache_layout!r}"
        )
    sparsecore_layout = cache_layout == SPARSECORE_CACHE_LAYOUT
    nope_only = cache_kv_rope is None
    if nope_only and not sparsecore_layout:
        raise NotImplementedError(
            "NoPE-only sparse MLA (no rope cache) needs the sparsecore layout"
        )
    if nope_only and q_pe is not None:
        raise ValueError("NoPE-only sparse MLA takes no q_pe")
    if sparsecore_layout and (
        cache_kv_nope.dtype != jnp.uint32
        or cache_kv_nope.ndim != 3
        or cache_kv_nope.shape[-1] != 128
    ):
        raise ValueError("sparsecore NOPE cache must be uint32[pages,page_size,128]")
    # Rope tokens packed per 128-word rope row; unused without a rope cache.
    rope_tokens_per_row = 0
    if sparsecore_layout and cache_kv_rope is not None:
        if (
            cache_kv_rope.dtype != jnp.uint32
            or cache_kv_rope.ndim != 3
            or cache_kv_rope.shape[-1] != 128
        ):
            raise ValueError(
                "sparsecore ROPE cache must be uint32[pages,rope_rows,128]"
            )
        rope_rows = cache_kv_rope.shape[1]
        if rope_rows <= 0 or cache_kv_nope.shape[1] % rope_rows != 0:
            raise ValueError(
                "NOPE and ROPE caches must have matching page counts and page geometry"
            )
        rope_tokens_per_row = cache_kv_nope.shape[1] // rope_rows
        rope_words = (
            128 // rope_tokens_per_row if 128 % rope_tokens_per_row == 0 else -1
        )
        if (
            rope_words <= 0
            or rope_words % native_sc_gather.NUM_LANES != 0
            or native_sc_gather.ROPE_PACKING * rope_words > 128
        ):
            raise ValueError(
                f"sparsecore ROPE cache packs {rope_tokens_per_row} tokens per "
                "128-word row, which is incompatible with SparseCore gather"
            )
    elif cache_kv_rope is not None:
        # Tensorcore layout (NoPE-only was rejected above).
        rope_tokens_per_row = 4
        if (
            cache_kv_nope.dtype != jnp.uint8
            or cache_kv_nope.ndim != 4
            or cache_kv_nope.shape[-2:] != (4, 128)
        ):
            raise ValueError(
                "tensorcore NOPE cache must be uint8[pages,page_size,4,128]"
            )
        if (
            cache_kv_rope.dtype != jnp.uint8
            or cache_kv_rope.ndim != 4
            or cache_kv_rope.shape[-2:] != (4, 128)
        ):
            raise ValueError(
                "tensorcore ROPE cache must be uint8[pages,page_size/4,4,128]"
            )
    if cache_kv_rope is not None:
        if cache_kv_nope.size != rope_tokens_per_row * cache_kv_rope.size:
            raise ValueError(
                f"NOPE cache size ({cache_kv_nope.size}) must be exactly "
                f"{rope_tokens_per_row} * ROPE cache size ({cache_kv_rope.size})"
            )
        if (
            cache_kv_nope.shape[0] != cache_kv_rope.shape[0]
            or cache_kv_nope.shape[1] != rope_tokens_per_row * cache_kv_rope.shape[1]
        ):
            raise ValueError(
                "NOPE and ROPE caches must have matching page counts and page geometry"
            )

    _, actual_num_q_heads, actual_head_dim = q.shape
    latent_dim = kv_cache_utils.WORD_BYTES * kv_cache_utils.TILE_LANE_BYTES
    if nope_only and actual_head_dim != latent_dim:
        raise ValueError(
            f"NoPE-only q must be the {latent_dim}-wide latent, got {actual_head_dim}"
        )

    if q_pe is not None:
        if q_pe.ndim != 3 or q_pe.shape[:2] != q.shape[:2] or q_pe.dtype != q.dtype:
            raise ValueError(
                f"q_pe {q_pe.shape}/{q_pe.dtype} must be 3D and match q_nope "
                f"{q.shape}/{q.dtype} in tokens, heads and dtype"
            )
        if not supports_split_q(q, q_pe):
            raise ValueError(
                f"split q needs a 128-multiple nope dim and packed heads, got {q.shape}"
            )
    else:
        q = prepare_q_inputs(q)  # [max_num_tokens, num_q_heads, head_dim]

    page_size = cache_kv_nope.shape[1]

    _, num_q_heads, _ = q.shape

    if topk_indices.dtype != jnp.int32 or topk_indices.ndim != 2:
        raise ValueError("topk_indices must be int32[num_tokens, topk]")
    if q.shape[0] != topk_indices.shape[0]:
        raise ValueError(
            f"q tokens ({q.shape[0]}) must match topk_indices tokens "
            f"({topk_indices.shape[0]})"
        )
    topk = topk_indices.shape[-1]
    if sparsecore_layout and topk % native_sc_gather.ROPE_PACKING != 0:
        raise ValueError(
            f"topk ({topk}) must be a multiple of "
            f"{native_sc_gather.ROPE_PACKING} for sparsecore ROPE packing"
        )
    if not sparsecore_layout or (topk_cap is not None and topk_cap >= topk):
        topk_cap = None
    if topk_cap is not None and (topk_cap % GATHER_ATOM_ROWS or topk % topk_cap):
        raise ValueError(
            f"topk_cap ({topk_cap}) must be a multiple of {GATHER_ATOM_ROWS} "
            f"dividing topk ({topk})"
        )

    num_chunks = cdiv(q.shape[0], gather_and_attention_chunk_size)
    # With the cap, translate the top-k once per call straight into the capped
    # window-major layout, live windows only (`prepare_capped_window_indices`),
    # whenever every chunk has one static size; otherwise the full-width
    # `prepare_gather_indices` plus a per-chunk transpose. Same gathered rows.
    uniform_chunk = min(gather_and_attention_chunk_size, q.shape[0])
    window_prep = (
        topk_cap is not None
        and page_indices is not None
        and q.shape[0] % uniform_chunk == 0
    )
    window_indices_all = None
    chunk_window_rows = 0  # rows of `window_indices_all` per chunk
    dead_atom_rows = 0
    dense_plan = None
    num_live_tokens = None
    token_end = cu_q_lens[distribution[2]]
    if window_prep:
        assert topk_cap is not None
        chunk_window_rows = topk // topk_cap * uniform_chunk
        kv_lens = jnp.sum(topk_indices != -1, axis=-1)
        physical_indices = None
        _, prep_batch = _chunk_kernel_batch_size(
            uniform_chunk,
            attention_kernel_batch_size,
            small_chunk_tokens,
            small_chunk_batch_size,
        )
        live_windows = capped_live_windows(
            kv_lens,
            cu_q_lens[distribution[2]],
            chunk_size=uniform_chunk,
            kernel_batch_size=prep_batch,
            topk_cap=topk_cap,
            num_windows=topk // topk_cap,
        )
        window_indices_all = prepare_capped_window_indices(
            topk_indices,
            page_indices,
            cu_q_lens,
            live_windows,
            chunk_size=uniform_chunk,
            topk_cap=topk_cap,
            page_size=page_size,
            total_num_pages=cache_kv_nope.shape[0],
        )
    else:
        if (
            causal_dense_rows
            and nope_only
            and page_indices is not None
            and not return_lse
            and causal_dense.supports_page_size(page_size)
            # Whole chunks, with one attention batch to align dense rows to.
            and q.shape[0] % gather_and_attention_chunk_size == 0
        ):
            dense_kv_lens = jnp.sum(topk_indices != -1, axis=-1)
            dense_plan = causal_dense.plan_dense_rows(
                topk_indices,
                dense_kv_lens,
                cu_q_lens,
                token_end,
                chunk_size=gather_and_attention_chunk_size,
                row_align=_chunk_kernel_batch_size(
                    min(gather_and_attention_chunk_size, q.shape[0]),
                    attention_kernel_batch_size,
                    small_chunk_tokens,
                    small_chunk_batch_size,
                )[1],
                max_keys=masked_dense_max_keys,
            )
            num_live_tokens = causal_dense.sparse_rows_end(
                dense_plan[0], gather_and_attention_chunk_size
            )
        nope_ring = (
            skip_dead_gather_atoms
            and nope_only
            and topk_cap is None
            and sparsecore_gather_ring_slots > 0
            and page_indices is not None
            and topk % NOPE_RING_ATOM_ROWS == 0
        )
        dead_atom_rows = NOPE_RING_ATOM_ROWS if nope_ring else 0
        kv_lens, physical_indices = prepare_gather_indices(
            topk_indices,
            page_indices,
            cu_q_lens,
            page_size=page_size,
            total_num_pages=cache_kv_nope.shape[0],
            dead_atom_rows=dead_atom_rows,
            num_live_tokens=num_live_tokens,
        )

    if dense_plan is not None and masked_dense_max_keys:
        # The SparseCore builds the bitmap in row parts, so the masked rows of
        # one part are attended while it builds the next. A part's bitmap
        # starts a tile before its rows and ends a tile past them: a run is
        # cut between parts at one of its own tile boundaries.
        tq = causal_dense.query_tile(num_q_heads)
        part = q.shape[0] // MASKED_DENSE_BITMAP_PARTS
        if part % gather_and_attention_chunk_size:
            part = q.shape[0]
        part_starts = list(range(0, q.shape[0], part))
        bitmap_starts = [
            causal_dense.bitmap_row_start(max(start - tq, 0)) for start in part_starts
        ]
        dense_bitmaps = [
            causal_dense.selection_bitmap(
                topk_indices,
                masked_dense_max_keys,
                start + part + tq - bitmap_start,
                row_start=bitmap_start,
            )
            for start, bitmap_start in zip(part_starts, bitmap_starts)
        ]

    # Rows the grid never reaches (padding past `batch_end`) keep this
    # sentinel, so a downstream merge weights them at exp(min - max) == 0
    # instead of tripping on uninitialised memory.
    lse = (
        jnp.full(
            (q.shape[0], num_q_heads)
            if lse_lane_dense
            else (q.shape[0], num_q_heads, 1),
            jnp.finfo(jnp.float32).min,
            dtype=jnp.float32,
        )
        if return_lse
        else None
    )

    if dense_plan is not None:
        # Dense rows first: the masked ones wait on the SparseCore-built
        # bitmap, which is then issued to the SparseCore ahead of the chunks'
        # gathers, and those run beside the dense attention. The chunks below
        # write whole batches before each chunk's first dense row, so neither
        # overwrites the other.
        _, first_row, num_rows, first_bound = dense_plan
        if not masked_dense_max_keys:
            q = causal_dense.causal_dense_nope_attention(
                q,
                cache_kv_nope,
                first_row,
                num_rows,
                first_bound,
                page_indices,
                sm_scale=sm_scale,
                k_scale=k_scale,
            )
        else:
            # Rows that selected every key below their bound need no bitmap:
            # attending them first keeps the TensorCore busy while the
            # SparseCore builds it.
            num_all_keys, first_row, num_rows, first_bound = (
                causal_dense.split_all_keys_rows(
                    topk_indices, dense_kv_lens, first_row, num_rows, first_bound
                )
            )
            q = causal_dense.causal_dense_nope_attention(
                q,
                cache_kv_nope,
                dense_plan[1],
                num_all_keys,
                dense_plan[3],
                page_indices,
                sm_scale=sm_scale,
                k_scale=k_scale,
            )
            run_end = first_row + num_rows
            cuts = [first_row]
            cuts += [
                causal_dense.run_tile_cut(first_row, run_end, start, tq)
                for start in part_starts[1:]
            ]
            cuts.append(run_end)
            for i, (bitmap_start, bitmap) in enumerate(
                zip(bitmap_starts, dense_bitmaps)
            ):
                q = causal_dense.causal_dense_nope_attention(
                    q,
                    cache_kv_nope,
                    cuts[i],
                    cuts[i + 1] - cuts[i],
                    first_bound + cuts[i] - first_row,
                    page_indices,
                    bitmap,
                    bitmap_row0=bitmap_start,
                    sm_scale=sm_scale,
                    k_scale=k_scale,
                )

    def attend_chunks(q, lse, chunks):
        for i in chunks:
            start_pos = i * gather_and_attention_chunk_size
            end_pos = min(start_pos + gather_and_attention_chunk_size, q.shape[0])
            result = sparse_attention_chunk(
                q,
                cache_kv_nope,
                cache_kv_rope,
                kv_lens,
                physical_indices,
                lse,
                start_pos=start_pos,
                end_pos=end_pos,
                # Rows from the chunk's first dense row on are `causal_dense`'s.
                token_end=(
                    token_end
                    if dense_plan is None
                    else jnp.minimum(token_end, dense_plan[0][i])
                ),
                sm_scale=sm_scale,
                k_scale=k_scale,
                attention_kernel_batch_size=attention_kernel_batch_size,
                vmem_limit_bytes=vmem_limit_bytes,
                cache_layout=cache_layout,
                sparsecore_atoms_per_batch=sparsecore_atoms_per_batch,
                sparsecore_gather_wait_mode=sparsecore_gather_wait_mode,
                sparsecore_gather_pipelined=sparsecore_gather_pipelined,
                sparsecore_gather_ring_slots=sparsecore_gather_ring_slots,
                small_chunk_tokens=small_chunk_tokens,
                small_chunk_batch_size=small_chunk_batch_size,
                small_chunk_live_gather=small_chunk_live_gather,
                small_chunk_gather_atoms=small_chunk_gather_atoms,
                live_gather_all_chunks=live_gather_all_chunks,
                topk_cap=topk_cap,
                topk_override=topk,
                window_indices=(
                    None
                    if window_indices_all is None
                    else window_indices_all[
                        i * chunk_window_rows : (i + 1) * chunk_window_rows
                    ]
                ),
                q_pe=q_pe,
                lse_lane_dense=lse_lane_dense,
                dead_atom_rows=dead_atom_rows,
            )
            if return_lse:
                q, lse = result
            else:
                q = result

        return q, lse

    if dense_plan is not None and num_chunks > 1:
        # A dense step's sparse rows are mostly its decodes, at its start: the
        # chunks past the first then hold no sparse row and their gathers and
        # attention calls would run empty, so they are skipped together. An
        # empty chunk writes no row of `q` (an empty grid), so this is exact.
        q, lse = attend_chunks(q, lse, range(1))
        q, lse = lax.cond(
            num_live_tokens > gather_and_attention_chunk_size,
            lambda q, lse: attend_chunks(q, lse, range(1, num_chunks)),
            lambda q, lse: (q, lse),
            q,
            lse,
        )
    else:
        q, lse = attend_chunks(q, lse, range(num_chunks))

    # [max_num_tokens, actual_num_q_heads, actual_head_dim]
    out = prepare_outputs(q, actual_num_q_heads, actual_head_dim)
    if return_lse:
        if lse_lane_dense:
            return out, cast(jax.Array, lse)[:, :actual_num_q_heads]
        return out, cast(jax.Array, lse)[:, :actual_num_q_heads, 0]
    return out


def prepare_gather_indices(
    topk_indices: jax.Array,  # i32[max_num_tokens, csa_topk]
    page_indices: jax.Array | None,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    *,
    page_size: int,
    total_num_pages: int,
    block_tokens: int | None = None,
    dead_atom_rows: int = 0,
    num_live_tokens: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Per-token valid top-k counts and flat cache row indices to gather.

    Depends only on the indexer output and the page table, not on the query.
    With a page table, the rows come from the one-window case of
    `prepare_capped_window_indices` (page lookup, offsets and the `-1` scatter
    in one kernel), in token tiles of `block_tokens` (default: the largest of
    `PREPARE_GATHER_BLOCK_TOKENS` dividing the token count), with its
    `dead_atom_rows` marking and, given `num_live_tokens`, rows from it on
    left unwritten.
    """
    num_tokens, topk = topk_indices.shape
    # TODO: skip gather for padding tokens in topk_indices.
    kv_lens = jnp.sum(topk_indices != -1, axis=-1)
    if page_indices is not None:
        max_num_seqs = cu_q_lens.shape[0] - 1
        num_page_indices = page_indices.shape[0]
        if num_page_indices % max_num_seqs != 0:
            raise ValueError(
                f"page_indices size ({num_page_indices}) must be divisible by "
                f"the sequence count ({max_num_seqs})"
            )
        padded_tokens = num_tokens
        if block_tokens is None:
            # Pad to the smallest tile (with "-1" rows) rather than take the
            # whole step as one tile.
            padded_tokens = align_to(num_tokens, PREPARE_GATHER_BLOCK_TOKENS[-1])
            block_tokens = next(
                b for b in PREPARE_GATHER_BLOCK_TOKENS if padded_tokens % b == 0
            )
        physical_indices = prepare_capped_window_indices(
            jnp.pad(
                topk_indices,
                ((0, padded_tokens - num_tokens), (0, 0)),
                constant_values=-1,
            ),
            page_indices,
            cu_q_lens,
            jnp.ones((), jnp.int32),
            chunk_size=padded_tokens,
            topk_cap=topk,
            page_size=page_size,
            total_num_pages=total_num_pages,
            block_tokens=block_tokens,
            dead_atom_rows=dead_atom_rows,
            num_live_tokens=num_live_tokens,
        )[:num_tokens]
    else:
        if dead_atom_rows or num_live_tokens is not None:
            raise ValueError("dead_atom_rows and num_live_tokens need a page table")
        is_padding = topk_indices == -1
        flat_element_index = jnp.arange(num_tokens * topk, dtype=jnp.int32).reshape(
            num_tokens, topk
        )
        total_tokens = total_num_pages * page_size
        scattered_physical = (flat_element_index * 15485863) % total_tokens
        physical_indices = jnp.where(is_padding, scattered_physical, topk_indices)

    physical_indices = physical_indices.astype(jnp.int32)
    return kv_lens, physical_indices


def sparse_attention_chunk(
    q: jax.Array,  # [max_num_tokens, num_q_heads, head_dim], padded
    # TensorCore: u8[pages, page_size, 4, 128].
    # SparseCore: u32[pages, page_size, 128].
    cache_kv_nope: jax.Array,
    # TensorCore: u8[pages, page_size/4, 4, 128].
    # SparseCore: u32[pages, page_size / tokens_per_row, 128].
    # None: NoPE-only (SparseCore layout).
    cache_kv_rope: jax.Array | None,
    kv_lens: jax.Array,  # i32[max_num_tokens]
    physical_indices: jax.Array | None,  # i32[max_num_tokens, csa_topk]
    lse: jax.Array | None,  # f32[max_num_tokens, num_q_heads, 1]
    *,
    start_pos: int,
    end_pos: int,
    token_end: jax.Array,  # i32
    sm_scale: float,
    k_scale: float,
    preserve_suffix: bool = False,
    attention_kernel_batch_size: int = DEFAULT_ATTENTION_KERNEL_BATCH_SIZE,
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
    cache_layout: str = TENSORCORE_CACHE_LAYOUT,
    sparsecore_atoms_per_batch: int = 16,
    sparsecore_gather_wait_mode: str = "overlap_rope",
    sparsecore_gather_pipelined: bool = True,
    sparsecore_gather_ring_slots: int = DEFAULT_SPARSECORE_GATHER_RING_SLOTS,
    small_chunk_tokens: int = 0,
    small_chunk_batch_size: int | None = None,
    small_chunk_live_gather: bool = False,
    small_chunk_gather_atoms: int = 1,
    live_gather_all_chunks: bool = False,
    topk_cap: int | None = None,
    topk_override: int | None = None,
    window_indices: jax.Array | None = None,
    q_pe: jax.Array | None = None,
    lse_lane_dense: bool = False,
    dead_atom_rows: int = 0,
):
    """Gathers and attends query rows `[start_pos, min(end_pos, token_end))`.

    The output aliases `q`. Returns the updated `q`, or `(q, lse)` when `lse`
    is given. The attention grid is rounded up to its kernel batch size, so
    up to `attention_kernel_batch_size - 1` rows at or after `token_end` may
    also be overwritten; rows further on keep their input values. Private
    split routing sets `preserve_suffix` to restrict stores to owned rows.

    `topk_cap` (SparseCore layout only; a multiple of 64 dividing topk) gathers
    the chunk's top-k window-major in `topk_cap`-slot windows, bounded to the
    windows its live rows reach, and attends window 0 per token with an
    in-kernel fix-up over all windows for tokens holding more live entries.
    `window_indices` (with `topk_cap`; from `prepare_capped_window_indices`)
    is that window-major index array prebuilt for this chunk, in which case
    `physical_indices` may be None and `topk_override` must be given.
    `q_pe` (split-q): `q` is q_nope `[max_num_tokens, num_q_heads, nope]`
    (unpadded, nope a multiple of 128) and `q_pe` its rope part; the kernel
    joins them in VMEM and the output (aliasing `q`) is `nope` wide.
    `lse_lane_dense`: `lse` is f32[max_num_tokens, num_q_heads].
    `dead_atom_rows`: `physical_indices` carry `prepare_gather_indices`'s -1
    runs of this width, which the NoPE ring gather skips (NoPE ring only).
    """
    return_lse = lse is not None
    if topk_override is not None:
        topk = topk_override
    else:
        assert physical_indices is not None
        topk = physical_indices.shape[-1]
    if window_indices is not None and topk_cap is None:
        raise ValueError("window_indices requires topk_cap")
    sparsecore_layout = cache_layout == SPARSECORE_CACHE_LAYOUT
    if topk_cap is not None and not sparsecore_layout:
        raise ValueError("topk_cap requires the sparsecore cache layout")
    if topk_cap is not None and (topk_cap % GATHER_ATOM_ROWS or topk % topk_cap):
        raise ValueError(
            f"topk_cap ({topk_cap}) must be a multiple of {GATHER_ATOM_ROWS} "
            f"dividing topk ({topk})"
        )
    if preserve_suffix and (return_lse or sparsecore_layout):
        raise ValueError("Prefix stores require TensorCore caches without LSE")
    _, num_q_heads, head_dim = q.shape
    split_q = q_pe is not None
    if split_q:
        head_dim = align_to(head_dim + q_pe.shape[-1], 128)
    chunk_size = end_pos - start_pos
    capped_windows = None if topk_cap is None else topk // topk_cap

    def run_mla_kernel(
        q: jax.Array,  # [max_num_tokens, num_q_heads, head_dim]
        # [num_tokens, topk * WORD_BYTES, TILE_LANE_BYTES] (gathered raw tiles)
        cache_kv_nope: jax.Array,
        # [num_tokens, topk, rope_dim] (gathered); None when NoPE-only.
        cache_kv_rope: jax.Array | None,
        kv_lens: jax.Array,  # i32[max_num_tokens]
        start_seq_idx: int,
        end_seq_idx: jax.Array,  # i32
        kernel_batch_size: int,
        lse: jax.Array | None = None,  # f32[max_num_tokens, num_q_heads, 1]
        skip_empty_tail: bool = False,
    ):
        batch_size = kernel_batch_size
        end_seq_idx = jnp.maximum(start_seq_idx, end_seq_idx)
        grid = (cdiv(end_seq_idx - start_seq_idx, batch_size),)
        nope_only = cache_kv_rope is None
        in_specs = [
            pl.BlockSpec(memory_space=pltpu.HBM),  # q
            pl.BlockSpec(memory_space=pltpu.HBM),  # cache_kv_nope
        ]
        if not nope_only:
            in_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))  # cache_kv_rope
        if split_q:
            in_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))  # q_pe

        out_specs = pl.BlockSpec(memory_space=pltpu.HBM)  # o
        # Each chunk writes only its own token rows, so -- exactly like `q` --
        # the lse buffer is threaded through as an aliased in/out to carry
        # earlier chunks' rows forward.
        if return_lse:
            in_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))  # lse (in)
            out_specs = [out_specs, pl.BlockSpec(memory_space=pltpu.HBM)]

        # One batch entry's worth of gathered top-k rows, per cache.
        nope_tile = cache_kv_nope.shape[1:]
        bkv_nope_double_buf = pltpu.VMEM(
            (2, batch_size, *nope_tile),
            cache_kv_nope.dtype,
        )
        rope_scratch = []
        rope_tile: tuple[int, ...] = ()
        if cache_kv_rope is not None:
            rope_tile = cache_kv_rope.shape[1:]
            rope_scratch.append(
                pltpu.VMEM(
                    (2, batch_size, *rope_tile),
                    cache_kv_rope.dtype,
                )
            )

        bq_double_buf = pltpu.VMEM(
            (2, batch_size, num_q_heads, q.shape[-1]),
            q.dtype,
        )

        bo_double_buf = bq_double_buf

        scratch_shapes = [
            bkv_nope_double_buf,
            *rope_scratch,
            bq_double_buf,
            bo_double_buf,  # Double buffering for output block.
        ]
        if return_lse:
            scratch_shapes.append(
                pltpu.VMEM(
                    (2, batch_size, num_q_heads)
                    if lse_lane_dense
                    else (2, batch_size, num_q_heads, 1),
                    jnp.float32,
                )
            )
        # Semaphores for double buffering of bkv_nope, bq, bo, bkv_rope
        # (+ blse when the log-sum-exp is exported), then the key pieces.
        bkv_pieces = NOPE_BKV_DMA_PIECES if nope_only else 1
        if batch_size % bkv_pieces:
            bkv_pieces = 1
        scratch_shapes.append(
            pltpu.SemaphoreType.DMA(
                ((5 if return_lse else 4) + (bkv_pieces if bkv_pieces > 1 else 0), 2)
            )
        )
        if capped_windows is not None:
            # Overflow fix-up: two window slots per cache, running max / sum /
            # accumulator, and a semaphore per (cache, slot).
            scratch_shapes += [
                pltpu.VMEM((2, *nope_tile), cache_kv_nope.dtype),
                *(
                    []
                    if cache_kv_rope is None
                    else [pltpu.VMEM((2, *rope_tile), cache_kv_rope.dtype)]
                ),
                pltpu.VMEM((num_q_heads, 1), jnp.float32),
                pltpu.VMEM((num_q_heads, 1), jnp.float32),
                pltpu.VMEM((num_q_heads, head_dim), jnp.float32),
                pltpu.SemaphoreType.DMA((2, 2)),
            ]
        if split_q:
            # q_pe double buffer; always the last scratch ref.
            scratch_shapes.append(
                pltpu.VMEM((2, batch_size, num_q_heads, q_pe.shape[-1]), q_pe.dtype)
            )

        declared_vmem, cost_estimate = vmem_limit_bytes, None
        if (
            nope_only
            and chunk_size <= SMALL_CHUNK_VMEM_TOKENS
            and not return_lse
            and capped_windows is None
        ):
            need, cost_estimate = _decode_nope_vmem_and_cost(
                scratch_shapes,
                chunk_size=chunk_size,
                num_q_heads=num_q_heads,
                topk=topk,
                head_dim=head_dim,
                kv_row_bytes=cache_kv_nope.size
                // cache_kv_nope.shape[0]
                * cache_kv_nope.dtype.itemsize,
                q_row_bytes=num_q_heads * q.shape[-1] * q.dtype.itemsize,
            )
            reserve_floor = (
                pltpu.get_tpu_info().vmem_capacity_bytes
                - SMALL_CHUNK_VMEM_RESERVE_BYTES
            )
            declared_vmem = min(vmem_limit_bytes, max(need, reserve_floor))

        bounds = [start_seq_idx, end_seq_idx]
        if preserve_suffix:
            bounds.append(token_end)
        if skip_empty_tail:
            bounds.append(start_seq_idx + valid_rows)
        scalar_prefetches = (
            kv_lens,
            jnp.array(bounds, jnp.int32),
            # (bi_sem_idx, bo_sem_idx)
            jnp.zeros((2,), jnp.int32),
        )
        kernel_body = functools.partial(
            _attention_kernel,
            sm_scale=sm_scale,
            k_scale=k_scale,
            batch_size=batch_size,
            preserve_suffix=preserve_suffix,
            return_lse=return_lse,
            sparsecore_layout=sparsecore_layout,
            capped_windows=capped_windows,
            split_q=split_q,
            lse_lane_dense=lse_lane_dense,
            bkv_pieces=bkv_pieces,
            skip_empty_tail=skip_empty_tail,
        )
        if nope_only:
            kernel_body = _nope_only_kernel_body(
                kernel_body,
                num_prefetch=len(scalar_prefetches),
                return_lse=return_lse,
                capped=capped_windows is not None,
            )

        scope_name = (
            f"MLA-{cache_layout}-p_"
            f"{'nope' if nope_only else cache_kv_rope.shape[1]}-"
            f"bz_{batch_size}-gcz_{cache_kv_nope.shape[0]}"
        )
        if capped_windows is not None:
            scope_name += f"-capw_{capped_windows}"
        num_prefetch = len(scalar_prefetches)
        kernel = jax.named_scope(scope_name)(
            pl.pallas_call(
                kernel_body,
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=len(scalar_prefetches),
                    in_specs=in_specs,
                    out_specs=out_specs,
                    grid=grid,
                    scratch_shapes=scratch_shapes,
                ),
                compiler_params=pltpu.CompilerParams(
                    dimension_semantics=("arbitrary",),
                    vmem_limit_bytes=declared_vmem,
                    disable_bounds_checks=True,
                ),
                cost_estimate=cost_estimate,
                out_shape=(
                    [
                        jax.ShapeDtypeStruct(shape=q.shape, dtype=q.dtype),
                        jax.ShapeDtypeStruct(
                            shape=cast(jax.Array, lse).shape,
                            dtype=cast(jax.Array, lse).dtype,
                        ),
                    ]
                    if return_lse
                    else jax.ShapeDtypeStruct(shape=q.shape, dtype=q.dtype)
                ),
                input_output_aliases=(
                    {
                        num_prefetch: 0,
                        num_prefetch + 3 + int(split_q) - int(nope_only): 1,
                    }
                    if return_lse
                    else {
                        # 3 = q; operand indices count the scalar prefetches
                        # (DSV4's "4" also counted attention_sinks).
                        num_prefetch: 0,  # Alias output activation with q
                    }
                ),
                name=scope_name,
            )
        )
        operands = [q, cache_kv_nope]
        if cache_kv_rope is not None:
            operands.append(cache_kv_rope)
        if split_q:
            operands.append(q_pe)
        if return_lse:
            operands.append(cast(jax.Array, lse))
        return kernel(*scalar_prefetches, *operands)

    indices = None if physical_indices is None else physical_indices[start_pos:end_pos]
    skip_empty_tail = False

    # Batching
    small_chunk, kernel_batch_size = _chunk_kernel_batch_size(
        chunk_size,
        attention_kernel_batch_size,
        small_chunk_tokens,
        small_chunk_batch_size,
    )
    assert chunk_size % kernel_batch_size == 0
    # The kernel grid walks [start_pos, batch_end) in `kernel_batch_size`
    # steps, so `batch_end - start_pos` MUST be a multiple of
    # `kernel_batch_size`.
    valid_rows = jnp.maximum(0, jnp.minimum(token_end, end_pos) - start_pos)
    batch_end = start_pos + cdiv(valid_rows, kernel_batch_size) * kernel_batch_size
    num_valid_indices = jnp.maximum(0, batch_end - start_pos) * topk

    # For prefilling of short sequences (or early in the sequence), there are
    # very few number of KVs in the sequence, so different qs' selected topk
    # would have large overlap. This causes gather read hotspotting. We've seen
    # 30%+ performance degradation compared to the no-duplicate-indices case.
    #
    # TODO: we could consider let the caller (tpu-runner) to sort the sequences
    # based on their lengths. For the sequences-segment below certain length,
    # we use a different kernel (dense attention and mask), for the rest of
    # sequences, we use this gather-and-attention kernel.
    if topk_cap is not None:
        # Window-major: window w of the chunk's top-k is rows [w*C, (w+1)*C)
        # of a [W*C, topk_cap] index array; window 0 is the plain `topk_cap`
        # slice. The live bound reaches the last window any gridded row needs
        # (always window 0's live rows, so a chunk without overflow gathers
        # exactly `(batch_end - start) * topk_cap` rows).
        assert capped_windows is not None
        gather_atoms = sparsecore_atoms_per_batch
        if small_chunk and small_chunk_live_gather:
            gather_atoms = small_chunk_gather_atoms
        live_tokens = batch_end - start_pos
        token_windows = jnp.where(
            jnp.arange(chunk_size) < live_tokens,
            (jnp.maximum(kv_lens[start_pos:end_pos], 1) + topk_cap - 1) // topk_cap,
            1,
        )
        live_windows = jnp.clip(jnp.max(token_windows), 1, capped_windows)
        num_live_capped = (live_windows - 1) * chunk_size * topk_cap + jnp.maximum(
            0, live_tokens
        ) * topk_cap
        if window_indices is None:
            assert indices is not None
            window_indices = (
                indices.reshape(chunk_size, capped_windows, topk_cap)
                .transpose(1, 0, 2)
                .reshape(capped_windows * chunk_size, topk_cap)
            )
        gathered_nope_buffer, gathered_rope_buffer = _native_sc_gather(
            cache_kv_nope,
            cache_kv_rope,
            window_indices,
            out_size=chunk_size * topk,
            atoms_per_batch=gather_atoms,
            wait_mode=sparsecore_gather_wait_mode,
            serve_pipelined=sparsecore_gather_pipelined,
            ring_slots=sparsecore_gather_ring_slots,
            num_live_indices=num_live_capped,
            live_multiple=kernel_batch_size * topk_cap,
        )
        gathered_nope_buffer = gathered_nope_buffer.reshape(
            capped_windows * chunk_size, topk_cap, 128
        )
        if gathered_rope_buffer is not None:
            gathered_rope_buffer = gathered_rope_buffer.reshape(
                capped_windows * chunk_size,
                topk_cap // native_sc_gather.ROPE_PACKING,
                128,
            )
    elif sparsecore_layout:
        assert indices is not None
        live_kwargs = {}
        gather_atoms = sparsecore_atoms_per_batch
        if small_chunk and small_chunk_live_gather:
            gather_atoms = small_chunk_gather_atoms
            live_kwargs = dict(
                num_live_indices=num_valid_indices,
                live_multiple=kernel_batch_size * topk,
            )
        elif live_gather_all_chunks:
            live_kwargs = dict(
                num_live_indices=num_valid_indices,
                live_multiple=kernel_batch_size * topk,
            )
        if cache_kv_rope is None and sparsecore_gather_ring_slots > 0:
            if (
                small_chunk
                and small_chunk_live_gather
                and kernel_batch_size == 2
                and not return_lse
            ):
                # Gather the live rows only; the kernel skips the grid's
                # rounding row past them.
                live_kwargs["num_live_indices"] = valid_rows * topk
                skip_empty_tail = True
                atoms_a_row, slots, min_rows = NOPE_DECODE_WIDE_RING
                wide_rows = topk // atoms_a_row
                if (
                    topk % (atoms_a_row * native_sc_gather.NUM_LANES) == 0
                    and dead_atom_rows == 0
                    and native_sc_gather.nope_ring_fits(wide_rows * slots)
                ):
                    live_kwargs["wide"] = (wide_rows, slots)
                    live_kwargs["wide_min_indices"] = min_rows * topk
            out_size = chunk_size * topk
            atom_rows = (
                NOPE_RING_ATOM_ROWS
                if out_size % NOPE_RING_ATOM_ROWS == 0
                else GATHER_ATOM_ROWS
            )
            # Marked runs hold only "-1" padding, which the attention zeroes
            # and masks; a run is whole ring atoms (`prepare_gather_indices`).
            skip_dead_atoms = dead_atom_rows > 0
            if skip_dead_atoms and dead_atom_rows % atom_rows:
                raise ValueError(
                    f"dead_atom_rows ({dead_atom_rows}) must be whole "
                    f"{atom_rows}-row gather atoms"
                )
            gathered_nope_buffer = native_sc_gather.dsa_gather_native_sc_nope_ring(
                cache_kv_nope,
                indices,
                out_size=out_size,
                atom_rows=atom_rows,
                ring_slots=sparsecore_gather_ring_slots,
                num_live_indices=live_kwargs.get("num_live_indices"),
                skip_dead_atoms=skip_dead_atoms,
                wide=live_kwargs.get("wide"),
                wide_min_indices=live_kwargs.get("wide_min_indices", 0),
            )
            gathered_rope_buffer = None
        else:
            gathered_nope_buffer, gathered_rope_buffer = _native_sc_gather(
                cache_kv_nope,
                cache_kv_rope,
                indices,
                out_size=chunk_size * topk,
                atoms_per_batch=gather_atoms,
                wait_mode=sparsecore_gather_wait_mode,
                serve_pipelined=sparsecore_gather_pipelined,
                ring_slots=sparsecore_gather_ring_slots,
                **live_kwargs,
            )
        gathered_nope_buffer = gathered_nope_buffer.reshape(chunk_size, topk, 128)
        if gathered_rope_buffer is not None:
            gathered_rope_buffer = gathered_rope_buffer.reshape(
                chunk_size, topk // native_sc_gather.ROPE_PACKING, 128
            )
    else:
        assert indices is not None and cache_kv_rope is not None
        gathered_nope_buffer, gathered_rope_buffer = dsa_gather.dsa_gather(
            cache_kv_nope,
            cache_kv_rope,
            indices.reshape(-1),
            num_valid_indices=num_valid_indices,
        )
        gathered_nope_buffer = gathered_nope_buffer.reshape(
            chunk_size,
            topk * kv_cache_utils.WORD_BYTES,
            kv_cache_utils.TILE_LANE_BYTES,
        )
        gathered_rope_buffer = gathered_rope_buffer.reshape(chunk_size, topk, -1)
    # We treat each query token as a one independent sequence, attend to their
    # respective gathered kv tokens in the `gathered_kv_buffer`.
    # -1 in topk_indices is padded elements at the end of each row.
    return run_mla_kernel(
        q,
        gathered_nope_buffer,
        gathered_rope_buffer,
        kv_lens,
        start_seq_idx=start_pos,
        end_seq_idx=batch_end,
        kernel_batch_size=kernel_batch_size,
        lse=lse,
        skip_empty_tail=skip_empty_tail,
    )
