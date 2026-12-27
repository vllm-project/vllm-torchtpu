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
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.mla import kv_cache_utils
from vllm_torchtpu.kernels.mla.sparse import dense_prefix, dsa_gather, native_sc_gather

DEFAULT_VMEM_LIMIT_BYTES = 100 * 1024 * 1024
TENSORCORE_CACHE_LAYOUT = "tensorcore"
SPARSECORE_CACHE_LAYOUT = "sparsecore"
DEFAULT_GATHER_AND_ATTENTION_CHUNK_SIZE = 64
# Between a first and a last `gather_and_attention_chunk_size`-token chunk, calls
# gather and attend in chunks of this many tokens
# (`sparse_ragged_paged_attention`'s `interior_chunk_size`).
DEFAULT_INTERIOR_CHUNK_SIZE = 128
DEFAULT_ATTENTION_KERNEL_BATCH_SIZE = 16
# Atoms the native SparseCore gather keeps in flight in its DMA ring; 0 serves
# the gather with its nested `emit_pipeline` instead.
DEFAULT_SPARSECORE_GATHER_RING_SLOTS = 4
# Calls of at least this many tokens stage a chunk's sequence for the
# SparseCore gather (`sparse_ragged_paged_attention`'s `stage_min_tokens`);
# decode buckets stay below it.
DEFAULT_STAGE_MIN_TOKENS = 256
# Calls of at least this many tokens route all-selected prefill chunks to
# `dense_prefix` (`sparse_ragged_paged_attention`'s `dense_prefix_min_tokens`).
DEFAULT_DENSE_PREFIX_MIN_TOKENS = 256
# Calls of more than `small_chunk_tokens` and at most this many tokens (the
# decode buckets) gather and attend in `DEFAULT_DECODE_CHUNK_SIZE`-token chunks
# on a `DEFAULT_DECODE_BATCH_SIZE`-token grid.
DEFAULT_DECODE_BUCKET_TOKENS = 64
DEFAULT_DECODE_CHUNK_SIZE = 32
DEFAULT_DECODE_BATCH_SIZE = 4
# The native SparseCore gather's unit, which `topk_cap` must be a multiple of.
GATHER_ATOM_ROWS = native_sc_gather.OCCURRENCES_PER_ATOM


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
# VMEM cap of `prepare_chunk_gather_tables`' page-table window (each chunk
# row's page-table row); larger chunks or page tables keep the XLA path.
_CHUNK_TABLES_WINDOW_BYTES = 4 * 1024 * 1024


def _gather_page_ids_kernel(windows_ref, logical_ref, out_ref, *, num_chunks):
    logical = logical_ref[...]  # i32[block_tokens, topk]
    out = jnp.zeros_like(logical)
    for c in range(num_chunks):
        window_chunk = windows_ref[
            :, c * _GATHER_PAGE_CHUNK : (c + 1) * _GATHER_PAGE_CHUNK
        ]  # i32[block_tokens, 128]
        local = logical - c * _GATHER_PAGE_CHUNK
        gathered = jnp.take_along_axis(
            window_chunk, jnp.clip(local, 0, _GATHER_PAGE_CHUNK - 1), axis=1
        )
        out = jnp.where((local >= 0) & (local < _GATHER_PAGE_CHUNK), gathered, out)
    out_ref[...] = out


def gather_page_ids(
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    seq_page_ids: jax.Array,  # i32[num_tokens, topk]  (logical page within seq)
    seq_ids_segment: jax.Array,  # i32[num_tokens]  (token -> seq id)
    max_num_seqs: int,
    *,
    block_tokens: int = 8,
) -> jax.Array:
    """Gathers physical page ids for the CSA top-k tokens."""
    num_tokens, topk = seq_page_ids.shape
    pages_per_seq = page_indices.shape[0] // max_num_seqs
    num_chunks = cdiv(pages_per_seq, _GATHER_PAGE_CHUNK)
    padded_pps = num_chunks * _GATHER_PAGE_CHUNK

    page_table = page_indices.reshape(max_num_seqs, pages_per_seq)
    if padded_pps != pages_per_seq:
        page_table = jnp.pad(page_table, ((0, 0), (0, padded_pps - pages_per_seq)))
    # Per-token page-table window. This is a whole-row gather.
    windows = page_table[seq_ids_segment]  # i32[num_tokens, padded_pps]
    logical = jnp.clip(seq_page_ids, 0, pages_per_seq - 1)

    padded_tokens = align_to(num_tokens, block_tokens)
    if padded_tokens != num_tokens:
        pad = padded_tokens - num_tokens
        windows = jnp.pad(windows, ((0, pad), (0, 0)))
        logical = jnp.pad(logical, ((0, pad), (0, 0)))

    out = pl.pallas_call(
        functools.partial(_gather_page_ids_kernel, num_chunks=num_chunks),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                pl.BlockSpec((block_tokens, padded_pps), lambda t: (t, 0)),
                pl.BlockSpec((block_tokens, topk), lambda t: (t, 0)),
            ],
            out_specs=pl.BlockSpec((block_tokens, topk), lambda t: (t, 0)),
            grid=(padded_tokens // block_tokens,),
        ),
        out_shape=jax.ShapeDtypeStruct((padded_tokens, topk), jnp.int32),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            disable_bounds_checks=True,
        ),
        name="gather_page_ids",
    )(windows, logical)
    return out[:num_tokens]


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
    out_ref[...] = page * page_size + token_offset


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
    num_chunks = num_tokens // chunk_size
    blocks_per_chunk = chunk_size // block_tokens
    max_num_seqs = cu_q_lens.shape[0] - 1
    pages_per_seq = page_indices.shape[0] // max_num_seqs

    # Align page table width to vector register boundaries (_GATHER_PAGE_CHUNK).
    padded_pps = align_to(pages_per_seq, _GATHER_PAGE_CHUNK)
    page_table = page_indices.reshape(max_num_seqs, pages_per_seq)
    if padded_pps != pages_per_seq:
        page_table = jnp.pad(page_table, ((0, 0), (0, padded_pps - pages_per_seq)))

    # Associate each token with its sequence ID to look up its page table row.
    tokens_per_seq = cu_q_lens[1:] - cu_q_lens[:-1]
    seq_ids_segment = jnp.repeat(
        jnp.arange(max_num_seqs), tokens_per_seq, total_repeat_length=num_tokens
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
            grid=(live_windows, num_chunks, blocks_per_chunk),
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


def _chunk_gather_tables_kernel(
    seq_ids_ref,  # SMEM i32[num_tokens], non-decreasing
    token_end_ref,  # SMEM i32[1]
    topk_ref,  # i32[chunk_size * rows_per_token, 128]: the chunk's top-k
    pages_ref,  # i32[max_num_seqs, padded_pps]: page table, zero-padded
    *refs,
    chunk_size: int,
    first_token: int,
    chunk_stride: int,
    num_aliased: int,
    topk: int,
    page_size: int,
    pages_per_seq: int,
    total_num_pages: int,
    stage_layout: native_sc_gather.StageLayout | None,
):
    """One chunk of `prepare_chunk_gather_tables`; see there.

    `refs`: `num_aliased` unread inputs (earlier chunks' outputs, aliased to
    the outputs below), the outputs `table_ref` (like `topk_ref`: the chunk's
    gather indices), `kv_lens_ref` (i32[num_chunks, chunk_size], resident) and
    [`stage_ref` (i32[stage_rows, 128]: the chunk's stage vector)], then the
    page-table window scratch. The call's chunk `c` is tokens
    `[first_token + c * chunk_stride, +chunk_size)`.
    """
    table_ref, kv_lens_ref, *stage_refs, windows_ref = refs[num_aliased:]
    rows_per_token = topk // _GATHER_PAGE_CHUNK
    chunk = pl.program_id(0)
    start = first_token + chunk * chunk_stride
    token_end = token_end_ref[0]
    idx = topk_ref[...]
    row = lax.broadcasted_iota(jnp.int32, idx.shape, 0)

    # kv_lens on the MXU, lane-dense: per-row live counts (rows on lanes), then
    # per-token sums of `rows_per_token` rows. Exact: 0/1 bf16 terms, f32 sums.
    row_counts = lax.dot_general(
        jnp.ones((8, _GATHER_PAGE_CHUNK), jnp.bfloat16),
        (idx != -1).astype(jnp.bfloat16),
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    token_of_row = lax.broadcasted_iota(jnp.int32, (idx.shape[0], chunk_size), 0)
    tokens = lax.broadcasted_iota(jnp.int32, (idx.shape[0], chunk_size), 1)
    counts = jnp.dot(
        row_counts.astype(jnp.bfloat16),
        (token_of_row // rows_per_token == tokens).astype(jnp.bfloat16),
        preferred_element_type=jnp.float32,
    )
    kv_lens_ref[pl.ds(chunk, 1), :] = counts[:1].astype(jnp.int32)

    def physical():
        """`prepare_gather_indices`' cache rows of the chunk."""

        def window(t, carry):
            rows = pl.ds(
                pl.multiple_of(t * rows_per_token, rows_per_token), rows_per_token
            )
            windows_ref[rows, :] = jnp.broadcast_to(
                pages_ref[pl.ds(seq_ids_ref[start + t], 1), :],
                (rows_per_token, windows_ref.shape[1]),
            )
            return carry

        lax.fori_loop(0, chunk_size, window, 0, unroll=8)
        seq_page, token_offset = _floor_divmod_const(idx, page_size)
        logical = jnp.clip(seq_page, 0, pages_per_seq - 1)
        page = jnp.zeros_like(logical)
        for pc in range(windows_ref.shape[1] // _GATHER_PAGE_CHUNK):
            local = logical - pc * _GATHER_PAGE_CHUNK
            gathered = jnp.take_along_axis(
                windows_ref[:, pl.ds(pc * _GATHER_PAGE_CHUNK, _GATHER_PAGE_CHUNK)],
                jnp.clip(local, 0, _GATHER_PAGE_CHUNK - 1),
                axis=1,
            )
            page = jnp.where(
                (local >= 0) & (local < _GATHER_PAGE_CHUNK), gathered, page
            )
        # "-1" slots hash to pseudo-random rows, as there; row r of the chunk
        # is token `start + r // rows_per_token`'s slots `(r % rows_per_token) *
        # 128 + lane`.
        flat_element_index = (
            start * topk
            + row * _GATHER_PAGE_CHUNK
            + lax.broadcasted_iota(jnp.int32, idx.shape, 1)
        )
        _, scattered_page = _floor_divmod_const(
            flat_element_index * 104729, total_num_pages
        )
        _, scattered_offset = _floor_divmod_const(
            flat_element_index * 15485863, page_size
        )
        is_padding = idx == -1
        page = jnp.where(is_padding, scattered_page, page)
        token_offset = jnp.where(is_padding, scattered_offset, token_offset)
        return page * page_size + token_offset

    if stage_layout is None:
        table_ref[...] = physical()
        return

    # As `_chunk_sequence_stage`: stage the sequence of the chunk's last live
    # row when its rows' picks are at least twice the positions it must copy.
    # Sequence ids do not decrease, so that sequence's live rows are the
    # chunk's last `count` live rows, `[end - count, end)`.
    (stage_ref,) = stage_refs
    end = jnp.minimum(token_end, start + chunk_size)
    stage_seq = seq_ids_ref[jnp.clip(end - 1, start, start + chunk_size - 1)]

    def mine(t, count):
        tok = start + t
        return count + ((tok < token_end) & (seq_ids_ref[tok] == stage_seq)).astype(
            jnp.int32
        )

    count = lax.fori_loop(0, chunk_size, mine, jnp.int32(0), unroll=8)
    first = end - count
    mine_rows = (row >= (first - start) * rows_per_token) & (
        row < (end - start) * rows_per_token
    )
    needed = jnp.max(jnp.where(mine_rows, idx, -1)) + 1
    num_pages = lax.shift_right_logical(
        needed + page_size - 1, jnp.int32(page_size.bit_length() - 1)
    )
    staged = (
        (needed > 0)
        & (num_pages <= stage_layout.max_pages)
        & (count * topk >= 2 * needed)
    )

    @pl.when(staged & (count == chunk_size))
    def _():
        table_ref[...] = jnp.maximum(idx, 0)

    @pl.when(jnp.logical_not(staged & (count == chunk_size)))
    def _():
        table_ref[...] = jnp.where(staged & mine_rows, jnp.maximum(idx, 0), physical())

    # The stage vector (`StageLayout`): page count, the sequence's pages, and
    # each row's staged flag.
    lane = lax.broadcasted_iota(
        jnp.int32, stage_ref.shape, 0
    ) * _GATHER_PAGE_CHUNK + lax.broadcasted_iota(jnp.int32, stage_ref.shape, 1)
    page = lane - stage_layout.pages_at
    flag = lane - stage_layout.flags_at
    pages = jnp.zeros_like(lane)
    # The whole row at once: Mosaic cannot load a dynamic row at a nonzero
    # lane offset ("dynamic load with unaligned indices").
    seq_pages = pages_ref[pl.ds(stage_seq, 1), :]
    for pc in range(pages_ref.shape[1] // _GATHER_PAGE_CHUNK):
        local = page - pc * _GATHER_PAGE_CHUNK
        gathered = jnp.take_along_axis(
            jnp.broadcast_to(
                seq_pages[:, pc * _GATHER_PAGE_CHUNK : (pc + 1) * _GATHER_PAGE_CHUNK],
                lane.shape,
            ),
            jnp.clip(local, 0, _GATHER_PAGE_CHUNK - 1),
            axis=1,
        )
        pages = jnp.where((local >= 0) & (local < _GATHER_PAGE_CHUNK), gathered, pages)
    stage_ref[...] = jnp.where(
        lane < stage_layout.pages_at,
        jnp.where(staged, num_pages, 0),
        jnp.where(
            page < stage_layout.max_pages,
            pages,
            ((flag >= first - start) & (flag < end - start) & staged).astype(jnp.int32),
        ),
    )


def _chunk_tables_window_bytes(chunk_size: int, topk: int, pages_per_seq: int) -> int:
    """VMEM of `prepare_chunk_gather_tables`' page-table window scratch."""
    rows = chunk_size * topk // _GATHER_PAGE_CHUNK
    return rows * align_to(pages_per_seq, _GATHER_PAGE_CHUNK) * 4


def _chunk_runs(
    chunk_sizes: tuple[int, ...],
) -> list[tuple[int, list[int], list[int]]]:
    """`(size, chunk indices, first tokens)` per run of equal-size chunks.

    One `pallas_call` grid walks a run, so its chunks are evenly spaced in
    index and token: all chunks of a size when they are, else each stretch of
    adjacent ones.
    """
    starts = [sum(chunk_sizes[:i]) for i in range(len(chunk_sizes))]
    runs = []
    for size in dict.fromkeys(chunk_sizes):
        idx = [i for i, s in enumerate(chunk_sizes) if s == size]
        firsts = [starts[i] for i in idx]
        if all(
            len({b - a for a, b in zip(seq, seq[1:])}) <= 1 for seq in (idx, firsts)
        ):
            runs.append((size, idx, firsts))
            continue
        begin = 0
        for k in range(1, len(idx) + 1):
            if k == len(idx) or idx[k] != idx[k - 1] + 1:
                runs.append((size, idx[begin:k], firsts[begin:k]))
                begin = k
    return runs


def prepare_chunk_gather_tables(
    topk_rows: jax.Array,  # i32[num_tokens * topk // 128, 128]
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    seq_ids: jax.Array,  # i32[num_tokens]
    token_end: jax.Array,  # i32[]
    *,
    chunk_size: int,
    topk: int,
    page_size: int,
    total_num_pages: int,
    pages_per_seq: int,
    stage: bool = False,
    chunk_sizes: tuple[int, ...] | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array | None]:
    """Every chunk's SparseCore gather indices (and stage vectors), in one pass.

    `topk_rows` is the top-k token-major, 128 positions to a row: in the
    (8, 128)-tiled layout that is the linear order of both the SparseCore
    top-k's output and the SparseCore gather's index operand, so neither side
    needs a relayout. Returns `(table, kv_lens, stages)`: `table`, shaped like
    `topk_rows`, holds `prepare_gather_indices`' cache rows, except that with
    `stage` the rows `_chunk_sequence_stage` stages keep their positions
    (clamped at 0); `kv_lens` (i32[num_tokens]) is `prepare_gather_indices`'
    too. `stages` (None without `stage`) is i32[num_chunks * stride], chunk
    `c`'s `native_sc_gather.StageLayout` vector starting at `c * stride`,
    `stride = stages.size // num_chunks`.
    `chunk_sizes` (default: `chunk_size` throughout) lists the chunks' token
    counts in order; one `pallas_call` covers each distinct size.
    """
    num_tokens = seq_ids.shape[0]
    rows_per_token = topk // _GATHER_PAGE_CHUNK
    if chunk_sizes is None:
        chunk_sizes = (chunk_size,) * (num_tokens // max(chunk_size, 1))
    if (
        topk % _GATHER_PAGE_CHUNK
        or sum(chunk_sizes) != num_tokens
        or any(size * rows_per_token % 8 for size in chunk_sizes)
        or topk_rows.shape != (num_tokens * rows_per_token, _GATHER_PAGE_CHUNK)
        or page_size & (page_size - 1)
    ):
        raise ValueError(
            f"chunk gather tables need a power-of-two page size ({page_size}), "
            f"top-k rows {topk_rows.shape} of {num_tokens} tokens x {topk} "
            f"(a multiple of {_GATHER_PAGE_CHUNK}) and whole (8, 128) chunks of "
            f"{chunk_sizes} tokens"
        )
    num_chunks = len(chunk_sizes)
    max_num_seqs = page_indices.shape[0] // pages_per_seq
    padded_pps = align_to(pages_per_seq, _GATHER_PAGE_CHUNK)
    page_table = jnp.pad(
        page_indices.reshape(max_num_seqs, pages_per_seq),
        ((0, 0), (0, padded_pps - pages_per_seq)),
    )

    def stage_layout_of(size: int) -> native_sc_gather.StageLayout:
        return native_sc_gather.StageLayout(
            max_pages=pages_per_seq,
            page_rows=page_size,
            num_rows=size,
            log_atoms_per_row=0,  # unused here: the gather derives it
        )

    stage_rows = max(
        align_to(cdiv(stage_layout_of(size).size, _GATHER_PAGE_CHUNK), 8)
        for size in chunk_sizes
    )
    aliased: list[jax.Array] = []  # the previous run's table [and stages]
    kv_lens_rows: dict[int, jax.Array] = {}  # chunk index -> i32[size]
    for size, idx, firsts in _chunk_runs(chunk_sizes):
        run_len = len(idx)
        first, stride = firsts[0], (firsts[1] - firsts[0] if run_len > 1 else 0)
        index_step = idx[1] - idx[0] if run_len > 1 else 0
        chunk_rows = size * rows_per_token
        if first % size == 0 and stride % size == 0:
            rows_spec = pl.BlockSpec(
                (chunk_rows, _GATHER_PAGE_CHUNK),
                lambda c, *_, b=first // size, d=stride // size: (b + c * d, 0),
            )
        else:
            rows_spec = pl.BlockSpec(
                (pl.Element(chunk_rows), pl.Element(_GATHER_PAGE_CHUNK)),
                lambda c, *_, b=first, d=stride: ((b + c * d) * rows_per_token, 0),
            )
        stage_layout = stage_layout_of(size) if stage else None
        out_specs = [
            rows_spec,
            pl.BlockSpec((run_len, size), lambda c, *_: (0, 0)),
        ]
        out_shape = [
            jax.ShapeDtypeStruct(topk_rows.shape, jnp.int32),
            jax.ShapeDtypeStruct((run_len, size), jnp.int32),
        ]
        if stage:
            out_specs.append(
                pl.BlockSpec(
                    (stage_rows, _GATHER_PAGE_CHUNK),
                    lambda c, *_, b=idx[0], d=index_step: (b + c * d, 0),
                )
            )
            out_shape.append(
                jax.ShapeDtypeStruct(
                    (num_chunks * stage_rows, _GATHER_PAGE_CHUNK), jnp.int32
                )
            )
        outs = pl.pallas_call(
            functools.partial(
                _chunk_gather_tables_kernel,
                chunk_size=size,
                first_token=first,
                chunk_stride=stride,
                num_aliased=len(aliased),
                topk=topk,
                page_size=page_size,
                pages_per_seq=pages_per_seq,
                total_num_pages=total_num_pages,
                stage_layout=stage_layout,
            ),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=2,
                in_specs=[
                    rows_spec,
                    pl.BlockSpec(page_table.shape, lambda c, *_: (0, 0)),
                    *[pl.BlockSpec(memory_space=pl.ANY) for _ in aliased],
                ],
                out_specs=out_specs,
                grid=(run_len,),
                scratch_shapes=[pltpu.VMEM((chunk_rows, padded_pps), jnp.int32)],
            ),
            out_shape=out_shape,
            # Operand 4 on (after 2 scalar prefetches, top-k, page table): the
            # earlier runs' table [and stages], which this run completes.
            input_output_aliases={
                4 + k: out for k, out in enumerate((0, 2)[: len(aliased)])
            },
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("arbitrary",),
                disable_bounds_checks=True,
            ),
            name="chunk_gather_tables",
        )(
            seq_ids.astype(jnp.int32),
            jnp.reshape(token_end, (1,)).astype(jnp.int32),
            topk_rows,
            page_table,
            *aliased,
        )
        aliased = [outs[0], *outs[2:]]
        for k, i in enumerate(idx):
            kv_lens_rows[i] = outs[1][k]
    if len(set(chunk_sizes)) == 1:
        kv_lens = outs[1].reshape(-1)
    else:
        kv_lens = jnp.concatenate([kv_lens_rows[i] for i in range(num_chunks)])
    stages = aliased[1].reshape(-1) if stage else None
    return aliased[0], kv_lens, stages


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
    # [3] (start_seq_idx, end_seq_idx, gather_origin) [+ prefix_end]: the
    # gathered buffers' row 0 is token gather_origin.
    start_end_seq_idx_ref,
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
    rope_packed: bool = False,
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
    # Packed ROPE (`rope_packed`, SparseCore layout, uncapped): the gathered
    # ROPE has no zero lanes. Row r holds keys 4 r + b (byte b) in its low 64
    # lanes and keys bkv_sz / 2 + 4 r + b in its high 64 lanes, so the ROPE
    # scores of each half are one einsum against q_pe placed in that half.
    #
    # Capped mode (`capped_windows` = W set, SparseCore layout only): the
    # gathered buffers hold W windows of `bkv_sz` rows per token, window-major
    # (`[W * chunk, bkv_sz, ...]`), and the pipelined body attends window 0
    # exactly like the uncapped path. Tokens with more than `bkv_sz` live rows
    # are recomputed over all their windows by an online-softmax fix-up with
    # double-buffered window DMAs (two-slot scratch trails the usual scratch).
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
            sems,  # [5, 2]
        ) = refs
    else:
        (
            o_hbm_ref,
            bkv_nope_x2_ref,
            bkv_rope_x2_ref,
            bq_x2_ref,
            bo_x2_ref,
            sems,  # [4, 2]
        ) = refs
        lse_hbm_ref = None
        blse_x2_ref = None

    assert q_hbm_ref.shape == o_hbm_ref.shape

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
    gather_origin = start_end_seq_idx_ref[2]
    if preserve_suffix:
        prefix_end = start_end_seq_idx_ref[3]

    batch_start_seq_idx = start_seq_idx + pl.program_id(0) * batch_size
    batch_end_seq_idx = batch_start_seq_idx + batch_size - 1

    def attention_step1_qk_softmax(
        q,  # [num_q_heads, head_dim]
        kv,  # [bkv_sz, head_dim] <- Correspond to data from bkv_*_x2_ref
        kv_len,  # i32[] number of valid (non "-1") top-k rows in kv
        nope_t=None,  # [nope_dim, bkv_sz] kv's NOPE columns, transposed
    ):
        assert len(q.shape) == 2
        assert q.shape[0] % num_q_heads == 0
        assert q.shape[1] == head_dim
        if not rope_packed:
            assert kv.shape == (bkv_sz, head_dim)

        # Single-block softmax: each query attends exactly one gathered kv
        # block, so no FlashAttention running-max/rescale state (GLM-5.2 DSA
        # has no SWA or sinks). The step1/step2 split only interleaves VPU
        # and MXU work across batch entries.
        if rope_packed:
            # kv: NOPE [bkv_sz, nope_dim]; rope_kv: packed ROPE [bkv_sz / 2, 128].
            _, rope_kv = kv
            # q_pe in the low lanes, its zero pad in the high ones. Each half
            # of the keys accumulates as the grouped path does.
            q_pe = q[:, nope_dim:]
            q_pe_high = pltpu.roll(q_pe, rope_kv.shape[-1] // 2, 1)
            half = bkv_sz // 2
            s = jnp.concatenate(
                [
                    jnp.dot(
                        q[:, :nope_dim],
                        nope_t[:, i * half : (i + 1) * half],
                        preferred_element_type=jnp.float32,
                    )
                    + jnp.einsum(
                        "nd,md->nm", qr, rope_kv, preferred_element_type=jnp.float32
                    )
                    for i, qr in enumerate((q_pe, q_pe_high))
                ],
                axis=1,
            )
        elif nope_t is None:
            s = jnp.einsum("nd,md->nm", q, kv, preferred_element_type=jnp.float32)
        else:
            # Against kv, Mosaic transposes kv inside the MXU weight push;
            # the NOPE part arrives pre-transposed and takes a plain push.
            s = jnp.dot(q[:, :nope_dim], nope_t, preferred_element_type=jnp.float32)
            s += jnp.einsum(
                "nd,md->nm",
                q[:, nope_dim:],
                kv[:, nope_dim:],
                preferred_element_type=jnp.float32,
            )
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

    def _fetch_bkv_batch(seq_idx_start, bkv_sem_idx, *, wait=False):
        sem_nope = sems.at[0, bkv_sem_idx]
        sem_rope = sems.at[3, bkv_sem_idx]

        bkv_nope_vmem_ref = bkv_nope_x2_ref.at[bkv_sem_idx, :]
        bkv_rope_vmem_ref = bkv_rope_x2_ref.at[bkv_sem_idx, :]

        # The index into cache_kv_hbm_ref should be relative to the current
        # chunk.
        page_idx_start = seq_idx_start - gather_origin
        if not wait:
            _async_copy(
                cache_kv_nope_hbm_ref.at[pl.ds(page_idx_start, batch_size)],
                bkv_nope_vmem_ref,
                sem_nope,
                wait,
            )
            _async_copy(
                cache_kv_rope_hbm_ref.at[pl.ds(page_idx_start, batch_size)],
                bkv_rope_vmem_ref,
                sem_rope,
                wait,
            )
        else:
            dst_nope = bkv_nope_vmem_ref
            _async_copy(src=dst_nope, dst=dst_nope, sem=sem_nope, wait=True)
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

    # SparseCore-layout tails are zeroed in VMEM before the batch is read
    # (`zero_kv_tails`), so the main loop carries no per-row mask.
    tails_zeroed_in_vmem = sparsecore_layout and capped_windows is None

    def load_bkv(bkv_sem_idx, batch_idx):
        """`(kv, nope_t)`: nope_t is None outside the SparseCore layout.

        nope_t is built from the unmasked rows: the score mask replaces
        whatever a tail row scores, so only kv (read by P.V) is masked.
        """
        nope_ref = bkv_nope_x2_ref.at[bkv_sem_idx, batch_idx]
        bands = sparsecore_nope_bands(nope_ref) if sparsecore_layout else None
        if bands is not None and capped_windows is None:
            # Park the bands in the raw rows' slot (only the capped fix-up
            # re-reads those) so P.V and the transposes load them from VMEM
            # instead of the register allocator spilling them.
            rows = bkv_sz // len(bands)
            for j, band in enumerate(bands):
                nope_ref[pl.ds(j * rows, rows), :] = pltpu.bitcast(band, jnp.uint32)
            bands = [
                pltpu.bitcast(nope_ref[pl.ds(j * rows, rows), :], jnp.uint8)
                for j in range(len(bands))
            ]
        if rope_packed:
            assert bands is not None
            bkv = (
                pltpu.bitcast(jnp.concatenate(bands, axis=-1), jnp.float8_e4m3fn),
                pltpu.bitcast(
                    pltpu.bitcast(
                        bkv_rope_x2_ref.at[bkv_sem_idx, batch_idx][...], jnp.uint8
                    ),
                    jnp.float8_e4m3fn,
                ),
            )
        else:
            bkv = unpack_bkv(
                nope_ref,
                bkv_rope_x2_ref.at[bkv_sem_idx, batch_idx],
                lambda: kv_lens_ref[batch_start_seq_idx + batch_idx],
                mask_tail=not tails_zeroed_in_vmem,
                nope_bands=bands,
            )
        if bands is None:
            return bkv, None
        nope_t = jnp.concatenate(
            [pltpu.bitcast(band.T, jnp.float8_e4m3fn) for band in bands], axis=0
        )
        return bkv, nope_t

    def zero_kv_tails(bkv_sem_idx):
        """Zeroes the SparseCore-layout rows past each token's live count.

        Only tokens with fewer than `bkv_sz` live rows (the first `bkv_sz`
        positions of a sequence, padding tokens) take the branch. NOPE holds
        one u32 row per token; ROPE packs token 4r + b in byte b of row r.
        """

        def zero_token(batch_idx, carry):
            kv_len = kv_lens_ref[batch_start_seq_idx + batch_idx]

            @pl.when(kv_len < bkv_sz)
            def _():
                nope_ref = bkv_nope_x2_ref.at[bkv_sem_idx, batch_idx]
                rows = lax.broadcasted_iota(jnp.int32, nope_ref.shape, 0)
                nope_ref[...] = jnp.where(rows < kv_len, nope_ref[...], 0)
                rope_ref = bkv_rope_x2_ref.at[bkv_sem_idx, batch_idx]
                tokens = lax.broadcasted_iota(jnp.int32, rope_ref.shape, 0) * 4
                if rope_packed:
                    high = (
                        lax.broadcasted_iota(jnp.int32, rope_ref.shape, 1)
                        >= rope_ref.shape[-1] // 2
                    )
                    tokens += jnp.where(high, bkv_sz // 2, 0)
                live_bytes = jnp.clip(kv_len - tokens, 0, 4).astype(jnp.uint32)
                keep = jnp.where(
                    live_bytes == 4,
                    jnp.uint32(0xFFFFFFFF),
                    (jnp.uint32(1) << (live_bytes * 8)) - 1,
                )
                rope_ref[...] = rope_ref[...] & keep

            return carry

        lax.fori_loop(0, batch_size, zero_token, 0)

    def sparsecore_nope_bands(bkv_nope_ref):
        """u8[bkv_sz, 128] tiles of NOPE dims [128 j, 128 j + 128), j = 0..3.

        Native SC returns one uint32[128] row per token, word l byte j being
        dim 128 j + l. Rows 4r + b (four strided loads) through a 4x4 byte
        transpose give, per j, words whose byte b is token 4r + b: the packed
        uint8 tile, with no unpack/repack relayout of the whole row.
        """
        packing = native_sc_gather.ROPE_PACKING
        quad = [
            bkv_nope_ref[pl.ds(b, bkv_sz // packing, stride=packing), :]
            for b in range(packing)
        ]
        return [
            pltpu.bitcast(band, jnp.uint8)
            for band in native_sc_gather.transpose_quad(quad)
        ]

    def unpack_bkv(
        bkv_nope_ref, bkv_rope_ref, get_kv_len, mask_tail=True, nope_bands=None
    ):
        if sparsecore_layout:
            if nope_bands is None:
                nope_bands = sparsecore_nope_bands(bkv_nope_ref)
            bkv_nope = jnp.concatenate(nope_bands, axis=-1)
        else:
            bkv_nope = bkv_nope_ref[...].reshape(bkv_sz, nope_dim)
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
        if not mask_tail:
            return bkv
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
            return (
                pltpu.make_async_copy(
                    cache_kv_nope_hbm_ref.at[row],
                    fix_nope_ref.at[slot],
                    fix_sems.at[0, slot],
                ),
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
                local_idx = seq_idx - gather_origin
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
                        bkv_rope_x2_ref.at[bi_sem_idx, batch_idx],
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
                        fix_nope_ref.at[slot], fix_rope_ref.at[slot], lambda: rem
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

    def value_kv(bkv):
        """The P.V operand: packed ROPE keeps the NOPE rows apart."""
        return bkv[0] if rope_packed else bkv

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

        prev_p = None
        prev_bkv = None
        prev_l_sum = None
        prev_m = None

        def write_blse(batch_idx, m, l_sum):
            # log-sum-exp in the *unshifted* frame, so a peer holding a
            # disjoint slice of the same token's top-k can merge with
            # o = sum_r softmax(lse_r) * o_r without knowing our max.
            if not return_lse:
                return
            store_blse(bo_sem_idx, batch_idx, m + jnp.log(l_sum))

        # Wait for cur blocks if not ready yet
        wait_fetch_bq_batch(batch_start_seq_idx, bi_sem_idx)
        wait_fetch_bkv_batch(batch_start_seq_idx, bi_sem_idx)
        if tails_zeroed_in_vmem:
            zero_kv_tails(bi_sem_idx)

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

        for batch_idx in range(batch_size):
            kv_len = kv_lens_ref[batch_start_seq_idx + batch_idx]
            bkv, nope_t = load_bkv(bi_sem_idx, batch_idx)
            bq = load_bq(bi_sem_idx, batch_idx)
            p, l_sum, m = attention_step1_qk_softmax(bq, bkv, kv_len, nope_t)

            if prev_p is not None:
                assert prev_bkv is not None
                assert prev_l_sum is not None
                out = attention_step2_pv(prev_p, value_kv(prev_bkv), prev_l_sum)

                # Store output from acc to bo.
                bo_x2_ref.at[bo_sem_idx, batch_idx - 1][...] = out[:, :o_dim]
                write_blse(batch_idx - 1, prev_m, prev_l_sum)

            prev_p = p
            prev_bkv = bkv
            prev_l_sum = l_sum
            prev_m = m

        # end of pipelining loop
        out = attention_step2_pv(prev_p, value_kv(prev_bkv), prev_l_sum)
        bo_x2_ref.at[bo_sem_idx, batch_size - 1][...] = out[:, :o_dim]
        write_blse(batch_size - 1, prev_m, prev_l_sum)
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


def _chunk_gather_atoms(
    chunk_size: int,
    attention_kernel_batch_size: int,
    small_chunk_tokens: int,
    small_chunk_batch_size: int | None,
    small_chunk_live_gather: bool,
    small_chunk_gather_atoms: int,
    sparsecore_atoms_per_batch: int,
) -> int:
    """The native gather's `atoms_per_batch` -- as `sparse_attention_chunk`."""
    small_chunk, _ = _chunk_kernel_batch_size(
        chunk_size,
        attention_kernel_batch_size,
        small_chunk_tokens,
        small_chunk_batch_size,
    )
    if small_chunk and small_chunk_live_gather:
        return small_chunk_gather_atoms
    return sparsecore_atoms_per_batch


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
# per-token kv_lens derive from the "-1" padding in `topk_indices`, a tail
# that a row has only when it picked every causal key (`dense_prefix_min_tokens`).
@functools.partial(
    jax.jit,
    static_argnames=(
        "sm_scale",
        "k_scale",
        "attention_kernel_batch_size",
        "gather_and_attention_chunk_size",
        "interior_chunk_size",
        "vmem_limit_bytes",
        "return_lse",
        "cache_layout",
        "sparsecore_atoms_per_batch",
        "sparsecore_gather_wait_mode",
        "sparsecore_gather_pipelined",
        "sparsecore_gather_ring_slots",
        "small_chunk_tokens",
        "stage_min_tokens",
        "dense_prefix_min_tokens",
        "small_chunk_batch_size",
        "small_chunk_live_gather",
        "small_chunk_gather_atoms",
        "live_gather_all_chunks",
        "topk_cap",
        "lse_lane_dense",
        "decode_bucket_tokens",
        "decode_chunk_size",
        "decode_batch_size",
        "packed_rope",
    ),
)
def sparse_ragged_paged_attention(
    q: jax.Array,  # [max_num_tokens, actual_num_q_heads, head_dim]
    # TensorCore: u8[pages, page_size, 4, 128].
    # SparseCore: u32[pages, page_size, 128].
    cache_kv_nope: jax.Array,
    # TensorCore: u8[pages, page_size/4, 4, 128].
    # SparseCore: u32[pages, page_size/tokens_per_row, 128].
    cache_kv_rope: jax.Array,
    topk_indices: jax.Array,  # i32[max_num_tokens, csa_topk]
    page_indices: jax.Array | None,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]
    *,
    sm_scale: float = 1.0,
    k_scale: float = 1.0,
    # Kernel optimization params.
    gather_and_attention_chunk_size: int = (DEFAULT_GATHER_AND_ATTENTION_CHUNK_SIZE),
    interior_chunk_size: int | None = DEFAULT_INTERIOR_CHUNK_SIZE,
    attention_kernel_batch_size: int = DEFAULT_ATTENTION_KERNEL_BATCH_SIZE,
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
    return_lse: bool = False,
    cache_layout: str = TENSORCORE_CACHE_LAYOUT,
    sparsecore_atoms_per_batch: int = 16,
    sparsecore_gather_wait_mode: str = "overlap_rope",
    sparsecore_gather_pipelined: bool = True,
    sparsecore_gather_ring_slots: int = DEFAULT_SPARSECORE_GATHER_RING_SLOTS,
    small_chunk_tokens: int = 16,
    stage_min_tokens: int = DEFAULT_STAGE_MIN_TOKENS,
    dense_prefix_min_tokens: int = DEFAULT_DENSE_PREFIX_MIN_TOKENS,
    small_chunk_batch_size: int | None = 1,
    small_chunk_live_gather: bool = True,
    small_chunk_gather_atoms: int = 1,
    live_gather_all_chunks: bool = True,
    topk_cap: int | None = None,
    q_pe: jax.Array | None = None,
    lse_lane_dense: bool = False,
    decode_bucket_tokens: int = DEFAULT_DECODE_BUCKET_TOKENS,
    decode_chunk_size: int = DEFAULT_DECODE_CHUNK_SIZE,
    decode_batch_size: int = DEFAULT_DECODE_BATCH_SIZE,
    packed_rope: bool = True,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """MLA Ragged paged attention that supports mixed prefill and decode.

    Args:
      q: concatenated all sequences' queries.
      cache_kv_nope: the current kv cache for nope.
      cache_kv_rope: the current kv cache for rope.
      topk_indices: for each query token, the indices of the top k key tokens to
        attend to, padded with a tail of -1 only when the token has fewer than
        top k causal candidates (it then picked them all, positions
        [0, kv_len)); the dense-prefix route relies on this.
      page_indices: flattened page indices look-up table by (seq_id, page_id).
      cu_q_lens: the cumulative sum of the effective query lengths. Similar to
        kv_lens, only the first num_seqs+1 values are valid.
      distribution: (i, j, k) represents that sequences[0:i] are decode-only,
        sequences[i:j] are chunked-prefill-only, and sequences[j:k] are mixed. The
        k is also the total number of sequences.
      sm_scale: the softmax scale which will be applied to the Q@K^T.
      k_scale: per-tensor dequantization scale for the fp8 nope cache.
      interior_chunk_size: SparseCore layout, uncapped (None disables):
        between a first and a last `gather_and_attention_chunk_size`-token
        chunk, gather and attend in chunks of this many tokens when it is a
        larger multiple of that chunk and they tile the call. The edge
        chunks keep the first gather and the last, uncontended attention
        short; the wide ones halve the per-chunk gather and attention calls.
        Same output for every row.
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
        DMA ring of this many atoms (`dsa_gather_native_sc(ring_slots=...)`)
        instead of its nested `emit_pipeline`; 0 keeps the pipeline.
        Bit-identical output.
      small_chunk_tokens: Chunks of at most this many tokens (the decode
        bucket) take the small-chunk path below; 0 disables it. Full
        `gather_and_attention_chunk_size` prefill chunks are unaffected.
      stage_min_tokens: SparseCore layout with a page table and the DMA-ring
        gather only: in calls of at least this many tokens (0 disables),
        each chunk whose rows mostly pick from one sequence stages that
        sequence's pages in SparseCore shared VMEM and gathers those rows
        from there (`dsa_gather_native_sc`'s `stage`). Same output.
      dense_prefix_min_tokens: SparseCore layout with a page table, split q,
        no cap and no lse only: in calls of at least this many tokens (0
        disables), a full chunk whose rows all belong to one sequence and
        select every causal key (prefill while the sequence is shorter than
        `topk`) attends that sequence's cache rows directly
        (`dense_prefix.dense_prefix_attention`) instead of gathering them.
        Same keys, values and mask; only summation order differs.
      small_chunk_batch_size: Attention grid step for small chunks, so the
        traced grid `cdiv(real tokens, batch)` walks real tokens only. None
        keeps `attention_kernel_batch_size`.
      small_chunk_live_gather: For small chunks on the SparseCore layout, bound
        the native SparseCore gather to the rows the attention grid reads,
        `[start_pos, batch_end) x topk`; the remaining rows stay unwritten.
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
      decode_bucket_tokens: SparseCore layout, uncapped: calls of more than
        `small_chunk_tokens` and at most this many tokens (decode buckets)
        gather and attend in `decode_chunk_size`-token chunks with a
        `decode_batch_size`-token attention grid, in place of
        `gather_and_attention_chunk_size` and `attention_kernel_batch_size`.
        Same output for every live row.
      decode_chunk_size: See `decode_bucket_tokens`.
      decode_batch_size: See `decode_bucket_tokens`.
      packed_rope: SparseCore layout with 16-word ROPE rows, split q, DMA-ring
        gather, uncapped: gather the selected ROPE rows without the grouped
        layout's zero lanes (`dsa_gather_native_sc(rope_packed=True)`), half
        the ROPE bytes. Same output.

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
    if sparsecore_layout:
        if (
            cache_kv_nope.dtype != jnp.uint32
            or cache_kv_nope.ndim != 3
            or cache_kv_nope.shape[-1] != 128
        ):
            raise ValueError(
                "sparsecore NOPE cache must be uint32[pages,page_size,128]"
            )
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
    else:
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

    if (
        sparsecore_layout
        and topk_cap is None
        and small_chunk_tokens < q.shape[0] <= decode_bucket_tokens
    ):
        # Each chunk's attention runs while the next chunk gathers, and the
        # fine grid bounds both to the live rows (a ragged decode batch).
        gather_and_attention_chunk_size = decode_chunk_size
        attention_kernel_batch_size = decode_batch_size
        small_chunk_tokens = 0
        interior_chunk_size = None
    chunk_sizes = _chunk_sizes(
        q.shape[0],
        gather_and_attention_chunk_size,
        interior_chunk_size if sparsecore_layout and topk_cap is None else None,
    )
    num_chunks = len(chunk_sizes)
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
    # Uncapped SparseCore gathers read one call-wide table that
    # `prepare_chunk_gather_tables` builds; otherwise each chunk slices the
    # `prepare_gather_indices` rows.
    chunk_tables = (
        sparsecore_layout
        and not window_prep
        and topk_cap is None
        and page_indices is not None
        and q.shape[0] % uniform_chunk == 0
        and topk % _GATHER_PAGE_CHUNK == 0
        and uniform_chunk * topk // _GATHER_PAGE_CHUNK % 8 == 0
        and page_size & (page_size - 1) == 0
        and _chunk_tables_window_bytes(
            max(chunk_sizes), topk, page_indices.shape[0] // (cu_q_lens.shape[0] - 1)
        )
        <= _CHUNK_TABLES_WINDOW_BYTES
    )
    window_indices_all = None
    chunk_window_rows = 0  # rows of `window_indices_all` per chunk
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
    elif chunk_tables:
        # Built below, with `kv_lens`.
        physical_indices = None
    else:
        kv_lens, physical_indices = prepare_gather_indices(
            topk_indices,
            page_indices,
            cu_q_lens,
            page_size=page_size,
            total_num_pages=cache_kv_nope.shape[0],
        )
    stage_pages_per_seq = 0
    if (
        sparsecore_layout
        and topk_cap is None
        and page_indices is not None
        and sparsecore_gather_ring_slots >= 2
        and 0 < stage_min_tokens <= q.shape[0]
    ):
        stage_pages_per_seq = _stage_pages_per_seq(
            page_indices.shape[0] // (cu_q_lens.shape[0] - 1),
            page_size,
            cache_kv_nope.size // (cache_kv_nope.shape[0] * page_size) * 4,
            cache_kv_rope.size // (cache_kv_nope.shape[0] * page_size) * 4,
            topk,
        )
    use_dense_prefix = (
        sparsecore_layout
        and topk_cap is None
        and page_indices is not None
        and q_pe is not None
        and not return_lse
        and 0 < dense_prefix_min_tokens <= q.shape[0]
        and q.shape[0] % gather_and_attention_chunk_size == 0
        and dense_prefix.supported(
            num_heads=num_q_heads,
            nope_dim=q.shape[-1],
            rope_dim=q_pe.shape[-1],
            page_size=page_size,
            rope_words=rope_words,
            topk=topk,
        )
    )
    seq_ids = (
        _token_seq_ids(cu_q_lens, q.shape[0])
        if stage_pages_per_seq or use_dense_prefix or chunk_tables
        else None
    )

    def stages_chunk(chunk_size: int) -> bool:
        return bool(stage_pages_per_seq) and native_sc_gather.serves_with_ring(
            chunk_size * topk,
            _chunk_gather_atoms(
                chunk_size,
                attention_kernel_batch_size,
                small_chunk_tokens,
                small_chunk_batch_size,
                small_chunk_live_gather,
                small_chunk_gather_atoms,
                sparsecore_atoms_per_batch,
            ),
            sparsecore_gather_ring_slots,
            rope_words,
        )

    if stage_pages_per_seq and len({stages_chunk(c) for c in chunk_sizes}) > 1:
        raise ValueError(
            f"chunks of {sorted(set(chunk_sizes))} tokens must all stage or not"
        )
    gather_table = stage_vectors = None
    if chunk_tables:
        assert seq_ids is not None and page_indices is not None
        # 128 positions a row, token-major: the flat top-k's linear order, so
        # nothing relayouts it into [num_tokens, topk] tiles.
        table_rows, kv_lens, stage_vectors = prepare_chunk_gather_tables(
            topk_indices.reshape(-1, _GATHER_PAGE_CHUNK),
            page_indices,
            seq_ids,
            cu_q_lens[distribution[2]],
            chunk_size=uniform_chunk,
            topk=topk,
            page_size=page_size,
            total_num_pages=cache_kv_nope.shape[0],
            pages_per_seq=page_indices.shape[0] // (cu_q_lens.shape[0] - 1),
            stage=stages_chunk(uniform_chunk),
            chunk_sizes=chunk_sizes,
        )
        gather_table = table_rows.reshape(q.shape[0], topk)

    dense_chunks = None
    if use_dense_prefix:
        assert seq_ids is not None and page_indices is not None and q_pe is not None
        _, dense_batch = _chunk_kernel_batch_size(
            gather_and_attention_chunk_size,
            attention_kernel_batch_size,
            small_chunk_tokens,
            small_chunk_batch_size,
        )
        pages_per_seq = page_indices.shape[0] // (cu_q_lens.shape[0] - 1)
        dense_chunks, dense_info, dense_meta = _dense_prefix_plan(
            kv_lens,
            seq_ids,
            topk=topk,
            token_end=cu_q_lens[distribution[2]],
            chunk_size=gather_and_attention_chunk_size,
            batch_size=dense_batch,
        )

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

    for i, size in enumerate(chunk_sizes):
        start_pos = sum(chunk_sizes[:i])
        end_pos = min(start_pos + size, q.shape[0])
        stage = packed_stage = None
        if stage_vectors is not None:
            stride = stage_vectors.size // num_chunks
            packed_stage = (stage_vectors, i * stride, stage_pages_per_seq)
        elif not chunk_tables and stages_chunk(end_pos - start_pos):
            assert physical_indices is not None and page_indices is not None
            assert seq_ids is not None
            stage = _chunk_sequence_stage(
                topk_indices,
                physical_indices,
                seq_ids,
                page_indices,
                start_pos=start_pos,
                end_pos=end_pos,
                token_end=cu_q_lens[distribution[2]],
                page_size=page_size,
                pages_per_seq=stage_pages_per_seq,
            )
        result = sparse_attention_chunk(
            q,
            cache_kv_nope,
            cache_kv_rope,
            kv_lens,
            physical_indices,
            lse,
            start_pos=start_pos,
            end_pos=end_pos,
            token_end=cu_q_lens[distribution[2]],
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
            gather_stage=stage,
            dense_chunk=(
                None
                if dense_chunks is None
                else _dense_units(
                    dense_chunks, start_pos, end_pos, gather_and_attention_chunk_size
                )
            ),
            gather_table=gather_table,
            packed_stage=packed_stage,
            packed_rope=packed_rope,
        )
        if return_lse:
            q, lse = result
        else:
            q = result

    if dense_chunks is not None:
        # After the chunks: a sparse chunk inside its row range then already
        # holds its outputs, which it passes through.
        q = dense_prefix.dense_prefix_attention(
            q,
            q_pe,
            cache_kv_nope,
            cache_kv_rope,
            kv_lens,
            page_indices,
            dense_info,
            dense_meta,
            topk=topk,
            pages_per_seq=pages_per_seq,
            sm_scale=sm_scale,
            k_scale=k_scale,
            batch_size=dense_batch,
            chunk_size=gather_and_attention_chunk_size,
            vmem_limit_bytes=vmem_limit_bytes,
        )

    # [max_num_tokens, actual_num_q_heads, actual_head_dim]
    out = prepare_outputs(q, actual_num_q_heads, actual_head_dim)
    if return_lse:
        if lse_lane_dense:
            return out, cast(jax.Array, lse)[:, :actual_num_q_heads]
        return out, cast(jax.Array, lse)[:, :actual_num_q_heads, 0]
    return out


def _chunk_sizes(
    num_tokens: int, chunk_size: int, interior_chunk_size: int | None
) -> tuple[int, ...]:
    """Token counts of the call's gather + attention chunks, in order.

    A first and a last `chunk_size` chunk around `interior_chunk_size` ones
    when `interior_chunk_size` is a larger multiple of `chunk_size` and those
    tile `num_tokens` exactly; otherwise `chunk_size` throughout (the last
    chunk may be short).
    """
    interior = num_tokens - 2 * chunk_size
    if (
        interior_chunk_size is None
        or interior_chunk_size <= chunk_size
        or interior_chunk_size % chunk_size
        or interior <= 0
        or interior % interior_chunk_size
    ):
        return tuple(
            min(chunk_size, num_tokens - start)
            for start in range(0, num_tokens, chunk_size)
        )
    return (
        (chunk_size,)
        + (interior_chunk_size,) * (interior // interior_chunk_size)
        + (chunk_size,)
    )


def _dense_units(
    dense: jax.Array, start_pos: int, end_pos: int, unit: int
) -> jax.Array:
    """`sparse_attention_chunk`'s `dense_chunk`: the flags of the `unit`-token
    dense-prefix chunks in `[start_pos, end_pos)` (a scalar for one)."""
    units = dense[start_pos // unit : cdiv(end_pos, unit)]
    return units[0] if units.shape[0] == 1 else units


def _stage_pages_per_seq(
    pages_per_seq: int,
    page_size: int,
    nope_token_bytes: int,
    rope_token_bytes: int,
    topk: int,
) -> int:
    """Page-table width a sequence stage covers, or 0 when it cannot stage.

    A stage holds every page a sequence's table row can name, so it must fit
    the SparseCore shared VMEM a stage may take.
    """
    stage_bytes = pages_per_seq * page_size * (nope_token_bytes + rope_token_bytes)
    atoms_per_row = topk // GATHER_ATOM_ROWS
    if (
        stage_bytes > native_sc_gather.STAGE_SPMEM_BYTES
        or page_size % native_sc_gather.STAGE_UNIT_ROWS
        or page_size & (page_size - 1)
        or topk % GATHER_ATOM_ROWS
        or atoms_per_row & (atoms_per_row - 1)
    ):
        return 0
    return pages_per_seq


def _token_seq_ids(cu_q_lens: jax.Array, num_tokens: int) -> jax.Array:
    """i32[num_tokens]: the sequence each query token belongs to."""
    max_num_seqs = cu_q_lens.shape[0] - 1
    return jnp.repeat(
        jnp.arange(max_num_seqs, dtype=jnp.int32),
        cu_q_lens[1:] - cu_q_lens[:-1],
        total_repeat_length=num_tokens,
    )


def _chunk_sequence_stage(
    topk_indices: jax.Array,  # i32[max_num_tokens, topk], positions in the seq
    physical_indices: jax.Array,  # i32[max_num_tokens, topk], cache rows
    seq_ids: jax.Array,  # i32[max_num_tokens]
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    *,
    start_pos: int,
    end_pos: int,
    token_end: jax.Array,
    page_size: int,
    pages_per_seq: int,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
    """The gather indices and `stage` of chunk `[start_pos, end_pos)`.

    Stages the sequence of the chunk's last live row when its rows' picks
    are at least twice the positions it must copy: a prefill chunk's queries
    pick their top-k from the same prefix, a decode row from its own
    sequence alone. Staged rows keep their positions in the sequence (a
    "-1" tail slot reads position 0; the consumer masks it), the others
    their cache rows. A chunk with no staged row copies no page.
    """
    topk = topk_indices.shape[1]
    rows = jnp.arange(start_pos, end_pos)
    seq = seq_ids[start_pos:end_pos]
    last = jnp.clip(jnp.minimum(token_end, end_pos) - 1, start_pos, end_pos - 1)
    stage_seq = seq_ids[last]
    mine = (rows < token_end) & (seq == stage_seq)
    positions = topk_indices[start_pos:end_pos]
    needed = jnp.max(jnp.where(mine[:, None], positions, -1)) + 1
    num_pages = (needed + page_size - 1) // page_size
    staged = (
        (needed > 0)
        & (num_pages <= pages_per_seq)
        & (jnp.sum(mine) * topk >= 2 * needed)
    )
    num_pages = jnp.where(staged, num_pages, 0).astype(jnp.int32)
    pages = lax.dynamic_slice(
        page_indices, (stage_seq * pages_per_seq,), (pages_per_seq,)
    )
    staged_rows = mine & staged
    indices = jnp.where(
        staged_rows[:, None],
        jnp.maximum(positions, 0),
        physical_indices[start_pos:end_pos],
    )
    return indices, (pages, num_pages, staged_rows.astype(jnp.int32))


def _dense_prefix_plan(
    kv_lens: jax.Array,  # i32[num_tokens]
    seq_ids: jax.Array,  # i32[num_tokens]
    *,
    topk: int,
    token_end: jax.Array,
    chunk_size: int,
    batch_size: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """`(dense, chunks, meta)` for `dense_prefix.dense_prefix_attention`.

    A chunk is dense when it has live rows, they all belong to its first row's
    sequence, and each picked fewer than topk keys. The indexer pads a row with
    -1 (a tail) only when it has fewer causal candidates than topk, having
    picked them all: positions `[0, kv_len)`, as masked_dense's analytic route
    assumes. A row at position topk - 1 picked them all too but is not
    detected; its chunk stays sparse. The test reads each row's live count
    only (with the "-1" tail, `0 < kv_len < topk` means its first index is
    live and its last a tail): every chunk's gather waits on it, and a pass
    over all indices (an exact test) cost +3.5% on whole-layer calls with no
    dense chunk.
    dense: bool[num_chunks]. chunks and meta: the kernel's operands.
    """
    num_tokens = seq_ids.shape[0]
    num_chunks = num_tokens // chunk_size
    rows = jnp.arange(num_tokens, dtype=jnp.int32)
    all_selected = (kv_lens > 0) & (kv_lens < topk)
    seq = seq_ids.reshape(num_chunks, chunk_size)
    live = (rows < token_end).reshape(num_chunks, chunk_size)
    ok = ~live | ((seq == seq[:, :1]) & all_selected.reshape(num_chunks, chunk_size))
    starts = jnp.arange(num_chunks, dtype=jnp.int32) * chunk_size
    valid = jnp.clip(token_end - starts, 0, chunk_size)
    dense = (valid > 0) & jnp.all(ok, axis=1)
    chunks = jnp.stack([dense.astype(jnp.int32), seq[:, 0]], axis=1).reshape(-1)
    # Attended rows of a chunk: its live rows rounded up to the batch.
    span = (valid + batch_size - 1) // batch_size * batch_size
    begin = jnp.min(jnp.where(dense, starts, num_tokens))
    end = jnp.max(jnp.where(dense, starts + span, 0))
    begin = jnp.minimum(begin, end)
    meta = jnp.stack([begin, end - begin, token_end]).astype(jnp.int32)
    return dense, chunks.astype(jnp.int32), meta


def prepare_gather_indices(
    topk_indices: jax.Array,  # i32[max_num_tokens, csa_topk]
    page_indices: jax.Array | None,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    *,
    page_size: int,
    total_num_pages: int,
) -> tuple[jax.Array, jax.Array]:
    """Per-token valid top-k counts and flat cache row indices to gather.

    Depends only on the indexer output and the page table, not on the query.
    """
    max_num_seqs = cu_q_lens.shape[0] - 1
    num_tokens, topk = topk_indices.shape
    # TODO: skip gather for padding tokens in topk_indices.
    kv_lens = jnp.sum(topk_indices != -1, axis=-1)
    is_padding = topk_indices == -1
    flat_element_index = jnp.arange(num_tokens * topk, dtype=jnp.int32).reshape(
        num_tokens, topk
    )
    if page_indices is not None:
        num_page_indices = page_indices.shape[0]
        if num_page_indices % max_num_seqs != 0:
            raise ValueError(
                f"page_indices size ({num_page_indices}) must be divisible by "
                f"the sequence count ({max_num_seqs})"
            )
        tokens_per_seq = cu_q_lens[1:] - cu_q_lens[:-1]
        seq_ids_segment = jnp.repeat(
            jnp.arange(max_num_seqs), tokens_per_seq, total_repeat_length=num_tokens
        )
        seq_page_ids = topk_indices // page_size
        token_offset = topk_indices % page_size
        page_ids = gather_page_ids(
            page_indices, seq_page_ids, seq_ids_segment, max_num_seqs
        )

        # Scatter "-1" padding across the cache to avoid read hot spots.
        scattered_page_ids = (flat_element_index * 104729) % total_num_pages
        scattered_token_offset = (flat_element_index * 15485863) % page_size
        page_ids = jnp.where(is_padding, scattered_page_ids, page_ids)
        token_offset = jnp.where(is_padding, scattered_token_offset, token_offset)
        physical_indices = page_ids * page_size + token_offset
    else:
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
    cache_kv_rope: jax.Array,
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
    gather_stage: tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]
    | None = None,
    dense_chunk: jax.Array | None = None,
    gather_table: jax.Array | None = None,
    packed_stage: tuple[jax.Array, int, int] | None = None,
    packed_rope: bool = True,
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
    `gather_stage` (SparseCore layout, uncapped): `(indices, stage)` from
    `_chunk_sequence_stage`, the chunk's gather indices and the
    `dsa_gather_native_sc` `stage` they are relative to.
    `dense_chunk` (SparseCore layout, uncapped; bool scalar, or bool[2] for a
    chunk of two `dense_prefix` chunks): the rows of a set flag are attended
    by `dense_prefix.dense_prefix_attention` instead, so this chunk neither
    attends nor writes them (they keep their queries), and gathers nothing
    when every flag is set.
    `gather_table` (SparseCore layout, uncapped; i32[max_num_tokens, topk],
    from `prepare_chunk_gather_tables`): the call's gather indices, of which
    the chunk gathers rows `[start_pos, end_pos)`; `physical_indices` is then
    unused. `packed_stage` = `(vectors, offset, max_pages)`: with it, the
    chunk's `StageLayout` stage vector is `vectors[offset:]` (see
    `native_sc_gather.dsa_gather_native_sc`'s `packed_stage`).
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
    if gather_table is not None and (not sparsecore_layout or topk_cap is not None):
        raise ValueError("gather_table requires the uncapped sparsecore cache layout")
    if preserve_suffix and (return_lse or sparsecore_layout):
        raise ValueError("Prefix stores require TensorCore caches without LSE")
    _, num_q_heads, head_dim = q.shape
    split_q = q_pe is not None
    if split_q:
        head_dim = align_to(head_dim + q_pe.shape[-1], 128)
    chunk_size = end_pos - start_pos
    capped_windows = None if topk_cap is None else topk // topk_cap
    rope_packed = False

    def run_mla_kernel(
        q: jax.Array,  # [max_num_tokens, num_q_heads, head_dim]
        # [num_tokens, topk * WORD_BYTES, TILE_LANE_BYTES] (gathered raw tiles)
        cache_kv_nope: jax.Array,
        cache_kv_rope: jax.Array,  # [num_tokens, topk, rope_dim] (gathered)
        kv_lens: jax.Array,  # i32[max_num_tokens]
        start_seq_idx: int | jax.Array,
        end_seq_idx: jax.Array,  # i32
        kernel_batch_size: int,
        lse: jax.Array | None = None,  # f32[max_num_tokens, num_q_heads, 1]
    ):
        batch_size = kernel_batch_size
        end_seq_idx = jnp.maximum(start_seq_idx, end_seq_idx)
        grid = (cdiv(end_seq_idx - start_seq_idx, batch_size),)
        in_specs = [
            pl.BlockSpec(memory_space=pltpu.HBM),  # q
            pl.BlockSpec(memory_space=pltpu.HBM),  # cache_kv_nope
            pl.BlockSpec(memory_space=pltpu.HBM),  # cache_kv_rope
        ]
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
        rope_tile = cache_kv_rope.shape[1:]
        bkv_nope_double_buf = pltpu.VMEM(
            (2, batch_size, *nope_tile),
            cache_kv_nope.dtype,
        )
        bkv_rope_double_buf = pltpu.VMEM(
            (2, batch_size, *rope_tile),
            cache_kv_rope.dtype,
        )

        bq_double_buf = pltpu.VMEM(
            (2, batch_size, num_q_heads, q.shape[-1]),
            q.dtype,
        )

        bo_double_buf = bq_double_buf

        scratch_shapes = [
            bkv_nope_double_buf,
            bkv_rope_double_buf,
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
        # (+ blse when the log-sum-exp is exported).
        scratch_shapes.append(pltpu.SemaphoreType.DMA((5 if return_lse else 4, 2)))
        if capped_windows is not None:
            # Overflow fix-up: two window slots per cache, running max / sum /
            # accumulator, and a semaphore per (cache, slot).
            scratch_shapes += [
                pltpu.VMEM((2, *nope_tile), cache_kv_nope.dtype),
                pltpu.VMEM((2, *rope_tile), cache_kv_rope.dtype),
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

        # The gathered buffers' row 0 is the chunk's first token.
        bounds = [start_seq_idx, end_seq_idx, start_pos]
        if preserve_suffix:
            bounds.append(token_end)
        scalar_prefetches = (
            kv_lens,
            jnp.stack([jnp.asarray(b, jnp.int32) for b in bounds]),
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
            rope_packed=rope_packed,
        )

        scope_name = (
            f"MLA-{cache_layout}-p_{cache_kv_rope.shape[1]}-"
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
                    vmem_limit_bytes=vmem_limit_bytes,
                    disable_bounds_checks=True,
                ),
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
                        num_prefetch + 3 + int(split_q): 1,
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
        operands = [q, cache_kv_nope, cache_kv_rope]
        if split_q:
            operands.append(q_pe)
        if return_lse:
            operands.append(cast(jax.Array, lse))
        return kernel(*scalar_prefetches, *operands)

    indices = None if physical_indices is None else physical_indices[start_pos:end_pos]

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
    sparse_start, sparse_end = start_pos, batch_end
    if dense_chunk is not None:
        assert sparsecore_layout and topk_cap is None
        dense_units = jnp.reshape(dense_chunk, (-1,))
        num_units = dense_units.shape[0]
        if num_units == 1:
            num_valid_indices = jnp.where(dense_units[0], 0, num_valid_indices)
            sparse_end = jnp.where(dense_units[0], start_pos, batch_end)
        else:
            # The dense units' rows must keep their queries for
            # `dense_prefix_attention`: attend only the sparse unit (gathered
            # rows stay relative to `start_pos`).
            if num_units != 2 or chunk_size % 2:
                raise ValueError(
                    f"a chunk of {chunk_size} tokens spans {num_units} dense-prefix "
                    "chunks; at most 2 are supported"
                )
            unit = chunk_size // 2
            lead, trail = dense_units[0], dense_units[1]
            num_valid_indices = jnp.where(
                lead & trail,
                0,
                jnp.where(
                    trail,
                    jnp.minimum(num_valid_indices, unit * topk),
                    num_valid_indices,
                ),
            )
            sparse_start = jnp.where(lead, start_pos + unit, start_pos)
            sparse_end = jnp.where(
                trail, jnp.minimum(batch_end, start_pos + unit), batch_end
            )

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
        gathered_nope_buffer, gathered_rope_buffer = (
            native_sc_gather.dsa_gather_native_sc(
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
        )
        gathered_nope_buffer = gathered_nope_buffer.reshape(
            capped_windows * chunk_size, topk_cap, 128
        )
        gathered_rope_buffer = gathered_rope_buffer.reshape(
            capped_windows * chunk_size, topk_cap // native_sc_gather.ROPE_PACKING, 128
        )
    elif sparsecore_layout:
        live_kwargs = {}
        gather_atoms = _chunk_gather_atoms(
            chunk_size,
            attention_kernel_batch_size,
            small_chunk_tokens,
            small_chunk_batch_size,
            small_chunk_live_gather,
            small_chunk_gather_atoms,
            sparsecore_atoms_per_batch,
        )
        if (
            (small_chunk and small_chunk_live_gather)
            or live_gather_all_chunks
            or dense_chunk is not None
        ):
            live_kwargs = dict(
                num_live_indices=num_valid_indices,
                live_multiple=kernel_batch_size * topk,
            )
        if gather_table is not None:
            indices = gather_table
            live_kwargs["index_offset"] = start_pos * topk
        if packed_stage is not None:
            (
                live_kwargs["packed_stage"],
                live_kwargs["packed_stage_offset"],
                live_kwargs["stage_max_pages"],
            ) = packed_stage
        if gather_stage is not None:
            indices, (stage_pages, stage_num_pages, stage_rows) = gather_stage
            if dense_chunk is not None:
                # A dense chunk gathers nothing, so it stages nothing either.
                stage_num_pages = jnp.where(dense_chunk, 0, stage_num_pages)
            live_kwargs["stage"] = (stage_pages, stage_num_pages, stage_rows)
        rope_packed = (
            packed_rope
            and split_q
            and native_sc_gather.serves_rope_packed(
                chunk_size * topk,
                gather_atoms,
                sparsecore_gather_ring_slots,
                cache_kv_rope.size // (cache_kv_nope.size // 128),
                topk,
            )
        )
        gathered_nope_buffer, gathered_rope_buffer = (
            native_sc_gather.dsa_gather_native_sc(
                cache_kv_nope,
                cache_kv_rope,
                indices,
                out_size=chunk_size * topk,
                atoms_per_batch=gather_atoms,
                wait_mode=sparsecore_gather_wait_mode,
                serve_pipelined=sparsecore_gather_pipelined,
                ring_slots=sparsecore_gather_ring_slots,
                rope_packed=rope_packed,
                **live_kwargs,
            )
        )
        gathered_nope_buffer = gathered_nope_buffer.reshape(chunk_size, topk, 128)
        gathered_rope_buffer = gathered_rope_buffer.reshape(chunk_size, -1, 128)
    else:
        assert indices is not None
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
        start_seq_idx=sparse_start,
        end_seq_idx=sparse_end,
        kernel_batch_size=kernel_batch_size,
        lse=lse,
    )
