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
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.small_collectives import (
    all_to_all as small_all_to_all,
)
from vllm_torchtpu.kernels.mla import kv_cache_utils
from vllm_torchtpu.kernels.mla.sparse import dsa_gather, native_sc_gather

DEFAULT_VMEM_LIMIT_BYTES = 100 * 1024 * 1024
TENSORCORE_CACHE_LAYOUT = "tensorcore"
SPARSECORE_CACHE_LAYOUT = "sparsecore"
DEFAULT_GATHER_AND_ATTENTION_CHUNK_SIZE = 64
DEFAULT_ATTENTION_KERNEL_BATCH_SIZE = 16
# The native SparseCore gather's unit, which `topk_cap` must be a multiple of.
GATHER_ATOM_ROWS = native_sc_gather.OCCURRENCES_PER_ATOM
NOPE_WORDS_DEFAULT = kv_cache_utils.TILE_LANE_BYTES


def _nope_words_and_packing(
    *, turboquant: bool, sparsecore_layout: bool
) -> tuple[int, int]:
    """`(nope_words, nope_tokens_per_row)` for a SparseCore/TensorCore NoPE row."""
    if turboquant and not sparsecore_layout:
        raise NotImplementedError("TurboQuant sparse MLA needs the sparsecore layout")
    if turboquant:
        from vllm_torchtpu.kernels.mla.sparse import turboquant as sparse_tq

        words = sparse_tq.TQ_NOPE_WORDS
    else:
        words = NOPE_WORDS_DEFAULT
    return words, NOPE_WORDS_DEFAULT // words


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


def _gather_page_ids_kernel(
    block_chunks_ref, windows_ref, logical_ref, out_ref, *, num_chunks
):
    # block_chunks_ref (SMEM, scalar prefetch): per token block, the number of
    # 128-page chunks that hold any of its logical pages. Chunks past it hold
    # none (every `local` there is negative), so skipping them leaves `out`
    # unchanged; the loop no longer walks the whole max-model-len page row.
    del num_chunks
    logical = logical_ref[...]  # i32[block_tokens, topk]

    def body(c, out):
        start = pl.multiple_of(c * _GATHER_PAGE_CHUNK, _GATHER_PAGE_CHUNK)
        window_chunk = windows_ref[
            :, pl.ds(start, _GATHER_PAGE_CHUNK)
        ]  # i32[block_tokens, 128]
        local = logical - c * _GATHER_PAGE_CHUNK
        gathered = jnp.take_along_axis(
            window_chunk, jnp.clip(local, 0, _GATHER_PAGE_CHUNK - 1), axis=1
        )
        return jnp.where((local >= 0) & (local < _GATHER_PAGE_CHUNK), gathered, out)

    out_ref[...] = jax.lax.fori_loop(
        0, block_chunks_ref[pl.program_id(0)], body, jnp.zeros_like(logical)
    )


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

    # Chunks each token block needs: up to the one holding its highest logical
    # page (at least 1, at most num_chunks). Real contexts span a few chunks of
    # the max-model-len row (e.g. ~5 of 32 at 150k tokens of a 1M row).
    block_chunks = jnp.clip(
        jnp.max(logical.reshape(padded_tokens // block_tokens, -1), axis=1)
        // _GATHER_PAGE_CHUNK
        + 1,
        1,
        num_chunks,
    ).astype(jnp.int32)

    out = pl.pallas_call(
        functools.partial(_gather_page_ids_kernel, num_chunks=num_chunks),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[
                pl.BlockSpec((block_tokens, padded_pps), lambda t, bc: (t, 0)),
                pl.BlockSpec((block_tokens, topk), lambda t, bc: (t, 0)),
            ],
            out_specs=pl.BlockSpec((block_tokens, topk), lambda t, bc: (t, 0)),
            grid=(padded_tokens // block_tokens,),
        ),
        out_shape=jax.ShapeDtypeStruct((padded_tokens, topk), jnp.int32),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            disable_bounds_checks=True,
        ),
        name="gather_page_ids",
    )(block_chunks, windows, logical)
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


# murmur3 fmix32 multipliers as wrapping int32.
_FMIX32_C1 = np.uint32(0x85EBCA6B).view(np.int32).item()
_FMIX32_C2 = np.uint32(0xC2B2AE35).view(np.int32).item()


def scatter_padding_slots(
    flat_element_index: jax.Array, total_num_pages: int, page_size: int
) -> tuple[jax.Array, jax.Array]:
    """Hashes flat slot indices to spread-out (page, offset) for -1 padding.

    murmur3 fmix32 on int32; shared by the Pallas kernel and XLA so both match."""
    h = flat_element_index.astype(jnp.int32)
    h = h ^ lax.shift_right_logical(h, jnp.int32(16))
    h = h * jnp.int32(_FMIX32_C1)
    h = h ^ lax.shift_right_logical(h, jnp.int32(13))
    h = h * jnp.int32(_FMIX32_C2)
    h = h ^ lax.shift_right_logical(h, jnp.int32(16))
    # Top 23 bits feed the page: non-negative and exact for the f32 divmod.
    _, page = _floor_divmod_const(
        lax.shift_right_logical(h, jnp.int32(9)), total_num_pages
    )
    if page_size & (page_size - 1) == 0:
        offset = h & jnp.int32(page_size - 1)
    else:
        _, offset = _floor_divmod_const(h & jnp.int32((1 << 23) - 1), page_size)
    return page, offset


_PHYS_SUB_TOKENS = 8  # tokens per vreg of top-k slots (int32 sublanes)
_PHYS_PAD_FLAG = 1 << 16  # `bounds` bit: the sub-block holds a -1 slot
# Token blocks `_physical_rows` tries, largest first: the kernel translates a
# whole block in one pass, so a larger block gives each serial step (the
# table-chunk loop, the window counts) more independent work.
_PHYS_BLOCK_TOKENS = (128, 64, 32, 16, 8)
# Bytes of one [block_tokens, topk] i32 value a block may take: the kernel
# keeps a dozen such values live beside the double-buffered top-k block.
_PHYS_BLOCK_BYTES = 1 << 20


def _window_offsets(
    idx: jax.Array,  # i32[n, k] logical top-k positions
    lo: jax.Array,  # i32[n, k] each token's window start
    far: tuple[jax.Array, ...],  # i32 scalars: the window's far pages
    band: int,
    page_size: int,
) -> jax.Array:
    """Each slot's row in its window copy (the newest `band` rows from `lo`,
    then the `far` pages), or -1 outside it."""
    offset = idx - lo
    offset = jnp.where((offset >= 0) & (offset < band), offset, -1)
    if not far:
        return offset
    page, in_page = _floor_divmod_const(idx, page_size)
    # Tokens outside the window's sequence match no far page.
    page = jnp.where(lo != _WINDOW_NONE, page, _FAR_PAGE_NONE - 1)
    for k, far_page in enumerate(far):
        offset = jnp.where(page == far_page, in_page + (band + k * page_size), offset)
    return offset


def _window_stream_sources(
    idx: jax.Array,  # i32[n, topk] logical top-k positions, -1 = empty
    phys: jax.Array,  # i32[n, topk] their cache rows
    lo: jax.Array,  # i32[n, 128] each token's window start (`_plain_windows`)
    far: tuple[jax.Array, ...] = (),  # i32 scalars: the block's far pages
    page_size: int = 0,
    older_offset: jax.Array | None = None,  # i32[n, topk // 2]
) -> list[jax.Array]:
    """`phys` in the window cache's gather-list encoding, one i32[n, 128]
    tile per 128-slot column.

    A slot is in the window when it is live and `0 <= idx - lo < band`
    (band = WINDOW_ROWS less one page per `far` entry); its row is then the
    window copy's row at that offset (the caller's `lo` promises it). With
    `far`, the block's far pages (`_plain_windows`): a live slot of a token of
    the window's sequence on far page k is in the window too, at row
    `band + k * page_size` plus its offset in the page. A 16-slot stream whose
    live slots are all in the window reads `WINDOW_SPMEM | offset` (dead slots
    offset 0), one
    without a live slot is `WINDOW_SKIP`, any other keeps its rows. The
    per-stream counts are one MXU product with a block-diagonal ones matrix:
    each slot contributes 1 (in the window) or 33 (outside), so a stream's
    sum is live + 32 * outside, exact in f32.

    With `older_offset` (`native_sc_gather.WINDOW_SPLIT_LANES`), the older
    half of each token's slots is served by the other SparseCore from a
    window of its own: those slots' rows in it, or -1 outside it.
    """
    rows, groups = idx.shape[0], idx.shape[1] // 128
    lanes = native_sc_gather.NUM_LANES
    live = idx != -1
    band = native_sc_gather.WINDOW_ROWS - len(far) * page_size
    if older_offset is not None:
        half = idx.shape[1] // 2
        newer = _window_offsets(
            idx[:, half:], jnp.tile(lo, (1, groups // 2)), far, band, page_size
        )
        offset = jnp.concatenate([older_offset, newer], axis=1)
    else:
        offset = _window_offsets(idx, jnp.tile(lo, (1, groups)), far, band, page_size)
    in_window = live & (offset >= 0)
    weight = jnp.where(live, jnp.where(in_window, 1.0, 33.0), 0.0)
    tiles = jnp.concatenate(
        [weight[:, j * 128 : (j + 1) * 128] for j in range(groups)], axis=0
    )
    r = lax.broadcasted_iota(jnp.int32, (128, 128), 0)
    c = lax.broadcasted_iota(jnp.int32, (128, 128), 1)
    streams = (r // lanes == c // lanes).astype(jnp.float32)
    sums = jnp.dot(tiles, streams, preferred_element_type=jnp.float32).astype(jnp.int32)
    out = []
    for j in range(groups):
        cols = slice(j * 128, (j + 1) * 128)
        total = sums[j * rows : (j + 1) * rows]
        num_live = total & 31
        outside = lax.shift_right_logical(total, 5)
        out.append(
            jnp.where(
                num_live == 0,
                native_sc_gather.WINDOW_SKIP,
                jnp.where(
                    outside == 0,
                    native_sc_gather.WINDOW_SPMEM
                    | jnp.where(live[:, cols], offset[:, cols], 0),
                    phys[:, cols],
                ),
            )
        )
    return out


def _physical_rows_kernel(
    bounds_ref,  # SMEM i32[call_tokens // 8]: chunk count | _PHYS_PAD_FLAG
    seq_ref,  # SMEM i32[call_tokens]: token -> sequence
    *refs,
    first_token: int,
    block_tokens: int,
    topk: int,
    page_size: int,
    pages_per_seq: int,
    total_num_pages: int,
    pack: int,
    num_chunks: int,
    window: bool = False,
    runs: bool = False,
    outputs: int = 1,
    far_pages: int = 0,
    chunk_tokens: int = 0,
    split: bool = False,
):
    """`prepare_gather_indices`' physical rows for one token block.

    refs: with `window`, SMEM i32[call_tokens] each token's window start
    (`_plain_windows`) first, and with `runs` next its
    `window_run_descriptors`, and with `far_pages` next each chunk's far
    window pages, SMEM i32[num_chunks * far_pages] (`_plain_windows`, global
    chunk index: the block's chunk is `(first_token + t) // chunk_tokens`);
    then the page table, VMEM
    i32[max_num_seqs * num_chunks, 1, 128] (one 128-word chunk per row, a
    leading index loads it whole); the block's logical top-k positions, VMEM
    i32[block_tokens, topk]; with `split`, the block's chunk's older-half
    window map, VMEM i32[num_chunks, 1, 128] in the table's layout, each page's
    slot in that window plus one (0: not in it; `_split_window_map`); the
    block's rows, VMEM
    i32[block_tokens * topk // 128, 128]; and a VMEM i32[block_tokens, 128]
    scratch holding one table chunk per token. With `outputs` > 1 the call
    covers that many chunks of equal size, one output each (HBM, written by
    DMA from a two-slot VMEM staging buffer, the last two refs with its DMA
    semaphores) in place of the rows block.

    The page lookup walks the 128-word table chunks up to the one holding the
    block's highest logical page (`bounds`, per 8 tokens), filling each
    token's row of `win_ref` from its sequence's page-table row (one row
    broadcast when the block is one sequence). `pack == 2` holds pages
    `256 c + l` and `256 c + 128 + l` in the low and high 16 bits of chunk c's
    word l, so a chunk spans 256 pages. -1 slots take
    `scatter_padding_slots`' rows, hashed only in blocks that hold one. Token
    t's slots [128 j, 128 j + 128) go to row `t * topk // 128 + j`: the native
    gather's flat index list. With `window` the rows are in the window cache's
    encoding (`_window_stream_sources`), and with `runs` each token's run slots
    (from its descriptor's start on) also carry `WINDOW_NOPE_SKIP`.
    """
    assert window or not runs, "window runs need the window encoding"
    assert not split or (window and topk % 256 == 0), "split halves are 128-slot tiles"
    lo_ref = refs[0] if window else None
    runs_ref = refs[1] if runs else None
    far_ref = refs[int(window) + int(runs)] if far_pages else None
    refs = refs[int(window) + int(runs) + int(bool(far_pages)) :]
    table_ref, topk_ref = refs[:2]
    map_ref = refs[2] if split else None
    refs = refs[int(split) :]
    out_refs = refs[2 : 2 + outputs]
    win_ref = refs[2 + outputs]
    b = pl.program_id(0)
    groups = topk // 128
    subs = block_tokens // _PHYS_SUB_TOKENS
    bounds = [bounds_ref[b * subs + sb] for sb in range(subs)]
    walk = functools.reduce(
        jnp.maximum, [bound & (_PHYS_PAD_FLAG - 1) for bound in bounds]
    )
    padded = functools.reduce(
        jnp.logical_or, [bound >= _PHYS_PAD_FLAG for bound in bounds]
    )
    t = b * block_tokens  # within the call
    seqs = [seq_ref[t + i] for i in range(block_tokens)]
    idx = topk_ref[...]
    seq_page, offset = _floor_divmod_const(idx, page_size)
    logical = jnp.clip(seq_page, 0, pages_per_seq - 1)
    chunk = lax.shift_right_logical(logical, 6 + pack)
    lane = logical & 127
    half = topk // 2
    # Every token compared: the alignment-pad tokens are sequence 0.
    one_sequence = functools.reduce(
        jnp.logical_and, [seq == seqs[0] for seq in seqs[1:]], jnp.bool_(True)
    )

    def body(c, acc):
        @pl.when(one_sequence)
        def _one_sequence():
            win_ref[...] = jnp.broadcast_to(
                table_ref[seqs[0] * num_chunks + c], win_ref.shape
            )

        @pl.when(jnp.logical_not(one_sequence))
        def _per_token():
            for i in range(block_tokens):
                win_ref[pl.ds(i, 1), :] = table_ref[seqs[i] * num_chunks + c]

        gathered = jnp.take_along_axis(win_ref[...], lane, axis=1)
        page = jnp.where(chunk == c, gathered, acc[0])
        if not split:
            return (page,)
        # The older half's slots in the chunk's split window, from its map.
        older = jnp.take_along_axis(
            jnp.broadcast_to(map_ref[c], (block_tokens, 128)), lane[:, :half], axis=1
        )
        return page, jnp.where(chunk[:, :half] == c, older, acc[1])

    init = (jnp.zeros_like(idx),) + ((jnp.zeros_like(idx[:, :half]),) if split else ())
    walked = lax.fori_loop(0, walk, body, init)
    page = walked[0]
    if pack == 2:
        high = lax.shift_right_logical(logical, 7) & 1
        page = lax.shift_right_logical(page, high * 16) & 0xFFFF
    phys = page * page_size + offset

    def per_token(ref):
        # i32[block_tokens, 128]: row i holds ref[t + i] in every lane.
        sub = lax.broadcasted_iota(jnp.int32, (block_tokens, 128), 0)
        vec = jnp.zeros((block_tokens, 128), jnp.int32)
        for i in range(block_tokens):
            vec = jnp.where(sub == i, ref[t + i], vec)
        return vec

    lo = per_token(lo_ref) if window else None
    far = ()
    if far_pages:
        chunk_first = ((first_token + t) // chunk_tokens) * far_pages
        far = tuple(far_ref[chunk_first + k] for k in range(far_pages))
    older_offset = None
    if split:
        slot = walked[1]
        if pack == 2:
            slot = lax.shift_right_logical(slot, high[:, :half] * 16) & 0xFFFF
        # Tokens outside the window's sequence have no slot in its window.
        slot = jnp.where(jnp.tile(lo != _WINDOW_NONE, (1, half // 128)), slot, 0)
        older_offset = jnp.where(
            slot > 0, (slot - 1) * page_size + offset[:, :half], -1
        )
    run_start = None
    if runs:
        run_start = (per_token(runs_ref) & ((1 << WINDOW_RUN_SHIFT) - 1)) * (
            WINDOW_RUN_UNIT
        )

    def store(values):
        tiles = (
            _window_stream_sources(idx, values, lo, far, page_size, older_offset)
            if window
            else [values[:, j * 128 : (j + 1) * 128] for j in range(groups)]
        )
        if runs:
            slot = lax.broadcasted_iota(jnp.int32, (block_tokens, 128), 1)
            tiles = [
                jnp.where(
                    slot + 128 * j >= run_start,
                    tile | native_sc_gather.WINDOW_NOPE_SKIP,
                    tile,
                )
                for j, tile in enumerate(tiles)
            ]
        if outputs == 1:
            for j in range(groups):
                out_refs[0][pl.ds(j, block_tokens, stride=groups), :] = tiles[j]
            return
        buf_ref, sem_ref = refs[3 + outputs :]
        slot = b % 2
        for j in range(groups):
            buf_ref[slot, pl.ds(j, block_tokens, stride=groups), :] = tiles[j]

    if outputs > 1:
        buf_ref, sem_ref = refs[3 + outputs :]
        rows = block_tokens * groups
        blocks = pl.num_programs(0) // outputs  # token blocks per output

        def copy(slot, k, block):
            return pltpu.make_async_copy(
                buf_ref.at[slot],
                out_refs[k].at[pl.ds(pl.multiple_of(block * rows, rows), rows)],
                sem_ref.at[slot],
            )

        # The slot's previous copy (two blocks back) must land before reuse.
        @pl.when(b >= 2)
        def _wait_slot():
            copy(b % 2, 0, 0).wait()

    @pl.when(jnp.logical_not(padded))
    def _valid():
        store(phys)

    @pl.when(padded)
    def _padded():
        row = first_token + t + lax.broadcasted_iota(jnp.int32, idx.shape, 0)
        col = lax.broadcasted_iota(jnp.int32, idx.shape, 1)
        pad_page, pad_offset = scatter_padding_slots(
            row * topk + col, total_num_pages, page_size
        )
        store(jnp.where(idx == -1, pad_page * page_size + pad_offset, phys))

    if outputs > 1:
        for k in range(outputs):

            @pl.when(b // blocks == k)
            def _send(k=k):
                copy(b % 2, k, b % blocks).start()

        # The last two blocks' copies (outputs > 1: at least two blocks).
        @pl.when(b == pl.num_programs(0) - 1)
        def _drain():
            copy(b % 2, 0, 0).wait()
            copy((b + 1) % 2, 0, 0).wait()


def linear_physical_rows_supported(
    cache_layout: str,
    topk: int,
    has_page_table: bool,
    is_dcp_mode: bool,
    topk_cap: int | None,
) -> bool:
    """Whether `sparse_ragged_paged_attention`'s uncapped path translates the
    top-k with `prepare_physical_rows` (the native SparseCore gather takes its
    rows as a flat index list) instead of the [tokens, topk] form."""
    return (
        cache_layout == SPARSECORE_CACHE_LAYOUT
        and has_page_table
        and not is_dcp_mode
        and topk_cap is None
        and topk % 128 == 0
    )


def prepare_physical_rows(
    topk_indices: jax.Array,  # i32[num_tokens, topk]
    live_slots: jax.Array,  # i32[num_tokens]: non -1 slots per token
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    *,
    chunk_tokens: int,
    page_size: int,
    total_num_pages: int,
) -> tuple[jax.Array, ...]:
    """`prepare_gather_indices`' physical rows, one kernel call per chunk.

    Returns, for each `chunk_tokens` chunk of the tokens, its rows as
    i32[chunk * topk // 128, 128]: token t's slots [128 j, 128 j + 128) in row
    `(t - chunk_start) * topk // 128 + j`, which reshapes to the native
    gather's flat index list as a bitcast. Separate calls let each chunk's
    gather start as soon as its own rows exist. Page-table entries must be
    page ids in [0, total_num_pages).
    """
    rows, _, _ = _physical_rows(
        topk_indices,
        live_slots,
        page_indices,
        cu_q_lens,
        chunk_tokens=chunk_tokens,
        page_size=page_size,
        total_num_pages=total_num_pages,
    )
    return rows


def prepare_physical_window_rows(
    topk_indices: jax.Array,  # i32[num_tokens, topk]
    live_slots: jax.Array,  # i32[num_tokens]: non -1 slots per token
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    num_valid_tokens: jax.Array,  # i32
    *,
    chunk_tokens: int,
    page_size: int,
    total_num_pages: int,
    window_runs: bool = False,
    window_far_pages: int = 0,
    window_split: bool = False,
) -> (
    tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]
    | tuple[tuple[jax.Array, ...], tuple[jax.Array, ...], jax.Array]
):
    """`prepare_physical_rows` for the window cache gather
    (`dsa_gather_native_sc(window_cache=True, window_pieces=...)`).

    Each chunk's window is the `WINDOW_ROWS` logical rows ending at the page
    of the newest top-k pick among the chunk's real tokens of its last real
    token's sequence (`_plain_windows`; with `window_far_pages` its last
    pages are older ones instead). Returns each chunk's rows in the
    window encoding (`_window_stream_sources`) and its window's meta row,
    i32[128]: lanes [0, WINDOW_PIECES) hold the 64-row pieces' first cache
    rows. Every live slot gathers the bytes of its `prepare_physical_rows`
    row. With `window_runs`, also each token's `window_run_descriptors`, and
    the rows of its run slots carry `WINDOW_NOPE_SKIP` (the window direct
    gather moves only their rope). With `window_far_pages`, that many of the
    window's pages are the chunk's most-picked pages below its newest band
    (`_plain_windows`). With `window_split`, the meta rows are i32[256]: each
    SparseCore's window (`dsa_gather_native_sc(window_split=True)`), the newer
    half of each token's slots encoded against the first, the older half
    against the second (`_plain_windows(split=True)`).
    """
    rows, pieces, runs = _physical_rows(
        topk_indices,
        live_slots,
        page_indices,
        cu_q_lens,
        chunk_tokens=chunk_tokens,
        page_size=page_size,
        total_num_pages=total_num_pages,
        window_valid_tokens=num_valid_tokens,
        window_runs=window_runs,
        window_far_pages=window_far_pages,
        window_split=window_split,
    )
    assert pieces is not None
    if not window_runs:
        return rows, pieces
    assert runs is not None
    return rows, pieces, runs


# `window_run_descriptors`: the slot count is stored in units of this many
# slots (64-row aligned HBM fetches), the window row above those bits.
WINDOW_RUN_UNIT = 64
WINDOW_RUN_SHIFT = 6


def window_run_descriptors(
    topk_indices: jax.Array,  # i32[num_tokens, topk], ascending live slots
    live_slots: jax.Array,  # i32[num_tokens]
    lo: jax.Array,  # i32[>= num_tokens]: each token's window start
    num_valid_tokens: jax.Array,  # i32
    band_rows: int = native_sc_gather.WINDOW_ROWS,
    min_start: int = 0,
) -> jax.Array:
    """Per token, the slots `[r, topk)` the sparse MLA kernel copies from its
    VMEM copy of the chunk's window (`window_direct`) instead of the gathered
    buffer: the longest 64-aligned suffix of consecutive positions ending at
    the token's newest pick, all inside its window's band of `band_rows`
    newest rows (`_plain_windows`). i32[num_tokens]:
    `w << WINDOW_RUN_SHIFT | r // WINDOW_RUN_UNIT`, w the window row of slot
    r; r == topk (nothing copied) for a token with a dead slot, outside the
    window's sequence or past `num_valid_tokens`. Run slots hold their own
    positions' rows either way, so the copy moves the gathered bytes. Runs
    start at slot `min_start` or later (the newer half under
    `_plain_windows(split=True)`, whose window the attention kernel copies)."""
    num_tokens, topk = topk_indices.shape
    if topk // WINDOW_RUN_UNIT >= 1 << WINDOW_RUN_SHIFT:
        raise ValueError(
            f"window runs encode topk < {WINDOW_RUN_UNIT << WINDOW_RUN_SHIFT}, "
            f"got {topk}"
        )
    lo = lo[:num_tokens]
    slot = jnp.arange(topk, dtype=jnp.int32)
    last = topk_indices[:, -1]
    first_pos = last - (topk - 1)  # position of slot 0 in an all-run row
    # The consecutive suffix, then its part inside the window: slot s of the
    # suffix holds first_pos + s. Kept apart so the [tokens, topk] pass does
    # not wait on `lo` and fuses with the other reductions of the top-k.
    consecutive = topk_indices == first_pos[:, None] + slot[None, :]
    start = jnp.max(jnp.where(consecutive, 0, slot[None, :] + 1), axis=1)
    start = jnp.maximum(start, jnp.minimum(lo - first_pos, topk))
    start = align_to(jnp.maximum(start, min_start), WINDOW_RUN_UNIT)
    usable = (
        (live_slots == topk)
        & (last - lo < band_rows)
        & (jnp.arange(num_tokens) < num_valid_tokens)
    )
    start = jnp.where(usable, start, topk)
    row = jnp.where(start < topk, first_pos + start - lo, 0)
    return (lax.shift_left(row, WINDOW_RUN_SHIFT) | (start // WINDOW_RUN_UNIT)).astype(
        jnp.int32
    )


# `_plain_windows`' window start for a token outside its chunk's window
# sequence: every logical position lies below it, so no slot is in a window.
_WINDOW_NONE = native_sc_gather.WINDOW_SPMEM
# A far window page no slot lies on (a dead slot's page is -1).
_FAR_PAGE_NONE = -2
# `_plain_windows` ranks a chunk's far pages (`_far_pages`) on every
# `_FAR_SAMPLE_STRIDE`-th slot (half that in the split window's older half) of
# `_FAR_SAMPLE_TOKENS` evenly spaced tokens: 16 x topk / 16 picks (2048 at a
# 2048-key top-k, where a page worth a window slot holds ~1000+ of a 256-token
# chunk's picks; 512 at topk 512). A page no sampled pick lies on is never
# taken.
_FAR_SAMPLE_TOKENS = 16
_FAR_SAMPLE_STRIDE = 16


def _far_page_counts(
    picks: jax.Array,  # i32[num_chunks, sampled tokens, sampled slots]
    mine: jax.Array,  # bool[num_chunks, sampled tokens]: the window's sequence
    first_page: jax.Array,  # i32[num_chunks]: the window band's first page
    page_size: int,
    pages_per_seq: int,
) -> jax.Array:
    """Per chunk, how many of its sampled picks (`_plain_windows`) lie on each
    logical page below its window band, i32[num_chunks, >= pages_per_seq]
    indexed by page.

    The counts are one batched MXU product of two one-hot factors of the page
    id (its high and low 6 bits): exact, since a count is at most the sample
    size, and free of sorts, scans and gathers."""
    num_chunks = picks.shape[0]
    page = jnp.where(picks >= 0, picks, 0) // page_size
    valid = (picks >= 0) & mine[:, :, None] & (page < first_page[:, None, None])
    page = page.reshape(num_chunks, -1)
    valid = valid.reshape(num_chunks, -1)
    lo_bits = 6
    num_hi = cdiv(pages_per_seq, 1 << lo_bits)
    hi = jnp.where(valid, lax.shift_right_logical(page, lo_bits), -1)
    lo = page & ((1 << lo_bits) - 1)
    hot_hi = (hi[:, :, None] == jnp.arange(num_hi)[None, None, :]).astype(jnp.bfloat16)
    hot_lo = (lo[:, :, None] == jnp.arange(1 << lo_bits)[None, None, :]).astype(
        jnp.bfloat16
    )
    count = jnp.einsum(
        "cnh,cnl->chl", hot_hi, hot_lo, preferred_element_type=jnp.float32
    )
    # Integer keys: the f32 top-k is a far slower custom call on TPU.
    return count.reshape(num_chunks, -1).astype(jnp.int32)


def _far_pages(counts: list[jax.Array], far_pages: list[int]) -> list[jax.Array]:
    """For each `_far_page_counts` result, its `far_pages` most counted pages,
    the lower page first among equal counts, i32[num_chunks, far_pages]
    (`_FAR_PAGE_NONE` past the pages any sampled pick lies on). One top-k
    serves every window: its first k of a larger k are its top k."""
    k = max(far_pages)
    count = jnp.concatenate(counts, axis=0)
    count = jnp.pad(count, ((0, 0), (0, max(k - count.shape[1], 0))))
    # lax.top_k ranks equal counts by index, here the page id.
    top, at = lax.top_k(count, k)
    pages = jnp.where(top > 0, at, _FAR_PAGE_NONE).astype(jnp.int32)
    rows = np.cumsum([0] + [c.shape[0] for c in counts])
    return [pages[r0:r1, :n] for r0, r1, n in zip(rows[:-1], rows[1:], far_pages)]


def _plain_windows(
    tok_max: jax.Array,  # i32[padded_tokens]: each token's newest pick
    seq_ids: jax.Array,  # i32[padded_tokens]
    table: jax.Array,  # i32[max_num_seqs, pages_per_seq]
    num_valid_tokens: jax.Array,  # i32
    *,
    num_tokens: int,
    chunk_tokens: int,
    page_size: int,
    topk_indices: jax.Array | None = None,  # i32[>= num_tokens, topk]
    far_pages: int = 0,
    split: bool = False,
) -> tuple[jax.Array, tuple[jax.Array, ...], jax.Array | None, jax.Array | None]:
    """Per chunk, the window of `prepare_physical_window_rows`: each token's
    window start (its chunk window's first logical row when it belongs to the
    window's sequence, else `_WINDOW_NONE`), i32[num_chunks * chunk_tokens],
    and each chunk's meta row, i32[128]. The window copies its sequence's
    pages through `table` with the physical rows' page clip, so a slot of that
    sequence at window offset k has the copy's row k.

    With `far_pages`, the window's band of newest pages is that many pages
    shorter and the window's last `far_pages` pages are the chunk's
    `_far_pages` (third result, i32[num_chunks * far_pages]; None without):
    far page k is the copy's rows from `band + k * page_size`.

    With `split` (`native_sc_gather.WINDOW_SPLIT_LANES`) the window above
    serves the newer half of each token's slots (its far pages ranked on that
    half's picks) and is lanes [0, 128) of the meta row; the older half gets
    a second window of the whole window's worth of pages that half's picks
    lie on most (fourth result, i32[num_chunks * window pages], page k at
    rows `k * page_size`), lanes [128, 256). Without `split` the fourth
    result is None."""
    pages_per_seq = table.shape[1]
    window_pages = native_sc_gather.WINDOW_ROWS // page_size
    band_pages = window_pages - far_pages
    if not 0 <= far_pages < window_pages:
        raise ValueError(
            f"far window pages ({far_pages}) must leave a newest band in the "
            f"{window_pages}-page window"
        )
    num_chunks = cdiv(num_tokens, chunk_tokens)
    padded = num_chunks * chunk_tokens
    tokens = jnp.arange(padded, dtype=jnp.int32)
    seq = jnp.pad(seq_ids[:num_tokens], (0, padded - num_tokens))
    newest_pick = jnp.pad(
        tok_max[:num_tokens], (0, padded - num_tokens), constant_values=-1
    )
    end = jnp.minimum(num_valid_tokens, num_tokens)
    start = jnp.arange(num_chunks, dtype=jnp.int32) * chunk_tokens
    last = jnp.clip(
        jnp.minimum(start + chunk_tokens, end) - 1,
        start,
        jnp.minimum(start + chunk_tokens, num_tokens) - 1,
    )
    window_seq = seq[last]
    mine = (seq.reshape(num_chunks, chunk_tokens) == window_seq[:, None]) & (
        tokens.reshape(num_chunks, chunk_tokens) < end
    )
    newest = jnp.max(
        jnp.where(mine, newest_pick.reshape(num_chunks, chunk_tokens), -1), axis=1
    )
    first_page = jnp.maximum(jnp.maximum(newest, 0) // page_size - (band_pages - 1), 0)
    logical = first_page[:, None] + jnp.arange(band_pages, dtype=jnp.int32)[None, :]
    far = None
    split_far = None
    sampled = None
    if far_pages or split:
        assert topk_indices is not None
        # Only `_FAR_SAMPLE_TOKENS` tokens a chunk are ranked: gather their
        # rows before any slot slicing (a strided slice of the top-k reads
        # every tile holding a sampled row; the row gather reads the rows).
        step = max(chunk_tokens // _FAR_SAMPLE_TOKENS, 1)
        rows = (
            np.arange(num_chunks)[:, None] * chunk_tokens
            + np.arange(0, chunk_tokens, step)[None, :]
        ).reshape(-1)
        sampled = jnp.take(
            jnp.pad(
                topk_indices[:num_tokens],
                ((0, padded - num_tokens), (0, 0)),
                constant_values=-1,
            ),
            jnp.asarray(rows, jnp.int32),
            axis=0,
        ).reshape(num_chunks, -1, topk_indices.shape[1])
        mine_sampled = mine[:, ::step]
    half = sampled.shape[2] // 2 if split else 0
    counts, ks = [], []
    if far_pages:
        counts.append(
            _far_page_counts(
                sampled[:, :, half::_FAR_SAMPLE_STRIDE],
                mine_sampled,
                first_page,
                page_size,
                pages_per_seq,
            )
        )
        ks.append(far_pages)
    if split:
        # No band: any page of the sequence; twice as many sampled slots of
        # the half as the far pages take of a whole row.
        counts.append(
            _far_page_counts(
                sampled[:, :, : half : _FAR_SAMPLE_STRIDE // 2],
                mine_sampled,
                jnp.full((num_chunks,), pages_per_seq, jnp.int32),
                page_size,
                pages_per_seq,
            )
        )
        ks.append(window_pages)
    ranked = _far_pages(counts, ks) if counts else []
    if far_pages:
        far = ranked[0]
        logical = jnp.concatenate(
            [logical, jnp.where(far == _FAR_PAGE_NONE, 0, far)], axis=1
        )
        far = far.reshape(-1)
    windows = [logical]
    if split:
        split_far = ranked[-1]
        windows.append(jnp.where(split_far == _FAR_PAGE_NONE, 0, split_far))
        split_far = split_far.reshape(-1)
    piece = jnp.arange(native_sc_gather.WINDOW_PIECES, dtype=jnp.int32)
    piece_row = piece * native_sc_gather.WINDOW_PIECE_ROWS
    # Each window page's cache page, read from its sequence's table row by a
    # one-hot select: an XLA gather costs microseconds per call at this size.
    pages = jnp.clip(jnp.concatenate(windows, axis=1), 0, pages_per_seq - 1)
    seq_table = table[window_seq]
    page_ids = jnp.arange(pages_per_seq, dtype=jnp.int32)
    page_rows = page_size * jnp.sum(
        jnp.where(
            pages[:, :, None] == page_ids[None, None, :], seq_table[:, None, :], 0
        ),
        axis=2,
    )
    meta = []
    for w in range(len(windows)):
        window_rows = page_rows[:, w * window_pages : (w + 1) * window_pages]
        rows = window_rows[:, piece_row // page_size] + piece_row % page_size
        meta.append(jnp.pad(rows, ((0, 0), (0, 128 - native_sc_gather.WINDOW_PIECES))))
    pieces = jnp.concatenate(meta, axis=1)
    in_window_seq = (
        seq.reshape(num_chunks, chunk_tokens) == window_seq[:, None]
    ).reshape(-1)
    lo = jnp.where(
        in_window_seq,
        jnp.repeat(first_page * page_size, chunk_tokens),
        _WINDOW_NONE,
    ).astype(jnp.int32)
    return lo, tuple(pieces[i] for i in range(num_chunks)), far, split_far


def _split_window_map(
    split_far: jax.Array,  # i32[token_chunks, window pages]: `_plain_windows`
    num_chunks: int,  # page-table chunks of 128 words
    pack: int,
) -> jax.Array:
    """Each token chunk's split window as a map in the physical rows' page
    table layout, i32[token_chunks * num_chunks, 1, 128]: page p's slot in the
    window plus one, 0 for a page outside it (two 16-bit entries a word when
    `pack == 2`, as the table packs page ids)."""
    page = jnp.arange(num_chunks * pack * 128, dtype=jnp.int32)
    slot = jnp.arange(1, split_far.shape[1] + 1, dtype=jnp.int32)
    entry = jnp.sum(
        jnp.where(page[None, :, None] == split_far[:, None, :], slot, 0), axis=2
    ).reshape(split_far.shape[0], num_chunks, pack, 128)
    if pack == 2:
        entry = entry[:, :, :1] | lax.shift_left(entry[:, :, 1:], 16)
    return entry.reshape(-1, 1, 128).astype(jnp.int32)


def _physical_rows(
    topk_indices: jax.Array,
    live_slots: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    *,
    chunk_tokens: int,
    page_size: int,
    total_num_pages: int,
    window_valid_tokens: jax.Array | None = None,
    window_runs: bool = False,
    window_far_pages: int = 0,
    window_split: bool = False,
) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...] | None, jax.Array | None]:
    """`prepare_physical_rows`, and with `window_valid_tokens` the window
    encoding and meta rows of `prepare_physical_window_rows`; with
    `window_runs` also its run descriptors (third result), marked in the
    rows."""
    num_tokens, topk = topk_indices.shape
    if topk % 128:
        raise ValueError(f"topk ({topk}) must be a multiple of 128")
    max_num_seqs = cu_q_lens.shape[0] - 1
    pages_per_seq = page_indices.shape[0] // max_num_seqs
    # Two 16-bit page ids per table word halve the chunks a lookup walks.
    pack = 2 if total_num_pages <= 1 << 16 else 1
    chunk_pages = 128 * pack
    num_chunks = cdiv(pages_per_seq, chunk_pages)
    table = page_indices.reshape(max_num_seqs, pages_per_seq)
    table = jnp.pad(table, ((0, 0), (0, num_chunks * chunk_pages - pages_per_seq)))
    table = table.reshape(max_num_seqs, num_chunks, pack, 128)
    if pack == 2:
        table = (table[:, :, :1] & 0xFFFF) | lax.shift_left(table[:, :, 1:], 16)
    table = table.reshape(max_num_seqs * num_chunks, 1, 128)

    padded_tokens = align_to(num_tokens, _PHYS_SUB_TOKENS)
    pad = padded_tokens - num_tokens
    # Pad tokens are slot 0 of sequence 0 with every slot live; sliced off.
    real_topk, real_live = topk_indices, live_slots
    topk_indices = jnp.pad(topk_indices, ((0, pad), (0, 0)))
    live_slots = jnp.pad(live_slots, (0, pad), constant_values=topk)
    # Token -> sequence, as `jnp.repeat` of the sequence ids by their token
    # counts (later tokens on the last sequence) for non-decreasing cu_q_lens.
    token = jnp.arange(padded_tokens, dtype=jnp.int32)
    seq_ids = jnp.sum(token[:, None] >= cu_q_lens[None, 1:-1], axis=1).astype(jnp.int32)
    seq_ids = jnp.where(token < num_tokens, seq_ids, 0)

    # Per sub-block: the chunks its highest logical page reaches (floor and
    # clip are monotone, so that is the row maximum's page), and whether a
    # token holds a -1 slot (fewer than topk live slots).
    tok_max = jnp.max(topk_indices, axis=1)
    sub_max = jnp.max(tok_max.reshape(-1, _PHYS_SUB_TOKENS), axis=1)
    max_page = jnp.clip(
        _floor_divmod_const(sub_max, page_size)[0], 0, pages_per_seq - 1
    )
    chunks = max_page // chunk_pages + 1
    padded_sub = jnp.min(live_slots.reshape(-1, _PHYS_SUB_TOKENS), axis=1) < topk
    bounds = (chunks + jnp.where(padded_sub, _PHYS_PAD_FLAG, 0)).astype(jnp.int32)

    window = window_valid_tokens is not None
    assert window or not window_far_pages, "far window pages need the window"
    assert window or not window_split, "a split window needs the window"
    pieces = None
    window_lo = None
    far = None
    split_far = None
    if window:
        window_lo, pieces, far, split_far = _plain_windows(
            tok_max,
            seq_ids,
            page_indices.reshape(max_num_seqs, pages_per_seq),
            window_valid_tokens,
            num_tokens=num_tokens,
            chunk_tokens=chunk_tokens,
            page_size=page_size,
            topk_indices=real_topk,
            far_pages=window_far_pages,
            split=window_split,
        )
        window_lo = jnp.pad(window_lo, (0, max(0, padded_tokens - window_lo.shape[0])))
    split_map = None
    if window_split:
        split_map = _split_window_map(
            split_far.reshape(-1, native_sc_gather.WINDOW_ROWS // page_size),
            num_chunks,
            pack,
        )
    runs = None
    if window_runs:
        assert window_lo is not None and window_valid_tokens is not None
        runs = window_run_descriptors(
            real_topk,
            real_live,
            window_lo,
            window_valid_tokens,
            band_rows=native_sc_gather.WINDOW_ROWS - window_far_pages * page_size,
            min_start=topk // 2 if window_split else 0,
        )
        # Pad tokens hold no run (start == topk).
        padded_runs = jnp.pad(
            runs,
            (0, padded_tokens - num_tokens),
            constant_values=topk // WINDOW_RUN_UNIT,
        )

    groups = topk // 128
    # Chunk 0 alone, so the first gather waits on its rows only; the full
    # chunks after it in one call (one output each: a call per chunk costs a
    # launch, its pipeline fill and drain and its operand slices); a ragged
    # last chunk alone.
    starts = list(range(0, num_tokens, chunk_tokens))
    full = [st for st in starts[1:] if st + chunk_tokens <= num_tokens]
    calls = [(0, 1)] + ([(full[0], len(full))] if full else [])
    calls += [(st, 1) for st in starts[1 + len(full) :]]
    rows = []
    for start, outputs in calls:
        tokens = min(chunk_tokens, num_tokens - start)
        span = align_to(tokens, _PHYS_SUB_TOKENS)
        block_tokens = next(
            b
            for b in _PHYS_BLOCK_TOKENS
            if span % b == 0
            and start % b == 0
            and (b * topk * 4 <= _PHYS_BLOCK_BYTES or b == _PHYS_SUB_TOKENS)
        )
        out_rows = span * groups
        stop = start + outputs * span
        if outputs == 1:
            out_specs = pl.BlockSpec((block_tokens * groups, 128), lambda t, *_: (t, 0))
            staging = []
        else:
            out_specs = [pl.BlockSpec(memory_space=pl.ANY)] * outputs
            staging = [
                pltpu.VMEM((2, block_tokens * groups, 128), jnp.int32),
                pltpu.SemaphoreType.DMA((2,)),
            ]
        out = pl.pallas_call(
            functools.partial(
                _physical_rows_kernel,
                first_token=start,
                block_tokens=block_tokens,
                topk=topk,
                page_size=page_size,
                pages_per_seq=pages_per_seq,
                total_num_pages=total_num_pages,
                pack=pack,
                num_chunks=num_chunks,
                window=window,
                runs=window_runs,
                outputs=outputs,
                far_pages=window_far_pages,
                chunk_tokens=chunk_tokens,
                split=window_split,
            ),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=2
                + int(window)
                + int(window_runs)
                + int(bool(window_far_pages)),
                in_specs=[
                    pl.BlockSpec(
                        table.shape,
                        lambda t, *_: (0, 0, 0),
                        pipeline_mode=pl.Buffered(buffer_count=1),
                    ),
                    pl.BlockSpec(
                        (block_tokens, topk),
                        lambda t, *_, first=start // block_tokens: (first + t, 0),
                    ),
                    *(
                        [
                            pl.BlockSpec(
                                (num_chunks, 1, 128),
                                lambda t, *_, first=start, b=block_tokens: (
                                    (first + t * b) // chunk_tokens,
                                    0,
                                    0,
                                ),
                            )
                        ]
                        if window_split
                        else []
                    ),
                ],
                out_specs=out_specs,
                scratch_shapes=[pltpu.VMEM((block_tokens, 128), jnp.int32), *staging],
                grid=(outputs * span // block_tokens,),
            ),
            out_shape=(
                jax.ShapeDtypeStruct((out_rows, 128), jnp.int32)
                if outputs == 1
                else [jax.ShapeDtypeStruct((out_rows, 128), jnp.int32)] * outputs
            ),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("arbitrary",),
                disable_bounds_checks=True,
            ),
            name="physical_rows",
        )(
            bounds[start // _PHYS_SUB_TOKENS : stop // _PHYS_SUB_TOKENS],
            seq_ids[start:stop],
            *((window_lo[start:stop],) if window else ()),
            *((padded_runs[start:stop],) if window_runs else ()),
            *((far,) if window_far_pages else ()),
            table,
            topk_indices,
            *((split_map,) if window_split else ()),
        )
        if outputs == 1:
            rows.append(out if span == tokens else out[: tokens * groups])
        else:
            rows.extend(out)
    return tuple(rows), pieces, runs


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
    - Empty slots (-1): hashes them to pseudo-random physical rows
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
    row = (
        c * chunk_size
        + tb * block_tokens
        + lax.broadcasted_iota(jnp.int32, idx.shape, 0)
    )
    col = w * topk_cap + lax.broadcasted_iota(jnp.int32, idx.shape, 1)
    flat_element_index = row * topk + col

    scattered_page, scattered_offset = scatter_padding_slots(
        flat_element_index, total_num_pages, page_size
    )

    # Use the real page/offset for valid slots; use scattered values for -1 padding.
    page = jnp.where(is_padding, scattered_page, page)
    token_offset = jnp.where(is_padding, scattered_offset, token_offset)

    # 4. Write physical row (page * page_size + offset) straight into output layout.
    out_ref[...] = page * page_size + token_offset


def _window_physical_rows(
    idx: jax.Array,  # i32[tokens, slots] logical top-k positions, -1 = empty
    windows_ref,  # i32[tokens, padded_pps] page-table row per token
    flat_element_index: jax.Array,  # i32[tokens, slots] row * topk + col
    *,
    page_size: int,
    pages_per_seq: int,
    total_num_pages: int,
) -> jax.Array:
    """Physical cache rows (page * page_size + offset) for a tile of slots.

    Valid slots look up their physical page in the token's page-table row;
    empty slots (-1) are hashed by their flat (row, col) coordinate to
    pseudo-random rows so the SparseCore gather does not hot-spot one bank.
    """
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
    scattered_page, scattered_offset = scatter_padding_slots(
        flat_element_index, total_num_pages, page_size
    )

    # Use the real page/offset for valid slots; use scattered values for -1 padding.
    page = jnp.where(is_padding, scattered_page, page)
    token_offset = jnp.where(is_padding, scattered_offset, token_offset)

    # 4. Physical row (page * page_size + offset).
    return page * page_size + token_offset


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


def _capped_window_live_kernel(
    live_windows_ref,  # i32[1] (scalar prefetch; sizes the grid)
    tab_ref,  # i32[2 * G] (scalar prefetch) `live_group_table`
    windows_ref,  # i32[bz, padded_pps] page-table row per token
    topk_ref,  # i32[bz, topk_cap] one window of the logical top-k
    out_hbm_ref,  # i32[num_chunks * W * chunk * topk_cap // 128, 128] (HBM)
    stage_ref,  # VMEM i32[2, chunk * topk_cap // 128, 128] window-0 regions
    # VMEM i32[topk_cap // 128 * bz, 128]: 128-slot column tile j at rows
    # [j*bz, (j+1)*bz)
    phys_ref,
    tok_ref,  # VMEM i32[bz * topk_cap // 128, 128] token-major rows (w >= 1)
    sems,  # DMA[3]: window-0 region slots 0 / 1, token-major rows
    *,
    bz: int,
    chunk_size: int,
    topk: int,
    topk_cap: int,
    page_size: int,
    pages_per_seq: int,
    total_num_pages: int,
    num_windows: int,
    num_chunks: int,
):
    """`_capped_window_indices_kernel` for one (window w, chunk c, group tb),
    writing the 128-lane linear form, with window 0 laid out by atom block.

    Window 0 of chunk c is `R = chunk * topk_cap / (bz * 64)` atom blocks of
    one (8, 128) i32 tile each: block (g, a) holds the `bz` tokens of group g
    times their slots [64 a, 64 a + 64), token-major. The live blocks
    (a < A(g)) go to the front, block `off(g) + a`, so a chunk's live atoms
    are one prefix; the dead blocks fill the region from its end, so the
    region stays a permutation of valid physical rows (an overflowing chunk
    gathers all of it). A group with every atom live keeps its rows
    token-major at `off(g)` (the kernel then fetches it with one DMA).
    Windows w >= 1 keep the token-major order of
    `prepare_capped_window_indices`. The region is staged in VMEM (two slots)
    and written with one DMA per chunk.
    """
    del live_windows_ref
    w = pl.program_id(0)
    c = pl.program_id(1)
    tb = pl.program_id(2)
    gpc = chunk_size // bz
    atom = GATHER_ATOM_ROWS
    atoms_w = topk_cap // atom
    lane_rows = topk_cap // 128
    tile_rows = bz * atom // 128
    region_rows = chunk_size * topk_cap // 128
    region_tiles = region_rows // tile_rows
    num_groups = tab_ref.shape[0] // 2

    idx = topk_ref[...]
    row = c * chunk_size + tb * bz + lax.broadcasted_iota(jnp.int32, idx.shape, 0)
    col = w * topk_cap + lax.broadcasted_iota(jnp.int32, idx.shape, 1)
    phys = _window_physical_rows(
        idx,
        windows_ref,
        row * topk + col,
        page_size=page_size,
        pages_per_seq=pages_per_seq,
        total_num_pages=total_num_pages,
    )

    def region_copy(chunk, slot):
        return pltpu.make_async_copy(
            stage_ref.at[slot],
            out_hbm_ref.at[pl.ds(chunk * num_windows * region_rows, region_rows)],
            sems.at[slot],
        )

    @pl.when(w == 0)
    def _window0():
        slot = lax.rem(c, 2)

        @pl.when((tb == 0) & (c >= 2))
        def _reuse():
            region_copy(c - 2, slot).wait()

        # Strided loads need a 128-lane memref: stage column tiles row-stacked.
        for jj in range(lane_rows):
            phys_ref[pl.ds(jj * bz, bz), :] = phys[:, jj * 128 : (jj + 1) * 128]
        g = c * gpc + tb
        live = tab_ref[g]
        off = tab_ref[num_groups + g]
        dead_before = tb * atoms_w - off

        @pl.when(live == atoms_w)
        def _whole_group():
            # Every atom live: the group's rows token-major (as the
            # token-major prep lays them out), so the kernel fetches the
            # group with one DMA per cache.
            for jj in range(lane_rows):
                tok_ref[pl.ds(jj, bz, stride=lane_rows), :] = phys[
                    :, jj * 128 : (jj + 1) * 128
                ]
            start = pl.multiple_of(off * tile_rows, tile_rows)
            stage_ref[slot, pl.ds(start, bz * lane_rows), :] = tok_ref[...]

        @pl.when(live < atoms_w)
        def _blocks():
            lane = lax.broadcasted_iota(jnp.int32, (bz // 2, 128), 1)
            for a in range(atoms_w):
                j, h = divmod(a * atom, 128)
                even = phys_ref[pl.ds(j * bz, bz // 2, stride=2), :]
                odd = phys_ref[pl.ds(j * bz + 1, bz // 2, stride=2), :]
                if h == 0:
                    tile = jnp.where(lane < atom, even, pltpu.roll(odd, atom, 1))
                else:
                    tile = jnp.where(lane < atom, pltpu.roll(even, atom, 1), odd)
                pos = jnp.where(
                    a < live, off + a, region_tiles - 1 - (dead_before + a - live)
                )
                start = pl.multiple_of(pos * tile_rows, tile_rows)
                stage_ref[slot, pl.ds(start, tile_rows), :] = tile

        @pl.when(tb == gpc - 1)
        def _flush():
            region_copy(c, slot).start()

            @pl.when(c == num_chunks - 1)
            def _drain():
                region_copy(c, slot).wait()
                if num_chunks >= 2:
                    region_copy(c - 1, 1 - slot).wait()

    @pl.when(w > 0)
    def _token_major():
        for jj in range(lane_rows):
            tok_ref[pl.ds(jj, bz, stride=lane_rows), :] = phys[
                :, jj * 128 : (jj + 1) * 128
            ]
        base = ((c * num_windows + w) * chunk_size + tb * bz) * lane_rows
        cp = pltpu.make_async_copy(
            tok_ref, out_hbm_ref.at[pl.ds(base, bz * lane_rows)], sems.at[2]
        )
        cp.start()
        cp.wait()


def prepare_capped_window_live(
    topk_indices: jax.Array,  # i32[num_tokens, topk]
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    live_windows: jax.Array,  # i32[] in [1, topk // topk_cap]
    tab: jax.Array,  # i32[2 * G] from `live_group_table`
    *,
    chunk_size: int,
    kernel_batch_size: int,
    topk_cap: int,
    page_size: int,
    total_num_pages: int,
) -> jax.Array:
    """`prepare_capped_window_indices` with window 0 in live-group order.

    Same physical rows, as one linear i32[num_chunks * W * chunk * topk_cap
    // 128, 128] array (the native gather's `linear_indices` operand; a chunk
    is a contiguous row range). Window 0 of each chunk holds group g's live
    atom blocks at `off(g) + a` (see `_capped_window_live_kernel`), so the
    chunk gathers only `num_live` of `live_group_table`. Windows past
    `live_windows` stay unwritten, as before.
    """
    num_tokens, topk = topk_indices.shape
    bz = kernel_batch_size
    if num_tokens % chunk_size or topk % topk_cap:
        raise ValueError(
            f"num_tokens ({num_tokens}) and topk ({topk}) must be multiples of "
            f"chunk_size ({chunk_size}) and topk_cap ({topk_cap})"
        )
    if not live_group_supported(chunk_size, bz, topk_cap):
        raise ValueError(
            f"live-group prep unsupported: chunk {chunk_size}, batch {bz}, "
            f"cap {topk_cap}"
        )
    num_windows = topk // topk_cap
    num_chunks = num_tokens // chunk_size
    gpc = chunk_size // bz
    max_num_seqs = cu_q_lens.shape[0] - 1
    pages_per_seq = page_indices.shape[0] // max_num_seqs
    padded_pps = align_to(pages_per_seq, _GATHER_PAGE_CHUNK)
    page_table = page_indices.reshape(max_num_seqs, pages_per_seq)
    if padded_pps != pages_per_seq:
        page_table = jnp.pad(page_table, ((0, 0), (0, padded_pps - pages_per_seq)))
    tokens_per_seq = cu_q_lens[1:] - cu_q_lens[:-1]
    seq_ids_segment = jnp.repeat(
        jnp.arange(max_num_seqs), tokens_per_seq, total_repeat_length=num_tokens
    )
    windows = page_table[seq_ids_segment]  # i32[num_tokens, padded_pps]
    region_rows = chunk_size * topk_cap // 128
    kernel = functools.partial(
        _capped_window_live_kernel,
        bz=bz,
        chunk_size=chunk_size,
        topk=topk,
        topk_cap=topk_cap,
        page_size=page_size,
        pages_per_seq=pages_per_seq,
        total_num_pages=total_num_pages,
        num_windows=num_windows,
        num_chunks=num_chunks,
    )
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[
                pl.BlockSpec(
                    (bz, padded_pps), lambda w, c, tb, lw, tab: (c * gpc + tb, 0)
                ),
                pl.BlockSpec(
                    (bz, topk_cap), lambda w, c, tb, lw, tab: (c * gpc + tb, w)
                ),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM((2, region_rows, 128), jnp.int32),
                pltpu.VMEM((topk_cap // 128 * bz, 128), jnp.int32),
                pltpu.VMEM((bz * topk_cap // 128, 128), jnp.int32),
                pltpu.SemaphoreType.DMA((3,)),
            ],
            grid=(live_windows, num_chunks, gpc),
        ),
        out_shape=jax.ShapeDtypeStruct(
            (num_chunks * num_windows * region_rows, 128), jnp.int32
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary", "arbitrary"),
            disable_bounds_checks=True,
        ),
        name="capped_window_indices_live",
    )(jnp.reshape(live_windows, (1,)).astype(jnp.int32), tab, windows, topk_indices)


def gather_window_cache_supported(page_size: int, gather_atoms: int) -> bool:
    """Whether the window cache serves a page size and gather batch: the
    window is whole pages of whole 64-row pieces."""
    return (
        page_size % native_sc_gather.WINDOW_PIECE_ROWS == 0
        and native_sc_gather.WINDOW_ROWS % page_size == 0
        and native_sc_gather.window_cache_supported(gather_atoms)
    )


def plain_window_gather_supported(
    *,
    chunk_tokens: int,
    topk: int,
    page_size: int,
    atoms_per_batch: int,
    ring_buffers: int,
    pipelined: bool,
    early_dma: bool,
    small_chunk_live: bool,
    turboquant: bool,
) -> bool:
    """Whether a chunk of the uncapped non-DCP SparseCore path takes the window
    cache gather (`gather_window_cache`): where `sparse_attention_chunk` would
    run the ring gather, on fp8 NoPE rows, with a window of whole pages."""
    if not (
        ring_buffers
        and pipelined
        and not early_dma
        and not small_chunk_live
        and not turboquant
        and topk % 128 == 0
    ):
        return False
    atoms = native_sc_gather.live_vec_geometry(chunk_tokens * topk, atoms_per_batch)[2]
    return native_sc_gather.ring_gather_supported(
        atoms, ring_buffers
    ) and gather_window_cache_supported(page_size, atoms)


def _stream_max(x: jax.Array) -> jax.Array:
    """Each lane's maximum over its aligned 16-lane gather stream.

    A butterfly over lane pairs i, i ^ k; the rolled lane index tells which
    of the two rolls brought lane i ^ k, whatever the roll direction.
    """
    axis = x.ndim - 1
    lanes = x.shape[axis]
    lane = lax.broadcasted_iota(jnp.int32, x.shape, axis)
    k = 1
    while k < native_sc_gather.NUM_LANES:
        partner = jnp.where(
            pltpu.roll(lane, k, axis) == (lane ^ k),
            pltpu.roll(x, k, axis),
            pltpu.roll(x, lanes - k, axis),
        )
        x = jnp.maximum(x, partner)
        k *= 2
    return x


def _window_table(
    newest: jax.Array,
    page_row: jax.Array,  # i32[1, padded_pps] the window request's page table
    *,
    page_size: int,
    pages_per_seq: int,
    total_num_pages: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """The window cache's window: the `WINDOW_ROWS` logical rows ending at the
    page of logical row `newest`, through one request's page table.

    Returns the window's first logical row, its pages' first cache rows
    (lanes [0, WINDOW_ROWS / page_size) of an i32[8, 128] tile) and its 64-row
    pieces' first cache rows (lanes [0, WINDOW_PIECES), the gather's meta row).
    """
    window_pages = native_sc_gather.WINDOW_ROWS // page_size
    first_page = jnp.maximum(
        jnp.maximum(newest, 0) // page_size - (window_pages - 1), 0
    )
    lane = lax.broadcasted_iota(jnp.int32, (8, 128), 1)
    logical = jnp.clip(
        first_page + jnp.minimum(lane, window_pages - 1), 0, pages_per_seq - 1
    )
    rows = jnp.broadcast_to(page_row, (8, page_row.shape[1]))
    page = jnp.zeros_like(logical)
    for pc in range(rows.shape[1] // _GATHER_PAGE_CHUNK):
        local = logical - pc * _GATHER_PAGE_CHUNK
        gathered = jnp.take_along_axis(
            rows[:, pc * _GATHER_PAGE_CHUNK : (pc + 1) * _GATHER_PAGE_CHUNK],
            jnp.clip(local, 0, _GATHER_PAGE_CHUNK - 1),
            axis=1,
        )
        page = jnp.where((local >= 0) & (local < _GATHER_PAGE_CHUNK), gathered, page)
    page_rows = jnp.clip(page, 0, total_num_pages - 1) * page_size
    piece_page, piece_offset = _floor_divmod_const(
        lane * native_sc_gather.WINDOW_PIECE_ROWS, page_size
    )
    pieces = (
        jnp.take_along_axis(
            page_rows, jnp.clip(piece_page, 0, window_pages - 1), axis=1
        )
        + piece_offset
    )
    return first_page * page_size, page_rows, pieces


def _window_stream_rows(
    idx: jax.Array,  # i32[tokens, 128] logical top-k positions, -1 = empty
    rows: jax.Array,  # i32[tokens, 128] their cache rows
    first_row: jax.Array,
    page_rows: jax.Array,
    *,
    page_size: int,
) -> jax.Array:
    """One tile of the gather list in the window cache's encoding.

    A 16-slot stream whose live slots all hold the cache row the window holds
    at their offset reads `WINDOW_SPMEM | offset` (dead slots offset 0); a
    stream without a live slot is `WINDOW_SKIP`; any other keeps its rows.
    """
    window_pages = native_sc_gather.WINDOW_ROWS // page_size
    live = idx != -1
    offset = idx - first_row
    page, in_page = _floor_divmod_const(offset, page_size)
    window_row = (
        jnp.take_along_axis(
            jnp.broadcast_to(page_rows[0:1], idx.shape),
            jnp.clip(page, 0, window_pages - 1),
            axis=1,
        )
        + in_page
    )
    in_window = (
        (offset >= 0) & (offset < native_sc_gather.WINDOW_ROWS) & (rows == window_row)
    )
    source = _stream_max(jnp.where(live, jnp.where(in_window, 1, 2), 0))
    return jnp.where(
        source == 0,
        native_sc_gather.WINDOW_SKIP,
        jnp.where(
            source == 1,
            native_sc_gather.WINDOW_SPMEM | jnp.where(live, offset, 0),
            rows,
        ),
    )


def mixed_fused_prep_supported(
    num_tokens: int, topk: int, chunk_size: int, kernel_batch_size: int, topk_cap: int
) -> bool:
    """Whether `prepare_capped_window_live_fused` serves a mixed bucket: the
    live-group layout holds, and kv_lens fits whole 128-lane rows per chunk."""
    return (
        live_group_supported(chunk_size, kernel_batch_size, topk_cap)
        and num_tokens % chunk_size == 0
        and chunk_size % 128 == 0
        and topk % topk_cap == 0
        and topk % 128 == 0
    )


def _capped_window_live_fused_kernel(
    token_end_ref,  # SMEM i32[1] (scalar prefetch) end of real tokens
    windows_ref,  # VMEM i32[chunk, padded_pps] page-table row per token (chunk c)
    topk_ref,  # VMEM i32[chunk * topk // 128, 128] chunk c's top-k, 128-lane rows
    *refs,
    bz: int,
    chunk_size: int,
    topk: int,
    topk_cap: int,
    page_size: int,
    pages_per_seq: int,
    total_num_pages: int,
    num_chunks: int,
    fault: str | None,
    window_cache: bool = False,
):
    """kv_lens + `live_group_table` + `prepare_capped_window_live`, one chunk
    per grid step, reading the top-k in its 128-lane row form.

    Row ``t * (topk / 128) + j`` of the top-k operand holds slots
    ``[128 j, 128 j + 128)`` of token t: the SparseCore top-k's flat output
    as a bitcast, so no [T, topk] relayout feeds this call. Per chunk:

    1. kv_lens (live slots per token) over all `topk` slots, exact in f32;
    2. the group table (A(g), off(g)) and the chunk's gather bound exactly as
       `live_group_table` computes them, into SMEM outputs;
    3. window 0 in live-group order, exactly as `_capped_window_live_kernel`
       lays it out, and windows 1 .. W(c) - 1 token-major, where W(c) is the
       chunk's own window bound -- the only windows its gather reads
       (`live_group_table`'s `num_live`);
    4. one output array per chunk, so the chunk's gather takes it whole (no
       per-chunk slice copy of the [chunks * W * C * cap / 128, 128] array).

    Windows at or past W(c) stay unwritten; the gather never reads them.

    With `window_cache` every window's rows are in the window cache's
    encoding (`_window_stream_rows`) and each chunk's output ends with the
    gather's meta rows (`native_sc_gather.WINDOW_META_ROWS`). The window ends
    at the page of the chunk's newest pick, in the page table of the chunk's
    last real token.
    """
    outs = refs[:num_chunks]
    kv_ref, tab_ref, live_ref = refs[num_chunks : num_chunks + 3]
    stage_ref, phys_ref, cw_ref, ab_ref, sems = refs[num_chunks + 3 :]
    c = pl.program_id(0)
    gpc = chunk_size // bz
    atom = GATHER_ATOM_ROWS
    atoms_w = topk_cap // atom
    num_windows = topk // topk_cap
    lane_rows = topk_cap // 128  # 128-lane rows per (token, window)
    row_stride = topk // 128  # 128-lane rows per token in the top-k operand
    tile_rows = bz * atom // 128
    region_rows = chunk_size * topk_cap // 128
    region_tiles = region_rows // tile_rows
    num_groups = num_chunks * gpc
    slot = lax.rem(c, 2)
    token_end = token_end_ref[0]
    meta_rows = native_sc_gather.WINDOW_META_ROWS

    def region_copy(chunk_out, w, slot_, sem):
        return pltpu.make_async_copy(
            stage_ref.at[slot_, pl.ds(w * region_rows, region_rows)],
            chunk_out.at[pl.ds(w * region_rows, region_rows)],
            sems.at[sem],
        )

    def meta_copy(chunk_out, slot_):
        meta = pl.ds(num_windows * region_rows, meta_rows)
        return pltpu.make_async_copy(
            stage_ref.at[slot_, meta],
            chunk_out.at[meta],
            sems.at[2 * num_windows + slot_],
        )

    def wait_chunk(cc, slot_):
        # Waits only need the semaphore and the byte count: any chunk output.
        region_copy(outs[0], 0, slot_, slot_ * num_windows).wait()
        if window_cache:
            meta_copy(outs[0], slot_).wait()
        for w in range(1, num_windows):

            @pl.when(w < cw_ref[cc])
            def _():
                region_copy(outs[0], w, slot_, slot_ * num_windows + w).wait()

    @pl.when(c >= 2)
    def _reuse():
        wait_chunk(c - 2, slot)

    # 1. kv_lens: tokens on sublanes, one strided load per 128-slot column.
    acc = jnp.zeros((chunk_size, 128), jnp.float32)
    for j in range(row_stride):
        acc = acc + (topk_ref[pl.ds(j, chunk_size, stride=row_stride), :] != -1).astype(
            jnp.float32
        )
    kv_col = jnp.sum(acc, axis=1, keepdims=True)  # f32[chunk, 1], exact
    for h in range(chunk_size // 128):
        blk = jnp.broadcast_to(kv_col[h * 128 : (h + 1) * 128, :], (128, 128))
        kv_row = jnp.transpose(blk)[0:1, :].astype(jnp.int32)
        if fault == "kv":  # test-only positive control
            kv_row = kv_row + (
                lax.broadcasted_iota(jnp.int32, kv_row.shape, 1) == 5
            ).astype(jnp.int32)
        kv_ref[pl.ds(c * (chunk_size // 128) + h, 1), :] = kv_row
    kv_i = kv_col.astype(jnp.int32)

    # 2. Group table and the chunk's gather bound (`live_group_table`).
    chunk_start = c * chunk_size
    valid_rows = jnp.clip(token_end - chunk_start, 0, chunk_size)
    grid_rows = (valid_rows + bz - 1) // bz * bz
    local = lax.broadcasted_iota(jnp.int32, (chunk_size, 1), 0)
    token_windows = jnp.where(
        local < grid_rows, (jnp.maximum(kv_i, 1) + topk_cap - 1) // topk_cap, 1
    )
    chunk_windows = jnp.clip(jnp.max(token_windows), 1, num_windows)
    cw_ref[c] = chunk_windows
    off = jnp.int32(0)
    for tb in range(gpc):
        kv_max = jnp.max(kv_i[tb * bz : (tb + 1) * bz, :])
        gridded = chunk_start + tb * bz < token_end
        a_live = jnp.where(
            gridded, jnp.minimum((kv_max + atom - 1) // atom, atoms_w), 0
        )
        g = c * gpc + tb
        tab_ref[g] = a_live
        tab_ref[num_groups + g] = off
        ab_ref[tb] = a_live
        ab_ref[gpc + tb] = off
        off = off + a_live
        if fault == "off" and tb == 0:  # test-only positive control
            off = off + 1
    live_ref[c] = jnp.where(
        chunk_windows == 1,
        off * (bz * atom),
        (chunk_windows - 1) * chunk_size * topk_cap + grid_rows * topk_cap,
    )

    if window_cache:
        newest = jnp.full((chunk_size, 128), -1, jnp.int32)
        for j in range(row_stride):
            picks = topk_ref[pl.ds(j, chunk_size, stride=row_stride), :]
            newest = jnp.maximum(newest, jnp.where(local < valid_rows, picks, -1))
        last_token = jnp.maximum(valid_rows - 1, 0)
        first_row, page_rows, pieces = _window_table(
            jnp.max(newest),
            windows_ref[pl.ds(last_token, 1), :],
            page_size=page_size,
            pages_per_seq=pages_per_seq,
            total_num_pages=total_num_pages,
        )
        stage_ref[slot, pl.ds(num_windows * region_rows, meta_rows), :] = pieces

    def translate(w, jj):
        # Column tile jj of window w for every token of the chunk: one wide
        # vector pass (tokens on sublanes), not one per 16-token group.
        idx = topk_ref[pl.ds(w * lane_rows + jj, chunk_size, stride=row_stride), :]
        row = chunk_start + lax.broadcasted_iota(jnp.int32, idx.shape, 0)
        col = w * topk_cap + jj * 128 + lax.broadcasted_iota(jnp.int32, idx.shape, 1)
        rows = _window_physical_rows(
            idx,
            windows_ref,
            row * topk + col,
            page_size=page_size,
            pages_per_seq=pages_per_seq,
            total_num_pages=total_num_pages,
        )
        if window_cache:
            return _window_stream_rows(
                idx, rows, first_row, page_rows, page_size=page_size
            )
        return rows

    # 3a. Window 0 in live-group order (`_capped_window_live_kernel`); phys
    # column tile jj of token t at row jj * chunk + t.
    for jj in range(lane_rows):
        phys_ref[pl.ds(jj * chunk_size, chunk_size), :] = translate(0, jj)

    def group_body(tb, carry):
        live = ab_ref[tb]
        goff = ab_ref[gpc + tb]
        dead_before = tb * atoms_w - goff
        g0 = pl.multiple_of(tb * bz, bz)

        @pl.when(live == atoms_w)
        def _whole_group():
            start = pl.multiple_of(goff * tile_rows, tile_rows)
            for jj in range(lane_rows):
                stage_ref[slot, pl.ds(start + jj, bz, stride=lane_rows), :] = phys_ref[
                    pl.ds(jj * chunk_size + g0, bz), :
                ]

        @pl.when(live < atoms_w)
        def _blocks():
            lane = lax.broadcasted_iota(jnp.int32, (bz // 2, 128), 1)
            for a in range(atoms_w):
                j, hh = divmod(a * atom, 128)
                even = phys_ref[pl.ds(j * chunk_size + g0, bz // 2, stride=2), :]
                odd = phys_ref[pl.ds(j * chunk_size + g0 + 1, bz // 2, stride=2), :]
                if hh == 0:
                    tile = jnp.where(lane < atom, even, pltpu.roll(odd, atom, 1))
                else:
                    tile = jnp.where(lane < atom, pltpu.roll(even, atom, 1), odd)
                pos = jnp.where(
                    a < live, goff + a, region_tiles - 1 - (dead_before + a - live)
                )
                start = pl.multiple_of(pos * tile_rows, tile_rows)
                stage_ref[slot, pl.ds(start, tile_rows), :] = tile

        return carry

    lax.fori_loop(0, gpc, group_body, 0)

    # 3b. Windows 1 .. W(c) - 1, token-major (overflowing chunks only).
    for w in range(1, num_windows if fault != "win1" else 1):

        @pl.when(w < chunk_windows)
        def _window():
            for jj in range(lane_rows):
                stage_ref[
                    slot, pl.ds(w * region_rows + jj, chunk_size, stride=lane_rows), :
                ] = translate(w, jj)

    # 4. This chunk's own output: start its live windows' DMAs.
    for cc in range(num_chunks):

        @pl.when(c == cc)
        def _flush(*, cc=cc):
            region_copy(outs[cc], 0, slot, slot * num_windows).start()
            if window_cache:
                meta_copy(outs[cc], slot).start()
            for w in range(1, num_windows):

                @pl.when(w < chunk_windows)
                def _():
                    region_copy(outs[cc], w, slot, slot * num_windows + w).start()

    @pl.when(c == num_chunks - 1)
    def _drain():
        wait_chunk(c, slot)
        if num_chunks >= 2:
            wait_chunk(c - 1, 1 - slot)


def prepare_capped_window_live_fused(
    topk_indices: jax.Array,  # i32[num_tokens, topk], -1 = empty slot
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    token_end: jax.Array,  # i32[]
    *,
    chunk_size: int,
    kernel_batch_size: int,
    topk_cap: int,
    page_size: int,
    total_num_pages: int,
    _fault: str | None = None,
    window_cache: bool = False,
) -> tuple[tuple[jax.Array, ...], jax.Array, jax.Array, jax.Array]:
    """kv_lens, `live_group_table` and `prepare_capped_window_live` in one call.

    Reads the top-k as 128-lane rows (a bitcast of the SparseCore top-k's flat
    output, so the [T, topk] relayout, the kv_lens reduce and the group-table
    fusions all go) and writes one window array per chunk (so the per-chunk
    slice fusion goes too).

    Returns:
      rows: per chunk, i32[W * chunk * topk_cap // 128, 128], the chunk's rows
        of `prepare_capped_window_live` on every window its gather reads
        (window 0 always; windows < W(c) when the chunk overflows).
      kv_lens: i32[num_tokens], `sum(topk_indices != -1, -1)`.
      tab, num_live: `live_group_table(kv_lens, token_end, ...)`.

    `window_cache` (TPU_PREFILL_GATHER_WINDOW_CACHE) writes the rows in the
    window cache's encoding, each chunk's array followed by the gather's
    `native_sc_gather.WINDOW_META_ROWS` meta rows, for
    `dsa_gather_native_sc(window_cache=True)`.

    `_fault` is a test-only positive control ("kv", "off", "win1").
    """
    num_tokens, topk = topk_indices.shape
    bz = kernel_batch_size
    if not mixed_fused_prep_supported(num_tokens, topk, chunk_size, bz, topk_cap):
        raise ValueError(
            f"mixed fused prep unsupported: tokens {num_tokens}, topk {topk}, "
            f"chunk {chunk_size}, batch {bz}, cap {topk_cap}"
        )
    num_windows = topk // topk_cap
    num_chunks = num_tokens // chunk_size
    gpc = chunk_size // bz
    max_num_seqs = cu_q_lens.shape[0] - 1
    pages_per_seq = page_indices.shape[0] // max_num_seqs
    padded_pps = align_to(pages_per_seq, _GATHER_PAGE_CHUNK)
    page_table = page_indices.reshape(max_num_seqs, pages_per_seq)
    if padded_pps != pages_per_seq:
        page_table = jnp.pad(page_table, ((0, 0), (0, padded_pps - pages_per_seq)))
    tokens_per_seq = cu_q_lens[1:] - cu_q_lens[:-1]
    seq_ids_segment = jnp.repeat(
        jnp.arange(max_num_seqs), tokens_per_seq, total_repeat_length=num_tokens
    )
    windows = page_table[seq_ids_segment]  # i32[num_tokens, padded_pps]
    region_rows = chunk_size * topk_cap // 128
    row_stride = topk // 128
    kernel = functools.partial(
        _capped_window_live_fused_kernel,
        bz=bz,
        chunk_size=chunk_size,
        topk=topk,
        topk_cap=topk_cap,
        page_size=page_size,
        pages_per_seq=pages_per_seq,
        total_num_pages=total_num_pages,
        num_chunks=num_chunks,
        fault=_fault,
        **({"window_cache": True} if window_cache else {}),
    )
    chunk_rows = num_windows * region_rows + (
        native_sc_gather.WINDOW_META_ROWS if window_cache else 0
    )
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    outs = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[
                pl.BlockSpec((chunk_size, padded_pps), lambda c, te: (c, 0)),
                pl.BlockSpec((chunk_size * row_stride, 128), lambda c, te: (c, 0)),
            ],
            out_specs=[
                *([hbm] * num_chunks),
                pl.BlockSpec((num_tokens // 128, 128), lambda c, te: (0, 0)),
                smem,
                smem,
            ],
            scratch_shapes=[
                pltpu.VMEM((2, chunk_rows, 128), jnp.int32),
                pltpu.VMEM((topk_cap // 128 * chunk_size, 128), jnp.int32),
                pltpu.SMEM((num_chunks,), jnp.int32),
                pltpu.SMEM((2 * gpc,), jnp.int32),
                pltpu.SemaphoreType.DMA(
                    (2 * num_windows + (2 if window_cache else 0),)
                ),
            ],
            grid=(num_chunks,),
        ),
        out_shape=[
            *([jax.ShapeDtypeStruct((chunk_rows, 128), jnp.int32)] * num_chunks),
            jax.ShapeDtypeStruct((num_tokens // 128, 128), jnp.int32),
            jax.ShapeDtypeStruct((2 * num_tokens // bz,), jnp.int32),
            jax.ShapeDtypeStruct((num_chunks,), jnp.int32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            disable_bounds_checks=True,
            vmem_limit_bytes=32 * 1024 * 1024,
        ),
        name="capped_window_indices_live_fused",
    )(
        jnp.reshape(token_end, (1,)).astype(jnp.int32),
        windows,
        topk_indices.reshape(num_tokens * row_stride, 128),
    )
    rows = tuple(outs[:num_chunks])
    kv_lens, tab, num_live = outs[num_chunks:]
    return rows, kv_lens.reshape(num_tokens), tab, num_live


# Decode buckets the fused window prep serves (one chunk, whole top-k block in
# VMEM: 32 tokens x 2048 x i32 = 256 KiB; up to 48 tokens = 384 KiB when
# TPU_DCP_MLA_SMALL_CHUNK_TOKENS explicitly opts a larger decode chunk in).
FUSED_PREP_MAX_TOKENS = 32
FUSED_PREP_MAX_EXTENDED_TOKENS = 48


def fused_prep_max_tokens(small_chunk_tokens: int = 0) -> int:
    """Largest decode bucket `prepare_capped_window_fused` serves: 32 by
    default, raised up to `FUSED_PREP_MAX_EXTENDED_TOKENS` (48) when
    `small_chunk_tokens` explicitly opts a larger decode chunk in."""
    if small_chunk_tokens > FUSED_PREP_MAX_TOKENS:
        return min(small_chunk_tokens, FUSED_PREP_MAX_EXTENDED_TOKENS)
    return FUSED_PREP_MAX_TOKENS


# Rows the fused prep appends after the window rows: one (8, 128) i32 tile
# whose first row is the native gather's live vector (lanes [0, 16) the live
# logical-batch count, [16, 32) the per-owner trip count), read by the gather
# from the same flat operand (`dsa_gather_native_sc(live_vec_offset=...)`).
FUSED_PREP_META_ROWS = 8


def _cdiv_const(x: jax.Array, d: int) -> jax.Array:
    """ceil(x / d) for a non-negative int32 vector and a static positive d."""
    if d & (d - 1) == 0:
        return lax.shift_right_logical(x + (d - 1), jnp.int32(d.bit_length() - 1))
    return _floor_divmod_const(x + (d - 1), d)[0]


def _capped_window_fused_kernel(
    token_end_ref,  # i32[1] (scalar prefetch) end of real tokens
    windows_ref,  # i32[T, padded_pps] page-table row per token
    topk_ref,  # i32[T, topk] logical top-k, -1 = empty slot
    rows_hbm_ref,  # i32[W * T * topk_cap // 128 + META, 128] out: rows + live vector
    rows_vmem_ref,  # i32[W * T * topk_cap // 128 + META, 128] scratch
    sems,  # DMA[W + 1]
    *,
    topk_cap: int,
    page_size: int,
    pages_per_seq: int,
    total_num_pages: int,
    kernel_batch_size: int,
    occurrences_per_batch: int,
    num_batches: int,
    num_owners: int,
    num_lanes: int,
):
    """One-call capped window prep for a single decode chunk.

    Counts each token's live top-k entries on the vector unit (the kv_lens
    the attention kernel gets from XLA, recomputed here so this call does not
    wait on it), derives the live-window bound (`capped_live_windows`) and the
    native SparseCore gather's live vector (`dsa_gather_native_sc`'s
    `num_live_indices` path) from it, and translates the live windows' slots
    to physical rows (`_window_physical_rows`). The rows are written
    window-major exactly as `prepare_capped_window_indices` lays them out, but
    as 128-lane rows (row ``(w * T + t) * k + j`` holds slots
    ``[128 j, 128 j + 128)`` of token t's window w, ``k = topk_cap / 128``):
    that 2-D array is the gather operand's linear layout, so XLA hands it over
    without a relayout. The live vector rides in a trailing tile of the same
    array, so the call has one output and every output DMA is in flight at
    once (each separately waited output costs a full DMA round trip). Windows
    past the live bound stay unwritten, as in the per-window prep; the gather
    never reads them.
    """
    num_tokens, topk = topk_ref.shape
    num_windows = topk // topk_cap
    lane_rows = topk_cap // 128  # 128-lane rows per (token, window)
    window_rows = num_tokens * lane_rows
    meta_row = num_windows * window_rows

    def copy(start, size, sem):
        return pltpu.make_async_copy(
            rows_vmem_ref.at[pl.ds(start, size)],
            rows_hbm_ref.at[pl.ds(start, size)],
            sems.at[sem],
        )

    def translate(w):
        idx = topk_ref[:, w * topk_cap : (w + 1) * topk_cap]
        row = lax.broadcasted_iota(jnp.int32, idx.shape, 0)
        col = w * topk_cap + lax.broadcasted_iota(jnp.int32, idx.shape, 1)
        phys = _window_physical_rows(
            idx,
            windows_ref,
            row * topk + col,
            page_size=page_size,
            pages_per_seq=pages_per_seq,
            total_num_pages=total_num_pages,
        )
        # Token t's 128-lane slice j -> row w * window_rows + t * k + j.
        for j in range(lane_rows):
            rows_vmem_ref[
                pl.ds(w * window_rows + j, num_tokens, stride=lane_rows), :
            ] = phys[:, j * 128 : (j + 1) * 128]
        copy(w * window_rows, window_rows, w).start()

    # Window 0 is always live: translate it before the bound is known.
    translate(0)

    # Live windows over the rows the attention grid reaches (exactly
    # `capped_live_windows`), then the gather's live bound (exactly
    # `sparse_attention_chunk`'s `num_live_capped` and the gather's live_b /
    # owner_b). Counts are exact in f32 (<= topk).
    valid_rows = jnp.clip(token_end_ref[0], 0, num_tokens)
    grid_rows = cdiv(valid_rows, kernel_batch_size) * kernel_batch_size
    kv = jnp.sum(
        (topk_ref[...] != -1).astype(jnp.float32), axis=1, keepdims=True
    ).astype(jnp.int32)
    token = lax.broadcasted_iota(jnp.int32, kv.shape, 0)
    token_windows = jnp.where(
        token < grid_rows, _cdiv_const(jnp.maximum(kv, 1), topk_cap), 1
    )
    live_windows = jnp.minimum(jnp.max(token_windows), num_windows)
    num_live = (live_windows - 1) * num_tokens * topk_cap + grid_rows * topk_cap
    live_batches = jnp.minimum(cdiv(num_live, occurrences_per_batch), num_batches)
    owner_batches = cdiv(live_batches, num_owners)
    lane = lax.broadcasted_iota(jnp.int32, (FUSED_PREP_META_ROWS, 128), 1)
    rows_vmem_ref[pl.ds(meta_row, FUSED_PREP_META_ROWS), :] = jnp.where(
        lane < num_lanes, live_batches, owner_batches
    )
    meta_copy = copy(meta_row, FUSED_PREP_META_ROWS, num_windows)
    meta_copy.start()

    for w in range(1, num_windows):
        pl.when(w < live_windows)(functools.partial(translate, w))

    copy(0, window_rows, 0).wait()
    for w in range(1, num_windows):

        @pl.when(w < live_windows)
        def _wait():
            copy(w * window_rows, window_rows, w).wait()

    meta_copy.wait()


def prepare_capped_window_fused(
    topk_indices: jax.Array,  # i32[num_tokens, topk], -1 = empty slot
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    token_end: jax.Array,  # i32[]
    *,
    topk_cap: int,
    page_size: int,
    total_num_pages: int,
    kernel_batch_size: int,
    gather_atoms: int,
) -> jax.Array:
    """Window indices + gather live vector for one decode chunk, in one call.

    Replaces `capped_live_windows` + `prepare_capped_window_indices` + the
    gather's live-count arithmetic and the index relayouts for a chunk that
    is the whole (decode) bucket. Needs no kv_lens operand.

    Returns:
        rows: i32[W * num_tokens * topk_cap // 128 + FUSED_PREP_META_ROWS, 128]:
          rows [0, W * num_tokens * topk_cap // 128) are the same physical
          rows as `prepare_capped_window_indices` (window-major), the native
          gather's linear operand; the next row's lanes [0, 2 * NUM_LANES)
          are its live vector, at flat offset ``num_tokens * topk``
          (`dsa_gather_native_sc(live_vec_offset=num_tokens * topk)`).
    """
    num_tokens, topk = topk_indices.shape
    if num_tokens > FUSED_PREP_MAX_EXTENDED_TOKENS:
        raise ValueError(
            f"fused window prep serves <= {FUSED_PREP_MAX_EXTENDED_TOKENS} tokens, "
            f"got {num_tokens}"
        )
    if topk % topk_cap or topk_cap % 128:
        raise ValueError(
            f"topk_cap ({topk_cap}) must be a multiple of 128 dividing topk ({topk})"
        )
    num_windows = topk // topk_cap
    max_num_seqs = cu_q_lens.shape[0] - 1
    pages_per_seq = page_indices.shape[0] // max_num_seqs
    padded_pps = align_to(pages_per_seq, _GATHER_PAGE_CHUNK)
    page_table = page_indices.reshape(max_num_seqs, pages_per_seq)
    if padded_pps != pages_per_seq:
        page_table = jnp.pad(page_table, ((0, 0), (0, padded_pps - pages_per_seq)))
    tokens_per_seq = cu_q_lens[1:] - cu_q_lens[:-1]
    seq_ids_segment = jnp.repeat(
        jnp.arange(max_num_seqs), tokens_per_seq, total_repeat_length=num_tokens
    )
    windows = page_table[seq_ids_segment]  # i32[num_tokens, padded_pps]

    out_size = num_tokens * topk
    num_cores, num_subcores, _, occurrences_per_batch, num_batches = (
        native_sc_gather.live_vec_geometry(out_size, gather_atoms)
    )
    num_lanes = native_sc_gather.NUM_LANES
    if 2 * num_lanes > 128:
        raise ValueError(f"live vector ({2 * num_lanes}) must fit one 128-lane row")
    total_rows = num_windows * num_tokens * (topk_cap // 128) + FUSED_PREP_META_ROWS
    kernel = functools.partial(
        _capped_window_fused_kernel,
        topk_cap=topk_cap,
        page_size=page_size,
        pages_per_seq=pages_per_seq,
        total_num_pages=total_num_pages,
        kernel_batch_size=kernel_batch_size,
        occurrences_per_batch=occurrences_per_batch,
        num_batches=num_batches,
        num_owners=num_cores * num_subcores,
        num_lanes=num_lanes,
    )
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=[
                pl.BlockSpec((num_tokens, padded_pps), lambda i, te: (0, 0)),
                pl.BlockSpec((num_tokens, topk), lambda i, te: (0, 0)),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM((total_rows, 128), jnp.int32),
                pltpu.SemaphoreType.DMA((num_windows + 1,)),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct((total_rows, 128), jnp.int32),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            disable_bounds_checks=True,
        ),
        name="capped_window_indices_fused",
    )(
        jnp.reshape(token_end, (1,)).astype(jnp.int32),
        windows,
        topk_indices,
    )


def live_group_supported(
    chunk_size: int, kernel_batch_size: int, topk_cap: int
) -> bool:
    """Whether the live-group capped path (`prepare_capped_window_live`) serves
    a chunk: whole grid steps per chunk, a grid step's 64-slot atom block
    (`kernel_batch_size * 64` indices) is whole (8, 128) i32 tiles, and the
    window is whole 128-lane rows."""
    atom = GATHER_ATOM_ROWS
    tile = kernel_batch_size * atom
    return (
        chunk_size % kernel_batch_size == 0
        and tile % (8 * 128) == 0
        and topk_cap % 128 == 0
        and topk_cap % atom == 0
        and tile % topk_cap == 0
    )


def live_group_one_gather(
    num_tokens: int,
    topk_cap: int | None,
    chunk_size: int,
    small_chunk_tokens: int,
    small_chunk_batch_size: int | None,
    attention_kernel_batch_size: int = DEFAULT_ATTENTION_KERNEL_BATCH_SIZE,
) -> bool:
    """Whether a `mixed_live_gather` call of `num_tokens` tokens with
    `gather_and_attention_chunk_size=chunk_size` takes the live-group capped
    path in a single chunk: one SparseCore gather then serves the whole call,
    and it can carry the call's `kv_write`."""
    eff_prep_max = fused_prep_max_tokens(small_chunk_tokens)
    if topk_cap is None or not eff_prep_max < num_tokens <= chunk_size:
        return False
    _, batch = _chunk_kernel_batch_size(
        num_tokens,
        attention_kernel_batch_size,
        small_chunk_tokens,
        small_chunk_batch_size,
    )
    return live_group_supported(num_tokens, batch, topk_cap)


def live_group_table(
    kv_lens: jax.Array,  # i32[num_tokens]
    token_end: jax.Array,  # i32[]
    *,
    chunk_size: int,
    kernel_batch_size: int,
    topk_cap: int,
    num_windows: int,
) -> tuple[jax.Array, jax.Array]:
    """Per grid step (`kernel_batch_size` tokens, "group") live atoms of window 0.

    Group g's live atoms A(g) = cdiv(max kv_len in g, 64), clipped to the
    window's atoms, and 0 for groups the attention grid never reaches. Its
    atom blocks a < A(g) sit at block `off(g) + a` of its chunk's window 0
    (`off` = exclusive running sum of A within the chunk), the layout
    `prepare_capped_window_live` writes.

    Returns:
      tab: i32[2 * G]: A at [0, G), off at [G, 2G) (G = num_tokens / bz).
      num_live: i32[num_chunks], the chunk gather's live-index bound: its
        live atom blocks (`sum A * bz * 64`) when no gridded token overflows
        window 0, else every window up to the last live one, exactly as the
        token-major path bounds it.
    """
    num_tokens = kv_lens.shape[0]
    bz = kernel_batch_size
    atom = GATHER_ATOM_ROWS
    atoms_w = topk_cap // atom
    num_groups = num_tokens // bz
    num_chunks = num_tokens // chunk_size
    gpc = chunk_size // bz
    group_start = np.arange(num_groups, dtype=np.int32) * bz
    gridded = group_start < token_end
    kv_max = jnp.max(kv_lens.reshape(num_groups, bz), axis=1)
    live_atoms = jnp.where(
        gridded, jnp.minimum((kv_max + atom - 1) // atom, atoms_w), 0
    ).astype(jnp.int32)
    per_chunk = live_atoms.reshape(num_chunks, gpc)
    off = (jnp.cumsum(per_chunk, axis=1) - per_chunk).reshape(num_groups)
    live_blocks = jnp.sum(per_chunk, axis=1)
    # Windows per chunk (gridded tokens only), as `capped_live_windows`.
    chunk_start = np.arange(num_chunks, dtype=np.int32) * chunk_size
    valid_rows = jnp.clip(token_end - chunk_start, 0, chunk_size)
    grid_rows = (valid_rows + bz - 1) // bz * bz
    local = np.arange(num_tokens, dtype=np.int32).reshape(num_chunks, chunk_size)
    local = local % chunk_size
    token_windows = jnp.where(
        local < grid_rows[:, None],
        (jnp.maximum(kv_lens.reshape(num_chunks, chunk_size), 1) + topk_cap - 1)
        // topk_cap,
        1,
    )
    chunk_windows = jnp.clip(jnp.max(token_windows, axis=1), 1, num_windows)
    num_live = jnp.where(
        chunk_windows == 1,
        live_blocks * (bz * atom),
        (chunk_windows - 1) * chunk_size * topk_cap + grid_rows * topk_cap,
    ).astype(jnp.int32)
    tab = jnp.concatenate([live_atoms, off.astype(jnp.int32)])
    return tab, num_live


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


# `body_levers` the live-group body accepts (`TPU_DCP_MLA_MIXED_BODY`).
# In-kernel q rope (TPU_MLA_DECODE_PROLOGUE): the raw q head is nope 192 |
# rope 64 = 256 lanes; lanes 128:256 (one vreg column) hold q_pe at 64:128.
Q_ROPE_DIM = 64
Q_ROPE_HEAD_DIM = 256
# Test-only faults for the in-kernel q rope / kernel-owned lse.
PROLOGUE_FAULTS = (
    None,
    "skip_q_rope",
    "rope_swap",
    "rope_f32",
    "skip_lse_fill",
    # `row_widths`: attend one width below what the batch needs (test-only).
    "row_width_undersize",
)


def rope_q_block(x: jax.Array, tab: jax.Array, fault: str | None = None) -> jax.Array:
    """NeoX rope of the q_pe lanes of one raw head block, as `[q_pe | 0]`.

    `x` is `[heads, 128]` = lanes 128:256 of the raw q head (q_nope[128:192]
    at lanes 0:64, q_pe at 64:128), `tab` f32 `[2, 128]` = (C, S) with
    C[64:128] = [cos, cos] and S[64:128] = [-sin, sin]. Returns `[heads, 128]`
    in x's dtype: the roped q_pe in lanes 0:64 and zeros in 64:128 -- exactly
    `pad(concat(o1, o2))` with o1 = x1*cos - x2*sin, o2 = x2*cos + x1*sin.
    XLA on TPU evaluates that bf16 expression op by op -- each product is
    rounded to bf16 before the add (measured: 0 of 131k elements differ, vs
    32 % for a single rounding of the f32 sum) -- so the kernel does the same.
    """
    xf = x.astype(jnp.float32)
    lane = lax.broadcasted_iota(jnp.int32, xf.shape, 1)
    # rot(x)[64:96] = x2 = x[96:128] (roll by 96 == by -32);
    # rot(x)[96:128] = x1 = x[64:96] (roll by 32).
    lo, hi = (32, 96) if fault == "rope_swap" else (96, 32)
    rot = jnp.where(lane < 96, pltpu.roll(xf, lo, 1), pltpu.roll(xf, hi, 1))
    c = tab[0:1, :]
    s = tab[1:2, :]
    if fault == "skip_q_rope":
        r = xf
    elif fault == "rope_f32":
        # Positive control: one rounding of the f32 sum (excess precision).
        r = xf * c + rot * s
    else:
        # Each product rounded to x's dtype, then the add (rounded below).
        a = (xf * c).astype(x.dtype).astype(jnp.float32)
        b = (rot * s).astype(x.dtype).astype(jnp.float32)
        r = a + b
    r = pltpu.roll(r, 64, 1)
    return jnp.where(lane < 64, r, 0.0).astype(x.dtype)


MIXED_BODY_LEVERS = (
    "tr",
    "zu",
    "pv512",
    "noinf",
    "pbf16",
    # Stage-A levers (TPU_DCP_MLA_MIXED_KERNEL_V2), documented at
    # `_attention_kernel`.
    "fxskip",
    "q128",
    "pair",
    "xqk",
)
# The exact (bitwise) default set for TPU_DCP_MLA_MIXED_BODY=1.
MIXED_BODY_DEFAULT = ("tr", "zu", "pv512", "noinf")
# Decode body levers (`decode_body_levers`, TPU_MLA_DECODE_BODY_LEVERS): the
# bitwise mixed-body levers on the decode (row-widths) body, plus "nofill" --
# with the kernel-owned lse on a bucket one grid step covers whole (tokens <=
# batch size, no send layout), the step's own lse store defines every row, so
# the sentinel fill DMA (and its wait) runs only when there is no work.
DECODE_BODY_LEVERS = (
    "tr",
    "zu",
    "pv512",
    "noinf",
    "pair",
    "fxskip",
    "q128",
    "nofill",
    # "quad": all of a step's tokens in one stacked [bz * heads, w] softmax
    # (row max / exp / sum per row, exactly as per token), their unpacked KV
    # staged in VMEM for the PVs that follow (one group per grid step).
    "quad",
    # "lrows": each token's KV fetch moves only its live rows (kv_len rounded
    # up to 32, at least 32, at most the step's width) instead of the step's
    # width; the rows past kv_len are zeroed and masked either way.
    "lrows",
    # "step8": the attention grid walks DECODE_STEP8_TOKENS tokens per step
    # (largest divisor of the chunk) while the window prep and the SparseCore
    # gather keep the small-chunk batch: fewer, larger grid steps, and the
    # gather still writes only the real tokens' batches. A step that runs past
    # the real tokens reads unwritten tiles for the padding tokens, whose
    # kv_len is 0 -- every key is zeroed and masked, so they attend nothing.
    # "step16" / "step32": the same with 16 / 32 tokens per step, so buckets
    # of up to that many tokens are one grid step (the fused exchange's
    # condition) at the cost of one step's KV, q and stacked-softmax buffers
    # sized for that many tokens.
    "step8",
    "step16",
    "step32",
)
DECODE_STEP8_TOKENS = 8
DECODE_STEP_LEVERS = {"step8": 8, "step16": 16, "step32": 32}


def decode_step_tokens(levers: tuple[str, ...]) -> int:
    """Tokens per attention grid step of the decode lever among `levers`
    ("step8" / "step16" / "step32"); 0 without one."""
    steps = [DECODE_STEP_LEVERS[v] for v in levers if v in DECODE_STEP_LEVERS]
    if len(steps) > 1:
        raise ValueError(f"decode_body_levers: one step lever at most, got {levers}")
    return steps[0] if steps else 0


# The measured set (decode probes 02 / 04 / 05): "step8" runs 8 tokens per
# attention grid step and "quad" stacks them in one softmax; "nofill" and
# "q128" measured no gain.
DECODE_BODY_DEFAULT = ("tr", "zu", "pv512", "noinf", "quad", "fxskip", "lrows", "step8")
# The stage-A levers TPU_DCP_MLA_MIXED_KERNEL_V2=1 adds to the body levers.
# "q128" is not among them: at 32 q heads it slowed the capped-overflow
# fix-up path by ~5 % for a null gain on the body (t4-mla-mixed probe 05).
MIXED_KERNEL_V2_LEVERS = ("fxskip", "pair")
# The bitwise body levers the uncapped non-DCP body takes (`plain_body_levers`):
# no capped fix-up ("fxskip"), no in-kernel q rope ("q128"), and no "pair",
# which measured no gain on top of these at the 4096-token prefill bucket.
PLAIN_BODY_LEVERS = ("tr", "zu", "pv512", "noinf")
PLAIN_BODY_DEFAULT = PLAIN_BODY_LEVERS
# Buckets up to this many tokens keep the plain live body: at 64 tokens the
# levers measured within noise to +2.5 % (partly filled bucket).
MIXED_BODY_MAX_SKIP_TOKENS = 64
# `mixed_body_small_levers` (TPU_DCP_MLA_MIXED_BODY_SMALL): the live body's
# levers on those buckets instead (the 64-token decode bucket). The bitwise
# set measured on the full 64-token bucket: the fp8 kv_len mask replaced by
# per-row zeroing on the NOPE words, the byte-transpose unpack, a NOPE-only
# PV, no forced MXU/VPU dependency and the fix-up only on overflowing steps.
MIXED_BODY_SMALL_DEFAULT = ("tr", "zu", "pv512", "noinf", "fxskip")

# TPU_DCP_MLA_SEND_LAYOUT: the decode kernel writes the DCP merge's packed
# real-rows all-to-all send buffer itself. Each of the `world` destination
# blocks is `SEND_PAD_ROWS + T * L` rows of `V` int16 words (`L = heads //
# world`): rows `[0, SEND_PAD_ROWS - 1)` are never sent, row
# `SEND_PAD_ROWS - 1` is the destination's lse word row (hi halves of its
# `T * L` lse bit patterns, then the lo halves, then zeros -- exactly the
# packed merge's lse row) and row `SEND_PAD_ROWS + t * L + l` is head
# `d * L + l` of token t. The pad is one 16-bit sublane tile, so every grid
# step's partial rows start on a tile and the lse row sits just ahead of them:
# the exchange sends one contiguous range `[SEND_PAD_ROWS - 1, SEND_PAD_ROWS +
# n_real * L)` per destination.
SEND_PAD_ROWS = 16
# Test-only faults for the send layout (positive controls).
SEND_FAULTS = (None, "send_dest_rotate", "send_lse_lo_skip")

# TPU_MLA_FUSED_SMALL_A2A (`send_exchange`, send layout on a one-step grid):
# the kernel also runs the DCP exchange `small_all_to_all` would run on its
# send buffer. It signals the barrier to every peer at entry, builds each
# destination's block in a VMEM slab of `SEND_SLAB_ROW0 + T * L` rows (row
# `SEND_SLAB_ROW0 - 1` the lse word row, then the partial rows) and pushes
# slab d once into rows `[me * block + SEND_SLAB_ROW0, (me + 1) * block)` of
# rank d's output, which is therefore the receive buffer `[W * block, V]`
# (block = SEND_PAD_ROWS + T * L) bit for bit as small_all_to_all leaves it
# (row0 = SEND_SLAB_ROW0); rows before that in each block stay unwritten.
# The slab starts on a VMEM tile, so no unaligned VMEM slice is DMA'd.
SEND_SLAB_ROW0 = SEND_PAD_ROWS // 2
# Barrier semaphore group, distinct from the fused MoE kernels (0), the
# small all-reduces (5), reduce-scatter (7), all-gather (9), all-to-all (11).
SEND_EXCHANGE_COLLECTIVE_ID = 13
# Scoped VMEM of the fused-exchange call (one decode grid step: a few MiB of
# KV / q / slab buffers). The default limit reserves all of VMEM for the call,
# so XLA can neither keep the receive buffer in VMEM for the unpack nor run
# its prefetch copies under the call -- the cover the separate all-to-all
# call used to give them (served mirror: +4.8 us per layer of exposed glue).
SEND_EXCHANGE_VMEM_LIMIT_BYTES = 16 * 1024 * 1024
# ... and its array operands are pinned to HBM: with VMEM no longer all
# reserved, XLA would otherwise stage the gathered KV (the call's largest
# inputs, which the kernel DMAs itself) into VMEM with exposed copies right
# before the call (served mirror: +3.5 us per layer at T = 4, more at T = 8).
# Which operands are pinned is a per-bucket choice (`send_exchange[3]`): all,
# none, or these roles -- "kv" (the gathered KV / live views), "q", "q_pe",
# "tab" (the q rope table), "recv" (the aliased receive-buffer input).
SEND_EXCHANGE_PIN_ROLES = ("kv", "q", "q_pe", "tab", "recv")
# Test-only: positive controls (misrouted / dropped peer block) and timing-
# only removal arms (the round replaced by local copies; the barrier waited
# at entry instead of after the body) of the fused exchange.
SEND_EXCHANGE_FAULTS = (
    "send_peer_misorder",
    "send_peer_drop",
    "send_xchg_rm_round",
    "send_xchg_entry_wait",
    # Merge mode only: the merge's w_lo sum dropped (a ~2^-9 relative error).
    "send_merge_lo_skip",
)
# TPU_MLA_FUSED_SMALL_A2A_MERGE (`send_exchange[4]`): peers push their slabs
# into a VMEM receive scratch [W, SEND_SLAB_ROW0 + T * L, V] int16 of this
# rank (remote VMEM destination, not HBM) and the kernel merges the W
# partials itself -- the unpack and torch's `_merge_received`, term by term --
# into the second output, int16 [T * L, V] (the bf16 merge's words). The
# real-token count rides the bounds prefetch after (rank, lane).
#
# TPU_MLA_FUSED_XCHG_MAX_TOKENS (merge mode on a grid of several steps): the
# body and the bo tile are the send layout's, step by step. Each step pushes
# its bo slot's slab j into rows `SEND_PAD_ROWS + step * bsz * L` of slot `me`
# of rank j's receive scratch [W, SEND_PAD_ROWS + T * L, V] (the send block's
# layout) right after its body; the last step pushes the head rows (lse word
# row last) and only then waits for the arrivals, so earlier steps' transfers
# run under later steps' bodies. The merge is the small all-to-all's merge
# mode (`small_all_to_all.merge_weights` / `merge_chunk`) with the senders
# and the chunks in loops.


def send_layout_lanes(
    num_tokens: int, num_heads: int, world: int, vdim: int | None = None
) -> int:
    """Lane width of the in-kernel lse word build (power-of-two multiple of
    128): single-row `[hi, lo]` when `2 * T * L <= V`, else full-f32 words at
    `[0, T * L)` split across `SEND_PAD_ROWS - 2` (`lo`) and `SEND_PAD_ROWS - 1`
    (`hi`)."""
    rows = num_tokens * (num_heads // world)
    if vdim is not None and 2 * rows > vdim:
        need = max(rows, num_heads)
    else:
        need = max(2 * rows, rows + num_heads)
    n = align_to(max(need, 128), 128)
    return 1 << (n - 1).bit_length()


def send_layout_supported(
    num_tokens: int, num_heads: int, world: int, vdim: int, batch_size: int
) -> bool:
    """Whether the kernel can write the send buffer for this geometry: at least
    one token, one or two lse word rows per destination (`T * L <= V`), a
    power-of-two `L`, and grid steps whose `batch_size * L` partial rows fill
    whole 16-row tiles."""
    if num_tokens <= 0 or world < 2 or num_heads % world or vdim % 128:
        return False
    per = num_heads // world
    rows = num_tokens * per
    lanes = send_layout_lanes(num_tokens, num_heads, world, vdim)
    return (
        per & (per - 1) == 0
        and rows % small_all_to_all.MERGE_CHUNK_ROWS == 0
        and lanes & (lanes - 1) == 0
        and rows <= vdim
        and lanes <= vdim
        # The word build's strided roll shifts sublane d by d*L < a vreg.
        and (world - 1) * per < 128
        and num_tokens % batch_size == 0
        and (batch_size * per) % SEND_PAD_ROWS == 0
    )


def send_layout_shape(
    num_tokens: int, num_heads: int, world: int, vdim: int
) -> tuple[int, int, int]:
    """Shape of one rank's int16 send buffer."""
    return (world, SEND_PAD_ROWS + num_tokens * (num_heads // world), vdim)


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
    is_dcp_mode: bool = False,
    split_q: bool = False,
    lse_lane_dense: bool = False,
    lse_mask_empty: bool = False,
    group_tab_ref=None,
    live_widths: tuple[int, ...] = (),
    body_levers: tuple[str, ...] = (),
    q_rope: bool = False,
    lse_fill: bool = False,
    fault: str | None = None,
    row_widths: tuple[int, ...] = (),
    send_world: int = 0,
    out_row_offset: int = 0,
    out_in: bool = False,
    send_exchange: tuple | None = None,
    recv_in: bool = False,
    turboquant: bool = False,
    turboquant_pipeline: bool = False,
    turboquant_fuse_qk: bool = False,
    window_runs_ref=None,
    window_pieces_ref=None,
    window_cache_hbm_ref=None,
    window_vmem_ref=None,
    window_sems=None,
):
    rope_scale = k_scale
    _, nope_tokens_per_row = _nope_words_and_packing(
        turboquant=turboquant, sparsecore_layout=sparsecore_layout
    )
    if turboquant:
        k_scale = 1.0
    # Fused exchange (`send_exchange` = (axis, lane_axis or None), with the
    # send layout on a one-step grid; TPU_MLA_FUSED_SMALL_A2A, see
    # SEND_SLAB_ROW0): the bo tile is per-destination slabs [W, SEND_SLAB_ROW0
    # + bsz * L, o_dim] (partials from row SEND_SLAB_ROW0, the lse word row
    # just ahead), the second output is the receive buffer [W * block, o_dim]
    # and `start_end_seq_idx_ref` carries (rank, lane) at [2], [3]. With
    # `recv_in` an extra input (the lse input's slot) is aliased with it.
    #
    # Merge pieces (`out_row_offset` / `out_in`; TPU_DCP_MLA_MERGE_PIECES):
    # the output and lse are one merge piece's rows, not every token's -- row
    # r of them is query row `out_row_offset + r`. Without `out_in` neither
    # aliases q (the piece's first call); with it, an extra aliased input after
    # the lse input carries the piece's earlier rows forward. Only the stores
    # move; every value is computed exactly as before.
    #
    # Row widths (`row_widths`, TPU_MLA_DECODE_ROW_WIDTHS; not live-group):
    # ascending static row counts (multiples of 128 below bkv_sz). A grid step
    # whose tokens all have kv_len <= w fetches only the first w rows of each
    # gathered tile and runs its body on them -- unpack, zero, QK, mask,
    # softmax and PV -- instead of all bkv_sz. Rows past kv_len are zeroed and
    # masked either way, so every result is the same bit for bit (the dropped
    # rows only ever add exact zeros). The width is chosen from the scalar
    # kv_lens, identically for a batch's fetch, wait and body.
    #
    # In-kernel q rope (`q_rope`, split-q only; TPU_MLA_DECODE_PROLOGUE):
    # `q_pe_hbm_ref` is the raw (un-roped) q head view `[tokens, heads, 256]`
    # (nope 192 | rope 64) and a second input `tab_hbm_ref` f32[tokens, 2, 128]
    # holds per-token C = [cos, cos, cos, cos], S = [-sin, sin, -sin, sin]
    # (each with its own VMEM double buffer, the scratch ref before q_pe's).
    # `load_bq` takes lanes 128:256 of each head (q_nope[128:192] | q_pe),
    # rotates the NeoX halves of q_pe with lane rolls, forms x*C + rot(x)*S
    # in f32 (bf16 products are exact there; one add, one RNE rounding) and
    # rolls the result down into the `[q_pe | 0]` block the caller's rope +
    # concat + pad used to build.
    #
    # Kernel-owned lse (`lse_fill`, lane-dense only): there is no aliased lse
    # input; grid step 0 DMAs the sentinel over every row of the output
    # (`fill_ref` / `fill_sem`, after the capped fix-up scratch) and waits for
    # it before its own first lse store. The grid is never empty (the caller
    # rounds it up to one step); a step past the live rows does nothing else.
    #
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
    # Empty-row lse (`lse_mask_empty`): a token whose kv_len is 0 (this DCP
    # rank owns none of its top-k) attends nothing -- every key is zeroed and
    # masked, so its output is 0 -- and its lse is written as -inf, the
    # weight-0 value the cross-rank merge expects.
    #
    # Capped mode (`capped_windows` = W set, SparseCore layout only): the
    # gathered buffers hold W windows of `bkv_sz` rows per token, window-major
    # (`[W * chunk, bkv_sz, ...]`), and the pipelined body attends window 0
    # exactly like the uncapped path. Tokens with more than `bkv_sz` live rows
    # are recomputed over all their windows by an online-softmax fix-up with
    # double-buffered window DMAs (two-slot scratch trails the usual scratch).
    # Body lever "pair" (see below): its unpacked-KV ring is the last scratch
    # ref, after every other one.
    #
    # Window direct (`window_runs_ref` given; uncapped non-DCP SparseCore
    # path, TPU_PREFILL_GATHER_WINDOW_DIRECT): the first grid step copies the
    # chunk's window (`window_pieces_ref`, the gather's meta row: each 64-row
    # piece's first row of `window_cache_hbm_ref`, the nope cache as rows)
    # into `window_vmem_ref`. A token's nope tile then takes slots [0, r)
    # from the gathered buffer and its run slots [r, topk) from window rows
    # [w, w + topk - r) (`window_run_descriptors`): the same cache rows.
    xchg_merge = bool(
        send_exchange is not None and len(send_exchange) > 4 and send_exchange[4]
    )
    recv_v_ref = None
    # Fused exchange over several grid steps (see SEND_SLAB_ROW0): merge mode
    # on a bucket the grid walks in more than one step.
    xchg_steps = send_exchange is not None and batch_size < q_hbm_ref.shape[0]
    assert not xchg_steps or xchg_merge, "a multi-step exchange merges in the kernel"
    merge_w_ref = None
    merge_out_ref = None
    if xchg_steps:
        # The merge weights f32 [128, 128], the merged rows' words [T * L,
        # o_dim] and the receive scratch [W, SEND_PAD_ROWS + T * L, o_dim].
        merge_w_ref, merge_out_ref, recv_v_ref = refs[-3:]
        refs = refs[:-3]
    elif xchg_merge:
        # [W, SEND_SLAB_ROW0 + T * L, o_dim] int16: the last scratch ref.
        recv_v_ref = refs[-1]
        refs = refs[:-1]
    kv_stage_ref = None
    if "pair" in body_levers or "quad" in body_levers:
        assert "xqk" not in body_levers
        # [2, 2, bkv_sz, head_dim] unpacked KV ring ("quad": [1, bsz, ...])
        kv_stage_ref = refs[-1]
        refs = refs[:-1]
    bq_stage_ref = None
    if q_hbm_ref.ndim == 2:
        bq_stage_ref = refs[-1]  # [bsz, num_q_heads, o_dim]
        refs = refs[:-1]
    q_pe_hbm_ref = None
    bq_pe_x2_ref = None
    bq_pe_stage_ref = None
    tab_hbm_ref = None
    bq_tab_x2_ref = None
    if split_q:
        q_pe_hbm_ref = refs[0]  # [max_num_tokens, num_q_heads, rope_dim] or flat 2D
        if q_pe_hbm_ref.ndim == 2:
            bq_pe_stage_ref = refs[-1]  # [bsz, num_q_heads, 128]
            bq_pe_x2_ref = refs[-2]  # [2, bsz, num_q_heads * (128 or 256)]
            refs = refs[1:-2]
        else:
            bq_pe_x2_ref = refs[-1]  # [2, bsz, num_q_heads, rope_dim]
            refs = refs[1:-1]
        if q_rope:
            tab_hbm_ref = refs[0]  # f32[max_num_tokens, 2, 128]
            bq_tab_x2_ref = refs[-1]  # f32[2, bsz, 2, 128]
            refs = refs[1:-1]
    assert not q_rope or split_q
    # Send layout (`send_world` = W > 0, with `lse_fill`; TPU_DCP_MLA_SEND_LAYOUT,
    # see SEND_PAD_ROWS): the second output is the DCP merge's int16 send
    # buffer [W, SEND_PAD_ROWS + tokens * L, o_dim] instead of the lse, and q's
    # aliased output is not written. Each token's [heads, o_dim] output goes,
    # as int16 words, into the bo tile [W, bsz * L, o_dim] at rows
    # `batch_idx * L` of every destination slab, and the tile is DMA'd to
    # rows `SEND_PAD_ROWS + batch_start * L` (a whole number of 16-row tiles).
    # Each token's lse is stored as a block-reversed row (head d*L+l at lane
    # (W-1-d)*L + l) into `fill_ref` [tokens // bsz, bsz, N] (sentinel first,
    # no lse DMA). The last grid step turns those rows into every
    # destination's lse word row -- one stride-L lane roll per token puts
    # head d*L+l of token t at lane t*L + l of sublane d -- and DMAs the first
    # SEND_PAD_ROWS rows of every block from `send_wbuf`.
    send = send_world > 0
    xchg = send_exchange is not None
    assert not xchg or send
    assert not recv_in or xchg
    fill_ref = None
    fill_sem = None
    send_wbuf = None
    xchg_sems = None
    if lse_fill:
        assert return_lse and lse_lane_dense
        if send and xchg_steps:
            # Multi-step exchange: the send layout's word buffer and the
            # (send, recv) DMA semaphores of the head rows.
            fill_ref, send_wbuf, xchg_sems, fill_sem = refs[-4:]
            refs = refs[:-4]
        elif send and xchg:
            # Fused exchange: the slabs are the bo tile; DMA sems (send,
            # recv, local) take the word buffer's slot.
            fill_ref, xchg_sems, fill_sem = refs[-3], refs[-2], refs[-1]
            refs = refs[:-3]
        elif send:
            fill_ref, send_wbuf, fill_sem = refs[-3], refs[-2], refs[-1]
            refs = refs[:-3]
        else:
            fill_ref, fill_sem = refs[-2], refs[-1]
            refs = refs[:-2]
    assert not send or (lse_fill and split_q and not preserve_suffix)
    # Live-group mode (`group_tab_ref` given; capped only): window 0 of the
    # gathered buffers is in live-group order (`prepare_capped_window_live`)
    # and arrives also as atom-block views (the two inputs after q_pe). Grid
    # step g fetches only its A(g) live 64-row atom blocks, one DMA per
    # (block, cache) for all its tokens; the rest of each token's VMEM tile
    # is stale and is zeroed / masked exactly like the `-1` tail.
    live_nope_hbm_ref = None
    live_rope_hbm_ref = None
    if group_tab_ref is not None:
        assert capped_windows is not None
        live_nope_hbm_ref = refs[0]  # [blocks, bsz, 64, 128]
        live_rope_hbm_ref = refs[1]  # [blocks, bsz, 16, 128]
        refs = refs[2:]
    # Live widths (`live_widths`, live-group mode only): ascending static row
    # counts (multiples of 128 below bkv_sz). A grid step whose live rows
    # (A(g) * 64) fit width w runs its whole 16-token body on the first w rows
    # of each tile -- unpack, zero, QK, mask, softmax and PV -- instead of all
    # bkv_sz; rows past a token's kv_len are zero / masked either way, so the
    # result is the same. Steps wider than every width run the full body.
    assert not live_widths or group_tab_ref is not None
    assert not row_widths or group_tab_ref is None
    # Body levers (`body_levers`, live-group mode, the row-widths body and the
    # uncapped non-DCP body; `MIXED_BODY_LEVERS`):
    #   "tr"     unpack the NOPE words with four stride-4 row loads and a 4x4
    #            byte transpose on 32-bit words, then a native bitcast to fp8,
    #            instead of the u8 reshape relayout (same bytes, same layout).
    #   "zu"     zero keys past kv_len on the 32-bit NOPE words (per row) only;
    #            ROPE rows past kv_len are left as gathered -- they reach only
    #            QK scores that the kv_len mask replaces, while PV reads NOPE.
    #   "pv512"  PV contracts against the NOPE columns only (the output keeps
    #            just those), instead of all head_dim columns.
    #   "noinf"  drop the artificial prev_out -> q dependency.
    #   "pbf16"  feed P to the PV matmul as q's dtype (not bit-exact).
    #   "fxskip" run the capped overflow fix-up only on a grid step where some
    #            token's kv_len exceeds bkv_sz (one scalar max over the step's
    #            kv_lens); the fix-up is a no-op for every other step.
    #   "q128"   (with in-kernel q rope) DMA only lanes 128:256 of the raw q
    #            head -- the only lanes `load_bq` reads -- into a 128-lane
    #            q_pe buffer.
    #   "pair"   two tokens per softmax: their QK scores stacked into one
    #            [2 * heads, w] tile (row max / exp / sum per row, exactly as
    #            per token), each token's unpacked KV tile staged in a VMEM
    #            ring (`kv_stage`, the last scratch ref) and read back by the
    #            pair's PV, which runs after the next pair's softmax.
    #   "xqk"    transposed scores: s^T = kv . q^T [w, heads], softmax over
    #            sublanes, PV with a transposed-LHS contraction; the lse
    #            arrives lane-dense (not bit-exact: reduction order).
    # Every stage-A lever except "xqk" is bitwise-identical.
    assert (
        not body_levers
        or group_tab_ref is not None
        or row_widths
        or (sparsecore_layout and capped_windows is None and not is_dcp_mode)
    )
    assert set(body_levers) <= set(MIXED_BODY_LEVERS) | {
        "nofill",
        "quad",
        "lrows",
        *DECODE_STEP_LEVERS,
    }, body_levers
    assert not ("quad" in body_levers and "pair" in body_levers)
    q128 = "q128" in body_levers
    assert not q128 or q_rope
    fix_refs = None
    if capped_windows is not None:
        assert sparsecore_layout
        fix_refs = refs[-6:]
        refs = refs[:-6]
    if lse_fill and not recv_in:
        # No aliased lse input: the kernel defines every row itself.
        refs = (cast(Any, None), *refs)
    if out_in:
        # The piece's carried output (aliased with o_hbm_ref; never read).
        assert return_lse and not lse_fill
        refs = (refs[0], *refs[2:])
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

    assert o_hbm_ref is not None
    if q_hbm_ref.ndim == 2:
        num_tokens = q_hbm_ref.shape[0]
        _, num_q_heads, head_dim = o_hbm_ref.shape
        assert q_hbm_ref.shape[1] == num_q_heads * head_dim
    else:
        assert q_hbm_ref.shape[1:] == o_hbm_ref.shape[1:]
        num_tokens, num_q_heads, head_dim = q_hbm_ref.shape
    # "nofill" (decode levers): the one grid step stores every row's lse.
    nofill = (
        "nofill" in body_levers and lse_fill and not send and num_tokens <= batch_size
    )
    # Width of the stored output (q_nope's in split-q mode, else head_dim).
    o_dim = head_dim
    if split_q:
        assert q_pe_hbm_ref is not None
        pe_dim = Q_ROPE_DIM if q_rope else q_pe_hbm_ref.shape[-1]
        head_dim = align_to(head_dim + pe_dim, 128)
    # A 128-lane q_pe with the in-kernel rope is the tail of each raw head
    # (lanes 128:256), handed over already narrowed: read as "q128" reads.
    pe_narrow = (
        bool(q_rope)
        and q_pe_hbm_ref is not None
        and q_pe_hbm_ref.ndim == 3
        and q_pe_hbm_ref.shape[-1] == 128
    )
    nope_dim = kv_cache_utils.WORD_BYTES * kv_cache_utils.TILE_LANE_BYTES
    assert kv_lens_ref.shape[0] == num_tokens
    bkv_sz = (
        cache_kv_nope_hbm_ref.shape[1] * nope_tokens_per_row
        if sparsecore_layout
        else cache_kv_nope_hbm_ref.shape[1] // kv_cache_utils.WORD_BYTES
    )
    # Gathered keys per rope row: four padded quads, or eight in the packed
    # gather output (TPU_SPARSE_MLA_GATHER_PACKED_ROPE; live groups, or the
    # uncapped non-DCP path, whose whole-tile fetch is layout-agnostic).
    rope_keys_per_row = (
        bkv_sz // cache_kv_rope_hbm_ref.shape[1]
        if sparsecore_layout
        else native_sc_gather.ROPE_PACKING
    )
    packed_rope_rows = rope_keys_per_row == 2 * native_sc_gather.ROPE_PACKING
    assert rope_keys_per_row == native_sc_gather.ROPE_PACKING or (
        packed_rope_rows
        and (
            group_tab_ref is not None
            or (capped_windows is None and not is_dcp_mode and not row_widths)
        )
    ), (rope_keys_per_row, group_tab_ref, capped_windows, is_dcp_mode)

    q_dtype = q_hbm_ref.dtype
    q_packing = get_dtype_packing(q_dtype)
    # Validate against the KV dtype.
    assert o_hbm_ref.dtype == q_dtype

    assert head_dim % 128 == 0
    assert num_q_heads % q_packing == 0
    # Send-layout geometry: rows per destination and lse lane width, read only
    # with `send`.
    send_per = send_rows = send_lanes = 0
    if send:
        assert send_layout_supported(
            num_tokens, num_q_heads, send_world, o_dim, batch_size
        ), (num_tokens, num_q_heads, send_world, o_dim, batch_size)
        send_per = num_q_heads // send_world
        send_rows = num_tokens * send_per
        send_lanes = send_layout_lanes(num_tokens, num_q_heads, send_world, o_dim)
    # First partial row of a destination's slab in the bo tile.
    slab_row0 = SEND_SLAB_ROW0 if xchg and not xchg_steps else 0
    if xchg:
        assert not preserve_suffix and (batch_size == num_tokens or xchg_steps), (
            "the fused exchange runs on a one-step grid or merges in the kernel"
        )
        assert send, "the fused exchange needs the send layout"
        assert bo_x2_ref is not None and lse_hbm_ref is not None
        xchg_axis, xchg_lane_axis = send_exchange[:2]
        # Rows each destination receives from row SEND_SLAB_ROW0 of its block.
        xchg_rows = SEND_SLAB_ROW0 + send_rows
        xchg_block = SEND_PAD_ROWS + send_rows
        if xchg_steps:
            assert bo_x2_ref.shape[2] == batch_size * send_per, bo_x2_ref.shape
            assert recv_v_ref is not None
            assert recv_v_ref.shape == (send_world, xchg_block, o_dim), recv_v_ref.shape
        else:
            assert bo_x2_ref.shape[2] == xchg_rows, bo_x2_ref.shape
        if xchg_merge:
            assert recv_v_ref is not None
            assert xchg_steps or recv_v_ref.shape == (send_world, xchg_rows, o_dim), (
                recv_v_ref.shape
            )
            assert lse_hbm_ref.shape == (send_rows, o_dim), lse_hbm_ref.shape
            assert lse_hbm_ref.dtype == jnp.int16 and send_rows % 16 == 0
        else:
            assert lse_hbm_ref.shape == (send_world * xchg_block, o_dim), (
                lse_hbm_ref.shape
            )

    start_seq_idx = start_end_seq_idx_ref[0]
    end_seq_idx = start_end_seq_idx_ref[1]
    if preserve_suffix:
        prefix_end = start_end_seq_idx_ref[2]

    batch_start_seq_idx = start_seq_idx + pl.program_id(0) * batch_size
    batch_end_seq_idx = batch_start_seq_idx + batch_size - 1

    def get_batch_max_kv_len(seq_idx_start):
        max_kv = jnp.int32(0)
        for b in range(batch_size):
            max_kv = jnp.maximum(max_kv, kv_lens_ref[seq_idx_start + b])
        return max_kv

    # DCP slice rungs: shared by the fetch and compute ladders so a compute rung
    # never reads VMEM rows its fetch rung did not fill.
    kv_rungs = [bkv_sz]
    for div in (8, 4, 2):
        if bkv_sz % div == 0 and bkv_sz // div >= 64 and (bkv_sz // div) % 64 == 0:
            kv_rungs = [bkv_sz // div * k for k in (1, 2, 4, 8) if k <= div]
            break

    def attention_step1_qk_softmax(
        q,  # [num_q_heads, head_dim]
        kv,  # [slice_sz, head_dim] <- Correspond to data from bkv_*_x2_ref
        kv_len,  # i32[] number of valid (non "-1") top-k rows in kv
    ):
        assert len(q.shape) == 2
        assert len(kv.shape) == 2
        assert q.shape[0] % num_q_heads == 0
        assert q.shape[1] == head_dim
        assert kv.shape[1] == head_dim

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
        levers=(),
    ):
        if "pv512" in levers and split_q:
            kv = kv[:, :o_dim]
        if "pbf16" in levers:
            p = p.astype(q_dtype)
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

    def _fetch_live_rows(seq_idx_start, bkv_sem_idx, rows, *, wait=False):
        sem_nope = sems.at[0, bkv_sem_idx]
        sem_rope = sems.at[3, bkv_sem_idx]
        bkv_nope_vmem_ref = bkv_nope_x2_ref.at[bkv_sem_idx, :]
        bkv_rope_vmem_ref = bkv_rope_x2_ref.at[bkv_sem_idx, :]
        # "lrows": token b moves rows [0, n_b), n_b = its kv_len rounded
        # up to 32 (>= 32, <= rows); one DMA per (token, cache) on the
        # cache's semaphore, waited with the same descriptors.
        page_idx_start = seq_idx_start - start_seq_idx
        nope_div = bkv_sz // cache_kv_nope_hbm_ref.shape[1]
        rope_div = bkv_sz // cache_kv_rope_hbm_ref.shape[1]
        for b in range(batch_size):
            kv_b = kv_lens_ref[seq_idx_start + b]
            n_b = jnp.clip((kv_b + 31) // 32 * 32, 32, rows)
            n_b = pl.multiple_of(n_b, 32)
            nope_b = pl.multiple_of(n_b // nope_div, 32 // nope_div)
            r_b = pl.multiple_of(n_b // rope_div, 8)
            nope_dst = bkv_nope_vmem_ref.at[pl.ds(b, 1), pl.ds(0, nope_b)]
            rope_dst = bkv_rope_vmem_ref.at[pl.ds(b, 1), pl.ds(0, r_b)]
            if wait:
                _async_copy(nope_dst, nope_dst, sem_nope, True)
                _async_copy(rope_dst, rope_dst, sem_rope, True)
            else:
                _async_copy(
                    cache_kv_nope_hbm_ref.at[
                        pl.ds(page_idx_start + b, 1), pl.ds(0, nope_b)
                    ],
                    nope_dst,
                    sem_nope,
                    False,
                )
                _async_copy(
                    cache_kv_rope_hbm_ref.at[
                        pl.ds(page_idx_start + b, 1), pl.ds(0, r_b)
                    ],
                    rope_dst,
                    sem_rope,
                    False,
                )

    if is_dcp_mode:

        def _fetch_bkv_slice(seq_idx_start, bkv_sem_idx, slice_sz, *, wait=False):
            sem_nope = sems.at[0, bkv_sem_idx]
            sem_rope = sems.at[3, bkv_sem_idx]
            nope_rows = (
                slice_sz // nope_tokens_per_row
                if sparsecore_layout
                else slice_sz * kv_cache_utils.WORD_BYTES
            )
            rope_rows = slice_sz // rope_keys_per_row if sparsecore_layout else slice_sz
            bkv_nope_vmem_ref = bkv_nope_x2_ref.at[
                bkv_sem_idx, :, pl.ds(0, nope_rows), :
            ]
            bkv_rope_vmem_ref = bkv_rope_x2_ref.at[
                bkv_sem_idx, :, pl.ds(0, rope_rows), :
            ]
            page_idx_start = seq_idx_start - start_seq_idx
            if not wait:
                _async_copy(
                    cache_kv_nope_hbm_ref.at[
                        pl.ds(page_idx_start, batch_size), pl.ds(0, nope_rows), :
                    ],
                    bkv_nope_vmem_ref,
                    sem_nope,
                    wait,
                )
                _async_copy(
                    cache_kv_rope_hbm_ref.at[
                        pl.ds(page_idx_start, batch_size), pl.ds(0, rope_rows), :
                    ],
                    bkv_rope_vmem_ref,
                    sem_rope,
                    wait,
                )
            else:
                _async_copy(
                    src=bkv_nope_vmem_ref,
                    dst=bkv_nope_vmem_ref,
                    sem=sem_nope,
                    wait=True,
                )
                _async_copy(
                    src=bkv_rope_vmem_ref,
                    dst=bkv_rope_vmem_ref,
                    sem=sem_rope,
                    wait=True,
                )

        def _fetch_bkv_batch(seq_idx_start, bkv_sem_idx, *, wait=False, rows=None):
            if group_tab_ref is not None:
                # Live groups: the step's live atom blocks hold every row of
                # its tokens' kv_len; rows past them are zeroed and masked.
                _fetch_live_blocks(
                    seq_idx_start,
                    bkv_nope_x2_ref.at[bkv_sem_idx, :],
                    bkv_rope_x2_ref.at[bkv_sem_idx, :],
                    sems.at[0, bkv_sem_idx],
                    sems.at[3, bkv_sem_idx],
                    wait,
                )
                return
            if (
                row_widths
                and sparsecore_layout
                and rows is not None
                and "lrows" in body_levers
            ):
                # The token-row layout `_fetch_live_rows` addresses.
                _fetch_live_rows(seq_idx_start, bkv_sem_idx, rows, wait=wait)
                return
            if row_widths:
                # `row_widths` picks the width (`with_row_width`), not the rungs.
                _fetch_bkv_slice(
                    seq_idx_start,
                    bkv_sem_idx,
                    bkv_sz if rows is None else rows,
                    wait=wait,
                )
                return
            batch_max_kv = get_batch_max_kv_len(seq_idx_start)
            lo = 0
            for i, rung in enumerate(kv_rungs):
                hi_ok = True if i == len(kv_rungs) - 1 else batch_max_kv <= rung
                pl.when((batch_max_kv > lo) & hi_ok)(
                    functools.partial(
                        _fetch_bkv_slice, seq_idx_start, bkv_sem_idx, rung, wait=wait
                    )
                )
                lo = rung
    else:

        def _fetch_bkv_batch(seq_idx_start, bkv_sem_idx, *, wait=False, rows=None):
            sem_nope = sems.at[0, bkv_sem_idx]
            sem_rope = sems.at[3, bkv_sem_idx]

            bkv_nope_vmem_ref = bkv_nope_x2_ref.at[bkv_sem_idx, :]
            bkv_rope_vmem_ref = bkv_rope_x2_ref.at[bkv_sem_idx, :]

            # The index into cache_kv_hbm_ref should be relative to the current
            # chunk.
            page_idx_start = seq_idx_start - start_seq_idx
            if rows is not None and "lrows" in body_levers:
                _fetch_live_rows(seq_idx_start, bkv_sem_idx, rows, wait=wait)
                return
            if rows is not None:
                # `row_widths`: only the first `rows` tokens of each token's tile.
                nope_rows = rows * cache_kv_nope_hbm_ref.shape[1] // bkv_sz
                rope_rows = rows * cache_kv_rope_hbm_ref.shape[1] // bkv_sz
                nope_src = cache_kv_nope_hbm_ref.at[
                    pl.ds(page_idx_start, batch_size), pl.ds(0, nope_rows)
                ]
                rope_src = cache_kv_rope_hbm_ref.at[
                    pl.ds(page_idx_start, batch_size), pl.ds(0, rope_rows)
                ]
                nope_dst = bkv_nope_vmem_ref.at[:, pl.ds(0, nope_rows)]
                rope_dst = bkv_rope_vmem_ref.at[:, pl.ds(0, rope_rows)]
                if wait:
                    _async_copy(nope_dst, nope_dst, sem_nope, True)
                    _async_copy(rope_dst, rope_dst, sem_rope, True)
                else:
                    _async_copy(nope_src, nope_dst, sem_nope, False)
                    _async_copy(rope_src, rope_dst, sem_rope, False)
                return
            if group_tab_ref is not None:
                _fetch_live_blocks(
                    seq_idx_start,
                    bkv_nope_vmem_ref,
                    bkv_rope_vmem_ref,
                    sem_nope,
                    sem_rope,
                    wait,
                )
                return
            if window_runs_ref is not None:
                _fetch_window_runs(seq_idx_start, bkv_sem_idx, wait)
                rope_src = cache_kv_rope_hbm_ref.at[pl.ds(page_idx_start, batch_size)]
                _async_copy(
                    bkv_rope_vmem_ref if wait else rope_src,
                    bkv_rope_vmem_ref,
                    sem_rope,
                    wait,
                )
                return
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

    def _window_load_copies():
        piece_rows = native_sc_gather.WINDOW_PIECE_ROWS
        copies = []
        for p in range(native_sc_gather.WINDOW_PIECES):
            start = pl.multiple_of(window_pieces_ref[p], piece_rows)
            copies.append(
                pltpu.make_async_copy(
                    window_cache_hbm_ref.at[pl.ds(start, piece_rows)],
                    window_vmem_ref.at[pl.ds(p * piece_rows, piece_rows)],
                    window_sems.at[2],
                )
            )
        return copies

    def _fetch_window_runs(seq_idx_start, bkv_sem_idx, wait):
        # Per token: slots [0, r) from the gathered buffer, [r, topk) from the
        # window copy; zero-length copies are skipped, on both sides alike.
        unit = WINDOW_RUN_UNIT
        page_idx_start = seq_idx_start - start_seq_idx
        for b in range(batch_size):
            run = window_runs_ref[seq_idx_start + b]
            r = pl.multiple_of((run & ((1 << WINDOW_RUN_SHIFT) - 1)) * unit, unit)
            w = lax.shift_right_logical(run, WINDOW_RUN_SHIFT)
            dst = bkv_nope_x2_ref.at[bkv_sem_idx, b]

            @pl.when(r > 0)
            def _gathered(b=b, r=r, dst=dst):
                rows = dst.at[pl.ds(0, r)]
                src = cache_kv_nope_hbm_ref.at[page_idx_start + b, pl.ds(0, r)]
                _async_copy(rows if wait else src, rows, sems.at[0, bkv_sem_idx], wait)

            @pl.when(r < bkv_sz)
            def _window(r=r, w=w, dst=dst):
                rows = dst.at[pl.ds(r, bkv_sz - r)]
                src = window_vmem_ref.at[pl.ds(w, bkv_sz - r)]
                _async_copy(
                    rows if wait else src, rows, window_sems.at[bkv_sem_idx], wait
                )

    def _fetch_live_blocks(seq_idx_start, nope_dst, rope_dst, sem_nope, sem_rope, wait):
        assert group_tab_ref is not None
        assert live_nope_hbm_ref is not None and live_rope_hbm_ref is not None
        num_groups = group_tab_ref.shape[0] // 2
        atom_rows = live_nope_hbm_ref.shape[2]
        atom_tokens = atom_rows * nope_tokens_per_row
        rope_atom_rows = live_rope_hbm_ref.shape[2]
        g = seq_idx_start // batch_size
        live = group_tab_ref[g]
        off = group_tab_ref[num_groups + g]
        num_atoms = bkv_sz // atom_tokens
        # A whole group (every atom live) sits token-major at block `off`:
        # the incumbent's one DMA per cache from its first token row.
        whole_row = off * (batch_size * atom_tokens // bkv_sz)

        @pl.when(live == num_atoms)
        def _copy_whole():
            if wait:
                _async_copy(nope_dst, nope_dst, sem_nope, True)
                _async_copy(rope_dst, rope_dst, sem_rope, True)
            else:
                _async_copy(
                    cache_kv_nope_hbm_ref.at[pl.ds(whole_row, batch_size)],
                    nope_dst,
                    sem_nope,
                    False,
                )
                _async_copy(
                    cache_kv_rope_hbm_ref.at[pl.ds(whole_row, batch_size)],
                    rope_dst,
                    sem_rope,
                    False,
                )

        for a in range(num_atoms):

            @pl.when((a < live) & (live < num_atoms))
            def _copy_block():
                nope_slot = nope_dst.at[:, pl.ds(a * atom_rows, atom_rows)]
                rope_slot = rope_dst.at[:, pl.ds(a * rope_atom_rows, rope_atom_rows)]
                if wait:
                    _async_copy(nope_slot, nope_slot, sem_nope, True)
                    _async_copy(rope_slot, rope_slot, sem_rope, True)
                else:
                    _async_copy(
                        live_nope_hbm_ref.at[off + a], nope_slot, sem_nope, False
                    )
                    _async_copy(
                        live_rope_hbm_ref.at[off + a], rope_slot, sem_rope, False
                    )

    def _fetch_bq_batch(seq_idx_start, bq_sem_idx, *, wait=False):
        sem = sems.at[1, bq_sem_idx]
        bq_vmem_ref = bq_x2_ref.at[bq_sem_idx, :]

        if not wait:
            q_row = (
                pl.multiple_of(seq_idx_start, 8 * get_dtype_packing(bq_stage_ref.dtype))
                if bq_stage_ref is not None
                else seq_idx_start
            )
            _async_copy(
                q_hbm_ref.at[pl.ds(q_row, batch_size)],
                bq_vmem_ref,
                sem,
                wait,
            )
            if split_q and bq_pe_stage_ref is None and (q128 or pe_narrow):
                # "q128": only lanes 128:256 of the raw head, the lanes
                # `load_bq` reads, into the 128-lane q_pe buffer.
                _async_copy(
                    q_pe_hbm_ref.at[
                        pl.ds(seq_idx_start, batch_size),
                        :,
                        pl.ds(q_pe_hbm_ref.shape[-1] - 128, 128),
                    ],
                    bq_pe_x2_ref.at[bq_sem_idx, :],
                    sem,
                    wait,
                )
            elif split_q:
                # Same semaphore; the waits below mirror both starts.
                pe_row = (
                    pl.multiple_of(
                        seq_idx_start, 8 * get_dtype_packing(bq_pe_stage_ref.dtype)
                    )
                    if bq_pe_stage_ref is not None
                    else seq_idx_start
                )
                _async_copy(
                    q_pe_hbm_ref.at[pl.ds(pe_row, batch_size)],
                    bq_pe_x2_ref.at[bq_sem_idx, :],
                    sem,
                    wait,
                )
            if q_rope:
                _async_copy(
                    tab_hbm_ref.at[pl.ds(seq_idx_start, batch_size)],
                    bq_tab_x2_ref.at[bq_sem_idx, :],
                    sem,
                    wait,
                )
        else:
            _async_copy(src=bq_vmem_ref, dst=bq_vmem_ref, sem=sem, wait=True)
            if split_q:
                bq_pe_vmem_ref = bq_pe_x2_ref.at[bq_sem_idx, :]
                _async_copy(src=bq_pe_vmem_ref, dst=bq_pe_vmem_ref, sem=sem, wait=True)
            if q_rope:
                bq_tab_vmem_ref = bq_tab_x2_ref.at[bq_sem_idx, :]
                _async_copy(
                    src=bq_tab_vmem_ref, dst=bq_tab_vmem_ref, sem=sem, wait=True
                )

    def _send_bo_batch(seq_idx_start, bo_sem_idx, *, wait=False):
        if xchg and not xchg_steps:
            return  # The slabs leave by the exchange's remote pushes.
        sem = sems.at[2, bo_sem_idx]
        vmem_ref = bo_x2_ref.at[bo_sem_idx, :]

        if xchg and not wait:
            # Multi-step exchange: this step's partial rows go to every peer
            # (xchg_steps_finish waits the same byte counts).
            pl.when(pl.program_id(0) == 0)(xchg_barrier_wait)
            row = pl.multiple_of(
                SEND_PAD_ROWS + seq_idx_start * send_per, SEND_PAD_ROWS
            )
            slot_shift = 1 if fault == "send_peer_misorder" else 0
            half = xchg_step_half(seq_idx_start)
            for size, taken in xchg_step_sizes(half):

                @pl.when(taken)
                def _(size=size):
                    xchg_push(
                        vmem_ref.at[:, pl.ds(0, size)],
                        pl.ds(row, size),
                        sem,
                        slot_shift,
                    )

            return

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
            if send:
                # This step's partial rows of every destination block.
                row = pl.multiple_of(
                    SEND_PAD_ROWS + seq_idx_start * send_per, SEND_PAD_ROWS
                )
                dst = lse_hbm_ref.at[:, pl.ds(row, batch_size * send_per), :]
            else:
                dst = o_hbm_ref.at[pl.ds(seq_idx_start - out_row_offset, batch_size)]
            _async_copy(vmem_ref, dst, sem, wait)
        else:
            _async_copy(src=vmem_ref, dst=vmem_ref, sem=sem, wait=True)

    def _send_blse_batch(seq_idx_start, bo_sem_idx, *, wait=False):
        sem = sems.at[4, bo_sem_idx]
        vmem_ref = blse_x2_ref.at[bo_sem_idx, :]

        if send:
            # No lse output: keep the step's rows for the word build.
            if not wait:
                assert fill_ref is not None
                fill_ref[lax.div(seq_idx_start, batch_size)] = vmem_ref[...]
            return
        if not wait:
            _async_copy(
                vmem_ref,
                lse_hbm_ref.at[pl.ds(seq_idx_start - out_row_offset, batch_size)],
                sem,
                wait,
            )
        else:
            _async_copy(src=vmem_ref, dst=vmem_ref, sem=sem, wait=True)

    def fill_copy():
        return pltpu.make_async_copy(fill_ref, lse_hbm_ref, fill_sem)

    def start_fetch_bkv_batch(seq_idx_start, bkv_sem_idx, rows=None):
        return _fetch_bkv_batch(seq_idx_start, bkv_sem_idx, rows=rows)

    def wait_fetch_bkv_batch(seq_idx_start, bkv_sem_idx, rows=None):
        return _fetch_bkv_batch(seq_idx_start, bkv_sem_idx, wait=True, rows=rows)

    def with_row_width(seq_idx_start, fn):
        """`fn(rows)` for the batch at `seq_idx_start`: `rows` the smallest
        of `row_widths` covering every token's kv_len, None (all bkv_sz rows)
        when none does or there are no widths."""
        if not row_widths:
            fn(None)
            return
        need = kv_lens_ref[seq_idx_start]
        for b in range(1, batch_size):
            need = jnp.maximum(need, kv_lens_ref[seq_idx_start + b])
        widths = tuple(row_widths) + (None,)
        if fault == "row_width_undersize":
            # Positive control: every bucket above the first attends the
            # next-narrower width, dropping live rows.
            widths = (row_widths[0], *row_widths)
        lower = None
        for upper, width in zip((*row_widths, None), widths):
            if lower is None:
                assert upper is not None  # row_widths is non-empty here
                fits = need <= upper
            elif upper is None:
                fits = need > lower
            else:
                fits = (need > lower) & (need <= upper)
            pl.when(fits)(functools.partial(fn, width))
            lower = upper

    def start_fetch_bq_batch(seq_idx_start, bq_sem_idx):
        return _fetch_bq_batch(seq_idx_start, bq_sem_idx)

    def wait_fetch_bq_batch(seq_idx_start, bq_sem_idx):
        return _fetch_bq_batch(seq_idx_start, bq_sem_idx, wait=True)

    def start_send_bo_batch(seq_idx_start, bo_sem_idx):
        return _send_bo_batch(seq_idx_start, bo_sem_idx)

    def wait_send_bo_batch(seq_idx_start, bo_sem_idx):
        return _send_bo_batch(seq_idx_start, bo_sem_idx, wait=True)

    def load_q_pe_128(bq_sem_idx, batch_idx):
        assert split_q and bq_pe_x2_ref is not None
        if q_rope:
            if bq_pe_stage_ref is not None:
                raw = bq_pe_stage_ref.at[batch_idx][...]
            elif q128 or pe_narrow:
                raw = bq_pe_x2_ref.at[bq_sem_idx, batch_idx][...]
            else:
                raw = bq_pe_x2_ref.at[bq_sem_idx, batch_idx][:, 128:Q_ROPE_HEAD_DIM]
            tab = bq_tab_x2_ref.at[bq_sem_idx, batch_idx][...]
            return rope_q_block(raw, tab, fault)
        q_pe_raw = bq_pe_x2_ref.at[bq_sem_idx, batch_idx][...]
        if q_pe_raw.shape[-1] < 128:
            return jnp.pad(q_pe_raw, ((0, 0), (0, 128 - q_pe_raw.shape[-1])))
        return q_pe_raw[:, :128]

    def load_bq(bq_sem_idx, batch_idx):
        q = (
            bq_stage_ref.at[batch_idx][...]
            if bq_stage_ref is not None
            else bq_x2_ref.at[bq_sem_idx, batch_idx][...]
        )
        if q_rope:
            # The caller's rope + concat + zero pad, rebuilt in VMEM: lanes
            # 128:256 of the raw head are one aligned vreg column.
            if bq_pe_stage_ref is not None:
                raw = bq_pe_stage_ref.at[batch_idx][...]
            elif q128 or pe_narrow:
                raw = bq_pe_x2_ref.at[bq_sem_idx, batch_idx][...]
            else:
                raw = bq_pe_x2_ref.at[bq_sem_idx, batch_idx][:, 128:Q_ROPE_HEAD_DIM]
            tab = bq_tab_x2_ref.at[bq_sem_idx, batch_idx][...]
            q = jnp.concatenate([q, rope_q_block(raw, tab, fault)], -1)
        elif split_q:
            # The caller's concat + zero pad, rebuilt in VMEM.
            q = jnp.concatenate([q, bq_pe_x2_ref.at[bq_sem_idx, batch_idx][...]], -1)
            if q.shape[-1] < head_dim:
                q = jnp.pad(q, ((0, 0), (0, head_dim - q.shape[-1])))
        return q

    def store_out(bo_sem_idx, batch_idx, out):
        """Stores one token's [num_q_heads, >= o_dim] output into the bo tile."""
        if not send:
            bo_x2_ref.at[bo_sem_idx, batch_idx][...] = out[:, :o_dim]
            return
        # Send layout: head slab w (L rows) to rows batch_idx*L of
        # destination w's slab, as int16 words (a bitcast: bits unchanged).
        words = pltpu.bitcast(out[:, :o_dim], jnp.int16)
        if not isinstance(batch_idx, int):
            for b in range(batch_size):
                pl.when(batch_idx == b)(
                    functools.partial(store_out, bo_sem_idx, b, out)
                )
            return
        rows = pl.ds(slab_row0 + batch_idx * send_per, send_per)
        assert bo_x2_ref is not None
        for w in range(send_world):
            dest = (w + 1) % send_world if fault == "send_dest_rotate" else w
            bo_x2_ref[bo_sem_idx, dest, rows, :] = words[
                w * send_per : (w + 1) * send_per
            ]

    def build_send_lse_words():
        """Every destination's lse word row(s) from `fill_ref`, as the int16
        [W, SEND_PAD_ROWS, o_dim] head of its block (row SEND_PAD_ROWS - 1 when
        2 * send_rows <= o_dim, else lo at SEND_PAD_ROWS - 2 and hi at
        SEND_PAD_ROWS - 1)."""
        lanes = send_lanes
        two_row_lse = 2 * send_rows > o_dim
        x = jnp.concatenate(
            [fill_ref[i] for i in range(num_tokens // batch_size)], axis=0
        )  # f32 [tokens, lanes], block-reversed heads
        bits = lax.bitcast_convert_type(x, jnp.int32)
        shape = (send_world, lanes)
        big_j = (
            lax.broadcasted_iota(jnp.int32, shape, 1)
            + lax.broadcasted_iota(jnp.int32, shape, 0) * send_per
        ) & (lanes - 1)
        if two_row_lse:
            if fault == "send_lse_lo_skip":
                bits = bits & jnp.int32(-0x10000)
            tok = lax.shift_right_logical(big_j, jnp.int32(send_per.bit_length() - 1))
            lane = lax.broadcasted_iota(jnp.int32, x.shape, 1)
            src = jnp.where(lane < num_q_heads, bits, jnp.int32(0))
            parts = ((src, jnp.where(big_j < send_rows, tok, -1)),)
        else:
            hi = lax.shift_right_arithmetic(bits, jnp.int32(16))
            # The low half as a signed 16-bit value (the packed merge's words).
            lo = ((bits & 0xFFFF) ^ 0x8000) - 0x8000
            lo_src = pltpu.roll(lo, send_rows % lanes, 1) if send_rows % lanes else lo
            if fault == "send_lse_lo_skip":
                lo_src = jnp.zeros_like(lo_src)
            # Sublane d of the result is rolled by d*L once at the end (one
            # strided roll, shifts below a vreg width); before it, lane j of
            # sublane d holds what lands at J = (j + d*L) mod lanes. Token t's
            # source rows, rolled by t*L - (W-1)*L, put head d*L+l (lane
            # (W-1-d)*L + l) at J = t*L + l and its lo half at rows + t*L + l,
            # so each lane takes the token whose words cover its J.
            local_j = jnp.where(big_j < send_rows, big_j, big_j - send_rows)
            tok = lax.shift_right_logical(local_j, jnp.int32(send_per.bit_length() - 1))
            if send_rows < num_q_heads:
                # num_tokens < send_world: the hi lanes [0, heads) and the lo
                # lanes [rows, rows + heads) of one source row overlap, so the
                # hi and lo rows are rolled and picked separately.
                parts = (
                    (hi, jnp.where(big_j < send_rows, tok, -1)),
                    (
                        lo_src,
                        jnp.where(
                            (big_j >= send_rows) & (big_j < 2 * send_rows), tok, -1
                        ),
                    ),
                )
            else:
                lane = lax.broadcasted_iota(jnp.int32, x.shape, 1)
                src = jnp.where(
                    lane < num_q_heads,
                    hi,
                    jnp.where(
                        (lane >= send_rows) & (lane < send_rows + num_q_heads),
                        lo_src,
                        0,
                    ),
                )
                parts = ((src, jnp.where(big_j < 2 * send_rows, tok, -1)),)
        acc = jnp.zeros(shape, jnp.int32)
        for t in range(num_tokens):
            shift = (t * send_per - (send_world - 1) * send_per) % lanes
            for part, part_tok in parts:
                row = part[t : t + 1, :]
                if shift:
                    row = pltpu.roll(row, shift, 1)
                acc = jnp.where(part_tok == t, jnp.broadcast_to(row, shape), acc)
        acc = pltpu.roll(acc, 0, 1, stride=send_per, stride_axis=0)
        if lanes < o_dim:
            acc = jnp.concatenate(
                [acc, jnp.zeros((send_world, o_dim - lanes), jnp.int32)], axis=1
            )
        # int16 row 2r+1 is the high half of int32 row r and row 2r is its low
        # half: single-row LSE shifts acc up 16 into row SEND_PAD_ROWS - 1;
        # two-row LSE stores full 32-bit LSE into int32 row SEND_PAD_ROWS // 2 - 1
        # (lo -> SEND_PAD_ROWS - 2, hi -> SEND_PAD_ROWS - 1).
        tile_shape = (send_world, SEND_PAD_ROWS // 2, o_dim)
        r = lax.broadcasted_iota(jnp.int32, tile_shape, 1)
        word_vec = acc if two_row_lse else lax.shift_left(acc, jnp.int32(16))
        word = jnp.broadcast_to(word_vec[:, None, :], tile_shape)
        if xchg and not xchg_steps:
            assert bo_x2_ref is not None
            # Fused exchange: the word row is int16 row SEND_SLAB_ROW0 - 1 of
            # each slab, rows before it zero; the slab's first tile also holds
            # partial rows from SEND_SLAB_ROW0 on, so it is read back (int32
            # row r = int16 rows 2r, 2r + 1) and only rows < SEND_SLAB_ROW0
            # are replaced.
            head = bo_x2_ref[0, :, pl.ds(0, SEND_PAD_ROWS), :]
            old = pltpu.bitcast(head, jnp.int32)
            tile = jnp.where(
                r == SEND_SLAB_ROW0 // 2 - 1,
                word,
                jnp.where(r < SEND_SLAB_ROW0 // 2, 0, old),
            )
            bo_x2_ref[0, :, pl.ds(0, SEND_PAD_ROWS), :] = pltpu.bitcast(tile, jnp.int16)
            return
        tile = jnp.where(r == SEND_PAD_ROWS // 2 - 1, word, 0)
        assert send_wbuf is not None
        send_wbuf[...] = pltpu.bitcast(tile, jnp.int16)

    def send_words_copy():
        return pltpu.make_async_copy(
            send_wbuf, lse_hbm_ref.at[:, pl.ds(0, SEND_PAD_ROWS), :], fill_sem
        )

    def xchg_peer(j):
        # Inside a (lane, axis) mesh a peer is (my lane, j); both as data.
        ids = {xchg_axis: jnp.int32(j)}
        if xchg_lane_axis is not None:
            ids[xchg_lane_axis] = start_end_seq_idx_ref[3]
        return ids

    def xchg_signal():
        """Barrier: every rank signals every rank once, itself included, at
        kernel entry; the wait sits after the body (`xchg_round`)."""
        bsem = pltpu.get_barrier_semaphore()
        for j in range(send_world):
            pl.semaphore_signal(
                bsem, 1, device_id=xchg_peer(j), device_id_type=pl.DeviceIdType.MESH
            )

    def xchg_barrier_wait():
        pl.semaphore_wait(pltpu.get_barrier_semaphore(), send_world)

    def xchg_step_half(seq_idx_start):
        """Multi-step exchange: whether the step at `seq_idx_start` has at
        most half a step of real tokens (the same on every rank), so only the
        first half of its rows (whole SEND_PAD_ROWS tiles) move; the rest are
        rows of padding tokens, which the merge masks."""
        hrows = batch_size // 2 * send_per
        if batch_size % 2 or not hrows or hrows % SEND_PAD_ROWS:
            return None
        return start_end_seq_idx_ref[4] - seq_idx_start <= batch_size // 2

    def xchg_step_sizes(half):
        """(rows, taken) of a step's push: the whole step, or half of it."""
        full = batch_size * send_per
        if half is None:
            return ((full, True),)
        return ((full // 2, half), (full, jnp.logical_not(half)))

    def xchg_push(slabs, rows, sem, slot_shift=0):
        """Multi-step exchange: slab j of `slabs` [W, k, o_dim] into `rows` of
        slot `me` of rank j's receive scratch, the own slab by a local copy,
        all counted on `sem`. Push k goes to rank me + k, so at each k every
        rank sends to a different rank; the own copy last. `slot_shift` (test
        only) lands them in slot `me + slot_shift` instead."""
        n = send_world
        me = start_end_seq_idx_ref[2]
        slot = lax.rem(me + slot_shift, n) if slot_shift else me
        dst = recv_v_ref.at[slot, rows]

        def push(k, carry):
            j = lax.rem(me + k, n)
            pltpu.make_async_remote_copy(
                src_ref=slabs.at[j],
                dst_ref=dst,
                send_sem=sem,
                recv_sem=xchg_sems.at[1],
                device_id=xchg_peer(j),
                device_id_type=pl.DeviceIdType.MESH,
            ).start()
            return carry

        lax.fori_loop(1, n, push, 0)
        pltpu.make_async_copy(slabs.at[me], dst, sem).start()

    def xchg_steps_finish():
        """Multi-step exchange, last grid step: every destination's head rows
        (lse word row last) to its peer, the wait for every arrival and own
        head copy and own step slabs, then the small all-to-all's merge of the
        live rows into the second output."""
        n = send_world
        tl = send_rows
        chunk = small_all_to_all.MERGE_CHUNK_ROWS
        assert send_wbuf is not None and merge_w_ref is not None
        assert merge_out_ref is not None and tl % chunk == 0
        build_send_lse_words()
        pl.when(jnp.logical_not(has_work))(xchg_barrier_wait)
        xchg_push(send_wbuf, pl.ds(0, SEND_PAD_ROWS), xchg_sems.at[0])
        recv_sem = xchg_sems.at[1]
        # Bytes of n - 1 head blocks, then of n - 1 slabs per step that ran.
        heads = send_wbuf.at[pl.ds(0, n - 1)]
        pltpu.make_async_copy(heads, heads, recv_sem).wait()

        def step_slabs(size):
            return bo_x2_ref.at[0, pl.ds(0, n - 1), pl.ds(0, size)]

        def wait_step(i, carry):
            s = step_slabs(batch_size * send_per)
            pltpu.make_async_copy(s, s, recv_sem).wait()
            return carry

        steps = jnp.where(has_work, pl.num_programs(0), 0)
        lax.fori_loop(0, jnp.maximum(steps - 1, 0), wait_step, 0)
        last_half = xchg_step_half((steps - 1) * batch_size)

        @pl.when(has_work)
        def _():
            for size, taken in xchg_step_sizes(last_half):

                @pl.when(taken)
                def _(size=size):
                    s = step_slabs(size)
                    pltpu.make_async_copy(s, s, recv_sem).wait()

        pltpu.make_async_copy(send_wbuf, send_wbuf, xchg_sems.at[0]).wait()

        # The own sends (W slabs per step) count on each step's ring slot.
        for i in range(bo_x2_ref.shape[0]):
            half_i = xchg_step_half(i * batch_size)
            for size, taken in xchg_step_sizes(half_i):

                @pl.when(jnp.logical_and(i < steps, taken))
                def _(i=i, size=size):
                    s = bo_x2_ref.at[i, :, pl.ds(0, size)]
                    pltpu.make_async_copy(s, s, sems.at[2, i]).wait()

        live = jnp.clip(start_end_seq_idx_ref[4] * send_per, 0, tl)
        lanes_w = small_all_to_all.LANES
        if tl <= lanes_w:
            small_all_to_all.merge_weights(
                recv_v_ref,
                merge_w_ref,
                num_cores=n,
                word_row=SEND_PAD_ROWS - 1,
                tl=tl,
                rolled=True,
            )
        else:
            # Multi-tile LSE weights when send_rows (tl) > LANES (e.g. T=24 ->
            # tl=192, T=32 -> tl=256, T=48 -> tl=384).
            assert tl <= o_dim, (tl, o_dim)
            two_row_lse = 2 * tl > o_dim
            senders = small_all_to_all.merge_sender_rows(n)
            word_row = SEND_PAD_ROWS - 1
            head0 = word_row // chunk * chunk
            sub = lax.broadcasted_iota(jnp.int32, (senders, lanes_w), 0)
            col_w = lax.broadcasted_iota(jnp.int32, (1, lanes_w), 1)
            num_w_tiles = cdiv(tl, lanes_w)
            for tile in range(num_w_tiles):
                tile_valid = min(lanes_w, tl - tile * lanes_w)
                lse_t = jnp.full((senders, lanes_w), -jnp.inf, jnp.float32)

                def take_sender_t(w, lse_acc, _tile=tile, _valid=tile_valid):
                    if two_row_lse:
                        head_i32 = pltpu.bitcast(
                            recv_v_ref[w, pl.ds(head0, chunk), :], jnp.int32
                        )
                        w_r = (word_row - head0) // 2
                        bits = head_i32[w_r : w_r + 1]
                    else:
                        head = recv_v_ref[w, pl.ds(head0, chunk), :].astype(jnp.int32)
                        words = head[word_row - head0 : word_row - head0 + 1]
                        lo = pltpu.roll(words, o_dim - tl, 1)
                        bits = lax.shift_left(words, jnp.int32(16)) | (lo & 0xFFFF)
                    row = lax.bitcast_convert_type(bits, jnp.float32)[
                        :, _tile * lanes_w : (_tile + 1) * lanes_w
                    ]
                    if _valid < lanes_w:
                        row = jnp.where(col_w < _valid, row, -jnp.inf)
                    return jnp.where(
                        sub == w, jnp.broadcast_to(row, lse_acc.shape), lse_acc
                    )

                lse_t = lax.fori_loop(0, n, take_sender_t, lse_t)
                finite_t = jnp.isfinite(lse_t)
                shift_t = jnp.max(
                    jnp.where(finite_t, lse_t, -jnp.inf), axis=0, keepdims=True
                )
                shift_t = jnp.where(jnp.isfinite(shift_t), shift_t, 0.0)
                weights_t = jnp.where(finite_t, jnp.exp(lse_t - shift_t), 0.0)
                denom_t = jnp.sum(weights_t, axis=0, keepdims=True)
                weights_t = weights_t / jnp.where(denom_t > 0, denom_t, 1.0)
                w_hi_t = weights_t.astype(jnp.bfloat16).astype(jnp.float32)
                w_lo_t = weights_t - w_hi_t
                if fault == "send_merge_lo_skip":
                    w_lo_t = jnp.zeros_like(w_lo_t)
                pad_t = jnp.zeros((lanes_w - 2 * senders, lanes_w), jnp.float32)
                merge_w_ref[pl.ds(tile * lanes_w, lanes_w), :] = jnp.concatenate(
                    [w_hi_t, w_lo_t, pad_t], axis=0
                ).T

        def merge_rows(c, carry):
            first = pl.multiple_of(c * chunk, chunk)
            rows = pl.ds(first, chunk)

            @pl.when(first < live)
            def _():
                merged = small_all_to_all.merge_chunk(
                    recv_v_ref,
                    merge_w_ref,
                    c,
                    live,
                    num_cores=n,
                    part_row=SEND_PAD_ROWS,
                )
                merge_out_ref[rows, :] = pltpu.bitcast(merged, jnp.int16)

            @pl.when(first >= live)
            def _():
                merge_out_ref[rows, :] = jnp.zeros((chunk, o_dim), jnp.int16)

            return carry

        lax.fori_loop(0, tl // chunk, merge_rows, 0)
        copy = pltpu.make_async_copy(merge_out_ref, lse_hbm_ref, fill_sem)
        copy.start()
        copy.wait()

    def xchg_round():
        """small_all_to_all's round on the slabs: slab d into rows
        [me * block + SEND_SLAB_ROW0, (me + 1) * block) of rank d's output,
        the own slab by a local copy, then wait for the n - 1 arrivals (bytes
        counted on local descriptors) and for the own sends. One barrier per
        call suffices as in small_all_to_all: a rank leaves call k only after
        every peer's block of call k landed and its own sends are done."""
        n = send_world
        me = start_end_seq_idx_ref[2]
        send_sem, recv_sem, local_sem = (xchg_sems.at[i] for i in range(3))
        if fault != "send_xchg_entry_wait":
            pl.semaphore_wait(pltpu.get_barrier_semaphore(), n)
        drop = fault == "send_peer_drop"
        expect = n - 2 if drop else n - 1
        slot = lax.rem(me + 1, n) if fault == "send_peer_misorder" else me

        def rows_of(k):
            if xchg_merge:
                # Merge mode: slot k of the receive scratch (VMEM).
                return recv_v_ref.at[k]
            start = k * xchg_block + SEND_SLAB_ROW0
            if not isinstance(k, int):
                start = pl.multiple_of(start, 8)
            return lse_hbm_ref.at[pl.ds(start, xchg_rows)]

        mine = rows_of(slot)
        for k in range(1, n):
            if drop and k == 3:
                continue
            j = lax.rem(me + k, n)
            if fault == "send_xchg_rm_round":
                pltpu.make_async_copy(bo_x2_ref.at[0, j], rows_of(j), recv_sem).start()
            else:
                pltpu.make_async_remote_copy(
                    src_ref=bo_x2_ref.at[0, j],
                    dst_ref=mine,
                    send_sem=send_sem,
                    recv_sem=recv_sem,
                    device_id=xchg_peer(j),
                    device_id_type=pl.DeviceIdType.MESH,
                ).start()

        local = pltpu.make_async_copy(bo_x2_ref.at[0, me], rows_of(me), local_sem)
        local.start()
        others = (
            recv_v_ref.at[pl.ds(0, expect)]
            if xchg_merge
            else lse_hbm_ref.at[pl.ds(0, expect * xchg_rows)]
        )
        pltpu.make_async_copy(others, others, recv_sem).wait()
        local.wait()
        if fault != "send_xchg_rm_round":
            pltpu.make_async_copy(others, others, send_sem).wait()

    def xchg_merge_store():
        """Merge mode: the unpack + torch `_merge_received` on the W received
        slabs in `recv_v_ref`, term by term, senders in order 0..W-1; the bf16
        result's words go to bo slot 1 and one DMA to the second output.

        Two passes so that few values are live at once: the lse columns and
        weights first (one [tl, 1] column per sender), then each sender's
        partial rows streamed into two f32 accumulators."""
        n = send_world
        tl = send_rows
        assert bo_x2_ref is not None and recv_v_ref is not None
        assert lse_hbm_ref is not None
        # Trace-time: the lse word row carries row r's hi/lo halves in lanes r
        # and tl + r of one o_dim-wide row, and the lane->sublane select reads
        # the first 128 lanes -- both need these static bounds.
        assert tl <= 128, ("in-kernel merge needs send_rows <= 128", tl)
        assert 2 * tl <= o_dim, (
            "in-kernel merge needs 2*send_rows <= o_dim",
            tl,
            o_dim,
        )
        hdr = SEND_PAD_ROWS  # the first int16 tile of a slab (word row inside)
        live = start_end_seq_idx_ref[4] * send_per  # real tokens x L
        r128 = lax.broadcasted_iota(jnp.int32, (tl, 128), 0)
        c128 = lax.broadcasted_iota(jnp.int32, (tl, 128), 1)
        l_cols = []
        for w in range(n):
            # int16 words to int32 lanes (sign-extended): row SEND_SLAB_ROW0 - 1
            # of the slab is the lse word row.
            head = recv_v_ref[w, pl.ds(0, hdr), :].astype(jnp.int32)
            words = head[SEND_SLAB_ROW0 - 1 : SEND_SLAB_ROW0]  # [1, o_dim]
            lo_src = pltpu.roll(words, o_dim - tl, 1)  # lane r <- lane tl + r
            bits = lax.shift_left(words, jnp.int32(16)) | (lo_src & 0xFFFF)
            l_row = lax.bitcast_convert_type(bits, jnp.float32)[:, :128]
            # Lanes to sublanes exactly: row r keeps only lane r (a masked max).
            l_cols.append(
                jnp.max(
                    jnp.where(
                        r128 == c128, jnp.broadcast_to(l_row, (tl, 128)), -jnp.inf
                    ),
                    axis=1,
                    keepdims=True,
                )
            )  # f32 [tl, 1]
        finite = [jnp.isfinite(c) for c in l_cols]
        shift = jnp.where(finite[0], l_cols[0], -jnp.inf)
        for w in range(1, n):
            shift = jnp.maximum(shift, jnp.where(finite[w], l_cols[w], -jnp.inf))
        shift = jnp.where(jnp.isfinite(shift), shift, 0.0)
        weights = [
            jnp.where(finite[w], jnp.exp(l_cols[w] - shift), 0.0) for w in range(n)
        ]
        denom = weights[0]
        for w in range(1, n):
            denom = denom + weights[w]
        denom = jnp.where(denom > 0, denom, 1.0)
        rows_i = lax.broadcasted_iota(jnp.int32, (tl, o_dim), 0)
        acc_hi = jnp.zeros((tl, o_dim), jnp.float32)
        acc_lo = jnp.zeros((tl, o_dim), jnp.float32)
        for w in range(n):
            wt = weights[w] / denom
            w_hi = wt.astype(jnp.bfloat16).astype(jnp.float32)
            w_lo = wt - w_hi
            if fault == "send_merge_lo_skip":
                w_lo = jnp.zeros_like(w_lo)
            # bf16 -> f32 is the bits shifted up 16 (exact, NaNs kept); the
            # unpack zeroes partial rows past the real ones; NaN partials are
            # zeroed as the merge does.
            xi = recv_v_ref[w].astype(jnp.int32)  # [SEND_SLAB_ROW0 + tl, o_dim]
            part = lax.bitcast_convert_type(
                lax.shift_left(xi[SEND_SLAB_ROW0 : SEND_SLAB_ROW0 + tl], jnp.int32(16)),
                jnp.float32,
            )
            part = jnp.where(rows_i < live, part, 0.0)
            part = jnp.where(jnp.isnan(part), 0.0, part)
            acc_hi = acc_hi + part * w_hi
            acc_lo = acc_lo + part * w_lo
        out = (acc_hi + acc_lo).astype(jnp.bfloat16)
        bo_x2_ref[1, 0, pl.ds(0, tl), :] = pltpu.bitcast(out, jnp.int16)
        copy = pltpu.make_async_copy(
            bo_x2_ref.at[1, 0, pl.ds(0, tl)], lse_hbm_ref, fill_sem
        )
        copy.start()
        copy.wait()

    def store_blse(bo_sem_idx, batch_idx, lse_col):
        """Stores one token's f32[num_q_heads, 1] log-sum-exp column."""
        if not lse_lane_dense:
            blse_x2_ref.at[bo_sem_idx, batch_idx][...] = lse_col
            return
        # Heads from sublanes to lanes, exactly: each column of the masked
        # [heads, heads] tile holds one live entry, the rest -inf.
        if send:
            # Send layout: head d*L+l to lane (W-1-d)*L + l of a send_lanes
            # row (the word build's stride-L roll then needs no negative
            # stride); lanes past the heads stay -inf.
            eye_shape = (num_q_heads, send_lanes)
            h = lax.broadcasted_iota(jnp.int32, eye_shape, 0)
            target = (send_world - 1) * send_per - h + 2 * (h & (send_per - 1))
            eye = lax.broadcasted_iota(jnp.int32, eye_shape, 1) == target
        else:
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

    def load_bkv_levers(bkv_sem_idx, batch_idx, rows, levers):
        """`load_bkv` for the live body with `body_levers` (see above)."""
        nope_ref = bkv_nope_x2_ref.at[bkv_sem_idx, batch_idx]
        rope_ref = bkv_rope_x2_ref.at[bkv_sem_idx, batch_idx]
        rope_ref = rope_ref.at[pl.ds(0, rows * rope_ref.shape[0] // bkv_sz)]
        kv_len = kv_lens_ref[batch_start_seq_idx + batch_idx]
        zu = "zu" in levers
        if "tr" in levers:
            # Row r of the NOPE tile holds key r's 512 bytes as 128 words;
            # the fp8 tile wants each word to hold one byte column of four
            # consecutive keys. xs[j] = keys 4s + j (stride-4 rows).
            quarter = rows // 4
            xs = [nope_ref[pl.ds(j, quarter, stride=4), :] for j in range(4)]
            if zu:
                key4 = lax.broadcasted_iota(jnp.int32, xs[0].shape, 0) * 4
                xs = [
                    jnp.where(key4 < kv_len - j, x, jnp.uint32(0))
                    for j, x in enumerate(xs)
                ]
            lo16, hi16 = jnp.uint32(0x0000FFFF), jnp.uint32(0xFFFF0000)
            ev8, od8 = jnp.uint32(0x00FF00FF), jnp.uint32(0xFF00FF00)
            a0 = (xs[0] & lo16) | (xs[2] << 16)
            a2 = (xs[0] >> 16) | (xs[2] & hi16)
            a1 = (xs[1] & lo16) | (xs[3] << 16)
            a3 = (xs[1] >> 16) | (xs[3] & hi16)
            cols = [
                (a0 & ev8) | ((a1 & ev8) << 8),  # byte 0 of keys 4s..4s+3
                ((a0 >> 8) & ev8) | (a1 & od8),  # byte 1
                (a2 & ev8) | ((a3 & ev8) << 8),  # byte 2
                ((a2 >> 8) & ev8) | (a3 & od8),  # byte 3
            ]
            bkv_nope = jnp.concatenate(
                [pltpu.bitcast(c, jnp.float8_e4m3fn) for c in cols], axis=-1
            )
        else:
            words = nope_ref[pl.ds(0, rows)]
            if zu:
                key = lax.broadcasted_iota(jnp.int32, words.shape, 0)
                words = jnp.where(key < kv_len, words, jnp.uint32(0))
            bkv_nope = pltpu.bitcast(words, jnp.uint8).reshape(rows, nope_dim)
            bkv_nope = pltpu.bitcast(bkv_nope, jnp.float8_e4m3fn)
        bkv_rope = rope_keys(rope_ref[...], rows)
        bkv = jnp.concatenate([bkv_nope, bkv_rope], axis=-1)
        if bkv.shape[-1] < head_dim:
            bkv = jnp.pad(bkv, ((0, 0), (0, head_dim - bkv.shape[-1])))
        if not zu:
            k_span = lax.broadcasted_iota(jnp.int32, bkv.shape, 0)
            bkv = jnp.where(k_span < kv_len, bkv, 0)
        return bkv

    def rope_keys(words, rows):
        """Gathered SparseCore rope words -> [rows, 128] fp8 keys: the 64 rope
        bytes of each key, then zeros."""
        if packed_rope_rows:
            words = native_sc_gather.expand_packed_rope(words)
        keys = pltpu.bitcast(words, jnp.uint8).reshape(rows, 128)
        return pltpu.bitcast(keys, jnp.float8_e4m3fn)

    def load_bkv(bkv_sem_idx, batch_idx, rows=None, levers=()):
        # `rows` None = the whole bkv_sz tile (kv rungs / row widths narrow it).
        slice_sz = bkv_sz if rows is None else rows
        if levers:
            return load_bkv_levers(bkv_sem_idx, batch_idx, slice_sz, levers)
        nope_ref = bkv_nope_x2_ref.at[bkv_sem_idx, batch_idx]
        rope_ref = bkv_rope_x2_ref.at[bkv_sem_idx, batch_idx]
        return unpack_bkv(
            nope_ref,
            rope_ref,
            lambda: kv_lens_ref[batch_start_seq_idx + batch_idx],
            slice_sz=slice_sz,
        )

    def unpack_bkv(bkv_nope_ref, bkv_rope_ref, get_kv_len, slice_sz=bkv_sz):
        if turboquant:
            from vllm_torchtpu.kernels.mla.sparse import turboquant as sparse_tq

            return sparse_tq.unpack_tq_bkv(
                bkv_nope_ref,
                bkv_rope_ref,
                get_kv_len,
                bkv_sz=bkv_sz,
                rope_scale=rope_scale,
                head_dim=head_dim,
                slice_sz=slice_sz,
            )
        # slice_sz < bkv_sz reads only the rung the batch's longest row needs.
        if slice_sz == bkv_sz:
            bkv_nope = bkv_nope_ref[...]
        elif sparsecore_layout:
            bkv_nope = bkv_nope_ref.at[pl.ds(0, slice_sz), :][...]
        else:
            bkv_nope = bkv_nope_ref.at[
                pl.ds(0, slice_sz * kv_cache_utils.WORD_BYTES), :
            ][...]
        if sparsecore_layout:
            # Native SC returns one uint32[128] row per token. Bitcasting
            # expands the packed byte lanes before folding them into the
            # logical 512-byte NOPE vector.
            bkv_nope = pltpu.bitcast(bkv_nope, jnp.uint8)
        bkv_nope = bkv_nope.reshape(slice_sz, nope_dim)
        bkv_nope = pltpu.bitcast(bkv_nope, jnp.float8_e4m3fn)

        if slice_sz == bkv_sz:
            bkv_rope = bkv_rope_ref[...]
        elif sparsecore_layout:
            bkv_rope = bkv_rope_ref.at[pl.ds(0, slice_sz // rope_keys_per_row), :][...]
        else:
            bkv_rope = bkv_rope_ref.at[pl.ds(0, slice_sz), :][...]
        if sparsecore_layout:
            # The native gather's delta-swap produces four-token grouped
            # uint32[128] rows. Expanding their byte lanes recovers one
            # contiguous 128-byte row per selected token.
            bkv_rope = rope_keys(bkv_rope, slice_sz)
        else:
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
                store_out(bo_sem_idx, batch_idx, out)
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
            with_row_width(
                next_seq_idx,
                functools.partial(start_fetch_bkv_batch, next_seq_idx, next_bi_sem_idx),
            )

        bo_sem_idx = sem_ids_ref[1]
        sem_ids_ref[1] = lax.select(bo_sem_idx == 0, 1, 0)
        if xchg_steps:
            # One bo slot per grid step: a step never reuses a slot whose
            # pushes may still be in flight.
            bo_sem_idx = pl.program_id(0)

        def write_blse(batch_idx, m, l_sum):
            # log-sum-exp in the *unshifted* frame, so a peer holding a
            # disjoint slice of the same token's top-k can merge with
            # o = sum_r softmax(lse_r) * o_r without knowing our max.
            if not return_lse:
                return
            lse_col = m + jnp.log(l_sum)
            if is_dcp_mode or lse_mask_empty:
                kv_len = kv_lens_ref[batch_start_seq_idx + batch_idx]
                lse_col = jnp.where(kv_len > 0, lse_col, -jnp.inf)
            store_blse(bo_sem_idx, batch_idx, lse_col)

        # Wait for cur blocks if not ready yet
        wait_fetch_bq_batch(batch_start_seq_idx, bi_sem_idx)
        if bq_stage_ref is not None:
            q_head_step = min(num_q_heads, 8 * get_dtype_packing(bq_stage_ref.dtype))
            for h0 in range(0, num_q_heads, q_head_step):
                for c0 in range(0, o_dim, 128):
                    q_htd = jnp.stack(
                        [
                            bq_x2_ref[
                                bi_sem_idx,
                                :,
                                h * o_dim + c0 : h * o_dim + c0 + 128,
                            ]
                            for h in range(h0, h0 + q_head_step)
                        ]
                    )
                    q_staged = pltpu.einshape("htd->thd", q_htd)
                    bq_stage_ref[:, h0 : h0 + q_head_step, c0 : c0 + 128] = q_staged
        if bq_pe_stage_ref is not None:
            pe_head_step = min(
                num_q_heads, 8 * get_dtype_packing(bq_pe_stage_ref.dtype)
            )
            pe_stride = bq_pe_x2_ref.shape[-1] // num_q_heads
            pe_off = pe_stride - 128
            for h0 in range(0, num_q_heads, pe_head_step):
                raw_htd = jnp.stack(
                    [
                        bq_pe_x2_ref[
                            bi_sem_idx,
                            :,
                            h * pe_stride + pe_off : (h + 1) * pe_stride,
                        ]
                        for h in range(h0, h0 + pe_head_step)
                    ]
                )
                staged = pltpu.einshape("htd->thd", raw_htd)
                if pe_head_step == num_q_heads:
                    bq_pe_stage_ref[...] = staged
                else:
                    bq_pe_stage_ref[:, h0 : h0 + pe_head_step, :] = staged
        if not row_widths:
            wait_fetch_bkv_batch(batch_start_seq_idx, bi_sem_idx)

        # The multi-step exchange gives each step its own slot: no reuse wait.
        @pl.when(pl.program_id(0) >= (pl.num_programs(0) if xchg_steps else 2))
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

        def pair_finish(k, par, p, l_sum, m, levers):
            """PV, normalise and stores of token pair k (staged in slot par)."""
            h = num_q_heads
            for j in range(2):
                kv = kv_stage_ref.at[par, j, pl.ds(0, p.shape[1])][...]
                p_j = p[j * h : (j + 1) * h]
                l_j = l_sum[j * h : (j + 1) * h]
                m_j = m[j * h : (j + 1) * h]
                out = attention_step2_pv(p_j, kv, l_j, levers)
                store_out(bo_sem_idx, 2 * k + j, out)
                write_blse(2 * k + j, m_j, l_j)

        def run_pairs(rows, levers):
            """Body lever "pair": QK of tokens 2k, 2k+1 stacked into one
            [2 * heads, w] score tile with one row max / exp / sum, their
            unpacked KV staged in `kv_stage_ref[k % 2]`; pair k's PV runs
            after pair k + 1's softmax and reads its KV back from VMEM."""
            assert batch_size % 2 == 0
            h = num_q_heads
            prev = None
            for k in range(batch_size // 2):
                par = k % 2
                t0, t1 = 2 * k, 2 * k + 1
                kv_len0 = kv_lens_ref[batch_start_seq_idx + t0]
                kv_len1 = kv_lens_ref[batch_start_seq_idx + t1]
                kv0 = load_bkv(bi_sem_idx, t0, rows, levers)
                kv1 = load_bkv(bi_sem_idx, t1, rows, levers)
                w = kv0.shape[0]
                kv_stage_ref.at[par, 0, pl.ds(0, w)][...] = kv0
                kv_stage_ref.at[par, 1, pl.ds(0, w)][...] = kv1
                q0 = load_bq(bi_sem_idx, t0)
                q1 = load_bq(bi_sem_idx, t1)
                s = jnp.concatenate(
                    [
                        jnp.einsum(
                            "nd,md->nm", q0, kv0, preferred_element_type=jnp.float32
                        ),
                        jnp.einsum(
                            "nd,md->nm", q1, kv1, preferred_element_type=jnp.float32
                        ),
                    ],
                    axis=0,
                )
                s *= sm_scale
                if k_scale != 1.0:
                    s *= k_scale
                pair_row = lax.broadcasted_iota(jnp.int32, s.shape, 0)
                pair_lim = jnp.where(pair_row < h, kv_len0, kv_len1)
                pair_span = lax.broadcasted_iota(jnp.int32, s.shape, 1)
                s = jnp.where(pair_span < pair_lim, s, jnp.finfo(jnp.float32).min)
                m = jnp.max(s, axis=1, keepdims=True)
                p = jnp.exp(s - m)
                l_sum = jnp.sum(p, axis=1, keepdims=True)
                if prev is not None:
                    pair_finish(k - 1, *prev, levers)
                prev = (par, p, l_sum, m)
            assert prev is not None
            pair_finish(batch_size // 2 - 1, *prev, levers)

        def run_quad(rows, levers):
            """Decode lever "quad": the step's bsz tokens' QK scores stacked
            into one [bsz * heads, w] tile (row max / exp / sum per row),
            their unpacked KV staged in `kv_stage_ref[0]` and read back by
            the PVs after the softmax."""
            h = num_q_heads
            scores = []
            kv_lens = []
            w = None
            for t in range(batch_size):
                kv_lens.append(kv_lens_ref[batch_start_seq_idx + t])
                kv = load_bkv(bi_sem_idx, t, rows, levers)
                w = kv.shape[0]
                kv_stage_ref.at[0, t, pl.ds(0, w)][...] = kv
                q = load_bq(bi_sem_idx, t)
                scores.append(
                    jnp.einsum("nd,md->nm", q, kv, preferred_element_type=jnp.float32)
                )
            s = jnp.concatenate(scores, axis=0)
            s *= sm_scale
            if k_scale != 1.0:
                s *= k_scale
            row = lax.broadcasted_iota(jnp.int32, s.shape, 0)
            lim = jnp.full(s.shape, kv_lens[batch_size - 1], jnp.int32)
            for t in range(batch_size - 2, -1, -1):
                lim = jnp.where(row < (t + 1) * h, kv_lens[t], lim)
            span = lax.broadcasted_iota(jnp.int32, s.shape, 1)
            s = jnp.where(span < lim, s, jnp.finfo(jnp.float32).min)
            m = jnp.max(s, axis=1, keepdims=True)
            p = jnp.exp(s - m)
            l_sum = jnp.sum(p, axis=1, keepdims=True)
            for t in range(batch_size):
                kv = kv_stage_ref.at[0, t, pl.ds(0, w)][...]
                out = attention_step2_pv(
                    p[t * h : (t + 1) * h], kv, l_sum[t * h : (t + 1) * h], levers
                )
                store_out(bo_sem_idx, t, out)
                write_blse(t, m[t * h : (t + 1) * h], l_sum[t * h : (t + 1) * h])

        def xqk_row_to_col(row):
            """[1, heads] -> [heads, 1] exactly (one live entry per row)."""
            h = num_q_heads
            eye = lax.broadcasted_iota(jnp.int32, (h, h), 0) == (
                lax.broadcasted_iota(jnp.int32, (h, h), 1)
            )
            return jnp.max(
                jnp.where(eye, jnp.broadcast_to(row, (h, h)), -jnp.inf),
                axis=1,
                keepdims=True,
            )

        def xqk_step1(q, kv, kv_len):
            st = jnp.einsum("md,nd->mn", kv, q, preferred_element_type=jnp.float32)
            st *= sm_scale
            if k_scale != 1.0:
                st *= k_scale
            xqk_key = lax.broadcasted_iota(jnp.int32, st.shape, 0)
            st = jnp.where(xqk_key < kv_len, st, jnp.finfo(jnp.float32).min)
            m = jnp.max(st, axis=0, keepdims=True)  # [1, heads]
            p = jnp.exp(st - m)
            l_sum = jnp.sum(p, axis=0, keepdims=True)  # [1, heads]
            return p, l_sum, m

        def xqk_step2(p, kv, l_sum, levers):
            if "pv512" in levers and split_q:
                kv = kv[:, :o_dim]
            pv = jnp.einsum("mn,md->nd", p, kv, preferred_element_type=jnp.float32)
            if k_scale != 1.0:
                pv *= k_scale
            l_col = xqk_row_to_col(l_sum)
            if q_dtype == jnp.float32:
                return lax.div(pv, l_col)
            return (pv * pl.reciprocal(l_col, approx=True)).astype(q_dtype)

        def xqk_write_blse(batch_idx, m, l_sum):
            if not return_lse:
                return
            lse_row = m + jnp.log(l_sum)  # [1, heads]
            if is_dcp_mode or lse_mask_empty:
                # As `write_blse`: a token this rank owns none of weighs 0.
                kv_len = kv_lens_ref[batch_start_seq_idx + batch_idx]
                lse_row = jnp.where(kv_len > 0, lse_row, -jnp.inf)
            if lse_lane_dense and not send:
                blse_x2_ref.at[bo_sem_idx][pl.ds(batch_idx, 1), :] = lse_row
            else:
                store_blse(bo_sem_idx, batch_idx, xqk_row_to_col(lse_row))

        def run_steps_xqk(rows, levers):
            """Body lever "xqk": per token s^T [w, heads], token t's softmax
            overlapping token t - 1's PV, as `run_steps`."""
            prev = None
            for batch_idx in range(batch_size):
                kv_len = kv_lens_ref[batch_start_seq_idx + batch_idx]
                bkv = load_bkv(bi_sem_idx, batch_idx, rows, levers)
                bq = load_bq(bi_sem_idx, batch_idx)
                p, l_sum, m = xqk_step1(bq, bkv, kv_len)
                if prev is not None:
                    out = xqk_step2(prev[0], prev[1], prev[2], levers)
                    store_out(bo_sem_idx, batch_idx - 1, out)
                    xqk_write_blse(batch_idx - 1, prev[3], prev[2])
                prev = (p, bkv, l_sum, m)
            out = xqk_step2(prev[0], prev[1], prev[2], levers)
            store_out(bo_sem_idx, batch_size - 1, out)
            xqk_write_blse(batch_size - 1, prev[3], prev[2])

        def run_steps(rows=None, levers=()):
            if turboquant:
                from vllm_torchtpu.kernels.mla.sparse import turboquant as sparse_tq

                # TPU_SPARSE_MLA_TQ_PIPELINE: the whole batch as one software
                # pipeline (bitwise the same results as the bounded loop).
                run_tq = (
                    sparse_tq.run_tq_batch_pipelined
                    if turboquant_pipeline
                    else sparse_tq.run_tq_batch
                )
                run_tq(
                    batch_size=batch_size,
                    batch_start_seq_idx=batch_start_seq_idx,
                    bi_sem_idx=bi_sem_idx,
                    bo_sem_idx=bo_sem_idx,
                    split_q=split_q,
                    kv_lens_ref=kv_lens_ref,
                    bq_x2_ref=bq_x2_ref,
                    bq_pe_x2_ref=bq_pe_x2_ref,
                    load_bq=load_bq,
                    bkv_nope_x2_ref=bkv_nope_x2_ref,
                    bkv_rope_x2_ref=bkv_rope_x2_ref,
                    bo_x2_ref=bo_x2_ref,
                    write_blse=write_blse,
                    bkv_sz=bkv_sz,
                    rope_scale=rope_scale,
                    sm_scale=sm_scale,
                    q_dtype=q_dtype,
                    o_dim=o_dim,
                    rows=rows,
                    store_out=store_out if send else None,
                    load_q_pe=load_q_pe_128 if split_q else None,
                    bq_stage_ref=bq_stage_ref,
                    fuse_qk=True if turboquant_fuse_qk else None,
                )
                return
            if "pair" in levers:
                return run_pairs(rows, levers)
            if "quad" in levers:
                return run_quad(rows, levers)
            if "xqk" in levers:
                return run_steps_xqk(rows, levers)
            prev_p = None
            prev_bkv = None
            prev_l_sum = None
            prev_m = None
            prev_out = None

            for batch_idx in range(batch_size):
                kv_len = kv_lens_ref[batch_start_seq_idx + batch_idx]
                bkv = load_bkv(bi_sem_idx, batch_idx, rows, levers)
                bq = load_bq(bi_sem_idx, batch_idx)

                if prev_out is not None and "noinf" not in levers:
                    # Artificial dependency: limits LLO's QK runahead so the
                    # MXU and VPU interleave. jnp.where stops XLA folding it
                    # away; prev_out won't be inf in practice.
                    dep = prev_out
                    if dep.shape != bq.shape:  # "pv512": a NOPE-wide output
                        dep = dep[:, :1]
                    bq = jnp.where(dep == jnp.inf, dep, bq)

                p, l_sum, m = attention_step1_qk_softmax(bq, bkv, kv_len)

                if prev_p is not None:
                    assert prev_bkv is not None
                    assert prev_l_sum is not None
                    out = attention_step2_pv(prev_p, prev_bkv, prev_l_sum, levers)

                    # Store output from acc to bo.
                    store_out(bo_sem_idx, batch_idx - 1, out)
                    write_blse(batch_idx - 1, prev_m, prev_l_sum)
                    prev_out = out

                prev_p = p
                prev_bkv = bkv
                prev_l_sum = l_sum
                prev_m = m

            # end of pipelining loop
            out = attention_step2_pv(prev_p, prev_bkv, prev_l_sum, levers)
            store_out(bo_sem_idx, batch_size - 1, out)
            write_blse(batch_size - 1, prev_m, prev_l_sum)

        if group_tab_ref is not None:
            # Live groups (DCP mixed buckets): the step's live atom blocks size
            # the body (`live_widths`) and `body_levers` pick its form. Rows
            # past each token's kv_len are zeroed / masked, and an all-empty
            # step's lse is -inf (`is_dcp_mode` / `lse_mask_empty`).
            if live_widths:
                assert live_nope_hbm_ref is not None
                atom_rows = live_nope_hbm_ref.shape[2]
                need = group_tab_ref[batch_start_seq_idx // batch_size] * (
                    atom_rows * nope_tokens_per_row
                )
                lower = None
                for width in tuple(live_widths) + (bkv_sz,):
                    fits = (
                        need <= width
                        if lower is None
                        else (need > lower) & (need <= width)
                    )
                    pl.when(fits)(
                        functools.partial(run_steps, width, tuple(body_levers))
                    )
                    lower = width
            else:
                run_steps(bkv_sz, tuple(body_levers))
        elif is_dcp_mode:
            batch_max_kv_len = get_batch_max_kv_len(batch_start_seq_idx)

            @pl.when(batch_max_kv_len == 0)
            def _zero_batch():
                # o_dim and store_blse keep split-q and lane-dense lse working.
                zero_out = jnp.zeros((num_q_heads, o_dim), dtype=q_dtype)
                neg_inf_lse = jnp.full((num_q_heads, 1), -jnp.inf, dtype=jnp.float32)
                for batch_idx in range(batch_size):
                    store_out(bo_sem_idx, batch_idx, zero_out)
                    if return_lse:
                        store_blse(bo_sem_idx, batch_idx, neg_inf_lse)

            if row_widths:

                def wait_and_run(rows):
                    # Every batch started a fetch of one width; wait on it
                    # even when the batch is all-empty.
                    wait_fetch_bkv_batch(batch_start_seq_idx, bi_sem_idx, rows)
                    pl.when(batch_max_kv_len > 0)(
                        functools.partial(
                            run_steps,
                            bkv_sz if rows is None else rows,
                            tuple(body_levers),
                        )
                    )

                with_row_width(batch_start_seq_idx, wait_and_run)
            else:
                lo = 0
                for i, rung in enumerate(kv_rungs):
                    hi_ok = True if i == len(kv_rungs) - 1 else batch_max_kv_len <= rung
                    pl.when((batch_max_kv_len > lo) & hi_ok)(
                        functools.partial(run_steps, rung)
                    )
                    lo = rung
        elif row_widths:

            def wait_and_run(rows):
                wait_fetch_bkv_batch(batch_start_seq_idx, bi_sem_idx, rows)
                run_steps(bkv_sz if rows is None else rows, tuple(body_levers))

            with_row_width(batch_start_seq_idx, wait_and_run)
        else:
            run_steps(None, tuple(body_levers))
        if capped_windows is not None and "fxskip" in body_levers:
            # "fxskip": the fix-up only where some token overflows bkv_sz.
            fix_base = batch_start_seq_idx
            fix_need = kv_lens_ref[fix_base]
            for b in range(1, batch_size):
                fix_need = jnp.maximum(fix_need, kv_lens_ref[fix_base + b])
            need_fix = fix_need > bkv_sz
            pl.when(need_fix)(
                functools.partial(fixup_capped_overflow, bi_sem_idx, bo_sem_idx)
            )
        elif capped_windows is not None:
            fixup_capped_overflow(bi_sem_idx, bo_sem_idx)
        start_send_bo_batch(batch_start_seq_idx, bo_sem_idx)
        if lse_fill and not send and not nofill:
            # The sentinel fill must land before this step's rows overwrite it.
            @pl.when(pl.program_id(0) == 0)
            def _():
                fill_copy().wait()

        if return_lse:
            _send_blse_batch(batch_start_seq_idx, bo_sem_idx)

    ### ------- Kernel start ------- ###

    # With `lse_fill` the grid has at least one step even when no row is
    # live; such a step only lays down the sentinel.
    has_work = end_seq_idx > start_seq_idx if lse_fill else True

    if lse_fill:

        @pl.when(pl.program_id(0) == 0)
        def _fill_lse():
            sentinel = -jnp.inf if lse_mask_empty else jnp.finfo(jnp.float32).min
            if fault == "skip_lse_fill":
                sentinel = 0.0  # positive control: a wrong sentinel
            assert fill_ref is not None
            fill_ref[...] = jnp.full(fill_ref.shape, sentinel, jnp.float32)
            if send:
                return  # VMEM only: the word build reads it.
            if nofill:
                # The only step stores every row; the fill is needed only
                # when there is no work (no step stores anything).
                @pl.when(jnp.logical_not(has_work))
                def _():
                    fill_copy().start()
                    fill_copy().wait()

                return
            fill_copy().start()

            @pl.when(jnp.logical_not(has_work))
            def _():
                fill_copy().wait()

    @pl.when(jnp.logical_and(batch_start_seq_idx == start_seq_idx, has_work))
    def prologue():
        if window_runs_ref is not None:
            copies = _window_load_copies()
            for cp in copies:
                cp.start()
            for cp in copies:
                cp.wait()
        start_fetch_bq_batch(batch_start_seq_idx, 0)
        with_row_width(
            batch_start_seq_idx,
            functools.partial(start_fetch_bkv_batch, batch_start_seq_idx, 0),
        )

    if xchg_steps:
        pl.when(pl.program_id(0) == 0)(xchg_signal)
    elif xchg:
        if xchg_merge and fault in ("send_peer_misorder", "send_peer_drop"):
            # Test only: a slot nobody writes reads NaN (before any peer can
            # push: they wait for this rank's barrier signal).
            assert recv_v_ref is not None
            recv_v_ref[...] = jnp.full(recv_v_ref.shape, 0x7FC0, jnp.int16)
        # One grid step: the collective section is unconditional (every rank
        # signals, pushes and counts every block, with or without work).
        xchg_signal()
        if fault == "send_xchg_entry_wait":
            pl.semaphore_wait(pltpu.get_barrier_semaphore(), send_world)

    if lse_fill:
        pl.when(has_work)(process)
    else:
        process()

    is_last = pl.program_id(0) == pl.num_programs(0) - 1
    if xchg_steps:
        pl.when(is_last)(xchg_steps_finish)
    elif xchg:
        build_send_lse_words()
        xchg_round()
        if xchg_merge:
            xchg_merge_store()
    elif send:
        # Every token's lse is in `fill_ref` now; the words overlap the last
        # partial DMA.
        @pl.when(is_last)
        def _send_words():
            build_send_lse_words()
            send_words_copy().start()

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

    if not xchg_steps:  # The multi-step exchange waits them before its merge.
        pl.when(jnp.logical_and(batch_end_seq_idx == end_seq_idx - 1, has_work))(
            epilogue
        )

    if send and not xchg:
        pl.when(is_last)(lambda: send_words_copy().wait())

    ### ------- Kernel end ------- ###


# TPU_DCP_MLA_PIECE_ORDER values (see `out_pieces_order`).
PIECE_ORDERS = ("barrier", "edge", "small_barrier", "none")


def _order_zero(x: jax.Array) -> jax.Array:
    """An int32 0 that XLA cannot fold, read from one element of `x`."""
    v = lax.slice(x, (0,) * x.ndim, (1,) * x.ndim).reshape(())
    # False for every float, NaN included; not foldable without knowing v.
    return ((v != v) & (v == v)).astype(jnp.int32)


def merge_pieces_supported(num_tokens: int, chunk_size: int, pieces: int) -> bool:
    """Whether `out_pieces=pieces` applies to a `num_tokens` bucket attended in
    `chunk_size` chunks: several whole chunks, and pieces that are whole chunks
    or split one evenly (a piece is then that chunk's output)."""
    if pieces <= 1 or num_tokens <= chunk_size or num_tokens % chunk_size:
        return False
    if num_tokens % pieces:
        return False
    rows = num_tokens // pieces
    return rows % chunk_size == 0 or chunk_size % rows == 0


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
        "sparsecore_gather_early_dma",
        "sparsecore_gather_ring_buffers",
        "small_chunk_tokens",
        "small_chunk_batch_size",
        "small_chunk_live_gather",
        "small_chunk_gather_atoms",
        "live_gather_all_chunks",
        "topk_cap",
        "is_dcp_mode",
        "capped_live_rows",
        "lse_lane_dense",
        "lse_mask_empty",
        "fused_window_prep",
        "mixed_live_gather",
        "mixed_live_widths",
        "mixed_body_levers",
        "mixed_body_small_levers",
        "mixed_body_small_max_tokens",
        "lse_in_kernel",
        "prologue_fault",
        "kv_write_fault",
        "mixed_fused_prep",
        "decode_row_widths",
        "decode_body_levers",
        "plain_body_levers",
        "send_world",
        "send_exchange",
        "out_pieces",
        "out_pieces_fault",
        "out_pieces_gather_first",
        "packed_rope",
        "packed_gather",
        "out_vmem",
        "q_vmem",
        "gather_window_cache",
        "gather_window_direct",
        "gather_window_far_pages",
        "gather_window_split",
        "out_pieces_order",
        "turboquant",
        "turboquant_pipeline",
        "turboquant_fuse_qk",
    ),
)
def sparse_ragged_paged_attention(
    q: jax.Array,  # [max_num_tokens, actual_num_q_heads, head_dim]
    # TensorCore: u8[pages, page_size, 4, 128].
    # SparseCore: u32[pages, page_size, 128].
    cache_kv_nope: jax.Array,
    # TensorCore: u8[pages, page_size/4, 4, 128].
    # SparseCore: u32[pages, page_size/4, 128] (page_size/8 with packed_rope).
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
    attention_kernel_batch_size: int = DEFAULT_ATTENTION_KERNEL_BATCH_SIZE,
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
    return_lse: bool = False,
    cache_layout: str = TENSORCORE_CACHE_LAYOUT,
    sparsecore_atoms_per_batch: int = 16,
    sparsecore_gather_wait_mode: str = "overlap_rope",
    sparsecore_gather_pipelined: bool = True,
    sparsecore_gather_early_dma: bool = False,
    sparsecore_gather_ring_buffers: int = 0,
    small_chunk_tokens: int = 16,
    small_chunk_batch_size: int | None = 1,
    small_chunk_live_gather: bool = True,
    small_chunk_gather_atoms: int = 1,
    live_gather_all_chunks: bool = True,
    topk_cap: int | None = None,
    is_dcp_mode: bool = False,
    capped_live_rows: bool = False,
    q_pe: jax.Array | None = None,
    lse_lane_dense: bool = False,
    lse_mask_empty: bool = False,
    fused_window_prep: bool = False,
    mixed_live_gather: bool = False,
    mixed_live_widths: tuple[int, ...] = (),
    mixed_body_levers: tuple[str, ...] = (),
    mixed_body_small_levers: tuple[str, ...] = (),
    mixed_body_small_max_tokens: int = MIXED_BODY_MAX_SKIP_TOKENS,
    q_rope_table: jax.Array | None = None,
    lse_in_kernel: bool = False,
    prologue_fault: str | None = None,
    kv_write: jax.Array | tuple[jax.Array, jax.Array, jax.Array] | None = None,
    kv_write_fault: str | None = None,
    mixed_fused_prep: bool = False,
    decode_row_widths: tuple[int, ...] = (),
    send_world: int = 0,
    out_pieces: int = 0,
    decode_body_levers: tuple[str, ...] = (),
    plain_body_levers: tuple[str, ...] = (),
    out_pieces_fault: str | None = None,
    out_pieces_gather_first: bool = False,
    send_exchange: tuple | None = None,
    send_peer: jax.Array | None = None,
    send_recv_in: jax.Array | None = None,
    packed_rope: bool = False,
    packed_gather: bool = False,
    out_vmem: int = 0,
    q_vmem: bool = False,
    gather_window_cache: bool = False,
    gather_window_direct: bool = False,
    gather_window_far_pages: int = 0,
    gather_window_split: bool = False,
    out_pieces_order: str = "barrier",
    turboquant: bool = False,
    turboquant_pipeline: bool = False,
    turboquant_fuse_qk: bool = False,
) -> jax.Array | tuple[jax.Array, ...]:
    """MLA Ragged paged attention that supports mixed prefill and decode.

    `plain_body_levers` (TPU_SPARSE_MLA_PLAIN_BODY_LEVERS; uncapped non-DCP
    SparseCore split-q calls larger than `small_chunk_tokens`): the bitwise
    body levers (`PLAIN_BODY_LEVERS`, see `_attention_kernel`) on the plain body.

    `decode_row_widths` (TPU_MLA_DECODE_ROW_WIDTHS; capped path, chunks that
    do not take the live-group prep): ascending multiples of 128 below
    `topk_cap`; each grid step fetches and attends only the first w rows of
    its tokens' window-0 tiles, w the smallest width covering the batch's
    largest kv_len (all rows when none does). Same results bit for bit.

    Args:
      q: concatenated all sequences' queries.
      cache_kv_nope: the current kv cache for nope.
      cache_kv_rope: the current kv cache for rope.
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
        overlaps ROPE work.
      sparsecore_gather_pipelined: Whether to pipeline native SparseCore gather
        serving.
      sparsecore_gather_early_dma: Native SparseCore gather: start the
        live-vector, first index block and KV write destination DMAs before
        the `kv_write` phase (`dsa_gather_native_sc(early_dma=...)`).
      sparsecore_gather_ring_buffers: Non-DCP native SparseCore gather of
        chunks that do not take the small-chunk live gather: atoms in flight
        per subcore (`dsa_gather_native_sc(ring_buffers=...)`) where the
        resolved atoms per batch allow it; 0 = the pipelined gather. Same rows.
      small_chunk_tokens: Chunks of at most this many tokens (the decode
        bucket) take the small-chunk path below; 0 disables it. Full
        `gather_and_attention_chunk_size` prefill chunks are unaffected.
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
      is_dcp_mode: whether to enable DCP mode (skips gather and attention compute
        for padding and uses dynamic KV cache slice sizing).
      capped_live_rows: With `topk_cap`, the native gather also skips each
        (window, token) row's 64-slot atoms past its live count; the kernel
        never reads those slots (`kv_len` masks), so outputs are unchanged.
        Plain capped window-prep path only: `fused_window_prep` (decode) and
        `mixed_live_gather` (live-group) calls already bound their gathers and
        ignore it.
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
      lse_mask_empty: With `return_lse`, a token with no live top-k entry
        (all -1, kv_len 0) gets lse = -inf and output 0 from the kernel itself,
        and rows the grid never reaches keep -inf, so a DCP caller needs no
        dummy key or owns mask (`topk_indices` may hold all-empty rows).
      fused_window_prep: With `topk_cap` and a single chunk of at most
        `FUSED_PREP_MAX_TOKENS` tokens (decode buckets), build the window
        indices and the gather's live bound in one Pallas call
        (`prepare_capped_window_fused`). Same gathered rows. Requires
        `lse_mask_empty` (kv_len 0 rows are handed to the kernel as-is).
      mixed_live_gather: With `topk_cap`, buckets of more than
        `FUSED_PREP_MAX_TOKENS` tokens (mixed / prefill), where
        `live_group_supported` holds: lay window 0 out by 64-row atom block
        per attention grid step (`prepare_capped_window_live`), gather only
        each grid step's live blocks (cdiv(max kv_len, 64) of them) and fetch
        only those into the kernel. Same outputs; decode buckets unaffected.
      mixed_live_widths: With `mixed_live_gather` taken: ascending row widths
        (multiples of 128 below `topk_cap`); a grid step whose live atoms fit
        a width runs its attention body on that many rows of each token's
        tile instead of `topk_cap`. Same outputs.
      mixed_body_levers: With `mixed_live_gather` taken: attention-body
        rewrites of the live grid steps (`MIXED_BODY_LEVERS`, documented at
        `_attention_kernel`). `MIXED_BODY_DEFAULT` is bitwise-identical.
        They apply to buckets of more than `MIXED_BODY_MAX_SKIP_TOKENS`
        tokens.
      mixed_body_small_levers: The same for the live-group buckets of at most
        `MIXED_BODY_MAX_SKIP_TOKENS` tokens, which otherwise run the plain
        body. `MIXED_BODY_SMALL_DEFAULT` is bitwise-identical.
      q_rope_table: In-kernel q rope (TPU_MLA_DECODE_PROLOGUE; split q only).
        `q_pe` is then the raw, un-roped q head view `[tokens, heads, 256]`
        (nope 192 | rope 64, NeoX half-split rope order) and this is f32
        `[tokens, 2, 128]`: C = [cos, cos, cos, cos], S = [-sin, sin, -sin,
        sin] of each token's position. The kernel ropes q_pe in VMEM; same
        scores and outputs as the caller roping q_pe in bf16.
      lse_in_kernel: With `return_lse`, `lse_lane_dense` and a single chunk:
        the kernel owns the lse output and lays the sentinel down itself (no
        XLA-initialised aliased input). Same values on every row.
      prologue_fault: test-only fault injection (`PROLOGUE_FAULTS`, and
        `SEND_FAULTS` with `send_world`).
      kv_write: TPU_MLA_KV_WRITE_IN_GATHER, calls one capped gather serves:
        fused-prep decode buckets, and live-group buckets of one chunk
        (`live_group_one_gather`) of at most
        `native_sc_gather.MAX_WRITE_TOKENS` tokens.
        `(dst_rows i32[T], nope_rows u32[T, 128], rope_rows u32[T, 32])`, this
        step's tokens packed for the SparseCore caches, or the same in
        `native_sc_gather.pack_write_rows`' one-operand u32[3 * Tp, 128] form
        (rope_rows u32[T, 16] with `packed_rope`).
        The SparseCore gather writes them into both caches in place before it
        gathers (see `native_sc_gather.dsa_gather_native_sc`), and the updated
        caches are returned after the other outputs.
      kv_write_fault: test-only (`native_sc_gather.WRITE_FAULTS`).
      mixed_fused_prep: With `mixed_live_gather` taken and
        `mixed_fused_prep_supported`: build kv_lens, the group table and the
        live-group window rows in one call that reads the top-k as 128-lane
        rows and writes one window array per chunk
        (`prepare_capped_window_live_fused`). Same rows, kv_lens and table.
      send_world: TPU_DCP_MLA_SEND_LAYOUT. With `lse_in_kernel` taking effect
        (lane-dense lse, one chunk) and split q, on `send_layout_supported`
        geometry: the kernel writes the DCP merge's packed real-rows send
        buffer (`SEND_PAD_ROWS`) for a group of `send_world` ranks, returned
        in place of the lse; the attention output is then not written.
      send_exchange: TPU_MLA_FUSED_SMALL_A2A. `(axis, lane_axis or None[,
        vmem_limit_bytes[, hbm_pin]])` of the (lane, DCP) mesh (the call's
        scoped VMEM, default SEND_EXCHANGE_VMEM_LIMIT_BYTES; which array
        operands are pinned to HBM: True = all (default), False = none, or a
        tuple of SEND_EXCHANGE_PIN_ROLES), with `send_world` on a bucket the
        attention grid walks in one step, inside a shard_map: the kernel also
        runs the DCP exchange (see SEND_SLAB_ROW0) and returns the receive
        buffer int16
        `[send_world * block, V]` -- `small_all_to_all(send, row0=
        SEND_SLAB_ROW0)`'s, bit for bit, in every row it writes -- in place of
        the send buffer. `send_peer`: int32 [2], this rank's (DCP index,
        lane) as data. `send_recv_in` (optional): a buffer of that shape the
        result aliases (rows the exchange does not write keep its values).
        In merge mode (a fifth entry True; `send_peer` then int32 [3], the
        real-token count last) on a bucket the grid walks in several steps
        (TPU_MLA_FUSED_XCHG_MAX_TOKENS), the kernel returns the merged rows'
        words int16 `[T * L, V]`: `small_all_to_all(send, merge_live=,
        live_rows=)`'s merge of the send-layout kernel's buffer, bit for bit.
      out_pieces: TPU_DCP_MLA_MERGE_PIECES. With `return_lse`,
        `lse_lane_dense` and `lse_mask_empty`, several chunks, and `out_pieces`
        equal token pieces that are whole chunks or divide one
        (`merge_pieces_supported`): each piece's chunks write their outputs and
        lse into the piece's own buffers instead of threading one q-aliased
        buffer through every chunk, and the result is their concatenation.
        Every row the grid writes is bit-identical; rows it never reaches
        (past the real tokens) keep lse -inf but no longer hold q's values
        (a merge weights them 0 either way). What changes is the dependency:
        piece k's rows come from piece k's chunks alone, so a consumer of
        exactly that piece (the chunked DCP merge's reduce-scatter k) need not
        wait for the later chunks.
      out_pieces_fault: test-only: "swap" exchanges pieces 0 and 1.
      out_pieces_gather_first: With `out_pieces` taken: issue every chunk's
        gather before any attention and tie the gathers of the chunks after
        piece 0 to piece 0's buffers with an optimization barrier. Same values.
      out_pieces_order: With `out_pieces` taken, how piece k's first attention
        call waits for piece k-1's (`PIECE_ORDERS`): "edge" adds a zero read
        from piece k-1's lse to its scalar prefetch (pieces of several chunks;
        one-chunk pieces keep the barrier); "barrier" (default) and
        "small_barrier" use optimization barriers; "none" nothing. Same values.
      packed_rope: SparseCore layout only. `cache_kv_rope` stores each token's
        rope in 16 words, eight tokens per row
        (`SparseMLAKVCacheSpec.packed_rope`); the gather expands it to the
        padded rows the attention body reads, so the scores are unchanged.
        `kv_write` then writes 16-word rope tokens.
      packed_gather: TPU_SPARSE_MLA_GATHER_PACKED_ROPE. On live-group chunks
        (`mixed_live_gather`), and on every chunk of an uncapped non-DCP
        SparseCore call, the gather writes each key's 64 rope bytes
        without the 64-byte zero tail, eight keys per row, and the attention
        kernel restores the tail in VMEM (`native_sc_gather.expand_packed_rope`).
        Half the gathered rope bytes cross HBM; every score is unchanged.
        Other chunks keep the padded rows.
      gather_window_cache: TPU_PREFILL_GATHER_WINDOW_CACHE. On live-group
        chunks with the fused prep (`mixed_fused_prep`) and no `kv_write`,
        each chunk's gather copies the request's newest
        `native_sc_gather.WINDOW_ROWS` cache rows into Spmem once, serves
        the 16-slot streams whose live keys all lie there from that copy and
        skips streams without a live key. Every live key's bytes are unchanged.
        On the uncapped non-DCP SparseCore path the same gather replaces the
        ring gather wherever that would run (`plain_window_gather_supported`),
        on `prepare_physical_window_rows`' rows.
      gather_window_direct: TPU_PREFILL_GATHER_WINDOW_DIRECT. With the window
        cache on the uncapped non-DCP path, each attention call also copies
        the chunk's window into VMEM and fills every token's run of
        consecutive newest picks (`window_run_descriptors`) from it instead
        of reading those gathered rows back from HBM. Same bytes per slot.
      gather_window_far_pages: TPU_PREFILL_GATHER_WINDOW_FAR_PAGES. With the
        window cache on the uncapped non-DCP path, that many of each chunk's
        window pages hold its most-picked older pages instead of the oldest
        pages of its newest band (`_plain_windows`). Same bytes per slot.
      gather_window_split: TPU_PREFILL_GATHER_WINDOW_SPLIT. With the window
        cache on the uncapped non-DCP path, each SparseCore serves one half of
        every token's slots from a window of its own: the newer half from the
        window above, the older half from the pages its picks lie on most
        (`_plain_windows(split=True)`). Same bytes per slot.
      out_vmem: TPU_DCP_MLA_OUT_VMEM_MAX_TOKENS. The attention call's scoped
        VMEM in bytes (0 = off). With `return_lse`, `lse_lane_dense` and
        `lse_mask_empty` on a single chunk, and without `lse_in_kernel`
        taking effect, `send_world` or `out_pieces`: the output and lse are
        VMEM arrays, where the DCP merge's rescale reads them, instead of HBM
        arrays XLA copies into VMEM after the lse all-gather. The rest of
        VMEM is XLA's, to hold them beside the call; the call's other array
        operands are pinned to HBM. The output no longer aliases q, so rows
        the grid never reaches hold no defined value; their lse stays -inf,
        so a DCP merge weights them 0. Every row the grid writes is
        bit-identical.
      turboquant_pipeline: TPU_SPARSE_MLA_TQ_PIPELINE, with `turboquant`. The
        TurboQuant body runs each grid step's tokens as one unrolled software
        pipeline (token b's unpack, QK and softmax ahead of token b - 1's PV,
        as the FP8 body) instead of a two-token loop whose every iteration
        waits out its matmul and cross-lane latencies. Bit-identical.

    Returns:
      The output of attention, or `(output, lse)` when `return_lse` is set.
      `lse` is f32[max_num_tokens, actual_num_q_heads]. With `kv_write`, the
      updated `(cache_kv_nope, cache_kv_rope)` follow.
    """
    if cache_layout not in (TENSORCORE_CACHE_LAYOUT, SPARSECORE_CACHE_LAYOUT):
        raise ValueError(
            f"cache_layout must be {TENSORCORE_CACHE_LAYOUT!r} or "
            f"{SPARSECORE_CACHE_LAYOUT!r}, got {cache_layout!r}"
        )
    if out_pieces_order not in PIECE_ORDERS:
        raise ValueError(f"unknown out_pieces_order {out_pieces_order!r}")
    sparsecore_layout = cache_layout == SPARSECORE_CACHE_LAYOUT
    _, nope_tokens_per_row = _nope_words_and_packing(
        turboquant=turboquant, sparsecore_layout=sparsecore_layout
    )
    # Tokens per ROPE cache row: four padded 128-byte rows, or eight packed.
    rope_tokens_per_row = 8 if packed_rope else 4
    if turboquant and rope_tokens_per_row != 4:
        raise ValueError(
            "TurboQuant sparse MLA requires 4 tokens per ROPE row (128 B/token)"
        )
    if sparsecore_layout:
        if (
            cache_kv_nope.dtype != jnp.uint32
            or cache_kv_nope.ndim != 3
            or cache_kv_nope.shape[-1] != 128
        ):
            raise ValueError(
                "sparsecore NOPE cache must be uint32[pages,nope_rows,128]"
            )
        if (
            cache_kv_rope.dtype != jnp.uint32
            or cache_kv_rope.ndim != 3
            or cache_kv_rope.shape[-1] != 128
        ):
            raise ValueError(
                "sparsecore ROPE cache must be uint32"
                f"[pages,page_size/{rope_tokens_per_row},128]"
            )
    else:
        if packed_rope:
            raise ValueError("packed_rope needs the sparsecore cache layout")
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
    if (
        cache_kv_nope.size * nope_tokens_per_row
        != rope_tokens_per_row * cache_kv_rope.size
    ):
        raise ValueError(
            f"NOPE cache size ({cache_kv_nope.size}) * {nope_tokens_per_row} "
            f"must equal {rope_tokens_per_row} * ROPE cache size ({cache_kv_rope.size})"
        )
    if (
        cache_kv_nope.shape[0] != cache_kv_rope.shape[0]
        or cache_kv_nope.shape[1] * nope_tokens_per_row
        != rope_tokens_per_row * cache_kv_rope.shape[1]
    ):
        raise ValueError(
            "NOPE and ROPE caches must have matching page counts and page geometry"
        )

    q_flat_input = (
        q.ndim == 2
        and q_rope_table is not None
        and q_pe is not None
        and send_world == 0
        and send_exchange is None
    )
    if q_flat_input:
        nope_dim = kv_cache_utils.WORD_BYTES * kv_cache_utils.TILE_LANE_BYTES
        if q.shape[1] == 0 or q.shape[1] % nope_dim != 0:
            raise ValueError(
                f"2D split q {q.shape} width must be a positive multiple of {nope_dim}"
            )
        actual_num_q_heads = q.shape[1] // nope_dim
        actual_head_dim = nope_dim
    else:
        if q.ndim != 3:
            raise ValueError(
                "q must be 3D [tokens, heads, dim] (or 2D split q with "
                f"q_rope_table), got {q.shape}"
            )
        _, actual_num_q_heads, actual_head_dim = q.shape

    if prologue_fault not in PROLOGUE_FAULTS + SEND_FAULTS[1:] + (
        SEND_EXCHANGE_FAULTS if send_exchange is not None else ()
    ):
        raise ValueError(f"unknown prologue_fault {prologue_fault}")
    if send_exchange is not None and (
        not send_world or send_peer is None or len(send_exchange) not in (2, 3, 4, 5)
    ):
        raise ValueError(
            "send_exchange = (axis, lane_axis) needs send_world and send_peer "
            "(int32 [2]: rank, lane)"
        )
    q_pe_flat_ok = (
        q_rope_table is not None
        and q_pe is not None
        and q_pe.ndim == 2
        and q_pe.shape
        in (
            (q.shape[0], actual_num_q_heads * Q_ROPE_HEAD_DIM),
            (q.shape[0], actual_num_q_heads * 128),
        )
    )
    if q_rope_table is not None:
        if q_pe is None or (
            not q_pe_flat_ok
            and (q_pe.ndim != 3 or q_pe.shape[-1] not in (128, Q_ROPE_HEAD_DIM))
        ):
            raise ValueError(
                "q_rope_table needs the raw q head view as q_pe, "
                f"[tokens, heads, {Q_ROPE_HEAD_DIM}] or "
                f"[tokens, heads * {Q_ROPE_HEAD_DIM}], or its lanes 128:256"
            )
        if q_rope_table.shape != (q.shape[0], 2, 128) or (
            q_rope_table.dtype != jnp.float32
        ):
            raise ValueError(
                f"q_rope_table {q_rope_table.shape}/{q_rope_table.dtype} must be "
                f"f32[{q.shape[0]}, 2, 128]"
            )
    if q_pe is not None:
        if (
            not q_pe_flat_ok
            and (q_pe.ndim != 3 or q_pe.shape[:2] != (q.shape[0], actual_num_q_heads))
        ) or q_pe.dtype != q.dtype:
            raise ValueError(
                f"q_pe {q_pe.shape}/{q_pe.dtype} must match q_nope "
                f"{q.shape}/{q.dtype} in tokens, heads and dtype"
            )
        if actual_head_dim % 128 or actual_num_q_heads % get_dtype_packing(q.dtype):
            raise ValueError(
                f"split q needs a 128-multiple nope dim and packed heads, got {q.shape}"
            )
    else:
        q = prepare_q_inputs(q)  # [max_num_tokens, num_q_heads, head_dim]

    page_size = cache_kv_nope.shape[1] * nope_tokens_per_row

    num_q_heads = actual_num_q_heads if q.ndim == 2 else q.shape[1]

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

    if mixed_live_widths and (
        topk_cap is None
        or list(mixed_live_widths) != sorted(set(mixed_live_widths))
        or any(w % GATHER_ATOM_ROWS or not 0 < w < topk_cap for w in mixed_live_widths)
    ):
        raise ValueError(
            f"mixed_live_widths {mixed_live_widths} must be ascending multiples of "
            f"{GATHER_ATOM_ROWS} below topk_cap ({topk_cap})"
        )
    if decode_row_widths and (
        topk_cap is None
        or list(decode_row_widths) != sorted(set(decode_row_widths))
        or any(w % GATHER_ATOM_ROWS or not 0 < w < topk_cap for w in decode_row_widths)
    ):
        raise ValueError(
            f"decode_row_widths {decode_row_widths} must be ascending multiples of "
            f"{GATHER_ATOM_ROWS} below topk_cap ({topk_cap})"
        )
    if not set(mixed_body_levers) <= set(MIXED_BODY_LEVERS):
        raise ValueError(
            f"mixed_body_levers {mixed_body_levers} not in {MIXED_BODY_LEVERS}"
        )
    if "pair" in mixed_body_levers and "xqk" in mixed_body_levers:
        raise ValueError("mixed_body_levers: 'pair' and 'xqk' are alternatives")
    if not set(mixed_body_small_levers) <= set(MIXED_BODY_LEVERS) | {"quad"}:
        raise ValueError(
            f"mixed_body_small_levers {mixed_body_small_levers} not in "
            f"{MIXED_BODY_LEVERS + ('quad',)}"
        )
    if len({"pair", "quad", "xqk"} & set(mixed_body_small_levers)) > 1:
        raise ValueError(
            "mixed_body_small_levers: 'pair', 'quad' and 'xqk' are alternatives"
        )
    if "zu" in mixed_body_small_levers and "pv512" not in mixed_body_small_levers:
        raise ValueError("mixed_body_small_levers: 'zu' needs 'pv512'")
    # Split q only: "pv512" narrows the PV to the NOPE columns only there.
    plain_body = (
        sparsecore_layout and topk_cap is None and not is_dcp_mode and q_pe is not None
    )
    if not set(plain_body_levers) <= set(PLAIN_BODY_LEVERS):
        raise ValueError(
            f"plain_body_levers {plain_body_levers} not in {PLAIN_BODY_LEVERS}"
        )
    if "zu" in plain_body_levers and "pv512" not in plain_body_levers:
        # As for the decode levers: only a NOPE-only PV keeps unzeroed ROPE
        # rows out of the output.
        raise ValueError("plain_body_levers: 'zu' needs 'pv512'")
    if not set(decode_body_levers) <= set(DECODE_BODY_LEVERS):
        raise ValueError(
            f"decode_body_levers {decode_body_levers} not in {DECODE_BODY_LEVERS}"
        )
    if "quad" in decode_body_levers and "pair" in decode_body_levers:
        raise ValueError("decode_body_levers: 'pair' and 'quad' are alternatives")
    if "zu" in decode_body_levers and "pv512" not in decode_body_levers:
        # "zu" leaves ROPE rows past kv_len as gathered; only a NOPE-only PV
        # keeps them out of the output.
        raise ValueError("decode_body_levers: 'zu' needs 'pv512'")
    if q_rope_table is None:
        # "q128" narrows the in-kernel q rope's raw-head DMA; without it
        # there is nothing to narrow.
        mixed_body_levers = tuple(v for v in mixed_body_levers if v != "q128")
        mixed_body_small_levers = tuple(
            v for v in mixed_body_small_levers if v != "q128"
        )
        decode_body_levers = tuple(v for v in decode_body_levers if v != "q128")
    if turboquant:
        # `run_tq_batch` never uses the fp8 `kv_stage_ref` ring ("pair"/"quad")
        # or `packed_gather` (which drops RoPE bytes 64..127 holding the bf16 norm).
        mixed_body_levers = tuple(
            v for v in mixed_body_levers if v not in ("pair", "quad")
        )
        mixed_body_small_levers = tuple(
            v for v in mixed_body_small_levers if v not in ("pair", "quad")
        )
        decode_body_levers = tuple(
            v for v in decode_body_levers if v not in ("pair", "quad")
        )
        packed_gather = False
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
    window_indices_all: Any = None  # one array, or one per chunk
    linear_rows = False  # `physical_indices` in `prepare_physical_rows`' form
    chunk_window_rows = 0  # rows of `window_indices_all` per chunk
    window_cache = False
    window_pieces: tuple[jax.Array, ...] | None = None  # `plain_window` meta rows
    window_runs: jax.Array | None = None  # `window_run_descriptors`, all tokens
    group_tab = None
    group_num_live = None
    eff_fused_prep_max = fused_prep_max_tokens(small_chunk_tokens)
    fused_prep = (
        fused_window_prep
        and window_prep
        and num_chunks == 1
        and q.shape[0] <= eff_fused_prep_max
    )
    live_group = (
        window_prep
        and mixed_live_gather
        and q.shape[0] > eff_fused_prep_max
        and topk_cap is not None
        and live_group_supported(
            uniform_chunk,
            _chunk_kernel_batch_size(
                uniform_chunk,
                attention_kernel_batch_size,
                small_chunk_tokens,
                small_chunk_batch_size,
            )[1],
            topk_cap,
        )
    )
    if fused_prep and not lse_mask_empty:
        raise ValueError("fused_window_prep requires lse_mask_empty")
    if kv_write is not None and not (fused_prep or (live_group and num_chunks == 1)):
        raise ValueError(
            "kv_write needs one capped gather for the whole call: the fused-prep "
            "decode path or a one-chunk live-group call"
        )
    if fused_prep:
        assert topk_cap is not None and page_indices is not None
        # Only the attention kernel reads kv_lens here: the fused prep counts
        # live entries itself, so XLA may run this reduce in the gather's shadow.
        kv_lens = jnp.sum(topk_indices != -1, axis=-1)
        if is_dcp_mode:
            # Same padding-token zeroing as the unfused window prep below.
            kv_lens = jnp.where(
                jnp.arange(kv_lens.shape[0], dtype=jnp.int32)
                < cu_q_lens[distribution[2]],
                kv_lens,
                0,
            )
        physical_indices = None
        prep_small, prep_batch = _chunk_kernel_batch_size(
            uniform_chunk,
            attention_kernel_batch_size,
            small_chunk_tokens,
            small_chunk_batch_size,
        )
        window_indices_all = prepare_capped_window_fused(
            topk_indices,
            page_indices,
            cu_q_lens,
            cu_q_lens[distribution[2]],
            topk_cap=topk_cap,
            page_size=page_size,
            total_num_pages=cache_kv_nope.shape[0],
            kernel_batch_size=prep_batch,
            gather_atoms=(
                small_chunk_gather_atoms
                if prep_small and small_chunk_live_gather
                else sparsecore_atoms_per_batch
            ),
        )
    elif live_group:
        # Mixed / prefill buckets: window 0 in live-group order, so each
        # chunk gathers and each grid step fetches only its live atom blocks.
        assert topk_cap is not None and page_indices is not None
        chunk_window_rows = topk * uniform_chunk // 128
        # No is_dcp_mode padding zeroing here: live-group steps never take the
        # kv rungs it feeds, and MIXED_FUSED_PREP returns its own kv_lens, so
        # zeroing only this branch would split the two bit for bit.
        kv_lens = jnp.sum(topk_indices != -1, axis=-1)
        physical_indices = None
        _, prep_batch = _chunk_kernel_batch_size(
            uniform_chunk,
            attention_kernel_batch_size,
            small_chunk_tokens,
            small_chunk_batch_size,
        )
        token_end = cu_q_lens[distribution[2]]
        if mixed_fused_prep and mixed_fused_prep_supported(
            q.shape[0], topk, uniform_chunk, prep_batch, topk_cap
        ):
            window_cache = (
                gather_window_cache
                and kv_write is None
                and gather_window_cache_supported(page_size, sparsecore_atoms_per_batch)
                and not _chunk_kernel_batch_size(
                    uniform_chunk,
                    attention_kernel_batch_size,
                    small_chunk_tokens,
                    small_chunk_batch_size,
                )[0]
            )
            window_indices_all, kv_lens, group_tab, group_num_live = (
                prepare_capped_window_live_fused(
                    topk_indices,
                    page_indices,
                    cu_q_lens,
                    token_end,
                    chunk_size=uniform_chunk,
                    kernel_batch_size=prep_batch,
                    topk_cap=topk_cap,
                    page_size=page_size,
                    total_num_pages=cache_kv_nope.shape[0],
                    window_cache=window_cache,
                )
            )
        else:
            live_windows = capped_live_windows(
                kv_lens,
                token_end,
                chunk_size=uniform_chunk,
                kernel_batch_size=prep_batch,
                topk_cap=topk_cap,
                num_windows=topk // topk_cap,
            )
            group_tab, group_num_live = live_group_table(
                kv_lens,
                token_end,
                chunk_size=uniform_chunk,
                kernel_batch_size=prep_batch,
                topk_cap=topk_cap,
                num_windows=topk // topk_cap,
            )
            window_indices_all = prepare_capped_window_live(
                topk_indices,
                page_indices,
                cu_q_lens,
                live_windows,
                group_tab,
                chunk_size=uniform_chunk,
                kernel_batch_size=prep_batch,
                topk_cap=topk_cap,
                page_size=page_size,
                total_num_pages=cache_kv_nope.shape[0],
            )
    elif window_prep:
        assert topk_cap is not None and page_indices is not None
        chunk_window_rows = topk // topk_cap * uniform_chunk
        kv_lens = jnp.sum(topk_indices != -1, axis=-1)
        if is_dcp_mode:
            # Same padding-token zeroing as prepare_gather_indices' DCP path.
            kv_lens = jnp.where(
                jnp.arange(kv_lens.shape[0], dtype=jnp.int32)
                < cu_q_lens[distribution[2]],
                kv_lens,
                0,
            )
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
        linear_rows = linear_physical_rows_supported(
            cache_layout, topk, page_indices is not None, is_dcp_mode, topk_cap
        )
        plain_window = (
            gather_window_cache
            and linear_rows
            and kv_write is None
            and all(
                plain_window_gather_supported(
                    chunk_tokens=min(
                        gather_and_attention_chunk_size, q.shape[0] - start
                    ),
                    topk=topk,
                    page_size=page_size,
                    atoms_per_batch=sparsecore_atoms_per_batch,
                    ring_buffers=sparsecore_gather_ring_buffers,
                    pipelined=sparsecore_gather_pipelined,
                    early_dma=sparsecore_gather_early_dma,
                    small_chunk_live=small_chunk_live_gather
                    and _chunk_kernel_batch_size(
                        min(gather_and_attention_chunk_size, q.shape[0] - start),
                        attention_kernel_batch_size,
                        small_chunk_tokens,
                        small_chunk_batch_size,
                    )[0],
                    turboquant=turboquant,
                )
                for start in range(0, q.shape[0], gather_and_attention_chunk_size)
            )
        )
        if plain_window and gather_window_split:
            for start in range(0, q.shape[0], gather_and_attention_chunk_size):
                tokens = min(gather_and_attention_chunk_size, q.shape[0] - start)
                atoms = native_sc_gather.live_vec_geometry(
                    tokens * topk, sparsecore_atoms_per_batch
                )[2]
                if 2 * atoms * native_sc_gather.OCCURRENCES_PER_ATOM != topk:
                    raise ValueError(
                        f"gather_window_split needs batches of half a token's top-k "
                        f"({topk}), got {atoms} atoms for a {tokens}-token chunk"
                    )
        if plain_window:
            kv_lens = jnp.sum(topk_indices != -1, axis=-1)
            prepared = prepare_physical_window_rows(
                topk_indices,
                kv_lens,
                page_indices,
                cu_q_lens,
                cu_q_lens[distribution[2]],
                chunk_tokens=gather_and_attention_chunk_size,
                page_size=page_size,
                total_num_pages=cache_kv_nope.shape[0],
                window_runs=gather_window_direct,
                window_far_pages=gather_window_far_pages,
                window_split=gather_window_split,
            )
            physical_indices, window_pieces = prepared[:2]
            if gather_window_direct:
                window_runs = prepared[2]
        else:
            kv_lens, physical_indices = prepare_gather_indices(
                topk_indices,
                page_indices,
                cu_q_lens,
                page_size=page_size,
                total_num_pages=cache_kv_nope.shape[0],
                is_dcp_mode=is_dcp_mode,
                num_valid_tokens=cu_q_lens[distribution[2]],
                linear_chunk_tokens=(
                    gather_and_attention_chunk_size if linear_rows else 0
                ),
            )

    # Rows the grid never reaches (padding past `batch_end`) keep this
    # sentinel, so a downstream merge weights them at exp(min - max) == 0
    # instead of tripping on uninitialised memory.
    lse_fill = bool(lse_in_kernel and return_lse and lse_lane_dense and num_chunks == 1)
    if send_world:
        if not (lse_fill and q_pe is not None and q.dtype == jnp.bfloat16):
            raise ValueError(
                "send_world needs lse_in_kernel on one chunk, split q and bf16 q"
            )
        _, send_batch = _chunk_kernel_batch_size(
            uniform_chunk,
            attention_kernel_batch_size,
            small_chunk_tokens,
            small_chunk_batch_size,
        )
        if q.shape[1] != actual_num_q_heads or not send_layout_supported(
            q.shape[0], q.shape[1], send_world, q.shape[2], send_batch
        ):
            raise ValueError(
                f"send layout unsupported: q {q.shape}, world {send_world}, "
                f"batch {send_batch}"
            )
    lse = (
        jnp.full(
            (q.shape[0], num_q_heads)
            if lse_lane_dense
            else (q.shape[0], num_q_heads, 1),
            -jnp.inf if lse_mask_empty else jnp.finfo(jnp.float32).min,
            dtype=jnp.float32,
        )
        if return_lse and not lse_fill
        else None
    )

    piece_rows = 0
    if out_pieces > 1 and merge_pieces_supported(
        q.shape[0], gather_and_attention_chunk_size, out_pieces
    ):
        if not (
            return_lse
            and lse_lane_dense
            and lse_mask_empty
            and not lse_fill
            and kv_write is None
        ):
            raise ValueError(
                "out_pieces needs return_lse, lse_lane_dense and lse_mask_empty"
            )
        piece_rows = max(q.shape[0] // out_pieces, gather_and_attention_chunk_size)
    elif q.ndim == 2:
        q_sublane_tile = 8 * get_dtype_packing(q.dtype)
        if (
            return_lse
            and lse_lane_dense
            and not lse_fill
            and not send_world
            and kv_write is None
            and q.shape[0] % q_sublane_tile == 0
            and uniform_chunk % q_sublane_tile == 0
            and actual_num_q_heads % 8 == 0
        ):
            piece_rows = q.shape[0]
        else:
            q = q.reshape(q.shape[0], actual_num_q_heads, actual_head_dim)
    out_vmem_applies = (
        return_lse
        and lse_lane_dense
        and lse_mask_empty
        and not lse_fill
        and num_chunks == 1
        and not send_world
        and not piece_rows
    )
    out_vmem = out_vmem if out_vmem_applies else 0
    if out_pieces_fault not in (None, "swap"):
        raise ValueError(f"unknown out_pieces_fault {out_pieces_fault}")
    piece_outs: list[jax.Array] = []
    piece_lses: list[jax.Array] = []

    def run_chunk(i, chunk_lse, q_in=None, **extra) -> Any:
        # Any: the checker cannot tell the return_lse / kv_write tuple shapes
        # of sparse_attention_chunk apart.
        start_pos = i * gather_and_attention_chunk_size
        end_pos = min(start_pos + gather_and_attention_chunk_size, q.shape[0])
        return sparse_attention_chunk(
            q if q_in is None else q_in,
            cache_kv_nope,
            cache_kv_rope,
            kv_lens,
            physical_indices[i] if linear_rows else physical_indices,
            chunk_lse,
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
            sparsecore_gather_early_dma=sparsecore_gather_early_dma,
            sparsecore_gather_ring_buffers=sparsecore_gather_ring_buffers,
            is_dcp_mode=is_dcp_mode,
            small_chunk_tokens=small_chunk_tokens,
            small_chunk_batch_size=small_chunk_batch_size,
            small_chunk_live_gather=small_chunk_live_gather,
            small_chunk_gather_atoms=small_chunk_gather_atoms,
            live_gather_all_chunks=live_gather_all_chunks,
            topk_cap=topk_cap,
            capped_live_rows=capped_live_rows,
            topk_override=topk,
            linear_indices=linear_rows,
            window_indices=(
                window_indices_all
                if fused_prep or window_indices_all is None
                else window_indices_all[i]
                if isinstance(window_indices_all, tuple)
                else window_indices_all[
                    i * chunk_window_rows : (i + 1) * chunk_window_rows
                ]
            ),
            gather_live_in_indices=fused_prep,
            q_pe=q_pe,
            lse_lane_dense=lse_lane_dense,
            lse_mask_empty=lse_mask_empty,
            group_tab=group_tab,
            group_num_live=None if group_num_live is None else group_num_live[i],
            group_widths=mixed_live_widths if group_tab is not None else (),
            row_widths=decode_row_widths if group_tab is None else (),
            group_levers=(
                ()
                if group_tab is None
                else mixed_body_levers
                if q.shape[0] > mixed_body_small_max_tokens
                else mixed_body_small_levers
            ),
            row_levers=(
                decode_body_levers
                if group_tab is None and fused_prep and decode_row_widths
                else plain_body_levers
                if plain_body and q.shape[0] > small_chunk_tokens
                else ()
            ),
            q_rope_table=q_rope_table,
            lse_fill=lse_fill,
            prologue_fault=prologue_fault,
            kv_write=kv_write,
            kv_write_fault=kv_write_fault,
            send_world=send_world,
            send_exchange=send_exchange,
            send_peer=send_peer,
            send_recv_in=send_recv_in,
            packed_rope=packed_rope,
            packed_gather=packed_gather
            and (
                group_tab is not None
                or (sparsecore_layout and topk_cap is None and not is_dcp_mode)
            ),
            out_vmem=out_vmem,
            q_vmem=bool(out_vmem and q_vmem),
            gather_window_cache=window_cache,
            window_pieces=None if window_pieces is None else window_pieces[i],
            window_runs=window_runs,
            turboquant=turboquant,
            turboquant_pipeline=turboquant and turboquant_pipeline,
            turboquant_fuse_qk=turboquant and turboquant_fuse_qk,
            **extra,
        )

    # Merge pieces, gathers first (`out_pieces_gather_first`): every chunk's
    # SparseCore gather is issued up front, and the attention of the chunks
    # after piece 0 waits on all of them together with piece 0's buffers (one
    # optimization barrier). The gathers then end on the schedule before piece
    # 0's merge can begin, instead of each just ahead of its own attention
    # call, so the merge's SparseCore reduce-scatter is not queued behind
    # gathers the schedule still holds open.
    pre = [None] * num_chunks
    gather_first = (
        bool(piece_rows) and piece_rows < q.shape[0] and out_pieces_gather_first
    )
    if gather_first:
        pre = [run_chunk(i, None, gather_only=True) for i in range(num_chunks)]
    chunks_per_piece = max(1, piece_rows // gather_and_attention_chunk_size)
    # "edge" only where a piece spans chunks; one-chunk pieces keep the barrier.
    edge = out_pieces_order == "edge" and chunks_per_piece > 1

    prev_out = None
    for i in range(num_chunks):
        start_pos = i * gather_and_attention_chunk_size
        out_piece = None
        piece_lse = lse
        if piece_rows:
            if gather_first and i == chunks_per_piece and i < num_chunks:
                rest, piece_outs, piece_lses = lax.optimization_barrier(
                    (pre[i:], piece_outs, piece_lses)
                )
                pre[i:] = rest
            offset = start_pos // piece_rows * piece_rows
            carried = None
            if start_pos == offset:
                # The piece's first chunk: fresh output, fresh sentinel lse rows.
                lse_init = -jnp.inf if lse_mask_empty else jnp.finfo(jnp.float32).min
                piece_lse = jnp.full((piece_rows, num_q_heads), lse_init, jnp.float32)
            else:
                piece_lse = piece_lses.pop()
                carried = piece_outs.pop()
            out_piece = (piece_rows, offset, carried)
        extra = {"out_piece": out_piece}
        if pre[i] is not None:
            extra["pre_gathered"] = pre[i]
        if (
            piece_rows
            and piece_rows < q.shape[0]
            and i
            and (
                out_pieces_order == "barrier"
                or (out_pieces_order == "edge" and not edge)
            )
        ):
            # Merge pieces leave the attention calls independent, and XLA is
            # then free to run them in any order (it reversed them). Keep the
            # incumbent's order -- the merge's chunk order -- by handing call
            # i its (read-only) q through a barrier with call i-1's output.
            extra["q_in"], _ = lax.optimization_barrier((q, prev_out))
        elif piece_rows and piece_rows < q.shape[0] and i and start_pos == offset:
            # A piece's later chunks already read its lse; order its first.
            if edge:
                extra["order_dep"] = _order_zero(piece_lses[-1])
            elif out_pieces_order == "small_barrier":
                extra["order_dep"], _ = lax.optimization_barrier(
                    (jnp.zeros((2,), jnp.int32), piece_lses[-1])
                )
        result = run_chunk(i, piece_lse, **extra)
        prev_out = result[0]
        if kv_write is not None:
            result, (cache_kv_nope, cache_kv_rope) = result
        if piece_rows:
            piece_outs.append(result[0])
            piece_lses.append(result[1])
        elif return_lse:
            q, lse = result
        else:
            q = result

    if piece_rows:
        if out_pieces_fault == "swap":
            piece_outs[0], piece_outs[1] = piece_outs[1], piece_outs[0]
        if len(piece_outs) == 1:
            q, lse = piece_outs[0], piece_lses[0]
        else:
            q = jnp.concatenate(piece_outs, axis=0)
            lse = jnp.concatenate(piece_lses, axis=0)

    # [max_num_tokens, actual_num_q_heads, actual_head_dim]
    out = prepare_outputs(q, actual_num_q_heads, actual_head_dim)
    caches = () if kv_write is None else (cache_kv_nope, cache_kv_rope)
    if return_lse:
        # `lse` is the kernel's lse array here; the cast only stops the checker
        # reading it as the (caches) tuple of the kv_write return shape.
        lse = cast(jax.Array, lse)
        if send_world:
            # `lse` is the send buffer; `out` was not written.
            return out, lse, *caches
        if lse_lane_dense:
            return out, lse[:, :actual_num_q_heads], *caches
        return out, lse[:, :actual_num_q_heads, 0], *caches
    return (out, *caches) if caches else out


def prepare_gather_indices(
    topk_indices: jax.Array,  # i32[max_num_tokens, csa_topk]
    page_indices: jax.Array | None,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    *,
    page_size: int,
    total_num_pages: int,
    is_dcp_mode: bool = False,
    num_valid_tokens: jax.Array | None = None,  # i32
    linear_chunk_tokens: int = 0,
) -> tuple[jax.Array, Any]:
    """Per-token valid top-k counts and flat cache row indices to gather.

    Depends only on the indexer output and the page table, not on the query.
    `linear_chunk_tokens` (with `page_indices`): the rows come as
    `prepare_physical_rows`' tuple, one i32[chunk * topk // 128, 128] array
    per chunk of that many tokens, instead of one i32[num_tokens, topk].
    """
    if linear_chunk_tokens and page_indices is None:
        raise ValueError("linear physical rows need a page table")
    max_num_seqs = cu_q_lens.shape[0] - 1
    num_tokens, topk = topk_indices.shape
    # TODO: skip gather for padding tokens in topk_indices.
    live_slots = jnp.sum(topk_indices != -1, axis=-1)
    kv_lens = live_slots
    if is_dcp_mode and num_valid_tokens is not None:
        # Padding tokens own no rows, so the kernel can skip them outright.
        kv_lens = jnp.where(
            jnp.arange(num_tokens, dtype=jnp.int32) < num_valid_tokens, kv_lens, 0
        )
    if page_indices is not None:
        num_page_indices = page_indices.shape[0]
        if num_page_indices % max_num_seqs != 0:
            raise ValueError(
                f"page_indices size ({num_page_indices}) must be divisible by "
                f"the sequence count ({max_num_seqs})"
            )
    if linear_chunk_tokens:
        physical_rows = prepare_physical_rows(
            topk_indices,
            live_slots,
            page_indices,
            cu_q_lens,
            chunk_tokens=linear_chunk_tokens,
            page_size=page_size,
            total_num_pages=total_num_pages,
        )
        return kv_lens, physical_rows
    is_padding = topk_indices == -1
    flat_element_index = jnp.arange(num_tokens * topk, dtype=jnp.int32).reshape(
        num_tokens, topk
    )
    if page_indices is not None:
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
        scattered_page_ids, scattered_token_offset = scatter_padding_slots(
            flat_element_index, total_num_pages, page_size
        )
        page_ids = jnp.where(is_padding, scattered_page_ids, page_ids)
        token_offset = jnp.where(is_padding, scattered_token_offset, token_offset)
        physical_indices = page_ids * page_size + token_offset
    else:
        scattered_page_ids, scattered_token_offset = scatter_padding_slots(
            flat_element_index, total_num_pages, page_size
        )
        scattered_physical = scattered_page_ids * page_size + scattered_token_offset
        physical_indices = jnp.where(is_padding, scattered_physical, topk_indices)

    physical_indices = physical_indices.astype(jnp.int32)
    return kv_lens, physical_indices


def sparse_attention_chunk(
    q: jax.Array,  # [max_num_tokens, num_q_heads, head_dim], padded
    # TensorCore: u8[pages, page_size, 4, 128].
    # SparseCore: u32[pages, page_size, 128].
    cache_kv_nope: jax.Array,
    # TensorCore: u8[pages, page_size/4, 4, 128].
    # SparseCore: u32[pages, page_size/4, 128] (page_size/8 with packed_rope).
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
    sparsecore_gather_early_dma: bool = False,
    sparsecore_gather_ring_buffers: int = 0,
    small_chunk_tokens: int = 0,
    small_chunk_batch_size: int | None = None,
    small_chunk_live_gather: bool = False,
    small_chunk_gather_atoms: int = 1,
    live_gather_all_chunks: bool = False,
    topk_cap: int | None = None,
    capped_live_rows: bool = False,
    topk_override: int | None = None,
    linear_indices: bool = False,
    is_dcp_mode: bool = False,
    window_indices: jax.Array | None = None,
    gather_live_in_indices: bool = False,
    q_pe: jax.Array | None = None,
    lse_lane_dense: bool = False,
    lse_mask_empty: bool = False,
    group_tab: jax.Array | None = None,
    group_num_live: jax.Array | None = None,
    group_widths: tuple[int, ...] = (),
    group_levers: tuple[str, ...] = (),
    row_levers: tuple[str, ...] = (),
    q_rope_table: jax.Array | None = None,
    lse_fill: bool = False,
    prologue_fault: str | None = None,
    kv_write: jax.Array | tuple[jax.Array, jax.Array, jax.Array] | None = None,
    kv_write_fault: str | None = None,
    row_widths: tuple[int, ...] = (),
    send_world: int = 0,
    out_piece: tuple[int, int, jax.Array | None] | None = None,
    gather_only: bool = False,
    pre_gathered: tuple | None = None,
    send_exchange: tuple | None = None,
    send_peer: jax.Array | None = None,
    send_recv_in: jax.Array | None = None,
    packed_rope: bool = False,
    packed_gather: bool = False,
    out_vmem: int = 0,
    q_vmem: bool = False,
    gather_window_cache: bool = False,
    window_pieces: jax.Array | None = None,
    window_runs: jax.Array | None = None,
    order_dep: jax.Array | None = None,
    turboquant: bool = False,
    turboquant_pipeline: bool = False,
    turboquant_fuse_qk: bool = False,
):
    """Gathers and attends query rows `[start_pos, min(end_pos, token_end))`.

    The output aliases `q`. Returns the updated `q`, or `(q, lse)` when `lse`
    is given. The attention grid is rounded up to its kernel batch size, so
    up to `attention_kernel_batch_size - 1` rows at or after `token_end` may
    also be overwritten; rows further on keep their input values. Private
    split routing sets `preserve_suffix` to restrict stores to owned rows.

    `linear_indices` (uncapped non-DCP SparseCore layout): `physical_indices`
    is this chunk's i32[chunk * topk // 128, 128] from `prepare_physical_rows`
    and `topk_override` gives topk; the rows go to the gather as a flat list
    without a relayout.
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
    `gather_live_in_indices` (with `window_indices` from
    `prepare_capped_window_fused`): `window_indices` is its 128-lane form and
    carries the gather's live bound, already computed, in the tile after the
    rows. `lse_mask_empty`: kv_len 0 tokens get lse -inf in-kernel.
    `group_tab` / `group_num_live` (with `topk_cap`; from `live_group_table`):
    `window_indices` is this chunk's rows of `prepare_capped_window_live`
    (128-lane linear form, window 0 in live-group order); the gather is
    bounded to `group_num_live` indices and each grid step fetches only its
    live atom blocks. `group_widths` (with `group_tab`): static row widths the
    kernel specializes its body to per grid step (see `_attention_kernel`).
    `kv_write` (with `gather_live_in_indices` or `group_tab`, on the call's
    only chunk): the gather first writes this step's packed tokens into both
    caches; returns `(result, (nope, rope))`.
    `send_world` (with `lse_fill`; TPU_DCP_MLA_SEND_LAYOUT): the second result
    is the DCP merge's int16 send buffer (`send_layout_shape`) instead of the
    lse, and `q`'s aliased output is left unwritten.
    `out_piece = (rows, offset, carried)` (with `lse`; merge pieces): the
    output is a `[rows, heads, dim]` buffer holding query rows `[offset,
    offset + rows)` -- `carried`, the piece's buffer from its previous chunk,
    or a fresh one when None -- and `lse` is that piece's `[rows, heads]`
    buffer. `q` is then only read. Returns `(piece_out, piece_lse)`.
    `gather_only`: issue the chunk's gather and return its buffers
    `(nope, rope, live_views)` instead of attending; `pre_gathered` is that
    tuple, handed back to attend without gathering again.
    `packed_rope` (SparseCore layout only): the rope cache holds 16 words per
    token (and `kv_write` writes 16-word rope tokens); the gather returns the
    same padded rows either way.
    `packed_gather` (with `group_tab`, or uncapped non-DCP SparseCore): the
    gathered rope buffer holds eight keys per row without the zero tail
    (`dsa_gather_native_sc(packed_out=)`), and so does `pre_gathered`'s.
    `gather_window_cache` (with `group_tab`): `window_indices` is the window
    prep's list (`prepare_capped_window_live_fused(window_cache=True)`),
    gathered by `dsa_gather_native_sc(window_cache=True)`.

    `window_pieces` (uncapped non-DCP SparseCore path, linear indices): this
    chunk's meta row from `prepare_physical_window_rows`, whose window-encoded
    rows `indices` holds; the window cache gather then takes the place of the
    ring gather. An i32[`native_sc_gather.WINDOW_SPLIT_LANES`] meta row
    (`prepare_physical_window_rows(window_split=True)`) gives each SparseCore
    its own window; the attention kernel's window copy is the first.
    `window_runs` (with `window_pieces`; i32[max_num_tokens] from
    `window_run_descriptors`): the attention kernel copies the window into
    VMEM and fills each token's run slots from it (`window_direct`). The
    rows of run slots should carry `WINDOW_NOPE_SKIP`, as
    `prepare_physical_window_rows(window_runs=True)` marks them, so the gather
    leaves their nope rows off HBM (unmarked run slots are gathered and then
    overwritten with the same bytes).
    `out_vmem` (with `lse`; scoped VMEM bytes): the output and lse are VMEM
    arrays and the output does not alias `q` (see
    `sparse_ragged_paged_attention`).
    `order_dep`: int32 zeros (scalar or [2]) added to the kernel's semaphore
    index prefetch, so the call waits for whatever computed them.
    """
    if out_vmem and (lse is None or send_world or out_piece is not None):
        raise ValueError("out_vmem needs an lse input and no send layout or piece")
    if kv_write is not None and not (gather_live_in_indices or group_tab is not None):
        raise ValueError("kv_write rides the fused-prep or live-group capped gather")
    return_lse = lse is not None or lse_fill
    assert not (lse_fill and lse is not None), "lse_fill owns the lse buffer"
    q_rope = q_rope_table is not None
    assert not q_rope or q_pe is not None, "q_rope_table needs split q"
    if topk_override is not None:
        topk = topk_override
    else:
        assert physical_indices is not None
        topk = physical_indices.shape[-1]
    if window_indices is not None and topk_cap is None:
        raise ValueError("window_indices requires topk_cap")
    sparsecore_layout = cache_layout == SPARSECORE_CACHE_LAYOUT
    if turboquant:
        group_levers = tuple(v for v in group_levers if v not in ("pair", "quad"))
        row_levers = tuple(v for v in row_levers if v not in ("pair", "quad"))
        packed_gather = False
    if topk_cap is not None and not sparsecore_layout:
        raise ValueError("topk_cap requires the sparsecore cache layout")
    if packed_rope and not sparsecore_layout:
        raise ValueError("packed_rope requires the sparsecore cache layout")
    if packed_gather and not (
        (group_tab is not None and topk_cap is not None)
        or (
            sparsecore_layout
            and topk_cap is None
            and not is_dcp_mode
            and not row_widths
        )
    ):
        raise ValueError(
            "packed_gather needs the live-group capped path or the uncapped "
            "non-DCP SparseCore path"
        )
    if window_runs is not None and (window_pieces is None or pre_gathered is not None):
        raise ValueError("window_runs needs window_pieces and its own gather")
    if gather_window_cache and (group_tab is None or kv_write is not None):
        raise ValueError(
            "gather_window_cache needs the live-group path without kv_write"
        )
    gathered_rope_keys_per_row = native_sc_gather.ROPE_PACKING * (
        2 if packed_gather else 1
    )
    if topk_cap is not None and (topk_cap % GATHER_ATOM_ROWS or topk % topk_cap):
        raise ValueError(
            f"topk_cap ({topk_cap}) must be a multiple of {GATHER_ATOM_ROWS} "
            f"dividing topk ({topk})"
        )
    if send_world and not (lse_fill and q_pe is not None):
        raise ValueError("send_world needs lse_fill and split q")
    if preserve_suffix and (return_lse or sparsecore_layout):
        raise ValueError("Prefix stores require TensorCore caches without LSE")
    nope_words, nope_tokens_per_row = _nope_words_and_packing(
        turboquant=turboquant, sparsecore_layout=sparsecore_layout
    )
    if q.ndim == 2:
        out_head_dim = kv_cache_utils.WORD_BYTES * kv_cache_utils.TILE_LANE_BYTES
        num_q_heads = q.shape[1] // out_head_dim
    else:
        _, num_q_heads, out_head_dim = q.shape
    head_dim = out_head_dim
    split_q = q_pe is not None
    if split_q:
        head_dim = align_to(
            out_head_dim + (Q_ROPE_DIM if q_rope else q_pe.shape[-1]), 128
        )
    chunk_size = end_pos - start_pos
    capped_windows = None if topk_cap is None else topk // topk_cap

    def run_mla_kernel(
        q: jax.Array,  # [max_num_tokens, num_q_heads, head_dim] or flat 2D
        # [num_tokens, topk * WORD_BYTES, TILE_LANE_BYTES] (gathered raw tiles)
        cache_kv_nope: jax.Array,
        cache_kv_rope: jax.Array,  # [num_tokens, topk, rope_dim] (gathered)
        kv_lens: jax.Array,  # i32[max_num_tokens]
        start_seq_idx: jax.Array,  # i32
        end_seq_idx: jax.Array,  # i32
        kernel_batch_size: int,
        lse: jax.Array | None = None,  # f32[max_num_tokens, num_q_heads, 1]
        is_dcp_mode: bool = False,
        live_views: tuple[jax.Array, jax.Array] | None = None,
        window_cache: jax.Array | None = None,  # the nope cache (`window_direct`)
    ):
        batch_size = kernel_batch_size
        out_rows, out_offset, out_carried = (
            (q.shape[0], 0, None) if out_piece is None else out_piece
        )
        if out_piece is not None:
            assert return_lse and not lse_fill and not preserve_suffix
            assert lse is not None and lse.shape[0] == out_rows
        lse_shape = (
            (q.shape[0], num_q_heads)
            if lse_fill
            else (None if lse is None else lse.shape)
        )
        end_seq_idx = jnp.maximum(start_seq_idx, end_seq_idx)
        grid = (cdiv(end_seq_idx - start_seq_idx, batch_size),)
        if lse_fill:
            # Never empty: step 0 lays down the lse sentinel.
            grid = (jnp.maximum(grid[0], 1),)
        xchg_merge = bool(
            send_exchange is not None and len(send_exchange) > 4 and send_exchange[4]
        )
        # Multi-step exchange (see SEND_SLAB_ROW0): the grid walks the real
        # tokens in steps as without the exchange.
        xchg_steps = send_exchange is not None and batch_size < q.shape[0]
        if send_exchange is not None and not xchg_steps:
            # The fused exchange runs on a one-step grid (the whole bucket).
            assert send_world and lse_fill and batch_size == q.shape[0], (
                send_world,
                lse_fill,
                batch_size,
                q.shape,
            )
            grid = (1,)
        if xchg_steps:
            assert send_world and lse_fill and xchg_merge, (send_world, lse_fill)
        in_specs = [
            pl.BlockSpec(memory_space=pltpu.HBM),  # q
            pl.BlockSpec(memory_space=pltpu.HBM),  # cache_kv_nope
            pl.BlockSpec(memory_space=pltpu.HBM),  # cache_kv_rope
        ]
        if split_q:
            in_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))  # q_pe
        if q_rope:
            in_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))  # rope table
        if live_views is not None:
            in_specs += [pl.BlockSpec(memory_space=pltpu.HBM)] * 2  # block views

        out_specs = pl.BlockSpec(memory_space=pltpu.HBM)  # o
        # Each chunk writes only its own token rows, so -- exactly like `q` --
        # the lse buffer is threaded through as an aliased in/out to carry
        # earlier chunks' rows forward.
        if return_lse:
            if not lse_fill:
                in_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))  # lse (in)
            elif send_recv_in is not None:
                in_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))  # recv (in)
            out_specs = [out_specs, pl.BlockSpec(memory_space=pltpu.HBM)]
        if out_carried is not None:
            in_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))  # piece out (in)

        q_arg = q
        q_flat = False
        if q_arg.ndim == 2:
            q_sublane_tile = 8 * get_dtype_packing(q_arg.dtype)
            if (
                (
                    out_piece is not None
                    or (
                        start_pos == 0
                        and end_pos == q_arg.shape[0]
                        and return_lse
                        and not lse_fill
                    )
                )
                and not small_chunk
                and send_world == 0
                and send_exchange is None
                and q_arg.shape[0] % q_sublane_tile == 0
                and batch_size % q_sublane_tile == 0
                and start_pos % q_sublane_tile == 0
                and num_q_heads % 8 == 0
                and (num_q_heads <= q_sublane_tile or num_q_heads % q_sublane_tile == 0)
            ):
                q_flat = True
            else:
                q_arg = q_arg.reshape(q_arg.shape[0], num_q_heads, out_head_dim)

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

        bq_double_buf = (
            pltpu.VMEM(
                (2, batch_size, num_q_heads * out_head_dim),
                q_arg.dtype,
            )
            if q_flat
            else pltpu.VMEM(
                (2, batch_size, num_q_heads, out_head_dim),
                q_arg.dtype,
            )
        )

        bo_double_buf = (
            pltpu.VMEM(
                (2, batch_size, num_q_heads, out_head_dim),
                q_arg.dtype,
            )
            if q_flat
            else bq_double_buf
        )
        # Multi-step exchange: one bo (and blse) slot per grid step.
        bo_slots = max(2, q_arg.shape[0] // batch_size) if xchg_steps else 2
        if send_world:
            # Destination-major partial tile: W slabs of bsz * L rows (fused
            # exchange on one step: SEND_SLAB_ROW0 head rows first, the lse
            # word row last).
            slab_head = send_exchange is not None and not xchg_steps
            bo_double_buf = pltpu.VMEM(
                (
                    bo_slots,
                    send_world,
                    (SEND_SLAB_ROW0 if slab_head else 0)
                    + batch_size * num_q_heads // send_world,
                    out_head_dim,
                ),
                jnp.int16,
            )
        send_lanes = (
            send_layout_lanes(q_arg.shape[0], num_q_heads, send_world, out_head_dim)
            if send_world
            else 0
        )

        scratch_shapes = [
            bkv_nope_double_buf,
            bkv_rope_double_buf,
            bq_double_buf,
            bo_double_buf,  # Double buffering for output block.
        ]
        if return_lse:
            scratch_shapes.append(
                pltpu.VMEM(
                    (bo_slots, batch_size, send_lanes or num_q_heads)
                    if lse_lane_dense
                    else (bo_slots, batch_size, num_q_heads, 1),
                    jnp.float32,
                )
            )
        # Semaphores for double buffering of bkv_nope, bq, bo, bkv_rope
        # (+ blse when the log-sum-exp is exported).
        scratch_shapes.append(
            pltpu.SemaphoreType.DMA((5 if return_lse else 4, bo_slots))
        )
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
        if lse_fill and send_world:
            # Every token's block-reversed lse row, the head rows of the send
            # blocks (lse word row last) and their DMA semaphore.
            scratch_shapes += [
                pltpu.VMEM(
                    (q_arg.shape[0] // batch_size, batch_size, send_lanes),
                    jnp.float32,
                ),
                # Fused exchange: (send, recv, local) DMA semaphores instead.
                pltpu.SemaphoreType.DMA((3,))
                if send_exchange is not None and not xchg_steps
                else pltpu.VMEM((send_world, SEND_PAD_ROWS, out_head_dim), jnp.int16),
                # Multi-step exchange: the head rows and the DMA semaphores.
                *([pltpu.SemaphoreType.DMA((2,))] if xchg_steps else []),
                pltpu.SemaphoreType.DMA(()),
            ]
        elif lse_fill:
            # The sentinel tile for the whole lse output, and its DMA semaphore.
            assert lse_shape is not None
            scratch_shapes += [
                pltpu.VMEM(lse_shape, jnp.float32),
                pltpu.SemaphoreType.DMA(()),
            ]
        if q_rope:
            # Rope table double buffer; just before q_pe's.
            assert q_rope_table is not None
            scratch_shapes.append(
                pltpu.VMEM((2, batch_size, *q_rope_table.shape[1:]), jnp.float32)
            )
        stage_levers = (
            tuple(group_levers) if live_views is not None else tuple(row_levers)
        )
        q_pe_arg = q_pe
        q_pe_flat = False
        if split_q and q_pe_arg.ndim == 2:
            assert q_rope, "2D flat q_pe requires q_rope_table"
            pe_sublane_tile = 8 * get_dtype_packing(q_pe_arg.dtype)
            pe_stride = q_pe_arg.shape[-1] // num_q_heads
            if (
                not small_chunk
                and send_world == 0
                and send_exchange is None
                and ("q128" not in stage_levers or pe_stride == 128)
                and q_arg.shape[0] % pe_sublane_tile == 0
                and batch_size % pe_sublane_tile == 0
                and start_pos % pe_sublane_tile == 0
                and num_q_heads % 8 == 0
                and (
                    num_q_heads <= pe_sublane_tile or num_q_heads % pe_sublane_tile == 0
                )
            ):
                q_pe_flat = True
            else:
                q_pe_arg = q_pe_arg.reshape(q_arg.shape[0], num_q_heads, pe_stride)
        if split_q:
            # q_pe double buffer; the last scratch ref (but for bq_stage_ref / "pair").
            # "q128": only the 128 lanes `load_bq` reads.
            if q_pe_flat:
                scratch_shapes.append(
                    pltpu.VMEM((2, batch_size, q_pe_arg.shape[-1]), q_pe_arg.dtype)
                )
                scratch_shapes.append(
                    pltpu.VMEM((batch_size, num_q_heads, 128), q_pe_arg.dtype)
                )
            else:
                pe_lanes = 128 if "q128" in stage_levers else q_pe_arg.shape[-1]
                scratch_shapes.append(
                    pltpu.VMEM((2, batch_size, num_q_heads, pe_lanes), q_pe_arg.dtype)
                )
        if q_flat:
            scratch_shapes.append(
                pltpu.VMEM((batch_size, num_q_heads, out_head_dim), q_arg.dtype)
            )
        if "pair" in stage_levers or "quad" in stage_levers:
            # Body lever "pair": unpacked KV of a token pair, two pair slots
            # ("quad": one slot of the whole step's tokens).
            pair_head_dim = (
                align_to(out_head_dim + (Q_ROPE_DIM if q_rope else q_pe.shape[-1]), 128)
                if split_q
                else out_head_dim
            )
            assert sparsecore_layout
            scratch_shapes.append(
                pltpu.VMEM(
                    (1, batch_size, cache_kv_nope.shape[1], pair_head_dim)
                    if "quad" in stage_levers
                    else (2, 2, cache_kv_nope.shape[1], pair_head_dim),
                    jnp.float8_e4m3fn,
                )
            )

        if xchg_steps:
            # The merge weights, the merged rows and the receive scratch (the
            # send blocks' layout), the last scratch refs.
            assert send_recv_in is None, "merge mode has no receive buffer"
            send_rows = q_arg.shape[0] * num_q_heads // send_world
            merge_w_rows = align_to(
                max(small_all_to_all.LANES, send_rows), small_all_to_all.LANES
            )
            scratch_shapes += [
                pltpu.VMEM(
                    (merge_w_rows, small_all_to_all.LANES),
                    jnp.float32,
                ),
                pltpu.VMEM((send_rows, out_head_dim), jnp.int16),
                pltpu.VMEM(
                    (send_world, SEND_PAD_ROWS + send_rows, out_head_dim),
                    jnp.int16,
                ),
            ]
        elif xchg_merge:
            # Merge mode: the receive scratch, the last scratch ref.
            assert send_recv_in is None, "merge mode has no receive buffer"
            scratch_shapes.append(
                pltpu.VMEM(
                    (
                        send_world,
                        SEND_SLAB_ROW0 + batch_size * num_q_heads // send_world,
                        out_head_dim,
                    ),
                    jnp.int16,
                )
            )
        bounds = [start_seq_idx, end_seq_idx]
        if preserve_suffix:
            bounds.append(token_end)
        if send_exchange is not None:
            # (rank, lane) ride the bounds prefetch: no extra operand.
            assert not preserve_suffix and send_peer is not None
            bounds += [send_peer[0], send_peer[1]]
            if xchg_merge:
                bounds.append(send_peer[2])  # real tokens
        scalar_prefetches = (
            kv_lens,
            jnp.array(bounds, jnp.int32),
            # (bi_sem_idx, bo_sem_idx)
            jnp.zeros((2,), jnp.int32)
            if order_dep is None
            else jnp.zeros((2,), jnp.int32) + order_dep,
        )
        if live_views is not None:
            scalar_prefetches += (group_tab,)
        window_direct = window_cache is not None
        if window_direct:
            # The window's VMEM copy and DMA semaphores (load, one per bkv slot)
            # trail every other scratch ref; the cache trails every input.
            assert window_runs is not None and window_pieces is not None
            assert live_views is None and capped_windows is None
            assert sparsecore_layout and not is_dcp_mode and not row_widths
            assert nope_tile == (topk // nope_tokens_per_row, 128), nope_tile
            scalar_prefetches += (window_runs, window_pieces)
            in_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))
            scratch_shapes += [
                pltpu.VMEM((native_sc_gather.WINDOW_ROWS, 128), cache_kv_nope.dtype),
                pltpu.SemaphoreType.DMA((3,)),
            ]
        kernel_body = functools.partial(
            _attention_kernel,
            sm_scale=sm_scale,
            k_scale=k_scale,
            batch_size=batch_size,
            preserve_suffix=preserve_suffix,
            return_lse=return_lse,
            sparsecore_layout=sparsecore_layout,
            capped_windows=capped_windows,
            is_dcp_mode=is_dcp_mode,
            split_q=split_q,
            lse_lane_dense=lse_lane_dense,
            lse_mask_empty=lse_mask_empty,
            q_rope=q_rope,
            lse_fill=lse_fill,
            fault=prologue_fault,
            row_widths=tuple(row_widths) if capped_windows is not None else (),
            send_world=send_world,
            out_row_offset=out_offset,
            out_in=out_carried is not None,
            send_exchange=send_exchange,
            recv_in=send_recv_in is not None,
            turboquant=turboquant,
            turboquant_pipeline=turboquant and turboquant_pipeline,
            turboquant_fuse_qk=turboquant and turboquant_fuse_qk,
        )
        if live_views is None and row_levers and row_widths and capped_windows:
            # Decode body levers on the row-widths body.
            kernel_body = functools.partial(kernel_body, body_levers=tuple(row_levers))
        elif (
            live_views is None
            and row_levers
            and capped_windows is None
            and sparsecore_layout
            and not is_dcp_mode
        ):
            # Plain body levers on the uncapped non-DCP body.
            kernel_body = functools.partial(kernel_body, body_levers=tuple(row_levers))
        if live_views is not None:
            group_body = functools.partial(
                kernel_body,
                live_widths=tuple(group_widths),
                body_levers=tuple(group_levers),
            )

            def kernel_body(kv_lens_ref, bounds_ref, sem_ids_ref, tab_ref, *rest):
                return group_body(
                    kv_lens_ref, bounds_ref, sem_ids_ref, *rest, group_tab_ref=tab_ref
                )

        if window_direct:
            direct_body = kernel_body
            num_in = len(in_specs)
            num_out = len(out_specs) if isinstance(out_specs, list) else 1

            def kernel_body(
                kv_lens_ref, bounds_ref, sem_ids_ref, runs_ref, pieces_ref, *rest
            ):
                ins, rest = rest[:num_in], rest[num_in:]
                outs, scratch = rest[:num_out], rest[num_out:]
                return direct_body(
                    kv_lens_ref,
                    bounds_ref,
                    sem_ids_ref,
                    *ins[:-1],
                    *outs,
                    *scratch[:-2],
                    window_runs_ref=runs_ref,
                    window_pieces_ref=pieces_ref,
                    window_cache_hbm_ref=ins[-1],
                    window_vmem_ref=scratch[-2],
                    window_sems=scratch[-1],
                )

        scope_name = (
            f"MLA-{cache_layout}-p_{cache_kv_rope.shape[1]}-"
            f"bz_{batch_size}-gcz_{cache_kv_nope.shape[0]}"
        )
        if capped_windows is not None:
            scope_name += f"-capw_{capped_windows}"
        if send_exchange is not None:
            scope_name += "-xa2a"
        if out_vmem:
            scope_name += "-ov-qv" if q_vmem else "-ov"
        if turboquant:
            scope_name += "-tqp" if turboquant_pipeline else "-tq"
            if turboquant_fuse_qk:
                scope_name += "-fqk"
        num_prefetch = len(scalar_prefetches)
        # Merge pieces: q is read-only; the lse input (and the carried piece
        # output, the operand after it) alias the two outputs.
        lse_operand = (
            num_prefetch
            + 3
            + int(split_q)
            + int(q_rope)
            + 2 * int(live_views is not None)
        )
        piece_aliases = {lse_operand: 1}
        if out_carried is not None:
            piece_aliases[lse_operand + 1] = 0
        # out_vmem: the refs stay typed as above (the kernel only DMAs them);
        # the output arrays themselves are placed in VMEM.
        out_vmem_outputs = []
        if out_vmem:
            assert lse_shape is not None
            out_vmem_outputs = [
                pltpu.VMEM((out_rows, num_q_heads, out_head_dim), q_arg.dtype),
                pltpu.VMEM(lse_shape, jnp.float32),
            ]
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
                    vmem_limit_bytes=(
                        min(vmem_limit_bytes, out_vmem)
                        if out_vmem
                        else min(
                            vmem_limit_bytes,
                            send_exchange[2]
                            if len(send_exchange) > 2
                            else SEND_EXCHANGE_VMEM_LIMIT_BYTES,
                        )
                        if send_exchange is not None
                        else vmem_limit_bytes
                    ),
                    disable_bounds_checks=True,
                    # pyrefly: ignore[bad-argument-type]
                    **(
                        {"collective_id": SEND_EXCHANGE_COLLECTIVE_ID}
                        if send_exchange is not None
                        else {}
                    ),
                ),
                out_shape=(
                    out_vmem_outputs
                    if out_vmem
                    else [
                        jax.ShapeDtypeStruct(
                            shape=(out_rows, num_q_heads, out_head_dim),
                            dtype=q_arg.dtype,
                        ),
                        jax.ShapeDtypeStruct(
                            # Merge mode: the merged rows' words [T * L, V].
                            shape=(
                                q_arg.shape[0] * num_q_heads // send_world,
                                out_head_dim,
                            ),
                            dtype=jnp.int16,
                        )
                        if xchg_merge
                        else jax.ShapeDtypeStruct(
                            # Fused exchange: the receive buffer, flat.
                            shape=(
                                int(
                                    np.prod(
                                        send_layout_shape(
                                            q_arg.shape[0],
                                            num_q_heads,
                                            send_world,
                                            out_head_dim,
                                        )[:2]
                                    )
                                ),
                                out_head_dim,
                            ),
                            dtype=jnp.int16,
                        )
                        if send_exchange is not None
                        else jax.ShapeDtypeStruct(
                            shape=send_layout_shape(
                                q_arg.shape[0],
                                num_q_heads,
                                send_world,
                                out_head_dim,
                            ),
                            dtype=jnp.int16,
                        )
                        if send_world
                        else jax.ShapeDtypeStruct(shape=lse_shape, dtype=jnp.float32),
                    ]
                    if return_lse
                    else jax.ShapeDtypeStruct(
                        shape=(out_rows, num_q_heads, out_head_dim),
                        dtype=q_arg.dtype,
                    )
                ),
                input_output_aliases=(
                    piece_aliases
                    if out_piece is not None or out_vmem or q_flat
                    else {num_prefetch: 0, lse_operand: 1}
                    if lse_fill and send_recv_in is not None
                    else {num_prefetch: 0}
                    if lse_fill
                    else {
                        num_prefetch: 0,
                        num_prefetch
                        + 3
                        + int(split_q)
                        + int(q_rope)
                        + 2 * int(live_views is not None): 1,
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
        operands = [q_arg, cache_kv_nope, cache_kv_rope]
        roles = ["q", "kv", "kv"]
        if split_q:
            operands.append(q_pe_arg)
            roles.append("q_pe")
        if q_rope:
            operands.append(q_rope_table)
            roles.append("tab")
        if live_views is not None:
            operands += list(live_views)
            roles += ["kv"] * len(live_views)
        if return_lse and not lse_fill:
            operands.append(lse)
            roles.append("lse")
        elif return_lse and send_recv_in is not None:
            operands.append(send_recv_in)
            roles.append("recv")
        if out_carried is not None:
            operands.append(out_carried)
            roles.append("out")
        if window_direct:
            assert window_cache is not None
            operands.append(window_cache.reshape(-1, window_cache.shape[-1]))
            roles.append("kv")
        if send_exchange is not None:
            pin = send_exchange[3] if len(send_exchange) > 3 else True
            # True: every array operand; a tuple of roles (SEND_EXCHANGE_PIN_ROLES):
            # only those -- e.g. ("kv",) keeps the gathered KV in HBM (XLA would
            # stage it into VMEM ahead of the call) and leaves q where XLA puts it.
            operands = [
                pltpu.with_memory_space_constraint(x, pltpu.HBM)
                if pin is True or (pin and r in pin)
                else x
                for x, r in zip(operands, roles)
            ]
        if out_vmem:
            unpinned = ("lse", "q", "q_pe") if q_vmem else ("lse",)
            operands = [
                x if r in unpinned else pltpu.with_memory_space_constraint(x, pltpu.HBM)
                for x, r in zip(operands, roles)
            ]
        return kernel(*scalar_prefetches, *operands)

    if linear_indices:
        if not sparsecore_layout or is_dcp_mode or topk_cap is not None:
            raise ValueError(
                "linear_indices serves the uncapped non-DCP SparseCore gather"
            )
        indices = physical_indices
    else:
        indices = (
            None if physical_indices is None else physical_indices[start_pos:end_pos]
        )

    tc_num_row_subchunks = 32
    dcp_gather_atoms = sparsecore_atoms_per_batch
    gather_step = native_sc_gather.OCCURRENCES_PER_ATOM
    if (
        is_dcp_mode
        and capped_windows is None
        and topk >= gather_step
        and topk % gather_step == 0
    ):
        # Point whole dead gather windows at SKIP_INDEX so the gather drops
        # them instead of reading the scattered pad rows. Capped mode packs
        # rows window-major and bounds the gather with `num_live_capped`
        # instead, so this rewrite would contradict it.
        tc_steps_per_window = _largest_divisor(topk // gather_step, 4)
        tc_num_row_subchunks = tc_steps_per_window * 4
        dcp_gather_atoms = _largest_divisor(
            topk // gather_step, sparsecore_atoms_per_batch
        )
        gather_window_size = (
            dcp_gather_atoms * gather_step
            if sparsecore_layout
            else tc_steps_per_window * gather_step
        )
        window_start = (
            jnp.arange(topk, dtype=jnp.int32) // gather_window_size
        ) * gather_window_size
        if indices is not None:
            indices = jnp.where(
                window_start[None, :] >= kv_lens[start_pos:end_pos, None],
                dsa_gather.SKIP_INDEX,
                indices,
            )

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
    # Decode levers "step8" / "step16" / "step32": the attention grid's own
    # step (the prep and the gather above keep `kernel_batch_size`).
    attn_batch_size, attn_batch_end = kernel_batch_size, batch_end
    step_tokens = decode_step_tokens(tuple(row_levers))
    if step_tokens and small_chunk:
        attn_batch_size = _largest_divisor(chunk_size, step_tokens)
        attn_batch_end = start_pos + cdiv(valid_rows, attn_batch_size) * attn_batch_size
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
    live_views = None
    if group_tab is not None and topk_cap is None:
        raise ValueError("group_tab requires topk_cap")
    if pre_gathered is not None:
        # Merge pieces with the gathers issued first (`gather_only` pass).
        gathered_nope_buffer, gathered_rope_buffer, live_views = pre_gathered
        if kv_write is not None:
            raise ValueError("pre_gathered does not carry kv_write caches")
    else:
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
            if gather_live_in_indices:
                # `window_indices` is then the fused prep's 128-lane form: hand it
                # to the gather flat (a bitcast, no relayout); its live vector
                # sits right after the chunk's rows.
                live_kwargs = dict(
                    live_vec_offset=chunk_size * topk, linear_indices=True
                )
            elif group_tab is not None:
                # Live-group prep: 128-lane linear rows, bound from the table.
                assert window_indices is not None and group_num_live is not None
                live_kwargs = dict(num_live_indices=group_num_live, linear_indices=True)
                if gather_window_cache:
                    live_kwargs["window_cache"] = True
            else:
                live_tokens = batch_end - start_pos
                token_windows = jnp.where(
                    jnp.arange(chunk_size) < live_tokens,
                    (jnp.maximum(kv_lens[start_pos:end_pos], 1) + topk_cap - 1)
                    // topk_cap,
                    1,
                )
                live_windows = jnp.clip(jnp.max(token_windows), 1, capped_windows)
                num_live_capped = (
                    live_windows - 1
                ) * chunk_size * topk_cap + jnp.maximum(0, live_tokens) * topk_cap
                live_kwargs = dict(num_live_indices=num_live_capped)
                if capped_live_rows:
                    # TPU_SPARSE_MLA_LIVE_GATHER (#1948): window w of a gridded
                    # token holds prefix-packed slots [w*cap, (w+1)*cap); gather
                    # only each (window, token) row's live 64-slot atoms.
                    window_start = topk_cap * jnp.arange(
                        capped_windows, dtype=jnp.int32
                    )
                    live_slots = jnp.clip(
                        kv_lens[start_pos:end_pos][None, :] - window_start[:, None],
                        0,
                        topk_cap,
                    )
                    live_slots = jnp.where(
                        jnp.arange(chunk_size) < live_tokens, live_slots, 0
                    )
                    live_kwargs["row_live_atoms"] = (
                        (live_slots + GATHER_ATOM_ROWS - 1) // GATHER_ATOM_ROWS
                    ).reshape(-1)
            if window_indices is None:
                assert indices is not None
                window_indices = (
                    indices.reshape(chunk_size, capped_windows, topk_cap)
                    .transpose(1, 0, 2)
                    .reshape(capped_windows * chunk_size, topk_cap)
                )
            gathered = native_sc_gather.dsa_gather_native_sc(
                cache_kv_nope,
                cache_kv_rope,
                window_indices,
                out_size=chunk_size * topk,
                atoms_per_batch=gather_atoms,
                wait_mode=sparsecore_gather_wait_mode,
                serve_pipelined=sparsecore_gather_pipelined,
                early_dma=sparsecore_gather_early_dma,
                live_multiple=kernel_batch_size
                * (GATHER_ATOM_ROWS if group_tab is not None else topk_cap),
                kv_write=kv_write,
                write_fault=kv_write_fault,
                packed_rope=packed_rope,
                nope_words=nope_words,
                **({"packed_out": True} if packed_gather else {}),
                **live_kwargs,
            )
            gathered_nope_buffer, gathered_rope_buffer = gathered[:2]
            if kv_write is not None:
                cache_kv_nope, cache_kv_rope = gathered[2:]
            gathered_nope_buffer = gathered_nope_buffer.reshape(
                capped_windows * chunk_size, topk_cap // nope_tokens_per_row, 128
            )
            gathered_rope_buffer = gathered_rope_buffer.reshape(
                capped_windows * chunk_size,
                topk_cap // gathered_rope_keys_per_row,
                128,
            )
            if group_tab is not None:
                block = kernel_batch_size * GATHER_ATOM_ROWS
                live_views = (
                    gathered_nope_buffer.reshape(
                        chunk_size * topk // block,
                        kernel_batch_size,
                        GATHER_ATOM_ROWS // nope_tokens_per_row,
                        128,
                    ),
                    gathered_rope_buffer.reshape(
                        chunk_size * topk // block,
                        kernel_batch_size,
                        GATHER_ATOM_ROWS // gathered_rope_keys_per_row,
                        128,
                    ),
                )
        elif sparsecore_layout:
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
            if window_pieces is not None:
                if not (
                    linear_indices
                    and kv_write is None
                    and plain_window_gather_supported(
                        chunk_tokens=chunk_size,
                        topk=topk,
                        page_size=cache_kv_nope.shape[1] * nope_tokens_per_row,
                        atoms_per_batch=sparsecore_atoms_per_batch,
                        ring_buffers=sparsecore_gather_ring_buffers,
                        pipelined=sparsecore_gather_pipelined,
                        early_dma=sparsecore_gather_early_dma,
                        small_chunk_live=small_chunk and small_chunk_live_gather,
                        turboquant=nope_words != 128,
                    )
                ):
                    raise ValueError(
                        "window_pieces needs linear window rows where the ring "
                        "gather would run (plain_window_gather_supported)"
                    )
                live_kwargs["window_cache"] = True
                live_kwargs["window_pieces"] = window_pieces
                if window_pieces.shape[-1] == native_sc_gather.WINDOW_SPLIT_LANES:
                    live_kwargs["window_split"] = True
                if window_runs is not None:
                    live_kwargs["window_nope_skip"] = True
            elif (
                sparsecore_gather_ring_buffers
                and sparsecore_gather_pipelined
                and not is_dcp_mode
                and not sparsecore_gather_early_dma
                and not (small_chunk and small_chunk_live_gather)
                # Measured and tested on fp8 NoPE rows only (not TurboQuant's).
                and nope_words == 128
                and native_sc_gather.ring_gather_supported(
                    native_sc_gather.live_vec_geometry(chunk_size * topk, gather_atoms)[
                        2
                    ],
                    sparsecore_gather_ring_buffers,
                )
            ):
                live_kwargs["ring_buffers"] = sparsecore_gather_ring_buffers
            gathered_nope_buffer, gathered_rope_buffer = (
                native_sc_gather.dsa_gather_native_sc(
                    cache_kv_nope,
                    cache_kv_rope,
                    indices,
                    out_size=chunk_size * topk,
                    atoms_per_batch=(dcp_gather_atoms if is_dcp_mode else gather_atoms),
                    wait_mode=sparsecore_gather_wait_mode,
                    serve_pipelined=sparsecore_gather_pipelined,
                    early_dma=sparsecore_gather_early_dma,
                    **({"is_dcp_mode": True} if is_dcp_mode else {}),
                    **({"linear_indices": True} if linear_indices else {}),
                    packed_rope=packed_rope,
                    nope_words=nope_words,
                    **({"packed_out": True} if packed_gather else {}),
                    **live_kwargs,
                )
            )
            gathered_nope_buffer = gathered_nope_buffer.reshape(
                chunk_size, topk // nope_tokens_per_row, 128
            )
            gathered_rope_buffer = gathered_rope_buffer.reshape(
                chunk_size, topk // gathered_rope_keys_per_row, 128
            )
        else:
            assert indices is not None
            gathered_nope_buffer, gathered_rope_buffer = dsa_gather.dsa_gather(
                cache_kv_nope,
                cache_kv_rope,
                indices.reshape(-1),
                num_valid_indices=num_valid_indices,
                # Non-DCP calls stay byte-identical to the pre-#1477 signature.
                **(
                    {"num_row_subchunks": tc_num_row_subchunks, "is_dcp_mode": True}
                    if is_dcp_mode
                    else {}
                ),
            )
            gathered_nope_buffer = gathered_nope_buffer.reshape(
                chunk_size,
                topk * kv_cache_utils.WORD_BYTES,
                kv_cache_utils.TILE_LANE_BYTES,
            )
            gathered_rope_buffer = gathered_rope_buffer.reshape(chunk_size, topk, -1)
    if gather_only:
        return gathered_nope_buffer, gathered_rope_buffer, live_views
    # We treat each query token as a one independent sequence, attend to their
    # respective gathered kv tokens in the `gathered_kv_buffer`.
    # -1 in topk_indices is padded elements at the end of each row.
    result = run_mla_kernel(
        q,
        gathered_nope_buffer,
        gathered_rope_buffer,
        kv_lens,
        start_seq_idx=start_pos,
        end_seq_idx=attn_batch_end,
        kernel_batch_size=attn_batch_size,
        lse=lse,
        is_dcp_mode=is_dcp_mode,
        live_views=live_views,
        window_cache=None if window_runs is None else cache_kv_nope,
    )
    if kv_write is not None:
        return result, (cache_kv_nope, cache_kv_rope)
    return result
