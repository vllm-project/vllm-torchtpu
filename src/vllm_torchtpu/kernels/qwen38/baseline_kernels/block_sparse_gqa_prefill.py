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
"""QSA block-sparse prefill with query-block reuse across paged KV tiles."""

import functools
import logging

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.qwen38.sc_bitset import selection_bitset_sc

from . import rpa_utils as utils

# Copied from the baseline's qwen4_exp/prefill_tiles.py.
PAIRED_PAGE_VMEM_MIB = {128: 61, 256: 62}

logger = logging.getLogger(__name__)


# A Q24 Q256 block keeps 256 x 24 query-head rows of state resident; fewer
# query heads per rank (tensor-parallel shards) afford proportionally longer
# query blocks for the same online-softmax state.
PAIRED_PAGE_MAX_QUERY_ROWS = 256 * 24
# KV tiles spanning several 128-token FP8 mask segments (selection words).
PAIRED_KV_TILES = (256, 512, 1024)


def default_query_tile(query_block):
    """Query subtile used when the tile table does not choose one."""
    return min(query_block, 256)


def _compact_active(active):
    """Indices of true entries along the last axis, zero filled.

    Equivalent to ``jnp.nonzero(row, size=row.shape[-1], fill_value=0)[0]``
    per row. ``jnp.nonzero`` lowers to a scatter-add with heavily repeated
    indices (a bincount of the running count), which XLA:TPU expands into a
    TensorCore sort over every mask element. A prefix sum gives each true
    entry its output slot directly; false entries target distinct
    out-of-range slots, so the scatter has unique indices and needs no sort.
    """
    size = active.shape[-1]
    lanes = jnp.arange(size, dtype=jnp.int32)
    if active.ndim == 2:
        # q38jax: slot j holds the number of entries whose running count is <= j (one
        # compare-sum fusion; XLA's scatter costs ~8 us per call).
        cs = jnp.cumsum(active, axis=-1, dtype=jnp.int32)
        idx = jnp.sum(cs[:, None, :] <= lanes[None, :, None], axis=-1, dtype=jnp.int32)
        return jnp.where(lanes[None] < cs[:, -1:], idx, 0)
    slots = jnp.cumsum(active, axis=-1, dtype=jnp.int32) - 1
    slots = jnp.where(active, slots, size + lanes)
    compact = jnp.zeros((*active.shape[:-1], size + size), jnp.int32)
    if active.ndim == 1:
        compact = compact.at[slots].set(lanes, unique_indices=True)
    else:
        rows = jnp.arange(active.shape[0], dtype=jnp.int32)[:, None]
        compact = compact.at[rows, slots].set(
            jnp.broadcast_to(lanes, active.shape), unique_indices=True
        )
    return compact[..., :size]


def _selection_words(blocks, lengths, *, ratio, groups):
    """Per-selection mask word index and bit; invalid entries get -1 and 0.

    The selected groups are the indexer's blocks plus the partial tail group
    of a query whose length is not a multiple of ``ratio``.
    """
    tail = lengths // ratio
    selected = jnp.concatenate((blocks, tail[:, None]), axis=1)
    valid = jnp.concatenate(
        (
            (blocks >= 0) & (blocks < groups),
            ((lengths > 0) & (lengths % ratio != 0) & (tail < groups))[:, None],
        ),
        axis=1,
    )
    word = jnp.where(valid, selected // 32, -1)
    bit = jnp.where(valid, jnp.int32(1) << (selected % 32), 0)
    return word, bit


def _bitset_kernel(first_ref, end_ref, *refs, ranged=False):
    """Fill one query block's ``[words, width]`` bitset, eight words a step.

    Each step compares every selection of the block against eight word
    indices. Selections sit on sublanes and queries on lanes, so the
    selection reduction is elementwise until one final sublane all-reduce.
    Adding the bits reproduces the scatter-add exactly, duplicates included.
    """
    # ``ranged``: two more scalar operands hold,
    # per (block, word group), the first and one-past-last selection chunk that can
    # hold a word of the group; the others add exact zeros, so they are skipped.
    lo_ref, hi_ref = refs[:2] if ranged else (None, None)
    word_ref, bit_ref, out_ref = refs[2:] if ranged else refs
    block = pl.program_id(0)
    rows, width = word_ref.shape[1:]
    out_ref[...] = jnp.zeros(out_ref.shape, jnp.int32)
    sublane = lax.broadcasted_iota(jnp.int32, (8, width), 0)
    ngroups = out_ref.shape[1] // 8

    def group(index, _):
        base = index * 8

        def accumulate(chunk, accs):
            start = pl.multiple_of(chunk * 8, 8)
            word = word_ref[0, pl.ds(start, 8), :]
            bit = bit_ref[0, pl.ds(start, 8), :]
            return tuple(
                acc + jnp.where(word == base + k, bit, 0) for k, acc in enumerate(accs)
            )

        zeros = tuple(jnp.zeros((8, width), jnp.int32) for _ in range(8))
        if ranged:
            assert lo_ref is not None and hi_ref is not None
            accs = lax.fori_loop(
                lo_ref[block * ngroups + index],
                hi_ref[block * ngroups + index],
                accumulate,
                zeros,
            )
        else:
            accs = lax.fori_loop(
                0,
                rows // 8,
                accumulate,
                zeros,
                unroll=5 if (rows // 8) % 5 == 0 else 1,
            )
        slab = jnp.zeros((8, width), jnp.int32)
        for k, acc in enumerate(accs):
            for shift in (4, 2, 1):
                acc = acc + pltpu.roll(acc, shift, 0)
            slab = jnp.where(sublane == k, acc, slab)
        out_ref[0, pl.ds(pl.multiple_of(base, 8), 8), :] = slab
        return None

    lax.fori_loop(first_ref[block], end_ref[block], group, None)


def _bitset_direct_kernel(
    first_ref,
    end_ref,
    occ_ref,
    lo_ref,
    hi_ref,
    sel_ref,
    tw_ref,
    tb_ref,
    out_ref,
    *refs,
    runs: int = 1,
    tile_words: int = 0,
    span: int = 1,
):
    """q38jax: _bitset_kernel (ranged) reading the [width, k] rank-local selection rows
    directly: the word / bit layout is built in VMEM by one transpose, and the open tail
    group is one extra 8-row chunk (tw_ref / tb_ref, rows 1..7 empty) every word group
    visits. runs: the rows are that many ascending runs, each with its own chunk ranges.
    tile_words: also flag each tile of that many words holding a bit (tiles_ref, SMEM)
    and leave the words of untouched 8-word groups unwritten (only flagged tiles are
    ever read). occ_ref: bit s set if any selection lies in groups [s * span, (s + 1) *
    span); the others are skipped, so tied far-apart selections do not walk the empty
    groups between them."""
    tiles_ref = refs[0] if tile_words else None
    word_v, bit_v = refs[1:] if tile_words else refs
    block = pl.program_id(0)
    sel = sel_ref[...].T  # [k, width]
    ok = sel >= 0
    word_v[...] = jnp.where(ok, sel >> 5, -1)
    bit_v[...] = jnp.where(ok, jnp.left_shift(jnp.int32(1), sel & 31), 0)
    width = sel.shape[1]
    if tile_words:
        assert tiles_ref is not None

        def clear(t, _):
            tiles_ref[0, 0, t] = jnp.int32(0)
            return None

        lax.fori_loop(0, tiles_ref.shape[2], clear, None)
    else:
        out_ref[...] = jnp.zeros(out_ref.shape, jnp.int32)
    sublane = lax.broadcasted_iota(jnp.int32, (8, width), 0)
    ngroups = out_ref.shape[1] // 8
    tw = tw_ref[0]
    tb = tb_ref[0]

    def group(index, _):
        base = index * 8

        def accumulate(chunk, accs):
            start = pl.multiple_of(chunk * 8, 8)
            word = word_v[pl.ds(start, 8), :]
            bit = bit_v[pl.ds(start, 8), :]
            return tuple(
                acc + jnp.where(word == base + k, bit, 0) for k, acc in enumerate(accs)
            )

        accs = tuple(jnp.where(tw == base + k, tb, 0) for k in range(8))
        for r in range(runs):
            at = (block * ngroups + index) * runs + r
            accs = lax.fori_loop(lo_ref[at], hi_ref[at], accumulate, accs)
        slab = jnp.zeros((8, width), jnp.int32)
        for k, acc in enumerate(accs):
            for shift in (4, 2, 1):
                acc = acc + pltpu.roll(acc, shift, 0)
            slab = jnp.where(sublane == k, acc, slab)
        out_ref[0, pl.ds(pl.multiple_of(base, 8), 8), :] = slab
        for t in range(8 // tile_words if tile_words else 0):
            assert tiles_ref is not None
            hit = slab[t * tile_words : (t + 1) * tile_words] != 0
            tiles_ref[0, 0, index * (8 // tile_words) + t] = jnp.max(
                hit.astype(jnp.int32)
            )
        return None

    first, end, occ = first_ref[block], end_ref[block], occ_ref[block]

    def superset(s, _):
        g0 = jnp.maximum(s * span, first)
        g1 = jnp.where((occ >> s) & 1 != 0, jnp.minimum((s + 1) * span, end), g0)
        lax.fori_loop(g0, g1, group, None)
        return None

    lax.fori_loop(first // span, (end + span - 1) // span, superset, None)


def _selection_bitset_direct(
    blocks,
    tail_word,
    tail_bit,
    *,
    words,
    query_block,
    runs: int = 1,
    tile_words: int = 0,
):
    """q38jax: int32[blocks, words, query_block] bitset of rank-local selections blocks
    [T, k] (-1 empty) plus one tail word / bit per row (-1 / 0 none); equals
    _selection_bitset's local_blocks result. Chunk ranges come from one reduction over
    blocks, no relayout. runs: each row is that many equal-width runs, ascending within
    a run (ranges per run; exact either way).
    tile_words: returns (bitset, int32[blocks, words / tile_words] tile flags); the
    bitset's words outside flagged tiles are then unspecified."""
    tokens, k = blocks.shape
    nblocks = tokens // query_block
    if k % (8 * runs) or query_block % 128:
        raise ValueError(
            "direct bitset needs 8-aligned runs and 128-aligned query blocks"
        )
    w4 = jnp.where(blocks >= 0, blocks >> 5, -1).reshape(
        nblocks, query_block, k // 8, 8
    )
    cmax = jnp.max(w4, axis=(1, 3))
    cmin = jnp.min(jnp.where(w4 >= 0, w4, words), axis=(1, 3))
    tw = tail_word.reshape(nblocks, query_block)
    bmax = jnp.maximum(jnp.max(cmax, axis=1), jnp.max(tw, axis=1))
    bmin = jnp.minimum(
        jnp.min(cmin, axis=1), jnp.min(jnp.where(tw >= 0, tw, words), axis=1)
    )
    first = jnp.minimum(bmin, words) // 8
    end = jnp.where(bmax >= 0, bmax // 8 + 1, 0)
    # One occupancy bit per span of 8-word groups (bitwise-or reduce: duplicates are
    # free).
    span = pl.next_power_of_2(-(-words // 8 // 32))
    shift = 3 + span.bit_length() - 1

    def occ_of(w):
        return lax.reduce(
            jnp.where(w >= 0, jnp.left_shift(jnp.int32(1), w >> shift), 0),
            jnp.int32(0),
            lax.bitwise_or,
            (1,),
        )

    occ = occ_of(w4.reshape(nblocks, -1)) | occ_of(tw)
    per = k // 8 // runs  # chunks per run
    cmin_r = cmin.reshape(nblocks, runs, per)
    cmax_r = cmax.reshape(nblocks, runs, per)
    lo_env = lax.cummin(cmin_r, axis=2, reverse=True)
    hi_env = lax.cummax(cmax_r, axis=2)
    base = 8 * jnp.arange(words // 8, dtype=jnp.int32)
    off = per * jnp.arange(runs, dtype=jnp.int32)[None, None, :]
    lo = jnp.sum(
        hi_env[:, None, :, :] < base[None, :, None, None], axis=3, dtype=jnp.int32
    )
    hi = jnp.maximum(
        jnp.sum(
            lo_env[:, None, :, :] < base[None, :, None, None] + 8,
            axis=3,
            dtype=jnp.int32,
        ),
        lo,
    )
    lo, hi = lo + off, hi + off  # [nblocks, groups, runs]

    def pad(x, fill):
        return jnp.concatenate(
            (
                x.reshape(nblocks, 1, query_block),
                jnp.full((nblocks, 7, query_block), fill, jnp.int32),
            ),
            axis=1,
        )

    if tile_words and 8 % tile_words:
        raise ValueError(f"tile_words {tile_words} must divide the 8-word groups")
    out_bits = pl.BlockSpec((1, words, query_block), lambda b, *_: (b, 0, 0))
    res = pl.pallas_call(
        functools.partial(
            _bitset_direct_kernel, runs=runs, tile_words=tile_words, span=span
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=5,
            grid=(nblocks,),
            in_specs=[
                pl.BlockSpec((query_block, k), lambda b, *_: (b, 0)),
                pl.BlockSpec((1, 8, query_block), lambda b, *_: (b, 0, 0)),
                pl.BlockSpec((1, 8, query_block), lambda b, *_: (b, 0, 0)),
            ],
            out_specs=[out_bits]
            + (
                [
                    pl.BlockSpec(
                        (1, 1, words // tile_words),
                        lambda b, *_: (b, 0, 0),
                        memory_space=pltpu.SMEM,
                    )
                ]
                if tile_words
                else []
            ),
            scratch_shapes=[
                pltpu.VMEM((k, query_block), jnp.int32),
                pltpu.VMEM((k, query_block), jnp.int32),
            ],
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        out_shape=[jax.ShapeDtypeStruct((nblocks, words, query_block), jnp.int32)]
        + (
            [jax.ShapeDtypeStruct((nblocks, 1, words // tile_words), jnp.int32)]
            if tile_words
            else []
        ),
        name="qsa_prefill_selection_bitset_direct",
    )(
        first,
        end,
        occ,
        lo.reshape(-1),
        hi.reshape(-1),
        blocks,
        pad(tail_word, -1),
        pad(tail_bit, 0),
    )
    return (res[0], res[1][:, 0]) if tile_words else res[0]


def bitset_chunk_ranges(word_layout, words):
    """``[blocks, groups]`` first and one-past-last chunk (8 selection rows) that may
    hold a word of each 8-word group, from ``word_layout`` ``[blocks, rows, width]``
    (-1 invalid): monotone envelopes of each chunk's smallest / largest word."""
    nblocks, rows = word_layout.shape[:2]
    chunks = word_layout.reshape(nblocks, rows // 8, -1)
    cmax = jnp.max(chunks, axis=2)
    cmin = jnp.min(jnp.where(chunks >= 0, chunks, words), axis=2)
    lo_env = lax.cummin(cmin, axis=1, reverse=True)
    hi_env = lax.cummax(cmax, axis=1)
    base = 8 * jnp.arange(words // 8, dtype=jnp.int32)
    lo = jnp.sum(hi_env[:, None, :] < base[None, :, None], axis=2, dtype=jnp.int32)
    hi = jnp.sum(lo_env[:, None, :] < base[None, :, None] + 8, axis=2, dtype=jnp.int32)
    return lo, jnp.maximum(hi, lo)


def _selection_bitset(
    blocks,
    lengths,
    *,
    ratio,
    groups,
    words,
    query_block,
    width,
    owned: tuple[jax.Array, int, int, int] | None = None,
    local_blocks=False,
    runs: int = 1,
    tile_words: int = 0,
):
    """int32[blocks, words, width] selection bitset without a scatter (tile_words: plus
    the direct kernel's tile flags, see _selection_bitset_direct).

    q38jax ``local_blocks`` (with ``owned``): blocks are already this rank's rank-local
    group ids (-1 elsewhere); only the open tail group is mapped and filtered.

    ``owned=(rank, dcp_world, words_per_tile, live_words)``: keep only this
    DCP rank's words, numbered locally (``own_words`` of the global bitset).

    Equals ``_scatter_bitset`` reshaped to query blocks, transposed to
    word-major rows and zero padded to ``width`` query lanes. Each block only
    visits the eight-word groups between its smallest and largest selected
    word, so the cost follows the context length instead of a global sort
    over every selection.
    """
    tokens = blocks.shape[0]
    nblocks = tokens // query_block
    direct = width == query_block and (owned is None or local_blocks)
    if tile_words and not (owned is None and direct):
        raise ValueError("tile flags need the direct bitset kernel without owned words")
    if owned is None and direct:  # the tail word / bit only
        tw, tb = (
            x[:, 0]
            for x in _selection_words(
                blocks[:, :0], lengths, ratio=ratio, groups=groups
            )
        )
        sel = jnp.where((blocks >= 0) & (blocks < groups), blocks, -1)
        if tile_words:  # SparseCore scatter: cost follows the count, not the span
            return selection_bitset_sc(
                sel,
                tw,
                tb,
                jnp.max(lengths) // (ratio * 32) + 1,
                words=words,
                query_block=query_block,
                tile_words=tile_words,
            )
        return _selection_bitset_direct(
            sel,
            tw,
            tb,
            words=words,
            query_block=query_block,
            runs=runs,
            tile_words=tile_words,
        )
    word, bit = _selection_words(blocks, lengths, ratio=ratio, groups=groups)
    if runs != 1:
        raise ValueError(
            "selection_runs needs the direct bitset kernel (no DCP, width == block)"
        )
    if local_blocks:
        assert owned is not None
        rank, world, per_tile, live_words = owned
        tw = word[:, -1:]
        local = (tw // (per_tile * world)) * per_tile + tw % per_tile
        keep = (tw >= 0) & ((tw // per_tile) % world == rank) & (local < live_words)
        ok = blocks >= 0
        if direct:
            return _selection_bitset_direct(
                blocks,
                jnp.where(keep, local, -1)[:, 0],
                jnp.where(keep, bit[:, -1:], 0)[:, 0],
                words=words,
                query_block=query_block,
            )
        word = jnp.concatenate(
            (jnp.where(ok, blocks // 32, -1), jnp.where(keep, local, -1)), 1
        )
        bit = jnp.concatenate(
            (
                jnp.where(ok, jnp.int32(1) << (blocks % 32), 0),
                jnp.where(keep, bit[:, -1:], 0),
            ),
            1,
        )
    elif owned is not None:
        rank, world, per_tile, live_words = owned
        local = (word // (per_tile * world)) * per_tile + word % per_tile
        keep = (word >= 0) & ((word // per_tile) % world == rank) & (local < live_words)
        word = jnp.where(keep, local, -1)
        bit = jnp.where(keep, bit, 0)
    rows = (word.shape[1] + 7) // 8 * 8

    def layout(array, fill):
        array = array.reshape(nblocks, query_block, -1).transpose(0, 2, 1)
        return jnp.pad(
            array,
            ((0, 0), (0, rows - array.shape[1]), (0, width - query_block)),
            constant_values=fill,
        )

    per_block = word.reshape(nblocks, -1)
    lowest = jnp.min(jnp.where(per_block >= 0, per_block, words), axis=1)
    highest = jnp.max(per_block, axis=1)
    first = lowest // 8
    end = jnp.where(highest >= 0, highest // 8 + 1, 0)
    # Per (block, chunk of 8 selection rows): the smallest and largest valid
    # word. Served selections are ascending per row (compressed_dcp_blocks),
    # so a chunk spans few word groups. Monotone envelopes (suffix min of the
    # smallest, prefix max of the largest) turn "chunk c may hold a word of
    # group g" into a contiguous chunk range per group, a superset of the
    # chunks that do; any order stays exact, only the skipping shrinks.
    lo, hi = bitset_chunk_ranges(layout(word, -1), words)
    ranges = (lo.reshape(-1), hi.reshape(-1))
    return pl.pallas_call(
        functools.partial(_bitset_kernel, ranged=True),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            grid=(nblocks,),
            in_specs=[
                pl.BlockSpec((1, rows, width), lambda b, *_: (b, 0, 0)),
                pl.BlockSpec((1, rows, width), lambda b, *_: (b, 0, 0)),
            ],
            out_specs=pl.BlockSpec((1, words, width), lambda b, *_: (b, 0, 0)),
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        out_shape=jax.ShapeDtypeStruct((nblocks, words, width), jnp.int32),
        name="qsa_prefill_selection_bitset",
    )(first, end, *ranges, layout(word, -1), layout(bit, 0))


def scrub_fp8_nan_bytes(words):
    """Zero each FP8 E4M3FN NaN byte (0x7F or 0xFF) of packed uint32 ``words``; other
    bytes are unchanged.

    q38mm LB-NAN: the lean KV tile has no value guard,
    but a tile's unwritten slots can hold NaN bytes (the FP8 pool is born uninitialized,
    and a recycled page keeps another request's or a Mamba region's stale bytes); a
    masked probability is 0 and 0 x NaN is NaN in P.V. E4M3FN has no infinity, and NaN
    is exactly ``byte & 0x7F == 0x7F``: adding 1 to the low seven bits carries into bit
    7 of that byte only then, never into the next byte. Integer VPU ops on the packed
    words, no unpacking.
    """
    low = words & jnp.uint32(0x7F7F7F7F)
    nan_bits = (low + jnp.uint32(0x01010101)) & jnp.uint32(0x80808080)
    # 0xFF in every NaN byte: (b << 1) - (b >> 7) per set bit 7, exact modulo 2**32 for
    # the top byte too.
    nan_bytes = (nan_bits << 1) - (nan_bits >> 7)
    return words & ~nan_bytes


def _row_sum(p16: jax.Array, lane_sum: bool) -> jax.Array:
    """f32 row sums of bf16 probabilities [rows, keys]. lane_sum: the 128-lane blocks
    are added in bf16 first (one unpack per row vreg, not per key vreg); each bf16 add
    rounds <= 4 terms."""
    if not lane_sum:
        return jnp.sum(p16.astype(jnp.float32), axis=1)
    parts = [p16[:, i : i + 128] for i in range(0, p16.shape[1], 128)]
    while len(parts) > 1:
        parts = [a + b for a, b in zip(parts[::2], parts[1::2])] + parts[
            len(parts) & ~1 :
        ]
    return jnp.sum(parts[0].astype(jnp.float32), axis=1)


def _kernel(
    table_ref,
    active_tiles_ref,
    active_counts_ref,
    *refs,
    ratio: int,
    kv_tile: int,
    physical_page_size: int,
    pages_per_query: int,
    num_kv_tiles: int,
    head_dim: int,
    sm_scale: float,
    packing: int,
    kv_heads: int,
    q_heads_per_kv: int,
    query_block: int,
    k_scale: float,
    v_scale: float,
    kv_head_offset: int = 0,
    bf16_mxu: bool = False,
    query_tile: int = 256,
    lean: bool = False,
    return_lse: bool = False,
    dcp_world: int = 1,
    exp2_fold: bool = False,
    fp8_mxu: bool = False,
    bf16_softmax: bool = False,
    fos: int = 0,
    lean_tile: int = 0,
    mxu_rowsum: bool = False,
    gated: bool = False,
    fp8_qk: bool = False,
    lane_sum: bool = False,
    pipe: bool = False,
):
    # DCP: a fourth scalar operand holds this rank; its KV tiles are its owned
    # page-sized blocks only (local tile t is global block t * dcp_world + rank).
    rank_ref = refs[0] if dcp_world > 1 else None
    refs = refs[1:] if dcp_world > 1 else refs
    query_ref, bitset_ref, lengths_ref, cache_ref = refs[:4]
    gate_ref = refs[4] if gated else None
    output_ref = refs[5 if gated else 4]
    # q38jax: nonzero where a row of the block lost its mass
    flag_ref = refs[6] if gated else None
    refs = refs[7 if gated else 5 :]
    lse_ref = refs[0] if return_lse else None
    kv0_ref, kv1_ref, sem0_ref, sem1_ref, max_ref, mass_ref, accumulator_ref = refs[
        1 if return_lse else 0 : 8 if return_lse else 7
    ]
    p_ref = refs[-1] if pipe else None
    block = pl.program_id(0)
    positions = lengths_ref[:, 0] - 1
    row = jnp.arange(kv_tile, dtype=jnp.int32)
    count = active_counts_ref[block]

    def active_tile(slot, blk=block):
        slot = jnp.minimum(slot, num_kv_tiles - 1)
        return active_tiles_ref[blk * num_kv_tiles + slot]

    def copy_tiles(tile, kv_ref, sem_ref, blk=block):
        copies = []
        # One mask word covers ratio * 32 tokens. Split there because a
        # shared pool page may contain an odd number of these segments.
        copy_rows = min(kv_tile, physical_page_size, ratio * 32)
        for offset in range(0, kv_tile, copy_rows):
            # Local rows: under DCP the tiles walk this rank's own pages.
            logical = tile * kv_tile + offset
            page = logical // physical_page_size
            in_page = logical % physical_page_size
            # An odd final logical page has no second half. Its selection
            # word is zero; repeat a valid DMA address without exposing it.
            address = blk * pages_per_query + jnp.minimum(page, pages_per_query - 1)
            physical = table_ref[address]
            destination = (
                kv_ref if copy_rows == kv_tile else kv_ref.at[pl.ds(offset, copy_rows)]
            )
            copies.append(
                pltpu.make_async_copy(
                    cache_ref.at[
                        pl.ds(physical * physical_page_size + in_page, copy_rows)
                    ],
                    destination,
                    sem_ref,
                )
            )
        return copies

    def start_tile(tile, kv_ref, sem_ref, blk=block):
        for copy in copy_tiles(tile, kv_ref, sem_ref, blk):
            copy.start()

    def prefetch(blk):
        """The first two active tiles of block blk into kv0 / kv1."""
        n = active_counts_ref[blk]

        @pl.when(n > 0)
        def first():
            start_tile(active_tile(0, blk), kv0_ref, sem0_ref, blk)

        @pl.when(n > 1)
        def second():
            start_tile(active_tile(1, blk), kv1_ref, sem1_ref, blk)

    def wait_tile(tile, kv_ref, sem_ref):
        for copy in copy_tiles(tile, kv_ref, sem_ref):
            copy.wait()

    # q38jax: block 0 fetches its own first tiles before the query setup; every later
    # block's were started by the block before it, ahead of that block's epilogue.
    pl.when(block == 0)(lambda: prefetch(block))

    # The model produces BF16 queries.  A BF16 call boundary can avoid a large
    # FP32 input window while preserving the existing FP32 QK accumulation.
    if gated:  # q38jax: [query_block, heads * head_dim] rows, one lane slice per head
        q = jnp.stack(
            [
                query_ref[:, pl.ds(h * head_dim, head_dim)]
                for h in range(kv_heads * q_heads_per_kv)
            ],
            0,
        ).reshape(kv_heads, q_heads_per_kv, query_block, head_dim)
        if not fp8_qk:  # fp8_qk only reads q8, cast from the bf16 rows
            q = q.astype(jnp.float32)
    else:
        q = (
            query_ref[...]
            .astype(jnp.float32)
            .reshape(query_block, kv_heads, q_heads_per_kv, head_dim)
            .transpose(1, 2, 0, 3)
        )
    # BF16 queries and BF16/FP8 KV values are exact in BF16, so one BF16 MXU
    # pass with FP32 accumulation forms the same QK products as an FP32 dot,
    # which Mosaic runs as a multi-pass FP32 matmul.
    q16 = q.astype(jnp.bfloat16) if bf16_mxu else None
    # The FP32 path folds the softmax and key scales into the queries once per
    # block instead of scaling every score of every visited KV tile.
    score_scale = sm_scale * k_scale
    if exp2_fold:
        # KERN-MM L5D: scores in log2 units, so the softmax takes one exp2 per
        # score (Mosaic lowers exp as a multiply by log2(e) and an exp2).
        score_scale = score_scale * 1.4426950408889634
    # q38jax fp8_qk: the queries are fp8-rounded, so fp8 x fp8 QK is exact; scale the
    # f32 scores.
    q8 = q.astype(jnp.float8_e4m3fn) if fp8_qk else None
    if not bf16_mxu and not fp8_qk:
        q = q * score_scale
    exp_fn = jnp.exp2 if exp2_fold else jnp.exp
    if fp8_mxu and not fp8_qk:
        # KERN P17 R-A: BF16 MXU LHS (the scaled queries cast once per block)
        # against the cache's FP8 keys as MXU weights, BF16 values; the
        # served FP32 dot rounds its LHS to BF16 in its one pass anyway.
        q16 = q.astype(jnp.bfloat16)

    def split_kv(kv_ref, scrub=False):
        cache_words = kv_ref.bitcast(jnp.uint32).reshape(-1, head_dim)
        pairs = []
        head_axes = kv_ref.shape[1]
        for head_axis in range(head_axes):
            words = utils.strided_load(
                cache_words,
                head_axis,
                kv_tile * head_axes,
                head_axes,
            )
            if scrub:
                words = scrub_fp8_nan_bytes(words)
            pairs.extend(
                utils.convert_to_target_bitwidth(
                    words,
                    target_bitwidth=32 // packing,
                    kv_dtype=kv_ref.dtype,
                )
            )
        return pairs

    # Larger query blocks reuse one resident KV tile across query subtiles.
    num_query_tiles = query_block // query_tile
    # Preserve -inf initialization and all-masked-row guards exactly.
    # HUNT-ATTN L-A V2 (fos=2): the offset is a constant 0, so the carried "max" is 0
    # from the start and the final lse = 0 + log(mass) keeps its meaning.
    max_ref[...] = (
        jnp.zeros(max_ref.shape, jnp.float32)
        if fos == 2
        else jnp.full(max_ref.shape, -jnp.inf, jnp.float32)
    )
    mass_ref[...] = jnp.zeros(mass_ref.shape, jnp.float32)
    accumulator_ref[...] = jnp.zeros(accumulator_ref.shape, jnp.float32)

    def compute_tile(tile, kv_ref):
        logical = tile * kv_tile
        if dcp_world > 1:
            assert rank_ref is not None
            # Global token position of this owned block (masks, causality).
            logical = (tile * dcp_world + rank_ref[0]) * kv_tile
        # Dynamic scalar indexing must address a native 128-wide row.  Keep
        # query bits on that row and slice the statically known live prefix.
        # Query blocks longer than 256 rows store one bitset per 256 rows.
        parts = bitset_ref.shape[0]
        live = query_block // parts
        pieces = []
        for part in range(parts):
            tile_words = kv_tile // (ratio * 32)
            if tile_words > 1 and lean_tile:
                # HUNT-ATTN L-B (KERN-MM L5B's construction, f09cb0333): one selection
                # word covers ratio * 32 = 128 keys, one lane block; each block's bits
                # come from its own word, so no word-select chain runs over the whole
                # tile (bit-identical mask).
                lane_shift = (
                    lax.broadcasted_iota(jnp.int32, (1, ratio * 32), 1) // ratio
                )
                lane_bits = [
                    (
                        bitset_ref[part, tile_words * tile + index, :live][:, None]
                        >> lane_shift
                    )
                    & 1
                    for index in range(tile_words)
                ]
                pieces.append(jnp.concatenate(lane_bits, axis=1) != 0)
            elif tile_words > 1:
                # Select integer words before extracting bits. A select between
                # two bool matrices forces an unsupported Mosaic i1->i8 layout.
                word = bitset_ref[part, tile_words * tile, :live][:, None]
                for index in range(1, tile_words):
                    word = jnp.where(
                        row[None, :] < index * ratio * 32,
                        word,
                        bitset_ref[part, tile_words * tile + index, :live][:, None],
                    )
                pieces.append(((word >> ((row // ratio) % 32)[None, :]) & 1) != 0)
            else:
                word = bitset_ref[part, tile, :live]
                group_in_tile = row // ratio
                pieces.append(((word[:, None] >> group_in_tile[None, :]) & 1) != 0)
        visible = pieces[0] if parts == 1 else jnp.concatenate(pieces, axis=0)
        visible &= logical + row[None, :] <= positions[:, None]
        # HUNT-ATTN L-B: the lean tile has no guard, so it builds no written mask.
        written = (
            None
            if (lean_tile and fp8_mxu)
            else logical + lax.broadcasted_iota(jnp.int32, (kv_tile, head_dim), 0)
            < jnp.max(lengths_ref[:, 0])
        )
        # Decode each KV head once per tile; every query subtile reuses it.
        key_values = []
        # q38mm LB-NAN (G2): the lean tile scrubs FP8 NaN bytes from the packed words
        # instead of the per-element guard, so an unwritten slot reaches P.V as +0
        # (finite caches are unchanged, bit for bit).
        lean_fp8 = bool(lean_tile and fp8_mxu and kv_ref.dtype == jnp.float8_e4m3fn)
        for key, value in split_kv(kv_ref, scrub=lean_fp8)[
            kv_head_offset : kv_head_offset + kv_heads
        ]:
            if lean_fp8:
                # HUNT-ATTN L-B: FP8 keys and values reach the MXU without the
                # per-element guard; the scrub above made every slot finite, so masked
                # probabilities (exact zeros) contribute exact zeros.
                key_values.append(
                    (key, value if lean_tile == 1 else value.astype(jnp.bfloat16))
                )
                continue
            if fp8_mxu and kv_ref.dtype == jnp.float8_e4m3fn:
                # R-A: FP8 keys straight into the MXU (lean: a key only reaches
                # visible scores through the mask select); values exact in
                # BF16, guarded there (a masked probability is 0, 0 x NaN NaN).
                if not lean:
                    key = jnp.where(
                        jnp.isfinite(key) & written, key, jnp.zeros_like(key)
                    )
                # (isfinite lowers to tpu.weird, which takes F32 only)
                value = value.astype(jnp.float32)
                value = jnp.where(jnp.isfinite(value) & written, value, 0).astype(
                    jnp.bfloat16
                )
                key_values.append((key, value))
                continue
            if kv_ref.dtype == jnp.float8_e4m3fn:
                key = key.astype(jnp.float32)
                value = value.astype(jnp.float32)
                # A key only reaches visible (written, finite) scores through
                # the mask select below, so lean skips its guard. Values keep
                # theirs: a masked probability is 0, and 0 x NaN is NaN.
                if not lean:
                    key = jnp.where(jnp.isfinite(key) & written, key, 0)
                value = jnp.where(jnp.isfinite(value) & written, value, 0)
            else:
                key = jnp.where(written, key, 0)
                value = jnp.where(written, value, 0)
            if bf16_mxu:
                key = key.astype(jnp.bfloat16)
                value = value.astype(jnp.bfloat16)
            key_values.append((key, value))
        if pipe:
            # q38jax: FOS V2 with each unit's P.V issued after the next unit's QK and
            # softmax (P through a two-slot VMEM buffer), so MXU-bound P.V overlaps
            # VALU-bound softmax.
            assert p_ref is not None and fos == 2 and bf16_softmax
            rows = query_tile * q_heads_per_kv
            pending = None

            def flush(slot, qti, head, value):
                accumulator_ref[qti, head, :, :] = accumulator_ref[
                    qti, head, :, :
                ] + lax.dot(
                    p_ref[slot],
                    value,
                    dimension_numbers=(([1], [0]), ([], [])),
                    preferred_element_type=jnp.float32,
                )

            unit = 0
            for qti in range(num_query_tiles):
                start = qti * query_tile
                row_visible = jnp.broadcast_to(
                    visible[start : start + query_tile][None, :, :],
                    (q_heads_per_kv, query_tile, kv_tile),
                ).reshape(rows, kv_tile)
                for head, (key, value) in enumerate(key_values):
                    qsrc = q8 if fp8_qk else q16
                    assert qsrc is not None
                    query = qsrc[head, :, start : start + query_tile].reshape(
                        rows, head_dim
                    )
                    score = lax.dot(
                        query,
                        key,
                        dimension_numbers=(([1], [1]), ([], [])),
                        preferred_element_type=jnp.float32,
                    )
                    if fp8_qk:
                        score = score * score_scale
                    p16 = exp_fn(
                        jnp.where(
                            row_visible,
                            score.astype(jnp.bfloat16),
                            jnp.asarray(-jnp.inf, jnp.bfloat16),
                        )
                    )
                    slot = unit % 2
                    p_ref[slot] = p16
                    mass_ref[qti, head, :] = mass_ref[qti, head, :] + _row_sum(
                        p16, lane_sum
                    )
                    if pending is not None:
                        flush(*pending)
                    pending = (slot, qti, head, value)
                    unit += 1
            assert pending is not None
            flush(*pending)
            return
        for query_tile_index in range(num_query_tiles):
            start = query_tile_index * query_tile
            tile_visible = visible[start : start + query_tile]
            for head, (key, value) in enumerate(key_values):
                m = max_ref[query_tile_index, head, :]
                mass = mass_ref[query_tile_index, head, :]
                acc = accumulator_ref[query_tile_index, head, :, :]
                rows = query_tile * q_heads_per_kv
                if fp8_qk:
                    assert q8 is not None
                    query = q8[head, :, start : start + query_tile].reshape(
                        rows, head_dim
                    )
                elif bf16_mxu or fp8_mxu:
                    assert q16 is not None
                    query = q16[head, :, start : start + query_tile].reshape(
                        rows, head_dim
                    )
                else:
                    query = q[head, :, start : start + query_tile].reshape(
                        rows, head_dim
                    )
                score = lax.dot(
                    query,
                    key,
                    dimension_numbers=(([1], [1]), ([], [])),
                    preferred_element_type=jnp.float32,
                )
                if fp8_qk:
                    score = score * score_scale
                row_visible = jnp.broadcast_to(
                    tile_visible[None, :, :],
                    (q_heads_per_kv, query_tile, kv_tile),
                ).reshape(rows, kv_tile)
                if bf16_softmax and fos:
                    # HUNT-ATTN L-A on R-B: no exponentiation waits for this tile's row
                    # max.
                    s16 = jnp.where(
                        row_visible,
                        score.astype(jnp.bfloat16),
                        jnp.asarray(-jnp.inf, jnp.bfloat16),
                    )
                    off: jax.Array | None = None
                    if fos == 1:
                        # Lag-1: the offset is the carried max (0 for a row with no
                        # visible key yet), so it depends only on state from earlier
                        # tiles; this tile's max feeds the rescale, which is applied
                        # after P.V to the old state and the new terms alike.
                        off = jnp.where(jnp.isneginf(m), 0.0, m)
                        p16 = exp_fn(s16 - off.astype(jnp.bfloat16)[:, None])
                    else:
                        # Static offset 0: no row max at all.
                        p16 = exp_fn(s16)
                    weighted = lax.dot(
                        p16,
                        value,
                        dimension_numbers=(([1], [0]), ([], [])),
                        preferred_element_type=jnp.float32,
                    )
                    if mxu_rowsum:
                        row_sum = lax.dot(
                            p16,
                            jnp.ones((kv_tile, 128), jnp.bfloat16),
                            dimension_numbers=(([1], [0]), ([], [])),
                            preferred_element_type=jnp.float32,
                        )[:, 0]
                    else:
                        row_sum = _row_sum(p16, lane_sum)
                    if fos == 1:
                        next_m = jnp.maximum(
                            m, jnp.max(s16, axis=1).astype(jnp.float32)
                        )
                        assert off is not None
                        alpha = jnp.where(
                            jnp.isneginf(next_m), 1.0, exp_fn(off - next_m)
                        )
                        max_ref[query_tile_index, head, :] = next_m
                        mass_ref[query_tile_index, head, :] = (mass + row_sum) * alpha
                        accumulator_ref[query_tile_index, head, :, :] = (
                            acc + weighted
                        ) * alpha[:, None]
                    else:
                        mass_ref[query_tile_index, head, :] = mass + row_sum
                        accumulator_ref[query_tile_index, head, :, :] = acc + weighted
                    continue
                if bf16_softmax:
                    # KERN P17 R-B (on R-A): scores, the mask select, the row
                    # max, the subtraction and exp in packed BF16 (as the dense
                    # RPA kernel); the online state m / mass / acc stays FP32.
                    # m only ever holds BF16 values (a max of BF16 maxima), so
                    # its BF16 cast below is exact and the shift is consistent.
                    s16 = jnp.where(
                        row_visible,
                        score.astype(jnp.bfloat16),
                        jnp.asarray(-jnp.inf, jnp.bfloat16),
                    )
                    next_m = jnp.maximum(m, jnp.max(s16, axis=1).astype(jnp.float32))
                    finite_m = jnp.where(jnp.isneginf(next_m), 0.0, next_m)
                    p16 = exp_fn(s16 - finite_m.astype(jnp.bfloat16)[:, None])
                    alpha = jnp.where(jnp.isneginf(next_m), 1.0, exp_fn(m - next_m))
                    weighted = lax.dot(
                        p16,
                        value,
                        dimension_numbers=(([1], [0]), ([], [])),
                        preferred_element_type=jnp.float32,
                    )
                    max_ref[query_tile_index, head, :] = next_m
                    if mxu_rowsum:
                        # HUNT-ATTN: the probability row sum on the MXU (P . ones).
                        mass_ref[query_tile_index, head, :] = (
                            mass * alpha
                            + lax.dot(
                                p16,
                                jnp.ones((kv_tile, 128), jnp.bfloat16),
                                dimension_numbers=(([1], [0]), ([], [])),
                                preferred_element_type=jnp.float32,
                            )[:, 0]
                        )
                    else:
                        mass_ref[query_tile_index, head, :] = mass * alpha + jnp.sum(
                            p16.astype(jnp.float32), axis=1
                        )
                    accumulator_ref[query_tile_index, head, :, :] = (
                        acc * alpha[:, None] + weighted
                    )
                    continue
                score = jnp.where(
                    row_visible,
                    score * score_scale if bf16_mxu else score,
                    -jnp.inf,
                )
                next_m = jnp.maximum(m, jnp.max(score, axis=1))
                finite_m = jnp.where(jnp.isneginf(next_m), 0.0, next_m)
                prob = exp_fn(score - finite_m[:, None])
                alpha = jnp.where(jnp.isneginf(next_m), 1.0, exp_fn(m - next_m))
                if bf16_mxu:
                    # Values are exact in BF16; split the FP32 probabilities
                    # into two BF16 terms (about 16 mantissa bits), i.e. the
                    # BF16x3 product without its zero value-residual pass.
                    value16 = value
                    high = prob.astype(jnp.bfloat16)
                    low = (prob - high.astype(jnp.float32)).astype(jnp.bfloat16)
                    weighted = lax.dot(
                        high,
                        value16,
                        dimension_numbers=(([1], [0]), ([], [])),
                        preferred_element_type=jnp.float32,
                    ) + lax.dot(
                        low,
                        value16,
                        dimension_numbers=(([1], [0]), ([], [])),
                        preferred_element_type=jnp.float32,
                    )
                elif fp8_mxu:
                    # R-A: one BF16 pass of the probabilities (as the FP32 dot).
                    weighted = lax.dot(
                        prob.astype(jnp.bfloat16),
                        value,
                        dimension_numbers=(([1], [0]), ([], [])),
                        preferred_element_type=jnp.float32,
                    )
                else:
                    weighted = lax.dot(
                        prob,
                        value,
                        dimension_numbers=(([1], [0]), ([], [])),
                        preferred_element_type=jnp.float32,
                    )
                max_ref[query_tile_index, head, :] = next_m
                mass_ref[query_tile_index, head, :] = mass * alpha + jnp.sum(
                    prob, axis=1
                )
                accumulator_ref[query_tile_index, head, :, :] = (
                    acc * alpha[:, None] + weighted
                )

    def pair_step(pair, _):
        slot = pair * 2
        tile = active_tile(slot)
        wait_tile(tile, kv0_ref, sem0_ref)
        compute_tile(tile, kv0_ref)

        @pl.when(slot + 2 < count)
        def prefetch_next_even():
            start_tile(active_tile(slot + 2), kv0_ref, sem0_ref)

        tile = active_tile(slot + 1)
        wait_tile(tile, kv1_ref, sem1_ref)
        compute_tile(tile, kv1_ref)

        @pl.when(slot + 3 < count)
        def prefetch_next_odd():
            start_tile(active_tile(slot + 3), kv1_ref, sem1_ref)

        return None

    lax.fori_loop(0, count // 2, pair_step, None)

    @pl.when(count % 2 != 0)
    def consume_odd():
        tile = active_tile(count - 1)
        wait_tile(tile, kv0_ref, sem0_ref)
        compute_tile(tile, kv0_ref)

    pl.when(block + 1 < pl.num_programs(0))(lambda: prefetch(block + 1))

    output_tiles = []
    # q38jax: FOS V2 broke on a row iff its mass overflowed (inf / NaN) or fully
    # underflowed (0; every row has a visible key), so the flag checks the mass rows,
    # not every output element.
    bad_mass = jnp.zeros((query_tile * q_heads_per_kv,), jnp.bool_)
    for query_tile_index in range(num_query_tiles if gated else 0):
        assert gate_ref is not None
        rows = pl.ds(query_tile_index * query_tile, query_tile)
        for head in range(kv_heads):
            mass = mass_ref[query_tile_index, head, :]
            bad_mass = bad_mass | jnp.logical_not(jnp.isfinite(mass)) | (mass == 0)
            o = (
                accumulator_ref[query_tile_index, head, :, :]
                * (v_scale / jnp.where(mass == 0, 1, mass))[:, None]
            )
            for i in range(q_heads_per_kv):
                cols = pl.ds((head * q_heads_per_kv + i) * head_dim, head_dim)
                oi = (
                    o[i * query_tile : (i + 1) * query_tile]
                    .astype(jnp.bfloat16)
                    .astype(jnp.float32)
                )
                gi = jax.nn.sigmoid(gate_ref[rows, cols].astype(jnp.float32))
                output_ref[rows, cols] = (oi * gi).astype(output_ref.dtype)
    if gated:
        assert flag_ref is not None
        flag_ref[...] = jnp.broadcast_to(
            jnp.max(bad_mass.astype(jnp.int32)), flag_ref.shape
        )
    for query_tile_index in range(0 if gated else num_query_tiles):
        heads = []
        for head in range(kv_heads):
            mass = mass_ref[query_tile_index, head, :]
            acc = accumulator_ref[query_tile_index, head, :, :]
            heads.append(
                # The value scale is applied once here, not per KV tile.
                (acc * (v_scale / jnp.where(mass == 0, 1, mass))[:, None])
                .reshape(q_heads_per_kv, query_tile, head_dim)
                .transpose(1, 0, 2)
            )
        output_tiles.append(jnp.concatenate(heads, axis=1))
    if not gated:
        output_ref[...] = jnp.concatenate(output_tiles, axis=0).astype(output_ref.dtype)
    if return_lse:
        # Natural-log sum of the scaled scores; -inf for a row with no key.
        lse_tiles = []
        for query_tile_index in range(num_query_tiles):
            heads = []
            for head in range(kv_heads):
                m = max_ref[query_tile_index, head, :]
                mass = mass_ref[query_tile_index, head, :]
                if exp2_fold:
                    m = m * 0.6931471805599453  # log2 units back to natural log
                lse = jnp.where(
                    mass > 0, m + jnp.log(jnp.where(mass > 0, mass, 1)), -jnp.inf
                )
                heads.append(lse.reshape(q_heads_per_kv, query_tile).T)
            lse_tiles.append(jnp.concatenate(heads, axis=1))
        assert lse_ref is not None
        lse_ref[...] = jnp.concatenate(lse_tiles, axis=0)


@functools.partial(
    jax.jit,
    static_argnames=(
        "ratio",
        "kv_heads",
        "query_block",
        "kv_tile",
        "k_scale",
        "v_scale",
        "bf16_io",
        "kv_head_offset",
        "query_tile",
        "return_lse",
        "dcp_world",
        "local_blocks",
        "selection_runs",
        "exact",
    ),
)
def block_sparse_gqa_prefill(
    query,
    blocks,
    lengths,
    page_table,
    cache,
    *,
    ratio: int,
    kv_heads: int,
    query_block: int = 32,
    kv_tile: int = 128,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    bf16_io: bool = False,
    kv_head_offset: int = 0,
    query_tile: int | None = None,
    return_lse: bool = False,
    dcp_rank=None,
    dcp_world: int = 1,
    local_blocks: bool = False,
    selection_runs: int = 1,
    gate: jax.Array | None = None,
    out_weight: jax.Array | None = None,
    exact: bool = False,
):
    """Run exact selected-group attention with query-block KV reuse.

    q38jax exact (gated): run the FOS V2 guard's exact path directly (another kernel's
    fallback).

    q38jax selection_runs: each blocks row is that many equal-width ascending runs (-1
    holes).

    q38jax gate [tokens, heads * head_dim] bf16: returns bf16(bf16(o) * sigmoid(gate))
    as [tokens, heads * head_dim] (lane-dense rows, no relayout of q, gate or output);
    with out_weight [heads * head_dim, N], bf16(that @ out_weight) inside the FOS
    guard's branches (no copy of the attention output).

    q38jax ``local_blocks``: under DCP, blocks hold this rank's selected groups as
    rank-local ids (fused_dcp_blocks.dcp_own_selection), -1 elsewhere.

    ``return_lse``: also return lse [tokens, heads] (natural log of the scaled
    scores' sum, -inf for a row with no key); the output is then f32.
    ``dcp_rank`` (int32[1]) / ``dcp_world``: main-KV decode context parallel.
    A table entry covers ``dcp_world * page`` tokens; this rank attends the
    tokens with ``(t // page) % dcp_world == dcp_rank``, held in the entry's
    page at row ``t % page``. The KV tiles walk only those owned pages (one
    page per tile: ``kv_tile`` equal to the page), so no other rank's rows are
    fetched and the tile size does not grow with ``dcp_world``.

    ``kv_head_offset`` skips that many KV heads of each cache row: a paired
    main KV page stores a second layer's head after the first layer's.
    ``query_tile`` is the query subtile that shares one decoded KV tile; it
    defaults to ``default_query_tile``.
    """
    tokens, query_heads, head_dim = query.shape
    pages, physical_page_size, head_axis, packing, cache_dim = cache.shape
    if tokens % query_block or query_block % 8:
        raise ValueError("Token rows must form aligned query blocks")
    paired_pages = (
        kv_tile in PAIRED_KV_TILES and physical_page_size % 128 == 0 and ratio == 4
    )
    if paired_pages:
        if (
            head_dim != 256
            or cache.dtype != jnp.float8_e4m3fn
            or query_block % 128
            or query_block * query_heads > PAIRED_PAGE_MAX_QUERY_ROWS
            or not bf16_io
        ):
            raise ValueError(
                "Paired pages require BF16 D256 queries, an FP8 cache and a "
                "128-aligned query block within the measured state footprint"
            )
    elif kv_tile // ratio != 32 or max(physical_page_size, kv_tile) % min(
        physical_page_size, kv_tile
    ):
        raise ValueError(
            "Each KV tile must use one selection word or two FP8 mask segments"
        )
    if query_heads % kv_heads or cache_dim < head_dim:
        raise ValueError("QSA query and KV geometry is inconsistent")
    if kv_head_offset and (
        kv_head_offset < 0 or (kv_head_offset + kv_heads) * 2 > head_axis * packing
    ):
        raise ValueError("KV head offset exceeds the cache row's head slots")
    gated = gate is not None
    if out_weight is not None and not gated:
        raise ValueError("out_weight needs gate")
    if gated and (
        head_dim != cache_dim
        or not bf16_io
        or return_lse
        or gate.shape != (tokens, query_heads * head_dim)
    ):
        raise ValueError(
            f"gate {None if gate is None else gate.shape} needs bf16_io, no lse and "
            f"head_dim == cache_dim: {head_dim=}, {cache_dim=}"
        )
    original_head_dim = head_dim
    if not gated:
        query = jnp.pad(query, ((0, 0), (0, 0), (0, cache_dim - head_dim)))
    head_dim = cache_dim
    if packing != (2 if cache.dtype == jnp.bfloat16 else 4):
        raise ValueError("Cache packing does not match its dtype")

    dcp = dcp_rank is not None
    if dcp and not (paired_pages and kv_tile == physical_page_size):
        raise ValueError("DCP prefill needs paired pages, one owned page per KV tile")
    # Selection groups over the request's global token range; under DCP the
    # kernel walks only this rank's pages (one per table entry), so its tiles
    # and bitset words are the owned ones.
    groups = page_table.shape[1] * physical_page_size * dcp_world // ratio
    words_per_tile = kv_tile // (ratio * 32)
    num_kv_tiles = (
        page_table.shape[1] if dcp else (groups * ratio + kv_tile - 1) // kv_tile
    )
    words = ((num_kv_tiles * words_per_tile + 127) // 128) * 128
    nblocks = tokens // query_block
    native_query_width = ((query_block + 127) // 128) * 128
    # Blocks longer than 256 rows keep one [words, 256] bitset per 256 rows,
    # bounding the bitset kernel's lane width and VMEM windows.
    if query_block > 256 and query_block % 256:
        raise ValueError("Query blocks above 256 rows must be 256-aligned")
    parts = max(1, query_block // 256)
    part_width = native_query_width // parts
    rank: jax.Array | None = None
    if dcp:
        rank = jnp.asarray(dcp_rank, jnp.int32).reshape(-1)[0]

    # The bitset kernel numbers this rank's words itself, so the global bitset, its
    # relayout copy and the owned-word gather drop out (bit-identical).
    if local_blocks and not dcp:
        raise ValueError("local_blocks needs DCP with the owned bitset kernel")
    # q38jax: tile flags from the direct bitset kernel (no zero fill, no reduce over the
    # bitset).
    flagged = bool(
        not dcp and paired_pages and parts == 1 and part_width == query_block
    )
    owned = None
    if dcp:
        assert rank is not None
        owned = (rank, dcp_world, words_per_tile, num_kv_tiles * words_per_tile)
    bits_out = _selection_bitset(
        blocks,
        lengths,
        ratio=ratio,
        groups=groups,
        words=words,
        query_block=query_block // parts,
        width=part_width,
        runs=selection_runs,
        owned=owned,
        local_blocks=local_blocks if dcp else False,
        tile_words=words_per_tile if flagged else 0,
    )
    tile_flags: jax.Array | None = None
    if flagged:
        assert isinstance(bits_out, tuple)
        block_bits_native, tile_flags = bits_out
    else:
        assert not isinstance(bits_out, tuple)
        block_bits_native = bits_out
    part_bits = block_bits_native.reshape(nblocks, parts, words, part_width)
    if flagged:
        assert tile_flags is not None
        active = tile_flags[:, :num_kv_tiles] != 0
    elif paired_pages:
        active = jnp.any(
            part_bits[:, :, : words_per_tile * num_kv_tiles].reshape(
                nblocks, parts, num_kv_tiles, words_per_tile * part_width
            )
            != 0,
            axis=(1, 3),
        )
    else:
        active = jnp.any(part_bits[:, :, :num_kv_tiles] != 0, axis=(1, 3))
    active_tiles = _compact_active(active)
    active_counts = jnp.sum(active, axis=1, dtype=jnp.int32)
    table = page_table.reshape(nblocks, query_block, -1)[:, 0]

    if query_tile is None:
        query_tile = default_query_tile(query_block)
    if query_block % query_tile or query_tile % 8:
        raise ValueError("Query subtiles must evenly split the query block")
    # fp8 MXU weights + bf16 LHS, packed bf16 softmax, online softmax without the max
    # wait (FOS V2) on a lean KV tile, fp8 x fp8 QK, each unit's P.V issued after the
    # next unit's softmax, exp2 with log2(e) folded into the query scale.
    if cache.dtype != jnp.float8_e4m3fn:
        raise ValueError(f"prefill needs an fp8 KV cache, got {cache.dtype}")
    fos = 2
    lean_tile = 1
    state_shape = (
        query_block // query_tile,
        kv_heads,
        query_tile * (query_heads // kv_heads),
    )
    out_spec = (
        pl.BlockSpec((query_block, query_heads * head_dim), lambda b, *_: (b, 0))
        if gated
        else pl.BlockSpec((query_block, query_heads, head_dim), lambda b, *_: (b, 0, 0))
    )

    def call_kernel(fos_value):
        return pl.pallas_call(
            functools.partial(
                _kernel,
                ratio=ratio,
                kv_tile=kv_tile,
                physical_page_size=physical_page_size,
                pages_per_query=page_table.shape[1],
                num_kv_tiles=num_kv_tiles,
                head_dim=head_dim,
                sm_scale=original_head_dim**-0.5,
                packing=packing,
                kv_heads=kv_heads,
                q_heads_per_kv=query_heads // kv_heads,
                query_block=query_block,
                k_scale=k_scale,
                v_scale=v_scale,
                **({"kv_head_offset": kv_head_offset} if kv_head_offset else {}),
                query_tile=query_tile,
                lean=True,
                **({"return_lse": True} if return_lse else {}),
                **({"dcp_world": dcp_world} if dcp else {}),
                exp2_fold=True,
                fp8_mxu=True,
                bf16_softmax=True,
                **({"fos": fos_value} if fos_value else {}),
                lean_tile=lean_tile,
                **({"gated": True} if gated else {}),
                fp8_qk=True,
                lane_sum=True,
                **({"pipe": True} if fos_value == 2 else {}),
            ),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=4 if dcp else 3,
                grid=(nblocks,),
                in_specs=[
                    out_spec
                    if gated
                    else pl.BlockSpec(
                        (query_block, query_heads, head_dim),
                        lambda b, *_: (b, 0, 0),
                    ),
                    pl.BlockSpec(
                        (parts, words, part_width),
                        lambda b, *_: (b, 0, 0),
                    ),
                    pl.BlockSpec((query_block, 1), lambda b, *_: (b, 0)),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                    *([out_spec] if gated else []),
                ],
                out_specs=(
                    [
                        out_spec,
                        pl.BlockSpec((query_block, query_heads), lambda b, *_: (b, 0)),
                    ]
                    if return_lse
                    else [out_spec, pl.BlockSpec((8, 128), lambda b, *_: (b, 0))]
                    if gated
                    else out_spec
                ),
                scratch_shapes=[
                    pltpu.VMEM((kv_tile, head_axis, packing, head_dim), cache.dtype),
                    pltpu.VMEM((kv_tile, head_axis, packing, head_dim), cache.dtype),
                    pltpu.SemaphoreType.DMA,
                    pltpu.SemaphoreType.DMA,
                    pltpu.VMEM(state_shape, jnp.float32),
                    pltpu.VMEM(state_shape, jnp.float32),
                    pltpu.VMEM((*state_shape, head_dim), jnp.float32),
                    pltpu.VMEM(
                        (2, query_tile * (query_heads // kv_heads), kv_tile),
                        jnp.bfloat16,
                    ),
                ],
            ),
            # B128 retains two B64 FP32 online-softmax states so one resident KV
            # tile can serve twice as many queries.  The compiled production
            # kernel needs about 40.44 MB at the full T8192 production shape, just
            # above the effective limit produced by a 36 MiB setting.
            # Paired pages need 61.13 MiB at Q256 on v7; the tuned allowance
            # remains below its 64 MiB per core. Preserve the KV128 budgets.
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("arbitrary",),
                vmem_limit_bytes=(
                    PAIRED_PAGE_VMEM_MIB.get(
                        query_block, max(PAIRED_PAGE_VMEM_MIB.values())
                    )
                    if paired_pages
                    else 61
                    if query_block > 128
                    else 38
                    if query_block > 64
                    else 32
                )
                * 1024**2,
                disable_bounds_checks=True,
            ),
            out_shape=(
                [
                    jax.ShapeDtypeStruct(query.shape, jnp.float32),
                    jax.ShapeDtypeStruct((tokens, query_heads), jnp.float32),
                ]
                if return_lse
                else [
                    jax.ShapeDtypeStruct(
                        (tokens, query_heads * head_dim), jnp.bfloat16
                    ),
                    jax.ShapeDtypeStruct((nblocks * 8, 128), jnp.int32),
                ]
                if gated
                else jax.ShapeDtypeStruct(
                    query.shape, jnp.bfloat16 if bf16_io else jnp.float32
                )
            ),
            name=(
                "general_qsub256_state_ref_sparse_gqa_prefill_paired_pages"
                if paired_pages
                else "general_qsub256_state_ref_sparse_gqa_prefill"
            ),
        )(
            table.reshape(-1),
            active_tiles.reshape(-1),
            active_counts,
            *([jnp.asarray(dcp_rank, jnp.int32).reshape(1)] if dcp else []),
            (query.reshape(tokens, query_heads * head_dim) if gated else query).astype(
                jnp.bfloat16 if bf16_io else jnp.float32
            ),
            block_bits_native,
            lengths[:, None],
            cache.reshape(pages * physical_page_size, head_axis, packing, head_dim),
            *([gate.astype(jnp.bfloat16)] if gated else []),
        )

    if exact and not gated:
        raise ValueError("exact needs gate")
    output = call_kernel(0 if exact else fos)
    if gated:
        y, flags = output
        fin = (
            (lambda v: v)
            if out_weight is None
            else (
                lambda v: jnp.dot(
                    v, out_weight, preferred_element_type=jnp.float32
                ).astype(jnp.bfloat16)
            )
        )
        if exact:
            return fin(y)
        # The FOS V2 guard on the kernel's per-block mass flags.
        return lax.cond(
            jnp.any(flags != 0),
            lambda _: fin(call_kernel(0)[0]),
            lambda _: fin(y),
            None,
        )
    # HUNT-ATTN L-A V2 guard: a static offset of 0 is exact while every visible
    # logit lies inside the exp range. A row that overflowed (inf / NaN) or
    # underflowed (no mass although it owns a visible key) makes the whole call
    # rerun on the exact R-B path, so V2 never returns a non-finite or empty row.
    gid = jnp.where(blocks >= 0, blocks, 0)
    tail = lengths // ratio
    if dcp:

        def own(g):
            return ((g * ratio) // physical_page_size) % dcp_world == rank
    else:

        def own(g):
            return jnp.ones(g.shape, bool)

    if local_blocks:
        has_key = jnp.any(blocks >= 0, axis=1) | ((lengths % ratio != 0) & own(tail))
    else:
        has_key = jnp.any((blocks >= 0) & own(gid), axis=1) | (
            (lengths % ratio != 0) & own(tail)
        )
    has_key &= lengths > 0
    if return_lse:
        out_v, lse_v = output
        bad = jnp.any(has_key[:, None] & ~jnp.isfinite(lse_v)) | jnp.any(
            jnp.isnan(out_v)
        )
    else:
        bad = jnp.any(~jnp.isfinite(output))
    output = lax.cond(bad, lambda _: call_kernel(0), lambda _: output, None)
    if return_lse:
        return output[0][:, :, :original_head_dim], output[1]
    return output[:, :, :original_head_dim]
