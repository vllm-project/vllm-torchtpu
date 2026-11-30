# SPDX-License-Identifier: Apache-2.0
"""QSA block-sparse prefill with query-block reuse across paged KV tiles."""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.experimental.batched_rpa import utils
from vllm_torchtpu.models.qwen4_exp.exp.kernels.prefill_tiles import (
    PAIRED_PAGE_VMEM_MIB,
)
from vllm_torchtpu.models.qwen4_exp.exp.kernels.rounding import bf16

# Extra query blocks of the intermediate block-aligned prefill layout, for
# steps whose aligned requests overflow the token bucket by a few blocks
# (several prefill chunks). Larger overflows take the worst-case layout.
SPARE_QUERY_BLOCKS = 4


# A Q24 Q256 block keeps 256 x 24 query-head rows of state resident; fewer
# query heads per rank (tensor-parallel shards) afford proportionally longer
# query blocks for the same online-softmax state.
PAIRED_PAGE_MAX_QUERY_ROWS = 256 * 24
# KV tiles spanning several 128-token FP8 mask segments (selection words).
# 2048: main-KV DCP4 over TP8's 512-row pages (one table entry per KV tile).
PAIRED_KV_TILES = (256, 512, 1024, 2048)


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
    sel_valid = (blocks >= 0) & (blocks < groups)
    if (
        envs.VLLM_TPU_QSA_PREFILL_TAIL_ALIGN
        or envs.VLLM_TPU_QSA_PREFILL_ACTIVE_PREFIX
    ):
        sel_valid = sel_valid & (lengths > 0)[:, None]
    valid = jnp.concatenate(
        (
            sel_valid,
            ((lengths > 0) & (lengths % ratio != 0) & (tail < groups))[:, None],
        ),
        axis=1,
    )
    word = jnp.where(valid, selected // 32, -1)
    bit = jnp.where(valid, jnp.int32(1) << (selected % 32), 0)
    return word, bit


def _scatter_bitset(blocks, lengths, *, ratio, groups, words):
    """int32[tokens, words] selection bitset by a per-row scatter-add.

    XLA:TPU sorts every (row, word) index of this scatter because the
    indices repeat; this is the reference for ``_selection_bitset``.
    """
    word, bit = _selection_words(blocks, lengths, ratio=ratio, groups=groups)
    invalid = words + jnp.arange(word.shape[1], dtype=jnp.int32)
    indices = jnp.where(word >= 0, word, invalid[None, :])
    return jax.vmap(
        lambda row, weight: (
            jnp.zeros((words,), jnp.int32).at[row].add(weight, mode="drop")
        )
    )(indices, bit)


def _bitset_kernel(first_ref, end_ref, word_ref, bit_ref, out_ref):
    """Fill one query block's ``[words, width]`` bitset, eight words a step.

    Each step compares every selection of the block against eight word
    indices. Selections sit on sublanes and queries on lanes, so the
    selection reduction is elementwise until one final sublane all-reduce.
    Adding the bits reproduces the scatter-add exactly, duplicates included.
    """
    block = pl.program_id(0)
    rows, width = word_ref.shape[1:]
    out_ref[...] = jnp.zeros(out_ref.shape, jnp.int32)
    sublane = lax.broadcasted_iota(jnp.int32, (8, width), 0)

    def group(index, _):
        base = index * 8

        def accumulate(chunk, accs):
            start = pl.multiple_of(chunk * 8, 8)
            word = word_ref[0, pl.ds(start, 8), :]
            bit = bit_ref[0, pl.ds(start, 8), :]
            return tuple(
                acc + jnp.where(word == base + k, bit, 0) for k, acc in enumerate(accs)
            )

        accs = lax.fori_loop(
            0,
            rows // 8,
            accumulate,
            tuple(jnp.zeros((8, width), jnp.int32) for _ in range(8)),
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


def _selection_bitset(
    blocks,
    lengths,
    *,
    ratio,
    groups,
    words,
    query_block,
    width,
    interpret=False,
):
    """int32[blocks, words, width] selection bitset without a scatter.

    Equals ``_scatter_bitset`` reshaped to query blocks, transposed to
    word-major rows and zero padded to ``width`` query lanes. Each block only
    visits the eight-word groups between its smallest and largest selected
    word, so the cost follows the context length instead of a global sort
    over every selection.
    """
    tokens = blocks.shape[0]
    nblocks = tokens // query_block
    word, bit = _selection_words(blocks, lengths, ratio=ratio, groups=groups)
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
    return pl.pallas_call(
        _bitset_kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(nblocks,),
            in_specs=[
                pl.BlockSpec((1, rows, width), lambda b, *_: (b, 0, 0)),
                pl.BlockSpec((1, rows, width), lambda b, *_: (b, 0, 0)),
            ],
            out_specs=pl.BlockSpec((1, words, width), lambda b, *_: (b, 0, 0)),
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        out_shape=jax.ShapeDtypeStruct((nblocks, words, width), jnp.int32),
        interpret=interpret,
        name="qsa_prefill_selection_bitset",
    )(first, end, layout(word, -1), layout(bit, 0))


def _kernel(
    table_ref,
    active_tiles_ref,
    active_counts_ref,
    dcp_rank_ref,
    query_ref,
    bitset_ref,
    lengths_ref,
    cache_ref,
    output_ref,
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
    dcp_interleave: int = 0,
):
    lse_ref = refs[0] if return_lse else None
    kv0_ref, kv1_ref, sem0_ref, sem1_ref, max_ref, mass_ref, accumulator_ref = refs[
        1 if return_lse else 0 :
    ]
    block = pl.program_id(0)
    # The model produces BF16 queries.  A BF16 call boundary can avoid a large
    # FP32 input window while preserving the existing FP32 QK accumulation.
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
    if not bf16_mxu:
        q = q * score_scale
    positions = lengths_ref[:, 0] - 1
    # DCP: a KV tile is one table entry, dcp_world pages of tokens, of which
    # this rank holds the page at token offset dcp_rank * page; only those
    # rows are copied and attended (the other ranks' rows are masked anyway).
    tile_rows = kv_tile // dcp_world
    rank_offset = dcp_rank_ref[0] * tile_rows if dcp_world > 1 else 0
    row = jnp.arange(tile_rows, dtype=jnp.int32)
    count = active_counts_ref[block]

    def active_tile(slot):
        slot = jnp.minimum(slot, num_kv_tiles - 1)
        return active_tiles_ref[block * num_kv_tiles + slot]

    def copy_tiles(tile, kv_ref, sem_ref):
        copies = []
        # One mask word covers ratio * 32 tokens. Split there because a
        # shared pool page may contain an odd number of these segments.
        copy_rows = min(tile_rows, physical_page_size, ratio * 32)
        # DCP: a table entry covers dcp_world pages' worth of tokens and this
        # rank's rows sit in that entry's page. With dcp_interleave, units of
        # that many tokens alternate over the ranks, so this tile's rows start
        # at row (tile offset in the entry // kv_tile) * tile_rows.
        entry_span = physical_page_size * dcp_world
        if dcp_world > 1 and dcp_interleave:
            row_base = (tile * kv_tile) % entry_span // kv_tile * tile_rows
        for offset in range(0, tile_rows, copy_rows):
            logical = tile * kv_tile + offset
            page = logical // entry_span
            if dcp_world > 1 and dcp_interleave:
                in_page = row_base + offset
            else:
                in_page = logical % physical_page_size
            # An odd final logical page has no second half. Its selection
            # word is zero; repeat a valid DMA address without exposing it.
            address = block * pages_per_query + jnp.minimum(page, pages_per_query - 1)
            physical = table_ref[address]
            destination = (
                kv_ref if copy_rows == tile_rows else kv_ref.at[pl.ds(offset, copy_rows)]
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

    def start_tile(tile, kv_ref, sem_ref):
        for copy in copy_tiles(tile, kv_ref, sem_ref):
            copy.start()

    def wait_tile(tile, kv_ref, sem_ref):
        for copy in copy_tiles(tile, kv_ref, sem_ref):
            copy.wait()

    def split_kv(kv_ref):
        cache_words = kv_ref.bitcast(jnp.uint32).reshape(-1, head_dim)
        pairs = []
        head_axes = kv_ref.shape[1]
        for head_axis in range(head_axes):
            words = utils.strided_load(
                cache_words,
                head_axis,
                tile_rows * head_axes,
                head_axes,
            )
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
    max_ref[...] = jnp.full(max_ref.shape, -jnp.inf, jnp.float32)
    mass_ref[...] = jnp.zeros(mass_ref.shape, jnp.float32)
    accumulator_ref[...] = jnp.zeros(accumulator_ref.shape, jnp.float32)

    def compute_tile(tile, kv_ref):
        logical = tile * kv_tile + rank_offset
        # Dynamic scalar indexing must address a native 128-wide row.  Keep
        # query bits on that row and slice the statically known live prefix.
        # Query blocks longer than 256 rows store one bitset per 256 rows.
        parts = bitset_ref.shape[0]
        live = query_block // parts
        pieces = []
        tile_words = tile_rows // (ratio * 32)
        word_base = (kv_tile // (ratio * 32)) * tile + rank_offset // (ratio * 32)
        for part in range(parts):
            if tile_words > 1:
                # Select integer words before extracting bits. A select between
                # two bool matrices forces an unsupported Mosaic i1->i8 layout.
                word = bitset_ref[part, word_base, :live][:, None]
                for index in range(1, tile_words):
                    word = jnp.where(
                        row[None, :] < index * ratio * 32,
                        word,
                        bitset_ref[part, word_base + index, :live][:, None],
                    )
                pieces.append(((word >> ((row // ratio) % 32)[None, :]) & 1) != 0)
            else:
                word = bitset_ref[part, word_base, :live]
                group_in_tile = row // ratio
                pieces.append(((word[:, None] >> group_in_tile[None, :]) & 1) != 0)
        visible = pieces[0] if parts == 1 else jnp.concatenate(pieces, axis=0)
        visible &= logical + row[None, :] <= positions[:, None]
        written = logical + lax.broadcasted_iota(
            jnp.int32, (tile_rows, head_dim), 0
        ) < jnp.max(lengths_ref[:, 0])
        # Decode each KV head once per tile; every query subtile reuses it.
        key_values = []
        for key, value in split_kv(kv_ref)[kv_head_offset : kv_head_offset + kv_heads]:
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
        for query_tile_index in range(num_query_tiles):
            start = query_tile_index * query_tile
            tile_visible = visible[start : start + query_tile]
            for head, (key, value) in enumerate(key_values):
                m = max_ref[query_tile_index, head, :]
                mass = mass_ref[query_tile_index, head, :]
                acc = accumulator_ref[query_tile_index, head, :, :]
                rows = query_tile * q_heads_per_kv
                if bf16_mxu:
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
                row_visible = jnp.broadcast_to(
                    tile_visible[None, :, :],
                    (q_heads_per_kv, query_tile, tile_rows),
                ).reshape(rows, tile_rows)
                score = jnp.where(
                    row_visible,
                    score * score_scale if bf16_mxu else score,
                    -jnp.inf,
                )
                next_m = jnp.maximum(m, jnp.max(score, axis=1))
                finite_m = jnp.where(jnp.isneginf(next_m), 0.0, next_m)
                prob = jnp.exp(score - finite_m[:, None])
                alpha = jnp.where(jnp.isneginf(next_m), 1.0, jnp.exp(m - next_m))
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

    @pl.when(count > 0)
    def prefetch_first():
        start_tile(active_tile(0), kv0_ref, sem0_ref)

    @pl.when(count > 1)
    def prefetch_second():
        start_tile(active_tile(1), kv1_ref, sem1_ref)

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

    output_tiles = []
    for query_tile_index in range(num_query_tiles):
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
    output_ref[...] = jnp.concatenate(output_tiles, axis=0).astype(output_ref.dtype)
    if return_lse:
        # Natural-log sum of the scaled scores; -inf for a row with no key.
        lse_tiles = []
        for query_tile_index in range(num_query_tiles):
            heads = []
            for head in range(kv_heads):
                m = max_ref[query_tile_index, head, :]
                mass = mass_ref[query_tile_index, head, :]
                lse = jnp.where(
                    mass > 0, m + jnp.log(jnp.where(mass > 0, mass, 1)), -jnp.inf
                )
                heads.append(lse.reshape(q_heads_per_kv, query_tile).T)
            lse_tiles.append(jnp.concatenate(heads, axis=1))
        lse_ref[...] = jnp.concatenate(lse_tiles, axis=0)


def _block_page_table(page_table, nblocks: int, query_block: int):
    """Accept either per-block ``[nblocks, P]`` or per-token ``[tokens, P]`` tables."""
    if page_table.shape[0] == nblocks:
        return page_table
    return page_table.reshape(nblocks, query_block, -1)[:, 0]


def _aligned_block_sources(starts, offsets, real, rows, max_tokens, query_block):
    """Block-head source indices ``[max_tokens // query_block]`` for ``page_table``."""
    dest = jnp.arange(0, max_tokens, query_block, dtype=jnp.int32)
    requests = real.shape[0]
    if dest.shape[0] * requests <= 4096:
        req = jnp.sum(offsets[1:][None, :] <= dest[:, None], axis=1, dtype=jnp.int32)
    else:
        req = jnp.searchsorted(offsets[1:], dest, side="right").astype(jnp.int32)
    req = jnp.minimum(req, requests - 1)
    position = dest - offsets[req]
    source = starts[req] + position
    filled = (
        (dest < offsets[-1])
        & (position < real[req])
        & (source < starts[-1])
        & (source < rows)
    )
    return jnp.clip(source, 0, max(rows - 1, 0)).astype(jnp.int32), filled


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
        "dcp_interleave",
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
    dcp_interleave: int = 0,
    block_bits=None,
):
    """Run exact selected-group attention with query-block KV reuse.

    ``return_lse``: also return lse [tokens, heads] (natural log of the scaled
    scores' sum, -inf for a row with no key); the output is then f32.
    ``dcp_rank`` (int32[1]) / ``dcp_world``: main-KV decode context parallel.
    A table entry covers ``dcp_world * page`` tokens; this rank attends the
    tokens with ``(t // page) % dcp_world == dcp_rank``, held in the entry's
    page at row ``t % page``. Needs paired pages with ``kv_tile`` equal to
    one entry.

    ``dcp_interleave`` (tokens, a multiple of 128 dividing the page; 0 = one
    page): ownership alternates in units of that many tokens instead,
    ``(t // I) % dcp_world``, at row ``(o // (I * D)) * I + o % I`` of the
    entry's page (``o = t % (D * page)``, ``qsa_rpa.dcp_owner_row``); ``kv_tile``
    is then ``D * I``. A TP1 stage's 3,200-row pages under PCP keep the paired
    kernel this way.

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
    original_head_dim = head_dim
    query = jnp.pad(query, ((0, 0), (0, 0), (0, cache_dim - head_dim)))
    head_dim = cache_dim
    if packing != (2 if cache.dtype == jnp.bfloat16 else 4):
        raise ValueError("Cache packing does not match its dtype")

    dcp = dcp_rank is not None
    interleave = dcp_interleave or physical_page_size
    if dcp and (physical_page_size % interleave or interleave % (ratio * 32)):
        raise ValueError("DCP interleave must divide the page in whole selection words")
    if dcp and not (paired_pages and kv_tile == dcp_world * interleave):
        raise ValueError(
            "DCP prefill needs paired pages, one interleave unit per rank per KV tile"
        )
    groups = page_table.shape[1] * physical_page_size * dcp_world // ratio
    num_kv_tiles = (groups * ratio + kv_tile - 1) // kv_tile
    words_per_tile = kv_tile // (ratio * 32)
    words = ((num_kv_tiles * words_per_tile + 127) // 128) * 128
    nblocks = tokens // query_block
    native_query_width = ((query_block + 127) // 128) * 128
    # Blocks longer than 256 rows keep one [words, 256] bitset per 256 rows,
    # bounding the bitset kernel's lane width and VMEM windows.
    if query_block > 256 and query_block % 256:
        raise ValueError("Query blocks above 256 rows must be 256-aligned")
    parts = max(1, query_block // 256)
    part_width = native_query_width // parts
    if dcp:
        # One selection word covers ratio * 32 tokens, within one page's rows.
        word_tokens = jnp.arange(words, dtype=jnp.int32) * (ratio * 32)
        owned_words = (
            (word_tokens // interleave) % dcp_world
            == jnp.asarray(dcp_rank, jnp.int32).reshape(-1)[0]
        ).astype(jnp.int32)
    if block_bits is not None:
        # P-ATTN D2 fallback (union_walk_prefill share_bits): the caller already
        # built this step's selection bitset in this layout (the same bits
        # _selection_bitset would produce: [blocks, words, native width]).
        if dcp or parts != 1 or not envs.VLLM_TPU_QSA_PREFILL_BITSET_KERNEL:
            raise ValueError("a precomputed bitset needs one 256-row part, no DCP and the bitset kernel")
        if tuple(block_bits.shape) != (nblocks, words, part_width):
            raise ValueError(f"block_bits {block_bits.shape} != {(nblocks, words, part_width)}")
    if envs.VLLM_TPU_QSA_PREFILL_BITSET_KERNEL:
        block_bits_native = block_bits if block_bits is not None else _selection_bitset(
            blocks,
            lengths,
            ratio=ratio,
            groups=groups,
            words=words,
            query_block=query_block // parts,
            width=part_width,
        )
        if dcp:
            block_bits_native = block_bits_native * owned_words[None, :, None]
        part_bits = block_bits_native.reshape(nblocks, parts, words, part_width)
        if paired_pages:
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
        table = _block_page_table(page_table, nblocks, query_block)
    elif (
        not dcp
        and paired_pages
        and query_block == 256
        and tokens * words * 4 >= 16 * 1024**2
    ):
        batch = 8
        while batch > 1 and batch * query_block * words * 4 >= 16 * 1024**2:
            batch //= 2
        table, active_tiles, active_counts, block_bits_native = (
            _prepare_metadata_bounded(
                blocks,
                lengths,
                page_table,
                ratio=ratio,
                query_block=query_block,
                kv_tile=kv_tile,
                physical_page_size=physical_page_size,
                batch_size=batch,
            )
        )
    else:
        bitset = _scatter_bitset(
            blocks, lengths, ratio=ratio, groups=groups, words=words
        )
        if dcp:
            bitset = bitset * owned_words[None, :]

        nblocks = tokens // query_block
        block_bits = bitset.reshape(nblocks, query_block, words)
        if paired_pages:
            active = jnp.any(
                block_bits[:, :, : words_per_tile * num_kv_tiles].reshape(
                    nblocks, query_block, num_kv_tiles, words_per_tile
                )
                != 0,
                axis=(1, 3),
            )
        else:
            active = jnp.any(block_bits[:, :, :num_kv_tiles] != 0, axis=1)
        native_query_width = ((query_block + 127) // 128) * 128
        block_bits_native = jnp.pad(
            block_bits.transpose(0, 2, 1),
            ((0, 0), (0, 0), (0, native_query_width - query_block)),
        )
        active_tiles = _compact_active(active)
        active_counts = jnp.sum(active, axis=1, dtype=jnp.int32)
        table = _block_page_table(page_table, nblocks, query_block)
    if parts > 1 and not envs.VLLM_TPU_QSA_PREFILL_BITSET_KERNEL:
        block_bits_native = (
            block_bits_native.reshape(nblocks, words, parts, part_width)
            .transpose(0, 2, 1, 3)
            .reshape(nblocks * parts, words, part_width)
        )

    if query_tile is None:
        query_tile = default_query_tile(query_block)
    if query_block % query_tile or query_tile % 8:
        raise ValueError("Query subtiles must evenly split the query block")
    bf16_mxu = (
        envs.VLLM_TPU_QSA_PREFILL_BF16_MXU
        and bf16_io
        and query_tile % 16 == 0
        and cache.dtype in (jnp.float8_e4m3fn, jnp.bfloat16)
    )
    state_shape = (
        query_block // query_tile,
        kv_heads,
        query_tile * (query_heads // kv_heads),
    )
    out_spec = pl.BlockSpec(
        (query_block, query_heads, head_dim),
        lambda b, *_: (b, 0, 0),
    )
    output = pl.pallas_call(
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
            **({"bf16_mxu": True} if bf16_mxu else {}),
            query_tile=query_tile,
            **({"lean": True} if envs.VLLM_TPU_QSA_PREFILL_LEAN else {}),
            **({"return_lse": True} if return_lse else {}),
            **({"dcp_world": dcp_world} if dcp else {}),
            **(
                {"dcp_interleave": interleave}
                if dcp and interleave != physical_page_size
                else {}
            ),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            grid=(nblocks,),
            in_specs=[
                pl.BlockSpec(
                    (query_block, query_heads, head_dim),
                    lambda b, *_: (b, 0, 0),
                ),
                pl.BlockSpec(
                    (parts, words, part_width),
                    lambda b, *_: (b, 0, 0),
                ),
                pl.BlockSpec((query_block, 1), lambda b, *_: (b, 0)),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=(
                [out_spec, pl.BlockSpec((query_block, query_heads), lambda b, *_: (b, 0))]
                if return_lse
                else out_spec
            ),
            scratch_shapes=[
                pltpu.VMEM((kv_tile // dcp_world, head_axis, packing, head_dim), cache.dtype),
                pltpu.VMEM((kv_tile // dcp_world, head_axis, packing, head_dim), cache.dtype),
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
                pltpu.VMEM(state_shape, jnp.float32),
                pltpu.VMEM(state_shape, jnp.float32),
                pltpu.VMEM((*state_shape, head_dim), jnp.float32),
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
        (
            jnp.asarray(dcp_rank, jnp.int32).reshape(-1)[:1]
            if dcp
            else jnp.zeros((1,), jnp.int32)
        ),
        query.astype(jnp.bfloat16 if bf16_io else jnp.float32),
        block_bits_native,
        lengths[:, None],
        cache.reshape(pages * physical_page_size, head_axis, packing, head_dim),
    )
    if return_lse:
        return output[0][:, :, :original_head_dim], output[1]
    return output[:, :, :original_head_dim]


def block_sparse_gqa_attention(
    query,
    gate,
    blocks,
    lengths,
    page_table,
    cache,
    starts,
    *,
    kv_heads: int,
    ratio: int,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    query_block: int = 32,
    kv_tile: int = 128,
    kv_head_offset: int = 0,
    query_tile: int | None = None,
    dcp=None,
    return_lse: bool = False,
):
    """Align requests, share KV tiles, then restore the original token order.

    With ``return_lse`` returns ``(out, lse, cache)``: ``out`` f32, normalized
    and not gated, ``lse`` [tokens, heads] (-inf for an empty row). ``dcp =
    (rank int32[1], D)``: attend this rank's owned main-KV rows (see
    ``block_sparse_gqa_prefill``)."""
    real = starts[1:] - starts[:-1]
    offset = {"kv_head_offset": kv_head_offset} if kv_head_offset else {}
    if query_tile is not None:
        offset["query_tile"] = query_tile
    if return_lse:
        offset["return_lse"] = True
    if dcp is not None:
        offset["dcp_rank"], offset["dcp_world"] = dcp[0], dcp[1]
        if len(dcp) > 2 and dcp[2]:
            offset["dcp_interleave"] = dcp[2]

    tail_align = envs.VLLM_TPU_QSA_PREFILL_TAIL_ALIGN
    active_prefix = envs.VLLM_TPU_QSA_PREFILL_ACTIVE_PREFIX
    tail_mask = tail_align or active_prefix
    tok_valid = jnp.arange(len(query), dtype=jnp.int32) < starts[-1]

    def run_aligned(_):
        if not tail_mask:
            return block_sparse_gqa_prefill(
                query,
                blocks,
                lengths,
                page_table,
                cache,
                ratio=ratio,
                kv_heads=kv_heads,
                query_block=query_block,
                kv_tile=kv_tile,
                k_scale=k_scale,
                v_scale=v_scale,
                bf16_io=True,
                **offset,
            )
        aligned_lengths = jnp.where(tok_valid, lengths, 0)

        def call_prefix(sub_len: int):
            if sub_len == 0:
                if return_lse:
                    return (
                        jnp.zeros(query.shape, jnp.float32),
                        jnp.full(query.shape[:2], -jnp.inf, jnp.float32),
                    )
                return jnp.zeros(query.shape, jnp.bfloat16)
            sub_table = (
                page_table[:sub_len:query_block]
                if tail_align
                else page_table[:sub_len]
            )
            res = block_sparse_gqa_prefill(
                query[:sub_len],
                blocks[:sub_len],
                aligned_lengths[:sub_len],
                sub_table,
                cache,
                ratio=ratio,
                kv_heads=kv_heads,
                query_block=query_block,
                kv_tile=kv_tile,
                k_scale=k_scale,
                v_scale=v_scale,
                bf16_io=True,
                **offset,
            )
            if sub_len == len(query):
                return res
            pad = len(query) - sub_len
            if return_lse:
                return (
                    jnp.pad(res[0], ((0, pad), (0, 0), (0, 0)), constant_values=0),
                    jnp.pad(res[1], ((0, pad), (0, 0)), constant_values=-jnp.inf),
                )
            return jnp.pad(res, ((0, pad), (0, 0), (0, 0)), constant_values=0)

        if active_prefix:
            nblocks = len(query) // query_block
            tiers = sorted(
                {
                    0,
                    (nblocks // 4) * query_block,
                    (nblocks // 2) * query_block,
                    len(query),
                }
            )
            if len(tiers) > 1:
                tier_idx = jnp.sum(starts[-1] > jnp.asarray(tiers[:-1], jnp.int32))
                return lax.switch(
                    tier_idx,
                    [functools.partial(lambda n, _: call_prefix(n), n) for n in tiers],
                    None,
                )
        return call_prefix(len(query))

    padded = ((real + query_block - 1) // query_block) * query_block
    offsets = jnp.concatenate((jnp.zeros((1,), jnp.int32), jnp.cumsum(padded)))
    # Each request starts on a query-block boundary, so a block never spans
    # two requests (the kernel shares one page-table row and one KV tile list
    # per block). In the worst case every request wastes query_block - 1 rows.
    worst_tokens = (
        (len(query) + (query_block - 1) * (len(starts) - 1) + query_block - 1)
        // query_block
        * query_block
    )
    # Usually the block-aligned layout still fits the step's own token
    # bucket: a single prefill chunk wastes < query_block rows, and empty
    # rows of the bucket absorb that. A few more blocks cover a few chunks.
    # Padding to the worst case would double an 8192-token step.
    bucket_tokens = (len(query) + query_block - 1) // query_block * query_block
    sizes = sorted(
        {
            min(bucket_tokens + extra * query_block, worst_tokens)
            for extra in (0, SPARE_QUERY_BLOCKS, worst_tokens)
        }
    )

    def run_with_padding(max_tokens):
        req = jnp.searchsorted(starts[1:], jnp.arange(len(query)), side="right")
        req = jnp.minimum(req, len(real) - 1)
        positions = jnp.arange(len(query)) - starts[req]
        valid = jnp.arange(len(query)) < starts[-1]
        slots = jnp.where(valid, offsets[req] + positions, max_tokens)

        def align(array, fill):
            shape = (max_tokens, *array.shape[1:])
            return jnp.full(shape, fill, array.dtype).at[slots].set(array, mode="drop")

        if tail_align:
            b_src, b_fill = _aligned_block_sources(
                starts, offsets, real, len(query), max_tokens, query_block
            )
            aligned_table = jnp.where(
                b_fill[:, None],
                jnp.take(
                    page_table,
                    jnp.minimum(b_src, max(page_table.shape[0] - 1, 0)),
                    axis=0,
                ),
                jnp.asarray(0, page_table.dtype),
            )
        else:
            aligned_table = align(page_table, 0)
        output = block_sparse_gqa_prefill(
            align(query, 0),
            align(blocks, -1),
            align(lengths, 0),
            aligned_table,
            cache,
            ratio=ratio,
            kv_heads=kv_heads,
            query_block=query_block,
            kv_tile=kv_tile,
            k_scale=k_scale,
            v_scale=v_scale,
            bf16_io=True,
            **offset,
        )
        back = jnp.minimum(slots, max_tokens - 1)
        if return_lse:
            return output[0][back], output[1][back]
        return output[back]

    # All lax.switch branches are traced. A statically unaligned total cannot
    # enter run_aligned, whose core rejects its shape before execution.
    branches = [functools.partial(lambda n, _: run_with_padding(n), n) for n in sizes]
    route = jnp.sum(offsets[-1] > jnp.asarray(sizes[:-1], jnp.int32))
    if len(query) % query_block == 0:
        branches.insert(0, run_aligned)
        if tail_align:
            aligned_ok = (
                (starts[0] == 0)
                & (starts[-1] <= len(query))
                & jnp.all(
                    (real == 0) | ((real > 0) & (starts[:-1] % query_block == 0))
                )
            )
        else:
            aligned_ok = jnp.all(real % query_block == 0)
        route = jnp.where(aligned_ok, 0, route + 1)
    output = (
        branches[0](None) if len(branches) == 1 else lax.switch(route, branches, None)
    )
    live = ((lengths > 0) & tok_valid) if tail_mask else (lengths > 0)
    if return_lse:
        out, lse = output
        return (
            jnp.where(live[:, None, None], out, 0),
            jnp.where(live[:, None], lse, -jnp.inf),
            cache,
        )
    output = bf16(
        bf16(output).astype(jnp.float32)
        * bf16(jax.nn.sigmoid(gate.astype(jnp.float32))).astype(jnp.float32)
    )
    return jnp.where(live[:, None, None], output, 0), cache


@functools.partial(
    jax.jit,
    static_argnames=(
        "ratio",
        "query_block",
        "kv_tile",
        "physical_page_size",
        "batch_size",
    ),
)
def _prepare_metadata_bounded(
    blocks,
    lengths,
    page_table,
    *,
    ratio=4,
    query_block=256,
    kv_tile=256,
    physical_page_size=1664,
    batch_size=1,
):
    tokens = blocks.shape[0]
    assert tokens % query_block == 0
    # Only the non-DCP branch of block_sparse_gqa_prefill calls this.
    groups = page_table.shape[1] * physical_page_size // ratio
    num_kv_tiles = (groups * ratio + kv_tile - 1) // kv_tile
    words_per_tile = kv_tile // (ratio * 32)
    words = ((num_kv_tiles * words_per_tile + 127) // 128) * 128
    paired_pages = (
        kv_tile in PAIRED_KV_TILES and physical_page_size % 128 == 0 and ratio == 4
    )
    native_query_width = ((query_block + 127) // 128) * 128
    nblocks = tokens // query_block

    def one(inputs):
        selected_blocks, live_lengths = inputs
        tail = live_lengths // ratio
        selected = jnp.concatenate((selected_blocks, tail[:, None]), axis=1)
        sel_valid = (selected_blocks >= 0) & (selected_blocks < groups)
        if (
            envs.VLLM_TPU_QSA_PREFILL_TAIL_ALIGN
            or envs.VLLM_TPU_QSA_PREFILL_ACTIVE_PREFIX
        ):
            sel_valid = sel_valid & (live_lengths > 0)[:, None]
        valid = jnp.concatenate(
            (
                sel_valid,
                ((live_lengths > 0) & (live_lengths % ratio != 0) & (tail < groups))[
                    :, None
                ],
            ),
            axis=1,
        )
        invalid = words + jnp.arange(blocks.shape[1] + 1, dtype=jnp.int32)
        indices = jnp.where(valid, selected // 32, invalid[None, :])
        weights = jnp.where(valid, jnp.int32(1) << (selected % 32), 0)
        bits = jax.vmap(
            lambda row, weight: jnp.zeros((words,), jnp.int32)
            .at[row]
            .add(weight, mode="drop")
        )(indices, weights)
        if paired_pages:
            active = jnp.any(
                bits[:, : words_per_tile * num_kv_tiles].reshape(
                    query_block, num_kv_tiles, words_per_tile
                )
                != 0,
                axis=(0, 2),
            )
        else:
            active = jnp.any(bits[:, :num_kv_tiles] != 0, axis=0)
        native_bits = jnp.pad(bits.T, ((0, 0), (0, native_query_width - query_block)))
        tiles = _compact_active(active)
        count = jnp.sum(active, dtype=jnp.int32)
        return tiles, count, native_bits

    active_tiles, active_counts, native_bits = lax.map(
        one,
        (
            blocks.reshape(nblocks, query_block, -1),
            lengths.reshape(nblocks, query_block),
        ),
        batch_size=batch_size,
    )
    table = _block_page_table(page_table, nblocks, query_block)
    return table, active_tiles, active_counts, native_bits
