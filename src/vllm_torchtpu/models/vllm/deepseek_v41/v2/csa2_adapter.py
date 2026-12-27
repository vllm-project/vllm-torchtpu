# SPDX-License-Identifier: Apache-2.0
"""TP1 CSA2 bridges, retaining stage-scoped gathered KV ownership."""

import functools
import math
from typing import TYPE_CHECKING, Any, cast

import jax
import jax.numpy as jnp
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.deepseek_v4.o_projection import wo_a_projection
from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
    config as indexer_config,
)
from vllm_torchtpu.kernels.deepseek_v41 import output_projection
from vllm_torchtpu.kernels.deepseek_v41.csa2.cache import (
    prepare_main_records,
    prepare_swa_metadata,
    publish_csa2_kv,
    record_rows,
    resolve_main_records,
)
from vllm_torchtpu.kernels.deepseek_v41.csa2.csa2 import csa2
from vllm_torchtpu.kernels.deepseek_v41.csa2.pipeline import (
    ChunkedAttention,
    csa2_gather_chunk_size,
    csa2_pipeline,
)
from vllm_torchtpu.kernels.deepseek_v41.csa2.swa_metadata import (
    prepare_swa_metadata_tables,
)
from vllm_torchtpu.kernels.mla.paged_swa import (
    SwaPublishPlan,
    swa_plan_slots,
    swa_publish_plan,
    swa_word_pages,
    write_swa_word_pool,
    write_swa_word_pool_planned,
)
from vllm_torchtpu.logger import init_logger

from .indexer_fp8 import (
    prefill_selection_tile_rows,
    select_fp8_indexer_driven,
    select_fp8_indexer_jax,
)

logger = init_logger(__name__)

if TYPE_CHECKING:
    from .cache import PagedCacheRows
    from .indexer_cache import PackedFP8IndexCacheRows

_ops: dict[str, Any] = {}


def _publish_main(
    raw: jax.Array,
    scales: jax.Array,
    records: jax.Array,
    words: jax.Array,
    word_scales: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    return publish_csa2_kv(raw, scales, records, words, word_scales)


def _publish_main_banked(
    raw: jax.Array,
    high: jax.Array,
    scales: jax.Array,
    high_scales: jax.Array,
    records: jax.Array,
    words: jax.Array,
    word_scales: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    banks, scale = publish_csa2_kv(
        (raw, high), (scales, high_scales), records, words, word_scales
    )
    return *banks, *scale


def _publish_swa(
    raw: jax.Array, records: jax.Array, values: jax.Array, page_size: int
) -> jax.Array:
    return write_swa_word_pool(raw, records, values, page_size=page_size)


def _publish_swa_banked(
    raw: jax.Array,
    high: jax.Array,
    records: jax.Array,
    values: jax.Array,
    page_size: int,
) -> tuple[jax.Array, jax.Array]:
    return write_swa_word_pool((raw, high), records, values, page_size=page_size)


def _swa_publish_plan(records: jax.Array) -> tuple[jax.Array, ...]:
    return tuple(swa_publish_plan(records))


def _fake_swa_publish_plan(records):
    groups, slots = records.shape[0], swa_plan_slots(records.shape[1])
    return (
        records.new_empty((groups * 3 * slots,)),
        records.new_empty((groups * slots, 128)),
    )


def _publish_swa_planned(
    raw: jax.Array,
    records: jax.Array,
    values: jax.Array,
    rows: jax.Array,
    masks: jax.Array,
    group: int,
    shift: int,
    page_size: int,
) -> jax.Array:
    return write_swa_word_pool_planned(
        raw,
        records,
        values,
        SwaPublishPlan(rows, masks),
        group=group,
        shift=shift,
        page_size=page_size,
    )


def _publish_swa_planned_banked(
    raw: jax.Array,
    high: jax.Array,
    records: jax.Array,
    values: jax.Array,
    rows: jax.Array,
    masks: jax.Array,
    group: int,
    shift: int,
    page_size: int,
) -> tuple[jax.Array, jax.Array]:
    return write_swa_word_pool_planned(
        (raw, high),
        records,
        values,
        SwaPublishPlan(rows, masks),
        group=group,
        shift=shift,
        page_size=page_size,
    )


def _publish_swa_planned_release(
    raw: jax.Array,
    records: jax.Array,
    values: jax.Array,
    rows: jax.Array,
    masks: jax.Array,
    release: jax.Array,
    group: int,
    shift: int,
    page_size: int,
) -> tuple[jax.Array, jax.Array]:
    pool = _publish_swa_planned(
        raw, records, values, rows, masks, group, shift, page_size
    )
    return jax.lax.optimization_barrier((pool, release))


def _publish_swa_planned_banked_release(
    raw: jax.Array,
    high: jax.Array,
    records: jax.Array,
    values: jax.Array,
    rows: jax.Array,
    masks: jax.Array,
    release: jax.Array,
    group: int,
    shift: int,
    page_size: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    banks = _publish_swa_planned_banked(
        raw, high, records, values, rows, masks, group, shift, page_size
    )
    return jax.lax.optimization_barrier((*banks, release))


def _inverse_rope(rope_rows: jax.Array) -> jax.Array:
    """CSA2's small inverse-rotation table from the RoPE rows [T, 64] of the
    query positions (Q/K already carry RoPE)."""
    table = rope_rows.astype(jnp.float32)
    tokens = table.shape[0]
    cos = jnp.concatenate(
        (jnp.ones((tokens, 64)), jnp.repeat(table[:, :32], 2, axis=1)), axis=1
    )
    sin = jnp.repeat(table[:, 32:], 2, axis=1)
    sin *= jnp.where(jnp.arange(64) % 2 == 0, 1.0, -1.0)
    sin = jnp.concatenate((jnp.zeros((tokens, 64)), sin), axis=1)
    return jnp.stack((cos, sin), axis=1)


def _attend_impl(
    q: jax.Array,
    words: jax.Array,
    scales: jax.Array,
    raw: jax.Array,
    high: jax.Array | None,
    starts: jax.Array,
    positions: jax.Array,
    sink: jax.Array,
    rope_rows: jax.Array,
    metadata: jax.Array,
    bounds: jax.Array,
    counts: jax.Array,
    page_size: int,
    ratio: int,
    scale: float,
    non_causal: bool,
    bq: int,
    stage: dict,
) -> jax.Array:
    return csa2(
        q,
        words,
        scales,
        swa_word_pages(raw if high is None else (raw, high), page_size),
        starts,
        positions,
        sink.astype(jnp.float32),
        _inverse_rope(rope_rows),
        swa_metadata=metadata,
        swa_bounds=bounds if non_causal else None,
        main_lengths=counts,
        compress_ratio=ratio,
        scale=scale,
        bq=bq,
        **stage,
    )


def _attend_swa_impl(
    q: jax.Array,
    raw: jax.Array,
    high: jax.Array | None,
    starts: jax.Array,
    positions: jax.Array,
    sink: jax.Array,
    rope_rows: jax.Array,
    metadata: jax.Array,
    bounds: jax.Array,
    page_size: int,
    scale: float,
    non_causal: bool,
    bq: int,
    stage: dict,
) -> jax.Array:
    """Attention over the SWA window alone: the layers whose compress ratio is 0."""
    return csa2(
        q,
        None,
        None,
        swa_word_pages(raw if high is None else (raw, high), page_size),
        starts,
        positions,
        sink.astype(jnp.float32),
        _inverse_rope(rope_rows),
        swa_metadata=metadata,
        swa_bounds=bounds if non_causal else None,
        scale=scale,
        bq=bq,
        **stage,
    )


def _gather_attend_impl(
    q: jax.Array,
    raw: jax.Array,
    high: jax.Array | None,
    scales: jax.Array,
    high_scales: jax.Array | None,
    selected: jax.Array,
    pages: jax.Array,
    main_starts: jax.Array,
    swa: jax.Array,
    swa_high: jax.Array | None,
    starts: jax.Array,
    positions: jax.Array,
    sink: jax.Array,
    rope_rows: jax.Array,
    metadata: jax.Array,
    bounds: jax.Array,
    main_page_size: int,
    swa_page_size: int,
    ratio: int,
    scale: float,
    non_causal: bool,
    bq: int,
    stage: dict,
) -> tuple[jax.Array, ...]:
    records, counts = prepare_main_records(
        selected,
        pages,
        main_starts,
        page_size=main_page_size,
        onehot_requests=envs.TPU_ONEHOT_TABLE_LOOKUP,
    )
    output, words, scales = csa2_pipeline(
        q,
        raw if high is None else (raw, high),
        scales if high_scales is None else (scales, high_scales),
        records,
        swa_word_pages(swa if swa_high is None else (swa, swa_high), swa_page_size),
        starts,
        positions,
        sink.astype(jnp.float32),
        _inverse_rope(rope_rows),
        metadata,
        bounds if non_causal else None,
        counts,
        chunk_size=csa2_gather_chunk_size(q.shape[0]),
        bq=bq,
        scale=scale,
        compress_ratio=ratio,
        deep_gather=envs.TPU_DEEPSEEK_V41_CSA2_DEEP_GATHER,
        **stage,
    )
    return output, words, scales, counts


def _drive_source_tiles(tiles, score, select, write, output, final, resolve, attention):
    """`pipeline_score_topk_bounded` over ``tiles``, (start, rows) score
    tiles, that also gathers and attends each tile's records, which
    ``resolve(row, selection)`` makes, through the `ChunkedAttention`
    ``attention``.

    Tile t's records are resolved before tile t + 2 is scored and gathered
    once top-k t + 1 is issued, beside that score. The tiles before the last
    two are gathered into one buffer and attended in one call during the
    last top-k, instead of the TensorCore waiting for that top-k; the last
    two tiles are gathered after it, in `ChunkedAttention` chunks.
    """
    # One group per top-k: each but the last pairs with the next tile's
    # score, the last with the earlier tiles' attention.
    num_tiles = len(tiles)
    group_base = indexer_config.reserve_scheduling_group_ids(num_tiles)
    early = max(num_tiles - 2, 0)
    early_rows = tiles[early][0]
    buffer = (
        jax.lax.empty((early_rows, 512, 128), jnp.int32),
        jax.lax.empty((early_rows, 512), jnp.float32),
    )
    early_counts = []
    current = score(jnp.int32(0), tiles[0][1], None)
    previous = None
    for tile in range(num_tiles):
        resolved = None
        following = None
        prepared = jnp.int32(tiles[tile + 1][0]) if tile + 1 < num_tiles else None
        if previous is not None:
            start, rows = tiles[tile - 1]
            output = write(start, previous, output)
            # Gate current scores and the next preparation on the previous
            # selection, so unrolling does not extend every score buffer's
            # lifetime. Only the next score waits for the previous records, so
            # it does not delay them; this top-k does not, so the SparseCore
            # takes it as soon as the previous one ends.
            previous, current, prepared = jax.lax.optimization_barrier(
                (previous, current, prepared)
            )
            resolved = resolve(start, final(start, rows, previous))
            prepared, resolved = jax.lax.optimization_barrier((prepared, resolved))
        group = group_base + tile
        if prepared is not None:
            following = score(prepared, tiles[tile + 1][1], group)
        selected = select(*tiles[tile], current, group)
        if resolved is not None and tile - 1 < early:
            records, counts = resolved
            buffer = attention.gather(records, into=buffer, row=tiles[tile - 1][0])
            early_counts.append(counts)
        elif resolved is not None:
            # Gathered ahead of the last top-k, these would delay it.
            selected, resolved = jax.lax.optimization_barrier((selected, resolved))
            _feed(attention, *resolved)
        if tile == num_tiles - 2 and early:
            records = jax.lax.empty((early_rows, 512), jnp.int32)
            attention.prefetch(records, jnp.concatenate(early_counts), buffer)
            attention.attend(1, (following,), group_base + num_tiles - 1)
        previous, current = selected, following
    start, rows = tiles[-1]
    output = write(start, previous, output)
    _feed(attention, *resolve(start, final(start, rows, previous)))
    return output


# Index keys (~2 tokens each) past which a last score tile's rows split it in
# two: its top-k and its records' gathers, left after the last score, halve.
# Below it the SparseCore paces the block and the extra top-k costs.
_SPLIT_LAST_TILE_KEYS = 98304


def _source_tiles(tokens: int, rows: int, split: bool) -> tuple[tuple[int, int], ...]:
    """(start, rows) of the source block's score tiles: ``rows`` at a time,
    with ``split`` the last tile in two where each half is still a whole
    number of CSA2 gather chunks (elsewhere ``split`` changes nothing)."""
    tiles = [(start, rows) for start in range(0, tokens, rows)]
    half = rows // 2
    if split and len(tiles) > 1 and not half % csa2_gather_chunk_size(tokens):
        start, _ = tiles.pop()
        tiles += [(start, half), (start + half, half)]
    return tuple(tiles)


def _feed(attention, records, counts):
    """Feed ``records`` to ``attention`` in its chunks."""
    chunk = attention.chunk_size
    for row in range(0, records.shape[0], chunk):
        attention.feed(records[row : row + chunk], counts[row : row + chunk])


def _source_attention(
    index_q: jax.Array,
    index_banks: tuple[jax.Array, ...],
    index_table: jax.Array,
    index_weights: jax.Array,
    index_lengths: jax.Array,
    index_requests: jax.Array,
    batch_max: jax.Array,
    index_starts: jax.Array,
    lengths: jax.Array,
    swa_valid: jax.Array,
    q: jax.Array,
    raw: jax.Array,
    high: jax.Array | None,
    scales: jax.Array,
    high_scales: jax.Array | None,
    pages: jax.Array,
    main_starts: jax.Array,
    swa: jax.Array,
    swa_high: jax.Array | None,
    starts: jax.Array,
    positions: jax.Array,
    sink: jax.Array,
    rope_rows: jax.Array,
    metadata: jax.Array,
    bounds: jax.Array,
    layout_args: tuple[int, ...],
    topk: int,
    block_size: int,
    score_width: int,
    main_page_size: int,
    swa_page_size: int,
    ratio: int,
    scale: float,
    non_causal: bool,
    bq: int,
) -> tuple[jax.Array, ...]:
    """A source layer's index selection and `_gather_attend` of its records:
    attention, main records [T,512] (the selection with invalid entries -1),
    gathered words, scales and valid counts, equal to `select_fp8_indexer_jax`
    followed by `_gather_attend`. Buckets `source_attention_supported` admits
    gather and attend each score tile's records while later tiles are still
    scored and selected; others run the two in turn.
    """
    tokens = q.shape[0]
    chunk = csa2_gather_chunk_size(tokens)
    requests, live = record_rows(
        main_starts, tokens, onehot=envs.TPU_ONEHOT_TABLE_LOOKUP
    )
    lengths = lengths.reshape(tokens, 1)

    def main_records(row, selected):
        rows = slice(row, row + selected.shape[0])
        valid = (selected >= 0) & (selected < lengths[rows]) & swa_valid[rows, None]
        return jnp.where(valid, selected, -1)

    selection = (
        index_q,
        index_banks,
        index_table,
        index_weights,
        index_lengths,
        jnp.empty((tokens, 0), jnp.int32),
        index_requests,
        batch_max,
        index_starts,
        layout_args,
        topk,
        block_size,
        False,
        False,
        True,
        score_width,
    )
    if not source_attention_supported(tokens, score_width, layout_args, topk):
        records = main_records(0, select_fp8_indexer_jax(*selection)[0])
        # Q-B then runs while the TensorCore waits for the selection's
        # SparseCore top-k, not beside the KV gather, which slows its stream
        # (an ordering edge only, harmless when q is not from the Q-B kernel).
        records, q = jax.lax.optimization_barrier((records, q))
        output, words, gathered_scales, counts = _gather_attend(
            q,
            raw,
            high,
            scales,
            high_scales,
            records,
            pages,
            main_starts,
            swa,
            swa_high,
            starts,
            positions,
            sink,
            rope_rows,
            metadata,
            bounds,
            main_page_size,
            swa_page_size,
            ratio,
            scale,
            non_causal,
            bq,
        )
        return output, records, words, gathered_scales, counts

    def driver(long_rows):
        attention = ChunkedAttention(
            q,
            raw if high is None else (raw, high),
            scales if high_scales is None else (scales, high_scales),
            swa_word_pages(swa if swa_high is None else (swa, swa_high), swa_page_size),
            starts,
            positions,
            sink.astype(jnp.float32),
            _inverse_rope(rope_rows),
            metadata,
            bounds if non_causal else None,
            chunk_size=chunk,
            bq=bq,
            scale=scale,
            compress_ratio=ratio,
            deep_gather=envs.TPU_DEEPSEEK_V41_CSA2_DEEP_GATHER,
        )
        counts = []

        def resolve(row, selected):
            rows = slice(row, row + selected.shape[0])
            records, valid = resolve_main_records(
                main_records(row, selected),
                pages,
                requests[rows],
                live[rows],
                page_size=main_page_size,
                bounded_lookup=True,
            )
            counts.append(valid)
            return records, valid

        def drive(tokens, rows, score, select, write, output, final):
            selected = _drive_source_tiles(
                _source_tiles(tokens, rows, split=long_rows),
                score,
                select,
                write,
                output,
                final,
                resolve,
                attention,
            )
            return selected, (*attention.finish(), jnp.concatenate(counts))

        return drive

    selected, _, (output, words, gathered_scales, counts) = select_fp8_indexer_driven(
        *selection, driver=driver, long_keys=_SPLIT_LAST_TILE_KEYS
    )
    return output, main_records(0, selected), words, gathered_scales, counts


# The overlapped bucket measured: 1,024 rows in four score tiles, the last
# split in two for long rows. More tiles unroll further and hold all but two
# tiles' gathered KV in one buffer.
_SOURCE_MAX_TILES = 4


def source_attention_supported(
    tokens: int, score_width: int, layout_args: tuple[int, ...], topk: int
) -> bool:
    """Whether `source_attention` overlaps selection with gather and
    attention for this bucket and index geometry."""
    rows = prefill_selection_tile_rows(tokens, score_width, layout_args, topk)
    chunk = csa2_gather_chunk_size(tokens)
    return (
        envs.TPU_DEEPSEEK_V41_CSA2_DEEP_GATHER  # gathers into one buffer
        and topk == 512
        and rows is not None
        and chunk < tokens
        and not rows % chunk
        and tokens // rows <= _SOURCE_MAX_TILES
    )


def _fake_source_attention(index_q, *args):
    q, raw = args[9], args[10]
    tokens = q.shape[0]
    return (
        torch.empty_like(q),
        raw.new_empty((tokens, 512)),
        raw.new_empty((tokens, 512, 128)),
        args[12].new_empty((tokens, 512)),
        raw.new_empty((tokens,)),
    )


def _fake_gather_attend(q, raw, high, scales, high_scales, *_):
    return (
        torch.empty_like(q),
        raw.new_empty((q.shape[0], 512, 128)),
        scales.new_empty((q.shape[0], 512)),
        raw.new_empty((q.shape[0],)),
    )


def _metadata(
    table: jax.Array,
    starts: jax.Array,
    positions: jax.Array,
    minimum: jax.Array,
    page_size: int,
    page_stride: int,
    row_offset: int,
    non_causal: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    return prepare_swa_metadata(
        table,
        starts,
        positions,
        minimum,
        page_size=page_size,
        page_stride=page_stride,
        row_offset=row_offset,
        non_causal=non_causal,
        onehot_requests=envs.TPU_ONEHOT_TABLE_LOOKUP,
    )


def _metadata_tables(
    tables: tuple[jax.Array, ...],
    starts: jax.Array,
    positions: jax.Array,
    minimum: jax.Array,
    page_size: int,
    page_stride: int,
    non_causal: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``_metadata`` for G flat [R*W] block tables at row offset 0, in one
    kernel: [G,...] metadata and records, with the shared bounds.

    The tables stay separate, flat inputs: stacking them would copy every
    full table each stage, and an [R, W] view would relayout each.
    """
    return prepare_swa_metadata_tables(
        tables,
        starts,
        positions,
        minimum,
        page_size=page_size,
        page_stride=page_stride,
        row_offset=0,
        non_causal=non_causal,
        onehot_requests=envs.TPU_ONEHOT_TABLE_LOOKUP,
    )


def _fake_metadata_tables(tables, starts, positions, minimum, page_size, *_):
    columns = (positions.shape[0] + 128 + page_size - 1) // page_size + 1
    requests = starts.shape[0] - 1
    return (
        tables[0].new_empty((len(tables), requests, 2 + columns)),
        tables[0].new_empty((requests, 2)),
        positions.new_empty((len(tables), positions.shape[0])),
    )


def _fake_metadata(table, starts, positions, minimum, page_size, *_):
    columns = (positions.shape[0] + 128 + page_size - 1) // page_size + 1
    return (
        table.new_empty((table.shape[0], 2 + columns)),
        table.new_empty((table.shape[0], 2)),
        positions.new_empty(positions.shape),
    )


def _prepare_publish_swa(
    raw: jax.Array,
    table: jax.Array,
    starts: jax.Array,
    positions: jax.Array,
    minimum: jax.Array,
    values: jax.Array,
    page_stride: int,
    row_offset: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    metadata, bounds, records = _metadata(
        table, starts, positions, minimum, 64, page_stride, row_offset, False
    )
    owner = write_swa_word_pool(raw, records, values, page_size=64)
    return owner, metadata, bounds, records


def _prepare_publish_swa_banked(
    raw: jax.Array,
    high: jax.Array,
    table: jax.Array,
    starts: jax.Array,
    positions: jax.Array,
    minimum: jax.Array,
    values: jax.Array,
    page_stride: int,
    row_offset: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    metadata, bounds, records = _metadata(
        table, starts, positions, minimum, 64, page_stride, row_offset, False
    )
    owner = write_swa_word_pool((raw, high), records, values, page_size=64)
    return *owner, metadata, bounds, records


def _fake_prepare_publish_swa(raw, table, starts, positions, minimum, values, *_):
    return torch.empty_like(raw), *_fake_metadata(table, starts, positions, minimum, 64)


def _fake_prepare_publish_swa_banked(
    raw, high, table, starts, positions, minimum, values, *_
):
    return (
        torch.empty_like(raw),
        torch.empty_like(high),
        *_fake_metadata(table, starts, positions, minimum, 64),
    )


def _project(output: jax.Array, weight: jax.Array, scales: jax.Array) -> jax.Array:
    return wo_a_projection(output, weight, scales.reshape(-1), None)


def _project_out(
    output: jax.Array,
    wa: jax.Array,
    sa: jax.Array,
    wb: jax.Array,
    sb: jax.Array,
) -> jax.Array:
    # wo_a then wo_b. On v7 with the DSv4.1 weights the fused kernel runs at
    # every token count, in token tiles beyond one VMEM-resident tile, and is
    # bitwise equal to the two-kernel chain, which other contracts still run.
    from vllm_torchtpu.layers.adapter.linear_common import _quantized_matmul_jax

    sa = sa.reshape(-1)
    if output_projection.is_supported(output, wa, sa, wb, sb):
        return output_projection.fused_output_projection(output, wa, sa, wb, sb)
    return _quantized_matmul_jax(wo_a_projection(output, wa, sa, None), wb, sb)


def _project_out_pairs(
    output: jax.Array,
    wa: jax.Array,
    sa: jax.Array,
    wb: jax.Array,
    sb: jax.Array,
    rank: jax.Array,
    wa_head: jax.Array | None,
    *,
    pairs: tuple[tuple[int, int], ...],
    x_in_vmem: bool = False,
) -> jax.Array:
    # One EP rank's ``_project_out``; in decode-sized steps the work is split
    # with the chip-mate ``pairs`` names for ``rank``. Every rank runs the same
    # token bucket under DP+EP lockstep, so both cores of a pair take the same
    # branch.
    sa, sb = sa.reshape(-1), sb.reshape(-1)
    if output_projection.is_pair_supported(output, wa, sa, wb, sb):
        return output_projection.fused_output_projection_pair(
            output,
            wa,
            sa,
            wb,
            sb,
            rank.reshape(-1),
            wa_head,
            pairs=pairs,
            x_in_vmem=x_in_vmem,
        )
    return _project_out(output, wa, sa, wb, sb)


def _staged_head_shape(wa) -> tuple[int, int]:
    """[4096, width]: the wo_a columns ``csa2(stage=...)`` copies for the
    paired output projection's ``wa_head``."""
    first, last = output_projection.pair_head_columns(
        0, wa.shape[1], head_groups=output_projection.PAIR_STAGED_GROUPS
    )
    return wa.shape[0], last - first


def _staged(run, rows: int, wa: jax.Array, offset: jax.Array) -> tuple:
    """``run(stage)``'s results and the paired output projection's ``wa_head``:
    copied by the attention kernel at the paired projection's row counts,
    else zeros the projection does not read (dead, so XLA drops them)."""
    shape = _staged_head_shape(wa)
    # Shapes are static only here: the model traces one graph for every
    # token bucket.
    if output_projection.pairs_rows(rows):
        result = run(
            dict(
                stage=wa,
                stage_offset=offset,
                stage_width=shape[1],
                # The paired projection reads the attention from VMEM too.
                vmem_output=True,
            )
        )
        # csa2's output is (attention, head); a gathering op also returns its
        # gathered KV after the attention.
        if isinstance(result[0], tuple):
            (output, head), *rest = result
            return (output, *rest, head)
        return result
    result = run({})
    head = jnp.zeros(shape, wa.dtype)
    return (*result, head) if isinstance(result, tuple) else (result, head)


# The registered wrappers below spell out their parameters: torch_tpu's jax_op
# reads each op's annotated signature and rejects *args / **kwargs.
def _attend(
    q: jax.Array,
    words: jax.Array,
    scales: jax.Array,
    raw: jax.Array,
    high: jax.Array | None,
    starts: jax.Array,
    positions: jax.Array,
    sink: jax.Array,
    rope_rows: jax.Array,
    metadata: jax.Array,
    bounds: jax.Array,
    counts: jax.Array,
    page_size: int,
    ratio: int,
    scale: float,
    non_causal: bool,
    bq: int,
) -> jax.Array:
    return _attend_impl(
        q,
        words,
        scales,
        raw,
        high,
        starts,
        positions,
        sink,
        rope_rows,
        metadata,
        bounds,
        counts,
        page_size,
        ratio,
        scale,
        non_causal,
        bq,
        {},
    )


def _attend_staged(
    q: jax.Array,
    words: jax.Array,
    scales: jax.Array,
    raw: jax.Array,
    high: jax.Array | None,
    starts: jax.Array,
    positions: jax.Array,
    sink: jax.Array,
    rope_rows: jax.Array,
    metadata: jax.Array,
    bounds: jax.Array,
    counts: jax.Array,
    wa: jax.Array,
    offset: jax.Array,
    page_size: int,
    ratio: int,
    scale: float,
    non_causal: bool,
    bq: int,
) -> tuple[jax.Array, jax.Array]:
    """``_attend`` that also returns the paired output projection's head."""
    return _staged(
        lambda stage: _attend_impl(
            q,
            words,
            scales,
            raw,
            high,
            starts,
            positions,
            sink,
            rope_rows,
            metadata,
            bounds,
            counts,
            page_size,
            ratio,
            scale,
            non_causal,
            bq,
            stage,
        ),
        q.shape[0],
        wa,
        offset,
    )


def _attend_swa(
    q: jax.Array,
    raw: jax.Array,
    high: jax.Array | None,
    starts: jax.Array,
    positions: jax.Array,
    sink: jax.Array,
    rope_rows: jax.Array,
    metadata: jax.Array,
    bounds: jax.Array,
    page_size: int,
    scale: float,
    non_causal: bool,
    bq: int,
) -> jax.Array:
    """Attention over the SWA window alone: the layers whose compress ratio is 0."""
    return _attend_swa_impl(
        q,
        raw,
        high,
        starts,
        positions,
        sink,
        rope_rows,
        metadata,
        bounds,
        page_size,
        scale,
        non_causal,
        bq,
        {},
    )


def _attend_swa_staged(
    q: jax.Array,
    raw: jax.Array,
    high: jax.Array | None,
    starts: jax.Array,
    positions: jax.Array,
    sink: jax.Array,
    rope_rows: jax.Array,
    metadata: jax.Array,
    bounds: jax.Array,
    wa: jax.Array,
    offset: jax.Array,
    page_size: int,
    scale: float,
    non_causal: bool,
    bq: int,
) -> tuple[jax.Array, jax.Array]:
    """``_attend_swa`` that also returns the paired output projection's head."""
    return _staged(
        lambda stage: _attend_swa_impl(
            q,
            raw,
            high,
            starts,
            positions,
            sink,
            rope_rows,
            metadata,
            bounds,
            page_size,
            scale,
            non_causal,
            bq,
            stage,
        ),
        q.shape[0],
        wa,
        offset,
    )


def _gather_attend(
    q: jax.Array,
    raw: jax.Array,
    high: jax.Array | None,
    scales: jax.Array,
    high_scales: jax.Array | None,
    selected: jax.Array,
    pages: jax.Array,
    main_starts: jax.Array,
    swa: jax.Array,
    swa_high: jax.Array | None,
    starts: jax.Array,
    positions: jax.Array,
    sink: jax.Array,
    rope_rows: jax.Array,
    metadata: jax.Array,
    bounds: jax.Array,
    main_page_size: int,
    swa_page_size: int,
    ratio: int,
    scale: float,
    non_causal: bool,
    bq: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    return _gather_attend_impl(
        q,
        raw,
        high,
        scales,
        high_scales,
        selected,
        pages,
        main_starts,
        swa,
        swa_high,
        starts,
        positions,
        sink,
        rope_rows,
        metadata,
        bounds,
        main_page_size,
        swa_page_size,
        ratio,
        scale,
        non_causal,
        bq,
        {},
    )


def _gather_attend_staged(
    q: jax.Array,
    raw: jax.Array,
    high: jax.Array | None,
    scales: jax.Array,
    high_scales: jax.Array | None,
    selected: jax.Array,
    pages: jax.Array,
    main_starts: jax.Array,
    swa: jax.Array,
    swa_high: jax.Array | None,
    starts: jax.Array,
    positions: jax.Array,
    sink: jax.Array,
    rope_rows: jax.Array,
    metadata: jax.Array,
    bounds: jax.Array,
    wa: jax.Array,
    offset: jax.Array,
    main_page_size: int,
    swa_page_size: int,
    ratio: int,
    scale: float,
    non_causal: bool,
    bq: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """``_gather_attend`` that also returns the paired output projection's head."""
    return _staged(
        lambda stage: _gather_attend_impl(
            q,
            raw,
            high,
            scales,
            high_scales,
            selected,
            pages,
            main_starts,
            swa,
            swa_high,
            starts,
            positions,
            sink,
            rope_rows,
            metadata,
            bounds,
            main_page_size,
            swa_page_size,
            ratio,
            scale,
            non_causal,
            bq,
            stage,
        ),
        q.shape[0],
        wa,
        offset,
    )


def _staged_fake(fake, tensor_args: int):
    def call(*args):
        result = fake(*args[:tensor_args], *args[tensor_args + 2 :])
        wa = args[tensor_args]
        head = wa.new_empty(_staged_head_shape(wa))
        return (*result, head) if isinstance(result, tuple) else (result, head)

    return call


def _manual_bridge(function, mesh, tensor_args, out_specs):
    from jax.sharding import PartitionSpec as P

    @functools.wraps(function)
    def call(*args):
        # Scalars are static trailing arguments. Optional banks remain part of
        # the array pytree, matching the native attention bridge contract.
        return jax.shard_map(
            lambda *arrays: function(*arrays, *args[tensor_args:]),
            mesh=mesh,
            in_specs=(P(),) * tensor_args,
            out_specs=out_specs,
            check_vma=False,
        )(*args[:tensor_args])

    return call


def initialize_csa2_ops() -> None:
    if _ops:
        return
    from jax.sharding import PartitionSpec as P
    from torch_tpu._internal import pallas

    from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
        get_pallas_op_mesh,
        get_vllm_model_wrapper_context,
    )

    mesh = get_vllm_model_wrapper_context().mesh
    definitions = (
        ("metadata", _metadata, (P(),) * 4 + (None,) * 4, _fake_metadata),
        (
            "metadata_tables",
            _metadata_tables,
            (P(),) * 4 + (None,) * 3,
            _fake_metadata_tables,
        ),
        (
            "prepare_publish_swa",
            _prepare_publish_swa,
            (P(),) * 6 + (None,) * 2,
            _fake_prepare_publish_swa,
        ),
        (
            "prepare_publish_swa_banked",
            _prepare_publish_swa_banked,
            (P(),) * 7 + (None,) * 2,
            _fake_prepare_publish_swa_banked,
        ),
        (
            "publish_main",
            _publish_main,
            (P(),) * 5,
            lambda r, s, *_: (torch.empty_like(r), torch.empty_like(s)),
        ),
        (
            "publish_main_banked",
            _publish_main_banked,
            (P(),) * 7,
            lambda r, h, s, hs, *_: tuple(torch.empty_like(x) for x in (r, h, s, hs)),
        ),
        (
            "publish_swa",
            _publish_swa,
            (P(),) * 3 + (None,),
            lambda r, *_: torch.empty_like(r),
        ),
        (
            "publish_swa_banked",
            _publish_swa_banked,
            (P(),) * 4 + (None,),
            lambda r, h, *_: (torch.empty_like(r), torch.empty_like(h)),
        ),
        ("swa_publish_plan", _swa_publish_plan, (P(),), _fake_swa_publish_plan),
        (
            "publish_swa_planned",
            _publish_swa_planned,
            (P(),) * 5 + (None,) * 3,
            lambda r, *_: torch.empty_like(r),
        ),
        (
            "publish_swa_planned_banked",
            _publish_swa_planned_banked,
            (P(),) * 6 + (None,) * 3,
            lambda r, h, *_: (torch.empty_like(r), torch.empty_like(h)),
        ),
        (
            "publish_swa_planned_release",
            _publish_swa_planned_release,
            (P(),) * 6 + (None,) * 3,
            lambda r, rec, val, rows, masks, rel, *_: (
                torch.empty_like(r),
                torch.empty_like(rel),
            ),
        ),
        (
            "publish_swa_planned_banked_release",
            _publish_swa_planned_banked_release,
            (P(),) * 7 + (None,) * 3,
            lambda r, h, rec, val, rows, masks, rel, *_: (
                torch.empty_like(r),
                torch.empty_like(h),
                torch.empty_like(rel),
            ),
        ),
        (
            "attend",
            _attend,
            (P(),) * 12 + (None,) * 5,
            lambda q, *_: torch.empty_like(q),
        ),
        (
            "attend_swa",
            _attend_swa,
            (P(),) * 9 + (None,) * 4,
            lambda q, *_: torch.empty_like(q),
        ),
        (
            "gather_attend",
            _gather_attend,
            (P(),) * 16 + (None,) * 6,
            _fake_gather_attend,
        ),
        # The three above with the paired output projection's wo_a head
        # (``_staged``): (wa, offset) after the arrays, one more output.
        (
            "attend_staged",
            _attend_staged,
            (P(),) * 14 + (None,) * 5,
            _staged_fake(lambda q, *_: torch.empty_like(q), 12),
        ),
        (
            "attend_swa_staged",
            _attend_swa_staged,
            (P(),) * 11 + (None,) * 4,
            _staged_fake(lambda q, *_: torch.empty_like(q), 9),
        ),
        (
            "gather_attend_staged",
            _gather_attend_staged,
            (P(),) * 18 + (None,) * 6,
            _staged_fake(_fake_gather_attend, 16),
        ),
        (
            "source_attention",
            _source_attention,
            (P(),) * 25 + (None,) * 10,
            _fake_source_attention,
        ),
        (
            "project",
            _project,
            (P(),) * 3,
            lambda x, w, *_: x.new_empty((x.shape[0], w.shape[1])),
        ),
        (
            "project_out",
            _project_out,
            (P(),) * 5,
            lambda x, wa, sa, wb, sb: x.new_empty((x.shape[0], wb.shape[1])),
        ),
    )
    output_counts = {
        "prepare_publish_swa": 4,
        "prepare_publish_swa_banked": 5,
        "metadata": 3,
        "metadata_tables": 3,
        "publish_main": 2,
        "publish_main_banked": 4,
        "publish_swa_banked": 2,
        "swa_publish_plan": len(SwaPublishPlan._fields),
        "publish_swa_planned_banked": 2,
        "publish_swa_planned_release": 2,
        "publish_swa_planned_banked_release": 3,
        "gather_attend": 4,
        "source_attention": 5,
        "attend_staged": 2,
        "attend_swa_staged": 2,
        "gather_attend_staged": 5,
    }
    donated = {
        "prepare_publish_swa": (0,),
        "prepare_publish_swa_banked": (0, 1),
        "publish_main": (0, 1),
        "publish_main_banked": (0, 1, 2, 3),
        "publish_swa": (0,),
        "publish_swa_banked": (0, 1),
        "publish_swa_planned": (0,),
        "publish_swa_planned_banked": (0, 1),
        "publish_swa_planned_release": (0,),
        "publish_swa_planned_banked_release": (0, 1),
    }
    for name, function, specs, fake in definitions:
        count = output_counts.get(name, 1)
        out_specs = P() if count == 1 else (P(),) * count
        bridge = _manual_bridge(
            function, mesh, sum(spec is not None for spec in specs), out_specs
        )
        op = pallas.jax_op(
            "pallas::dsv41v2_csa2_" + name,
            bridge,
            # Carry ownership through the Torch boundary as well as the inner
            # JAX kernel; otherwise publication can copy the entire KV pool.
            donate_argnums=donated.get(name, ()),
            mesh=get_pallas_op_mesh(),
            input_partition_specs=cast(tuple[tuple[str, ...], ...], cast(Any, specs)),
        )
        op.register_fake(fake)
        _ops[name] = op


def publish_main(
    cache: "PagedCacheRows",
    records: torch.Tensor,
    words: torch.Tensor,
    scales: torch.Tensor,
) -> None:
    """Publish the fused compressor's CSA2 words/scales at physical ``records``."""
    assert cache.scale is not None
    args = (records.int(), words, scales.reshape(-1))
    if cache.raw_hi is None:
        raw, scale = _ops["publish_main"](cache.raw, cache.scale, *args)
        cache.raw.copy_(raw)
        cache.scale.copy_(scale)
    else:
        assert cache.scale_hi is not None
        raw, high, scale, high_scale = _ops["publish_main_banked"](
            cache.raw, cache.raw_hi, cache.scale, cache.scale_hi, *args
        )
        cache.raw.copy_(raw)
        cache.raw_hi.copy_(high)
        cache.scale.copy_(scale)
        cache.scale_hi.copy_(high_scale)


def publish_swa(
    cache: "PagedCacheRows", records: torch.Tensor, values: torch.Tensor
) -> None:
    if cache.raw_hi is None:
        cache.raw.copy_(
            _ops["publish_swa"](cache.raw, records.int(), values, cache.shape[1])
        )
    else:
        low, high = _ops["publish_swa_banked"](
            cache.raw, cache.raw_hi, records.int(), values, cache.shape[1]
        )
        cache.raw.copy_(low)
        cache.raw_hi.copy_(high)


def swa_publish_plan_for(records: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """`paged_swa.swa_publish_plan` of [G, N] CSA2 write records, as Torch
    tensors."""
    return _ops["swa_publish_plan"](records.int())


def publish_swa_planned(
    cache: "PagedCacheRows",
    records: torch.Tensor,
    values: torch.Tensor,
    plan: tuple[tuple[torch.Tensor, ...], int],
    shift: int,
    release: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """`publish_swa` of ``records``: those of a plan's group moved by
    ``shift`` rows. ``plan`` is (`swa_publish_plan_for` outputs, group).

    Returns ``release`` as it is once the publish is done, so that its
    consumers run after the publish.
    """
    arrays, group = plan
    args = (records.int(), values, *arrays)
    static = (group, shift, cache.shape[1])
    if release is None:
        if cache.raw_hi is None:
            cache.raw.copy_(_ops["publish_swa_planned"](cache.raw, *args, *static))
        else:
            low, high = _ops["publish_swa_planned_banked"](
                cache.raw, cache.raw_hi, *args, *static
            )
            cache.raw.copy_(low)
            cache.raw_hi.copy_(high)
        return None
    if cache.raw_hi is None:
        raw, release = _ops["publish_swa_planned_release"](
            cache.raw, *args, release, *static
        )
        cache.raw.copy_(raw)
    else:
        low, high, release = _ops["publish_swa_planned_banked_release"](
            cache.raw, cache.raw_hi, *args, release, *static
        )
        cache.raw.copy_(low)
        cache.raw_hi.copy_(high)
    return release


def attention(
    q: torch.Tensor,
    swa: "PagedCacheRows",
    main: "PagedCacheRows",
    records: torch.Tensor,
    pages: torch.Tensor | None,
    main_starts: torch.Tensor | None,
    starts: torch.Tensor,
    positions: torch.Tensor,
    sink: torch.Tensor,
    rope_rows: torch.Tensor,
    metadata: torch.Tensor,
    bounds: torch.Tensor,
    ratio: int,
    scale: float,
    non_causal: bool,
    stage: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """CSA2 attention. With ``stage`` (wo_a and the one-word column offset of
    this core's half), returns ``(attention, wa_head)``: the paired output
    projection's weight head, copied into VMEM by the attention kernel."""
    from . import attention_kernels

    def op(name, tensor_args):
        if stage is None:
            return _ops[name]
        staged = _ops[name + "_staged"]
        return lambda *args: staged(*args[:tensor_args], *stage, *args[tensor_args:])

    if not q.shape[0]:
        return (
            q
            if stage is None
            else (q, stage[0].new_zeros(_staged_head_shape(stage[0])))
        )
    bq = 6 if q.shape[0] <= 384 else 16
    if not records.shape[1]:
        return op("attend_swa", 9)(
            q,
            swa.raw,
            swa.raw_hi,
            starts.int(),
            positions.int(),
            sink,
            rope_rows,
            metadata.int(),
            bounds.int(),
            swa.shape[1],
            scale,
            non_causal,
            bq,
        )
    if pages is None:
        # Already physical records: a single synthetic sequence preserves IDs.
        page_size = (
            math.gcd(main.raw.shape[0], main.raw_hi.shape[0])
            if main.raw_hi is not None
            else main.raw.shape[0]
        )
        pages = torch.arange(
            main.total_rows // page_size, dtype=torch.int32, device=records.device
        )[None, :]
        main_starts = torch.stack((starts[0] * 0, starts[-1]))
    else:
        page_size = main.shape[1]
    assert main_starts is not None and main.scale is not None
    cache = attention_kernels._active_gathered_kv
    layout = ("csa2", page_size)
    gathered = cache.get(main, records, layout) if cache is not None else None
    if gathered is None:
        output, words, scales, counts, *head = op("gather_attend", 16)(
            q,
            main.raw,
            main.raw_hi,
            main.scale,
            main.scale_hi,
            records.int(),
            pages.int(),
            main_starts.int(),
            swa.raw,
            swa.raw_hi,
            starts.int(),
            positions.int(),
            sink,
            rope_rows,
            metadata.int(),
            bounds.int(),
            page_size,
            swa.shape[1],
            ratio,
            scale,
            non_causal,
            bq,
        )
        if cache is not None:
            cache.put(main, records, layout, (words, scales), valid_counts=counts)
        return output if stage is None else (output, *head)
    assert cache is not None and cache.valid_counts is not None
    words, scales = gathered
    return op("attend", 12)(
        q,
        words,
        scales,
        swa.raw,
        swa.raw_hi,
        starts.int(),
        positions.int(),
        sink,
        rope_rows,
        metadata.int(),
        bounds.int(),
        cache.valid_counts,
        swa.shape[1],
        ratio,
        scale,
        non_causal,
        bq,
    )


def source_attention(
    index_q: torch.Tensor,
    index_cache: "PackedFP8IndexCacheRows",
    index_table: torch.Tensor,
    index_weights: torch.Tensor,
    index_lengths: torch.Tensor,
    index_requests: torch.Tensor,
    batch_max: torch.Tensor,
    index_starts: torch.Tensor,
    lengths: torch.Tensor,
    swa_valid: torch.Tensor,
    q: torch.Tensor,
    swa: "PagedCacheRows",
    main: "PagedCacheRows",
    pages: torch.Tensor,
    main_starts: torch.Tensor,
    starts: torch.Tensor,
    positions: torch.Tensor,
    sink: torch.Tensor,
    rope_rows: torch.Tensor,
    metadata: torch.Tensor,
    bounds: torch.Tensor,
    *,
    topk: int,
    block_size: int,
    score_width: int,
    ratio: int,
    scale: float,
    non_causal: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`attention` of a source layer's own index selection, which it runs
    (`_source_attention`): attention and the main records later layers read.
    Needs `source_attention_supported`."""
    from . import attention_kernels

    assert main.scale is not None
    output, records, words, scales, counts = _ops["source_attention"](
        index_q,
        index_cache.banks,
        index_table.int(),
        index_weights,
        index_lengths.flatten().int(),
        index_requests.int(),
        batch_max.reshape(1).int(),
        index_starts.int(),
        lengths.int(),
        swa_valid,
        q,
        main.raw,
        main.raw_hi,
        main.scale,
        main.scale_hi,
        pages.int(),
        main_starts.int(),
        swa.raw,
        swa.raw_hi,
        starts.int(),
        positions.int(),
        sink,
        rope_rows,
        metadata.int(),
        bounds.int(),
        index_cache._layout_args(),
        topk,
        block_size,
        score_width,
        main.shape[1],
        swa.shape[1],
        ratio,
        scale,
        non_causal,
        6 if q.shape[0] <= 384 else 16,
    )
    cache = attention_kernels._active_gathered_kv
    if cache is not None:
        cache.put(
            main, records, ("csa2", main.shape[1]), (words, scales), valid_counts=counts
        )
    return output, records


def project(
    output: torch.Tensor, weight: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    return _ops["project"](output, weight, scales)


def project_out(
    output: torch.Tensor,
    wa: torch.Tensor,
    sa: torch.Tensor,
    wb: torch.Tensor,
    sb: torch.Tensor,
) -> torch.Tensor:
    """``wo_b(wo_a(output))``; ``wb`` is the canonical ``[k, n]`` FP8 weight
    with a per-channel ``[n]`` scale."""
    return _ops["project_out"](output, wa, sa, wb, sb)


def chip_pair_table() -> tuple[tuple[int, int], ...]:
    """(the chip-mate's EP mesh index, the rank's half) of every EP mesh
    index: the static table the ops that split work over a chip's two cores
    (``build_project_out_pairs``, ``preprocess_ops.build_qb_rope_pairs``)
    select a rank's entry from."""
    from ..common.engram_columns import ep_mesh_and_chip_groups

    _, groups = ep_mesh_and_chip_groups()
    table = {}
    for group in groups:
        if len(group) != 2:
            raise ValueError(f"a split over a chip's cores needs chip pairs: {groups}")
        for half, rank in enumerate(group):
            table[rank] = (group[1 - half], half)
    return tuple(table[rank] for rank in range(len(table)))


def chip_pair_ids() -> tuple[int, int]:
    """This rank's ``chip_pair_table`` entry."""
    from vllm_torchtpu.distributed.ep_mesh import ep_mesh_index

    return chip_pair_table()[ep_mesh_index()]


# One op for every layer and token bucket; never evicted, or a rebuilt op
# would re-register the same op name while serving.
@functools.cache
def build_project_out_pairs(x_in_vmem: bool = False):
    """Torch op ``(output, wa, sa [1, n], wb, sb [1, n], rank [1, 1], wa_head)
    -> project_out(output, wa, sa, wb, sb)``, with each chip's two ranks
    splitting the work in decode steps (TPU_DEEPSEEK_V41_OPROJ_CHIP_SPLIT).
    ``rank`` is the rank's EP mesh index; ``wa_head`` is its half's first
    wo_a groups (``output_projection.pair_head_columns``), which the split
    kernel reads from VMEM. Every EP rank calls it in the same order. Build it
    outside a trace: it builds the EP mesh. ``x_in_vmem``: the decode-size
    split kernel reads ``output`` from VMEM, where the staged attention ops
    (``attention(stage=...)``) leave it."""
    from jax.sharding import PartitionSpec as P
    from torch_tpu._internal.pallas import jax_op

    from ..common.engram_columns import ep_mesh_and_chip_groups

    mesh, groups = ep_mesh_and_chip_groups()
    pairs = chip_pair_table()
    axis = mesh.axis_names[0]
    rows, rows3 = P(axis, None), P(axis, None, None)
    specs = (rows3,) + (rows,) * 6

    # jax_op reads the annotations.
    def project(
        output: jax.Array,
        wa: jax.Array,
        sa: jax.Array,
        wb: jax.Array,
        sb: jax.Array,
        rank: jax.Array,
        wa_head: jax.Array,
    ) -> jax.Array:
        return jax.shard_map(
            functools.partial(_project_out_pairs, pairs=pairs, x_in_vmem=x_in_vmem),
            mesh=mesh,
            in_specs=specs,
            out_specs=rows,
            check_vma=False,
        )(output, wa, sa, wb, sb, rank, wa_head)

    op = jax_op(
        "pallas::dsv41v2_csa2_project_out_pairs" + ("_vx" if x_in_vmem else ""),
        project,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=rows,
    )
    op.register_fake(
        lambda x, wa, sa, wb, sb, rank, wa_head: x.new_empty((x.shape[0], wb.shape[1]))
    )
    logger.info("[DSV41] Output projection split over chip pairs %s", groups)
    return op


def prepare_swa(
    table: torch.Tensor,
    starts: torch.Tensor,
    positions: torch.Tensor,
    minimum: torch.Tensor,
    cache: "PagedCacheRows",
    non_causal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _ops["metadata"](
        table.int(),
        starts.int(),
        positions.int(),
        minimum.int(),
        cache.shape[1],
        cache.page_stride,
        cache.row_offset,
        non_causal,
    )


def prepare_swa_tables(
    tables: tuple[torch.Tensor, ...],
    starts: torch.Tensor,
    positions: torch.Tensor,
    minimum: torch.Tensor,
    cache: "PagedCacheRows",
    non_causal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``prepare_swa`` for G block tables at row offset 0, each passed flat
    ([R*W], as uploaded): [G,...] metadata and records, with the
    table-independent bounds shared."""
    return _ops["metadata_tables"](
        tuple(table.int().reshape(-1) for table in tables),
        starts.int(),
        positions.int(),
        minimum.int(),
        cache.shape[1],
        cache.page_stride,
        non_causal,
    )


def prepare_publish_swa(
    table: torch.Tensor,
    starts: torch.Tensor,
    positions: torch.Tensor,
    minimum: torch.Tensor,
    cache: "PagedCacheRows",
    values: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Publish into the shared word pool while creating the shared metadata."""
    args = (
        table.int(),
        starts.int(),
        positions.int(),
        minimum.int(),
        values,
        cache.page_stride,
        cache.row_offset,
    )
    if cache.raw_hi is None:
        raw, metadata, bounds, records = _ops["prepare_publish_swa"](cache.raw, *args)
        cache.raw.copy_(raw)
    else:
        raw, high, metadata, bounds, records = _ops["prepare_publish_swa_banked"](
            cache.raw, cache.raw_hi, *args
        )
        cache.raw.copy_(raw)
        cache.raw_hi.copy_(high)
    return metadata, bounds, records
