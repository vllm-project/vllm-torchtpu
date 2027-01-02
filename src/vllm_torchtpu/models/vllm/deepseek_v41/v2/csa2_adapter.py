# SPDX-License-Identifier: Apache-2.0
"""TP1 CSA2 bridges, retaining stage-scoped gathered KV ownership."""

import functools
import math
from typing import TYPE_CHECKING, Any, cast

import jax
import jax.numpy as jnp
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.distributed.ep_mesh import EP_AXIS_NAME
from vllm_torchtpu.kernels.deepseek_v4.o_projection import wo_a_projection
from vllm_torchtpu.kernels.deepseek_v41 import output_projection
from vllm_torchtpu.kernels.deepseek_v41.csa2.cache import (
    gather_csa2_kv_sc,
    prepare_main_records,
    prepare_swa_metadata,
    publish_csa2_kv,
)
from vllm_torchtpu.kernels.deepseek_v41.csa2.csa2 import csa2
from vllm_torchtpu.kernels.deepseek_v41.csa2.pipeline import (
    csa2_attend_rows,
    csa2_gather_chunk_size,
    csa2_pipeline_chunks,
)
from vllm_torchtpu.kernels.deepseek_v41.csa2.swa_metadata import (
    prepare_swa_metadata_tables,
)
from vllm_torchtpu.kernels.deepseek_v41.index_selection import shared
from vllm_torchtpu.kernels.mla.paged_swa import (
    SwaPublishPlan,
    swa_plan_slots,
    swa_publish_plan,
    swa_word_pages,
    write_swa_word_pool,
    write_swa_word_pool_planned,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

if TYPE_CHECKING:
    from .cache import PagedCacheRows

_ops: dict[str, Any] = {}
_SHARED_SELECTION = "shared_select_gather_attend"
_shared_masks: tuple[int, ...] = ()  # set with that op (`build_shared_selection`)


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
    raw: jax.Array,
    records: jax.Array,
    values: jax.Array,
    page_size: int,
    contiguous: bool,
) -> jax.Array:
    return write_swa_word_pool(
        raw, records, values, page_size=page_size, contiguous=contiguous
    )


def _publish_swa_banked(
    raw: jax.Array,
    high: jax.Array,
    records: jax.Array,
    values: jax.Array,
    page_size: int,
    contiguous: bool,
) -> tuple[jax.Array, jax.Array]:
    return write_swa_word_pool(
        (raw, high), records, values, page_size=page_size, contiguous=contiguous
    )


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
    def chunk_records(start, end):
        # Records are per row: a chunk's request boundaries are the batch's,
        # shifted and clipped to the chunk.
        return prepare_main_records(
            selected[start:end],
            pages,
            jnp.clip(main_starts - start, 0, end - start),
            page_size=main_page_size,
            onehot_requests=envs.TPU_ONEHOT_TABLE_LOOKUP,
        )

    return csa2_pipeline_chunks(
        q,
        raw if high is None else (raw, high),
        scales if high_scales is None else (scales, high_scales),
        chunk_records,
        swa_word_pages(swa if swa_high is None else (swa, swa_high), swa_page_size),
        starts,
        positions,
        sink.astype(jnp.float32),
        _inverse_rope(rope_rows),
        metadata,
        bounds if non_causal else None,
        chunk_size=csa2_gather_chunk_size(q.shape[0]),
        bq=bq,
        scale=scale,
        compress_ratio=ratio,
        deep_gather=envs.TPU_DEEPSEEK_V41_CSA2_DEEP_GATHER,
    )


def _select_gather_attend(
    index_q: jax.Array,
    index_banks: tuple[jax.Array, ...],
    index_table: jax.Array,
    weights: jax.Array,
    index_lengths: jax.Array,
    requests: jax.Array,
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
    plan: jax.Array | None,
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
    plan_masks: tuple[int, ...],
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Index selection, KV gather and attention of a source layer in one program.

    Each prefill indexer tile's selection is gathered and attended while
    later tiles are still scored (TensorCore) and selected (SparseCore), so
    the gather overlaps scoring instead of following the whole selection;
    other batches gather and attend the whole selection at once, as
    `_gather_attend` does. Returns the attention output, the selected logical
    IDs [T,512] for stage reuse, and the gathered words, scales and valid
    counts. With ``plan`` (the words of `shared.Plan`, masks in ``plan_masks``)
    it runs over the EP mesh, whose ranks may score each other's rows.
    """
    from .index_candidates import select_dense_and_consume

    tokens = q.shape[0]
    swa_pages = swa_word_pages(
        swa if swa_high is None else (swa, swa_high), swa_page_size
    )
    word_banks = raw if high is None else (raw, high)
    scale_banks = scales if high_scales is None else (scales, high_scales)
    rope = _inverse_rope(rope_rows)
    sink = sink.astype(jnp.float32)
    kwargs = dict(
        swa_metadata=metadata,
        swa_bounds=bounds if non_causal else None,
        scale=scale,
        compress_ratio=ratio,
        bq=bq,
    )

    def mask(start, selected):
        end = start + selected.shape[0]
        valid = (
            (selected >= 0)
            & (selected < lengths[start:end])
            & swa_valid[start:end, None]
        )
        return jnp.where(valid, selected, -1)

    def attend(out, owners, offset, tile_counts):
        return csa2_attend_rows(
            q,
            (owners[0].reshape(tokens, 512, 128), owners[1].reshape(tokens, 512)),
            tile_counts,
            out,
            swa_pages,
            starts,
            positions,
            sink,
            rope,
            offset=offset,
            kv_owner=True,
            **kwargs,
        )

    def consume(start, selected, state, following):
        selected = mask(start, selected)
        if state is None and selected.shape[0] == tokens:
            # The whole selection at once (no tile pipeline). Q-B then runs
            # while the TensorCore waits for the selection's SparseCore top-k,
            # not beside the KV gather, which slows its stream (an ordering
            # edge only, harmless when q is not from the Q-B kernel).
            selected, ready_q = jax.lax.optimization_barrier((selected, q))
            return (
                _gather_attend(
                    ready_q,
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
                ),
                following,
            )
        rows = selected.shape[0]
        records, counts = prepare_main_records(
            selected,
            pages,
            jnp.clip(main_starts - start, 0, rows),
            page_size=main_page_size,
            onehot_requests=envs.TPU_ONEHOT_TABLE_LOOKUP,
            bounded_lookup=True,
        )
        if following is not None:
            # Records before the pipeline's next step, so the gather is
            # issued ahead of it and runs beside it instead of after it.
            records, following = jax.lax.optimization_barrier((records, following))
        if state is None:
            out, owners = None, None
            all_counts = jnp.zeros((tokens,), jnp.int32)
        else:
            out, *owners, all_counts, pending = state
            # Attention runs one tile behind the gather, on rows complete in
            # the owners, and reads them before this tile's gather updates
            # them in place.
            out = attend(out, owners, start - pending.shape[0], pending)
            owners, out = jax.lax.optimization_barrier((tuple(owners), out))
        # Tiles gather into whole-T owners, which attention and later layers
        # read in place: no per-tile copy into a reuse buffer.
        owners = gather_csa2_kv_sc(
            word_banks,
            scale_banks,
            records,
            owners,
            deep=True,
            rows=None if owners else tokens * 512,
            row_offset=start * 512,
        )
        all_counts = jax.lax.dynamic_update_slice_in_dim(all_counts, counts, start, 0)
        if start + rows < tokens:
            return (out, *owners, all_counts, counts), following
        out = attend(out, owners, start, counts)
        kv = (owners[0].reshape(tokens, 512, 128), owners[1].reshape(tokens, 512))
        return (out, *kv, all_counts), following

    selected, (output, words, gathered_scales, counts) = select_dense_and_consume(
        index_q,
        index_banks,
        index_table,
        weights,
        index_lengths,
        requests,
        batch_max,
        index_starts,
        layout_args,
        topk,
        block_size,
        score_width,
        consume,
        # A graph is traced once for all token buckets; this runs for each.
        shared.Plan(plan, EP_AXIS_NAME, plan_masks)
        if plan is not None and tokens == shared.ROWS
        else None,
    )
    return output, mask(0, selected), words, gathered_scales, counts


def _fake_gather_attend(q, raw, high, scales, high_scales, *_):
    return (
        torch.empty_like(q),
        raw.new_empty((q.shape[0], 512, 128)),
        scales.new_empty((q.shape[0], 512)),
        raw.new_empty((q.shape[0],)),
    )


def _fake_select_gather_attend(index_q, index_banks, index_table, weights, *rest):
    q, raw, high, scales = rest[6:10]
    return (
        torch.empty_like(q),
        raw.new_empty((q.shape[0], 512), dtype=torch.int32),
        *_fake_gather_attend(q, raw, high, scales, None)[1:],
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
    owner = write_swa_word_pool(raw, records, values, page_size=64, contiguous=True)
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
    owner = write_swa_word_pool(
        (raw, high), records, values, page_size=64, contiguous=True
    )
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
) -> jax.Array:
    # One EP rank's ``_project_out``; in decode-sized steps the work is split
    # with the chip-mate ``pairs`` names for ``rank``. Every rank runs the same
    # token bucket under DP+EP lockstep, so both cores of a pair take the same
    # branch.
    sa, sb = sa.reshape(-1), sb.reshape(-1)
    if output_projection.is_pair_supported(output, wa, sa, wb, sb):
        return output_projection.fused_output_projection_pair(
            output, wa, sa, wb, sb, rank.reshape(-1), wa_head, pairs=pairs
        )
    return _project_out(output, wa, sa, wb, sb)


def _manual_bridge(function, mesh, in_specs, out_specs):
    tensor_args = len(in_specs)

    @functools.wraps(function)
    def call(*args):
        # Scalars are static trailing arguments. Optional banks remain part of
        # the array pytree, matching the native attention bridge contract.
        return jax.shard_map(
            lambda *arrays: function(*arrays, *args[tensor_args:]),
            mesh=mesh,
            in_specs=in_specs,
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
            (P(),) * 3 + (None,) * 2,
            lambda r, *_: torch.empty_like(r),
        ),
        (
            "publish_swa_banked",
            _publish_swa_banked,
            (P(),) * 4 + (None,) * 2,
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
        (
            "select_gather_attend",
            _select_gather_attend,
            (P(),) * 26 + (None,) * 11,
            _fake_select_gather_attend,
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
        "gather_attend": 4,
        "select_gather_attend": 5,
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
    }
    for name, function, specs, fake in definitions:
        count = output_counts.get(name, 1)
        out_specs = P() if count == 1 else (P(),) * count
        bridge = _manual_bridge(
            function, mesh, tuple(s for s in specs if s is not None), out_specs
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
    cache: "PagedCacheRows",
    records: torch.Tensor,
    values: torch.Tensor,
    contiguous: bool = False,
) -> None:
    """``contiguous``: records from `prepare_swa`, see `write_swa_word_pool`."""
    if cache.raw_hi is None:
        cache.raw.copy_(
            _ops["publish_swa"](
                cache.raw, records.int(), values, cache.shape[1], contiguous
            )
        )
    else:
        low, high = _ops["publish_swa_banked"](
            cache.raw, cache.raw_hi, records.int(), values, cache.shape[1], contiguous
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
) -> None:
    """`publish_swa` of ``records``: those of a plan's group moved by
    ``shift`` rows. ``plan`` is (`swa_publish_plan_for` outputs, group)."""
    arrays, group = plan
    args = (records.int(), values, *arrays, group, shift, cache.shape[1])
    if cache.raw_hi is None:
        cache.raw.copy_(_ops["publish_swa_planned"](cache.raw, *args))
    else:
        low, high = _ops["publish_swa_planned_banked"](cache.raw, cache.raw_hi, *args)
        cache.raw.copy_(low)
        cache.raw_hi.copy_(high)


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
) -> torch.Tensor:
    from . import attention_kernels

    if not q.shape[0]:
        return q
    bq = 6 if q.shape[0] <= 384 else 16
    if not records.shape[1]:
        return _ops["attend_swa"](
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
        output, words, scales, counts = _ops["gather_attend"](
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
        return output
    assert cache is not None and cache.valid_counts is not None
    words, scales = gathered
    return _ops["attend"](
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


def select_attention(
    index_q: torch.Tensor,
    index_cache: Any,
    index_table: torch.Tensor,
    weights: torch.Tensor,
    index_lengths: torch.Tensor,
    requests: torch.Tensor,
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
    plan: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """A source layer's index selection and attention (`_select_gather_attend`).

    The index arguments are those of the packed FP8 indexer's dense selection.
    Returns the attention output and the selected logical IDs, whose gathered
    KV is published to the stage's gathered-KV cache for the layers that
    reuse it.
    """
    from . import attention_kernels

    assert main.scale is not None
    if plan is not None and ratio != shared.KEY_TOKENS:
        raise ValueError(f"Shared index scoring plans 2 tokens a key, not {ratio}")
    name = "select_gather_attend" if plan is None else _SHARED_SELECTION
    output, records, words, scales, counts = _ops[name](
        index_q,
        index_cache.banks,
        index_table.int(),
        weights,
        index_lengths.flatten().int(),
        requests.int(),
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
        plan,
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
        () if plan is None else _shared_masks,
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


def build_shared_selection() -> tuple[int, int, int]:
    """Build ``select_gather_attend`` over the EP mesh, where ranks may score each
    other's rows (TPU_DEEPSEEK_V41_SHARED_INDEX_SCORING); returns the xor masks of its
    lanes. Every EP rank calls it once, before the first trace: a trace cannot build
    the EP mesh."""
    from jax.sharding import PartitionSpec as P
    from torch_tpu._internal.pallas import jax_op

    from vllm_torchtpu.compilation.moe_preprocessing import gather_topology
    from vllm_torchtpu.compilation.moe_schedule import moe_schedule_suffix

    from ..common.engram_columns import ep_mesh_and_chip_groups

    global _shared_masks
    mesh, _ = ep_mesh_and_chip_groups()
    topology = gather_topology(mesh)
    if topology is None:
        raise RuntimeError("Shared index scoring needs the 8 ranks of a 2x2x1 v7x host")
    x_mask, y_mask, die_mask = topology
    rows = (P(EP_AXIS_NAME),)
    op = jax_op(
        f"pallas::dsv41v2_csa2_{_SHARED_SELECTION}{moe_schedule_suffix()}",
        _manual_bridge(_select_gather_attend, mesh, rows * 26, rows * 5),
        mesh=mesh,
        input_partition_specs=cast(Any, rows * 26 + (None,) * 11),
        output_partition_specs=cast(Any, rows * 5),
    )
    op.register_fake(_fake_select_gather_attend)
    _ops[_SHARED_SELECTION] = op
    _shared_masks = masks = die_mask, x_mask, y_mask
    return masks


# One op for every layer and token bucket; never evicted, or a rebuilt op
# would re-register the same op name while serving.
@functools.cache
def build_project_out_pairs():
    """Torch op ``(output, wa, sa [1, n], wb, sb [1, n], rank [1, 1], wa_head)
    -> project_out(output, wa, sa, wb, sb)``, with each chip's two ranks
    splitting the work in decode steps (TPU_DEEPSEEK_V41_OPROJ_CHIP_SPLIT).
    ``rank`` is the rank's EP mesh index; ``wa_head`` is its half's first
    wo_a groups (``output_projection.pair_head_columns``), which the split
    kernel reads from VMEM. Every EP rank calls it in the same order. Build it
    outside a trace: it builds the EP mesh."""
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
            functools.partial(_project_out_pairs, pairs=pairs),
            mesh=mesh,
            in_specs=specs,
            out_specs=rows,
            check_vma=False,
        )(output, wa, sa, wb, sb, rank, wa_head)

    op = jax_op(
        "pallas::dsv41v2_csa2_project_out_pairs",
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
