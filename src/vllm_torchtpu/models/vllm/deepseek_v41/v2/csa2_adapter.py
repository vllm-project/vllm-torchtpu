# SPDX-License-Identifier: Apache-2.0
"""TP1 CSA2 bridges, retaining stage-scoped gathered KV ownership."""

import functools
import inspect
import math
from typing import TYPE_CHECKING, Any, cast

import jax
import jax.numpy as jnp
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.attention_preprocessing import rope_gather
from vllm_torchtpu.kernels.deepseek_v4.o_projection import wo_a_projection
from vllm_torchtpu.kernels.deepseek_v41 import output_projection
from vllm_torchtpu.kernels.deepseek_v41.csa2.cache import (
    prepare_main_records,
    prepare_swa_metadata,
    prepare_swa_metadata_tables,
    publish_csa2_kv,
)
from vllm_torchtpu.kernels.deepseek_v41.csa2.csa2 import EARLY_COPIES_MAX_TOKENS, csa2
from vllm_torchtpu.kernels.deepseek_v41.csa2.pipeline import (
    csa2_gather_chunk_size,
    csa2_pipeline,
)
from vllm_torchtpu.kernels.mla.paged_swa import (
    SwaPublishPlan,
    swa_plan_slots,
    swa_publish_plan,
    swa_word_pages,
    write_swa_word_pool,
    write_swa_word_pool_planned,
)

if TYPE_CHECKING:
    from .cache import PagedCacheRows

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
    groups, rows = records.shape[0], 4 * swa_plan_slots(records.shape[1])
    return (
        records.new_empty((groups, 4, rows // 4)),
        records.new_empty((groups, 1, rows)),
    )


def _publish_swa_planned(
    raw: jax.Array,
    records: jax.Array,
    values: jax.Array,
    slots: jax.Array,
    lead: jax.Array,
    group: int,
    shift: int,
    page_size: int,
) -> jax.Array:
    return write_swa_word_pool_planned(
        raw,
        records,
        values,
        SwaPublishPlan(slots, lead),
        group=group,
        shift=shift,
        page_size=page_size,
    )


def _publish_swa_planned_banked(
    raw: jax.Array,
    high: jax.Array,
    records: jax.Array,
    values: jax.Array,
    slots: jax.Array,
    lead: jax.Array,
    group: int,
    shift: int,
    page_size: int,
) -> tuple[jax.Array, jax.Array]:
    return write_swa_word_pool_planned(
        (raw, high),
        records,
        values,
        SwaPublishPlan(slots, lead),
        group=group,
        shift=shift,
        page_size=page_size,
    )


def _inverse_rope(cos_sin: jax.Array, positions: jax.Array) -> jax.Array:
    # Q/K already carry RoPE; CSA2 consumes this small inverse-rotation table.
    table = rope_gather.by_row_blocks(
        lambda rows: cos_sin[rows],
        positions,
        envs.TPU_DEEPSEEK_V41_BLOCKED_ROPE_GATHER,
    ).astype(jnp.float32)
    cos = jnp.concatenate(
        (jnp.ones((positions.shape[0], 64)), jnp.repeat(table[:, :32], 2, axis=1)),
        axis=1,
    )
    sin = jnp.repeat(table[:, 32:], 2, axis=1)
    sin *= jnp.where(jnp.arange(64) % 2 == 0, 1.0, -1.0)
    sin = jnp.concatenate((jnp.zeros((positions.shape[0], 64)), sin), axis=1)
    return jnp.stack((cos, sin), axis=1)


def _fused_projection(q: jax.Array, projection) -> bool:
    """Whether the attention kernel also runs the output projection: one
    decode-sized tile (output_projection.prefetched_projection)."""
    return (
        projection is not None
        and q.shape[0] <= EARLY_COPIES_MAX_TOKENS
        and output_projection.prefetched_projection(q, *projection) is not None
    )


def _finish_projection(output: jax.Array, projection, fused: bool) -> jax.Array:
    """The attention op's first result: the attention, or with
    ``projection`` its output projection, which a fused kernel has run."""
    if projection is None or fused:
        return output
    return _project_out(output, *projection)


def _attend(
    q: jax.Array,
    words: jax.Array,
    scales: jax.Array,
    raw: jax.Array,
    high: jax.Array | None,
    starts: jax.Array,
    positions: jax.Array,
    sink: jax.Array,
    cos_sin: jax.Array,
    metadata: jax.Array,
    bounds: jax.Array,
    counts: jax.Array,
    page_size: int,
    ratio: int,
    scale: float,
    non_causal: bool,
    bq: int,
    projection: tuple[jax.Array, ...] | None = None,
) -> jax.Array:
    fused = _fused_projection(q, projection)
    output = csa2(
        q,
        words,
        scales,
        swa_word_pages(raw if high is None else (raw, high), page_size),
        starts,
        positions,
        sink.astype(jnp.float32),
        _inverse_rope(cos_sin, positions),
        swa_metadata=metadata,
        swa_bounds=bounds if non_causal else None,
        main_lengths=counts,
        compress_ratio=ratio,
        scale=scale,
        bq=bq,
        projection=projection if fused else None,
    )
    return _finish_projection(output, projection, fused)


def _attend_swa(
    q: jax.Array,
    raw: jax.Array,
    high: jax.Array | None,
    starts: jax.Array,
    positions: jax.Array,
    sink: jax.Array,
    cos_sin: jax.Array,
    metadata: jax.Array,
    bounds: jax.Array,
    page_size: int,
    scale: float,
    non_causal: bool,
    bq: int,
    projection: tuple[jax.Array, ...] | None = None,
) -> jax.Array:
    """Attention over the SWA window alone: the layers whose compress ratio is 0."""
    fused = _fused_projection(q, projection)
    output = csa2(
        q,
        None,
        None,
        swa_word_pages(raw if high is None else (raw, high), page_size),
        starts,
        positions,
        sink.astype(jnp.float32),
        _inverse_rope(cos_sin, positions),
        swa_metadata=metadata,
        swa_bounds=bounds if non_causal else None,
        scale=scale,
        bq=bq,
        projection=projection if fused else None,
    )
    return _finish_projection(output, projection, fused)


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
    cos_sin: jax.Array,
    metadata: jax.Array,
    bounds: jax.Array,
    main_page_size: int,
    swa_page_size: int,
    ratio: int,
    scale: float,
    non_causal: bool,
    bq: int,
    projection: tuple[jax.Array, ...] | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    records, counts = prepare_main_records(
        selected,
        pages,
        main_starts,
        page_size=main_page_size,
        onehot_requests=envs.TPU_ONEHOT_TABLE_LOOKUP,
    )
    return _pipeline_attend(
        q,
        raw,
        high,
        scales,
        high_scales,
        records,
        counts,
        swa,
        swa_high,
        starts,
        positions,
        sink,
        cos_sin,
        metadata,
        bounds,
        swa_page_size,
        ratio,
        scale,
        non_causal,
        bq,
        projection,
    )


def _gather_project_attend(
    qr: jax.Array,
    wq: jax.Array,
    wq_scale: jax.Array,
    wq_head: jax.Array,
    rope_rows: jax.Array,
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
    cos_sin: jax.Array,
    metadata: jax.Array,
    bounds: jax.Array,
    main_page_size: int,
    swa_page_size: int,
    ratio: int,
    scale: float,
    non_causal: bool,
    bq: int,
    projection: tuple[jax.Array, ...] | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """``_gather_attend`` that also runs the Q-B projection (``qb_rope``).

    The projection waits for the gather's records: the TensorCore otherwise
    idles in the SparseCore gather's wait, with the projection already done.
    """
    from . import preprocess_ops

    records, counts = prepare_main_records(
        selected,
        pages,
        main_starts,
        page_size=main_page_size,
        onehot_requests=envs.TPU_ONEHOT_TABLE_LOOKUP,
    )
    qr, records = jax.lax.optimization_barrier((qr, records))
    q = preprocess_ops.qb_projection(qr, wq, wq_scale, wq_head, rope_rows)
    return _pipeline_attend(
        q,
        raw,
        high,
        scales,
        high_scales,
        records,
        counts,
        swa,
        swa_high,
        starts,
        positions,
        sink,
        cos_sin,
        metadata,
        bounds,
        swa_page_size,
        ratio,
        scale,
        non_causal,
        bq,
        projection,
    )


def _pipeline_attend(
    q,
    raw,
    high,
    scales,
    high_scales,
    records,
    counts,
    swa,
    swa_high,
    starts,
    positions,
    sink,
    cos_sin,
    metadata,
    bounds,
    swa_page_size,
    ratio,
    scale,
    non_causal,
    bq,
    projection=None,
):
    chunk_size = csa2_gather_chunk_size(q.shape[0])
    fused = _fused_projection(q, projection) and q.shape[0] <= chunk_size
    output, words, scales = csa2_pipeline(
        q,
        raw if high is None else (raw, high),
        scales if high_scales is None else (scales, high_scales),
        records,
        swa_word_pages(swa if swa_high is None else (swa, swa_high), swa_page_size),
        starts,
        positions,
        sink.astype(jnp.float32),
        _inverse_rope(cos_sin, positions),
        metadata,
        bounds if non_causal else None,
        counts,
        chunk_size=chunk_size,
        bq=bq,
        scale=scale,
        compress_ratio=ratio,
        deep_gather=envs.TPU_DEEPSEEK_V41_CSA2_DEEP_GATHER,
        projection=projection if fused else None,
    )
    return _finish_projection(output, projection, fused), words, scales, counts


def _fake_gather_attend(q, raw, high, scales, high_scales, *_):
    return (
        torch.empty_like(q),
        raw.new_empty((q.shape[0], 512, 128)),
        scales.new_empty((q.shape[0], 512)),
        raw.new_empty((q.shape[0],)),
    )


def _fake_gather_project_attend(qr, wq, wq_scale, wq_head, rope_rows, raw, *rest):
    q = qr.new_empty((qr.shape[0], wq.shape[1] // 512, 512))
    return _fake_gather_attend(q, raw, *rest)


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
    """``_metadata`` for G [R, W] block tables, flat or not, at row offset 0,
    in one program."""
    return prepare_swa_metadata_tables(
        tables,
        starts,
        positions,
        minimum,
        page_size=page_size,
        page_stride=page_stride,
        non_causal=non_causal,
        onehot_requests=envs.TPU_ONEHOT_TABLE_LOOKUP,
    )


def _fake_metadata_tables(tables, starts, positions, minimum, page_size, *_):
    columns = (positions.shape[0] + 128 + page_size - 1) // page_size + 1
    requests = minimum.shape[0]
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


def _attention_op(function, tensor_args: int, projected: bool):
    """An attention function as an op body. ``projected`` adds the output
    projection's four weights (wo_a, its scale, wo_b, its scale) after its
    ``tensor_args`` arrays and makes its first result the projected
    attention; otherwise the op is ``function`` without ``projection``."""

    def call(*args):
        if not projected:
            return function(*args)
        wa, sa, wb, sb = args[tensor_args : tensor_args + 4]
        # The scale's layout as _project_out takes it.
        projection = (wa, sa.reshape(-1), wb, sb)
        return function(
            *args[:tensor_args], *args[tensor_args + 4 :], projection=projection
        )

    # pallas.jax_op builds the op's schema from this signature (no __wrapped__,
    # which inspect.unwrap would follow back to ``function``'s).
    signature = inspect.signature(function)
    params = [p for p in signature.parameters.values() if p.name != "projection"]
    if projected:
        params[tensor_args:tensor_args] = [
            inspect.Parameter(
                name, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=jax.Array
            )
            for name in ("wo_a", "wo_a_scale", "wo_b", "wo_b_scale")
        ]
    call.__signature__ = signature.replace(parameters=params)  # type: ignore[attr-defined]
    call.__annotations__ = {
        p.name: p.annotation
        for p in params
        if p.annotation is not inspect.Parameter.empty
    } | {"return": signature.return_annotation}
    call.__name__ = function.__name__ + ("_projected" if projected else "")
    return call


def _fake_projected(fake, tensor_args: int, rows_arg: int = 0):
    """``fake`` with the projected first result: [T, wo_b columns], T from
    argument ``rows_arg``."""

    def call(*args):
        projected = args[rows_arg].new_empty(
            (args[rows_arg].shape[0], args[tensor_args + 2].shape[1])
        )
        result = fake(*args[:tensor_args], *args[tensor_args + 4 :])
        if isinstance(result, tuple):
            return (projected, *result[1:])
        return projected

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
        *(
            (
                name + ("_projected" if projected else ""),
                _attention_op(function, tensors, projected),
                (P(),) * (tensors + 4 * projected) + (None,) * statics,
                _fake_projected(fake, tensors) if projected else fake,
            )
            for name, function, tensors, statics, fake in (
                ("attend", _attend, 12, 5, lambda q, *_: torch.empty_like(q)),
                ("attend_swa", _attend_swa, 9, 4, lambda q, *_: torch.empty_like(q)),
                ("gather_attend", _gather_attend, 16, 6, _fake_gather_attend),
                (
                    "gather_project_attend",
                    _gather_project_attend,
                    20,
                    6,
                    _fake_gather_project_attend,
                ),
            )
            for projected in (False, True)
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
        "gather_project_attend": 4,
        "gather_attend_projected": 4,
        "gather_project_attend_projected": 4,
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


def _project_q(qr, weight, weight_scale, weight_head, rope_rows) -> torch.Tensor:
    from . import preprocess_ops

    return preprocess_ops.qb_rope()(qr, weight, weight_scale, weight_head, rope_rows)


def attention(
    q: torch.Tensor | None,
    swa: "PagedCacheRows",
    main: "PagedCacheRows",
    records: torch.Tensor,
    pages: torch.Tensor | None,
    main_starts: torch.Tensor | None,
    starts: torch.Tensor,
    positions: torch.Tensor,
    sink: torch.Tensor,
    cos_sin: torch.Tensor,
    metadata: torch.Tensor,
    bounds: torch.Tensor,
    ratio: int,
    scale: float,
    non_causal: bool,
    q_projection: tuple[torch.Tensor, ...] | None = None,
    projection: tuple[torch.Tensor, ...] | None = None,
) -> torch.Tensor:
    """``q_projection`` = (qr, w, scale, w_head, rope_rows) replaces ``q``
    (None): ``qb_rope`` runs inside the op, after the KV gather is issued. Only
    a layer that gathers takes it.

    ``projection`` = (wo_a, its scale, wo_b, its scale) returns
    ``project_out`` of the attention instead, run by the attention kernel
    itself at decode sizes (csa2's ``projection``)."""
    from . import attention_kernels

    suffix = "" if projection is None else "_projected"
    weights = () if projection is None else projection

    if q is None:
        assert q_projection is not None
        tokens = q_projection[0].shape[0]
    else:
        assert q_projection is None
        tokens = q.shape[0]
    if q is None and (not tokens or not records.shape[1]):
        q = _project_q(*q_projection)
    if not tokens:
        return q if projection is None else project_out(q, *projection)
    bq = 6 if tokens <= 384 else 16
    if not records.shape[1]:
        return _ops["attend_swa" + suffix](
            q,
            swa.raw,
            swa.raw_hi,
            starts.int(),
            positions.int(),
            sink,
            cos_sin,
            metadata.int(),
            bounds.int(),
            *weights,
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
        output, words, scales, counts = _ops[
            ("gather_attend" if q is not None else "gather_project_attend") + suffix
        ](
            *((q,) if q is not None else q_projection),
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
            cos_sin,
            metadata.int(),
            bounds.int(),
            *weights,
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
    if q is None:
        q = _project_q(*q_projection)
    words, scales = gathered
    return _ops["attend" + suffix](
        q,
        words,
        scales,
        swa.raw,
        swa.raw_hi,
        starts.int(),
        positions.int(),
        sink,
        cos_sin,
        metadata.int(),
        bounds.int(),
        cache.valid_counts,
        *weights,
        swa.shape[1],
        ratio,
        scale,
        non_causal,
        bq,
    )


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


# Single character: torch_tpu's local-shape helper iterates a spec entry.
_PAIR_AXIS = "o"


@functools.cache
def project_out_pair() -> Any:
    """``project_out`` over the EP mesh, taking two more operands: ``wa_head``
    (``project_out_pair_head``) and rank [1, 1], this core's mesh index. At
    the row counts the chip-pair kernel takes (output_projection.
    is_pair_supported), each chip's two cores split wo_a's groups and wo_b's
    columns; every rank must call it with the same shapes (EP-DP lockstep).
    ``sa`` and ``sb`` are 1-D."""
    from jax.sharding import PartitionSpec as P
    from torch_tpu._internal import pallas

    from vllm_torchtpu.distributed.ep_mesh import chip_pair_mesh

    mesh, pairs = chip_pair_mesh(_PAIR_AXIS)
    rows, flat = P(_PAIR_AXIS, None), P(_PAIR_AXIS)
    specs = (P(_PAIR_AXIS, None, None), rows, flat, rows, flat, rows, rows)

    def local(x, wa, sa, wb, sb, wa_head, rank):
        if x.shape[0] and output_projection.is_pair_supported(x, wa, sa, wb, sb):
            head = (
                wa_head if x.shape[0] <= output_projection.PAIR_HEAD_MAX_ROWS else None
            )
            return output_projection.fused_output_projection_pair(
                x, wa, sa, wb, sb, rank[0, 0], head, pairs=pairs
            )
        return _project_out(x, wa, sa, wb, sb)

    def project_out_pair(
        x: jax.Array,
        wa: jax.Array,
        sa: jax.Array,
        wb: jax.Array,
        sb: jax.Array,
        wa_head: jax.Array,
        rank: jax.Array,
    ) -> jax.Array:
        return jax.shard_map(
            local, mesh=mesh, in_specs=specs, out_specs=rows, check_vma=False
        )(x, wa, sa, wb, sb, wa_head, rank)

    op = pallas.jax_op(
        "pallas::dsv41v2_project_out_pair",
        project_out_pair,
        mesh=mesh,
        input_partition_specs=cast(Any, specs),
        output_partition_specs=rows,
    )
    op.register_fake(
        lambda x, wa, sa, wb, sb, wa_head, rank: x.new_empty((x.shape[0], wb.shape[1]))
    )
    return op


def project_out_pair_head(wa: torch.Tensor, index: int) -> torch.Tensor:
    """``project_out_pair``'s ``wa_head`` on mesh index ``index``: the wo_a
    groups of its half the kernel reads from VMEM, a copy made at load."""
    from vllm_torchtpu.distributed.ep_mesh import chip_pair_mesh

    half = chip_pair_mesh(_PAIR_AXIS)[1][index][1]
    first, last = output_projection.pair_head_columns(half, wa.shape[1])
    return wa[:, first:last].contiguous()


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
    """``prepare_swa`` for G [R,W] tables at row offset 0: [G,...] metadata
    and records, with the table-independent bounds shared. The tables go in
    flat, as the runner holds them."""
    return _ops["metadata_tables"](
        tuple(table.reshape(-1).int() for table in tables),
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
