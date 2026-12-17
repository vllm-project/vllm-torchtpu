# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""TorchTPU custom-op bridges for DeepSeek-V4.1 CSA2 attention and word pools."""

import contextlib
import dataclasses
import functools
import math
from collections.abc import Iterator
from typing import Any, Protocol, cast

import jax
import jax.numpy as jnp
import torch

from vllm_torchtpu.kernels.experimental.deepseek_v41.csa2.cache import (
    prepare_main_records,
    prepare_swa_metadata,
    publish_csa2_kv,
)
from vllm_torchtpu.kernels.experimental.deepseek_v41.csa2.csa2 import csa2
from vllm_torchtpu.kernels.experimental.deepseek_v41.csa2.paged_swa import (
    swa_word_pages,
    write_swa_word_pool,
)
from vllm_torchtpu.kernels.experimental.deepseek_v41.csa2.pipeline import (
    csa2_gather_chunk_size,
    csa2_pipeline,
)

_ops: dict[str, Any] = {}
_active_gathered_kv: "GatheredKVCache | None" = None


class PagedCacheView(Protocol):
    """Minimal paged-cache interface required by the CSA2 adapter."""

    raw: torch.Tensor
    raw_hi: torch.Tensor | None
    scale: torch.Tensor | None
    scale_hi: torch.Tensor | None
    shape: tuple[int, ...]
    page_stride: int
    row_offset: int
    total_rows: int


@dataclasses.dataclass
class GatheredKVCache:
    """One live gather group; records are immutable within a forward stage."""

    source: Any = None
    records: torch.Tensor | None = None
    layout: tuple[Any, ...] = ()
    values: tuple[torch.Tensor, torch.Tensor] | None = None
    valid_counts: torch.Tensor | None = None

    def get(
        self, source: Any, records: torch.Tensor, layout: tuple[Any, ...]
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self.source is source and self.records is records and self.layout == layout:
            return self.values
        return None

    def put(
        self,
        source: Any,
        records: torch.Tensor,
        layout: tuple[Any, ...],
        values: tuple[torch.Tensor, torch.Tensor],
        *,
        valid_counts: torch.Tensor | None = None,
    ) -> None:
        self.source = source
        self.records = records
        self.layout = layout
        self.values = values
        self.valid_counts = valid_counts


@contextlib.contextmanager
def reuse_gathered_kv(
    cache: GatheredKVCache | None = None,
) -> Iterator[GatheredKVCache]:
    """Scope stage-local reuse of gathered CSA2 KV across consecutive layers."""
    global _active_gathered_kv
    previous = _active_gathered_kv
    active = GatheredKVCache() if cache is None else cache
    _active_gathered_kv = active
    try:
        yield active
    finally:
        _active_gathered_kv = previous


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
    shift: int,
    adjacent: bool,
) -> jax.Array:
    return write_swa_word_pool(
        raw, records, values, page_size=page_size, shift=shift, adjacent=adjacent
    )


def _publish_swa_banked(
    raw: jax.Array,
    high: jax.Array,
    records: jax.Array,
    values: jax.Array,
    page_size: int,
    shift: int,
    adjacent: bool,
) -> tuple[jax.Array, jax.Array]:
    return write_swa_word_pool(
        (raw, high),
        records,
        values,
        page_size=page_size,
        shift=shift,
        adjacent=adjacent,
    )


def _inverse_rope(rope_rows: jax.Array) -> jax.Array:
    """CSA2's inverse-rotation table from the step's ``[T, 64]`` RoPE rows.

    Q/K already carry RoPE. Callers pass the per-token RoPE rows already
    gathered for Q-A/Q-B so CSA2 avoids an extra RoPE gather.
    """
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
    """Attention over the SWA window alone (layers with compress ratio 0)."""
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
    onehot_requests: bool = False,
    deep_gather: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    records, counts = prepare_main_records(
        selected,
        pages,
        main_starts,
        page_size=main_page_size,
        onehot_requests=onehot_requests,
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
        deep_gather=deep_gather,
    )
    return output, words, scales, counts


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
    onehot_requests: bool = False,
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
        onehot_requests=onehot_requests,
    )


def _metadata_tables(
    tables: tuple[jax.Array, ...],
    starts: jax.Array,
    positions: jax.Array,
    minimum: jax.Array,
    page_size: int,
    page_stride: int,
    non_causal: bool,
    onehot_requests: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``_metadata`` for G [R, W] block tables at row offset 0, in one program."""
    metadata, bounds, records = jax.vmap(
        lambda table: _metadata(
            table,
            starts,
            positions,
            minimum,
            page_size,
            page_stride,
            0,
            non_causal,
            onehot_requests,
        )
    )(jnp.stack(tables))
    return metadata, bounds[0], records


def _fake_metadata_tables(tables, starts, positions, minimum, page_size, *_):
    columns = (positions.shape[0] + 128 + page_size - 1) // page_size + 1
    requests = tables[0].shape[0]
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
    onehot_requests: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    metadata, bounds, records = _metadata(
        table,
        starts,
        positions,
        minimum,
        64,
        page_stride,
        row_offset,
        False,
        onehot_requests,
    )
    owner = write_swa_word_pool(raw, records, values, page_size=64, adjacent=True)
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
    onehot_requests: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    metadata, bounds, records = _metadata(
        table,
        starts,
        positions,
        minimum,
        64,
        page_stride,
        row_offset,
        False,
        onehot_requests,
    )
    owner = write_swa_word_pool(
        (raw, high), records, values, page_size=64, adjacent=True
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
        ("metadata", _metadata, (P(),) * 4 + (None,) * 5, _fake_metadata),
        (
            "metadata_tables",
            _metadata_tables,
            (P(),) * 4 + (None,) * 4,
            _fake_metadata_tables,
        ),
        (
            "prepare_publish_swa",
            _prepare_publish_swa,
            (P(),) * 6 + (None,) * 3,
            _fake_prepare_publish_swa,
        ),
        (
            "prepare_publish_swa_banked",
            _prepare_publish_swa_banked,
            (P(),) * 7 + (None,) * 3,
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
            (P(),) * 3 + (None,) * 3,
            lambda r, *_: torch.empty_like(r),
        ),
        (
            "publish_swa_banked",
            _publish_swa_banked,
            (P(),) * 4 + (None,) * 3,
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
            (P(),) * 16 + (None,) * 8,
            _fake_gather_attend,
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
        "gather_attend": 4,
    }
    donated = {
        "prepare_publish_swa": (0,),
        "prepare_publish_swa_banked": (0, 1),
        "publish_main": (0, 1),
        "publish_main_banked": (0, 1, 2, 3),
        "publish_swa": (0,),
        "publish_swa_banked": (0, 1),
    }
    for name, function, specs, fake in definitions:
        count = output_counts.get(name, 1)
        out_specs = P() if count == 1 else (P(),) * count
        bridge = _manual_bridge(
            function, mesh, sum(spec is not None for spec in specs), out_specs
        )
        op = pallas.jax_op(
            "pallas::dsv41_csa2_" + name,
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
    cache: PagedCacheView,
    records: torch.Tensor,
    words: torch.Tensor,
    scales: torch.Tensor,
) -> None:
    """Publish compressed CSA2 words/scales at physical ``records``."""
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
    cache: PagedCacheView,
    records: torch.Tensor,
    values: torch.Tensor,
    shift: int = 0,
    adjacent: bool = False,
) -> None:
    """Publish ``values`` at ``records + shift`` (see ``write_swa_word_pool``)."""
    if cache.raw_hi is None:
        cache.raw.copy_(
            _ops["publish_swa"](
                cache.raw, records.int(), values, cache.shape[1], shift, adjacent
            )
        )
    else:
        low, high = _ops["publish_swa_banked"](
            cache.raw,
            cache.raw_hi,
            records.int(),
            values,
            cache.shape[1],
            shift,
            adjacent,
        )
        cache.raw.copy_(low)
        cache.raw_hi.copy_(high)


def attention(
    q: torch.Tensor,
    swa: PagedCacheView,
    main: PagedCacheView,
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
    *,
    gathered_cache: GatheredKVCache | None = None,
    onehot_requests: bool = False,
    deep_gather: bool = False,
) -> torch.Tensor:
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
    cache = _active_gathered_kv if gathered_cache is None else gathered_cache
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
            onehot_requests,
            deep_gather,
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


def prepare_swa(
    table: torch.Tensor,
    starts: torch.Tensor,
    positions: torch.Tensor,
    minimum: torch.Tensor,
    cache: PagedCacheView,
    non_causal: bool,
    *,
    onehot_requests: bool = False,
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
        onehot_requests,
    )


def prepare_swa_tables(
    tables: tuple[torch.Tensor, ...],
    starts: torch.Tensor,
    positions: torch.Tensor,
    minimum: torch.Tensor,
    cache: PagedCacheView,
    non_causal: bool,
    *,
    onehot_requests: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``prepare_swa`` for G [R, W] tables at row offset 0: [G, ...] metadata
    and records, with the table-independent bounds shared."""
    return _ops["metadata_tables"](
        tuple(table.int() for table in tables),
        starts.int(),
        positions.int(),
        minimum.int(),
        cache.shape[1],
        cache.page_stride,
        non_causal,
        onehot_requests,
    )


def prepare_publish_swa(
    table: torch.Tensor,
    starts: torch.Tensor,
    positions: torch.Tensor,
    minimum: torch.Tensor,
    cache: PagedCacheView,
    values: torch.Tensor,
    *,
    onehot_requests: bool = False,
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
        onehot_requests,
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
