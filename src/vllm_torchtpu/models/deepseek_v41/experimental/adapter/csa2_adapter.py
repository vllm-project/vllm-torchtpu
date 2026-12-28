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
import inspect
import math
from collections.abc import Callable, Iterator, Sequence
from typing import Any, Protocol, cast, get_args, get_origin, get_type_hints

import jax
import jax.numpy as jnp
import torch
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.models.deepseek_v41.experimental.kernels import (
    decode_preparation as prep,
)
from vllm_torchtpu.models.deepseek_v41.experimental.kernels.csa2.cache import (
    prepare_main_records,
    prepare_swa_metadata,
    publish_csa2_kv,
)
from vllm_torchtpu.models.deepseek_v41.experimental.kernels.csa2.csa2 import csa2
from vllm_torchtpu.models.deepseek_v41.experimental.kernels.csa2.paged_swa import (
    swa_word_pages,
    write_swa_word_pool,
)
from vllm_torchtpu.models.deepseek_v41.experimental.kernels.csa2.pipeline import (
    csa2_gather_chunk_size,
    csa2_pipeline,
)

# Query-tile sizes tuned on TPU v7x for DeepSeek-V4.1 compiled buckets:
# decode and speculative-verify buckets up to 384 tokens (for example the
# 48 x 6 = 288 verify bucket in decode_preparation.py) use 6-query tiles
# matching the 6-token verify width; prefill buckets above 384 tokens (512,
# 2048) use 16-query tiles for higher MXU utilization (clamped inside csa2()
# by the core accumulator capacity).
_DECODE_VERIFY_MAX_TOKENS = 384
_DECODE_VERIFY_BQ = 6
_PREFILL_BQ = 16

_SWA_HISTORY_WINDOW = 128
_CSA2_MAIN_TOPK = 512
_CSA2_WORD_LANES = 128
_STATIC_SCALAR_TYPES = frozenset({int, float, bool, str})

_ops: dict[str, Any] = {}
_ops_by_mesh: dict[str, dict[str, Any]] = {}
_active_gathered_kv: "GatheredKVCache | None" = None


class PagedCacheView(Protocol):
    """Minimal paged-cache interface required by the CSA2 adapter.

    Implemented by a paged KV cache backed by one or two flat INT32 word banks
    (and optional matching FP32 per-record scale banks for compressed main KV).

    Attributes:
        raw: Primary INT32 ``[rows, 128]`` word bank.
        raw_hi: Optional second INT32 ``[rows, 128]`` word bank addressed as
            concatenated rows ``[raw.shape[0], total_rows)``.
        scale: Primary FP32 ``[rows]`` per-record scale bank (main KV only).
        scale_hi: Optional second FP32 ``[rows]`` scale bank matching ``raw_hi``.
        shape: Logical paged shape where ``shape[1]`` is the logical page size
            in tokens/records.
        page_stride: Record stride between consecutive physical pages in the
            shared pool (whole-page multiple).
        row_offset: Starting record offset within the shared pool for this
            view (whole-page multiple).
        total_rows: Total addressable record capacity across all banks.
    """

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
    """Stage-scoped reuse buffer for gathered CSA2 main KV words and scales.

    ``get`` matches ``source`` and ``records`` by object identity (``is``), so
    callers must pass the same cache view and selection-index tensor objects
    across layers sharing one gather group. Main-pool publication must not
    mutate ``source`` between layers inside a single ``reuse_gathered_kv()``
    scope.
    """

    source: PagedCacheView | None = None
    records: torch.Tensor | None = None
    layout: tuple[Any, ...] = ()
    values: tuple[torch.Tensor, torch.Tensor] | None = None
    valid_counts: torch.Tensor | None = None

    def get(
        self,
        source: PagedCacheView,
        records: torch.Tensor,
        layout: tuple[Any, ...],
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self.source is source and self.records is records and self.layout == layout:
            return self.values
        return None

    def put(
        self,
        source: PagedCacheView,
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


def _fusion_mode_str(fusion_mode: str | prep.FusionMode) -> str:
    """Validate and normalize ``fusion_mode`` to its static string value."""
    if isinstance(fusion_mode, prep.FusionMode):
        return fusion_mode.value
    return prep.FusionMode(fusion_mode.lower()).value


def _swa_metadata_columns(num_tokens: int, page_size: int) -> int:
    """Number of logical SWA page columns emitted by ``prepare_swa_metadata``."""
    return (num_tokens + _SWA_HISTORY_WINDOW + page_size - 1) // page_size + 1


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
    )


def _metadata_tables(
    tables: list[jax.Array],
    starts: jax.Array,
    positions: jax.Array,
    minimum: jax.Array,
    page_size: int,
    page_stride: int,
    row_offset: int,
    non_causal: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``_metadata`` for G ``[R, W]`` block tables in one program."""
    metadata, bounds, records = jax.vmap(
        lambda table: _metadata(
            table,
            starts,
            positions,
            minimum,
            page_size,
            page_stride,
            row_offset,
            non_causal,
        )
    )(jnp.stack(tables))
    return metadata, bounds[0], records


def _fake_publish_main(
    raw: torch.Tensor,
    scales: torch.Tensor,
    records: torch.Tensor,
    words: torch.Tensor,
    word_scales: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(raw), torch.empty_like(scales)


def _fake_publish_main_banked(
    raw: torch.Tensor,
    high: torch.Tensor,
    scales: torch.Tensor,
    high_scales: torch.Tensor,
    records: torch.Tensor,
    words: torch.Tensor,
    word_scales: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(raw),
        torch.empty_like(high),
        torch.empty_like(scales),
        torch.empty_like(high_scales),
    )


def _fake_publish_swa(
    raw: torch.Tensor,
    records: torch.Tensor,
    values: torch.Tensor,
    page_size: int,
    shift: int,
    adjacent: bool,
    fusion_mode: str = "auto",
) -> torch.Tensor:
    return torch.empty_like(raw)


def _fake_publish_swa_banked(
    raw: torch.Tensor,
    high: torch.Tensor,
    records: torch.Tensor,
    values: torch.Tensor,
    page_size: int,
    shift: int,
    adjacent: bool,
    fusion_mode: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(raw), torch.empty_like(high)


def _fake_attend(
    q: torch.Tensor,
    words: torch.Tensor,
    scales: torch.Tensor,
    raw: torch.Tensor,
    high: torch.Tensor | None,
    starts: torch.Tensor,
    positions: torch.Tensor,
    sink: torch.Tensor,
    rope_rows: torch.Tensor,
    metadata: torch.Tensor,
    bounds: torch.Tensor,
    counts: torch.Tensor,
    page_size: int,
    ratio: int,
    scale: float,
    non_causal: bool,
    bq: int,
) -> torch.Tensor:
    return torch.empty_like(q)


def _fake_attend_swa(
    q: torch.Tensor,
    raw: torch.Tensor,
    high: torch.Tensor | None,
    starts: torch.Tensor,
    positions: torch.Tensor,
    sink: torch.Tensor,
    rope_rows: torch.Tensor,
    metadata: torch.Tensor,
    bounds: torch.Tensor,
    page_size: int,
    scale: float,
    non_causal: bool,
    bq: int,
) -> torch.Tensor:
    return torch.empty_like(q)


def _fake_gather_attend(
    q: torch.Tensor,
    raw: torch.Tensor,
    high: torch.Tensor | None,
    scales: torch.Tensor,
    high_scales: torch.Tensor | None,
    selected: torch.Tensor,
    pages: torch.Tensor,
    main_starts: torch.Tensor,
    swa: torch.Tensor,
    swa_high: torch.Tensor | None,
    starts: torch.Tensor,
    positions: torch.Tensor,
    sink: torch.Tensor,
    rope_rows: torch.Tensor,
    metadata: torch.Tensor,
    bounds: torch.Tensor,
    main_page_size: int,
    swa_page_size: int,
    ratio: int,
    scale: float,
    non_causal: bool,
    bq: int,
    fusion_mode: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(q),
        raw.new_empty((q.shape[0], _CSA2_MAIN_TOPK, _CSA2_WORD_LANES)),
        scales.new_empty((q.shape[0], _CSA2_MAIN_TOPK)),
        raw.new_empty((q.shape[0],)),
    )


def _fake_metadata(
    table: torch.Tensor,
    starts: torch.Tensor,
    positions: torch.Tensor,
    minimum: torch.Tensor,
    page_size: int,
    page_stride: int,
    row_offset: int,
    non_causal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    columns = _swa_metadata_columns(positions.shape[0], page_size)
    return (
        table.new_empty((table.shape[0], 2 + columns)),
        table.new_empty((table.shape[0], 2)),
        positions.new_empty(positions.shape),
    )


def _fake_metadata_tables(
    tables: list[torch.Tensor],
    starts: torch.Tensor,
    positions: torch.Tensor,
    minimum: torch.Tensor,
    page_size: int,
    page_stride: int,
    row_offset: int,
    non_causal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    columns = _swa_metadata_columns(positions.shape[0], page_size)
    requests = tables[0].shape[0]
    return (
        tables[0].new_empty((len(tables), requests, 2 + columns)),
        tables[0].new_empty((requests, 2)),
        positions.new_empty((len(tables), positions.shape[0])),
    )


def _fake_prepare_publish_swa(
    raw: torch.Tensor,
    table: torch.Tensor,
    starts: torch.Tensor,
    positions: torch.Tensor,
    minimum: torch.Tensor,
    values: torch.Tensor,
    page_size: int,
    page_stride: int,
    row_offset: int,
    fusion_mode: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.empty_like(raw), *_fake_metadata(
        table, starts, positions, minimum, page_size, page_stride, row_offset, False
    )


def _fake_prepare_publish_swa_banked(
    raw: torch.Tensor,
    high: torch.Tensor,
    table: torch.Tensor,
    starts: torch.Tensor,
    positions: torch.Tensor,
    minimum: torch.Tensor,
    values: torch.Tensor,
    page_size: int,
    page_stride: int,
    row_offset: int,
    fusion_mode: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(raw),
        torch.empty_like(high),
        *_fake_metadata(
            table, starts, positions, minimum, page_size, page_stride, row_offset, False
        ),
    )


def _derive_op_specs(
    function: Callable[..., Any],
) -> tuple[tuple[P | None, ...], P | tuple[P, ...]]:
    """Derive ``pallas.jax_op`` input and output specs from ``function``'s annotations.

    Bridge contract:
    - Leading array/tensor parameters (including optional ``None`` high-bank
      leaves and ``list[jax.Array]`` table sequences) map to replicated ``P()``
      specs.
    - Trailing scalar parameters (``int``, ``float``, ``bool``, ``str``) are
      static compile-time arguments closed over outside ``jax.shard_map`` and
      map to ``None`` in ``input_partition_specs``.
    """
    sig = inspect.signature(function)
    hints = get_type_hints(function)
    in_specs: list[P | None] = []
    seen_static = False
    for name in sig.parameters:
        annotation = hints.get(name)
        if annotation is None:
            raise TypeError(f"{function.__name__}.{name} must be type-annotated")
        if annotation in _STATIC_SCALAR_TYPES:
            seen_static = True
            in_specs.append(None)
        else:
            if seen_static:
                raise TypeError(
                    f"{function.__name__}: tensor parameter {name!r} must precede "
                    "static scalar parameters"
                )
            in_specs.append(P())
    return_hint = hints.get("return")
    if return_hint is jax.Array:
        out_specs: P | tuple[P, ...] = P()
    elif get_origin(return_hint) is tuple:
        out_specs = (P(),) * len(get_args(return_hint))
    else:
        raise TypeError(
            f"{function.__name__} return annotation must be jax.Array or "
            f"tuple[jax.Array, ...], got {return_hint!r}"
        )
    return tuple(in_specs), out_specs


def _run_sharded(
    mesh: Mesh,
    out_specs: P | tuple[P, ...],
    function: Callable[..., Any],
    tensor_args: tuple[Any, ...],
) -> Any:
    """Run ``function`` inside ``jax.shard_map`` with replicated ``P()`` specs.

    Optional high-bank operands stay as ``None`` leaves in ``tensor_args`` with
    replicated ``P()`` specs, while trailing scalars are closed over outside
    ``shard_map`` so JAX treats them as static compile-time constants.
    """
    return jax.shard_map(
        function,
        mesh=mesh,
        in_specs=(P(),) * len(tensor_args),
        out_specs=out_specs,
        check_vma=False,
    )(*tensor_args)


def _build_sharded_op_wrappers(
    mesh: Mesh,
) -> tuple[tuple[str, Callable[..., Any], tuple[int, ...], Callable[..., Any]], ...]:
    """Build explicit typed ``pallas.jax_op`` wrappers bound to ``mesh``."""

    def metadata_op(
        table: jax.Array,
        starts: jax.Array,
        positions: jax.Array,
        minimum: jax.Array,
        page_size: int,
        page_stride: int,
        row_offset: int,
        non_causal: bool,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return _run_sharded(
            mesh,
            (P(), P(), P()),
            lambda t, st, pos, mn: _metadata(
                t, st, pos, mn, page_size, page_stride, row_offset, non_causal
            ),
            (table, starts, positions, minimum),
        )

    def metadata_tables_op(
        tables: list[jax.Array],
        starts: jax.Array,
        positions: jax.Array,
        minimum: jax.Array,
        page_size: int,
        page_stride: int,
        row_offset: int,
        non_causal: bool,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return _run_sharded(
            mesh,
            (P(), P(), P()),
            lambda ts, st, pos, mn: _metadata_tables(
                ts, st, pos, mn, page_size, page_stride, row_offset, non_causal
            ),
            (tables, starts, positions, minimum),
        )

    def prepare_publish_swa_op(
        raw: jax.Array,
        table: jax.Array,
        starts: jax.Array,
        positions: jax.Array,
        minimum: jax.Array,
        values: jax.Array,
        page_size: int,
        page_stride: int,
        row_offset: int,
        fusion_mode: str = "auto",
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        def body(r, t, st, pos, mn, vals):
            meta, bnds, recs = _metadata(
                t, st, pos, mn, page_size, page_stride, row_offset, False
            )
            owner = write_swa_word_pool(
                r,
                recs,
                vals,
                page_size=page_size,
                adjacent=True,
                fusion_mode=fusion_mode,
            )
            assert not isinstance(owner, tuple)
            return owner, meta, bnds, recs

        return _run_sharded(
            mesh,
            (P(), P(), P(), P()),
            body,
            (raw, table, starts, positions, minimum, values),
        )

    def prepare_publish_swa_banked_op(
        raw: jax.Array,
        high: jax.Array,
        table: jax.Array,
        starts: jax.Array,
        positions: jax.Array,
        minimum: jax.Array,
        values: jax.Array,
        page_size: int,
        page_stride: int,
        row_offset: int,
        fusion_mode: str = "auto",
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        def body(r, h, t, st, pos, mn, vals):
            meta, bnds, recs = _metadata(
                t, st, pos, mn, page_size, page_stride, row_offset, False
            )
            owner = write_swa_word_pool(
                (r, h),
                recs,
                vals,
                page_size=page_size,
                adjacent=True,
                fusion_mode=fusion_mode,
            )
            assert isinstance(owner, tuple)
            return owner[0], owner[1], meta, bnds, recs

        return _run_sharded(
            mesh,
            (P(), P(), P(), P(), P()),
            body,
            (raw, high, table, starts, positions, minimum, values),
        )

    def publish_main_op(
        raw: jax.Array,
        scales: jax.Array,
        records: jax.Array,
        words: jax.Array,
        word_scales: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        def body(r, s, recs, w, ws):
            out_w, out_s = publish_csa2_kv(r, s, recs, w, ws)
            assert not isinstance(out_w, tuple) and not isinstance(out_s, tuple)
            return out_w, out_s

        return _run_sharded(
            mesh, (P(), P()), body, (raw, scales, records, words, word_scales)
        )

    def publish_main_banked_op(
        raw: jax.Array,
        high: jax.Array,
        scales: jax.Array,
        high_scales: jax.Array,
        records: jax.Array,
        words: jax.Array,
        word_scales: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        def body(r, h, s, hs, recs, w, ws):
            banks, sc = publish_csa2_kv((r, h), (s, hs), recs, w, ws)
            assert isinstance(banks, tuple) and isinstance(sc, tuple)
            return banks[0], banks[1], sc[0], sc[1]

        return _run_sharded(
            mesh,
            (P(), P(), P(), P()),
            body,
            (raw, high, scales, high_scales, records, words, word_scales),
        )

    def publish_swa_op(
        raw: jax.Array,
        records: jax.Array,
        values: jax.Array,
        page_size: int,
        shift: int,
        adjacent: bool,
        fusion_mode: str = "auto",
    ) -> jax.Array:
        def body(r, recs, vals):
            out = write_swa_word_pool(
                r,
                recs,
                vals,
                page_size=page_size,
                shift=shift,
                adjacent=adjacent,
                fusion_mode=fusion_mode,
            )
            assert not isinstance(out, tuple)
            return out

        return _run_sharded(mesh, P(), body, (raw, records, values))

    def publish_swa_banked_op(
        raw: jax.Array,
        high: jax.Array,
        records: jax.Array,
        values: jax.Array,
        page_size: int,
        shift: int,
        adjacent: bool,
        fusion_mode: str = "auto",
    ) -> tuple[jax.Array, jax.Array]:
        def body(r, h, recs, vals):
            out = write_swa_word_pool(
                (r, h),
                recs,
                vals,
                page_size=page_size,
                shift=shift,
                adjacent=adjacent,
                fusion_mode=fusion_mode,
            )
            assert isinstance(out, tuple)
            return out

        return _run_sharded(mesh, (P(), P()), body, (raw, high, records, values))

    def attend_op(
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
        def body(q_, w_, sc_, r_, h_, st_, pos_, sk_, rp_, meta_, bnds_, cnt_):
            out = csa2(
                q_,
                w_,
                sc_,
                swa_word_pages(r_ if h_ is None else (r_, h_), page_size),
                st_,
                pos_,
                sk_.astype(jnp.float32),
                _inverse_rope(rp_),
                swa_metadata=meta_,
                swa_bounds=bnds_ if non_causal else None,
                main_lengths=cnt_,
                compress_ratio=ratio,
                scale=scale,
                bq=bq,
            )
            assert not isinstance(out, tuple)
            return out

        return _run_sharded(
            mesh,
            P(),
            body,
            (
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
            ),
        )

    def attend_swa_op(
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
        def body(q_, r_, h_, st_, pos_, sk_, rp_, meta_, bnds_):
            out = csa2(
                q_,
                None,
                None,
                swa_word_pages(r_ if h_ is None else (r_, h_), page_size),
                st_,
                pos_,
                sk_.astype(jnp.float32),
                _inverse_rope(rp_),
                swa_metadata=meta_,
                swa_bounds=bnds_ if non_causal else None,
                scale=scale,
                bq=bq,
            )
            assert not isinstance(out, tuple)
            return out

        return _run_sharded(
            mesh,
            P(),
            body,
            (q, raw, high, starts, positions, sink, rope_rows, metadata, bounds),
        )

    def gather_attend_op(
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
        fusion_mode: str = "auto",
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        def body(
            q_,
            r_,
            h_,
            sc_,
            hsc_,
            sel_,
            pg_,
            mst_,
            sw_,
            swh_,
            st_,
            pos_,
            sk_,
            rp_,
            meta_,
            bnds_,
        ):
            recs, cnts = prepare_main_records(
                sel_,
                pg_,
                mst_,
                page_size=main_page_size,
                fusion_mode=fusion_mode,
            )
            out, w, out_sc = csa2_pipeline(
                q_,
                r_ if h_ is None else (r_, h_),
                sc_ if hsc_ is None else (sc_, hsc_),
                recs,
                swa_word_pages(sw_ if swh_ is None else (sw_, swh_), swa_page_size),
                st_,
                pos_,
                sk_.astype(jnp.float32),
                _inverse_rope(rp_),
                meta_,
                bnds_ if non_causal else None,
                cnts,
                chunk_size=csa2_gather_chunk_size(q_.shape[0]),
                bq=bq,
                scale=scale,
                compress_ratio=ratio,
            )
            return out, w, out_sc, cnts

        return _run_sharded(
            mesh,
            (P(), P(), P(), P()),
            body,
            (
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
            ),
        )

    return (
        ("metadata", metadata_op, (), _fake_metadata),
        ("metadata_tables", metadata_tables_op, (), _fake_metadata_tables),
        (
            "prepare_publish_swa",
            prepare_publish_swa_op,
            (0,),
            _fake_prepare_publish_swa,
        ),
        (
            "prepare_publish_swa_banked",
            prepare_publish_swa_banked_op,
            (0, 1),
            _fake_prepare_publish_swa_banked,
        ),
        ("publish_main", publish_main_op, (0, 1), _fake_publish_main),
        (
            "publish_main_banked",
            publish_main_banked_op,
            (0, 1, 2, 3),
            _fake_publish_main_banked,
        ),
        ("publish_swa", publish_swa_op, (0,), _fake_publish_swa),
        ("publish_swa_banked", publish_swa_banked_op, (0, 1), _fake_publish_swa_banked),
        ("attend", attend_op, (), _fake_attend),
        ("attend_swa", attend_swa_op, (), _fake_attend_swa),
        ("gather_attend", gather_attend_op, (), _fake_gather_attend),
    )


def _mesh_suffix(op_mesh: Mesh | None) -> str:
    if op_mesh is None:
        return ""
    return "_mesh_" + "_".join(f"{name}{size}" for name, size in op_mesh.shape.items())


def initialize_csa2_ops() -> None:
    """Build and cache ``pallas::deepseek_v41_csa2_*`` custom ops for the active mesh.

    Must be called outside ``torch.compile`` tracing (for example at model or
    layer initialization) while ``VllmModelWrapperContext`` is active, before
    any compiled forward invokes the helper functions in this module.
    """
    from torch_tpu._internal import pallas

    from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
        get_pallas_op_mesh,
        get_vllm_model_wrapper_context,
    )

    mesh = get_vllm_model_wrapper_context().mesh
    op_mesh = get_pallas_op_mesh()
    suffix = _mesh_suffix(op_mesh)
    cached = _ops_by_mesh.get(suffix)
    if cached is not None:
        _ops.clear()
        _ops.update(cached)
        return

    built: dict[str, Any] = {}
    for name, wrapper, donated, fake in _build_sharded_op_wrappers(mesh):
        in_specs, _ = _derive_op_specs(wrapper)
        op = pallas.jax_op(
            f"pallas::deepseek_v41_csa2_{name}{suffix}",
            wrapper,
            # Carry ownership through the Torch boundary as well as the inner
            # JAX kernel; otherwise publication can copy the entire KV pool.
            donate_argnums=donated,
            mesh=op_mesh,
            input_partition_specs=cast(Any, in_specs) if op_mesh is not None else None,
        )
        op.register_fake(fake)
        built[name] = op
    _ops_by_mesh[suffix] = built
    _ops.clear()
    _ops.update(built)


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
    *,
    fusion_mode: str | prep.FusionMode = prep.FusionMode.AUTO,
) -> None:
    """Publish ``values`` at ``records + shift`` (see ``write_swa_word_pool``)."""
    mode = _fusion_mode_str(fusion_mode)
    if cache.raw_hi is None:
        cache.raw.copy_(
            _ops["publish_swa"](
                cache.raw,
                records.int(),
                values,
                cache.shape[1],
                shift,
                adjacent,
                mode,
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
            mode,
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
    fusion_mode: str | prep.FusionMode = prep.FusionMode.AUTO,
) -> torch.Tensor:
    if not q.shape[0]:
        return q
    bq = _DECODE_VERIFY_BQ if q.shape[0] <= _DECODE_VERIFY_MAX_TOKENS else _PREFILL_BQ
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
        if main.row_offset != 0:
            raise ValueError(
                f"pages=None expects physical record IDs with main.row_offset == 0, "
                f"got {main.row_offset}"
            )
        # Already physical records: a single synthetic sequence preserves IDs.
        page_size = (
            math.gcd(main.raw.shape[0], main.raw_hi.shape[0])
            if main.raw_hi is not None
            else main.raw.shape[0]
        )
        pages = torch.arange(
            main.total_rows // page_size, dtype=torch.int32, device=records.device
        )[None, :]
        main_starts = torch.stack((torch.zeros_like(starts[0]), starts[-1]))
    else:
        page_size = main.shape[1]
        if main.page_stride != page_size or main.row_offset != 0:
            if main.page_stride % page_size or main.row_offset % page_size:
                raise ValueError(
                    f"main cache page_stride ({main.page_stride}) and row_offset "
                    f"({main.row_offset}) must be multiples of page_size ({page_size})"
                )
            pages = pages * (main.page_stride // page_size) + (
                main.row_offset // page_size
            )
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
            _fusion_mode_str(fusion_mode),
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
    tables: Sequence[torch.Tensor],
    starts: torch.Tensor,
    positions: torch.Tensor,
    minimum: torch.Tensor,
    cache: PagedCacheView,
    non_causal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``prepare_swa`` for G ``[R, W]`` tables in one compiled program.

    Returns ``[G, ...]`` metadata and records, with the table-independent
    bounds shared across tables, honoring ``cache.row_offset``.
    """
    if not tables:
        raise ValueError("prepare_swa_tables requires at least one block table")
    return _ops["metadata_tables"](
        [table.int() for table in tables],
        starts.int(),
        positions.int(),
        minimum.int(),
        cache.shape[1],
        cache.page_stride,
        cache.row_offset,
        non_causal,
    )


def prepare_publish_swa(
    table: torch.Tensor,
    starts: torch.Tensor,
    positions: torch.Tensor,
    minimum: torch.Tensor,
    cache: PagedCacheView,
    values: torch.Tensor,
    *,
    fusion_mode: str | prep.FusionMode = prep.FusionMode.AUTO,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build causal SWA metadata and publish with ``adjacent=True``.

    Builds causal metadata (``non_causal=False``) and publishes into the
    shared word pool in one custom-op call.
    """
    args = (
        table.int(),
        starts.int(),
        positions.int(),
        minimum.int(),
        values,
        cache.shape[1],
        cache.page_stride,
        cache.row_offset,
        _fusion_mode_str(fusion_mode),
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


__all__ = [
    "GatheredKVCache",
    "PagedCacheView",
    "attention",
    "initialize_csa2_ops",
    "prepare_publish_swa",
    "prepare_swa",
    "prepare_swa_tables",
    "publish_main",
    "publish_swa",
    "reuse_gathered_kv",
]
