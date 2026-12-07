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
"""GLM DCP fold: a DCP{S} producer feeding a DCP{S/g} decode at one interleave.

Both legs run the same page (P tokens a rank-page) and interleave (I). Under
the DCP rule (``kernels/mla/kv_cache_utils.py``) position p sits on DCP rank
``((p mod P*D) mod D*I) div I`` of a D-rank engine. Write a source position as
``p = S*P*j + S*I*m + I*r + i`` (source rank r, page j, chunk m < P/I, i < I)
and let ``g = S/D``, ``MM = P/(I*g)``. Then, on the destination:

* DCP rank ``r mod D``;
* virtual page ``g*j + m div MM``;
* slot ``I*(g*(m mod MM) + r div D) + i``.

So source rank ``r = d + D*q`` ships its page j whole to destination group j
(virtual pages ``g*j .. g*j + g - 1`` of shard d), where it lands in landing
block q. Destination page ``g*j + h`` then takes, at slot ``I*(g*k + q) + i``,
landing block q's slot ``I*(MM*h + k) + i``: one permutation of the token axis
of a group's g landing blocks, the same for every cache form. A token-major
page (nope rows, packed rope rows, a HEAD_ALONG_SUBLANE indexer page) is
``[P, bytes]`` when flattened; a SEQ_ALONG_LANE indexer page is ``[bytes, P]``.

This module holds the deviceless parts (geometry, the per-load plan, a numpy
reference fold) and the device fold, built lazily from JAX and Pallas.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Sequence
from typing import Any

import numpy as np

# A dropped output: the fold writes no target block for that page.
NO_TARGET = -1

TOKEN_MAJOR = "token_major"
TOKEN_MINOR = "token_minor"


@dataclasses.dataclass(frozen=True)
class FoldGeometry:
    """Fold ratio, page and interleave shared by both legs."""

    fold: int
    page_tokens: int
    interleave: int

    def __post_init__(self) -> None:
        if self.fold < 2:
            raise ValueError(f"fold must be at least 2, got {self.fold}")
        if self.page_tokens <= 0 or self.interleave <= 0:
            raise ValueError(
                f"page_tokens ({self.page_tokens}) and interleave "
                f"({self.interleave}) must be positive"
            )
        if self.page_tokens % self.interleave:
            raise ValueError(
                f"interleave {self.interleave} must divide page {self.page_tokens}"
            )
        if self.chunks_per_page % self.fold:
            raise ValueError(
                f"fold {self.fold} must divide the {self.chunks_per_page} "
                "interleave chunks of a page"
            )

    @property
    def chunks_per_page(self) -> int:
        return self.page_tokens // self.interleave

    @property
    def chunk_run(self) -> int:
        """Chunks of one landing block that one destination page takes (MM)."""
        return self.chunks_per_page // self.fold


def dcp_owner(pos: int, *, dcp: int, page_tokens: int, interleave: int):
    """(rank, virtual page, slot) of position ``pos`` under the DCP cache rule."""
    virtual_page_size = page_tokens * dcp
    cycle = dcp * interleave
    offset = pos % virtual_page_size
    return (
        (offset % cycle) // interleave,
        pos // virtual_page_size,
        (offset // cycle) * interleave + offset % interleave,
    )


def fold_destination(
    geom: FoldGeometry, *, dst_dcp: int, src_rank: int, src_page: int, src_slot: int
) -> tuple[int, int, int]:
    """(destination DCP rank, virtual page, slot) of a source rank-page slot."""
    interleave = geom.interleave
    chunk, i = divmod(src_slot, interleave)
    q = src_rank // dst_dcp
    return (
        src_rank % dst_dcp,
        geom.fold * src_page + chunk // geom.chunk_run,
        interleave * (geom.fold * (chunk % geom.chunk_run) + q) + i,
    )


@functools.cache
def fold_token_order(geom: FoldGeometry) -> np.ndarray:
    """For a group's g output pages, the flat landing token each slot takes.

    Entry ``[h, t]`` is ``q * P + s``: destination page h's slot t holds
    landing block q's slot s.
    """
    g, mm, interleave = geom.fold, geom.chunk_run, geom.interleave
    order = np.empty((g, geom.page_tokens), dtype=np.int64)
    for h in range(g):
        for k in range(mm):
            for q in range(g):
                for i in range(interleave):
                    slot = interleave * (g * k + q) + i
                    src = interleave * (mm * h + k) + i
                    order[h, slot] = q * geom.page_tokens + src
    return order


def fold_pages_reference(
    pages: np.ndarray, kind: str, geom: FoldGeometry
) -> np.ndarray:
    """Numpy fold of ``[N, *page]`` landing pages, N a multiple of g."""
    n = pages.shape[0]
    if n % geom.fold:
        raise ValueError(f"{n} pages are not whole groups of {geom.fold}")
    groups = n // geom.fold
    order = fold_token_order(geom).reshape(-1)
    page_shape = pages.shape[1:]
    if kind == TOKEN_MAJOR:
        tokens = pages.reshape(groups, geom.fold * geom.page_tokens, -1)
        out = tokens[:, order, :]
    elif kind == TOKEN_MINOR:
        rows = pages.reshape(groups, geom.fold, -1, geom.page_tokens)
        rows = rows.transpose(0, 2, 1, 3).reshape(
            groups, -1, geom.fold * geom.page_tokens
        )
        out = rows[:, :, order]
        out = out.reshape(groups, -1, geom.fold, geom.page_tokens).transpose(0, 2, 1, 3)
    else:
        raise ValueError(f"unknown page kind {kind!r}")
    return np.ascontiguousarray(out).reshape(n, *page_shape)


def page_kind(shape: Sequence[int], page_tokens: int, *, seq_along_lane: bool) -> str:
    """The token axis of one cache tensor ``[blocks, *page]``."""
    page = tuple(int(dim) for dim in shape[1:])
    numel = int(np.prod(page))
    if numel % page_tokens:
        raise ValueError(f"page {page} does not hold {page_tokens} tokens")
    if seq_along_lane:
        if page[-1] != page_tokens:
            raise ValueError(
                f"SEQ_ALONG_LANE page {page} must end in {page_tokens} tokens"
            )
        return TOKEN_MINOR
    # Token-major forms: nope [P, ...], packed rope [P / tpr, words],
    # HEAD_ALONG_SUBLANE and TensorCore rope [P / packing, packing, width].
    # Each leading row holds whole tokens in order, so a flat [P, -1] view is
    # the token axis (the writers' own `reshape(pages, P, -1)`).
    if page_tokens % page[0]:
        raise ValueError(f"page {page} has no token-major row axis for {page_tokens}")
    return TOKEN_MAJOR


# ---------------------------------------------------------------------------
# The per-load plan (scheduler side).
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class FoldGroup:
    """One group: where its g source pages land and which pages it writes."""

    land: tuple[int, ...]
    out: tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class FoldLoadPlan:
    """The destination side of one folded load.

    ``landing_block_ids`` is the transfer's destination block list: one block
    per destination ordinal from ``wire_skip_pages`` up to ``g * groups``.
    Ordinals below ``prefix_pages`` (held by the local prefix) and at or past
    the request's own pages land in scratch blocks; the fold reads them and
    writes only the request's suffix pages.

    Under the lane wire (``glm_dcp_fold_lanes``) the list holds one block a
    group from group ``wire_skip_pages / g``, the group's ``land[0]``: the
    block of its first page when that page is a target, else the one scratch
    block (only in the head group). The other entries of ``land`` are
    ``NO_TARGET``.
    """

    fold: int
    prefix_pages: int
    wire_skip_pages: int
    landing_block_ids: tuple[int, ...]
    groups: tuple[FoldGroup, ...]
    scratch_block_ids: tuple[int, ...]

    @property
    def target_block_ids(self) -> tuple[int, ...]:
        return tuple(b for group in self.groups for b in group.out if b != NO_TARGET)


def fold_scratch_counts(
    *,
    fold: int,
    num_tokens: int,
    dst_page_tokens: int,
    prefix_pages: int,
    lane_wire: bool = False,
) -> tuple[int, int]:
    """(head, tail) scratch blocks a load needs. Under the lane wire a group
    lands in one block, which is scratch only when the head group's first
    page is a prefix page."""
    expected = -(-num_tokens // dst_page_tokens)
    groups = -(-expected // fold)
    if not 0 <= prefix_pages < expected:
        raise ValueError(
            f"prefix_pages {prefix_pages} outside the request's {expected} pages"
        )
    if lane_wire:
        return int(prefix_pages % fold > 0), 0
    return prefix_pages % fold, fold * groups - expected


def fold_landed_pages(
    *,
    fold: int,
    num_tokens: int,
    dst_page_tokens: int,
    prefix_pages: int,
    lane_wire: bool = False,
) -> int:
    """Counts the pages a load lands on each receiving rank, scratch included,
    one staging slot each: the length of plan_fold_load's landing_block_ids."""
    expected = -(-num_tokens // dst_page_tokens)
    groups = -(-expected // fold) - prefix_pages // fold
    return groups if lane_wire else fold * groups


def plan_fold_load(
    *,
    fold: int,
    num_tokens: int,
    dst_page_tokens: int,
    request_block_ids: Sequence[int],
    prefix_pages: int,
    scratch_block_ids: Sequence[int],
    lane_wire: bool = False,
) -> FoldLoadPlan:
    """Plans one load over the request's block table and leased scratch.

    ``request_block_ids`` is the whole table, prefix pages included;
    ``dst_page_tokens`` is the destination scheduler block (page * DCP).
    ``lane_wire`` plans one landing block a group (``FoldLoadPlan``).
    """
    expected = -(-num_tokens // dst_page_tokens)
    if len(request_block_ids) != expected:
        raise ValueError(
            f"the table has {len(request_block_ids)} blocks, the load needs {expected}"
        )
    head, tail = fold_scratch_counts(
        fold=fold,
        num_tokens=num_tokens,
        dst_page_tokens=dst_page_tokens,
        prefix_pages=prefix_pages,
        lane_wire=lane_wire,
    )
    if len(scratch_block_ids) != head + tail:
        raise ValueError(
            f"the load needs {head + tail} scratch blocks, got {len(scratch_block_ids)}"
        )
    table = [int(b) for b in request_block_ids]
    scratch = [int(b) for b in scratch_block_ids]
    if len(set(table)) != len(table) or set(table) & set(scratch):
        raise ValueError("block ids must be distinct across the table and scratch")
    if len(set(scratch)) != len(scratch):
        raise ValueError("scratch block ids must be distinct")
    groups = -(-expected // fold)
    wire_skip = fold * (prefix_pages // fold)
    head_scratch, tail_scratch = scratch[:head], scratch[head:]

    def landing(ordinal: int) -> int:
        if ordinal < prefix_pages:
            return head_scratch[ordinal - wire_skip]
        if ordinal < expected:
            return table[ordinal]
        return tail_scratch[ordinal - expected]

    if lane_wire:
        # land[0] of a group, its first page's block when that page is a
        # target (fold * group < expected always holds), else head scratch.
        def landing_of(group: int) -> tuple[int, ...]:
            base = fold * group
            first = table[base] if base >= prefix_pages else head_scratch[0]
            return (first,) + (NO_TARGET,) * (fold - 1)

    else:

        def landing_of(group: int) -> tuple[int, ...]:
            return tuple(landing(fold * group + q) for q in range(fold))

    planned = []
    for group in range(wire_skip // fold, groups):
        base = fold * group
        land = landing_of(group)
        out = tuple(
            table[base + h] if prefix_pages <= base + h < expected else NO_TARGET
            for h in range(fold)
        )
        planned.append(FoldGroup(land=land, out=out))
    if lane_wire:
        landing_ids = tuple(group.land[0] for group in planned)
    else:
        landing_ids = tuple(landing(o) for o in range(wire_skip, fold * groups))
    plan = FoldLoadPlan(
        fold=fold,
        prefix_pages=prefix_pages,
        wire_skip_pages=wire_skip,
        landing_block_ids=landing_ids,
        groups=tuple(planned),
        scratch_block_ids=tuple(scratch),
    )
    prefix = set(table[:prefix_pages])
    writes = plan.target_block_ids
    # A block valid before the load is never written, and every page the
    # load must produce is written exactly once.
    assert not prefix.intersection(writes), "fold writes a prefix block"
    assert sorted(writes) == sorted(table[prefix_pages:]), "fold target set"
    return plan


# ---------------------------------------------------------------------------
# The device fold (worker side).
# ---------------------------------------------------------------------------

# Groups a fold program takes; a load batch is cut and padded to these.
# Measured on tpu7x over GLM-5.2's 180 pools (one-chip device check): a fold
# of 16 groups takes 13.7 ms on the device and one of 64 takes 224 ms, so a
# larger batch runs as several programs of 16.
FOLD_GROUP_BUCKETS: tuple[int, ...] = (1, 4, 16)


def fold_group_bucket(num_groups: int) -> int:
    for bucket in FOLD_GROUP_BUCKETS:
        if num_groups <= bucket:
            return bucket
    raise ValueError(f"{num_groups} groups exceed the largest fold bucket")


@dataclasses.dataclass(frozen=True)
class FoldBatch:
    """Scalar inputs of one fold program over ``groups`` padded groups.

    ``land`` holds ``g * groups`` landing block ids (padding reads block 0);
    the scatter writes staging page ``src[i]`` to block ``dst[i]`` for
    ``i < num_writes``.
    """

    groups: int
    num_land: int
    land: np.ndarray
    num_writes: int
    src: np.ndarray
    dst: np.ndarray


def build_fold_batches(fold: int, groups: Sequence[FoldGroup]) -> list[FoldBatch]:
    """Cuts a pass's groups into bucketed programs."""
    batches: list[FoldBatch] = []
    largest = FOLD_GROUP_BUCKETS[-1]
    for start in range(0, len(groups), largest):
        chunk = list(groups[start : start + largest])
        bucket = fold_group_bucket(len(chunk))
        land = np.zeros(fold * bucket, dtype=np.int32)
        src = np.zeros(fold * bucket, dtype=np.int32)
        dst = np.zeros(fold * bucket, dtype=np.int32)
        writes = 0
        for index, group in enumerate(chunk):
            if len(group.land) != fold or len(group.out) != fold:
                raise ValueError(f"group {group} is not {fold} wide")
            if min(group.land) < 0:
                raise ValueError(f"group {group} has no landing block for a slot")
            land[fold * index : fold * (index + 1)] = group.land
            for h, block in enumerate(group.out):
                if block == NO_TARGET:
                    continue
                src[writes] = fold * index + h
                dst[writes] = block
                writes += 1
        batches.append(
            FoldBatch(
                groups=bucket,
                num_land=fold * len(chunk),
                land=land,
                num_writes=writes,
                src=src,
                dst=dst,
            )
        )
    return batches


def fold_pages_jax(staging: Any, kind: str, geom: FoldGeometry) -> Any:
    """The fold of ``[g * G, *page]`` staging pages as one XLA permutation."""
    g, mm, interleave, page = (
        geom.fold,
        geom.chunk_run,
        geom.interleave,
        geom.page_tokens,
    )
    n = staging.shape[0]
    groups = n // g
    page_shape = staging.shape[1:]
    if kind == TOKEN_MAJOR:
        # (G, q, h, k, i, bytes) -> (G, h, k, q, i, bytes)
        x = staging.reshape(groups, g, g, mm, interleave, -1)
        y = x.transpose(0, 2, 3, 1, 4, 5)
    elif kind == TOKEN_MINOR:
        # (G, q, bytes, h, k, i) -> (G, h, bytes, k, q, i)
        x = staging.reshape(groups, g, -1, g, mm, interleave)
        y = x.transpose(0, 3, 2, 4, 1, 5)
    else:
        raise ValueError(f"unknown page kind {kind!r}")
    del page
    return y.reshape(n, *page_shape)


def _copy_rows_body(num_ref, src_rows_ref, dst_rows_ref, src_ref, dst_ref):
    """``dst[dst_rows[i]] = src[src_rows[i]]`` for ``i < num``, one DMA a row."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    def body(sem):
        @pl.loop(0, num_ref[0])
        def _start(i):
            pltpu.make_async_copy(
                src_ref.at[pl.ds(src_rows_ref[i], 1)],
                dst_ref.at[pl.ds(dst_rows_ref[i], 1)],
                sem,
            ).start()

        @pl.loop(0, num_ref[0])
        def _wait(i):
            pltpu.make_async_copy(
                src_ref.at[pl.ds(src_rows_ref[i], 1)],
                dst_ref.at[pl.ds(dst_rows_ref[i], 1)],
                sem,
            ).wait()

    pl.run_scoped(body, pltpu.SemaphoreType.DMA)


def _interpret_params(interpret: bool):
    if not interpret:
        return False
    from jax.experimental.pallas import tpu as pltpu

    return pltpu.InterpretParams()


def gather_rows(pool, num, src_rows, dst_rows, num_out: int, *, interpret=False):
    """A fresh ``[num_out, *page]`` array, ``out[dst_rows[i]] = pool[src_rows[i]]``."""
    import jax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    return pl.pallas_call(
        _copy_rows_body,
        out_shape=jax.ShapeDtypeStruct((num_out, *pool.shape[1:]), pool.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(1,),
            in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
            out_specs=pl.BlockSpec(memory_space=pl.ANY),
        ),
        interpret=_interpret_params(interpret),
        name="glm_dcp_fold_gather",
    )(num, src_rows, dst_rows, pool)


def scatter_rows_into(src, pool, num, src_rows, dst_rows, *, interpret=False):
    """``pool`` with ``pool[dst_rows[i]] = src[src_rows[i]]``; ``pool`` is aliased."""
    import jax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    def body(num_ref, src_rows_ref, dst_rows_ref, src_ref, pool_in_ref, pool_out_ref):
        del pool_in_ref
        _copy_rows_body(num_ref, src_rows_ref, dst_rows_ref, src_ref, pool_out_ref)

    return pl.pallas_call(
        body,
        out_shape=jax.ShapeDtypeStruct(pool.shape, pool.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(1,),
            in_specs=[
                pl.BlockSpec(memory_space=pl.ANY),
                pl.BlockSpec(memory_space=pl.ANY),
            ],
            out_specs=pl.BlockSpec(memory_space=pl.ANY),
        ),
        input_output_aliases={4: 0},
        interpret=_interpret_params(interpret),
        name="glm_dcp_fold_scatter",
    )(num, src_rows, dst_rows, src, pool)


def fold_pool_jax(
    pool,
    num_land,
    land,
    iota,
    num_writes,
    src,
    dst,
    *,
    kind: str,
    geom: FoldGeometry,
    interpret: bool = False,
):
    """Folds one pool in place: gather the landing pages, permute, write the targets.

    Every landing page is read into fresh staging before any target is
    written, so a group that lands in its own target blocks folds in place.
    """
    staging = gather_rows(
        pool, num_land, land, iota, land.shape[0], interpret=interpret
    )
    folded = fold_pages_jax(staging, kind, geom)
    return scatter_rows_into(folded, pool, num_writes, src, dst, interpret=interpret)


# ---------------------------------------------------------------------------
# torch_tpu wrapper.
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class PoolForm:
    """What a fold program depends on besides the bucket."""

    kind: str
    page_shape: tuple[int, ...]
    dtype: str

    @classmethod
    def of(cls, pool: Any, kind: str) -> PoolForm:
        return cls(
            kind=kind,
            page_shape=tuple(int(dim) for dim in pool.shape[1:]),
            dtype=str(pool.dtype).replace("torch.", ""),
        )


def _annotate_jax(fn: Any, names: Sequence[str], *, pair: bool = False) -> Any:
    """Gives a JAX function the real (not string) annotations jax_op reads."""
    import jax

    fn.__annotations__ = {name: jax.Array for name in names}
    fn.__annotations__["return"] = tuple[jax.Array, jax.Array] if pair else jax.Array
    return fn


# The fold programs share one code object, so Dynamo counts each bucket and
# each form list (the engine's pools, a test's) as a recompile of it.
_FOLD_RECOMPILE_LIMIT = 64


def _raise_recompile_limit() -> None:
    import torch._dynamo

    config = torch._dynamo.config
    if config.recompile_limit < _FOLD_RECOMPILE_LIMIT:
        config.recompile_limit = _FOLD_RECOMPILE_LIMIT


@functools.cache
def _pool_fold_op(form: PoolForm, geom: FoldGeometry):
    """The donating fold op of one pool form."""
    import torch
    from torch_tpu._internal import pallas

    def fn(pool, num_land, land, iota, num_writes, src, dst):
        new_pool = fold_pool_jax(
            pool, num_land, land, iota, num_writes, src, dst, kind=form.kind, geom=geom
        )
        return new_pool, num_land[0]

    _annotate_jax(
        fn, ("pool", "num_land", "land", "iota", "num_writes", "src", "dst"), pair=True
    )
    shape = "x".join(map(str, form.page_shape))
    op = pallas.jax_op(
        f"pallas::glm_dcp_fold_{form.kind}_{shape}_{form.dtype}",
        fn,
        donate_argnums=(0,),
    )

    def fake(pool, num_land, land, iota, num_writes, src, dst):
        del land, iota, num_writes, src, dst
        return torch.empty_like(pool), torch.empty(
            (), dtype=num_land.dtype, device=num_land.device
        )

    op.register_fake(fake)
    return op


# Batches one step table carries. A step with more batches uploads one table
# for every FOLD_TABLE_ROWS of them; the largest step of the c32 hour held 194
# groups, 13 batches.
FOLD_TABLE_ROWS = 16


def fold_row_width(fold: int) -> int:
    """Entries of a step-table row: two counts, then land, src and dst of the
    largest bucket."""
    return 2 + 3 * fold * FOLD_GROUP_BUCKETS[-1]


def pack_fold_table(fold: int, batches: Sequence[FoldBatch]) -> np.ndarray:
    """The load-dependent operands of up to ``FOLD_TABLE_ROWS`` batches as one
    ``[FOLD_TABLE_ROWS, fold_row_width(fold)]`` int32 array.

    Row i holds batch i as ``num_land, num_writes, land, src, dst``: ``src``
    and ``dst`` ``fold * batch.groups`` long, ``land`` as long (a block a
    page) or ``batch.groups`` long (a block a group, the lane wire's
    batches). The rest of a row and the unused rows are zero, so a padded
    program reads block 0 and writes nothing.
    """
    if len(batches) > FOLD_TABLE_ROWS:
        raise ValueError(
            f"{len(batches)} batches exceed a table of {FOLD_TABLE_ROWS} rows"
        )
    table = np.zeros((FOLD_TABLE_ROWS, fold_row_width(fold)), dtype=np.int32)
    for row, batch in zip(table, batches):
        n = fold * batch.groups
        lands = batch.land.shape[0]
        if batch.land.shape not in ((n,), (batch.groups,)) or not (
            batch.src.shape == batch.dst.shape == (n,)
        ):
            raise ValueError(f"batch lists do not fit {batch.groups} groups")
        row[0] = batch.num_land
        row[1] = batch.num_writes
        row[2 : 2 + lands] = batch.land
        row[2 + lands : 2 + lands + n] = batch.src
        row[2 + lands + n : 2 + lands + 2 * n] = batch.dst
    return table


def fold_row_operands(row: Any, iota: Any) -> tuple[Any, ...]:
    """A program's operands, in the fold op's order, from its flat table row
    and its bucket's ``iota``. The cuts are static for a bucket."""
    n = iota.shape[0]
    return (
        row[0:1],
        row[2 : 2 + n],
        iota,
        row[1:2],
        row[2 + n : 2 + 2 * n],
        row[2 + 2 * n : 2 + 3 * n],
    )


def select_fold_operands(table: Any, row: Any, iota: Any) -> tuple[Any, ...]:
    """Row ``row`` (a one-element int32 tensor) of a step table, cut into the
    fold op's operands. The fold program runs this inside its graph."""
    import torch

    return fold_row_operands(torch.index_select(table, 0, row).reshape(-1), iota)


@dataclasses.dataclass(frozen=True)
class FoldConstants:
    """The index operands that depend only on the bucket, kept on the device.

    ``iota[bucket]`` lists the staging rows the gather fills,
    ``0 .. fold * bucket - 1``; ``rows[i]`` holds ``i``, the step-table row
    the i-th program of an upload reads.
    """

    iota: dict[int, Any]
    rows: tuple[Any, ...]


@functools.cache
def fold_constants(fold: int, device: Any) -> FoldConstants:
    """Uploads the bucket-only operands once per process and device."""
    import torch

    def ints(values) -> Any:
        return torch.from_numpy(np.ascontiguousarray(values, dtype=np.int32)).to(device)

    return FoldConstants(
        iota={b: ints(np.arange(fold * b)) for b in FOLD_GROUP_BUCKETS},
        rows=tuple(ints([r]) for r in range(FOLD_TABLE_ROWS)),
    )


def upload_fold_table(fold: int, batches: Sequence[FoldBatch], device: Any) -> Any:
    """One host-to-device copy of up to ``FOLD_TABLE_ROWS`` batches'
    load-dependent operands."""
    import torch

    return torch.from_numpy(pack_fold_table(fold, batches)).to(device)


@functools.cache
def _fold_program(forms: tuple[PoolForm, ...], geom: FoldGeometry):
    """One compiled program folding every pool of a rank, for one form list.

    Each pool is donated to its op and written back with ``copy_`` inside the
    compiled graph, the pattern the cache writers use, so every pool keeps the
    HBM buffer Raiden registered. One dispatch for all pools: per-pool
    programs cost 8-15 ms of host dispatch over GLM-5.2's 180 pools.
    torch.compile specializes it per bucket (the length of ``iota``); the
    table and row shapes are the same for every bucket.
    """
    from vllm_torchtpu.compilation.decorators import tpu_compile

    ops = [_pool_fold_op(form, geom) for form in forms]
    _raise_recompile_limit()

    @tpu_compile
    def run(pools, table, row, iota):
        operands = select_fold_operands(table, row, iota)
        marker = None
        for pool, op in zip(pools, ops):
            new_pool, marker = op(pool, *operands)
            pool.copy_(new_pool)
        return marker

    return run


def fold_program(forms: Sequence[PoolForm], geom: FoldGeometry):
    """The compiled fold program over pools of these forms.

    Called as ``program(pools, table, consts.rows[i], consts.iota[bucket])``
    for the i-th batch of an uploaded table.
    """
    return _fold_program(tuple(forms), geom)


def run_fold_batches(
    pools: Sequence[Any],
    forms: Sequence[PoolForm],
    geom: FoldGeometry,
    batches: Sequence[FoldBatch],
) -> list[Any]:
    """Enqueues the batches' folds over every pool, one table upload for every
    ``FOLD_TABLE_ROWS`` batches; returns one marker a batch."""
    device = pools[0].device
    consts = fold_constants(geom.fold, device)
    program = fold_program(forms, geom)
    markers = []
    for start in range(0, len(batches), FOLD_TABLE_ROWS):
        chunk = batches[start : start + FOLD_TABLE_ROWS]
        table = upload_fold_table(geom.fold, chunk, device)
        for index, batch in enumerate(chunk):
            markers.append(
                program(
                    list(pools), table, consts.rows[index], consts.iota[batch.groups]
                )
            )
    return markers


def run_fold_batch(
    pools: Sequence[Any],
    forms: Sequence[PoolForm],
    geom: FoldGeometry,
    batch: FoldBatch,
) -> list[Any]:
    """Enqueues one batch's fold over every pool; returns its marker."""
    return run_fold_batches(pools, forms, geom, [batch])


def precompile_folds(
    pools: Sequence[Any], forms: Sequence[PoolForm], geom: FoldGeometry
) -> list[Any]:
    """Compiles the fold program at every bucket on quiescent pools.

    Each run reads and writes no rows, which leaves every block untouched.
    Returns one marker a bucket.
    """
    batches = []
    for bucket in FOLD_GROUP_BUCKETS:
        zeros = np.zeros(geom.fold * bucket, dtype=np.int32)
        batches.append(
            FoldBatch(
                groups=bucket,
                num_land=0,
                land=zeros,
                num_writes=0,
                src=zeros,
                dst=zeros,
            )
        )
    return run_fold_batches(pools, forms, geom, batches)


@functools.cache
def _digest_op(form: PoolForm, geom: FoldGeometry):
    """Adds one pool's chunk digests of the given blocks to a running total."""
    from torch_tpu._internal import pallas

    def fn(pool, blocks, total, weight):
        import jax.numpy as jnp

        page = jnp.take(pool, blocks, axis=0)
        return total + chunk_digest_part(page, form.kind, geom, weight[0])

    _annotate_jax(fn, ("pool", "blocks", "total", "weight"))
    shape = "x".join(map(str, form.page_shape))
    return pallas.jax_op(
        f"pallas::glm_dcp_fold_digest_{form.kind}_{shape}_{form.dtype}", fn
    )


# Blocks one digest call reads from every pool.
DIGEST_BLOCKS = 8


def chunk_digests(
    pools: Sequence[Any],
    forms: Sequence[PoolForm],
    geom: FoldGeometry,
    block_ids: Sequence[int],
) -> list[Any]:
    """Enqueues the chunk digests of ``block_ids`` over every pool; returns
    ``[DIGEST_BLOCKS, chunks_per_page]`` uint32 device tensors, the last
    padded with block 0."""
    import torch

    device = pools[0].device
    weights = [
        torch.tensor([2 * index + 1], dtype=torch.uint32).to(device)
        for index in range(len(pools))
    ]
    out = []
    ids = [int(b) for b in block_ids]
    for start in range(0, len(ids), DIGEST_BLOCKS):
        chunk = ids[start : start + DIGEST_BLOCKS]
        chunk = chunk + [0] * (DIGEST_BLOCKS - len(chunk))
        blocks = torch.tensor(chunk, dtype=torch.int32).to(device)
        total = torch.zeros(
            (DIGEST_BLOCKS, geom.chunks_per_page), dtype=torch.uint32, device=device
        )
        for pool, form, weight in zip(pools, forms, weights):
            total = _digest_op(form, geom)(pool, blocks, total, weight)
        out.append(total)
    return out


# ---------------------------------------------------------------------------
# Byte digests for the transfer check.
# ---------------------------------------------------------------------------


def chunk_digests_reference(
    pages: Sequence[np.ndarray], kinds: Sequence[str], geom: FoldGeometry
) -> np.ndarray:
    """Per interleave chunk of one block, a 32-bit digest over every pool.

    ``pages[p]`` is pool p's page (any dtype). Each token's bytes are summed
    with odd weights per byte position and per pool, so a chunk moved whole
    keeps its digest and a chunk from another slot, page or pool does not.
    """
    total = np.zeros(geom.chunks_per_page, dtype=np.uint64)
    for index, (page, kind) in enumerate(zip(pages, kinds)):
        raw = np.ascontiguousarray(page).view(np.uint8)
        if kind == TOKEN_MAJOR:
            tokens = raw.reshape(geom.page_tokens, -1)
        else:
            tokens = raw.reshape(-1, geom.page_tokens).T
        width = tokens.shape[1]
        weights = (
            2 * np.arange(width, dtype=np.uint64) + 1 + np.uint64(2 * index + 1) * 65537
        )
        per_token = (tokens.astype(np.uint64) * weights).sum(axis=1)
        chunks = per_token.reshape(geom.chunks_per_page, geom.interleave)
        mixed = chunks * (2 * np.arange(geom.interleave, dtype=np.uint64) + 3)
        total += mixed.sum(axis=1) * np.uint64(2 * index + 1)
    return (total & np.uint64(0xFFFFFFFF)).astype(np.uint32)


def chunk_digest_part(page: Any, kind: str, geom: FoldGeometry, weight: Any) -> Any:
    """One pool's term of the chunk digest for ``[B, *page]`` blocks (uint32),
    ``weight`` = 2 * pool index + 1 as in ``chunk_digests_reference``."""
    import jax
    import jax.numpy as jnp

    raw = (
        jax.lax.bitcast_convert_type(page, jnp.uint8)
        if page.dtype != jnp.uint8
        else page
    )
    blocks = raw.shape[0]
    if kind == TOKEN_MAJOR:
        tokens = raw.reshape(blocks, geom.page_tokens, -1)
    else:
        tokens = jnp.swapaxes(raw.reshape(blocks, -1, geom.page_tokens), 1, 2)
    width = tokens.shape[2]
    weight = jnp.asarray(weight, dtype=jnp.uint32)
    weights = 2 * jnp.arange(width, dtype=jnp.uint32) + 1 + weight * jnp.uint32(65537)
    per_token = (tokens.astype(jnp.uint32) * weights).sum(axis=2, dtype=jnp.uint32)
    chunks = per_token.reshape(blocks, geom.chunks_per_page, geom.interleave)
    mixed = chunks * (2 * jnp.arange(geom.interleave, dtype=jnp.uint32) + 3)
    return mixed.sum(axis=2, dtype=jnp.uint32) * weight


def chunk_digests_jax(pages: Sequence[Any], kinds: Sequence[str], geom: FoldGeometry):
    """``chunk_digests_reference`` for ``[B, *page]`` blocks, in uint32."""
    total = None
    for index, (page, kind) in enumerate(zip(pages, kinds)):
        part = chunk_digest_part(page, kind, geom, 2 * index + 1)
        total = part if total is None else total + part
    return total
