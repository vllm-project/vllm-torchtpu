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
"""Owner-gathered draft rows for partitioned offload with a drafter.

Under ``kv_rank_partitions = N`` a DSpark drafter's KV is tensor parallel
over every engine block: rank ``q`` holds its head / token share of owner
``p``'s local block ``j`` at ``base_q[j, p]`` of an owner-minor base
``[bpr, N, *page]`` (the model's view ``[N * bpr, *page]``, row ``j * N + p``).
A share's bytes depend on the block's token positions only, not on its
owner.

A worker process drives one Raiden ``KVCacheManager`` (a second one breaks
the first), so each rank registers exactly one store, ``T_p``, holding its
own requests' blocks. Each row of ``T_p`` is two arrays at the same row id:
the target staging row (`raiden_staging.StagingBuffer`) and the gathered
draft row of this module, ``N`` slots of ``slot_bytes``: slot ``q`` holds
rank ``q``'s share of the block (each draft array's page bytes back to back,
zero padded). So one key of ``T_p`` holds the owner's target page and the
full draft page, and nothing of other owners.

- Save (pack): every rank gathers its shares of every owner's blocks into
  ``send[p, i]`` (owner ``p``'s ``i``-th block), one TP all-to-all, and rank
  ``p`` writes ``recv[q, i]`` into slot ``q`` of row ``rows_p[i]``.
- Load (unpack): rank ``p`` reads slot ``q`` of its landed rows into
  ``send[q, i]``, the all-to-all, and rank ``q`` writes ``recv[p, i]`` into
  ``base_q[j_i, p]``.

A cross-partition read (owner ``q`` reads ``T_p``'s copy into its own rows)
needs nothing else: the slots are owner-independent, and the load scatters
them at owner ``q``'s local ids.

R ranks per partition (`partitioned_manager.ranks_per_partition`, the
``W = R * N`` ranks of the TP group, rank ``r`` in partition ``r // R``): the
draft is tensor parallel over all ``W`` ranks, so a block's gathered row has
``W`` slots. Owner ``p``'s store has world R and its ranks split the row:
rank ``R * p + h`` holds slots ``h * N .. h * N + N - 1`` (still ``N`` slots
per rank) at the same row ids. Rank ``q``'s slot of owner ``p``'s block goes
to rank ``R * p + q // N``; the exchange is one all-to-all over the ``W``
ranks, each sending ``W`` buffers of which the ``N`` with ``d % R == q // N``
carry data (the others are dropped by the receiver). R = 1 is the layout
above.

Every rank must enter the same collectives with the same shapes: the plan is
a pure function of the scheduler metadata every rank receives
(``staging_packs`` / ``staging_unpacks`` / ``staging_partitions``) and is
validated (`plan`) before any device work, so a bad plan raises on every rank
and no rank is left waiting in the all-to-all.
"""

from __future__ import annotations

import functools
import hashlib
import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import jax

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.offload.raiden_staging import (
    STAGING_LANES,
    STAGING_MAX_INTERMEDIATE_BYTES,
    PoolGeometry,
    _to_bytes,
    bucket_len,
    bucket_lengths,
)

logger = init_logger(__name__)

# A slot (one rank's share of one block) is padded to whole 4-byte words of
# whole lanes, so the exchange can move it as int32 and a row reshapes to
# lanes.
SLOT_ALIGN_BYTES = 4 * STAGING_LANES


def slot_bytes_for(share_bytes: int) -> int:
    """One rank's share of one block (`share_bytes`), slot-padded."""
    return -(-int(share_bytes) // SLOT_ALIGN_BYTES) * SLOT_ALIGN_BYTES


def chunk_pairs(parts: int, slot_bytes: int, rows: int) -> int:
    """Most blocks per owner one exchange round moves: the largest compiled
    bucket that covers `rows` (one owner never moves more blocks in a step
    than its row scheduler has rows) whose send buffer
    ``parts * bucket * slot_bytes`` (``parts``: the exchange's ranks) stays within
    `STAGING_MAX_INTERMEDIATE_BYTES` (at least one bucket)."""
    cap = max(int(rows), 1)
    buckets = bucket_lengths(cap)
    out = buckets[0]
    limit = cap
    max_env = os.environ.get(
        "TPU_RAIDEN_GATHERED_DRAFT_MAX_CHUNK_PAIRS", ""
    ).strip()
    if max_env:
        try:
            parsed = int(max_env)
        except ValueError:
            parsed = 0
        if parsed > 0:
            limit = min(limit, parsed)
    for b in buckets:
        if b <= limit and parts * b * slot_bytes <= STAGING_MAX_INTERMEDIATE_BYTES:
            out = b
    return out


def transient_bytes(parts: int, slot_bytes: int, rows: int) -> int:
    """HBM of one exchange round's send and receive buffers (``parts``: the
    exchange's ranks, R * N)."""
    return 2 * parts * chunk_pairs(parts, slot_bytes, rows) * slot_bytes


@dataclass(frozen=True)
class GatherLayout:
    """The draft arrays of one rank and the gathered row they fill."""

    parts: int
    bpr: int
    rows: int
    # Per draft array: the model's view `[parts * bpr, *page]`.
    pools: tuple[PoolGeometry, ...]
    # Ranks per partition (R): the exchange runs over `world` = R * parts
    # ranks and a block's full gathered row has `world` slots, of which each
    # rank of the owner holds `parts`.
    ranks_per_part: int = 1

    def __post_init__(self) -> None:
        if self.parts < 2 or self.bpr < 1 or self.rows < 1:
            raise ValueError(
                f"gathered draft needs parts >= 2, bpr >= 1, rows >= 1; got "
                f"{self.parts}, {self.bpr}, {self.rows}"
            )
        if self.ranks_per_part < 1:
            raise ValueError(
                f"gathered draft needs ranks_per_part >= 1, got {self.ranks_per_part}"
            )
        if not self.pools:
            raise ValueError("gathered draft needs at least one draft array")
        for g in self.pools:
            if g.shape[0] != self.parts * self.bpr:
                raise ValueError(
                    f"draft array {g.shape} is not the [{self.parts * self.bpr}, "
                    "*page] view of an owner-minor base"
                )

    @functools.cached_property
    def page_bytes(self) -> tuple[int, ...]:
        return tuple(math.prod(g.shape[1:]) * g.itemsize for g in self.pools)

    @property
    def share_bytes(self) -> int:
        return sum(self.page_bytes)

    @property
    def slot_bytes(self) -> int:
        return slot_bytes_for(self.share_bytes)

    @property
    def world(self) -> int:
        """Ranks of the exchange (the draft's TP group): R * parts."""
        return self.parts * self.ranks_per_part

    @property
    def row_bytes(self) -> int:
        """One rank's part of a gathered row: `parts` slots (R = 1: the whole
        row; R > 1: one of the owner's R ranks' share of `world` slots)."""
        return self.parts * self.slot_bytes

    @property
    def shape(self) -> tuple[int, int, int]:
        """The gathered rows tensor: int8 `[rows, row_bytes // 128, 128]`."""
        return (self.rows, self.row_bytes // STAGING_LANES, STAGING_LANES)

    @property
    def nbytes(self) -> int:
        return self.rows * self.row_bytes

    @property
    def chunk(self) -> int:
        return chunk_pairs(self.world, self.slot_bytes, self.rows)

    @property
    def sentinel(self) -> int:
        """A view row past the end: a scatter drops it."""
        return self.parts * self.bpr

    def signature(self) -> str:
        fields = (
            "gathered-draft",
            self.parts,
            self.bpr,
            self.rows,
            [(g.shape, g.dtype) for g in self.pools],
            self.slot_bytes,
        )
        if self.ranks_per_part > 1:
            fields += (("ranks_per_part", self.ranks_per_part),)
        return hashlib.sha256(repr(fields).encode()).hexdigest()[:12]

    def half(self, rank: int) -> int:
        """Which of its owner's ranks `rank` is (0..R-1): it holds slots
        ``half * parts ..`` of its owner's rows."""
        return rank % self.ranks_per_part

    def slot_holder(self, rank: int, owner: int) -> int:
        """The rank holding `rank`'s slot of `owner`'s rows (its send
        destination for `owner`'s blocks)."""
        return owner * self.ranks_per_part + rank // self.parts


# -- device programs (pure JAX, CPU-testable) ----------------------------------


def make_gathered_fns(layout: GatherLayout, half: int = 0) -> dict[str, Callable]:
    """The four programs of one layout (``W`` = `GatherLayout.world`, the
    exchange's ranks; ``W = parts`` with one rank per partition):

    - ``gather(pools, ids) -> send``: ``send[d, i]`` = this rank's share at
      view row ``ids[d * M + i]``, int8 ``[W, M, slot]``;
    - ``place(region, recv, rows) -> region'``: row ``rows[i]`` slot ``k`` <-
      ``recv[half * parts + k, i]``;
    - ``take(region, rows) -> send``: ``send[half * parts + k, i]`` = slot
      ``k`` of row ``rows[i]`` (zeros for the other ranks);
    - ``scatter(pools, recv, ids) -> pools'``: view row ``ids[d * M + i]`` <-
      ``recv[d, i]``; rows past the end (`GatherLayout.sentinel`) are
      dropped.

    ``half``: this rank's `GatherLayout.half` (0 with one rank per
    partition, where the programs are those of R = 1).
    """
    import jax
    import jax.numpy as jnp

    parts, slot = layout.parts, layout.slot_bytes
    world, rpp = layout.world, layout.ranks_per_part
    if not 0 <= half < rpp:
        raise ValueError(f"gathered draft: half {half} outside 0..{rpp - 1}")
    pad = slot - layout.share_bytes

    def gather(pools, ids):
        m = ids.shape[0] // world
        n = ids.shape[0]
        cols = [_to_bytes(pool[ids], n) for pool in pools]
        if pad:
            cols.append(jnp.zeros((n, pad), jnp.int8))
        return jnp.concatenate(cols, axis=1).reshape(world, m, slot)

    def place(region, recv, rows):
        if rpp > 1:
            recv = recv[half * parts : (half + 1) * parts]
        m = recv.shape[1]
        flat = region.reshape(layout.rows, layout.row_bytes)
        data = jnp.transpose(recv, (1, 0, 2)).reshape(m, layout.row_bytes)
        return flat.at[rows].set(data).reshape(region.shape)

    def take(region, rows):
        m = rows.shape[0]
        flat = region.reshape(layout.rows, layout.row_bytes)
        out = jnp.transpose(flat[rows].reshape(m, parts, slot), (1, 0, 2))
        if rpp > 1:
            out = jnp.pad(
                out, ((half * parts, (rpp - 1 - half) * parts), (0, 0), (0, 0))
            )
        return out

    def scatter(pools, recv, ids):
        n = ids.shape[0]
        data = recv.reshape(n, slot)
        out = []
        off = 0
        for pool, geom, page in zip(pools, layout.pools, layout.page_bytes):
            shape = (n,) + tuple(pool.shape[1:])
            b = data[:, off : off + page]
            if geom.itemsize > 1:
                shape += (geom.itemsize,)
            vals = jax.lax.bitcast_convert_type(b.reshape(shape), pool.dtype)
            out.append(pool.at[ids].set(vals, mode="drop"))
            off += page
        return out

    return dict(gather=gather, place=place, take=take, scatter=scatter)


def _can_use_pallas_scatter(layout: GatherLayout) -> bool:
    """Whether every draft pool has TPU tile-aligned trailing dims so a Pallas
    in-place DMA scatter aliases the pools with zero pool-sized HLO temp copy.

    On TPU v7x, XLA functional scatter over 5D packed draft caches such as
    ``[bpr, parts, 32, 1, 4, 128] float8_e4m3fn`` materializes multi-GiB
    HLO temp copies (4.67-8.5 GiB across 5 slabs), triggering PJRT bottom-of-
    memory OOMs under runtime fragmentation. A Pallas DMA kernel with
    ``memory_space=pl.ANY`` and ``input_output_aliases`` eliminates the copy
    (0 MiB temp for M <= 32), provided the last two dimensions match native
    TPU HBM tiling so Mosaic does not insert a padding layout conversion.
    """
    for g in layout.pools:
        if len(g.shape) < 3:
            return False
        if g.shape[-1] % STAGING_LANES != 0:
            return False
        sub = g.shape[-2]
        if g.itemsize in (1, 2):
            if sub != 4 // g.itemsize and sub % 8 != 0:
                return False
        elif sub % 8 != 0:
            return False
    return True


def _can_use_pallas_region(layout: GatherLayout) -> bool:
    """Whether gathered region rows align to TPU 32x128 int8 tiles so Pallas
    DMA place/take avoid copying the 160 MiB staging region in HLO temp."""
    tile_bytes = 32 * STAGING_LANES
    return (
        layout.slot_bytes % tile_bytes == 0
        and layout.row_bytes % tile_bytes == 0
    )


def _can_use_pallas_int32_wire(layout: GatherLayout) -> bool:
    """Whether all four gathered_draft ops (gather/place/take/scatter) can
    communicate directly over a native TPU ``int32 [W, M, slot_w, 128]`` wire
    using Pallas HBM DMA with ``ref.bitcast(jnp.int32)``.

    Eliminates torch_tpu's eager ``int8.view(torch.int32)`` / ``.view(int8)``
    in ``tp_exchange`` (which lowers to 4x stride-4 ``s8`` HLO slices costing
    ~7-8 ms/round vs ~0.23 ms for the all-to-all itself), and also replaces
    XLA ``gather`` and XLA ``scatter`` pre-bitcast with zero-temp Pallas DMA.
    """
    if not (_can_use_pallas_region(layout) and _can_use_pallas_scatter(layout)):
        return False
    if layout.slot_bytes != layout.share_bytes:
        return False
    tile_bytes = 32 * STAGING_LANES
    for g, pb in zip(layout.pools, layout.page_bytes, strict=True):
        if g.shape[-1] != STAGING_LANES:
            return False
        if pb % tile_bytes != 0:
            return False
        if g.itemsize in (1, 2):
            if g.shape[-2] != 4 // g.itemsize:
                return False
        elif g.itemsize == 4:
            if g.shape[-2] % 8 != 0:
                return False
        else:
            return False
    return True


def _sublane_pack_i32(x, lead_dims: int):
    """CPU-interpret helper matching TPU Mosaic ``ref.bitcast(jnp.int32)`` on
    1-, 2-, or 4-byte arrays whose trailing dim is 128 lanes (sublane-major
    little-endian packing into 32-bit words)."""
    import jax
    import jax.numpy as jnp

    itemsize = x.dtype.itemsize
    lead = x.shape[:lead_dims]
    if itemsize == 4:
        return jax.lax.bitcast_convert_type(x, jnp.int32).reshape(*lead, -1, STAGING_LANES)
    pack = 4 // itemsize
    u_dt = jnp.uint8 if itemsize == 1 else jnp.uint16
    raw = jax.lax.bitcast_convert_type(x, u_dt).reshape(
        *lead, -1, pack, STAGING_LANES
    )
    perm = tuple(range(lead_dims + 1)) + (lead_dims + 2, lead_dims + 1)
    return jax.lax.bitcast_convert_type(jnp.transpose(raw, perm), jnp.int32)


def _sublane_unpack_i32(w, target_dtype, target_shape: tuple[int, ...], lead_dims: int):
    """Exact inverse of `_sublane_pack_i32` for CPU ``interpret=True``."""
    import jax
    import jax.numpy as jnp

    itemsize = jnp.dtype(target_dtype).itemsize
    if itemsize == 4:
        return jax.lax.bitcast_convert_type(w, target_dtype).reshape(target_shape)
    u_dt = jnp.uint8 if itemsize == 1 else jnp.uint16
    raw = jax.lax.bitcast_convert_type(w, u_dt)
    perm = tuple(range(lead_dims + 1)) + (lead_dims + 2, lead_dims + 1)
    return jax.lax.bitcast_convert_type(
        jnp.transpose(raw, perm).reshape(target_shape), target_dtype
    )


def make_pallas_gathered_fns(
    layout: GatherLayout,
    *,
    bases: bool = False,
    half: int = 0,
    interpret: bool = False,
    int32_wire: bool = False,
) -> dict[str, Callable]:
    """Pallas in-place DMA variants of ``place``, ``take``, and ``scatter``
    (and ``gather`` when ``int32_wire=True``) for TPU execution.

    When ``int32_wire=True`` and `_can_use_pallas_int32_wire(layout)` holds,
    all four programs speak native TPU ``int32 [W, M, slot_w, 128]`` on the
    exchange wire with zero slices, zero copies, and 0 MiB HLO temp.

    Only returns keys whose geometry satisfies TPU tiling alignment so callers
    can fall back cleanly to `make_gathered_fns` for arbitrary shapes.
    """
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    parts, slot = layout.parts, layout.slot_bytes
    world, rpp = layout.world, layout.ranks_per_part
    if not 0 <= half < rpp:
        raise ValueError(f"gathered draft: half {half} outside 0..{rpp - 1}")
    out: dict[str, Callable] = {}
    any_spec = pl.BlockSpec(memory_space=pl.ANY)

    if int32_wire and _can_use_pallas_int32_wire(layout):
        word_row_bytes = 4 * STAGING_LANES
        slot_w = slot // word_row_bytes
        page_ws = tuple(pb // word_row_bytes for pb in layout.page_bytes)
        offs_w: list[int] = []
        acc = 0
        for pw in page_ws:
            offs_w.append(acc)
            acc += pw
        offs_w_t = tuple(offs_w)
        num_pools = len(layout.pools)
        sentinel = layout.sentinel
        lead = 2 if bases else 1
        bpr = layout.bpr

        def pallas_gather_i32(pools, ids):
            m = ids.shape[0] // world
            ids2 = ids.reshape(world, m)

            def _kern(ids_ref, *refs):
                p_refs = refs[:num_pools]
                out_ref = refs[num_pools]
                sem = refs[num_pools + 1]
                d = pl.program_id(0)
                m_i = pl.program_id(1)
                idx = ids_ref[d, m_i]
                if bases:
                    parts_i32 = jnp.int32(parts)
                    r = jax.lax.div(idx, parts_i32)
                    c = jax.lax.rem(idx, parts_i32)
                    copies = [
                        pltpu.make_async_copy(
                            p_refs[k]
                            .bitcast(jnp.int32)
                            .reshape(bpr, parts, page_ws[k], STAGING_LANES)
                            .at[r, c],
                            out_ref.at[d, m_i, pl.ds(offs_w_t[k], page_ws[k])],
                            sem,
                        )
                        for k in range(num_pools)
                    ]
                else:
                    copies = [
                        pltpu.make_async_copy(
                            p_refs[k]
                            .bitcast(jnp.int32)
                            .reshape(parts * bpr, page_ws[k], STAGING_LANES)
                            .at[idx],
                            out_ref.at[d, m_i, pl.ds(offs_w_t[k], page_ws[k])],
                            sem,
                        )
                        for k in range(num_pools)
                    ]
                for cp in copies:
                    cp.start()
                for cp in copies:
                    cp.wait()

            return pl.pallas_call(
                _kern,
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=1,
                    grid=(world, m),
                    in_specs=[any_spec] * num_pools,
                    out_specs=any_spec,
                    scratch_shapes=[pltpu.SemaphoreType.DMA],
                ),
                out_shape=jax.ShapeDtypeStruct(
                    (world, m, slot_w, STAGING_LANES), jnp.int32
                ),
                interpret=interpret,
            )(ids2, *pools)

        def pallas_place_i32(region, recv, rows):
            if rpp > 1:
                recv = recv[half * parts : (half + 1) * parts]
            m = recv.shape[1]
            recv4 = recv.reshape(parts, m, slot_w, STAGING_LANES)
            reg_in = _sublane_pack_i32(region, 1) if interpret else region

            def _kern(rows_ref, recv_ref, _reg_in, reg_out, sem):
                i = pl.program_id(0)
                row = rows_ref[i]
                dst = reg_out if interpret else reg_out.bitcast(jnp.int32)
                copies = [
                    pltpu.make_async_copy(
                        recv_ref.at[k, i],
                        dst.at[row, pl.ds(k * slot_w, slot_w)],
                        sem,
                    )
                    for k in range(parts)
                ]
                for cp in copies:
                    cp.start()
                for cp in copies:
                    cp.wait()

            res = pl.pallas_call(
                _kern,
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=1,
                    grid=(m,),
                    in_specs=[any_spec, any_spec],
                    out_specs=any_spec,
                    scratch_shapes=[pltpu.SemaphoreType.DMA],
                ),
                out_shape=jax.ShapeDtypeStruct(reg_in.shape, reg_in.dtype),
                input_output_aliases={2: 0},
                interpret=interpret,
            )(rows, recv4, reg_in)
            if interpret:
                return _sublane_unpack_i32(res, region.dtype, region.shape, 1)
            return res

        def pallas_take_i32(region, rows):
            m = rows.shape[0]

            def _kern(rows_ref, reg_ref, out_ref, sem):
                i = pl.program_id(0)
                row = rows_ref[i]
                reg_i32 = reg_ref.bitcast(jnp.int32)
                copies = [
                    pltpu.make_async_copy(
                        reg_i32.at[row, pl.ds(k * slot_w, slot_w)],
                        out_ref.at[k, i],
                        sem,
                    )
                    for k in range(parts)
                ]
                for cp in copies:
                    cp.start()
                for cp in copies:
                    cp.wait()

            out4 = pl.pallas_call(
                _kern,
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=1,
                    grid=(m,),
                    in_specs=[any_spec],
                    out_specs=any_spec,
                    scratch_shapes=[pltpu.SemaphoreType.DMA],
                ),
                out_shape=jax.ShapeDtypeStruct(
                    (parts, m, slot_w, STAGING_LANES), jnp.int32
                ),
                interpret=interpret,
            )(rows, region)
            if rpp > 1:
                out4 = jnp.pad(
                    out4,
                    (
                        (half * parts, (rpp - 1 - half) * parts),
                        (0, 0),
                        (0, 0),
                        (0, 0),
                    ),
                )
            return out4

        def pallas_scatter_i32(pools, recv, ids):
            m = ids.shape[0] // world
            ids2 = ids.reshape(world, m)
            recv4 = recv.reshape(world, m, slot_w, STAGING_LANES)
            pools_in = (
                [_sublane_pack_i32(p, lead) for p in pools]
                if interpret
                else list(pools)
            )

            def _kern(ids_ref, recv_ref, *refs):
                pools_out_refs = refs[num_pools : 2 * num_pools]
                sem = refs[2 * num_pools]
                d = pl.program_id(0)
                m_i = pl.program_id(1)
                idx = ids_ref[d, m_i]

                @pl.when(jnp.logical_and(idx >= 0, idx < sentinel))
                def _():
                    if bases:
                        parts_i32 = jnp.int32(parts)
                        r = jax.lax.div(idx, parts_i32)
                        c = jax.lax.rem(idx, parts_i32)
                        copies = [
                            pltpu.make_async_copy(
                                recv_ref.at[d, m_i, pl.ds(offs_w_t[k], page_ws[k])],
                                (
                                    pools_out_refs[k]
                                    if interpret
                                    else pools_out_refs[k]
                                    .bitcast(jnp.int32)
                                    .reshape(bpr, parts, page_ws[k], STAGING_LANES)
                                ).at[r, c],
                                sem,
                            )
                            for k in range(num_pools)
                        ]
                    else:
                        copies = [
                            pltpu.make_async_copy(
                                recv_ref.at[d, m_i, pl.ds(offs_w_t[k], page_ws[k])],
                                (
                                    pools_out_refs[k]
                                    if interpret
                                    else pools_out_refs[k]
                                    .bitcast(jnp.int32)
                                    .reshape(parts * bpr, page_ws[k], STAGING_LANES)
                                ).at[idx],
                                sem,
                            )
                            for k in range(num_pools)
                        ]
                    for cp in copies:
                        cp.start()
                    for cp in copies:
                        cp.wait()

            res = pl.pallas_call(
                _kern,
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=1,
                    grid=(world, m),
                    in_specs=[any_spec] * (1 + num_pools),
                    out_specs=[any_spec] * num_pools,
                    scratch_shapes=[pltpu.SemaphoreType.DMA],
                ),
                out_shape=[
                    jax.ShapeDtypeStruct(p.shape, p.dtype) for p in pools_in
                ],
                input_output_aliases={2 + k: k for k in range(num_pools)},
                interpret=interpret,
            )(ids2, recv4, *pools_in)
            if interpret:
                return [
                    _sublane_unpack_i32(r, p.dtype, p.shape, lead)
                    for r, p in zip(res, pools, strict=True)
                ]
            return list(res)

        out["gather"] = pallas_gather_i32
        out["place"] = pallas_place_i32
        out["take"] = pallas_take_i32
        out["scatter"] = pallas_scatter_i32
        return out

    if _can_use_pallas_region(layout):
        slot_rows = slot // STAGING_LANES

        def pallas_place(region, recv, rows):
            if rpp > 1:
                recv = recv[half * parts : (half + 1) * parts]
            m = recv.shape[1]
            recv4 = recv.reshape(parts, m, slot_rows, STAGING_LANES)

            def _kern(rows_ref, recv_ref, _reg_in, reg_out, sem):
                i = pl.program_id(0)
                row = rows_ref[i]
                copies = [
                    pltpu.make_async_copy(
                        recv_ref.at[k, i],
                        reg_out.at[row, pl.ds(k * slot_rows, slot_rows)],
                        sem,
                    )
                    for k in range(parts)
                ]
                for cp in copies:
                    cp.start()
                for cp in copies:
                    cp.wait()

            return pl.pallas_call(
                _kern,
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=1,
                    grid=(m,),
                    in_specs=[any_spec, any_spec],
                    out_specs=any_spec,
                    scratch_shapes=[pltpu.SemaphoreType.DMA],
                ),
                out_shape=jax.ShapeDtypeStruct(region.shape, region.dtype),
                input_output_aliases={2: 0},
                interpret=interpret,
            )(rows, recv4, region)

        def pallas_take(region, rows):
            m = rows.shape[0]

            def _kern(rows_ref, reg_ref, out_ref, sem):
                i = pl.program_id(0)
                row = rows_ref[i]
                copies = [
                    pltpu.make_async_copy(
                        reg_ref.at[row, pl.ds(k * slot_rows, slot_rows)],
                        out_ref.at[k, i],
                        sem,
                    )
                    for k in range(parts)
                ]
                for cp in copies:
                    cp.start()
                for cp in copies:
                    cp.wait()

            out4 = pl.pallas_call(
                _kern,
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=1,
                    grid=(m,),
                    in_specs=[any_spec],
                    out_specs=any_spec,
                    scratch_shapes=[pltpu.SemaphoreType.DMA],
                ),
                out_shape=jax.ShapeDtypeStruct(
                    (parts, m, slot_rows, STAGING_LANES), jnp.int8
                ),
                interpret=interpret,
            )(rows, region)
            res = out4.reshape(parts, m, slot)
            if rpp > 1:
                res = jnp.pad(
                    res,
                    ((half * parts, (rpp - 1 - half) * parts), (0, 0), (0, 0)),
                )
            return res

        out["place"] = pallas_place
        out["take"] = pallas_take

    if _can_use_pallas_scatter(layout):
        sentinel = layout.sentinel
        lead = 2 if bases else 1
        num_pools = len(layout.pools)

        def pallas_scatter(pools, recv, ids):
            n = ids.shape[0]
            data = recv.reshape(n, slot)
            vals_list = []
            off = 0
            for pool, geom, page in zip(
                pools, layout.pools, layout.page_bytes, strict=True
            ):
                shape = (n,) + tuple(pool.shape[lead:])
                b = data[:, off : off + page]
                if geom.itemsize > 1:
                    shape += (geom.itemsize,)
                vals_list.append(
                    jax.lax.bitcast_convert_type(b.reshape(shape), pool.dtype)
                )
                off += page

            def _kern(ids_ref, *refs):
                vals_refs = refs[:num_pools]
                pools_out_refs = refs[2 * num_pools : 3 * num_pools]
                sem = refs[3 * num_pools]
                i = pl.program_id(0)
                idx = ids_ref[i]

                @pl.when(jnp.logical_and(idx >= 0, idx < sentinel))
                def _():
                    if bases:
                        parts_i32 = jnp.int32(parts)
                        r = jax.lax.div(idx, parts_i32)
                        c = jax.lax.rem(idx, parts_i32)
                        copies = [
                            pltpu.make_async_copy(
                                vals_refs[k].at[i],
                                pools_out_refs[k].at[r, c],
                                sem,
                            )
                            for k in range(num_pools)
                        ]
                    else:
                        copies = [
                            pltpu.make_async_copy(
                                vals_refs[k].at[i],
                                pools_out_refs[k].at[idx],
                                sem,
                            )
                            for k in range(num_pools)
                        ]
                    for cp in copies:
                        cp.start()
                    for cp in copies:
                        cp.wait()

            res = pl.pallas_call(
                _kern,
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=1,
                    grid=(n,),
                    in_specs=[any_spec] * (2 * num_pools),
                    out_specs=[any_spec] * num_pools,
                    scratch_shapes=[pltpu.SemaphoreType.DMA],
                ),
                out_shape=[jax.ShapeDtypeStruct(p.shape, p.dtype) for p in pools],
                input_output_aliases={
                    1 + num_pools + k: k for k in range(num_pools)
                },
                interpret=interpret,
            )(ids, *vals_list, *pools)
            return list(res)

        out["scatter"] = pallas_scatter

    return out


# -- the plan: replicated, validated before any device work -------------------


@dataclass(frozen=True)
class GatherPlan:
    """Per owner, its blocks (owner-local ids) and rows, in metadata order."""

    pack: bool
    blocks: tuple[tuple[int, ...], ...]
    rows: tuple[tuple[int, ...], ...]

    @property
    def empty(self) -> bool:
        return not any(self.blocks)

    def digest(self) -> bytes:
        return hashlib.sha256(
            repr((self.pack, self.blocks, self.rows)).encode()
        ).digest()


def make_plan(
    layout: GatherLayout,
    by_owner: Mapping[int, tuple[Sequence[int], Sequence[int]]],
    *,
    pack: bool,
) -> GatherPlan:
    """The plan of one pack (``by_owner[p]`` = (blocks, rows)) or unpack (the
    same order: (blocks, rows)). Raises ValueError on anything a device
    program or the target's staging programs would refuse. It reads only the
    replicated metadata, so every rank raises the same error before any
    collective."""
    blocks: list[tuple[int, ...]] = [() for _ in range(layout.parts)]
    rows: list[tuple[int, ...]] = [() for _ in range(layout.parts)]
    for owner, (b, r) in sorted(by_owner.items()):
        if not 0 <= owner < layout.parts:
            raise ValueError(
                f"gathered draft: owner {owner} outside 0..{layout.parts - 1}"
            )
        b, r = tuple(int(x) for x in b), tuple(int(x) for x in r)
        if len(b) != len(r):
            raise ValueError(
                f"gathered draft: owner {owner} has {len(b)} blocks for {len(r)} rows"
            )
        bad = [x for x in b if not 0 <= x < layout.bpr]
        if bad:
            raise ValueError(
                f"gathered draft: owner {owner} blocks {bad[:4]} outside "
                f"0..{layout.bpr - 1}"
            )
        bad = [x for x in r if not 0 <= x < layout.rows]
        if bad:
            raise ValueError(
                f"gathered draft: owner {owner} rows {bad[:4]} outside "
                f"0..{layout.rows - 1}"
            )
        if pack and len(set(r)) != len(r):
            raise ValueError(f"gathered draft: owner {owner}'s pack writes a row twice")
        if not pack and len(set(b)) != len(b):
            raise ValueError(
                f"gathered draft: owner {owner}'s unpack writes a block twice"
            )
        blocks[owner], rows[owner] = b, r
    return GatherPlan(pack=pack, blocks=tuple(blocks), rows=tuple(rows))


def _rounds(layout: GatherLayout, plan: GatherPlan):
    """(M, per-owner (blocks, rows) slices) per exchange round."""
    chunk = layout.chunk
    longest = max(len(b) for b in plan.blocks)
    for start in range(0, longest, chunk):
        sl = [
            (b[start : start + chunk], r[start : start + chunk])
            for b, r in zip(plan.blocks, plan.rows)
        ]
        yield bucket_len(max(len(b) for b, _ in sl)), sl


def _padded(seq: Sequence[int], m: int, fill: int) -> list[int]:
    """`seq` padded to `m` by repeating its first entry (a repeated pair
    rewrites the same bytes to the same place); `fill` when `seq` is empty."""
    if not seq:
        return [fill] * m
    return list(seq) + [seq[0]] * (m - len(seq))


class GatheredDraft:
    """One rank's gathered draft rows, its programs and its exchange.

    `ops` runs the four programs on this rank's arrays (`TorchGatherOps` on
    TPU, built with this rank's `GatherLayout.half`); `exchange(send [W, M,
    slot] int8) -> recv` is the TP all-to-all over the ``W`` =
    `GatherLayout.world` ranks (`tp_exchange` on TPU): ``recv[q]`` is rank
    ``q``'s ``send[rank]``. `rank` is the TP rank (0..W-1); its partition is
    ``rank // R``. Every call of `save` / `load` makes the same number of
    exchanges with the same shapes on every rank, given the same plan."""

    def __init__(
        self,
        layout: GatherLayout,
        rank: int,
        ops: Any,
        exchange: Callable[[Any], Any],
        check_plans: bool = False,
    ):
        if not 0 <= rank < layout.world:
            raise ValueError(
                f"gathered draft: rank {rank} outside 0..{layout.world - 1}"
            )
        self.layout = layout
        self.rank = rank
        # This rank's partition (owner) and its place among the owner's ranks.
        self.part = rank // layout.ranks_per_part
        self.half = layout.half(rank)
        self.ops = ops
        self.exchange = exchange
        self.check_plans = check_plans

    def plan(
        self, by_owner: Mapping[int, tuple[Sequence[int], Sequence[int]]], *, pack: bool
    ) -> GatherPlan:
        return make_plan(self.layout, by_owner, pack=pack)

    def _check(self, plan: GatherPlan) -> None:
        """Debug (TPU_RAIDEN_GATHERED_DRAFT_CHECK): every rank's plan digest,
        exchanged; a mismatch raises on every rank (each sees all digests)."""
        if not self.check_plans:
            return
        mine = list(plan.digest())
        digests = self.ops.to_host(
            self.exchange(self.ops.from_host([[mine]] * self.layout.world))
        )
        if any(list(d[0]) != mine for d in digests):
            raise RuntimeError(
                f"gathered draft: rank {self.rank}'s "
                f"{'pack' if plan.pack else 'unpack'} plan differs from another "
                "rank's (diverged scheduler metadata)"
            )

    def save(self, plan: GatherPlan) -> bool:
        """Pack: this rank's shares of every owner's blocks go to their
        owners, and this rank's rows get every rank's shares of its own.
        False (no device work) when the plan is empty on every rank."""
        assert plan.pack
        if plan.empty:
            return False
        self._check(plan)
        lay = self.layout
        rpp, mine = lay.ranks_per_part, self.rank // lay.parts
        for m, sl in _rounds(lay, plan):
            ids: list[int] = []
            # Destination d = R * p + h (owner p's h-th rank) holds this
            # rank's slot only when h == rank // parts; to the others it
            # sends owner p's block-0 bytes, which they drop (`place` reads
            # only the senders whose slots it holds).
            for d in range(lay.world):
                p = d // rpp
                b = sl[p][0] if d % rpp == mine else ()
                ids.extend(j * lay.parts + p for j in _padded(b, m, 0))
            recv = self.exchange(self.ops.gather(ids, m))
            b, r = sl[self.part]
            if b:
                self.ops.place(recv, _padded(r, m, 0))
        return True

    def load(self, plan: GatherPlan) -> bool:
        """Unpack: this rank's landed rows send each rank its slot, and this
        rank writes its share of every owner's loaded blocks."""
        assert not plan.pack
        if plan.empty:
            return False
        self._check(plan)
        lay = self.layout
        rpp, mine = lay.ranks_per_part, self.rank // lay.parts
        for m, sl in _rounds(lay, plan):
            _, r = sl[self.part]
            # Nothing of this rank's own: send row 0's bytes, which every
            # receiver drops (sentinel ids below).
            recv = self.exchange(self.ops.take(_padded(r, m, 0), m))
            ids: list[int] = []
            # Only owner p's rank R * p + rank // parts holds this rank's
            # slot; what the owner's other ranks send is dropped.
            for d in range(lay.world):
                p = d // rpp
                b = sl[p][0] if d % rpp == mine else ()
                ids.extend(
                    j * lay.parts + p if b else lay.sentinel for j in _padded(b, m, 0)
                )
            self.ops.scatter(recv, ids)
        return True


# -- TPU: torch_tpu programs and the TP all-to-all -----------------------------


@functools.cache
def _device_programs(layout: GatherLayout, bases: bool = False, half: int = 0):
    """The compiled programs of one layout (torch_tpu only); ``half``: this
    rank's `GatherLayout.half` (R > 1 only).

    ``bases``: the pools are the owner-minor bases ``[bpr, parts, *page]``
    of the layout's ``[parts * bpr, *page]`` views (same bytes); the programs
    view them inside and write them back in the base's shape. A torch_tpu
    write-back through the view would rebuild the storage's buffer in the
    view's shape, which the Stage-3 transfer engine then refuses for the base
    ("leading (block) dimension does not match its base storage buffer")."""
    import torch
    from torch_tpu._internal import pallas

    fns = make_gathered_fns(layout, half)
    use_pallas = os.environ.get(
        "TPU_RAIDEN_GATHERED_DRAFT_PALLAS", "1"
    ).strip().lower() not in ("0", "false", "no", "off")
    use_int32_wire = (
        use_pallas
        and os.environ.get(
            "TPU_RAIDEN_GATHERED_DRAFT_INT32_WIRE", "1"
        ).strip().lower()
        not in ("0", "false", "no", "off")
        and _can_use_pallas_int32_wire(layout)
    )
    pfns = (
        make_pallas_gathered_fns(
            layout, bases=bases, half=half, int32_wire=use_int32_wire
        )
        if use_pallas
        else {}
    )
    tag = layout.signature() + ("_b" if bases else "")
    if layout.ranks_per_part > 1:
        tag += f"_h{half}"
    if pfns:
        tag += "_p" + "".join(sorted(k[0] for k in pfns))
    if use_int32_wire:
        tag += "_i32"
    logger.info(
        "gathered_draft: layout=%s bases=%s half=%d pallas=%s int32_wire=%s ops=%s",
        layout.signature(),
        bases,
        half,
        use_pallas,
        use_int32_wire,
        sorted(pfns.keys()),
    )
    views = [tuple(g.shape) for g in layout.pools]

    def _as_views(pools: list[jax.Array]) -> list[jax.Array]:
        if not bases:
            return pools
        return [p.reshape(v) for p, v in zip(pools, views, strict=True)]

    def _as_pools(new: list[jax.Array], pools: list[jax.Array]) -> list[jax.Array]:
        if not bases:
            return new
        return [n.reshape(p.shape) for n, p in zip(new, pools, strict=True)]

    gather_pallas = pfns.get("gather")

    def _gather(pools: list[jax.Array], ids: jax.Array) -> jax.Array:
        if gather_pallas is not None:
            return gather_pallas(pools, ids)
        return fns["gather"](_as_views(pools), ids)

    place_impl = pfns.get("place", fns["place"])
    take_impl = pfns.get("take", fns["take"])
    scatter_pallas = pfns.get("scatter")

    def _place(
        region: jax.Array, recv: jax.Array, rows: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return place_impl(region, recv, rows), rows[0]

    def _take(region: jax.Array, rows: jax.Array) -> jax.Array:
        return take_impl(region, rows)

    def _scatter(
        pools: list[jax.Array], recv: jax.Array, ids: jax.Array
    ) -> tuple[list[jax.Array], jax.Array]:
        if scatter_pallas is not None:
            return scatter_pallas(pools, recv, ids), ids[0]
        return _as_pools(fns["scatter"](_as_views(pools), recv, ids), pools), ids[0]

    gather_op = pallas.jax_op(f"pallas::raiden_gathered_draft_gather_{tag}", _gather)
    place_op = pallas.jax_op(
        f"pallas::raiden_gathered_draft_place_{tag}", _place, donate_argnums=(0,)
    )
    take_op = pallas.jax_op(f"pallas::raiden_gathered_draft_take_{tag}", _take)
    scatter_op = pallas.jax_op(
        f"pallas::raiden_gathered_draft_scatter_{tag}", _scatter, donate_argnums=(0,)
    )

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def run_gather(pools, ids):
        return gather_op(pools, ids)

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def run_place(region, recv, rows):
        new_region, marker = place_op(region, recv, rows)
        region.copy_(new_region)
        return marker

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def run_take(region, rows):
        return take_op(region, rows)

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def run_scatter(pools, recv, ids):
        new_pools, marker = scatter_op(pools, recv, ids)
        for pool, new_pool in zip(pools, new_pools):
            pool.copy_(new_pool)
        return marker

    return run_gather, run_place, run_take, run_scatter


class TorchGatherOps:
    """The programs over this rank's torch_tpu draft arrays and rows."""

    def __init__(
        self,
        layout: GatherLayout,
        pools: Sequence[Any],
        device: Any,
        programs: Callable[[GatherLayout], tuple] | None = None,
        bases: bool = False,
        half: int = 0,
    ):
        """``bases``: ``pools`` are the owner-minor bases of the layout's
        views (see `_device_programs`); ``half``: this rank's
        `GatherLayout.half`."""
        import torch

        self.layout = layout
        self.pools = list(pools)
        if bases:
            for pool, geom in zip(self.pools, layout.pools, strict=True):
                want = (layout.bpr, layout.parts, *tuple(geom.shape)[1:])
                if tuple(int(d) for d in pool.shape) != want:
                    raise ValueError(
                        f"gathered draft: base {tuple(pool.shape)} is not {want}"
                    )
        self.device = device
        self.tensor = torch.zeros(layout.shape, dtype=torch.int8, device=device)
        self.half = half
        self._programs = programs or functools.partial(
            _device_programs, bases=bases, **({"half": half} if half else {})
        )

    def _indices(self, values: Sequence[int]):
        import torch

        return torch.tensor(list(values), dtype=torch.int32).to(
            self.device, non_blocking=True
        )

    def gather(self, ids: Sequence[int], m: int):
        import torch

        run_gather, _, _, _ = self._programs(self.layout)
        with torch.no_grad():
            return run_gather(self.pools, self._indices(ids))

    def place(self, recv, rows: Sequence[int]) -> None:
        import torch

        _, run_place, _, _ = self._programs(self.layout)
        with torch.no_grad():
            run_place(self.tensor, recv, self._indices(rows))

    def take(self, rows: Sequence[int], m: int):
        import torch

        _, _, run_take, _ = self._programs(self.layout)
        with torch.no_grad():
            return run_take(self.tensor, self._indices(rows))

    def scatter(self, recv, ids: Sequence[int]) -> None:
        import torch

        _, _, _, run_scatter = self._programs(self.layout)
        with torch.no_grad():
            run_scatter(self.pools, recv, self._indices(ids))

    def from_host(self, nested) -> Any:
        import torch

        return torch.tensor(nested, dtype=torch.uint8).view(torch.int8).to(self.device)

    @staticmethod
    def to_host(x) -> list:
        import torch

        return x.view(torch.uint8).cpu().tolist()

    def precompile(self) -> None:
        """Compiles every round size while the caches are quiescent: gathers
        view row 0 (owner 0's local block 0) for every slot, scatters it back
        (the same bytes), and places / takes rows 0..m-1 of the scratch rows."""
        import torch

        lay = self.layout
        for m in bucket_lengths(lay.chunk):
            if m > lay.chunk:
                break
            ids = [0] * (lay.world * m)
            send = self.gather(ids, m)
            # Native int32 wire passes directly through tp_exchange with zero
            # views; int8 fallback matches tp_exchange's int32->int8 view
            # metadata so torch.compile does not recompile place/scatter.
            if send.dtype == torch.int32:
                ex_like = send
            else:
                ex_like = (
                    send.contiguous()
                    .view(torch.int32)
                    .view(torch.int8)
                    .reshape(tuple(send.shape))
                )
            self.place(ex_like, [0] * m)
            self.take([0] * m, m)
            self.scatter(ex_like, ids)


def tp_exchange(send):
    """The TP all-to-all of a send buffer over the ``W`` = `GatherLayout.world`
    TP ranks.

    When ``send`` is already ``torch.int32`` (native Pallas int32 wire
    ``[W, M, slot_w, 128]``), it enters `_tp_all_to_all` directly with zero
    byte-repacking views (eliminating torch_tpu's 4x stride-4 ``s8`` HLO
    slices). For ``int8`` buffers (XLA fallback or `_check` plan digests),
    keeps the original int32-word view roundtrip."""
    import torch

    from vllm_torchtpu.runner.tpu_runner import _tp_all_to_all

    if send.dtype == torch.int32:
        return _tp_all_to_all(send)
    shape = tuple(send.shape)
    x = send.contiguous().view(torch.int32)
    return _tp_all_to_all(x).view(torch.int8).reshape(shape)


def check_tp_group(parts: int, rank: int, ranks_per_part: int = 1) -> None:
    """The exchange runs over the TP group: it must be the engine's ranks in
    partition order, ``ranks_per_part`` per partition (TP size R * parts, TP
    rank ``rank``, partition ``rank // R``)."""
    from vllm.distributed import parallel_state

    tp = parallel_state.get_tensor_model_parallel_world_size()
    tp_rank = parallel_state.get_tensor_model_parallel_rank()
    if tp != parts * ranks_per_part or tp_rank != rank:
        per = f" x {ranks_per_part} ranks each" if ranks_per_part > 1 else ""
        raise ValueError(
            "gathered draft: the TP group must be the partitions in order: TP "
            f"size {tp} (rank {tp_rank}) vs {parts} partitions{per} (rank {rank})"
        )
