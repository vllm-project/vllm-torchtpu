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
"""Combined native-SparseCore NOPE/ROPE gather for GLM-5.2.

An optional traced live-row count (``num_live_indices``) bounds the outer
emit_pipeline grid so only the logical batches holding live rows are gathered;
rows beyond are left unwritten (the attention grid never reads them). Without
it every row is gathered.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from vllm_torchtpu.kernels.sparse_core import core_map_helper
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

NUM_CORES = 2
NUM_SUBCORES = 16
NUM_LANES = 16
ROPE_PACKING = 4
QUADS_PER_ATOM = 16
OCCURRENCES_PER_ATOM = QUADS_PER_ATOM * ROPE_PACKING
ROPE_WORDS = 32  # max words per rope token (128B padded view)
# Rows per staging DMA (one sequence page is copied in units of this many).
STAGE_UNIT_ROWS = 64
# Shared VMEM a staged sequence may take on each SparseCore. The compiler
# rejects user allocations past 8 MiB of shared VMEM per core on v7x.
STAGE_SPMEM_BYTES = 7 * 1024 * 1024


def _delta_swap(x, y, shift, mask):
    tmp = jnp.bitwise_and(jnp.bitwise_xor(jnp.right_shift(x, shift), y), mask)
    return (
        jnp.bitwise_xor(x, jnp.left_shift(tmp, shift)),
        jnp.bitwise_xor(y, tmp),
    )


def transpose_quad(data: list[Any]) -> list[Any]:
    """Four tokens' banded words -> four bands of token-interleaved words.

    In: `data[t]` word `w` byte `b` is token `t`'s byte `b * n + w` (the
    `pack_tokens` banding, `n` words per token: 32 padded, 16 packed). Out:
    `data[b]` word `w` byte `t` is that same byte, which bitcasts to the
    four-token uint8 tile the TensorCore consumer reads. Pure jnp, so tests
    run it on CPU too.
    """
    data = list(data)
    low_16 = jnp.uint32(0x0000FFFF)
    low_byte_each_half = jnp.uint32(0x00FF00FF)
    data[0], data[2] = _delta_swap(data[0], data[2], 16, low_16)
    data[1], data[3] = _delta_swap(data[1], data[3], 16, low_16)
    data[0], data[1] = _delta_swap(data[0], data[1], 8, low_byte_each_half)
    data[2], data[3] = _delta_swap(data[2], data[3], 8, low_byte_each_half)
    return data


def _load_live_counts(live_hbm_ref: Any, live_vmem_ref: Any, live_sem_ref: Any):
    """Returns `(live_batches, owner_batches)` read from `live_hbm_ref`.

    The counts arrive as a broadcast i32[2 * NUM_LANES] vector: lanes [0, 16)
    hold the live logical-batch count and lanes [16, 32) the per-owner trip
    count. On SparseCore a scalar load is legal only from SMEM and SMEM only
    at rank 0 (jax/_src/pallas/mosaic/sc_lowering.py), so the vector is DMA'd
    into VMEM and lane 0 of each half extracted -- the same shape as the
    in-repo dsa_gather.py:90 (`valid_ref[pl.ds(0, 16)][0]`).
    """
    cp = pltpu.make_async_copy(live_hbm_ref, live_vmem_ref, live_sem_ref.at[0])
    cp.start()
    cp.wait()
    live_batches = live_vmem_ref[pl.ds(0, NUM_LANES)][0]
    owner_batches = live_vmem_ref[pl.ds(NUM_LANES, NUM_LANES)][0]
    return live_batches, owner_batches


def _rope_transpose_atom(
    load_row: Callable[[int], Any], rope_dst: Any, rope_words: int, *, zero_tail: bool
):
    """Writes one atom's 64 gathered ROPE rows into its (16, 128) tile.

    `load_row(rank)` returns gathered row `rank` as a (1, rope_words) vector.
    Rows fill bands 0..3. With `zero_tail`, bands >= 4 are zeroed as well:
    packed rope fills only the first ROPE_PACKING * rope_words lanes, and the
    consumer reads the rest as the (zero-padded) rope tail, as the padded
    cache stores it. Garbage there could decode to fp8 NaN, and NaN * 0
    poisons the score against q's zero pad.
    """
    for row in range(QUADS_PER_ATOM):
        data = [load_row(row * ROPE_PACKING + slot) for slot in range(ROPE_PACKING)]
        data = transpose_quad(data)
        for band in range(ROPE_PACKING):
            rope_dst[pl.ds(row, 1), pl.ds(band * rope_words, rope_words)] = data[band]
        if zero_tail:
            for band in range(ROPE_PACKING, 128 // rope_words):
                rope_dst[pl.ds(row, 1), pl.ds(band * rope_words, rope_words)] = (
                    jnp.zeros((1, rope_words), jnp.uint32)
                )


def _kernel(
    nope_hbm_ref: Any,
    rope_hbm_ref: Any,
    indices_hbm_ref: Any,
    nope_out_hbm_ref: Any,
    rope_out_hbm_ref: Any,
    sem_ref: Any,
    live_vmem_ref: Any = None,
    live_sem_ref: Any = None,
    *,
    core_axis_name: str,
    subcore_axis_name: str,
    num_owners: int,
    atoms_per_batch: int,
    batches_per_owner: int,
    wait_mode: str,
    serve_pipelined: bool,
    live_hbm_ref: Any = None,
    guard_tail: bool = False,
    rope_words: int = ROPE_WORDS,
    batch_offset: int = 0,
):
    owner = lax.axis_index((core_axis_name, subcore_axis_name))
    live_batches = owner_batches = None
    if live_hbm_ref is not None:
        live_batches, owner_batches = _load_live_counts(
            live_hbm_ref, live_vmem_ref, live_sem_ref
        )

    def serve_batch(indices_ref):
        owner_batch = pl.program_id(0)
        logical_batch = owner + owner_batch * num_owners
        occurrence_base = logical_batch * atoms_per_batch * OCCURRENCES_PER_ATOM

        def values(atom, stream):
            return indices_ref[0, atom, stream, :]

        def destinations(atom, stream):
            return pl.ds(
                occurrence_base + atom * OCCURRENCES_PER_ATOM + stream * NUM_LANES,
                NUM_LANES,
            )

        def body(*refs):
            atom = pl.program_id(0)
            nope_inputs = refs[:ROPE_PACKING]
            rope_inputs = refs[ROPE_PACKING : 2 * ROPE_PACKING]
            rope_output = refs[-1]

            nope_copies = []
            for stream in range(ROPE_PACKING):
                copy = pltpu.make_async_copy(
                    nope_inputs[stream],
                    nope_out_hbm_ref.at[destinations(atom, stream), :],
                    sem_ref.at[stream],
                )
                copy.start()
                nope_copies.append(copy)
            if wait_mode == "before_rope":
                for copy in nope_copies:
                    copy.wait()

            def load_row(rank):
                # Row `rank` is lane `rank % NUM_LANES` of its 16-row stream.
                return rope_inputs[rank // NUM_LANES][
                    pl.ds(rank % NUM_LANES, 1), pl.ds(0, rope_words)
                ]

            _rope_transpose_atom(load_row, rope_output, rope_words, zero_tail=True)

            if wait_mode == "overlap_rope":
                for copy in nope_copies:
                    copy.wait()

        nope_specs = tuple(
            pl.BlockSpec(
                (pl.Indirect(NUM_LANES), 128),
                lambda atom, stream=stream: (values(atom, stream), 0),
            )
            for stream in range(ROPE_PACKING)
        )
        rope_specs = tuple(
            pl.BlockSpec(
                (pl.Indirect(NUM_LANES), rope_words),
                lambda atom, stream=stream: (values(atom, stream), 0),
            )
            for stream in range(ROPE_PACKING)
        )
        rope_out_spec = pl.BlockSpec(
            (QUADS_PER_ATOM, 128),
            lambda atom: (logical_batch * atoms_per_batch + atom, 0),
        )

        def run_inner():
            pltpu.emit_pipeline(
                body,
                grid=(atoms_per_batch,),
                in_specs=nope_specs + rope_specs,
                out_specs=(rope_out_spec,),
                no_pipelining=not serve_pipelined,
            )(
                *([nope_hbm_ref] * ROPE_PACKING),
                *([rope_hbm_ref] * ROPE_PACKING),
                rope_out_hbm_ref,
            )

        if live_batches is not None and guard_tail:
            # Owners share a uniform traced grid of cdiv(live, num_owners);
            # the ragged last round is skipped per owner.
            pl.when(logical_batch < live_batches)(run_inner)
        else:
            run_inner()

    indices_spec = pl.BlockSpec(
        (1, atoms_per_batch, ROPE_PACKING, NUM_LANES),
        lambda batch: (batch_offset + owner + batch * num_owners, 0, 0, 0),
    )
    if live_batches is None:
        pltpu.emit_pipeline(
            serve_batch,
            grid=(batches_per_owner,),
            in_specs=(indices_spec,),
        )(indices_hbm_ref)
    else:
        # Traced grid length for emit_pipeline on a VectorSubcoreMesh, and
        # pl.when around it for the zero-trip case -- both lower on v7x SC.
        # No upstream SparseCore test traces an emit_pipeline grid (the
        # tpu_sparsecore_pallas_test.py grids are static); the nearest
        # upstream form, tests/pallas/tpu_pallas_pipeline_test.py:2420-2452
        # @ce57049, is a TensorCore test. This SC form is measured in-repo.
        # Uniform per-owner trip count; no scalar division on SC: the wrapper
        # sends live_batches as a multiple-of-num_owners-rounded pair.
        assert owner_batches is not None  # Loaded together with live_batches.

        @pl.when(owner_batches > 0)
        def _serve_live():
            pltpu.emit_pipeline(
                serve_batch,
                grid=(owner_batches,),
                in_specs=(indices_spec,),
            )(indices_hbm_ref)


@dataclasses.dataclass(frozen=True)
class StageLayout:
    """Static layout of the staged-sequence vector `dsa_gather_native_sc` packs.

    i32 lanes [0, 16): the staged page count; then `max_pages` physical page
    ids (padded to 16 lanes); then one flag per query row (nonzero: the row
    gathers from the staged sequence), plus 16 lanes of padding so a 16-lane
    window at the last row stays in bounds.
    """

    max_pages: int
    page_rows: int
    num_rows: int
    log_atoms_per_row: int

    @property
    def pages_at(self) -> int:
        return NUM_LANES

    @property
    def flags_at(self) -> int:
        return NUM_LANES + pl.cdiv(self.max_pages, NUM_LANES) * NUM_LANES

    @property
    def size(self) -> int:
        return self.flags_at + self.num_rows + NUM_LANES

    @staticmethod
    def load(ref: Any, offset: Any) -> Any:
        # Lane 0 of a 16-lane window: SC scalar loads need SMEM.
        return ref[pl.ds(offset, NUM_LANES)][0]

    def pack(self, pages: jax.Array, num_pages: jax.Array, rows: jax.Array):
        pages_padded = self.flags_at - self.pages_at
        return jnp.concatenate(
            [
                jnp.full((NUM_LANES,), num_pages, jnp.int32),
                jnp.pad(pages.astype(jnp.int32), (0, pages_padded - self.max_pages)),
                rows.astype(jnp.int32),
                jnp.zeros((NUM_LANES,), jnp.int32),
            ]
        )


def _stage_sequence(
    stage_hbm_ref: Any,
    stage_vmem_ref: Any,
    stage_sem: Any,
    tables: tuple[tuple[Any, Any], ...],
    layout: StageLayout,
    subcore: Any,
    offset: int,
):
    """Copies the staged pages of each (HBM rows, shared VMEM rows) table.

    Every subcore of a SparseCore copies every 16th `STAGE_UNIT_ROWS`-row unit
    of the staged pages into that core's shared VMEM, page `k` of the
    sequence to rows `[k * page_rows, (k + 1) * page_rows)`; the subcore
    barrier then makes the stage visible to every subcore of the core. The
    gather's stage vector is `stage_hbm_ref[offset : offset + layout.size]`.
    """
    cp = pltpu.make_async_copy(
        stage_hbm_ref.at[pl.ds(offset, layout.size)], stage_vmem_ref, stage_sem.at[0]
    )
    cp.start()
    cp.wait()
    units_per_page = layout.page_rows // STAGE_UNIT_ROWS
    log_upp = units_per_page.bit_length() - 1
    units = layout.load(stage_vmem_ref, 0) * units_per_page
    trips = lax.shift_right_logical(
        jnp.maximum(units - subcore, 0) + NUM_SUBCORES - 1,
        NUM_SUBCORES.bit_length() - 1,
    )

    def unit_copies(t):
        unit = subcore + t * NUM_SUBCORES
        page = lax.shift_right_logical(unit, log_upp)
        offset = jnp.bitwise_and(unit, units_per_page - 1) * STAGE_UNIT_ROWS
        src = layout.load(stage_vmem_ref, layout.pages_at + page) * layout.page_rows
        dst = page * layout.page_rows
        return [
            pltpu.make_async_copy(
                hbm.at[pl.ds(src + offset, STAGE_UNIT_ROWS)],
                shared.at[pl.ds(dst + offset, STAGE_UNIT_ROWS)],
                stage_sem.at[1 + k],
            )
            for k, (hbm, shared) in enumerate(tables)
        ]

    def start(t, carry):
        for copy in unit_copies(t):
            copy.start()
        return carry

    def wait(t, carry):
        for copy in unit_copies(t):
            copy.wait()
        return carry

    lax.fori_loop(0, trips, start, 0)
    lax.fori_loop(0, trips, wait, 0)
    plsc.subcore_barrier()


def _ring_kernel(
    nope_hbm_ref: Any,
    rope_hbm_ref: Any,
    indices_hbm_ref: Any,  # i32[num_batches, atoms_per_batch * 64]
    nope_out_hbm_ref: Any,
    rope_out_hbm_ref: Any,
    nope_buf: Any,  # u32[ring_slots, 64, 128]
    rope_buf: Any,  # u32[ring_slots, 64, rope_words]
    rope_out_buf: Any,  # u32[2, 16, 128]
    idx_buf: Any,  # i32[2 * atoms_per_batch * 64]
    gather_sem: Any,  # DMA[2, ring_slots]
    nope_out_sem: Any,  # DMA[ring_slots]
    rope_out_sem: Any,  # DMA[2]
    idx_sem: Any,  # DMA[2]
    live_vmem_ref: Any = None,
    live_sem_ref: Any = None,
    stage_vmem_ref: Any = None,  # i32[stage layout], see `StageLayout`
    stage_sem: Any = None,  # DMA[3]
    stage_nope: Any = None,  # VMEM_SHARED u32[stage tokens, 128]
    stage_rope: Any = None,  # VMEM_SHARED u32[stage tokens, rope_words]
    *,
    core_axis_name: str,
    subcore_axis_name: str,
    num_owners: int,
    atoms_per_batch: int,
    batches_per_owner: int,
    ring_slots: int,
    live_hbm_ref: Any = None,
    guard_tail: bool = False,
    rope_words: int = ROPE_WORDS,
    stage_hbm_ref: Any = None,
    stage_layout: StageLayout | None = None,
    stage_offset: int = 0,
    batch_offset: int = 0,
    rope_packed_row_atoms: int = 0,
):
    """`_kernel` with a hand-rolled `ring_slots`-deep DMA ring.

    Same owner -> logical batch assignment and output bytes as `_kernel`, but
    each owner walks its atoms in one flat loop: atom j's 64 rows arrive as one
    indirect NOPE and one indirect ROPE DMA (indices read from VMEM), and while
    atom j is written back the gathers of atoms j+1 .. j+ring_slots-1 stay in
    flight across owner-batch boundaries (no per-batch pipeline restart). Index
    blocks are double-buffered per owner batch.

    With `stage_hbm_ref`, each SparseCore first copies one sequence's KV pages
    into its shared VMEM, and the atoms of the query rows flagged as staged
    gather from there (their indices are positions in the sequence) instead
    of from HBM. See `dsa_gather_native_sc`'s `stage`.
    """
    rows = OCCURRENCES_PER_ATOM
    batch_rows = atoms_per_batch * rows
    log_atoms = atoms_per_batch.bit_length() - 1
    owner = lax.axis_index((core_axis_name, subcore_axis_name))
    if live_hbm_ref is not None:
        live_batches, owner_batches = _load_live_counts(
            live_hbm_ref, live_vmem_ref, live_sem_ref
        )
        if guard_tail:
            # Drop this owner's ragged last round (see `_kernel`).
            last = owner + (owner_batches - 1) * num_owners
            owner_batches = owner_batches - jnp.where(last >= live_batches, 1, 0)
    else:
        owner_batches = jnp.int32(batches_per_owner)
    num_atoms = owner_batches * atoms_per_batch
    if stage_hbm_ref is not None:
        assert stage_layout is not None
        stage = functools.partial(
            _stage_sequence,
            stage_hbm_ref,
            stage_vmem_ref,
            stage_sem,
            ((nope_hbm_ref, stage_nope), (rope_hbm_ref, stage_rope)),
            stage_layout,
            lax.axis_index(subcore_axis_name),
            stage_offset,
        )
        if live_hbm_ref is None:
            stage()
        else:
            # A gather with no live row stages nothing. `live_batches` is the
            # same on every subcore, as the stage's subcore barrier needs.
            pl.when(live_batches > 0)(stage)

    def batch_of(j):
        return lax.shift_right_logical(j, log_atoms)

    def atom_in_batch(j):
        return jnp.bitwise_and(j, atoms_per_batch - 1)

    def global_atom(j):
        return (owner + batch_of(j) * num_owners) * atoms_per_batch + atom_in_batch(j)

    def slot(j):
        return jnp.bitwise_and(j, ring_slots - 1)

    def idx_copy(b):
        half = jnp.bitwise_and(b, 1)
        return pltpu.make_async_copy(
            indices_hbm_ref.at[batch_offset + owner + b * num_owners],
            idx_buf.at[pl.ds(half * batch_rows, batch_rows)],
            idx_sem.at[half],
        )

    def gather_copies(j, nope_src=nope_hbm_ref, rope_src=rope_hbm_ref):
        half = jnp.bitwise_and(batch_of(j), 1)
        idx = idx_buf.at[pl.ds(half * batch_rows + atom_in_batch(j) * rows, rows)]
        return (
            pltpu.make_async_copy(
                nope_src.at[idx], nope_buf.at[slot(j)], gather_sem.at[0, slot(j)]
            ),
            pltpu.make_async_copy(
                rope_src.at[idx], rope_buf.at[slot(j)], gather_sem.at[1, slot(j)]
            ),
        )

    def for_gathers(j, op):
        """Starts (`op="start"`) or waits atom j's gathers, from its source."""
        if stage_hbm_ref is None:
            for copy in gather_copies(j):
                getattr(copy, op)()
            return
        assert stage_layout is not None
        row = lax.shift_right_logical(global_atom(j), stage_layout.log_atoms_per_row)
        staged = stage_layout.load(stage_vmem_ref, stage_layout.flags_at + row) != 0

        @pl.when(staged)
        def _():
            for copy in gather_copies(j, stage_nope, stage_rope):
                getattr(copy, op)()

        @pl.when(jnp.logical_not(staged))
        def _():
            for copy in gather_copies(j):
                getattr(copy, op)()

    def nope_write(j):
        return pltpu.make_async_copy(
            nope_buf.at[slot(j)],
            nope_out_hbm_ref.at[pl.ds(global_atom(j) * rows, rows)],
            src_sem=nope_out_sem.at[slot(j)],
        )

    def rope_write(j):
        half = jnp.bitwise_and(j, 1)
        if rope_packed_row_atoms:
            # Atom a of a query row (keys [64 a, 64 a + 64)) owns the low lanes
            # of the row's ROPE rows 16 a.. in the first half of the row's
            # atoms, the high lanes of rows 16 (a - A / 2).. in the second.
            atom = global_atom(j)
            row = lax.shift_right_logical(atom, rope_packed_row_atoms.bit_length() - 1)
            a = jnp.bitwise_and(atom, rope_packed_row_atoms - 1)
            half_atoms = rope_packed_row_atoms // 2
            lanes = ROPE_PACKING * rope_words
            return pltpu.make_async_copy(
                rope_out_buf.at[half, :, pl.ds(0, lanes)],
                rope_out_hbm_ref.at[
                    pl.ds(
                        row * (half_atoms * QUADS_PER_ATOM)
                        + jnp.bitwise_and(a, half_atoms - 1) * QUADS_PER_ATOM,
                        QUADS_PER_ATOM,
                    ),
                    pl.ds(
                        pl.multiple_of(
                            lax.shift_right_logical(a, half_atoms.bit_length() - 1)
                            * lanes,
                            lanes,
                        ),
                        lanes,
                    ),
                ],
                src_sem=rope_out_sem.at[half],
            )
        return pltpu.make_async_copy(
            rope_out_buf.at[half],
            rope_out_hbm_ref.at[pl.ds(global_atom(j) * QUADS_PER_ATOM, QUADS_PER_ATOM)],
            src_sem=rope_out_sem.at[half],
        )

    def start_gather(j):
        a = atom_in_batch(j)
        b = batch_of(j)

        @pl.when((a == 0) & (b > 0))
        def _():
            idx_copy(b).wait()

        # Prefetch the next batch's indices into the other half once every
        # gather still reading it (the previous batch's) has been waited.
        # Atom b*A + K is started inside step(b*A + 1), after the waits on
        # atoms up to b*A + 1, so batch b-1's gathers are all done. This needs
        # A > K (the caller's `atoms_per_batch > ring_slots` gate): otherwise
        # a == K never occurs within a batch and the prefetch is never issued.
        @pl.when((a == ring_slots) & (b + 1 < owner_batches))
        def _():
            idx_copy(b + 1).start()

        for_gathers(j, "start")

    @pl.when(num_atoms > 0)
    def _run():
        first = idx_copy(jnp.int32(0))
        first.start()
        # Packed ROPE writes only the filled bands.
        for half in range(0 if rope_packed_row_atoms else 2):
            for row in range(QUADS_PER_ATOM):
                for band in range(ROPE_PACKING, 128 // rope_words):
                    rope_out_buf[
                        half, pl.ds(row, 1), pl.ds(band * rope_words, rope_words)
                    ] = jnp.zeros((1, rope_words), jnp.uint32)
        first.wait()
        for j in range(ring_slots - 1):
            pl.when(j < num_atoms)(functools.partial(start_gather, jnp.int32(j)))

        def step(j, carry):
            for_gathers(j, "wait")
            nope_write(j).start()

            @pl.when(j >= 2)
            def _():
                rope_write(j - 2).wait_read()

            rope_src = rope_buf.at[slot(j)]
            # The tail bands of `rope_out_buf` are zeroed once, above.
            _rope_transpose_atom(
                lambda rank: rope_src[pl.ds(rank, 1), pl.ds(0, rope_words)],
                rope_out_buf.at[jnp.bitwise_and(j, 1)],
                rope_words,
                zero_tail=False,
            )
            rope_write(j).start()

            # Atom j-1's slot is refilled next: its write-back must have read it.
            @pl.when(j >= 1)
            def _():
                nope_write(j - 1).wait_read()

            pl.when(j + ring_slots - 1 < num_atoms)(
                functools.partial(start_gather, j + ring_slots - 1)
            )
            return carry

        lax.fori_loop(0, num_atoms, step, 0)
        nope_write(num_atoms - 1).wait_read()
        rope_write(num_atoms - 1).wait_read()

        @pl.when(num_atoms >= 2)
        def _():
            rope_write(num_atoms - 2).wait_read()

        # A push stream ignores its destination semaphore (jax's SparseCore
        # `_dma_start_lowering_rule` warns that it does), so a write wait
        # cannot name one copy: it waits for the subcore's outstanding stream
        # writes. The per-atom `.wait()` this ring used before relied on the
        # same wait; here one per stream, after the last copy, orders every
        # write-back before the HBM consumer runs.
        nope_write(num_atoms - 1).wait_write()
        rope_write(num_atoms - 1).wait_write()


@dataclasses.dataclass(frozen=True)
class _RingPlan:
    num_cores: int
    num_subcores: int
    atoms_per_batch: int  # clamped to the owners' share of out_size
    use_ring: bool
    fallback: tuple[Any, ...] | None  # warning_once args when the ring falls back

    @property
    def num_owners(self) -> int:
        return self.num_cores * self.num_subcores


def _ring_plan(
    out_size: int, atoms_per_batch: int, ring_slots: int, rope_words: int
) -> _RingPlan:
    """Whether `dsa_gather_native_sc` serves these static shapes with the ring."""
    tpu_info = pltpu.get_tpu_info()
    sc_info = tpu_info.sparse_core if tpu_info is not None else None
    if sc_info is not None and sc_info.num_lanes != NUM_LANES:
        raise ValueError(
            f"dsa_gather_native_sc requires a {NUM_LANES}-lane SparseCore, "
            f"got {sc_info.num_lanes}"
        )
    num_cores = sc_info.num_cores if sc_info is not None else NUM_CORES
    num_subcores = sc_info.num_subcores if sc_info is not None else NUM_SUBCORES
    num_owners = num_cores * num_subcores

    max_possible_atoms = out_size // (num_owners * OCCURRENCES_PER_ATOM)
    if atoms_per_batch > max_possible_atoms > 0:
        atoms_per_batch = max_possible_atoms
    occurrences_per_batch = atoms_per_batch * OCCURRENCES_PER_ATOM
    ring_scratch_bytes = 4 * (
        ring_slots * OCCURRENCES_PER_ATOM * (128 + rope_words)
        + 2 * QUADS_PER_ATOM * 128
        + 2 * occurrences_per_batch
    )
    ring_vmem_budget = (
        int(sc_info.vmem_capacity_bytes * 0.8) if sc_info is not None else None
    )
    use_ring = False
    fallback = None
    if ring_slots >= 2 and atoms_per_batch > ring_slots:
        if atoms_per_batch & (atoms_per_batch - 1) != 0:
            fallback = (
                (
                    "dsa_gather_native_sc falling back to emit_pipeline: "
                    "clamped atoms_per_batch=%d is not a power of two "
                    "(ring_slots=%d, out_size=%d)."
                ),
                atoms_per_batch,
                ring_slots,
                out_size,
            )
        elif tpu_info is not None and tpu_info.generation != 7:
            fallback = (
                (
                    "dsa_gather_native_sc falling back to emit_pipeline: "
                    "DMA ring is only validated on generation-7 TPUs "
                    "(got generation=%s, ring_slots=%d, atoms_per_batch=%d)."
                ),
                tpu_info.generation,
                ring_slots,
                atoms_per_batch,
            )
        elif ring_vmem_budget is not None and ring_scratch_bytes > ring_vmem_budget:
            fallback = (
                (
                    "dsa_gather_native_sc falling back to emit_pipeline: "
                    "ring_scratch_bytes=%d exceeds 80%% subcore VMEM budget=%d "
                    "(ring_slots=%d, atoms_per_batch=%d, rope_words=%d)."
                ),
                ring_scratch_bytes,
                ring_vmem_budget,
                ring_slots,
                atoms_per_batch,
                rope_words,
            )
        else:
            use_ring = True
    return _RingPlan(num_cores, num_subcores, atoms_per_batch, use_ring, fallback)


def serves_with_ring(
    out_size: int, atoms_per_batch: int, ring_slots: int, rope_words: int
) -> bool:
    """Whether `dsa_gather_native_sc` takes the DMA-ring path (and so accepts
    `stage`) for these static arguments on this chip."""
    return _ring_plan(out_size, atoms_per_batch, ring_slots, rope_words).use_ring


def serves_rope_packed(
    out_size: int, atoms_per_batch: int, ring_slots: int, rope_words: int, topk: int
) -> bool:
    """Whether `dsa_gather_native_sc` accepts `rope_packed` for these static
    arguments: the DMA-ring path, two keys' ROPE rows filling one 128-lane row,
    and query rows of a power of two of at least two atoms."""
    row_atoms = topk // OCCURRENCES_PER_ATOM
    return (
        2 * ROPE_PACKING * rope_words == 128
        and topk % OCCURRENCES_PER_ATOM == 0
        and row_atoms >= 2
        and row_atoms & (row_atoms - 1) == 0
        and serves_with_ring(out_size, atoms_per_batch, ring_slots, rope_words)
    )


@functools.partial(
    jax.jit,
    static_argnames=(
        "out_size",
        "atoms_per_batch",
        "wait_mode",
        "serve_pipelined",
        "live_multiple",
        "ring_slots",
        "index_offset",
        "packed_stage_offset",
        "stage_max_pages",
        "rope_packed",
    ),
)
def dsa_gather_native_sc(
    nope_cache: jax.Array,
    rope_cache: jax.Array,
    indices: jax.Array,
    *,
    out_size: int,
    atoms_per_batch: int = 16,
    wait_mode: str = "overlap_rope",
    serve_pipelined: bool = True,
    num_live_indices: jax.Array | None = None,
    live_multiple: int = 1,
    ring_slots: int = 0,
    stage: tuple[jax.Array, jax.Array, jax.Array] | None = None,
    index_offset: int = 0,
    packed_stage: jax.Array | None = None,
    packed_stage_offset: int = 0,
    stage_max_pages: int = 0,
    rope_packed: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Gather explicit native-SC ``uint32`` NOPE and ROPE cache rows.

    ``nope_cache`` has one 128-word row per token. ``rope_cache`` packs
    ``128 // rope_words`` tokens into each 128-word row (e.g. eight 16-word
    64B tokens or four 32-word 128B tokens), with ``rope_words`` derived from
    the cache shapes. The returned ROPE is register-transposed into the grouped
    TensorCore format expected by the shared attention consumer, with any lanes
    past ``4 * rope_words`` zeroed.

    ``num_live_indices`` (traced i32 scalar, optional) gathers only the logical
    batches covering the first ``num_live_indices`` rows; later rows are left
    unwritten. ``live_multiple`` is a static promise that ``num_live_indices``
    is a multiple of it; when that multiple covers whole owner rounds the
    per-owner tail guard is dropped.

    ``ring_slots`` > 0 serves each owner with a hand-rolled DMA ring of that
    many atoms (`_ring_kernel`) instead of the nested ``emit_pipeline``: one
    64-row indirect DMA per cache per atom and ``ring_slots - 1`` atoms of
    gathers in flight across owner batches. Bit-identical output; ``wait_mode``
    and ``serve_pipelined`` are then unused. ``ring_slots`` must be ``0``
    (disabled) or a power of two ``>= 2``; when ``atoms_per_batch <= ring_slots``
    (e.g. small decode chunks), ``atoms_per_batch`` is not a power of two after
    the divisor fit below, the chip is not a generation-7 TPU, or ring scratch
    exceeds 80% of subcore VMEM, the ``emit_pipeline`` path is used (logging a
    one-time warning for unexpected fallbacks).

    ``stage`` = ``(pages, num_pages, rows)`` (traced; DMA-ring path only)
    stages one sequence: each SparseCore copies the cache pages
    ``pages[:num_pages]`` (i32[max_pages], physical ids in the sequence's
    page order; ``nope_cache`` must then be ``[pages, page_size, 128]``) into
    its shared VMEM, and every query row ``q`` with ``rows[q] != 0``
    (i32[query]) gathers from there: its ``indices`` are positions in the
    sequence (``< num_pages * page_size``) instead of cache rows. Other rows
    gather from HBM as usual. Same output bytes; when a chunk's rows pick
    repeatedly from one sequence, the stage replaces their random HBM reads
    with one copy of the sequence.

    ``index_offset`` (static) gathers ``indices.reshape(-1)[index_offset :
    index_offset + out_size]``, so several gathers can read one index table;
    it must be a multiple of the gather's logical batch. ``packed_stage``
    (i32 vector) is ``stage`` prebuilt in `StageLayout` format for
    ``stage_max_pages`` pages and ``out_size // indices.shape[1]`` query rows,
    starting at element ``packed_stage_offset``; at most one of ``stage`` and
    ``packed_stage`` is given.

    ``rope_packed`` (DMA-ring path; ``indices`` rows a power of two of at
    least two atoms; ``4 * rope_words == 64``) drops the grouped ROPE's zero
    tail lanes: the first half of a query row's occurrences fill the low 64
    lanes of its ``topk / 8`` output rows as above, the second half the high
    lanes (occurrence ``topk / 2 + i`` of the row where the grouped layout
    puts occurrence ``i``). Half the bytes.
    """
    if wait_mode not in ("overlap_rope", "before_rope"):
        raise ValueError(f"unknown {wait_mode=}")
    if ring_slots != 0 and (ring_slots < 2 or (ring_slots & (ring_slots - 1)) != 0):
        raise ValueError(f"ring_slots ({ring_slots}) must be 0 or a power of two >= 2")
    if nope_cache.dtype != jnp.uint32 or nope_cache.shape[-1] != 128:
        raise ValueError("native-SC NOPE must be explicit uint32[...,128]")
    if rope_cache.dtype != jnp.uint32 or rope_cache.shape[-1] != 128:
        raise ValueError("native-SC ROPE must be banded uint32[...,128]")
    if indices.dtype != jnp.int32 or indices.ndim != 2:
        raise ValueError("indices must be int32[query, topk]")
    if index_offset < 0 or indices.size < index_offset + out_size:
        raise ValueError(
            f"indices has {indices.size} values, expected at least "
            f"{index_offset} + {out_size}"
        )
    if stage is not None and packed_stage is not None:
        raise ValueError("give at most one of stage and packed_stage")

    nope_rows_view = nope_cache.reshape(-1, 128)
    num_tokens = nope_rows_view.shape[0]
    if num_tokens <= 0 or rope_cache.size % num_tokens != 0:
        raise ValueError(
            f"ROPE cache ({rope_cache.size} words) must divide evenly across "
            f"NOPE tokens ({num_tokens})"
        )
    rope_words = rope_cache.size // num_tokens
    if (
        rope_words <= 0
        or rope_words % NUM_LANES != 0
        or ROPE_PACKING * rope_words > 128
        or 128 % rope_words != 0
    ):
        raise ValueError(
            f"derived rope_words ({rope_words}) must be a positive multiple of "
            f"{NUM_LANES} dividing 128 with {ROPE_PACKING} * rope_words <= 128"
        )
    rope_rows_view = rope_cache.reshape(-1, rope_words)

    plan = _ring_plan(out_size, atoms_per_batch, ring_slots, rope_words)
    row_atoms = indices.shape[1] // OCCURRENCES_PER_ATOM
    if rope_packed and not serves_rope_packed(
        out_size, atoms_per_batch, ring_slots, rope_words, indices.shape[1]
    ):
        raise ValueError(
            "rope_packed needs the DMA-ring gather, 16-word ROPE rows and a "
            "top-k of a power of two of at least two atoms "
            f"(use_ring={plan.use_ring}, rope_words={rope_words}, "
            f"topk={indices.shape[1]})"
        )
    rope_out_per_row = 2 * ROPE_PACKING if rope_packed else ROPE_PACKING
    num_owners = plan.num_owners
    num_cores, num_subcores = plan.num_cores, plan.num_subcores
    atoms_per_batch = plan.atoms_per_batch
    if atoms_per_batch <= 0:
        raise ValueError(
            f"atoms_per_batch ({atoms_per_batch}) must be > 0 "
            f"(out_size={out_size}, num_owners={num_owners})"
        )

    occurrences_per_batch = atoms_per_batch * OCCURRENCES_PER_ATOM
    owner_batch_size = num_owners * occurrences_per_batch
    if out_size % owner_batch_size != 0:
        raise ValueError(
            f"out_size ({out_size}) must be divisible by num_owners * "
            f"occurrences_per_batch ({owner_batch_size})"
        )
    num_batches = out_size // occurrences_per_batch
    batches_per_owner = num_batches // num_owners
    if index_offset % occurrences_per_batch or indices.size % occurrences_per_batch:
        raise ValueError(
            f"index_offset ({index_offset}) and indices size ({indices.size}) must "
            f"be multiples of the logical batch ({occurrences_per_batch})"
        )
    batch_offset = index_offset // occurrences_per_batch
    live = num_live_indices is not None
    use_ring = plan.use_ring
    if plan.fallback is not None:
        logger.warning_once(*plan.fallback)
    stage_layout = None
    if stage is not None or packed_stage is not None:
        query_rows = out_size // indices.shape[1]
        if stage is not None:
            max_pages = stage[0].shape[0]
            if stage[2].shape != (query_rows,):
                raise ValueError(f"stage rows must be i32[{query_rows}]")
        else:
            max_pages = stage_max_pages
        page_rows = nope_cache.shape[1] if nope_cache.ndim == 3 else 0
        atoms_per_row = indices.shape[1] // OCCURRENCES_PER_ATOM
        stage_bytes = 4 * max_pages * page_rows * (128 + rope_words)
        if not use_ring:
            raise ValueError("stage needs the DMA-ring gather (ring_slots >= 2)")
        if page_rows % STAGE_UNIT_ROWS or page_rows & (page_rows - 1):
            raise ValueError(
                f"stage needs a [pages, page_size, 128] NOPE cache with a "
                f"power-of-two page_size multiple of {STAGE_UNIT_ROWS}, got "
                f"{nope_cache.shape}"
            )
        if indices.shape[1] % OCCURRENCES_PER_ATOM or atoms_per_row & (
            atoms_per_row - 1
        ):
            raise ValueError(
                f"stage needs top-k ({indices.shape[1]}) to be a power-of-two "
                f"multiple of {OCCURRENCES_PER_ATOM}"
            )
        if max_pages <= 0 or stage_bytes > STAGE_SPMEM_BYTES:
            raise ValueError(
                f"stage of {max_pages} pages x {page_rows} rows takes "
                f"{stage_bytes} bytes of shared VMEM (cap {STAGE_SPMEM_BYTES})"
            )
        stage_layout = StageLayout(
            max_pages=max_pages,
            page_rows=page_rows,
            num_rows=query_rows,
            log_atoms_per_row=atoms_per_row.bit_length() - 1,
        )
        if packed_stage is not None and (
            packed_stage.dtype != jnp.int32
            or packed_stage.ndim != 1
            or packed_stage_offset < 0
            or packed_stage.size < packed_stage_offset + stage_layout.size
        ):
            raise ValueError(
                f"packed_stage {packed_stage.shape}/{packed_stage.dtype} must be "
                f"an i32 vector holding {stage_layout.size} values from "
                f"{packed_stage_offset}"
            )
    # Logged once per gather configuration (not per token bucket), so a bug
    # report shows which gather served it.
    logger.info_once(
        "dsa_gather_native_sc: %s gather (ring_slots=%d, atoms_per_batch=%d, "
        "rope_words=%d).",
        "DMA-ring" if use_ring else "emit_pipeline",
        ring_slots,
        atoms_per_batch,
        rope_words,
    )
    if use_ring:
        scratch_types: dict[str, Any] = {
            "nope_buf": pltpu.VMEM((ring_slots, OCCURRENCES_PER_ATOM, 128), jnp.uint32),
            "rope_buf": pltpu.VMEM(
                (ring_slots, OCCURRENCES_PER_ATOM, rope_words), jnp.uint32
            ),
            "rope_out_buf": pltpu.VMEM((2, QUADS_PER_ATOM, 128), jnp.uint32),
            "idx_buf": pltpu.VMEM((2 * occurrences_per_batch,), jnp.int32),
            "gather_sem": pltpu.SemaphoreType.DMA((2, ring_slots)),
            "nope_out_sem": pltpu.SemaphoreType.DMA((ring_slots,)),
            "rope_out_sem": pltpu.SemaphoreType.DMA((2,)),
            "idx_sem": pltpu.SemaphoreType.DMA((2,)),
        }
        operands = [
            nope_rows_view,
            rope_rows_view,
            indices.reshape(-1, occurrences_per_batch),
        ]
    else:
        scratch_types = {"sem_ref": pltpu.SemaphoreType.DMA((ROPE_PACKING,))}
        operands = [
            nope_rows_view,
            rope_rows_view,
            indices.reshape(-1, atoms_per_batch, ROPE_PACKING, NUM_LANES),
        ]
    guard_tail = False
    if live:
        # Live logical batches = cdiv(num_live_indices, occurrences/batch),
        # clamped to the static count; per-owner trip = cdiv(live, num_owners).
        live_b = jnp.clip(
            (jnp.asarray(num_live_indices, jnp.int32) + occurrences_per_batch - 1)
            // occurrences_per_batch,
            0,
            num_batches,
        )
        owner_b = (live_b + num_owners - 1) // num_owners
        # Lanes [0,16) = live logical batches, [16,32) = per-owner grid length.
        live_vec = jnp.concatenate(
            [
                jnp.full((NUM_LANES,), live_b, jnp.int32),
                jnp.full((NUM_LANES,), owner_b, jnp.int32),
            ]
        )
        operands.append(live_vec)
        scratch_types["live_vmem_ref"] = pltpu.VMEM((2 * NUM_LANES,), jnp.int32)
        scratch_types["live_sem_ref"] = pltpu.SemaphoreType.DMA((1,))
        # Per-owner guard is needed only if a live count can leave a ragged
        # last round, i.e. unless the caller promises num_live_indices is a
        # multiple of num_owners * occurrences_per_batch (at topk=2048,
        # atoms=1: 32 * 64 = 2048 = one token, so decode needs no guard).
        guard_tail = live_multiple % owner_batch_size != 0
    if stage_layout is not None:
        operands.append(
            packed_stage
            if stage is None
            else stage_layout.pack(stage[0], stage[1], stage[2])
        )
        stage_tokens = stage_layout.max_pages * stage_layout.page_rows
        scratch_types["stage_vmem_ref"] = pltpu.VMEM((stage_layout.size,), jnp.int32)
        scratch_types["stage_sem"] = pltpu.SemaphoreType.DMA((3,))
        scratch_types["stage_nope"] = pltpu.VMEM_SHARED((stage_tokens, 128), jnp.uint32)
        scratch_types["stage_rope"] = pltpu.VMEM_SHARED(
            (stage_tokens, rope_words), jnp.uint32
        )
    mesh = plsc.VectorSubcoreMesh(
        num_cores=num_cores,
        num_subcores=num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    if use_ring:
        body: Any = functools.partial(
            _ring_kernel,
            core_axis_name=mesh.core_axis_name,
            subcore_axis_name=mesh.subcore_axis_name,
            num_owners=num_owners,
            atoms_per_batch=atoms_per_batch,
            batches_per_owner=batches_per_owner,
            ring_slots=ring_slots,
            guard_tail=guard_tail,
            rope_words=rope_words,
            stage_layout=stage_layout,
            stage_offset=packed_stage_offset if stage is None else 0,
            batch_offset=batch_offset,
            rope_packed_row_atoms=row_atoms if rope_packed else 0,
        )
    else:
        body = functools.partial(
            _kernel,
            core_axis_name=mesh.core_axis_name,
            subcore_axis_name=mesh.subcore_axis_name,
            num_owners=num_owners,
            atoms_per_batch=atoms_per_batch,
            batches_per_owner=batches_per_owner,
            wait_mode=wait_mode,
            serve_pipelined=serve_pipelined,
            guard_tail=guard_tail,
            rope_words=rope_words,
            batch_offset=batch_offset,
        )
    if live or stage_layout is not None:
        inner = body

        def body(nope, rope, idx, *extra_and_outs, **scr):
            extra = list(extra_and_outs[:-2])
            kw = {}
            if live:
                kw["live_hbm_ref"] = extra.pop(0)
            if stage_layout is not None:
                kw["stage_hbm_ref"] = extra.pop(0)
            assert not extra
            nope_o, rope_o = extra_and_outs[-2:]
            return inner(nope, rope, idx, nope_o, rope_o, **kw, **scr)

    mode_tag = (
        f"ring{ring_slots}"
        if use_ring
        else f"{wait_mode}_{'pipe' if serve_pipelined else 'nopipe'}"
    )
    return core_map_helper.kernel(
        body,
        out_type=(
            jax.ShapeDtypeStruct((out_size, 128), jnp.uint32),
            jax.ShapeDtypeStruct((out_size // rope_out_per_row, 128), jnp.uint32),
        ),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=False,
            needs_layout_passes=True,
            disable_bounds_checks=True,
        ),
        scratch_types=scratch_types,
        mesh=mesh,
        name=(
            f"sc_native_sc_gather_a{atoms_per_batch}_rw{rope_words}_{mode_tag}"
            f"{'_live' if live else ''}{'_stg' if stage_layout is not None else ''}"
            f"{'_rp' if rope_packed else ''}"
        ),
    )(*operands)
