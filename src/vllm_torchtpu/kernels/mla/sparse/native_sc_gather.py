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
        lambda batch: (owner + batch * num_owners, 0, 0, 0),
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


def supports_quarter_batches(num_queries: int) -> bool:
    """Four batches per query must fill complete SparseCore owner rounds."""
    info = pltpu.get_tpu_info()
    if info is None or info.generation != 7 or info.sparse_core is None:
        return False
    owners = info.sparse_core.num_cores * info.sparse_core.num_subcores
    return owners % 4 == 0 and (4 * num_queries) % owners == 0


def _rotate_owner(owner, batch):
    """Cycle through all four quarters, visiting opposite halves first."""
    flip = 2 * (batch & 1) + (lax.shift_right_logical(batch, 1) & 1)
    return owner ^ flip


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
    atom_live_vmem_ref: Any = None,
    atom_live_sem_ref: Any = None,
    *,
    core_axis_name: str,
    subcore_axis_name: str,
    num_owners: int,
    atoms_per_batch: int,
    batches_per_owner: int,
    ring_slots: int,
    live_hbm_ref: Any = None,
    atom_live_hbm_ref: Any = None,
    rotate_owners: bool = False,
    guard_tail: bool = False,
    rope_words: int = ROPE_WORDS,
):
    """`_kernel` with a hand-rolled `ring_slots`-deep DMA ring.

    Each owner walks its atoms in one flat loop. Atom j's 64 rows arrive as one
    indirect NOPE and one indirect ROPE DMA (indices read from VMEM), and while
    atom j is written back the gathers of atoms j+1 .. j+ring_slots-1 stay in
    flight across owner-batch boundaries (no per-batch pipeline restart). Index
    blocks are double-buffered per owner batch.

    With `atom_live_hbm_ref` (i32[num_atoms + NUM_LANES], nonzero = the atom
    holds at least one live row) a dead atom issues no gather and no
    write-back, so its output rows are left unwritten; every wait is paired
    with the liveness of the atom whose DMA it retires.
    """
    rows = OCCURRENCES_PER_ATOM
    batch_rows = atoms_per_batch * rows
    log_atoms = atoms_per_batch.bit_length() - 1
    owner = lax.axis_index((core_axis_name, subcore_axis_name))

    def logical_batch(b):
        if rotate_owners:
            # Spread each query's live prefix across four owners over time.
            return _rotate_owner(owner, b) + b * num_owners
        return owner + b * num_owners

    if live_hbm_ref is not None:
        live_batches, owner_batches = _load_live_counts(
            live_hbm_ref, live_vmem_ref, live_sem_ref
        )
        if guard_tail:
            # Drop this owner's ragged last round (see `_kernel`).
            last = logical_batch(owner_batches - 1)
            owner_batches = owner_batches - jnp.where(last >= live_batches, 1, 0)
    else:
        owner_batches = jnp.int32(batches_per_owner)
    num_atoms = owner_batches * atoms_per_batch
    if atom_live_hbm_ref is not None:
        cp = pltpu.make_async_copy(
            atom_live_hbm_ref, atom_live_vmem_ref, atom_live_sem_ref.at[0]
        )
        cp.start()
        cp.wait()

    def batch_of(j):
        return lax.shift_right_logical(j, log_atoms)

    def atom_in_batch(j):
        return jnp.bitwise_and(j, atoms_per_batch - 1)

    def global_atom(j):
        return logical_batch(batch_of(j)) * atoms_per_batch + atom_in_batch(j)

    def slot(j):
        return jnp.bitwise_and(j, ring_slots - 1)

    def is_live(j):
        # Lane 0 of a dynamic 16-lane window (SC scalar loads need SMEM).
        # Clamp: callers probe j - 1 / j - 2 under a `j >= k` guard.
        g = global_atom(jnp.maximum(j, 0))
        return atom_live_vmem_ref[pl.ds(g, NUM_LANES)][0] != 0

    def when_live(j, *, lag=0, in_bounds=False):
        # Avoid even tracing the lagged atom index without a mask.
        target = j - lag if atom_live_hbm_ref is not None and lag else j
        cond = j >= lag if lag and not in_bounds else None
        if atom_live_hbm_ref is None:
            if cond is None:
                return lambda f: f()
            return pl.when(cond)
        live = is_live(target)
        return pl.when(live if cond is None else jnp.logical_and(cond, live))

    def idx_copy(b):
        half = jnp.bitwise_and(b, 1)
        return pltpu.make_async_copy(
            indices_hbm_ref.at[logical_batch(b)],
            idx_buf.at[pl.ds(half * batch_rows, batch_rows)],
            idx_sem.at[half],
        )

    def gather_copies(j):
        half = jnp.bitwise_and(batch_of(j), 1)
        idx = idx_buf.at[pl.ds(half * batch_rows + atom_in_batch(j) * rows, rows)]
        return (
            pltpu.make_async_copy(
                nope_hbm_ref.at[idx], nope_buf.at[slot(j)], gather_sem.at[0, slot(j)]
            ),
            pltpu.make_async_copy(
                rope_hbm_ref.at[idx], rope_buf.at[slot(j)], gather_sem.at[1, slot(j)]
            ),
        )

    def nope_write(j):
        return pltpu.make_async_copy(
            nope_buf.at[slot(j)],
            nope_out_hbm_ref.at[pl.ds(global_atom(j) * rows, rows)],
            src_sem=nope_out_sem.at[slot(j)],
        )

    def rope_write(j):
        half = jnp.bitwise_and(j, 1)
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

        @when_live(j)
        def _():
            for copy in gather_copies(j):
                copy.start()

    @pl.when(num_atoms > 0)
    def _run():
        first = idx_copy(jnp.int32(0))
        first.start()
        for half in range(2):
            for row in range(QUADS_PER_ATOM):
                for band in range(ROPE_PACKING, 128 // rope_words):
                    rope_out_buf[
                        half, pl.ds(row, 1), pl.ds(band * rope_words, rope_words)
                    ] = jnp.zeros((1, rope_words), jnp.uint32)
        first.wait()
        for j in range(ring_slots - 1):
            pl.when(j < num_atoms)(functools.partial(start_gather, jnp.int32(j)))

        def step(j, carry):
            @when_live(j)
            def _():
                for copy in gather_copies(j):
                    copy.wait()
                nope_write(j).start()

            @when_live(j, lag=2)
            def _():
                rope_write(j - 2).wait_read()

            @when_live(j)
            def _():
                rope_src = rope_buf.at[slot(j)]
                # The tail bands of `rope_out_buf` are zeroed once, above.
                _rope_transpose_atom(
                    lambda rank: rope_src[pl.ds(rank, 1), pl.ds(0, rope_words)],
                    rope_out_buf.at[jnp.bitwise_and(j, 1)],
                    rope_words,
                    zero_tail=False,
                )
                rope_write(j).start()

            # Atom j-1's VMEM slot can be reused once its read finishes.
            @when_live(j, lag=1)
            def _():
                nope_write(j - 1).wait_read()

            pl.when(j + ring_slots - 1 < num_atoms)(
                functools.partial(start_gather, j + ring_slots - 1)
            )
            return carry

        lax.fori_loop(0, num_atoms, step, 0)

        # _run only runs for a nonempty owner round.
        @when_live(num_atoms, lag=1, in_bounds=True)
        def _():
            nope_write(num_atoms - 1).wait_read()
            rope_write(num_atoms - 1).wait_read()

        @when_live(num_atoms, lag=2)
        def _():
            rope_write(num_atoms - 2).wait_read()

        # Fence all push-stream writes before the HBM consumer can run.
        # A dead last atom does not imply the earlier writes are complete.
        nope_write(num_atoms - 1).wait_write()
        rope_write(num_atoms - 1).wait_write()


@functools.partial(
    jax.jit,
    static_argnames=(
        "out_size",
        "atoms_per_batch",
        "wait_mode",
        "serve_pipelined",
        "live_multiple",
        "ring_slots",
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
    live_row_counts: jax.Array | None = None,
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

    ``live_row_counts`` (traced i32[query], optional) promises that row ``q``
    of ``indices`` holds its live entries in the first ``live_row_counts[q]``
    slots. On the DMA-ring path a 64-row atom with no live slot then issues no
    gather or write-back DMA and its output rows are left unwritten, so the
    consumer must ignore slots past the count; atoms holding live slots are
    gathered in full. Ignored on the ``emit_pipeline`` path.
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
    if indices.size != out_size:
        raise ValueError(f"indices has {indices.size} values, expected {out_size}")

    if live_row_counts is not None and (
        live_row_counts.dtype != jnp.int32 or live_row_counts.shape != indices.shape[:1]
    ):
        raise ValueError("live_row_counts must be int32[query]")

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
    live = num_live_indices is not None
    num_atoms_total = out_size // OCCURRENCES_PER_ATOM
    atom_mask = (
        live_row_counts is not None and indices.shape[1] % OCCURRENCES_PER_ATOM == 0
    )
    ring_scratch_bytes = 4 * (
        ring_slots * OCCURRENCES_PER_ATOM * (128 + rope_words)
        + 2 * QUADS_PER_ATOM * 128
        + 2 * occurrences_per_batch
    )
    atom_mask_bytes = 4 * (num_atoms_total + NUM_LANES)
    ring_vmem_budget = (
        int(sc_info.vmem_capacity_bytes * 0.8) if sc_info is not None else None
    )
    use_ring = False
    if ring_slots >= 2 and atoms_per_batch > ring_slots:
        if atoms_per_batch & (atoms_per_batch - 1) != 0:
            logger.warning_once(
                "dsa_gather_native_sc falling back to emit_pipeline: "
                "clamped atoms_per_batch=%d is not a power of two "
                "(ring_slots=%d, out_size=%d).",
                atoms_per_batch,
                ring_slots,
                out_size,
            )
        elif tpu_info is not None and tpu_info.generation != 7:
            logger.warning_once(
                "dsa_gather_native_sc falling back to emit_pipeline: "
                "DMA ring is only validated on generation-7 TPUs "
                "(got generation=%s, ring_slots=%d, atoms_per_batch=%d).",
                tpu_info.generation,
                ring_slots,
                atoms_per_batch,
            )
        elif ring_vmem_budget is not None and ring_scratch_bytes > ring_vmem_budget:
            logger.warning_once(
                "dsa_gather_native_sc falling back to emit_pipeline: "
                "ring_scratch_bytes=%d exceeds 80%% subcore VMEM budget=%d "
                "(ring_slots=%d, atoms_per_batch=%d, rope_words=%d).",
                ring_scratch_bytes,
                ring_vmem_budget,
                ring_slots,
                atoms_per_batch,
                rope_words,
            )
        else:
            use_ring = True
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
            indices.reshape(num_batches, occurrences_per_batch),
        ]
    else:
        scratch_types = {"sem_ref": pltpu.SemaphoreType.DMA((ROPE_PACKING,))}
        operands = [
            nope_rows_view,
            rope_rows_view,
            indices.reshape(num_batches, atoms_per_batch, ROPE_PACKING, NUM_LANES),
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
    # Drop the mask if it would not fit beside the ring scratch.
    atom_mask = (
        atom_mask
        and use_ring
        and (
            ring_vmem_budget is None
            or ring_scratch_bytes + atom_mask_bytes <= ring_vmem_budget
        )
    )
    if atom_mask:
        assert live_row_counts is not None
        # Global atom g covers flat index rows [64 g, 64 g + 64): query row
        # g // atoms_per_row, its first slot (g % atoms_per_row) * 64.
        atoms_per_row = indices.shape[1] // OCCURRENCES_PER_ATOM
        first_slot = jnp.arange(atoms_per_row, dtype=jnp.int32) * OCCURRENCES_PER_ATOM
        counts = jnp.asarray(live_row_counts, jnp.int32).reshape(-1, 1)
        atom_live = (first_slot[None, :] < counts).astype(jnp.int32).reshape(-1)
        # Pad so a 16-lane window at the last atom stays in bounds.
        operands.append(jnp.pad(atom_live, (0, NUM_LANES)))
        scratch_types["atom_live_vmem_ref"] = pltpu.VMEM(
            (num_atoms_total + NUM_LANES,), jnp.int32
        )
        scratch_types["atom_live_sem_ref"] = pltpu.SemaphoreType.DMA((1,))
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
            rotate_owners=(
                atom_mask
                and indices.shape[1] == 4 * occurrences_per_batch
                and num_owners % 4 == 0
            ),
            guard_tail=guard_tail,
            rope_words=rope_words,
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
        )
    inner: Callable[..., Any] = body
    if live and atom_mask:

        def body(nope, rope, idx, live_hbm, atom_hbm, nope_o, rope_o, **scr):
            return inner(
                nope,
                rope,
                idx,
                nope_o,
                rope_o,
                live_hbm_ref=live_hbm,
                atom_live_hbm_ref=atom_hbm,
                **scr,
            )

    elif live:

        def body(nope, rope, idx, live_hbm, nope_o, rope_o, **scr):
            return inner(nope, rope, idx, nope_o, rope_o, live_hbm_ref=live_hbm, **scr)

    elif atom_mask:

        def body(nope, rope, idx, atom_hbm, nope_o, rope_o, **scr):
            return inner(
                nope, rope, idx, nope_o, rope_o, atom_live_hbm_ref=atom_hbm, **scr
            )

    mode_tag = (
        f"ring{ring_slots}_src"
        if use_ring
        else f"{wait_mode}_{'pipe' if serve_pipelined else 'nopipe'}"
    )
    return core_map_helper.kernel(
        body,
        out_type=(
            jax.ShapeDtypeStruct((out_size, 128), jnp.uint32),
            jax.ShapeDtypeStruct((out_size // ROPE_PACKING, 128), jnp.uint32),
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
            f"{'_live' if live else ''}{'_atoms' if atom_mask else ''}"
        ),
    )(*operands)
