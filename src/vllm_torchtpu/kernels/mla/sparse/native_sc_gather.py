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
    # NoPE-only gather (`rope_hbm_ref is None`): no RoPE inputs or output.
    nope_only = rope_hbm_ref is None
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

            nope_copies = []
            for stream in range(ROPE_PACKING):
                copy = pltpu.make_async_copy(
                    nope_inputs[stream],
                    nope_out_hbm_ref.at[destinations(atom, stream), :],
                    sem_ref.at[stream],
                )
                copy.start()
                nope_copies.append(copy)
            if nope_only:
                for copy in nope_copies:
                    copy.wait()
                return
            rope_inputs = refs[ROPE_PACKING : 2 * ROPE_PACKING]
            rope_output = refs[-1]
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
            if nope_only:
                pltpu.emit_pipeline(
                    body,
                    grid=(atoms_per_batch,),
                    in_specs=nope_specs,
                    out_specs=(),
                    no_pipelining=not serve_pipelined,
                )(*([nope_hbm_ref] * ROPE_PACKING))
                return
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
):
    """`_kernel` with a hand-rolled `ring_slots`-deep DMA ring.

    Same owner -> logical batch assignment and output bytes as `_kernel`, but
    each owner walks its atoms in one flat loop: atom j's 64 rows arrive as one
    indirect NOPE and one indirect ROPE DMA (indices read from VMEM), and while
    atom j is written back the gathers of atoms j+1 .. j+ring_slots-1 stay in
    flight across owner-batch boundaries (no per-batch pipeline restart). Index
    blocks are double-buffered per owner batch.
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
            indices_hbm_ref.at[owner + b * num_owners],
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
            nope_out_sem.at[slot(j)],
        )

    def rope_write(j):
        half = jnp.bitwise_and(j, 1)
        return pltpu.make_async_copy(
            rope_out_buf.at[half],
            rope_out_hbm_ref.at[pl.ds(global_atom(j) * QUADS_PER_ATOM, QUADS_PER_ATOM)],
            rope_out_sem.at[half],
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
            for copy in gather_copies(j):
                copy.wait()
            nope_write(j).start()

            @pl.when(j >= 2)
            def _():
                rope_write(j - 2).wait()

            rope_src = rope_buf.at[slot(j)]
            # The tail bands of `rope_out_buf` are zeroed once, above.
            _rope_transpose_atom(
                lambda rank: rope_src[pl.ds(rank, 1), pl.ds(0, rope_words)],
                rope_out_buf.at[jnp.bitwise_and(j, 1)],
                rope_words,
                zero_tail=False,
            )
            rope_write(j).start()

            # Atom j-1's slot is refilled next: its write-back must be done.
            @pl.when(j >= 1)
            def _():
                nope_write(j - 1).wait()

            pl.when(j + ring_slots - 1 < num_atoms)(
                functools.partial(start_gather, j + ring_slots - 1)
            )
            return carry

        lax.fori_loop(0, num_atoms, step, 0)
        nope_write(num_atoms - 1).wait()
        rope_write(num_atoms - 1).wait()

        @pl.when(num_atoms >= 2)
        def _():
            rope_write(num_atoms - 2).wait()


def gather_atoms_per_batch(max_possible_atoms: int, requested: int) -> int:
    """Largest divisor of ``max_possible_atoms`` that is at most ``requested``.

    Every owner serves whole logical batches of ``atoms * OCCURRENCES_PER_ATOM``
    rows, so the atom count must divide the total atoms of ``out_size``. A
    request that already divides it (or exceeds it) is kept (or clamped), so
    only otherwise indivisible sizes change. Returns ``requested`` when it is
    not positive.
    """
    if requested <= 0 or max_possible_atoms <= 0:
        return requested
    for atoms in range(min(requested, max_possible_atoms), 0, -1):
        if max_possible_atoms % atoms == 0:
            return atoms
    return 1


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
    """
    nope, rope = _gather(
        nope_cache,
        rope_cache,
        indices,
        out_size=out_size,
        atoms_per_batch=atoms_per_batch,
        wait_mode=wait_mode,
        serve_pipelined=serve_pipelined,
        num_live_indices=num_live_indices,
        live_multiple=live_multiple,
        ring_slots=ring_slots,
    )
    assert rope is not None
    return nope, rope


@functools.partial(
    jax.jit,
    static_argnames=(
        "out_size",
        "atoms_per_batch",
        "serve_pipelined",
        "live_multiple",
    ),
)
def dsa_gather_native_sc_nope(
    nope_cache: jax.Array,
    indices: jax.Array,
    *,
    out_size: int,
    atoms_per_batch: int = 16,
    serve_pipelined: bool = True,
    num_live_indices: jax.Array | None = None,
    live_multiple: int = 1,
) -> jax.Array:
    """``dsa_gather_native_sc`` for a NoPE-only cache (``qk_rope_head_dim=0``).

    Gathers only the 128-word NOPE rows: no RoPE cache, no RoPE output and no
    register transpose. Same indices, live bound and atom stepping.
    """
    nope, rope = _gather(
        nope_cache,
        None,
        indices,
        out_size=out_size,
        atoms_per_batch=atoms_per_batch,
        wait_mode="before_rope",
        serve_pipelined=serve_pipelined,
        num_live_indices=num_live_indices,
        live_multiple=live_multiple,
    )
    assert rope is None
    return nope


def _gather(
    nope_cache: jax.Array,
    rope_cache: jax.Array | None,
    indices: jax.Array,
    *,
    out_size: int,
    atoms_per_batch: int,
    wait_mode: str,
    serve_pipelined: bool,
    num_live_indices: jax.Array | None,
    live_multiple: int,
    ring_slots: int = 0,
) -> tuple[jax.Array, jax.Array | None]:
    if wait_mode not in ("overlap_rope", "before_rope"):
        raise ValueError(f"unknown {wait_mode=}")
    if ring_slots != 0 and (ring_slots < 2 or (ring_slots & (ring_slots - 1)) != 0):
        raise ValueError(f"ring_slots ({ring_slots}) must be 0 or a power of two >= 2")
    if nope_cache.dtype != jnp.uint32 or nope_cache.shape[-1] != 128:
        raise ValueError("native-SC NOPE must be explicit uint32[...,128]")
    if rope_cache is not None and (
        rope_cache.dtype != jnp.uint32 or rope_cache.shape[-1] != 128
    ):
        raise ValueError("native-SC ROPE must be banded uint32[...,128]")
    if indices.dtype != jnp.int32 or indices.ndim != 2:
        raise ValueError("indices must be int32[query, topk]")
    if indices.size != out_size:
        raise ValueError(f"indices has {indices.size} values, expected {out_size}")

    nope_rows_view = nope_cache.reshape(-1, 128)
    num_tokens = nope_rows_view.shape[0]
    nope_only = rope_cache is None
    if nope_only:
        rope_words = 0
    elif num_tokens <= 0 or rope_cache.size % num_tokens != 0:
        raise ValueError(
            f"ROPE cache ({rope_cache.size} words) must divide evenly across "
            f"NOPE tokens ({num_tokens})"
        )
    else:
        rope_words = rope_cache.size // num_tokens
    if not nope_only and (
        rope_words <= 0
        or rope_words % NUM_LANES != 0
        or ROPE_PACKING * rope_words > 128
        or 128 % rope_words != 0
    ):
        raise ValueError(
            f"derived rope_words ({rope_words}) must be a positive multiple of "
            f"{NUM_LANES} dividing 128 with {ROPE_PACKING} * rope_words <= 128"
        )
    rope_rows_view = None if rope_cache is None else rope_cache.reshape(-1, rope_words)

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
    if max_possible_atoms > 0:
        atoms_per_batch = gather_atoms_per_batch(max_possible_atoms, atoms_per_batch)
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
    ring_scratch_bytes = 4 * (
        ring_slots * OCCURRENCES_PER_ATOM * (128 + rope_words)
        + 2 * QUADS_PER_ATOM * 128
        + 2 * occurrences_per_batch
    )
    ring_vmem_budget = (
        int(sc_info.vmem_capacity_bytes * 0.8) if sc_info is not None else None
    )
    use_ring = False
    if not nope_only and ring_slots >= 2 and atoms_per_batch > ring_slots:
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
            *(() if nope_only else (rope_rows_view,)),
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
    if nope_only:
        return (
            _nope_only_call(
                body,
                live,
                out_size,
                scratch_types,
                mesh,
                atoms_per_batch,
                serve_pipelined,
                operands,
            ),
            None,
        )
    if live:
        inner = body

        def body(nope, rope, idx, live_hbm, nope_o, rope_o, **scr):
            return inner(nope, rope, idx, nope_o, rope_o, live_hbm_ref=live_hbm, **scr)

    mode_tag = (
        f"ring{ring_slots}"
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
            f"{'_live' if live else ''}"
        ),
    )(*operands)


def _nope_only_call(
    body,
    live,
    out_size,
    scratch_types,
    mesh,
    atoms_per_batch,
    serve_pipelined,
    operands,
):
    """Run the gather kernel without RoPE refs (``_kernel`` with None slots)."""
    inner = body
    if live:

        def body(nope, idx, live_hbm, nope_o, **scr):
            return inner(nope, None, idx, nope_o, None, live_hbm_ref=live_hbm, **scr)

    else:

        def body(nope, idx, nope_o, **scr):
            return inner(nope, None, idx, nope_o, None, **scr)

    return core_map_helper.kernel(
        body,
        out_type=jax.ShapeDtypeStruct((out_size, 128), jnp.uint32),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=False,
            needs_layout_passes=True,
            disable_bounds_checks=True,
        ),
        scratch_types=scratch_types,
        mesh=mesh,
        name=(
            f"sc_native_sc_gather_nope_a{atoms_per_batch}_"
            f"{'pipe' if serve_pipelined else 'nopipe'}{'_live' if live else ''}"
        ),
    )(*operands)


# Share of a subcore's VMEM the NoPE ring buffers may take, for any ring: 3
# slots of 272-row atoms (80.3% of a tpu7x subcore's 512 KiB) compile and run.
NOPE_RING_VMEM_SHARE = 0.85


def _nope_ring_bytes(buf_rows: int) -> int:
    """VMEM of a NoPE ring buffer of `buf_rows` rows and its indices."""
    return 4 * buf_rows * (128 + 1)


def nope_ring_fits(buf_rows: int) -> bool:
    """Whether NoPE ring buffers of `buf_rows` rows fit a subcore's VMEM."""
    tpu_info = pltpu.get_tpu_info()
    sc_info = tpu_info.sparse_core if tpu_info is not None else None
    if sc_info is None:
        return True
    return (
        _nope_ring_bytes(buf_rows) <= NOPE_RING_VMEM_SHARE * sc_info.vmem_capacity_bytes
    )


def _nope_ring_kernel(
    nope_hbm_ref: Any,  # u32[cache_rows, 128]
    indices_hbm_ref: Any,  # i32[out_size]
    *io_refs: Any,  # (live counts i32[2 * NUM_LANES],)? then out u32[out_size, 128]
    buf: Any,  # u32[ring rows, 128]: each ring's slots, back to back
    idx_buf: Any,  # i32[ring rows]
    gather_sem: Any,  # DMA[max ring slots]
    write_sem: Any,  # DMA[max ring slots]
    idx_sem: Any,  # DMA[max ring slots]
    live_vmem_ref: Any = None,
    live_sem_ref: Any = None,
    alive_ref: Any = None,  # i32[max ring slots] SMEM, with `skip_dead_atoms`
    core_axis_name: str,
    subcore_axis_name: str,
    num_owners: int,
    rings: tuple[tuple[int, int], ...],
    wide_min_atoms: int,
    live: bool,
    skip_dead_atoms: bool,
):
    """NoPE-only gather served by a DMA ring per owner.

    `rings` holds one or two `(atom_rows, ring_slots)` rings over the same
    output; with two, the second (wider atoms) serves a call whose live bound
    reaches `wide_min_atoms` of its atoms, the first any other call.
    Owner `o` serves atoms `o, o + num_owners, ...` (interleaved, so a live
    bound splits evenly). Atom `j` of an owner, in ring slot `j % ring_slots`:
    its `atom_rows` indices arrive by DMA, one indirect DMA gathers its rows
    and one contiguous DMA writes them back. Index loads run `ring_slots`
    atoms ahead and gathers `ring_slots - 1` atoms ahead of the write-back.
    The loop is unrolled by `ring_slots`, so every slot, semaphore and buffer
    index is static. With `skip_dead_atoms`, an atom whose first index is
    negative is neither gathered nor written back.
    """
    live_hbm_ref, out_hbm_ref = io_refs if live else (None, *io_refs)
    owner = lax.axis_index((core_axis_name, subcore_axis_name))
    out_rows = out_hbm_ref.shape[0]
    # Live atoms of each ring (lanes [0, 16) and [16, 32) of the counts).
    live_atoms = [jnp.int32(out_rows // atom_rows) for atom_rows, _ in rings]
    if live:
        live_atoms = list(_load_live_counts(live_hbm_ref, live_vmem_ref, live_sem_ref))
    serve = functools.partial(
        _nope_ring_serve,
        nope_hbm_ref,
        indices_hbm_ref,
        out_hbm_ref,
        buf,
        idx_buf,
        gather_sem,
        write_sem,
        idx_sem,
        alive_ref,
        owner=owner,
        num_owners=num_owners,
        skip_dead_atoms=skip_dead_atoms,
    )
    if len(rings) == 1:
        serve(live_atoms[0], *rings[0])
        return
    wide = live_atoms[1] >= wide_min_atoms
    pl.when(wide)(lambda: serve(live_atoms[1], *rings[1]))
    pl.when(jnp.logical_not(wide))(lambda: serve(live_atoms[0], *rings[0]))


def _nope_ring_serve(
    nope_hbm_ref: Any,
    indices_hbm_ref: Any,
    out_hbm_ref: Any,
    buf: Any,
    idx_buf: Any,
    gather_sem: Any,
    write_sem: Any,
    idx_sem: Any,
    alive_ref: Any,
    live_atoms: jax.Array,
    atom_rows: int,
    ring_slots: int,
    *,
    owner: jax.Array,
    num_owners: int,
    skip_dead_atoms: bool,
):
    """One ring of `_nope_ring_kernel` over its first `live_atoms` atoms."""
    live_atoms = jnp.minimum(live_atoms, out_hbm_ref.shape[0] // atom_rows)
    # Atoms of this owner below the live bound: ceil((live - owner) / owners).
    log_owners = num_owners.bit_length() - 1
    n = lax.shift_right_logical(
        jnp.maximum(live_atoms - owner + (num_owners - 1), 0), log_owners
    )

    def rows(j):  # atom j's output rows (and index offset)
        return pl.ds(
            pl.multiple_of((owner + j * num_owners) * atom_rows, NUM_LANES), atom_rows
        )

    def idx_slot(slot):
        return idx_buf.at[pl.ds(slot * atom_rows, atom_rows)]

    def buf_slot(slot):
        return buf.at[pl.ds(slot * atom_rows, atom_rows)]

    def load_idx(j, slot):
        return pltpu.make_async_copy(
            indices_hbm_ref.at[rows(j)], idx_slot(slot), idx_sem.at[slot]
        )

    def gather(slot):
        return pltpu.make_async_copy(
            nope_hbm_ref.at[idx_slot(slot)], buf_slot(slot), gather_sem.at[slot]
        )

    def write(j, slot):
        return pltpu.make_async_copy(
            buf_slot(slot), out_hbm_ref.at[rows(j)], write_sem.at[slot]
        )

    def start_gather(slot):
        """Starts the gather of the atom whose indices just landed in `slot`."""
        if not skip_dead_atoms:
            gather(slot).start()
            return
        alive = (idx_slot(slot)[pl.ds(0, NUM_LANES)][0] >= 0).astype(jnp.int32)
        alive_ref[slot] = alive
        pl.when(alive != 0)(lambda: gather(slot).start())

    def when_alive(slot, cond=None):
        """`pl.when(cond)`, further gated on `slot`'s atom being alive."""
        if skip_dead_atoms:
            alive = alive_ref[slot] != 0
            cond = alive if cond is None else cond & alive
        return (lambda f: f()) if cond is None else pl.when(cond)

    @pl.when(n > 0)
    def _run():
        for slot in range(ring_slots):
            pl.when(slot < n)(lambda slot=slot: load_idx(jnp.int32(slot), slot).start())
        for slot in range(ring_slots - 1):

            @pl.when(slot < n)
            def _(slot=slot):
                load_idx(jnp.int32(slot), slot).wait()
                start_gather(slot)

        def group(g, carry):
            for slot in range(ring_slots):
                j = g * ring_slots + slot
                prev = (slot - 1) % ring_slots

                @pl.when(j < n)
                def _step(j=j, slot=slot, prev=prev):
                    @when_alive(slot)
                    def _():
                        gather(slot).wait()
                        write(j, slot).start()

                    # Slot `slot`'s indices are consumed: load atom j + S's.
                    pl.when(j + ring_slots < n)(
                        lambda: load_idx(j + ring_slots, slot).start()
                    )
                    # Atom j-1's slot is refilled next: its write-back must be done.
                    when_alive(prev, j >= 1)(lambda: write(j - 1, prev).wait())

                    @pl.when(j + ring_slots - 1 < n)
                    def _():
                        load_idx(j + ring_slots - 1, prev).wait()
                        start_gather(prev)

            return carry

        groups = lax.div(n + (ring_slots - 1), jnp.int32(ring_slots))
        lax.fori_loop(0, groups, group, 0)
        last = n - 1
        for slot in range(ring_slots):
            when_alive(slot, lax.rem(last, jnp.int32(ring_slots)) == slot)(
                lambda slot=slot: write(last, slot).wait()
            )


@functools.partial(
    jax.jit,
    static_argnames=(
        "out_size",
        "atom_rows",
        "ring_slots",
        "skip_dead_atoms",
        "wide",
        "wide_min_indices",
    ),
)
def dsa_gather_native_sc_nope_ring(
    nope_cache: jax.Array,
    indices: jax.Array,
    *,
    out_size: int,
    atom_rows: int = 2 * OCCURRENCES_PER_ATOM,
    ring_slots: int = 4,
    num_live_indices: jax.Array | None = None,
    skip_dead_atoms: bool = False,
    wide: tuple[int, int] | None = None,
    wide_min_indices: int = 0,
) -> jax.Array:
    """``dsa_gather_native_sc_nope`` served by a per-owner DMA ring.

    Same output bytes: row ``r`` is cache row ``indices.flat[r]``, and with
    ``num_live_indices`` (traced) only the atoms (runs of ``atom_rows`` output
    rows) covering the first ``num_live_indices`` rows are written. Each atom
    is one indirect DMA; larger atoms amortize its fixed cost (128-row atoms
    measured ~20% faster than 64 at GLM-5.3's 2176-wide rows). With
    ``skip_dead_atoms``, an atom whose first index is negative is skipped and
    its output rows are left unwritten.

    ``wide = (atom_rows, ring_slots)`` adds a second ring of wider atoms that
    serves a call with at least ``wide_min_indices`` live rows (with
    ``num_live_indices``): a few live rows spread over more owners in the
    narrow atoms, many move fewer, larger DMAs in the wide ones.
    """
    rings = ((atom_rows, ring_slots),) + ((wide,) if wide is not None else ())
    if wide is not None and (num_live_indices is None or skip_dead_atoms):
        raise ValueError("a wide ring needs num_live_indices and no skip_dead_atoms")
    if nope_cache.dtype != jnp.uint32 or nope_cache.shape[-1] != 128:
        raise ValueError("native-SC NOPE must be explicit uint32[...,128]")
    if indices.dtype != jnp.int32 or indices.size != out_size:
        raise ValueError(f"indices must be int32 with {out_size} values")
    for rows, slots in rings:
        if rows % NUM_LANES or out_size % rows:
            raise ValueError(
                f"atom_rows ({rows}) must be a multiple of {NUM_LANES} dividing "
                f"out_size ({out_size})"
            )
        if slots < 2:
            raise ValueError(f"ring_slots ({slots}) must be at least 2")

    tpu_info = pltpu.get_tpu_info()
    sc_info = tpu_info.sparse_core if tpu_info is not None else None
    if sc_info is not None and sc_info.num_lanes != NUM_LANES:
        raise ValueError(
            f"requires a {NUM_LANES}-lane SparseCore, got {sc_info.num_lanes}"
        )
    num_cores = sc_info.num_cores if sc_info is not None else NUM_CORES
    num_subcores = sc_info.num_subcores if sc_info is not None else NUM_SUBCORES
    num_owners = num_cores * num_subcores
    if num_owners & (num_owners - 1):
        raise ValueError(f"{num_owners} SparseCore owners is not a power of two")
    # The rings share one buffer: the larger of them.
    buf_rows = max(rows * slots for rows, slots in rings)
    max_slots = max(slots for _, slots in rings)
    if not nope_ring_fits(buf_rows):
        raise ValueError(
            f"ring buffers of {buf_rows} rows need {_nope_ring_bytes(buf_rows)} B, "
            f"over {NOPE_RING_VMEM_SHARE:.0%} of the subcore VMEM"
        )
    logger.info_once(
        "dsa_gather_native_sc_nope_ring: DMA-ring NoPE gather (rings of "
        "(atom_rows, ring_slots) %s).",
        rings,
    )

    scratch_types: dict[str, Any] = {
        "buf": pltpu.VMEM((buf_rows, 128), jnp.uint32),
        "idx_buf": pltpu.VMEM((buf_rows,), jnp.int32),
        "gather_sem": pltpu.SemaphoreType.DMA((max_slots,)),
        "write_sem": pltpu.SemaphoreType.DMA((max_slots,)),
        "idx_sem": pltpu.SemaphoreType.DMA((max_slots,)),
    }
    operands = [nope_cache.reshape(-1, 128), indices.reshape(-1)]
    live = num_live_indices is not None
    if live:
        # Lanes [0, 16): the narrow ring's live atoms; [16, 32): the wide one's.
        counts = [
            jnp.clip(
                (jnp.asarray(num_live_indices, jnp.int32) + rows - 1) // rows,
                0,
                out_size // rows,
            )
            for rows, _ in rings
        ]
        lanes = jnp.arange(2 * NUM_LANES, dtype=jnp.int32)
        operands.append(jnp.where(lanes < NUM_LANES, counts[0], counts[-1]))
        scratch_types["live_vmem_ref"] = pltpu.VMEM((2 * NUM_LANES,), jnp.int32)
        scratch_types["live_sem_ref"] = pltpu.SemaphoreType.DMA((1,))
    if skip_dead_atoms:
        scratch_types["alive_ref"] = pltpu.SMEM((max_slots,), jnp.int32)
    mesh = plsc.VectorSubcoreMesh(
        num_cores=num_cores,
        num_subcores=num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    body = functools.partial(
        _nope_ring_kernel,
        core_axis_name=mesh.core_axis_name,
        subcore_axis_name=mesh.subcore_axis_name,
        num_owners=num_owners,
        rings=rings,
        wide_min_atoms=-(-wide_min_indices // rings[-1][0]),
        live=live,
        skip_dead_atoms=skip_dead_atoms,
    )
    wide_name = f"_w{wide[0]}x{wide[1]}" if wide is not None else ""
    return core_map_helper.kernel(
        body,
        out_type=jax.ShapeDtypeStruct((out_size, 128), jnp.uint32),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=False,
            needs_layout_passes=True,
            disable_bounds_checks=True,
        ),
        scratch_types=scratch_types,
        mesh=mesh,
        name=(
            f"sc_native_sc_gather_nope_t{atom_rows}_ring{ring_slots}{wide_name}"
            f"{'_live' if live else ''}{'_skip' if skip_dead_atoms else ''}"
        ),
    )(*operands)
