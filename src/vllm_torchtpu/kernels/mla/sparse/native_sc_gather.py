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
it every row is gathered. An optional per-row live-atom count
(``row_live_atoms``) further skips each index row's dead 64-slot atoms.

An optional write phase (``kv_write``, TPU_MLA_KV_WRITE_IN_GATHER) first DMAs
this step's packed new tokens into both caches in place, then fences, so the
gather reads them: the decode step's KV-cache write rides the gather's launch
instead of a TensorCore kernel of its own.
"""

from __future__ import annotations

import functools
import math
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from vllm_torchtpu.kernels.sparse_core import core_map_helper

NUM_CORES = 2
NUM_SUBCORES = 16
NUM_LANES = 16
ROPE_PACKING = 4
QUADS_PER_ATOM = 16
OCCURRENCES_PER_ATOM = QUADS_PER_ATOM * ROPE_PACKING
ROPE_WORDS = 32  # one rope token on the SparseCore view of the rope cache
# One rope token under packed rope (`TPU_SPARSE_MLA_PACKED_ROPE`): its 64 fp8
# bytes alone, eight tokens per 128-word cache row instead of four.
PACKED_ROPE_WORDS = 16
# A quad's 64 rope bytes per token, transposed: the first 64 words of its
# gathered row; the other 64 are the zero tail.
QUAD_ROPE_WORDS = ROPE_PACKING * PACKED_ROPE_WORDS
# Packed gathered rope (`packed_out`, TPU_SPARSE_MLA_GATHER_PACKED_ROPE): an
# atom's 16 quads in 8 rows, row p = [quad p | quad p + 8], no zero tail.
PACKED_OUT_ROWS = QUADS_PER_ATOM // 2
# `write_rows` (the write phase's one operand), u32[3 * T, 128]: row blocks.
WRITE_NOPE_PART, WRITE_ROPE_PART, WRITE_DST_PART, WRITE_PARTS = 0, 1, 2, 3
# The write phase takes up to sixteen rounds of `NUM_SUBCORES` tokens; rounds past
# the second share one semaphore set (`write_semaphore_sets`).
MAX_WRITE_TOKENS = 16 * NUM_SUBCORES
MAX_SEPARATE_WRITE_ROUNDS = 2
# Window cache (`window_cache`, TPU_PREFILL_GATHER_WINDOW_CACHE): each call
# copies WINDOW_ROWS cache rows (the request's newest) into each SparseCore's
# Spmem, and lane 0 of each 16-slot stream of the index list picks the
# stream's source: a cache row reads HBM as today, WINDOW_SPMEM | offset reads
# the window's copy, WINDOW_SKIP (no live slot) reads nothing. 8192 rows is
# the most the 128-lane meta row can name (128 pieces of 64 rows); with packed
# rope the copy takes 4.5 MiB of each SparseCore's Spmem.
WINDOW_ROWS = 8192
WINDOW_PIECE_ROWS = OCCURRENCES_PER_ATOM
WINDOW_PIECES = WINDOW_ROWS // WINDOW_PIECE_ROWS
WINDOW_SPMEM = 1 << 30
WINDOW_SKIP = -1
# With `window_nope_skip`: a window stream entry with this bit set moves only
# its rope rows; its nope rows are neither read nor written (the attention
# kernel takes them from its own window copy, `kernel.window_run_descriptors`).
WINDOW_NOPE_SKIP = 1 << 29
# Rows the window prep appends past the index list: lanes
# [0, WINDOW_PIECES) of the first hold each window piece's first cache row.
WINDOW_META_ROWS = 8
WINDOW_BUFFERS = 4
# Largest `read_ring`: its per-slot tiles (NOPE 32 KiB, ROPE 4 or 8 KiB, ROPE
# staging 4 or 8 KiB: 40-48 KiB a slot, <= 384 KiB at 8) fit a subcore's
# memory beside the index and write-phase scratch (compiled at 2, 4 and 8).
MAX_READ_RING = 8

# `skip_dead`: a 16-slot stream whose first index is this holds no live slot
# (the window prep marks streams wholly past the token's kv_len); its rows are
# not gathered and its output rows are left as they were.
DEAD_STREAM = -1


def _delta_swap(x, y, shift, mask):
    tmp = jnp.bitwise_and(jnp.bitwise_xor(jnp.right_shift(x, shift), y), mask)
    return (
        jnp.bitwise_xor(x, jnp.left_shift(tmp, shift)),
        jnp.bitwise_xor(y, tmp),
    )


def live_atom_lanes(
    row_live_atoms: jax.Array, num_batches: int, atoms_per_batch: int, row_atoms: int
) -> jax.Array:
    """Per logical batch: [live atoms, exclusive live start of rows 1..R-1]."""
    per_row = jnp.clip(row_live_atoms.astype(jnp.int32), 0, row_atoms)
    if atoms_per_batch % row_atoms == 0:
        rows_per_batch = atoms_per_batch // row_atoms
        ends = jnp.cumsum(per_row.reshape(num_batches, rows_per_batch), axis=1)
        return jnp.concatenate([ends[:, -1:], ends[:, :-1]], axis=1)
    if row_atoms % atoms_per_batch == 0:
        # A row spans several batches; each keeps its share of the live prefix.
        split = row_atoms // atoms_per_batch
        first = (jnp.arange(num_batches, dtype=jnp.int32) % split) * atoms_per_batch
        live = jnp.clip(jnp.repeat(per_row, split) - first, 0, atoms_per_batch)
        return live[:, None]
    raise ValueError(
        f"atoms_per_batch ({atoms_per_batch}) and row atoms ({row_atoms}) "
        "must divide one another"
    )


def live_atom_of(step: Any, starts: list[Any], row_atoms: int) -> Any:
    """Maps a packed live step to its batch atom, skipping each row's dead tail."""
    shift = 0
    for r, start in enumerate(starts, 1):
        shift = jnp.where(step >= start, r * row_atoms - start, shift)
    return step + shift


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


def expand_packed_rope(words: jax.Array) -> jax.Array:
    """Packed gathered rope rows -> the padded rows the attention body reads.

    In: u32[atoms * 8, 128], the `packed_out` layout (row p of an atom holds
    quad p in words [0, 64) and quad p + 8 in words [64, 128)). Out:
    u32[atoms * 16, 128], quad q of each atom in row q, its words [64, 128)
    zero: exactly what the gather writes without `packed_out`. A lane roll
    by half the row brings the second quad down; the zeroed tail keeps a
    neighbour's bytes (fp8 NaN included) out of the scores. jnp apart from
    the roll, which also lowers off TPU, so tests run it on CPU under jit.
    """
    low = lax.broadcasted_iota(jnp.int32, words.shape, 1) < QUAD_ROPE_WORDS
    zero = jnp.zeros_like(words)
    first = jnp.where(low, words, zero)
    second = jnp.where(low, pltpu.roll(words, QUAD_ROPE_WORDS, 1), zero)
    atoms = (words.shape[0] // PACKED_OUT_ROWS, PACKED_OUT_ROWS, words.shape[1])
    quads = jnp.concatenate([first.reshape(atoms), second.reshape(atoms)], axis=1)
    return quads.reshape(-1, words.shape[1])


def _kernel(
    nope_hbm_ref: Any,
    rope_hbm_ref: Any,
    indices_hbm_ref: Any,
    nope_out_hbm_ref: Any,
    rope_out_hbm_ref: Any,
    sem_ref: Any,
    live_vmem_ref: Any = None,
    live_sem_ref: Any = None,
    index_vmem_ref: Any = None,
    index_sem_ref: Any = None,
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
    is_dcp_mode: bool = False,
    row_atoms_hbm_ref: Any = None,
    row_atoms: int = 0,
    rows_per_batch: int = 1,
    linear_indices: bool = False,
    write_refs: tuple[Any, ...] | None = None,
    write_scratch: tuple[Any, ...] | None = None,
    write_tokens: int = 0,
    write_fault: str | None = None,
    rope_words: int = ROPE_WORDS,
    early_dma: bool = False,
    packed_out: bool = False,
    read_ring: int = 0,
    ring_nope_ref: Any = None,
    ring_rope_ref: Any = None,
    ring_out_ref: Any = None,
    ring_read_sem: Any = None,
    ring_write_sem: Any = None,
    in_buffers: int = 2,
    ring_rope_out_ref: Any = None,
    ring_in_sem: Any = None,
    ring_out_sem: Any = None,
    skip_dead: bool = False,
):
    owner = lax.axis_index((core_axis_name, subcore_axis_name))
    rope_out_rows = PACKED_OUT_ROWS if packed_out else QUADS_PER_ATOM
    if ring_rope_out_ref is not None and not packed_out:
        # The rope words past each quad's ROPE_PACKING bands stay zero: the
        # attention reads them as the zero-padded rope tail.
        zero = jnp.zeros((NUM_LANES,), jnp.uint32)

        @plsc.parallel_loop(0, in_buffers * rope_out_rows, unroll=8)
        def _zero_tail(i):
            first = ROPE_PACKING * rope_words // NUM_LANES
            for part in range(first, 128 // NUM_LANES):
                ring_rope_out_ref[
                    i // rope_out_rows,
                    i % rope_out_rows,
                    pl.ds(part * NUM_LANES, NUM_LANES),
                ] = zero

    def global_atom(owner_batch, atom):
        # `skip_dead`: owner o serves atoms o, o + num_owners, ... so dead
        # streams (clustered at the high atoms of each group) spread evenly.
        return owner + num_owners * (owner_batch * atoms_per_batch + atom)

    def index_copies(owner_batch, slot):
        block = index_vmem_ref.shape[1]
        if skip_dead:
            return [
                pltpu.make_async_copy(
                    indices_hbm_ref.at[
                        pl.ds(
                            global_atom(owner_batch, a) * OCCURRENCES_PER_ATOM,
                            OCCURRENCES_PER_ATOM,
                        )
                    ],
                    index_vmem_ref.at[
                        slot, pl.ds(a * OCCURRENCES_PER_ATOM, OCCURRENCES_PER_ATOM)
                    ],
                    index_sem_ref.at[slot],
                )
                for a in range(atoms_per_batch)
            ]
        return [
            pltpu.make_async_copy(
                indices_hbm_ref.at[
                    pl.ds((owner + owner_batch * num_owners) * block, block)
                ],
                index_vmem_ref.at[slot],
                index_sem_ref.at[slot],
            )
        ]

    if index_vmem_ref is not None:
        for cp in index_copies(0, 0):
            cp.start()
    live_copy = None
    if live_hbm_ref is not None:
        # The live logical-batch count arrives as a broadcast i32[NUM_LANES]
        # vector. On SparseCore a scalar load is legal only from SMEM and SMEM
        # only at rank 0 (jax/_src/pallas/mosaic/sc_lowering.py), so the count is
        # DMA'd into a VMEM vector and lane 0 extracted -- the same shape as the
        # in-repo dsa_gather.py:90 (`valid_ref[pl.ds(0, 16)][0]`).
        live_copy = pltpu.make_async_copy(
            live_hbm_ref, live_vmem_ref, live_sem_ref.at[0]
        )
        if early_dma:
            live_copy.start()
    late_drain = None
    if write_refs is not None and write_fault != "late_write":
        assert write_scratch is not None
        late_drain = _write_phase(
            write_refs,
            write_scratch,
            nope_hbm_ref,
            rope_hbm_ref,
            subcore=lax.axis_index(subcore_axis_name),
            num_tokens=write_tokens,
            fault=write_fault,
            early_dma=early_dma,
        )
    live_batches = None
    if live_copy is not None:
        if not early_dma:
            live_copy.start()
        live_copy.wait()
        # Lanes [0,16) broadcast the live logical-batch count, lanes [16,32)
        # the per-owner trip count; only lane 0 of a vector is ever extracted.
        live_batches = live_vmem_ref[pl.ds(0, NUM_LANES)][0]
    if index_vmem_ref is not None:
        for cp in index_copies(0, 0):
            cp.wait()
    live_atoms = None
    if skip_dead:
        live_atoms = (
            batches_per_owner * num_owners if live_batches is None else live_batches
        ) * atoms_per_batch

    def serve(owner_batch, indices_ref, row_atoms_ref=None):
        logical_batch = owner + owner_batch * num_owners
        occurrence_base = logical_batch * atoms_per_batch * OCCURRENCES_PER_ATOM

        num_atoms = atoms_per_batch
        starts = []
        if row_atoms_ref is not None:
            # Lane block k broadcasts [live atoms, start of row 1, ...]; a scalar
            # comes only from a rank-1 (16,) load + element extract on SC.
            num_atoms = row_atoms_ref[pl.ds(0, NUM_LANES)][0]
            starts = [
                row_atoms_ref[pl.ds(r * NUM_LANES, NUM_LANES)][0]
                for r in range(1, rows_per_batch)
            ]

        def atom_of(step):
            return live_atom_of(step, starts, row_atoms)

        def values(atom, stream):
            if linear_indices:
                # 1-D operand, one logical batch per block (dsa_gather.py's form).
                return indices_ref[
                    pl.ds(atom * OCCURRENCES_PER_ATOM + stream * NUM_LANES, NUM_LANES)
                ]
            return indices_ref[0, atom, stream, :]

        def destinations(atom, stream):
            return pl.ds(
                occurrence_base + atom * OCCURRENCES_PER_ATOM + stream * NUM_LANES,
                NUM_LANES,
            )

        def body(*refs):
            atom = atom_of(pl.program_id(0))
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

            for row in range(QUADS_PER_ATOM):
                data = []
                for token_slot in range(ROPE_PACKING):
                    logical_rank = row * ROPE_PACKING + token_slot
                    input_stream = logical_rank // NUM_LANES
                    input_lane = logical_rank % NUM_LANES
                    data.append(
                        rope_inputs[input_stream][
                            pl.ds(input_lane, 1), pl.ds(0, rope_words)
                        ]
                    )

                data = transpose_quad(data)
                if packed_out:
                    out_row = row % PACKED_OUT_ROWS
                    first_word = row // PACKED_OUT_ROWS * QUAD_ROPE_WORDS
                    for band in range(QUAD_ROPE_WORDS // rope_words):
                        rope_output[
                            pl.ds(out_row, 1),
                            pl.ds(first_word + band * rope_words, rope_words),
                        ] = data[band]
                    continue
                for band in range(ROPE_PACKING):
                    rope_output[pl.ds(row, 1), pl.ds(band * rope_words, rope_words)] = (
                        data[band]
                    )
                # Packed rope fills only the first ROPE_PACKING * rope_words
                # lanes; zero the rest, which the consumer reads as the
                # (zero-padded) rope tail, as the padded cache stores it.
                # Garbage there could decode to fp8 NaN, and NaN * 0 poisons
                # the score against q's zero pad.
                for band in range(ROPE_PACKING, 128 // rope_words):
                    rope_output[pl.ds(row, 1), pl.ds(band * rope_words, rope_words)] = (
                        jnp.zeros((1, rope_words), jnp.uint32)
                    )

            if wait_mode == "overlap_rope":
                for copy in nope_copies:
                    copy.wait()

        nope_specs = tuple(
            pl.BlockSpec(
                (pl.Indirect(NUM_LANES), 128),
                lambda atom, stream=stream: (values(atom_of(atom), stream), 0),
            )
            for stream in range(ROPE_PACKING)
        )
        rope_specs = tuple(
            pl.BlockSpec(
                (pl.Indirect(NUM_LANES), rope_words),
                lambda atom, stream=stream: (values(atom_of(atom), stream), 0),
            )
            for stream in range(ROPE_PACKING)
        )
        rope_out_spec = pl.BlockSpec(
            (PACKED_OUT_ROWS if packed_out else QUADS_PER_ATOM, 128),
            lambda atom: (logical_batch * atoms_per_batch + atom_of(atom), 0),
        )

        def run_inner():
            pltpu.emit_pipeline(
                body,
                grid=(num_atoms,),
                in_specs=nope_specs + rope_specs,
                out_specs=(rope_out_spec,),
                no_pipelining=not serve_pipelined,
            )(
                *([nope_hbm_ref] * ROPE_PACKING),
                *([rope_hbm_ref] * ROPE_PACKING),
                rope_out_hbm_ref,
            )

        def run_ring():
            """The batch's atoms with `in_buffers - 1` atoms' row gathers in
            flight ahead of the one being transposed and stored."""
            nbuf = in_buffers

            def live_mask(atom):
                """`skip_dead`: bit s set when stream s of the batch's atom
                `atom` is gathered; 0 past the batch or the live bound. Read
                once per atom (each lane-0 read is a vector load and a move to
                the scalar unit) and carried with the atom's ring slot."""
                last = jnp.minimum(atom, atoms_per_batch - 1)
                mask = jnp.int32(0)
                for stream in range(ROPE_PACKING):
                    live = values(last, stream)[0] != DEAD_STREAM
                    mask = mask | jnp.where(live, jnp.int32(1 << stream), 0)
                valid = (atom < atoms_per_batch) & (
                    global_atom(owner_batch, last) < live_atoms
                )
                return jnp.where(valid, mask, 0)

            def when(mask, bits, fn, *args):
                # mask None (no `skip_dead`): unconditional.
                if mask is None:
                    fn(*args)
                else:
                    pl.when(mask & bits != 0)(lambda: fn(*args))

            def start_all(copies):
                for cp in copies:
                    cp.start()

            def wait_all(copies):
                for cp in copies:
                    cp.wait()

            def reads(atom, slot):
                """Per stream: (its mask bit, its nope and rope copies)."""
                for stream in range(ROPE_PACKING):
                    rows = values(atom, stream)
                    lanes = pl.ds(stream * NUM_LANES, NUM_LANES)
                    yield (
                        1 << stream,
                        (
                            pltpu.make_async_copy(
                                nope_hbm_ref.at[rows],
                                ring_nope_ref.at[slot, lanes],
                                ring_in_sem.at[slot],
                            ),
                            pltpu.make_async_copy(
                                rope_hbm_ref.at[rows],
                                ring_rope_ref.at[slot, lanes],
                                ring_in_sem.at[slot],
                            ),
                        ),
                    )

            def start_reads(atom, slot, mask):
                for bit, cps in reads(atom, slot):
                    when(mask, bit, start_all, cps)

            def wait_reads(atom, slot, mask):
                for bit, cps in reads(atom, slot):
                    when(mask, bit, wait_all, cps)

            # An atom with no live stream gets no transpose and no output DMAs.
            # Dead streams' output rows keep whatever they held (the ring
            # slot's stale rows, or nothing); the attention masks every row
            # past kv_len (`load_bkv`).
            any_stream = (1 << ROPE_PACKING) - 1

            def start_writes(atom, slot, mask):
                when(mask, any_stream, start_all, writes(atom, slot))

            def wait_writes(atom, slot, mask):
                when(mask, any_stream, wait_all, writes(atom, slot))

            def writes(atom, slot):
                block = (
                    global_atom(owner_batch, atom)
                    if skip_dead
                    else logical_batch * atoms_per_batch + atom
                )
                return (
                    pltpu.make_async_copy(
                        ring_nope_ref.at[slot],
                        nope_out_hbm_ref.at[
                            pl.ds(block * OCCURRENCES_PER_ATOM, OCCURRENCES_PER_ATOM)
                        ],
                        ring_out_sem.at[slot],
                    ),
                    pltpu.make_async_copy(
                        ring_rope_out_ref.at[slot],
                        rope_out_hbm_ref.at[
                            pl.ds(block * rope_out_rows, rope_out_rows)
                        ],
                        ring_out_sem.at[slot],
                    ),
                )

            def pack_rope(slot):
                for row in range(QUADS_PER_ATOM):
                    for off in range(0, rope_words, NUM_LANES):
                        data = transpose_quad(
                            [
                                ring_rope_ref[
                                    slot, row * ROPE_PACKING + t, pl.ds(off, NUM_LANES)
                                ]
                                for t in range(ROPE_PACKING)
                            ]
                        )
                        if packed_out:
                            out_row = row % PACKED_OUT_ROWS
                            first_word = row // PACKED_OUT_ROWS * QUAD_ROPE_WORDS
                            for band in range(QUAD_ROPE_WORDS // rope_words):
                                ring_rope_out_ref[
                                    slot,
                                    out_row,
                                    pl.ds(
                                        first_word + band * rope_words + off,
                                        NUM_LANES,
                                    ),
                                ] = data[band]
                            continue
                        for band in range(ROPE_PACKING):
                            ring_rope_out_ref[
                                slot, row, pl.ds(band * rope_words + off, NUM_LANES)
                            ] = data[band]

            # masks[slot]: the live mask of the atom in that ring slot (None:
            # no `skip_dead`, every stream gathered).
            masks = [live_mask(atom) if skip_dead else None for atom in range(nbuf - 1)]
            masks.append(jnp.int32(0) if skip_dead else None)
            for atom in range(nbuf - 1):
                start_reads(atom, atom, masks[atom])

            def group(g, carry):
                masks = list(carry) if skip_dead else [None] * nbuf
                for slot in range(nbuf):
                    atom = g * nbuf + slot
                    ahead = atom + nbuf - 1
                    ahead_slot = (slot + nbuf - 1) % nbuf
                    # The slot `ahead` refills last held atom ahead - nbuf.
                    prev = masks[ahead_slot]

                    @pl.when((ahead < atoms_per_batch) & (ahead >= nbuf))
                    def _reuse(ahead=ahead, ahead_slot=ahead_slot, prev=prev):
                        wait_writes(ahead - nbuf, ahead_slot, prev)

                    if skip_dead:
                        new = live_mask(ahead)  # 0 past the batch: no reads
                        start_reads(
                            jnp.minimum(ahead, atoms_per_batch - 1), ahead_slot, new
                        )
                        masks[ahead_slot] = jnp.where(
                            ahead < atoms_per_batch, new, prev
                        )
                    else:
                        pl.when(ahead < atoms_per_batch)(
                            functools.partial(start_reads, ahead, ahead_slot, None)
                        )

                    wait_reads(atom, slot, masks[slot])
                    when(masks[slot], any_stream, pack_rope, slot)
                    start_writes(atom, slot, masks[slot])
                return tuple(masks) if skip_dead else carry

            init = tuple(masks) if skip_dead else 0
            masks = lax.fori_loop(0, atoms_per_batch // nbuf, group, init)
            for slot in range(nbuf):
                wait_writes(
                    atoms_per_batch - nbuf + slot,
                    slot,
                    masks[slot] if skip_dead else None,
                )

        run = run_inner if ring_nope_ref is None else run_ring
        pred = None
        if is_dcp_mode:
            # Skip a batch whose first index is the -1 pad.
            pred = values(0, 0)[0] >= 0
        if live_batches is not None and guard_tail and not skip_dead:
            # Owners share a uniform traced grid of cdiv(live, num_owners);
            # the ragged last round is skipped per owner.
            tail_ok = logical_batch < live_batches
            pred = tail_ok if pred is None else (pred & tail_ok)
        if row_atoms_ref is not None:
            pred = num_atoms > 0 if pred is None else (pred & (num_atoms > 0))
        if pred is None:
            run()
        else:
            pl.when(pred)(run)

    def serve_batch(*refs):
        serve(pl.program_id(0), *refs)

    if linear_indices:
        indices_spec = pl.BlockSpec(
            (atoms_per_batch * OCCURRENCES_PER_ATOM,),
            lambda batch: (owner + batch * num_owners,),
        )
    else:
        indices_spec = pl.BlockSpec(
            (1, atoms_per_batch, ROPE_PACKING, NUM_LANES),
            lambda batch: (owner + batch * num_owners, 0, 0, 0),
        )
    in_specs = (indices_spec,)
    in_refs = (indices_hbm_ref,)
    if row_atoms_hbm_ref is not None:
        in_specs += (
            pl.BlockSpec(
                (rows_per_batch * NUM_LANES,),
                lambda batch: (owner + batch * num_owners,),
            ),
        )
        in_refs += (row_atoms_hbm_ref,)

    def serve_owner_batches(num_batches):
        if index_vmem_ref is None:
            pltpu.emit_pipeline(
                serve_batch,
                grid=(num_batches,),
                in_specs=in_specs,
            )(*in_refs)
            return

        def serve_prefetched(owner_batch, slot):
            next_slot = 1 - slot

            @pl.when(owner_batch + 1 < num_batches)
            def _next():
                for cp in index_copies(owner_batch + 1, next_slot):
                    cp.start()

            @pl.when(owner_batch > 0)
            def _this():
                for cp in index_copies(owner_batch, slot):
                    cp.wait()

            serve(owner_batch, index_vmem_ref.at[slot])
            return next_slot

        lax.fori_loop(0, num_batches, serve_prefetched, jnp.int32(0))

    def serve_ring(owner_batches):
        """The owner's atoms in one loop with `read_ring` atoms' row reads in
        flight (one shared semaphore per slot, as `_window_kernel`'s fill),
        each atom's NOPE written out from its read slot."""
        buffers = read_ring
        batch_shift = atoms_per_batch.bit_length() - 1
        last_atom = atoms_per_batch - 1
        rope_rows = PACKED_OUT_ROWS if packed_out else QUADS_PER_ATOM
        own_batches = owner_batches
        if guard_tail and live_batches is not None:
            last_batch = owner + (owner_batches - 1) * num_owners
            own_batches = owner_batches - (last_batch >= live_batches).astype(jnp.int32)

        def batch_of(atom):
            return lax.shift_right_logical(atom, batch_shift)

        def reads(atom, slot):
            half = batch_of(atom) & 1
            first = (atom & last_atom) * OCCURRENCES_PER_ATOM
            out = []
            for stream in range(ROPE_PACKING):
                rows = index_vmem_ref[
                    half, pl.ds(first + stream * NUM_LANES, NUM_LANES)
                ]
                lanes = pl.ds(stream * NUM_LANES, NUM_LANES)
                out.append(
                    pltpu.make_async_copy(
                        nope_hbm_ref.at[rows],
                        ring_nope_ref.at[slot, lanes],
                        ring_read_sem.at[slot],
                    )
                )
                out.append(
                    pltpu.make_async_copy(
                        rope_hbm_ref.at[rows],
                        ring_rope_ref.at[slot, lanes],
                        ring_read_sem.at[slot],
                    )
                )
            return out

        def writes(atom, slot):
            block = (owner + batch_of(atom) * num_owners) * atoms_per_batch + (
                atom & last_atom
            )
            return (
                pltpu.make_async_copy(
                    ring_nope_ref.at[slot],
                    nope_out_hbm_ref.at[
                        pl.ds(block * OCCURRENCES_PER_ATOM, OCCURRENCES_PER_ATOM)
                    ],
                    ring_write_sem.at[slot],
                ),
                pltpu.make_async_copy(
                    ring_out_ref.at[slot],
                    rope_out_hbm_ref.at[pl.ds(block * rope_rows, rope_rows)],
                    ring_write_sem.at[slot],
                ),
            )

        def drain(atom, slot):
            for cp in writes(atom, slot):
                cp.wait()

        def pack_rope(slot):
            for row in range(QUADS_PER_ATOM):
                for off in range(0, rope_words, NUM_LANES):
                    data = transpose_quad(
                        [
                            ring_rope_ref[
                                slot, row * ROPE_PACKING + t, pl.ds(off, NUM_LANES)
                            ]
                            for t in range(ROPE_PACKING)
                        ]
                    )
                    if packed_out:
                        out_row = row % PACKED_OUT_ROWS
                        first_word = row // PACKED_OUT_ROWS * QUAD_ROPE_WORDS
                        for band in range(QUAD_ROPE_WORDS // rope_words):
                            ring_out_ref[
                                slot,
                                out_row,
                                pl.ds(first_word + band * rope_words + off, NUM_LANES),
                            ] = data[band]
                        continue
                    for band in range(ROPE_PACKING):
                        ring_out_ref[
                            slot, row, pl.ds(band * rope_words + off, NUM_LANES)
                        ] = data[band]

        if not packed_out:
            # The zero ROPE tail of every padded output row, written once.
            zero = jnp.zeros((NUM_LANES,), jnp.uint32)

            @plsc.parallel_loop(0, buffers * QUADS_PER_ATOM, unroll=8)
            def _zero_out(i):
                tail = range(ROPE_PACKING * rope_words // NUM_LANES, 128 // NUM_LANES)
                for part in tail:
                    ring_out_ref[
                        i // QUADS_PER_ATOM,
                        i % QUADS_PER_ATOM,
                        pl.ds(part * NUM_LANES, NUM_LANES),
                    ] = zero

        def fill():
            atoms = own_batches * atoms_per_batch
            for atom in range(buffers - 1):
                for cp in reads(atom, atom):
                    cp.start()

            def step(group, carry):
                for slot in range(buffers):
                    atom = group * buffers + slot
                    batch = batch_of(atom)
                    ahead = atom + buffers - 1
                    ahead_slot = (slot + buffers - 1) % buffers

                    @pl.when(((atom & last_atom) == 0) & (batch + 1 < own_batches))
                    def _next_indices(*, batch=batch):
                        for cp in index_copies(batch + 1, (batch + 1) & 1):
                            cp.start()

                    @pl.when(ahead < atoms)
                    def _prefetch(*, ahead=ahead, ahead_slot=ahead_slot):
                        # The slot's last atom wrote out from its read tile.
                        @pl.when(ahead >= buffers)
                        def _reuse():
                            drain(ahead - buffers, ahead_slot)

                        @pl.when(((ahead & last_atom) == 0) & (ahead > 0))
                        def _indices():
                            next_batch = batch_of(ahead)
                            for cp in index_copies(next_batch, next_batch & 1):
                                cp.wait()

                        for cp in reads(ahead, ahead_slot):
                            cp.start()

                    for cp in reads(atom, slot):
                        cp.wait()
                    pack_rope(slot)
                    for cp in writes(atom, slot):
                        cp.start()
                return carry

            lax.fori_loop(0, own_batches * (atoms_per_batch // buffers), step, 0)
            for slot in range(buffers):
                drain(atoms - buffers + slot, slot)

        if isinstance(own_batches, int):  # no live bound: a static trip count
            if own_batches > 0:
                fill()
        else:
            pl.when(own_batches > 0)(fill)

    if read_ring:
        if live_batches is None:
            serve_ring(batches_per_owner)
        else:
            ring_batches = live_vmem_ref[pl.ds(NUM_LANES, NUM_LANES)][0]
            pl.when(ring_batches > 0)(lambda: serve_ring(ring_batches))
    elif live_batches is None:
        serve_owner_batches(batches_per_owner)
    else:
        # Traced grid length for emit_pipeline on a VectorSubcoreMesh, and
        # pl.when around it for the zero-trip case -- both lower on v7x SC.
        # No upstream SparseCore test traces an emit_pipeline grid (the
        # tpu_sparsecore_pallas_test.py grids are static); the nearest
        # upstream form, tests/pallas/tpu_pallas_pipeline_test.py:2420-2452
        # @ce57049, is a TensorCore test. This SC form is measured in-repo.
        # Uniform per-owner trip count; no scalar division on SC: the wrapper
        # sends live_batches as a multiple-of-num_owners-rounded pair.
        owner_batches = live_vmem_ref[pl.ds(NUM_LANES, NUM_LANES)][0]

        @pl.when(owner_batches > 0)
        def _serve_live():
            serve_owner_batches(owner_batches)

    if late_drain is not None:
        late_drain()
    if write_refs is not None and write_fault == "late_write":
        # Positive control: the write lands after the gather (stale reads).
        assert write_scratch is not None
        _write_phase(
            write_refs,
            write_scratch,
            nope_hbm_ref,
            rope_hbm_ref,
            subcore=lax.axis_index(subcore_axis_name),
            num_tokens=write_tokens,
            fault=None,
        )


def window_cache_supported(
    atoms_per_batch: int, num_subcores: int = NUM_SUBCORES
) -> bool:
    """Whether the window gather serves batches of `atoms_per_batch` atoms."""
    return (
        atoms_per_batch % WINDOW_BUFFERS == 0
        and atoms_per_batch & (atoms_per_batch - 1) == 0
        and WINDOW_PIECES % num_subcores == 0
    )


def ring_gather_supported(atoms_per_batch: int, buffers: int) -> bool:
    """Whether the ring gather (`ring_buffers`) serves `atoms_per_batch` atoms."""
    return (
        buffers >= 2
        and atoms_per_batch % buffers == 0
        and atoms_per_batch & (atoms_per_batch - 1) == 0
    )


def _window_kernel(
    nope_hbm_ref: Any,
    rope_hbm_ref: Any,
    indices_hbm_ref: Any,
    live_hbm_ref: Any,
    pieces_hbm_ref: Any,
    nope_out_hbm_ref: Any,
    rope_out_hbm_ref: Any,
    *,
    index_vmem_ref: Any,
    index_sem_ref: Any,
    nope_vmem_ref: Any,
    rope_vmem_ref: Any,
    rope_out_vmem_ref: Any,
    hbm_sem_ref: Any,
    write_sem_ref: Any,
    piece_vmem_ref: Any = None,
    spmem_nope_ref: Any = None,
    spmem_rope_ref: Any = None,
    spmem_sem_ref: Any = None,
    live_vmem_ref: Any = None,
    skip_vmem_ref: Any = None,
    core_axis_name: str,
    subcore_axis_name: str,
    num_owners: int,
    num_subcores: int,
    atoms_per_batch: int,
    batches_per_owner: int,
    window_offset: int,
    guard_tail: bool,
    rope_words: int,
    packed_out: bool,
    window: bool = True,
    buffers: int = WINDOW_BUFFERS,
    nope_skip: bool = False,
):
    """The gather with the window cache: same rows on every live slot.

    Without `window` (the ring gather, `dsa_gather_native_sc(ring_buffers=)`)
    there is no Spmem copy: every stream reads HBM, with `buffers` atoms in
    flight per subcore instead of the plain kernel's two, and every slot is
    written, as by the plain kernel.

    Every subcore copies its share of the window's 64-row pieces into its
    SparseCore's Spmem (direct DMAs, all in flight), then the subcores meet
    once. The pieces' first cache rows come past the index list, or from
    `pieces_hbm_ref` when the caller passes them separately.
    The fill walks the owner's atoms with `WINDOW_BUFFERS` in flight; each
    16-slot stream reads HBM or Spmem by its list entry, or nothing. Spmem
    reads signal their own semaphores: an HBM read and a Spmem read in flight
    on one semaphore fault or hang the SparseCore. A skipped stream's slots
    keep finite rows (zeroed at entry, then earlier atoms' rows), which the
    attention masks as past kv_len.

    With `nope_skip`, a window stream whose first entry carries
    `WINDOW_NOPE_SKIP` moves only its rope rows; an atom whose first stream
    does skips its nope write. `skip_vmem_ref` remembers that per buffer slot
    for the drain, by which time the atom's index rows may be overwritten.
    """
    assert not nope_skip or window
    subcore = lax.axis_index(subcore_axis_name)
    owner = lax.axis_index((core_axis_name, subcore_axis_name))
    streams = OCCURRENCES_PER_ATOM // NUM_LANES
    batch_rows = atoms_per_batch * OCCURRENCES_PER_ATOM
    batch_shift = atoms_per_batch.bit_length() - 1
    last_atom = atoms_per_batch - 1
    rope_rows = PACKED_OUT_ROWS if packed_out else QUADS_PER_ATOM

    if live_hbm_ref is None:
        live_batches = batches_per_owner * num_owners
        owner_batches = batches_per_owner
    else:
        pltpu.sync_copy(live_hbm_ref, live_vmem_ref)
        live_batches = live_vmem_ref[pl.ds(0, NUM_LANES)][0]
        owner_batches = live_vmem_ref[pl.ds(NUM_LANES, NUM_LANES)][0]
    own_batches = owner_batches
    if guard_tail:
        last_batch = owner + (owner_batches - 1) * num_owners
        own_batches = owner_batches - (last_batch >= live_batches).astype(jnp.int32)

    def index_copy(batch):
        half = batch & 1
        return pltpu.make_async_copy(
            indices_hbm_ref.at[
                pl.ds((owner + batch * num_owners) * batch_rows, batch_rows)
            ],
            index_vmem_ref.at[pl.ds(half * batch_rows, batch_rows)],
            index_sem_ref.at[half],
        )

    def stream_rows(atom, stream):
        start = (
            (lax.shift_right_logical(atom, batch_shift) & 1) * batch_rows
            + (atom & last_atom) * OCCURRENCES_PER_ATOM
            + stream * NUM_LANES
        )
        return index_vmem_ref[pl.ds(start, NUM_LANES)]

    def row_copies(rows, slot, stream, nope_src, rope_src, sem_ref):
        lanes = pl.ds(stream * NUM_LANES, NUM_LANES)
        return (
            pltpu.make_async_copy(
                nope_src.at[rows], nope_vmem_ref.at[slot, lanes], sem_ref.at[slot]
            ),
            pltpu.make_async_copy(
                rope_src.at[rows], rope_vmem_ref.at[slot, lanes], sem_ref.at[slot]
            ),
        )

    def each_read(atom, slot, act):
        for stream in range(streams):
            rows = stream_rows(atom, stream)
            if not window:
                for cp in row_copies(
                    rows, slot, stream, nope_hbm_ref, rope_hbm_ref, hbm_sem_ref
                ):
                    act(cp)
                continue
            first = rows[0]

            @pl.when((first >= 0) & (first < WINDOW_SPMEM))
            def _hbm(rows=rows, stream=stream):
                for cp in row_copies(
                    rows, slot, stream, nope_hbm_ref, rope_hbm_ref, hbm_sem_ref
                ):
                    act(cp)

            @pl.when(first >= WINDOW_SPMEM)
            def _spmem(rows=rows, stream=stream, first=first):
                mask = (WINDOW_NOPE_SKIP if nope_skip else WINDOW_SPMEM) - 1
                nope_cp, rope_cp = row_copies(
                    rows & mask,
                    slot,
                    stream,
                    spmem_nope_ref,
                    spmem_rope_ref,
                    spmem_sem_ref,
                )
                if nope_skip:
                    pl.when((first & WINDOW_NOPE_SKIP) == 0)(lambda: act(nope_cp))
                else:
                    act(nope_cp)
                act(rope_cp)

    def start_atom(atom, slot):
        each_read(atom, slot, lambda cp: cp.start())

    def wait_atom(atom, slot):
        each_read(atom, slot, lambda cp: cp.wait())

    def writes(atom, slot):
        block = (
            owner + lax.shift_right_logical(atom, batch_shift) * num_owners
        ) * atoms_per_batch + (atom & last_atom)
        return (
            pltpu.make_async_copy(
                nope_vmem_ref.at[slot],
                nope_out_hbm_ref.at[
                    pl.ds(block * OCCURRENCES_PER_ATOM, OCCURRENCES_PER_ATOM)
                ],
                write_sem_ref.at[slot],
            ),
            pltpu.make_async_copy(
                rope_out_vmem_ref.at[slot],
                rope_out_hbm_ref.at[pl.ds(block * rope_rows, rope_rows)],
                write_sem_ref.at[slot],
            ),
        )

    def remembered_skip(slot):
        return skip_vmem_ref[pl.ds(slot * NUM_LANES, NUM_LANES)][0] != 0

    def start_writes(atom, slot):
        nope_cp, rope_cp = writes(atom, slot)
        if nope_skip:
            skip = (stream_rows(atom, 0)[0] & WINDOW_NOPE_SKIP) != 0
            skip_vmem_ref[pl.ds(slot * NUM_LANES, NUM_LANES)] = jnp.full(
                (NUM_LANES,), skip.astype(jnp.int32), jnp.int32
            )
            pl.when(jnp.logical_not(skip))(nope_cp.start)
        else:
            nope_cp.start()
        rope_cp.start()

    def drain(atom, slot):
        nope_cp, rope_cp = writes(atom, slot)
        if nope_skip:
            pl.when(jnp.logical_not(remembered_skip(slot)))(nope_cp.wait)
        else:
            nope_cp.wait()
        rope_cp.wait()

    def pack_rope(slot):
        for row in range(QUADS_PER_ATOM):
            data = transpose_quad(
                [
                    rope_vmem_ref[slot, row * ROPE_PACKING + t, :]
                    for t in range(ROPE_PACKING)
                ]
            )
            if packed_out:
                out_row = row % PACKED_OUT_ROWS
                first_word = row // PACKED_OUT_ROWS * QUAD_ROPE_WORDS
                for band in range(QUAD_ROPE_WORDS // rope_words):
                    rope_out_vmem_ref[
                        slot, out_row, pl.ds(first_word + band * rope_words, rope_words)
                    ] = data[band]
                continue
            for band in range(ROPE_PACKING):
                rope_out_vmem_ref[slot, row, pl.ds(band * rope_words, rope_words)] = (
                    data[band]
                )

    def load_window():
        if pieces_hbm_ref is None:
            pieces_src = indices_hbm_ref.at[pl.ds(window_offset, WINDOW_PIECES)]
        else:
            pieces_src = pieces_hbm_ref.at[pl.ds(0, WINDOW_PIECES)]
        pltpu.sync_copy(pieces_src, piece_vmem_ref.at[pl.ds(0, WINDOW_PIECES)])
        pieces = WINDOW_PIECES // num_subcores
        copies = []
        for j in range(pieces):
            piece = subcore * pieces + j
            start = pl.multiple_of(
                piece_vmem_ref[pl.ds(piece, NUM_LANES)][0], WINDOW_PIECE_ROWS
            )
            window_rows = pl.ds(
                pl.multiple_of(piece * WINDOW_PIECE_ROWS, WINDOW_PIECE_ROWS),
                WINDOW_PIECE_ROWS,
            )
            # Straight from HBM into Spmem, every piece in flight at once; the
            # fill's semaphores are idle until the barrier.
            for src, dst in (
                (nope_hbm_ref, spmem_nope_ref),
                (rope_hbm_ref, spmem_rope_ref),
            ):
                copies.append(
                    pltpu.make_async_copy(
                        src.at[pl.ds(start, WINDOW_PIECE_ROWS)],
                        dst.at[window_rows],
                        hbm_sem_ref.at[0],
                    )
                )
        for cp in copies:
            cp.start()
        for cp in copies:
            cp.wait()
        plsc.subcore_barrier()

    def zero_buffers():
        zero = jnp.zeros((NUM_LANES,), jnp.uint32)
        nope_vectors = OCCURRENCES_PER_ATOM * 128 // NUM_LANES

        # Skipped streams keep these finite; the ring reads every stream.
        if window:

            @plsc.parallel_loop(0, buffers * nope_vectors, unroll=8)
            def _zero_nope(i):
                slot, rest = i // nope_vectors, i % nope_vectors
                nope_vmem_ref[
                    slot,
                    rest // (128 // NUM_LANES),
                    pl.ds(rest % (128 // NUM_LANES) * NUM_LANES, NUM_LANES),
                ] = zero

            @plsc.parallel_loop(0, buffers * OCCURRENCES_PER_ATOM, unroll=8)
            def _zero_rope(i):
                for part in range(rope_words // NUM_LANES):
                    rope_vmem_ref[
                        i // OCCURRENCES_PER_ATOM,
                        i % OCCURRENCES_PER_ATOM,
                        pl.ds(part * NUM_LANES, NUM_LANES),
                    ] = zero

        if not packed_out:

            @plsc.parallel_loop(0, buffers * QUADS_PER_ATOM, unroll=8)
            def _zero_rope_out(i):
                for part in range(128 // NUM_LANES):
                    rope_out_vmem_ref[
                        i // QUADS_PER_ATOM,
                        i % QUADS_PER_ATOM,
                        pl.ds(part * NUM_LANES, NUM_LANES),
                    ] = zero

    def fill():
        index_copy(0).wait()
        atoms = own_batches * atoms_per_batch
        for atom in range(buffers - 1):
            start_atom(atom, atom)

        def step(group, carry):
            for slot in range(buffers):
                atom = group * buffers + slot
                batch = lax.shift_right_logical(atom, batch_shift)
                ahead = atom + buffers - 1
                ahead_slot = (slot + buffers - 1) % buffers

                @pl.when(((atom & last_atom) == 0) & (batch + 1 < own_batches))
                def _next_indices(*, batch=batch):
                    index_copy(batch + 1).start()

                @pl.when(ahead < atoms)
                def _prefetch(*, ahead=ahead, ahead_slot=ahead_slot):
                    @pl.when(ahead >= buffers)
                    def _reuse():
                        drain(ahead - buffers, ahead_slot)

                    @pl.when((ahead & last_atom) == 0)
                    def _indices():
                        index_copy(lax.shift_right_logical(ahead, batch_shift)).wait()

                    start_atom(ahead, ahead_slot)

                wait_atom(atom, slot)
                pack_rope(slot)
                start_writes(atom, slot)
            return carry

        lax.fori_loop(0, own_batches * (atoms_per_batch // buffers), step, 0)
        for slot in range(buffers):
            drain(atoms - buffers + slot, slot)

    @pl.when(owner_batches > 0)
    def _serve():
        pl.when(own_batches > 0)(lambda: index_copy(0).start())
        if window:
            load_window()
        zero_buffers()
        pl.when(own_batches > 0)(fill)


def _window_gather(
    operands: list[Any],
    *,
    out_size: int,
    num_cores: int,
    num_subcores: int,
    atoms_per_batch: int,
    batches_per_owner: int,
    guard_tail: bool,
    rope_words: int,
    packed_out: bool,
    live: bool,
    ring_buffers: int = 0,
    separate_pieces: bool = False,
    nope_skip: bool = False,
) -> tuple[jax.Array, ...]:
    """`dsa_gather_native_sc(window_cache=True)`'s kernel call; `operands` are
    the cache views, the flat index list with the window pieces past
    `out_size` (or, with `separate_pieces`, as the last operand), and the live
    vector when `live`. With `ring_buffers` it is the ring gather's call
    instead: no window, `ring_buffers` atoms in flight."""
    window = not ring_buffers
    if not window:
        if not ring_gather_supported(atoms_per_batch, ring_buffers):
            raise ValueError(
                f"the ring gather needs a power-of-two multiple of {ring_buffers} "
                f"atoms per batch (got {atoms_per_batch})"
            )
    elif not window_cache_supported(atoms_per_batch, num_subcores):
        raise ValueError(
            f"window_cache needs a power-of-two multiple of {WINDOW_BUFFERS} atoms "
            f"per batch (got {atoms_per_batch}) and {WINDOW_PIECES} window pieces "
            f"split over {num_subcores} subcores"
        )
    rope_rows = PACKED_OUT_ROWS if packed_out else QUADS_PER_ATOM
    vmem, shared = pltpu.VMEM, pltpu.VMEM_SHARED
    buffers = WINDOW_BUFFERS if window else ring_buffers
    scratch_types = {
        "index_vmem_ref": vmem(
            (2 * atoms_per_batch * OCCURRENCES_PER_ATOM,), jnp.int32
        ),
        "index_sem_ref": pltpu.SemaphoreType.DMA((2,)),
        "nope_vmem_ref": vmem((buffers, OCCURRENCES_PER_ATOM, 128), jnp.uint32),
        "rope_vmem_ref": vmem((buffers, OCCURRENCES_PER_ATOM, rope_words), jnp.uint32),
        "rope_out_vmem_ref": vmem((buffers, rope_rows, 128), jnp.uint32),
        "hbm_sem_ref": pltpu.SemaphoreType.DMA((buffers,)),
        "write_sem_ref": pltpu.SemaphoreType.DMA((buffers,)),
    }
    if window:
        scratch_types |= {
            "piece_vmem_ref": vmem((WINDOW_PIECES + NUM_LANES,), jnp.int32),
            "spmem_nope_ref": shared((WINDOW_ROWS, 128), jnp.uint32),
            "spmem_rope_ref": shared((WINDOW_ROWS, rope_words), jnp.uint32),
            "spmem_sem_ref": pltpu.SemaphoreType.DMA((buffers,)),
        }
    if live:
        scratch_types["live_vmem_ref"] = vmem((2 * NUM_LANES,), jnp.int32)
    if nope_skip:
        scratch_types["skip_vmem_ref"] = vmem((buffers * NUM_LANES,), jnp.int32)
    mesh = plsc.VectorSubcoreMesh(
        num_cores=num_cores,
        num_subcores=num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    inner = functools.partial(
        _window_kernel,
        core_axis_name=mesh.core_axis_name,
        subcore_axis_name=mesh.subcore_axis_name,
        num_owners=num_cores * num_subcores,
        num_subcores=num_subcores,
        atoms_per_batch=atoms_per_batch,
        batches_per_owner=batches_per_owner,
        window_offset=out_size,
        guard_tail=guard_tail,
        rope_words=rope_words,
        packed_out=packed_out,
        window=window,
        buffers=buffers,
        nope_skip=nope_skip,
    )

    def body(*refs, **scr):
        nope, rope, idx = refs[:3]
        live_ref = refs[3] if live else None
        pieces_ref = refs[3 + live] if separate_pieces else None
        nope_o, rope_o = refs[-2:]
        return inner(nope, rope, idx, live_ref, pieces_ref, nope_o, rope_o, **scr)

    return core_map_helper.kernel(
        body,
        out_type=(
            jax.ShapeDtypeStruct((out_size, 128), jnp.uint32),
            jax.ShapeDtypeStruct(
                (out_size // OCCURRENCES_PER_ATOM * rope_rows, 128), jnp.uint32
            ),
        ),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=False,
            needs_layout_passes=False,
            disable_bounds_checks=True,
        ),
        scratch_types=scratch_types,
        mesh=mesh,
        name=(
            (
                "sc_native_sc_gather_window"
                if window
                else f"sc_native_sc_gather_ring{buffers}"
            )
            + f"_a{atoms_per_batch}"
            f"{'_live' if live else ''}"
            f"{'_packedrope' if rope_words == PACKED_ROPE_WORDS else ''}"
            f"{'_packedout' if packed_out else ''}"
            f"{'_nopeskip' if nope_skip else ''}"
        ),
    )(*operands)


# Test-only faults of the write phase (positive controls).
WRITE_FAULTS = (
    None,
    "skip_write",
    "wrong_row",
    "ignore_owner",
    # Subcore 0 of each core writes every token and nobody waits or fences
    # before gathering (a single-writer design without its fence).
    "no_fence",
    # The writes are issued only after the gather (write/gather misordered).
    "late_write",
)


def write_slots(num_tokens: int, fault: str | None) -> int:
    """Write-phase scratch slots (dst vectors) for a padded token count."""
    return num_tokens if fault == "no_fence" else num_tokens // NUM_SUBCORES


def write_semaphore_sets(num_tokens: int, fault: str | None) -> int:
    """Write-phase semaphore sets (dst, nope, rope) for a padded token count.

    Up to `MAX_SEPARATE_WRITE_ROUNDS` rounds each round has a set of its own.
    More rounds, and the single-writer control, share one set: every copy
    sharing a semaphore has the same size and each wait names its own copy,
    so the drain still waits for every copy. A SparseCore subcore has few
    semaphore words (~59), and the write phase then holds the three of a
    one-round write however many rounds it runs.
    """
    rounds = write_slots(num_tokens, fault)
    if fault == "no_fence" or rounds > MAX_SEPARATE_WRITE_ROUNDS:
        return 1
    return rounds


def _write_phase(
    write_refs: tuple[Any, ...],
    write_scratch: tuple[Any, ...],
    nope_cache_ref: Any,
    rope_cache_ref: Any,
    *,
    subcore: jax.Array,
    num_tokens: int,
    fault: str | None,
    early_dma: bool = False,
) -> Any:
    """Write this step's packed tokens into both caches, then fence.

    Every SparseCore core writes every token: its `NUM_SUBCORES` subcores
    split the tokens (subcore s takes tokens s, s + 16, ...), wait their own
    DMAs, and meet at `subcore_barrier`. So every row a core's gather reads
    was written -- and completed -- by that core before its first gather DMA
    (the write-then-barrier-then-read pattern of upstream
    tests/pallas/tpu_sparsecore_pallas_test.py:2227-2240 @ce57049). The other
    core writes the same rows with identical bytes, so the race between the
    two cores' writes and either core's reads cannot change a byte, and no
    cross-core fence is needed.

    On a SparseCore view a rope token is its own 32-word row (the gather's
    `rope_cache.reshape(-1, 32)`; 16 words under packed rope), so unlike the
    TensorCore writer there is no read-modify-write of the shared 512 B row.

    Everything arrives in one operand, `write_rows` u32[3 * tokens, 128] (see
    `pack_write_rows`): row `t` the packed nope token, row `tokens + t` the
    packed rope token in words [0, 32) ([0, 16) under packed rope: the width
    of `rope_cache_ref`'s rows), row `2 * tokens + t` `dst + 1`
    broadcast (0 = skip: padding, or a row another DCP rank owns). One operand
    because every TensorCore-produced SparseCore operand costs the producer
    ~0.6 us at decode sizes (twin j-488b9087 / j-44074daf: one such op per
    operand per layer); 128-lane rows so the TensorCore (8, 128) tiling is
    already the SparseCore's linear layout (a [T, 384] operand cost a 0.6 us
    relayout, j-241c6f15). A SparseCore scalar comes from lane 0 of a VMEM
    vector.

    Up to `MAX_SEPARATE_WRITE_ROUNDS` rounds, each round fetches its dst
    vector and waits for it before the next. Rounds that share a semaphore
    set (`write_semaphore_sets`) fetch every dst vector at once and wait for
    all of them first, so four rounds pay one fetch round trip, not four.

    `early_dma` starts every round's dst vector fetch before the first one is
    waited, so the rounds pay one fetch round trip instead of one each. Rounds
    with a semaphore set each then wait their own fetch in turn; rounds that
    share a set already fetch together and wait for all first.
    """
    (rows_src,) = write_refs
    dst_vmem, dst_sem, write_sem = write_scratch
    num_rows = nope_cache_ref.shape[0]
    # One rope token per row of the SparseCore rope view (ROPE_WORDS, or
    # PACKED_ROPE_WORDS under packed rope).
    rope_words = rope_cache_ref.shape[-1]
    single_writer = fault == "no_fence"
    rounds = num_tokens if single_writer else pl.cdiv(num_tokens, NUM_SUBCORES)
    sets = write_semaphore_sets(num_tokens, fault)

    def dst_fetch(k):
        token = jnp.int32(k) if single_writer else subcore + k * NUM_SUBCORES
        return token, pltpu.make_async_copy(
            rows_src.bitcast(jnp.int32).at[
                pl.ds(WRITE_DST_PART * num_tokens + token, 1), pl.ds(0, NUM_LANES)
            ],
            dst_vmem.at[pl.ds(k, 1), :],
            dst_sem.at[k % sets],
        )

    # Rounds that share a semaphore set must all land before any dst is read
    # (a wait on a shared semaphore may be satisfied by another round's copy).
    fetch_together = sets < rounds and not single_writer
    fetch_ahead = (fetch_together or early_dma) and not single_writer
    fetches = [dst_fetch(k) for k in range(rounds)] if fetch_ahead else []
    for _, cp in fetches:
        cp.start()
    if fetch_together:
        for _, cp in fetches:
            cp.wait()
    copies = []
    for k in range(rounds):
        token, cp = fetches[k] if fetch_ahead else dst_fetch(k)
        if not fetch_ahead:
            cp.start()
        if not fetch_together:
            cp.wait()
        dst = dst_vmem[k, :][0] - 1  # stored as dst + 1 (< 2**31), 0 = skip
        if fault == "wrong_row":
            dst = dst + 1
        write = jnp.logical_and(dst >= 0, dst < num_rows)
        if fault == "ignore_owner":
            # A non-owned token written anyway (to row 0 of this shard).
            write = jnp.logical_and(token < num_tokens, dst < num_rows)
        if single_writer:
            write = jnp.logical_and(write, subcore == 0)
        row = jnp.clip(dst, 0, num_rows - 1)
        nope_cp = pltpu.make_async_copy(
            rows_src.at[pl.ds(WRITE_NOPE_PART * num_tokens + token, 1)],
            nope_cache_ref.at[pl.ds(row, 1)],
            write_sem.at[2 * (k % sets)],
        )
        rope_cp = pltpu.make_async_copy(
            rows_src.at[
                pl.ds(WRITE_ROPE_PART * num_tokens + token, 1), pl.ds(0, rope_words)
            ],
            rope_cache_ref.at[pl.ds(row, 1)],
            write_sem.at[2 * (k % sets) + 1],
        )
        if fault == "skip_write":
            continue

        @pl.when(write)
        def _(nope_cp=nope_cp, rope_cp=rope_cp):
            nope_cp.start()
            rope_cp.start()

        copies.append((write, nope_cp, rope_cp))

    def drain():
        for write, nope_cp, rope_cp in copies:

            @pl.when(write)
            def _(nope_cp=nope_cp, rope_cp=rope_cp):
                nope_cp.wait()
                rope_cp.wait()

    if fault == "no_fence":
        # Gather while the writes are still in flight: no wait, no barrier
        # before the gather; the caller drains at the end of the kernel.
        return drain
    drain()
    plsc.subcore_barrier()
    return None


def pack_write_rows(
    dst_rows: jax.Array, nope_rows: jax.Array, rope_rows: jax.Array
) -> jax.Array:
    """The write phase's single operand, u32[3 * Tp, 128] (see `_write_phase`).

    `dst_rows` i32[T] (negative = skip), `nope_rows` u32[T, 128] and
    `rope_rows` u32[T, 32 or 128] (token in words [0, 32), rest zero), packed
    for the SparseCore cache (`kv_cache_utils.pack_tokens`). Under packed rope
    the token is 16 words: u32[T, 16 or 128], words [0, 16). Tokens are padded
    to `Tp`, a whole number of subcore rounds (16); padding rows are skipped.
    """
    t = dst_rows.shape[0]
    if not 0 < t <= MAX_WRITE_TOKENS:
        raise ValueError(f"kv_write takes 1..{MAX_WRITE_TOKENS} tokens")
    if nope_rows.shape != (t, 128) or nope_rows.dtype != jnp.uint32:
        raise ValueError(f"nope_rows must be uint32[{t}, 128]")
    rope_widths = ((t, PACKED_ROPE_WORDS), (t, ROPE_WORDS), (t, 128))
    if rope_rows.shape not in rope_widths or rope_rows.dtype != jnp.uint32:
        raise ValueError(f"rope_rows must be uint32[{t}, 16, 32 or 128]")
    if rope_rows.shape[1] != 128:
        rope_rows = jnp.pad(rope_rows, ((0, 0), (0, 128 - rope_rows.shape[1])))
    tp = pl.cdiv(t, NUM_SUBCORES) * NUM_SUBCORES
    enc = jnp.where(dst_rows >= 0, dst_rows + 1, 0).astype(jnp.uint32)
    parts = [nope_rows, rope_rows, jnp.broadcast_to(enc[:, None], (t, 128))]
    return jnp.concatenate([jnp.pad(x, ((0, tp - t), (0, 0))) for x in parts], 0)


def read_ring_supported(out_size: int, atoms_per_batch: int, read_ring: int) -> bool:
    """Whether `dsa_gather_native_sc(read_ring=...)` takes this geometry: a
    ring of 2 to `MAX_READ_RING` slots dividing the resolved
    (`live_vec_geometry`), power-of-two atoms per batch, so every owner batch
    is whole ring rounds."""
    if read_ring > MAX_READ_RING:
        return False
    atoms = live_vec_geometry(out_size, atoms_per_batch)[2]
    # The same whole-ring-rounds rule as the ring gather (`ring_buffers`).
    return ring_gather_supported(atoms, read_ring)


def live_vec_geometry(out_size: int, atoms_per_batch: int) -> tuple[int, ...]:
    """Static gather geometry exactly as `dsa_gather_native_sc` resolves it.

    Returns ``(num_cores, num_subcores, atoms_per_batch, occurrences_per_batch,
    num_batches)``: `atoms_per_batch` after the clamp to what `out_size` can
    feed every owner, and the logical-batch count. A caller building
    ``live_vec`` itself uses these, so its live bound cannot drift from the
    one this module would derive from ``num_live_indices``.
    """
    try:
        tpu_info = pltpu.get_tpu_info()
    except ValueError:
        tpu_info = None
    sc_info = tpu_info.sparse_core if tpu_info is not None else None
    num_cores = sc_info.num_cores if sc_info is not None else NUM_CORES
    num_subcores = sc_info.num_subcores if sc_info is not None else NUM_SUBCORES
    num_owners = num_cores * num_subcores

    max_possible_atoms = out_size // (num_owners * OCCURRENCES_PER_ATOM)
    if atoms_per_batch > max_possible_atoms > 0:
        atoms_per_batch = max_possible_atoms
    if (
        atoms_per_batch > 0
        and max_possible_atoms > 0
        and out_size % (num_owners * OCCURRENCES_PER_ATOM) == 0
    ):
        atoms_per_batch = math.gcd(max_possible_atoms, atoms_per_batch)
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
    return num_cores, num_subcores, atoms_per_batch, occurrences_per_batch, num_batches


@functools.partial(
    jax.jit,
    static_argnames=(
        "out_size",
        "atoms_per_batch",
        "wait_mode",
        "serve_pipelined",
        "live_multiple",
        "is_dcp_mode",
        "linear_indices",
        "live_vec_offset",
        "write_fault",
        "packed_rope",
        "early_dma",
        "packed_out",
        "window_cache",
        "ring_buffers",
        "read_ring",
        "in_buffers",
        "skip_dead",
        "window_nope_skip",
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
    is_dcp_mode: bool = False,
    row_live_atoms: jax.Array | None = None,
    live_vec: jax.Array | None = None,
    linear_indices: bool = False,
    live_vec_offset: int | None = None,
    kv_write: jax.Array | tuple[jax.Array, jax.Array, jax.Array] | None = None,
    write_fault: str | None = None,
    packed_rope: bool = False,
    early_dma: bool = False,
    packed_out: bool = False,
    window_cache: bool = False,
    ring_buffers: int = 0,
    read_ring: int = 0,
    in_buffers: int = 2,
    skip_dead: bool = False,
    window_pieces: jax.Array | None = None,
    window_nope_skip: bool = False,
) -> tuple[jax.Array, ...]:
    """Gather explicit native-SC ``uint32`` NOPE and ROPE cache rows.

    ``nope_cache`` has one 128-word row per token. ``rope_cache`` has one
    128-word row per group of four tokens; each token owns a consecutive
    32-word quarter. The returned ROPE is register-transposed into the grouped
    TensorCore format expected by the shared attention consumer.

    ``num_live_indices`` (traced i32 scalar, optional) gathers only the logical
    batches covering the first ``num_live_indices`` rows; later rows are left
    unwritten. ``live_multiple`` is a static promise that ``num_live_indices``
    is a multiple of it; when that multiple covers whole owner rounds the
    per-owner tail guard is dropped.

    ``row_live_atoms`` (traced i32[query], optional) gathers only the first
    ``row_live_atoms[i]`` 64-slot atoms of index row ``i``; the other atoms'
    output rows are left unwritten. Composes with ``num_live_indices``.

    ``live_vec`` (traced i32[2 * NUM_LANES], optional; exclusive with
    ``num_live_indices``) is that live bound already in the kernel's own
    operand form -- lanes [0, 16) the live logical-batch count, [16, 32) the
    per-owner trip count, as `live_vec_geometry` defines them -- for a caller
    that computes it inside its own kernel (`prepare_capped_window_fused`).

    ``linear_indices`` hands the indices to the kernel as one flat i32[out_size]
    operand instead of [batches, atoms, 4, 16]. XLA lays a 1-D i32 array out
    linearly, which is the SparseCore operand layout, and a 128-lane 2-D
    [n, 128] producer output reshapes to it as a bitcast; the 4-D reshape
    otherwise costs two relayout copies (T(4,128), then linear). Same rows.

    ``live_vec_offset`` (static, with ``linear_indices``; exclusive with the
    other live forms): ``live_vec`` is read from the flat ``indices`` operand
    itself, at ``[live_vec_offset, live_vec_offset + 2 * NUM_LANES)``, past
    the ``out_size`` gathered indices -- the layout
    `prepare_capped_window_fused` writes, so its single output carries both.

    ``kv_write`` (TPU_MLA_KV_WRITE_IN_GATHER) = ``(dst_rows, nope_rows,
    rope_rows)``, T <= `MAX_WRITE_TOKENS`: i32[T] flattened cache rows
    (`page * page_size + slot`, negative = skip), u32[T, 128] and
    u32[T, 32 or 128] (16 or 128 under
    ``packed_rope``) tokens already packed for the SparseCore cache
    (`kv_cache_utils.pack_tokens`; a 128-wide rope operand carries the token
    in words [0, 32), or [0, 16), and avoids a relayout), or
    those three already in the kernel's one-operand form, `pack_write_rows`'s
    u32[3 * Tp, 128] (what the serving path hands over: one TensorCore
    producer). They are written into
    both caches in place before anything is gathered, and the call then also
    returns the updated ``(nope_cache, rope_cache)``. Bytes identical to
    `scatter.scatter` / `tc_scatter.scatter_caches` with the same rows.

    Args:
      nope_cache: explicit native-SC uint32[..., 128] cache.
      rope_cache: quarter-major uint32[..., 128] cache.
      indices: int32[query, topk] token indices.
      out_size: total number of gathered tokens (indices.size).
      atoms_per_batch: number of atoms per batch.
      wait_mode: "overlap_rope" or "before_rope".
      serve_pipelined: whether to pipeline the gather serving loop.
      is_dcp_mode: whether to enable DCP mode (skips gather for padding atoms).

    ``packed_rope`` reads (and ``kv_write`` writes) a ROPE cache whose tokens
    own 16-word eighths of a row (`SparseMLAKVCacheSpec.packed_rope`) instead
    of 32-word quarters. The gathered output is the same: the rope lanes past
    each token's 64 bytes are zeroed, exactly as the padded cache stores them.

    ``early_dma`` (TPU_MLA_GATHER_EARLY_DMA) starts the live-vector DMA, each
    owner's first index block (without ``row_live_atoms``) and every write
    round's dst vector at kernel entry, so they overlap the ``kv_write`` phase
    and its fence. The owner's batches then run in a double-buffered loop of
    their own that starts from that block, instead of the batch pipeline.
    Same rows gathered, same writes, same fence.

    ``in_buffers`` (TPU_SPARSE_MLA_GATHER_BUFFERS): atoms whose row gathers
    each subcore keeps in flight (2 = double buffering). Above 2 it needs
    128-word NOPE rows, no ``row_live_atoms`` and a divisor of
    ``atoms_per_batch``; the ``window_cache`` gather has its own fill loop and
    ignores it. Same rows gathered.

    ``skip_dead`` (TPU_SPARSE_MLA_GATHER_SKIP_DEAD) skips every 16-slot stream
    whose first index is `DEAD_STREAM`, leaving its output rows as they were,
    and deals the atoms out one at a time (owner o takes atoms o, o + 32, ...)
    instead of in whole batches, so the skipped work is spread evenly over the
    subcores. Needs the ring (``in_buffers`` > 2) and ``linear_indices``.

    ``packed_out`` (TPU_SPARSE_MLA_GATHER_PACKED_ROPE) returns the gathered
    ROPE without its zero tail: u32[out_size // 8, 128], each atom's 16 quads
    in 8 rows, row p holding quad p's 64 words then quad p + 8's
    (`expand_packed_rope` restores the padded rows). Half the ROPE bytes
    written here and read by the attention kernel; either cache layout.

    ``window_cache`` (TPU_PREFILL_GATHER_WINDOW_CACHE) takes the window
    prep's list (`kernel.prepare_capped_window_live_fused(window_cache=True)`):
    ``linear_indices`` entries in the `WINDOW_SPMEM` / `WINDOW_SKIP` encoding,
    then `WINDOW_META_ROWS` rows holding the window's pieces. Each call copies
    the window into Spmem once, reads window streams from there and skips
    streams without a live slot. Every live slot gets the same bytes; a
    skipped or window stream's dead slots get other finite rows.
    ``window_pieces`` (i32[128], with ``window_cache``) carries the meta row
    as its own operand instead (`kernel.prepare_physical_window_rows`), and
    ``indices`` then holds exactly ``out_size`` entries.

    ``window_nope_skip`` (with ``window_cache``): window streams whose entries
    carry `WINDOW_NOPE_SKIP` move only their rope rows, and an atom whose
    first stream does writes no nope rows; those output rows are left as they
    were (the attention kernel fills them from its own window copy).

    ``ring_buffers`` (> 0) gathers the same rows into the same outputs with
    that many atoms' row reads in flight per subcore (a manual ring) instead
    of the plain kernel's double-buffered pipeline. Takes the index list
    flat; no window cache, row_live_atoms, kv_write, live_vec_offset or
    is_dcp_mode.

    ``read_ring`` (TPU_MLA_GATHER_READ_RING; 0 = the atom pipeline) serves
    each owner's atoms in one loop with that many atoms' row reads in flight
    (a slot ring, one semaphore per slot) instead of the double-buffered
    per-batch atom pipeline. Takes ``linear_indices`` without
    ``row_live_atoms``, ``is_dcp_mode`` or ``window_cache``, and
    `read_ring_supported` geometry. Same rows. At most one of ``read_ring``
    and ``ring_buffers``.
    """
    if read_ring and (
        not read_ring_supported(out_size, atoms_per_batch, read_ring)
        or not linear_indices
        or row_live_atoms is not None
        or is_dcp_mode
        or window_cache
    ):
        raise ValueError(
            f"read_ring={read_ring} needs linear indices, no row_live_atoms, "
            "is_dcp_mode or window_cache and `read_ring_supported` "
            f"(out_size {out_size}, atoms_per_batch {atoms_per_batch})"
        )
    if read_ring and in_buffers > 2:
        raise ValueError(
            f"read_ring={read_ring} and in_buffers={in_buffers} are two row-read "
            "rings over the same live-group gather; set at most one"
        )
    if read_ring and ring_buffers:
        raise ValueError(
            f"read_ring={read_ring} and ring_buffers={ring_buffers} are two "
            "different row-read rings; set at most one"
        )
    if wait_mode not in ("overlap_rope", "before_rope"):
        raise ValueError(f"unknown {wait_mode=}")
    if in_buffers < 2:
        raise ValueError(f"in_buffers must be at least 2, got {in_buffers}")
    if nope_cache.dtype != jnp.uint32 or nope_cache.shape[-1] != 128:
        raise ValueError("native-SC NOPE must be explicit uint32[...,128]")
    if rope_cache.dtype != jnp.uint32 or rope_cache.shape[-1] != 128:
        raise ValueError("native-SC ROPE must be quarter-major uint32[...,128]")
    if indices.dtype != jnp.int32 or indices.ndim != 2:
        raise ValueError("indices must be int32[query, topk]")
    if window_pieces is not None and (
        not window_cache
        or window_pieces.shape != (128,)
        or window_pieces.dtype != jnp.int32
    ):
        raise ValueError("window_pieces must be i32[128], with window_cache")
    if live_vec_offset is None:
        meta = window_cache and window_pieces is None
        expected_size = out_size + (WINDOW_META_ROWS * 128 if meta else 0)
        if indices.size != expected_size:
            raise ValueError(
                f"indices has {indices.size} values, expected {expected_size}"
            )
    else:
        if not linear_indices:
            raise ValueError("live_vec_offset requires linear_indices")
        if live_vec_offset < out_size or indices.size < live_vec_offset + 2 * NUM_LANES:
            raise ValueError(
                f"live_vec_offset ({live_vec_offset}) must place the live vector "
                f"past the {out_size} indices, inside {indices.size} values"
            )

    if sum(x is not None for x in (num_live_indices, live_vec, live_vec_offset)) > 1:
        raise ValueError("pass one of num_live_indices, live_vec, live_vec_offset")
    num_cores, num_subcores, atoms_per_batch, occurrences_per_batch, num_batches = (
        live_vec_geometry(out_size, atoms_per_batch)
    )
    num_owners = num_cores * num_subcores
    owner_batch_size = num_owners * occurrences_per_batch
    batches_per_owner = num_batches // num_owners
    live = (
        num_live_indices is not None
        or live_vec is not None
        or live_vec_offset is not None
    )
    scratch_types = {"sem_ref": pltpu.SemaphoreType.DMA((ROPE_PACKING,))}
    if write_fault not in WRITE_FAULTS:
        raise ValueError(f"unknown {write_fault=}")
    # Arrays, or refs the kernel writes in place under `kv_write`.
    rope_words = PACKED_ROPE_WORDS if packed_rope else ROPE_WORDS
    nope_rows_view: Any = nope_cache.reshape(-1, 128)
    rope_rows_view: Any = rope_cache.reshape(-1, rope_words)
    if packed_rope and rope_rows_view.shape[0] != nope_rows_view.shape[0]:
        raise ValueError(
            f"packed rope cache holds {rope_rows_view.shape[0]} tokens, the NOPE "
            f"cache {nope_rows_view.shape[0]}"
        )
    write_tokens = 0
    if kv_write is not None:
        # The caches become refs the kernel writes in place (as
        # `scatter_utils.scatter_rows` does); frozen back after the call.
        nope_rows_view = jax.new_ref(nope_rows_view)
        rope_rows_view = jax.new_ref(rope_rows_view)
    operands = [
        nope_rows_view,
        rope_rows_view,
        (
            indices.reshape(-1)
            if linear_indices
            else indices.reshape(num_batches, atoms_per_batch, ROPE_PACKING, NUM_LANES)
        ),
    ]
    guard_tail = False
    if live_vec_offset is not None:
        scratch_types["live_vmem_ref"] = pltpu.VMEM((2 * NUM_LANES,), jnp.int32)
        scratch_types["live_sem_ref"] = pltpu.SemaphoreType.DMA((1,))
        guard_tail = live_multiple % owner_batch_size != 0
    elif live_vec is not None:
        if live_vec.shape != (2 * NUM_LANES,) or live_vec.dtype != jnp.int32:
            raise ValueError(f"live_vec must be int32[{2 * NUM_LANES}]")
        operands.append(live_vec)
        scratch_types["live_vmem_ref"] = pltpu.VMEM((2 * NUM_LANES,), jnp.int32)
        scratch_types["live_sem_ref"] = pltpu.SemaphoreType.DMA((1,))
        guard_tail = live_multiple % owner_batch_size != 0
    elif live:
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
    row_kwargs = {}
    if row_live_atoms is not None:
        # Rows of the first `out_size` indices; a `live_vec_offset` operand
        # carries its live vector past them, so the width is not its shape.
        num_rows = row_live_atoms.shape[0] if row_live_atoms.ndim == 1 else 0
        row_len = out_size // num_rows if num_rows else 0
        if (
            not num_rows
            or num_rows * row_len != out_size
            or row_len % OCCURRENCES_PER_ATOM
        ):
            raise ValueError("row_live_atoms must be i32[query] with 64-slot rows")
        row_atoms = row_len // OCCURRENCES_PER_ATOM
        vals = live_atom_lanes(row_live_atoms, num_batches, atoms_per_batch, row_atoms)
        rows_per_batch = vals.shape[1]
        operands.append(
            jnp.broadcast_to(
                vals[:, :, None], (num_batches, rows_per_batch, NUM_LANES)
            ).reshape(-1)
        )
        row_kwargs = dict(row_atoms=row_atoms, rows_per_batch=rows_per_batch)
    if ring_buffers:
        if (
            window_cache
            or live_vec_offset is not None
            or row_kwargs
            or kv_write is not None
            or is_dcp_mode
        ):
            raise ValueError(
                "ring_buffers takes no window_cache, live_vec_offset, "
                "row_live_atoms, kv_write or is_dcp_mode"
            )
        operands[2] = indices.reshape(-1)
        return _window_gather(
            operands,
            out_size=out_size,
            num_cores=num_cores,
            num_subcores=num_subcores,
            atoms_per_batch=atoms_per_batch,
            batches_per_owner=batches_per_owner,
            guard_tail=guard_tail,
            rope_words=rope_words,
            packed_out=packed_out,
            live=live,
            ring_buffers=ring_buffers,
        )
    if window_cache:
        if (
            not linear_indices
            or live_vec_offset is not None
            or row_kwargs
            or kv_write is not None
            or is_dcp_mode
        ):
            raise ValueError(
                "window_cache takes linear indices bounded by num_live_indices or "
                "live_vec, without row_live_atoms, kv_write or is_dcp_mode"
            )
        if window_pieces is not None:
            operands.append(window_pieces)
        return _window_gather(
            operands,
            out_size=out_size,
            num_cores=num_cores,
            num_subcores=num_subcores,
            atoms_per_batch=atoms_per_batch,
            batches_per_owner=batches_per_owner,
            guard_tail=guard_tail,
            rope_words=rope_words,
            packed_out=packed_out,
            live=live,
            separate_pieces=window_pieces is not None,
            nope_skip=window_nope_skip,
        )
    mesh = plsc.VectorSubcoreMesh(
        num_cores=num_cores,
        num_subcores=num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    num_base = len(operands)  # nope, rope, indices[, live_vec][, row atoms]
    if kv_write is not None:
        if not isinstance(kv_write, jax.Array) and kv_write[2].shape[-1] not in (
            rope_words,
            128,
        ):
            raise ValueError(
                f"kv_write rope rows are {kv_write[2].shape[-1]} words; this rope "
                f"cache takes {rope_words}-word tokens (or 128-lane rows)"
            )
        write_rows = (
            kv_write if isinstance(kv_write, jax.Array) else pack_write_rows(*kv_write)
        )
        if num_subcores != NUM_SUBCORES:
            raise ValueError(f"kv_write assumes {NUM_SUBCORES} subcores per core")
        padded = write_rows.shape[0] // WRITE_PARTS
        if (
            write_rows.shape != (WRITE_PARTS * padded, 128)
            or write_rows.dtype != jnp.uint32
            or not 0 < padded <= MAX_WRITE_TOKENS
            or padded % NUM_SUBCORES
        ):
            raise ValueError(
                f"write_rows must be uint32[3 * Tp, 128], Tp a multiple of "
                f"{NUM_SUBCORES} up to {MAX_WRITE_TOKENS}; got "
                f"{write_rows.shape} {write_rows.dtype}"
            )
        if row_kwargs and padded > NUM_SUBCORES:
            # Deterministic device hang on v7x (both atom sizes, either live
            # form): a two-round write phase together with the per-row live
            # gather never completes. One round (<= 16 tokens) runs correctly.
            raise ValueError(
                f"row_live_atoms with a {padded}-token kv_write (more than "
                f"{NUM_SUBCORES}) hangs the kernel; drop one of them"
            )
        operands.append(write_rows)
        rounds = write_slots(padded, write_fault)
        scratch_types["write_dst_vmem"] = pltpu.VMEM((rounds, NUM_LANES), jnp.int32)
        sems = write_semaphore_sets(padded, write_fault)
        scratch_types["write_dst_sem"] = pltpu.SemaphoreType.DMA((sems,))
        scratch_types["write_sem"] = pltpu.SemaphoreType.DMA((2 * sems,))
        write_tokens = padded
    if read_ring:
        rope_rows = PACKED_OUT_ROWS if packed_out else QUADS_PER_ATOM
        scratch_types["ring_nope_ref"] = pltpu.VMEM(
            (read_ring, OCCURRENCES_PER_ATOM, 128), jnp.uint32
        )
        scratch_types["ring_rope_ref"] = pltpu.VMEM(
            (read_ring, OCCURRENCES_PER_ATOM, rope_words), jnp.uint32
        )
        scratch_types["ring_out_ref"] = pltpu.VMEM(
            (read_ring, rope_rows, 128), jnp.uint32
        )
        scratch_types["ring_read_sem"] = pltpu.SemaphoreType.DMA((read_ring,))
        scratch_types["ring_write_sem"] = pltpu.SemaphoreType.DMA((read_ring,))
    if skip_dead and (
        in_buffers <= 2 or not linear_indices or row_kwargs or is_dcp_mode
    ):
        raise ValueError(
            "skip_dead needs in_buffers > 2 and linear_indices, without "
            "row_live_atoms or is_dcp_mode"
        )
    if in_buffers > 2:
        if row_kwargs or atoms_per_batch % in_buffers:
            raise ValueError(
                f"in_buffers={in_buffers} needs whole groups of atoms per batch "
                f"(atoms_per_batch {atoms_per_batch}) and no "
                "row_live_atoms"
            )
        ring_rope_rows = PACKED_OUT_ROWS if packed_out else QUADS_PER_ATOM
        scratch_types["ring_nope_ref"] = pltpu.VMEM(
            (in_buffers, OCCURRENCES_PER_ATOM, 128), jnp.uint32
        )
        scratch_types["ring_rope_ref"] = pltpu.VMEM(
            (in_buffers, OCCURRENCES_PER_ATOM, rope_words), jnp.uint32
        )
        scratch_types["ring_rope_out_ref"] = pltpu.VMEM(
            (in_buffers, ring_rope_rows, 128), jnp.uint32
        )
        scratch_types["ring_in_sem"] = pltpu.SemaphoreType.DMA((in_buffers,))
        scratch_types["ring_out_sem"] = pltpu.SemaphoreType.DMA((in_buffers,))
    if (early_dma or read_ring or skip_dead) and not row_kwargs:
        scratch_types["index_vmem_ref"] = pltpu.VMEM(
            (2, occurrences_per_batch)
            if linear_indices
            else (2, 1, atoms_per_batch, ROPE_PACKING, NUM_LANES),
            jnp.int32,
        )
        scratch_types["index_sem_ref"] = pltpu.SemaphoreType.DMA((2,))
    inner = functools.partial(
        _kernel,
        core_axis_name=mesh.core_axis_name,
        subcore_axis_name=mesh.subcore_axis_name,
        num_owners=num_owners,
        atoms_per_batch=atoms_per_batch,
        batches_per_owner=batches_per_owner,
        wait_mode=wait_mode,
        serve_pipelined=serve_pipelined,
        guard_tail=guard_tail,
        is_dcp_mode=is_dcp_mode,
        linear_indices=linear_indices,
        write_tokens=write_tokens,
        write_fault=write_fault,
        **row_kwargs,
        rope_words=rope_words,
        early_dma=early_dma,
        packed_out=packed_out,
        read_ring=read_ring,
        in_buffers=in_buffers,
        skip_dead=skip_dead,
    )

    def body(*refs, write_dst_vmem=None, write_dst_sem=None, write_sem=None, **scr):
        ins, (nope_o, rope_o) = refs[:-2], refs[-2:]
        nope, rope, idx = ins[:3]
        extras = list(ins[3:num_base])  # [live_vec][, row atoms]
        kw = {}
        if live_vec_offset is not None:
            # The fused prep's live vector rides in the indices operand itself.
            kw["live_hbm_ref"] = idx.at[pl.ds(live_vec_offset, 2 * NUM_LANES)]
        elif live:
            kw["live_hbm_ref"] = extras.pop(0)
        if row_kwargs:
            kw["row_atoms_hbm_ref"] = extras.pop(0)
        if kv_write is not None:
            kw["write_refs"] = tuple(ins[num_base:])
            kw["write_scratch"] = (write_dst_vmem, write_dst_sem, write_sem)
        return inner(nope, rope, idx, nope_o, rope_o, **kw, **scr)

    outs = core_map_helper.kernel(
        body,
        out_type=(
            jax.ShapeDtypeStruct((out_size, 128), jnp.uint32),
            jax.ShapeDtypeStruct(
                (out_size // (2 * ROPE_PACKING if packed_out else ROPE_PACKING), 128),
                jnp.uint32,
            ),
        ),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=False,
            needs_layout_passes=True,
            disable_bounds_checks=True,
        ),
        scratch_types=scratch_types,
        mesh=mesh,
        name=(
            f"sc_native_sc_gather_a{atoms_per_batch}_{wait_mode}_"
            f"{'pipe' if serve_pipelined else 'nopipe'}{'_live' if live else ''}"
            f"{'_rowlive' if row_kwargs else ''}"
            f"{'_kvw' if kv_write is not None else ''}"
            f"{'_packedrope' if packed_rope else ''}"
            f"{'_early' if early_dma else ''}"
            f"{'_packedout' if packed_out else ''}"
            f"{f'_ring{read_ring}' if read_ring else ''}"
            f"{f'_buf{in_buffers}' if in_buffers != 2 else ''}"
            f"{'_skipdead' if skip_dead else ''}"
        ),
    )(*operands)
    if kv_write is None:
        return outs
    return (
        *outs,
        jax.freeze(nope_rows_view).reshape(nope_cache.shape),
        jax.freeze(rope_rows_view).reshape(rope_cache.shape),
    )
