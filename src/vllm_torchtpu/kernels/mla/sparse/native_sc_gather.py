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
"""Native SparseCore indirect gather for GLM-5.2 sparse MLA caches.

Supports both the unified 576B SparseCore cache (`uint32[..., 128]` with 144
words/token = 128 NOPE + 16 ROPE words) and the legacy split (NOPE, ROPE)
SparseCore tables.

On generation-7 TPUs (v7x), the DMA-ring path (`_sring_kernel`, `ring_slots >=
2`) combines:
  - Large `step_rows` (`128` preferred when `batch_rows // 128 > ring_slots`,
    otherwise `64`) issuing multi-row `stream.indirect.gather` bursts with
    `ring_slots - 1` steps in flight;
  - Source-only push semaphores (`src_sem=` + `.wait_read()` inside the loop
    and a single `.wait_write()` fence at kernel exit), eliminating in-loop
    `sfence.stream.hbm` stalls;
  - Optional per-step liveness masking (`live_row_counts`) and four-quarter
    owner rotation (`_rotate_owner`) so DCP ranks skip dead trailing top-k
    entries;
  - Zero VMEM NOPE copy and a compact `lax.fori_loop` ROPE transpose;
  - Double-buffered index staging (`2 * batch_rows`) so subcore VMEM stays
    compact for large query chunks, and a small-M unified bulk-index path
    (`_sring_bulkidx_unified_kernel`, `batches_per_owner <= 8`) that packs
    live 512-row index quarters directly on SparseCore and upgrades ring depth
    to 8 when VMEM fits.
"""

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
ROPE_PACKING = 4  # 4 tokens per 128w row (s128)
ROPE_PACKING_P64 = 8  # 8 tokens per 128w row (p64)
ROPE_WORDS = 32  # 128B padded ROPE row
UNIFIED_NOPE_WORDS = 128
UNIFIED_ROPE_WORDS = 16
UNIFIED_TOKEN_WORDS = UNIFIED_NOPE_WORDS + UNIFIED_ROPE_WORDS  # 144
OCCURRENCES_PER_ATOM = ROPE_PACKING * NUM_LANES  # 64
QUADS_PER_ATOM = OCCURRENCES_PER_ATOM // ROPE_PACKING  # 16


def transpose_quad(rows: list[jax.Array]) -> list[jax.Array]:
    """Transposes 4 ``(1, w)`` uint32 rows into 4 byte-banded ``(1, w)`` rows.

    Each input word holds 4 consecutive bytes of one token; output band ``b``
    packs byte ``b`` of all 4 tokens into a single uint32 word per word column.
    """
    m0 = jnp.uint32(0x00FF00FF)
    m1 = jnp.uint32(0x0000FFFF)
    r0, r1, r2, r3 = rows
    t0 = (r0 & m0) | ((r1 & m0) << 8)
    t1 = ((r0 >> 8) & m0) | (r1 & ~m0)
    t2 = (r2 & m0) | ((r3 & m0) << 8)
    t3 = ((r2 >> 8) & m0) | (r3 & ~m0)
    return [
        (t0 & m1) | ((t2 & m1) << 16),
        (t1 & m1) | ((t3 & m1) << 16),
        (t0 >> 16) | (t2 & ~m1),
        (t1 >> 16) | (t3 & ~m1),
    ]


def _load_live_counts(live_hbm_ref, live_vmem_ref, live_sem_ref):
    """Copies the 2x16-lane live-batch vector into VMEM and returns scalars."""
    cp = pltpu.make_async_copy(live_hbm_ref, live_vmem_ref, live_sem_ref.at[0])
    cp.start()
    cp.wait()
    live_batches = live_vmem_ref[pl.ds(0, NUM_LANES)][0]
    owner_batches = live_vmem_ref[pl.ds(NUM_LANES, NUM_LANES)][0]
    return live_batches, owner_batches


def _rope_transpose_rolled(
    src_ref: Any,
    dst_ref: Any,
    *,
    col_off: int,
    step_rows: int,
    rope_words: int,
    pack_rope_p64: bool,
    zero_tail: bool,
):
    """Compact `lax.fori_loop` ROPE byte-band transpose for `step_rows` tokens."""
    if pack_rope_p64:
        assert rope_words == UNIFIED_ROPE_WORDS
        n_out_rows = step_rows // ROPE_PACKING_P64

        def _rt_p64(row, _):
            base = row * ROPE_PACKING_P64
            d0 = transpose_quad(
                [
                    src_ref[pl.ds(base + s, 1), pl.ds(col_off, 16)]
                    for s in range(ROPE_PACKING)
                ]
            )
            d1 = transpose_quad(
                [
                    src_ref[pl.ds(base + 4 + s, 1), pl.ds(col_off, 16)]
                    for s in range(ROPE_PACKING)
                ]
            )
            for band in range(ROPE_PACKING):
                dst_ref[pl.ds(row, 1), pl.ds(band * 16, 16)] = d0[band]
                dst_ref[pl.ds(row, 1), pl.ds(64 + band * 16, 16)] = d1[band]
            return 0

        lax.fori_loop(0, n_out_rows, _rt_p64, 0)
        return

    n_out_rows = step_rows // ROPE_PACKING

    def _rt_s128(row, _):
        base = row * ROPE_PACKING
        data = transpose_quad(
            [
                src_ref[pl.ds(base + s, 1), pl.ds(col_off, rope_words)]
                for s in range(ROPE_PACKING)
            ]
        )
        for band in range(ROPE_PACKING):
            dst_ref[pl.ds(row, 1), pl.ds(band * rope_words, rope_words)] = data[band]
        if zero_tail and ROPE_PACKING * rope_words < 128:
            z = jnp.zeros((1, rope_words), jnp.uint32)
            for band in range(ROPE_PACKING, 128 // rope_words):
                dst_ref[pl.ds(row, 1), pl.ds(band * rope_words, rope_words)] = z
        return 0

    lax.fori_loop(0, n_out_rows, _rt_s128, 0)


def _rope_transpose_atom(
    load_row: Callable[[int], Any],
    rope_dst: Any,
    rope_words: int,
    *,
    zero_tail: bool,
    pack_rope_p64: bool = False,
):
    """Writes one atom's 64 gathered ROPE rows into `(16, 128)` or `(8, 128)`."""
    if pack_rope_p64:
        assert rope_words == UNIFIED_ROPE_WORDS
        for row in range(QUADS_PER_ATOM // 2):
            d0 = transpose_quad(
                [load_row((2 * row) * ROPE_PACKING + s) for s in range(ROPE_PACKING)]
            )
            d1 = transpose_quad(
                [
                    load_row((2 * row + 1) * ROPE_PACKING + s)
                    for s in range(ROPE_PACKING)
                ]
            )
            for band in range(ROPE_PACKING):
                rope_dst[pl.ds(row, 1), pl.ds(band * 16, 16)] = d0[band]
                rope_dst[pl.ds(row, 1), pl.ds(64 + band * 16, 16)] = d1[band]
        return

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


def _kernel(
    *args: Any,
    unified: bool,
    core_axis_name: str,
    subcore_axis_name: str,
    num_owners: int,
    atoms_per_batch: int,
    batches_per_owner: int,
    wait_mode: str,
    serve_pipelined: bool,
    live: bool,
    guard_tail: bool = False,
    rope_words: int = ROPE_WORDS,
    pack_rope_p64: bool = False,
    has_out_offsets: bool = False,
    **scratch: Any,
):
    """Nested `emit_pipeline` fallback for tiny batches or non-v7 hardware."""
    idx = 0
    nope_hbm_ref = args[idx]
    idx += 1
    rope_hbm_ref = None
    if not unified:
        rope_hbm_ref = args[idx]
        idx += 1
    indices_hbm_ref = args[idx]
    idx += 1
    live_hbm_ref = None
    if live:
        live_hbm_ref = args[idx]
        idx += 1
    out_off_hbm_ref = None
    if has_out_offsets:
        out_off_hbm_ref = args[idx]
        idx += 1
    nope_out_hbm_ref = args[idx]
    rope_out_hbm_ref = args[idx + 1]
    live_vmem_ref = scratch.get("live_vmem_ref")
    live_sem_ref = scratch.get("live_sem_ref")
    out_off_vmem_ref = scratch.get("out_off_vmem_ref")
    out_off_sem_ref = scratch.get("out_off_sem_ref")

    owner = lax.axis_index((core_axis_name, subcore_axis_name))
    live_batches = owner_batches = None
    if live_hbm_ref is not None:
        live_batches, owner_batches = _load_live_counts(
            live_hbm_ref, live_vmem_ref, live_sem_ref
        )
    r_rows_atom = QUADS_PER_ATOM // 2 if pack_rope_p64 else QUADS_PER_ATOM
    nope_row_offset: Any = 0
    rope_block_offset: Any = 0
    if out_off_hbm_ref is not None:
        nope_row_offset, rope_row_offset = _load_live_counts(
            out_off_hbm_ref, out_off_vmem_ref, out_off_sem_ref
        )
        rope_block_offset = lax.div(rope_row_offset, jnp.int32(r_rows_atom))

    def serve_batch(indices_ref):
        owner_batch = pl.program_id(0)
        logical_batch = owner + owner_batch * num_owners
        occurrence_base = (
            nope_row_offset + logical_batch * atoms_per_batch * OCCURRENCES_PER_ATOM
        )

        def values(atom, stream):
            return indices_ref[0, atom, stream, :]

        def destinations(atom, stream):
            return pl.ds(
                occurrence_base + atom * OCCURRENCES_PER_ATOM + stream * NUM_LANES,
                NUM_LANES,
            )

        def body(*refs):
            atom = pl.program_id(0)
            if unified:
                kv_inputs = refs[:ROPE_PACKING]
                rope_output = refs[-1]
                nope_copies = []
                for stream in range(ROPE_PACKING):
                    copy = pltpu.make_async_copy(
                        kv_inputs[stream].at[:, pl.ds(0, 128)],
                        nope_out_hbm_ref.at[destinations(atom, stream), :],
                        None,
                    )
                    copy.start()
                    nope_copies.append(copy)
                if wait_mode == "before_rope":
                    for copy in nope_copies:
                        copy.wait()

                def load_row(rank):
                    return kv_inputs[rank // NUM_LANES][
                        pl.ds(rank % NUM_LANES, 1), pl.ds(128, rope_words)
                    ]

                _rope_transpose_atom(
                    load_row,
                    rope_output,
                    rope_words,
                    zero_tail=not pack_rope_p64,
                    pack_rope_p64=pack_rope_p64,
                )
                if wait_mode == "overlap_rope":
                    for copy in nope_copies:
                        copy.wait()
            else:
                nope_inputs = refs[:ROPE_PACKING]
                rope_inputs = refs[ROPE_PACKING : 2 * ROPE_PACKING]
                rope_output = refs[-1]
                nope_copies = []
                for stream in range(ROPE_PACKING):
                    copy = pltpu.make_async_copy(
                        nope_inputs[stream],
                        nope_out_hbm_ref.at[destinations(atom, stream), :],
                        None,
                    )
                    copy.start()
                    nope_copies.append(copy)
                if wait_mode == "before_rope":
                    for copy in nope_copies:
                        copy.wait()

                def load_row(rank):
                    return rope_inputs[rank // NUM_LANES][
                        pl.ds(rank % NUM_LANES, 1), pl.ds(0, rope_words)
                    ]

                _rope_transpose_atom(
                    load_row,
                    rope_output,
                    rope_words,
                    zero_tail=not pack_rope_p64,
                    pack_rope_p64=pack_rope_p64,
                )
                if wait_mode == "overlap_rope":
                    for copy in nope_copies:
                        copy.wait()

        rope_out_spec = pl.BlockSpec(
            (r_rows_atom, 128),
            lambda atom: (
                rope_block_offset + logical_batch * atoms_per_batch + atom,
                0,
            ),
        )
        if unified:
            in_specs = tuple(
                pl.BlockSpec(
                    (pl.Indirect(NUM_LANES), UNIFIED_TOKEN_WORDS),
                    lambda atom, stream=stream: (values(atom, stream), 0),
                )
                for stream in range(ROPE_PACKING)
            )
            pipe_args = (*([nope_hbm_ref] * ROPE_PACKING), rope_out_hbm_ref)
        else:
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
            in_specs = nope_specs + rope_specs
            pipe_args = (
                *([nope_hbm_ref] * ROPE_PACKING),
                *([rope_hbm_ref] * ROPE_PACKING),
                rope_out_hbm_ref,
            )

        def run_inner():
            pltpu.emit_pipeline(
                body,
                grid=(atoms_per_batch,),
                in_specs=in_specs,
                out_specs=(rope_out_spec,),
                no_pipelining=not serve_pipelined,
            )(*pipe_args)

        if live_batches is not None and guard_tail:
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
        assert owner_batches is not None

        @pl.when(owner_batches > 0)
        def _serve_live():
            pltpu.emit_pipeline(
                serve_batch,
                grid=(owner_batches,),
                in_specs=(indices_spec,),
            )(indices_hbm_ref)


def _sring_kernel(
    *args: Any,
    unified: bool,
    core_axis_name: str,
    subcore_axis_name: str,
    num_owners: int,
    step_rows: int,
    steps_per_batch: int,
    batches_per_owner: int,
    ring_slots: int,
    live: bool,
    atom_mask: bool,
    rotate_owners: bool,
    guard_tail: bool,
    rope_words: int,
    pack_rope_p64: bool,
    has_out_offsets: bool = False,
    **scratch: Any,
):
    """High-throughput SparseCore DMA ring (`src_sem` + 128/64-row + live-row skip).

    Combines:
      - Large `step_rows` (`128` or `64`) with `ring_slots - 1` steps in flight
        and double-buffered `idx_buf` (`2 * steps_per_batch * step_rows`).
      - Source-only push semaphores (`src_sem=` + `.wait_read()` inside the
        loop and a single `.wait_write()` fence at kernel exit), avoiding
        in-loop `sfence.stream.hbm` pipeline stalls.
      - Optional per-step liveness mask (`atom_live_hbm_ref`) and four-quarter
        owner rotation (`_rotate_owner`) so DCP ranks skip dead trailing rows.
      - Zero VMEM NOPE copy (`kv_buf[s, :, 0:128]` for unified 576B;
        contiguous `nope_buf[s]` for dual-table) and compact `lax.fori_loop`
        ROPE transpose.
    """
    idx = 0
    nope_hbm_ref = args[idx]
    idx += 1
    rope_hbm_ref = None
    if not unified:
        rope_hbm_ref = args[idx]
        idx += 1
    indices_hbm_ref = args[idx]
    idx += 1
    live_hbm_ref = None
    if live:
        live_hbm_ref = args[idx]
        idx += 1
    atom_live_hbm_ref = None
    if atom_mask:
        atom_live_hbm_ref = args[idx]
        idx += 1
    out_off_hbm_ref = None
    if has_out_offsets:
        out_off_hbm_ref = args[idx]
        idx += 1
    nope_out_hbm_ref = args[idx]
    rope_out_hbm_ref = args[idx + 1]

    rope_out_buf = scratch["rope_out_buf"]
    idx_buf = scratch["idx_buf"]
    idx_sem = scratch["idx_sem"]
    np_sem = scratch["np_sem"]
    rp_sem = scratch["rp_sem"]
    if unified:
        kv_buf = scratch["kv_buf"]
        g_sem = scratch["g_sem"]
        nope_buf = rin_buf = gn_sem = gr_sem = None
    else:
        nope_buf = scratch["nope_buf"]
        rin_buf = scratch["rin_buf"]
        gn_sem = scratch["gn_sem"]
        gr_sem = scratch["gr_sem"]
        kv_buf = g_sem = None
    live_vmem_ref = scratch.get("live_vmem_ref")
    live_sem_ref = scratch.get("live_sem_ref")
    atom_live_vmem_ref = scratch.get("atom_live_vmem_ref")
    atom_live_sem_ref = scratch.get("atom_live_sem_ref")
    out_off_vmem_ref = scratch.get("out_off_vmem_ref")
    out_off_sem_ref = scratch.get("out_off_sem_ref")

    owner = lax.axis_index((core_axis_name, subcore_axis_name))
    batch_rows = steps_per_batch * step_rows
    log_steps = steps_per_batch.bit_length() - 1
    r_rows_step = (
        step_rows // ROPE_PACKING_P64 if pack_rope_p64 else step_rows // ROPE_PACKING
    )

    def logical_batch(b):
        if rotate_owners:
            return _rotate_owner(owner, b) + b * num_owners
        return owner + b * num_owners

    if live_hbm_ref is not None:
        live_batches, owner_batches = _load_live_counts(
            live_hbm_ref, live_vmem_ref, live_sem_ref
        )
        if guard_tail:
            last = logical_batch(owner_batches - 1)
            owner_batches = owner_batches - jnp.where(last >= live_batches, 1, 0)
    else:
        owner_batches = jnp.int32(batches_per_owner)
    num_steps = owner_batches * steps_per_batch

    if atom_live_hbm_ref is not None:
        assert atom_live_vmem_ref is not None and atom_live_sem_ref is not None
        cp = pltpu.make_async_copy(
            atom_live_hbm_ref, atom_live_vmem_ref, atom_live_sem_ref.at[0]
        )
        cp.start()
        cp.wait()

    nope_row_offset: Any = 0
    rope_row_offset: Any = 0
    if out_off_hbm_ref is not None:
        nope_row_offset, rope_row_offset = _load_live_counts(
            out_off_hbm_ref, out_off_vmem_ref, out_off_sem_ref
        )

    def batch_of(j):
        return lax.shift_right_logical(j, log_steps)

    def step_in_batch(j):
        return jnp.bitwise_and(j, steps_per_batch - 1)

    def global_step(j):
        return logical_batch(batch_of(j)) * steps_per_batch + step_in_batch(j)

    def slot(j):
        return jnp.bitwise_and(j, ring_slots - 1)

    def is_live(j):
        assert atom_live_vmem_ref is not None
        g = global_step(jnp.maximum(j, 0))
        return atom_live_vmem_ref[pl.ds(g, NUM_LANES)][0] != 0

    def when_live(j, *, lag=0, in_bounds=False):
        target = j - lag if atom_live_hbm_ref is not None and lag else j
        cond = j >= lag if lag and not in_bounds else None
        if atom_live_hbm_ref is None:
            if cond is None:
                return lambda f: f()
            return pl.when(cond)
        live_flag = is_live(target)
        return pl.when(live_flag if cond is None else jnp.logical_and(cond, live_flag))

    def idx_copy(b):
        half = jnp.bitwise_and(b, 1)
        return pltpu.make_async_copy(
            indices_hbm_ref.at[logical_batch(b)],
            idx_buf.at[pl.ds(half * batch_rows, batch_rows)],
            idx_sem.at[half],
        )

    def gather_copies(j):
        half = jnp.bitwise_and(batch_of(j), 1)
        sel = idx_buf.at[
            pl.ds(half * batch_rows + step_in_batch(j) * step_rows, step_rows)
        ]
        s = slot(j)
        if unified:
            assert kv_buf is not None and g_sem is not None
            return (
                pltpu.make_async_copy(nope_hbm_ref.at[sel], kv_buf.at[s], g_sem.at[s]),
            )
        assert (
            nope_buf is not None
            and gn_sem is not None
            and rope_hbm_ref is not None
            and rin_buf is not None
            and gr_sem is not None
        )
        return (
            pltpu.make_async_copy(nope_hbm_ref.at[sel], nope_buf.at[s], gn_sem.at[s]),
            pltpu.make_async_copy(rope_hbm_ref.at[sel], rin_buf.at[s], gr_sem.at[s]),
        )

    def np_cp(j):
        s = slot(j)
        off = nope_row_offset + global_step(j) * step_rows
        if unified:
            assert kv_buf is not None
            src = kv_buf.at[s, :, pl.ds(0, 128)]
        else:
            assert nope_buf is not None
            src = nope_buf.at[s]
        return pltpu.make_async_copy(
            src,
            nope_out_hbm_ref.at[pl.ds(off, step_rows), :],
            src_sem=np_sem.at[s],
        )

    def rp_cp(j):
        h = jnp.bitwise_and(j, 1)
        off = rope_row_offset + global_step(j) * r_rows_step
        return pltpu.make_async_copy(
            rope_out_buf.at[h],
            rope_out_hbm_ref.at[pl.ds(off, r_rows_step), :],
            src_sem=rp_sem.at[h],
        )

    def start_gather(j):
        a = step_in_batch(j)
        b = batch_of(j)

        @pl.when((a == 0) & (b > 0))
        def _():
            idx_copy(b).wait()

        # Prefetch batch b+1 into the opposite idx_buf half once all gathers
        # reading batch b-1's half have completed (guaranteed when a == ring_slots
        # and steps_per_batch > ring_slots).
        @pl.when((a == ring_slots) & (b + 1 < owner_batches))
        def _():
            idx_copy(b + 1).start()

        @when_live(j)
        def _():
            for cp in gather_copies(j):
                cp.start()

    @pl.when(num_steps > 0)
    def _run():
        first = idx_copy(jnp.int32(0))
        first.start()
        if not pack_rope_p64 and ROPE_PACKING * rope_words < 128:
            # Zero unused ROPE tail bands once upfront while first idx DMA arrives.
            z = jnp.zeros((16, rope_words), jnp.uint32)
            for h in range(2):
                for rr in range(r_rows_step // 16):
                    for b in range(ROPE_PACKING, 128 // rope_words):
                        rope_out_buf[
                            h, pl.ds(rr * 16, 16), pl.ds(b * rope_words, rope_words)
                        ] = z
        first.wait()

        for j in range(ring_slots - 1):
            pl.when(j < num_steps)(functools.partial(start_gather, jnp.int32(j)))

        def step(j, carry):
            @when_live(j)
            def _():
                for cp in gather_copies(j):
                    cp.wait()
                np_cp(j).start()

            @when_live(j, lag=2)
            def _():
                rp_cp(j - 2).wait_read()

            @when_live(j)
            def _():
                s = slot(j)
                h = jnp.bitwise_and(j, 1)
                if unified:
                    assert kv_buf is not None
                    rope_src = kv_buf.at[s]
                else:
                    assert rin_buf is not None
                    rope_src = rin_buf.at[s]
                _rope_transpose_rolled(
                    rope_src,
                    rope_out_buf.at[h],
                    col_off=128 if unified else 0,
                    step_rows=step_rows,
                    rope_words=rope_words,
                    pack_rope_p64=pack_rope_p64,
                    zero_tail=False,
                )
                rp_cp(j).start()

            # Free slot(j - 1) once its NOPE push DMA finishes reading VMEM.
            @when_live(j, lag=1)
            def _():
                np_cp(j - 1).wait_read()

            pl.when(j + ring_slots - 1 < num_steps)(
                functools.partial(start_gather, j + ring_slots - 1)
            )
            return carry

        lax.fori_loop(0, num_steps, step, 0)

        @when_live(num_steps, lag=1, in_bounds=True)
        def _():
            np_cp(num_steps - 1).wait_read()
            rp_cp(num_steps - 1).wait_read()

        @when_live(num_steps, lag=2)
        def _():
            rp_cp(num_steps - 2).wait_read()

        # Fence all push-stream writes before the HBM consumer can run.
        np_cp(num_steps - 1).wait_write()
        rp_cp(num_steps - 1).wait_write()


def _sring_bulkidx_unified_kernel(
    kv_hbm_ref: Any,  # u32[num_tokens, 144]
    indices_hbm_ref: Any,  # i32[num_batches, 512]
    b_live_steps_hbm_ref: Any,  # i32[num_batches]
    nope_out_hbm_ref: Any,  # u32[out_size, 128]
    rope_out_hbm_ref: Any,  # u32[out_size // 4, 128]
    *,
    core_axis_name: str,
    subcore_axis_name: str,
    num_owners: int,
    batches_per_owner: int,
    step_rows: int,
    steps_per_batch: int,
    ring_slots: int,
    **scratch: Any,
):
    """Small-M unified 576B SparseCore gather with on-SC live-quarter packing.

    For Decode shapes (`T <= 64`, `topk = 2048`, `batches_per_owner <= 8`), all
    live 512-row index quarters for a subcore fit in <= 16 KiB of subcore VMEM.
    Each subcore packs its <= 8 quarters locally on SparseCore (zero TensorCore
    `argsort`/`take_along_axis` overhead) and preloads only the live quarters
    upfront, eliminating dead-batch index DMAs, dead-quarter loop iterations,
    and per-batch ring drains while enabling `ring_slots = 8`.
    """
    kv_buf = scratch["kv_buf"]
    rope_out_buf = scratch["rope_out_buf"]
    idx_buf = scratch["idx_buf"]
    bs_all_vmem = scratch["bs_all_vmem"]
    lb_vmem = scratch["lb_vmem"]
    bs_vmem = scratch["bs_vmem"]
    g_sem = scratch["g_sem"]
    np_sem = scratch["np_sem"]
    rp_sem = scratch["rp_sem"]
    idx_sem = scratch["idx_sem"]
    meta_sem = scratch["meta_sem"]

    owner = lax.axis_index((core_axis_name, subcore_axis_name))
    r_rows_step = step_rows // ROPE_PACKING
    batch_rows = steps_per_batch * step_rows
    log_spb = steps_per_batch.bit_length() - 1
    num_batches = batches_per_owner * num_owners

    c0 = pltpu.make_async_copy(
        b_live_steps_hbm_ref,
        bs_all_vmem.at[pl.ds(0, num_batches)],
        meta_sem.at[0],
    )
    c0.start()
    # Zero unused ROPE tail bands once upfront while the tiny metadata DMA arrives.
    z = jnp.zeros((16, UNIFIED_ROPE_WORDS), jnp.uint32)
    for h in range(2):
        for rr in range(r_rows_step // 16):
            for band in range(ROPE_PACKING, 128 // UNIFIED_ROPE_WORDS):
                rope_out_buf[
                    h,
                    pl.ds(rr * 16, 16),
                    pl.ds(band * UNIFIED_ROPE_WORDS, UNIFIED_ROPE_WORDS),
                ] = z
    c0.wait()

    def _pack_and_start_idx(b, n_live):
        lb = _rotate_owner(owner, b) + b * num_owners
        steps = bs_all_vmem[pl.ds(lb, NUM_LANES)][0]
        is_live_b = steps > 0

        @pl.when(is_live_b)
        def _():
            lb_vmem[pl.ds(n_live * NUM_LANES, NUM_LANES)] = jnp.full(
                (NUM_LANES,), lb, jnp.int32
            )
            bs_vmem[pl.ds(n_live * NUM_LANES, NUM_LANES)] = jnp.full(
                (NUM_LANES,), steps, jnp.int32
            )
            pltpu.make_async_copy(
                indices_hbm_ref.at[lb],
                idx_buf.at[pl.ds(n_live * batch_rows, batch_rows)],
                idx_sem.at[n_live],
            ).start()

        return n_live + is_live_b.astype(jnp.int32)

    n_live_batches = lax.fori_loop(
        0, batches_per_owner, _pack_and_start_idx, jnp.int32(0)
    )

    def _wait_idx(b, _):
        lb = lb_vmem[pl.ds(b * NUM_LANES, NUM_LANES)][0]
        pltpu.make_async_copy(
            indices_hbm_ref.at[lb],
            idx_buf.at[pl.ds(b * batch_rows, batch_rows)],
            idx_sem.at[b],
        ).wait()
        return 0

    @pl.when(n_live_batches > 0)
    def _run():
        lax.fori_loop(0, n_live_batches, _wait_idx, 0)
        total_steps = n_live_batches * steps_per_batch

        def batch_of(j):
            return lax.shift_right_logical(j, log_spb)

        def step_in_b(j):
            return jnp.bitwise_and(j, steps_per_batch - 1)

        def slot(j):
            return jnp.bitwise_and(j, ring_slots - 1)

        def gstep(j):
            b = batch_of(j)
            lb = lb_vmem[pl.ds(b * NUM_LANES, NUM_LANES)][0]
            return lb * steps_per_batch + step_in_b(j)

        def is_live(j):
            b = batch_of(j)
            return step_in_b(j) < bs_vmem[pl.ds(b * NUM_LANES, NUM_LANES)][0]

        def gath_cp(j):
            s = slot(j)
            sel = idx_buf.at[pl.ds(j * step_rows, step_rows)]
            return pltpu.make_async_copy(kv_hbm_ref.at[sel], kv_buf.at[s], g_sem.at[s])

        def np_cp(j):
            s = slot(j)
            off = gstep(j) * step_rows
            return pltpu.make_async_copy(
                kv_buf.at[s, :, pl.ds(0, 128)],
                nope_out_hbm_ref.at[pl.ds(off, step_rows), :],
                src_sem=np_sem.at[s],
            )

        def rp_cp(j):
            h = jnp.bitwise_and(j, 1)
            off = gstep(j) * r_rows_step
            return pltpu.make_async_copy(
                rope_out_buf.at[h],
                rope_out_hbm_ref.at[pl.ds(off, r_rows_step), :],
                src_sem=rp_sem.at[h],
            )

        for j in range(ring_slots - 1):

            @pl.when((j < total_steps) & is_live(jnp.int32(j)))
            def _(j=j):
                gath_cp(jnp.int32(j)).start()

        def step(j, carry):
            live_j = is_live(j)

            @pl.when(live_j)
            def _():
                gath_cp(j).wait()
                np_cp(j).start()

            @pl.when((j >= 2) & is_live(jnp.maximum(j - 2, 0)))
            def _():
                rp_cp(j - 2).wait_read()

            @pl.when(live_j)
            def _():
                s = slot(j)
                h = jnp.bitwise_and(j, 1)
                _rope_transpose_rolled(
                    kv_buf.at[s],
                    rope_out_buf.at[h],
                    col_off=128,
                    step_rows=step_rows,
                    rope_words=UNIFIED_ROPE_WORDS,
                    pack_rope_p64=False,
                    zero_tail=False,
                )
                rp_cp(j).start()

            @pl.when((j >= 1) & is_live(jnp.maximum(j - 1, 0)))
            def _():
                np_cp(j - 1).wait_read()

            nxt = j + (ring_slots - 1)

            @pl.when((nxt < total_steps) & is_live(jnp.minimum(nxt, total_steps - 1)))
            def _():
                gath_cp(nxt).start()

            return carry

        lax.fori_loop(0, total_steps, step, 0)

        @pl.when(is_live(total_steps - 1))
        def _():
            np_cp(total_steps - 1).wait_read()
            rp_cp(total_steps - 1).wait_read()

        @pl.when((total_steps >= 2) & is_live(jnp.maximum(total_steps - 2, 0)))
        def _():
            rp_cp(total_steps - 2).wait_read()

        np_cp(total_steps - 1).wait_write()
        rp_cp(total_steps - 1).wait_write()


def _select_sring_step_rows(
    *,
    batch_rows: int,
    ring_slots: int,
    unified: bool,
    rope_words: int,
    pack_rope_p64: bool,
    vmem_budget: int | None,
    atom_mask_elems: int,
    step_rows_override: int | None = None,
) -> tuple[int | None, int | None]:
    """Pick `step_rows` (default 64) whose batch/VMEM constraints fit.

    With `src_sem` + `.wait_read()` eliminating in-loop `sfence.stream.hbm`
    barriers, `step_rows=64` achieves peak HBM bandwidth (~2.42 TB/s rand,
    ~2.00 TB/s ov85) at half the VMEM footprint and pipeline tail of 128.
    Double-buffered `idx_buf` requires `steps_per_batch > ring_slots` so the
    `a == ring_slots` index prefetch fires inside every batch.
    """
    candidates = (step_rows_override,) if step_rows_override is not None else (64,)
    rejected_bytes: int | None = None
    for step_rows in candidates:
        if batch_rows % step_rows != 0:
            continue
        steps_per_batch = batch_rows // step_rows
        if (
            steps_per_batch <= ring_slots
            or (steps_per_batch & (steps_per_batch - 1)) != 0
        ):
            continue
        r_rows_step = (
            step_rows // ROPE_PACKING_P64
            if pack_rope_p64
            else step_rows // ROPE_PACKING
        )
        token_words = UNIFIED_TOKEN_WORDS if unified else (128 + rope_words)
        mask_words = (
            (atom_mask_elems // (step_rows // OCCURRENCES_PER_ATOM) + NUM_LANES)
            if atom_mask_elems > 0
            else 0
        )
        scratch_bytes = 4 * (
            ring_slots * step_rows * token_words
            + 2 * r_rows_step * 128
            + 2 * batch_rows
            + mask_words
        )
        if vmem_budget is not None and scratch_bytes > vmem_budget:
            rejected_bytes = scratch_bytes
            continue
        return step_rows, None
    return None, rejected_bytes


@functools.partial(
    jax.jit,
    static_argnames=(
        "out_size",
        "atoms_per_batch",
        "wait_mode",
        "serve_pipelined",
        "live_multiple",
        "ring_slots",
        "pack_rope_p64",
        "ring_step_rows",
    ),
)
def dsa_gather_native_sc(
    nope_cache: jax.Array,
    rope_cache: jax.Array | None,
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
    pack_rope_p64: bool = False,
    ring_step_rows: int | None = None,
    out_nope_buf: jax.Array | None = None,
    out_rope_buf: jax.Array | None = None,
    out_row_offsets: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Gather explicit native-SC ``uint32`` KV cache rows.

    When ``rope_cache is None``, ``nope_cache`` is a unified 576B SparseCore
    cache ``uint32[..., 128]`` storing ``144`` words per token (128 NOPE + 16
    ROPE words). Otherwise ``nope_cache`` (128 words/token) and ``rope_cache``
    (16 or 32 words/token) are gathered from separate tables.

    ``live_row_counts`` (traced i32[query], optional) promises that row ``q``
    of ``indices`` holds its live entries in the first ``live_row_counts[q]``
    slots. On the DMA-ring path, steps with no live slot issue no gather or
    write-back DMA and their output rows are left unwritten.

    When ``pack_rope_p64=True`` (requires 16-word 64B ROPE), returns packed
    ``uint32[out_size // 8, 128]`` (8 tokens per 128-word row); otherwise
    returns ``uint32[out_size // 4, 128]`` with lanes past ``4 * rope_words``
    zeroed.
    """
    if wait_mode not in ("overlap_rope", "before_rope"):
        raise ValueError(f"unknown {wait_mode=}")
    if ring_slots != 0 and (ring_slots < 2 or (ring_slots & (ring_slots - 1)) != 0):
        raise ValueError(f"ring_slots ({ring_slots}) must be 0 or a power of two >= 2")
    if ring_step_rows is not None and ring_step_rows not in (64, 128):
        raise ValueError(
            f"ring_step_rows must be 64, 128, or None; got {ring_step_rows}"
        )
    if nope_cache.dtype != jnp.uint32 or nope_cache.shape[-1] != 128:
        raise ValueError("native-SC cache must be explicit uint32[...,128]")
    if indices.dtype != jnp.int32 or indices.ndim != 2:
        raise ValueError("indices must be int32[query, topk]")
    if indices.size != out_size:
        raise ValueError(f"indices has {indices.size} values, expected {out_size}")
    if live_row_counts is not None and (
        live_row_counts.dtype != jnp.int32 or live_row_counts.shape != indices.shape[:1]
    ):
        raise ValueError("live_row_counts must be int32[query]")
    inplace_flags = (
        out_nope_buf is not None,
        out_rope_buf is not None,
        out_row_offsets is not None,
    )
    if any(inplace_flags) and not all(inplace_flags):
        raise ValueError(
            "out_nope_buf, out_rope_buf and out_row_offsets must all be set together"
        )
    has_out_offsets = all(inplace_flags)
    out_off_vec = None
    if has_out_offsets:
        assert (
            out_nope_buf is not None
            and out_rope_buf is not None
            and out_row_offsets is not None
        )
        if out_nope_buf.dtype != jnp.uint32 or out_nope_buf.shape[-1] != 128:
            raise ValueError("out_nope_buf must be uint32[..., 128]")
        if out_rope_buf.dtype != jnp.uint32 or out_rope_buf.shape[-1] != 128:
            raise ValueError("out_rope_buf must be uint32[..., 128]")
        if out_row_offsets.dtype != jnp.int32 or out_row_offsets.shape != (2,):
            raise ValueError("out_row_offsets must be int32[2]")
        out_off_vec = jnp.concatenate(
            [
                jnp.full((NUM_LANES,), out_row_offsets[0], jnp.int32),
                jnp.full((NUM_LANES,), out_row_offsets[1], jnp.int32),
            ]
        )

    unified = rope_cache is None
    if unified:
        if nope_cache.size <= 0 or nope_cache.size % UNIFIED_TOKEN_WORDS != 0:
            raise ValueError(
                f"unified cache ({nope_cache.size} words) must be a positive "
                f"multiple of {UNIFIED_TOKEN_WORDS}"
            )
        nope_rows_view = nope_cache.reshape(-1, UNIFIED_TOKEN_WORDS)
        rope_rows_view = None
        rope_words = UNIFIED_ROPE_WORDS
    else:
        if rope_cache.dtype != jnp.uint32 or rope_cache.shape[-1] != 128:
            raise ValueError("native-SC ROPE must be banded uint32[...,128]")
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

    if pack_rope_p64:
        if rope_words != UNIFIED_ROPE_WORDS:
            raise ValueError(
                "pack_rope_p64 requires 16-word (64B) ROPE, "
                f"got rope_words={rope_words}"
            )
        if out_size % ROPE_PACKING_P64 != 0:
            raise ValueError(
                f"pack_rope_p64 requires out_size ({out_size}) divisible by "
                f"{ROPE_PACKING_P64}"
            )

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
    want_atom_mask = (
        live_row_counts is not None and indices.shape[1] % OCCURRENCES_PER_ATOM == 0
    )

    vmem_budget = (
        int(sc_info.vmem_capacity_bytes * 0.80) if sc_info is not None else None
    )
    step_rows: int | None = None
    atom_mask = False
    if ring_slots >= 2:
        if tpu_info is not None and tpu_info.generation != 7:
            logger.warning_once(
                "dsa_gather_native_sc falling back to emit_pipeline: "
                "DMA ring is only validated on generation-7 TPUs "
                "(got generation=%s, ring_slots=%d).",
                tpu_info.generation,
                ring_slots,
            )
        elif atoms_per_batch <= ring_slots:
            pass
        elif (atoms_per_batch & (atoms_per_batch - 1)) != 0:
            logger.warning_once(
                "dsa_gather_native_sc falling back to emit_pipeline: "
                "atoms_per_batch (%d) is not a power of two (ring_slots=%d).",
                atoms_per_batch,
                ring_slots,
            )
        else:
            # Try with atom_mask first (when requested); if mask overflows VMEM,
            # retry without the mask.
            if want_atom_mask:
                step_rows, rejected_bytes = _select_sring_step_rows(
                    batch_rows=occurrences_per_batch,
                    ring_slots=ring_slots,
                    unified=unified,
                    rope_words=rope_words,
                    pack_rope_p64=pack_rope_p64,
                    vmem_budget=vmem_budget,
                    atom_mask_elems=num_atoms_total,
                    step_rows_override=ring_step_rows,
                )
                if step_rows is not None and indices.shape[1] % step_rows == 0:
                    atom_mask = True
                else:
                    step_rows = None
            if step_rows is None:
                step_rows, rejected_bytes = _select_sring_step_rows(
                    batch_rows=occurrences_per_batch,
                    ring_slots=ring_slots,
                    unified=unified,
                    rope_words=rope_words,
                    pack_rope_p64=pack_rope_p64,
                    vmem_budget=vmem_budget,
                    atom_mask_elems=0,
                    step_rows_override=ring_step_rows,
                )
                if step_rows is None and rejected_bytes is not None:
                    logger.warning_once(
                        "dsa_gather_native_sc falling back to emit_pipeline: "
                        "ring_scratch_bytes=%d exceeds 80%% subcore VMEM budget=%d "
                        "(ring_slots=%d, atoms_per_batch=%d, rope_words=%d).",
                        rejected_bytes,
                        vmem_budget,
                        ring_slots,
                        atoms_per_batch,
                        rope_words,
                    )

    use_ring = step_rows is not None
    rope_out_rows = (
        out_size // ROPE_PACKING_P64 if pack_rope_p64 else out_size // ROPE_PACKING
    )
    mesh = plsc.VectorSubcoreMesh(
        num_cores=num_cores,
        num_subcores=num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )

    guard_tail = False
    live_vec = None
    if live:
        live_b = jnp.clip(
            (jnp.asarray(num_live_indices, jnp.int32) + occurrences_per_batch - 1)
            // occurrences_per_batch,
            0,
            num_batches,
        )
        owner_b = (live_b + num_owners - 1) // num_owners
        live_vec = jnp.concatenate(
            [
                jnp.full((NUM_LANES,), live_b, jnp.int32),
                jnp.full((NUM_LANES,), owner_b, jnp.int32),
            ]
        )
        guard_tail = live_multiple % owner_batch_size != 0

    if use_ring:
        assert step_rows is not None
        steps_per_batch = occurrences_per_batch // step_rows
        r_rows_step = (
            step_rows // ROPE_PACKING_P64
            if pack_rope_p64
            else step_rows // ROPE_PACKING
        )
        rotate_owners = (
            atom_mask
            and indices.shape[1] == 4 * occurrences_per_batch
            and num_owners % 4 == 0
        )
        # Small-M unified decode fast path (T <= 64, topk = 2048): preload only
        # live 512-row index quarters upfront so dead quarters issue zero DMAs
        # and zero loop iterations, and upgrade ring depth to 8 when VMEM fits.
        use_bulkidx_small = (
            unified
            and atom_mask
            and rotate_owners
            and not has_out_offsets
            and not pack_rope_p64
            and ring_step_rows is None
            and step_rows == OCCURRENCES_PER_ATOM
            and batches_per_owner <= 8
            and occurrences_per_batch == 512
        )
        small_ring_slots = ring_slots
        if use_bulkidx_small:
            assert live_row_counts is not None

            def _bulk_vmem_bytes(slots: int) -> int:
                return 4 * (
                    slots * step_rows * UNIFIED_TOKEN_WORDS
                    + 2 * r_rows_step * 128
                    + batches_per_owner * occurrences_per_batch
                    + (num_batches + NUM_LANES)
                    + 2 * batches_per_owner * NUM_LANES
                )

            small_ring_slots = 8
            if (
                vmem_budget is not None
                and _bulk_vmem_bytes(small_ring_slots) > vmem_budget
            ):
                small_ring_slots = ring_slots
            if (
                vmem_budget is not None
                and _bulk_vmem_bytes(small_ring_slots) > vmem_budget
            ):
                logger.debug(
                    "Disabling small-M bulk-index SC gather: estimated VMEM %d B "
                    "exceeds budget %d B (ring_slots=%d, batches_per_owner=%d).",
                    _bulk_vmem_bytes(small_ring_slots),
                    vmem_budget,
                    small_ring_slots,
                    batches_per_owner,
                )
                use_bulkidx_small = False

        if use_bulkidx_small:
            assert live_row_counts is not None
            eff_live_counts = jnp.asarray(live_row_counts, jnp.int32)
            if live:
                row_starts = (
                    jnp.arange(indices.shape[0], dtype=jnp.int32) * indices.shape[1]
                )
                row_budget = jnp.maximum(
                    jnp.int32(0),
                    jnp.asarray(num_live_indices, jnp.int32) - row_starts,
                )
                eff_live_counts = jnp.minimum(eff_live_counts, row_budget)
            q_starts = jnp.arange(4, dtype=jnp.int32) * occurrences_per_batch
            rem = jnp.clip(
                eff_live_counts[:, None] - q_starts[None, :], 0, occurrences_per_batch
            )
            b_live_steps = ((rem + step_rows - 1) // step_rows).reshape(-1)
            logger.info_once(
                "dsa_gather_native_sc: small-M bulkidx sring gather "
                "(unified, step_rows=%d, ring_slots=%d, bpo=%d).",
                step_rows,
                small_ring_slots,
                batches_per_owner,
            )
            small_scratch: dict[str, Any] = {
                "kv_buf": pltpu.VMEM(
                    (small_ring_slots, step_rows, UNIFIED_TOKEN_WORDS), jnp.uint32
                ),
                "rope_out_buf": pltpu.VMEM((2, r_rows_step, 128), jnp.uint32),
                "idx_buf": pltpu.VMEM(
                    (batches_per_owner * occurrences_per_batch,), jnp.int32
                ),
                "bs_all_vmem": pltpu.VMEM((num_batches + NUM_LANES,), jnp.int32),
                "lb_vmem": pltpu.VMEM((batches_per_owner * NUM_LANES,), jnp.int32),
                "bs_vmem": pltpu.VMEM((batches_per_owner * NUM_LANES,), jnp.int32),
                "g_sem": pltpu.SemaphoreType.DMA((small_ring_slots,)),
                "np_sem": pltpu.SemaphoreType.DMA((small_ring_slots,)),
                "rp_sem": pltpu.SemaphoreType.DMA((2,)),
                "idx_sem": pltpu.SemaphoreType.DMA((batches_per_owner,)),
                "meta_sem": pltpu.SemaphoreType.DMA((1,)),
            }
            small_body: Any = functools.partial(
                _sring_bulkidx_unified_kernel,
                core_axis_name=mesh.core_axis_name,
                subcore_axis_name=mesh.subcore_axis_name,
                num_owners=num_owners,
                batches_per_owner=batches_per_owner,
                step_rows=step_rows,
                steps_per_batch=steps_per_batch,
                ring_slots=small_ring_slots,
            )
            small_name = (
                f"sc_native_sc_gather_u144_r{step_rows}_rw{rope_words}_"
                f"ring{small_ring_slots}_bulkidx_src"
                f"{'_live' if live else ''}_atoms"
            )
            return core_map_helper.kernel(
                small_body,
                out_type=(
                    jax.ShapeDtypeStruct((out_size, 128), jnp.uint32),
                    jax.ShapeDtypeStruct((rope_out_rows, 128), jnp.uint32),
                ),
                compiler_params=pltpu.CompilerParams(
                    use_tc_tiling_on_sc=False,
                    needs_layout_passes=True,
                    disable_bounds_checks=True,
                ),
                scratch_types=small_scratch,
                mesh=mesh,
                name=small_name,
            )(
                nope_rows_view,
                indices.reshape(num_batches, occurrences_per_batch),
                b_live_steps,
            )
        logger.info_once(
            "dsa_gather_native_sc: sring gather (%s, step_rows=%d, ring_slots=%d, "
            "atoms_per_batch=%d, rope_words=%d, p64=%s, atom_mask=%s).",
            "unified" if unified else "dual",
            step_rows,
            ring_slots,
            atoms_per_batch,
            rope_words,
            pack_rope_p64,
            atom_mask,
        )
        idx_2d = indices.reshape(num_batches, occurrences_per_batch)
        operands: list[jax.Array] = (
            [nope_rows_view, idx_2d]
            if unified
            else [nope_rows_view, rope_rows_view, idx_2d]
        )
        if unified:
            scratch_types: dict[str, Any] = {
                "kv_buf": pltpu.VMEM(
                    (ring_slots, step_rows, UNIFIED_TOKEN_WORDS), jnp.uint32
                ),
                "rope_out_buf": pltpu.VMEM((2, r_rows_step, 128), jnp.uint32),
                "idx_buf": pltpu.VMEM((2 * occurrences_per_batch,), jnp.int32),
                "g_sem": pltpu.SemaphoreType.DMA((ring_slots,)),
                "np_sem": pltpu.SemaphoreType.DMA((ring_slots,)),
                "rp_sem": pltpu.SemaphoreType.DMA((2,)),
                "idx_sem": pltpu.SemaphoreType.DMA((2,)),
            }
        else:
            scratch_types = {
                "nope_buf": pltpu.VMEM((ring_slots, step_rows, 128), jnp.uint32),
                "rin_buf": pltpu.VMEM((ring_slots, step_rows, rope_words), jnp.uint32),
                "rope_out_buf": pltpu.VMEM((2, r_rows_step, 128), jnp.uint32),
                "idx_buf": pltpu.VMEM((2 * occurrences_per_batch,), jnp.int32),
                "gn_sem": pltpu.SemaphoreType.DMA((ring_slots,)),
                "gr_sem": pltpu.SemaphoreType.DMA((ring_slots,)),
                "np_sem": pltpu.SemaphoreType.DMA((ring_slots,)),
                "rp_sem": pltpu.SemaphoreType.DMA((2,)),
                "idx_sem": pltpu.SemaphoreType.DMA((2,)),
            }
        if live:
            assert live_vec is not None
            operands.append(live_vec)
            scratch_types["live_vmem_ref"] = pltpu.VMEM((2 * NUM_LANES,), jnp.int32)
            scratch_types["live_sem_ref"] = pltpu.SemaphoreType.DMA((1,))
        if atom_mask:
            assert live_row_counts is not None
            num_steps_total = out_size // step_rows
            steps_per_row = indices.shape[1] // step_rows
            first_slot = jnp.arange(steps_per_row, dtype=jnp.int32) * step_rows
            counts = jnp.asarray(live_row_counts, jnp.int32).reshape(-1, 1)
            step_live = (first_slot[None, :] < counts).astype(jnp.int32).reshape(-1)
            operands.append(jnp.pad(step_live, (0, NUM_LANES)))
            scratch_types["atom_live_vmem_ref"] = pltpu.VMEM(
                (num_steps_total + NUM_LANES,), jnp.int32
            )
            scratch_types["atom_live_sem_ref"] = pltpu.SemaphoreType.DMA((1,))
        if has_out_offsets:
            assert out_off_vec is not None
            operands.append(out_off_vec)
            scratch_types["out_off_vmem_ref"] = pltpu.VMEM((2 * NUM_LANES,), jnp.int32)
            scratch_types["out_off_sem_ref"] = pltpu.SemaphoreType.DMA((1,))

        body: Any = functools.partial(
            _sring_kernel,
            unified=unified,
            core_axis_name=mesh.core_axis_name,
            subcore_axis_name=mesh.subcore_axis_name,
            num_owners=num_owners,
            step_rows=step_rows,
            steps_per_batch=steps_per_batch,
            batches_per_owner=batches_per_owner,
            ring_slots=ring_slots,
            live=live,
            atom_mask=atom_mask,
            rotate_owners=rotate_owners,
            guard_tail=guard_tail,
            rope_words=rope_words,
            pack_rope_p64=pack_rope_p64,
            has_out_offsets=has_out_offsets,
        )
        name = (
            f"sc_native_sc_gather_{'u144' if unified else 'dual'}_"
            f"r{step_rows}_rw{rope_words}_ring{ring_slots}_src"
            f"{'_p64' if pack_rope_p64 else ''}"
            f"{'_live' if live else ''}"
            f"{'_atoms' if atom_mask else ''}"
            f"{'_inplace' if has_out_offsets else ''}"
        )
        if has_out_offsets:
            assert out_nope_buf is not None and out_rope_buf is not None
            nope_ref = jax.new_ref(out_nope_buf.reshape(-1, 128))
            rope_ref = jax.new_ref(out_rope_buf.reshape(-1, 128))
            pl.kernel(
                body,
                out_type=(),
                compiler_params=pltpu.CompilerParams(
                    use_tc_tiling_on_sc=False,
                    needs_layout_passes=True,
                    disable_bounds_checks=True,
                ),
                scratch_types=scratch_types,
                mesh=mesh,
                name=name,
            )(*operands, nope_ref, rope_ref)
            return (
                jax.freeze(nope_ref).reshape(out_nope_buf.shape),
                jax.freeze(rope_ref).reshape(out_rope_buf.shape),
            )
        return core_map_helper.kernel(
            body,
            out_type=(
                jax.ShapeDtypeStruct((out_size, 128), jnp.uint32),
                jax.ShapeDtypeStruct((rope_out_rows, 128), jnp.uint32),
            ),
            compiler_params=pltpu.CompilerParams(
                use_tc_tiling_on_sc=False,
                needs_layout_passes=True,
                disable_bounds_checks=True,
            ),
            scratch_types=scratch_types,
            mesh=mesh,
            name=name,
        )(*operands)

    # Fallback: emit_pipeline path (handles tiny batches, ring_slots=0, non-v7)
    logger.info_once(
        "dsa_gather_native_sc: emit_pipeline gather (%s, ring_slots=%d, "
        "atoms_per_batch=%d, rope_words=%d, p64=%s).",
        "unified" if unified else "dual",
        ring_slots,
        atoms_per_batch,
        rope_words,
        pack_rope_p64,
    )
    idx_4d = indices.reshape(num_batches, atoms_per_batch, ROPE_PACKING, NUM_LANES)
    operands = (
        [nope_rows_view, idx_4d]
        if unified
        else [nope_rows_view, rope_rows_view, idx_4d]
    )
    scratch_types = {}
    if live:
        assert live_vec is not None
        operands.append(live_vec)
        scratch_types["live_vmem_ref"] = pltpu.VMEM((2 * NUM_LANES,), jnp.int32)
        scratch_types["live_sem_ref"] = pltpu.SemaphoreType.DMA((1,))
    if has_out_offsets:
        assert out_off_vec is not None
        operands.append(out_off_vec)
        scratch_types["out_off_vmem_ref"] = pltpu.VMEM((2 * NUM_LANES,), jnp.int32)
        scratch_types["out_off_sem_ref"] = pltpu.SemaphoreType.DMA((1,))

    body = functools.partial(
        _kernel,
        unified=unified,
        core_axis_name=mesh.core_axis_name,
        subcore_axis_name=mesh.subcore_axis_name,
        num_owners=num_owners,
        atoms_per_batch=atoms_per_batch,
        batches_per_owner=batches_per_owner,
        wait_mode=wait_mode,
        serve_pipelined=serve_pipelined,
        live=live,
        guard_tail=guard_tail,
        rope_words=rope_words,
        pack_rope_p64=pack_rope_p64,
        has_out_offsets=has_out_offsets,
    )
    mode_tag = f"{wait_mode}_{'pipe' if serve_pipelined else 'nopipe'}"
    fallback_name = (
        f"sc_native_sc_gather_{'u144' if unified else 'dual'}_"
        f"a{atoms_per_batch}_rw{rope_words}_{mode_tag}"
        f"{'_p64' if pack_rope_p64 else ''}{'_live' if live else ''}"
        f"{'_inplace' if has_out_offsets else ''}"
    )
    if has_out_offsets:
        assert out_nope_buf is not None and out_rope_buf is not None
        nope_ref = jax.new_ref(out_nope_buf.reshape(-1, 128))
        rope_ref = jax.new_ref(out_rope_buf.reshape(-1, 128))
        pl.kernel(
            body,
            out_type=(),
            compiler_params=pltpu.CompilerParams(
                use_tc_tiling_on_sc=False,
                needs_layout_passes=True,
                disable_bounds_checks=True,
            ),
            scratch_types=scratch_types,
            mesh=mesh,
            name=fallback_name,
        )(*operands, nope_ref, rope_ref)
        return (
            jax.freeze(nope_ref).reshape(out_nope_buf.shape),
            jax.freeze(rope_ref).reshape(out_rope_buf.shape),
        )
    return core_map_helper.kernel(
        body,
        out_type=(
            jax.ShapeDtypeStruct((out_size, 128), jnp.uint32),
            jax.ShapeDtypeStruct((rope_out_rows, 128), jnp.uint32),
        ),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=False,
            needs_layout_passes=True,
            disable_bounds_checks=True,
        ),
        scratch_types=scratch_types,
        mesh=mesh,
        name=fallback_name,
    )(*operands)


def dsa_gather_unified_native_sc(
    unified_cache: jax.Array,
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
    pack_rope_p64: bool = False,
    ring_step_rows: int | None = None,
    out_nope_buf: jax.Array | None = None,
    out_rope_buf: jax.Array | None = None,
    out_row_offsets: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Convenience entry point for the unified 576B SparseCore KV cache."""
    return dsa_gather_native_sc(
        unified_cache,
        None,
        indices,
        out_size=out_size,
        atoms_per_batch=atoms_per_batch,
        wait_mode=wait_mode,
        serve_pipelined=serve_pipelined,
        num_live_indices=num_live_indices,
        live_multiple=live_multiple,
        ring_slots=ring_slots,
        live_row_counts=live_row_counts,
        pack_rope_p64=pack_rope_p64,
        ring_step_rows=ring_step_rows,
    )
