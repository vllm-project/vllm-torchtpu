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
"""All-reduce of a small bf16 [rows, hidden] block as one Pallas kernel.

    one-shot      Every core pushes its whole block to every other core and
                  sums the arrivals locally (XOR static-slot addressing on 8
                  cores eliminates @pl.when branches and self-copies).
    hier-halves   On 8 cores (4 chips x 2 cores/chip), intra-chip reduce-scatter
                  of (rows, hidden/2) with twin `me ^ 1`, 4-chip all-reduce of
                  (rows, hidden/2) across `me ^ {2, 4, 6}`, then intra-chip
                  all-gather with `me ^ 1` (5 DMAs total, used at rows == 8).
    two-shot      Core j owns columns [j * own, (j + 1) * own). Every core
                  pushes each owner its columns; the owner sums them and pushes
                  the sum back to everyone (used for 8 < rows < 24).
    hier-2stage   On 8 cores (rows >= 24), 4-step hierarchical reduce-scatter +
                  all-gather: intra-chip RS (rows, hidden/2) with `me ^ 1` ->
                  4-chip RS (rows, hidden/8) with `me ^ {2, 4, 6}` -> 4-chip AG
                  -> intra-chip AG. Cuts inter-chip DMA count and inter-chip
                  bytes in half compared to flat two-shot.
    hier-3stage   On 32 cores (tpu7x 2x2x4, 16 chips), 6-step RS + AG over
                  three levels: intra-chip (`me ^ 1`) -> the 4 chips of one
                  host / z-plane (2x2 in x, y) -> the 4 z-planes. 14 DMAs per
                  core instead of hier-2stage's 32 at n=32, at the cost of two
                  more dependent rounds. Opt-in via ``FORM_32``.
"""

import functools
import math
import os

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.distributed.small_collectives.common import (
    LANES,
    MESH,
    _no_bounds_checks,
    barrier,
    barrier_peers,
    call,
    peer,
    push,
    split_rank,
    sum_slots,
    wait_bytes_of,
)

# One-shot up to this many bytes per core, two-shot above: one-shot transfers
# full buffers in a single round, whereas two-shot halves per-link volume across
# two rounds (crossing over near ~6 rows of H=4096 bf16 across 8 cores).
ONE_SHOT_MAX_BYTES = 32 * 1024
# Row threshold at and above which 8-core all-reduce switches from flat
# two-shot to 4-step topology-aware intra-chip/inter-chip hierarchical RS+AG.
HIER_2STAGE_MIN_ROWS = 24
# Barrier semaphore group. Every kernel compiled with the same id in one
# program shares it; the fused EP MoE kernels use 0.
COLLECTIVE_ID = 5
# Form used on 16 cores (tpu7x 2x2x2, 8 chips = 2 hosts x 4 chips/host) above
# the one-shot size. Default "hier_2stage" preserves existing behavior; opt-in
# "hier_3stage" or "auto" (via TPU_SMALL_ALL_REDUCE_FORM_16) cuts Z-cut traffic
# 4x (1/16 vs 4/16 per chip) and DMAs from 16 -> 10 per core.
FORM_16 = "hier_2stage"
FORMS_16 = ("hier_2stage", "hier_3stage", "cube3d", "auto")
HIER_3STAGE_MIN_ROWS_16 = 48
CUBE3D_MIN_ROWS_16 = 128
CUBE3D_COLLECTIVE_ID = 6
CUBE3D_SCOPED_VMEM_BUDGET_BYTES = 28 * 1024 * 1024


def cube3d_16_enabled() -> bool:
    """Whether 16-core Cube3D AR is enabled (``ERGO_SMALL_AR_CUBE3D_16=1``)."""
    return os.environ.get("ERGO_SMALL_AR_CUBE3D_16", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _call_ar(
    kernel,
    x,
    out_rows,
    rank,
    scratch,
    collective_id,
    name,
    *,
    grid=(),
    block_rows=None,
    interpret=False,
):
    """Invoke ``common.call`` in production or ``pl.pallas_call`` under ``interpret``."""
    if not interpret:
        return call(
            kernel,
            x,
            out_rows,
            rank,
            scratch,
            collective_id,
            name,
            grid=grid,
            block_rows=block_rows,
        )
    rank_specs = [pl.BlockSpec(memory_space=pltpu.SMEM)] if rank is not None else []
    args = (() if rank is None else (rank.astype(jnp.int32),)) + (x,)
    if grid and block_rows is not None:
        io_spec = pl.BlockSpec((block_rows, x.shape[1]), lambda c: (c, 0))
        in_specs = [*rank_specs, io_spec]
        out_specs = io_spec
    else:
        in_specs = [*rank_specs, pl.BlockSpec()]
        out_specs = pl.BlockSpec()
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((out_rows, x.shape[1]), x.dtype),
        grid=grid,
        in_specs=in_specs,
        out_specs=out_specs,
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id,
            **({"disable_bounds_checks": True} if _no_bounds_checks() else {}),
        ),
        interpret=interpret,
        name=name,
    )(*args)


# Form used on 32 cores (tpu7x 2x2x4) above the one-shot size. Only reached
# when `small_all_reduce_op` arms 32 cores (TPU_SMALL_ALL_REDUCE_ALLOW_32=1);
# set from TPU_SMALL_ALL_REDUCE_FORM_32 there.
FORM_32 = "hier_2stage"
FORMS_32 = ("hier_2stage", "hier_3stage", "twoshot", "auto")
# FORM_32="auto": hier-3stage from this many rows up, hier-2stage below. On
# TPU v7x (2x2x4) silicon, hier-2stage won at rows 8..32 (23.1..32.1 us vs
# XLA 30.7..37.5) and hier-3stage at rows 64 (42.8 vs 49.5 us, XLA 52.4).
HIER_3STAGE_MIN_ROWS_32 = 48
# Chips per z-plane for hier-3stage: one tpu7x host is a 2x2x1 block of chips
# with consecutive device ids, so mesh index (ascending device id) gives
# chip = me >> 1, plane = chip >> 2.
PLANE_CHIPS = 4


def form_for(rows, hidden, itemsize):
    """The form for a block of rows x hidden elements of itemsize bytes."""
    return "oneshot" if rows * hidden * itemsize <= ONE_SHOT_MAX_BYTES else "twoshot"


def dispatch_form_for(rows, hidden, itemsize, num_cores=8):
    """Topology-aware form selector for `num_cores in (8, 16, 32)` (TPU v7x
    4c/8c/16c)."""
    if num_cores == 32 and hidden % (32 * LANES) == 0:
        # No one-shot on 32 cores: 31 full-block pushes measured 38 us at
        # rows 1-2 on 2x2x4 silicon, slower than XLA (28 us).
        if FORM_32 == "auto":
            return "hier_3stage" if rows >= HIER_3STAGE_MIN_ROWS_32 else "hier_2stage"
        return FORM_32
    if rows * hidden * itemsize <= ONE_SHOT_MAX_BYTES:
        return "oneshot_xor" if num_cores == 8 else "oneshot"
    if num_cores == 8:
        if rows == 8:
            return "hier_halves"
        if rows >= HIER_2STAGE_MIN_ROWS:
            return "hier_2stage"
    if num_cores == 16 and hidden % (16 * LANES) == 0:
        if FORM_16 == "auto":
            return "hier_3stage" if rows >= HIER_3STAGE_MIN_ROWS_16 else "hier_2stage"
        return FORM_16
    return "twoshot"


form_for_8cores = dispatch_form_for


def reference(blocks):
    """The float32 sum over the cores' blocks [cores, rows, hidden], rounded
    once to the blocks' dtype."""
    return jnp.sum(blocks.astype(jnp.float32), axis=0).astype(blocks.dtype)


def _oneshot(x, n, axis, rank, collective_id):
    rows, hidden = x.shape
    dict_ids = rank is not None

    def kernel(*refs):
        me, (x_ref, o_ref, arrivals, send_sem, recv_sem) = split_rank(
            refs, dict_ids, axis
        )
        barrier(n, axis, dict_ids)
        for j in range(n):  # my block into slot `me` of every other core

            @pl.when(jnp.int32(j) != me)
            def _(j=j):
                push(x_ref, arrivals.at[me], send_sem, recv_sem, j, axis, dict_ids)

        arrivals[pl.ds(me, 1)] = x_ref[...][None]
        wait_bytes_of(arrivals.at[pl.ds(0, n - 1)], recv_sem)
        o_ref[...] = sum_slots(arrivals, n).astype(o_ref.dtype)
        wait_bytes_of(arrivals.at[pl.ds(0, n - 1)], send_sem)

    scratch = [
        pltpu.VMEM((n, rows, hidden), x.dtype),
        pltpu.SemaphoreType.DMA,
        pltpu.SemaphoreType.DMA,
    ]
    return call(
        kernel,
        x,
        rows,
        rank,
        scratch,
        collective_id,
        f"small_all_reduce_oneshot_r{rows}",
    )


def _oneshot_xor(x, n, axis, rank, collective_id):
    """1-stage flat all-reduce using XOR peer addressing (`me ^ k` for k in 1..n-1).
    Eliminates all @pl.when branches, dynamic VMEM slot offsets, and self-copies.
    """
    rows, hidden = x.shape
    dict_ids = rank is not None

    def kernel(*refs):
        me, (x_ref, o_ref, arrivals, send_sem, recv_sem) = split_rank(
            refs, dict_ids, axis
        )
        barrier(n, axis, dict_ids)
        for k in range(1, n):
            push(
                x_ref,
                arrivals.at[k - 1],
                send_sem,
                recv_sem,
                me ^ jnp.int32(k),
                axis,
                dict_ids,
            )
        acc = x_ref[...].astype(jnp.float32)
        wait_bytes_of(arrivals, recv_sem)
        for k in range(n - 1):
            acc = acc + arrivals[k].astype(jnp.float32)
        o_ref[...] = acc.astype(o_ref.dtype)
        wait_bytes_of(arrivals, send_sem)

    scratch = [
        pltpu.VMEM((n - 1, rows, hidden), x.dtype),
        pltpu.SemaphoreType.DMA,
        pltpu.SemaphoreType.DMA,
    ]
    return call(
        kernel,
        x,
        rows,
        rank,
        scratch,
        collective_id,
        f"small_all_reduce_oneshot_xor_r{rows}",
    )


def _hier_halves_col_zcopy(x, n, axis, rank, collective_id):
    """3-stage topology-aware column-half (rows, hidden // 2) all-reduce on 8 cores:
    Stage 1: Intra-chip RS of (rows, half) with `me ^ 1` directly from `x_ref`.
    Stage 2: Inter-chip 4-way all-reduce of (rows, half) across `me ^ {2, 4, 6}`.
    Stage 3: Intra-chip AG of (rows, half) with `me ^ 1` directly into `o_ref`.
    """
    rows, hidden = x.shape
    half = hidden // 2
    dict_ids = rank is not None

    def kernel(*refs):
        me, (
            x_ref,
            o_ref,
            s1_recv,
            s2_send,
            s2_recv,
            send1,
            recv1,
            send2,
            recv2,
            send3,
            recv3,
        ) = split_rank(refs, dict_ids, axis)
        barrier(n, axis, dict_ids)

        subcore = me & jnp.int32(1)
        partner = me ^ jnp.int32(1)

        @pl.when(subcore == 0)
        def _():
            push(
                x_ref.at[:, pl.ds(half, half)],
                s1_recv,
                send1,
                recv1,
                partner,
                axis,
                dict_ids,
            )

        @pl.when(subcore == 1)
        def _():
            push(
                x_ref.at[:, pl.ds(0, half)],
                s1_recv,
                send1,
                recv1,
                partner,
                axis,
                dict_ids,
            )

        wait_bytes_of(s1_recv, recv1)

        @pl.when(subcore == 0)
        def _():
            s2_send[...] = (
                x_ref[:, pl.ds(0, half)].astype(jnp.float32)
                + s1_recv[...].astype(jnp.float32)
            ).astype(x_ref.dtype)

        @pl.when(subcore == 1)
        def _():
            s2_send[...] = (
                x_ref[:, pl.ds(half, half)].astype(jnp.float32)
                + s1_recv[...].astype(jnp.float32)
            ).astype(x_ref.dtype)

        for s in (1, 2, 3):
            push(
                s2_send,
                s2_recv.at[s - 1],
                send2,
                recv2,
                me ^ jnp.int32(2 * s),
                axis,
                dict_ids,
            )
        acc = s2_send[...].astype(jnp.float32)
        wait_bytes_of(s2_recv, recv2)
        for s in range(3):
            acc = acc + s2_recv[s].astype(jnp.float32)
        final_half = acc.astype(o_ref.dtype)

        @pl.when(subcore == 0)
        def _():
            o_ref[:, pl.ds(0, half)] = final_half
            push(
                o_ref.at[:, pl.ds(0, half)],
                o_ref.at[:, pl.ds(0, half)],
                send3,
                recv3,
                partner,
                axis,
                dict_ids,
            )

        @pl.when(subcore == 1)
        def _():
            o_ref[:, pl.ds(half, half)] = final_half
            push(
                o_ref.at[:, pl.ds(half, half)],
                o_ref.at[:, pl.ds(half, half)],
                send3,
                recv3,
                partner,
                axis,
                dict_ids,
            )

        wait_bytes_of(s1_recv, recv3)
        wait_bytes_of(s1_recv, send1)
        wait_bytes_of(s2_recv, send2)
        wait_bytes_of(s1_recv, send3)

    scratch = [
        pltpu.VMEM((rows, half), x.dtype),
        pltpu.VMEM((rows, half), x.dtype),
        pltpu.VMEM((3, rows, half), x.dtype),
        *[pltpu.SemaphoreType.DMA] * 6,
    ]
    return call(
        kernel,
        x,
        rows,
        rank,
        scratch,
        collective_id,
        f"small_all_reduce_hier_halves_r{rows}",
    )


def _twoshot(x, n, axis, rank, collective_id):
    rows, hidden = x.shape
    own = hidden // n
    dict_ids = rank is not None

    def kernel(*refs):
        me, refs = split_rank(refs, dict_ids, axis)
        x_ref, o_ref, mine, slices, gathered, send1, recv1, send2, recv2 = refs
        barrier(n, axis, dict_ids)
        for j in range(n):  # slot j: the columns core j owns
            mine[j] = x_ref[:, pl.ds(j * own, own)]
        # round 1: owner j's columns into slot `me` of its slices
        for j in range(n):

            @pl.when(jnp.int32(j) != me)
            def _(j=j):
                push(mine.at[j], slices.at[me], send1, recv1, j, axis, dict_ids)

        slices[pl.ds(me, 1)] = mine[pl.ds(me, 1)]
        wait_bytes_of(slices.at[pl.ds(0, n - 1)], recv1)
        gathered[pl.ds(me, 1)] = sum_slots(slices, n).astype(gathered.dtype)[None]
        # round 2: my summed columns into slot `me` of every other core
        for j in range(n):

            @pl.when(jnp.int32(j) != me)
            def _(j=j):
                push(gathered.at[me], gathered.at[me], send2, recv2, j, axis, dict_ids)

        wait_bytes_of(gathered.at[pl.ds(0, n - 1)], recv2)
        for j in range(n):
            o_ref[:, pl.ds(j * own, own)] = gathered[j]
        wait_bytes_of(slices.at[pl.ds(0, n - 1)], send1)
        wait_bytes_of(gathered.at[pl.ds(0, n - 1)], send2)

    scratch = [
        pltpu.VMEM((n, rows, own), x.dtype),
        pltpu.VMEM((n, rows, own), x.dtype),
        pltpu.VMEM((n, rows, own), x.dtype),
        *[pltpu.SemaphoreType.DMA] * 4,
    ]
    return call(
        kernel,
        x,
        rows,
        rank,
        scratch,
        collective_id,
        f"small_all_reduce_twoshot_r{rows}",
    )


def _hier_2stage_rs_ag(x, n, axis, rank, collective_id, *, interpret=False):
    """4-step hierarchical Reduce-Scatter + All-Gather on n in {8, 16} cores
    (n_chips = n // 2 chips x 2 cores/chip, verified (2k, 2k+1) intra-chip on v7x):
    Step 1 (Intra-chip RS): exchange (rows, hidden/2) with `me ^ 1` (0 off-chip hops).
    Step 2 (n_chips RS): split (rows, hidden/2) into n_chips x (rows, hidden/n),
      exchange (n_chips - 1) slices across chips -> sum (rows, hidden/n).
    Step 3 (n_chips AG): push (rows, hidden/n) to (n_chips - 1) peer chips -> assemble (rows, hidden/2).
    Step 4 (Intra-chip AG): push (rows, hidden/2) to `me ^ 1` -> write (rows, hidden).
    """
    if n < 4 or n % 2 != 0:
        raise ValueError(f"_hier_2stage_rs_ag requires even n >= 4, got {n}")
    n_chips = n // 2
    n_peers = n_chips - 1
    rows, hidden = x.shape
    half = hidden // 2
    own = hidden // n
    dict_ids = rank is not None

    def kernel(*refs):
        me, (
            x_ref,
            o_ref,
            s1_send,
            s1_recv,
            s1_sum,
            s2_mine,
            s2_slices,
            s3_gathered,
            s4_send,
            s4_recv,
            send1,
            recv1,
            send2,
            recv2,
            send3,
            recv3,
            send4,
            recv4,
        ) = split_rank(refs, dict_ids, axis)
        barrier(n, axis, dict_ids)

        subcore = me & jnp.int32(1)
        chip = me >> jnp.int32(1)
        partner = me ^ jnp.int32(1)

        # Step 1: Intra-chip RS of (rows, half)
        @pl.when(subcore == 0)
        def _():
            s1_send[...] = x_ref[:, pl.ds(half, half)]

        @pl.when(subcore == 1)
        def _():
            s1_send[...] = x_ref[:, pl.ds(0, half)]

        push(s1_send, s1_recv, send1, recv1, partner, axis, dict_ids)
        wait_bytes_of(s1_recv, recv1)

        @pl.when(subcore == 0)
        def _():
            s1_sum[...] = (
                x_ref[:, pl.ds(0, half)].astype(jnp.float32)
                + s1_recv[...].astype(jnp.float32)
            ).astype(x_ref.dtype)

        @pl.when(subcore == 1)
        def _():
            s1_sum[...] = (
                x_ref[:, pl.ds(half, half)].astype(jnp.float32)
                + s1_recv[...].astype(jnp.float32)
            ).astype(x_ref.dtype)

        # Step 2: n_chips RS of (rows, own) across chips
        for c in range(n_chips):
            s2_mine[c] = s1_sum[:, pl.ds(c * own, own)]
        for c in range(n_chips):

            @pl.when(jnp.int32(c) != chip)
            def _(c=c):
                push(
                    s2_mine.at[c],
                    s2_slices.at[chip],
                    send2,
                    recv2,
                    (jnp.int32(c) << jnp.int32(1)) | subcore,
                    axis,
                    dict_ids,
                )

        s2_slices[pl.ds(chip, 1)] = s2_mine[pl.ds(chip, 1)]
        wait_bytes_of(s2_slices.at[pl.ds(0, n_peers)], recv2)
        s3_gathered[pl.ds(chip, 1)] = sum_slots(s2_slices, n_chips).astype(
            x_ref.dtype
        )[None]

        # Step 3: n_chips AG of (rows, own) across chips
        for c in range(n_chips):

            @pl.when(jnp.int32(c) != chip)
            def _(c=c):
                push(
                    s3_gathered.at[chip],
                    s3_gathered.at[chip],
                    send3,
                    recv3,
                    (jnp.int32(c) << jnp.int32(1)) | subcore,
                    axis,
                    dict_ids,
                )

        wait_bytes_of(s3_gathered.at[pl.ds(0, n_peers)], recv3)
        for c in range(n_chips):
            s4_send[:, pl.ds(c * own, own)] = s3_gathered[c]

        # Step 4: Intra-chip AG of (rows, half) with partner
        push(s4_send, s4_recv, send4, recv4, partner, axis, dict_ids)

        @pl.when(subcore == 0)
        def _():
            o_ref[:, pl.ds(0, half)] = s4_send[...]

        @pl.when(subcore == 1)
        def _():
            o_ref[:, pl.ds(half, half)] = s4_send[...]

        wait_bytes_of(s4_recv, recv4)

        @pl.when(subcore == 0)
        def _():
            o_ref[:, pl.ds(half, half)] = s4_recv[...]

        @pl.when(subcore == 1)
        def _():
            o_ref[:, pl.ds(0, half)] = s4_recv[...]

        wait_bytes_of(s1_send, send1)
        wait_bytes_of(s2_slices.at[pl.ds(0, n_peers)], send2)
        wait_bytes_of(s3_gathered.at[pl.ds(0, n_peers)], send3)
        wait_bytes_of(s4_send, send4)

    scratch = [
        pltpu.VMEM((rows, half), x.dtype),
        pltpu.VMEM((rows, half), x.dtype),
        pltpu.VMEM((rows, half), x.dtype),
        pltpu.VMEM((n_chips, rows, own), x.dtype),
        pltpu.VMEM((n_chips, rows, own), x.dtype),
        pltpu.VMEM((n_chips, rows, own), x.dtype),
        pltpu.VMEM((rows, half), x.dtype),
        pltpu.VMEM((rows, half), x.dtype),
        *[pltpu.SemaphoreType.DMA] * 8,
    ]
    return _call_ar(
        kernel,
        x,
        rows,
        rank,
        scratch,
        collective_id,
        f"small_all_reduce_hier_2stage_n{n}_r{rows}",
        interpret=interpret,
    )


HIER_3STAGE_SINGLE_SHOT_MAX_BYTES = 50 * 1024 * 1024
HIER_3STAGE_TILED_MAX_BYTES = 46 * 1024 * 1024


def _hier_3stage_zerocopy() -> bool:
    """Opt-in zero-copy single-shot hier_3stage (default off).

    Eliminates ``s1_send``, ``s5_gathered``, and ``s6_recv`` (``1.5x`` VMEM,
    ``5.5x -> 4.0x`` on ``G=4``) by remote-DMAing directly from ``x_ref`` in
    Step 1 and directly into disjoint halves of ``o_ref`` in Steps 5 and 6,
    and uses symmetric ``barrier_peers`` (5 vs 16 signals on 16 cores). Keeps
    ``T=616`` (38.5 MiB), ``T=648`` (40.5 MiB), and ``T=720`` (45.0 MiB)
    single-shot while eliminating 4 full ``(rows, half)`` VMEM copies per call.
    """
    return os.environ.get(
        "TPU_SMALL_ALL_REDUCE_HIER3_ZEROCOPY", "0"
    ).strip().lower() in ("1", "true", "yes", "on")


def _hier_3stage_fp8_wire_scale() -> float:
    raw = os.environ.get("TPU_SMALL_ALL_REDUCE_HIER3_FP8_SCALE", "16.0").strip()
    try:
        val = float(raw)
        return val if val > 0.0 else 16.0
    except ValueError:
        return 16.0


def _hier_3stage_tile_plan(
    rows: int,
    hidden: int,
    itemsize: int,
    G: int,
    *,
    max_single_bytes: int | None = None,
    max_tiled_bytes: int | None = None,
    zerocopy: bool = False,
    fp8_wire_enabled: bool = False,
    fp8_dynamic: bool = False,
    P: int = 2,
) -> tuple[int, int, int]:
    """Return ``(n_chunks, chunk_rows, pad_rows)`` for ``_hier_3stage_rs_ag``.

    Single-shot VMEM footprint is ``(5 + 2/G) * rows * hidden * itemsize``
    (``49.50 MiB`` at ``rows=576, hidden=8192, bf16, G=4``),
    ``(3.5 + 2/G) * rows * hidden * itemsize`` (``36.00 MiB`` at ``rows=576``,
    ``40.50 MiB`` at ``rows=648``) when ``zerocopy=True``, or
    ``(3.25 + 1/G) * rows * hidden * itemsize`` (``31.50 MiB`` at ``rows=576``,
    ``49.875 MiB`` at ``rows=912``) when ``fp8_wire_enabled=True`` (static), or
    exact in-band E8M0 dynamic VMEM (``33.19 MiB`` at ``rows=576``, ``49.78 MiB``
    at ``rows=864``) when ``fp8_wire_enabled=True, fp8_dynamic=True``. When a
    larger batch would approach or exceed TPU7x's ``57.6 MiB`` Mosaic VMEM
    limit, tile rows over ``grid=(n_chunks,)`` where Mosaic double-buffers
    ``x_ref``/``o_ref``.
    """
    if max_single_bytes is None:
        max_single_bytes = HIER_3STAGE_SINGLE_SHOT_MAX_BYTES
    if max_tiled_bytes is None:
        max_tiled_bytes = HIER_3STAGE_TILED_MAX_BYTES
    row_bytes = hidden * itemsize
    if fp8_wire_enabled and fp8_dynamic:
        half = hidden // 2
        q = half // G
        own = q // P
        q_dyn = q + LANES
        own_dyn = own + LANES
        s5_w = P * own_dyn
        per_row_single = (
            2 * row_bytes
            + half * itemsize
            + 2 * G * q_dyn
            + 3 * P * own_dyn
            + (G + 1) * s5_w
        )
        single_bytes = rows * per_row_single
        tiled_num, tiled_den = per_row_single + 2 * row_bytes, row_bytes
    elif fp8_wire_enabled:
        # (3.25 + 1/G) = (13*G + 4) / (4*G) single-shot (3.50x at G=4).
        single_bytes = (13 * G + 4) * rows * row_bytes // (4 * G)
        tiled_num, tiled_den = 21 * G + 4, 4 * G
    elif zerocopy:
        # (3.5 + 2/G) = (7*G + 4) / (2*G) single-shot;
        # (5.5 + 2/G) = (11*G + 4) / (2*G) tiled (x_ref + o_ref double-buffered).
        single_bytes = (7 * G + 4) * rows * row_bytes // (2 * G)
        tiled_num, tiled_den = 11 * G + 4, 2 * G
    else:
        single_bytes = (5 * G + 2) * rows * row_bytes // G
        tiled_num, tiled_den = 7 * G + 2, G
    if single_bytes <= max_single_bytes:
        return 1, rows, 0
    max_chunk = max(
        8, (max_tiled_bytes * tiled_den // (tiled_num * row_bytes)) // 8 * 8
    )
    min_chunks = max(2, (rows + max_chunk - 1) // max_chunk)
    # Prefer an exact divisor with few chunks (zero padding); avoid pathological
    # prime-factor splits (e.g. 584 = 73*8 -> 73 barriers).
    for n_chunks in range(min_chunks, min_chunks + 3):
        if rows % n_chunks != 0:
            continue
        chunk_rows = rows // n_chunks
        if chunk_rows % 8 == 0 and chunk_rows <= max_chunk:
            return n_chunks, chunk_rows, 0
    chunk_rows = (((rows + min_chunks - 1) // min_chunks) + 7) // 8 * 8
    if chunk_rows > max_chunk:
        min_chunks += 1
        chunk_rows = (((rows + min_chunks - 1) // min_chunks) + 7) // 8 * 8
    pad_rows = min_chunks * chunk_rows - rows
    return min_chunks, chunk_rows, pad_rows


def _hier_3stage_rs_ag(
    x,
    n,
    axis,
    rank,
    collective_id,
    plane_chips=None,
    *,
    use_fp8_wire: bool = False,
    fp8_dynamic: bool = False,
    fp8_scale: float | None = None,
    interpret=False,
):
    """6-step three-level Reduce-Scatter + All-Gather (tpu7x 2x2x4, n=32).

    Mesh index ``me`` (ascending device id) decomposes as
    ``me = ((plane * G + gp) << 1) | subcore`` with ``G = plane_chips`` chips
    per z-plane (one host), ``P = n // 2 // G`` planes:
      1. intra-chip RS of (rows, hidden/2) with ``me ^ 1``;
      2. RS over the G chips of the plane -> (rows, hidden/2/G);
      3. RS over the P planes            -> (rows, hidden/n), owned;
      4. AG over the P planes            -> (rows, hidden/2/G);
      5. AG over the G chips of the plane -> (rows, hidden/2);
      6. intra-chip AG with ``me ^ 1``   -> (rows, hidden).
    Every output column is summed by exactly one owner core in a fixed order
    and broadcast, so all cores hold bitwise-identical results and repeated
    calls are deterministic. Correctness does not depend on the physical
    placement; only the latency does.
    """
    G = int(plane_chips or PLANE_CHIPS)
    n_chips = n // 2
    if n % 2 or G < 2 or n_chips % G:
        raise ValueError(f"_hier_3stage_rs_ag requires n=2*G*P, got n={n}, G={G}")
    P = n_chips // G
    if P < 2 or G & (G - 1) or P & (P - 1):
        raise ValueError(f"_hier_3stage_rs_ag requires power-of-2 G, P >= 2: {G}, {P}")
    log2g = G.bit_length() - 1
    rows, hidden = x.shape
    half = hidden // 2
    q = half // G
    own = hidden // n
    assert own * P == q and q * G == half
    dict_ids = rank is not None
    zerocopy = _hier_3stage_zerocopy()
    want_fp8_zc = bool(
        use_fp8_wire
        and jnp.dtype(x.dtype) == jnp.bfloat16
        and rows % 16 == 0
        and own % LANES == 0
    )
    use_zc_fp8 = False
    use_zc_fp8_dyn = bool(want_fp8_zc and fp8_dynamic)
    if want_fp8_zc:
        n_chunks, chunk_rows, pad_rows = _hier_3stage_tile_plan(
            rows,
            hidden,
            jnp.dtype(x.dtype).itemsize,
            G,
            fp8_wire_enabled=True,
            fp8_dynamic=use_zc_fp8_dyn,
            P=P,
        )
        if n_chunks == 1:
            use_zc_fp8 = True
        else:
            use_zc_fp8_dyn = False
    if not use_zc_fp8:
        n_chunks, chunk_rows, pad_rows = _hier_3stage_tile_plan(
            rows,
            hidden,
            jnp.dtype(x.dtype).itemsize,
            G,
            zerocopy=zerocopy,
            P=P,
        )
    # Zero-copy remote-DMAs directly into o_ref; gate to single-shot
    # (n_chunks == 1, covering T <= 800 on TPU7x for BF16 or T <= 912 for FP8)
    # so Mosaic never sees a remote DMA targeting a pipelined/double-buffered
    # BlockSpec window. For larger T, fall back cleanly to the stock tiled
    # kernel with its own chunking plan.
    use_zc = (not use_zc_fp8) and zerocopy and n_chunks == 1
    if (not use_zc_fp8) and zerocopy and not use_zc:
        n_chunks, chunk_rows, pad_rows = _hier_3stage_tile_plan(
            rows, hidden, jnp.dtype(x.dtype).itemsize, G, zerocopy=False
        )
    x_in = jnp.pad(x, ((0, pad_rows), (0, 0))) if pad_rows else x
    total_rows = rows + pad_rows

    def core_of(plane, gp, subcore):
        return (((plane << jnp.int32(log2g)) | gp) << jnp.int32(1)) | subcore

    if use_zc_fp8 and use_zc_fp8_dyn:
        from vllm_torchtpu.kernels import fp8_wire

        q_dyn = q + LANES
        own_dyn = own + LANES
        s5_w = P * own_dyn
        r_blk = math.gcd(rows, 32)
        n_rblks = rows // r_blk
        xor_masks = (
            (1,)
            + tuple(k << 1 for k in range(1, G))
            + tuple(k << (log2g + 1) for k in range(1, P))
        )

        def kernel_zc_fp8_dyn(*refs):
            me, (
                x_ref,
                o_ref,
                s1_recv,
                s2_mine,
                s2_slices,
                s3_mine,
                s3_slices,
                s4_gathered,
                s5_send,
                s5_slices,
                send1,
                recv1,
                send2,
                recv2,
                send3,
                recv3,
                send4,
                recv4,
                send5,
                recv5,
                send6,
                recv6,
            ) = split_rank(refs, dict_ids, axis)
            barrier_peers(me, xor_masks, axis, dict_ids)

            subcore = me & jnp.int32(1)
            chip = me >> jnp.int32(1)
            partner = me ^ jnp.int32(1)
            plane = chip >> jnp.int32(log2g)
            gp = chip & jnp.int32(G - 1)

            # Step 1: zero-copy intra-chip BF16 RS directly from x_ref -> s1_recv.
            @pl.when(subcore == 0)
            def _():
                push(
                    x_ref.at[:, pl.ds(half, half)],
                    s1_recv,
                    send1,
                    recv1,
                    partner,
                    axis,
                    dict_ids,
                )

            @pl.when(subcore == 1)
            def _():
                push(
                    x_ref.at[:, pl.ds(0, half)],
                    s1_recv,
                    send1,
                    recv1,
                    partner,
                    axis,
                    dict_ids,
                )

            wait_bytes_of(s1_recv, recv1)

            # Fuse Step 1 BF16 sum + per-row E8M0 dynamic FP8 quantization into s2_mine.
            @pl.when(subcore == 0)
            def _():
                for c in range(G):
                    col_sl = pl.ds(c * q, q)

                    def _s1_body0(ri, _, c=c, col_sl=col_sl):
                        r_sl = pl.ds(ri * r_blk, r_blk)
                        acc = (
                            x_ref[r_sl, col_sl].astype(jnp.float32)
                            + s1_recv[r_sl, col_sl].astype(jnp.float32)
                        )
                        q_u8, e_u8 = fp8_wire.e8m0_quantize_rows(acc, lane_align=LANES)
                        s2_mine[c, r_sl, pl.ds(0, q)] = q_u8
                        s2_mine[c, r_sl, pl.ds(q, LANES)] = e_u8

                    lax.fori_loop(0, n_rblks, _s1_body0, None)

            @pl.when(subcore == 1)
            def _():
                for c in range(G):
                    x_col_sl = pl.ds(half + c * q, q)
                    r_col_sl = pl.ds(c * q, q)

                    def _s1_body1(ri, _, c=c, x_col_sl=x_col_sl, r_col_sl=r_col_sl):
                        r_sl = pl.ds(ri * r_blk, r_blk)
                        acc = (
                            x_ref[r_sl, x_col_sl].astype(jnp.float32)
                            + s1_recv[r_sl, r_col_sl].astype(jnp.float32)
                        )
                        q_u8, e_u8 = fp8_wire.e8m0_quantize_rows(acc, lane_align=LANES)
                        s2_mine[c, r_sl, pl.ds(0, q)] = q_u8
                        s2_mine[c, r_sl, pl.ds(q, LANES)] = e_u8

                    lax.fori_loop(0, n_rblks, _s1_body1, None)

            # Step 2: cross-chip E8M0-FP8 RS over the G chips of this plane.
            for c in range(G):

                @pl.when(jnp.int32(c) != gp)
                def _(c=c):
                    push(
                        s2_mine.at[c],
                        s2_slices.at[gp],
                        send2,
                        recv2,
                        core_of(plane, jnp.int32(c), subcore),
                        axis,
                        dict_ids,
                    )

            s2_slices[pl.ds(gp, 1)] = s2_mine[pl.ds(gp, 1)]
            wait_bytes_of(s2_slices.at[pl.ds(0, G - 1)], recv2)

            # Dequantize each chip's E8M0-FP8 slice into FP32, sum, and requantize for Step 3.
            for p in range(P):
                col_sl = pl.ds(p * own, own)

                def _s2_body(ri, _, p=p, col_sl=col_sl):
                    r_sl = pl.ds(ri * r_blk, r_blk)
                    acc = fp8_wire.e8m0_dequantize_rows(
                        s2_slices[0, r_sl, col_sl],
                        s2_slices[0, r_sl, pl.ds(q, LANES)],
                        out_dtype=jnp.float32,
                    )
                    for g in range(1, G):
                        acc = acc + fp8_wire.e8m0_dequantize_rows(
                            s2_slices[g, r_sl, col_sl],
                            s2_slices[g, r_sl, pl.ds(q, LANES)],
                            out_dtype=jnp.float32,
                        )
                    q_u8, e_u8 = fp8_wire.e8m0_quantize_rows(acc, lane_align=LANES)
                    s3_mine[p, r_sl, pl.ds(0, own)] = q_u8
                    s3_mine[p, r_sl, pl.ds(own, LANES)] = e_u8

                lax.fori_loop(0, n_rblks, _s2_body, None)

            # Step 3: cross-plane E8M0-FP8 RS over the P planes -> (rows, own + LANES).
            for p in range(P):

                @pl.when(jnp.int32(p) != plane)
                def _(p=p):
                    push(
                        s3_mine.at[p],
                        s3_slices.at[plane],
                        send3,
                        recv3,
                        core_of(jnp.int32(p), gp, subcore),
                        axis,
                        dict_ids,
                    )

            s3_slices[pl.ds(plane, 1)] = s3_mine[pl.ds(plane, 1)]
            wait_bytes_of(s3_slices.at[pl.ds(0, P - 1)], recv3)

            for pl_id in range(P):

                @pl.when(plane == pl_id)
                def _(pl_id=pl_id):
                    def _s3_body(ri, _, pl_id=pl_id):
                        r_sl = pl.ds(ri * r_blk, r_blk)
                        acc = fp8_wire.e8m0_dequantize_rows(
                            s3_slices[0, r_sl, pl.ds(0, own)],
                            s3_slices[0, r_sl, pl.ds(own, LANES)],
                            out_dtype=jnp.float32,
                        )
                        for p in range(1, P):
                            acc = acc + fp8_wire.e8m0_dequantize_rows(
                                s3_slices[p, r_sl, pl.ds(0, own)],
                                s3_slices[p, r_sl, pl.ds(own, LANES)],
                                out_dtype=jnp.float32,
                            )
                        q_u8, e_u8 = fp8_wire.e8m0_quantize_rows(acc, lane_align=LANES)
                        s4_gathered[pl_id, r_sl, pl.ds(0, own)] = q_u8
                        s4_gathered[pl_id, r_sl, pl.ds(own, LANES)] = e_u8

                    lax.fori_loop(0, n_rblks, _s3_body, None)

            # Step 4: cross-plane E8M0-FP8 AG over the P planes.
            for p in range(P):

                @pl.when(jnp.int32(p) != plane)
                def _(p=p):
                    push(
                        s4_gathered.at[plane],
                        s4_gathered.at[plane],
                        send4,
                        recv4,
                        core_of(jnp.int32(p), gp, subcore),
                        axis,
                        dict_ids,
                    )

            wait_bytes_of(s4_gathered.at[pl.ds(0, P - 1)], recv4)
            # Zero-requant copy of each plane's (own + LANES) block into s5_send.
            for p in range(P):
                s5_send[:, pl.ds(p * own_dyn, own_dyn)] = s4_gathered[p]

            # Step 5: in-plane E8M0-FP8 AG over the G chips of this plane.
            for c in range(G):

                @pl.when(jnp.int32(c) != gp)
                def _(c=c):
                    push(
                        s5_send,
                        s5_slices.at[gp],
                        send5,
                        recv5,
                        core_of(plane, jnp.int32(c), subcore),
                        axis,
                        dict_ids,
                    )

            s5_slices[pl.ds(gp, 1)] = s5_send[...][None]
            wait_bytes_of(s5_slices.at[pl.ds(0, G - 1)], recv5)

            # Dequantize each (g, p) E8M0-FP8 block directly into o_ref.
            @pl.when(subcore == 0)
            def _():
                for g in range(G):
                    for p in range(P):
                        col_sl = pl.ds(g * q + p * own, own)
                        src_q_sl = pl.ds(p * own_dyn, own)
                        src_e_sl = pl.ds(p * own_dyn + own, LANES)

                        def _s5_body0(
                            ri,
                            _,
                            g=g,
                            col_sl=col_sl,
                            src_q_sl=src_q_sl,
                            src_e_sl=src_e_sl,
                        ):
                            r_sl = pl.ds(ri * r_blk, r_blk)
                            o_ref[r_sl, col_sl] = fp8_wire.e8m0_dequantize_rows(
                                s5_slices[g, r_sl, src_q_sl],
                                s5_slices[g, r_sl, src_e_sl],
                                out_dtype=x.dtype,
                            )

                        lax.fori_loop(0, n_rblks, _s5_body0, None)

            @pl.when(subcore == 1)
            def _():
                for g in range(G):
                    for p in range(P):
                        col_sl = pl.ds(half + g * q + p * own, own)
                        src_q_sl = pl.ds(p * own_dyn, own)
                        src_e_sl = pl.ds(p * own_dyn + own, LANES)

                        def _s5_body1(
                            ri,
                            _,
                            g=g,
                            col_sl=col_sl,
                            src_q_sl=src_q_sl,
                            src_e_sl=src_e_sl,
                        ):
                            r_sl = pl.ds(ri * r_blk, r_blk)
                            o_ref[r_sl, col_sl] = fp8_wire.e8m0_dequantize_rows(
                                s5_slices[g, r_sl, src_q_sl],
                                s5_slices[g, r_sl, src_e_sl],
                                out_dtype=x.dtype,
                            )

                        lax.fori_loop(0, n_rblks, _s5_body1, None)

            # Step 6: zero-copy intra-chip BF16 AG directly between disjoint halves of o_ref.
            @pl.when(subcore == 0)
            def _():
                push(
                    o_ref.at[:, pl.ds(0, half)],
                    o_ref.at[:, pl.ds(0, half)],
                    send6,
                    recv6,
                    partner,
                    axis,
                    dict_ids,
                )

            @pl.when(subcore == 1)
            def _():
                push(
                    o_ref.at[:, pl.ds(half, half)],
                    o_ref.at[:, pl.ds(half, half)],
                    send6,
                    recv6,
                    partner,
                    axis,
                    dict_ids,
                )

            wait_bytes_of(s1_recv, recv6)

            wait_bytes_of(s1_recv, send1)
            wait_bytes_of(s2_slices.at[pl.ds(0, G - 1)], send2)
            wait_bytes_of(s3_slices.at[pl.ds(0, P - 1)], send3)
            wait_bytes_of(s4_gathered.at[pl.ds(0, P - 1)], send4)
            wait_bytes_of(s5_slices.at[pl.ds(0, G - 1)], send5)
            wait_bytes_of(s1_recv, send6)

        scratch_zc_fp8_dyn = [
            pltpu.VMEM((chunk_rows, half), x.dtype),  # s1_recv (BF16)
            pltpu.VMEM((G, chunk_rows, q_dyn), jnp.uint8),  # s2_mine (E8M0-FP8)
            pltpu.VMEM((G, chunk_rows, q_dyn), jnp.uint8),  # s2_slices (E8M0-FP8)
            pltpu.VMEM((P, chunk_rows, own_dyn), jnp.uint8),  # s3_mine (E8M0-FP8)
            pltpu.VMEM((P, chunk_rows, own_dyn), jnp.uint8),  # s3_slices (E8M0-FP8)
            pltpu.VMEM((P, chunk_rows, own_dyn), jnp.uint8),  # s4_gathered (E8M0-FP8)
            pltpu.VMEM((chunk_rows, s5_w), jnp.uint8),  # s5_send (E8M0-FP8)
            pltpu.VMEM((G, chunk_rows, s5_w), jnp.uint8),  # s5_slices (E8M0-FP8)
            *[pltpu.SemaphoreType.DMA] * 12,
        ]
        return _call_ar(
            kernel_zc_fp8_dyn,
            x_in,
            rows,
            rank,
            scratch_zc_fp8_dyn,
            collective_id,
            f"small_all_reduce_hier_3stage_zc_fp8_dyn_n{n}_g{G}_r{rows}",
            interpret=interpret,
        )

    if use_zc_fp8:
        from vllm_torchtpu.kernels import fp8_wire

        inv_scale = float(
            fp8_scale if fp8_scale is not None else _hier_3stage_fp8_wire_scale()
        )
        scale = 1.0 / inv_scale
        r_blk = math.gcd(rows, 32)
        xor_masks = (
            (1,)
            + tuple(k << 1 for k in range(1, G))
            + tuple(k << (log2g + 1) for k in range(1, P))
        )

        def kernel_zc_fp8(*refs):
            me, (
                x_ref,
                o_ref,
                s1_recv,
                s2_mine,
                s2_slices,
                s3_mine,
                s3_slices,
                s4_gathered,
                s5_send,
                s5_slices,
                send1,
                recv1,
                send2,
                recv2,
                send3,
                recv3,
                send4,
                recv4,
                send5,
                recv5,
                send6,
                recv6,
            ) = split_rank(refs, dict_ids, axis)
            barrier_peers(me, xor_masks, axis, dict_ids)

            subcore = me & jnp.int32(1)
            chip = me >> jnp.int32(1)
            partner = me ^ jnp.int32(1)
            plane = chip >> jnp.int32(log2g)
            gp = chip & jnp.int32(G - 1)

            # Step 1: zero-copy intra-chip BF16 RS directly from x_ref -> s1_recv.
            @pl.when(subcore == 0)
            def _():
                push(
                    x_ref.at[:, pl.ds(half, half)],
                    s1_recv,
                    send1,
                    recv1,
                    partner,
                    axis,
                    dict_ids,
                )

            @pl.when(subcore == 1)
            def _():
                push(
                    x_ref.at[:, pl.ds(0, half)],
                    s1_recv,
                    send1,
                    recv1,
                    partner,
                    axis,
                    dict_ids,
                )

            wait_bytes_of(s1_recv, recv1)

            # Fuse Step 1 BF16 sum + single FP8 quantization into s2_mine in
            # r_blk-row VREG-safe subtiles (<= 128 KiB live FP32 VREGs).
            @pl.when(subcore == 0)
            def _():
                for c in range(G):
                    col_sl = pl.ds(c * q, q)
                    for r0 in range(0, rows, r_blk):
                        r_sl = pl.ds(r0, r_blk)
                        acc = (
                            x_ref[r_sl, col_sl].astype(jnp.float32)
                            + s1_recv[r_sl, col_sl].astype(jnp.float32)
                        )
                        s2_mine[c, r_sl, :] = fp8_wire.quantize(acc, inv_scale)

            @pl.when(subcore == 1)
            def _():
                for c in range(G):
                    x_col_sl = pl.ds(half + c * q, q)
                    r_col_sl = pl.ds(c * q, q)
                    for r0 in range(0, rows, r_blk):
                        r_sl = pl.ds(r0, r_blk)
                        acc = (
                            x_ref[r_sl, x_col_sl].astype(jnp.float32)
                            + s1_recv[r_sl, r_col_sl].astype(jnp.float32)
                        )
                        s2_mine[c, r_sl, :] = fp8_wire.quantize(acc, inv_scale)

            # Step 2: cross-chip FP8 RS over the G chips of this plane.
            for c in range(G):

                @pl.when(jnp.int32(c) != gp)
                def _(c=c):
                    push(
                        s2_mine.at[c],
                        s2_slices.at[gp],
                        send2,
                        recv2,
                        core_of(plane, jnp.int32(c), subcore),
                        axis,
                        dict_ids,
                    )

            s2_slices[pl.ds(gp, 1)] = s2_mine[pl.ds(gp, 1)]
            wait_bytes_of(s2_slices.at[pl.ds(0, G - 1)], recv2)

            # Sum G scaled-FP8 slices in FP32 and pack directly into s3_mine[p]
            # (remains in inv_scale units so no redundant scale/unscale roundtrip).
            for p in range(P):
                col_sl = pl.ds(p * own, own)
                for r0 in range(0, rows, r_blk):
                    r_sl = pl.ds(r0, r_blk)
                    acc = s2_slices[0, r_sl, col_sl].astype(jnp.float32)
                    for g in range(1, G):
                        acc = acc + s2_slices[g, r_sl, col_sl].astype(jnp.float32)
                    s3_mine[p, r_sl, :] = jnp.clip(
                        acc, -fp8_wire.FP8_E4M3_MAX, fp8_wire.FP8_E4M3_MAX
                    ).astype(fp8_wire.FP8)

            # Step 3: cross-plane FP8 RS over the P planes -> (rows, own).
            for p in range(P):

                @pl.when(jnp.int32(p) != plane)
                def _(p=p):
                    push(
                        s3_mine.at[p],
                        s3_slices.at[plane],
                        send3,
                        recv3,
                        core_of(jnp.int32(p), gp, subcore),
                        axis,
                        dict_ids,
                    )

            s3_slices[pl.ds(plane, 1)] = s3_mine[pl.ds(plane, 1)]
            wait_bytes_of(s3_slices.at[pl.ds(0, P - 1)], recv3)

            for pl_id in range(P):

                @pl.when(plane == pl_id)
                def _(pl_id=pl_id):
                    for r0 in range(0, rows, r_blk):
                        r_sl = pl.ds(r0, r_blk)
                        acc = s3_slices[0, r_sl, :].astype(jnp.float32)
                        for p in range(1, P):
                            acc = acc + s3_slices[p, r_sl, :].astype(jnp.float32)
                        s4_gathered[pl_id, r_sl, :] = jnp.clip(
                            acc, -fp8_wire.FP8_E4M3_MAX, fp8_wire.FP8_E4M3_MAX
                        ).astype(fp8_wire.FP8)

            # Step 4: cross-plane FP8 AG over the P planes -> (rows, q).
            for p in range(P):

                @pl.when(jnp.int32(p) != plane)
                def _(p=p):
                    push(
                        s4_gathered.at[plane],
                        s4_gathered.at[plane],
                        send4,
                        recv4,
                        core_of(jnp.int32(p), gp, subcore),
                        axis,
                        dict_ids,
                    )

            wait_bytes_of(s4_gathered.at[pl.ds(0, P - 1)], recv4)
            for p in range(P):
                s5_send[:, pl.ds(p * own, own)] = s4_gathered[p]

            # Step 5: in-plane FP8 AG over the G chips of this plane.
            for c in range(G):

                @pl.when(jnp.int32(c) != gp)
                def _(c=c):
                    push(
                        s5_send,
                        s5_slices.at[gp],
                        send5,
                        recv5,
                        core_of(plane, jnp.int32(c), subcore),
                        axis,
                        dict_ids,
                    )

            s5_slices[pl.ds(gp, 1)] = s5_send[...][None]
            wait_bytes_of(s5_slices.at[pl.ds(0, G - 1)], recv5)

            # Single FP8 -> BF16 dequantization directly into this subcore's
            # disjoint half of o_ref ([0:half] or [half:hidden]).
            @pl.when(subcore == 0)
            def _():
                for g in range(G):
                    col_sl = pl.ds(g * q, q)
                    for r0 in range(0, rows, r_blk):
                        r_sl = pl.ds(r0, r_blk)
                        o_ref[r_sl, col_sl] = fp8_wire.dequantize_to_bf16(
                            s5_slices[g, r_sl, :], scale
                        )

            @pl.when(subcore == 1)
            def _():
                for g in range(G):
                    col_sl = pl.ds(half + g * q, q)
                    for r0 in range(0, rows, r_blk):
                        r_sl = pl.ds(r0, r_blk)
                        o_ref[r_sl, col_sl] = fp8_wire.dequantize_to_bf16(
                            s5_slices[g, r_sl, :], scale
                        )

            # Step 6: zero-copy intra-chip BF16 AG directly between disjoint
            # halves of o_ref.
            @pl.when(subcore == 0)
            def _():
                push(
                    o_ref.at[:, pl.ds(0, half)],
                    o_ref.at[:, pl.ds(0, half)],
                    send6,
                    recv6,
                    partner,
                    axis,
                    dict_ids,
                )

            @pl.when(subcore == 1)
            def _():
                push(
                    o_ref.at[:, pl.ds(half, half)],
                    o_ref.at[:, pl.ds(half, half)],
                    send6,
                    recv6,
                    partner,
                    axis,
                    dict_ids,
                )

            wait_bytes_of(s1_recv, recv6)

            wait_bytes_of(s1_recv, send1)
            wait_bytes_of(s2_slices.at[pl.ds(0, G - 1)], send2)
            wait_bytes_of(s3_slices.at[pl.ds(0, P - 1)], send3)
            wait_bytes_of(s4_gathered.at[pl.ds(0, P - 1)], send4)
            wait_bytes_of(s5_slices.at[pl.ds(0, G - 1)], send5)
            wait_bytes_of(s1_recv, send6)

        scratch_zc_fp8 = [
            pltpu.VMEM((chunk_rows, half), x.dtype),  # s1_recv (BF16)
            pltpu.VMEM((G, chunk_rows, q), fp8_wire.FP8),  # s2_mine (FP8)
            pltpu.VMEM((G, chunk_rows, q), fp8_wire.FP8),  # s2_slices (FP8)
            pltpu.VMEM((P, chunk_rows, own), fp8_wire.FP8),  # s3_mine (FP8)
            pltpu.VMEM((P, chunk_rows, own), fp8_wire.FP8),  # s3_slices (FP8)
            pltpu.VMEM((P, chunk_rows, own), fp8_wire.FP8),  # s4_gathered (FP8)
            pltpu.VMEM((chunk_rows, q), fp8_wire.FP8),  # s5_send (FP8)
            pltpu.VMEM((G, chunk_rows, q), fp8_wire.FP8),  # s5_slices (FP8)
            *[pltpu.SemaphoreType.DMA] * 12,
        ]
        return _call_ar(
            kernel_zc_fp8,
            x_in,
            rows,
            rank,
            scratch_zc_fp8,
            collective_id,
            f"small_all_reduce_hier_3stage_zc_fp8_n{n}_g{G}_r{rows}",
            interpret=interpret,
        )

    if use_zc:
        # Direct symmetric XOR peers: intra-chip partner (1), same-plane chip
        # peers (2..2*(G-1)), and cross-plane peers (k << (log2g+1)).
        xor_masks = (
            (1,)
            + tuple(k << 1 for k in range(1, G))
            + tuple(k << (log2g + 1) for k in range(1, P))
        )

        def kernel_zc(*refs):
            me, (
                x_ref,
                o_ref,
                s1_recv,
                s2_mine,
                s2_slices,
                s3_mine,
                s3_slices,
                s4_gathered,
                s5_send,
                send1,
                recv1,
                send2,
                recv2,
                send3,
                recv3,
                send4,
                recv4,
                send5,
                recv5,
                send6,
                recv6,
            ) = split_rank(refs, dict_ids, axis)
            barrier_peers(me, xor_masks, axis, dict_ids)

            subcore = me & jnp.int32(1)
            chip = me >> jnp.int32(1)
            partner = me ^ jnp.int32(1)
            plane = chip >> jnp.int32(log2g)
            gp = chip & jnp.int32(G - 1)

            # Step 1: zero-copy intra-chip RS directly from read-only x_ref.
            @pl.when(subcore == 0)
            def _():
                push(
                    x_ref.at[:, pl.ds(half, half)],
                    s1_recv,
                    send1,
                    recv1,
                    partner,
                    axis,
                    dict_ids,
                )

            @pl.when(subcore == 1)
            def _():
                push(
                    x_ref.at[:, pl.ds(0, half)],
                    s1_recv,
                    send1,
                    recv1,
                    partner,
                    axis,
                    dict_ids,
                )

            wait_bytes_of(s1_recv, recv1)

            @pl.when(subcore == 0)
            def _():
                for c in range(G):
                    s2_mine[c] = (
                        x_ref[:, pl.ds(c * q, q)].astype(jnp.float32)
                        + s1_recv[:, pl.ds(c * q, q)].astype(jnp.float32)
                    ).astype(x_ref.dtype)

            @pl.when(subcore == 1)
            def _():
                for c in range(G):
                    s2_mine[c] = (
                        x_ref[:, pl.ds(half + c * q, q)].astype(jnp.float32)
                        + s1_recv[:, pl.ds(c * q, q)].astype(jnp.float32)
                    ).astype(x_ref.dtype)

            # Step 2: RS over the G chips of this plane -> (rows, q), slice gp.
            for c in range(G):

                @pl.when(jnp.int32(c) != gp)
                def _(c=c):
                    push(
                        s2_mine.at[c],
                        s2_slices.at[gp],
                        send2,
                        recv2,
                        core_of(plane, jnp.int32(c), subcore),
                        axis,
                        dict_ids,
                    )

            s2_slices[pl.ds(gp, 1)] = s2_mine[pl.ds(gp, 1)]
            wait_bytes_of(s2_slices.at[pl.ds(0, G - 1)], recv2)
            s2_sum = sum_slots(s2_slices, G).astype(x_ref.dtype)

            # Step 3: RS over the P planes -> (rows, own), slice `plane`.
            for p in range(P):
                s3_mine[p] = s2_sum[:, p * own : (p + 1) * own]
            for p in range(P):

                @pl.when(jnp.int32(p) != plane)
                def _(p=p):
                    push(
                        s3_mine.at[p],
                        s3_slices.at[plane],
                        send3,
                        recv3,
                        core_of(jnp.int32(p), gp, subcore),
                        axis,
                        dict_ids,
                    )

            s3_slices[pl.ds(plane, 1)] = s3_mine[pl.ds(plane, 1)]
            wait_bytes_of(s3_slices.at[pl.ds(0, P - 1)], recv3)
            s4_gathered[pl.ds(plane, 1)] = sum_slots(s3_slices, P).astype(
                x_ref.dtype
            )[None]

            # Step 4: AG over the P planes -> (rows, q).
            for p in range(P):

                @pl.when(jnp.int32(p) != plane)
                def _(p=p):
                    push(
                        s4_gathered.at[plane],
                        s4_gathered.at[plane],
                        send4,
                        recv4,
                        core_of(jnp.int32(p), gp, subcore),
                        axis,
                        dict_ids,
                    )

            wait_bytes_of(s4_gathered.at[pl.ds(0, P - 1)], recv4)
            for p in range(P):
                s5_send[:, pl.ds(p * own, own)] = s4_gathered[p]

            # Step 5: zero-copy AG over the G chips of this plane directly into
            # this subcore's disjoint half of o_ref ([0:half] for subcore 0,
            # [half:hidden] for subcore 1).
            @pl.when(subcore == 0)
            def _():
                for g in range(G):

                    @pl.when(gp == g)
                    def _(g=g):
                        col_sl = pl.ds(g * q, q)
                        for c in range(G):
                            if c != g:
                                push(
                                    s5_send,
                                    o_ref.at[:, col_sl],
                                    send5,
                                    recv5,
                                    core_of(plane, jnp.int32(c), subcore),
                                    axis,
                                    dict_ids,
                                )
                        o_ref[:, col_sl] = s5_send[...]

            @pl.when(subcore == 1)
            def _():
                for g in range(G):

                    @pl.when(gp == g)
                    def _(g=g):
                        col_sl = pl.ds(half + g * q, q)
                        for c in range(G):
                            if c != g:
                                push(
                                    s5_send,
                                    o_ref.at[:, col_sl],
                                    send5,
                                    recv5,
                                    core_of(plane, jnp.int32(c), subcore),
                                    axis,
                                    dict_ids,
                                )
                        o_ref[:, col_sl] = s5_send[...]

            wait_bytes_of(s2_slices.at[pl.ds(0, G - 1)], recv5)

            # Step 6: zero-copy intra-chip AG directly between disjoint halves
            # of o_ref (subcore 0 pushes [0:half] -> partner [0:half]; subcore 1
            # pushes [half:hidden] -> partner [half:hidden]).
            @pl.when(subcore == 0)
            def _():
                push(
                    o_ref.at[:, pl.ds(0, half)],
                    o_ref.at[:, pl.ds(0, half)],
                    send6,
                    recv6,
                    partner,
                    axis,
                    dict_ids,
                )

            @pl.when(subcore == 1)
            def _():
                push(
                    o_ref.at[:, pl.ds(half, half)],
                    o_ref.at[:, pl.ds(half, half)],
                    send6,
                    recv6,
                    partner,
                    axis,
                    dict_ids,
                )

            wait_bytes_of(s1_recv, recv6)

            wait_bytes_of(s1_recv, send1)
            wait_bytes_of(s2_slices.at[pl.ds(0, G - 1)], send2)
            wait_bytes_of(s3_slices.at[pl.ds(0, P - 1)], send3)
            wait_bytes_of(s4_gathered.at[pl.ds(0, P - 1)], send4)
            wait_bytes_of(s2_slices.at[pl.ds(0, G - 1)], send5)
            wait_bytes_of(s1_recv, send6)

        scratch_zc = [
            pltpu.VMEM((chunk_rows, half), x.dtype),  # s1_recv
            pltpu.VMEM((G, chunk_rows, q), x.dtype),  # s2_mine
            pltpu.VMEM((G, chunk_rows, q), x.dtype),  # s2_slices
            pltpu.VMEM((P, chunk_rows, own), x.dtype),  # s3_mine
            pltpu.VMEM((P, chunk_rows, own), x.dtype),  # s3_slices
            pltpu.VMEM((P, chunk_rows, own), x.dtype),  # s4_gathered
            pltpu.VMEM((chunk_rows, q), x.dtype),  # s5_send
            *[pltpu.SemaphoreType.DMA] * 12,
        ]
        return _call_ar(
            kernel_zc,
            x_in,
            rows,
            rank,
            scratch_zc,
            collective_id,
            f"small_all_reduce_hier_3stage_zc_n{n}_g{G}_r{rows}",
            interpret=interpret,
        )

    def kernel(*refs):
        me, (
            x_ref,
            o_ref,
            s1_send,
            s1_recv,
            s2_mine,
            s2_slices,
            s3_mine,
            s3_slices,
            s4_gathered,
            s5_send,
            s5_gathered,
            s6_recv,
            send1,
            recv1,
            send2,
            recv2,
            send3,
            recv3,
            send4,
            recv4,
            send5,
            recv5,
            send6,
            recv6,
        ) = split_rank(refs, dict_ids, axis)
        # s1_send is strictly local (never a remote DMA target) and free once
        # send1 completes in Step 1, so reuse it for Step 6's s6_send, and fuse
        # the Step 1 sum directly into s2_mine (eliminating s1_sum + s6_send:
        # ~9.0 MiB VMEM saved at rows=576 -> 49.5 MiB total, well inside 64 MiB).
        s6_send = s1_send
        barrier(n, axis, dict_ids)

        subcore = me & jnp.int32(1)
        chip = me >> jnp.int32(1)
        partner = me ^ jnp.int32(1)
        plane = chip >> jnp.int32(log2g)
        gp = chip & jnp.int32(G - 1)

        # Step 1: intra-chip RS of (rows, half), summing directly into s2_mine.
        @pl.when(subcore == 0)
        def _():
            s1_send[...] = x_ref[:, pl.ds(half, half)]

        @pl.when(subcore == 1)
        def _():
            s1_send[...] = x_ref[:, pl.ds(0, half)]

        push(s1_send, s1_recv, send1, recv1, partner, axis, dict_ids)
        wait_bytes_of(s1_recv, recv1)

        @pl.when(subcore == 0)
        def _():
            for c in range(G):
                s2_mine[c] = (
                    x_ref[:, pl.ds(c * q, q)].astype(jnp.float32)
                    + s1_recv[:, pl.ds(c * q, q)].astype(jnp.float32)
                ).astype(x_ref.dtype)

        @pl.when(subcore == 1)
        def _():
            for c in range(G):
                s2_mine[c] = (
                    x_ref[:, pl.ds(half + c * q, q)].astype(jnp.float32)
                    + s1_recv[:, pl.ds(c * q, q)].astype(jnp.float32)
                ).astype(x_ref.dtype)

        wait_bytes_of(s1_send, send1)

        # Step 2: RS over the G chips of this plane -> (rows, q), slice gp.
        for c in range(G):

            @pl.when(jnp.int32(c) != gp)
            def _(c=c):
                push(
                    s2_mine.at[c],
                    s2_slices.at[gp],
                    send2,
                    recv2,
                    core_of(plane, jnp.int32(c), subcore),
                    axis,
                    dict_ids,
                )

        s2_slices[pl.ds(gp, 1)] = s2_mine[pl.ds(gp, 1)]
        wait_bytes_of(s2_slices.at[pl.ds(0, G - 1)], recv2)
        s2_sum = sum_slots(s2_slices, G).astype(x_ref.dtype)

        # Step 3: RS over the P planes -> (rows, own), slice `plane`.
        for p in range(P):
            s3_mine[p] = s2_sum[:, p * own : (p + 1) * own]
        for p in range(P):

            @pl.when(jnp.int32(p) != plane)
            def _(p=p):
                push(
                    s3_mine.at[p],
                    s3_slices.at[plane],
                    send3,
                    recv3,
                    core_of(jnp.int32(p), gp, subcore),
                    axis,
                    dict_ids,
                )

        s3_slices[pl.ds(plane, 1)] = s3_mine[pl.ds(plane, 1)]
        wait_bytes_of(s3_slices.at[pl.ds(0, P - 1)], recv3)
        s4_gathered[pl.ds(plane, 1)] = sum_slots(s3_slices, P).astype(x_ref.dtype)[
            None
        ]

        # Step 4: AG over the P planes -> (rows, q).
        for p in range(P):

            @pl.when(jnp.int32(p) != plane)
            def _(p=p):
                push(
                    s4_gathered.at[plane],
                    s4_gathered.at[plane],
                    send4,
                    recv4,
                    core_of(jnp.int32(p), gp, subcore),
                    axis,
                    dict_ids,
                )

        wait_bytes_of(s4_gathered.at[pl.ds(0, P - 1)], recv4)
        for p in range(P):
            s5_send[:, pl.ds(p * own, own)] = s4_gathered[p]

        # Step 5: AG over the G chips of this plane -> (rows, half).
        for c in range(G):

            @pl.when(jnp.int32(c) != gp)
            def _(c=c):
                push(
                    s5_send,
                    s5_gathered.at[gp],
                    send5,
                    recv5,
                    core_of(plane, jnp.int32(c), subcore),
                    axis,
                    dict_ids,
                )

        s5_gathered[pl.ds(gp, 1)] = s5_send[...][None]
        wait_bytes_of(s5_gathered.at[pl.ds(0, G - 1)], recv5)
        for c in range(G):
            s6_send[:, pl.ds(c * q, q)] = s5_gathered[c]

        # Step 6: intra-chip AG of (rows, half) with the partner core.
        push(s6_send, s6_recv, send6, recv6, partner, axis, dict_ids)

        @pl.when(subcore == 0)
        def _():
            o_ref[:, pl.ds(0, half)] = s6_send[...]

        @pl.when(subcore == 1)
        def _():
            o_ref[:, pl.ds(half, half)] = s6_send[...]

        wait_bytes_of(s6_recv, recv6)

        @pl.when(subcore == 0)
        def _():
            o_ref[:, pl.ds(half, half)] = s6_recv[...]

        @pl.when(subcore == 1)
        def _():
            o_ref[:, pl.ds(0, half)] = s6_recv[...]

        wait_bytes_of(s2_slices.at[pl.ds(0, G - 1)], send2)
        wait_bytes_of(s3_slices.at[pl.ds(0, P - 1)], send3)
        wait_bytes_of(s4_gathered.at[pl.ds(0, P - 1)], send4)
        wait_bytes_of(s5_gathered.at[pl.ds(0, G - 1)], send5)
        wait_bytes_of(s6_send, send6)

    scratch = [
        pltpu.VMEM((chunk_rows, half), x.dtype),  # s1_send (reused as s6_send)
        pltpu.VMEM((chunk_rows, half), x.dtype),  # s1_recv
        pltpu.VMEM((G, chunk_rows, q), x.dtype),  # s2_mine
        pltpu.VMEM((G, chunk_rows, q), x.dtype),  # s2_slices
        pltpu.VMEM((P, chunk_rows, own), x.dtype),  # s3_mine
        pltpu.VMEM((P, chunk_rows, own), x.dtype),  # s3_slices
        pltpu.VMEM((P, chunk_rows, own), x.dtype),  # s4_gathered
        pltpu.VMEM((chunk_rows, q), x.dtype),  # s5_send
        pltpu.VMEM((G, chunk_rows, q), x.dtype),  # s5_gathered
        pltpu.VMEM((chunk_rows, half), x.dtype),  # s6_recv
        *[pltpu.SemaphoreType.DMA] * 12,
    ]
    if n_chunks == 1:
        return _call_ar(
            kernel,
            x_in,
            rows,
            rank,
            scratch,
            collective_id,
            f"small_all_reduce_hier_3stage_n{n}_g{G}_r{rows}",
            interpret=interpret,
        )
    out = _call_ar(
        kernel,
        x_in,
        total_rows,
        rank,
        scratch,
        collective_id,
        f"small_all_reduce_hier_3stage_n{n}_g{G}_r{rows}_c{n_chunks}x{chunk_rows}",
        grid=(n_chunks,),
        block_rows=chunk_rows,
        interpret=interpret,
    )
    return out[:rows] if pad_rows else out


# =============================================================================
# 16-core (2x2x2) 3-Strip Cyclic 1-Hop 3D-Hypercube VMEM All-Reduce
# Supports:
#   - 0-ULP BF16 (rows >= 128, rows % 64 == 0)
#   - Clip-free E8M0-FP8 native u8 (rows % 256 == 0: T=256, 512, 768)
#   - Clip-free E8M0-FP8 u16-packed (rows % 64 == 0, rows % 256 != 0:
#     T=128, 192, 320, 384, 576, 640 — zero u8 DMA sublane alignment traps!)
# =============================================================================
def _cube3d_split3_cols(
    width: int, unit: int = LANES
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    if width % unit != 0 or width < 3 * unit:
        raise ValueError(f"width={width} must be >= {3 * unit} and a multiple of {unit}")
    nt = width // unit
    q, rem = divmod(nt, 3)
    w = tuple((q + (1 if h < rem else 0)) * unit for h in range(3))
    return (0, w[0], w[0] + w[1]), w


def _cube3d_phys_neighbors(
    me: jax.Array, m2p: tuple[int, ...] | None
) -> tuple[jax.Array, jax.Array, jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
    """Return ``(subcore, partner, pchip, (nbr_x, nbr_y, nbr_z))`` on 2x2x2."""
    from vllm_torchtpu.kernels.collectives.hierrs_tc.topology import _lookup_int

    subcore = me & jnp.int32(1)
    partner = me ^ jnp.int32(1)
    mchip = me >> jnp.int32(1)
    if m2p is None:
        pchip = mchip
        nbrs = (
            ((pchip ^ jnp.int32(1)) << jnp.int32(1)) | subcore,
            ((pchip ^ jnp.int32(2)) << jnp.int32(1)) | subcore,
            ((pchip ^ jnp.int32(4)) << jnp.int32(1)) | subcore,
        )
    else:
        inv = [0] * 8
        for mc, pc in enumerate(m2p):
            inv[pc] = mc
        inv_t = tuple(inv)
        pchip = _lookup_int(m2p, mchip)
        nbrs = tuple(
            (_lookup_int(inv_t, pchip ^ jnp.int32(1 << d)) << jnp.int32(1)) | subcore
            for d in range(3)
        )
    return subcore, partner, pchip, nbrs


def cube3d_v1_xhbm_enabled() -> bool:
    """Opt-in HBM-streamed ``x_ref`` for unrolled Cube3D V1 (unlocks T=640..768).

    Enabled when ``ERGO_CUBE3D_V1_XHBM=1`` or ``ERGO_FUSED_AR_CUBE3D_MIN_ROWS > 0``.
    When default OFF, Cube3D V1 preserves the legacy ``rows <= 512`` guardrail.
    """
    raw = os.environ.get("ERGO_CUBE3D_V1_XHBM", "0").strip().lower()
    if raw not in ("", "0", "false", "no", "off"):
        return True
    min_r = os.environ.get("ERGO_FUSED_AR_CUBE3D_MIN_ROWS", "0").strip()
    try:
        return bool(min_r and int(min_r) > 0)
    except ValueError:
        return False


def cube3d_v1_native_u8_wire_enabled() -> bool:
    """Opt-in (default OFF): pad FP8 wire buffers to 32-row alignment for
    ``rows % 256 != 0`` (T=384, 640), avoiding ``u16`` bit-packing (0-ULP exact)."""
    raw = os.environ.get("ERGO_CUBE3D_V1_NATIVE_U8_WIRE", "0").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


def cube3d_v1_pad128_enabled() -> bool:
    """Opt-in (default OFF): unlock Cube3D V1 for non-128-multiple decode/draft
    buckets (``rows % 16 == 0``, e.g. T=320, 448, 576, 704) by padding internal
    ``work`` & wire scratch to ``rows_eff = ceil128(rows)`` (0-ULP exact,
    0 extra HBM copies)."""
    raw = os.environ.get("ERGO_CUBE3D_V1_PAD128", "0").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


def cube3d_zero_spill_enabled() -> bool:
    """Opt-in (default OFF): zero-spill Cube3D V1 Phase 1 + FRN V2.

    Eliminates >32-VREG spills in ``cube3d_16_run_phase1`` (tiled Step 0 add,
    column-tiled Phase 1 quant/dequant, tiled Step 7 copy overlapped behind
    intra-chip D2D DMA) and cuts ``_frn_v2_strip`` cross-lane XLU ``vred`` 16x
    via elementwise ``(r_tile, 128)`` folding (``gt32 -> 0, maxV <= 16V``).
    """
    raw = os.environ.get("ERGO_CUBE3D_ZERO_SPILL", "0").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


def cube3d_ar_frn_v3_enabled() -> bool:
    """Opt-in (default OFF): Cube3D AR+FRN V3 (zero-spill, 0-copy).

    Four compounding wins over V1-ZS for native-u8 E8M0 dynamic FP8 Cube3D
    (``rows >= 256, rows % 64 == 0`` -> all decode buckets 256..768):
      1. 2-half overlapped Step 0 intra-chip D2D + early ``c1s`` ICI launch on
         the ready top half while the bottom half is still in flight.
      2. Unpadded ``w_ag`` (``rows_eff`` vs ``8*ceil32(r8)``): when ``r8 % 32 != 0``
         (320/384/576/640), runs ``c4s`` in BF16 on ``work`` (0 quant before
         ``c4s``, causally race-free after ``c3s``) then quantizes contiguous
         ``r4`` (always ``% 32 == 0``) ONCE into ``w_ag`` (-25% AG ICI @ 320/384,
         -16.7% @ 576/640, kills 8x fragmented dequant).
      3. Zero-copy direct ``w_ag -> o_ref[:, own_half]`` dequant, overlapping the
         already-local ``k1`` (50%) dequant behind ``c6s`` ICI flight.
      4. 64-row chunk-pipelined Step 7 intra-chip D2D overlapped with FRN_V2
         (``r_tile=32`` when VMEM fits <= 40 MiB without forcing ``x_in_hbm``).
    """
    raw = os.environ.get("ERGO_CUBE3D_AR_FRN_V3", "0").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


def cube3d_16_v3_supported(
    rows: int, hidden: int, *, fp8_dynamic: bool
) -> bool:
    """Return True iff Cube3D V3 supports ``(rows, hidden, fp8_dynamic)``."""
    if not fp8_dynamic:
        return False
    if rows < 256 or rows % 64 != 0:
        return False
    half = hidden // 2
    if half < 3 * LANES or half % LANES != 0:
        return False
    rows_eff = cube3d_v1_eff_rows(rows)
    if rows_eff % 128 != 0:
        return False
    r2 = rows_eff // 2
    if r2 % 64 != 0 or (rows - r2) < 64 or (rows - r2) % 64 != 0:
        return False
    return True


def cube3d_16_v3_scratch_vmem_bytes(rows: int, hidden: int) -> int:
    """Exact VMEM scratch bytes for ``cube3d_16_run_phase1_v3`` (unpadded ``w_ag``)."""
    half = hidden // 2
    rows_eff = cube3d_v1_eff_rows(rows)
    r2, r4, r8 = rows_eff // 2, rows_eff // 4, rows_eff // 8
    r8_p = ((r8 + 31) // 32) * 32
    w_tot = half + 3 * LANES
    return (rows + rows_eff) * half * 2 + (2 * (r2 + r4 + r8_p) + rows_eff) * w_tot


def cube3d_16_v3_x_in_hbm(
    rows: int,
    hidden: int,
    *,
    extra_vmem_bytes: int = 0,
    scoped_budget: int = 40 * 1024 * 1024,
) -> bool:
    """Return True iff Cube3D V3 needs HBM-streamed ``x_ref`` to stay <= budget."""
    if not cube3d_v1_xhbm_enabled():
        return False
    with_x = (
        2 * rows * hidden * 2
        + cube3d_16_v3_scratch_vmem_bytes(rows, hidden)
        + extra_vmem_bytes
    )
    if with_x > scoped_budget:
        return True
    return False


def cube3d_16_v3_scratch_shapes(
    rows: int,
    hidden: int,
    dtype: jnp.dtype,
    *,
    x_in_hbm: bool = False,
) -> list:
    """Return scratch shapes (VMEM buffers + DMA semaphores) for Cube3D V3 Phase 1."""
    half = hidden // 2
    rows_eff = cube3d_v1_eff_rows(rows)
    r2, r4, r8 = rows_eff // 2, rows_eff // 4, rows_eff // 8
    r8_p = ((r8 + 31) // 32) * 32
    w_tot = half + 3 * LANES
    n_s7 = rows // 64
    sems = [
        pltpu.SemaphoreType.DMA((2,)),  # send0 (2-half Step 0)
        pltpu.SemaphoreType.DMA((2,)),  # recv0
        pltpu.SemaphoreType.DMA((3,)),  # send1
        pltpu.SemaphoreType.DMA((3,)),  # recv1
        pltpu.SemaphoreType.DMA((3,)),  # send2
        pltpu.SemaphoreType.DMA((3,)),  # recv2
        pltpu.SemaphoreType.DMA((3,)),  # send3
        pltpu.SemaphoreType.DMA((3,)),  # recv3
        pltpu.SemaphoreType.DMA((3,)),  # send4
        pltpu.SemaphoreType.DMA((3,)),  # recv4
        pltpu.SemaphoreType.DMA((3,)),  # send5
        pltpu.SemaphoreType.DMA((3,)),  # recv5
        pltpu.SemaphoreType.DMA((3,)),  # send6
        pltpu.SemaphoreType.DMA((3,)),  # recv6
        pltpu.SemaphoreType.DMA((n_s7,)),  # send7 (64-row chunked Step 7)
        pltpu.SemaphoreType.DMA((n_s7,)),  # recv7
    ]
    if x_in_hbm:
        sems.append(pltpu.SemaphoreType.DMA((2,)))  # x_hbm_sem (2-half HBM load)
    return [
        pltpu.VMEM((rows, half), dtype),  # s0_recv
        pltpu.VMEM((rows_eff, half), dtype),  # work
        pltpu.VMEM((r2 + r4 + r8_p, w_tot), jnp.uint8),  # w_send
        pltpu.VMEM((r2 + r4 + r8_p, w_tot), jnp.uint8),  # w_recv
        pltpu.VMEM((rows_eff, w_tot), jnp.uint8),  # w_ag (unpadded!)
        *sems,
    ]


def cube3d_v1_eff_rows(rows: int) -> int:
    """Internal Cube3D V1 working row count (padded to mult of 128 when PAD128=1)."""
    if rows % 128 == 0 or not cube3d_v1_pad128_enabled():
        return rows
    return ((rows + 127) // 128) * 128


def cube3d_v1_uses_u16(rows: int) -> bool:
    """Return True iff Cube3D V1 FP8-wire uses ``u16``-packed wire buffers."""
    rows_eff = cube3d_v1_eff_rows(rows)
    return (rows_eff % 256 != 0) and not cube3d_v1_native_u8_wire_enabled()


def can_use_cube3d_16(
    rows: int,
    hidden: int,
    *,
    num_cores: int = 16,
    use_fp8_wire: bool = False,
    fp8_dynamic: bool = False,
    use_v2: bool | None = None,
) -> bool:
    """Return True when 16-core Cube3D AR supports ``(rows, hidden, fp8)``."""
    if num_cores != 16:
        return False
    if rows < CUBE3D_MIN_ROWS_16:
        return False
    if hidden % (16 * LANES) != 0:
        return False
    if use_fp8_wire and not fp8_dynamic:
        # Static-scale FP8 is never used in Cube3D (clip-free E8M0 only).
        return False
    half = hidden // 2
    del use_v2
    fp8_eff = bool(use_fp8_wire and fp8_dynamic)
    # V1 safety guardrails:
    # - Default OFF: r8 = rows // 8 must be a multiple of 16 => rows % 128 == 0.
    # - With ERGO_CUBE3D_V1_PAD128=1: any rows % 16 == 0 (T=320, 448, 576, 704) pads
    #   internal work/wire to rows_eff = ceil128(rows) <= max_v1_rows (0-ULP exact).
    # - Default OFF preserves legacy rows <= 512 cap; opt-in x_in_hbm unlocks rows <= 768!
    allow_xhbm = cube3d_v1_xhbm_enabled()
    max_v1_rows = 768 if allow_xhbm else 512
    pad128 = cube3d_v1_pad128_enabled()
    if pad128:
        if rows % 16 != 0:
            return False
        rows_eff = cube3d_v1_eff_rows(rows)
        if rows_eff > max_v1_rows:
            return False
    else:
        if rows % 128 != 0 or rows > max_v1_rows:
            return False
    use_v3_fast = (
        cube3d_ar_frn_v3_enabled()
        and fp8_eff
        and cube3d_16_v3_supported(rows, hidden, fp8_dynamic=True)
    )
    if (not use_v3_fast) and fp8_eff and cube3d_v1_uses_u16(rows):
        if not (half >= 768 and half % (2 * LANES) == 0):
            return False
    elif not (half >= 3 * LANES and half % LANES == 0):
        return False
    # With zero-VMEM x_in_hbm (reusing o_ref in Step 0), V1 scoped VMEM is
    # o_ref + scratch (28.16 MiB @ T=640, 33.02 MiB @ T=768 <= 38 MiB; fused
    # callers also enforce _FUSED_AR_FRN_SCOPED_BUDGET_BYTES = 40 MiB).
    v1_scratch = (
        cube3d_16_v3_scratch_vmem_bytes(rows, hidden)
        if use_v3_fast
        else cube3d_16_scratch_vmem_bytes(rows, hidden, fp8_dynamic=fp8_eff)
    )
    use_xhbm = (
        cube3d_16_v3_x_in_hbm(rows, hidden)
        if use_v3_fast
        else cube3d_16_x_in_hbm(rows, hidden, fp8_dynamic=fp8_eff)
    )
    io_factor = 1 if use_xhbm else 2
    v1_scoped = io_factor * rows * hidden * 2 + v1_scratch
    budget = 40 * 1024 * 1024 if (allow_xhbm or pad128 or use_v3_fast) else CUBE3D_SCOPED_VMEM_BUDGET_BYTES
    return v1_scoped <= budget


def cube3d_16_scratch_vmem_bytes(
    rows: int, hidden: int, *, fp8_dynamic: bool
) -> int:
    """Exact VMEM scratch bytes needed by ``cube3d_16_run_phase1`` (excl. x/out)."""
    half = hidden // 2
    rows_eff = cube3d_v1_eff_rows(rows)
    if not fp8_dynamic:
        # s0_recv (rows, half) bf16 + rs_recv (7*rows_eff/8, half) bf16 + work (rows_eff, half) bf16
        return (rows + rows_eff + (7 * rows_eff) // 8) * half * 2
    if not cube3d_v1_uses_u16(rows):
        # Native u8: s0_recv + work (bf16) + u8_send + u8_recv + u8_ag (u8).
        # When rows_eff % 256 != 0 (native u8 wire-pad), pad only r8 -> ceil32(r8).
        r2, r4, r8 = rows_eff // 2, rows_eff // 4, rows_eff // 8
        r8_p = ((r8 + 31) // 32) * 32
        w_tot = half + 3 * LANES
        return (rows + rows_eff) * half * 2 + (2 * (r2 + r4 + r8_p) + 8 * r8_p) * w_tot
    # u16-packed: s0_recv + work (bf16) + u16_send + u16_recv + u16_ag (u16)
    w_tot_u16 = (half // 2) + 3 * LANES
    return (rows + rows_eff) * half * 2 + (2 * (7 * rows_eff // 8) + rows_eff) * w_tot_u16 * 2


def cube3d_16_x_in_hbm(
    rows: int,
    hidden: int,
    *,
    fp8_dynamic: bool,
    extra_vmem_bytes: int = 0,
    scoped_budget: int = 40 * 1024 * 1024,
) -> bool:
    """Return True iff unrolled Cube3D V1 needs HBM-streamed ``x_ref`` to stay <= budget.

    Reuses ``o_ref`` (100% untouched during Steps 0-6) as the transient Step-0
    staging buffer (0 B extra VMEM, 0 scf.for!), dropping ``x_vmem`` (-10..12 MiB)
    so unrolled Cube3D V1 unlocks T=640, 704, 768 cleanly below 40 MiB scoped VMEM.
    """
    if not cube3d_v1_xhbm_enabled():
        return False
    with_x = (
        2 * rows * hidden * 2
        + cube3d_16_scratch_vmem_bytes(rows, hidden, fp8_dynamic=fp8_dynamic)
        + extra_vmem_bytes
    )
    return with_x > scoped_budget


def cube3d_16_scratch_shapes(
    rows: int,
    hidden: int,
    dtype: jnp.dtype,
    *,
    fp8_dynamic: bool,
    x_in_hbm: bool = False,
) -> list:
    """Return scratch shapes (VMEM buffers + DMA semaphores) for Cube3D Phase 1."""
    half = hidden // 2
    sems = [
        pltpu.SemaphoreType.DMA,
        pltpu.SemaphoreType.DMA,
        pltpu.SemaphoreType.DMA((3,)),
        pltpu.SemaphoreType.DMA((3,)),
        pltpu.SemaphoreType.DMA((3,)),
        pltpu.SemaphoreType.DMA((3,)),
        pltpu.SemaphoreType.DMA((3,)),
        pltpu.SemaphoreType.DMA((3,)),
        pltpu.SemaphoreType.DMA((3,)),
        pltpu.SemaphoreType.DMA((3,)),
        pltpu.SemaphoreType.DMA((3,)),
        pltpu.SemaphoreType.DMA((3,)),
        pltpu.SemaphoreType.DMA((3,)),
        pltpu.SemaphoreType.DMA((3,)),
        pltpu.SemaphoreType.DMA,
        pltpu.SemaphoreType.DMA,
    ]
    if x_in_hbm:
        sems.append(pltpu.SemaphoreType.DMA)  # x_hbm_sem (0 B VMEM!)
    rows_eff = cube3d_v1_eff_rows(rows)
    if not fp8_dynamic:
        return [
            pltpu.VMEM((rows, half), dtype),  # s0_recv
            pltpu.VMEM((7 * rows_eff // 8, half), dtype),  # rs_recv
            pltpu.VMEM((rows_eff, half), dtype),  # work
            *sems,
        ]
    if not cube3d_v1_uses_u16(rows):
        r2, r4, r8 = rows_eff // 2, rows_eff // 4, rows_eff // 8
        r8_p = ((r8 + 31) // 32) * 32
        w_tot = half + 3 * LANES
        return [
            pltpu.VMEM((rows, half), dtype),  # s0_recv
            pltpu.VMEM((rows_eff, half), dtype),  # work
            pltpu.VMEM((r2 + r4 + r8_p, w_tot), jnp.uint8),  # wire_send
            pltpu.VMEM((r2 + r4 + r8_p, w_tot), jnp.uint8),  # wire_recv
            pltpu.VMEM((8 * r8_p, w_tot), jnp.uint8),  # wire_ag
            *sems,
        ]
    w_tot_u16 = (half // 2) + 3 * LANES
    return [
        pltpu.VMEM((rows, half), dtype),  # s0_recv
        pltpu.VMEM((rows_eff, half), dtype),  # work
        pltpu.VMEM((7 * rows_eff // 8, w_tot_u16), jnp.uint16),  # wire_send
        pltpu.VMEM((7 * rows_eff // 8, w_tot_u16), jnp.uint16),  # wire_recv
        pltpu.VMEM((rows_eff, w_tot_u16), jnp.uint16),  # wire_ag
        *sems,
    ]


def cube3d_16_run_phase1(
    me: jax.Array,
    x_ref,
    o_ref,
    scratch_refs: list,
    *,
    axis: str,
    dict_ids: bool,
    m2p: tuple[int, ...] | None,
    fp8_dynamic: bool,
    on_after_barrier=None,
    defer_send_waits: bool = False,
    x_in_hbm: bool = False,
) -> list:
    """Execute 16-core 3-strip cyclic 1-hop 3D-hypercube AR from ``x_ref`` to ``o_ref``.

    Shared by both standalone ``small_all_reduce`` and ``fused_ar_residual_norm``
    so there is zero kernel duplication. When ``defer_send_waits=True``, returns
    a list of pending async-copy handles whose ``.wait_send()`` can be overlapped
    behind a downstream VMEM epilogue (e.g. ``FRN_V2``). When ``x_in_hbm=True``,
    stages ``x_ref`` (HBM) into ``o_ref`` (VMEM, untouched until Step 7) overlapped
    behind the 4-peer barrier and drains ``send0`` right after Step 0 (0 B extra VMEM!).
    """
    rows, hidden = int(x_ref.shape[0]), int(x_ref.shape[1])
    rows_eff = cube3d_v1_eff_rows(rows)
    half = hidden // 2
    r2, r4, r8 = rows_eff // 2, rows_eff // 4, rows_eff // 8
    o1, o2, o3 = 0, r2, r2 + r4

    subcore, partner, pchip, nbrs = _cube3d_phys_neighbors(me, m2p)
    bits = (
        pchip & jnp.int32(1),
        (pchip >> jnp.int32(1)) & jnp.int32(1),
        (pchip >> jnp.int32(2)) & jnp.int32(1),
    )

    if x_in_hbm:
        x_hbm_sem = scratch_refs[-1]
        x_hbm_cp = pltpu.make_async_copy(x_ref, o_ref, x_hbm_sem)
        x_hbm_cp.start()
    else:
        x_hbm_cp = None

    # 4-peer barrier (partner, X, Y, Z) using pltpu.get_barrier_semaphore().
    bsem = pltpu.get_barrier_semaphore()
    for p_dev in (partner, nbrs[0], nbrs[1], nbrs[2]):
        pl.semaphore_signal(
            bsem, 1, device_id=peer(p_dev, axis, dict_ids), device_id_type=MESH
        )
    pl.semaphore_wait(bsem, 4)

    if x_hbm_cp is not None:
        x_hbm_cp.wait()
    x_src = o_ref if x_in_hbm else x_ref

    if on_after_barrier is not None:
        on_after_barrier()

    p_partner = peer(partner, axis, dict_ids)
    p_nbrs = tuple(peer(nbrs[d], axis, dict_ids) for d in range(3))

    if not fp8_dynamic:
        s0_recv, rs_recv, work = scratch_refs[0], scratch_refs[1], scratch_refs[2]
        (
            send0, recv0,
            send1, recv1,
            send2, recv2,
            send3, recv3,
            send4, recv4,
            send5, recv5,
            send6, recv6,
            send7, recv7,
        ) = scratch_refs[3:19]
        c_starts, c_widths = _cube3d_split3_cols(half, LANES)
    else:
        s0_recv, work, w_send, w_recv, w_ag = scratch_refs[0:5]
        (
            send0, recv0,
            send1, recv1,
            send2, recv2,
            send3, recv3,
            send4, recv4,
            send5, recv5,
            send6, recv6,
            send7, recv7,
        ) = scratch_refs[5:21]
        use_u16 = cube3d_v1_uses_u16(rows)
        c_starts, c_widths = _cube3d_split3_cols(
            half, (2 * LANES) if use_u16 else LANES
        )

    # Step 0: Intra-chip BF16 Reduce-Scatter across (me, me ^ 1).
    @pl.when(subcore == 0)
    def _s0_0():
        pltpu.make_async_remote_copy(
            x_src.at[:, pl.ds(half, half)],
            s0_recv,
            send0,
            recv0,
            device_id=p_partner,
            device_id_type=MESH,
        ).start()

    @pl.when(subcore == 1)
    def _s0_1():
        pltpu.make_async_remote_copy(
            x_src.at[:, pl.ds(0, half)],
            s0_recv,
            send0,
            recv0,
            device_id=p_partner,
            device_id_type=MESH,
        ).start()

    c0_w = pltpu.make_async_remote_copy(
        x_src.at[:, pl.ds(0, half)],
        s0_recv,
        send0,
        recv0,
        device_id=p_partner,
        device_id_type=MESH,
    )
    c0_w.wait_recv()

    zero_spill = cube3d_zero_spill_enabled()
    c_blk_zs = 512 if (half % 512 == 0) else (256 if (half % 256 == 0) else LANES)

    if zero_spill:
        def _step0_add(x_c0: int):
            for r0 in range(0, rows, 32):
                r_len = min(32, rows - r0)
                r_sl = pl.ds(r0, r_len)
                for c0 in range(0, half, c_blk_zs):
                    c_len = min(c_blk_zs, half - c0)
                    c_sl = pl.ds(c0, c_len)
                    work[r_sl, c_sl] = (
                        x_src[r_sl, pl.ds(x_c0 + c0, c_len)].astype(jnp.float32)
                        + s0_recv[r_sl, c_sl].astype(jnp.float32)
                    ).astype(x_ref.dtype)
            if rows_eff > rows:
                for r0 in range(rows, rows_eff, 32):
                    r_len = min(32, rows_eff - r0)
                    r_sl = pl.ds(r0, r_len)
                    for c0 in range(0, half, c_blk_zs):
                        c_len = min(c_blk_zs, half - c0)
                        work[r_sl, pl.ds(c0, c_len)] = jnp.zeros(
                            (r_len, c_len), dtype=x_ref.dtype
                        )

        @pl.when(subcore == 0)
        def _a0_0_zs():
            _step0_add(0)

        @pl.when(subcore == 1)
        def _a0_1_zs():
            _step0_add(half)
    elif rows_eff == rows:
        @pl.when(subcore == 0)
        def _a0_0():
            work[...] = (
                x_src[:, pl.ds(0, half)].astype(jnp.float32)
                + s0_recv[...].astype(jnp.float32)
            ).astype(x_ref.dtype)

        @pl.when(subcore == 1)
        def _a0_1():
            work[...] = (
                x_src[:, pl.ds(half, half)].astype(jnp.float32)
                + s0_recv[...].astype(jnp.float32)
            ).astype(x_ref.dtype)
    else:
        pad_rem = rows_eff - rows

        @pl.when(subcore == 0)
        def _a0_0():
            work[pl.ds(0, rows), :] = (
                x_src[:, pl.ds(0, half)].astype(jnp.float32)
                + s0_recv[...].astype(jnp.float32)
            ).astype(x_ref.dtype)
            work[pl.ds(rows, pad_rem), :] = jnp.zeros(
                (pad_rem, half), dtype=x_ref.dtype
            )

        @pl.when(subcore == 1)
        def _a0_1():
            work[pl.ds(0, rows), :] = (
                x_src[:, pl.ds(half, half)].astype(jnp.float32)
                + s0_recv[...].astype(jnp.float32)
            ).astype(x_ref.dtype)
            work[pl.ds(rows, pad_rem), :] = jnp.zeros(
                (pad_rem, half), dtype=x_ref.dtype
            )

    d0s, d1s, d2s = (0, 1, 2), (1, 2, 0), (2, 0, 1)
    k1 = [bits[d0s[h]] * r2 for h in range(3)]
    s1 = [(1 - bits[d0s[h]]) * r2 for h in range(3)]
    k2 = [k1[h] + bits[d1s[h]] * r4 for h in range(3)]
    s2 = [k1[h] + (1 - bits[d1s[h]]) * r4 for h in range(3)]
    k3 = [k2[h] + bits[d2s[h]] * r8 for h in range(3)]
    s3 = [k2[h] + (1 - bits[d2s[h]]) * r8 for h in range(3)]

    if x_in_hbm:
        # Drain intra-chip send0 out of o_ref immediately so o_ref is 100% free
        # before Step 7 writes final outputs (0 WAR hazard, 0 extra VMEM).
        c0_w.wait_send()
        deferred_sends: list = []
    else:
        deferred_sends = [c0_w]

    if not fp8_dynamic:
        def _rs_bf16(s_rows, k_rows, rlen, r_off, axes, s_sem, r_sem):
            cps = []
            for h in range(3):
                c_sl = pl.ds(c_starts[h], c_widths[h])
                cp = pltpu.make_async_remote_copy(
                    work.at[pl.ds(s_rows[h], rlen), c_sl],
                    rs_recv.at[pl.ds(r_off, rlen), c_sl],
                    s_sem.at[h],
                    r_sem.at[h],
                    device_id=p_nbrs[axes[h]],
                    device_id_type=MESH,
                )
                cp.start()
                cps.append(cp)
            for h in range(3):
                cps[h].wait_recv()
                if zero_spill:
                    cw = c_widths[h]
                    cs0 = c_starts[h]
                    for ri in range(0, rlen, 32):
                        rl = min(32, rlen - ri)
                        r_dst = pl.ds(k_rows[h] + ri, rl)
                        r_src = pl.ds(r_off + ri, rl)
                        for c0 in range(0, cw, 512):
                            cl = min(512, cw - c0)
                            c_sl_t = pl.ds(cs0 + c0, cl)
                            work[r_dst, c_sl_t] = (
                                work[r_dst, c_sl_t].astype(jnp.float32)
                                + rs_recv[r_src, c_sl_t].astype(jnp.float32)
                            ).astype(x_ref.dtype)
                else:
                    c_sl = pl.ds(c_starts[h], c_widths[h])
                    r_sl = pl.ds(k_rows[h], rlen)
                    work[r_sl, c_sl] = (
                        work[r_sl, c_sl].astype(jnp.float32)
                        + rs_recv[pl.ds(r_off, rlen), c_sl].astype(jnp.float32)
                    ).astype(x_ref.dtype)
            return cps

        c1s = _rs_bf16(s1, k1, r2, o1, d0s, send1, recv1)
        c2s = _rs_bf16(s2, k2, r4, o2, d1s, send2, recv2)
        c3s = _rs_bf16(s3, k3, r8, o3, d2s, send3, recv3)
        # Must drain RS sends before AG overwrites non-owned rows of `work`.
        for h in range(3):
            c1s[h].wait_send()
            c2s[h].wait_send()
            c3s[h].wait_send()

        def _ag_bf16(k_rows, rlen, axes, s_sem, r_sem):
            cps = []
            for h in range(3):
                c_sl = pl.ds(c_starts[h], c_widths[h])
                cp = pltpu.make_async_remote_copy(
                    work.at[pl.ds(k_rows[h], rlen), c_sl],
                    work.at[pl.ds(k_rows[h], rlen), c_sl],
                    s_sem.at[h],
                    r_sem.at[h],
                    device_id=p_nbrs[axes[h]],
                    device_id_type=MESH,
                )
                cp.start()
                cps.append(cp)
            for h in range(3):
                cps[h].wait_recv()
            return cps

        c4s = _ag_bf16(k3, r8, d2s, send4, recv4)
        c5s = _ag_bf16(k2, r4, d1s, send5, recv5)
        c6s = _ag_bf16(k1, r2, d0s, send6, recv6)
        deferred_sends.extend(c4s + c5s + c6s)
    else:
        from vllm_torchtpu.kernels import fp8_wire

        use_u16 = cube3d_v1_uses_u16(rows)
        r8_p = r8 if use_u16 else ((r8 + 31) // 32) * 32
        wire_padded = (not use_u16) and (r8_p != r8)
        r_blk = 32 if not use_u16 else math.gcd(r8, 32)
        if not use_u16:
            w_starts = (
                0,
                c_widths[0] + LANES,
                c_widths[0] + c_widths[1] + 2 * LANES,
            )
            w_widths = tuple(w + LANES for w in c_widths)
        else:
            pw = tuple(w // 2 for w in c_widths)
            w_starts = (
                0,
                pw[0] + LANES,
                pw[0] + pw[1] + 2 * LANES,
            )
            w_widths = tuple(p + LANES for p in pw)

        def _quant_pack(src_work, src_r, dst_w, dst_r, rlen, h: int):
            c_sl = pl.ds(c_starts[h], c_widths[h])
            w0, cw = w_starts[h], c_widths[h]
            cs0 = c_starts[h]
            r_full = (rlen // r_blk) * r_blk
            if zero_spill and (not use_u16):
                def _qpack_rows(sr_off, dr_off, n_valid: int):
                    amax_128 = jnp.zeros((r_blk, LANES), dtype=jnp.float32)
                    for c0 in range(0, cw, 512):
                        ct = min(512, cw - c0)
                        if n_valid == r_blk:
                            xf = src_work[
                                pl.ds(sr_off, r_blk), pl.ds(cs0 + c0, ct)
                            ].astype(jnp.float32)
                        else:
                            xt = src_work[
                                pl.ds(sr_off, n_valid), pl.ds(cs0 + c0, ct)
                            ].astype(jnp.float32)
                            xf = jnp.concatenate(
                                [xt, jnp.zeros((r_blk - n_valid, ct), dtype=jnp.float32)],
                                axis=0,
                            )
                        ax = jnp.where(jnp.isfinite(xf), jnp.abs(xf), 0.0)
                        for sub in range(0, ct, LANES):
                            amax_128 = jnp.maximum(amax_128, ax[:, sub : sub + LANES])
                    amax = jnp.max(amax_128, axis=-1, keepdims=True)
                    amax_u32 = lax.bitcast_convert_type(amax, jnp.uint32)
                    exp_amax = (
                        (amax_u32 >> jnp.uint32(23)) & jnp.uint32(0xFF)
                    ).astype(jnp.int32)
                    e_scale = jnp.where(
                        amax > 0.0, jnp.clip(exp_amax - 7, 1, 253), 127
                    )
                    inv_scale = lax.bitcast_convert_type(
                        ((254 - e_scale).astype(jnp.uint32)) << jnp.uint32(23),
                        jnp.float32,
                    )
                    dst_w[pl.ds(dr_off, r_blk), pl.ds(w0 + cw, LANES)] = (
                        jnp.broadcast_to(e_scale, (r_blk, LANES)).astype(jnp.uint8)
                    )
                    for c0 in range(0, cw, 512):
                        ct = min(512, cw - c0)
                        if n_valid == r_blk:
                            xf = src_work[
                                pl.ds(sr_off, r_blk), pl.ds(cs0 + c0, ct)
                            ].astype(jnp.float32)
                        else:
                            xt = src_work[
                                pl.ds(sr_off, n_valid), pl.ds(cs0 + c0, ct)
                            ].astype(jnp.float32)
                            xf = jnp.concatenate(
                                [xt, jnp.zeros((r_blk - n_valid, ct), dtype=jnp.float32)],
                                axis=0,
                            )
                        dst_w[pl.ds(dr_off, r_blk), pl.ds(w0 + c0, ct)] = (
                            lax.bitcast_convert_type(
                                fp8_wire.quantize(xf, inv_scale), jnp.uint8
                            )
                        )

                for ri in range(0, r_full, r_blk):
                    _qpack_rows(src_r + ri, dst_r + ri, r_blk)
                if rlen > r_full:
                    _qpack_rows(src_r + r_full, dst_r + r_full, rlen - r_full)
                return

            for ri in range(0, r_full, r_blk):
                acc = src_work[pl.ds(src_r + ri, r_blk), c_sl].astype(jnp.float32)
                q_u8, e_u8 = fp8_wire.e8m0_quantize_rows(acc, lane_align=LANES)
                if not use_u16:
                    dst_w[pl.ds(dst_r + ri, r_blk), pl.ds(w0, cw)] = q_u8
                    dst_w[pl.ds(dst_r + ri, r_blk), pl.ds(w0 + cw, LANES)] = e_u8
                else:
                    n_pairs = cw // (2 * LANES)
                    for t in range(n_pairs):
                        lo = q_u8[:, pl.ds(2 * t * LANES, LANES)].astype(jnp.uint16)
                        hi = q_u8[:, pl.ds((2 * t + 1) * LANES, LANES)].astype(
                            jnp.uint16
                        )
                        dst_w[
                            pl.ds(dst_r + ri, r_blk), pl.ds(w0 + t * LANES, LANES)
                        ] = lax.bitwise_or(lo, lax.shift_left(hi, jnp.uint16(8)))
                    dst_w[pl.ds(dst_r + ri, r_blk), pl.ds(w0 + (cw // 2), LANES)] = (
                        e_u8.astype(jnp.uint16)
                    )
            if (not use_u16) and (rlen > r_full):
                rem = rlen - r_full
                acc_tail = src_work[pl.ds(src_r + r_full, rem), c_sl].astype(
                    jnp.float32
                )
                acc_pad = jnp.concatenate(
                    [acc_tail, jnp.zeros((r_blk - rem, cw), dtype=jnp.float32)], axis=0
                )
                q_u8, e_u8 = fp8_wire.e8m0_quantize_rows(acc_pad, lane_align=LANES)
                dst_w[pl.ds(dst_r + r_full, r_blk), pl.ds(w0, cw)] = q_u8
                dst_w[pl.ds(dst_r + r_full, r_blk), pl.ds(w0 + cw, LANES)] = e_u8

        def _dequant_unpack(src_w, src_r, rlen, h: int, *, add_to_work_r=None, dst_work_r=None):
            c_sl = pl.ds(c_starts[h], c_widths[h])
            w0, cw = w_starts[h], c_widths[h]
            cs0 = c_starts[h]
            r_full = (rlen // r_blk) * r_blk
            if zero_spill and (not use_u16):
                use_cat = fp8_wire.e8m0_concat_dequant_enabled()

                def _dq_rows(sr_off, wr_off, n_valid: int):
                    e_u8 = src_w[pl.ds(sr_off, r_blk), pl.ds(w0 + cw, LANES)]
                    e_u16 = e_u8.astype(jnp.uint16)
                    sc_128 = lax.bitcast_convert_type(
                        lax.shift_left(e_u16, jnp.uint16(7)), jnp.bfloat16
                    ).astype(jnp.float32)
                    sc_1 = None if use_cat else jnp.max(sc_128, axis=-1, keepdims=True)
                    r_w = pl.ds(wr_off, n_valid)
                    for c0 in range(0, cw, 512):
                        ct = min(512, cw - c0)
                        if use_cat:
                            n_ch = ct // LANES
                            sc_c = (
                                jnp.concatenate([sc_128] * n_ch, axis=1)
                                if n_ch > 1
                                else sc_128
                            )
                        else:
                            sc_c = sc_1
                        q_fp8 = lax.bitcast_convert_type(
                            src_w[pl.ds(sr_off, r_blk), pl.ds(w0 + c0, ct)],
                            fp8_wire.FP8,
                        )
                        dq = q_fp8.astype(jnp.float32) * sc_c
                        if n_valid < r_blk:
                            dq = dq[:n_valid, :]
                        c_t = pl.ds(cs0 + c0, ct)
                        if add_to_work_r is not None:
                            work[r_w, c_t] = (
                                work[r_w, c_t].astype(jnp.float32) + dq
                            ).astype(x_ref.dtype)
                        else:
                            work[r_w, c_t] = dq.astype(x_ref.dtype)

                base_w = add_to_work_r if add_to_work_r is not None else dst_work_r
                for ri in range(0, r_full, r_blk):
                    _dq_rows(src_r + ri, base_w + ri, r_blk)
                if rlen > r_full:
                    _dq_rows(src_r + r_full, base_w + r_full, rlen - r_full)
                return

            for ri in range(0, r_full, r_blk):
                if not use_u16:
                    dq = fp8_wire.e8m0_dequantize_rows(
                        src_w[pl.ds(src_r + ri, r_blk), pl.ds(w0, cw)],
                        src_w[pl.ds(src_r + ri, r_blk), pl.ds(w0 + cw, LANES)],
                        out_dtype=jnp.float32 if add_to_work_r is not None else x_ref.dtype,
                    )
                    if add_to_work_r is not None:
                        r_sl = pl.ds(add_to_work_r + ri, r_blk)
                        work[r_sl, c_sl] = (
                            work[r_sl, c_sl].astype(jnp.float32) + dq
                        ).astype(x_ref.dtype)
                    else:
                        work[pl.ds(dst_work_r + ri, r_blk), c_sl] = dq
                else:
                    eu = src_w[pl.ds(src_r + ri, r_blk), pl.ds(w0 + (cw // 2), LANES)]
                    sc_bf = lax.bitcast_convert_type(
                        lax.shift_left(eu, jnp.uint16(7)), jnp.bfloat16
                    )
                    sc = jnp.max(sc_bf.astype(jnp.float32), axis=-1, keepdims=True)
                    n_pairs = cw // (2 * LANES)
                    c0 = c_starts[h]
                    for t in range(n_pairs):
                        pk = src_w[
                            pl.ds(src_r + ri, r_blk), pl.ds(w0 + t * LANES, LANES)
                        ]
                        q0_u8 = (pk & jnp.uint16(0xFF)).astype(jnp.uint8)
                        q1_u8 = lax.shift_right_logical(pk, jnp.uint16(8)).astype(
                            jnp.uint8
                        )
                        dq0 = (
                            lax.bitcast_convert_type(q0_u8, fp8_wire.FP8).astype(
                                jnp.float32
                            )
                            * sc
                        )
                        dq1 = (
                            lax.bitcast_convert_type(q1_u8, fp8_wire.FP8).astype(
                                jnp.float32
                            )
                            * sc
                        )
                        c_lo = pl.ds(c0 + 2 * t * LANES, LANES)
                        c_hi = pl.ds(c0 + (2 * t + 1) * LANES, LANES)
                        if add_to_work_r is not None:
                            r_sl = pl.ds(add_to_work_r + ri, r_blk)
                            work[r_sl, c_lo] = (
                                work[r_sl, c_lo].astype(jnp.float32) + dq0
                            ).astype(x_ref.dtype)
                            work[r_sl, c_hi] = (
                                work[r_sl, c_hi].astype(jnp.float32) + dq1
                            ).astype(x_ref.dtype)
                        else:
                            r_sl = pl.ds(dst_work_r + ri, r_blk)
                            work[r_sl, c_lo] = dq0.astype(x_ref.dtype)
                            work[r_sl, c_hi] = dq1.astype(x_ref.dtype)
            if (not use_u16) and (rlen > r_full):
                rem = rlen - r_full
                dq_pad = fp8_wire.e8m0_dequantize_rows(
                    src_w[pl.ds(src_r + r_full, r_blk), pl.ds(w0, cw)],
                    src_w[pl.ds(src_r + r_full, r_blk), pl.ds(w0 + cw, LANES)],
                    out_dtype=jnp.float32 if add_to_work_r is not None else x_ref.dtype,
                )
                dq_tail = dq_pad[:rem, :]
                if add_to_work_r is not None:
                    r_sl = pl.ds(add_to_work_r + r_full, rem)
                    work[r_sl, c_sl] = (
                        work[r_sl, c_sl].astype(jnp.float32) + dq_tail
                    ).astype(x_ref.dtype)
                else:
                    work[pl.ds(dst_work_r + r_full, rem), c_sl] = dq_tail

        def _rs_fp8(s_rows, k_rows, rlen, r_off, axes, s_sem, r_sem, *, wire_rlen=None):
            wlen = rlen if wire_rlen is None else wire_rlen
            cps = []
            for h in range(3):
                _quant_pack(work, s_rows[h], w_send, r_off, rlen, h)
                w_sl = pl.ds(w_starts[h], w_widths[h])
                cp = pltpu.make_async_remote_copy(
                    w_send.at[pl.ds(r_off, wlen), w_sl],
                    w_recv.at[pl.ds(r_off, wlen), w_sl],
                    s_sem.at[h],
                    r_sem.at[h],
                    device_id=p_nbrs[axes[h]],
                    device_id_type=MESH,
                )
                cp.start()
                cps.append(cp)
            for h in range(3):
                cps[h].wait_recv()
                _dequant_unpack(w_recv, r_off, rlen, h, add_to_work_r=k_rows[h])
            return cps

        c1s = _rs_fp8(s1, k1, r2, o1, d0s, send1, recv1)
        c2s = _rs_fp8(s2, k2, r4, o2, d1s, send2, recv2)
        c3s = _rs_fp8(s3, k3, r8, o3, d2s, send3, recv3, wire_rlen=r8_p)

        def _ag_fp8(k_rows, rlen, axes, s_sem, r_sem):
            cps = []
            for h in range(3):
                w_sl = pl.ds(w_starts[h], w_widths[h])
                cp = pltpu.make_async_remote_copy(
                    w_ag.at[pl.ds(k_rows[h], rlen), w_sl],
                    w_ag.at[pl.ds(k_rows[h], rlen), w_sl],
                    s_sem.at[h],
                    r_sem.at[h],
                    device_id=p_nbrs[axes[h]],
                    device_id_type=MESH,
                )
                cp.start()
                cps.append(cp)
            for h in range(3):
                cps[h].wait_recv()
            return cps

        if wire_padded:
            r4_p, r2_p = 2 * r8_p, 4 * r8_p
            k1_ag = [bits[d0s[h]] * r2_p for h in range(3)]
            k2_ag = [k1_ag[h] + bits[d1s[h]] * r4_p for h in range(3)]
            k3_ag = [k2_ag[h] + bits[d2s[h]] * r8_p for h in range(3)]
            for h in range(3):
                _quant_pack(work, k3[h], w_ag, k3_ag[h], r8, h)
            c4s = _ag_fp8(k3_ag, r8_p, d2s, send4, recv4)
            c5s = _ag_fp8(k2_ag, r4_p, d1s, send5, recv5)
            c6s = _ag_fp8(k1_ag, r2_p, d0s, send6, recv6)
            deferred_sends.extend(c1s + c2s + c3s + c4s + c5s + c6s)
            for h in range(3):
                for ch in range(8):
                    _dequant_unpack(w_ag, ch * r8_p, r8, h, dst_work_r=ch * r8)
        else:
            # Quantize owned r8 rows ONCE into w_ag -> zero requant across all 3 AG hops!
            for h in range(3):
                _quant_pack(work, k3[h], w_ag, k3[h], r8, h)
            c4s = _ag_fp8(k3, r8, d2s, send4, recv4)
            c5s = _ag_fp8(k2, r4, d1s, send5, recv5)
            c6s = _ag_fp8(k1, r2, d0s, send6, recv6)
            deferred_sends.extend(c1s + c2s + c3s + c4s + c5s + c6s)
            for h in range(3):
                _dequant_unpack(w_ag, 0, rows_eff, h, dst_work_r=0)

    # Step 7: Intra-chip BF16 All-Gather into o_ref.
    work_out = work if rows_eff == rows else work.at[pl.ds(0, rows), :]

    if zero_spill:
        def _step7_copy(dst_c0: int):
            # Issue intra-chip D2D remote write FIRST so it overlaps the tiled local copy!
            pltpu.make_async_remote_copy(
                work_out,
                o_ref.at[:, pl.ds(dst_c0, half)],
                send7,
                recv7,
                device_id=p_partner,
                device_id_type=MESH,
            ).start()
            c_blk_s7 = 1024 if (half % 1024 == 0) else c_blk_zs
            for r0 in range(0, rows, 32):
                r_len = min(32, rows - r0)
                r_sl = pl.ds(r0, r_len)
                for c0 in range(0, half, c_blk_s7):
                    c_len = min(c_blk_s7, half - c0)
                    o_ref[r_sl, pl.ds(dst_c0 + c0, c_len)] = work_out[
                        r_sl, pl.ds(c0, c_len)
                    ]

        @pl.when(subcore == 0)
        def _s7_0_zs():
            _step7_copy(0)

        @pl.when(subcore == 1)
        def _s7_1_zs():
            _step7_copy(half)
    else:
        @pl.when(subcore == 0)
        def _s7_0():
            o_ref[:, pl.ds(0, half)] = work_out[...]
            pltpu.make_async_remote_copy(
                work_out,
                o_ref.at[:, pl.ds(0, half)],
                send7,
                recv7,
                device_id=p_partner,
                device_id_type=MESH,
            ).start()

        @pl.when(subcore == 1)
        def _s7_1():
            o_ref[:, pl.ds(half, half)] = work_out[...]
            pltpu.make_async_remote_copy(
                work_out,
                o_ref.at[:, pl.ds(half, half)],
                send7,
                recv7,
                device_id=p_partner,
                device_id_type=MESH,
            ).start()

    c7_w = pltpu.make_async_remote_copy(
        work_out,
        o_ref.at[:, pl.ds(0, half)],
        send7,
        recv7,
        device_id=p_partner,
        device_id_type=MESH,
    )
    c7_w.wait_recv()
    deferred_sends.append(c7_w)

    if defer_send_waits:
        return deferred_sends
    for cp in deferred_sends:
        cp.wait_send()
    return []


def cube3d_16_run_phase1_v3(
    me: jax.Array,
    x_ref,
    o_ref,
    scratch_refs: list,
    *,
    axis: str,
    dict_ids: bool,
    m2p: tuple[int, ...] | None,
    on_after_barrier=None,
    defer_send_waits: bool = False,
    x_in_hbm: bool = False,
    return_s7_waiter: bool = False,
):
    """Zero-spill, zero-copy Cube3D V3 Phase 1 (native u8 E8M0).

    Implements all four V3 breakthroughs with strict zero-spill VREG hygiene
    (``maxV <= 16V, gt32 = 0, bf8 = 0, sub16 = 0``):
      1. 2-half overlapped Step 0 D2D (``[0:r2]`` & ``[r2:rows]``) + early ``c1s``
         launch for ``s1[h] == 0`` strips while the bottom half is still in flight.
      2. Unpadded ``w_ag`` (``rows_eff`` rows): when ``r8 % 32 != 0``, executes
         ``c4s`` in native BF16 on ``work`` (0 pre-quant, causally race-free after
         ``c3s``), then quantizes contiguous ``r4`` (``% 32 == 0``) ONCE into
         ``w_ag`` for ``c5s``/``c6s``.
      3. Zero-copy direct ``w_ag -> o_ref[:, own_half]`` dequant, overlapping the
         local ``k1`` (50%) dequant behind ``c6s`` ICI flight (0 ``work`` write,
         0 local ``work -> o_ref`` copy).
      4. 64-row chunk-pipelined Step 7 intra-chip D2D overlapped with downstream
         ``FRN_V2`` when ``return_s7_waiter=True``.
    """
    from vllm_torchtpu.kernels import fp8_wire

    rows, hidden = int(x_ref.shape[0]), int(x_ref.shape[1])
    rows_eff = cube3d_v1_eff_rows(rows)
    half = hidden // 2
    r2, r4, r8 = rows_eff // 2, rows_eff // 4, rows_eff // 8
    r8_p = ((r8 + 31) // 32) * 32
    bf16_c4 = (r8 % 32) != 0
    o1, o2, o3 = 0, r2, r2 + r4
    top_len = r2
    bot_len = rows - r2
    n_s7 = rows // 64
    r_blk = 32

    subcore, partner, pchip, nbrs = _cube3d_phys_neighbors(me, m2p)
    bits = (
        pchip & jnp.int32(1),
        (pchip >> jnp.int32(1)) & jnp.int32(1),
        (pchip >> jnp.int32(2)) & jnp.int32(1),
    )

    s0_recv, work, w_send, w_recv, w_ag = scratch_refs[0:5]
    (
        send0, recv0,
        send1, recv1,
        send2, recv2,
        send3, recv3,
        send4, recv4,
        send5, recv5,
        send6, recv6,
        send7, recv7,
    ) = scratch_refs[5:21]

    if x_in_hbm:
        x_hbm_sem = scratch_refs[21]
        x_top_cp = pltpu.make_async_copy(
            x_ref.at[pl.ds(0, top_len), :],
            o_ref.at[pl.ds(0, top_len), :],
            x_hbm_sem.at[0],
        )
        x_bot_cp = pltpu.make_async_copy(
            x_ref.at[pl.ds(top_len, bot_len), :],
            o_ref.at[pl.ds(top_len, bot_len), :],
            x_hbm_sem.at[1],
        )
        x_top_cp.start()
        x_bot_cp.start()
    else:
        x_top_cp = x_bot_cp = None

    # 4-peer barrier (partner, X, Y, Z) using pltpu.get_barrier_semaphore().
    bsem = pltpu.get_barrier_semaphore()
    for p_dev in (partner, nbrs[0], nbrs[1], nbrs[2]):
        pl.semaphore_signal(
            bsem, 1, device_id=peer(p_dev, axis, dict_ids), device_id_type=MESH
        )
    pl.semaphore_wait(bsem, 4)

    if on_after_barrier is not None:
        on_after_barrier()

    x_src = o_ref if x_in_hbm else x_ref
    p_partner = peer(partner, axis, dict_ids)
    p_nbrs = tuple(peer(nbrs[d], axis, dict_ids) for d in range(3))

    c_starts, c_widths = _cube3d_split3_cols(half, LANES)
    w_starts = (
        0,
        c_widths[0] + LANES,
        c_widths[0] + c_widths[1] + 2 * LANES,
    )
    w_widths = tuple(w + LANES for w in c_widths)
    c_blk_zs = 512 if (half % 512 == 0) else (256 if (half % 256 == 0) else LANES)
    use_cat = fp8_wire.e8m0_concat_dequant_enabled()

    d0s, d1s, d2s = (0, 1, 2), (1, 2, 0), (2, 0, 1)
    k1 = [bits[d0s[h]] * r2 for h in range(3)]
    k2 = [k1[h] + bits[d1s[h]] * r4 for h in range(3)]
    s2 = [k1[h] + (1 - bits[d1s[h]]) * r4 for h in range(3)]
    k3 = [k2[h] + bits[d2s[h]] * r8 for h in range(3)]
    s3 = [k2[h] + (1 - bits[d2s[h]]) * r8 for h in range(3)]

    def _quant_pack(src_work, src_r, dst_w, dst_r, rlen: int, h: int):
        w0, cw = w_starts[h], c_widths[h]
        cs0 = c_starts[h]
        r_full = (rlen // r_blk) * r_blk

        def _qpack_rows(sr_off, dr_off, n_valid: int):
            amax_128 = jnp.zeros((r_blk, LANES), dtype=jnp.float32)
            for c0 in range(0, cw, 512):
                ct = min(512, cw - c0)
                if n_valid == r_blk:
                    xf = src_work[
                        pl.ds(sr_off, r_blk), pl.ds(cs0 + c0, ct)
                    ].astype(jnp.float32)
                else:
                    xt = src_work[
                        pl.ds(sr_off, n_valid), pl.ds(cs0 + c0, ct)
                    ].astype(jnp.float32)
                    xf = jnp.concatenate(
                        [xt, jnp.zeros((r_blk - n_valid, ct), dtype=jnp.float32)],
                        axis=0,
                    )
                ax = jnp.where(jnp.isfinite(xf), jnp.abs(xf), 0.0)
                for sub in range(0, ct, LANES):
                    amax_128 = jnp.maximum(amax_128, ax[:, sub : sub + LANES])
            amax = jnp.max(amax_128, axis=-1, keepdims=True)
            amax_u32 = lax.bitcast_convert_type(amax, jnp.uint32)
            exp_amax = (
                (amax_u32 >> jnp.uint32(23)) & jnp.uint32(0xFF)
            ).astype(jnp.int32)
            e_scale = jnp.where(
                amax > 0.0, jnp.clip(exp_amax - 7, 1, 253), 127
            )
            inv_scale = lax.bitcast_convert_type(
                ((254 - e_scale).astype(jnp.uint32)) << jnp.uint32(23),
                jnp.float32,
            )
            dst_w[pl.ds(dr_off, r_blk), pl.ds(w0 + cw, LANES)] = (
                jnp.broadcast_to(e_scale, (r_blk, LANES)).astype(jnp.uint8)
            )
            for c0 in range(0, cw, 512):
                ct = min(512, cw - c0)
                if n_valid == r_blk:
                    xf = src_work[
                        pl.ds(sr_off, r_blk), pl.ds(cs0 + c0, ct)
                    ].astype(jnp.float32)
                else:
                    xt = src_work[
                        pl.ds(sr_off, n_valid), pl.ds(cs0 + c0, ct)
                    ].astype(jnp.float32)
                    xf = jnp.concatenate(
                        [xt, jnp.zeros((r_blk - n_valid, ct), dtype=jnp.float32)],
                        axis=0,
                    )
                dst_w[pl.ds(dr_off, r_blk), pl.ds(w0 + c0, ct)] = (
                    lax.bitcast_convert_type(
                        fp8_wire.quantize(xf, inv_scale), jnp.uint8
                    )
                )

        for ri in range(0, r_full, r_blk):
            _qpack_rows(src_r + ri, dst_r + ri, r_blk)
        if rlen > r_full:
            _qpack_rows(src_r + r_full, dst_r + r_full, rlen - r_full)

    def _dequant_to_ref(
        src_w, src_r, dst_ref, dst_r, dst_c_base, rlen: int, h: int, *, add: bool = False
    ):
        w0, cw = w_starts[h], c_widths[h]
        cs0 = c_starts[h]
        r_full = (rlen // r_blk) * r_blk

        def _dq_rows(sr_off, dr_off, n_valid: int):
            e_u8 = src_w[pl.ds(sr_off, r_blk), pl.ds(w0 + cw, LANES)]
            e_u16 = e_u8.astype(jnp.uint16)
            sc_128 = lax.bitcast_convert_type(
                lax.shift_left(e_u16, jnp.uint16(7)), jnp.bfloat16
            ).astype(jnp.float32)
            sc_1 = None if use_cat else jnp.max(sc_128, axis=-1, keepdims=True)
            r_w = pl.ds(dr_off, n_valid)
            for c0 in range(0, cw, 512):
                ct = min(512, cw - c0)
                if use_cat:
                    n_ch = ct // LANES
                    sc_c = (
                        jnp.concatenate([sc_128] * n_ch, axis=1)
                        if n_ch > 1
                        else sc_128
                    )
                else:
                    sc_c = sc_1
                q_fp8 = lax.bitcast_convert_type(
                    src_w[pl.ds(sr_off, r_blk), pl.ds(w0 + c0, ct)],
                    fp8_wire.FP8,
                )
                dq = q_fp8.astype(jnp.float32) * sc_c
                if n_valid < r_blk:
                    dq = dq[:n_valid, :]
                c_off = dst_c_base + cs0 + c0
                c_t = (
                    pl.ds(c_off, ct)
                    if isinstance(c_off, int)
                    else pl.ds(pl.multiple_of(c_off, LANES), ct)
                )
                if add:
                    dst_ref[r_w, c_t] = (
                        dst_ref[r_w, c_t].astype(jnp.float32) + dq
                    ).astype(x_ref.dtype)
                else:
                    dst_ref[r_w, c_t] = dq.astype(x_ref.dtype)

        for ri in range(0, r_full, r_blk):
            _dq_rows(src_r + ri, dst_r + ri, r_blk)
        if rlen > r_full:
            _dq_rows(src_r + r_full, dst_r + r_full, rlen - r_full)

    def _step0_add_range(r_start: int, r_end: int, x_c0: int):
        for r0 in range(r_start, r_end, 32):
            r_len = min(32, r_end - r0)
            r_sl = pl.ds(r0, r_len)
            for c0 in range(0, half, c_blk_zs):
                c_len = min(c_blk_zs, half - c0)
                c_sl = pl.ds(c0, c_len)
                work[r_sl, c_sl] = (
                    x_src[r_sl, pl.ds(x_c0 + c0, c_len)].astype(jnp.float32)
                    + s0_recv[r_sl, c_sl].astype(jnp.float32)
                ).astype(x_ref.dtype)

    # Step 0 (2-half overlapped D2D) + early c1s launch on top half [0:r2].
    r_top = pl.ds(0, top_len)
    r_bot = pl.ds(top_len, bot_len)

    if x_top_cp is not None:
        x_top_cp.wait()

    @pl.when(subcore == 0)
    def _s0_top_0():
        pltpu.make_async_remote_copy(
            x_src.at[r_top, pl.ds(half, half)],
            s0_recv.at[r_top, :],
            send0.at[0],
            recv0.at[0],
            device_id=p_partner,
            device_id_type=MESH,
        ).start()

    @pl.when(subcore == 1)
    def _s0_top_1():
        pltpu.make_async_remote_copy(
            x_src.at[r_top, pl.ds(0, half)],
            s0_recv.at[r_top, :],
            send0.at[0],
            recv0.at[0],
            device_id=p_partner,
            device_id_type=MESH,
        ).start()

    if x_bot_cp is not None:
        x_bot_cp.wait()

    @pl.when(subcore == 0)
    def _s0_bot_0():
        pltpu.make_async_remote_copy(
            x_src.at[r_bot, pl.ds(half, half)],
            s0_recv.at[r_bot, :],
            send0.at[1],
            recv0.at[1],
            device_id=p_partner,
            device_id_type=MESH,
        ).start()

    @pl.when(subcore == 1)
    def _s0_bot_1():
        pltpu.make_async_remote_copy(
            x_src.at[r_bot, pl.ds(0, half)],
            s0_recv.at[r_bot, :],
            send0.at[1],
            recv0.at[1],
            device_id=p_partner,
            device_id_type=MESH,
        ).start()

    c0_top_w = pltpu.make_async_remote_copy(
        x_src.at[r_top, pl.ds(0, half)],
        s0_recv.at[r_top, :],
        send0.at[0],
        recv0.at[0],
        device_id=p_partner,
        device_id_type=MESH,
    )
    c0_bot_w = pltpu.make_async_remote_copy(
        x_src.at[r_bot, pl.ds(0, half)],
        s0_recv.at[r_bot, :],
        send0.at[1],
        recv0.at[1],
        device_id=p_partner,
        device_id_type=MESH,
    )

    # Top half [0:r2] arrives -> add + IMMEDIATELY launch early c1s where s1[h]==0!
    c0_top_w.wait_recv()

    @pl.when(subcore == 0)
    def _a0_top_0():
        _step0_add_range(0, top_len, 0)

    @pl.when(subcore == 1)
    def _a0_top_1():
        _step0_add_range(0, top_len, half)

    c1s = []
    for h in range(3):
        w_sl = pl.ds(w_starts[h], w_widths[h])
        cp1 = pltpu.make_async_remote_copy(
            w_send.at[pl.ds(o1, r2), w_sl],
            w_recv.at[pl.ds(o1, r2), w_sl],
            send1.at[h],
            recv1.at[h],
            device_id=p_nbrs[d0s[h]],
            device_id_type=MESH,
        )
        c1s.append(cp1)

        @pl.when(bits[d0s[h]] == 1)
        def _c1_early(h=h, cp1=cp1):
            _quant_pack(work, 0, w_send, o1, r2, h)
            cp1.start()

    # Bottom half [r2:rows] arrives -> add + zero pad tail + launch remaining c1s!
    c0_bot_w.wait_recv()

    @pl.when(subcore == 0)
    def _a0_bot_0():
        _step0_add_range(top_len, rows, 0)

    @pl.when(subcore == 1)
    def _a0_bot_1():
        _step0_add_range(top_len, rows, half)

    if rows_eff > rows:
        for r0 in range(rows, rows_eff, 32):
            r_len = min(32, rows_eff - r0)
            r_sl = pl.ds(r0, r_len)
            for c0 in range(0, half, c_blk_zs):
                c_len = min(c_blk_zs, half - c0)
                work[r_sl, pl.ds(c0, c_len)] = jnp.zeros(
                    (r_len, c_len), dtype=x_ref.dtype
                )

    for h in range(3):
        @pl.when(bits[d0s[h]] == 0)
        def _c1_late(h=h, cp1=c1s[h]):
            _quant_pack(work, r2, w_send, o1, r2, h)
            cp1.start()

    for h in range(3):
        c1s[h].wait_recv()
        _dequant_to_ref(w_recv, o1, work, k1[h], 0, r2, h, add=True)

    def _rs_fp8(s_rows, k_rows, rlen: int, r_off: int, axes, s_sem, r_sem, *, wire_rlen: int | None = None):
        wlen = rlen if wire_rlen is None else wire_rlen
        cps = []
        for h in range(3):
            _quant_pack(work, s_rows[h], w_send, r_off, rlen, h)
            w_sl = pl.ds(w_starts[h], w_widths[h])
            cp = pltpu.make_async_remote_copy(
                w_send.at[pl.ds(r_off, wlen), w_sl],
                w_recv.at[pl.ds(r_off, wlen), w_sl],
                s_sem.at[h],
                r_sem.at[h],
                device_id=p_nbrs[axes[h]],
                device_id_type=MESH,
            )
            cp.start()
            cps.append(cp)
        for h in range(3):
            cps[h].wait_recv()
            _dequant_to_ref(w_recv, r_off, work, k_rows[h], 0, rlen, h, add=True)
        return cps

    c2s = _rs_fp8(s2, k2, r4, o2, d1s, send2, recv2)
    c3s = _rs_fp8(s3, k3, r8, o3, d2s, send3, recv3, wire_rlen=r8_p)

    def _ag_fp8(k_rows, rlen: int, axes, s_sem, r_sem, *, wait_recv: bool = True):
        cps = []
        for h in range(3):
            w_sl = pl.ds(w_starts[h], w_widths[h])
            cp = pltpu.make_async_remote_copy(
                w_ag.at[pl.ds(k_rows[h], rlen), w_sl],
                w_ag.at[pl.ds(k_rows[h], rlen), w_sl],
                s_sem.at[h],
                r_sem.at[h],
                device_id=p_nbrs[axes[h]],
                device_id_type=MESH,
            )
            cp.start()
            cps.append(cp)
        if wait_recv:
            for h in range(3):
                cps[h].wait_recv()
        return cps

    if bf16_c4:
        # r8 % 32 != 0 (320/384/576/640): run c4s in BF16 on work (0 pre-quant,
        # causally race-free after c3s since s3[h] is disjoint from k3[h] and
        # work is never written again after c4s), then quantize contiguous r4
        # (always % 32 == 0) ONCE into unpadded w_ag!
        c4s = []
        for h in range(3):
            c_sl = pl.ds(c_starts[h], c_widths[h])
            cp4 = pltpu.make_async_remote_copy(
                work.at[pl.ds(k3[h], r8), c_sl],
                work.at[pl.ds(k3[h], r8), c_sl],
                send4.at[h],
                recv4.at[h],
                device_id=p_nbrs[d2s[h]],
                device_id_type=MESH,
            )
            cp4.start()
            c4s.append(cp4)
        for h in range(3):
            c4s[h].wait_recv()
            _quant_pack(work, k2[h], w_ag, k2[h], r4, h)
    else:
        for h in range(3):
            _quant_pack(work, k3[h], w_ag, k3[h], r8, h)
        c4s = _ag_fp8(k3, r8, d2s, send4, recv4, wait_recv=True)

    c5s = _ag_fp8(k2, r4, d1s, send5, recv5, wait_recv=True)

    # If x_in_hbm reused o_ref in Step 0, drain send0 BEFORE writing o_ref[:, own_half]
    # (send0 finished ~25us ago during c1..c5 ICI -> 0us stall, 100% WAR-safe!).
    if x_in_hbm:
        c0_top_w.wait_send()
        c0_bot_w.wait_send()
        deferred_sends: list = []
    else:
        deferred_sends = [c0_top_w, c0_bot_w]

    # Launch c6s FIRST, then overlap local k1 (50%) direct w_ag -> o_ref dequant
    # behind c6s ICI flight (0 work write, 0 local copy!).
    c6s = _ag_fp8(k1, r2, d0s, send6, recv6, wait_recv=False)
    own_c_base = pl.multiple_of(subcore * jnp.int32(half), LANES)
    for h in range(3):
        @pl.when(bits[d0s[h]] == 0)
        def _dq_k1_top(h=h):
            _dequant_to_ref(w_ag, 0, o_ref, 0, own_c_base, top_len, h)

        @pl.when(bits[d0s[h]] == 1)
        def _dq_k1_bot(h=h):
            _dequant_to_ref(w_ag, top_len, o_ref, top_len, own_c_base, bot_len, h)

    for h in range(3):
        c6s[h].wait_recv()

    deferred_sends.extend(c1s + c2s + c3s + c4s + c5s + c6s)

    # Step 7 (64-row chunk-pipelined): for each 64-row chunk q, dequant only
    # the newly arrived s1 strips directly into o_ref[q*64:(q+1)*64, own_half]
    # and IMMEDIATELY launch Step 7 intra-chip D2D for chunk q!
    c7_ws = []
    for q in range(n_s7):
        q_r0 = q * 64
        is_top = q_r0 < top_len
        for h in range(3):
            if is_top:
                @pl.when(bits[d0s[h]] == 1)
                def _dq_s1_t(q_r0=q_r0, h=h):
                    _dequant_to_ref(w_ag, q_r0, o_ref, q_r0, own_c_base, 64, h)
            else:
                @pl.when(bits[d0s[h]] == 0)
                def _dq_s1_b(q_r0=q_r0, h=h):
                    _dequant_to_ref(w_ag, q_r0, o_ref, q_r0, own_c_base, 64, h)

        r_q = pl.ds(q_r0, 64)

        @pl.when(subcore == 0)
        def _s7_q_0(r_q=r_q, q=q):
            pltpu.make_async_remote_copy(
                o_ref.at[r_q, pl.ds(0, half)],
                o_ref.at[r_q, pl.ds(0, half)],
                send7.at[q],
                recv7.at[q],
                device_id=p_partner,
                device_id_type=MESH,
            ).start()

        @pl.when(subcore == 1)
        def _s7_q_1(r_q=r_q, q=q):
            pltpu.make_async_remote_copy(
                o_ref.at[r_q, pl.ds(half, half)],
                o_ref.at[r_q, pl.ds(half, half)],
                send7.at[q],
                recv7.at[q],
                device_id=p_partner,
                device_id_type=MESH,
            ).start()

        c7_ws.append(
            pltpu.make_async_remote_copy(
                o_ref.at[r_q, pl.ds(0, half)],
                o_ref.at[r_q, pl.ds(0, half)],
                send7.at[q],
                recv7.at[q],
                device_id=p_partner,
                device_id_type=MESH,
            )
        )

    deferred_sends.extend(c7_ws)

    if return_s7_waiter:
        def _wait_s7_chunk(q_idx):
            r_q = (
                pl.ds(int(q_idx) * 64, 64)
                if isinstance(q_idx, int)
                else pl.ds(pl.multiple_of(q_idx * jnp.int32(64), 64), 64)
            )
            pltpu.make_async_remote_copy(
                o_ref.at[r_q, pl.ds(0, half)],
                o_ref.at[r_q, pl.ds(0, half)],
                send7.at[q_idx],
                recv7.at[q_idx],
                device_id=p_partner,
                device_id_type=MESH,
            ).wait_recv()

        return deferred_sends, _wait_s7_chunk

    for cp7 in c7_ws:
        cp7.wait_recv()
    if defer_send_waits:
        return deferred_sends
    for cp in deferred_sends:
        cp.wait_send()
    return []


def cube3d_16_all_reduce(
    x: jax.Array,
    *,
    axis: str,
    rank: jax.Array | None = None,
    collective_id: int = CUBE3D_COLLECTIVE_ID,
    fp8_dynamic: bool = False,
    mesh_to_phys_chip: tuple[int, ...] | None = None,
    use_v2: bool | None = None,
    x_in_hbm: bool | None = None,
    interpret=False,
) -> jax.Array:
    """Standalone 16-core 3-strip cyclic 1-hop 3D-hypercube VMEM All-Reduce."""
    from vllm_torchtpu.kernels.collectives.hierrs_tc.topology import (
        normalize_mesh_to_phys_chip,
    )

    rows, hidden = int(x.shape[0]), int(x.shape[1])
    del use_v2
    if not can_use_cube3d_16(
        rows,
        hidden,
        num_cores=16,
        use_fp8_wire=fp8_dynamic,
        fp8_dynamic=fp8_dynamic,
    ):
        raise ValueError(
            f"cube3d_16_all_reduce unsupported for rows={rows}, hidden={hidden}, "
            f"fp8_dynamic={fp8_dynamic}"
        )
    m2p = normalize_mesh_to_phys_chip(mesh_to_phys_chip, 8)
    dict_ids = rank is not None

    use_v3 = (
        cube3d_ar_frn_v3_enabled()
        and cube3d_16_v3_supported(rows, hidden, fp8_dynamic=fp8_dynamic)
    )
    if use_v3:
        use_x_hbm_v3 = (
            cube3d_16_v3_x_in_hbm(rows, hidden)
            if x_in_hbm is None
            else bool(x_in_hbm)
        )

        def kernel_v3(*refs):
            me, rest = split_rank(refs, dict_ids, axis)
            x_ref, o_ref = rest[0], rest[1]
            cube3d_16_run_phase1_v3(
                me,
                x_ref,
                o_ref,
                list(rest[2:]),
                axis=axis,
                dict_ids=dict_ids,
                m2p=m2p,
                defer_send_waits=False,
                x_in_hbm=use_x_hbm_v3,
            )

        scratch_v3 = cube3d_16_v3_scratch_shapes(
            rows, hidden, x.dtype, x_in_hbm=use_x_hbm_v3
        )
        rank_specs = [pl.BlockSpec(memory_space=pltpu.SMEM)] if dict_ids else []
        x_spec_v3 = pl.BlockSpec(
            memory_space=pltpu.HBM if use_x_hbm_v3 else pltpu.VMEM
        )
        args = (() if rank is None else (rank.astype(jnp.int32),)) + (x,)
        xh_tag = "_xhbm" if use_x_hbm_v3 else ""
        return pl.pallas_call(
            kernel_v3,
            out_shape=jax.ShapeDtypeStruct((rows, hidden), x.dtype),
            in_specs=[*rank_specs, x_spec_v3],
            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
            scratch_shapes=scratch_v3,
            compiler_params=pltpu.CompilerParams(
                collective_id=collective_id,
                vmem_limit_bytes=40 * 1024 * 1024,
                **({"disable_bounds_checks": True} if _no_bounds_checks() else {}),
            ),
            interpret=interpret,
            name=f"small_ar_cube3d_v3{xh_tag}_fp8_u8_n16_r{rows}",
        )(*args)

    use_x_hbm_v1 = (
        cube3d_16_x_in_hbm(rows, hidden, fp8_dynamic=fp8_dynamic)
        if x_in_hbm is None
        else bool(x_in_hbm)
    )

    def kernel(*refs):
        me, rest = split_rank(refs, dict_ids, axis)
        x_ref, o_ref = rest[0], rest[1]
        cube3d_16_run_phase1(
            me,
            x_ref,
            o_ref,
            list(rest[2:]),
            axis=axis,
            dict_ids=dict_ids,
            m2p=m2p,
            fp8_dynamic=fp8_dynamic,
            defer_send_waits=False,
            x_in_hbm=use_x_hbm_v1,
        )

    scratch = cube3d_16_scratch_shapes(
        rows, hidden, x.dtype, fp8_dynamic=fp8_dynamic, x_in_hbm=use_x_hbm_v1
    )
    rank_specs = [pl.BlockSpec(memory_space=pltpu.SMEM)] if dict_ids else []
    x_spec_v1 = pl.BlockSpec(
        memory_space=pltpu.HBM if use_x_hbm_v1 else pltpu.VMEM
    )
    args = (() if rank is None else (rank.astype(jnp.int32),)) + (x,)
    tag = (
        ("fp8_u8" if not cube3d_v1_uses_u16(rows) else "fp8_u16")
        if fp8_dynamic
        else "bf16"
    )
    zs_tag = "_zs" if cube3d_zero_spill_enabled() else ""
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((rows, hidden), x.dtype),
        in_specs=[*rank_specs, x_spec_v1],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id,
            **(
                {"vmem_limit_bytes": 40 * 1024 * 1024}
                if (use_x_hbm_v1 or cube3d_v1_xhbm_enabled() or cube3d_v1_pad128_enabled())
                else {}
            ),
            **({"disable_bounds_checks": True} if _no_bounds_checks() else {}),
        ),
        interpret=interpret,
        name=f"small_ar_cube3d_{tag}{zs_tag}_n16_r{rows}",
    )(*args)


def small_all_reduce(
    x,
    *,
    num_cores,
    axis,
    rank=None,
    form=None,
    collective_id=COLLECTIVE_ID,
    use_fp8_wire: bool = False,
    fp8_dynamic: bool = False,
    fp8_scale: float | None = None,
    mesh_to_phys_chip: tuple[int, ...] | None = None,
    allow_cube3d: bool | None = None,
    interpret=False,
):
    """The sum of ``x`` over the ``num_cores`` cores of mesh axis ``axis``,
    inside a shard_map over that axis.

    Args:
      x: [rows, hidden], this core's block; hidden a multiple of
        num_cores * LANES.
      rank: int32 [1], this core's index on the axis as data (the torch
        bridge), or None to read it from the axis.
      form: "oneshot", "oneshot_xor", "hier_halves", "twoshot",
        "hier_2stage", "hier_3stage", or "cube3d"; by default ``dispatch_form_for``
        the block.
      use_fp8_wire: opt-in cross-chip float8_e4m3fn wire for ``hier_3stage`` /
        ``cube3d`` (intra-chip stages remain BF16; falls back to BF16 for other
        forms or unsupported shapes).
      fp8_dynamic: use in-band E8M0 per-row dynamic scaling on the FP8 wire
        instead of static ``fp8_scale`` (safe for unnormalized activations such
        as attention ``wo`` and ``ReLU^2`` shared experts).
      fp8_scale: optional static scale factor for ``use_fp8_wire`` (defaults
        to ``TPU_SMALL_ALL_REDUCE_HIER3_FP8_SCALE``, 16.0).
      mesh_to_phys_chip: optional 8-chip physical permutation for 16c ``cube3d``.
      allow_cube3d: optional explicit override for 16c ``cube3d`` routing
        (False strictly disables ``cube3d`` even when ``ERGO_SMALL_AR_CUBE3D_16=1``).
    """
    rows, hidden = x.shape
    if hidden % (num_cores * LANES):
        raise ValueError(
            f"hidden {hidden} is not a multiple of {num_cores} cores x {LANES} lanes"
        )
    form = form or dispatch_form_for(
        rows, hidden, jnp.dtype(x.dtype).itemsize, num_cores
    )
    if allow_cube3d is False:
        want_cube3d = False
    elif allow_cube3d is True:
        want_cube3d = num_cores == 16 and form in ("cube3d", "hier_3stage")
    else:
        want_cube3d = num_cores == 16 and (
            form == "cube3d" or (form == "hier_3stage" and cube3d_16_enabled())
        )
    if want_cube3d and can_use_cube3d_16(
        rows,
        hidden,
        num_cores=num_cores,
        use_fp8_wire=use_fp8_wire,
        fp8_dynamic=fp8_dynamic,
    ):
        return cube3d_16_all_reduce(
            x,
            axis=axis,
            rank=rank,
            collective_id=(
                CUBE3D_COLLECTIVE_ID
                if collective_id == COLLECTIVE_ID
                else collective_id
            ),
            fp8_dynamic=bool(use_fp8_wire and fp8_dynamic),
            mesh_to_phys_chip=mesh_to_phys_chip,
            interpret=interpret,
        )
    if form in ("hier_3stage", "cube3d"):
        return _hier_3stage_rs_ag(
            x,
            num_cores,
            axis,
            rank,
            collective_id,
            use_fp8_wire=use_fp8_wire,
            fp8_dynamic=fp8_dynamic,
            fp8_scale=fp8_scale,
            interpret=interpret,
        )
    if form == "hier_2stage":
        return _hier_2stage_rs_ag(
            x, num_cores, axis, rank, collective_id, interpret=interpret
        )
    build = {
        "oneshot": _oneshot,
        "oneshot_xor": _oneshot_xor,
        "hier_halves": _hier_halves_col_zcopy,
        "twoshot": _twoshot,
    }[form]
    return build(x, num_cores, axis, rank, collective_id)
