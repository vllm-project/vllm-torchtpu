# SPDX-License-Identifier: Apache-2.0
"""Pallas TPU vector kernels for vocabulary-parallel speculative verification.

1. `vp_topp_cand_mass`: multi-candidate top-p probability mass per row over a
   256-column-aligned shard (`[m, n_pad] f32` x `[num_cand, m] f32` ->
   `[num_cand, m] f32`), one `(8, n_pad)` row block per grid step so every
   candidate threshold is evaluated in VREGs in a single pass.
2. `vp_post_topp_race_and_mass`: fused post-top-p draft probability, kept-set
   probability mass, stateless Threefry-2x32-20 uniform generation in VREGs,
   and exponential race `(max_score, global_id)` in a single pass over
   `probs_pad` (`[m, n_pad] f32` -> `[m, 4] f32`), eliminating materialization
   of `[m, n]` uniforms in HBM and merging the two post-top-p TP collectives
   into one `[m, 4] f32` VMEM all-gather.
"""

from __future__ import annotations

import functools
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.small_collectives.common import (
    barrier,
    push,
    sum_slots,
    wait_bytes_of,
)

LANE = 128
SUBLANE_F32 = 8
MAX_N_PAD = 32768
MAX_CAND = 16

_THREEFRY_C240 = 0x1BD11BDA
# vp_post_topp_race_and_mass's per-call inputs as vregs: the four raw key
# words, then num_org, vocab_start and the shard width.
_RACE_META = 7
_THREEFRY_ROTS = (13, 15, 26, 6, 17, 29, 16, 24)
_INV_2POW24 = 1.0 / 16777216.0

_CAND_MASS_OP: Any = None
_POST_TOPP_OP: Any = None


def _pad_rows_8(m: int) -> int:
    return max(SUBLANE_F32, ((m + SUBLANE_F32 - 1) // SUBLANE_F32) * SUBLANE_F32)


def _kernel_topp_cand_mass(p_ref, thr_ref, out_ref, *, num_cand: int, n_pad: int):
    # The whole row block in one grid step, the accumulators in vregs, columns
    # added in order. The unroll is at most MAX_N_PAD / LANE x MAX_CAND = 4096
    # masked adds.
    z = jnp.zeros((SUBLANE_F32, LANE), dtype=jnp.float32)
    thr_vregs = [
        thr_ref[k * SUBLANE_F32 : (k + 1) * SUBLANE_F32, :] for k in range(num_cand)
    ]
    acc_vregs = [z] * num_cand
    for c in range(0, n_pad, LANE):
        pc = p_ref[:, c : c + LANE]
        for k in range(num_cand):
            acc_vregs[k] = acc_vregs[k] + jnp.where(pc >= thr_vregs[k], pc, z)
    for k in range(num_cand):
        out_ref[k * SUBLANE_F32 : (k + 1) * SUBLANE_F32, :] = acc_vregs[k]


@functools.cache
def _build_topp_cand_mass(m_pad: int, n_pad: int, num_cand: int):
    num_row_blocks = m_pad // SUBLANE_F32
    cand_rows = num_cand * SUBLANE_F32
    total_cand_rows = num_row_blocks * cand_rows
    kern = functools.partial(_kernel_topp_cand_mass, num_cand=num_cand, n_pad=n_pad)
    return pl.pallas_call(
        kern,
        out_shape=jax.ShapeDtypeStruct((total_cand_rows, LANE), jnp.float32),
        grid=(num_row_blocks,),
        in_specs=[
            pl.BlockSpec((SUBLANE_F32, n_pad), lambda i: (i, 0)),
            pl.BlockSpec((cand_rows, LANE), lambda i: (i, 0)),
        ],
        out_specs=pl.BlockSpec((cand_rows, LANE), lambda i: (i, 0)),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        name=f"vp_topp_cand_mass_m{m_pad}_n{n_pad}_c{num_cand}",
    )


def vp_topp_cand_mass(probs_pad: jax.Array, thresholds: jax.Array) -> jax.Array:
    """Candidate probability mass `[num_cand, m]` f32 for `probs_pad >= thresholds`."""
    m, n_pad = probs_pad.shape
    num_cand = thresholds.shape[0]
    if (
        m == 0
        or num_cand == 0
        or num_cand > MAX_CAND
        or n_pad == 0
        or n_pad % 256 != 0
        or n_pad > MAX_N_PAD
        or probs_pad.dtype != jnp.float32
        or thresholds.dtype != jnp.float32
    ):
        return jnp.sum(
            jnp.where(
                probs_pad[None, :, :] >= thresholds[:, :, None],
                probs_pad[None, :, :],
                0.0,
            ),
            axis=-1,
        )

    m_pad = _pad_rows_8(m)
    num_row_blocks = m_pad // SUBLANE_F32
    p_in = (
        probs_pad
        if m_pad == m
        else jnp.pad(probs_pad, ((0, m_pad - m), (0, 0)), constant_values=0.0)
    )
    thr_pad = (
        thresholds
        if m_pad == m
        else jnp.pad(thresholds, ((0, 0), (0, m_pad - m)), constant_values=0.0)
    )
    thr_2d = jnp.broadcast_to(
        thr_pad.reshape(num_cand, num_row_blocks, SUBLANE_F32)
        .transpose(1, 0, 2)
        .reshape(num_row_blocks * num_cand * SUBLANE_F32, 1),
        (num_row_blocks * num_cand * SUBLANE_F32, LANE),
    )
    out_2d = _build_topp_cand_mass(m_pad, n_pad, num_cand)(p_in, thr_2d)
    masses = (
        jnp.sum(out_2d, axis=-1)
        .reshape(num_row_blocks, num_cand, SUBLANE_F32)
        .transpose(1, 0, 2)
        .reshape(num_cand, m_pad)
    )
    return masses[:, :m]


def _row_sums_in_xla_order(rows: jax.Array) -> jax.Array:
    """Sums of each row of a (128, 128) f32 block, in lanes of row 0, added in
    the order XLA's TPU reduce over the minor dimension adds them (transpose,
    16 sublane groups left to right, then a 4-2-1 sublane tree), so they are
    bitwise `jnp.sum(rows, axis=-1)`. That order is XLA's choice and a
    compiler update may change it: test_vp_topp_search.py is what catches
    it."""
    t = rows.T
    acc = t[0:SUBLANE_F32]
    for g in range(SUBLANE_F32, LANE, SUBLANE_F32):
        acc = acc + t[g : g + SUBLANE_F32]
    for shift in (4, 2, 1):
        acc = acc + pltpu.roll(acc, shift, 0)
    return acc[0:1]


def _topp_search_halves(m_pad: int) -> tuple[tuple[int, int], ...]:
    """The row-block ranges the fused search alternates between: two when
    there are two row blocks or more."""
    num_row_blocks = m_pad // SUBLANE_F32
    split = (num_row_blocks + 1) // 2
    return ((0, split), (split, num_row_blocks))[: 2 if num_row_blocks > 1 else 1]


def _kernel_topp_search(
    rank_ref,
    p_hbm,
    topp_ref,
    out_ref,
    p_vmem,
    cur_ref,
    mass_ref,
    send_ref,
    arrivals,
    load_sem,
    send_sem,
    recv_sem,
    *,
    num_cores: int,
    axis: str,
    num_cand: int,
    rounds: int,
    first_shift: int,
    width: int,
):
    # Every round is `vp_topp_cand_mass` on the resident shard (the same
    # per-lane sums, each (row block, candidate, row) reduced over lanes as
    # XLA reduces that kernel's output) plus the one-shot all-reduce of
    # `small_all_reduce_f32_or` (the cores' masses added in core order), so
    # the threshold is the unfused search's bit for bit.
    # The rows are searched in two halves, a round apart: while one half's
    # masses cross the cores, the other half's are computed. Half h of round
    # r goes into slot (r % 2, h) of every core: a core sends half h of round
    # r + 2 only after it holds every core's half h of round r + 1, which a
    # core sends only after it has read that slot for round r, so one barrier
    # at entry is enough.
    m_pad, n_pad = p_vmem.shape
    halves = _topp_search_halves(m_pad)
    group = num_cand * SUBLANE_F32
    me = rank_ref[0]
    load = pltpu.make_async_copy(p_hbm, p_vmem, load_sem)
    load.start()
    barrier(num_cores, axis, True)
    z = jnp.zeros((SUBLANE_F32, LANE), dtype=jnp.float32)
    sublane_iota = jax.lax.broadcasted_iota(jnp.int32, (SUBLANE_F32, LANE), 0)
    cur_ref[...] = jnp.zeros(cur_ref.shape, dtype=jnp.int32)
    mass_ref[...] = jnp.zeros(mass_ref.shape, dtype=jnp.float32)
    load.wait()

    def masses(h, rb, shift):
        row = pl.multiple_of(rb * SUBLANE_F32, SUBLANE_F32)
        cur = cur_ref[pl.ds(row, SUBLANE_F32), :]
        thr = [
            pltpu.bitcast(cur | jnp.left_shift(jnp.int32(k + 1), shift), jnp.float32)
            for k in range(num_cand)
        ]
        acc = [z] * num_cand
        for c in range(0, n_pad, LANE):
            pc = p_vmem[pl.ds(row, SUBLANE_F32), c : c + LANE]
            for k in range(num_cand):
                acc[k] = acc[k] + jnp.where(pc >= thr[k], pc, z)
        base = pl.multiple_of((rb - halves[h][0]) * group, SUBLANE_F32)
        for k in range(num_cand):
            mass_ref[h, pl.ds(base + k * SUBLANE_F32, SUBLANE_F32), :] = acc[k]

    def compute_and_send(h, r):
        lo, hi = halves[h]
        slot = r % 2
        shift = first_shift - r * width
        jax.lax.fori_loop(lo, hi, lambda rb, c: (masses(h, rb, shift), c)[1], 0)
        block = z
        for b in range(-(-(hi - lo) * group // LANE)):
            sums = _row_sums_in_xla_order(mass_ref[h, b * LANE : (b + 1) * LANE, :])
            block = jnp.where(sublane_iota == b, sums, block)
        send_ref[slot, h] = block
        arrivals[slot, h, pl.ds(me, 1)] = block[None]
        for j in range(num_cores):

            @pl.when(jnp.int32(j) != me)
            def _(j=j):
                push(
                    send_ref.at[slot, h],
                    arrivals.at[slot, h, me],
                    send_sem.at[slot, h],
                    recv_sem.at[slot, h],
                    j,
                    axis,
                    True,
                )

    def receive_and_digit(h, r):
        lo, hi = halves[h]
        slot = r % 2
        shift = first_shift - r * width
        mine = arrivals.at[slot, h]
        wait_bytes_of(mine.at[pl.ds(0, num_cores - 1)], recv_sem.at[slot, h])
        # by_row[q % 128, q // 128]: the mass of row q of this half's layout.
        by_row = sum_slots(mine, num_cores).T
        for rb in range(lo, hi):
            rows = slice(rb * SUBLANE_F32, (rb + 1) * SUBLANE_F32)
            top_p = topp_ref[rows, :]
            digit = jnp.zeros((SUBLANE_F32, LANE), dtype=jnp.int32)
            for k in range(num_cand):
                b, q = divmod((rb - lo) * group + k * SUBLANE_F32, LANE)
                mass = by_row[q : q + SUBLANE_F32, b : b + 1]
                digit = digit + jnp.where(mass < top_p, 0, 1)
            cur_ref[rows, :] = cur_ref[rows, :] | jnp.left_shift(digit, shift)
        wait_bytes_of(mine.at[pl.ds(0, num_cores - 1)], send_sem.at[slot, h])

    def one_round(r, carry):
        if len(halves) == 2:
            compute_and_send(1, r)
        receive_and_digit(0, r)

        @pl.when(r + 1 < rounds)
        def _():
            compute_and_send(0, r + 1)

        if len(halves) == 2:
            receive_and_digit(1, r)
        return carry

    compute_and_send(0, 0)
    jax.lax.fori_loop(0, rounds, one_round, 0)
    out_ref[...] = pltpu.bitcast(cur_ref[...], jnp.float32)


# The largest shard the fused top-p search keeps resident in VMEM.
TOPP_SEARCH_MAX_SHARD_BYTES = 32 * 1024 * 1024


def topp_search_fits(m: int, n_pad: int, radix_bits: int, low_skip_bits: int) -> bool:
    """Whether `vp_topp_threshold_search` takes this search: the schedules
    whose per-round path sums with the `vp_topp_cand_mass` kernel (2 to
    MAX_CAND candidates; a 1-bit round sums with XLA's row reduce instead,
    and so does the kernel's fallback above MAX_CAND), whole radix digits
    over bits 29..low_skip_bits, every row's candidate masses in one
    exchanged block, and the shard within TOPP_SEARCH_MAX_SHARD_BYTES."""
    m_pad = _pad_rows_8(m)
    return (
        radix_bits > 1
        and (1 << radix_bits) - 1 <= MAX_CAND
        and 0 <= low_skip_bits < 30
        and (30 - low_skip_bits) % radix_bits == 0
        and (m_pad // SUBLANE_F32) * ((1 << radix_bits) - 1) <= LANE
        and 0 < n_pad <= MAX_N_PAD
        and n_pad % 256 == 0
        and m_pad * n_pad * 4 <= TOPP_SEARCH_MAX_SHARD_BYTES
    )


def vp_topp_threshold_search(
    probs_pad: jax.Array,
    top_p: jax.Array,
    rank: jax.Array,
    *,
    num_cores: int,
    axis: str,
    collective_id: int,
    radix_bits: int,
    low_skip_bits: int,
) -> jax.Array:
    """The top-p threshold of each row, f32 [m], inside a shard_map over
    ``axis``: `top_k_top_p.vocab_parallel_topp_threshold` with the Pallas
    candidate masses and the one-shot f32 all-reduce, as one kernel.

    ``probs_pad`` is this core's f32 [m, n_pad] shard, ``top_p`` f32 [m],
    ``rank`` int32 [1] this core's index on ``axis``. Needs
    `topp_search_fits`."""
    m, n_pad = probs_pad.shape
    m_pad = _pad_rows_8(m)
    num_cand = (1 << radix_bits) - 1
    group_rows = num_cand * SUBLANE_F32
    rounds = (30 - low_skip_bits) // radix_bits
    p_in = (
        probs_pad
        if m_pad == m
        else jnp.pad(probs_pad, ((0, m_pad - m), (0, 0)), constant_values=0.0)
    )
    topp_in = jnp.broadcast_to(
        jnp.pad(top_p.astype(jnp.float32), (0, m_pad - m), constant_values=1.0)[
            :, None
        ],
        (m_pad, LANE),
    )
    kern = functools.partial(
        _kernel_topp_search,
        num_cores=num_cores,
        axis=axis,
        num_cand=num_cand,
        rounds=rounds,
        first_shift=30 - radix_bits,
        width=radix_bits,
    )
    p_bytes = m_pad * n_pad * 4
    # Each half's [row block, candidate, row] masses, in whole 128-row lane
    # reduction blocks (topp_search_fits keeps them within the 8 rows of an
    # exchanged block).
    halves = _topp_search_halves(m_pad)
    num_halves = len(halves)
    mass_rows = -(-(halves[0][1] - halves[0][0]) * group_rows // LANE) * LANE
    out = pl.pallas_call(
        kern,
        out_shape=jax.ShapeDtypeStruct((m_pad, LANE), jnp.float32),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pl.ANY),
            pl.BlockSpec((m_pad, LANE), lambda: (0, 0)),
        ],
        out_specs=pl.BlockSpec((m_pad, LANE), lambda: (0, 0)),
        scratch_shapes=[
            pltpu.VMEM((m_pad, n_pad), jnp.float32),
            pltpu.VMEM((m_pad, LANE), jnp.int32),
            pltpu.VMEM((num_halves, mass_rows, LANE), jnp.float32),
            pltpu.VMEM((2, num_halves, SUBLANE_F32, LANE), jnp.float32),
            pltpu.VMEM((2, num_halves, num_cores, SUBLANE_F32, LANE), jnp.float32),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA((2, num_halves)),
            pltpu.SemaphoreType.DMA((2, num_halves)),
        ],
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id, vmem_limit_bytes=p_bytes + (16 << 20)
        ),
        name=f"vp_topp_search_m{m_pad}_n{n_pad}_c{num_cand}_r{rounds}",
    )(rank.astype(jnp.int32), p_in, topp_in)
    return out[:m, 0]


def _threefry2x32_20_pair_i32(
    row_ids_i32: jax.Array,
    col_ctr_i32: jax.Array,
    k0: jax.Array,
    k1: jax.Array,
    k2: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    x0 = row_ids_i32 + k0
    x1 = col_ctr_i32 + k1
    ks = (k0, k1, k2)
    for r in range(20):
        rot = _THREEFRY_ROTS[r & 7]
        x0 = x0 + x1
        rot_x1 = jnp.bitwise_or(
            jnp.left_shift(x1, jnp.int32(rot)),
            jax.lax.shift_right_logical(x1, jnp.int32(32 - rot)),
        )
        x1 = jnp.bitwise_xor(rot_x1, x0)
        if (r & 3) == 3:
            s_inj = (r + 1) >> 2
            x0 = x0 + ks[s_inj % 3]
            x1 = x1 + ks[(s_inj + 1) % 3] + jnp.int32(s_inj)
    scale = jnp.float32(_INV_2POW24)
    u0 = jax.lax.shift_right_logical(x0, jnp.int32(8)).astype(jnp.float32) * scale
    u1 = jax.lax.shift_right_logical(x1, jnp.int32(8)).astype(jnp.float32) * scale
    return u0, u1


def _kernel_post_topp_race_and_mass(
    p_ref,
    thr_ref,
    excl_ref,
    meta_ref,
    draft_ref,
    mass_ref,
    rval_ref,
    ridx_ref,
    *,
    block_n: int,
    n_half: int,
):
    i = pl.program_id(0)
    j = pl.program_id(1)

    z_f32 = jnp.zeros((SUBLANE_F32, LANE), dtype=jnp.float32)
    z_i32 = jnp.zeros((SUBLANE_F32, LANE), dtype=jnp.int32)
    neg_inf = jnp.full((SUBLANE_F32, LANE), -jnp.inf, dtype=jnp.float32)

    @pl.when(j == 0)
    def _init():
        draft_ref[...] = z_f32
        mass_ref[...] = z_f32
        rval_ref[...] = neg_inf
        ridx_ref[...] = z_i32

    def meta(k):  # input value k as a full vreg
        return meta_ref[k * SUBLANE_F32 : (k + 1) * SUBLANE_F32, :]

    # The key words and the first counter, derived in vregs: the same int32
    # ops the wrapper's fallback path runs on scalars.
    k0_vec = jnp.bitwise_xor(jnp.left_shift(meta(0), jnp.int32(9)), meta(1))
    k1_vec = jnp.bitwise_xor(jnp.left_shift(meta(2), jnp.int32(9)), meta(3))
    k2_vec = jnp.bitwise_xor(jnp.bitwise_xor(k0_vec, k1_vec), jnp.int32(_THREEFRY_C240))
    num_org_vec = meta(4)
    # vocab_start // max(width, 1); both are non-negative, so lax.div's
    # truncation is the floor division the wrapper's fallback path does.
    shard_index = jax.lax.div(meta(5), jnp.maximum(meta(6), jnp.int32(1)))
    ctr_base_vec = shard_index * jnp.int32(n_half) + j * (block_n // 2)
    col_base_vec = jnp.full((SUBLANE_F32, LANE), j * block_n, dtype=jnp.int32)
    row_base_vec = jnp.full((SUBLANE_F32, LANE), i * SUBLANE_F32, dtype=jnp.int32)

    thr_vec = thr_ref[...]
    excl_vec = excl_ref[...]

    draft_acc = draft_ref[...]
    mass_acc = mass_ref[...]
    race_val = rval_ref[...]
    race_idx = ridx_ref[...]

    row_iota = jax.lax.broadcasted_iota(jnp.int32, (SUBLANE_F32, LANE), 0)
    lane_iota = jax.lax.broadcasted_iota(jnp.int32, (SUBLANE_F32, LANE), 1)
    row_ids_i32 = row_base_vec + row_iota

    tiny_vec = jnp.full((SUBLANE_F32, LANE), jnp.finfo(jnp.float32).tiny, dtype=jnp.float32)
    u_max_vec = jnp.full(
        (SUBLANE_F32, LANE), 1.0 - jnp.finfo(jnp.float32).eps, dtype=jnp.float32
    )

    for c in range(0, block_n, 256):
        col_ctr = ctr_base_vec + jnp.int32((c // 256) * LANE) + lane_iota
        u0, u1 = _threefry2x32_20_pair_i32(
            row_ids_i32, col_ctr, k0_vec, k1_vec, k2_vec
        )
        p0 = p_ref[:, c : c + LANE]
        p1 = p_ref[:, c + LANE : c + 256]
        col0 = col_base_vec + jnp.int32(c) + lane_iota
        col1 = col_base_vec + jnp.int32(c + LANE) + lane_iota
        for p_chunk, u_chunk, col_ids in ((p0, u0, col0), (p1, u1, col1)):
            in_shard = col_ids < num_org_vec
            kept = in_shard & (p_chunk >= thr_vec)
            is_excl = col_ids == excl_vec
            draft_acc = draft_acc + jnp.where(kept & is_excl, p_chunk, z_f32)
            mass_acc = mass_acc + jnp.where(kept, p_chunk, z_f32)
            u_clamped = jnp.minimum(jnp.maximum(u_chunk, tiny_vec), u_max_vec)
            exp_noise = -jnp.log(u_clamped)
            residual = jnp.where(kept & (~is_excl), p_chunk, z_f32)
            score = jnp.where(in_shard, residual / (exp_noise + tiny_vec), neg_inf)
            better = score > race_val
            race_val = jnp.where(better, score, race_val)
            race_idx = jnp.where(better, col_ids, race_idx)

    draft_ref[...] = draft_acc
    mass_ref[...] = mass_acc
    rval_ref[...] = race_val
    ridx_ref[...] = race_idx


@functools.cache
def _build_post_topp_race_and_mass(m_pad: int, n_pad: int):
    # The whole row in one grid step: the column groups' Threefry chains are
    # independent, and more of them per step keep the VALU slots full. The
    # same columns, counters and order, so the same outputs.
    block_n = n_pad
    num_row_blocks = m_pad // SUBLANE_F32
    num_col_blocks = n_pad // block_n
    kern = functools.partial(
        _kernel_post_topp_race_and_mass, block_n=block_n, n_half=n_pad // 2
    )
    return pl.pallas_call(
        kern,
        out_shape=(
            jax.ShapeDtypeStruct((m_pad, LANE), jnp.float32),
            jax.ShapeDtypeStruct((m_pad, LANE), jnp.float32),
            jax.ShapeDtypeStruct((m_pad, LANE), jnp.float32),
            jax.ShapeDtypeStruct((m_pad, LANE), jnp.int32),
        ),
        grid=(num_row_blocks, num_col_blocks),
        in_specs=[
            pl.BlockSpec((SUBLANE_F32, block_n), lambda i, j: (i, j)),
            pl.BlockSpec((SUBLANE_F32, LANE), lambda i, j: (i, 0)),
            pl.BlockSpec((SUBLANE_F32, LANE), lambda i, j: (i, 0)),
            pl.BlockSpec((_RACE_META * SUBLANE_F32, LANE), lambda i, j: (0, 0)),
        ],
        out_specs=(
            pl.BlockSpec((SUBLANE_F32, LANE), lambda i, j: (i, 0)),
            pl.BlockSpec((SUBLANE_F32, LANE), lambda i, j: (i, 0)),
            pl.BlockSpec((SUBLANE_F32, LANE), lambda i, j: (i, 0)),
            pl.BlockSpec((SUBLANE_F32, LANE), lambda i, j: (i, 0)),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary")
        ),
        name=f"vp_post_topp_race_mass_m{m_pad}_n{n_pad}",
    )


def vp_post_topp_race_and_mass(
    probs_pad: jax.Array,
    eff_thr: jax.Array,
    local_excl: jax.Array,
    rng_key: jax.Array,
    meta: jax.Array,
) -> jax.Array:
    """Fused `[m, 4] f32 = [draft_prob, kept_mass, race_max, race_gid]` per row."""
    m, n_pad = probs_pad.shape
    half_pad = n_pad // 2
    kb = rng_key.astype(jnp.int32)

    if m == 0 or n_pad == 0 or n_pad % 256 != 0 or n_pad > MAX_N_PAD:
        k0 = jnp.bitwise_xor(jnp.left_shift(kb[0], jnp.int32(9)), kb[1])
        k1 = jnp.bitwise_xor(jnp.left_shift(kb[2], jnp.int32(9)), kb[3])
        k2 = jnp.bitwise_xor(jnp.bitwise_xor(k0, k1), jnp.int32(_THREEFRY_C240))
        num_org = meta[0].astype(jnp.int32)
        vocab_start = meta[1].astype(jnp.int32)
        shard_width = jnp.maximum(meta[2].astype(jnp.int32), jnp.int32(1))
        counter_start = (vocab_start // shard_width) * jnp.int32(half_pad)
        row_ids_i32 = jnp.arange(m, dtype=jnp.int32)[:, None]
        col_ctr_i32 = counter_start + jnp.arange(
            max(1, (n_pad + 1) // 2), dtype=jnp.int32
        )[None, :]
        u0, u1 = _threefry2x32_20_pair_i32(row_ids_i32, col_ctr_i32, k0, k1, k2)
        if n_pad > 0 and n_pad % 256 == 0:
            u = jnp.concatenate(
                [u0.reshape(m, -1, LANE), u1.reshape(m, -1, LANE)], axis=2
            ).reshape(m, n_pad)
        else:
            u = jnp.concatenate([u0, u1], axis=-1)[:, :n_pad]
        cols = jnp.arange(n_pad, dtype=jnp.int32)[None, :]
        in_shard = cols < num_org
        kept = in_shard & (probs_pad >= eff_thr[:, None])
        is_excl = cols == local_excl[:, None]
        draft_prob = jnp.sum(
            jnp.where(kept & is_excl, probs_pad, 0.0), axis=-1, keepdims=True
        )
        kept_mass = jnp.sum(jnp.where(kept, probs_pad, 0.0), axis=-1, keepdims=True)
        tiny = jnp.float32(jnp.finfo(jnp.float32).tiny)
        u_max = jnp.float32(1.0 - jnp.finfo(jnp.float32).eps)
        exp_noise = -jnp.log(jnp.clip(u, tiny, u_max))
        residual = jnp.where(kept & (~is_excl), probs_pad, 0.0)
        scores = jnp.where(in_shard, residual / (exp_noise + tiny), -jnp.inf)
        win_idx = jnp.argmax(scores, axis=-1, keepdims=True).astype(jnp.int32)
        race_max = jnp.take_along_axis(scores, win_idx, axis=-1)
        race_gid = (win_idx + vocab_start).astype(jnp.float32)
        return jnp.concatenate([draft_prob, kept_mass, race_max, race_gid], axis=-1)

    m_pad = _pad_rows_8(m)
    p_in = (
        probs_pad
        if m_pad == m
        else jnp.pad(probs_pad, ((0, m_pad - m), (0, 0)), constant_values=0.0)
    )
    thr_col = eff_thr.astype(jnp.float32).reshape(m, 1)
    thr_pad = (
        thr_col
        if m_pad == m
        else jnp.pad(thr_col, ((0, m_pad - m), (0, 0)), constant_values=0.0)
    )
    excl_col = local_excl.astype(jnp.int32).reshape(m, 1)
    excl_pad = (
        excl_col
        if m_pad == m
        else jnp.pad(excl_col, ((0, m_pad - m), (0, 0)), constant_values=-1)
    )
    thr_in = jnp.broadcast_to(thr_pad, (m_pad, LANE))
    excl_in = jnp.broadcast_to(excl_pad, (m_pad, LANE))
    # The raw key words and meta as full vregs, by vector ops alone: the key
    # words come out of the in-graph RNG as a vector, and deriving the scalars
    # here put a vector-to-scalar round trip ahead of the kernel.
    raw = jnp.concatenate([kb, meta[:3].astype(jnp.int32)])
    meta_in = jnp.broadcast_to(
        raw[:, None, None], (_RACE_META, SUBLANE_F32, LANE)
    ).reshape(_RACE_META * SUBLANE_F32, LANE)
    draft_2d, mass_2d, rval_2d, ridx_2d = _build_post_topp_race_and_mass(m_pad, n_pad)(
        p_in, thr_in, excl_in, meta_in
    )
    draft_prob = jnp.sum(draft_2d[:m], axis=-1, keepdims=True)
    kept_mass = jnp.sum(mass_2d[:m], axis=-1, keepdims=True)
    rv = rval_2d[:m]
    ri = ridx_2d[:m]
    race_max = jnp.max(rv, axis=-1, keepdims=True)
    win_idx = jnp.min(
        jnp.where(rv == race_max, ri, jnp.int32(0x7FFFFFFF)),
        axis=-1,
        keepdims=True,
    )
    win_idx = jnp.where(race_max == -jnp.inf, jnp.int32(0), win_idx)
    race_gid = (win_idx + meta[1:2].astype(jnp.int32)).astype(jnp.float32)
    return jnp.concatenate([draft_prob, kept_mass, race_max, race_gid], axis=-1)


def get_vp_topp_cand_mass_op() -> Any:
    """Torch op `(probs_pad [m, n_pad] f32, thresholds [num_cand, m] f32) -> [num_cand, m] f32`."""
    global _CAND_MASS_OP
    if _CAND_MASS_OP is None:
        import torch
        from torch_tpu._internal import pallas

        op = pallas.jax_op("pallas::vp_topp_cand_mass", vp_topp_cand_mass)
        op.register_fake(
            lambda probs_pad, thresholds: torch.empty(
                thresholds.shape[0],
                probs_pad.shape[0],
                dtype=torch.float32,
                device=probs_pad.device,
            )
        )
        _CAND_MASS_OP = op
    return _CAND_MASS_OP


def get_vp_post_topp_race_and_mass_op() -> Any:
    """Torch op `(probs_pad, eff_thr, local_excl, rng_key, meta) -> [m, 4] f32`."""
    global _POST_TOPP_OP
    if _POST_TOPP_OP is None:
        import torch
        from torch_tpu._internal import pallas

        op = pallas.jax_op(
            "pallas::vp_post_topp_race_and_mass", vp_post_topp_race_and_mass
        )
        op.register_fake(
            lambda probs_pad, eff_thr, local_excl, rng_key, meta: torch.empty(
                probs_pad.shape[0], 4, dtype=torch.float32, device=probs_pad.device
            )
        )
        _POST_TOPP_OP = op
    return _POST_TOPP_OP


def prebuild_vp_spec_verify_ops() -> None:
    """Register both `pallas.jax_op`s outside `torch.compile` traces."""
    get_vp_topp_cand_mass_op()
    get_vp_post_topp_race_and_mass_op()
