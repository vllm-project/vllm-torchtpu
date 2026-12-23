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
"""Kimi-K3 prefill as pipeline stages: each host's 8 cores run a contiguous
run of whole 4-layer groups (``STAGE_LAYERS``) over the window, sequence
parallel over the stage (SP8).

A stage rank holds 12 of the 96 attention heads as four 3-head groups (each
a TP32 rank's shard and layout) and, EP4 x TP2, its chip's 224 experts over
its core's half of the intermediate (``rank_loader.iter_prefill_stage_rank``).
The layers are the slice program's, over the stage mesh:

* KDA (``make_kda_layer_stage``): the slice layer's pipeline (window
  all-gather and output-projection reduce-scatter under the delta rule)
  over the rank's four head groups, one group after another;
* MLA (``make_mla_layer_stage``): projections down to the query and KV
  latents and through the output gate on the rank's own rows, the latents'
  all-gather, attention at the rank's 12 heads, then an all-to-all back to
  the rows' ranks and the output projection of every head;
* MoE: sequence-parallel routing, the latent all-gather, then the chip's
  routed experts over every token with their reduce-scatter ring in the
  fused expert pipeline (``make_moe_layer_stage``; above 8K the SparseCore
  path, ``make_moe_fused_sp_repacked``).

A stage's ops take and return the residual stream and the residual block
snapshots (``prefix``, ``blocks``); stage boundaries are block boundaries,
so the next stage continues from them.
"""

from __future__ import annotations

import contextlib
import functools
from typing import cast

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.megakernel.kimi_k3.dsa import STAGE_DSA_FAMILIES
from vllm_torchtpu.megakernel.kimi_k3.kernels import (
    dsa_cache,
    dsa_prefill,
    dsa_prefill_select,
    dsa_prefix_exchange,
    kda_mxu,
    mla_sparse_prefill,
    xla_forms,
)
from vllm_torchtpu.megakernel.kimi_k3.kernels import prefill_megakernel as k
from vllm_torchtpu.megakernel.kimi_k3.kernels.rank_loader import (
    STAGE_HEAD_GROUPS,
    stage_slots,
)
from vllm_torchtpu.megakernel.kimi_k3.layout import (  # noqa: F401
    PIPELINE_STAGE_LAYERS,
    STAGE_LAYERS,
    STAGE_SPLIT,
)

GROUP_HEADS = 3  # heads per head group: one TP32 rank's shard
# Grid step weights of the KDA tile shares (``_kda_tile_shares``).
KDA_SHARE_IDLE = 1  # every step
KDA_SHARE_RING = 3  # each ring (all-gather, reduce-scatter) whose hop the step waits for
KDA_SHARE_NORM = 2  # less, where the step also normalizes a stripe
# 1: the KDA layer runs every product as explicit MXU ops (``kda_mxu``, TPU only),
# the forms an interleave of its latency-bound chains with the projection needs.
KDA_EXPLICIT_MXU = 1
# The KDA tile pairs' overlap of their products (``k.KdaPairSchedule``).
KDA_EARLY_COLUMNS = 1024  # q, k and v's first 256
KDA_INPUT_BEHIND = 6
KDA_OUTPUT_BEHIND = 4
KDA_OUTPUT_LEAD = 8
KDA_EARLY_POPS_FIRST = 1
KDA_EARLY_POPS_AFTER = 6
# The LLO scheduler's room for potential register dependencies in the KDA layer
# kernel (Mosaic flag): 3 packs it into fewer bundles than libtpu's default.
KDA_REGISTER_DEPENDENCY_ROOM = 3


def _phase(name):
    """Decorate a kernel phase with an XProf scope (KernelConfig.phase_scopes)."""

    def wrap(function):
        @functools.wraps(function)
        def scoped(*args, **kwargs):
            scope = jax.named_scope(name) if k._config().phase_scopes else contextlib.nullcontext()
            with scope:
                return function(*args, **kwargs)

        return scoped

    return wrap


def _kda_unit(blocks):
    """SP blocks per pipelined KDA unit: the largest divisor of ``blocks``
    up to 4 that leaves at least two units (each unit reloads the head
    groups' weights; more units shorten the pipeline's fill and drain)."""
    return max(u for u in range(1, 5) if blocks % u == 0 and (blocks // u >= 2 or u == 1))


def _kda_edge_units(blocks, ring):
    """SP blocks of each pipelined KDA unit: one block first and last (the
    all-gather's fill and the reduce-scatter's drain take one block's ring
    steps), the blocks between in units of up to ``_kda_unit(blocks)``
    blocks, the larger ones in the middle, or first where the reduce-scatter
    would otherwise start less than two grid steps after the last stripe's
    normalization (both use the pool, and a peer's first send of a block
    waits for no credit). ``None`` below three blocks or where neither order
    allows that."""
    if blocks < 3:
        return None
    middle = blocks - 2
    count = -(-middle // _kda_unit(blocks))
    extra = middle % count
    for left in ((count - extra) // 2, 0):
        sizes = (1, *(middle // count + (left <= i < left + extra) for i in range(count)), 1)
        if (sizes[0] + sizes[1]) * ring >= blocks + 2:
            return sizes
    return None


def _kda_phase_lengths(sizes):
    """Block steps of each phase of a KDA layer over units of ``sizes`` blocks:
    phase ``p`` gathers unit ``p`` in its first block steps, attends unit
    ``p - 1`` and reduces unit ``p - 2`` in its last block steps, a block a
    block step for the ring steps."""
    count = len(sizes)
    return tuple(max(sizes[p] if p < count else 0, sizes[p - 2] if p >= 2 else 0)
                 for p in range(count + 2))


def _kda_edge_schedule(step, sizes, *, ring, block_tiles):
    """Grid step ``step``'s work in a KDA layer over units of ``sizes`` blocks
    (``_kda_edge_units``) in the phases of ``_kda_phase_lengths``: ``(unit,
    unit_tiles, unit_base, gathering, gather_block, reducing,
    reduce_block)``: the unit attended (its tiles and first tile, a head
    group's), and whether and which block's ring step ``step % ring`` the
    all-gather and the reduce-scatter run."""
    units, lengths = len(sizes), _kda_phase_lengths(sizes)
    firsts = [sum(sizes[:u]) for u in range(units)]
    phase_firsts = [sum(lengths[:p]) for p in range(units + 2)]
    block_step = step // ring
    phase = sum((block_step >= first).astype(jnp.int32) for first in phase_firsts[1:])

    def by_phase(value):  # value(p) at the step's phase
        result = value(0)
        for p in range(1, units + 2):
            result = jnp.where(phase == p, value(p), result)
        return result

    def unit_value(table, u):  # the static table's entry of unit u (0 past the units)
        return table[u] if 0 <= u < units else 0

    current = jnp.maximum(phase - 1, 0)
    unit_tiles = by_phase(lambda p: jnp.int32(unit_value(sizes, p - 1) * block_tiles))
    unit_base = by_phase(lambda p: jnp.int32(unit_value(firsts, p - 1) * block_tiles))
    offset = block_step - by_phase(lambda p: jnp.int32(phase_firsts[p]))
    gathering = offset < by_phase(lambda p: jnp.int32(unit_value(sizes, p)))
    gather_block = by_phase(lambda p: jnp.int32(unit_value(firsts, p))) + offset
    # Right-aligned: the reduced unit's deferred last-pair partials land in the phase's first block steps.
    reduce_first = by_phase(lambda p: jnp.int32(lengths[p] - unit_value(sizes, p - 2)))
    reducing = (offset >= reduce_first) & (offset < by_phase(lambda p: jnp.int32(lengths[p])))
    reduce_block = by_phase(lambda p: jnp.int32(unit_value(firsts, p - 2))) + offset - reduce_first
    return current, unit_tiles, unit_base, gathering, gather_block, reducing, reduce_block


def _kda_edge_table(sizes, steps, *, ring, block_tiles):
    """``_kda_edge_schedule`` of each of ``steps`` grid steps, then the
    ``reducing`` and ``reduce_block`` of the step after it: ``[9, steps]``
    int32, which a grid step reads instead of computing its schedule."""
    with jax.ensure_compile_time_eval():
        values = _kda_edge_schedule(jnp.arange(steps + 1, dtype=jnp.int32), sizes, ring=ring, block_tiles=block_tiles)
        rows = [value[:steps] for value in values] + [value[1:] for value in values[-2:]]
        return jnp.stack([row.astype(jnp.int32) for row in rows])


def _kda_tile_shares(sizes, lengths, *, ring, blocks, block_tiles, groups):
    """``(lo, hi)``: each grid step's share ``[lo, hi)`` of the ``groups *
    block_tiles * sizes[p - 1]`` tiles that phase ``p`` (``lengths[p]``
    block steps) attends, split by step weight: a step's tiles are what its
    ring hop waits overlap, so a step waiting for a hop (every ring step but
    a block's first) weighs ``KDA_SHARE_RING`` more for each of the
    all-gather and the reduce-scatter, less ``KDA_SHARE_NORM`` where it also
    normalizes a stripe (steps under ``blocks``). Only which step runs a
    tile changes; the tiles and their order do not."""
    count, lo, hi = len(sizes), [], []
    for p, length in enumerate(lengths):
        tiles = groups * block_tiles * sizes[p - 1] if 1 <= p <= count else 0
        rings = [(b < (sizes[p] if p < count else 0)) + (b >= length - (sizes[p - 2] if p >= 2 else 0))
                 for b in range(length)]
        first = len(lo)
        weights = [KDA_SHARE_IDLE + max(KDA_SHARE_RING * rings[i // ring] * (i % ring > 0)
                                        - KDA_SHARE_NORM * (first + i < blocks), 0)
                   for i in range(length * ring)]
        done, total = 0, sum(weights)
        for weight in weights:
            lo.append(done * tiles // total)
            done += weight
            hi.append(done * tiles // total)
    return lo, hi


def _kda_group_orders(step, lo, hi, unit_tiles):
    """``(first, end)``: the head-group orders of grid step ``step`` that do
    work: those with tiles in its share ``[lo, hi)`` (``unit_tiles`` a
    group's, 0 outside the attending phases), and order 0 at step 0, which
    starts the weight copies. Another order's iteration does nothing."""
    some = hi > lo
    per_group = jnp.maximum(unit_tiles, 1)
    return (jnp.where(some, lo // per_group, 0),
            jnp.where(some, (hi - 1) // per_group + 1, jnp.asarray(step == 0, jnp.int32)))


def _kda_continued_units(sizes, lengths, shares, *, ring, block_tiles, groups):
    """The units whose last head group's block hands its tile pipeline to the
    same group's block in the next unit (``kda_prefill_tiled_body``'s
    ``continuing``): those whose last pair's even tile, which starts loading
    the next unit's first rows, runs after that unit's first block is
    gathered, and whose last pair's partials, stored at the next unit's
    second pair, are in place before the reduce-scatter's first read of
    their block (a grid step before it reduces that block)."""
    lo, hi = shares
    firsts = [sum(lengths[:p]) * ring for p in range(len(lengths))]  # each phase's first grid step

    def step_of(phase, tile):  # the grid step attending phase ``phase``'s tile ``tile``
        return next(s for s in range(firsts[phase], firsts[phase] + lengths[phase] * ring) if lo[s] <= tile < hi[s])

    continued = []
    for u in range(len(sizes) - 1):  # phase u + 1 attends unit u and gathers unit u + 1
        loads = step_of(u + 1, groups * sizes[u] * block_tiles - 2)
        stores = step_of(u + 2, 2)
        reads = firsts[u + 2] + (lengths[u + 2] - 1) * ring - 1  # the reduce runs in the phase's last block steps
        if loads >= firsts[u + 1] + ring and stores <= reads:
            continued.append(u)
    return tuple(continued)


def _kda_mix_shapes(stripe):
    """The pool views of ``mixture_norm_resident_body`` over one stripe: its
    prefix slots, every active block's rows, its output slots, the FP32 sum."""
    return (
        ((2, stripe, 7168), jnp.bfloat16),
        ((2, 8, stripe, 7168), jnp.bfloat16),
        ((2, stripe, 7168), jnp.bfloat16),
        ((stripe, 7168), jnp.float32),
    )


def _kda_layer_kernel(
    slot_ref, segment_ref, active_ref, tables_ref, length_ref, replace_ref, shares_ref, gather_rows_ref,
    prefix_ref, blocks_ref, folded_ref, norm_ref,
    gate_family_ref, fb_family_ref, proj_family_ref, conv_family_ref,
    alog_family_ref, dt_family_ref, kda_norm_family_ref, rate_family_ref,
    rec_in_ref, hist_in_ref, output_family_ref,
    normalized_ref, gathered_ref, attended_ref, rec_out_ref, hist_out_ref,
    final_ref, rec_at_ref, hist_at_ref, partial_ref,
    pool, *scratch, eps, count, blocks, unit, unit_sizes=None, continues=(), explicit=False,
):
    """One KDA layer of a stage rank's four head groups, pipelined like the
    slice layer (``k._kda_layer_body``) over units of ``unit`` SP blocks:
    grid step ``s`` runs ring step ``s % ring`` of block ``s // ring``'s
    window all-gather, the share ``shares_ref[:2, s]`` (``_kda_tile_shares``)
    of unit ``s // (ring * unit) - 1``'s KDA tiles and the reduce-scatter of
    block ``s // ring - 2 * unit`` (whose
    first partial reads start a grid step early: ``k._half_reduce_step``'s
    ``deferred``). A unit runs one head group after another (the order
    reversed every other unit, so a group's weights stay loaded across the
    boundary), each group writing its own output-projection partials
    (``partial_ref`` ``[4, T, hidden]``), which the reduce-scatter sums.
    ``unit_sizes`` (``_kda_edge_units``): units of these many blocks
    instead, in the phases of ``_kda_phase_lengths``; each head group runs
    the same tiles in the same order, and ``shares_ref[2:, s]`` holds step
    ``s``'s schedule (``_kda_edge_table``). Every rank's head groups' update-rate
    columns sit in one ``[hidden, 128]`` weight (``rank_loader.kda_rate_weight``:
    rank r's group g at lanes ``3 (4 r + g)``): the rank computes every
    group's update rates of its rows as it normalizes them, and they travel
    with the rows (``kda_prefill_tiled_body``'s ``rates``). The next
    group's weights load under each group's last tile of a unit and the
    first group's from step 0 (``kda_prefill_tiled_body``'s
    ``next_group``); the units ``continues`` (``_kda_continued_units``)
    hand their last group's tile pipeline to the next unit. ``explicit``:
    every product runs as an explicit MXU form (``kda_mxu``; Mosaic refuses
    them beside high-level dots)."""
    slot = slot_ref[0]
    n = tables_ref.shape[-1]
    ring = k.half_steps(n)
    step = pl.program_id(1)
    stripe = k.window_stripe(prefix_ref.shape[0])
    (features_vmem, features_sem, rate_w_vmem, rates_vmem, *pair_vmem), scratch = scratch[-14:], scratch[:-14]
    mix_small, gather_sems = scratch[:6], scratch[6:9]
    reduce_sems, projection_scratch = scratch[9:14], scratch[14:17]
    gate_w_vmem, rec_vmem, hist_vmem, kda_scratch = scratch[17], scratch[18], scratch[19], scratch[20:]
    groups = STAGE_HEAD_GROUPS
    width = GROUP_HEADS * 128
    mxu = kda_mxu.Mxu() if explicit else None

    def views(shapes):  # the shared pool: the mixture, then the projection ring
        offset, result = 0, []
        for shape, dtype in shapes:
            size = k.pool_alias.storage_size(shape, jnp.dtype(dtype))
            result.append(k.pool_alias.view(
                pool.at[pl.ds(offset // 128, size // 128), :], shape, dtype))
            offset += size
        return result

    def features_copy(b):  # stripe b's gate compression and update rates -> its rows' last 256 columns
        return pltpu.make_async_copy(features_vmem, normalized_ref.at[pl.ds(b * stripe, stripe), 7168:], features_sem)

    @pl.when(step < blocks)
    @_phase("kda_normalize")
    def normalize():
        mix = views(_kda_mix_shapes(stripe))
        # One pipeline over the steps: the pool is the reduce's only from step blocks + 1; stripe 0's
        # store is awaited in its own step, stripe b >= 1's by step b + 2 <= ring * b, where block b's
        # gather starts.
        k.mixture_norm_resident_body(
            active_ref, prefix_ref, blocks_ref, folded_ref, norm_ref, normalized_ref.at[:, :7168],
            *mix, *mix_small, tile=stripe, eps=eps, chained=step,
        )

        @pl.when(step == 0)
        def load_weights():
            copies = [pltpu.make_async_copy(family.at[slot], vmem, kda_scratch[-1].at[i]) for i, (family, vmem)
                      in enumerate(((gate_family_ref, gate_w_vmem), (rate_family_ref, rate_w_vmem)))]
            for copy in copies:
                copy.start()
            for copy in copies:
                copy.wait()

        # The gate compression and every group's update rates of the rank's rows travel with them. A 128-column
        # product sums each rate as the 1664-column input projection sums its last 128 columns (the same FP32
        # partials in the same order), and each output row and column of it depends on that row and column only.
        # Stripe b's copy is awaited where stripe b + 1 reuses the buffer (the last stripe's at step ``blocks``),
        # before block b's gather at step ring * b; stripe 0's at once, as block 0's gather starts in this step.
        pl.when(step > 1)(lambda: features_copy(step - 1).wait())
        for half, weight in enumerate((gate_w_vmem, rate_w_vmem)):
            columns = pl.ds(128 * half, 128)
            if mxu is None:
                features_vmem[:, columns] = k._dot(mix[2][step % 2], weight[...]).astype(jnp.bfloat16)
            else:
                def store(_, value, columns=columns):
                    features_vmem[:, columns] = value[:, :128].astype(jnp.bfloat16)
                mxu.narrow(lambda kt: mix[2][step % 2, :, pl.ds(kt * 256, 256)], weight, store, rows=stripe)
        features_copy(step).start()
        pl.when(step == 0)(lambda: features_copy(0).wait())

    if blocks > 1:
        @pl.when(step == blocks)
        def features_landed():
            features_copy(blocks - 1).wait()

    @_phase("kda_gather")
    def gather(block):
        k._half_gather_step(tables_ref, normalized_ref, gathered_ref, *gather_sems, step=step % ring, block=block,
                            owner_rows=gather_rows_ref)

    # The pipeline's fill waits for the first block's ring: its first sends leave before the rest of step 0's
    # setup (the first group's weight copies).
    @pl.when(step == 0)
    def start_window():
        k._ring_enter(tables_ref, jax.lax.axis_index("k3_sp"))  # after the first stripe: before any remote copy
        gather(0)

    if unit_sizes is None:
        units = blocks // unit
        unit_tiles = n * stripe * unit // 128  # one head group's tiles in a unit
        current = jnp.maximum(step // (ring * unit) - 1, 0)
    else:
        units = len(unit_sizes)
        current, unit_tiles, unit_base, gathering, gather_block, reducing, reduce_block = (
            shares_ref[2 + i, step] for i in range(7))
        gathering, reducing = gathering > 0, reducing > 0
    lo, hi = shares_ref[0, step], shares_ref[1, step]

    def handing(u):  # whether unit u is one of ``continues``
        among = jnp.bool_(False)
        for c in continues:
            among |= u == c
        return among

    # One call site for the KDA tile (instruction memory).
    @pl.loop(*_kda_group_orders(step, lo, hi, unit_tiles))
    @_phase("kda_tiles")
    def head_group(order):
        g = jnp.where(current % 2 == 0, order, groups - 1 - order)
        begin = jnp.clip(lo - order * unit_tiles, 0, unit_tiles)
        end = jnp.clip(hi - order * unit_tiles, 0, unit_tiles)
        starts = (begin == 0) & (end > 0)
        base = current * unit_tiles if unit_sizes is None else unit_base
        heads = pl.ds(g * width, width)
        tile_scratch = (*kda_scratch[:8], rec_vmem.at[g], hist_vmem.at[g], *kda_scratch[8:])
        tiles = (base + begin, base + end, starts & (current == 0),
                 (end == unit_tiles) & (begin < end) & (current == units - 1))
        landed = starts & ((current == 0) | (order > 0))
        following = jnp.minimum(order + 1, groups - 1)
        g_next = jnp.where(current % 2 == 0, following, groups - 1 - following)
        next_refs = tuple(family.at[slot, g_next] for family in (
            fb_family_ref, proj_family_ref, conv_family_ref, alog_family_ref, dt_family_ref,
            kda_norm_family_ref)) + (output_family_ref.at[slot, pl.ds(g_next * width, width)],)
        tiles += ((step == 0) & (order == 0), landed)
        preceding = jnp.maximum(order - 1, 0)
        g_preceding = jnp.where(current % 2 == 0, preceding, groups - 1 - preceding)
        continuing = (order == groups - 1) & handing(current)
        continued = (order == 0) & handing(current - 1)
        next_group = (next_refs, order < groups - 1, order > 0, partial_ref.at[g_preceding], continuing, continued)
        k.kda_prefill_tiled_body(
            gathered_ref, fb_family_ref.at[slot, g], proj_family_ref.at[slot, g],
            conv_family_ref.at[slot, g], alog_family_ref.at[slot, g], dt_family_ref.at[slot, g],
            kda_norm_family_ref.at[slot, g], rec_in_ref.at[:, g], hist_in_ref.at[:, g],
            attended_ref.at[:, heads], rec_out_ref.at[:, g], hist_out_ref.at[:, g],
            *tile_scratch,
            tile=128, decay_lower_bound=-5.0, epsilon=eps,
            checkpoint=(rec_at_ref.at[:, g], hist_at_ref.at[:, g]),
            segments=(segment_ref, count),
            tiles=tiles,
            block_tiles=unit_tiles if unit_sizes is None else (base, unit_tiles),
            projection=(output_family_ref.at[slot, heads], projection_scratch[0],
                        partial_ref.at[g], *projection_scratch[1:]),
            rates=(rates_vmem, order == 0, g, groups, GROUP_HEADS * groups * jax.lax.axis_index("k3_sp")),
            next_group=next_group,
            pair_bufs=pair_vmem,
            pair_schedule=k.KdaPairSchedule(KDA_EARLY_COLUMNS, KDA_INPUT_BEHIND, KDA_OUTPUT_BEHIND, KDA_OUTPUT_LEAD,
                                            KDA_EARLY_POPS_FIRST, KDA_EARLY_POPS_AFTER),
            mxu=mxu,
        )

    def prefetch(starts, reduced):  # the next grid step starts reducing block ``reduced``
        @pl.when(starts)
        def first_reads():
            local_bufs = views(k._kda_reduce_shapes(stripe, (groups,)))[0]
            k._half_reduce_prefetch(tables_ref, partial_ref, reduce_sems[0], local_bufs, block=reduced)

    if unit_sizes is not None:
        pl.when(gathering & (step > 0))(lambda: gather(gather_block))

        @pl.when(reducing)
        @_phase("kda_reduce")
        def reduce_unit():
            k._half_reduce_step(
                tables_ref, length_ref, partial_ref, prefix_ref, final_ref,
                *reduce_sems, *views(k._kda_reduce_shapes(stripe, (groups,))),
                step=step % ring, block=reduce_block, replace=replace_ref[0] > 0,
                deferred=(reduce_block == 0, reduce_block == blocks - 1),
            )

        next_reducing, next_block = shares_ref[9, step] > 0, shares_ref[10, step]
        prefetch(((step + 1) % ring == 0) & next_reducing, next_block)
        return

    block = step // ring

    pl.when((block < blocks) & (step > 0))(lambda: gather(block))

    @pl.when(block >= 2 * unit)
    @_phase("kda_reduce")
    def reduce():
        k._half_reduce_step(
            tables_ref, length_ref, partial_ref, prefix_ref, final_ref,
            *reduce_sems, *views(k._kda_reduce_shapes(stripe, (groups,))),
            step=step % ring, block=block - 2 * unit, replace=replace_ref[0] > 0,
            deferred=(block - 2 * unit == 0, block - 2 * unit == blocks - 1),
        )

    next_block = (step + 1) // ring
    prefetch(((step + 1) % ring == 0) & (next_block >= 2 * unit) & (next_block < blocks + 2 * unit),
             next_block - 2 * unit)


def make_kda_layer_stage(mesh, *, seq_len, segments, collective_id=38, eps=1e-5, in_place=False,
                         explicit=None):
    """One KDA layer of a stage over a packed window of ``segments``
    sequences as one Pallas call (``_kda_layer_kernel``). ``run(prefix,
    blocks, attn_res, attn_norm, families, rec, hist, active, length, slot,
    segment_desc, replace)`` returns ``(output, rec, hist, rec_at,
    hist_at)``: the new residual rows and the stage rank's head groups'
    states (``[n, segments, 4, ...]``), ``*_at`` at each sequence's
    checkpoint. ``replace``: the layer starts a residual block, its
    attention output replaces the partial sum. ``in_place``: the output
    rows overwrite ``prefix``'s buffer (each SP block's residual rows are
    read, by its normalization and its reduce-scatter, before that block's
    output rows are written: the reduce-scatter starts after the last
    normalization, which the schedule check below requires). ``explicit``
    (default ``KDA_EXPLICIT_MXU``): ``_kda_layer_kernel``'s."""
    n = k.check_mesh(mesh, "stage KDA")
    explicit = bool(KDA_EXPLICIT_MXU) if explicit is None else explicit
    k.check_window(seq_len, "stage KDA", n)
    if not segments:
        raise ValueError("the KDA layer runs packed windows")
    groups = STAGE_HEAD_GROUPS
    rows, width = seq_len // n, 7168
    stripe = k.window_stripe(rows)
    blocks = rows // stripe
    if n * stripe // 128 % 2:
        raise ValueError("the stage KDA layer projects tile pairs: an SP block must hold whole pairs of 128-row tiles")
    if n * stripe // 128 < 4:
        raise ValueError("the stage KDA layer pipelines head groups across blocks of at least two tile pairs")
    if n * groups * GROUP_HEADS > 128:
        raise ValueError("the stage KDA layer's update-rate weight holds every rank's head groups in 128 lanes")
    unit = _kda_unit(blocks)
    unit_sizes = _kda_edge_units(blocks, k.half_steps(n))
    if unit_sizes is None and 2 * unit * k.half_steps(n) < blocks + 2:
        raise ValueError(f"the stage KDA layer can't pipeline {blocks} SP blocks: its reduce-scatter would "
                         "start less than two grid steps after the window's normalization")
    sizes = (unit,) * (blocks // unit) if unit_sizes is None else unit_sizes
    lengths = (unit,) * (len(sizes) + 2) if unit_sizes is None else _kda_phase_lengths(unit_sizes)
    block_steps = sum(lengths)
    unit_rows = (unit if unit_sizes is None else max(unit_sizes)) * n * stripe  # a unit's window rows
    tables = k.mesh_ring_tables(mesh)
    gather_rows = jnp.asarray(k.half_gather_rows(tables, stripe))
    tables = jnp.asarray(tables, jnp.int32)
    shares = _kda_tile_shares(sizes, lengths, ring=k.half_steps(n), blocks=blocks,
                              block_tiles=n * stripe // 128, groups=groups)
    continues = _kda_continued_units(sizes, lengths, shares, ring=k.half_steps(n), block_tiles=n * stripe // 128,
                                     groups=groups)
    shares = jnp.asarray(shares, jnp.int32)
    if unit_sizes is not None:
        shares = jnp.concatenate([shares, _kda_edge_table(unit_sizes, shares.shape[1], ring=k.half_steps(n),
                                                          block_tiles=n * stripe // 128)])
    streams = len(k._half_ring_streams(width))
    pool_bytes = max(
        sum(k.pool_alias.storage_size(shape, jnp.dtype(dtype))
            for shape, dtype in shapes)
        for shapes in (_kda_mix_shapes(stripe), k._kda_reduce_shapes(stripe, (groups,)))
    )
    shapes = (
        jax.ShapeDtypeStruct((128, 384), jnp.bfloat16),
        jax.ShapeDtypeStruct((width, 1536), jnp.bfloat16),
        jax.ShapeDtypeStruct((4, 3, 3, 128), jnp.float32),
        jax.ShapeDtypeStruct((3, 1), jnp.float32),
        jax.ShapeDtypeStruct((3, 128), jnp.float32),
        jax.ShapeDtypeStruct((8, 128), jnp.float32),
    )
    kda_scratch = k.kda_prefill_tiled_scratch_shapes(width + 256, 128, *shapes)
    scratch = (
        pltpu.VMEM((pool_bytes // 128, 128), jnp.uint8),
        *k.mixture_norm_resident_scratch_shapes(width, stripe)[4:],
        pltpu.SemaphoreType.DMA((streams,)),  # the window all-gather
        pltpu.SemaphoreType.DMA((streams,)),
        pltpu.SemaphoreType.DMA,
        pltpu.SemaphoreType.DMA((2, streams)),  # the reduce-scatter
        pltpu.SemaphoreType.DMA((streams,)),
        pltpu.SemaphoreType.DMA((2, streams)),
        pltpu.SemaphoreType.REGULAR((streams,)),
        pltpu.SemaphoreType.DMA,
        pltpu.VMEM((GROUP_HEADS * 128, width), jnp.bfloat16),  # a group's output projection
        pltpu.VMEM((2, 128, width), jnp.bfloat16),  # its partials
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.VMEM((width, 128), jnp.bfloat16),  # the gate compression weight
        pltpu.VMEM((groups, 3, 128, 128), jnp.float32),  # each group's recurrent state
        pltpu.VMEM((groups, 3, 3, 3, 128), jnp.bfloat16),  # and convolution history
        *kda_scratch[:8], *kda_scratch[10:],
        pltpu.VMEM((stripe, 256), jnp.bfloat16),  # a stripe's gate compression and update rates
        pltpu.SemaphoreType.DMA,  # and their copy into the normalized rows
        pltpu.VMEM((width, 128), jnp.bfloat16),  # the groups' update-rate weight
        pltpu.VMEM((unit_rows, 128), jnp.bfloat16),  # a unit's update rates
        pltpu.VMEM((2, 128, 4 * GROUP_HEADS * 128), jnp.bfloat16),  # a tile pair's input projection
        pltpu.VMEM((2, 128, GROUP_HEADS * 128), jnp.bfloat16),  # and gate
        *k.kda_pair_prepared_scratch_shapes(128),  # its state-independent chunk work
        pltpu.VMEM((3, 3, GROUP_HEADS, 128), jnp.bfloat16),  # the odd tile's convolution history
    )
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    state = (segments, groups)
    output_shapes = (
        jax.ShapeDtypeStruct((rows, width + 256), jnp.bfloat16),  # the rows, gate compression, update rates
        jax.ShapeDtypeStruct((seq_len, width + 256), jnp.bfloat16),
        jax.ShapeDtypeStruct((seq_len, groups * GROUP_HEADS * 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((*state, 3, 128, 128), jnp.float32),
        jax.ShapeDtypeStruct((*state, 3, 3, 3, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((rows, width), jnp.bfloat16),
        jax.ShapeDtypeStruct((*state, 3, 128, 128), jnp.float32),
        jax.ShapeDtypeStruct((*state, 3, 3, 3, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((groups, seq_len, width), jnp.bfloat16),  # projection partials
    )
    call = pl.pallas_call(
        functools.partial(_kda_layer_kernel, count=segments, eps=eps, blocks=blocks, unit=unit,
                          unit_sizes=unit_sizes, continues=continues, explicit=explicit),
        out_shape=output_shapes,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=8,
            grid=(1, k.half_steps(n) * block_steps),
            in_specs=(hbm,) * 15,
            out_specs=(hbm,) * len(output_shapes),
            scratch_shapes=scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id, vmem_limit_bytes=64 * 1024**2, disable_bounds_checks=True,
            flags={"XLA_TPU_ROOM_FOR_POTENTIAL_REGISTER_DEPENDENCY": KDA_REGISTER_DEPENDENCY_ROOM},
        ),
        name="kimi_prefill_stage_kda_layer",
        input_output_aliases={8: 5} if in_place else {},  # prefix -> the output rows
    )

    def local(prefix, blocks, folded, norm, families, rec, hist, active, length, slot,
              segment_desc, replace):
        w = {name: value[0] for name, value in families.items()}
        outputs = call(
            slot, segment_desc, active, tables, length, replace, shares, gather_rows,
            prefix[0], blocks[0], folded[0], norm[0],
            w["k_gate"], w["k_fb"], w["k_projection"], w["k_conv"],
            w["k_a_log"], w["k_dt"], w["k_norm"], w["k_rates"], rec[0], hist[0], w["k_o"],
        )
        _, _, _, new_rec, new_hist, final, rec_at, hist_at, _ = outputs
        return tuple(value[None] for value in (final, new_rec, new_hist, rec_at, hist_at))

    sharded, replicated = P("k3_sp"), P()
    return jax.jit(jax.shard_map(
        local, mesh=mesh,
        in_specs=(sharded,) * 7 + (replicated,) * 5,
        out_specs=(sharded,) * 5, check_vma=False,
    ))


MLA_PACKED = 2176  # gathered lanes: query latent 1536, compressed KV 576, padding
# Windows whose sparse rows absorb their queries in mla_sparse_prefill's Pallas kernel: those where it
# replays XLA's MXU program for the einsum at 96 heads a rank (compared in deviceless tpu7x LLO, libtpu
# 0.0.50; recheck after a compiler upgrade or a head count change).
MLA_ABSORB_KERNEL_WINDOWS = frozenset({8192})
MLA_ABSORB_HEADS = 2  # heads per step of that kernel
# Windows whose sparse rows take W_UV's product in mla_sparse_prefill.value_up_kernel at 1024 rows a rank:
# those where it sums K as XLA's fusion of the einsum does on device at 96 heads (found by an on-device
# comparison of replayed orders against the fusion's outputs, libtpu 0.0.50; recheck after a compiler upgrade).
MLA_VALUE_KERNEL_WINDOWS = frozenset({8192})
# MLA families the stage group ops take as their layer's own weight (``[n, ...]``), not stacked: the
# attention's cond takes them as operands, and a slice of a stacked family is copied out for it.
MLA_LAYER_FAMILIES = ("m_qb", "m_kb")
# Layer-own weights the stage group ops also take, each a family's transpose (made once per layer): the
# up-projection as the absorb and W_UV kernels read it (``[n, 96 * 256, 512]``), which XLA would otherwise
# relay out from ``m_kb`` (25 MB) in every MLA layer.
MLA_LAYER_TRANSPOSED = {"m_kb_t": "m_kb"}


def _dsa_selection(dsa, w, x, query_latent, window_keys, index_pages, order, segment_desc, length, positions,
                   *, segments, seq_len, capacity, ranks, stripe, debug=False, own_rows=False, index_products=None):
    """Kimi-K3.1's selection for the stage MLA layer's flash kernel
    (``mla_flash_prefill_packed``'s ``select`` and ``dense``): this rank's
    rows (window ``positions``) score the ``[arena | window]`` candidates,
    the arena's from the gathered ``index_pages`` (``[slots, P + 32, 128]``)
    in the latents' arena ``order``, each page's in its token order as
    ``expand_prefix_pages`` keeps the latents' (arena column ``c``: token ``c
    % P`` of slot ``order[1 + c // P]``), the window's from its ``window_keys``
    (``[T, 128]``); each takes its top ``index_topk``
    (``dsa_prefill_select.select_words``, bounded by each sequence's real
    context) and the packed words are exchanged. Windows whose rows all hold
    at most ``index_topk`` candidates run dense (nothing scored). With
    ``own_rows`` the words stay this rank's rows' (``[R, W]``, no exchange)
    and a dense window writes every candidate's
    (``mla_sparse_prefill.valid_words``), the words the attention reads.
    ``index_products``: ``dsa_prefill.index_query``'s ``products``. ``debug``
    also returns the rows' ``q`` and ``w``, every candidate key (``keys``,
    ``[C + T, 128]``) and their ``scores`` (``[R, C + T]``,
    ``dsa_prefill.candidate_scores``, whatever the branch)."""
    topk = dsa.index_topk
    desc = segment_desc[:5 * segments]
    cached = desc[4 * segments:]
    dense = jnp.all(cached + desc[segments:2 * segments] <= topk)
    q, weights = dsa_prefill.index_query(query_latent, w["dsa_wq"], x, w["dsa_wv"], products=index_products)

    def arena_keys():
        page = index_pages.shape[1] - dsa_cache.SCALE_ROWS
        held = index_pages[order[1:]]
        keys = dsa_cache.dequantize_index_keys(held[:, :page].reshape(capacity, 128),
                                               held[:, page:page + page // 128].reshape(capacity))
        return jnp.where((jnp.arange(capacity) < order[0] * page)[:, None], keys, 0)  # unwritten slots

    query_rows = positions.shape[0] if own_rows else seq_len

    def selected(_):
        words = dsa_prefill_select.select_words(
            q, weights, window_keys, index_pages, order, desc, length, positions, count=segments,
            capacity=capacity, topk=topk, run=stripe, words_int32=own_rows)
        if own_rows:
            return words
        return dsa_prefill_select.gather_words(words, desc, count=segments, capacity=capacity, tokens=seq_len,
                                               ranks=ranks, stripe=stripe)

    def skipped(_):
        shape = (dsa_prefill_select.word_columns(capacity, seq_len), query_rows)
        if own_rows:
            valid = mla_sparse_prefill.valid_words(desc, length, count=segments, capacity=capacity, tokens=seq_len,
                                                   rows=positions)
            return jnp.pad(valid, ((0, 0), (0, shape[0] - valid.shape[1])))
        return jnp.zeros(shape, jnp.uint32)

    words = jax.lax.cond(dense, skipped, selected, None)
    selection = dict(select=words, dense=dense.astype(jnp.int32).reshape(1), select_transposed=not own_rows)
    if debug:
        keys = jnp.concatenate((arena_keys(), window_keys))
        selection.update(q=q, w=weights, keys=keys, scores=dsa_prefill.candidate_scores(q, weights, keys))
    return selection


def _layer_index_pages(index_cache, ids, page_tokens):
    """The index-key cache ``index_cache`` (``[blocks, L, split * rows, 128]``, ``rows`` a page's key and
    exponent rows; and the layer's slot) as pages ``[pages, rows / 4, 4, 128]``, and ``ids`` (``[..., 1 + P]``:
    a count, then pages) renamed to the layer's: slicing the layer out first copies it whole."""
    cache, slot = index_cache
    rows = page_tokens + dsa_cache.SCALE_ROWS
    layers, split = cache.shape[1], cache.shape[2] // rows
    pages = ids[..., 1:]  # ids[..., 0] is the count
    ids = jnp.concatenate((ids[..., :1], (pages // split * layers + slot[0]) * split + pages % split), axis=-1)
    return cache.reshape(-1, rows // 4, 4, 128), ids


def _gathered_index_pages(index_cache, ids, desc, tables, *, count, capacity, page_tokens):
    """``gathered_prefix_pages`` of the index-key cache at its layer (``_layer_index_pages``): ``[pages, rows,
    128]``."""
    pool, ids = _layer_index_pages(index_cache, ids, page_tokens)
    gathered, _ = k.gathered_prefix_pages(pool, ids, desc, tables, "k3_sp",
                                          count=count, capacity=capacity, page_tokens=page_tokens)
    return gathered.reshape(-1, page_tokens + dsa_cache.SCALE_ROWS, 128)


def _index_page_ring(index_cache, ids, local, *, count, page_tokens):
    """The operands of the index pages' all-gather as ``prefix_page_ring.PageRing`` runs it (inside ``shard_map``):
    ``(counts [groups, ranks], ids [groups, 1 + P], pool)`` of every arena group (``ids``/``local``: this
    rank's ``[1, groups, ...]``), as ``_gathered_index_pages`` gathers each group's."""
    pool, ids = _layer_index_pages(index_cache, ids[0], page_tokens)
    every = jax.lax.all_gather(local[0], "k3_sp")  # [ranks, groups, 2 * count]: bases, token counts
    counts = jnp.sum(every[:, :, count:], axis=2).T // page_tokens
    return counts.astype(jnp.int32), ids.astype(jnp.int32), pool


def _arena_prefix(arena, arena_groups):
    """Each arena group's prefix pages and bases, ``[ranks, groups, ...]``: the window's own where one arena
    holds it."""
    if arena_groups is None:
        return arena.ids[:, None], arena.local[:, None]
    return arena.ids, arena.local


def _sparse_gather_to(table, index, end):
    """The token rows ``index[:end]`` of ``table`` on the SparseCore."""
    return k._ragged_gather_v2(table, index, jnp.int32(0), end, k.SPARSE_GATHER_SUBCHUNKS)


def _sparse_words(select, desc, length, *, segments, seq_len, capacity, positions=None):
    """The words the sparse attention reads from ``_dsa_selection``'s
    ``select`` and whether they are transposed: this rank's rows' as written,
    exchanged words through ``mla_sparse_prefill.selection_words``."""
    transposed = select["select_transposed"]
    if not transposed:
        return select["select"], transposed
    return mla_sparse_prefill.selection_words(select["select"], select["dense"], desc, length, count=segments,
                                              capacity=capacity, tokens=seq_len, transposed=transposed,
                                              rows=positions), transposed


# Windows whose sparse rows take the stage MLA layer's output side (the gate's product and sigmoid, the gated output
# projection and the residual add) in _mla_gated_output at 1024 rows a rank: those where both products sum K as XLA's
# fusions of them do on device (found by on-device comparisons of replayed orders against the fusions' outputs, libtpu
# 0.0.50; recheck after a compiler upgrade).
MLA_GATED_OUTPUT_WINDOWS = frozenset({8192})
MLA_GATE_WINDOW = 1280  # K a window of the gate's sum, the remainder last: 256-deep passes chained, then popped
MLA_GATE_COLUMNS = 256  # gate columns a step: one MXU tile, the weight block it holds; two K quarters of the output
MLA_OUTPUT_DEPTH = 128  # K quarter of the output projection: the gated rows' unit
MLA_OUTPUT_WINDOW = 3  # 256-deep MXU passes per K window of the output projection
MLA_OUTPUT_COLUMNS = 256  # output columns per step: one MXU tile, the weight block it holds
MLA_OUTPUT_CHUNK = 128  # rows per MXU accumulator
MLA_OUTPUT_MXUS = 2  # each MXU takes half the rows, its own copy of the step's weights
MLA_OUTPUT_ACCUMULATORS = 4  # per MXU: MLA_OUTPUT_CHUNK x 256 F32 each
MLA_GATED_OUTPUT_VMEM = 64 * 1024**2  # the gated rows (24 MiB) and the larger phase's buffers (~23 MiB)


def _gate_windows(hidden):
    """The gate sum's K windows: ``MLA_GATE_WINDOW`` each, the remainder last."""
    windows = [MLA_GATE_WINDOW] * (hidden // MLA_GATE_WINDOW)
    return windows + ([hidden % MLA_GATE_WINDOW] if hidden % MLA_GATE_WINDOW else [])


def _output_chunk(m, a):
    """The rows of MXU ``m``'s accumulator ``a``."""
    return pl.ds((m * MLA_OUTPUT_ACCUMULATORS + a) * MLA_OUTPUT_CHUNK, MLA_OUTPUT_CHUNK)


def _with_accumulators(body):
    """``body(accs)`` with ``MLA_OUTPUT_ACCUMULATORS`` accumulators of each MXU, cleared first."""
    def run(*flat):
        accs = [flat[m * MLA_OUTPUT_ACCUMULATORS:(m + 1) * MLA_OUTPUT_ACCUMULATORS] for m in range(MLA_OUTPUT_MXUS)]
        for acc in flat:  # the accumulators are not cleared at a call's entry
            pltpu.matmul_pop(acc)
        body(accs)

    pl.run_scoped(run, *[pltpu.ACC(m)((MLA_OUTPUT_CHUNK, 256), jnp.float32)
                         for m in range(MLA_OUTPUT_MXUS) for _ in range(MLA_OUTPUT_ACCUMULATORS)])


def _pop_into(accs, total):
    for m in range(MLA_OUTPUT_MXUS):
        for a in range(MLA_OUTPUT_ACCUMULATORS):
            total[_output_chunk(m, a)] = total[_output_chunk(m, a)] + pltpu.matmul_pop(accs[m][a])


def _mla_gate_kernel(table, x, w_gate, out, x_in, wbuf, total, staged, xsem, wsem, osem):
    """``out`` = ``sigmoid(x @ w_gate[table[0]])`` in BF16, as ``_stage_mla_output`` computes the gate: per
    ``MLA_GATE_COLUMNS`` step its weight block is pushed to both MXUs, each taking half the rows, in 256-deep passes
    chained over each ``_gate_windows`` window, popped and added to a zeroed F32 sum in ascending K; the sum is rounded
    to BF16 and its sigmoid taken as XLA's (exp2, +1, the approximate reciprocal, rounded to BF16)."""
    rows, hidden = x.shape
    layer, steps = table[0], w_gate.shape[2] // MLA_GATE_COLUMNS

    def cols(c):
        return pl.ds(pl.multiple_of(c * MLA_GATE_COLUMNS, MLA_GATE_COLUMNS), MLA_GATE_COLUMNS)

    def weight_copy(c, slot):
        return pltpu.make_async_copy(w_gate.at[layer, :, cols(c)], wbuf.at[slot], wsem.at[slot])

    def store(c, slot):
        return pltpu.make_async_copy(staged.at[slot], out.at[:, cols(c)], osem.at[slot])

    x_copy = pltpu.make_async_copy(x, x_in, xsem)
    x_copy.start()
    weight_copy(0, 0).start()
    x_copy.wait()

    def body(accs):
        @pl.loop(0, steps)
        def _(c):
            slot = c % 2
            weight_copy(c, slot).wait()

            @pl.when(c + 1 < steps)
            def _():
                weight_copy(c + 1, 1 - slot).start()

            total[...] = jnp.zeros(total.shape, total.dtype)  # XLA adds the first window to a zeroed sum
            start = 0
            for window in _gate_windows(hidden):
                for k0 in range(start, start + window, 256):
                    j = k0 // 256 % 2  # the MXU staging registers alternate with the pass's parity
                    for m in range(MLA_OUTPUT_MXUS):
                        pltpu.matmul_push_rhs(wbuf[slot, k0:k0 + 256, :], j, m)
                    for m in range(MLA_OUTPUT_MXUS):
                        for a in range(MLA_OUTPUT_ACCUMULATORS):
                            pltpu.matmul_acc_lhs(accs[m][a], x_in[_output_chunk(m, a), k0:k0 + 256],
                                                 j if a == 0 else None)
                start += window
                _pop_into(accs, total)

            pl.when(c >= 2)(lambda: store(c - 2, slot).wait())
            for t in range(rows // MLA_OUTPUT_CHUNK):
                r = pl.ds(t * MLA_OUTPUT_CHUNK, MLA_OUTPUT_CHUNK)
                gate = total[r].astype(jnp.bfloat16).astype(jnp.float32)
                staged[slot, r] = pltpu.reciprocal(1.0 + jnp.exp2(gate * -1.442695), approx=True).astype(staged.dtype)
            store(c, slot).start()

        for last in range(max(0, steps - 2), steps):
            store(last, last % 2).wait()

    _with_accumulators(body)


def _mla_gated_projection_kernel(table, gate, attended_t, w_o, prefix, mine, out, lhs, gsem, asem, wsem, psem,
                                 osem):
    """``out`` = ``prefix + where(mine, (attended * gate) @ w_o[table[0]], 0)`` in BF16, as ``_stage_mla_output``
    computes it, in two phases sharing the gated rows ``lhs`` (``[K / MLA_OUTPUT_DEPTH, rows, MLA_OUTPUT_DEPTH]``): per
    ``MLA_GATE_COLUMNS`` step the gate times the attention (rounded to BF16) into the step's two quarters of ``lhs``;
    then the output projection, per ``MLA_OUTPUT_COLUMNS`` step the weight block pushed to both MXUs in 256-deep passes,
    every ``MLA_OUTPUT_WINDOW`` passes the accumulators popped and added to a zeroed F32 sum, in ascending K."""
    rows = gate.shape[0]
    depth = attended_t.shape[0]
    quarters, layer = depth // MLA_OUTPUT_DEPTH, table[0]
    gate_steps, steps = depth // MLA_GATE_COLUMNS, w_o.shape[2] // MLA_OUTPUT_COLUMNS
    halves = MLA_GATE_COLUMNS // MLA_OUTPUT_DEPTH

    def gated_rows(gate_in, attended_in):
        def gate_cols(c):
            return pl.ds(pl.multiple_of(c * MLA_GATE_COLUMNS, MLA_GATE_COLUMNS), MLA_GATE_COLUMNS)

        def gate_copy(c, slot):
            return pltpu.make_async_copy(gate.at[:, gate_cols(c)], gate_in.at[slot], gsem.at[slot])

        def attended_copy(c, slot):
            return pltpu.make_async_copy(attended_t.at[gate_cols(c)], attended_in.at[slot], asem.at[slot])

        gate_copy(0, 0).start()
        attended_copy(0, 0).start()

        @pl.loop(0, gate_steps)
        def _(c):
            slot = c % 2

            @pl.when(c + 1 < gate_steps)
            def _():
                gate_copy(c + 1, 1 - slot).start()
                attended_copy(c + 1, 1 - slot).start()

            gate_copy(c, slot).wait()
            attended_copy(c, slot).wait()
            for t in range(rows // MLA_OUTPUT_CHUNK):
                r = pl.ds(t * MLA_OUTPUT_CHUNK, MLA_OUTPUT_CHUNK)
                for h in range(halves):
                    part = pl.ds(h * MLA_OUTPUT_DEPTH, MLA_OUTPUT_DEPTH)
                    attended = attended_in[slot, part, r].T.astype(jnp.float32)
                    lhs[halves * c + h, r] = (attended * gate_in[slot, r, part].astype(jnp.float32)).astype(lhs.dtype)

    def output_phase(wbuf, total, prefix_in, staged):
        def quarter(q):
            return pl.ds(pl.multiple_of(q * MLA_OUTPUT_DEPTH, MLA_OUTPUT_DEPTH), MLA_OUTPUT_DEPTH)

        def cols(c):
            return pl.ds(pl.multiple_of(c * MLA_OUTPUT_COLUMNS, MLA_OUTPUT_COLUMNS), MLA_OUTPUT_COLUMNS)

        def weight_copy(c, slot):
            return pltpu.make_async_copy(w_o.at[layer, :, cols(c)], wbuf.at[slot], wsem.at[slot])

        def prefix_copy(c, slot):
            return pltpu.make_async_copy(prefix.at[:, cols(c)], prefix_in.at[slot], psem.at[slot])

        def store(c, slot):
            return pltpu.make_async_copy(staged.at[slot], out.at[:, cols(c)], osem.at[slot])

        weight_copy(0, 0).start()
        prefix_copy(0, 0).start()

        def body(accs):
            @pl.loop(0, steps)
            def _(c):
                slot = c % 2
                weight_copy(c, slot).wait()

                @pl.when(c + 1 < steps)
                def _():
                    weight_copy(c + 1, 1 - slot).start()
                    prefix_copy(c + 1, 1 - slot).start()

                total[...] = jnp.zeros(total.shape, total.dtype)  # XLA adds the first window to a zeroed sum

                @pl.loop(0, quarters // 4)
                def _(p):  # two passes: the MXU staging registers alternate with the pass's parity
                    for j in range(2):
                        i = 2 * p + j
                        low, high = 2 * i, 2 * i + 1
                        w = jnp.concatenate([wbuf[slot, quarter(low)], wbuf[slot, quarter(high)]], axis=0)
                        for m in range(MLA_OUTPUT_MXUS):
                            pltpu.matmul_push_rhs(w, j, m)
                        for m in range(MLA_OUTPUT_MXUS):
                            for a in range(MLA_OUTPUT_ACCUMULATORS):
                                x_rows = jnp.concatenate([lhs[low, _output_chunk(m, a)],
                                                          lhs[high, _output_chunk(m, a)]], axis=1)
                                pltpu.matmul_acc_lhs(accs[m][a], x_rows, j if a == 0 else None)
                        pl.when(i % MLA_OUTPUT_WINDOW == MLA_OUTPUT_WINDOW - 1)(lambda: _pop_into(accs, total))

                prefix_copy(c, slot).wait()
                pl.when(c >= 2)(lambda: store(c - 2, slot).wait())
                for t in range(rows // MLA_OUTPUT_CHUNK):
                    r = pl.ds(t * MLA_OUTPUT_CHUNK, MLA_OUTPUT_CHUNK)
                    projected = jnp.where(mine[r] != 0, total[r], 0.0)
                    staged[slot, r] = (prefix_in[slot, r].astype(jnp.float32) + projected).astype(staged.dtype)
                store(c, slot).start()

            for last in range(max(0, steps - 2), steps):
                store(last, last % 2).wait()

        _with_accumulators(body)

    pl.run_scoped(gated_rows,
                  pltpu.VMEM((2, rows, MLA_GATE_COLUMNS), gate.dtype),
                  pltpu.VMEM((2, MLA_GATE_COLUMNS, rows), attended_t.dtype))
    pl.run_scoped(output_phase,
                  pltpu.VMEM((2, depth, MLA_OUTPUT_COLUMNS), w_o.dtype),
                  pltpu.VMEM((rows, MLA_OUTPUT_COLUMNS), jnp.float32),
                  pltpu.VMEM((2, rows, MLA_OUTPUT_COLUMNS), prefix.dtype),
                  pltpu.VMEM((2, rows, MLA_OUTPUT_COLUMNS), jnp.bfloat16))


def _mla_gate(x, w_gate, slot):
    """The BF16 sigmoid of ``x @ w_gate[slot]`` rounded to BF16, as the stage MLA layer computes its output gate, from
    the mixed rows ``x`` (``[rows, 7168]`` BF16) and every layer's gate projection, in one Pallas call
    (:func:`_mla_gate_kernel`). TPU only (explicit MXU ops)."""
    rows, hidden = x.shape
    depth = w_gate.shape[2]
    if x.dtype != jnp.bfloat16 or w_gate.dtype != jnp.bfloat16:
        raise ValueError("the gate kernel takes BF16 rows and weights")
    if (rows != MLA_OUTPUT_MXUS * MLA_OUTPUT_ACCUMULATORS * MLA_OUTPUT_CHUNK or depth % MLA_GATE_COLUMNS
            or any(window % 256 for window in _gate_windows(hidden))):
        raise ValueError("the gate kernel takes 1024 rows, whole MXU passes and K windows")
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    return pl.pallas_call(
        _mla_gate_kernel,
        out_shape=jax.ShapeDtypeStruct((rows, depth), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[hbm, hbm],
            out_specs=hbm,
            scratch_shapes=(
                pltpu.VMEM((rows, hidden), x.dtype),
                pltpu.VMEM((2, hidden, MLA_GATE_COLUMNS), w_gate.dtype),
                pltpu.VMEM((rows, MLA_GATE_COLUMNS), jnp.float32),
                pltpu.VMEM((2, rows, MLA_GATE_COLUMNS), jnp.bfloat16),
                pltpu.SemaphoreType.DMA(()),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
            ),
        ),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=MLA_GATED_OUTPUT_VMEM),
        name="kimi_prefill_stage_mla_gate",
    )(slot.astype(jnp.int32), x, w_gate)


def _mla_gated_output(gate, attended_t, w_o, slot, prefix, mine):
    """``_stage_mla_output``'s ``prefix + where(mine, (attended * gate) @ w_o[slot], 0)`` in BF16, from the output gate
    ``gate`` (:func:`_mla_gate`, ``[rows, 96 * 128]`` BF16), the attention ``attended_t`` (``[96 * 128, rows]`` BF16,
    as XLA lays it out for its fusion of the projection) and every layer's output projection, in one Pallas call
    (:func:`_mla_gated_projection_kernel`). TPU only (explicit MXU ops)."""
    rows, depth, width = gate.shape[0], attended_t.shape[0], w_o.shape[2]
    if any(a.dtype != jnp.bfloat16 for a in (attended_t, w_o, prefix)):
        raise ValueError("the gated output kernel takes BF16 attention, weights and residual rows")
    if (rows != MLA_OUTPUT_MXUS * MLA_OUTPUT_ACCUMULATORS * MLA_OUTPUT_CHUNK or attended_t.shape[1] != rows
            or gate.shape[1] != depth or depth % (MLA_GATE_COLUMNS * 2 * MLA_OUTPUT_WINDOW)
            or width % MLA_OUTPUT_COLUMNS):
        raise ValueError("the gated output kernel takes 1024 rows, whole MXU passes, K windows and MXU tiles")
    hbm, vmem = pl.BlockSpec(memory_space=pltpu.HBM), pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        _mla_gated_projection_kernel,
        out_shape=jax.ShapeDtypeStruct((rows, width), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[hbm, hbm, hbm, hbm, vmem],
            out_specs=hbm,
            scratch_shapes=(
                pltpu.VMEM((depth // MLA_OUTPUT_DEPTH, rows, MLA_OUTPUT_DEPTH), jnp.bfloat16),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
            ),
        ),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=MLA_GATED_OUTPUT_VMEM),
        name="kimi_prefill_stage_mla_gated_output",
    )(slot.astype(jnp.int32), gate, attended_t, w_o, prefix, mine.astype(jnp.int32)[:, None])


# Windows whose stage group ops take the MLA layer's query, KV and index-key down-projections (with their norms'
# row sums), its index query and head weight projections, its query up-projection, the MoE router and the routed
# rows' norm sums in xla_forms' kernels at 1024 rows a rank (the masked flash's query up-projection at the window's
# rows): the forms below are those of XLA's fusions of them on device (each fusion's compiled K windows and reduction
# order, read from the device's own compile; libtpu 0.0.50, O1; recheck after a compiler upgrade).
STAGE_DOT_FORM_WINDOWS = frozenset({8192})  # every path of these windows, the debug and flash ones too
# The families taken in those kernels (the others stay XLA's): any subset of q_a, kv_a, index_key, router,
# routed_sum, up (the query up-projection), index_query, head_weight, kv_sum and key_sum (all of them the default).
STAGE_DOT_FORMS = ("q_a", "kv_a", "index_key", "router", "routed_sum", "up", "index_query", "head_weight", "kv_sum",
                   "key_sum")
Q_A_WINDOW = 1280  # K window of the query down-projection
Q_A_SUM_WINDOW = 512  # its fused square sum's column window
KV_A_WINDOW = 1536  # K window of the KV down-projection
KV_A_SPLIT = 768  # K after which its first 256 columns pop each window too, the 1024-deep last one as well
INDEX_KEY_WINDOW = 768  # K window of the index key projection (its BF16 row sum in one lane tile)
ROUTER_WINDOW = 896  # K window of the router
ROUTER_SPLIT = 768  # K after which some of its tiles pop each window too (the 128-deep remainder popped alone):
ROUTER_SPLIT_ROW = 736  # the first 256 columns' rows from this one,
ROUTER_SPLIT_COLUMN = 768  # and every row of the columns from this one
ROUTED_SUM_WINDOW = 1280  # lane window of the routed rows' square sums (the MoE tail's norm)
# The index query and head weight projections take their whole K in one window. The query up-projection does too,
# the masked flash's in every MXU tile; the sparse rows' cuts its output into 640-column windows and splits the first
# 256 columns of each between the two MXUs at K 768 (the KV up-projection, the masked flash's only, stays XLA's).
Q_B_COLUMNS = 640  # output column window of the sparse rows' query up-projection
Q_B_SPLIT = 768  # K after which each window's first 256 columns pop too
KV_SUM_WINDOW = 512  # lane window of the KV latent's square sums (its norm)
KEY_SUM_WINDOW = 128  # lane window of the index key's centred square sums (its norm's variance)


def _dot_form_latents(x, families, slot, projections, *, eps, index_keys, head_weights):
    """``k.mla_latents(x, projections)``, with ``index_keys`` the index key projection's ``(F32 product, row
    sums of its BF16 values)`` (``dsa_prefill.index_keys``' ``projection``) and with ``head_weights`` the head
    weight projection's F32 product (None where XLA takes them): the same values, the ``STAGE_DOT_FORMS``
    products and sums in one ``xla_forms.dots`` call from the stacked families and the layer's ``slot``."""
    forms = {
        "q_a": ("m_qa", xla_forms.Product(Q_A_WINDOW, "squares", Q_A_SUM_WINDOW)),
        "kv_a": ("m_ka", xla_forms.Product(KV_A_WINDOW, split=KV_A_SPLIT,
                                           split_tiles=((0, xla_forms.COLUMNS, 0),))),
        "index_key": ("dsa_wk", xla_forms.Product(INDEX_KEY_WINDOW, "rounded", xla_forms.LANES)),
        "head_weight": ("dsa_wv", xla_forms.Product(x.shape[1])),
    }
    wanted = {"index_key": index_keys, "head_weight": head_weights}
    pinned = [f for f in forms if f in STAGE_DOT_FORMS and wanted.get(f, True)]

    def weight(family):
        stacked = families[forms[family][0]][0]
        pad = -stacked.shape[2] % xla_forms.LANES  # to the kernel's whole lane tiles: zero columns, products unread
        return jnp.pad(stacked, ((0, 0), (0, 0), (0, pad))) if pad else stacked

    out = {}
    if pinned:
        out = dict(zip(pinned, xla_forms.dots(x, [weight(f) for f in pinned], slot[0], [forms[f][1] for f in pinned]),
                       strict=True))
    if "q_a" in out:
        query, sums = out["q_a"]
        query_latent = (query * jax.lax.rsqrt(sums[:, None] / query.shape[1] + eps)
                        * projections.query_normalization).astype(jnp.bfloat16)
    else:
        query_latent = k.mla_query_latent(x, projections, epsilon=eps)
    if "kv_a" in out:
        compressed = out["kv_a"][0].astype(jnp.bfloat16)
    else:
        compressed = k._dot(x, projections.key_value_down_projection).astype(jnp.bfloat16)
    row_sums = None
    if "kv_sum" in STAGE_DOT_FORMS:
        row_sums = xla_forms.row_square_sums(compressed[:, :512].astype(jnp.float32), KV_SUM_WINDOW)
    latent = k.mla_compressed_kv_latent(compressed, projections, epsilon=eps, row_sums=row_sums)
    head_weights = out["head_weight"][0][:, :families["dsa_wv"][0].shape[2]] if "head_weight" in out else None
    return query_latent, latent, out.get("index_key"), head_weights


def _whole_k_dot(x, w):
    """``k._dot(x, w)`` in the dot form of a fusion taking its whole K in one window (``w``: one ``[K, N]``
    layer)."""
    ((product, _),) = xla_forms.dots(x, [w[None]], 0, [xla_forms.Product(x.shape[1])])
    return product


def _scaled_query(query_latent, w):
    """``(k._dot(query_latent, w) * k.SCALE_LOG2).astype(bfloat16)`` (the sparse rows' queries) in their fusion's
    dot form, scaled and rounded in the kernel so the F32 product never reaches HBM."""
    width = w.shape[1]
    split = tuple((c, min(c + xla_forms.COLUMNS, width), 0) for c in range(0, width, Q_B_COLUMNS))
    form = xla_forms.Product(query_latent.shape[1], split=Q_B_SPLIT, split_tiles=split, columns=Q_B_COLUMNS,
                             scale=k.SCALE_LOG2)
    ((query, _),) = xla_forms.dots(query_latent, [w[None]], 0, [form])
    return query


def _index_query_products(query_latent, families, slot, head_weights):
    """``dsa_prefill.index_query``'s ``products``: the index query projection's in its dot form with
    ``"index_query"`` and the head weight projection's ``head_weights``, each None where XLA takes it (in
    ``index_query``, as without dot forms)."""
    query = None
    if "index_query" in STAGE_DOT_FORMS:
        wq = families["dsa_wq"][0]
        ((query, _),) = xla_forms.dots(query_latent, [wq], slot[0], [xla_forms.Product(wq.shape[1])])
    return query, head_weights


def _stage_mla_output(attended, gate, w, prefix, length, rows, stripe, n, latent, keys, *extra, kernel=None):
    """The stage MLA layer's outputs from this rank's rows' attention at every
    head (``[rows, 96 * 128]``): the gated output projection added to the
    residual rows, the window's latents, the index keys, then ``extra``. With
    ``kernel`` (``(w_o, slot)``: every layer's output projection and the
    layer's index; ``gate`` from ``_mla_gate``) the projection runs in
    ``_mla_gated_output``."""
    rank = jax.lax.axis_index("k3_sp")
    mine = k.sp_token_index(rank, jnp.arange(rows), stripe, n) < length[0]
    if kernel is not None:
        w_o, slot = kernel
        output = _mla_gated_output(gate, attended.T, w_o, slot, prefix[0], mine)
        return output[None], latent[None], *keys, *extra
    projected = k._dot(attended * gate, w["output_projection_repacked"])
    output = prefix[0] + jnp.where(mine[:, None], projected, 0)
    return output.astype(jnp.bfloat16)[None], latent[None], *keys, *extra


def make_mla_layer_stage(mesh, *, seq_len, segments, prefix_capacity, flash_tile=256, eps=1e-5,
                         dsa=None, rope_probe=False, debug=False, layer_families=()):
    """One MLA layer of a stage with row-local projections: each rank
    normalizes its rows and projects them to the query and KV latents and
    through the output gate of all 96 heads; an all-gather of the latents
    gives every rank the window, which it attends at its 12 heads over the
    window and the cached prefixes; an all-to-all hands each rank its rows
    of every head, which it gates and projects out. ``run(prefix, blocks,
    folded, norm, active, families, segment_desc, length, slot, arena)``
    returns the new residual rows and the rank-leading ``[n, T, 576]``
    compressed KV (the same on every rank).

    With ``dsa`` (Kimi-K3.1's ``DsaConfig``) each rank also keys its rows
    (``dsa_prefill.index_keys``; ``families`` hold ``dsa.STAGE_DSA_FAMILIES``
    too), gathered with the latents: two more outputs, the window's key bytes
    ``[n, T, 128]`` and exponents ``[n, T]`` uint8, zero from ``length`` on.
    ``run`` then also takes ``index_cache``: the stage's index-key cache (``[blocks,
    L, split * (P + 32), 128]`` uint8, read only) and the layer's slot in it
    (``[1]``); the attention keeps each row's ``dsa.index_topk`` best keys
    (``_dsa_selection``).

    ``layer_families``: the names whose ``families`` are the layer's own
    (``[n, ...]``, ``slot`` not applied), the others stacked (``[n, L, ...]``).
    ``families`` may also hold the layer's own ``m_kb_t``
    (:data:`MLA_LAYER_TRANSPOSED`), which the absorb and W_UV kernels then read.

    ``debug`` (with ``dsa``; for checks) adds a last output, a dict of this
    rank's values, each with a leading rank dim: its rows' ``q``, ``w`` and
    ``scores`` with every candidate's ``keys`` (``_dsa_selection``), the
    gathered selection words (``select``, int32 view) and ``dense``, the flash
    kernel's output ``attended`` and its inputs ``query``, ``key``, ``value``,
    ``arena_keys`` and ``arena_values``."""
    if debug and dsa is None:
        raise ValueError("the stage MLA layer's debug outputs are Kimi-K3.1's")
    n = k.check_mesh(mesh, "stage MLA")
    k.check_window(seq_len, "stage MLA", n)
    if not segments:
        raise ValueError("the stage MLA layer runs packed windows")
    tables = k.mesh_ring_tables(mesh)
    rows = seq_len // n
    stripe = k.window_stripe(rows)
    mixture = k.make_mixture_norm_sp(mesh, seq_len=seq_len, eps=eps)
    mixture_read = k.make_mixture_norm_sp(mesh, seq_len=seq_len, eps=eps, inverses="read")
    fields = dict(zip(k.MLA_FAMILIES, k.MLA_FIELD_NAMES, strict=True))
    names = k.MLA_FAMILIES + (() if dsa is None else STAGE_DSA_FAMILIES)
    value_kernel = n == 8 and seq_len in MLA_VALUE_KERNEL_WINDOWS
    gated_output_kernel = n == 8 and seq_len in MLA_GATED_OUTPUT_WINDOWS
    dot_forms = n == 8 and seq_len in STAGE_DOT_FORM_WINDOWS
    up_dot = _whole_k_dot if dot_forms and "up" in STAGE_DOT_FORMS else k._dot  # the masked flash's q_b product

    def rows_attention(w, projections, x, query_latent, latent, real, window_keys, pool, group_ids,
                       group_desc, arena_desc, arena_count, length, index_cache, gathered_index, index_products,
                       output_gate=None):
        """``KernelConfig.mla_sparse_prefill`` "rows": ``output_gate()`` (None without it) and this rank's rows at
        every head over their selected tokens, ``[rows, 96 * 128]``. Each of the ``arena_count`` arena groups
        (``arena_desc``: the group's sequences, the others without rows; ``group_ids``/``group_desc``: this rank's
        prefix pages of them) holds at most one prefix arena; with one group it is the window's own.
        ``gathered_index``: each group's index pages when already gathered (``run``'s ``index_pages``), else empty.
        ``index_products``: ``dsa_prefill.index_query``'s ``products``."""
        heads = projections.query_up_projection.shape[-1] // 256 // n
        first = jax.lax.axis_index("k3_sp") * heads
        up_t = w.get("m_kb_t")  # None: the kernels transpose key_value_up_projection
        up = jax.lax.dynamic_slice_in_dim(projections.key_value_up_projection, first * 256, heads * 256, axis=1)
        flat = mla_sparse_prefill.table_extra(seq_len)
        page_tokens = pool.shape[-3] * pool.shape[-2]
        positions = k.sp_token_index(jax.lax.axis_index("k3_sp"), jnp.arange(rows), stripe, n)
        compact = "sparse_core" if jax.default_backend() == "tpu" else "xla"
        config = k._config()
        dense_below = config.mla_sparse_dense_below if seq_len <= 2048 else config.mla_sparse_dense_below_wide

        def head_values():
            """The window rows' queries, keys and values at this rank's heads (the flash path only)."""
            query, new_key, new_value = k.mla_heads(
                in_window(query_latent), latent, projections, query_scale=k.SCALE_LOG2, query_dot=up_dot)
            new_key = jnp.where(real, new_key.transpose(1, 0, 2), 0)
            new_value = jnp.where(real, new_value.transpose(1, 0, 2), 0)
            query = jax.lax.dynamic_slice_in_dim(query, first, heads, axis=1)
            new_key = jax.lax.dynamic_slice_in_dim(new_key, first, heads, axis=0)
            new_value = jax.lax.dynamic_slice_in_dim(new_value, first, heads, axis=0)
            return query, new_key, new_value

        def attend(seg, ids0, desc0, dense, g, output_gate=None):
            """``output_gate()`` (None without it) and the rows over one arena (group ``g``): its sequences'
            descriptor ``seg`` and this rank's prefix pages."""
            every = jax.lax.all_gather(desc0, "k3_sp")
            order = k.prefix_page_order(every, count=segments, page_tokens=page_tokens, slots=ids0.shape[0],
                                        capacity=prefix_capacity)
            if gathered_index:
                index_pages = gathered_index[g][0].reshape(-1, page_tokens + dsa_cache.SCALE_ROWS, 128)
            else:
                index_pages = _gathered_index_pages(index_cache, ids0, desc0, tables, count=segments,
                                                    capacity=prefix_capacity, page_tokens=page_tokens)
            desc5 = seg[:5 * segments]
            context = jnp.max(desc5[4 * segments:] + desc5[segments:2 * segments])
            flash = context <= dense_below  # the masked flash's windows (with dense): they push no pages
            choice = config.dsa_prefill_exchange if jax.default_backend() == "tpu" else "off"
            pushed, keys = None, window_keys
            if choice == "auto":
                # The table of every arena row pushed while the selection runs (the barriers order the push after
                # the index pages' gather and the window keys' gathers, not under the group's earlier layers and
                # their collectives, and before the selection); no pages for a window the masked flash takes.
                pages = jnp.sum(every[:, segments:], axis=1) // page_tokens
                if dense and dense_below:
                    pages = jnp.where(flash, 0, pages)
                ids0, index_pages, keys = jax.lax.optimization_barrier((ids0, index_pages, keys))
                pushed = dsa_prefix_exchange.start_push(pool, ids0, every, pages, desc5[segments:2 * segments],
                                                        count=segments, capacity=prefix_capacity, extra=flat)
                table, index_pages = jax.lax.optimization_barrier((pushed.table, index_pages))
                pushed = pushed._replace(table=table)
            select = _dsa_selection(
                dsa, w, x, query_latent, keys, index_pages, order, seg,
                length, positions, segments=segments, seq_len=seq_len, capacity=prefix_capacity, ranks=n,
                stripe=stripe, debug=False, own_rows=True, index_products=index_products)
            token = functools.partial(
                mla_sparse_prefill.attend_rows, window_latent=jnp.where(real[0], latent, 0),
                key_value_up=projections.key_value_up_projection, order=order,
                capacity=prefix_capacity, gather=_sparse_gather_to, runs=segments * n, compact=compact,
                rows=mla_sparse_prefill.STEP_ROWS, value_kernel=value_kernel, key_value_up_t=up_t)
            words, transposed = _sparse_words(select, desc5, length, positions=positions, segments=segments,
                                              seq_len=seq_len, capacity=prefix_capacity)
            if pushed is not None:
                # The relayed pages go on to the chip partners after the selection, whose time covers their
                # crossing, and before the compaction, whose time covers the forwards. Called on every pushed window:
                # the route is decided at run time (every window shape shares this program), and without a relay
                # its loops run zero times.
                table, words = jax.lax.optimization_barrier((pushed.table, words))
                pushed = dsa_prefix_exchange.forward_push(pool, pushed._replace(table=table))
                table, words = jax.lax.optimization_barrier((pushed.table, words))
                pushed = pushed._replace(table=table)

            def exchanged_prefix(spans):
                """The cached latents this rank's rows selected (``dsa_prefix_exchange``), their ``prefix`` and
                the table's rows in use."""
                assert dsa is not None
                plan = dsa_prefix_exchange.plan(words, every, spans, count=segments, capacity=prefix_capacity,
                                                page_tokens=page_tokens)
                held = dsa_prefix_exchange.local_rows(pool, ids0)
                sc = pltpu.get_tpu_info().sparse_core
                block = sc.num_lanes * k.SPARSE_GATHER_SUBCHUNKS * sc.num_cores * sc.num_subcores
                index = dsa_prefix_exchange.send_rows(
                    plan["needs"], plan["sends"], local=held.shape[0],
                    out_rows=-(-n * (held.shape[0] + segments * dsa_prefix_exchange.ALIGN) // block) * block)
                # The gather reads whole index blocks past its end: distinct valid rows there.
                slot = jnp.arange(index.shape[0], dtype=jnp.int32)
                index = jnp.where(slot < plan["send_total"], index, slot % held.shape[0])
                send = k._ragged_gather_v2(held, index, jnp.int32(0), plan["send_total"],
                                           k.SPARSE_GATHER_SUBCHUNKS)
                table_rows = dsa_prefix_exchange.table_rows(rows, dsa.index_topk, prefix_capacity, segments, n)
                table = dsa_prefix_exchange.exchange(send, plan["send_plan"], plan["recv_plan"], count=segments,
                                                     ranks=n, table_rows=table_rows + flat)
                return table, (plan["need"], plan["prefix"]), jnp.sum(plan["recv_plan"])

            def sparse_rows(_, exchange=False):
                if up_dot is _whole_k_dot:
                    own = _scaled_query(query_latent, projections.query_up_projection)
                else:
                    own = (k._dot(query_latent, projections.query_up_projection) * k.SCALE_LOG2).astype(jnp.bfloat16)
                spans = mla_sparse_prefill.row_spans(desc5, length, positions, count=segments)
                prefix = used = ready = None
                if exchange:
                    table, prefix, used = exchanged_prefix(spans)
                elif pushed is not None:
                    # Waited for after the compaction; a masked-flash window pushed no pages, so has none to wait for.
                    table, used = pushed.table, order[0] * page_tokens
                    prefix = dsa_prefix_exchange.everything(prefix_capacity)

                    def ready(table):
                        return dsa_prefix_exchange.finish_push(pool, pushed._replace(table=table))
                else:
                    table = k.gathered_prefix_pages(pool, ids0, desc0, tables, "k3_sp", count=segments,
                                                    capacity=prefix_capacity, flat_extra=flat, every=every)[0]
                query = own.reshape(rows, -1, 256)
                if seq_len in MLA_ABSORB_KERNEL_WINDOWS:
                    query = mla_sparse_prefill.absorb_parts_tiles_kernel(
                        query, projections.key_value_up_projection.T if up_t is None else up_t,
                        heads_per_step=MLA_ABSORB_HEADS)
                return token(query, pages=table, select=words, transposed=transposed,
                             words_as_written=True, spread_empty=True, compact_cost=True, spans=spans,
                             prefix=prefix, used_rows=used, query_tiles=True, scan=True, ready=ready).reshape(rows, -1)

            def sparse_any(_):
                """Exchanges the selected latents at dsa_prefill_exchange "on", every rank's pages at "off", and at
                "auto" every cached latent, pushed under the selection: an SP8 rank's rows would need 1.5M-token
                prefixes to meet the slice's "auto" ratio at 2048-token windows."""
                return sparse_rows(None, exchange=choice == "on")

            def gated(branch):
                # The gate is issued first in each branch: it reads only the mixed rows, so its product can run
                # under the branch's SparseCore calls, which a call outside the branch cannot.
                return lambda operand: (None if output_gate is None else output_gate(), branch(operand))

            if not (dense and dense_below):
                return gated(sparse_any)(None)

            # Short contexts: the masked flash at this rank's heads over the whole context costs less than
            # the token gathers (both exact over the same selection); the own-row words exchanged as the
            # default path exchanges them.
            def dense_rows(_):
                query, new_key, new_value = head_values()
                room = min(prefix_capacity, -(-segments * (dense_below + page_tokens) // 4096) * 4096)
                share = min(ids0.shape[-1] - 1, -(-(room // n + segments * STAGE_SPLIT * page_tokens) // page_tokens))
                words = cast(jax.Array, select["select"])
                if room < prefix_capacity:
                    words = jnp.concatenate((words[:, :room // 32], words[:, prefix_capacity // 32:]), axis=1)
                exchanged = dsa_prefill_select.gather_words(
                    words, desc5, count=segments, capacity=room, tokens=seq_len,
                    ranks=n, stripe=stripe)
                # The pages gathered again as pages: viewing the flat token rows as pages copies the whole
                # table, and its layout then slows the sparse path's gathers.
                held, held_order = k.gathered_prefix_pages(pool, ids0[:1 + share], desc0, tables, "k3_sp",
                                                          count=segments, capacity=room)
                attended = k.mla_flash_prefill_packed(
                    query.transpose(1, 0, 2), new_key, new_value, length, desc5, count=segments,
                    tile=flash_tile, arena=k.expand_prefix_pages(held, held_order, up), select=exchanged,
                    dense=select["dense"], select_transposed=True)
                attended = attended.transpose(1, 0, 2).reshape(rows // stripe, n, stripe, heads * 128)
                attended = attended.transpose(1, 0, 2, 3).reshape(n, rows, heads * 128)
                attended = jax.lax.all_to_all(attended, "k3_sp", 0, 0)
                return attended.transpose(1, 0, 2).reshape(rows, n * heads * 128)

            return jax.lax.cond(flash, gated(dense_rows), gated(sparse_any), None)

        # The first arena group's pass at the top level, as one arena runs it (the window's own operands then);
        # each further group in its own cond (not a loop: inside a loop body the SparseCore gathers'
        # loop-dependent bounds reach them as scalars; passes inside conds share their buffers), its rows
        # taking its result (each row reads only its own sequence's prefix).
        gate, mine = attend(arena_desc[0], group_ids[0], group_desc[0], True, 0, output_gate)

        def visit(merged, g):
            seg = arena_desc[g]
            _, part = attend(seg, group_ids[g], group_desc[g], False, g)
            inside = jnp.zeros((rows,), bool)
            for s in range(segments):
                inside = inside | ((positions >= seg[s]) & (positions < seg[s] + seg[segments + s]))
            return jnp.where(inside[:, None], part, merged)

        def further(merged):
            for g in range(1, arena_desc.shape[0]):
                merged = jax.lax.cond(g < arena_count[0], functools.partial(visit, g=g), lambda m: m, merged)
            return merged

        if arena_desc.shape[0] == 1:
            return gate, mine
        return gate, jax.lax.cond(arena_count[0] > 1, further, lambda m: m, mine)

    def in_window(values):
        # Every rank's rows, in window order (stripes of ``stripe`` rows round the ranks).
        gathered = jax.lax.all_gather(values, "k3_sp")
        gathered = gathered.reshape(n, rows // stripe, stripe, *values.shape[1:])
        return gathered.swapaxes(0, 1).reshape(seq_len, *values.shape[1:])

    def local(hidden, prefix, families, segment_desc, length, slot, pool, ids, desc, arena_desc, arena_count,
              *index_operands):
        index_cache, gathered_index = index_operands[:2], index_operands[2:]
        # Each arena group's prefix operands; the first group's alone where one arena holds the window.
        group_ids, group_desc = ids[0], desc[0]
        ids, desc = ids[:, 0], desc[:, 0]
        w = {fields.get(name, name): value[0] if name in layer_families
             else jax.lax.dynamic_index_in_dim(value[0], slot[0], keepdims=False)
             for name, value in families.items()}
        projections = k.ProjectionWeights(*(w[name] for name in k._PROJECTION_NAMES))
        x = hidden[0]
        key_projection = index_products = key_sums = None
        if dot_forms:
            query_latent, latent, key_projection, head_weights = _dot_form_latents(
                x, families, slot, projections, eps=eps, index_keys=dsa is not None and not rope_probe,
                head_weights=dsa is not None)
            if dsa is not None:
                index_products = _index_query_products(query_latent, families, slot, head_weights)
            if "key_sum" in STAGE_DOT_FORMS:
                key_sums = functools.partial(xla_forms.row_square_sums, window=KEY_SUM_WINDOW)
        else:
            query_latent, latent = k.mla_latents(x, projections, epsilon=eps)
        keys, window_keys = (), None
        if dsa is not None:
            key_bytes, exponents = (in_window(part) for part in dsa_prefill.index_keys(
                x, latent, w["dsa_wk"], w["dsa_knorm"], rope_probe=rope_probe, eps=dsa.norm_eps,
                projection=key_projection, square_sums=key_sums))
            window_keys = dsa_cache.dequantize_index_keys(key_bytes, exponents)
            filled = jnp.arange(seq_len) < length.reshape(())
            keys = (jnp.where(filled[:, None], key_bytes, 0)[None],
                    jnp.where(filled, exponents, 0)[None])
        mode = "off" if dsa is None else k._config().mla_sparse_prefill
        kernel = output_gate = None
        if gated_output_kernel and mode == "rows" and not debug:
            kernel, gate = (families["m_o"][0], slot), None
            output_gate = functools.partial(_mla_gate, x, families["m_gate"][0], slot)
        else:
            gate = k._dot(x, w["output_gate_projection"]).astype(jnp.bfloat16)
            gate = jax.nn.sigmoid(gate.astype(jnp.float32)).astype(jnp.bfloat16)
        real = (jnp.arange(seq_len) < length.reshape(()))[None, :, None]
        heads = projections.query_up_projection.shape[-1] // 256
        packed = jnp.pad(jnp.concatenate((query_latent, latent), axis=1),
                         ((0, 0), (0, MLA_PACKED - 1536 - 576)))
        if mode == "rows" and not debug:
            # The sparse rows read only the window's latents, the 128-aligned tail of packed: its query latents
            # are gathered where the masked flash reads them (rows_attention's head_values). packed stays built
            # (the barrier stops XLA folding the slice into the latents), so the latents keep its rounding.
            (packed,) = jax.lax.optimization_barrier((packed,))
            latent = in_window(packed[:, 1536:])[:, :576]
            kernel_gate, mine = rows_attention(w, projections, x, query_latent, latent, real, window_keys, pool,
                                               group_ids, group_desc, arena_desc, arena_count, length, index_cache,
                                               gathered_index, index_products, output_gate)
            if kernel is not None:
                gate = kernel_gate
            return _stage_mla_output(mine, gate, w, prefix, length, rows, stripe, n, latent, keys, kernel=kernel)
        window = in_window(packed)
        latent = window[:, 1536:1536 + 576]
        pages, order = k.gathered_prefix_pages(pool, ids[0], desc[0], tables, "k3_sp",
                                               count=segments, capacity=prefix_capacity)
        up = projections.key_value_up_projection
        if mode == "rows":  # every head is loaded; the checks and the head-layout tail take this rank's
            heads //= n
            first = jax.lax.axis_index("k3_sp") * heads
            up = jax.lax.dynamic_slice_in_dim(up, first * 256, heads * 256, axis=1)

        def head_values():
            """The window rows' queries, keys and values at this rank's heads: only the flash paths read
            them, so each computes them inside its own branch (the sparse rows path never does)."""
            query, new_key, new_value = k.mla_heads(
                window[:, :1536], latent, projections, query_scale=k.SCALE_LOG2, query_dot=up_dot)
            new_key = jnp.where(real, new_key.transpose(1, 0, 2), 0)
            new_value = jnp.where(real, new_value.transpose(1, 0, 2), 0)
            if mode == "rows":
                query = jax.lax.dynamic_slice_in_dim(query, first, heads, axis=1)
                new_key = jax.lax.dynamic_slice_in_dim(new_key, first, heads, axis=0)
                new_value = jax.lax.dynamic_slice_in_dim(new_value, first, heads, axis=0)
            return query, new_key, new_value
        arena = k.expand_prefix_pages(pages, order, up)
        select = {}
        if window_keys is not None:
            index_pages = _gathered_index_pages(index_cache, ids[0], desc[0], tables, count=segments,
                                                capacity=prefix_capacity, page_tokens=pool.shape[-3] * pool.shape[-2])
            positions = k.sp_token_index(jax.lax.axis_index("k3_sp"), jnp.arange(rows), stripe, n)
            select = _dsa_selection(
                dsa, w, x, query_latent, window_keys, index_pages, order, segment_desc, length, positions,
                segments=segments, seq_len=seq_len, capacity=prefix_capacity, ranks=n, stripe=stripe,
                debug=debug, index_products=index_products)
        checked = {name: select.pop(name) for name in ("q", "w", "keys", "scores") if name in select}
        desc5 = segment_desc[:5 * segments]
        sparse = dict(segments=segments, seq_len=seq_len, capacity=prefix_capacity)
        compact = "sparse_core" if jax.default_backend() == "tpu" else "xla"
        token = functools.partial(
            mla_sparse_prefill.attend_rows, window_latent=jnp.where(real[0], latent, 0),
            key_value_up=projections.key_value_up_projection, order=order,
            capacity=prefix_capacity, gather=_sparse_gather_to, runs=segments * n, compact=compact,
            rows=mla_sparse_prefill.STEP_ROWS)
        if mode == "rows":  # with debug (the serving path is rows_attention): the checks' token gathers
            positions = k.sp_token_index(jax.lax.axis_index("k3_sp"), jnp.arange(rows), stripe, n)
            # The selection was exchanged for the checks: this rank's rows of it.
            words, transposed = _sparse_words(select, desc5, length, **sparse)
            words = words[:, positions] if transposed else words[positions]
            if up_dot is _whole_k_dot:
                own = _scaled_query(query_latent, projections.query_up_projection)
            else:
                own = (k._dot(query_latent, projections.query_up_projection) * k.SCALE_LOG2).astype(jnp.bfloat16)
            mine = token(own.reshape(rows, -1, 256), pages=pages, select=words,
                         transposed=transposed).reshape(rows, -1)
            # The checks read every window row at this rank's heads: the all-to-all below, reversed.
            mine = jax.lax.all_to_all(mine.reshape(rows, n, heads * 128).transpose(1, 0, 2), "k3_sp", 0, 0)
            mine = mine.reshape(n, rows // stripe, stripe, heads * 128).transpose(1, 0, 2, 3)
            attended = mine.reshape(seq_len, heads, 128).transpose(1, 0, 2)
        else:
            query, new_key, new_value = head_values()
            attended = k.mla_flash_prefill_packed(
                query.transpose(1, 0, 2), new_key, new_value, length, segment_desc[:5 * segments],
                count=segments, tile=flash_tile, arena=arena, **select)
        if debug:
            query, new_key, new_value = head_values()
            assert arena is not None and pages is not None  # the checks' dense reference
            words = select["select"]
            if select["select_transposed"]:
                # The kernel leaves the words above the window's cached total unwritten.
                desc = segment_desc[:5 * segments]
                total = desc[4 * segments - 1] + desc[5 * segments - 1]
                column = jnp.arange(words.shape[0])[:, None]
                used = (column < (total + 4095) // 4096 * 128) | (column >= prefix_capacity // 32)
                words = jnp.where(used, words, 0).T
            # The window's keys and values from its latents' FP8 rounding (the pool's), as the sparse
            # attention reads them.
            rounded = jnp.where(real[0], latent.astype(jnp.float8_e4m3fn).astype(jnp.bfloat16), 0)
            expanded = k._dot(rounded[:, :512], up).astype(jnp.bfloat16).reshape(seq_len, heads, 256)
            key_fp8 = jnp.concatenate((expanded[:, :, :128],
                                       jnp.broadcast_to(rounded[:, None, 512:576], (seq_len, heads, 64)),
                                       jnp.zeros((seq_len, heads, 64), jnp.bfloat16)), axis=2)
            checked.update(select=jax.lax.bitcast_convert_type(words, jnp.int32),
                           dense=select["dense"], attended=attended, query=query.transpose(1, 0, 2),
                           key=new_key, value=new_value, arena_keys=arena[0], arena_values=arena[1],
                           key_fp8=key_fp8.transpose(1, 0, 2), value_fp8=expanded[:, :, 128:].transpose(1, 0, 2))
            # The latents themselves, for references without rounded keys: the arena's in arena order.
            held = pages[order[1:]].reshape(-1, pages.shape[-1])[:, :576]
            unwritten = jnp.arange(held.shape[0]) >= order[0] * pages.shape[1] * pages.shape[2]
            checked.update(arena_latent=jnp.where(unwritten[:, None], 0, held.astype(jnp.bfloat16)),
                           window_latent=jnp.where(real[0], latent, 0), up=up)
            # The default path (the flash kernel masked by the same selection) beside a sparse mode's.
            checked["attended_masked"] = attended if mode == "off" else k.mla_flash_prefill_packed(
                query.transpose(1, 0, 2), new_key, new_value, length, segment_desc[:5 * segments],
                count=segments, tile=flash_tile, arena=arena, **select)
            checked = {name: value[None] for name, value in checked.items()}
        # Each rank's rows of this rank's heads to that rank: [source rank, rows, heads * 128].
        attended = attended.transpose(1, 0, 2).reshape(rows // stripe, n, stripe, heads * 128)
        attended = attended.transpose(1, 0, 2, 3).reshape(n, rows, heads * 128)
        attended = jax.lax.all_to_all(attended, "k3_sp", 0, 0)
        attended = attended.transpose(1, 0, 2).reshape(rows, n * heads * 128)
        return _stage_mla_output(attended, gate, w, prefix, length, rows, stripe, n, latent, keys,
                                 *((checked,) if debug else ()))

    sharded, replicated = P("k3_sp"), P()

    def run(prefix, blocks, folded, norm, active, families, segment_desc, length, slot, arena, index_cache=(),
            arena_groups=None, index_pages=(), block_inverses=None):
        """``index_pages``: each arena group's index pages of the layer, gathered by ``prefix_page_ring``
        (``_index_page_ring``) ahead of the layer; empty to gather them here. ``block_inverses``: the blocks'
        inverse RMS for the mixture (``k.make_mixture_norm_sp``'s ``inverses``), if already computed."""
        (pool,) = arena.pools
        if block_inverses is None:
            hidden = mixture(prefix, blocks, folded, norm, active)
        else:
            hidden = mixture_read(prefix, blocks, folded, norm, active, block_inverses)
        families = {name: families[name] for name in names
                    + tuple(name for name in MLA_LAYER_TRANSPOSED if name in families)}
        if (dsa is None) != (not index_cache):
            raise ValueError("the stage MLA layer takes an index-key cache exactly with dsa")
        if index_pages and (debug or k._config().mla_sparse_prefill != "rows"):
            raise ValueError("only the stage MLA layer's sparse rows take gathered index pages")
        ids, bases = _arena_prefix(arena, arena_groups)
        if arena_groups is None:  # one arena: the window's descriptor
            arena_desc, arena_count = segment_desc[None, :5 * segments], jnp.ones((1,), jnp.int32)
        else:
            arena_desc, arena_count = arena_groups
        mapped = jax.shard_map(
            local, mesh=mesh,
            in_specs=(sharded, sharded, sharded, replicated, replicated, replicated,
                      sharded, sharded, sharded, replicated, replicated)
            + (() if dsa is None else (sharded, replicated)) + (sharded,) * len(index_pages),
            out_specs=(sharded,) * (2 if dsa is None else 4 + debug), check_vma=False,
        )
        return mapped(hidden, prefix, families, segment_desc, length, slot, pool, ids, bases, arena_desc,
                      arena_count, *index_cache, *index_pages)

    return jax.jit(run)


MOE_CAPACITY = 65536  # routes per chip's experts per window: twice the 8K mean
# XLA compiler options the stage's group ops compile under; "" or 0 keeps XLA's default.
STAGE_GROUP_OPTIMIZATION_LEVEL = "O2"  # "O0".."O3"
STAGE_GROUP_MEMORY_FITTING_LEVEL = ""  # "O0".."O3"
STAGE_GROUP_SCOPED_VMEM_KIB = 0  # XLA's scoped VMEM limit, KiB
STAGE_GROUP_DISABLED_PASSES = "bfloat16-propagation"  # comma-separated HLO pass names


def stage_group_options(window):
    """The ``torch_tpu`` compiler options the STAGE_GROUP_* settings name for the group ops of ``window``
    ({} when none does): only windows whose dot and reduce families an optimization level re-tiles run
    in fixed forms (``STAGE_DOT_FORM_WINDOWS``; a stage runs on 8 cores) take them."""
    options = {}
    if window not in STAGE_DOT_FORM_WINDOWS:
        return options
    if STAGE_GROUP_OPTIMIZATION_LEVEL:
        options["xla_optimization_level"] = STAGE_GROUP_OPTIMIZATION_LEVEL
    if STAGE_GROUP_MEMORY_FITTING_LEVEL:
        options["xla_memory_fitting_level"] = STAGE_GROUP_MEMORY_FITTING_LEVEL
    if STAGE_GROUP_SCOPED_VMEM_KIB:
        options["xla_tpu_scoped_vmem_limit_kib"] = str(STAGE_GROUP_SCOPED_VMEM_KIB)
    if STAGE_GROUP_DISABLED_PASSES:
        options["xla_disable_hlo_passes"] = STAGE_GROUP_DISABLED_PASSES
    return options


def make_moe_layer_stage(mesh, *, seq_len, capacity=MOE_CAPACITY, eps=1e-5, collective_id=45, page_ring=None):
    """One MoE layer of a stage: sequence-parallel routing, the latent
    all-gather (the shared expert's gate/up, the route exchange and the
    expert-major route sort run between its ring steps), then this chip's
    experts (EP4 x TP2) over every
    token through the fused expert pipeline and its reduce-scatter ring
    (the shared expert's down projection runs in its last drain, where its
    chip-pair partials cross), and the
    latent-up / shared-expert tail. ``run(hidden, prefix,
    families, length, slot)`` returns ``(output, routes)``: the new
    residual rows and the busiest chip's route count. A window whose
    busiest chip has more than ``capacity`` routes (skewed routing) takes
    the SparseCore path instead, which keeps every route.

    ``page_ring`` (the v2 prefill MoE): ``(prepare, specs)`` of a cached prefix
    page all-gather to run in the GU kernel (``routed_experts_v2``'s
    ``pages``). ``run`` then takes the gather's operands after ``slot``
    (``specs``: their partition specs), ``prepare(*operands)`` makes its
    ``pages`` on each rank, and ``run`` returns each group's gathered pages
    third. ``run``'s ``into``: a buffer shaped as the output whose memory
    (and tiling) the fused tail writes the output into; its values are
    never read."""
    from vllm_torchtpu.megakernel.kimi_k3.kernels.prefill_moe import fused

    n = k.check_mesh(mesh, "stage MoE")
    k.check_window(seq_len, "stage MoE", n)
    v2 = k._config().prefill_moe_v2
    if v2:
        from vllm_torchtpu.megakernel.kimi_k3.kernels.prefill_moe.v2 import entry as v2_entry

        if not v2_entry.supports_window(seq_len):
            raise ValueError(f"prefill_moe_v2 runs windows of {v2_entry.MIN_TOKENS}..{v2_entry.MAX_TOKENS} tokens, not {seq_len}")
    capacity = min(capacity, seq_len * 16)  # no more routes than the window has
    if v2: capacity = seq_len * 16      # the v2 prefill MoE keeps every route (it runs the list in passes of v2_entry.CHUNK): no fallback, so no dropping
    tables = k.mesh_ring_tables(mesh)
    tail_up = n == 8 and seq_len in k.TAIL_UP_WINDOWS
    dot_forms = n == 8 and seq_len in STAGE_DOT_FORM_WINDOWS
    if page_ring is not None and not v2:
        raise ValueError("the prefix page ring runs in the v2 prefill MoE's GU kernel")
    prepare, ring_specs = page_ring if page_ring is not None else (None, ())
    selected_names = ("router", "router_bias", "latent_up", "latent_norm")

    def route(hidden, families, length, slot):
        w = {name: value[0] for name, value in families.items()}
        for name in selected_names:
            w[name] = w[name][slot[0]]
        rank = jax.lax.axis_index("k3_sp")
        x = hidden[0]
        if dot_forms and "router" in STAGE_DOT_FORMS:
            router = families["router"][0]
            form = xla_forms.Product(ROUTER_WINDOW, split=ROUTER_SPLIT, split_tiles=(
                (0, xla_forms.COLUMNS, ROUTER_SPLIT_ROW), (ROUTER_SPLIT_COLUMN, router.shape[2], 0)))
            ((logits, _),) = xla_forms.dots(x, [router], slot[0], [form])
        else:
            logits = jax.lax.dot_general(
                x, w["router"], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
        raw = jax.nn.sigmoid(logits)
        latent_local, local_ids, local_probs = fused.latent_down_packed(
            x, w["latent_down"], slot, raw, w["router_bias"], rank.reshape(1), length, ranks=n)
        # Also computed (and dropped) when the window takes the SparseCore path.
        latent_all, shared_mid, ids, weights, counts, busiest, *rest = fused.latent_all_gather_shared(
            latent_local, x, slot, w["shared_gu"], tables,
            local_ids, local_probs,
            experts=896, local_experts=w["expert_gu"].shape[-3], capacity=capacity,
            count_tables=v2_entry.gather_visit_tables(capacity) if v2 else None)
        visits = [table[None] for table in rest[0]] if v2 else []      # v2: its first pass's visit tables
        return latent_all[None], ids[None], weights[None], counts[None], shared_mid[None], busiest[0], visits

    def experts(prefix, families, length, slot, latent_all, ids, weights, counts, shared_mid, visits, busiest,
                *ring_operands, into=None):
        w = {name: value[0] for name, value in families.items()}
        for name in selected_names:
            w[name] = w[name][slot[0]]
        w["expert_layer"] = slot
        gathered = ()
        if v2:      # the v2 prefill MoE (the expert weights are in the v2 layout, rank_loader): its ring drain runs the shared down projection, as the fused ring's
            reduced, shared, partner, *gathered = v2_entry.routed_experts_v2(
                latent_all[0], ids[0], weights[0], counts[0], slot, w["expert_gu"],
                w["expert_gus"], w["expert_down"], w["expert_ds"], shared_mid[0], w["shared_down"],
                tables, tokens=seq_len, collective_id=collective_id, visits=[table[0] for table in visits],
                busiest=busiest, pages=None if prepare is None else prepare(*ring_operands),
            )
        else:
            reduced, shared, partner = fused.routed_experts_ring(
                latent_all[0], ids[0], weights[0], counts[0], slot, w["expert_gu"],
                w["expert_gus"], w["expert_down"], w["expert_ds"], shared_mid[0], w["shared_down"],
                tables, tokens=seq_len, capacity=capacity, collective_id=collective_id,
            )
        if tail_up:
            row_sums = None
            if dot_forms and "routed_sum" in STAGE_DOT_FORMS:
                row_sums = xla_forms.row_square_sums(reduced, ROUTED_SUM_WINDOW)
            output = k.moe_tail_up(reduced, shared, partner, prefix[0], length, families["latent_up"][0],
                                   families["latent_norm"][0], slot, axis_name="k3_sp", eps=eps, n=n,
                                   into=None if into is None else into[0], row_sums=row_sums)
        else:
            shared = k._moe_sp_shared_pair_sum(shared, partner, "k3_sp")
            output = k._moe_sp_tail(reduced, shared, prefix[0], length, w, axis_name="k3_sp",
                                    eps=eps, shared_reduced=True, n=n)
        if gathered:
            return output[None], tuple(pages[None] for pages in gathered[0])
        return output[None]

    sharded, replicated = P("k3_sp"), P()
    # The busiest count is the same on every rank: replicated, the branch
    # predicate needs no partition id.
    routed = jax.shard_map(
        route, mesh=mesh, in_specs=(sharded, sharded, replicated, replicated),
        out_specs=(sharded,) * 5 + (replicated, sharded), check_vma=False,
    )
    def shard_experts(writes_into):
        def body(*operands):
            if writes_into:
                *operands, into = operands
                return experts(*operands, into=into)
            return experts(*operands)
        return jax.shard_map(
            body, mesh=mesh,
            in_specs=(sharded,) * 2 + (replicated,) * 2 + (sharded,) * 6 + (replicated,) + ring_specs
            + (sharded,) * writes_into,
            out_specs=sharded if prepare is None else (sharded, sharded), check_vma=False,
        )

    fused_experts, fused_experts_into = shard_experts(False), shard_experts(True)
    reference = k._make_indexed_moe_sp_ring_reference(mesh, seq_len=seq_len)

    def run(hidden, prefix, families, length, slot, *ring_operands, into=None):
        families = {name: families[name] for name in k.MOE_FAMILIES}
        latent_all, ids, weights, counts, shared_mid, busiest, visits = routed(hidden, families, length, slot)
        if v2:      # no fallback to the reference path (it reads the production weight layout): `capacity` is the window's worst case, so every route is kept
            operands = (prefix, families, length, slot, latent_all, ids, weights, counts, shared_mid, visits,
                        busiest, *ring_operands)
            output = (fused_experts(*operands) if into is None or not tail_up
                      else fused_experts_into(*operands, into))
            if prepare is not None:
                output, pages = output
                return output, jnp.broadcast_to(busiest, (n,)), pages
        else:
            output = jax.lax.cond(
                busiest <= capacity,
                lambda: fused_experts(prefix, families, length, slot, latent_all, ids, weights,
                                      counts, shared_mid, visits, busiest),
                lambda: reference(hidden, prefix, families, length, slot),
            )
        return output, jnp.broadcast_to(busiest, (n,))

    return jax.jit(run)


def _choose(family, slot):
    return jax.lax.dynamic_index_in_dim(family, slot, axis=1, keepdims=False)


def _put_state(family, state, slot):
    return jax.lax.dynamic_update_slice(
        family, state[:, None], (0, slot, *([0] * (family.ndim - 2))))


MLA_LATENT_STATE_ROWS = 256  # window rows per transposed piece of the MLA latent state write
MLA_LATENT_STATE_DEPTH = 6  # its pieces in flight, each way


def _mla_latent_state_kernel(slot_ref, latent_hbm, state_in, state_hbm, rows_in, rows_out, sems):
    """Write ``latent_hbm`` (``[T, width]``) transposed into slot ``slot_ref[0]``
    of ``state_hbm`` (``[1, slots, width, T]``, ``state_in``'s buffer), one
    ``MLA_LATENT_STATE_ROWS``-row piece at a time, loads and stores
    ``rows_in.shape[0]`` deep."""
    del state_in
    rows = MLA_LATENT_STATE_ROWS
    depth = rows_in.shape[0]
    pieces = latent_hbm.shape[0] // rows
    slot = slot_ref[0]

    def load(i):
        return pltpu.make_async_copy(latent_hbm.at[pl.ds(i * rows, rows)], rows_in.at[i % depth],
                                     sems.at[0, i % depth])

    def store(i):
        return pltpu.make_async_copy(rows_out.at[i % depth], state_hbm.at[0, slot, :, pl.ds(i * rows, rows)],
                                     sems.at[1, i % depth])

    for i in range(min(depth - 1, pieces)):
        load(i).start()

    @pl.loop(0, pieces)
    def _(i):
        load(i).wait()
        pl.when(i + depth - 1 < pieces)(load(i + depth - 1).start)  # into the buffer piece i - 1 freed
        pl.when(i >= depth)(store(i - depth).wait)
        rows_out[i % depth] = rows_in[i % depth].T
        store(i).start()

    for i in range(max(pieces - depth, 0), pieces):
        store(i).wait()


def make_mla_latent_state_put(mesh, *, seq_len):
    """``put(family, latent, slot)``: ``_put_state(family, latent, slot)`` for
    the stage's MLA latents (``family`` ``[n, slots, seq_len, width]``,
    ``latent`` ``[n, seq_len, width]``, ``slot`` an index; TPU only). On TPU
    the family's buffer keeps the window minor (``width`` 576 is no multiple
    of 128), so its ``[.., width, seq_len]`` view is the same buffer and a
    kernel transposes the latents straight into it, where XLA transposes them
    into a fresh buffer and copies that into the family's."""
    if seq_len % MLA_LATENT_STATE_ROWS:
        raise ValueError(f"the MLA latent state write takes windows of whole {MLA_LATENT_STATE_ROWS}-row pieces")

    def local(family, latent, slot):
        view = jnp.swapaxes(family, 2, 3)
        width = view.shape[2]
        hbm = pl.BlockSpec(memory_space=pltpu.HBM)
        view = pl.pallas_call(
            _mla_latent_state_kernel,
            out_shape=jax.ShapeDtypeStruct(view.shape, view.dtype),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                in_specs=(hbm, hbm),
                out_specs=hbm,
                scratch_shapes=(
                    pltpu.VMEM((MLA_LATENT_STATE_DEPTH, MLA_LATENT_STATE_ROWS, width), view.dtype),
                    pltpu.VMEM((MLA_LATENT_STATE_DEPTH, width, MLA_LATENT_STATE_ROWS), view.dtype),
                    pltpu.SemaphoreType.DMA((2, MLA_LATENT_STATE_DEPTH)),
                ),
            ),
            input_output_aliases={2: 0},
            name="kimi_prefill_stage_mla_latent_state",
        )(jnp.clip(slot, 0, view.shape[1] - 1), latent[0], view)
        return jnp.swapaxes(view, 2, 3)

    sharded = P("k3_sp")
    put = jax.shard_map(local, mesh=mesh, in_specs=(sharded, sharded, P()), out_specs=sharded, check_vma=False)
    return lambda family, latent, slot: put(family, latent, _scalar(slot))


def _put_mla_states(states, updates, slot, put_latents):
    """``_put_state`` of each MLA state family, the latents (the first) by ``put_latents``."""
    latents, *rest = states
    return (put_latents(latents, updates[0], slot),
            *(_put_state(family, update, slot) for family, update in zip(rest, updates[1:], strict=True)))


def _scalar(value):
    return jnp.asarray([value], jnp.int32)


def _stage_moe(mesh, seq_len, moe_path, page_ring=None):
    """``run(hidden, prefix, families, length, slot) -> (output, routes)``:
    the fused expert pipeline (``routes``: the busiest chip's route count;
    windows up to 8K, whose token sums fit VMEM) or the SparseCore path
    (``routes`` zero). ``page_ring``: ``make_moe_layer_stage``'s (the fused
    v2 pipeline only)."""
    if moe_path == "fused" and seq_len <= 8192:
        return make_moe_layer_stage(mesh, seq_len=seq_len, page_ring=page_ring)
    if page_ring is not None:
        raise ValueError("the prefix page ring runs in the fused v2 prefill MoE")
    if k._config().prefill_moe_v2:
        raise ValueError(
            f"prefill_moe_v2 loads the experts in the v2 layout, which the SparseCore path (window {seq_len}, moe_path {moe_path}) cannot read")
    reference = k._make_indexed_moe_sp_ring_reference(mesh, seq_len=seq_len)
    n = mesh.size

    def run(hidden, prefix, families, length, slot, into=None):  # `into`: a buffer hint the reference does not take
        return reference(hidden, prefix, families, length, slot), jnp.zeros((n,), jnp.int32)

    return run


def make_stage_group4(mesh, *, seq_len, segments, prefix_capacity, slots, first=False,
                      mla_flash_tile=256, moe_path="fused", tap_offset=None, dsa=None,
                      rope_probe=False):
    """One runtime-indexed group at layers 4g..4g+3 of a stage whose weight
    families start at ``slots`` (``rank_loader.stage_slots``): three KDA
    layers and one MLA layer, each followed by its MoE (layer 0, with
    ``first``: the dense FFN). ``run(prefix, blocks, common, kda_families,
    mla_families, moe_families, kda_state, mla_state, length, group,
    segment_desc, arena)`` as ``make_regular_group4_sp_indexed``, the
    states stage-local (``kda_state``: ``(rec, hist, rec_at, hist_at)``,
    ``[n, stage KDA layers, segments, 4, ...]``), then the busiest chip's
    route count of its MoE layers (``[n]``); with ``tap_offset``, then the
    residual stream entering layer ``4g + tap_offset`` (a DSpark aux layer;
    offset 0: the group's input ``prefix``).
    ``mla_families``' :data:`MLA_LAYER_FAMILIES` and :data:`MLA_LAYER_TRANSPOSED`
    are the group's MLA layer's own (``[n, ...]``), the others stacked as the
    stage's.
    With ``dsa`` (``make_mla_layer_stage``), ``mla_families`` also hold the
    indexer's, ``mla_state`` is ``(latents, key bytes, exponents)`` and
    ``run`` takes ``index_cache``, the index-key cache and the MLA layer's slot.
    With the fused v2 MoE and the sparse rows, the MLA layer's index pages
    are all-gathered in the GU kernel of the MoE before it (``page_ring``),
    whose loops leave the links idle, instead of in series in the layer."""
    n = k.check_mesh(mesh, "stage group")
    if tap_offset is not None and not 0 <= tap_offset < 4:
        raise ValueError("tap_offset must name one of the group's layers")
    k.check_window(seq_len, "stage group", n)
    sharding = NamedSharding(mesh, P("k3_sp"))
    # The group's first FFN mixture writes its blocks' inverse RMS, which the later separate mixtures read: the
    # blocks and their active count do not change within a group (4-aligned inside a block's 12 layers, so the MLA
    # layer's mixture at offset 3 has the FFN mixtures' count).
    mixture_write = k.make_mixture_norm_sp(mesh, seq_len=seq_len, inverses="write")
    mixture_read = k.make_mixture_norm_sp(mesh, seq_len=seq_len, inverses="read")
    kda = make_kda_layer_stage(mesh, seq_len=seq_len, segments=segments)
    # After the group's first layer the input rows are the previous MoE's output, dead once read: writing in
    # place gives the rows one tiling for the mixture norm and the MoE tail (not a relayout copy per layer).
    # The group's input keeps a fresh KDA output: XLA would relay it out ahead of an in-place KDA write.
    kda_in_place = make_kda_layer_stage(mesh, seq_len=seq_len, segments=segments, in_place=True)
    mla = make_mla_layer_stage(mesh, seq_len=seq_len, flash_tile=mla_flash_tile,
                               segments=segments, prefix_capacity=prefix_capacity, dsa=dsa,
                               rope_probe=rope_probe,
                               layer_families=MLA_LAYER_FAMILIES + tuple(MLA_LAYER_TRANSPOSED))
    moe = _stage_moe(mesh, seq_len, moe_path)
    put_latents = make_mla_latent_state_put(mesh, seq_len=seq_len)
    config = k._config()
    index_ring = (dsa is not None and config.mla_sparse_prefill == "rows" and config.prefill_moe_v2
                  and moe_path == "fused" and seq_len <= 8192)
    sharded_spec, replicated_spec = P("k3_sp"), P()

    @functools.cache
    def ring_moe(page_tokens):  # the MoE before the MLA layer, gathering its index pages
        def prepare(cache, slot, ids, local):
            return _index_page_ring((cache, slot), ids, local, count=segments, page_tokens=page_tokens)

        return _stage_moe(mesh, seq_len, moe_path, page_ring=(
            prepare, (sharded_spec, replicated_spec, sharded_spec, sharded_spec)))

    dense = k.make_dense_ffn_sp(mesh, seq_len=seq_len) if first else None
    mla_states = 1 if dsa is None else 3
    layer_lo, kda_lo = slots["layer"][0], slots["kda"][0]
    mla_lo, moe_lo = slots["mla"][0], slots["moe"][0]

    def run(prefix, blocks, common, kda_families, mla_families, moe_families,
            kda_state, mla_state, length, group, segment_desc, arena, index_cache=(), arena_groups=None):
        base = group[0] * 4
        group_input = group_rows = prefix  # group_rows: the buffer of the group input's, once its rows are dead
        kda_states = tuple(kda_state)
        mla_cache = tuple(mla_state)
        routes = jnp.zeros((n,), jnp.int32)
        tap = None
        index_pages = ()
        inverses = None  # the blocks' inverse RMS, from the group's first FFN mixture
        # An in-place update of one snapshot (a cond would copy all eight). The read and the write name the
        # same slice, so XLA fuses both into one pass (an indexed read would be copied out first).
        at = (0, base // 12, 0, 0)
        current = jax.lax.dynamic_slice(blocks, at, (blocks.shape[0], 1, *blocks.shape[2:]))
        blocks = jax.lax.dynamic_update_slice(
            blocks, jnp.where(base % 12 == 0, prefix[:, None], current), at)
        for offset in range(4):
            index = base + offset
            if offset == tap_offset:
                tap = prefix
            attn_res = _choose(common["attn_res"], index - layer_lo)
            attn_norm = _choose(common["attn_norm"], index - layer_lo)
            attn_active = _scalar((index - 1) // 12 + 1)
            if offset < 3:
                kda_slot = base - group[0] + offset  # the layer's global KDA slot
                slot = kda_slot - kda_lo
                in_place = offset and offset != tap_offset  # a tapped input stays live past the layer
                after_attention, *states = (kda_in_place if in_place else kda)(
                    prefix, blocks, attn_res, attn_norm, kda_families,
                    _choose(kda_states[0], slot), _choose(kda_states[1], slot),
                    attn_active, length, _scalar(slot), segment_desc,
                    _scalar((kda_slot % 9 == 0).astype(jnp.int32)),
                )
                kda_states = tuple(_put_state(family, state, slot)
                                   for family, state in zip(kda_states, states, strict=True))
            else:
                slot = group[0] - mla_lo
                after_attention, *updates = mla(
                    prefix, blocks, attn_res, attn_norm, attn_active, mla_families,
                    segment_desc, length, _scalar(slot), arena, index_cache, arena_groups, index_pages,
                    block_inverses=inverses,
                )
                mla_cache = _put_mla_states(mla_cache, updates, slot, put_latents)
            ffn_mixture = (
                after_attention, blocks, _choose(common["mlp_res"], index - layer_lo),
                _choose(common["ffn_norm"], index - layer_lo),
                _scalar(index // 12 + 1),
            )
            if offset == 0:
                # Into the group input's buffer, dead after the KDA layer read it (a tuple output is relaid out).
                ffn_input, inverses = mixture_write(*ffn_mixture, group_input)
                group_rows = ffn_input
            else:
                ffn_input = mixture_read(*ffn_mixture, inverses)
            if dense is not None and offset == 0:
                prefix = dense(ffn_input, after_attention, common["dense_gu"],
                               common["dense_down"], length)
            elif index_ring and offset == 2:
                (pool,) = arena.pools
                prefix, busiest, index_pages = ring_moe(pool.shape[-3] * pool.shape[-2])(
                    ffn_input, after_attention, moe_families, length, _scalar(index - 1 - moe_lo),
                    *index_cache, *_arena_prefix(arena, arena_groups))
                routes = jnp.maximum(routes, busiest)
            else:
                # The group's last layer writes its rows into the input's buffer (the group's output buffer when
                # donated), in its tiling: XLA would otherwise retile the kernel's output and relay it out at the end.
                # The first FFN mixture's rows hold that buffer by then.
                prefix, busiest = moe(ffn_input, after_attention, moe_families, length,
                                      _scalar(index - 1 - moe_lo), into=group_rows if offset == 3 else None)
                routes = jnp.maximum(routes, busiest)
        if tap_offset is None:
            return prefix, blocks, kda_states, mla_cache, routes
        return prefix, blocks, kda_states, mla_cache, routes, tap

    return jax.jit(run, out_shardings=(
        sharding, sharding, (sharding,) * 4, (sharding,) * mla_states, sharding)
        + ((sharding,) if tap_offset is not None else ()))


def make_stage_final(mesh, *, seq_len, segments, prefix_capacity, slots, mla_flash_tile=256,
                     moe_path="fused", dsa=None, rope_probe=False):
    """The last stage's layer 92 (MLA and its MoE) and each sequence's
    first-token logits: ``run(prefix, blocks, common, mla_families,
    moe_families, mla_state, length, segment_desc, arena, io, index_cache)``
    returns ``(logits [segments, V] replicated, mla_state, routes)``; ``dsa``
    and ``index_cache`` as :func:`make_stage_group4`."""
    k.check_mesh(mesh, "stage final")
    mixture = k.make_mixture_norm_sp(mesh, seq_len=seq_len)
    mla = make_mla_layer_stage(mesh, seq_len=seq_len, flash_tile=mla_flash_tile,
                               segments=segments, prefix_capacity=prefix_capacity, dsa=dsa,
                               rope_probe=rope_probe)
    moe = _stage_moe(mesh, seq_len, moe_path)
    put_latents = make_mla_latent_state_put(mesh, seq_len=seq_len)
    logits_op = k.make_prefill_logits_sp(mesh, seq_len=seq_len, layers=93, segments=segments)
    layer = 92 - slots["layer"][0]
    mla_slot, moe_slot = 23 - slots["mla"][0], 91 - slots["moe"][0]

    def run(prefix, blocks, common, mla_families, moe_families, mla_state, length,
            segment_desc, arena, io, index_cache=(), arena_groups=None):
        active = _scalar(8)
        after_attention, *updates = mla(
            prefix, blocks, _choose(common["attn_res"], layer), _choose(common["attn_norm"], layer),
            active, mla_families, segment_desc, length, _scalar(mla_slot), arena, index_cache, arena_groups,
        )
        mla_state = _put_mla_states(mla_state, updates, mla_slot, put_latents)
        ffn_input = mixture(after_attention, blocks, _choose(common["mlp_res"], layer),
                            _choose(common["ffn_norm"], layer), active)
        prefix, routes = moe(ffn_input, after_attention, moe_families, length, _scalar(moe_slot))
        logits = logits_op(prefix, blocks, io["output_res"], io["final_norm"], io["lm_head"],
                           segment_desc)
        logits = jax.shard_map(
            lambda part: jax.lax.all_gather(part[0], "k3_sp", axis=1, tiled=True),
            mesh=mesh, in_specs=(P("k3_sp"),), out_specs=P(), check_vma=False,
        )(logits)
        return logits, mla_state, routes

    return jax.jit(run)


def stage_layers(stages: int = 4) -> tuple[tuple[int, int], ...]:
    """The [first, last) layers of each of ``stages`` pipeline stages."""
    if stages not in PIPELINE_STAGE_LAYERS:
        raise NotImplementedError(
            f"the K3 prefill runs as {' or '.join(map(str, PIPELINE_STAGE_LAYERS))} "
            f"pipeline stages, not {stages}")
    return PIPELINE_STAGE_LAYERS[stages]


def stage_plan(stage: int, stages: int = 4) -> dict:
    """A stage's layers, family slots and op sequence: ``groups`` are the
    global 4-layer group indices its group ops run (group 0 with the
    embedding and the dense FFN), ``final`` whether it ends with layer 92."""
    first, last = stage_layers(stages)[stage]
    slots = stage_slots(first, last)
    groups = tuple(range(first // 4, min(last, 92) // 4))
    return dict(first=first, last=last, slots=slots, groups=groups, final=last == 93,
                kda_layers=slots["kda"][1] - slots["kda"][0],
                mla_layers=slots["mla"][1] - slots["mla"][0])
