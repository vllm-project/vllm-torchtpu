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
"""Fused EP16/TP2 (or EP8/TP4) prefill MoE for 512- through 8192-token windows.

Schedule:
  1. Router/latent/shared projections overlap the incremental Top16, route sort,
     route exchange, packed latent ring and shared-output reduction.
  2. Compact routing metadata moves to SMEM. GU/SiTU and the first down column
     share a pipeline; later down columns overlap token combine and reduction.
  3. The reduced VMEM shard is normalized, projected up and added to the shared
     expert and residual outputs.

The factory at the end is the only production entry point. The small-window, 4K
and 8K schedules are selected by window size; 8K skew overflow retains every route via
an uncapped fallback. Python generators split work at tracing time, allowing
independent vector/communication work between MXU panels without extra calls.
"""

import dataclasses
import functools
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec as P

from .. import precision
from .. import prefill_megakernel as k
from .indexed_ragged_gmm import _PackedRows
from .routing_topk_kernel import SELECT_CHUNK, renormalize_top16, top16_sweep


@dataclasses.dataclass(frozen=True)
class _Experts:
    """A rank's routed-expert layout: ``local`` experts of a group shared by
    ``ranks`` ranks, each holding a ``middle``-wide slice of the intermediate."""

    local: int
    middle: int

    @property
    def groups(self) -> int:
        return 896 // self.local

    @property
    def ranks(self) -> int:
        return 32 // self.groups


EP16 = _Experts(local=56, middle=1536)
EP8 = _Experts(local=112, middle=768)

# Previous-tile rows each MXU panel of an 8K remaining-column down tile folds
# in, per down bucket body (64, 128, 192, 256 rows); rows past them go to the
# unmasked tail loop. The 192/256-row bodies leave VALU slots idle under their
# dequantization, so their folds cost little; the smaller bodies do not.
DOWN_PANEL_ROWS_8K = (4, 8, 16, 32)

# DOWN_PANEL_ROWS_8K when the folds read their routing weights from VMEM
# (_routed_experts' probability_rows): a fold then costs fewer bundles than a
# route of the combine tail loop, so the 192/256-row bodies fold a whole
# previous tile.
VECTOR_DOWN_PANEL_ROWS_8K = (4, 8, 48, 64)

# Previous-tile rows each MXU panel of an 8K first-column down tile folds in,
# after the GU panels' folds. The down body has VALU and scalar slots to spare,
# so folds there are cheaper than the one-row combine loop that takes the rest.
FIRST_DOWN_PANEL_ROWS_8K = 16

# Routed rows per chunk of the 8K combine loop; rows past whole chunks go to
# its one-row tail loop.
COMBINE_ROWS_8K = 16

# Row step of the 8K GU/SiTU buckets above 128 rows.
GU_BUCKET_STEP_8K = 32

# Row tile of the 8K remaining down columns, where an expert's 256-row piece
# and the tile after it run as one pipeline step (_join_tiles).
REMAINING_TILE_M_8K = 512

# Grid steps of an 8K remaining down column per poll of the previous
# column's reduce-scatter ring. A ring hop spans several steps, so polling
# every step mostly finds nothing ready.
RING_POLL_STRIDE_8K = 2

# Concurrent remote copies carrying the shared expert's partner rows across the
# chip pair in routed_experts_ring.
PAIR_EXCHANGE_COPIES = 4


def experts_for(expert_parallel: int) -> _Experts:
    """The layout of ``prefill_expert_parallel`` 16 or 8."""
    if expert_parallel not in (8, 16):
        raise ValueError("Fused prefill MoE supports EP16/TP2 and EP8/TP4")
    return EP16 if expert_parallel == 16 else EP8


def _floordiv_pow2(value, divisor):
    """``value // divisor`` for a power-of-two ``divisor`` (a Python int at
    trace time): one arithmetic shift. Both round toward -inf, so it is exact
    for negative values too, where Mosaic lowers a signed ``//`` to a sign
    test, absolute value and fix-up sequence."""
    divisor = int(divisor)
    assert divisor > 0 and divisor & (divisor - 1) == 0
    return value >> (divisor.bit_length() - 1)


def _mod_pow2(value, divisor):
    """``value % divisor`` for a power-of-two ``divisor``: one mask, exact for
    negative values (Python's floor-mod sign rule)."""
    divisor = int(divisor)
    assert divisor > 0 and divisor & (divisor - 1) == 0
    return value & (divisor - 1)


# The bitonic route sort's register window: 4096 routes, 32 rows of 128.
_SORT_WINDOW, _SORT_ROWS = 4096, 32


def _bitonic_partner(value, distance, lane):
    """Each element's partner at ``distance`` (under the window) in a
    ``[_SORT_ROWS, 128]`` window; ``lane``: the window's lane iota."""
    rows = _SORT_ROWS
    if distance >= 1024:
        # Reorder register-sized chunks without a gather-index constant.
        return jnp.concatenate(
            [
                value[
                    8 * (i ^ _floordiv_pow2(distance, 1024)) : 8 * (i ^ _floordiv_pow2(distance, 1024)) + 8
                ]
                for i in range(_floordiv_pow2(rows, 8))
            ],
            axis=0,
        )
    if distance >= 128:
        shape3 = (_floordiv_pow2(rows, 8), 8, 128)
        index = jax.lax.broadcasted_iota(jnp.int32, shape3, 1)
        return jnp.take_along_axis(
            value.reshape(shape3),
            index ^ _floordiv_pow2(distance, 128),
            axis=1,
            mode="promise_in_bounds",
        ).reshape(value.shape)
    return jnp.take_along_axis(
        value, lane ^ distance, axis=1, mode="promise_in_bounds"
    )


def _bitonic_window(x, p, global_position, passes, lane):
    """The in-window ``(distance, group)`` passes on one window's keys ``x``
    and probabilities ``p``, at network positions ``global_position``."""
    for distance, group in passes:
        y, q = _bitonic_partner(x, distance, lane), _bitonic_partner(p, distance, lane)
        descending = (global_position & group) != 0
        upper = (global_position & distance) != 0
        take_min = ~(descending ^ upper)
        keep = ~((x < y) ^ take_min)
        x, p = jnp.where(keep, x, y), jnp.where(keep, p, q)
    return x, p


def _bitonic_schedule(size, first_stage=1):
    """The network's passes from ``first_stage`` (the stage merging bitonic
    runs of ``2**first_stage``) in order: ``("window", passes)`` for a run of
    in-window passes, ``("cross", distance, group)`` for a cross-window one."""
    assert size >= _SORT_WINDOW and size & (size - 1) == 0
    pending = []
    for stage in range(first_stage, size.bit_length()):
        for shift in reversed(range(stage)):
            distance, group = 1 << shift, 1 << stage
            if distance < _SORT_WINDOW:
                pending.append((distance, group))
                continue
            if pending:
                yield "window", tuple(pending)
                pending = []
            yield "cross", distance, group
    if pending:
        yield "window", tuple(pending)


def _sort_route_steps(keys, probabilities, *, size):
    """Yield after each 4096-route window of the in-place bitonic network.

    Keys encode (local expert, original route position), so all live keys are
    unique and the result has deterministic expert-major/token-major order.
    Probability values follow exactly the same swaps as their keys.
    """
    window, rows = _SORT_WINDOW, _SORT_ROWS
    shape = (rows, 128)
    row = jax.lax.broadcasted_iota(jnp.int32, shape, 0)
    lane = jax.lax.broadcasted_iota(jnp.int32, shape, 1)
    positions = row * 128 + lane

    def view(ref, ordinal):
        return ref.at[pl.ds(ordinal * rows, rows), :]

    for kind, *spec in _bitonic_schedule(size):
        if kind == "window":
            (passes,) = spec
            for ordinal in range(size // window):
                kr, pr = view(keys, ordinal), view(probabilities, ordinal)
                global_position = positions + ordinal * window
                kr[...], pr[...] = _bitonic_window(kr[...], pr[...], global_position, passes, lane)
                yield
            continue
        distance, group = spec
        stride = distance // window
        for ordinal in range(size // (2 * window)):
            low = ordinal // stride * (2 * stride) + ordinal % stride
            high = low + stride
            kl, kh = view(keys, low), view(keys, high)
            plow, phigh = view(probabilities, low), view(probabilities, high)
            x, y, p, q = kl[...], kh[...], plow[...], phigh[...]
            ascending = (low * window & group) == 0
            keep = ~((x < y) ^ ascending)
            kl[...], kh[...] = jnp.where(keep, x, y), jnp.where(keep, y, x)
            plow[...], phigh[...] = jnp.where(keep, p, q), jnp.where(keep, q, p)
            yield


# Compiled bundles per loop iteration of _sort_route_loops' tasks: one
# in-window pass of a window, one cross-window pair
# (deviceless, jax 0.11.2 / libtpu 0.0.50).
_WINDOW_PASS_COST = 24
_CROSS_PAIR_COST = 22


def _sort_route_loops(keys, probabilities, *, size, first_stage=1):
    """``_sort_route_steps``' network from ``first_stage`` as loop tasks
    ``(iterations, cost, emit(begin, end))``, in order: each task one
    ``pl.loop`` body however many windows it covers, for a kernel that runs
    the sort between other work without unrolling it."""
    window, rows = _SORT_WINDOW, _SORT_ROWS
    shape = (rows, 128)

    def view(ref, ordinal):
        return ref.at[pl.ds(pl.multiple_of(ordinal * rows, rows), rows), :]

    def window_task(passes):
        def emit(begin, end):
            @pl.loop(begin, end)
            def _(ordinal):
                lane = jax.lax.broadcasted_iota(jnp.int32, shape, 1)
                positions = jax.lax.broadcasted_iota(jnp.int32, shape, 0) * 128 + lane
                kr, pr = view(keys, ordinal), view(probabilities, ordinal)
                kr[...], pr[...] = _bitonic_window(
                    kr[...], pr[...], positions + ordinal * window, passes, lane)

        return size // window, len(passes) * _WINDOW_PASS_COST, emit

    def cross_task(distance, group):
        stride = distance // window

        def emit(begin, end):
            @pl.loop(begin, end)
            def _(ordinal):
                low = _floordiv_pow2(ordinal, stride) * (2 * stride) + _mod_pow2(ordinal, stride)
                kl, kh = view(keys, low), view(keys, low + stride)
                plow, phigh = view(probabilities, low), view(probabilities, low + stride)
                x, y, p, q = kl[...], kh[...], plow[...], phigh[...]
                ascending = (jnp.full(shape, low * window) & group) == 0
                keep = ~((x < y) ^ ascending)
                kl[...], kh[...] = jnp.where(keep, x, y), jnp.where(keep, y, x)
                plow[...], phigh[...] = jnp.where(keep, p, q), jnp.where(keep, q, p)

        return size // (2 * window), _CROSS_PAIR_COST, emit

    return [window_task(*spec) if kind == "window" else cross_task(*spec)
            for kind, *spec in _bitonic_schedule(size, first_stage)]


def _merge_passes(group):
    """The in-window passes of the network stage merging into runs of
    ``group``, a window or more (a runtime value)."""
    return tuple((1 << shift, group) for shift in reversed(range(_SORT_WINDOW.bit_length() - 1)))


def _sort_window(keys, probabilities, ordinal, passes):
    """``_bitonic_window``'s ``passes`` on window ``ordinal`` (a runtime value)
    of the sort buffers: a ``_sort_route_loops`` window task's body.
    Straight-line, so it can share a basic block with MXU work."""
    rows, shape = _SORT_ROWS, (_SORT_ROWS, 128)
    lane = jax.lax.broadcasted_iota(jnp.int32, shape, 1)
    positions = jax.lax.broadcasted_iota(jnp.int32, shape, 0) * 128 + lane
    window = pl.ds(pl.multiple_of(ordinal * rows, rows), rows)
    kr, pr = keys.at[window, :], probabilities.at[window, :]
    kr[...], pr[...] = _bitonic_window(kr[...], pr[...], positions + ordinal * _SORT_WINDOW, passes, lane)


# The most window merges one gate/up unit of latent_all_gather_shared takes.
MERGE_SLOTS = 4


def _stage_units(stage, per, units, steps):
    """The ``[first, end)`` of ``units`` gate/up units, spread evenly over ring
    ``steps``, that run in network ``stage``'s ``per`` steps from step 1."""
    return [(1 + (stage + i) * per) * units // steps for i in (0, 1)]


def _merge_plan(stages, steps, units, windows, most=MERGE_SLOTS):
    """Where latent_all_gather_shared merges each of the ``stages`` network
    stages' ``windows`` windows: stage s in the units of ``per`` ring steps
    from step 1 + s ``per``, up to ``slots`` windows a unit, or, when those
    units are too few for ``most`` a unit, in a loop before them. Returns
    ``(per, slots, in_units)``, ``in_units`` per stage."""
    per = (steps - 1) // stages
    if per < 1:
        raise ValueError("each window merge stage needs a ring step")
    counts = [end - first for first, end in (_stage_units(s, per, units, steps) for s in range(stages))]
    in_units = [count * most >= windows for count in counts]
    slots = max((pl.cdiv(windows, count) for count, fits in zip(counts, in_units) if fits), default=0)
    return per, slots, in_units


def _spread(tasks, parts):
    """Cut loop ``tasks`` (``_sort_route_loops``' form), in order, into
    ``parts`` consecutive pieces of about equal cost: per part, its
    ``(emit, begin, end)`` loop ranges."""
    total = sum(iterations * cost for iterations, cost, _ in tasks)
    plan = [[] for _ in range(parts)]
    done = 0
    for iterations, cost, emit in tasks:
        begin = 0
        while begin < iterations:
            part = min(parts - 1, done * parts // total)
            room = (part + 1) * total - done * parts  # in units of cost / parts
            take = iterations - begin
            if part < parts - 1:
                take = max(1, min(take, -(-room // (cost * parts))))
            plan[part].append((emit, begin, begin + take))
            begin += take
            done += take * cost
    return plan


# The sort key of a route no local expert takes, and of padding: above every
# live key.
_DEAD_KEY = 2**31 - 1

# Words of four 8-bit expert tallies each counting loop of _stage_route_tasks
# carries.
_COUNT_QUADS = 16


def _stage_route_keys(keys, probabilities, *, routes, base, bits, experts):
    """Turn this rank's ``routes`` expert IDs (``keys[:routes / 128]``) and
    probabilities (``probabilities[:routes / 128]``), in (token, slot) order,
    into window sort keys in place: the global expert (``experts`` for a dead
    route) over the window route position ``base`` + index. The rest of
    ``keys`` is padding."""
    shape = (8, 128)

    @pl.loop(0, _floordiv_pow2(routes, 1024))
    def _(block):
        index = pl.ds(pl.multiple_of(block * 8, 8), 8)
        ids, probs = keys[index, :], probabilities[index, :]
        live = (probs != 0) & (ids >= 0) & (ids < experts)
        position = (base + block * 1024 + jax.lax.broadcasted_iota(jnp.int32, shape, 0) * 128
                    + jax.lax.broadcasted_iota(jnp.int32, shape, 1))
        keys[index, :] = (jnp.where(live, ids, experts) << bits) | position

    rows = _floordiv_pow2(routes, 128)
    if rows < keys.shape[0]:
        keys[rows:, :] = jnp.full((keys.shape[0] - rows, 128), _DEAD_KEY, jnp.int32)
        probabilities[rows:, :] = jnp.zeros((keys.shape[0] - rows, 128), jnp.float32)


def _stage_route_tasks(keys, probabilities, counts, busiest, *, bits, first, local, experts, run, capacity):
    """The window's routes (``keys``/``probabilities``: every rank's
    ``_stage_route_keys`` output, each run of ``run`` sorted) to this rank's
    expert-major, token-major routes, as loop tasks: the first
    ``capacity / 128`` rows become each route's token and weight (zero past
    the last), ``counts`` the routes of each of the ``local`` experts from
    ``first``, ``busiest`` the most routes any rank's experts take.

    Every live key is unique, so the bitonic network leaves exactly argsort's
    order. Rekeyed to this rank's experts, a sorted run reads dead, then live
    ascending, then dead: a rotation of an ascending run, so bitonic, and the
    network goes on from the stage merging runs of ``run``.

    Returns ``(rekey, counts, stages, extract)``, run in this order but for
    ``counts``, which only need ``rekey``: per network stage, its
    cross-window tasks and the ``group`` of its window merges, which take
    ``_sort_window`` on every window with ``_merge_passes(group)``."""
    size = keys.shape[0] * 128
    shape = (8, 128)
    blocks = _floordiv_pow2(size, 1024)

    def block(i):
        return pl.ds(pl.multiple_of(i * 8, 8), 8)

    def rekey(begin, end):
        def body(i, below):
            key = keys[block(i), :]
            expert = key >> bits
            below = tuple(c + jnp.where(expert < g * local, 1, 0) for g, c in enumerate(below, 1))
            mine = expert - first
            live = (mine >= 0) & (mine < local)
            keys[block(i), :] = jnp.where(live, (mine << bits) | (key & ((1 << bits) - 1)), _DEAD_KEY)
            return below

        groups = experts // local
        below = jax.lax.fori_loop(0, blocks, body, (jnp.zeros(shape, jnp.int32),) * groups)
        totals = [jnp.sum(below[0])] + [jnp.sum(b) - jnp.sum(a) for a, b in zip(below, below[1:])]
        busiest[...] = functools.reduce(jnp.maximum, totals)[None]

    # A lane meets one route a block: its 8-bit tallies, four experts a word, can't overflow.
    assert blocks < 256

    def count(chunk):
        quads = range(chunk * _COUNT_QUADS, min(pl.cdiv(local, 4), (chunk + 1) * _COUNT_QUADS))

        def emit(begin, end):
            def body(i, tallies):
                expert = keys[block(i), :] >> bits
                one, quad = 1 << ((expert & 3) << 3), expert >> 2
                return tuple(t + jnp.where(quad == q, one, 0) for q, t in zip(quads, tallies))

            tallies = jax.lax.fori_loop(0, blocks, body, (jnp.zeros(shape, jnp.int32),) * len(quads))
            index = jnp.arange(local, dtype=jnp.int32)
            total = jnp.zeros((local,), jnp.int32) if chunk == 0 else counts[...]
            for q, t in zip(quads, tallies):
                for e in range(4 * q, min(local, 4 * q + 4)):
                    total = jnp.where(index == e, jnp.sum((t >> ((e & 3) << 3)) & 255), total)
            counts[...] = total

        return 1, blocks * (3 * len(quads) + 6) // 2, emit

    def extract(begin, end):
        @pl.loop(begin, end)
        def _(i):
            key = keys[block(i), :]
            live = key < (local << bits)
            keys[block(i), :] = jnp.where(live, _floordiv_pow2(key & ((1 << bits) - 1), 16), 0)
            probabilities[block(i), :] = jnp.where(live, probabilities[block(i), :], 0.0)

    first_stage = run.bit_length() - 1
    stages, crosses = [], []
    for (kind, *spec), task in zip(_bitonic_schedule(size, first_stage),
                                   _sort_route_loops(keys, probabilities, size=size, first_stage=first_stage)):
        if kind == "cross":
            crosses.append(task)
            continue
        (passes,) = spec
        groups = {group for _, group in passes}
        assert len(groups) == 1 and passes == _merge_passes(*groups), passes
        stages.append((crosses, groups.pop()))
        crosses = []
    assert not crosses
    return (
        (1, blocks * 12, rekey),
        [count(chunk) for chunk in range(pl.cdiv(local, 4 * _COUNT_QUADS))],
        stages,
        (_floordiv_pow2(capacity, 1024), 9, extract),
    )


class _Top16:
    """Incremental biased sigmoid Top16; ties choose the lowest expert ID."""

    def __init__(self, logits, bias):
        rows, experts = logits.shape
        self.raw = precision.by_rows(precision.sigmoid, logits)
        self.scores = self.raw + bias
        self.experts = jax.lax.broadcasted_iota(jnp.int32, logits.shape, 1)
        self.slots = jax.lax.broadcasted_iota(jnp.int32, (rows, 16), 1)
        self.selected = jnp.zeros((rows, 16), jnp.int32)
        self.probabilities = jnp.zeros((rows, 16), jnp.float32)
        self.index = 0

    def step(self):
        best = jnp.max(self.scores, axis=1, keepdims=True)
        winner = jnp.min(
            jnp.where(self.scores == best, self.experts, self.scores.shape[1]),
            axis=1,
            keepdims=True,
        )
        chosen = self.experts == winner
        probability = jnp.sum(jnp.where(chosen, self.raw, 0.0), axis=1, keepdims=True)
        self.selected = jnp.where(self.slots == self.index, winner, self.selected)
        self.probabilities = jnp.where(
            self.slots == self.index, probability, self.probabilities
        )
        self.scores = jnp.where(chosen, -jnp.inf, self.scores)
        self.index += 1

    def finish(self, valid):
        while self.index < 16:
            self.step()
        denominator = jnp.maximum(
            jnp.sum(self.probabilities, axis=1, keepdims=True), 1e-30
        )
        # Correctly rounded, as the official renormalization's division.
        normalized = precision.by_rows(precision.divide, self.probabilities, jnp.broadcast_to(denominator, self.probabilities.shape))
        return self.selected, jnp.where(valid, normalized, 0.0)


def _metadata_steps(
    wire,
    keys,
    probabilities,
    token_ids,
    counts,
    maximum,
    *,
    tokens,
    rank,
    counts_ready,
    experts=EP16,
    positions=False,
):
    """Build stable local routing metadata, yielding one prep/sort chunk at a time.

    The all-gathered wire contains 16 expert IDs followed by 16 probability bit
    patterns per token. Every rank counts all 16 expert groups at 8K, making the
    compact-capacity decision uniform before any conditional collective runs.
    """
    bits = (tokens * 16 - 1).bit_length()
    shape = (128, 16) if tokens < 4096 else (16, 128)
    local_experts, groups_count = experts.local, experts.groups
    expert_index = jnp.arange(local_experts, dtype=jnp.int32)
    group_index = jnp.arange(groups_count, dtype=jnp.int32)
    lanes = jax.lax.broadcasted_iota(jnp.int32, shape, 1)
    rows = jax.lax.broadcasted_iota(jnp.int32, shape, 0)
    total_counts = jnp.zeros((local_experts,), jnp.int32)
    total_groups = jnp.zeros((groups_count,), jnp.int32)
    for chunk in range(_floordiv_pow2(tokens, 128)):
        if tokens < 4096:
            records = wire[pl.ds(chunk * 32, 32), :].reshape(128, 32)
            ids = records[:, :16]
            probs = jax.lax.bitcast_convert_type(records[:, 16:], jnp.float32)
        else:
            # Keep IDs and probabilities in separate planes so 128-token
            # chunks need no interleaved-record reshape during metadata prep.
            chunks_per_rank = _floordiv_pow2(tokens, 4096)
            rank_base = (chunk // chunks_per_rank) * _floordiv_pow2(tokens, 128)
            chunk_base = (chunk % chunks_per_rank) * 16
            ids = wire[pl.ds(rank_base + chunk_base, 16), :]
            probs = jax.lax.bitcast_convert_type(
                wire[pl.ds(rank_base + _floordiv_pow2(tokens, 256) + chunk_base, 16), :],
                jnp.float32,
            )
        local = ids - (_floordiv_pow2(rank, experts.ranks) * local_experts)
        valid = (probs != 0) & (local >= 0) & (local < local_experts)
        local = jnp.where(valid, local, local_experts)
        original_position = chunk * 2048 + rows * shape[1] + lanes
        packed = (local << bits) | original_position
        keys[pl.ds(chunk * 16, 16), :] = packed.reshape(16, 128)
        probabilities[pl.ds(chunk * 16, 16), :] = probs.reshape(16, 128)
        # Count routes on the packed 16x128 layout.
        local_flat = local.reshape(16, 128)
        ids_flat = ids.reshape(16, 128)
        live_flat = probs.reshape(16, 128) != 0
        tile_counts = jnp.zeros((local_experts,), jnp.int32)
        for expert in range(local_experts):
            count = jnp.sum((local_flat == expert).astype(jnp.int32))
            tile_counts = jnp.where(expert_index == expert, count, tile_counts)
        total_counts += tile_counts
        if tokens == 8192:
            tile_groups = jnp.zeros((groups_count,), jnp.int32)
            groups = ids_flat // local_experts
            for group in range(groups_count):
                count = jnp.sum((live_flat & (groups == group)).astype(jnp.int32))
                tile_groups = jnp.where(group_index == group, count, tile_groups)
            total_groups += tile_groups
        yield
    counts[...] = total_counts
    if maximum is not None:
        maximum[...] = jnp.max(total_groups)[None]
    counts_ready()
    yield from _sort_route_steps(keys, probabilities, size=tokens * 16)

    @pl.loop(0, _floordiv_pow2(tokens * 16, 4096))
    def extract(chunk):
        index = pl.ds(chunk * 32, 32)
        # positions (C3): token * 16 + top-16 slot; otherwise the token.
        position = keys[index, :] & ((1 << bits) - 1)
        token_ids[index, :] = position if positions else _floordiv_pow2(position, 16)


def _dense_panels(lhs, weights, buffers, semaphores, *, columns):
    """Stream 256-column BF16 panels, with the next weight DMAs in flight.

    The yielded FP32 product is deliberately not stored here. The caller places
    independent routing/vector/communication work before consuming it so the
    compiler can schedule that work alongside the MXU product.
    """

    def source(panel):
        return weights.at[:, pl.ds(panel * 256, 256)]

    # With S buffers, S - 1 panels' weight DMAs are in flight ahead (the latent
    # split's 8192-token window streams through four).
    slots, panels = len(buffers), _floordiv_pow2(columns, 256)

    def copy(panel):
        return pltpu.make_async_copy(source(panel), buffers[panel % slots], semaphores[panel % slots])

    for panel in range(min(slots - 1, panels)):
        copy(panel).start()
    for panel in range(panels):
        bank = panel % slots
        copy(panel).wait()
        if panel + slots - 1 < panels:
            copy(panel + slots - 1).start()
        yield (
            panel * 256,
            jnp.matmul(lhs, buffers[bank][...], preferred_element_type=jnp.float32),
        )


def _latent_half_pair_panels(lhs, weights, buffers, semaphores):
    """Pair matching 256-column fragments of the two 1792-wide halves."""

    def source_column(panel):
        return _floordiv_pow2(panel, 2) * 256 + _mod_pow2(panel, 2) * 1792

    def copy(panel):
        return pltpu.make_async_copy(
            weights.at[:, pl.ds(source_column(panel), 256)],
            buffers[_mod_pow2(panel, 4)],
            semaphores[_mod_pow2(panel, 4)],
        )

    for panel in range(2):
        copy(panel).start()
    for panel in range(0, 14, 2):
        for j in range(2):
            copy(panel + j).wait()
        for j in range(2):
            if panel + 2 + j < 14:
                copy(panel + 2 + j).start()
        products = [
            jnp.matmul(
                lhs, buffers[_mod_pow2(panel + j, 4)][...], preferred_element_type=jnp.float32
            )
            for j in range(2)
        ]
        for j, product in enumerate(products):
            yield source_column(panel + j), product


def _route_gather_steps(payload, output, send, recv, *, rank):
    """Five recursive-doubling VMEM exchanges; one completion counter per round.

    Output ranges are immutable once received. A call-entry collective barrier
    is required, and callers must drain this generator before consuming output.
    """
    rows = payload.shape[0]
    output[pl.ds(rank * rows, rows), :] = payload[...]
    for stage in range(5):
        peers = 1 << stage
        peer = rank ^ peers
        origin = rank // peers * (peers * rows)
        incoming = peer // peers * (peers * rows)
        source = output.at[pl.ds(origin, peers * rows), :]
        destination = output.at[pl.ds(origin, peers * rows), :]
        received = output.at[pl.ds(incoming, peers * rows), :]
        transfer = pltpu.make_async_remote_copy(
            source,
            destination,
            send.at[stage],
            recv.at[stage],
            device_id=peer,
            device_id_type=pl.DeviceIdType.LOGICAL,
        )
        transfer.start()
        yield stage
        transfer.wait_send()
        # The local receive address differs from the destination on our peer.
        pltpu.make_async_remote_copy(
            received,
            received,
            send.at[stage],
            recv.at[stage],
            device_id=peer,
            device_id_type=pl.DeviceIdType.LOGICAL,
        ).wait_recv()


def _enter_mesh():
    """Match collective lifetimes before any peer can write another's scratch."""
    barrier = pltpu.get_barrier_semaphore()
    for peer in range(32):
        pl.semaphore_signal(
            barrier, 1, device_id=peer, device_id_type=pl.DeviceIdType.LOGICAL
        )
    pl.semaphore_wait(barrier, 32)


def _latent_gather_steps(
    tables, payload, received, output, send, recv, credits, stores, *, rank
):
    """Twelve directional streams, with two receive slots per stream.

    Windows up to 4K forward through VMEM, copying the completed receive slot into payload.
    8K forwards immutable final HBM ranges to avoid that copy. The latter still
    returns credits before reusing receive counters; immutable data alone does
    not make reusing an unconsumed semaphore safe.
    """
    rows = payload.shape[0]
    assert rows in (16, 32, 64, 128, 256)
    regions = []
    begin = 0
    for stream in range(12):
        size = rows // 12 + (stream < rows % 12)
        family = _floordiv_pow2(stream, 2) % 3
        direction = -1 if _mod_pow2(stream, 2) == 0 else 1
        position = tables[family, 0, rank]
        target = tables[family, 1, _mod_pow2(position + 32 + direction, 32)]
        source_peer = tables[family, 1, _mod_pow2(position + 32 - direction, 32)]
        regions.append((begin, size, family, direction, position, target, source_peer))
        begin += size

    def destination(region, step):
        begin, size, family, direction, position, _, _ = region
        owner = tables[family, 1, _mod_pow2(position + 64 - direction * step, 32)]
        return output.at[pl.ds(owner * rows + begin, size), :, :]

    def remote(source, target, ss, rs, peer):
        return pltpu.make_async_remote_copy(
            source,
            target,
            ss,
            rs,
            device_id=peer,
            device_id_type=pl.DeviceIdType.LOGICAL,
        )

    if rows <= 128:
        for step in range(32):
            for stream, region in enumerate(regions):
                begin, size, _, _, _, peer, source_peer = region
                piece = payload.at[pl.ds(begin, size), :, :]
                ss, credit, st = send.at[stream], credits.at[stream], stores.at[stream]
                if step:
                    old = received.at[_mod_pow2(step - 1, 2), pl.ds(begin, size), :, :]
                    transfer = remote(
                        piece, old, ss, recv.at[_mod_pow2(step - 1, 2), stream], peer
                    )
                    transfer.wait_send()
                    transfer.wait_recv()
                    pltpu.make_async_copy(
                        piece, destination(region, step - 1), st
                    ).wait()
                    piece[...] = old[...]
                    pl.semaphore_signal(
                        credit,
                        1,
                        device_id=source_peer,
                        device_id_type=pl.DeviceIdType.LOGICAL,
                    )
                dest = destination(region, step)
                store = pltpu.make_async_copy(piece, dest, st)
                store.start()
                if step < 31:
                    if step >= 2:
                        pl.semaphore_wait(credit, 1)
                    future = received.at[_mod_pow2(step, 2), pl.ds(begin, size), :, :]
                    remote(piece, future, ss, recv.at[_mod_pow2(step, 2), stream], peer).start()
                else:
                    store.wait()
                    pl.semaphore_wait(credit, 2)
            yield
        return

    own = output.at[pl.ds(rank * rows, rows), :, :]
    seed = pltpu.make_async_copy(payload, own, stores)
    seed.start()
    pending: list[Any] = [None] * 12
    for step in range(32):
        for stream, region in enumerate(regions):
            begin, size, _, _, _, peer, source_peer = region
            if pending[stream] is not None:
                transfer, incoming, completed_step = pending[stream]
                transfer.wait_send()
                remote(
                    incoming,
                    incoming,
                    send.at[stream],
                    recv.at[_mod_pow2(completed_step, 2), stream],
                    peer,
                ).wait_recv()
                if completed_step + 2 < 31:
                    pl.semaphore_signal(
                        credits.at[stream],
                        1,
                        device_id=source_peer,
                        device_id_type=pl.DeviceIdType.LOGICAL,
                    )
            if step < 31:
                source = (
                    payload.at[pl.ds(begin, size), :, :]
                    if step == 0
                    else destination(region, step)
                )
                dest = destination(region, step)
                incoming = destination(region, step + 1)
                if step >= 2:
                    pl.semaphore_wait(credits.at[stream], 1)
                transfer = remote(
                    source, dest, send.at[stream], recv.at[_mod_pow2(step, 2), stream], peer
                )
                transfer.start()
                pending[stream] = transfer, incoming, step
        yield
    seed.wait()


def _latent_ready_init(tables, payload, output, send, recv, stores, state, meta, *, rank):
    """Seed twelve independently progressing streams of the 8K latent gather.

    Cache neighbor IDs and owner row offsets in SMEM once. Each stream tracks
    its hop and receive/forward/complete phase; state[0] counts active streams.
    """
    rows = payload.shape[0]
    assert rows == 256
    for directed in range(6):
        family, direction = _floordiv_pow2(directed, 2), -1 if _mod_pow2(directed, 2) == 0 else 1
        position = tables[family, 0, rank]
        meta[directed * 34] = tables[family, 1, (position + direction) & 31]
        meta[directed * 34 + 1] = tables[family, 1, (position - direction) & 31]

        @pl.loop(0, 32)
        def owners(step, *, family=family, position=position, direction=direction, directed=directed):
            owner = tables[family, 1, (position - direction * step) & 31]
            meta[directed * 34 + 2 + step] = owner * rows

    pltpu.make_async_copy(payload, output.at[pl.ds(rank * rows, rows), :, :], stores).start()
    state[0] = 12
    begin = 0
    for stream in range(12):
        size = rows // 12 + (stream < rows % 12)
        part = pl.ds(begin, size)
        pltpu.make_async_remote_copy(
            payload.at[part, :, :],
            output.at[pl.ds(rank * rows + begin, size), :, :],
            send.at[stream],
            recv.at[0, stream],
            device_id=meta[(stream % 6) * 34],
            device_id_type=pl.DeviceIdType.LOGICAL,
        ).start()
        state[1 + stream] = 1
        state[13 + stream] = 0
        begin += size


def _latent_ready_progress(
    payload, output, send, recv, credits, stores, state, meta, *, rank, drain=False
):
    """Advance ready streams without blocking unrelated compute or streams.

    A receive consumes both DMA completion counts. Credits protect the two
    alternating receive semaphores from reuse before the peer consumes them.
    The final drain completes every stream before routed experts read HBM.
    """
    rows = payload.shape[0]

    def sweep():
        begin = 0
        for stream in range(12):
            size = rows // 12 + (stream < rows % 12)
            start = begin
            begin += size
            base = (stream % 6) * 34
            # TPUv7 DMA semaphore accounting: one unit per 32 logical bytes.
            units = _floordiv_pow2(size * 2 * 1792 * 2, 32)
            step = state[1 + stream]

            @pl.when(state[13 + stream] == 0)
            def receive(*, step=step, stream=stream, units=units, base=base, start=start, size=size):
                bank = (step - 1) & 1
                ready = (pl.semaphore_read(send.at[stream]) >= units) & (
                    pl.semaphore_read(recv.at[bank, stream]) >= units
                )

                @pl.when(ready)
                def consume():
                    incoming = output.at[pl.ds(meta[base + 2 + step] + start, size), :, :]
                    # wait_send only consumes its completion count; the HBM view
                    # has the same logical transfer size as the initial VMEM source.
                    transfer = pltpu.make_async_remote_copy(
                        incoming,
                        incoming,
                        send.at[stream],
                        recv.at[bank, stream],
                        device_id=meta[base],
                        device_id_type=pl.DeviceIdType.LOGICAL,
                    )
                    transfer.wait_send()
                    transfer.wait_recv()

                    @pl.when(step < 30)
                    def credit():
                        pl.semaphore_signal(
                            credits.at[stream], 1, device_id=meta[base + 1], device_id_type=pl.DeviceIdType.LOGICAL
                        )

                    state[13 + stream] = jnp.where(step == 31, 2, 1)

                    @pl.when(step == 31)
                    def complete():
                        state[0] = state[0] - 1

            @pl.when(state[13 + stream] == 1)
            def forward(*, step=step, stream=stream, base=base, start=start, size=size):
                available = (step < 2) | (pl.semaphore_read(credits.at[stream]) >= 1)

                @pl.when(available)
                def issue():
                    @pl.when(step >= 2)
                    def acquire():
                        pl.semaphore_wait(credits.at[stream], 1)

                    source = output.at[pl.ds(meta[base + 2 + step] + start, size), :, :]
                    pltpu.make_async_remote_copy(
                        source,
                        source,
                        send.at[stream],
                        recv.at[step & 1, stream],
                        device_id=meta[base],
                        device_id_type=pl.DeviceIdType.LOGICAL,
                    ).start()
                    state[1 + stream] = step + 1
                    state[13 + stream] = 0

    if drain:

        def body(i):
            sweep()
            return i + 1

        jax.lax.while_loop(lambda i: state[0] != 0, body, jnp.int32(0))
        pltpu.make_async_copy(payload, output.at[pl.ds(rank * rows, rows), :, :], stores).wait()
    else:

        @pl.when(state[0] != 0)
        def progress():
            sweep()


def _stripe_validity(rows, length, rank):
    row = jax.lax.broadcasted_iota(jnp.int32, (rows, 1), 0)
    stripe = min(rows, 64)
    return (row // stripe * (32 * stripe) + rank * stripe + row % stripe) < length


def _prologue(
    tables,
    control,
    hidden,
    router,
    bias,
    latent_weight,
    shared_gu,
    shared_down,
    shared,
    latent_hbm,
    token_ids,
    probabilities,
    counts,
    maximum,
    *,
    counts_ready,
    metadata_ready,
    experts=EP16,
    own_probs=None,
):
    """Router, latent projection and shared experts, with incremental collectives.

    The caller retains shared/metadata outputs across this scope. All temporary
    projection and communication buffers die before routed-expert scratch is
    allocated. The initial HBM input load targets our half of the peer buffer;
    both the router and shared expert use this same copy.
    """
    rows, hidden_size = hidden.shape
    rank = jax.lax.axis_index("k3_sp")
    parity, peer = _mod_pow2(rank, 2), rank ^ 1
    family = control[1]
    router = router.at[family]
    bias = bias.at[family]
    latent_weight = latent_weight.at[family]
    shared_gu = shared_gu.at[family]
    shared_down = shared_down.at[family]
    valid = _stripe_validity(rows, control[0], rank)
    vmem, dma = pltpu.VMEM, pltpu.SemaphoreType.DMA
    tp2 = k._config().moe_latent_tp2

    def body(s):
        own = s["pair"].at[pl.ds(parity * rows, rows), :]
        copy = pltpu.make_async_copy(hidden, own, s["input_sem"])
        copy.start()
        copy.wait()
        if rows <= 128:
            copy = pltpu.make_async_copy(router, s["router"], s["input_sem"])
            copy.start()
            copy.wait()
        copy = pltpu.make_async_copy(bias, s["bias"], s["input_sem"])
        copy.start()
        copy.wait()
        _enter_mesh()
        pl.semaphore_signal(
            s["peer_credit"], 1, device_id=peer, device_id_type=pl.DeviceIdType.LOGICAL
        )
        pl.semaphore_wait(s["peer_credit"], 1)
        peer_input = pltpu.make_async_remote_copy(
            own,
            own,
            s["peer_send"],
            s["peer_recv"],
            device_id=peer,
            device_id_type=pl.DeviceIdType.LOGICAL,
        )
        peer_input.start()
        if rows == 256:
            buffers = tuple(s["router_gu"].at[:, pl.ds(i * 256, 256)] for i in range(4))
            router_v = s["router_gu"].at[:, :896]
            copy = pltpu.make_async_copy(router, router_v, s["gu_sems"][0])
            copy.start()
            copy.wait()
        else:
            buffers, router_v = s["gu_buffers"], s["router"]
        gate_buffers, up_buffers = buffers[:2], buffers[2:]
        gate_sems, up_sems = s["gu_sems"][:2], s["gu_sems"][2:]
        hx = own[...]
        logits = jnp.matmul(hx, router_v[...], preferred_element_type=jnp.float32)
        top = _Top16(logits, s["bias"][...])
        route_steps, metadata_steps = iter(()), iter(())
        route_started = metadata_started = False

        def start_metadata():
            nonlocal metadata_started, metadata_steps
            if not metadata_started:
                metadata_started = True
                metadata_steps = _metadata_steps(
                    s["route_wire"],
                    s["keys"],
                    probabilities,
                    token_ids,
                    counts,
                    maximum,
                    tokens=rows * 32,
                    rank=rank,
                    counts_ready=counts_ready,
                    experts=experts,
                    positions=own_probs is not None,
                )

        def metadata_progress():
            for _ in range(2 if rows <= 128 else 6):
                next(metadata_steps, None)

        if tp2:
            # Both cores' rows by our parity's 1792 latent columns.
            peer_input.wait_send()
            peer_input.wait_recv()
            if rows == 256:
                latent_buffers = tuple(s["router_gu"].at[:, pl.ds(i * 256, 256)] for i in range(4))
                latent_products = _dense_panels(
                    s["pair"][...], latent_weight, latent_buffers, s["gu_sems"], columns=1792)
            else:
                latent_products = _dense_panels(
                    s["pair"][...], latent_weight, gate_buffers, gate_sems, columns=1792)
            top_steps = 3
        elif rows == 256:
            latent_buffers = tuple(
                s["router_gu"].at[:, pl.ds(i * 256, 256)] for i in range(4)
            )
            latent_products = _latent_half_pair_panels(
                hx, latent_weight, latent_buffers, s["gu_sems"]
            )
            top_steps = 2
        else:
            latent_products = _dense_panels(
                hx, latent_weight, gate_buffers, gate_sems, columns=4096
            )
            top_steps = 2
        first_half = None
        for col, product in latent_products:
            if route_started:
                stage = next(route_steps, None)
                if rows <= 128 and stage is None:
                    start_metadata()
            if rows <= 128 and metadata_started:
                metadata_progress()
            if tp2:
                fragment = product.astype(jnp.bfloat16)
                for p in (0, 1):

                    @pl.when(parity == p)
                    def place(p=p, fragment=fragment, col=col):
                        s["latent_payload"][:, p, pl.ds(col, 256)] = fragment[p * rows:(p + 1) * rows]
                        s["latent_half"][:, pl.ds(col, 256)] = fragment[(1 - p) * rows:(2 - p) * rows]
            elif rows == 256:
                fragment = product.astype(jnp.bfloat16)
                if col < 1792:
                    first_half = fragment
                else:
                    # Assemble both halves before writing their packed words.
                    assert first_half is not None
                    paired = jnp.concatenate((first_half, fragment), axis=1)
                    s["latent_payload"][:, :, pl.ds(col - 1792, 256)] = paired.reshape(
                        rows, 2, 256
                    )
            else:
                s["latent"][:, pl.ds(col, 256)] = product.astype(jnp.bfloat16)
            for _ in range(min(top_steps, 16 - top.index)):
                top.step()
            if top.index == 16 and not route_started:
                ids, probs = top.finish(valid)
                if own_probs is not None:
                    # C3: the owner weighs its tokens' slots itself.
                    own_probs[...] = probs
                if rows < 128:
                    wire = jnp.concatenate(
                        (ids, jax.lax.bitcast_convert_type(probs, jnp.int32)), axis=1
                    )
                else:
                    wire = jnp.concatenate(
                        (
                            ids.reshape(_floordiv_pow2(rows, 8), 128),
                            jax.lax.bitcast_convert_type(probs, jnp.int32).reshape(
                                _floordiv_pow2(rows, 8), 128
                            ),
                        ),
                        axis=0,
                    )
                s["route_payload"][...] = wire.reshape(_floordiv_pow2(rows, 4), 128)
                route_steps = _route_gather_steps(
                    s["route_payload"],
                    s["route_wire"],
                    s["route_send"],
                    s["route_recv"],
                    rank=rank,
                )
                next(route_steps, None)
                route_started = True
        for _ in route_steps:
            pass
        start_metadata()
        if tp2:
            # Our columns of the partner's rows to it; its columns of ours to us.
            half = pltpu.make_async_remote_copy(
                s["latent_half"], s["latent_half_in"], s["half_send"], s["half_recv"], device_id=peer,
                device_id_type=pl.DeviceIdType.LOGICAL)
            half.start()
            half.wait_send()
            half.wait_recv()
            for p in (0, 1):

                @pl.when(parity == p)
                def place_partner(p=p):
                    s["latent_payload"][:, 1 - p, :] = s["latent_half_in"][...]
        elif rows <= 128:
            s["latent_payload"][...] = s["latent"][:, :3584].reshape(rows, 2, 1792)
        latent_steps = _latent_gather_steps(
            tables,
            s["latent_payload"],
            s["latent_recv"],
            latent_hbm,
            s["latent_send_sems"],
            s["latent_recv_sems"],
            s["latent_credits"],
            s["latent_stores"],
            rank=rank,
        )
        if rows == 256:
            latent_tick = 0
            def latent_progress(*, drain=False):
                nonlocal latent_tick
                if latent_tick == 0:
                    _latent_ready_init(tables, s["latent_payload"], latent_hbm,
                        s["latent_send_sems"], s["latent_recv_sems"], s["latent_stores"],
                        s["latent_state"], s["latent_meta"], rank=rank)
                else:
                    _latent_ready_progress(s["latent_payload"], latent_hbm,
                        s["latent_send_sems"], s["latent_recv_sems"], s["latent_credits"],
                        s["latent_stores"], s["latent_state"], s["latent_meta"], rank=rank,
                        drain=drain)
                latent_tick += 1
        else:
            def latent_progress(*, drain=False):
                if drain:
                    for _ in latent_steps:
                        pass
                else:
                    next(latent_steps, None)
        if not tp2:
            peer_input.wait_send()
            peer_input.wait_recv()

        def gu_copy(panel, offset, buffers, sems):
            bank = _mod_pow2(panel, 2)
            return pltpu.make_async_copy(
                shared_gu.at[:, pl.ds(offset + panel * 256, 256)],
                buffers[bank],
                sems[bank],
            )

        gu_copy(0, 0, gate_buffers, gate_sems).start()
        gu_copy(0, 3072, up_buffers, up_sems).start()
        if rows == 256:
            latent_progress()
        for panel in range(12):
            if rows <= 128:
                latent_progress()
            bank = _mod_pow2(panel, 2)
            gu_copy(panel, 0, gate_buffers, gate_sems).wait()
            gu_copy(panel, 3072, up_buffers, up_sems).wait()
            if panel + 1 < 12:
                gu_copy(panel + 1, 0, gate_buffers, gate_sems).start()
                gu_copy(panel + 1, 3072, up_buffers, up_sems).start()
            for row in (0, rows):
                lhs = s["pair"][pl.ds(row, rows), :]
                gate = jnp.matmul(
                    lhs, gate_buffers[bank][...], preferred_element_type=jnp.float32
                )
                up = jnp.matmul(
                    lhs, up_buffers[bank][...], preferred_element_type=jnp.float32
                )
                metadata_progress()
                # SituAndMul on the BF16 outputs of the shared gate and up Linear.
                activated = precision.situ_and_mul(
                    gate.astype(jnp.bfloat16).astype(jnp.float32),
                    up.astype(jnp.bfloat16).astype(jnp.float32),
                    lambda x: precision.by_rows(precision.situ_sigmoid, x))
                s["middle"][pl.ds(row, rows), pl.ds(panel * 256, 256)] = (
                    activated.astype(jnp.bfloat16)
                )
                if rows == 256:
                    latent_progress()

        def down_copy(panel):
            return pltpu.make_async_copy(
                shared_down.at[:, pl.ds(panel * 256, 256)],
                s["down_buffers"][_mod_pow2(panel, 2)],
                s["down_sems"][_mod_pow2(panel, 2)],
            )

        def finish_reduction(pending):
            transfer, bank, panel = pending
            own = s["partial"][bank][pl.ds(parity * rows, rows), :]
            transfer.wait_send()
            transfer.wait_recv()
            shared[:, pl.ds(panel * 256, 256)] = (own + s["peer_y"][bank][...]).astype(
                jnp.bfloat16
            )

        down_copy(0).start()
        pending = None
        for panel in range(28):
            bank = _mod_pow2(panel, 2)
            down_copy(panel).wait()
            if panel + 1 < 28:
                down_copy(panel + 1).start()
            for row in (0, rows):
                product = jnp.matmul(
                    s["middle"][pl.ds(row, rows), :],
                    s["down_buffers"][bank][...],
                    preferred_element_type=jnp.float32,
                )
                metadata_progress()
                s["partial"][bank][pl.ds(row, rows), :] = product
                if row == rows:
                    if pending is not None:
                        finish_reduction(pending)
                    transfer = pltpu.make_async_remote_copy(
                        s["partial"][bank].at[pl.ds((1 - parity) * rows, rows), :],
                        s["peer_y"][bank],
                        s["reduce_send"][bank],
                        s["reduce_recv"][bank],
                        device_id=peer,
                        device_id_type=pl.DeviceIdType.LOGICAL,
                    )
                    transfer.start()
                    pending = transfer, bank, panel
                if rows == 256 or row == rows:
                    latent_progress()
        finish_reduction(pending)
        if rows == 256:
            for _ in metadata_steps:
                latent_progress()
            # Start compact VMEM-to-SMEM transfers while the latent ring finishes.
            metadata_ready()
            latent_progress(drain=True)
        else:
            latent_progress(drain=True)
            for _ in metadata_steps:
                pass

    scratch = dict(
        pair=vmem((2 * rows, hidden_size), jnp.bfloat16),
        router=vmem((hidden_size, 896), jnp.bfloat16) if rows <= 128 else None,
        router_gu=vmem((hidden_size, 1024), jnp.bfloat16) if rows == 256 else None,
        gu_buffers=tuple(vmem((hidden_size, 256), jnp.bfloat16) for _ in range(4))
        if rows <= 128
        else (),
        gu_sems=tuple(dma for _ in range(4)),
        bias=vmem((1, 896), jnp.float32),
        input_sem=dma,
        peer_send=dma,
        peer_recv=dma,
        peer_credit=pltpu.SemaphoreType.REGULAR,
        latent=vmem((rows, 4096), jnp.bfloat16) if rows <= 128 and not tp2 else None,
        latent_half=vmem((rows, 1792), jnp.bfloat16) if tp2 else None,
        latent_half_in=vmem((rows, 1792), jnp.bfloat16) if tp2 else None,
        half_send=dma if tp2 else None,
        half_recv=dma if tp2 else None,
        route_payload=vmem((_floordiv_pow2(rows, 4), 128), jnp.int32),
        route_wire=vmem((rows * 8, 128), jnp.int32),
        route_send=dma((5,)),
        route_recv=dma((5,)),
        keys=vmem((rows * 4, 128), jnp.int32),
        latent_payload=vmem((rows, 2, 1792), jnp.bfloat16),
        latent_recv=vmem((2, rows, 2, 1792), jnp.bfloat16) if rows <= 128 else None,
        latent_state=pltpu.SMEM((25,), jnp.int32) if rows == 256 else None,
        latent_meta=pltpu.SMEM((6 * 34,), jnp.int32) if rows == 256 else None,
        latent_send_sems=dma((12,)),
        latent_recv_sems=dma((2, 12)),
        latent_credits=pltpu.SemaphoreType.REGULAR((12,)),
        latent_stores=dma((12,)) if rows <= 128 else dma,
        middle=vmem((2 * rows, 3072), jnp.bfloat16),
        down_buffers=tuple(vmem((3072, 256), jnp.bfloat16) for _ in range(2)),
        down_sems=(dma, dma),
        partial=tuple(vmem((2 * rows, 256), jnp.float32) for _ in range(2)),
        peer_y=tuple(vmem((rows, 256), jnp.float32) for _ in range(2)),
        reduce_send=(dma, dma),
        reduce_recv=(dma, dma),
    )
    pl.run_scoped(body, scratch)


def _join_tiles(tiles, joined, count):
    """Copies ``count`` fill_metadata ``tiles`` to ``joined``, joining each
    tile to the next when that is a tile of the same expert, and returns the
    joined count. A tile followed by one of its expert's tiles spans a whole
    row tile from its aligned start, so a joined tile's second piece starts one
    row tile into it (_tile_pieces)."""
    joined.gm_id_to_group_id[0] = 0
    joined.gm_id_to_m_offset[0] = 0
    joined.gm_id_to_m_offset[1] = 0

    def tile(g, carry):
        out, skip = carry
        group = tiles.gm_id_to_group_id[g]
        following = jnp.minimum(g + 1, count - 1)
        join = (
            (skip == 0)
            & (g + 1 < count)
            & (tiles.gm_id_to_group_id[following] == group)
        )

        @pl.when(skip == 0)
        def emit():
            joined.gm_id_to_group_id[out] = group
            joined.gm_id_to_m_offset[out + 1] = tiles.gm_id_to_m_offset[jnp.where(join, g + 2, g + 1)]

        return out + 1 - skip, join.astype(jnp.int32)

    return lax.fori_loop(0, count, tile, (jnp.int32(0), jnp.int32(0)))[0]


def _lane_splat(rows, index, shape):
    """Element ``index`` of the flat ``rows`` ``[n, 128]`` as a ``shape``
    vector, without a scalar load: a sublane-broadcast read of its row and a
    lane gather."""
    sublanes = pl.cdiv(shape[0], 8) * 8
    row = jnp.broadcast_to(rows[pl.ds(_floordiv_pow2(index, 128), 1), :], (sublanes, rows.shape[-1]))
    lane = jnp.full((*row.shape, 1), _mod_pow2(index, 128), jnp.int32)
    numbers = lax.GatherDimensionNumbers(
        offset_dims=(), collapsed_slice_dims=(1,), start_index_map=(1,),
        operand_batching_dims=(0,), start_indices_batching_dims=(0,))
    value = lax.gather(row, lane, numbers, (1, 1), mode=lax.GatherScatterMode.PROMISE_IN_BOUNDS)
    return value[:shape[0]].reshape(1, *shape)


def _routed_experts(
    latent,
    gu_weights,
    gu_scales,
    rhs,
    scales,
    counts,
    destinations,
    probabilities,
    tables,
    layer,
    offset,
    middle,
    out,
    *,
    tokens,
    probabilities_ready,
    overlap_last_reduce=None,
    capacity=None,
    experts=EP16,
    probability_rows=None,
    route_slack=0,
    ring_poll_stride=RING_POLL_STRIDE_8K,
):
    """Joint GU/SiTU/first-down pipeline followed by remaining columns.

    ``capacity``: the most routes the metadata holds (default: every route
    below 8K tokens, 32768 at 8K); the ring's length is the tables'.
    ``probability_rows``: ``probabilities`` copied to VMEM ``[capacity / 128,
    128]``; given, the routes folded into the down panels read their weights
    from it (_lane_splat) instead of from SMEM.
    ``route_slack``: entries readable past the last route in
    ``destinations``, ``probabilities`` and ``probability_rows``. With at least
    a remaining-column row tile of them, the routes folded into the products
    are read unclamped, a few scalar ops fewer per fold.
    ``overlap_last_reduce(reduce)`` runs the last column's reduce-scatter,
    once the columns' VMEM is released: ``reduce(idle, polls)`` drains it,
    calling ``idle(poll)`` after each of at least ``polls`` polls. Without it
    the reduce-scatter drains with nothing overlapped.
    ``ring_poll_stride``: 8K remaining-column grid steps per poll of the
    previous column's ring."""
    columns = 1792 if tokens < 8192 else 896
    tile = 128 if tokens < 8192 else 256
    unroll = 8 if tokens < 8192 else COMBINE_ROWS_8K
    gu_unroll = 4 if tokens < 8192 else 8
    first_down_unroll = 2 if tokens < 8192 else FIRST_DOWN_PANEL_ROWS_8K
    remaining_down_unroll = (8,) if tokens < 8192 else (
        DOWN_PANEL_ROWS_8K if probability_rows is None else VECTOR_DOWN_PANEL_ROWS_8K)
    poll_stride = 1 if tokens < 8192 else ring_poll_stride
    if capacity is None:
        capacity = 0 if tokens < 8192 else 32768
    metadata_row_capacity = capacity
    # EP8 (the aggregate engine's prefill): BF16 running sums, half the ring's bytes.
    ring_dtype = jnp.bfloat16 if experts is EP8 else jnp.float32
    group_size = 8
    ranks = tables.shape[-1]
    stride = 2 + ranks
    assert tokens % ranks == 0 and tokens <= 16384
    mid = experts.middle
    x = jax.ShapeDtypeStruct((tokens * 16, mid), latent.dtype)
    rows, width = (metadata_row_capacity or x.shape[0], rhs.shape[-1])
    assert rows <= x.shape[0]
    tm, tn, localrows = (tile, columns, tokens // ranks)
    remaining_tm = tm if tokens < 8192 else REMAINING_TILE_M_8K
    # A fold reads at most a (joined) row tile past its tile's first route.
    unclamped_folds = route_slack >= remaining_tm
    # _join_tiles joins at most two row tiles.
    assert remaining_tm in (tm, 2 * tm)
    assert width % tn == 0
    limit = int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.98)
    cfg = k.make_gmm_configs(
        jax.ShapeDtypeStruct((rows, x.shape[-1]), x.dtype),
        jax.ShapeDtypeStruct(rhs.shape[1:], rhs.dtype),
        jax.ShapeDtypeStruct(scales.shape[1:], scales.dtype),
        counts,
        offset,
        tile_info=k.calculate_tiling,
        vmem_limit_bytes=limit,
        out_dtype=None,
        acc_dtype=None,
        fuse_act=None,
        rhs_quant_dtype=jnp.float4_e2m1fn,
    )
    cfg = dataclasses.replace(
        cfg, tiles=dataclasses.replace(cfg.tiles, tile_m=tm, tile_n=tn)
    )
    remaining_cfg = dataclasses.replace(
        cfg, tiles=dataclasses.replace(cfg.tiles, tile_m=remaining_tm)
    )
    sub = cfg.dims.size_lhs_sublane
    max_gm = cfg.dims.size_group + pl.cdiv(rows, tm) - 1

    def metadata_scratch():
        return k.MetadataRef(
            gm_id_to_group_id=pltpu.SMEM((max_gm,), jnp.int32),
            gm_id_to_m_offset=pltpu.SMEM((max_gm + 1,), jnp.int32),
        )
    regions = k._regions(localrows, tn)
    streams = len(regions)
    store_tile = 128
    gu_cfg = k.make_gmm_configs(
        jax.ShapeDtypeStruct((rows, 3584), latent.dtype),
        jax.ShapeDtypeStruct(gu_weights.shape[1:], gu_weights.dtype),
        jax.ShapeDtypeStruct(gu_scales.shape[1:], gu_scales.dtype),
        counts,
        offset,
        tile_info=k.calculate_tiling,
        vmem_limit_bytes=limit,
        out_dtype=None,
        acc_dtype=None,
        fuse_act="situ:4:25",
        rhs_quant_dtype=jnp.float4_e2m1fn,
    )
    gu_cfg = dataclasses.replace(
        gu_cfg,
        tiles=dataclasses.replace(gu_cfg.tiles, tile_m=tm, tile_n=mid, tile_k=3584),
    )
    assert gu_cfg.dims.size_lhs_sublane == sub
    for config in (cfg, gu_cfg):
        assert config.rhs_cfgs.should_dequantize_before_matmul
        assert not config.rhs_cfgs.should_dequantize_after_matmul

    def kernel(
        counts,
        offset,
        layer,
        tables,
        destinations,
        probabilities,
        latent,
        gu,
        w,
        middle,
        out,
        metadata,
        packed,
        sums,
        cast,
        sends,
        receives,
        credits,
        stores,
        payload,
        rx,
        state,
        ring_meta,
    ):
        w = dataclasses.replace(
            w, weight=w.weight.at[layer[0]], scale=w.scale.at[layer[0]]
        )
        w = dataclasses.replace(w, weight=w.weight.bitcast(jnp.float4_e2m1fn))
        gu = dataclasses.replace(
            gu,
            weight=gu.weight.at[layer[0]].bitcast(jnp.float4_e2m1fn),
            scale=gu.scale.at[layer[0]],
        )
        gu = k.FusedWeightsRef(gate=gu, up=jax.tree.map(lambda r: r.at[..., mid:], gu))
        # Six directed rings: [target, source, one local-contribution row base
        # per rank]. One initialization per layer call, reused across all
        # column blocks.
        rank = lax.axis_index("k3_sp")
        for directed in range(6):
            family, direction = _floordiv_pow2(directed, 2), -1 if _mod_pow2(directed, 2) == 0 else 1
            position = tables[family, 0, rank]
            ring_meta[directed * stride] = tables[family, 1, (position + direction) & (ranks - 1)]
            ring_meta[directed * stride + 1] = tables[family, 1, (position - direction) & (ranks - 1)]
            @pl.loop(0, ranks)
            def hop(step, *, family=family, position=position, direction=direction, directed=directed):
                owner_mesh = tables[family, 1, (position - direction * (step + 1)) & (ranks - 1)]
                owner = tables[family, 2, owner_mesh]
                ring_meta[directed * stride + 2 + step] = owner * localrows

        active_ng = k.fill_metadata(counts, offset, metadata, cfgs=cfg)

        @pl.when(active_ng == 0)
        def empty_metadata():
            metadata.gm_id_to_group_id[0] = 0
            metadata.gm_id_to_m_offset[0] = 0
            metadata.gm_id_to_m_offset[1] = 0

        ng = jnp.maximum(active_ng, 1)
        (xs, ws), _ = k.generate_block_specs(metadata, cfg)
        state[0] = 0

        # Real-prompt tuning: short expert loops need all twelve streams per
        # poll; longer loops alternate six-stream groups to bound polling cost.
        def advance(stop, block, subtotal_vmem, ng, *, drain=False, poll_round=0):
            _ready_reduce(
                tables, subtotal_vmem, out.at[:, pl.ds(block * tn, tn)],
                sends, receives, credits, stores, payload, rx,
                streams=regions, buffers=2, state=state, ring_meta=ring_meta, drain=drain, poll_round=poll_round, sparse_poll=(ng >= 72),
            )

        def emit_subtotals(subtotal_vmem):
            @pl.loop(0, tokens // store_tile)
            def block(b):
                values = sums[pl.ds(b * store_tile, store_tile)].reshape(store_tile, tn)
                cast[...] = values.astype(jnp.bfloat16)
                subtotal_vmem.at[pl.ds(b * store_tile, store_tile)][...] = cast[...]

        def update_group(source, indices, rows, valid=None, *, vector_weights=False):
            """Routes ``indices`` (``source`` rows ``rows``) of one expert tile:
            an expert holds a token at most once, so every sum loads before the
            first store. Invalid routes add to the spare row ``tokens``.
            ``vector_weights`` reads the weights from ``probability_rows``: it
            halves the scalar loads, which bound a fold under the MXU's work,
            but its lane gathers lengthen the standalone combine loop."""
            dests = [destinations[i] for i in indices]
            if vector_weights and probability_rows is not None:
                weights = [_lane_splat(probability_rows, i, sums.shape[1:]) for i in indices]
            else:
                weights = [probabilities[i] for i in indices]
            if valid is not None:
                dests = [jnp.where(v, d, tokens) for v, d in zip(valid, dests, strict=True)]
            values = [source.at[pl.ds(row, 1)][...].astype(jnp.float32) for row in rows]
            targets = [sums.at[pl.ds(d, 1)] for d in dests]
            olds = [target[...] for target in targets]
            for target, old, value, weight in zip(targets, olds, values, weights, strict=True):
                target[...] = old + value * weight

        def inline_updates(metadata, g, source, offsets, base=0, *, vector_weights=False):
            """Folds the previous tile's routes ``base + offsets`` (static
            ``offsets``) past its first route."""
            previous_g = jnp.maximum(g - 1, 0)
            start = metadata.gm_id_to_m_offset[previous_g]
            end = metadata.gm_id_to_m_offset[previous_g + 1]
            row0 = _mod_pow2(start, sub) + base
            first = start + base
            # Unclamped, a route past the tile reads the next tile's entries or
            # the uninitialized slack (any weight, Inf or NaN too); its update
            # goes to the spare row, which must stay unread.
            left = jnp.where(g > 0, end - first, 0)
            for part_start in range(0, len(offsets), group_size):
                part = offsets[part_start:part_start + group_size]
                update_group(
                    source,
                    [first + offset if unclamped_folds else jnp.minimum(first + offset, end - 1)
                     for offset in part],
                    [row0 + offset for offset in part],
                    [left > offset for offset in part],
                    vector_weights=vector_weights,
                )

        def consume(metadata, tile_g, source, first=0, *, loop_unroll=unroll):
            start = metadata.gm_id_to_m_offset[tile_g]
            end = metadata.gm_id_to_m_offset[tile_g + 1]
            begin = _floordiv_pow2(start, sub) * sub
            start = jnp.minimum(start + first, end)
            count = end - start
            groups = _floordiv_pow2(count, group_size)
            per_chunk = max(loop_unroll // group_size, 1)
            full = _floordiv_pow2(groups, per_chunk)

            def group(first_index):
                row0 = first_index - begin
                update_group(source, [first_index + u for u in range(group_size)],
                             [row0 + u for u in range(group_size)])

            @pl.loop(0, full)
            def chunk(b):
                for q in range(per_chunk):
                    group(start + (b * per_chunk + q) * group_size)

            @pl.loop(full * per_chunk, groups)
            def rest(j):
                group(start + j * group_size)

            @pl.when(_mod_pow2(count, group_size) > 0)
            def partial():
                first_index = start + groups * group_size
                indices = [first_index + u for u in range(group_size)]
                clamped = [jnp.minimum(i, end - 1) for i in indices]
                update_group(source, clamped, [i - begin for i in clamped], [i < end for i in indices])

        gu_panels = pl.cdiv(2 * mid, pltpu.get_tpu_info().mxu_column_size)
        moved_rows = gu_panels * gu_unroll
        down_panels = pl.cdiv(tn, pltpu.get_tpu_info().mxu_column_size)
        # The farthest an unclamped fold reads past its tile's first route.
        assert not unclamped_folds or max(
            moved_rows + down_panels * first_down_unroll,
            remaining_tm // tm * down_panels * remaining_down_unroll[-1],
        ) <= route_slack

        def gu_work(g, panel):
            inline_updates(
                metadata, g, packed.at[_mod_pow2(g + 1, 2)],
                [panel * gu_unroll + row for row in range(gu_unroll)])

        def inner(x, w, metadata, *, active_ng, ng, joined=False, first=False, subtotal_vmem=None):
            g, n = (pl.program_id(1), 0 if first else pl.program_id(0) + 1)
            if not first:

                @pl.when(g == 0)
                def clear():
                    sums[...] = jnp.zeros(sums.shape, jnp.float32)

            if not first:

                def poll(poll_round):
                    advance(jnp.minimum(ranks, (g + 1) * ranks // ng), n - 1, subtotal_vmem, ng, poll_round=poll_round)

                if poll_stride == 1:
                    poll(g)
                else:
                    # Step 0 polls too: it starts the ring (_ready_reduce's initialize).
                    pl.when(_mod_pow2(g, poll_stride) == 0)(lambda: poll(_floordiv_pow2(g, poll_stride)))
            current = packed.at[_mod_pow2(g, 2)]
            previous = packed.at[_mod_pow2(g + 1, 2)]
            previous_g = jnp.maximum(g - 1, 0)
            panel_count = pl.cdiv(tn, pltpu.get_tpu_info().mxu_column_size)
            # Rows per panel, per down bucket (the last one serves the rest).
            down_unroll = (first_down_unroll,) if first else remaining_down_unroll

            def panel_rows(bucket):
                return down_unroll[min(bucket, len(down_unroll) - 1)]

            def overlap_work(panel, bucket, piece=0):
                # A joined tile's first piece runs the largest bucket.
                base = (moved_rows if first else 0) + piece * panel_count * down_unroll[-1]
                inline_updates(metadata, g, previous, [
                    panel * panel_rows(bucket) + row for row in range(panel_rows(bucket))
                ], base, vector_weights=True)

            if not first:

                @pl.when(g == 0)
                def initialize_previous():
                    previous[...] = jnp.zeros(previous.shape, previous.dtype)

            @pl.when(active_ng > 0)
            def product():
                _down_inner(
                    x,
                    w,
                    current,
                    metadata,
                    cfgs=cfg,
                    overlap_work=overlap_work,
                    joined=joined,
                )

            def folded():
                """Previous-tile rows the current tile's down pieces folded."""
                if len(down_unroll) == 1:
                    pieces = _tile_pieces(metadata, g, tm, sub) if joined else 1
                    return pieces * panel_count * down_unroll[0]
                start = metadata.gm_id_to_m_offset[g]
                last = metadata.gm_id_to_m_offset[g + 1] - (start - _mod_pow2(start, sub))

                def rows(piece_last):
                    bucket = _down_bucket(piece_last, cfg)
                    value = down_unroll[-1]
                    for index in reversed(range(len(down_unroll) - 1)):
                        value = jnp.where(bucket == index, down_unroll[index], value)
                    return value

                total = rows(jnp.minimum(last, tm))
                if joined:
                    total = total + jnp.where(last > tm, rows(last - tm), 0)
                return panel_count * total

            @pl.when(g > 0)
            def previous_tail():
                consume(
                    metadata,
                    previous_g,
                    previous,
                    (moved_rows if first else 0) + folded(),
                    loop_unroll=8 if first else unroll,
                )

            @pl.when(g == ng - 1)
            def finish():
                consume(metadata, g, current, loop_unroll=8 if first else unroll)
                if not first:
                    advance(jnp.int32(ranks), n - 1, subtotal_vmem, ng, drain=True)
                    # The last column reduces from sums after this pipeline.
                    pl.when(n < width // tn - 1)(lambda: emit_subtotals(subtotal_vmem))
                    state[0] = 0

        (_, gu_ws), gu_ys = k.generate_block_specs(metadata, gu_cfg)
        gu_ws = k.FusedWeightsRef(gate=gu_ws, up=gu_ws)

        @functools.partial(
            pl.run_scoped,
            gu_partial=pltpu.VMEM((sub, mid), gu_cfg.out_dtype),
            acts=pltpu.VMEM((2, tm, 2, 1792), latent.dtype),
            act_sems=pltpu.SemaphoreType.DMA((2,)),
        )
        def first_column(gu_partial, acts, act_sems):
            def buffering(spec):
                return dataclasses.replace(
                    spec, pipeline_mode=pl.Buffered(buffer_count=2)
                )

            joint_gu_ws, joint_down_ws = jax.tree.map(
                buffering, (gu_ws, ws), is_leaf=lambda v: isinstance(v, pl.BlockSpec)
            )

            def bounds(g):
                begin = _floordiv_pow2(metadata.gm_id_to_m_offset[g], sub) * sub
                end = pl.cdiv(metadata.gm_id_to_m_offset[g + 1], sub) * sub
                return (begin, end - begin)

            def start(g, bank):
                begin, nrows = bounds(g)

                # Read 16 destination indices, then issue their 16 row copies:
                # the independent scalar loads pipeline instead of each DMA
                # waiting on its own load. Rows are 16-aligned (fill_metadata).
                @pl.loop(0, _floordiv_pow2(nrows, 16))
                def chunk_rows(chunk):
                    indices = [chunk * 16 + offset for offset in range(16)]
                    sources = [destinations[begin + index] for index in indices]
                    for index, source in zip(indices, sources, strict=True):
                        pltpu.make_async_copy(
                            latent.at[pl.ds(source, 1)],
                            acts.at[bank, pl.ds(index, 1)],
                            act_sems.at[bank],
                        ).start()

            def joint(gw, dw, gy, metadata, gu_partial, acts, act_sems):
                g = pl.program_id(1)
                bank = _mod_pow2(g, 2)

                @pl.when(g == 0)
                def initialize_accumulation():
                    # emit_pipeline has already prefetched the first weights.
                    # The <=4K probability DMA can overlap metadata and prefetch;
                    # drain once here before any expert reads its probability.
                    probabilities_ready()
                    sums[...] = jnp.zeros(sums.shape, jnp.float32)
                    packed.at[1, pl.ds(0, tm)][...] = jnp.zeros((tm, *packed.shape[2:]), packed.dtype)

                @pl.when(active_ng > 0)
                def gate_up():
                    @pl.when(g == 0)
                    def initial():
                        start(g, bank)

                    _, nrows = bounds(g)
                    active = acts.at[bank, pl.ds(0, nrows)]
                    pltpu.make_async_copy(active, active, act_sems.at[bank]).wait()

                    @pl.when(g + 1 < ng)
                    def following():
                        start(g + 1, 1 - bank)

                    _gu_inner(
                        _PackedRows(acts.at[bank]),
                        gw,
                        gy,
                        gu_partial,
                        metadata,
                        cfgs=gu_cfg,
                        overlap_work=lambda panel: gu_work(g, panel),
                    )

                inner(gy, dw, metadata, active_ng=active_ng, ng=ng, first=True)

            specs = dict(
                grid=(1, ng, 1),
                in_specs=(joint_gu_ws, joint_down_ws),
                out_specs=gu_ys,
            )
            refs = (gu, w, middle.reshape(-1, sub, mid))
            scratches = (metadata, gu_partial, acts, act_sems)
            if tokens == 8192:
                # The 8K schedule already fills VMEM; retain its compact buffers.
                pltpu.emit_pipeline(joint, **specs)(*refs, scratches=scratches)
                return

            # Skew the physical GU weight/scale row stride to reduce concurrent
            # VMEM load conflicts. Logical tiles and arithmetic stay unchanged.
            pipeline, allocate = pltpu.emit_pipeline_with_allocations(joint, **specs)
            allocations = allocate(*refs)
            logical_gu = allocations[0]

            def is_buffer(value):
                return hasattr(value, "window_ref")

            def pad(buffer):
                window = buffer.window_ref
                if window is None:
                    return buffer
                return dataclasses.replace(
                    buffer,
                    window_ref=pltpu.VMEM(
                        (*window.shape[:-1], window.shape[-1] + 256), window.dtype
                    ),
                )

            padded_gu = jax.tree.map(pad, logical_gu, is_leaf=is_buffer)

            def run_pipeline(buffers):
                def trim(buffer, original):
                    if buffer.window_ref is None:
                        return buffer
                    return dataclasses.replace(
                        buffer,
                        window_ref=buffer.window_ref.at[
                            ..., pl.ds(0, original.window_ref.shape[-1])
                        ],
                    )

                selected = (
                    jax.tree.map(trim, buffers[0], logical_gu, is_leaf=is_buffer),
                    *buffers[1:],
                )
                pipeline(
                    *refs,
                    allocations=selected,
                    scratches=scratches,
                )

            pl.run_scoped(run_pipeline, (padded_gu, *allocations[1:]))

        remaining_scratch = dict(subtotal_vmem=pltpu.VMEM((tokens, tn), x.dtype))
        if remaining_tm != tm:
            remaining_scratch["joined"] = metadata_scratch()

        @functools.partial(pl.run_scoped, **remaining_scratch)
        def remaining_columns(subtotal_vmem, joined=None):
            remaining_metadata, remaining_active, remaining_ng, remaining_xs, remaining_ws = (
                metadata, active_ng, ng, xs, ws)
            if joined is not None:
                remaining_metadata = joined
                remaining_active = _join_tiles(metadata, joined, active_ng)
                remaining_ng = jnp.maximum(remaining_active, 1)
                (remaining_xs, remaining_ws), _ = k.generate_block_specs(joined, remaining_cfg)
            emit_subtotals(subtotal_vmem)
            state[0] = 0

            def shifted(spec):
                index_map = spec.index_map
                return dataclasses.replace(
                    spec, index_map=lambda n, g, k: index_map(n + 1, g, k)
                )

            shifted_ws = jax.tree.map(
                shifted, remaining_ws, is_leaf=lambda v: isinstance(v, pl.BlockSpec)
            )

            def remaining(x, w, metadata):
                inner(x, w, metadata, active_ng=remaining_active, ng=remaining_ng,
                      joined=joined is not None, subtotal_vmem=subtotal_vmem)

            pltpu.emit_pipeline(
                remaining,
                grid=(width // tn - 1, remaining_ng, 1),
                in_specs=(remaining_xs, shifted_ws),
                out_specs=(),
            )(middle.reshape(-1, sub, mid), w, scratches=(remaining_metadata,))

        def last_subtotal(rows, cols):
            """emit_subtotals' BF16 value of the last column, read from sums."""
            blocks = pl.ds(cols.start // 128, cols.size // 128)
            values = sums.at[rows, blocks][...].reshape(rows.size, cols.size)
            return values.astype(jnp.bfloat16).astype(ring_dtype)

        # With subtotal_vmem released, the last column's reduce-scatter reads
        # sums directly.
        run_last_reduce = overlap_last_reduce or (lambda reduce: reduce(None, 0))
        run_last_reduce(lambda idle, polls: _ready_reduce(
            tables, None, out.at[:, pl.ds(width - tn, tn)], sends, receives, credits, stores, payload, rx,
            streams=regions, buffers=2, state=state, ring_meta=ring_meta, drain=True, load=last_subtotal,
            idle=idle, polls=polls,
        ))

    def run(**scratch):
        kernel(
            counts,
            offset,
            layer,
            tables,
            destinations,
            probabilities,
            latent,
            k.WeightsRef(weight=gu_weights, scale=gu_scales),
            k.WeightsRef(weight=rhs, scale=scales),
            middle,
            out,
            **scratch,
        )

    pl.run_scoped(
        run,
        metadata=metadata_scratch(),
        # Products and subtotals as 128-lane panels ([7, 128] at tn=896): no
        # padding and no masked stores (see _down_inner). The sublane tile
        # past remaining_tm rows takes the reads of a joined tile's masked
        # folds, which add to the spare sums row only.
        packed=pltpu.VMEM((2, remaining_tm + sub, _floordiv_pow2(tn, 128), 128), x.dtype),
        sums=pltpu.VMEM((tokens + 1, _floordiv_pow2(tn, 128), 128), jnp.float32),
        cast=pltpu.VMEM((store_tile, tn), x.dtype),
        sends=pltpu.SemaphoreType.DMA((streams,)),
        receives=pltpu.SemaphoreType.DMA((2, streams)),
        credits=pltpu.SemaphoreType.REGULAR((streams,)),
        stores=pltpu.SemaphoreType.DMA,
        payload=pltpu.VMEM((localrows, tn), ring_dtype),
        rx=pltpu.VMEM((2, localrows, tn), ring_dtype),
        state=pltpu.SMEM((1 + 2 * streams,), jnp.int32),
        ring_meta=pltpu.SMEM((6 * stride,), jnp.int32),
    )


def b3_blocks(tokens):
    """The column blocks of a core's 1792 down columns under B3
    (``KernelConfig.moe_b3_columns``, ``moe_b3_columns_8k``): equal blocks,
    the last possibly narrower and dividing them, so each block starts at a
    multiple of its width."""
    text = k._config().moe_b3_columns_8k if tokens >= 8192 else k._config().moe_b3_columns
    blocks = tuple(int(c) for c in text.split(","))
    wide = blocks[0]
    if (sum(blocks) != 1792 or any(b % 128 for b in blocks) or any(b != wide for b in blocks[:-1])
            or wide % blocks[-1]):
        raise ValueError(f"B3 column blocks {blocks}: 128-column multiples summing to 1792, all but "
                         "the last equal, the last dividing them")
    return blocks


def _pair_regions(rows, width):
    """The B3 ring's streams over a chip's ``rows`` rows (both cores' rows) and
    ``width`` columns: twelve 8-row-aligned row ranges of every column; below
    96 rows, every row and 128-column multiples (at most twelve streams).
    Stream s rides directed ring s % 6."""
    units = _floordiv_pow2(rows, 8)
    if units >= 12:
        sizes = [8 * (units // 12 + (s < units % 12)) for s in range(12)]
        begins = [sum(sizes[:s]) for s in range(12)]
        return tuple((b, size, 0, width) for b, size in zip(begins, sizes, strict=True))
    blocks = _floordiv_pow2(width, 128)
    count = min(12, blocks)
    widths = [128 * (blocks // count + (s < blocks % count)) for s in range(count)]
    return tuple((0, rows, sum(widths[:s]), w) for s, w in enumerate(widths))


def _pair_ring_meta(tables, ring_meta, rank, rows):
    """The six directed 16-member rings of B3's reduction: the cores of this
    core's parity in the order the 32-rank rings visit their chips. Step s's
    owner block is a chip's two cores' rows (from the even core's row base)."""
    parity = _mod_pow2(rank, 2)
    stride = 2 + tables.shape[-1]
    for directed in range(6):
        family, direction = _floordiv_pow2(directed, 2), -1 if _mod_pow2(directed, 2) == 0 else 1
        chip = tables[family, 0, rank] >> 1
        ring_meta[directed * stride] = tables[family, 1, ((chip + direction) & 15) * 2] & -2 | parity
        ring_meta[directed * stride + 1] = tables[family, 1, ((chip - direction) & 15) * 2] & -2 | parity

        @pl.loop(0, 16)
        def hop(step, *, family=family, chip=chip, direction=direction, directed=directed):
            owner = tables[family, 2, tables[family, 1, ((chip - direction * (step + 1)) & 15) * 2]]
            ring_meta[directed * stride + 2 + step] = (owner & -2) * rows


def _padded_pipeline(body, specs, refs, scratches):
    """``emit_pipeline`` with the GU weight/scale windows' rows 256 columns
    wider (a skewed VMEM row stride; logical tiles unchanged), as the fused
    first column runs below 8192 tokens."""
    pipeline, allocate = pltpu.emit_pipeline_with_allocations(body, **specs)
    allocations = allocate(*refs)
    logical_gu = allocations[0]

    def is_buffer(value):
        return hasattr(value, "window_ref")

    def pad(buffer):
        window = buffer.window_ref
        if window is None:
            return buffer
        return dataclasses.replace(
            buffer, window_ref=pltpu.VMEM((*window.shape[:-1], window.shape[-1] + 256), window.dtype))

    def run_pipeline(buffers):
        def trim(buffer, original):
            if buffer.window_ref is None:
                return buffer
            return dataclasses.replace(
                buffer, window_ref=buffer.window_ref.at[..., pl.ds(0, original.window_ref.shape[-1])])

        selected = (jax.tree.map(trim, buffers[0], logical_gu, is_leaf=is_buffer), *buffers[1:])
        pipeline(*refs, allocations=selected, scratches=scratches)

    pl.run_scoped(run_pipeline, (jax.tree.map(pad, logical_gu, is_leaf=is_buffer), *allocations[1:]))


def _binary_waits(count, limit, wait):
    """``wait(size)`` once for each set bit of ``count`` (below ``2 * limit``,
    ``limit`` a power of two): a DMA semaphore's ``count`` units consumed with
    at most log2(limit) + 1 waits instead of one a unit."""
    for bit in reversed(range(limit.bit_length())):

        @pl.when(((count >> bit) & 1) == 1)
        def consume(size=1 << bit):
            wait(size)


def _sparse_combine(c3, metadata, cfg, middle, w, destinations, out, *, active_ng, ng, tm, sub, parity, localrows,
                    unroll=8):
    """C3 (``KernelConfig.moe_c3``) after B3's gate/up: no dense combine ring.

    One down pass over the whole K and this core's 1792 columns
    (``_down_inner``, BF16 products as ``[tm, 14, 128]`` rows). After each
    tile its live routes' rows go by remote DMA straight to the owner core's
    slot ``c3["slots"][local * 16 + j, parity]`` (``[rows * 16, 2, 14, 128]``;
    token ``owner * localrows + local``, top-16 position ``j``), from one of two
    product banks whose sends drain before the bank is reused. The owner then
    waits for both halves of each live route of its tokens (``c3["probs"]``,
    its top-16 weights; dead routes are never sent) on one DMA semaphore and
    adds ``weight * float(row)`` in FP32 in ascending ``j``, from +0.0,
    skipping dead positions, into ``out``: products and weights as in B3, the
    FP32 summation order as the official one's.

    Every core has entered the layer's kernel before any core sends (the
    latent all-gather precedes the routed experts), so the owner's semaphore
    is live and its previous layer's slots are read.
    """
    slots, recv, probs = c3["slots"], c3["recv"], c3["probs"]
    panels = 14
    dma = pltpu.SemaphoreType.DMA

    def halves(size):
        # ``size`` incoming halves (one per parity per route), as a wait descriptor.
        target = slots.at[pl.ds(0, 1), 0] if size == 1 else slots.at[pl.ds(0, size // 2)]
        return pltpu.make_async_copy(target, target, recv)

    @functools.partial(
        pl.run_scoped,
        packed=pltpu.VMEM((2, tm, panels, 128), jnp.bfloat16),
        sends=dma((2,)),
        issued=pltpu.SMEM((2,), jnp.int32),
    )
    def send_pass(packed, sends, issued):
        issued[0] = 0
        issued[1] = 0

        def retire(bank):
            # Before a bank is rewritten, its rows have left.
            _binary_waits(issued[bank], tm, lambda size: pltpu.make_async_copy(
                packed.at[bank, pl.ds(0, size)], packed.at[bank, pl.ds(0, size)], sends.at[bank]).wait())
            issued[bank] = 0

        xs, ws = k.generate_block_specs(metadata, cfg)[0]
        ws = dataclasses.replace(ws, scale=dataclasses.replace(
            ws.scale, block_shape=(None, ws.scale.block_shape[1] // 4, *ws.scale.block_shape[2:])))

        def body(x, w, metadata):
            g = pl.program_id(1)
            bank = _mod_pow2(g, 2)
            retire(bank)

            @pl.when(active_ng > 0)
            def product():
                _down_inner(x, w, packed.at[bank], metadata, cfgs=cfg, overlap_work=lambda panel, bucket: None)
                start = metadata.gm_id_to_m_offset[g]
                end = metadata.gm_id_to_m_offset[g + 1]
                begin = _floordiv_pow2(start, sub) * sub

                def send(i):
                    position = destinations[i]
                    token = position >> 4
                    owner = _floordiv_pow2(token, localrows)
                    slot = _mod_pow2(token, localrows) * 16 + (position & 15)
                    pltpu.make_async_remote_copy(
                        packed.at[bank, pl.ds(i - begin, 1)], slots.at[pl.ds(slot, 1), parity], sends.at[bank],
                        recv, device_id=(owner,), device_id_type=pl.DeviceIdType.MESH).start()

                # Batches of ``unroll`` sends let the scalar work of neighbours interleave.
                full = (end - start) // unroll

                @pl.loop(0, full)
                def batch(b):
                    for u in range(unroll):
                        send(start + b * unroll + u)

                @pl.loop(start + full * unroll, end)
                def tail(i):
                    send(i)

                issued[bank] = end - start

        pltpu.emit_pipeline(body, grid=(1, ng, 1), in_specs=(xs, ws), out_specs=())(middle, w, scratches=(metadata,))
        retire(0)
        retire(1)

    rows = localrows
    chunk = 8  # tokens a staged block holds

    @functools.partial(
        pl.run_scoped,
        stage=pltpu.VMEM((2, chunk * 16, 2, panels, 128), jnp.bfloat16),
        sums=pltpu.VMEM((2, rows, panels, 128), jnp.float32),
        sems=dma((2,)),
    )
    def owner_pass(stage, sums, sems):
        expected = 2 * jnp.sum((probs[...] != 0).astype(jnp.int32))
        _binary_waits(expected, 2 * rows * 16, lambda size: halves(size).wait())

        def fetch(block, buffer):
            return pltpu.make_async_copy(slots.at[pl.ds(block * chunk * 16, chunk * 16)], stage.at[buffer],
                                         sems.at[buffer])

        blocks = _floordiv_pow2(rows, chunk)
        fetch(0, 0).start()

        @pl.loop(0, blocks)
        def tokens(block):
            buffer = _mod_pow2(block, 2)

            @pl.when(block + 1 < blocks)
            def prefetch():
                fetch(block + 1, 1 - buffer).start()

            fetch(block, buffer).wait()
            block_weights = probs[pl.ds(pl.multiple_of(block * chunk, chunk), chunk), :]
            for t in range(chunk):
                token = block * chunk + t
                total = jnp.zeros((2, panels, 128), jnp.float32)
                for j in range(16):
                    weight = jnp.broadcast_to(block_weights[t:t + 1, j:j + 1].reshape(1, 1, 1), total.shape)
                    value = stage[buffer, t * 16 + j].astype(jnp.float32)
                    total = total + jnp.where(weight != 0, weight * value, 0.0)
                for p in range(2):
                    sums[p, pl.ds(token, 1)] = total[p][None]

        # Our rows to ``out`` in its row layout (as B3's subtotal emit).
        step = min(rows, 128)
        for b in range(_floordiv_pow2(rows, step)):
            for p in range(2):
                out.at[pl.ds(b * step, step), pl.ds(p * 1792, 1792)][...] = (
                    sums[p, pl.ds(b * step, step)].reshape(step, 1792))


def _column_experts(
    latent,
    gu_weights,
    gu_scales,
    rhs,
    scales,
    counts,
    destinations,
    probabilities,
    tables,
    layer,
    offset,
    middle,
    out,
    *,
    tokens,
    probabilities_ready,
    pair_ready,
    capacity=None,
    c3=None,
):
    """The routed experts with the TP pair split by down columns (B3,
    ``KernelConfig.moe_b3``; EP16 only).

    GU/SiTU as ``_routed_experts``: each core computes its half of the
    intermediate (1536) for its group's routes, writes it into its parity's
    half of the HBM ``middle`` ``[capacity, 3072]`` and sends the same row
    blocks to its partner's ``middle``, so both hold the whole K. The down
    projection then multiplies the whole K=3072 by the core's output columns
    ``[parity * 1792, +1792)`` (``rhs`` ``[L, 56, 384, 1792]`` uint32 FP4,
    ``scales`` ``[L, 56, 24, 1792]`` uint32 E8M0 words) in ``b3_blocks``: every
    route's product rounds to BF16 once after the whole K, its FP32 weighting
    accumulates in FP32, and the FP32 subtotals enter the ring unrounded. Each
    block's ring has the 16 cores of this parity (a chip's two cores' rows are
    one owner block); the reduced rows of this core go to ``out`` and the
    partner's cross the chip to its ``out``. ``pair_ready``: a semaphore of a
    scope both cores entered: each pass signals it before its first remote
    write into the partner's scratch, whose semaphores the partner's previous
    scope may still hold until it has entered. ``c3``: combine by
    ``_sparse_combine`` instead of the column blocks and rings
    (``destinations`` then hold token * 16 + top-16 slot).
    """
    tm = 128 if tokens < 8192 else 256
    unroll = 8 if tokens < 8192 else 32
    if capacity is None:
        capacity = 0 if tokens < 8192 else 32768
    rows = capacity or tokens * 16
    ranks = tables.shape[-1]
    assert ranks == 32 and tokens % ranks == 0
    localrows = tokens // ranks
    pair_rows = 2 * localrows
    blocks = b3_blocks(tokens)
    wide = blocks[0]
    half = rhs.shape[-1]
    mid = EP16.middle
    assert half == 1792 and scales.dtype == jnp.uint32 and middle.shape[-1] == 2 * mid
    limit = int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.98)
    # The configurations see the scales as bytes; the kernel reads the words.
    exponents = jax.ShapeDtypeStruct((*scales.shape[1:-2], 4 * scales.shape[-2], scales.shape[-1]), jnp.uint8)
    cfgs = {}
    for width in sorted(set(blocks) | ({half} if c3 is not None else set())):
        cfg = k.make_gmm_configs(
            jax.ShapeDtypeStruct((rows, 2 * mid), latent.dtype),
            jax.ShapeDtypeStruct(rhs.shape[1:], rhs.dtype),
            exponents,
            counts,
            offset,
            tile_info=k.calculate_tiling,
            vmem_limit_bytes=limit,
            out_dtype=None,
            acc_dtype=None,
            fuse_act=None,
            rhs_quant_dtype=jnp.float4_e2m1fn,
        )
        cfgs[width] = dataclasses.replace(cfg, tiles=dataclasses.replace(cfg.tiles, tile_m=tm, tile_n=width))
        assert cfgs[width].dims.size_k == cfgs[width].tiles.tile_k == 2 * mid
    gu_cfg = k.make_gmm_configs(
        jax.ShapeDtypeStruct((rows, 3584), latent.dtype),
        jax.ShapeDtypeStruct(gu_weights.shape[1:], gu_weights.dtype),
        jax.ShapeDtypeStruct(gu_scales.shape[1:], gu_scales.dtype),
        counts,
        offset,
        tile_info=k.calculate_tiling,
        vmem_limit_bytes=limit,
        out_dtype=None,
        acc_dtype=None,
        fuse_act="situ:4:25",
        rhs_quant_dtype=jnp.float4_e2m1fn,
    )
    gu_cfg = dataclasses.replace(gu_cfg, tiles=dataclasses.replace(gu_cfg.tiles, tile_m=tm, tile_n=mid, tile_k=3584))
    sub = gu_cfg.dims.size_lhs_sublane
    for config in (gu_cfg, *cfgs.values()):
        assert config.dims.size_lhs_sublane == sub
        assert config.rhs_cfgs.should_dequantize_before_matmul
        assert not config.rhs_cfgs.should_dequantize_after_matmul
    max_gm = gu_cfg.dims.size_group + pl.cdiv(rows, tm) - 1

    def kernel(counts, offset, layer, tables, destinations, probabilities, latent, gu, w, middle, out, metadata,
               state, ring_meta):
        w = dataclasses.replace(w, weight=w.weight.at[layer[0]].bitcast(jnp.float4_e2m1fn), scale=w.scale.at[layer[0]])
        gu = dataclasses.replace(
            gu, weight=gu.weight.at[layer[0]].bitcast(jnp.float4_e2m1fn), scale=gu.scale.at[layer[0]])
        gu = k.FusedWeightsRef(gate=gu, up=jax.tree.map(lambda r: r.at[..., mid:], gu))
        rank = lax.axis_index("k3_sp")
        parity, partner = _mod_pow2(rank, 2), rank ^ 1
        # [rows / 16, 16, 3072]: our parity's half is our GU output, the partner writes the other.
        middle = middle.reshape(-1, sub, 2 * mid)
        _pair_ring_meta(tables, ring_meta, rank, localrows)
        active_ng = k.fill_metadata(counts, offset, metadata, cfgs=gu_cfg)

        @pl.when(active_ng == 0)
        def empty_metadata():
            metadata.gm_id_to_group_id[0] = 0
            metadata.gm_id_to_m_offset[0] = 0
            metadata.gm_id_to_m_offset[1] = 0

        ng = jnp.maximum(active_ng, 1)

        def route(i):
            return (destinations[i], probabilities[i])

        def consume(tile_g, source, sums, first=0):
            start = metadata.gm_id_to_m_offset[tile_g]
            end = metadata.gm_id_to_m_offset[tile_g + 1]
            begin = _floordiv_pow2(start, sub) * sub
            start = jnp.minimum(start + first, end)

            def update(i):
                dest, weight = route(i)
                value = source.at[pl.ds(i - begin, 1)][...].astype(jnp.float32)
                target = sums.at[pl.ds(dest, 1)]
                target[...] = target[...] + value * weight

            full = (end - start) // unroll

            @pl.loop(0, full)
            def chunk(b):
                for u in range(unroll):
                    update(start + b * unroll + u)

            @pl.loop(start + full * unroll, end)
            def tail(i):
                update(i)

        def enter_pair():
            pl.semaphore_signal(pair_ready, 1, device_id=(partner,), device_id_type=pl.DeviceIdType.MESH)
            pl.semaphore_wait(pair_ready, 1)

        (_, gu_ws), gu_ys = k.generate_block_specs(metadata, gu_cfg)
        gu_ws = k.FusedWeightsRef(gate=gu_ws, up=gu_ws)
        gu_ws = jax.tree.map(lambda spec: dataclasses.replace(spec, pipeline_mode=pl.Buffered(buffer_count=2)),
                             gu_ws, is_leaf=lambda v: isinstance(v, pl.BlockSpec))
        gu_index = gu_ys.index_map
        gu_ys = dataclasses.replace(
            gu_ys, index_map=lambda n, g, kk: (*gu_index(n, g, kk)[:2], _mod_pow2(lax.axis_index("k3_sp"), 2)))

        @functools.partial(
            pl.run_scoped,
            gu_partial=pltpu.VMEM((sub, mid), gu_cfg.out_dtype),
            acts=pltpu.VMEM((2, tm, 2, 1792), latent.dtype),
            act_sems=pltpu.SemaphoreType.DMA((2,)),
            peer_sems=pltpu.SemaphoreType.DMA((2,)),
        )
        def gate_up_pass(gu_partial, acts, act_sems, peer_sems):
            enter_pair()

            def bounds(g):
                begin = _floordiv_pow2(metadata.gm_id_to_m_offset[g], sub) * sub
                end = pl.cdiv(metadata.gm_id_to_m_offset[g + 1], sub) * sub
                return (begin, end - begin)

            def start(g, bank):
                begin, nrows = bounds(g)

                @pl.loop(0, _floordiv_pow2(nrows, 16))
                def chunk_rows(chunk):
                    indices = [chunk * 16 + offset for offset in range(16)]
                    sources = [destinations[begin + index] for index in indices]
                    for index, source in zip(indices, sources, strict=True):
                        token = source >> 4 if c3 is not None else source
                        pltpu.make_async_copy(
                            latent.at[pl.ds(token, 1)], acts.at[bank, pl.ds(index, 1)], act_sems.at[bank]).start()

            def written(g):
                # The tile's 16-row blocks as its output block writes them: all
                # but the last tile leave the block shared with the next expert
                # to the next tile, which completes it.
                first = _floordiv_pow2(metadata.gm_id_to_m_offset[g], sub)
                end = metadata.gm_id_to_m_offset[g + 1]
                stop = jnp.where(g == ng - 1, pl.cdiv(end, sub), _floordiv_pow2(end, sub))
                return first, stop - first

            def handoff(gy, index, block):
                return pltpu.make_async_remote_copy(
                    gy.at[pl.ds(index, 1)], middle.at[pl.ds(block, 1), :, pl.ds(parity * mid, mid)],
                    peer_sems.at[0], peer_sems.at[1], device_id=(partner,), device_id_type=pl.DeviceIdType.MESH)

            def settle(gy, g):
                # Tile g's blocks to the partner sent, and the partner's same
                # tile's blocks received (both cores tile the same routes).
                _, count = written(g)

                @pl.loop(0, count)
                def wait(index):
                    copy = handoff(gy, 0, 0)
                    copy.wait_send()
                    copy.wait_recv()

            def body(gw, gy, metadata, gu_partial, acts, act_sems, peer_sems):
                g = pl.program_id(1)
                bank = _mod_pow2(g, 2)

                @pl.when(active_ng > 0)
                def gate_up():
                    @pl.when(g == 0)
                    def initial():
                        start(g, bank)

                    _, nrows = bounds(g)
                    active = acts.at[bank, pl.ds(0, nrows)]
                    pltpu.make_async_copy(active, active, act_sems.at[bank]).wait()

                    @pl.when(g + 1 < ng)
                    def following():
                        start(g + 1, 1 - bank)

                    _gu_inner(_PackedRows(acts.at[bank]), gw, gy, gu_partial, metadata, cfgs=gu_cfg,
                              overlap_work=lambda panel: None)

                    # The previous tile's exchange (sent at its end) completes
                    # during this tile's products; its buffer is reused next step.
                    @pl.when(g > 0)
                    def previous():
                        settle(gy, g - 1)

                    first, count = written(g)

                    @pl.loop(0, count)
                    def send(index):
                        handoff(gy, index, first + index).start()

                    @pl.when(g == ng - 1)
                    def last():
                        settle(gy, g)

            specs = dict(grid=(1, ng, 1), in_specs=(gu_ws,), out_specs=gu_ys)
            refs = (gu, middle)
            scratches = (metadata, gu_partial, acts, act_sems, peer_sems)
            if tokens >= 8192:
                pltpu.emit_pipeline(body, **specs)(*refs, scratches=scratches)
            else:
                _padded_pipeline(body, specs, refs, scratches)

        probabilities_ready()
        if c3 is not None:
            _sparse_combine(c3, metadata, cfgs[half], middle, w, destinations, out, active_ng=active_ng, ng=ng,
                            tm=tm, sub=sub, parity=parity, localrows=localrows)
            return

        @functools.partial(
            pl.run_scoped,
            subtotal=pltpu.VMEM((tokens, wide), jnp.float32),
            payload=pltpu.VMEM((pair_rows, wide), jnp.float32),
            rx=pltpu.VMEM((2, pair_rows, wide), jnp.float32),
            sends=pltpu.SemaphoreType.DMA((12,)),
            receives=pltpu.SemaphoreType.DMA((2, 12)),
            credits=pltpu.SemaphoreType.REGULAR((12,)),
            stores=pltpu.SemaphoreType.DMA,
            exchange=pltpu.SemaphoreType.DMA((2,)),
        )
        def down_pass(subtotal, payload, rx, sends, receives, credits, stores, exchange):
            enter_pair()
            state[0] = 0

            def target(block, width):
                return out.at[:, pl.ds(parity * half + block * wide, width)]

            def advance(block, width, *, drain=False, poll_round=0):
                destination = target(block, width)

                def store():
                    # Our rows to our out; the partner's rows to its out.
                    local = pltpu.make_async_copy(
                        payload.at[pl.ds(parity * localrows, localrows), pl.ds(0, width)], destination, stores)
                    remote = pltpu.make_async_remote_copy(
                        payload.at[pl.ds((1 - parity) * localrows, localrows), pl.ds(0, width)], destination,
                        exchange.at[0], exchange.at[1], device_id=(partner,), device_id_type=pl.DeviceIdType.MESH)
                    local.start()
                    remote.start()
                    local.wait()
                    remote.wait_send()

                _ready_reduce(
                    tables, subtotal.at[:, pl.ds(0, width)], destination, sends, receives, credits, stores,
                    payload.at[:, pl.ds(0, width)], rx.at[:, :, pl.ds(0, width)],
                    streams=_pair_regions(pair_rows, width), buffers=2, state=state, ring_meta=ring_meta,
                    drain=drain, poll_round=poll_round, sparse_poll=(ng >= 72), members=16, store=store,
                )

            def column(x, w, metadata, *, block, width, sums, packed):
                g = pl.program_id(1)
                previous_block = jnp.maximum(block - 1, 0)

                @pl.when(g == 0)
                def clear():
                    sums[...] = jnp.zeros(sums.shape, jnp.float32)

                # The previous block's ring advances once a tile (only the last block is narrower).
                @pl.when(block > 0)
                def poll():
                    advance(previous_block, wide, poll_round=g)

                current = packed.at[_mod_pow2(g, 2)]
                previous = packed.at[_mod_pow2(g + 1, 2)]
                previous_g = jnp.maximum(g - 1, 0)
                panel_count = pl.cdiv(width, pltpu.get_tpu_info().mxu_column_size)

                def overlap_work(panel, bucket):
                    start = metadata.gm_id_to_m_offset[previous_g]
                    end = metadata.gm_id_to_m_offset[previous_g + 1]
                    begin = _floordiv_pow2(start, sub) * sub
                    for row in range(unroll):
                        index = panel * unroll + row
                        i = jnp.minimum(start + index, end - 1)
                        dest, prob = route(i)
                        weight = jnp.where((g > 0) & (start + index < end), prob, 0)
                        value = previous.at[pl.ds(i - begin, 1)][...].astype(jnp.float32)
                        target_row = sums.at[pl.ds(dest, 1)]
                        target_row[...] = target_row[...] + value * weight

                @pl.when(g == 0)
                def initialize_previous():
                    previous[...] = jnp.zeros(previous.shape, previous.dtype)

                @pl.when(active_ng > 0)
                def product():
                    _down_inner(x, w, current, metadata, cfgs=cfgs[width], overlap_work=overlap_work)

                @pl.when(g > 0)
                def previous_tail():
                    consume(previous_g, previous, sums, panel_count * unroll)

                @pl.when(g == ng - 1)
                def finish():
                    consume(g, current, sums)

                    @pl.when(block > 0)
                    def drain():
                        advance(previous_block, wide, drain=True)

                    # The block's FP32 sums enter the ring as they are.
                    @pl.loop(0, _floordiv_pow2(tokens, 128))
                    def emit(b):
                        subtotal.at[pl.ds(b * 128, 128), pl.ds(0, width)][...] = (
                            sums[pl.ds(b * 128, 128)].reshape(128, width))

                    state[0] = 0

                    # The last block's ring has nothing left to hide behind.
                    @pl.when(block == len(blocks) - 1)
                    def last():
                        advance(block, width, drain=True)

            def segment(first, count, width):
                # Blocks first..first+count-1, all ``width`` wide, share one pipeline.
                xs, ws = k.generate_block_specs(metadata, cfgs[width])[0]
                shift = first * wide // width
                ws = dataclasses.replace(ws, scale=dataclasses.replace(
                    ws.scale, block_shape=(None, ws.scale.block_shape[1] // 4, *ws.scale.block_shape[2:])))
                ws = jax.tree.map(
                    lambda spec: dataclasses.replace(
                        spec, index_map=lambda n, g, kk, index_map=spec.index_map: index_map(n + shift, g, kk)),
                    ws, is_leaf=lambda v: isinstance(v, pl.BlockSpec))

                @functools.partial(
                    pl.run_scoped,
                    sums=pltpu.VMEM((tokens, _floordiv_pow2(width, 128), 128), jnp.float32),
                    packed=pltpu.VMEM((2, tm, _floordiv_pow2(width, 128), 128), latent.dtype),
                )
                def scoped(sums, packed):
                    def body(x, w, metadata):
                        column(x, w, metadata, block=pl.program_id(0) + first, width=width, sums=sums,
                               packed=packed)

                    pltpu.emit_pipeline(body, grid=(count, ng, 1), in_specs=(xs, ws), out_specs=())(
                        middle, w, scratches=(metadata,))

            if blocks[-1] == wide:
                segment(0, len(blocks), wide)
            else:
                segment(0, len(blocks) - 1, wide)
                segment(len(blocks) - 1, 1, blocks[-1])
            # Every block's partner rows land in our out before the epilogue.
            for block, width in enumerate(blocks):
                pltpu.make_async_remote_copy(
                    payload.at[pl.ds(0, localrows), pl.ds(0, width)], target(block, width), exchange.at[0],
                    exchange.at[1], device_id=(partner,), device_id_type=pl.DeviceIdType.MESH).wait_recv()

    def run(**scratch):
        kernel(counts, offset, layer, tables, destinations, probabilities, latent,
               k.WeightsRef(weight=gu_weights, scale=gu_scales), k.WeightsRef(weight=rhs, scale=scales), middle, out,
               **scratch)

    pl.run_scoped(
        run,
        metadata=k.MetadataRef(
            gm_id_to_group_id=pltpu.SMEM((max_gm,), jnp.int32),
            gm_id_to_m_offset=pltpu.SMEM((max_gm + 1,), jnp.int32),
        ),
        state=pltpu.SMEM((1 + 2 * 12,), jnp.int32),
        ring_meta=pltpu.SMEM((6 * (2 + ranks),), jnp.int32),
    )


def _e8m0_scales(rhs, block):
    """``rhs.get_scale(replicate_size=block)`` built from 32-bit words.

    Each uint32 of the E8M0 scale reference holds one column's scales of four
    consecutive K blocks. A stride-0 read replicates the word over the 8
    sublanes, a shift and mask select the block's byte ``s``, and one integer
    multiply writes ``s`` into the exponent of both BF16 halves: 2^(s - 127),
    0 and 255 encoded as the original conversion does. This replaces the
    byte unpacking, permutes and FP32-to-BF16 packing of the generic path.
    """

    def single(ref):
        assert ref.scale.ndim == 2 and block == 32
        if ref.scale.dtype == jnp.uint32:
            # B3's down scales arrive as these words (rank_loader.b3_layout).
            words, count = ref.scale, 4 * ref.scale.shape[0]
        else:
            assert ref.scale.dtype == jnp.uint8 and _mod_pow2(ref.scale.shape[0], 4) == 0
            words, count = ref.scale.bitcast(jnp.uint32), ref.scale.shape[0]
        powers = []
        for index in range(count):
            word = words[pl.ds(_floordiv_pow2(index, 4), 8, 0), :]
            exponent = (word >> jnp.uint32(8 * _mod_pow2(index, 4))) & jnp.uint32(255)
            rows = pltpu.bitcast(exponent * jnp.uint32(0x00800080), jnp.bfloat16)
            powers.append(jnp.concatenate((rows, rows), axis=0))
        return jnp.stack(powers)

    if isinstance(rhs, k.FusedWeightsRef):
        return k.interleave_lane(single(rhs.gate), single(rhs.up))
    return single(rhs)


def _column_rhs(rhs, first, size):
    """Slice references before dequantization to bound panel temporaries."""

    def slice_ref(ref, first, size):
        assert ref.scale is not None
        return dataclasses.replace(
            ref,
            weight=ref.weight.at[:, pl.ds(first, size)],
            scale=ref.scale.at[..., pl.ds(first, size)],
        )

    if isinstance(rhs, k.FusedWeightsRef):
        # Gate/up columns alternate in lane-sized chunks. A complete pair
        # maps to half as many columns in each underlying reference.
        pair = 2 * pltpu.get_tpu_info().num_lanes
        assert first % pair == 0 and size % pair == 0
        return k.FusedWeightsRef(
            slice_ref(rhs.gate, _floordiv_pow2(first, 2), _floordiv_pow2(size, 2)),
            slice_ref(rhs.up, _floordiv_pow2(first, 2), _floordiv_pow2(size, 2)),
        )
    return slice_ref(rhs, first, size)


def _expert_product(lhs, rhs, *, cfgs, bucket_rows, overlap_work):
    """Dequantize MXFP4 weights, panel-locally for the 8K row tile.

    Both routed projections cover their complete reduction dimension in one
    tile. The callback consumes rows of the previous expert tile between MXU
    panels; it must not read this product's result.
    """
    assert cfgs.dims.size_k == cfgs.tiles.tile_k
    columns = pltpu.get_tpu_info().mxu_column_size
    activations = lhs.reshape(-1, cfgs.tiles.tile_k)[:bucket_rows]
    width = (
        2 * rhs.gate.weight.shape[-1]
        if isinstance(rhs, k.FusedWeightsRef)
        else rhs.weight.shape[-1]
    )
    block = cfgs.rhs_cfgs.quant_block_size
    # The 8K window uses a 256-row tile. Smaller windows use 128 rows;
    # their whole-tile conversion schedules better than panel-local loads.
    panel_local = cfgs.tiles.tile_m == 256
    weights = None
    if not panel_local:
        weights = rhs.get_weight()
        scales = _e8m0_scales(rhs, block).astype(cfgs.lhs_cfgs.dtype)
        weights = weights.astype(cfgs.lhs_cfgs.dtype).reshape(
            cfgs.num_quant_blocks_per_tile_k, block, width
        )
        weights = (weights * scales).reshape(cfgs.tiles.tile_k, width)
    panels = []
    for first in range(0, width, columns):
        panel_width = min(columns, width - first)
        if panel_local:
            panel_rhs = _column_rhs(rhs, first, panel_width)
            panel_weights = panel_rhs.get_weight().astype(cfgs.lhs_cfgs.dtype).reshape(
                cfgs.num_quant_blocks_per_tile_k, block, panel_width
            )
            scales = _e8m0_scales(panel_rhs, block).astype(cfgs.lhs_cfgs.dtype)
            panel_weights = (panel_weights * scales).reshape(
                cfgs.tiles.tile_k, panel_width
            )
        else:
            assert weights is not None
            panel_weights = weights[:, first:first + panel_width]
        accumulator = jnp.zeros((bucket_rows, panel_width), cfgs.acc_dtype)
        product = jnp.matmul(
            activations, panel_weights, preferred_element_type=jnp.float32
        ).astype(cfgs.acc_dtype)
        overlap_work(first // columns)
        accumulator += product
        panels.append(accumulator)
    return jnp.concatenate(panels, axis=1)


def _gu_inner(lhs, rhs, output, partial, metadata, *, cfgs, overlap_work):
    """GU/SiTU with the production row buckets and adjacent-expert carry.

    Expert boundaries need not align with the 16-row BF16 sublane. Mask outside
    the active expert, then preserve the preceding expert's partial first row.
    """
    group = pl.program_id(1)
    start = metadata.gm_id_to_m_offset[group]
    end = metadata.gm_id_to_m_offset[group + 1]
    aligned = start - _mod_pow2(start, cfgs.dims.size_lhs_sublane)
    first, last = start - aligned, end - aligned

    def product(rows):
        value = _expert_product(
            lhs, rhs, cfgs=cfgs, bucket_rows=rows, overlap_work=overlap_work
        )
        value = k.apply_act_fn(value, cfgs.fuse_act)
        row = lax.broadcasted_iota(jnp.int32, value.shape, 0)
        value = jnp.where((first <= row) & (row < last), value, 0)
        output.reshape(-1, cfgs.tiles.tile_n)[:rows] = value.astype(output.dtype)
        zeros = jnp.zeros_like(partial)
        output[0] += jnp.where(group == 0, zeros, partial[...])
        last_row = _floordiv_pow2(last, cfgs.dims.size_lhs_sublane)
        partial[...] = jnp.where(
            _mod_pow2(last, cfgs.dims.size_lhs_sublane) == 0, zeros, output[last_row]
        )

    if cfgs.tiles.tile_m == 256:
        # At 8K, share the 128-row product for all small tiles. Keep route
        # order, trading padded work for fewer instruction overlays. Larger
        # tiles take the smallest bucket that holds them; every bucket body
        # accumulates each output's full K in one MXU result buffer, so a
        # row's value does not depend on the bucket. Rows past the bucket keep
        # stale values; the down column reads them but consumes live rows only.
        step = GU_BUCKET_STEP_8K
        assert (cfgs.tiles.tile_m - 128) % step == 0 and step % cfgs.dims.size_lhs_sublane == 0
        sizes = range(128, cfgs.tiles.tile_m + 1, step)
        index = sum((last > rows).astype(jnp.int32) for rows in sizes[:-1])
    else:
        sizes = range(cfgs.tiles.bucket_base, cfgs.tiles.tile_m + 1, cfgs.tiles.bucket_base)
        index = _floordiv_pow2(last, cfgs.tiles.bucket_base)
    lax.switch(index, [functools.partial(product, rows) for rows in sizes])


def _tile_pieces(metadata, tile_g, tile_m, sublane):
    """Row tiles in a tile that _join_tiles may have joined: 1 or 2."""
    start = metadata.gm_id_to_m_offset[tile_g]
    end = metadata.gm_id_to_m_offset[tile_g + 1]
    aligned = start - _mod_pow2(start, sublane)
    return 1 + (end - aligned > tile_m).astype(jnp.int32)


def _down_bucket(last, cfgs):
    """The bucket body _down_inner runs a piece ending ``last`` rows past
    its aligned start with."""
    buckets = _floordiv_pow2(cfgs.tiles.tile_m, cfgs.tiles.bucket_base)
    return jnp.minimum(_floordiv_pow2(last, cfgs.tiles.bucket_base), buckets - 1)


def _down_inner(lhs, rhs, output, metadata, *, cfgs, overlap_work, joined=False):
    """Down projection stored as packed rows for token-wise VALU combine.

    Each valid expert row is consumed individually, so this output needs no
    adjacent-expert carry. BF16 rounding precedes FP32 routing weighting.
    ``overlap_work(panel, bucket)`` runs after each panel's dot in the body of
    bucket index ``bucket`` (_down_bucket).
    A ``joined`` tile (_join_tiles) runs each of its row-tile pieces through
    the bucket body that piece would take as its own tile; the second piece's
    ``overlap_work`` folds the next previous-tile rows (``piece=1``).
    """
    assert cfgs.fuse_act is None
    group = pl.program_id(1)
    start = metadata.gm_id_to_m_offset[group]
    end = metadata.gm_id_to_m_offset[group + 1]
    tm, sub = cfgs.tiles.tile_m, cfgs.dims.size_lhs_sublane
    aligned = start - _mod_pow2(start, sub)

    def run(lhs, output, last, overlap_work):
        # GU already masks inactive rows; consume() visits only live routes.
        def product(bucket_index):
            rows = cfgs.tiles.bucket_base * (bucket_index + 1)
            with jax.named_scope(f"bm{rows}_fragment"):
                value = _expert_product(
                    lhs,
                    rhs,
                    cfgs=cfgs,
                    bucket_rows=rows,
                    overlap_work=lambda panel: overlap_work(panel, bucket_index),
                )
                # One 128-lane panel per row block: every store is a whole vector
                # row, without the padding a two-half layout needs at tn=896.
                output[:rows] = value.astype(output.dtype).reshape(
                    rows, _floordiv_pow2(cfgs.tiles.tile_n, 128), 128
                )

        branches = [
            functools.partial(product, bucket_index=i)
            for i in range(_floordiv_pow2(tm, cfgs.tiles.bucket_base))
        ]
        lax.switch(_floordiv_pow2(last, cfgs.tiles.bucket_base), branches)

    if not joined:
        run(lhs, output, end - aligned, overlap_work)
        return

    def piece(p, carry):
        offset = p * tm
        run(
            lhs.at[pl.ds(p * (tm // sub), tm // sub)],
            output.at[pl.ds(offset, tm)],
            jnp.minimum(end - aligned - offset, tm),
            lambda panel, bucket: overlap_work(panel, bucket, piece=p),
        )
        return carry

    lax.fori_loop(0, _tile_pieces(metadata, group, tm, sub), piece, 0)


def _ready_reduce(
    tables_ref,
    x_ref,
    o_ref,
    send_sems,
    recv_sems,
    credits,
    store_sem,
    payload,
    received,
    *,
    streams,
    buffers,
    state,
    ring_meta,
    drain=False,
    poll_round=0,
    sparse_poll=True,
    members=None,
    store=None,
    load=None,
    idle=None,
    polls=0,
):
    """Same 12-stream protocol with cached descriptors and cheap failed polls.

    ring_meta has six directed rings, each with neighbor mesh IDs followed by
    one source-row base per rank. SMEM offsets, not physical VMEM pointers,
    are cached. Neither a failed receive nor a failed credit poll needs a
    payload address. ``members``: the ring's length (default: every rank of
    the tables). ``store``: writes the reduced payload out after the drain
    (default: a copy to ``o_ref``, cast to its dtype first).
    ``load(rows, cols)``: a contribution in the payload's dtype (default:
    ``x_ref``'s, converted). ``idle(poll)`` runs after each poll of a drain,
    which polls at least ``polls`` times.
    """
    assert buffers == 2
    count = len(streams)
    n = tables_ref.shape[-1]
    stride = 2 + n
    members = n if members is None else members
    if load is None:
        def load(rows, cols):
            return x_ref.at[rows, cols][...].astype(payload.dtype)

    def remote(stream, rows, cols, target, bank):
        return pltpu.make_async_remote_copy(
            payload.at[rows, cols],
            received.at[bank, rows, cols],
            send_sems.at[stream],
            recv_sems.at[bank, stream],
            device_id=target,
            device_id_type=pl.DeviceIdType.MESH,
        )

    @pl.when(state[0] == 0)
    def initialize():
        peers = [(ring_meta[d * stride],) for d in range(6)]
        sem = pltpu.get_barrier_semaphore()
        for peer in peers:
            pl.semaphore_signal(sem, 1, device_id=peer, device_id_type=pl.DeviceIdType.MESH)
        pl.semaphore_wait(sem, len(peers))

        @functools.partial(pl.run_scoped, ready=pltpu.SemaphoreType.REGULAR)
        def initialized(ready):
            for peer in peers:
                pl.semaphore_signal(ready, 1, device_id=peer, device_id_type=pl.DeviceIdType.MESH)
            pl.semaphore_wait(ready, len(peers))

        for stream, region in enumerate(streams):
            begin, size, col_begin, width = region
            base = (stream % 6) * stride
            rows, cols = pl.ds(begin, size), pl.ds(col_begin, width)
            source_rows = pl.ds(pl.multiple_of(ring_meta[base + 2], o_ref.shape[0]) + begin, size)
            target = (ring_meta[base],)
            payload.at[rows, cols][...] = load(source_rows, cols)
            remote(stream, rows, cols, target, jnp.int32(0)).start()
            state[1 + stream] = 1
            state[1 + count + stream] = 0
        state[0] = count + 1

    def sweep(selected=None):
        for stream, region in enumerate(streams):
            if selected is not None and (stream // 6) != selected:
                continue
            begin, size, col_begin, width = region
            base = (stream % 6) * stride
            rows, cols = pl.ds(begin, size), pl.ds(col_begin, width)
            units = _floordiv_pow2(size * width * jnp.dtype(payload.dtype).itemsize, 32)
            step = state[1 + stream]

            @pl.when(state[1 + count + stream] == 0)
            def receive(
                *, step=step, stream=stream, units=units, base=base, rows=rows, cols=cols, begin=begin, size=size
            ):
                bank = (step - 1) & 1
                ready = (pl.semaphore_read(send_sems.at[stream]) >= units) & (
                    pl.semaphore_read(recv_sems.at[bank, stream]) >= units
                )

                @pl.when(ready)
                def reduce():
                    target = (ring_meta[base],)
                    remote(stream, rows, cols, target, bank).wait()
                    source_rows = pl.ds(pl.multiple_of(ring_meta[base + 2 + step], o_ref.shape[0]) + begin, size)
                    # Add in FP32; a BF16 ring rounds the running sum for the wire.
                    payload.at[rows, cols][...] = (
                        load(source_rows, cols).astype(jnp.float32)
                        + received.at[bank, rows, cols][...].astype(jnp.float32)
                    ).astype(payload.dtype)
                    pl.semaphore_signal(
                        credits.at[stream], 1, device_id=(ring_meta[base + 1],), device_id_type=pl.DeviceIdType.MESH
                    )
                    state[1 + count + stream] = jnp.where(step == members - 1, 2, 1)

            @pl.when(state[1 + count + stream] == 1)
            def forward(*, step=step, stream=stream, rows=rows, cols=cols, base=base):
                available = (step < buffers) | (pl.semaphore_read(credits.at[stream]) >= 1)

                @pl.when(available)
                def send():
                    @pl.when(step >= buffers)
                    def acquire():
                        pl.semaphore_wait(credits.at[stream], 1)

                    remote(stream, rows, cols, (ring_meta[base],), step & 1).start()
                    state[1 + stream] = step + 1
                    state[1 + count + stream] = 0

            @pl.when(state[1 + count + stream] == 2)
            def finish(*, stream=stream):
                @pl.when(pl.semaphore_read(credits.at[stream]) >= buffers)
                def release():
                    pl.semaphore_wait(credits.at[stream], buffers)
                    state[1 + count + stream] = 3
                    state[0] = state[0] - 1

    if drain:

        def pending(i):
            return (state[0] != 1) | (i < polls)

        def iterate(i):
            sweep()
            if idle is not None:
                idle(i)
            return i + 1

        jax.lax.while_loop(pending, iterate, jnp.int32(0))
        if store is None and payload.dtype != o_ref.dtype:
            def staged(stage):
                stage[...] = payload[...].astype(o_ref.dtype)
                output = pltpu.make_async_copy(stage, o_ref, store_sem)
                output.start()
                output.wait()

            pl.run_scoped(staged, pltpu.VMEM(payload.shape, o_ref.dtype))
        elif store is None:
            output = pltpu.make_async_copy(payload, o_ref, store_sem)
            output.start()
            output.wait()
        else:
            store()
    else:

        @pl.when(state[0] != 1)
        def progress():
            # Alternate two six-stream groups only for long expert loops.
            for group in range(2):

                @pl.when(((poll_round & 1) == group) | ~sparse_poll)
                def selected(*, group=group):
                    sweep(group)


def _epilogue(control, reduced, shared, norm_weight, up_weight, prefix, output):
    """Normalize routed output and project up with three weight/prefix banks.

    Reduced FP32 rows remain in VMEM. Preserve the BF16 boundaries after
    normalization, after latent-up, and after adding the shared expert.
    """
    rows, width = reduced.shape
    family = control[1]
    norm_weight = norm_weight.at[family, :, :width]
    up_weight = up_weight.at[family]
    valid = _stripe_validity(rows, control[0], jax.lax.axis_index("k3_sp"))
    vmem, dma = pltpu.VMEM, pltpu.SemaphoreType.DMA

    def body(s):
        copy = pltpu.make_async_copy(norm_weight, s["norm"], s["norm_sem"])
        copy.start()
        copy.wait()
        panels = _floordiv_pow2(7168, 512)

        def weight_copy(panel):
            return pltpu.make_async_copy(
                up_weight.at[:, pl.ds(panel * 512, 512)],
                s["weights"][panel % 3],
                s["weight_sems"][panel % 3],
            )

        def prefix_copy(panel):
            return pltpu.make_async_copy(
                prefix.at[:, pl.ds(panel * 512, 512)],
                s["tiles"][panel % 3],
                s["prefix_sems"][panel % 3],
            )

        def output_copy(panel):
            return pltpu.make_async_copy(
                s["tiles"][panel % 3],
                output.at[:, pl.ds(panel * 512, 512)],
                s["output_sems"][panel % 3],
            )

        # Hide the first weight/residual loads behind the RMS reduction.
        for panel in (0, 1):
            weight_copy(panel).start()
            prefix_copy(panel).start()
        routed = reduced[...]
        mean = jnp.sum(routed * routed, axis=1, keepdims=True) / width
        inverse = jax.lax.rsqrt(mean + 1e-5)
        s["normalized"][...] = ((routed * inverse) * s["norm"][...]).astype(
            jnp.bfloat16
        )
        for panel in range(panels):
            bank = panel % 3
            weight_copy(panel).wait()
            prefix_copy(panel).wait()
            if panel + 2 < panels:
                if panel >= 1:
                    output_copy(panel - 1).wait()
                weight_copy(panel + 2).start()
                prefix_copy(panel + 2).start()
            product = jnp.matmul(
                s["normalized"][...],
                s["weights"][bank][...],
                preferred_element_type=jnp.float32,
            ).astype(jnp.bfloat16)
            value = product + shared[:, pl.ds(panel * 512, 512)]
            value = jnp.where(valid, value, 0)
            s["tiles"][bank][...] = s["tiles"][bank][...] + value
            output_copy(panel).start()
        for panel in range(panels - 3, panels):
            output_copy(panel).wait()

    pl.run_scoped(
        body,
        dict(
            norm=vmem((1, width), jnp.float32),
            norm_sem=dma,
            normalized=vmem((rows, width), jnp.bfloat16),
            weights=tuple(vmem((width, 512), jnp.bfloat16) for _ in range(3)),
            tiles=tuple(vmem((rows, 512), jnp.bfloat16) for _ in range(3)),
            weight_sems=(dma, dma, dma),
            prefix_sems=(dma, dma, dma),
            output_sems=(dma, dma, dma),
        ),
    )


def _epilogue_tp2(control, reduced, shared, norm_weight, up_weight, prefix, output, ready):
    """``_epilogue`` with latent-up's columns split over the chip
    (``KernelConfig.moe_latent_tp2``): ``up_weight`` holds this core's 3584
    columns. Both cores' normalized rows cross the chip; each core multiplies
    them by its columns, finishes its own rows' panels and sends the
    partner's BF16 products over, then finishes the partner's columns of its
    rows from the products it receives. Every element is the same whole-K
    product with the same roundings and additions. ``ready``: a semaphore that
    outlives this scope, signalled by the partner once its scratch is live.
    """
    rows, width = reduced.shape
    rank = jax.lax.axis_index("k3_sp")
    parity, peer = _mod_pow2(rank, 2), rank ^ 1
    family = control[1]
    norm_weight = norm_weight.at[family, :, :width]
    up_weight = up_weight.at[family]
    columns = up_weight.shape[-1]
    own_panels = _floordiv_pow2(columns, 512)
    panels = 2 * own_panels
    valid = _stripe_validity(rows, control[0], rank)
    vmem, dma = pltpu.VMEM, pltpu.SemaphoreType.DMA

    def column(panel):
        # Our columns first, then the partner's.
        side = parity if panel < own_panels else 1 - parity
        return side * columns + (panel % own_panels) * 512

    def body(s):
        pl.semaphore_signal(ready, 1, device_id=peer, device_id_type=pl.DeviceIdType.LOGICAL)
        copy = pltpu.make_async_copy(norm_weight, s["norm"], s["norm_sem"])
        copy.start()
        copy.wait()

        def weight_copy(panel):
            return pltpu.make_async_copy(
                up_weight.at[:, pl.ds(panel * 512, 512)], s["weights"][panel % 3], s["weight_sems"][panel % 3])

        def prefix_copy(panel):
            return pltpu.make_async_copy(
                prefix.at[:, pl.ds(column(panel), 512)], s["tiles"][panel % 3], s["prefix_sems"][panel % 3])

        def shared_copy(panel):
            return pltpu.make_async_copy(
                shared.at[:, pl.ds(column(panel), 512)], s["shared"][panel % 3], s["shared_sems"][panel % 3])

        def output_copy(panel):
            return pltpu.make_async_copy(
                s["tiles"][panel % 3], output.at[:, pl.ds(column(panel), 512)], s["output_sems"][panel % 3])

        def handoff(panel):
            return pltpu.make_async_remote_copy(
                s["products"][panel % 2].at[pl.ds((1 - parity) * rows, rows)],
                s["incoming"].at[:, pl.ds(panel * 512, 512)], s["product_send"], s["product_recv"],
                device_id=peer, device_id_type=pl.DeviceIdType.LOGICAL)

        for panel in (0, 1):
            weight_copy(panel).start()
            prefix_copy(panel).start()
            shared_copy(panel).start()
        routed = reduced[...]
        mean = jnp.sum(routed * routed, axis=1, keepdims=True) / width
        inverse = jax.lax.rsqrt(mean + 1e-5)
        own = s["normalized"].at[pl.ds(pl.multiple_of(parity * rows, rows), rows)]
        own[...] = ((routed * inverse) * s["norm"][...]).astype(jnp.bfloat16)
        # The partner's scratch is live once it signalled; then swap normalized rows.
        pl.semaphore_wait(ready, 1)
        normalized = pltpu.make_async_remote_copy(
            own, own, s["norm_send"], s["norm_recv"], device_id=peer, device_id_type=pl.DeviceIdType.LOGICAL)
        normalized.start()
        normalized.wait_send()
        normalized.wait_recv()
        for panel in range(panels):
            bank = panel % 3
            if panel < own_panels:
                weight_copy(panel).wait()
            prefix_copy(panel).wait()
            shared_copy(panel).wait()
            if panel + 2 < panels:
                if panel >= 1:
                    output_copy(panel - 1).wait()
                if panel + 2 < own_panels:
                    weight_copy(panel + 2).start()
                prefix_copy(panel + 2).start()
                shared_copy(panel + 2).start()
            if panel < own_panels:
                if panel >= 2:
                    handoff(panel - 2).wait_send()
                products = s["products"][panel % 2]
                products[...] = jnp.matmul(
                    s["normalized"][...], s["weights"][bank][...], preferred_element_type=jnp.float32
                ).astype(jnp.bfloat16)
                handoff(panel).start()
                product = products[pl.ds(pl.multiple_of(parity * rows, rows), rows)]
            else:
                if panel == own_panels:
                    for sent in range(max(0, own_panels - 2), own_panels):
                        handoff(sent).wait_send()
                    for received in range(own_panels):
                        handoff(received).wait_recv()
                product = s["incoming"][:, pl.ds((panel - own_panels) * 512, 512)]
            value = product + s["shared"][bank][...]
            value = jnp.where(valid, value, 0)
            s["tiles"][bank][...] = s["tiles"][bank][...] + value
            output_copy(panel).start()
        for panel in range(panels - 3, panels):
            output_copy(panel).wait()

    pl.run_scoped(
        body,
        dict(
            norm=vmem((1, width), jnp.float32),
            norm_sem=dma,
            normalized=vmem((2 * rows, width), jnp.bfloat16),
            norm_send=dma,
            norm_recv=dma,
            weights=tuple(vmem((width, 512), jnp.bfloat16) for _ in range(3)),
            products=tuple(vmem((2 * rows, 512), jnp.bfloat16) for _ in range(2)),
            incoming=vmem((rows, columns), jnp.bfloat16),
            product_send=dma,
            product_recv=dma,
            tiles=tuple(vmem((rows, 512), jnp.bfloat16) for _ in range(3)),
            shared=tuple(vmem((rows, 512), jnp.bfloat16) for _ in range(3)),
            weight_sems=(dma, dma, dma),
            prefix_sems=(dma, dma, dma),
            shared_sems=(dma, dma, dma),
            output_sems=(dma, dma, dma),
        ),
    )


class _FlatMetadata:
    """Scalar expert-row access to the 2D SMEM layout used by metadata DMA.

    Keeping DMA source and destination two-dimensional avoids an unsupported
    1D VMEM memref reshape. Only scalar reads are needed by expert pipelines.
    """

    def __init__(self, ref):
        # Both views remain 2D; scalar consumers use one contiguous index.
        self.ref = ref.reshape(1, ref.shape[0] * ref.shape[1])

    def __getitem__(self, index):
        return self.ref[0, index]


def _layer_kernel(
    tables,
    control,
    hidden,
    router,
    bias,
    latent_down,
    shared_gu,
    shared_down,
    expert_gu,
    gu_scales,
    expert_down,
    down_scales,
    norm,
    latent_up,
    prefix,
    output,
    latent,
    middle,
    fallback_ids=None,
    fallback_probs=None,
    fallback_counts=None,
    fallback_shared=None,
    maximum=None,
    experts=EP16,
    slots=None,
):
    """One launch owns all compute, metadata and communication on the fast path.

    Large projection scratch has a shorter lifetime than expert scratch. Only
    shared output and the scalar routing metadata survive that boundary. At 8K
    all ranks take the same overflow branch; no routes are dropped to fit SMEM.
    """
    rows = hidden.shape[0]
    tokens = rows * 32
    capacity = tokens * 16 if tokens < 8192 else 32768
    routes = pl.ds(0, _floordiv_pow2(capacity, 128))
    # The aggregate's EP8 layout at 8K: the remaining down columns' folds read
    # their routing weights from a VMEM copy, past a remaining-column row tile
    # of slack after the last route, and every step polls the ring.
    aggregate_8k = tokens == 8192 and experts == EP8
    route_rows = routes.size + (pl.cdiv(REMAINING_TILE_M_8K, 128) if aggregate_8k else 0)
    shape = (_floordiv_pow2(tokens, 8), 128)
    vmem, smem, dma = pltpu.VMEM, pltpu.SMEM, pltpu.SemaphoreType.DMA

    def body(s):
        s["offset"][0] = 0
        # Dense projections retain global family indices. Resident expert banks
        # correspond to first/group/final programs with 3/8/1 MoE families.
        family = k.expert_family_slot(expert_gu.shape[0], control[1])
        s["family"][0] = family

        def count_copy():
            return pltpu.make_async_copy(s["counts_v"], s["counts"], s["count_sem"])

        def maximum_copy():
            return pltpu.make_async_copy(maximum, s["maximum"], s["max_sem"])

        def counts_ready():
            count_copy().start()
            if tokens == 8192:
                maximum_copy().start()

        def probability_copy(probs_v):
            return pltpu.make_async_copy(
                probs_v.at[routes],
                s["probs"].at[routes],
                s["prob_sem"],
            )

        def prepare(ids_v, probs_v):
            indices = pltpu.make_async_copy(
                ids_v.at[routes], s["ids"].at[routes], s["index_sem"])
            def metadata_ready():
                indices.start()
                probability_copy(probs_v).start()
            _prologue(
                tables,
                control,
                hidden,
                router,
                bias,
                latent_down,
                shared_gu,
                shared_down,
                s["shared"],
                latent,
                ids_v,
                probs_v,
                s["counts_v"],
                maximum,
                counts_ready=counts_ready,
                metadata_ready=metadata_ready,
                experts=experts,
                own_probs=s["own_probs"],
            )
            count_copy().wait()
            if tokens == 8192:
                maximum_copy().wait()
            if tokens != 8192:
                metadata_ready()
            if tokens == 8192:

                @pl.when(s["maximum"][0] > capacity)
                def export_overflow():
                    for source, dest in (
                        (ids_v, fallback_ids),
                        (probs_v, fallback_probs),
                        (s["counts_v"], fallback_counts),
                        (s["shared"], fallback_shared),
                    ):
                        copy = pltpu.make_async_copy(source, dest, s["export_sem"])
                        copy.start()
                        copy.wait()

            indices.wait()
            if tokens == 8192:
                probability_copy(probs_v).wait()
                if aggregate_8k:
                    rows_copy = pltpu.make_async_copy(probs_v.at[routes], s["probs_rows"].at[routes], s["prob_sem"])
                    rows_copy.start()
                    rows_copy.wait()

        if tokens == 8192:
            # The compact path completes both metadata DMAs before expert work.
            # Reclaim the full probability array (512 KiB) for expert scratch.
            pl.run_scoped(prepare, vmem(shape, jnp.int32), vmem(shape, jnp.float32))
        else:
            pl.run_scoped(
                lambda ids: prepare(ids, s["probs_v"]), vmem(shape, jnp.int32)
            )

        def probabilities_ready():
            if tokens < 8192:
                probability_copy(s["probs_v"]).wait()

        def fast():
            c3 = None if slots is None else dict(slots=slots, recv=s["c3_recv"], probs=s["own_probs"])
            routed = (
                functools.partial(_column_experts, pair_ready=s["pair_ready"], c3=c3)
                if k._config().moe_b3
                else functools.partial(_routed_experts, experts=experts)
            )
            routed(
                latent,
                expert_gu,
                gu_scales,
                expert_down,
                down_scales,
                s["counts"],
                _FlatMetadata(s["ids"]),
                _FlatMetadata(s["probs"]),
                tables,
                s["family"],
                s["offset"],
                middle,
                s["reduced"],
                tokens=tokens,
                probabilities_ready=probabilities_ready,
                **(dict(probability_rows=s["probs_rows"], route_slack=REMAINING_TILE_M_8K, ring_poll_stride=1)
                   if aggregate_8k else {}),
            )
            if k._config().moe_latent_tp2:
                _epilogue_tp2(control, s["reduced"], s["shared"], norm, latent_up, prefix, output, s["ready"])
            else:
                _epilogue(
                    control, s["reduced"], s["shared"], norm, latent_up, prefix, output
                )

        if tokens < 8192:
            fast()
        else:

            @pl.when(s["maximum"][0] <= capacity)
            def compact():
                fast()

    pl.run_scoped(
        body,
        dict(
            shared=vmem((rows, 7168), jnp.bfloat16),
            reduced=vmem((rows, 3584), jnp.float32),
            probs_v=vmem(shape, jnp.float32) if tokens < 8192 else None,
            counts_v=vmem((experts.local,), jnp.int32),
            counts=smem((experts.local,), jnp.int32),
            maximum=smem((1,), jnp.int32) if tokens == 8192 else None,
            ids=smem((route_rows, 128), jnp.int32),
            probs=smem((route_rows, 128), jnp.float32),
            probs_rows=vmem((route_rows, 128), jnp.float32) if aggregate_8k else None,
            family=smem((1,), jnp.int32),
            offset=smem((1,), jnp.int32),
            ready=pltpu.SemaphoreType.REGULAR if k._config().moe_latent_tp2 else None,
            pair_ready=pltpu.SemaphoreType.REGULAR if k._config().moe_b3 else None,
            own_probs=vmem((rows, 16), jnp.float32) if slots is not None else None,
            c3_recv=dma if slots is not None else None,
            count_sem=dma,
            max_sem=dma if tokens == 8192 else None,
            index_sem=dma,
            prob_sem=dma,
            export_sem=dma,
        ),
    )


def make_indexed_moe_sp_ring(mesh, *, seq_len=8192):
    """Build the fused EP16/TP2 (EP8/TP4: ``prefill_expert_parallel`` 8)
    prefill MoE for a supported serving window.

    Inputs follow the prefill layer interface: rank-sharded normalized hidden
    states, residual prefix, resident weight families, valid length and family
    index. All fast-path operations execute in one Pallas kernel. Rare 8K route
    overflow uses the uncapped production expert path with the same metadata.
    """
    if seq_len not in (512, 1024, 2048, 4096, 8192):
        raise ValueError(
            "Fused prefill MoE supports 512, 1024, 2048, 4096 and 8192 token windows"
        )
    if mesh.size != 32 or tuple(mesh.axis_names) != ("k3_sp",):
        raise ValueError("Fused prefill MoE requires a flat 32-rank k3_sp mesh")
    from .layer import routed_experts_prepared

    experts = experts_for(k._config().prefill_expert_parallel)
    rows = _floordiv_pow2(seq_len, 32)
    tables = k.ring_tables(list(mesh.devices.flat), tuple(range(32)))
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    shape = (_floordiv_pow2(seq_len, 8), 128)
    bf16 = jnp.bfloat16
    # C3 combines the windows up to moe_c3_window tokens (below 8192); the others keep B3's rings.
    b3, c3 = k._config().moe_b3, k._config().moe_c3 and seq_len <= min(k._config().moe_c3_window, 4096)
    capacity = seq_len * 16 if seq_len < 8192 else 32768
    workspace_shapes = [
        ((rows, 7168), bf16),
        ((seq_len, 2, 1792), bf16),
        # B3: both halves of the intermediate, for the routes the fast path holds.
        ((capacity, 2 * experts.middle) if b3 else (seq_len * 16, experts.middle), bf16),
    ]
    output_specs = [hbm] * 3
    if seq_len == 8192:
        # Only 8K can overflow compact SMEM routing capacity. At <=4K every
        # route fits, so omit the unused overflow outputs and maximum DMA.
        workspace_shapes += [
            (shape, jnp.int32),
            (shape, jnp.float32),
            ((experts.local,), jnp.int32),
            ((rows, 7168), bf16),
            ((1,), jnp.int32),
        ]
        output_specs += [hbm] * 4 + [pl.BlockSpec()]
    # EP16 traces the same kernel as before the layout was a parameter.
    body = _layer_kernel if experts == EP16 else functools.partial(_layer_kernel, experts=experts)
    if c3:
        # C3's slots [rows * 16, 2, 14, 128] (a token's 16 routes' two column halves) come last.
        workspace_shapes.append(((rows * 16, 2, 14, 128), bf16))
        output_specs.append(hbm)

        def body(*refs):
            return _layer_kernel(*refs[:-1], slots=refs[-1])
    kernel = pl.pallas_call(
        body,
        out_shape=tuple(jax.ShapeDtypeStruct(s, d) for s, d in workspace_shapes),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=(hbm,) * 13,
            out_specs=tuple(output_specs),
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=0,
            vmem_limit_bytes=64 * 1024**2,
            disable_bounds_checks=True,
            shape_invariant_numerics=False,
        ),
        name=f"fused_moe_pallas_{seq_len}",
    )

    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(P("k3_sp"), P("k3_sp"), P("k3_sp"), P(), P()),
        out_specs=P("k3_sp"),
        check_vma=False,
    )
    def local(hidden, prefix, families, length, slot):
        w = {name: value[0] for name, value in families.items()}
        control = jnp.concatenate((length.reshape(1), slot.reshape(1)))
        outputs = kernel(
            jnp.asarray(tables),
            control,
            hidden[0],
            w["router"],
            w["router_bias"],
            w["latent_down"],
            w["shared_gu"],
            w["shared_down"],
            w["expert_gu"],
            w["expert_gus"],
            w["expert_down"],
            w["expert_ds"],
            w["latent_norm"],
            w["latent_up"],
            prefix[0],
        )
        if seq_len < 8192:
            return outputs[0][None]
        final, latent, _, ids, probs, counts, shared, maximum = outputs

        def overflow():
            if b3:
                reduced = _column_overflow(
                    latent, ids, probs, counts, slot, w, tables, tokens=seq_len)
            else:
                reduced = routed_experts_prepared(
                    latent,
                    ids.reshape(-1),
                    probs.reshape(-1),
                    counts,
                    w["expert_gu"],
                    w["expert_gus"],
                    w["expert_down"],
                    w["expert_ds"],
                    reduce_tables=tables,
                    expert_layer=slot,
                    global_route_max=maximum[0],
                )
            selected = {name: w[name][slot[0]] for name in ("latent_norm", "latent_up")}
            if k._config().moe_latent_tp2:
                return _tail_tp2(reduced, shared, prefix[0], length, selected)
            return k._moe_sp_tail(
                reduced,
                shared,
                prefix[0],
                length,
                selected,
                axis_name="k3_sp",
                eps=1e-5,
                shared_reduced=True,
            )

        return jax.lax.cond(maximum[0] <= 32768, lambda: final, overflow)[None]

    return jax.jit(local)


def _tail_tp2(reduced, shared, prefix_local, length, weights, eps=1e-5):
    """``prefill_megakernel._moe_sp_tail`` (reduced shared rows) with
    ``latent_up`` holding this core's half of the columns
    (``KernelConfig.moe_latent_tp2``): the normalized rows cross the chip, each
    core projects both cores' rows by its columns, and the partner's products
    cross back; the same products, roundings and additions."""
    rank = jax.lax.axis_index("k3_sp")
    pairs = [(r, r ^ 1) for r in range(32)]
    local_tokens = prefix_local.shape[0]
    valid_rows = k.sp_token_index(rank, jnp.arange(local_tokens), k.window_stripe(local_tokens), 32) < length.reshape(())
    routed = reduced.astype(jnp.float32)
    routed *= jax.lax.rsqrt(jnp.mean(routed * routed, axis=1, keepdims=True) + eps)
    normalized = (routed * weights["latent_norm"][:, :3584]).astype(jnp.bfloat16)
    mine = normalized @ weights["latent_up"]
    theirs = jax.lax.ppermute(jax.lax.ppermute(normalized, "k3_sp", pairs) @ weights["latent_up"], "k3_sp", pairs)
    up = jnp.where(_mod_pow2(rank, 2) == 0, jnp.concatenate((mine, theirs), axis=1),
                   jnp.concatenate((theirs, mine), axis=1))
    output = (up + shared).astype(jnp.bfloat16)
    output = jnp.where(valid_rows[:, None], output, 0)
    return (prefix_local + output).astype(jnp.bfloat16)


def routed_experts_columns(latent, ids, probs, counts, layer, expert_gu, expert_gus, expert_down, expert_ds,
                           tables, *, tokens, capacity=32768, collective_id=46):
    """``_column_experts`` (B3) as its own call, inside a ``shard_map``, like
    ``routed_experts_ring``: this core's experts over the window's latent rows
    ``[tokens, 3584]`` for ``ids``/``probs`` (``[capacity / 128, 128]``,
    expert-major) and ``counts``; returns this core's rows' FP32 sums
    ``[tokens / 32, 3584]``."""
    local_rows = tokens // tables.shape[-1]
    shape = (capacity // 128, 128)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)

    def kernel(tables_ref, counts_ref, layer_ref, latent_ref, ids_ref, probs_ref, gu, gus, down, ds, out_ref,
               middle_ref, ids_smem, probs_smem, offset, sems, reduced, pair_ready):
        # The partner writes our middle and out: every core enters first.
        _enter_mesh()
        copies = (pltpu.make_async_copy(ids_ref, ids_smem, sems.at[0]),
                  pltpu.make_async_copy(probs_ref, probs_smem, sems.at[1]))
        for copy in copies:
            copy.start()
        for copy in copies:
            copy.wait()
        offset[0] = 0
        # The partner's rows arrive by remote DMA into VMEM, as in the fused layer.
        _column_experts(
            latent_ref, gu, gus, down, ds, counts_ref, _FlatMetadata(ids_smem), _FlatMetadata(probs_smem),
            tables_ref, layer_ref, offset, middle_ref, reduced, tokens=tokens, probabilities_ready=lambda: None,
            pair_ready=pair_ready, capacity=capacity,
        )
        copy = pltpu.make_async_copy(reduced, out_ref, sems.at[0])
        copy.start()
        copy.wait()

    reduced, _ = pl.pallas_call(
        kernel,
        out_shape=(jax.ShapeDtypeStruct((local_rows, 3584), jnp.float32),
                   jax.ShapeDtypeStruct((capacity, 3072), jnp.bfloat16)),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            in_specs=(hbm,) * 7,
            out_specs=(hbm, hbm),
            scratch_shapes=(pltpu.SMEM(shape, jnp.int32), pltpu.SMEM(shape, jnp.float32),
                            pltpu.SMEM((1,), jnp.int32), pltpu.SemaphoreType.DMA((2,)),
                            pltpu.VMEM((local_rows, 3584), jnp.float32), pltpu.SemaphoreType.REGULAR),
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id,
            vmem_limit_bytes=64 * 1024**2,
            disable_bounds_checks=True,
            shape_invariant_numerics=False,
        ),
        name=f"fused_moe_columns_{tokens}",
    )(jnp.asarray(tables, jnp.int32), counts, layer, latent.reshape(tokens, 2, 1792), ids, probs,
      expert_gu, expert_gus, expert_down, expert_ds)
    return reduced


def _column_overflow(latent, ids, probs, counts, slot, w, tables, *, tokens, capacity=32768):
    """B3's route overflow (an EP group above ``capacity`` routes): the
    group's expert-major routes in passes of ``routed_experts_columns``, each
    a run of whole experts that starts in its ``capacity - tokens`` stride
    (an expert holds at most ``tokens`` routes, so a pass holds at most
    ``capacity``), every core running the busiest core's pass count; the
    passes' FP32 sums add in FP32."""
    stride = capacity - tokens
    ids, probs = ids.reshape(-1), probs.reshape(-1)
    starts = jnp.cumsum(counts) - counts
    chunk = starts // stride
    passes = jax.lax.pmax(jnp.max(jnp.where(counts > 0, chunk, 0)) + 1, "k3_sp")
    ids = jnp.pad(ids, (0, capacity))
    probs = jnp.pad(probs, (0, capacity))
    layer = k.expert_family_slot(w["expert_gu"].shape[0], slot)

    def one(c, total):
        mine = chunk == c
        begin = jnp.min(jnp.where(mine, starts, ids.shape[0] - capacity))
        reduced = routed_experts_columns(
            latent, jax.lax.dynamic_slice(ids, (begin,), (capacity,)).reshape(-1, 128),
            jax.lax.dynamic_slice(probs, (begin,), (capacity,)).reshape(-1, 128), jnp.where(mine, counts, 0), layer,
            w["expert_gu"], w["expert_gus"], w["expert_down"], w["expert_ds"], tables, tokens=tokens,
            capacity=capacity)
        return total + reduced

    return jax.lax.fori_loop(0, passes, one, jnp.zeros((tokens // 32, 3584), jnp.float32))


def _shared_tiles(lhs, weights, fuse_act=None):
    """The tiles the one-group ``k.gmm_v2`` call of ``k._shared_gmm`` picks for
    these operands: the kernels below repeat its MXU dots exactly, since the
    compiler's split of a dot's K passes over the two MXUs (and so the
    rounding) follows the dot's shape."""
    rhs = jax.ShapeDtypeStruct((1, *weights.shape[-2:]), weights.dtype)
    cfgs = k.make_gmm_configs(
        lhs, rhs, None, jax.ShapeDtypeStruct((1,), jnp.int32), jax.ShapeDtypeStruct((1,), jnp.int32),
        tile_info=k.calculate_tiling, vmem_limit_bytes=k.gmm_v2_default_vmem_limit(),
        out_dtype=None, acc_dtype=None, fuse_act=fuse_act)
    return cfgs.tiles


_TOP16_SWEEPS = 17  # select_top16's sweeps per 128-row tile: one per pick and a first


def latent_down_packed(hidden_local, latent_down, layer, raw, bias, rank, length, *, ranks, width=3584):
    """``k.gmm_v2(hidden_local, latent_down[:, None], [rows],
    rhs_layer=layer)[:, :width]`` in latent_all_gather_shared's packed
    ``[rows, 2, width / 2]`` layout, so the latent needs no slice or relayout
    in XLA, and ``select_top16(raw, bias)`` (``raw``: the router's sigmoid
    ``[rows, 896]``): returns the latent and the top-16 IDs and weights in
    latent_all_gather_shared's ``[rows 16 / 128, 128]`` route layout, the
    weights zero on rows whose window token (``k.sp_token_index`` on rank
    ``rank`` of ``ranks``, ``[1]``) is at or past ``length`` (``[1]``).
    ``latent_down``: the resident ``[L, 7168, N]`` family.

    Each (column tile, row tile) unit repeats gmm_v2's tile dots exactly
    (see _shared_tiles), over its valid rows rounded up to whole
    ``bucket_base`` rows, and writes its 256-column products into their half;
    the columns from ``width`` on, which the slice dropped, are not computed.
    The selection's sweeps (select_top16's, 128 rows at a time) run between
    a unit's dots, in their basic block, so their vector work shares the
    MXU-bound body."""
    rows, hidden = hidden_local.shape
    half_width = width // 2
    tiles = _shared_tiles(hidden_local, latent_down)
    tm, tn = tiles.tile_m, tiles.tile_n
    chunk = pltpu.get_tpu_info().mxu_column_size
    columns, row_tiles = pl.cdiv(latent_down.shape[-1], tn), pl.cdiv(rows, tm)
    # A second-half column's tile comes after its first-half partner's.
    if (tiles.tile_k != hidden or latent_down.shape[-1] % tn or tn % chunk or half_width % chunk
            or tn > half_width or width > latent_down.shape[-1]):
        raise ValueError("the packed latent takes full-K gmm_v2 tiles of whole MXU chunks")
    valid = [min(tm, rows - t * tm) for t in range(row_tiles)]
    buckets = [pl.cdiv(v, tiles.bucket_base) * tiles.bucket_base for v in valid]
    kept = [len(range(c * tn, min((c + 1) * tn, width), chunk)) for c in range(columns)]  # 256-column dots
    sublane = k._get_lhs_sublane_size(hidden_local.dtype, rows)
    units = columns * row_tiles
    experts = raw.shape[1]
    route_tiles = pl.cdiv(rows, 128)
    route_valid = [min(128, rows - p * 128) for p in range(route_tiles)]
    # Column tile c's units run sweeps[c] sweeps each, in proportion to the
    # 256-column dots they keep; ``begins[c]``: the first unit's first sweep.
    sweeps = [pl.cdiv(route_tiles * _TOP16_SWEEPS * n, row_tiles * sum(kept)) for n in kept]
    begins = [row_tiles * sum(sweeps[:c]) for c in range(columns)]
    if max(sweeps) > _TOP16_SWEEPS:
        raise ValueError("a unit's sweeps must touch at most two 128-row tiles")
    if experts % SELECT_CHUNK or bias.shape != (1, experts):
        raise ValueError("the top-16 select takes whole SELECT_CHUNK expert rows and a [1, experts] bias")
    tokens_per_row = 128 // 16  # tokens per row of the route layout
    if rows % tokens_per_row:
        raise ValueError("the route layout takes whole rows of tokens")
    stripe = k.window_stripe(rows)
    vmem, dma = pltpu.VMEM, pltpu.SemaphoreType.DMA

    def kernel(layer_ref, rank_ref, length_ref, x, weights_hbm, raw_hbm, bias_ref, out, ids_out, probs_out, lhs, weights,
               lower, packed, lhs_sems, weight_sems, out_sems, raw_v, values_t, remaining_t, winners, picks,
               picked, renormed, route_ids, raw_sems, experts_t):
        weights_hbm = weights_hbm.at[layer_ref[0]]
        slots = lax.broadcasted_iota(jnp.int32, (16, 128), 0)
        # Loaded, not recomputed: a sweep's ID compares then cost no vector adds.
        experts_t[...] = lax.broadcasted_iota(jnp.int32, experts_t.shape, 0)

        def by_route_tile(p, use):
            """``use(rows)`` for 128-row tile ``p`` of ``rows`` valid rows."""
            if route_valid[-1] == 128:
                use(128)
            else:
                pl.when(p < route_tiles - 1)(lambda: use(128))
                pl.when(p == route_tiles - 1)(lambda: use(route_valid[-1]))

        def raw_copy(p, size):
            tile = pl.ds(p * 128, size)
            return pltpu.make_async_copy(raw_hbm.at[tile], raw_v.at[tile], raw_sems.at[p])

        def start_route_tile(p):
            """select_top16's set-up of tile ``p`` into ring slot ``p % 2``
            (rows past the last are unset and dropped at the end)."""
            by_route_tile(p, lambda size: raw_copy(p, size).wait())
            q = p % 2
            values = raw_v[pl.ds(pl.multiple_of(p * 128, 128), 128), :]
            values_t[q] = values.T
            remaining_t[q] = (values + bias_ref[...]).T
            winners[q] = jnp.full((8, 128), -1, jnp.int32)  # no expert: the first sweep drops none
            picks[q] = jnp.zeros((16, 128), jnp.int32)
            picked[q] = jnp.zeros((16, 128), jnp.float32)

        def sweep(s):
            """Sweep ``s % 17`` of tile ``s // 17``: record the previous
            winner and its weight, find the next. Sweeps past the last tile
            run on the spare slot 2, whose stale contents nothing reads."""
            p, step = s // _TOP16_SWEEPS, s % _TOP16_SWEEPS
            q = jnp.where(p < route_tiles, p % 2, 2)
            winner = winners[q, pl.ds(0, 1), :]
            following, weight = top16_sweep(values_t.at[q], remaining_t.at[q],
                                            lambda c: experts_t[pl.ds(c * SELECT_CHUNK, SELECT_CHUNK), :], winner)
            hit = slots == step - 1
            picks[q] = jnp.where(hit, winner, picks[q])
            picked[q] = jnp.where(hit, weight, picked[q])
            winners[q] = jnp.broadcast_to(following, (8, 128))

        def finish_route_tile(p):
            q = p % 2
            renormed[...] = picked[q].T
            renormalize_top16(renormed)
            local = p * 128 + lax.broadcasted_iota(jnp.int32, renormed.shape, 0)
            token = k.sp_token_index(rank_ref[0], local, stripe, ranks)
            renormed[...] = jnp.where(token < length_ref[0], renormed[...], 0)
            route_ids[...] = picks[q].T

            def store(size):
                # Route-layout row r holds tokens 8r..8r+7, token 8r+j in lanes 16j..16j+15.
                out_rows = pl.ds(pl.multiple_of(p * 16, 16), size // tokens_per_row)
                for j in range(tokens_per_row):
                    tokens, lanes = pl.ds(j, size // tokens_per_row, stride=tokens_per_row), pl.ds(16 * j, 16)
                    ids_out[out_rows, lanes] = route_ids[tokens, :]
                    probs_out[out_rows, lanes] = renormed[tokens, :]
            by_route_tile(p, store)

        def route_tiles_in(first, end):
            """``((starts, p), (ends, p'))``: whether the first sweep of 128-row
            tile ``p`` and the last of ``p'`` fall in sweeps ``[first, end)``."""
            started, finished = pl.cdiv(first, _TOP16_SWEEPS), first // _TOP16_SWEEPS
            starts = jnp.logical_and(started * _TOP16_SWEEPS < end, started < route_tiles)
            ends = jnp.logical_and((finished + 1) * _TOP16_SWEEPS <= end, finished < route_tiles)
            return (starts, started), (ends, finished)

        def by_tile(t, use, values=valid):
            """``use(values[t])`` for row tile ``t``, one case per run of equal values."""
            for begin in range(row_tiles):
                if begin == 0 or values[begin] != values[begin - 1]:
                    stop = begin + 1
                    while stop < row_tiles and values[stop] == values[begin]:
                        stop += 1
                    pl.when(jnp.logical_and(t >= begin, t < stop))(functools.partial(use, values[begin]))

        def lhs_copy(u, size):
            t = u % row_tiles
            return pltpu.make_async_copy(x.at[pl.ds(t * tm, size)], lhs.at[u % 2, pl.ds(0, size)],
                                         lhs_sems.at[u % 2])

        def weight_copy(c):
            size = kept[c] * chunk
            return pltpu.make_async_copy(weights_hbm.at[:, pl.ds(c * tn, size)], weights.at[c % 2, :, pl.ds(0, size)],
                                         weight_sems.at[c % 2])

        def out_copy(t, size):
            return pltpu.make_async_copy(packed.at[pl.ds(t * tm, size)], out.at[pl.ds(t * tm, size)],
                                         out_sems.at[0])

        def products(u, c, bucket, between, before=None):
            """gmm_v2 ``inner_kernel``'s one-K-step tile: its dots in its order,
            rounded, its zero partial added to the first sublane block;
            ``between(j)`` after the j-th dot; ``before(j)`` before it reads its
            weight chunk."""
            x_tile = lhs[u % 2, pl.ds(0, bucket)]
            rhs = weights[c % 2]
            out = []
            for j, start in enumerate(range(0, kept[c] * chunk, chunk)):
                if before is None:
                    chunk_weights = rhs[:, start:start + chunk]
                else:
                    before(j)
                    chunk_weights = weights[c % 2, :, pl.ds(start, chunk)]
                acc = jnp.zeros((bucket, chunk), jnp.float32)
                acc += jnp.matmul(x_tile, chunk_weights, preferred_element_type=jnp.float32)
                between(j)
                product = acc.astype(packed.dtype)
                out.append(jnp.concatenate(
                    (product[:sublane] + jnp.zeros((sublane, chunk), packed.dtype), product[sublane:])))
            return out

        def store(t, c, bucket, fragments):
            """First-half fragments wait in ``lower``; a second-half fragment
            joins its partner as whole packed words (half 0 in the low bits)."""
            rows_t = pl.ds(t * tm, bucket)
            for j, fragment in enumerate(fragments):
                column = c * tn + j * chunk
                if column < half_width:
                    lower[rows_t, pl.ds(column, chunk)] = fragment
                else:
                    offset = pl.ds(column - half_width, chunk)
                    low, high = (lax.bitcast_convert_type(half, jnp.uint16).astype(jnp.uint32)
                                 for half in (lower[rows_t, offset], fragment))
                    words = packed.at[rows_t, :, offset].bitcast(jnp.uint32)
                    words[:, 0, :] = low | (high << 16)

        # Column tile 0's weights land as its first chunk and the rest (on column tile 1's semaphore, idle
        # until that tile's copy starts after the rest lands), so the first unit's first dot waits for one chunk.
        split = kept[0] > 1
        first_chunk = pltpu.make_async_copy(weights_hbm.at[:, pl.ds(0, chunk)], weights.at[0, :, pl.ds(0, chunk)],
                                            weight_sems.at[0])
        rest = pltpu.make_async_copy(weights_hbm.at[:, pl.ds(chunk, (kept[0] - 1) * chunk)],
                                     weights.at[0, :, pl.ds(chunk, (kept[0] - 1) * chunk)], weight_sems.at[1])

        def first_weights(j):
            if j == 0:
                first_chunk.wait()
            elif j == 1:
                rest.wait()
                if columns > 1:
                    weight_copy(1).start()

        by_tile(0, lambda size: lhs_copy(0, size).start())
        if split:
            first_chunk.start()
            rest.start()
        else:
            weight_copy(0).start()
        # Every route tile's scores load now, so no tile's set-up waits on a
        # copy queued behind the weight and row-tile copies of later units.
        for p in range(route_tiles):
            raw_copy(p, route_valid[p]).start()
        # Column tiles unrolled: each body's stores have static destinations,
        # so they share its basic block with the dots.
        for c in range(columns):
            if c or not split:
                weight_copy(c).wait()
                if c + 1 < columns:
                    weight_copy(c + 1).start()

            def unit(t, c=c, before=None):
                u = c * row_tiles + t
                first = begins[c] + t * sweeps[c]
                (starts, started), (ends, finished) = route_tiles_in(first, first + sweeps[c])
                pl.when(starts)(lambda: start_route_tile(started))
                by_tile(t, lambda size: lhs_copy(u, size).wait())

                @pl.when(u + 1 < units)
                def prefetch():
                    by_tile((t + 1) % row_tiles, lambda size: lhs_copy(u + 1, size).start())

                def between(j):
                    for i in range(sweeps[c] * j // kept[c], sweeps[c] * (j + 1) // kept[c]):
                        sweep(first + i)

                by_tile(t, lambda bucket: store(t, c, bucket, products(u, c, bucket, between, before)), buckets)
                pl.when(ends)(lambda: finish_route_tile(finished))
                if c == columns - 1:
                    by_tile(t, lambda size: out_copy(t, size).start())

            if c == 0 and split:  # the first unit waits for its weight chunks, the rest run as before
                unit(jnp.int32(0), before=first_weights)
                pl.loop(1, row_tiles)(unit)
            else:
                pl.loop(0, row_tiles)(unit)
        for t in range(row_tiles):
            out_copy(t, valid[t]).wait()

    itemsize = hidden_local.dtype.itemsize
    scratch_bytes = ((2 * tm * hidden + 2 * hidden * tn + row_tiles * tm * (width + half_width)) * itemsize
                     + ((7 + route_tiles) * 128 * experts + 2 * rows * 16) * 4)
    hbm, vmem_spec = pl.BlockSpec(memory_space=pltpu.HBM), pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        kernel,
        out_shape=(jax.ShapeDtypeStruct((rows, 2, half_width), hidden_local.dtype),
                   jax.ShapeDtypeStruct((rows * 16 // 128, 128), jnp.int32),
                   jax.ShapeDtypeStruct((rows * 16 // 128, 128), jnp.float32)),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            in_specs=(hbm, hbm, hbm, vmem_spec),
            out_specs=(hbm, vmem_spec, vmem_spec),
            scratch_shapes=(
                vmem((2, tm, hidden), hidden_local.dtype),
                vmem((2, hidden, tn), latent_down.dtype),
                vmem((row_tiles * tm, half_width), hidden_local.dtype),
                vmem((row_tiles * tm, 2, half_width), hidden_local.dtype),
                dma((2,)),
                dma((2,)),
                dma((1,)),
                vmem((route_tiles * 128, experts), jnp.float32),
                vmem((3, experts, 128), jnp.float32),
                vmem((3, experts, 128), jnp.float32),
                vmem((3, 8, 128), jnp.int32),
                vmem((3, 16, 128), jnp.int32),
                vmem((3, 16, 128), jnp.float32),
                vmem((128, 16), jnp.float32),
                vmem((128, 16), jnp.int32),
                dma((route_tiles,)),
                vmem((experts, 128), jnp.int32),
            ),
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=min(scratch_bytes + 8 * 1024**2, pltpu.get_tpu_info().vmem_capacity_bytes)),
        name="kimi_prefill_moe_latent_down_packed",
    )(layer, rank, length, hidden_local, latent_down, raw, bias)


def _pair_tile_pieces(rows, tm):
    """The chip pair's ``tm``-row tiles over core 0's then core 1's ``rows``
    rows, as static cases ``(first tile, end tile, pieces)``: each piece
    ``(half, offset, size)`` is ``size`` rows of core ``half``'s rows at
    ``offset`` in the tile."""
    straddle, part = divmod(rows, tm)
    cases = [(0, straddle, ((0, 0, tm),))]
    if part:
        cases.append((straddle, straddle + 1, ((0, 0, part), (1, part, tm - part))))
    cases.append((pl.cdiv(rows, tm), 2 * rows // tm, ((1, 0, tm),)))
    return [case for case in cases if case[0] < case[1]]


# The ring step at which latent_all_gather_shared's chip partners swap the
# regions the ring's last hop would bring (k._all_gather_out_kernel's pair_step):
# past step 0, whose chip link carries the shared gate/up rows.
GATHER_PAIR_STEP = 1

# Row tiles a latent_all_gather_shared gate/up unit takes through each
# column tile's weights: a 128-row unit pushes every weight tile for half
# as many products.
GATE_UP_TILES = 2

# Ring steps before the last at which latent_all_gather_shared builds its
# ``count_tables``, after that step's gate/up units and its count piece (the
# last): the build fills what is left of the step's hop.
COUNT_TABLES_BACK = 2

# Let the LLO scheduler move latent_all_gather_shared's DMA waits (Mosaic flag).
GATHER_RESCHEDULE_DMA_DONES = True


def latent_all_gather_shared(latent, hidden_local, layer, shared_gu, tables, route_ids, route_probs, *,
                             experts, local_experts, capacity, count_tables=None):
    """``k._moe_latent_all_gather(latent, tables, packed=True)`` of the packed
    ``latent`` (``[rows, 2, width / 2]``, latent_down_packed's) with the gate/up
    projection of this core's half of the TP2 shared expert
    (``k._moe_sp_shared_gate_up``) and the window's route exchange and expert
    metadata computed between its ring steps, whose transfers leave the
    MXU idle.

    ``hidden_local``: this core's rows ``[rows, 7168]``; the gate/up runs over
    both cores' rows (``k._moe_sp_pair_rows``), whose chip partner's half
    crosses into this kernel at step 0;
    ``shared_gu``: the resident ``[L, 7168, 2 inner]`` family, at ``layer``
    (``[1]``). The gmm_v2 (column tile, GATE_UP_TILES row tiles) units are spread
    evenly over the first n - 2 ring steps (see ``spread``), each the gmm_v2 inner
    kernel's dots, SiTU and BF16 rounding of its row tiles.
    ``route_ids``/``route_probs``: this rank's top-16 expert IDs and weights
    (zero: no route), ``[rows 16 / 128, 128]`` in (token, slot) order. Step 0
    sorts them and sends them to every rank, the later steps sort the window's
    routes for this rank's ``local_experts`` of the model's ``experts``
    (``_stage_route_tasks``). Returns
    the gathered latent ``[n rows, 2, 1792]``, the shared middle
    ``[2 rows, inner]`` (``k._moe_sp_shared_down``'s input), and this rank's
    expert-major, token-major routes: each route's token and weight
    (``[capacity / 128, 128]``, zero past the last), the routes per local
    expert, and ``[1]`` the most routes any rank's experts take.

    ``count_tables``: ``(shapes, build)`` of int32 tables computed from those
    routes per local expert, or None. ``build(counts, layer, tables, scratch)``
    fills ``tables`` (as ``shapes``) from ``counts`` with a ``[4]`` scratch, all
    SMEM refs, and ``layer`` the scalar layer, at ring step
    ``hops - COUNT_TABLES_BACK``, in what its hop leaves idle; the tables then follow
    the routes in the returned tuple, as a list of HBM arrays."""
    shape = latent.shape
    rows = shape[0]
    n = tables.shape[-1]
    routes = route_ids.size
    run = max(_SORT_WINDOW, 1 << (routes - 1).bit_length())  # a rank's sorted routes, padded
    run_rows = run // 128
    bits = (n * routes - 1).bit_length()
    expert_ranks = n * local_experts // experts
    if route_ids.shape != (routes // 128, 128) or route_probs.shape != route_ids.shape or routes % 1024:
        raise ValueError("the route exchange takes whole [8, 128] blocks of top-16 routes")
    regions = k._regions(rows, shape[-1])
    streams = len(regions)
    if hidden_local.shape[0] != rows:
        raise ValueError("the shared gate/up takes this core's latent rows")
    hidden = hidden_local.shape[1]
    pair = 2 * rows
    chip_rows = jax.ShapeDtypeStruct((pair, hidden), hidden_local.dtype)
    inner = shared_gu.shape[-1] // 2
    tiles = _shared_tiles(chip_rows, shared_gu, k.SHARED_EXPERT_ACT)
    tm, tn = tiles.tile_m, tiles.tile_n
    columns = pl.cdiv(inner, tn)
    last = inner - (columns - 1) * tn
    if tiles.tile_k != hidden or tiles.bucket_base != tm or pair % tm:
        raise ValueError("the shared gate/up must run as one-bucket, full-K gmm_v2 tiles")
    row_tiles = pair // tm
    tiles_per_unit = GATE_UP_TILES if row_tiles % GATE_UP_TILES == 0 else 1
    column_units = row_tiles // tiles_per_unit
    units = columns * column_units
    tile_pieces = _pair_tile_pieces(rows, tm)
    vmem, dma = pltpu.VMEM, pltpu.SemaphoreType.DMA
    hops = n - 1
    # Ring steps whose hop is long enough to hide gate/up units: the last
    # hop crosses only the chip pair (k._all_gather_out_kernel's pair_sems).
    spread = hops - 1
    # Each network stage of _stage_route_tasks merges every window (_merge_plan);
    # window merge_windows, past the routes, takes a unit's idle slots.
    merge_windows = n * run // _SORT_WINDOW
    merge_stages = (n * run).bit_length() - run.bit_length() + 1
    merge_steps, merge_slots, merge_in_units = _merge_plan(merge_stages, spread, units, merge_windows,
                                                            tiles_per_unit * MERGE_SLOTS)
    table_shapes, build_tables = count_tables if count_tables is not None else ((), None)
    # The count pieces run in steps 1 .. count_steps; the count tables build after the last.
    count_steps = hops - (1 if count_tables is None else COUNT_TABLES_BACK)
    if count_steps < 1:
        raise ValueError("the count tables need a ring step after the route exchange")

    sublane = k._get_lhs_sublane_size(chip_rows.dtype, pair)

    def tile_product(lhs, weights, mid):
        """gmm_v2 ``inner_kernel``'s one-K-step tile (no masked rows) into
        ``mid``: its dots, activation and rounding, in its order, and its zero
        partial added to the first sublane block (-0.0 there becomes +0.0)."""
        x = lhs[...]
        rhs = k.interleave_lane(weights[0], weights[1])
        chunk = pltpu.get_tpu_info().mxu_column_size
        products = []
        for start in range(0, rhs.shape[1], chunk):
            acc = jnp.zeros((x.shape[0], min(chunk, rhs.shape[1] - start)), jnp.float32)
            acc += jnp.matmul(x, rhs[:, start:start + chunk], preferred_element_type=jnp.float32)
            products.append(acc)
        mid[...] = k.apply_act_fn(jnp.concatenate(products, axis=1), k.SHARED_EXPERT_ACT).astype(mid.dtype)
        for tile in range(mid.shape[0] // tm):
            mid[pl.ds(tile * tm, sublane)] += jnp.zeros((sublane, tn), mid.dtype)

    def kernel(tables_ref, layer_ref, x, rows_ref, gu, ids_ref, probs_ref, out, middle, tokens_out, weights_out,
               counts_out, busiest_out, theirs, *refs):
        table_outs, refs = refs[:len(table_shapes)], refs[len(table_shapes):]
        (send_sems, recv_sems, own_sem, weights, weight_sems, keys, probabilities, counts, busiest, route_sems,
         pair_sems, hop_sems, *table_refs) = refs
        step = pl.program_id(1)
        gu = gu.at[layer_ref[0]]
        rank = lax.axis_index("k3_sp")
        half = _mod_pow2(rank, 2)
        own = pl.ds(pl.multiple_of(rank * run_rows, run_rows), run_rows)
        loaded = pl.ds(0, routes // 128)
        route_loads = [pltpu.make_async_copy(source, dest.at[own].at[loaded], route_sems.at[i])
                       for i, (source, dest) in enumerate(((ids_ref, keys), (probs_ref, probabilities)))]

        @pl.when(step == 0)
        def load_routes():
            for load in route_loads:
                load.start()

        def route_copy(i, ref, peer):
            """Our sorted routes to the same rows of ``peer``'s ``ref``."""
            return pltpu.make_async_remote_copy(ref.at[own], ref.at[own], route_sems.at[2], route_sems.at[3 + i],
                                                device_id=(peer,), device_id_type=pl.DeviceIdType.MESH)
        # Step s < n - 2 runs units [s U / (n - 2), (s + 1) U / (n - 2)) of
        # the U = columns x row tiles, column-tile major and this core's rows
        # first; the last two steps' hops are too short to hide units (see
        # spread). Column tile c's weights load into slot c % 2 while tile
        # c - 1 runs.
        first = jnp.minimum(step, spread) * units // spread
        end = jnp.minimum(step + 1, spread) * units // spread

        sort = keys.at[:n * run_rows], probabilities.at[:n * run_rows]
        rekey, count_tasks, stages, extract = _stage_route_tasks(
            *sort, counts, busiest, bits=bits, first=rank // expert_ranks * local_experts, local=local_experts,
            experts=experts, run=run, capacity=capacity)
        assert len(stages) == merge_stages
        stage = jnp.minimum(jnp.maximum(step - 1, 0) // merge_steps, merge_stages - 1)
        group, in_units = (functools.reduce(lambda value, s: jnp.where(stage == s, of(s), value),
                                            range(merge_stages), of(0))
                           for of in (lambda s: stages[s][1], lambda s: merge_in_units[s]))
        merging = (step >= 1) & (step < 1 + merge_stages * merge_steps) & in_units
        merge_first, merge_end = _stage_units(stage, merge_steps, units, spread)

        def run_task(task):
            iterations, _, emit = task
            emit(0, iterations)

        def merges(u):
            """Unit u's window merges: windows u - merge_first + slot x the
            stage's units, of each slot."""
            for slot in range(merge_slots):
                ordinal = u - merge_first + slot * (merge_end - merge_first)
                live = merging & (ordinal < merge_windows)
                _sort_window(keys, probabilities, jnp.where(live, ordinal, merge_windows), _merge_passes(group))

        def row_tiles_of(u):
            """Unit u's row tiles, in its rows' order."""
            for i in range(tiles_per_unit):
                t = u % column_units * tiles_per_unit + i + half * pl.cdiv(rows, tm)
                yield i, jnp.where(t >= row_tiles, t - row_tiles, t)

        def by_tile(t, use):
            """``use(pieces)`` for row tile ``t`` (see _pair_tile_pieces)."""
            for begin, stop, parts in tile_pieces:
                pl.when(jnp.logical_and(t >= begin, t < stop))(functools.partial(use, parts))

        def exchange(t, part):
            """Core ``part``'s rows of row tile ``t`` to the same rows of
            the chip partner's ``theirs``."""
            j, offset, size = part
            local = pl.ds(t * tm + offset - j * rows, size)
            return pltpu.make_async_remote_copy(rows_ref.at[local], theirs.at[local], pair_sems.at[0],
                                                pair_sems.at[1 + t], device_id=(rank ^ 1,),
                                                device_id_type=pl.DeviceIdType.MESH)

        def received_rows(t):
            def wait(parts):
                for part in parts:
                    pl.when(half != part[0])(lambda part=part: exchange(t, part).wait_recv())
            by_tile(t, wait)

        def static_pieces():
            for begin, stop, parts in tile_pieces:
                for t in range(begin, stop):
                    for part in parts:
                        yield t, part

        def all_gather():
            k._all_gather_out_kernel(tables_ref, x, out, send_sems, recv_sems, own_sem, hop_sems, regions=regions,
                                     pair_step=GATHER_PAIR_STEP)

        def by_width(c, use):
            """``use(valid)`` for column tile c, of which the first ``valid``
            columns exist (gmm_v2's last tile reads past them and drops their
            products)."""
            pl.when(c < columns - 1)(lambda: use(tn))
            pl.when(c == columns - 1)(lambda: use(last))

        def weight_loads(c, valid):
            slot = _mod_pow2(c, 2)
            return [pltpu.make_async_copy(gu.at[:, pl.ds(half * inner + c * tn, valid)],
                                          weights.at[slot, half, :, pl.ds(0, valid)], weight_sems.at[slot, half])
                    for half in (0, 1)]

        def start_weights(c):
            def start(valid):
                for load in weight_loads(c, valid):
                    load.start()
            by_width(c, start)

        def wait_weights(c):
            def wait(valid):
                for load in weight_loads(c, valid):
                    load.wait()
            by_width(c, wait)

        @pl.when(step == 0)
        def prologue():
            start_weights(0)

        def gate_up(lhs, mid, lhs_sems, mid_sems):
            def lhs_copies(u, act):
                """``act`` on each copy of unit u's row tiles: this core's
                rows from ``rows_ref``, the chip partner's from ``theirs``."""
                slot = _mod_pow2(u - first, 2)

                def use(i, t, parts):
                    for j, offset, size in parts:
                        local = pl.ds(t * tm + offset - j * rows, size)
                        for mine, source in ((half == j, rows_ref), (half != j, theirs)):
                            pl.when(mine)(lambda source=source, local=local, offset=offset, size=size: act(
                                pltpu.make_async_copy(source.at[local], lhs.at[slot, pl.ds(i * tm + offset, size)],
                                                      lhs_sems.at[slot])))
                for i, t in row_tiles_of(u):
                    by_tile(t, functools.partial(use, i, t))

            def start_lhs(u):
                # Column tile 0 reads each partner row first: wait for it.
                @pl.when(u < column_units)
                def received():
                    for _, t in row_tiles_of(u):
                        received_rows(t)
                lhs_copies(u, lambda copy: copy.start())

            def mid_copies(u, valid):
                slot, c = _mod_pow2(u - first, 2), u // column_units
                return [pltpu.make_async_copy(mid.at[slot, pl.ds(i * tm, tm), pl.ds(0, valid)],
                                              middle.at[pl.ds(t * tm, tm), pl.ds(c * tn, valid)], mid_sems.at[slot])
                        for i, t in row_tiles_of(u)]

            def mid_wait(u):
                def wait(valid):
                    for copy in mid_copies(u, valid):
                        copy.wait()
                by_width(u // column_units, wait)

            pl.when(first < end)(lambda: start_lhs(first))
            all_gather()
            # Under the first unit's weight wait, not after step 0's units.
            pl.when(step == 0)(send_routes)
            for s, (crosses, _) in enumerate(stages):

                @pl.when(step == 1 + s * merge_steps)
                def prepare_merges(s=s, crosses=crosses):
                    if s == 0:
                        for _ in range(1, n):
                            for j, ref in enumerate((keys, probabilities)):
                                copy = route_copy(j, ref, rank)
                                copy.wait_send()
                                copy.wait_recv()
                        run_task(rekey)
                    for task in crosses:
                        run_task(task)
                    if not merge_in_units[s]:

                        @pl.loop(0, merge_windows)
                        def merge(ordinal):
                            _sort_window(keys, probabilities, ordinal, _merge_passes(stages[s][1]))

            @pl.loop(first, end)
            def unit(u):
                slot, c = _mod_pow2(u - first, 2), u // column_units
                lhs_copies(u, lambda copy: copy.wait())

                @pl.when(u + 1 < end)
                def prefetch():
                    start_lhs(u + 1)

                @pl.when(u % column_units == 0)
                def column_tile():
                    wait_weights(c)
                    pl.when(c + 1 < columns)(lambda: start_weights(c + 1))

                @pl.when(u - first >= 2)
                def reuse():
                    mid_wait(u - 2)

                merges(u)
                tile_product(lhs.at[slot], weights.at[_mod_pow2(c, 2)], mid.at[slot])
                def store(valid):
                    for copy in mid_copies(u, valid):
                        copy.start()
                by_width(c, store)

            for back in (2, 1):
                pl.when(end - back >= first)(lambda back=back: mid_wait(end - back))

        @pl.when(step == 0)
        def enter_mesh():
            # Step 0 writes every rank's keys, not only the ring neighbours'
            # that the ring's entry barrier meets. It shares the barrier
            # semaphore and runs first, so a ring signal counted here comes
            # from a rank this barrier has released: every rank has entered.
            barrier = pltpu.get_barrier_semaphore()
            for peer in range(n):
                pl.semaphore_signal(barrier, 1, device_id=(peer,), device_id_type=pl.DeviceIdType.MESH)
            pl.semaphore_wait(barrier, n)

        @pl.when(step == 0)
        def cross_pair():
            # Every rank has entered, so the partner's ``theirs`` is live.
            for t, part in static_pieces():
                pl.when(half == part[0])(lambda t=t, part=part: exchange(t, part).start())

        @pl.when(step == n - 1)
        def pair_sent():
            for t, part in static_pieces():
                pl.when(half == part[0])(lambda t=t, part=part: exchange(t, part).wait_send())

        def send_routes():
            for load in route_loads:
                load.wait()
            mine = keys.at[own], probabilities.at[own]
            _stage_route_keys(*mine, routes=routes, base=rank * routes, bits=bits, experts=experts)
            for iterations, _, emit in _sort_route_loops(*mine, size=run):
                emit(0, iterations)
            for i in range(1, n):
                for j, ref in enumerate((keys, probabilities)):
                    route_copy(j, ref, lax.rem(rank + i, n)).start()

        pl.run_scoped(gate_up, vmem((2, tiles_per_unit * tm, hidden), chip_rows.dtype),
                      vmem((2, tiles_per_unit * tm, tn), chip_rows.dtype),
                      dma((2,)), dma((2,)))

        for part, pieces in enumerate(_spread(count_tasks, count_steps), 1):

            @pl.when(step == part)
            def count(pieces=pieces):
                for emit, begin, end in pieces:
                    emit(begin, end)

        if build_tables is not None:
            counts_smem, seen, *table_smem, table_sems = table_refs
            table_copies = [pltpu.make_async_copy(source, dest, table_sems.at[1])
                            for source, dest in zip(table_smem, table_outs)]

            @pl.when(step == count_steps)
            def count_tables_build():
                counts_copy = pltpu.make_async_copy(counts, counts_smem, table_sems.at[0])
                counts_copy.start()
                counts_copy.wait()
                build_tables(counts_smem, layer_ref[0], table_smem, seen)
                for copy in table_copies:
                    copy.start()

            @pl.when(step == hops)
            def count_tables_stored():
                for copy in table_copies:
                    copy.wait()

        @pl.when(step == hops)
        def export():
            run_task(extract)
            exports = [pltpu.make_async_copy(source, dest, route_sems.at[5])
                       for source, dest in ((keys.at[:capacity // 128], tokens_out),
                                            (probabilities.at[:capacity // 128], weights_out),
                                            (counts, counts_out), (busiest, busiest_out))]
            for copy in exports:
                copy.start()
            for copy in exports:
                copy.wait()

    itemsize = chip_rows.dtype.itemsize
    weight_bytes = 2 * 2 * hidden * tn * itemsize
    tile_bytes = (2 * tm * hidden + 2 * tm * tn) * tiles_per_unit * itemsize
    route_bytes = 2 * (n * run + _SORT_WINDOW) * 4
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    smem = pltpu.SMEM
    table_scratch = ((smem((local_experts,), jnp.int32), smem((4,), jnp.int32),
                      *(smem(shape.shape, shape.dtype) for shape in table_shapes), dma((2,)))
                     if count_tables is not None else ())
    outputs = pl.pallas_call(
        kernel,
        out_shape=(jax.ShapeDtypeStruct((n * rows, *shape[1:]), latent.dtype),
                   jax.ShapeDtypeStruct((pair, inner), chip_rows.dtype),
                   jax.ShapeDtypeStruct((capacity // 128, 128), jnp.int32),
                   jax.ShapeDtypeStruct((capacity // 128, 128), jnp.float32),
                   jax.ShapeDtypeStruct((local_experts,), jnp.int32),
                   jax.ShapeDtypeStruct((1,), jnp.int32),
                   jax.ShapeDtypeStruct((rows, hidden), hidden_local.dtype),
                   *table_shapes),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(1, n),
            in_specs=(hbm,) * 5,
            out_specs=(hbm,) * (7 + len(table_shapes)),
            scratch_shapes=(
                dma((streams,)),
                dma((hops, streams)),
                dma,
                vmem((2, 2, hidden, tn), chip_rows.dtype),
                dma((2, 2)),
                vmem((n * run_rows + _SORT_ROWS, 128), jnp.int32),
                vmem((n * run_rows + _SORT_ROWS, 128), jnp.float32),
                vmem((local_experts,), jnp.int32),
                vmem((1,), jnp.int32),
                dma((6,)),
                dma((1 + row_tiles,)),
                dma((2,)),
                *table_scratch,
            ),
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=41,
            vmem_limit_bytes=min(weight_bytes + tile_bytes + route_bytes + 8 * 1024**2,
                                 pltpu.get_tpu_info().vmem_capacity_bytes),
            disable_bounds_checks=True,
            flags={"XLA_TPU_RESCHEDULE_DMA_DONES": GATHER_RESCHEDULE_DMA_DONES},
        ),
        name="kimi_prefill_moe_latent_ag_shared",
    )(jnp.asarray(tables, jnp.int32), layer, latent, hidden_local, shared_gu, route_ids,
      route_probs)
    if count_tables is None:
        return tuple(outputs[:6])
    return (*outputs[:6], list(outputs[7:]))


def _enter_pair_exchange(ranks):
    """Wait until every rank has entered, so the chip partner's ``partner``
    output is live for _shared_down_overlapped's copies."""
    # The ring's later entry barriers (_ready_reduce) share this semaphore: a
    # ring signal counted here comes from a rank past this full barrier, so
    # every rank has still entered.
    barrier = pltpu.get_barrier_semaphore()
    for peer in range(ranks):
        pl.semaphore_signal(barrier, 1, device_id=(peer,), device_id_type=pl.DeviceIdType.MESH)
    pl.semaphore_wait(barrier, ranks)


def _shared_down_overlapped(reduce, mid, down, partial, partner, sems, *, tiles):
    """``k._moe_sp_shared_down`` as its one-group gmm_v2's (column tile, row
    tile) units, each that kernel's dots, row mask and FP32 store, one after
    each poll of ``reduce(idle, polls)`` (a ring drain that calls
    ``idle(poll)`` after each of at least ``polls`` polls).

    ``mid``: the chip pair's shared middle rows ``[2 rows, inner]``; ``down``:
    this layer's ``[inner, hidden]``. Writes ``partial`` in whole tiles
    (``[row tiles x tm, column tiles x tn]``). A column tile's units take the
    chip partner's row tiles first; once they are stored, this core's rows of
    the partner's half cross to its ``partner`` ``[rows, column tiles x tn]``
    (the chip-pair psum_scatter's transfer), overlapping the rest. Waits for
    both directions."""
    pair, inner = mid.shape
    hidden = down.shape[-1]
    tm, tn, base = tiles.tile_m, tiles.tile_n, tiles.bucket_base
    rows = partner.shape[0]
    if tiles.tile_k != inner or pair % base or tm % base or pair != 2 * rows:
        raise ValueError("the shared down must run as full-K gmm_v2 tiles of whole buckets")
    if rows % (8 * PAIR_EXCHANGE_COPIES):
        raise ValueError("each pair exchange copy needs whole FP32 row tiles")
    row_tiles, columns = pl.cdiv(pair, tm), pl.cdiv(hidden, tn)
    last_rows, last_cols = pair - (row_tiles - 1) * tm, hidden - (columns - 1) * tn
    units, size = columns * row_tiles, rows // PAIR_EXCHANGE_COPIES
    rank = lax.axis_index("k3_sp")
    theirs = 1 - _mod_pow2(rank, 2)
    # The partner's row tiles are [first, first + count), taken mod row_tiles.
    first = theirs * (rows // tm)
    count = jnp.where(theirs == 1, row_tiles - rows // tm, pl.cdiv(rows, tm))

    def bucket(valid):
        """gmm_v2's body rows for a tile of ``valid`` rows: ``m_end_local //
        bucket_base``, clamped, picks the bucket."""
        return base * (min(valid // base, tm // base - 1) + 1)

    def by_size(index, tiles_, last, full, use):
        """``use(valid)`` for tile ``index`` of ``tiles_``, of which the first
        ``valid`` rows or columns exist (``last`` in the last tile)."""
        if last == full:
            use(full)
            return
        pl.when(index < tiles_ - 1)(lambda: use(full))
        pl.when(index == tiles_ - 1)(lambda: use(last))

    def scoped(lhs, weights, out, lhs_sems, weight_sem, out_sem):
        def place(u):
            column, i = u // row_tiles, u % row_tiles
            tile = first + i
            return column, i, jnp.where(tile >= row_tiles, tile - row_tiles, tile)

        def lhs_copies(u, use):
            tile, slot = place(u)[2], _mod_pow2(u, 2)
            by_size(tile, row_tiles, last_rows, tm, lambda valid: use(pltpu.make_async_copy(
                mid.at[pl.ds(tile * tm, valid)], lhs.at[slot, pl.ds(0, valid)], lhs_sems.at[slot])))

        def weight_copies(column, use):
            by_size(column, columns, last_cols, tn, lambda valid: use(pltpu.make_async_copy(
                down.at[:, pl.ds(column * tn, valid)], weights.at[:, pl.ds(0, valid)], weight_sem)))

        def store(u):
            column, _, tile = place(u)
            return pltpu.make_async_copy(out, partial.at[pl.ds(tile * tm, tm), pl.ds(column * tn, tn)], out_sem)

        def exchange(column, part):
            return pltpu.make_async_remote_copy(
                partial.at[pl.ds(theirs * rows + part * size, size), pl.ds(column * tn, tn)],
                partner.at[pl.ds(part * size, size), pl.ds(column * tn, tn)], sems.at[0], sems.at[1],
                device_id=(rank ^ 1,), device_id_type=pl.DeviceIdType.MESH)

        def stored(u):
            store(u).wait()
            column, i, _ = place(u)

            @pl.when(i == count - 1)
            def cross():
                for part in range(PAIR_EXCHANGE_COPIES):
                    exchange(column, part).start()

        def product(slot, end, bucket):
            """gmm_v2 inner_kernel's only K step for a tile in a ``bucket``-row
            body, masking rows from ``end`` (a runtime value, as gmm_v2's)."""
            x = lhs.at[slot][pl.ds(0, bucket)]
            rhs = weights[...]
            chunk = pltpu.get_tpu_info().mxu_column_size
            products = []
            for start in range(0, tn, chunk):
                acc = jnp.zeros((bucket, min(chunk, tn - start)), jnp.float32)
                acc += jnp.matmul(x, rhs[:, start:start + chunk], preferred_element_type=jnp.float32)
                products.append(acc)
            acc = jnp.concatenate(products, axis=1)
            row = lax.broadcasted_iota(jnp.int32, acc.shape, 0)
            # gmm_v2 then adds its zero partial row block: x + 0 is x here,
            # as 0 + dot is never -0.0.
            out[pl.ds(0, bucket)] = jnp.where(row < end, acc, 0)

        def unit(u):
            column, i, tile = place(u)
            lhs_copies(u, lambda copy: copy.wait())
            pl.when(u + 1 < units)(lambda: lhs_copies(u + 1, lambda copy: copy.start()))
            pl.when(i == 0)(lambda: weight_copies(column, lambda copy: copy.wait()))
            pl.when(u > 0)(lambda: stored(u - 1))
            body = functools.partial(product, _mod_pow2(u, 2), jnp.minimum(pair - tile * tm, tm))
            if bucket(last_rows) == bucket(tm):
                body(bucket(tm))
            else:
                by_size(tile, row_tiles, last_rows, tm, lambda valid: body(bucket(valid)))
            store(u).start()

            @pl.when(jnp.logical_and(i == row_tiles - 1, column + 1 < columns))
            def next_weights():
                weight_copies(column + 1, lambda copy: copy.start())

        weight_copies(0, lambda copy: copy.start())
        lhs_copies(0, lambda copy: copy.start())
        reduce(lambda poll: pl.when(poll < units)(lambda: unit(poll)), units)
        stored(units - 1)
        for column in range(columns):
            for part in range(PAIR_EXCHANGE_COPIES):
                exchange(column, part).wait_send()
                exchange(column, part).wait_recv()

    pl.run_scoped(scoped, pltpu.VMEM((2, tm, inner), mid.dtype), pltpu.VMEM((inner, tn), down.dtype),
                  pltpu.VMEM((tm, tn), jnp.float32), pltpu.SemaphoreType.DMA((2,)), pltpu.SemaphoreType.DMA,
                  pltpu.SemaphoreType.DMA)


def routed_experts_ring(latent, ids, probs, counts, layer, expert_gu, expert_gus, expert_down,
                        expert_ds, shared_mid, shared_down, tables, *, tokens, capacity, collective_id=45):
    """The fused expert pipeline as its own call, inside a ``shard_map``:
    this core's experts over the window's latent rows ``[tokens, 3584]``
    (rank-major, as gathered) for its routes, expert-major (``ids``/``probs``
    ``[capacity / 128, 128]``: each route's token row and weight;
    ``counts`` per local expert), the weighted sums reduce-scattered over the
    ring (``tables``). ``layer``: ``[1]``, the expert families' layer slot.

    ``shared_mid``: this core's half of the shared expert's middle rows over
    the chip pair's rows ``[2 tokens / n, inner]``; ``shared_down``: the
    resident ``[L, inner, hidden]`` family. Its down projection
    (``k._moe_sp_shared_down``) runs in the last column's reduce-scatter,
    whose transfers leave the MXU idle (_shared_down_overlapped), and its rows
    of the chip partner's half cross to the partner there, instead of in the
    tail's chip-pair psum_scatter. Returns this core's rows' FP32 sums
    ``[tokens / n, 3584]``, its FP32 shared partial ``[2 tokens / n, hidden]``
    (unsliced in its tile-padded buffer: a static slice here would be copied
    whole, while the consumer's dynamic slice reads it in place) and the
    partner's partial of this core's rows ``[tokens / n, hidden]``."""
    ranks = tables.shape[-1]
    local_rows = tokens // ranks
    shape = (capacity // 128, 128)
    # Route-table rows past the routes, read by the unclamped folds.
    slack = REMAINING_TILE_M_8K
    padded = (shape[0] + pl.cdiv(slack, 128), 128)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    if shared_mid.shape[0] != 2 * local_rows:
        raise ValueError("the shared middle rows must be the chip pair's rows")
    hidden = shared_down.shape[-1]
    tiles = _shared_tiles(shared_mid, shared_down)
    whole = (pl.cdiv(2 * local_rows, tiles.tile_m) * tiles.tile_m, pl.cdiv(hidden, tiles.tile_n) * tiles.tile_n)

    def kernel(tables_ref, counts_ref, layer_ref, latent_ref, ids_ref, probs_ref, gu, gus, down,
               ds, mid_ref, shared_down_ref, out_ref, middle_ref, partial_ref, partner_ref, ids_smem,
               probs_smem, probs_vmem, offset, sems, pair_sems):
        _enter_pair_exchange(ranks)
        routes = pl.ds(0, shape[0])
        copies = (pltpu.make_async_copy(ids_ref, ids_smem.at[routes], sems.at[0]),
                  pltpu.make_async_copy(probs_ref, probs_smem.at[routes], sems.at[1]),
                  pltpu.make_async_copy(probs_ref, probs_vmem.at[routes], sems.at[2]))
        for copy in copies:
            copy.start()
        for copy in copies:
            copy.wait()
        offset[0] = 0
        _routed_experts(
            latent_ref, gu, gus, down, ds, counts_ref, _FlatMetadata(ids_smem),
            _FlatMetadata(probs_smem), tables_ref, layer_ref, offset, middle_ref, out_ref,
            tokens=tokens, probabilities_ready=lambda: None, capacity=capacity,
            probability_rows=probs_vmem, route_slack=slack,
            overlap_last_reduce=functools.partial(
                _shared_down_overlapped, mid=mid_ref, down=shared_down_ref.at[layer_ref[0]],
                partial=partial_ref, partner=partner_ref, sems=pair_sems, tiles=tiles),
        )

    reduced, _, partial, partner = pl.pallas_call(
        kernel,
        out_shape=(jax.ShapeDtypeStruct((local_rows, 3584), jnp.float32),
                   jax.ShapeDtypeStruct((capacity, 1536), jnp.bfloat16),
                   jax.ShapeDtypeStruct(whole, jnp.float32),
                   jax.ShapeDtypeStruct((local_rows, whole[1]), jnp.float32)),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            in_specs=(hbm,) * 9,
            out_specs=(hbm,) * 4,
            scratch_shapes=(pltpu.SMEM(padded, jnp.int32), pltpu.SMEM(padded, jnp.float32),
                            pltpu.VMEM(padded, jnp.float32), pltpu.SMEM((1,), jnp.int32),
                            pltpu.SemaphoreType.DMA((3,)), pltpu.SemaphoreType.DMA((2,))),
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id,
            vmem_limit_bytes=64 * 1024**2,
            disable_bounds_checks=True,
            shape_invariant_numerics=False,
        ),
        name=f"fused_moe_experts_{tokens}",
    )(jnp.asarray(tables, jnp.int32), counts, layer, latent.reshape(tokens, 2, 1792), ids, probs,
      expert_gu, expert_gus, expert_down, expert_ds, shared_mid, shared_down)
    return reduced, partial, partner[:, :hidden]
