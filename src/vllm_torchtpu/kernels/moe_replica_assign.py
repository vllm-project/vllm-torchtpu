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
"""Pick, per step, which copy of each routed MoE expert computes it.

Under expert parallelism a decode-sized grouped matmul is weight-read bound:
a rank's time follows the number of distinct experts it computes, and the
all-reduce after the layer waits for the busiest rank. With redundant expert
slots (``layers/adapter/moe_redundant.py``) some experts have a second copy on
another rank. This kernel assigns every expert the step touches to one copy:

1. experts with one copy go to it, counting one unit of load on its rank;
2. experts with several copies then go, in order of first appearance among
   the routes, to the copy whose rank has the least load so far (ties: the
   native copy).

Every token routed to an expert uses the same copy, so no weights are read
twice. The assignment is a function of the routed ids alone, identical on
every rank. It runs on the scalar core: scalar loops over the ``T * top_k``
routes and the experts they touch, with everything in SMEM.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Routes (T * top_k) above which the kernel is not used (SMEM budget; larger
# batches are compute bound, where whole-expert moves are the wrong lever).
MAX_ROUTES = 2048

_UNHIT = -1
_HIT = -2


def _kernel(
    ids_ref, copies_ref, init_ref, out_ref, hit_ref, load_ref, *rest, n, c, ep, slots, refine
):
    # init_ref arrives as all -1 (_UNHIT), so no clearing loop over E; every
    # loop below runs over the routes or the experts they touch only.
    choice_ref = init_ref
    for r in range(ep):
        load_ref[r] = 0

    def mark(i, cnt):
        x = ids_ref[i]
        new = jnp.logical_and(x >= 0, choice_ref[jnp.maximum(x, 0)] == _UNHIT)

        @pl.when(new)
        def _():
            choice_ref[x] = _HIT
            hit_ref[cnt] = x

        return cnt + new.astype(jnp.int32)

    cnt = lax.fori_loop(0, n, mark, jnp.int32(0), unroll=8)

    def fixed(j, _):
        x = hit_ref[j]
        native = copies_ref[x * c]

        @pl.when(copies_ref[x * c + 1] < 0)
        def _():
            r = native // slots
            load_ref[r] = load_ref[r] + 1
            choice_ref[x] = native

        return 0

    lax.fori_loop(0, cnt, fixed, 0)

    def flexible(j, _):
        x = hit_ref[j]

        @pl.when(choice_ref[x] == _HIT)
        def _():
            best = copies_ref[x * c]
            best_load = load_ref[best // slots]
            for k in range(1, c):
                p = copies_ref[x * c + k]
                ok = p >= 0
                pl_load = load_ref[jnp.where(ok, p, 0) // slots]
                better = jnp.logical_and(ok, pl_load < best_load)
                best = jnp.where(better, p, best)
                best_load = jnp.where(better, pl_load, best_load)
            r = best // slots
            load_ref[r] = load_ref[r] + 1
            choice_ref[x] = best
            if refine:
                lst_ref, lcnt_ref, _ = rest
                k = lcnt_ref[r]
                lst_ref[r * lcap + k] = x
                lcnt_ref[r] = k + 1

        return 0

    if refine:
        lst_ref, lcnt_ref, flag_ref = rest
        lcap = min(n, copies_ref.shape[0] // c)
        for r in range(ep):
            lcnt_ref[r] = 0
    lax.fori_loop(0, cnt, flexible, 0)
    if refine:
        _refine(copies_ref, choice_ref, load_ref, lst_ref, lcnt_ref, flag_ref,
                c=c, ep=ep, slots=slots, lcap=lcap, iters=refine)

    def write(i, _):
        x = ids_ref[i]
        out_ref[i] = jnp.where(x >= 0, choice_ref[jnp.maximum(x, 0)], -1)
        return 0

    lax.fori_loop(0, n, write, 0, unroll=8)


def _refine(copies_ref, choice_ref, load_ref, lst_ref, lcnt_ref, flag_ref, *, c, ep, slots, lcap, iters):
    """Lower the busiest rank's load by moves of replicated experts.

    Each round takes the first rank A at the maximum load M and looks for
    either a direct move of one of A's replicated experts to another copy on a
    rank with load <= M - 2, or a two-step chain: e from A to B (load M - 1)
    while an expert e2 on B moves to a third rank C with load <= M - 2. A
    round without such a move ends the search (the maximum cannot drop through
    A). Experts stay whole; the result is a valid assignment either way.
    flag_ref[0] = 1 while searching, flag_ref[1] = found in this round."""
    flag_ref[0] = 1

    def move(e, p_new, frm, to, idx):
        # e sits at lst[frm][idx]: swap-remove it, append to `to`.
        last = lcnt_ref[frm] - 1
        lst_ref[frm * lcap + idx] = lst_ref[frm * lcap + last]
        lcnt_ref[frm] = last
        k = lcnt_ref[to]
        lst_ref[to * lcap + k] = e
        lcnt_ref[to] = k + 1
        load_ref[frm] = load_ref[frm] - 1
        load_ref[to] = load_ref[to] + 1
        choice_ref[e] = p_new

    def round_(it, _):
        @pl.when(flag_ref[0] == 1)
        def _():
            m = load_ref[0]
            a = jnp.int32(0)
            for r in range(1, ep):
                better = load_ref[r] > m
                a = jnp.where(better, r, a)
                m = jnp.where(better, load_ref[r], m)
            flag_ref[1] = 0

            def over_a(i, _):
                @pl.when(flag_ref[1] == 0)
                def _():
                    e = lst_ref[a * lcap + i]
                    for k in range(c):
                        p = copies_ref[e * c + k]
                        b = jnp.where(p >= 0, p, 0) // slots
                        ok = jnp.logical_and(p >= 0, b != a)
                        lb = load_ref[b]

                        @pl.when(jnp.logical_and(flag_ref[1] == 0, jnp.logical_and(ok, lb <= m - 2)))
                        def _():
                            move(e, p, a, b, i)
                            flag_ref[1] = 1

                        @pl.when(jnp.logical_and(flag_ref[1] == 0, jnp.logical_and(ok, lb == m - 1)))
                        def _():
                            def over_b(j, _):
                                @pl.when(flag_ref[1] == 0)
                                def _():
                                    e2 = lst_ref[b * lcap + j]
                                    for k2 in range(c):
                                        p2 = copies_ref[e2 * c + k2]
                                        cr = jnp.where(p2 >= 0, p2, 0) // slots
                                        ok2 = jnp.logical_and(
                                            p2 >= 0, jnp.logical_and(cr != b, cr != a)
                                        )

                                        @pl.when(jnp.logical_and(
                                            flag_ref[1] == 0,
                                            jnp.logical_and(ok2, load_ref[cr] <= m - 2),
                                        ))
                                        def _():
                                            move(e2, p2, b, cr, j)
                                            move(e, p, a, b, i)
                                            flag_ref[1] = 1

                                return 0

                            lax.fori_loop(0, lcnt_ref[b], over_b, 0)

                return 0

            lax.fori_loop(0, lcnt_ref[a], over_a, 0)

            @pl.when(flag_ref[1] == 0)
            def _():
                flag_ref[0] = 0

        return 0

    lax.fori_loop(0, iters, round_, 0)


def flat_table(copies: jax.Array, slots: int) -> jax.Array:
    """``[E, c]`` copies table -> ``[E * c * 2]`` (physical id, rank) pairs,
    ``(-1, -1)`` where an expert has no such copy. Built once at load time
    for `replica_assign_fast` (no per-step reshape, no scalar division)."""
    copies = jnp.asarray(copies, jnp.int32)
    rank = jnp.where(copies >= 0, copies // slots, -1)
    return jnp.stack([copies, rank], axis=-1).reshape(-1)


def _kernel_fast(tab_ref, ids_ref, out_ref, choice_ref, hit_ref, load_ref, *rest,
                 n, c, ep, num_experts, refine):
    """`_kernel` on a `flat_table`: same assignment, same output.

    Differences that cost nothing in the result: the choice array is cleared
    in-kernel (no ``[E]`` init input), copy ranks come from the table, and the
    route loops store unconditionally (the scalar core pays for branches)."""
    w = 2 * c
    for e in range(num_experts):
        choice_ref[e] = _UNHIT
    for r in range(ep):
        load_ref[r] = 0

    def mark(i, cnt):
        x = ids_ref[i]
        xs = jnp.maximum(x, 0)
        cur = choice_ref[xs]
        new = jnp.logical_and(x >= 0, cur == _UNHIT)
        choice_ref[xs] = jnp.where(new, _HIT, cur)
        hit_ref[cnt] = xs  # hit_ref has one spare entry past the last
        return cnt + new.astype(jnp.int32)

    cnt = lax.fori_loop(0, n, mark, jnp.int32(0), unroll=8)

    def fixed(j, _):
        x = hit_ref[j]
        single = tab_ref[x * w + 2] < 0
        r = tab_ref[x * w + 1]
        load_ref[r] = load_ref[r] + single.astype(jnp.int32)
        choice_ref[x] = jnp.where(single, tab_ref[x * w], _HIT)
        return 0

    lax.fori_loop(0, cnt, fixed, 0)

    if refine:
        lst_ref, lcnt_ref, flag_ref = rest
        lcap = min(n, num_experts)
        for r in range(ep):
            lcnt_ref[r] = 0

    def flexible(j, _):
        x = hit_ref[j]
        todo = choice_ref[x] == _HIT
        best = tab_ref[x * w]
        br = tab_ref[x * w + 1]
        best_load = load_ref[br]
        for k in range(1, c):
            p = tab_ref[x * w + 2 * k]
            pr = tab_ref[x * w + 2 * k + 1]
            ok = p >= 0
            pl_load = load_ref[jnp.maximum(pr, 0)]
            better = jnp.logical_and(ok, pl_load < best_load)
            best = jnp.where(better, p, best)
            br = jnp.where(better, pr, br)
            best_load = jnp.where(better, pl_load, best_load)
        load_ref[br] = load_ref[br] + todo.astype(jnp.int32)
        choice_ref[x] = jnp.where(todo, best, choice_ref[x])
        if refine:
            @pl.when(todo)
            def _():
                k = lcnt_ref[br]
                lst_ref[br * lcap + k] = x
                lcnt_ref[br] = k + 1

        return 0

    lax.fori_loop(0, cnt, flexible, 0)
    if refine:
        _refine_fast(tab_ref, choice_ref, load_ref, lst_ref, lcnt_ref, flag_ref,
                     c=c, ep=ep, lcap=lcap, iters=refine)

    def write(i, _):
        x = ids_ref[i]
        out_ref[i] = jnp.where(x >= 0, choice_ref[jnp.maximum(x, 0)], -1)
        return 0

    lax.fori_loop(0, n, write, 0, unroll=8)


def _refine_fast(tab_ref, choice_ref, load_ref, lst_ref, lcnt_ref, flag_ref, *, c, ep, lcap, iters):
    """`_refine` reading copy ranks from the flat table."""
    w = 2 * c
    flag_ref[0] = 1

    def move(e, p_new, frm, to, idx):
        last = lcnt_ref[frm] - 1
        lst_ref[frm * lcap + idx] = lst_ref[frm * lcap + last]
        lcnt_ref[frm] = last
        k = lcnt_ref[to]
        lst_ref[to * lcap + k] = e
        lcnt_ref[to] = k + 1
        load_ref[frm] = load_ref[frm] - 1
        load_ref[to] = load_ref[to] + 1
        choice_ref[e] = p_new

    def round_(it, _):
        @pl.when(flag_ref[0] == 1)
        def _():
            m = load_ref[0]
            a = jnp.int32(0)
            for r in range(1, ep):
                better = load_ref[r] > m
                a = jnp.where(better, r, a)
                m = jnp.where(better, load_ref[r], m)
            flag_ref[1] = 0

            def over_a(i, _):
                @pl.when(flag_ref[1] == 0)
                def _():
                    e = lst_ref[a * lcap + i]
                    for k in range(c):
                        p = tab_ref[e * w + 2 * k]
                        b = jnp.maximum(tab_ref[e * w + 2 * k + 1], 0)
                        ok = jnp.logical_and(p >= 0, b != a)
                        lb = load_ref[b]

                        @pl.when(jnp.logical_and(flag_ref[1] == 0, jnp.logical_and(ok, lb <= m - 2)))
                        def _():
                            move(e, p, a, b, i)
                            flag_ref[1] = 1

                        @pl.when(jnp.logical_and(flag_ref[1] == 0, jnp.logical_and(ok, lb == m - 1)))
                        def _():
                            def over_b(j, _):
                                @pl.when(flag_ref[1] == 0)
                                def _():
                                    e2 = lst_ref[b * lcap + j]
                                    for k2 in range(c):
                                        p2 = tab_ref[e2 * w + 2 * k2]
                                        cr = jnp.maximum(tab_ref[e2 * w + 2 * k2 + 1], 0)
                                        ok2 = jnp.logical_and(
                                            p2 >= 0, jnp.logical_and(cr != b, cr != a)
                                        )

                                        @pl.when(jnp.logical_and(
                                            flag_ref[1] == 0,
                                            jnp.logical_and(ok2, load_ref[cr] <= m - 2),
                                        ))
                                        def _():
                                            move(e2, p2, b, cr, j)
                                            move(e, p, a, b, i)
                                            flag_ref[1] = 1

                                return 0

                            lax.fori_loop(0, lcnt_ref[b], over_b, 0)

                return 0

            lax.fori_loop(0, lcnt_ref[a], over_a, 0)

            @pl.when(flag_ref[1] == 0)
            def _():
                flag_ref[0] = 0

        return 0

    lax.fori_loop(0, iters, round_, 0)


@functools.partial(jax.jit, static_argnames=("num_experts", "ep", "refine", "interpret"))
def replica_assign_fast(
    ids: jax.Array,
    table: jax.Array,
    *,
    num_experts: int,
    ep: int,
    refine: int = 0,
    interpret: bool = False,
) -> jax.Array:
    """`replica_assign` on a `flat_table` (same result for the same copies)."""
    num_tokens, topk = ids.shape
    c = table.shape[0] // (2 * num_experts)
    n = num_tokens * topk
    ids = ids.astype(jnp.int32)
    table = table.astype(jnp.int32)
    if n > MAX_ROUTES or c < 2:
        native = table.reshape(num_experts, c, 2)[:, 0, 0]
        return jnp.where(ids >= 0, native[jnp.maximum(ids, 0)], -1)
    if jax.default_backend() != "tpu" and not interpret:
        return _reference_ranked(ids.reshape(-1), table, num_experts=num_experts, c=c, ep=ep).reshape(
            num_tokens, topk
        )
    lcap = min(n, num_experts)
    extra = (
        [
            pltpu.SMEM((ep * lcap,), jnp.int32),
            pltpu.SMEM((ep,), jnp.int32),
            pltpu.SMEM((2,), jnp.int32),
        ]
        if refine
        else []
    )
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    out = pl.pallas_call(
        functools.partial(_kernel_fast, n=n, c=c, ep=ep, num_experts=num_experts, refine=refine),
        out_shape=jax.ShapeDtypeStruct((n,), jnp.int32),
        in_specs=[smem, smem],
        out_specs=smem,
        scratch_shapes=[
            pltpu.SMEM((num_experts,), jnp.int32),
            pltpu.SMEM((lcap + 1,), jnp.int32),
            pltpu.SMEM((ep,), jnp.int32),
            *extra,
        ],
        interpret=interpret,
        name="moe_replica_assign_fast",
    )(table, ids.reshape(-1))
    return out.reshape(num_tokens, topk)


def _reference_ranked(ids, table, *, num_experts, c, ep):
    """`_reference` on a flat table (ranks from the table)."""
    t = table.reshape(num_experts, c, 2)
    copies, ranks = t[:, :, 0], t[:, :, 1]
    valid = ids >= 0
    hit = jnp.zeros((num_experts,), jnp.bool_).at[jnp.maximum(ids, 0)].max(valid)
    native, nrank = copies[:, 0], ranks[:, 0]
    single = copies[:, 1] < 0
    load = jnp.zeros((ep,), jnp.int32).at[nrank].add(jnp.logical_and(hit, single).astype(jnp.int32))
    choice = jnp.where(jnp.logical_and(hit, single), native, _UNHIT)
    pos = jnp.arange(ids.shape[0], dtype=jnp.int32)
    first = jnp.full((num_experts,), ids.shape[0], jnp.int32).at[jnp.maximum(ids, 0)].min(
        jnp.where(valid, pos, ids.shape[0])
    )
    order = jnp.argsort(first, stable=True)

    def flexible(j, carry):
        load, choice = carry
        x = order[j]
        todo = jnp.logical_and(hit[x], jnp.logical_not(single[x]))
        best, br = native[x], nrank[x]
        best_load = load[br]
        for k in range(1, c):
            p, pr = copies[x, k], ranks[x, k]
            ok = p >= 0
            pl_load = load[jnp.maximum(pr, 0)]
            better = jnp.logical_and(ok, pl_load < best_load)
            best = jnp.where(better, p, best)
            br = jnp.where(better, pr, br)
            best_load = jnp.where(better, pl_load, best_load)
        load = jnp.where(todo, load.at[br].add(1), load)
        choice = jnp.where(todo, choice.at[x].set(best), choice)
        return load, choice

    _, choice = lax.fori_loop(0, num_experts, flexible, (load, choice))
    return jnp.where(valid, choice[jnp.maximum(ids, 0)], -1)


def _reference(ids, copies, *, ep, slots):
    """Same assignment in plain jnp (CPU tests and odd shapes)."""
    num_experts, c = copies.shape
    valid = ids >= 0
    hit = jnp.zeros((num_experts,), jnp.bool_).at[jnp.maximum(ids, 0)].max(valid)
    native = copies[:, 0]
    single = copies[:, 1] < 0 if c > 1 else jnp.ones_like(hit)
    load = jnp.zeros((ep,), jnp.int32).at[native // slots].add(
        jnp.logical_and(hit, single).astype(jnp.int32)
    )
    choice = jnp.where(jnp.logical_and(hit, single), native, _UNHIT)
    # Experts in order of first appearance among the routes (as the kernel).
    pos = jnp.arange(ids.shape[0], dtype=jnp.int32)
    first = jnp.full((num_experts,), ids.shape[0], jnp.int32).at[
        jnp.maximum(ids, 0)
    ].min(jnp.where(valid, pos, ids.shape[0]))
    order = jnp.argsort(first, stable=True)

    def flexible(j, carry):
        load, choice = carry
        x = order[j]
        todo = jnp.logical_and(hit[x], jnp.logical_not(single[x]))
        best = native[x]
        best_load = load[best // slots]
        for k in range(1, c):
            p = copies[x, k]
            ok = p >= 0
            pl_load = load[jnp.where(ok, p, 0) // slots]
            better = jnp.logical_and(ok, pl_load < best_load)
            best = jnp.where(better, p, best)
            best_load = jnp.where(better, pl_load, best_load)
        load = jnp.where(todo, load.at[best // slots].add(1), load)
        choice = jnp.where(todo, choice.at[x].set(best), choice)
        return load, choice

    _, choice = lax.fori_loop(0, num_experts, flexible, (load, choice))
    return jnp.where(valid, choice[jnp.maximum(ids, 0)], -1)


@functools.partial(jax.jit, static_argnames=("ep", "slots", "refine", "interpret"))
def replica_assign(
    ids: jax.Array,
    copies: jax.Array,
    *,
    ep: int,
    slots: int,
    refine: int = 0,
    interpret: bool = False,
) -> jax.Array:
    """Physical slot ids ``[T, K]`` for logical routed ids ``[T, K]``.

    Negative ids (rows the grouped matmul skips) take no part in the
    assignment and come back as ``-1``.

    ``copies[e]`` lists the physical slot ids holding logical expert ``e``:
    column 0 is the native copy, further columns replicas, ``-1`` for none.
    Physical id ``p`` lives on rank ``p // slots``. Above ``MAX_ROUTES``
    routes the native copies are used (no replicas), computed as
    ``moe_redundant``'s linear layout places them (``E // ep`` native experts
    per rank, rank-major), not read from ``copies``.

    refine > 0: after the greedy pass, up to that many rounds of moves that
    lower the busiest rank's load (`_refine`; TPU kernel only, the jnp
    reference keeps the greedy assignment).
    """
    num_tokens, topk = ids.shape
    num_experts, c = copies.shape
    ids = ids.astype(jnp.int32)
    copies = copies.astype(jnp.int32)
    n = num_tokens * topk
    if n > MAX_ROUTES or c < 2:
        # Native copies by arithmetic: a table gather over every route of a
        # prefill step costs more than the remap itself.
        return _native(ids, local=num_experts // ep, slots=slots)
    if jax.default_backend() != "tpu" and not interpret:
        return _reference(ids.reshape(-1), copies, ep=ep, slots=slots).reshape(
            num_tokens, topk
        )
    kernel = functools.partial(_kernel, n=n, c=c, ep=ep, slots=slots, refine=refine)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    lcap = min(n, num_experts)
    extra = (
        [
            pltpu.SMEM((ep * lcap,), jnp.int32),
            pltpu.SMEM((ep,), jnp.int32),
            pltpu.SMEM((2,), jnp.int32),
        ]
        if refine
        else []
    )
    out = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n,), jnp.int32),
        in_specs=[smem, smem, smem],
        out_specs=smem,
        scratch_shapes=[
            pltpu.SMEM((min(n, num_experts),), jnp.int32),
            pltpu.SMEM((ep,), jnp.int32),
            *extra,
        ],
        interpret=interpret,
    )(ids.reshape(-1), copies.reshape(-1), jnp.full((num_experts,), _UNHIT, jnp.int32))
    return out.reshape(num_tokens, topk)


# ---------------------------------------------------------------------------
# Moves from the native assignment (TPU_MOE_REPLICA_ASSIGN_MOVES)
# ---------------------------------------------------------------------------


# TPU_MOE_REPLICA_ASSIGN_COST: a hit expert weighs on its rank's load by the
# folded decode MoE kernel's time for it (gmm_decode_stream_fold), which grows
# with the expert's routed rows once its row tile stops hiding under the weight
# read. In eighths of one expert's weight read (8.35 us on tpu7x), from that
# kernel at MiniMax-M3.1's EP8 shapes (6144 hidden, 3072 expert width, tpu7x;
# 8 experts of R rows each, per expert; other models and chips: re-measure):
#   steps of more than 128 tokens (fp8 tiles of 16/32/48 rows, then 128 bf16):
#     R <= 16: 8.35 us, <= 32: 9.8, <= 48: 12.7, else 17.2 per 128-row tile;
#   up to 128 tokens (fp8 tiles of 16/32/64/128 rows):
#     R <= 16: 8.35 us, <= 32: 9.8, <= 64: 17.4, else 30 per 128-row tile.
_COST_SMALL_MAX_TOKENS = 128
_COST_SMALL = ((16, 8), (32, 9), (64, 17)), 29
_COST_LARGE = ((16, 8), (32, 9), (48, 12)), 16
# Walks over the move table; a later walk may move an expert back.
COST_PASSES = 2


def _cost_table(num_tokens: int):
    return _COST_SMALL if num_tokens <= _COST_SMALL_MAX_TOKENS else _COST_LARGE


def max_move_cost(num_tokens: int) -> int:
    """The largest `move_costs` weight in a step of num_tokens (an expert has
    at most num_tokens rows)."""
    _, per_tile = _cost_table(num_tokens)
    return per_tile * -(-num_tokens // 128)


def move_costs(counts: jax.Array, num_tokens: int) -> jax.Array:
    """Each expert's load weight (eighths of a weight read) from its routed
    rows ``counts`` (any shape, int or exact-integer float); 0 for none."""
    classes, per_tile = _cost_table(num_tokens)
    tiles = jnp.maximum(1, (counts + 127) // 128)
    out = tiles * per_tile
    for bound, weight in reversed(classes):
        out = jnp.where(counts <= bound, jnp.asarray(weight, counts.dtype), out)
    return jnp.where(counts > 0, out, jnp.zeros_like(out)).astype(counts.dtype)


def cost_walk(load, weight, moves_ehp, num_moves):
    """The row-weighted walk (scalar code, shared by the kernels): COST_PASSES
    passes over the move table; a touched expert crosses to its other copy
    when the gap between the two ranks' loads is at least its weight (the
    pair's larger load does not grow; a tie move gives later moves room).

    ``load``: a mutable per-rank load (an SMEM ref); ``weight(i)``, the i-th
    move's expert weight; ``moves_ehp(i)``: its (expert, home rank, copy
    rank). Returns each move's final side (True: on the copy)."""
    state = [False] * num_moves
    for _ in range(COST_PASSES):
        for i in range(num_moves):
            _, h, r = moves_ehp(i)
            w = weight(i)
            at = state[i]
            src = jnp.where(at, r, h)
            dst = jnp.where(at, h, r)
            # Both loads read once: re-reading load[dst] after the store to
            # load[src] (which may alias it) puts a second SMEM round trip on
            # the walk's serial chain. A move needs src != dst (w > 0).
            ls, ld = load[src], load[dst]
            mv = jnp.logical_and(w > 0, ls - ld >= w)
            d = jnp.where(mv, w, 0)
            load[src] = ls - d
            load[dst] = ld + d
            state[i] = jnp.logical_xor(at, mv)
    return state


def _native(ids: jax.Array, *, local: int, slots: int) -> jax.Array:
    """Native physical slots of logical ids (rank ``id // local``, ``slots``
    physical slots per rank); negative ids stay ``-1``."""
    return jnp.where(ids >= 0, ids // local * slots + ids % local, -1)


def moves_table(rep_logical, rep_physical, ep: int, slots: int) -> list[int]:
    """Flat ``[2 * ep * slots]`` (logical, physical) copy pairs in move order:
    redundant slot ``j`` of every rank before slot ``j + 1`` of any.

    ``rep_logical[r * slots + j]`` / ``rep_physical[...]`` describe redundant
    slot ``j`` of rank ``r``.
    """
    out: list[int] = []
    for j in range(slots):
        for r in range(ep):
            i = r * slots + j
            out += [int(rep_logical[i]), int(rep_physical[i])]
    return out


def _moves_kernel(
    hit_ref,
    load_ref,
    mv_ref,
    ids_ref,
    out_ref,
    ld_ref,
    *,
    ep,
    local,
    slots,
    k,
    cost,
):
    # The move chain on the scalar core; the route map on vectors, in the
    # routed ids' own [T, K] layout (no [T * K, 1] relayout, no lane reduce).
    # Unrolled: k = ep * slots copies is a few dozen at most. With ``cost``,
    # hit_ref holds each expert's load weight (`move_costs`), else 0/1.
    for r in range(ep):
        ld_ref[r] = load_ref[r]
    moves = []
    if cost:

        def ehp(i):
            e = mv_ref[2 * i]
            return e, e // local, mv_ref[2 * i + 1] // slots

        state = cost_walk(ld_ref, lambda i: hit_ref[mv_ref[2 * i]], ehp, k)
        for i in range(k):
            moves.append((jnp.where(state[i], mv_ref[2 * i], -1), mv_ref[2 * i + 1]))
    else:
        for i in range(k):
            e = mv_ref[2 * i]
            p = mv_ref[2 * i + 1]
            h = e // local
            r = p // slots
            mv = jnp.logical_and(hit_ref[e] > 0, ld_ref[h] > ld_ref[r] + 1)
            d = jnp.where(mv, 1, 0)
            ld_ref[h] = ld_ref[h] - d
            ld_ref[r] = ld_ref[r] + d
            # A copy that does not move matches no route (-1 ids keep -1 below).
            moves.append((jnp.where(mv, e, -1), p))
    ids = ids_ref[...]
    phys = jnp.where(ids >= 0, ids // local * slots + ids % local, -1)
    for e, p in moves:
        phys = jnp.where(jnp.logical_and(ids == e, ids >= 0), p, phys)
    out_ref[...] = phys


def _moves_reference(hit, moves, *, num_experts, ep, local, slots, cost=False):
    """``hit``: 0/1 per expert, or with ``cost`` each expert's load weight."""
    e = jnp.arange(num_experts, dtype=jnp.int32)
    choice = (e // local) * slots + e % local
    if cost:
        w = hit.astype(jnp.int32)
        load = w.reshape(ep, local).sum(1)

        class _Load:  # cost_walk's indexable load, functional underneath
            def __init__(self, v):
                self.v = v

            def __getitem__(self, i):
                return self.v[i]

            def __setitem__(self, i, x):
                self.v = self.v.at[i].set(x)

        ld = _Load(load)
        k = moves.shape[0] // 2
        state = cost_walk(
            ld,
            lambda i: w[moves[2 * i]],
            lambda i: (moves[2 * i], moves[2 * i] // local, moves[2 * i + 1] // slots),
            k,
        )
        for i in range(k):
            moved = choice.at[moves[2 * i]].set(moves[2 * i + 1])
            choice = jnp.where(state[i], moved, choice)
        return choice
    load = jnp.zeros((ep,), jnp.int32).at[e // local].add((hit > 0).astype(jnp.int32))
    for i in range(moves.shape[0] // 2):
        x, p = moves[2 * i], moves[2 * i + 1]
        h, r = x // local, p // slots
        mv = jnp.logical_and(hit[x] > 0, load[h] > load[r] + 1)
        load = load.at[h].add(-mv.astype(jnp.int32)).at[r].add(mv.astype(jnp.int32))
        choice = jnp.where(mv, choice.at[x].set(p), choice)
    return choice


@functools.partial(
    jax.jit,
    static_argnames=("num_experts", "ep", "local", "slots", "cost", "interpret"),
)
def replica_moves(
    ids: jax.Array,
    moves: jax.Array,
    *,
    num_experts: int,
    ep: int,
    local: int,
    slots: int,
    cost: bool = False,
    interpret: bool = False,
) -> jax.Array:
    """Physical slot ids ``[T, K]`` for logical routed ids ``[T, K]``.

    Every touched expert starts on its native copy, which gives each rank a
    load of one per distinct expert it reads. ``moves`` (`moves_table`) is
    then walked once in order: a touched expert moves to the copy it lists
    when the copy's rank carries at least two experts fewer than the
    expert's home rank. An expert moves whole, so no expert's weights are
    read twice, and the result is a function of the routed ids alone,
    identical on every rank. Per step, one XLA fusion counts the hits and
    each rank's load, and one kernel walks the copies on the scalar core and
    rewrites the routes of the moved experts in place, elementwise on the
    ``[T, K]`` ids; nothing loops over the routes. Negative ids come back as
    ``-1``;
    above ``MAX_ROUTES`` routes every id maps to its native copy. A move
    always debits the expert's home rank, so every expert may have at
    most one copy (as ``moe_redundant`` placements guarantee).

    With ``cost`` (TPU_MOE_REPLICA_ASSIGN_COST) a touched expert weighs
    `move_costs` of its routed rows instead of one, and the copies are walked
    by `cost_walk` instead.
    """
    num_tokens, topk = ids.shape
    ids = ids.astype(jnp.int32)
    if num_tokens * topk > MAX_ROUTES:
        return _native(ids, local=local, slots=slots)
    experts = jnp.arange(num_experts, dtype=jnp.int32)
    if cost:
        rows = (ids[:, :, None] == experts[None, None, :]).sum((0, 1), dtype=jnp.int32)
        hit = move_costs(rows, num_tokens)
        load = hit.reshape(ep, local).sum(1, dtype=jnp.int32)
    else:
        hit = jnp.any(ids[:, :, None] == experts[None, None, :], axis=(0, 1))
        load = hit.reshape(ep, local).sum(1, dtype=jnp.int32)
        hit = hit.astype(jnp.int32)
    moves = moves.astype(jnp.int32)
    if jax.default_backend() != "tpu" and not interpret:
        table = _moves_reference(
            hit, moves, num_experts=num_experts, ep=ep, local=local, slots=slots,
            cost=cost,
        )
        return jnp.where(ids >= 0, table[jnp.maximum(ids, 0)], -1)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        functools.partial(
            _moves_kernel, ep=ep, local=local, slots=slots, k=moves.shape[0] // 2,
            cost=cost,
        ),
        out_shape=jax.ShapeDtypeStruct(ids.shape, jnp.int32),
        in_specs=[smem, smem, smem, vmem],
        out_specs=vmem,
        scratch_shapes=[pltpu.SMEM((ep,), jnp.int32)],
        interpret=interpret,
        name="moe_replica_moves",
    )(hit, load, moves, ids)


# ---------------------------------------------------------------------------
# Large batches: split replicated experts' routes between copies
# (TPU_MOE_REPLICA_SPLIT_MIN_TOKENS)
# ---------------------------------------------------------------------------

# Tokens per block of the split's cut points.
SPLIT_BLOCK = 128
# Routes a copy takes, rounded to a multiple of this: a move of a few rows
# costs the copy's grouped matmuls a group's fixed grid steps for little.
SPLIT_ROUND = 256
# The percent of its rank's deficit a copy takes (`_split_take`): half evens
# the two ranks' rows. A copy that walks its blocks by links (`split_walk`)
# takes less: the fused EP kernel it feeds ends on its return push and on the
# busiest core's tiles, not on rows, and each moved row can open a padded tile
# on the copy's rank. 8192 MiniMax-M3.1 tokens, served-order routes, 32
# samples, kernel span vs the block-order split at half: walk + 25/30/33/35/
# 40% -3.1/-5.3/-6.3/-7.5/-8.3 us.
SPLIT_TAKE_PERCENT = 50
SPLIT_WALK_TAKE_PERCENT = 40


def _split_take(home_load, copy_load, percent=SPLIT_TAKE_PERCENT):
    """Routes a copy takes: ``percent`` of its rank's deficit to the home
    rank, to the nearest multiple of SPLIT_ROUND (ties up). The take exceeds
    the share by at most SPLIT_ROUND / 2 and is nonzero only from a share of
    SPLIT_ROUND / 2, so at 50% or less it stays within the deficit: the
    copy's rank never ends above the home rank's load before the move."""
    share = jnp.maximum(home_load - copy_load, 0) * percent // 100
    return (share + SPLIT_ROUND // 2) // SPLIT_ROUND * SPLIT_ROUND


def splits(num_tokens: int, topk: int, min_tokens: int) -> bool:
    """Whether a batch takes `replica_split` (from ``min_tokens`` tokens, 0 =
    never) rather than the native copies above MAX_ROUTES routes."""
    return 0 < min_tokens <= num_tokens and num_tokens * topk > MAX_ROUTES


def _split_kernel(
    load_ref,
    suf_ref,
    mv_ref,
    rank_ref,
    cut_ref,
    ld_ref,
    order_ref,
    *,
    local,
    slots,
    k,
    nb,
    percent,
):
    # suf_ref[b * k + i]: routes of copy i's expert in token blocks b..
    # (b <= nb); rank_ref[i]: copy i's place in the take order. Out: per
    # copy, the block it takes its expert's routes from.
    for r in range(load_ref.shape[0]):
        ld_ref[r] = load_ref[r]
    for i in range(k):
        order_ref[rank_ref[i]] = i

    def take_copy(j, c):
        i = order_ref[j]
        h = mv_ref[2 * i] // local
        r = mv_ref[2 * i + 1] // slots
        take = _split_take(ld_ref[h], ld_ref[r], percent)

        # The first cut whose tail of routes is at most `take`.
        def bisect(_, lohi):
            lo, hi = lohi
            mid = (lo + hi) // 2
            fits = suf_ref[mid * k + i] <= take
            return jnp.where(fits, lo, mid + 1), jnp.where(fits, mid, hi)

        cut, _ = lax.fori_loop(
            0, max(nb, 1).bit_length(), bisect, (jnp.int32(0), jnp.int32(nb))
        )
        moved = suf_ref[cut * k + i]
        ld_ref[h] = ld_ref[h] - moved
        ld_ref[r] = ld_ref[r] + moved
        cut_ref[i] = cut
        return c

    lax.fori_loop(0, k, take_copy, 0)


def _split_cuts_reference(load, suf, moves, *, local, slots, percent):
    pairs = moves.reshape(-1, 2)
    cut = jnp.zeros((pairs.shape[0],), jnp.int32)
    # Heaviest expert first; ties keep table order.
    order = jnp.argsort(-suf[0], stable=True)
    for j in range(pairs.shape[0]):
        i = order[j]
        h, r = pairs[i, 0] // local, pairs[i, 1] // slots
        take = _split_take(load[h], load[r], percent)
        c = jnp.argmax(suf[:, i] <= take).astype(jnp.int32)
        moved = suf[c, i]
        load = load.at[h].add(-moved).at[r].add(moved)
        cut = cut.at[i].set(c)
    return cut


def split_walk(moves, hops, *, num_tokens, ep, local, slots):
    """[k, nb] numpy: each copy's place in its walk of the batch's token
    blocks; a copy takes the blocks from a cut on in this order. Computed
    when the split is traced, from the layer's static ``moves`` and the
    mesh's chip links ``hops`` [ep, ep], so the walk costs the routing glue
    no work.

    The ranks return a token's row to its owner (rank i holds tokens
    [i t, (i + 1) t)). A copy walks last -- takes first -- the blocks whose
    rows it returns over fewer links than the expert's home rank would, so
    the rows it moves come off the links; within a class, by `b % per` (a
    block's place inside its owner's range when owners hold whole blocks),
    then the block, which spreads a partial take over the owners."""
    moves, hops = np.asarray(moves), np.asarray(hops)
    nb = -(-num_tokens // SPLIT_BLOCK)
    t = max(num_tokens // ep, 1)
    per = max(nb // ep, 1)
    b = np.arange(nb)
    owner = np.minimum(b * SPLIT_BLOCK // t, ep - 1)
    saved = hops[moves[0::2] // local][:, owner] - hops[moves[1::2] // slots][:, owner]
    key = (saved * per + b % per) * nb + b
    return np.argsort(np.argsort(key, axis=1, kind="stable"), axis=1).astype(np.int32)


def _split_cuts(blocks, moves, *, ep, local, slots, interpret, walk=None):
    """`replica_split`'s cut of every copy in ``moves``, [k] places in its
    walk of the token blocks (`split_walk`; block order without one), from
    the batch's routed ids in token blocks ``blocks`` [nb, SPLIT_BLOCK * K]
    (padding routes -1)."""
    rep_e = moves[0::2]
    k = rep_e.shape[0]
    nb = blocks.shape[0]
    # Each rank's routes (negative ids match no rank) and, per token block,
    # each copy's expert's routes: one-hots over the ranks and the copies.
    home = jnp.where(blocks >= 0, blocks // local, -1)
    load = jnp.sum(home[..., None] == jnp.arange(ep), axis=(0, 1), dtype=jnp.int32)
    hist = jnp.sum(blocks[..., None] == rep_e, axis=1, dtype=jnp.int32)  # [nb, k]
    if walk is None:
        suf = jnp.concatenate(
            [jnp.cumsum(hist[::-1], axis=0)[::-1], jnp.zeros((1, k), jnp.int32)]
        )  # [nb + 1, k]
    else:
        # walk is static: the suffix sums are one batched matmul with a 0/1
        # matrix built from it (a [k, nb] constant, not a [k, nb + 1, nb]
        # one), exact at full f32 precision.
        place = jnp.arange(nb + 1, dtype=jnp.int32)[None, :, None]
        tail = (jnp.asarray(walk)[:, None, :] >= place).astype(jnp.float32)
        suf = jnp.einsum(
            "icb,bi->ci",
            tail,
            hist.astype(jnp.float32),
            precision=lax.Precision.HIGHEST,
        )
        suf = jnp.round(suf).astype(jnp.int32)  # [nb + 1, k]
    percent = SPLIT_TAKE_PERCENT if walk is None else SPLIT_WALK_TAKE_PERCENT
    if jax.default_backend() != "tpu" and not interpret:
        return _split_cuts_reference(
            load, suf, moves, local=local, slots=slots, percent=percent
        )
    # Take order: most routes first, ties in table order (the reference's
    # stable argsort), as each copy's rank among the copies.
    tot = suf[0]
    idx = jnp.arange(k, dtype=jnp.int32)
    ahead = (tot[None, :] > tot[:, None]) | (
        (tot[None, :] == tot[:, None]) & (idx[None, :] < idx[:, None])
    )
    rank = jnp.sum(ahead, axis=1, dtype=jnp.int32)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    return pl.pallas_call(
        functools.partial(
            _split_kernel, local=local, slots=slots, k=k, nb=nb, percent=percent
        ),
        out_shape=jax.ShapeDtypeStruct((k,), jnp.int32),
        in_specs=[smem, smem, smem, smem],
        out_specs=smem,
        scratch_shapes=[pltpu.SMEM((ep,), jnp.int32), pltpu.SMEM((k,), jnp.int32)],
        interpret=interpret,
        name="moe_replica_split",
    )(load, suf.reshape(-1), moves, rank)


def _split_routes(ids, first_token, cut, moves, *, local, slots, walk=None):
    """Physical slot ids of the routes ``ids`` [t, K] of tokens
    ``first_token`` + [0, t) under the copies' cuts ``cut`` (places in
    ``walk``, as `_split_cuts`)."""
    rep_e, rep_p = moves[0::2], moves[1::2]
    t = ids.shape[0]
    token = first_token + jnp.arange(t, dtype=jnp.int32)
    block = token // SPLIT_BLOCK
    if walk is None:
        taken = block[:, None] >= cut  # [t, k]: the copy takes the token's routes
    elif t % SPLIT_BLOCK == 0:
        # The rows' blocks are a contiguous run (first_token is a multiple
        # of t): a slice, not a per-token gather.
        run = lax.dynamic_slice(
            jnp.asarray(walk) >= cut[:, None],
            (0, first_token // SPLIT_BLOCK),
            (cut.shape[0], t // SPLIT_BLOCK),
        )
        taken = jnp.repeat(run, SPLIT_BLOCK, axis=1).T
    else:
        one_hot = block[:, None] == jnp.arange(walk.shape[1], dtype=jnp.int32)
        hits = jnp.dot(
            one_hot.astype(jnp.float32),
            (jnp.asarray(walk) >= cut[:, None]).T.astype(jnp.float32),
        )
        taken = hits > 0.5
    # Per route, its expert's copy (at most one copy per expert).
    hot = ids[..., None] == rep_e
    take = jnp.any(hot & taken[:, None, :], axis=-1)
    rep_r = jnp.sum(jnp.where(hot, rep_p + 1, 0), axis=-1) - 1
    return jnp.where(take, rep_r, _native(ids, local=local, slots=slots))


def _token_blocks(ids_flat, num_tokens, topk):
    """Routed ids in token order [num_tokens * topk] as [nb, SPLIT_BLOCK *
    topk] token blocks, the last padded with -1."""
    nb = -(-num_tokens // SPLIT_BLOCK)
    pad = (nb * SPLIT_BLOCK - num_tokens) * topk
    return jnp.pad(ids_flat, (0, pad), constant_values=-1).reshape(nb, -1)


@functools.partial(
    jax.jit, static_argnames=("num_experts", "ep", "local", "slots", "interpret")
)
def replica_split(
    ids: jax.Array,
    moves: jax.Array,
    *,
    num_experts: int,
    ep: int,
    local: int,
    slots: int,
    interpret: bool = False,
) -> jax.Array:
    """Physical slot ids ``[T, K]`` for logical routed ids ``[T, K]`` of a
    batch whose grouped matmuls are compute bound, where a rank's time
    follows its routed rows and the combine after the layer waits for the
    busiest rank.

    Every route starts on its expert's native copy. The copies of
    ``moves`` (`moves_table`, at most one per expert) are then taken in
    order of their expert's routes, most first: a copy takes the expert's
    routes of the tokens from a cut on, about as many as halve the routes
    its rank has fewer than the expert's home rank (`_split_take`; none when
    it has no fewer). Cuts fall on SPLIT_BLOCK-token boundaries, the earliest
    whose tail is at most that. The result is a function of the routed ids
    alone, identical on every rank; each (token, expert) pair is computed
    once, on one of the expert's copies. Negative ids come back as ``-1``.
    """
    del num_experts  # in ``moves``; kept for replica_moves' op signature
    num_tokens, topk = ids.shape
    ids = ids.astype(jnp.int32)
    moves = moves.astype(jnp.int32)
    blocks = _token_blocks(ids.reshape(-1), num_tokens, topk)
    cut = _split_cuts(
        blocks, moves, ep=ep, local=local, slots=slots, interpret=interpret
    )
    return _split_routes(ids, 0, cut, moves, local=local, slots=slots)


@functools.partial(
    jax.jit,
    static_argnames=("num_experts", "ep", "local", "slots", "interpret", "walk"),
)
def replica_split_rows(
    all_ids: jax.Array,
    ids: jax.Array,
    rank: jax.Array,
    moves: jax.Array,
    *,
    num_experts: int,
    ep: int,
    local: int,
    slots: int,
    interpret: bool = False,
    walk: tuple | None = None,
) -> jax.Array:
    """`replica_split` of a batch split over ranks in equal token blocks,
    for one rank's routes: ``ids`` [t, K] are the routes of tokens ``rank``
    * t + [0, t), and ``all_ids`` every rank's, in rank order and token
    order, in any shape -- [ep, t * K] as a gather of each rank's [1, t * K]
    gives them, so no [T, K] layout (K live lanes in each 128-lane row) is
    built. The cuts take the whole batch; the per-route remap only these
    t * K routes. Returns their physical slot ids [t, K]. With ``walk`` =
    (the move table, [ep][ep] chip links between ranks) as static tuples --
    ``moves`` must hold that table -- each copy cuts its own walk of the
    blocks (`split_walk`) and takes SPLIT_WALK_TAKE_PERCENT of the gap."""
    del num_experts
    t, topk = ids.shape
    moves = moves.astype(jnp.int32)
    num_tokens = all_ids.size // topk
    blocks = _token_blocks(all_ids.astype(jnp.int32).reshape(-1), num_tokens, topk)
    if walk is not None:
        walk = split_walk(*walk, num_tokens=num_tokens, ep=ep, local=local, slots=slots)
    cut = _split_cuts(
        blocks, moves, ep=ep, local=local, slots=slots, interpret=interpret, walk=walk
    )
    first = rank.reshape(()).astype(jnp.int32) * t
    return _split_routes(
        ids.astype(jnp.int32), first, cut, moves, local=local, slots=slots, walk=walk
    )
