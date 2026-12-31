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
"""Routes a GMM MoE step over the replica slots FUSED_MOE_DECODE_REPLICAS arms.

Under expert parallelism every rank runs the routes of its own block of E
experts, and the MoE output all-reduce waits for the rank with the most routed
rows. With R replica slots, local expert j < R of block b is also held by block
replica_holder_block(b, j, n) in its slot j. Each step, every rank counts the
routes per expert, moves whole replicated experts between their two holders
where that lowers the busier holder's rows (as _balance_replicas does for the
decode kernel's touched experts), and keeps the routes it then holds.

Every rank must see bitwise-identical routing (TP attention gives each rank
the same tokens), so that every rank makes the same moves and each route runs
on exactly one rank.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from .fused_moe_decode_kernel import replica_holder_block

# Up to this many routed rows, an expert's FP8 GMMs take as long as streaming
# its weights. On tpu7x at GLM-5.3-Flash's EP8 expert shapes the two GMMs
# streamed an expert in about 11 us and computed about 0.05 us per row, and
# the SparseCore dispatch and combine took about 0.04 us per row.
_WEIGHT_BOUND_ROWS = 256
# Greedy passes over the replicated experts. On log-normal expert popularity
# (sigma 1.2) over 8 x 36 experts with 18 replicas per rank, the busiest
# rank's cost over the mean falls from 1.37x to 1.09x after one pass and to
# 1.04x after two (NumPy model of this rule, 200 draws of 65,536 routes).
_PASSES = 2
# Move flags per int32 word (sign bit unused).
_WORD_BITS = 31


def _words(r: int) -> int:
    """int32 words holding one block's r move flags."""
    return -(-r // _WORD_BITS)


def _owner_and_slot(ids: jax.Array, e: int) -> tuple[jax.Array, jax.Array]:
    """(ids // e, ids % e) for non-negative ids, without floor_divide's sign
    fix-ups (e.g. the block and local expert of global expert ids)."""
    owner = lax.div(ids, jnp.int32(e))
    return owner, ids - owner * e


def expert_counts(
    ids: jax.Array, valid: jax.Array | None, *, n: int, e: int
) -> jax.Array:
    """Routes per global expert, int32 [n * e], over flat route `ids`,
    counting `valid` routes only.

    The [n, e] histogram is one MXU contraction of the block and in-block
    one-hots: exact, since every count is below 2**24."""
    block, j = _owner_and_slot(ids, e)
    block_hot = block[:, None] == jnp.arange(n, dtype=ids.dtype)
    if valid is not None:
        block_hot &= valid[:, None]
    j_hot = j[:, None] == jnp.arange(e, dtype=ids.dtype)
    counts = jnp.einsum(
        "rb,rj->bj",
        block_hot.astype(jnp.bfloat16),
        j_hot.astype(jnp.bfloat16),
        preferred_element_type=jnp.float32,
    )
    return counts.astype(jnp.int32).reshape(-1)


def balance_replicas(counts, *, n: int, e: int, r: int) -> list:
    """moved[b * W + j // 31], bit j % 31 set (W = _words(r)): block b's
    replicated expert j runs on its holder.

    counts[g] are routes per global expert g (int32 scalars). An expert with
    r > 0 rows costs r + max(r, _WEIGHT_BOUND_ROWS): its SparseCore traffic
    plus its GMMs. Each visit moves a replicated expert to (or back from) its
    other holder when that leaves the two holders' costs closer: every move
    lowers the larger one. Straight-line scalar code: every visit's expert and
    holders are static."""
    cost = [
        [
            jnp.where(
                counts[b * e + j] > 0,
                counts[b * e + j] + jnp.maximum(counts[b * e + j], _WEIGHT_BOUND_ROWS),
                0,
            ).astype(jnp.int32)
            for j in range(e)
        ]
        for b in range(n)
    ]
    loads = [functools.reduce(lambda a, c: a + c, row) for row in cost]
    flags = [[jnp.int32(0)] * r for _ in range(n)]
    for _ in range(_PASSES):
        for b in range(n):
            for j in range(r):
                other = replica_holder_block(b, j, n)
                away = flags[b][j] != 0
                src = jnp.where(away, loads[other], loads[b])
                dst = jnp.where(away, loads[b], loads[other])
                c = cost[b][j]
                move = (c > 0) & (dst + c < src)
                # +c to block b when the expert comes back, -c when it leaves.
                delta = jnp.where(move, jnp.where(away, c, -c), 0).astype(jnp.int32)
                loads[b] = loads[b] + delta
                loads[other] = loads[other] - delta
                flags[b][j] = jnp.where(move, 1 - flags[b][j], flags[b][j])
    return [
        functools.reduce(
            lambda word, j, b=b: word | (flags[b][j] << (j % _WORD_BITS)),
            range(w * _WORD_BITS, min(r, (w + 1) * _WORD_BITS)),
            jnp.int32(0),
        )
        for b in range(n)
        for w in range(_words(r))
    ]


def _balance_kernel(counts_ref, moved_ref, *, n, e, r):
    moved = balance_replicas([counts_ref[g] for g in range(n * e)], n=n, e=e, r=r)
    for i, word in enumerate(moved):
        moved_ref[i] = word


def replica_moves(counts: jax.Array, *, n: int, e: int, r: int) -> jax.Array:
    """int32 [n * _words(r)]: balance_replicas of counts [n * e], on the
    scalar core."""
    return pl.pallas_call(
        functools.partial(_balance_kernel, n=n, e=e, r=r),
        out_shape=jax.ShapeDtypeStruct((n * _words(r),), jnp.int32),
        in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.SMEM),
        name="moe_replica_balance",
    )(counts)


def local_slots(
    ids: jax.Array, moved: jax.Array, block: jax.Array, *, n: int, e: int, r: int
) -> jax.Array:
    """Each route's slot on the rank holding `block`: local expert j in [0, e)
    when it runs there, replica slot e + j when that rank holds the moved
    expert j of another block, else -1 (also for a negative id). Elementwise
    on global expert ids."""
    owner, j = _owner_and_slot(ids, e)
    word_of_j, bit = _owner_and_slot(j, _WORD_BITS)
    n_words = _words(r)
    words = jnp.zeros_like(ids)
    for b in range(n):
        for w in range(n_words):
            hit = owner == b if n_words == 1 else (owner == b) & (word_of_j == w)
            words = jnp.where(hit, moved[b * n_words + w], words)
    routed = ids >= 0
    replicated = routed & (j < r)
    away = replicated & (((words >> jnp.where(replicated, bit, 0)) & 1) == 1)
    own = routed & (owner == block) & ~away
    held = away & (replica_holder_block(owner, j, n) == block)
    return jnp.where(own, j, jnp.where(held, e + j, -1)).astype(jnp.int32)


def route_with_replicas(
    ids: jax.Array,
    valid: jax.Array | None,
    block: jax.Array,
    *,
    n: int,
    e: int,
    r: int,
) -> jax.Array:
    """local_slots of this step's balanced moves (see the module docstring),
    over flat route ids and validity: flat [T * topk] arrays keep XLA from
    relayouting the lane-narrow [T, topk] form for each consumer."""
    moved = replica_moves(expert_counts(ids, valid, n=n, e=e), n=n, e=e, r=r)
    # Materialized once: XLA would otherwise recompute this elementwise chain
    # inside each of the routing glue's four consumer fusions (~6 us each).
    return lax.optimization_barrier(local_slots(ids, moved, block, n=n, e=e, r=r))
