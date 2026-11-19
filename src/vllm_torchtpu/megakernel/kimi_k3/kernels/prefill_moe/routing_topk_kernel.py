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
"""Row-parallel top-16 routing with in-kernel renormalization."""

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

SELECT_CHUNK = 16  # expert rows per register accumulator in a selection sweep


def _first(a, b):
    """Of two (score, expert) pairs, the higher score, the lower expert on a tie."""
    take = (b[0] > a[0]) | ((b[0] == a[0]) & (b[1] < a[1]))
    return jnp.where(take, b[0], a[0]), jnp.where(take, b[1], a[1])


def top16_sweep(values_t, remaining_t, experts_of, winner):
    """One expert-major selection sweep over ``[experts, 128]`` refs: drop
    ``winner`` (``[1, 128]``; None: none yet) from the remaining scores and
    return the next winner and the dropped expert's value. ``experts_of(c)``:
    the expert IDs of chunk ``c``'s ``SELECT_CHUNK`` rows."""
    experts = values_t.shape[0]

    def chunk(c):
        return pl.ds(c * SELECT_CHUNK, SELECT_CHUNK)

    best = expert = None
    picked = jnp.zeros((SELECT_CHUNK, 128), jnp.float32)
    for c in range(experts // SELECT_CHUNK):
        ids, rest = experts_of(c), remaining_t[chunk(c), :]
        if winner is not None:
            mask = ids == winner
            picked = jnp.where(mask, values_t[chunk(c), :], picked)
            rest = jnp.where(mask, -jnp.inf, rest)
            remaining_t[chunk(c), :] = rest
        if best is None:
            best, expert = rest, ids
        else:  # chunks ascend in expert, so a tie keeps the lower one
            higher = rest > best
            best, expert = jnp.where(higher, rest, best), jnp.where(higher, ids, expert)
    pair = (best, expert)
    while pair[0].shape[0] > 1:
        half = pair[0].shape[0] // 2
        pair = _first((pair[0][:half], pair[1][:half]), (pair[0][half:], pair[1][half:]))
    # One expert matches per token: the sum is its value exactly.
    return pair[1], jnp.sum(picked, axis=0, keepdims=True)


def renormalize_top16(probs_ref):
    """Renormalize ``[128, 16]`` token-major, so each row's sum keeps its order."""
    probs = probs_ref[...]
    probs /= jnp.maximum(probs.sum(axis=1, keepdims=True), 1e-30)
    probs_ref[...] = probs


def select_top16(raw, bias):
    rows, experts = raw.shape
    if experts != 896 or rows % 128:
        raise ValueError("Expected whole row tiles and 896 experts")
    if experts % SELECT_CHUNK or SELECT_CHUNK & (SELECT_CHUNK - 1):
        raise ValueError("SELECT_CHUNK must be a power of two dividing the experts")

    def kernel(raw_ref, bias_ref, ids_out, probs_out, values_t, remaining_t, experts_t):
        # Expert-major: a sweep's maxima and minima over experts are
        # elementwise across vregs, not a cross-lane reduction per pick.
        values = raw_ref[...]
        scores = values + bias_ref[...]
        values_t[...] = values.T
        remaining_t[...] = scores.T
        experts_t[...] = lax.broadcasted_iota(jnp.int32, (experts, 128), 0)
        slots = lax.broadcasted_iota(jnp.int32, (16, 128), 0)

        def sweep(winner):
            return top16_sweep(values_t, remaining_t,
                               lambda c: experts_t[pl.ds(c * SELECT_CHUNK, SELECT_CHUNK), :], winner)

        def select(i, state):
            winner, ids, probs = state
            following, prob = sweep(winner)
            return following, jnp.where(slots == i, winner, ids), jnp.where(slots == i, prob, probs)

        _, ids, probs = lax.fori_loop(
            0,
            16,
            select,
            (
                sweep(None)[0],
                jnp.zeros((16, 128), jnp.int32),
                jnp.zeros((16, 128), jnp.float32),
            ),
        )
        ids_out[...] = ids.T
        probs_out[...] = probs.T
        renormalize_top16(probs_out)

    ids, probs = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((rows, 16), jnp.int32),
            jax.ShapeDtypeStruct((rows, 16), jnp.float32),
        ),
        grid=(rows // 128,),
        in_specs=(
            pl.BlockSpec((128, experts), lambda i: (i, 0)),
            pl.BlockSpec((1, experts), lambda i: (0, 0)),
        ),
        out_specs=(pl.BlockSpec((128, 16), lambda i: (i, 0)),) * 2,
        scratch_shapes=(
            pltpu.VMEM((experts, 128), jnp.float32),
            pltpu.VMEM((experts, 128), jnp.float32),
            pltpu.VMEM((experts, 128), jnp.int32),
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        name=f"route_top16_m{128}_norm{int(True)}",
    )(raw, bias)
    return (ids, probs)
