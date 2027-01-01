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
"""EP decode MoE routing prep as one kernel (TPU_MOE_ROUTE_PREP).

On the dense one-hot EP path (`fused_moe_gmm.prepare_routed_gmm_inputs` and
`moe_gmm`'s one-hot combine) the step between the replica remap and the
expert kernel is ~20 tiny XLA ops at c16 decode: the local-id remap, the
counting sort (3 contractions, 2 reductions), lane relayouts of the [T, topk]
arrays, the group-size slice and the combine/permute one-hot fusion, whose
combine output lives in HBM across the expert kernel. Each costs 0.07-0.7 us
of fixed launch and HBM write latency. This kernel computes the same values
in VMEM in one call:

  * ``perm`` bf16 [T, M]: ``perm[t, m] = 1`` iff a route of token t lands on
    sorted row m (the one-hot permute is ``perm.T @ hidden``);
  * ``comb`` bf16 [T, M]: the combine matrix, ``comb[t, m] = w`` of that route
    (0 for routes off this rank);
  * ``sizes`` int32 [1, G]: rows per local expert.

Routes are ordered as the stable sort by local expert id with the routes off
this rank last, exactly `_counting_sort_positions`: the sorted row of route i
is the number of routes whose key is smaller, plus the routes before i with
the same key. Every value is an integer count or a copied weight, so the
result is bit-identical to the XLA path.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_LANE = 128


def supported(num_tokens: int, topk: int, num_groups: int) -> bool:
    rows = num_tokens * topk
    return (
        num_tokens % 8 == 0
        and topk >= 1
        and 0 < rows <= 512
        and num_groups + 2 <= _LANE
    )


def _kernel(
    start_ref,
    ids_ref,
    w_ref,
    perm_ref,
    comb_ref,
    sizes_ref,
    key_sc,
    w_sc,
    *,
    topk,
    groups,
):
    rows = ids_ref.shape[0]
    mp = key_sc.shape[0]
    num_tokens = perm_ref.shape[0]
    start = start_ref[0]
    ids = ids_ref[...]
    w = w_ref[...]
    local = ids - start
    valid = jnp.logical_and(local >= 0, local < groups)
    # Padding routes (rows past M) get a key above the sentinel: they sort
    # after every real route and are never counted before one.
    key_sc[...] = jnp.full((mp, 1), groups + 1, jnp.int32)
    key_sc[pl.ds(0, rows), :] = jnp.where(valid, local, groups)
    w_sc[...] = jnp.zeros((mp, 1), jnp.float32)
    # fused_moe_func zeroes non-finite weights (one-hot path), then the
    # weights of routes off this rank.
    w_sc[pl.ds(0, rows), :] = jnp.where(
        jnp.logical_and(valid, jnp.isfinite(w)), w, jnp.zeros_like(w)
    )
    key = key_sc[...]  # [Mp, 1], route i on sublane i
    wv = w_sc[...]
    sub = jax.lax.broadcasted_iota(jnp.int32, (mp, mp), 0)
    lane = jax.lax.broadcasted_iota(jnp.int32, (mp, mp), 1)
    keyf = key.astype(jnp.float32)
    # The keys along lanes: a masked sublane reduction (exact small ints).
    key_row = jnp.sum(
        jnp.where(sub == lane, jnp.broadcast_to(keyf, (mp, mp)), 0.0),
        axis=0,
        keepdims=True,
    ).astype(jnp.int32)  # [1, Mp]
    before = jnp.logical_or(key_row < key, jnp.logical_and(key_row == key, lane < sub))
    pos = jnp.sum(before.astype(jnp.float32), axis=1, keepdims=True).astype(
        jnp.int32
    )  # [Mp, 1]: sorted row of route i
    hit = pos == lane  # [route, sorted row]
    # Token t owns routes [t * topk, (t + 1) * topk).
    tsub = jax.lax.broadcasted_iota(jnp.int32, (num_tokens, mp), 0)
    tlane = jax.lax.broadcasted_iota(jnp.int32, (num_tokens, mp), 1)
    own = jnp.logical_and(tlane >= tsub * topk, tlane < (tsub + 1) * topk)
    own = own.astype(jnp.bfloat16)
    # One nonzero product per output (sorted rows are a permutation), and the
    # weights are bf16 values: both contractions are exact.
    perm = jnp.dot(own, hit.astype(jnp.bfloat16), preferred_element_type=jnp.float32)
    comb = jnp.dot(
        own,
        jnp.where(hit, jnp.broadcast_to(wv, (mp, mp)), 0.0).astype(jnp.bfloat16),
        preferred_element_type=jnp.float32,
    )
    perm_ref[...] = perm[:, :rows].astype(perm_ref.dtype)
    comb_ref[...] = comb[:, :rows].astype(comb_ref.dtype)
    gl = jax.lax.broadcasted_iota(jnp.int32, (mp, _LANE), 1)
    counts = jnp.sum(
        (jnp.broadcast_to(key, (mp, _LANE)) == gl).astype(jnp.float32),
        axis=0,
        keepdims=True,
    ).astype(jnp.int32)  # [1, 128]
    sizes_ref[...] = counts[:, :groups]


@functools.partial(jax.jit, static_argnames=("num_groups", "interpret"))
def route_prep(
    ids: jax.Array,
    weights: jax.Array,
    experts_start: jax.Array,
    *,
    num_groups: int,
    interpret: bool | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``ids`` int32 [T, topk] physical expert ids (negative = no route),
    ``weights`` bf16 [T, topk], ``experts_start`` int32 scalar: this rank's
    first expert. Returns (perm, comb, sizes): bf16 [T, M], bf16 [T, M],
    int32 [G] (see the module docstring)."""
    num_tokens, topk = ids.shape
    rows = num_tokens * topk
    if (
        interpret is None
    ):  # CPU tests run it interpreted; False forces Mosaic (deviceless AOT)
        interpret = jax.default_backend() != "tpu"
    mp = pl.cdiv(rows, _LANE) * _LANE
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    perm, comb, sizes = pl.pallas_call(
        functools.partial(_kernel, topk=topk, groups=num_groups),
        out_shape=(
            jax.ShapeDtypeStruct((num_tokens, rows), weights.dtype),
            jax.ShapeDtypeStruct((num_tokens, rows), weights.dtype),
            jax.ShapeDtypeStruct((1, num_groups), jnp.int32),
        ),
        in_specs=[smem, vmem, vmem],
        out_specs=(vmem, vmem, vmem),
        scratch_shapes=[
            pltpu.VMEM((mp, 1), jnp.int32),
            pltpu.VMEM((mp, 1), jnp.float32),
        ],
        interpret=interpret,
        name=f"moe_route_prep-t_{num_tokens}-k_{topk}-g_{num_groups}",
    )(
        jnp.reshape(experts_start, (1,)).astype(jnp.int32),
        ids.reshape(rows, 1).astype(jnp.int32),
        weights.reshape(rows, 1).astype(jnp.float32),
    )
    return perm, comb, sizes.reshape(num_groups)
