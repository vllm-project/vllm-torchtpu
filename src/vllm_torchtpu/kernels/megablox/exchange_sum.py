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
"""Per-token sums of the ragged EP exchange's expert output rows.

The streamed and owner combines (``layers.core.ragged_a2a_moe``) receive one
unweighted output row per route; these kernels weight and add a token's rows
with the arithmetic of the returned-partials combine, streaming each token's
rows through VMEM once. The route tables are scalar-prefetched into SMEM:
[K, S] int32 or f32 each, per route position ``j`` (the caller's order) of
token ``t``.
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.megablox.gmm_v2 import owner_token_sum


def sum_tokens_per_step(num_tokens: int) -> int:
    """Tokens per grid step of the sum kernels: a divisor of the token
    count, at most 8."""
    return max(d for d in range(1, 9) if num_tokens % d == 0)


def _token_blocks(tb: int, row_shape: tuple[int, ...], rows: int):
    """Block of ``rows`` route rows x ``tb`` tokens, and of ``tb`` sums."""
    zeros = (0,) * len(row_shape)
    return (
        pl.BlockSpec((rows, tb) + row_shape, lambda g, *_: (0, g) + zeros),
        pl.BlockSpec((tb,) + row_shape, lambda g, *_: (g,) + zeros),
    )


def sender_sum(
    member_s: jax.Array,
    valid_s: jax.Array,
    weight_s: jax.Array,
    rows: jax.Array,
    *,
    dp_size: int,
    dtype,
) -> jax.Array:
    """Each token's sum of the expert outputs its routes got back.

    ``member_s`` [K, S] int32: the DP member serving route position ``j``
    (``dp_size``: none), with each member's positions adjacent and the
    members in DP order; ``valid_s`` [K, S] int32: whether an output came
    back for it; ``weight_s`` [K, S] f32: its routing weight. ``rows``
    [K, S, *row_shape]: position ``j``'s unweighted output row (rows with no
    output are never read into the sum). As the combine of the returned
    partials: per member, its routes weighted and summed in f32 and rounded
    once to ``dtype``; then the members' partials summed in f32 in DP order
    and rounded once. Returns [S, *row_shape] in ``dtype``.
    """
    topk, num_tokens = member_s.shape
    row_shape = rows.shape[2:]
    tb = sum_tokens_per_step(num_tokens)

    def kernel(member_ref, valid_ref, weight_ref, rows_ref, out_ref):
        base = pl.program_id(0) * tb
        for i in range(tb):
            t = base + i
            acc = jnp.zeros(row_shape, jnp.float32)
            out = jnp.zeros(row_shape, jnp.float32)
            for j in range(topk):
                m = member_ref[j, t]
                w = weight_ref[j, t]
                row = rows_ref[j, i].astype(jnp.float32)
                prod = jnp.where(valid_ref[j, t] != 0, w * row, 0.0)
                if j:
                    acc = jnp.where(m == member_ref[j - 1, t], acc, 0.0)
                acc = acc + prod
                end = m < dp_size
                if j + 1 < topk:
                    end = jnp.logical_and(end, member_ref[j + 1, t] != m)
                # The rounding a returned partial gets in memory.
                out = out + jnp.where(end, acc.astype(dtype).astype(jnp.float32), 0.0)
            out_ref[i] = out.astype(out_ref.dtype)

    in_spec, out_spec = _token_blocks(tb, row_shape, topk)
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((num_tokens,) + row_shape, dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(num_tokens // tb,),
            in_specs=[in_spec],
            out_specs=out_spec,
        ),
        name="ragged_a2a_sender_sum",
    )(member_s, valid_s, weight_s, rows)


def owner_sum(
    tp_s: jax.Array,
    dp_s: jax.Array,
    sent_s: jax.Array,
    weight_s: jax.Array,
    rows: jax.Array,
    shared: jax.Array | None = None,
    *,
    tp_size: int,
    dtype,
) -> jax.Array:
    """Each owned token's MoE output from all of its routes, summed by
    `owner_token_sum`.

    The [K, S] tables hold, per owner-order route position ``j``: the TP rank
    of its expert (``tp_size``: none), its DP position, whether an output
    comes for it (int32) and its weight in f32. ``rows`` [K, S, *row_shape]:
    position ``j``'s unweighted output row. ``shared`` [tp, S, *row_shape]:
    TP rank ``r``'s shared-expert partial of each owned token, or None.
    Returns [S, *row_shape] in ``dtype``.
    """
    topk, num_tokens = tp_s.shape
    row_shape = rows.shape[2:]
    tb = sum_tokens_per_step(num_tokens)

    def kernel(tp_ref, dp_ref, sent_ref, weight_ref, rows_ref, *rest):
        shared_ref = None
        if shared is None:
            (out_ref,) = rest
        else:
            shared_ref, out_ref = rest
        base = pl.program_id(0) * tb
        for i in range(tb):
            out = owner_token_sum(
                tp_ref,
                dp_ref,
                sent_ref,
                weight_ref,
                base + i,
                lambda j, i=i: rows_ref[j, i],
                None if shared_ref is None else (lambda r, i=i: shared_ref[r, i]),
                topk=topk,
                tp_size=tp_size,
                dtype=dtype,
                row_shape=row_shape,
            )
            out_ref[i] = out.astype(out_ref.dtype)

    rows_spec, out_spec = _token_blocks(tb, row_shape, topk)
    in_specs = [rows_spec]
    operands = [rows]
    if shared is not None:
        in_specs.append(_token_blocks(tb, row_shape, tp_size)[0])
        operands.append(shared)
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((num_tokens,) + row_shape, dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            grid=(num_tokens // tb,),
            in_specs=in_specs,
            out_specs=out_spec,
        ),
        name="ragged_a2a_owner_sum" + ("_shared" if shared is not None else ""),
    )(tp_s, dp_s, sent_s, weight_s, *operands)
