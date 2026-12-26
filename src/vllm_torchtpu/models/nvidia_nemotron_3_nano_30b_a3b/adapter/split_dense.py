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
"""An MoE layer's routing and dense experts on the rank's own rows, beside its
norm's all-gather, on buckets whose residual stream is split
(`sequence_parallel`).

There an MoE layer's input arrives through its norm's all-gather, which the
SparseCores run while the TensorCore waits for it. The router, the shared
expert and the fixed hot experts of a layer that has them
(`decode_experts.HOT_EXPERTS`) read every token, and the dense experts hold
1/n of their intermediate dim per rank (TP), so all of them ran after the
all-gather, on the layer's critical path. Here each rank routes its own rows
(`route`) and, with the dense experts' whole weights on every rank
(`full_weights_body`, once at load), computes their output for those rows
(`dense`): the same FLOPs, from the rows the norm hands to the all-gather, so
they run while it is in flight. The routing travels in the all-gather beside
the rows (`pack_routing`), and the dense output joins the rank's residual rows,
which the next norm adds to the sum of the routed partials.

A hot expert's routing weight multiplies its output (after the down
projection) instead of its activation, and the dense output is rounded into
the residual before the routed sum joins it, so the layer is not bit-identical
to `decode_experts`' path.
"""

import jax
import jax.numpy as jnp
from jax import lax

from vllm_torchtpu.kernels.router_topk import router_topk_biased
from vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b.kernels.tp_decode_moe import (
    shared_expert,
)

LANES = 128


def round_to_bf16(v):
    return lax.reduce_precision(v, exponent_bits=8, mantissa_bits=7)


def combine(shared, routed, scale: float):
    """bf16(shared + bf16(scale * routed)), as the served program computes
    vLLM's `routed *= scale; shared + routed` in bf16: the product rounded to
    bf16 explicitly, so no excess precision carries into the sum."""
    scaled = round_to_bf16(routed.astype(jnp.float32) * scale)
    return (shared.astype(jnp.float32) + scaled).astype(shared.dtype)


def hot_weights(
    topk_weights: jax.Array, topk_ids: jax.Array, ids: tuple[int, ...] | jax.Array
) -> jax.Array:
    """[T, k]: each token's routing weight for each of experts `ids`, 0 for
    an expert it did not pick."""
    weights = topk_weights.astype(jnp.float32)
    return jnp.stack(
        [jnp.sum(jnp.where(topk_ids == e, weights, 0), axis=1) for e in ids],
        axis=1,
    )


def full_weights_body(shared_up, shared_down, w1_decode, w2_decode, *, axis, slots):
    """Inside shard_map over `axis`: every rank's whole copy of the shared
    expert (up [S, H] transposed, down [S, H]) and of the experts at copy
    `slots` (up [k * n * w, H] transposed, down [k, n * w, H]), all-gathered
    from the ranks' TP slices (`shared_up` [H, S / n], `shared_down`
    [S / n, H]; the decode copy's `w1_decode` [E, H, >= w], `w2_decode`
    [E, w, H]). Up and down slices are gathered in the same mesh order, so
    each intermediate column meets its own down row; columns past the
    intermediate size are zero in both."""

    def gather(x):
        return lax.all_gather(x, axis, axis=x.ndim - 2, tiled=True)

    weights = [gather(shared_up.T), gather(shared_down)]
    if slots:
        w = w2_decode.shape[1]
        up = jnp.stack([w1_decode[s, :, :w].T for s in slots])
        down = jnp.stack([w2_decode[s] for s in slots])
        weights += [gather(up).reshape(-1, up.shape[-1]), gather(down)]
    return tuple(weights)


def route(x, gate_weight, bias, *, topk: int, weight_scale: float):
    """Routing of rows `x` [m, H] as vLLM's gate and `moe_routing.select_experts`
    route NemotronH: float32 logits of the [E, H] gate, sigmoid scores,
    top-k of score + bias (`router_topk_biased`) weighted by score,
    renormalized and scaled by `weight_scale`, weights in bf16."""
    f32 = jnp.float32
    nt = (((1,), (1,)), ((), ()))
    logits = lax.dot_general(x.astype(f32), gate_weight, nt, preferred_element_type=f32)
    scores = 1.0 / (jnp.exp(-logits) + 1.0)
    weights, ids = router_topk_biased(scores, bias, topk)
    weights = weights / jnp.maximum(weights.sum(axis=-1, keepdims=True), 1e-20)
    if weight_scale != 1.0:
        weights = weights * weight_scale
    return weights.astype(x.dtype), ids.astype(jnp.int32)


def packed_width(hidden: int, topk: int) -> int:
    """Columns of `pack_routing`'s rows: hidden, then the top-k ids and
    weights, padded to whole lane tiles."""
    return -(-(hidden + 2 * topk) // LANES) * LANES


def pack_routing(x, topk_weights, topk_ids):
    """Rows `x` [m, H] (bf16) with their top-k ids and weights appended as
    bf16 columns (ids below 256 are exact in bf16), padded to whole lane
    tiles, as int32 row pairs ([m / 2, packed_width], `to_pairs`): one array
    for one all-gather, in the layout the EP dispatch's SparseCore gather
    reads 16-bit rows (`ragged_gather_v2_row_pairs`), so it needs no
    relayout copy."""
    m, hidden = x.shape
    extra = jnp.concatenate([topk_ids.astype(x.dtype), topk_weights.astype(x.dtype)], 1)
    pad = packed_width(hidden, topk_ids.shape[1]) - hidden - extra.shape[1]
    return to_pairs(jnp.concatenate([x, extra, jnp.zeros((m, pad), x.dtype)], axis=1))


def to_pairs(rows):
    """16-bit `rows` [m, c] as int32 row pairs [m / 2, c]: word p holds row p
    in its low half and row m / 2 + p in its high half (contiguous halves:
    one elementwise pass, where even/odd rows cost XLA strided copies)."""
    if rows.shape[0] % 2:
        raise ValueError(f"row pairs need an even row count, got {rows.shape[0]}")
    half = rows.shape[0] // 2

    def bits(r):
        return lax.bitcast_convert_type(r, jnp.uint16).astype(jnp.uint32)

    pairs = bits(rows[:half]) | (bits(rows[half:]) << 16)
    return lax.bitcast_convert_type(pairs, jnp.int32)


def from_pairs(pairs, half: int, dtype=jnp.bfloat16):
    """The rows of `to_pairs` blocks of `half` pairs each, [2 * pairs, c]."""
    p, c = pairs.shape
    halves = lax.bitcast_convert_type(pairs, dtype)  # [p, c, 2]: low, high
    blocks = halves.reshape(p // half, half, c, 2).transpose(0, 3, 1, 2)
    return blocks.reshape(2 * p, c)


def unpack_routing(pairs, hidden: int, topk: int, half: int):
    """`pack_routing`'s top-k weights and top-k ids (int32), [rows, topk], of
    `to_pairs` blocks of `half` pairs."""
    extra = from_pairs(pairs[:, hidden : hidden + 2 * topk], half)
    return extra[:, topk:], extra[:, :topk].astype(jnp.int32)


def as_token_rows(pairs):
    """Row pairs [T / 2, c] as an int32 [T, c / 2] array, the shape torch sees
    between the ops (every traced shape in the step's token count); XLA folds
    it with `from_token_rows`' reshape back."""
    p, c = pairs.shape
    return pairs.reshape(2 * p, c // 2)


def from_token_rows(rows):
    """`as_token_rows`' row pairs [T / 2, c]."""
    t, half = rows.shape
    return rows.reshape(t // 2, 2 * half)


def dense(
    x,
    topk_weights,
    topk_ids,
    shared_up_t,
    shared_down,
    hot_up=None,
    hot_down=None,
    *,
    scale: float,
    slots: tuple[int, ...] = (),
):
    """The dense experts' output for rows `x` [m, H] (bf16): the shared
    expert's (rounded as `shared_expert`) plus, with hot experts at copy
    `slots` (up [k * w, H] transposed, down [k, w, H]), each one's output
    weighed by the rows' routing weight for it and `scale`, rounded once."""
    out = shared_expert(x, shared_up_t, shared_down).astype(jnp.float32)
    if slots:
        f32 = jnp.float32
        k, w, _ = hot_down.shape
        # One up projection for all k experts: their [k * w, H] rows contract
        # with x's minor dim, as `shared_expert`'s up projection does.
        nt = (((1,), (1,)), ((), ()))
        u = lax.dot_general(x, hot_up, nt, preferred_element_type=f32)
        a = round_to_bf16(jnp.square(jnp.maximum(u, 0.0))).astype(jnp.bfloat16)
        weight = hot_weights(topk_weights, topk_ids, slots) * scale
        for j in range(k):
            y = jnp.dot(
                a[:, j * w : (j + 1) * w], hot_down[j], preferred_element_type=f32
            )
            out = out + weight[:, j : j + 1] * y
    return round_to_bf16(out).astype(x.dtype)
