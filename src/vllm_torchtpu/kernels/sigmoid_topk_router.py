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
"""Sigmoid MoE routing with a score-correction bias in one TensorCore kernel.

From the router's f32 logits, as the TPU `select_experts` routes without
expert groups:

    scores  = sigmoid(logits)
    ids     = top-k of scores + bias                 (ties to the lowest id)
    weights = scores[ids] / max(sum(scores[ids]), 1e-20) * scale

The selection is `router_topk.py`'s k max-and-mask passes, in the same
kernel as the scoring and the renormalization; a row whose biased scores are
all at or below `router_topk.NEG` (NaN, -inf) keeps NaN weights. The bias
comes as a stack of every layer's biases, with the layer's index
(`kernels/layer_stacks.py`).
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.cost_estimate import estimate, nbytes
from vllm_torchtpu.kernels.layer_stacks import pick_row, row_block_bytes, row_spec
from vllm_torchtpu.kernels.router_topk import MAX_BLOCK_ROWS, NEG


def _kernel(idx_ref, logits_ref, bias_ref, w_ref, i_ref, *, topk, renormalize, scale):
    scores = jax.nn.sigmoid(logits_ref[...])
    x = scores + pick_row(bias_ref[...], idx_ref[0])
    x = jnp.where(x > NEG, x, NEG)
    masked = jnp.finfo(x.dtype).min
    n = x.shape[1]
    iota = lax.broadcasted_iota(jnp.int32, x.shape, 1)
    top = None
    for j in range(topk):
        m = jnp.max(x, axis=1, keepdims=True)
        top = m if top is None else top
        idx = jnp.min(jnp.where(x == m, iota, n - 1), axis=1)
        hit = iota == idx[:, None]
        # The selected score, bit for bit.
        w_ref[:, j] = jnp.max(jnp.where(hit, scores, -jnp.inf), axis=1)
        i_ref[:, j] = idx
        x = jnp.where(hit, masked, x)
    assert top is not None  # topk >= 1
    weights = jnp.where(top <= NEG, jnp.nan, w_ref[...])
    if renormalize:
        weights = weights / jnp.maximum(jnp.sum(weights, axis=1, keepdims=True), 1e-20)
    if scale != 1.0:
        weights = weights * scale
    w_ref[...] = weights


@functools.partial(
    jax.jit, static_argnames=("topk", "renormalize", "scale", "interpret")
)
def sigmoid_topk_router(
    logits: jax.Array,
    bias: jax.Array,
    index: jax.Array,
    *,
    topk: int,
    renormalize: bool,
    scale: float = 1.0,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Each token's experts and their weights.

    Args:
        logits: `[T, E]` f32 router logits.
        bias: `[L, E]` f32 stack of the layers' score-correction biases (they
            choose, they do not weight).
        index: `[1]` int32: this layer's row of `bias`.
        topk: experts per token.
        renormalize: Divide the weights by their sum.
        scale: The routed scaling factor, applied after renormalizing.
        interpret: Run the Pallas interpreter (CPU tests).

    Returns:
        `(weights [T, topk] f32, ids [T, topk] int32)`, by descending biased
        score.
    """
    rows, n = logits.shape
    assert logits.dtype == bias.dtype == jnp.float32, (logits.dtype, bias.dtype)
    assert bias.shape[1] == n, bias.shape
    assert index.shape == (1,) and index.dtype == jnp.int32, index
    assert 1 <= topk <= n, (topk, n)
    block = min(MAX_BLOCK_ROWS, rows)
    out_shape = [
        jax.ShapeDtypeStruct((rows, topk), jnp.float32),
        jax.ShapeDtypeStruct((rows, topk), jnp.int32),
    ]
    return pl.pallas_call(
        functools.partial(
            _kernel, topk=topk, renormalize=renormalize, scale=float(scale)
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(pl.cdiv(rows, block),),
            in_specs=[
                pl.BlockSpec((block, n), lambda i, idx: (i, 0)),
                row_spec(bias, lambda i, idx: idx[0]),
            ],
            out_specs=[
                pl.BlockSpec((block, topk), lambda i, idx: (i, 0)),
                pl.BlockSpec((block, topk), lambda i, idx: (i, 0)),
            ],
        ),
        out_shape=out_shape,
        # The bias add, then per pick a max, a compare, a select and a min
        # over the experts; one sigmoid per logit.
        cost_estimate=estimate(
            flops=rows * n * (1 + 4 * topk),
            transcendentals=rows * n,
            bytes_accessed=nbytes(index, logits, *out_shape) + row_block_bytes(bias),
        ),
        interpret=interpret,
        name="sigmoid_topk_router",
    )(index, logits, bias)
