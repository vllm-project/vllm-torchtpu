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
"""bf16 LM head for few rows: ``x @ w.T`` streaming the weight in vocab tiles.

A decode logits call (verify rows, draft rows) is bound by reading this rank's
``[vocab, hidden]`` weight shard. The rows stay resident in VMEM and each grid
step multiplies them with one double-buffered ``[BLOCK_V, hidden]`` weight
tile, contracted transposed (vLLM's layout), f32 accumulation.
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Vocabulary rows per weight tile: 18 MiB of bf16 at a 6144 hidden size,
# double-buffered (1024 and 1536 measured equal within 1 us at 154 rows, r5).
BLOCK_V = 1536


def _kernel(x_ref, w_ref, o_ref):
    o_ref[...] = jax.lax.dot_general(
        x_ref[...],
        w_ref[...],
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    ).astype(o_ref.dtype)


def bf16_lm_head(x: jax.Array, weight: jax.Array, interpret: bool = False) -> jax.Array:
    """``[rows, vocab]`` logits of ``x [rows, hidden]`` against ``weight
    [vocab, hidden]``, in x's dtype."""
    rows, hidden = x.shape
    vocab = weight.shape[0]
    bv = min(BLOCK_V, vocab)
    item = x.dtype.itemsize
    vmem = 2 * (rows * hidden * item + bv * hidden * weight.dtype.itemsize + rows * bv * item)
    vmem += rows * bv * 4
    return pl.pallas_call(
        _kernel,
        grid=(pl.cdiv(vocab, bv),),
        in_specs=[
            pl.BlockSpec((rows, hidden), lambda j: (0, 0)),
            pl.BlockSpec((bv, hidden), lambda j: (j, 0)),
        ],
        out_specs=pl.BlockSpec((rows, bv), lambda j: (0, j)),
        out_shape=jax.ShapeDtypeStruct((rows, vocab), x.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=vmem + (8 << 20)
        ),
        name="bf16_lm_head",
        interpret=interpret,
    )(x, weight)
