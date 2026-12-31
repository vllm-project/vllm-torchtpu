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
"""Hy4-Flash IndexPool's three input projections in one TensorCore kernel.

From the attention block's normalized query latent `q_c` and its input `x`:

    query        = bf16(q_c @ W_query.T)                       [T, heads * dim]
    head_weights = bf16(x @ W_head.T)                          [T, heads]
    keys         = bf16(bf16(rms(bf16(x @ W_key.T))) * norm)   [T, dim]

The weights are whole VMEM operands in vLLM's `[out, in]` layout. In xprof
traces on a v6e, XLA prefetches such operands while earlier ops run. Products
accumulate in f32; the bf16 roundings and the key norm (f32, rounded before
its bf16 weight) are those of vLLM's linears and RMSNorm.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.cost_estimate import estimate, nbytes
from vllm_torchtpu.models.hy_v4_flash.kernels import scoped_vmem_limit

_NT = (((1,), (1,)), ((), ()))  # x [m, k] . w [n, k]
_BLOCK_TOKENS = 256


def _kernel(
    q_c_ref,
    x_ref,
    w_query_ref,
    w_head_ref,
    w_key_ref,
    norm_ref,
    query_ref,
    head_ref,
    key_ref,
    *,
    eps,
):
    def project(a_ref, w_ref):
        return lax.dot_general(
            a_ref[...], w_ref[...], _NT, preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)

    query_ref[...] = project(q_c_ref, w_query_ref)
    head_ref[...] = project(x_ref, w_head_ref)
    keys = project(x_ref, w_key_ref).astype(jnp.float32)
    keys = keys * lax.rsqrt(jnp.mean(keys * keys, axis=-1, keepdims=True) + eps)
    keys = keys.astype(jnp.bfloat16) * norm_ref[...]
    key_ref[...] = keys.astype(key_ref.dtype)


@functools.partial(jax.jit, static_argnames=("eps", "block_tokens", "interpret"))
def indexer_projections(
    q_c: jax.Array,
    x: jax.Array,
    w_query: jax.Array,
    w_head: jax.Array,
    w_key: jax.Array,
    key_norm: jax.Array,
    *,
    eps: float,
    block_tokens: int = _BLOCK_TOKENS,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """IndexPool's query, head weights and normalized token keys.

    Args:
        q_c: `[T, QL]` bf16 normalized query latent.
        x: `[T, D]` bf16 attention input.
        w_query: `[heads * dim, QL]` bf16 query projection.
        w_head: `[heads, D]` bf16 head weight projection.
        w_key: `[dim, D]` bf16 token key projection.
        key_norm: `[dim]` bf16 token key RMSNorm weight.
        eps: The key norm's epsilon.
        interpret: Run the Pallas interpreter (CPU tests).

    Returns:
        `(query [T, heads * dim], head_weights [T, heads], keys [T, dim])`,
        all bf16.
    """
    num_tokens, q_lora = q_c.shape
    hidden = x.shape[1]
    query_width, heads, dim = w_query.shape[0], w_head.shape[0], w_key.shape[0]
    assert x.shape[0] == num_tokens, (q_c.shape, x.shape)
    assert w_query.shape == (query_width, q_lora), w_query.shape
    assert w_head.shape == (heads, hidden) and w_key.shape == (dim, hidden)
    assert key_norm.shape == (dim,), key_norm.shape
    for array in (q_c, x, w_query, w_head, w_key, key_norm):
        assert array.dtype == jnp.bfloat16, array.dtype
    block = min(block_tokens, num_tokens)

    def rows(width):
        return pl.BlockSpec((block, width), lambda i: (i, 0))

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    out_shape = (
        jax.ShapeDtypeStruct((num_tokens, query_width), jnp.bfloat16),
        jax.ShapeDtypeStruct((num_tokens, heads), jnp.bfloat16),
        jax.ShapeDtypeStruct((num_tokens, dim), jnp.bfloat16),
    )
    weights = (w_query, w_head, w_key, key_norm)
    cost = estimate(
        flops=2 * num_tokens * (q_lora * query_width + hidden * (heads + dim)),
        transcendentals=num_tokens,  # the key norm's rsqrt
        bytes_accessed=nbytes(q_c, x, *weights, *out_shape),
    )
    return pl.pallas_call(
        functools.partial(_kernel, eps=eps),
        grid=(pl.cdiv(num_tokens, block),),
        in_specs=[rows(q_lora), rows(hidden), vmem, vmem, vmem, vmem],
        out_specs=(rows(query_width), rows(heads), rows(dim)),
        out_shape=out_shape,
        cost_estimate=cost,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=scoped_vmem_limit(interpret=interpret),
        ),
        interpret=interpret,
        name="hy4_flash_indexer_projections",
    )(q_c, x, w_query, w_head, w_key, key_norm.reshape(1, dim))
