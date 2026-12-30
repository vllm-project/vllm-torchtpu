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
"""A dense SwiGLU MLP in one TensorCore kernel:

    g, u = x @ W_gate_up.T                  (the gate rows, then the up rows)
    out  = (silu(g) * u) @ W_down

with `g`, `u`, `silu(g)`, the product and `out` each rounded to bf16, as
vLLM's `SiluAndMul` between two bf16 linears does. On a TP-sharded MLP the
output is this chip's partial sum.

The weights are whole VMEM operands: in xprof traces on a v6e, XLA
prefetched them while earlier ops ran. Token blocks reuse them. The gate and
up rows come in vLLM's `[out, in]` layout (`MergedColumnParallelLinear`),
whose 128-lane minor dimension is the hidden size. The down projection comes
as `[in, out]`: in vLLM's layout its minor dimension would be this chip's
share of the intermediate size (192 for a 1,536-wide intermediate on 8
chips), and in xprof traces on a v6e XLA laid out a weight of that shape
column-major and copied it into rows before every call.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.cost_estimate import estimate, nbytes

_NT = (((1,), (1,)), ((), ()))  # x [m, k] . w [n, k]
_NN = (((1,), (0,)), ((), ()))  # x [m, k] . w [k, n]
# bf16 rows of a (16, 128) tile, the larger of the two tilings
# `TpuInfo.get_sublane_tiling` gives bf16: the gate / up split must fall on
# one.
_BF16_ROWS = 16
# A tile's sublanes (`num_sublanes` of every chip): a token block is whole
# rows of tiles.
_SUBLANES = 8


def swiglu_block(
    num_tokens: int, hidden: int, inter: int, block_tokens: int, vmem_capacity: int
) -> int:
    """Tokens per grid step: the weights, double-buffered token and output
    blocks, the f32 gate, up and output products and the bf16 gate, up,
    SiLU and product within the kernel's VMEM limit (3/8 of the chip's).
    Halves the block until it fits."""
    limit = vmem_capacity * 3 // 8

    def need(block: int) -> int:
        return 6 * inter * hidden + block * (12 * hidden + 16 * inter)

    block = min(block_tokens, num_tokens)
    while need(block) > limit and block > _SUBLANES:
        block = max(_SUBLANES, block // 2 // _SUBLANES * _SUBLANES)
    if need(block) > limit:
        raise NotImplementedError(
            f"swiglu_mlp needs {need(block) / 2**20:.1f} MiB of VMEM at {block} "
            f"tokens per block, above its {limit / 2**20:.0f} MiB limit; shard "
            "the MLP over more chips"
        )
    return block


def _dot(x: jax.Array, w: jax.Array, dims) -> jax.Array:
    return lax.dot_general(x, w, dims, preferred_element_type=jnp.float32)


def _kernel(x_ref, w_gate_up, w_down, out_ref):
    inter = w_down.shape[0]
    x = x_ref[...]
    gate = _dot(x, w_gate_up[:inter, :], _NT).astype(jnp.bfloat16)
    up = _dot(x, w_gate_up[inter:, :], _NT).astype(jnp.bfloat16)
    act = jax.nn.silu(gate.astype(jnp.float32)).astype(jnp.bfloat16)
    hidden = (act.astype(jnp.float32) * up.astype(jnp.float32)).astype(jnp.bfloat16)
    out_ref[...] = _dot(hidden, w_down[...], _NN).astype(jnp.bfloat16)


@functools.partial(jax.jit, static_argnames=("block_tokens",))
def swiglu_mlp(
    x: jax.Array,
    w_gate_up: jax.Array,
    w_down: jax.Array,
    *,
    block_tokens: int = 256,
) -> jax.Array:
    """A SwiGLU MLP (this chip's share of a TP-sharded one).

    Args:
        x: `[T, D]` bf16 input.
        w_gate_up: `[2 * I, D]` bf16 gate rows then up rows.
        w_down: `[I, D]` bf16 down projection (`[in, out]`).
        block_tokens: tokens per grid step at most (`swiglu_block`), a
            multiple of 8.

    Returns:
        `[T, D]` bf16.
    """
    num_tokens, hidden = x.shape
    inter = w_gate_up.shape[0] // 2
    weights = (w_gate_up, w_down)
    for a in (x,) + weights:
        assert a.dtype == jnp.bfloat16, f"swiglu_mlp takes bf16, got {a.dtype}"
    assert w_gate_up.shape == (2 * inter, hidden), w_gate_up.shape
    assert w_down.shape == (inter, hidden), w_down.shape
    assert block_tokens % _SUBLANES == 0, block_tokens
    if inter % _BF16_ROWS:
        raise NotImplementedError(
            f"swiglu_mlp splits the gate and up rows on a {_BF16_ROWS}-row tile; "
            f"got an intermediate size of {inter}"
        )
    vmem_capacity = pltpu.get_tpu_info().vmem_capacity_bytes
    weight_bytes = sum(w.size * w.dtype.itemsize for w in weights)
    if weight_bytes > vmem_capacity // 4:
        raise NotImplementedError(
            f"swiglu_mlp keeps its weights in VMEM: {weight_bytes / 2**20:.1f} MiB "
            f"of weights exceed a quarter of the chip's "
            f"{vmem_capacity / 2**20:.0f} MiB; shard the MLP over more chips"
        )
    block = swiglu_block(num_tokens, hidden, inter, block_tokens, vmem_capacity)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    rows = pl.BlockSpec((block, hidden), lambda i: (i, 0))
    out_shape = jax.ShapeDtypeStruct((num_tokens, hidden), jnp.bfloat16)
    return pl.pallas_call(
        _kernel,
        grid=(pl.cdiv(num_tokens, block),),
        in_specs=[rows, vmem, vmem],
        out_specs=rows,
        out_shape=out_shape,
        # Gate, up and down matmuls; one exp per SiLU.
        cost_estimate=estimate(
            flops=6 * num_tokens * hidden * inter,
            transcendentals=num_tokens * inter,
            bytes_accessed=nbytes(x, *weights, out_shape),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            # The weights (up to a quarter of VMEM) and the token blocks; the
            # rest stays free for the next ops' operands, which XLA
            # prefetched in xprof traces on a v6e.
            vmem_limit_bytes=vmem_capacity * 3 // 8,
        ),
        name="swiglu_mlp",
    )(x, *weights)
