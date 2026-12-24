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
"""A sequence-parallel step's q all-to-all send buffer, from one kernel.

Per row of the token shard and head ``h``, in fp32 up to one bf16 rounding:

    y   = (x @ w) * scale
    q_h = bf16(y_h * min(qk_clip / (|y_h| + 1e-6), 1))

written as ``[size, rows, width]``: block ``d`` the ``width`` columns of the
heads rank ``d`` owns, row-major, the layout the all-to-all hands to the
attention kernel. XLA wrote this buffer rows-minor from its own fusions, and
the received q then took a relayout copy on the critical path before the
attention kernel (``model.py:Inkling2Attention.forward_token_shard``).

A grid over the ranks' column blocks: the shard's rows stay in VMEM (one
fetch), each step streams its weight columns, and the clip runs on the
matmul's fp32 output before the one rounding, as XLA keeps it fp32 inside its
fusions (``kernels/q_rel_sink.py``).
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.inkling2_mini.kernels.q_rel_sink import clip_factor

_LANES = 128
_ROW_TILE = 16  # bf16 sublane tile of x
# Ranks' column blocks per grid step.
_BLOCK_RANKS = 2
_MIB = 1 << 20
# Of tpu7x's 64 MiB per core, as kernels/attn_res_norm.py budgets its grid.
_MAX_VMEM = 48 * _MIB


def _vmem_bytes(rows: int, hidden: int, block: int) -> int:
    """bf16 x held once (a constant block), the weight and output blocks
    double-buffered, and the fp32 product with room for as much again three
    times over: the epilogue's per-head temporaries and the compiler's spills
    of them (~600 at 512 rows) live in VMEM too."""
    return 2 * (rows * hidden + 2 * hidden * block + 2 * rows * block) + 16 * (
        rows * block
    )


def supports(rows: int, hidden: int, width: int, head_dim: int) -> bool:
    """Whether the kernel takes a bf16 ``[rows, hidden]`` shard whose ranks
    each own ``width`` columns of whole ``head_dim`` heads."""
    return (
        rows % _ROW_TILE == 0
        and hidden % _LANES == 0
        and head_dim % _LANES == 0
        and width % head_dim == 0
        and _vmem_bytes(rows, hidden, _BLOCK_RANKS * width) <= _MAX_VMEM
    )


def _kernel(x_ref, w_ref, scale_ref, out_ref, *, qk_clip: float):
    ranks, _, width = out_ref.shape
    head_dim = scale_ref.shape[1]
    heads = ranks * width // head_dim
    first = pl.program_id(0) * heads
    # The step's scale rows by a masked sublane sum (exact): a dynamic
    # one-row load of the tiled scale does not lower.
    scales = scale_ref[...].astype(jnp.float32)
    row = jax.lax.broadcasted_iota(jnp.int32, scales.shape, 0)
    y = jnp.dot(x_ref[...], w_ref[...], preferred_element_type=jnp.float32)
    for h in range(heads):
        scale = jnp.sum(jnp.where(row == first + h, scales, 0.0), 0, keepdims=True)
        v = y[:, h * head_dim : (h + 1) * head_dim] * scale
        v = v * clip_factor(jnp.sum(v * v, axis=-1, keepdims=True), qk_clip)
        rank, col = divmod(h * head_dim, width)
        out_ref[rank, :, col : col + head_dim] = v.astype(out_ref.dtype)


def q_send(
    x: jax.Array,
    weight: jax.Array,
    scale: jax.Array,
    *,
    size: int,
    qk_clip: float,
    block_ranks: int = _BLOCK_RANKS,
    interpret: bool = False,
) -> jax.Array:
    """Returns ``[size, rows, width]`` in ``x``'s dtype, ``width`` =
    ``weight.shape[1] // size``.

    Args:
      x: ``[rows, hidden]``, this rank's rows.
      weight: ``[hidden, size * width]`` (``[in, out]``), the heads in rank
        order.
      scale: ``[heads, head_dim]``, the per-head ``q_scale`` (any float dtype;
        applied in fp32).
      block_ranks: ranks' column blocks per grid step (1 when it does not
        divide ``size``).
    """
    rows, hidden = x.shape
    columns = weight.shape[1]
    width = columns // size
    head_dim = scale.shape[1]
    if weight.shape[0] != hidden or width * size != columns:
        raise ValueError(f"Bad weight {weight.shape} for {size} ranks.")
    if scale.size != columns:
        raise ValueError(f"Bad scale {scale.shape}.")
    if not supports(rows, hidden, width, head_dim):
        raise ValueError(f"Unsupported x {x.shape} with {width}-column blocks.")
    if size % block_ranks:
        block_ranks = 1
    block = block_ranks * width
    itemsize = x.dtype.itemsize
    return pl.pallas_call(
        functools.partial(_kernel, qk_clip=qk_clip),
        out_shape=jax.ShapeDtypeStruct((size, rows, width), x.dtype),
        grid=(size // block_ranks,),
        in_specs=[
            pl.BlockSpec(
                (rows, hidden), lambda i: (0, 0), pipeline_mode=pl.Buffered(1)
            ),
            pl.BlockSpec((hidden, block), lambda i: (0, i)),
            pl.BlockSpec(scale.shape, lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((block_ranks, rows, width), lambda i: (i, 0, 0)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=_vmem_bytes(rows, hidden, block) + 8 * _MIB,
        ),
        cost_estimate=pl.CostEstimate(
            flops=2 * rows * hidden * columns + 6 * rows * columns,
            transcendentals=2 * rows * columns // head_dim,
            bytes_accessed=itemsize * (rows * hidden + rows * columns)
            + weight.dtype.itemsize * hidden * columns,
        ),
        interpret=interpret,
    )(x, weight, scale)
