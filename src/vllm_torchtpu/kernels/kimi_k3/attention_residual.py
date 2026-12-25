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
"""Fused FP32 Block Attention Residual for token-local K3 activations."""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_TILE_TOKENS = 16
# Minimum per-rank row count (the padded compile_sizes bucket, or bucket // TP
# under TPU_K3_SP_PREFILL) from which the fused kernel runs instead of the
# inline reduction. Measured on TPU v7x only (the generation Kimi-K3 is deployed
# on, hidden=7168) with 4, 8, 12 and 16 saved blocks. Below 1,024 rows the
# inline path is faster in 21 of 24 measured cases at 16..512 rows (by up to
# 2.0x; the kernel is up to 1.1x faster in the other 3). Keeping >= 1,024 rows
# on the fused kernel avoids the inline float32 history cast's peak HBM
# overhead on prefill buckets (e.g. +0.44 GiB at the 1,360-row 1p1d bucket) and
# wins at 4, 8 and 16 blocks at 1,024 and >= 2,048 rows.
_KERNEL_MIN_TOKENS = 1024


def is_supported_by_attention_residual(tokens: int) -> bool:
    """Return whether ``tokens`` is eligible for the fused Pallas kernel."""
    return tokens >= _KERNEL_MIN_TOKENS and tokens % _TILE_TOKENS == 0


def _mix_kernel(prefix, history, weight, output, *, eps):
    values = jnp.concatenate((history[...], prefix[...][:, None, :]), axis=1).astype(
        jnp.float32
    )
    inv_norm = jax.lax.rsqrt(jnp.mean(values * values, axis=-1, keepdims=True) + eps)
    scores = (
        jnp.sum(values * weight[...].astype(jnp.float32), axis=-1, keepdims=True)
        * inv_norm
    )
    probabilities = jax.nn.softmax(scores, axis=1)
    output[...] = jnp.sum(values * probabilities, axis=1).astype(output.dtype)


def attention_residual(prefix, history, folded_weight, *, eps=1e-5, interpret=False):
    """Mix [tokens,hidden] prefix and [tokens,blocks,hidden] saved blocks.

    Norm and projection weights are folded to one FP32 vector at load time.
    All stored blocks are live; the production model carries their actual
    count in the history shape. No state or cache is modified.
    """
    tokens, hidden = prefix.shape
    if history.shape[0] != tokens or history.shape[-1] != hidden:
        raise ValueError("Attention Residual prefix/history shapes disagree")
    if folded_weight.shape != (hidden,):
        raise ValueError(
            "Attention Residual needs one folded weight per hidden feature"
        )
    if history.shape[1] == 0 or tokens == 0:
        return prefix
    if tokens % _TILE_TOKENS:
        raise ValueError(
            f"Fused Attention Residual requires {_TILE_TOKENS}-token tiles"
        )
    return pl.pallas_call(
        functools.partial(_mix_kernel, eps=eps),
        out_shape=jax.ShapeDtypeStruct(prefix.shape, prefix.dtype),
        grid=(tokens // _TILE_TOKENS,),
        in_specs=(
            pl.BlockSpec((_TILE_TOKENS, hidden), lambda i: (i, 0)),
            pl.BlockSpec((_TILE_TOKENS, history.shape[1], hidden), lambda i: (i, 0, 0)),
            pl.BlockSpec((hidden,), lambda i: (0,)),
        ),
        out_specs=pl.BlockSpec((_TILE_TOKENS, hidden), lambda i: (i, 0)),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=63 * 1024**2),
        interpret=interpret,
        name="kimi_attnres_compact_m16",
    )(prefix, history, folded_weight)
