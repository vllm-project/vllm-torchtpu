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
"""Ergo's routed experts: MXFP8 ReLU² experts with a per-expert output RMSNorm.

Pure JAX over the shared routing layout (`prepare_routed_gmm_inputs`) and
`gmm_v2`. Follows upstream vLLM's Ergo MoE (`vllm/models/ergo/nvidia/moe.py`
with `fused_post_expert_finalize(..., round_routes=True)`), per route:

    h = bf16(mxfp8(x) @ w13)          # MXFP8 activations, as the reference
    a = mxfp8(bf16(relu(h) ** 2))
    y = bf16(a @ w2)
    route = bf16(y / rms(y) * norm_scale[expert])

and per token `bf16(sum_k topk_weight[k] * route[k])` in FP32, over this
rank's experts only. Under expert parallelism the caller adds the ranks' BF16
sums, as upstream all-reduces its per-rank BF16 finalize output.
"""

import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp

from vllm_torchtpu.kernels.megablox.gmm_v2 import (
    TileFn,
    TileSizes,
    calculate_tiling,
    gmm_v2,
)
from vllm_torchtpu.layers.core.fused_moe_gmm import (
    prepare_routed_gmm_inputs,
    ragged_gather_reduce,
)

from . import decode_rows, expert_norm, mxfp8

MXFP8_BLOCK = 32
_E4M3_MAX = float(jnp.finfo(jnp.float8_e4m3fn).max)
# Rows per step of the loops over the computed (this rank's) sorted rows.
_ROW_BLOCK = 512
# Sorted rows (tokens x topk) from which the GMMs take large-M tiles, and
# the [K, N] expert shapes those tiles were measured on.
_LARGE_M_ROWS = 32768
_LARGE_M_SHAPES = ((8192, 4096), (4096, 8192))


def mxfp8_quant_dequant(x: jax.Array) -> jax.Array:
    """Round `x` to MXFP8 and back: E4M3 values with one power-of-two scale
    per 32 values of the last dimension, `2 ** ceil(log2(amax / 448))`.

    The result is exact in `x.dtype` (BF16 holds every E4M3 value times a
    power of two in its normal range).
    """
    shape = x.shape
    blocks = x.astype(jnp.float32).reshape(*shape[:-1], -1, MXFP8_BLOCK)
    amax = jnp.max(jnp.abs(blocks), axis=-1, keepdims=True)
    amax = jnp.maximum(amax, jnp.finfo(jnp.float32).tiny)
    # ceil(log2(v)) from the exponent: v = m * 2**e with m in [0.5, 1).
    mantissa, exponent = jnp.frexp(amax / _E4M3_MAX)
    exponent = jnp.where(mantissa == 0.5, exponent - 1, exponent)
    scale = jnp.ldexp(jnp.ones_like(amax), jnp.clip(exponent, -127, 127))
    values = (blocks / scale).astype(jnp.float8_e4m3fn).astype(jnp.float32)
    return (values * scale).reshape(shape).astype(x.dtype)


def relu2(x: jax.Array) -> jax.Array:
    """`relu(x) ** 2` in FP32, rounded to `x.dtype`."""
    x32 = jnp.maximum(x.astype(jnp.float32), 0.0)
    return (x32 * x32).astype(x.dtype)


def expert_norm_rows(
    first_row: jax.Array | int,
    y_rows: jax.Array,
    *,
    group_ends: jax.Array,
    norm_scale: jax.Array,
    eps: float,
) -> jax.Array:
    """Per-expert output RMSNorm of sorted rows `first_row + i` of `y_rows`.

    Sorted rows are grouped by local expert (`group_ends` [E], cumulative);
    rows past the groups were never written by the GMM, may hold anything,
    and come out as zeros.
    """
    num_experts = norm_scale.shape[0]
    rows = first_row + jnp.arange(y_rows.shape[0], dtype=jnp.int32)
    expert = jnp.minimum(
        jnp.sum(rows[:, None] >= group_ends[None, :], axis=1), num_experts - 1
    )
    valid = (rows < group_ends[-1])[:, None]
    y32 = jnp.where(valid, y_rows.astype(jnp.float32), 0.0)
    rstd = jax.lax.rsqrt(jnp.mean(y32 * y32, axis=-1, keepdims=True) + eps)
    return (y32 * rstd * norm_scale[expert]).astype(y_rows.dtype)


def _map_computed_rows(
    fn: Callable[[jax.Array | int, jax.Array], jax.Array],
    x: jax.Array,
    num_computed: jax.Array,
    *,
    use_ep: bool,
) -> jax.Array:
    """`fn(first_row, rows)` over at least the leading `num_computed` rows of
    `x`; `fn` maps each row on its own and keeps the dtype.

    Under EP a rank computes about `1 / ep_size` of the `T * topk` sorted rows,
    so a large `x` is updated in place block by block, up to the block that
    holds the last computed row; the rows after it keep their (unused)
    contents.
    """
    num_rows = x.shape[0]
    if not use_ep or num_rows < 2 * _ROW_BLOCK or num_rows % _ROW_BLOCK:
        return fn(0, x)

    def body(i: jax.Array, buf: jax.Array) -> jax.Array:
        start = i * _ROW_BLOCK
        rows = jax.lax.dynamic_slice_in_dim(buf, start, _ROW_BLOCK)
        return jax.lax.dynamic_update_slice_in_dim(buf, fn(start, rows), start, 0)

    num_blocks = (num_computed + _ROW_BLOCK - 1) // _ROW_BLOCK
    return jax.lax.fori_loop(0, num_blocks, body, x)


def _gmm_tiles(num_rows: int, size_k: int, size_n: int) -> TileSizes | TileFn:
    """GMM tiles for `num_rows` sorted rows of a [size_k, size_n] expert.

    gmm_v2 dequantizes the [tile_k, tile_n] weight tile on every grid step.
    For the published checkpoint (8192 x 4096 experts) `calculate_tiling`
    picks 64-row tiles (64 x 2048 up, 64 x 4096 down: three weight buffers
    fill VMEM), so on a large (prefill) call that dequant, not the MXU, sets
    the time; 256 x 1024 tiles dequantize a quarter as often per row. Small
    (decode) calls touch a few rows per expert and keep the default, as do
    shapes these tiles were not measured on.
    """
    if num_rows < _LARGE_M_ROWS or (size_k, size_n) not in _LARGE_M_SHAPES:
        return calculate_tiling
    return TileSizes(tile_m=256, tile_k=size_k, tile_n=1024, bucket_base=64)


def routed_experts(
    hidden_states: jax.Array,
    w13: jax.Array,
    w13_scale: jax.Array,
    w2: jax.Array,
    w2_scale: jax.Array,
    norm_scale: jax.Array,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    experts_start: jax.Array,
    *,
    topk: int,
    eps: float,
    use_ep: bool,
    use_sparse_core: bool,
    onehot_moe_permute_threshold: int,
) -> jax.Array:
    """This rank's share of the routed output, [tokens, hidden] in BF16.

    Args:
        hidden_states: [T, H] BF16 FFN input.
        w13, w2: [E, H, I] and [E, I, H] E4M3 local experts, K-major.
        w13_scale, w2_scale: [E, H / 32, 1, I] and [E, I / 32, 1, H] FP32
            power-of-two block scales.
        norm_scale: [E, H] FP32 per-expert output RMSNorm weights.
        topk_weights: [T, topk] FP32 routing weights.
        topk_ids: [T, topk] int32 global expert ids.
        experts_start: 0-d int32, the first global expert id on this rank
            (read only with `use_ep`; a runtime operand so every rank
            compiles the same program).
    """
    num_tokens, hidden = hidden_states.shape
    num_experts = w13.shape[0]
    assert w13.shape[1] == hidden and w2.shape[2] == hidden
    # A decode batch: routing, MXFP8 rounding, dispatch, expert norm and
    # combine run as Pallas passes over the computed rows only.
    decode = decode_rows.fits(num_tokens, num_tokens * topk, hidden, num_experts)
    if decode:
        x, group_sizes, bounds, revert, num_computed = decode_rows.route_dispatch(
            hidden_states,
            topk_ids,
            experts_start if use_ep else jnp.zeros((), jnp.int32),
            num_experts=num_experts,
        )
    else:
        if use_ep:
            local_ids = topk_ids - experts_start
            owned = (local_ids >= 0) & (local_ids < num_experts)
            topk_ids = jnp.where(owned, local_ids, -1)
        if mxfp8.fits(hidden_states):
            x_quant = mxfp8.mxfp8_quant_dequant(hidden_states)
        else:
            x_quant = mxfp8_quant_dequant(hidden_states)
        x, group_sizes, revert, _, valid, _ = prepare_routed_gmm_inputs(
            x_quant,
            topk_ids,
            topk_weights,
            local_num_experts=num_experts,
            topk=topk,
            use_ep=use_ep,
            use_sparse_core=use_sparse_core,
            onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        )
        ends = jnp.cumsum(group_sizes)
        num_computed = ends[-1]
    # Block-32 scales sit below the MXU width, so gmm_v2 dequantizes the
    # weights to BF16 (exact for E4M3 times a power of two) and runs the
    # matmul with BF16 activations accumulated in FP32.
    gmm = functools.partial(
        gmm_v2,
        group_sizes=group_sizes,
        preferred_element_type=hidden_states.dtype,
        maybe_quantize_lhs=False,
        zero_initialize=False,
    )
    h = gmm(
        x, w13, rhs_scale=w13_scale, tile_info=_gmm_tiles(x.shape[0], *w13.shape[1:])
    )
    if (use_ep or decode) and mxfp8.relu2_fits(h):
        a = mxfp8.relu2_quant_dequant_rows(h, num_computed)
    else:
        a = _map_computed_rows(
            lambda _, rows: mxfp8_quant_dequant(relu2(rows)),
            h,
            num_computed,
            use_ep=use_ep,
        )
    y = gmm(
        a, w2, rhs_scale=w2_scale, tile_info=_gmm_tiles(a.shape[0], *w2.shape[1:])
    )
    if decode:
        return decode_rows.expert_norm_combine(
            y,
            num_computed,
            bounds,
            norm_scale,
            revert,
            topk_weights,
            eps=eps,
        )

    if use_ep and expert_norm.fits(y, norm_scale):
        normed = expert_norm.expert_norm_rows(y, norm_scale, ends, eps=eps)
    else:
        normed = _map_computed_rows(
            functools.partial(
                expert_norm_rows, group_ends=ends, norm_scale=norm_scale, eps=eps
            ),
            y,
            num_computed,
            use_ep=use_ep,
        )

    if use_ep and use_sparse_core and revert.size > onehot_moe_permute_threshold:
        # Reads only this rank's routes, as `moe_gmm`'s EP combine does.
        return ragged_gather_reduce(
            normed,
            revert,
            topk_weights.reshape(-1),
            valid,
            reduce_group_size=topk,
        ).astype(hidden_states.dtype)
    routes = jnp.where(valid[:, None], normed[revert], 0)
    routes = routes.reshape(num_tokens, topk, hidden).astype(jnp.float32)
    weighted = routes * topk_weights.astype(jnp.float32)[..., None]
    return weighted.sum(axis=1).astype(hidden_states.dtype)
