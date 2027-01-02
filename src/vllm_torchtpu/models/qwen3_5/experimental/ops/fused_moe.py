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
# Copied from src/vllm_torchtpu/layers/core/fused_moe_gmm.py at main bd495f627
# (`moe_gmm`, `fused_moe_func`); modified for Qwen3.8-2.4T decode
# (models/qwen3_5/README.md, "Fused MoE copy").
# Changes from the source:
# - `moe_gmm` runs `gmm.expert_mlp` (the fused expert MLP and the weight
#   lookahead on experimental/kernels/gmm_v2.py, each a static argument,
#   `fused_expert_mlp` and `weight_lookahead`) in place of its two
#   `gmm_wrapper` calls.
# - `fused_moe_func` takes `max_local_routes`: where at most that many routes
#   hit a local expert and they fit the one-hot threshold, the one-hot EP step
#   runs `exchange_gmm.onehot_moe_local_routes`, which permutes, multiplies and
#   combines only those routes, with the same results.
# - `owner_output_mode` and `dense_expert_threshold` are static arguments
#   (the exchange's settings, `tpu_moe_exchange`) in place of the reads of
#   TPU_MOE_OWNER_OUTPUT_MODE in the trace and of
#   TPU_MOE_DENSE_EXPERT_THRESHOLD at import; owner output mode "on" also
#   keeps the local-routes path off.
# - EP only, without what the exchange never passes: `use_ep` (always on),
#   expert biases, `row_info`, `return_rows` (`moe_gmm_rows`), global weight
#   scales and `topk_weights_float32`; `moe_gmm` drops the non-EP combines.
# - The module docstring, and the path of `load_kmajor_fp4` in a comment.
"""The ragged all-to-all exchange's local MoE (`ragged_a2a_core`): a copy of
`layers/core/fused_moe_gmm.fused_moe_func` that runs this folder's expert MLP
(`gmm.expert_mlp`) and the exchange's local-routes step
(`exchange_gmm.onehot_moe_local_routes`). The helpers it keeps unchanged
(`prepare_routed_gmm_inputs`, the import-time MoE selectors) stay in
`fused_moe_gmm`.
"""

import functools

import jax
from jax import numpy as jnp

from vllm_torchtpu.kernels.experimental.moe_dense_expert import (
    can_use_dense_expert,
    dense_expert_moe,
)
from vllm_torchtpu.kernels.megablox.gmm_v2 import get_packing_factor
from vllm_torchtpu.kernels.megablox.moe_onehot_unpermute import (
    blockwise_onehot_unpermute,
    can_use_blockwise_onehot_unpermute,
)
from vllm_torchtpu.layers.core import fused_moe_gmm
from vllm_torchtpu.layers.core.fused_moe_gmm import prepare_routed_gmm_inputs
from vllm_torchtpu.logger import init_logger

from . import exchange_gmm, gmm

logger = init_logger(__name__)


def moe_gmm(
    x: jax.Array,
    w1: jax.Array,
    w1_scale: jax.Array | None,
    w2: jax.Array,
    w2_scale: jax.Array | None,
    group_sizes: jax.Array,
    argsort_revert_indices: jax.Array,
    topk_weights_flat: jax.Array,
    valid_mask_flat: jax.Array,
    token_indices_sorted: jax.Array,
    *,
    activation: str,
    num_tokens: int,
    topk: int,
    use_sparse_core: bool,
    onehot_moe_permute_threshold: int = 0,
    rhs_quant_dtype: jnp.dtype | None = None,
    owner_output_mode: str = "off",
    fused_expert_mlp: bool = False,
    weight_lookahead: bool = False,
) -> jax.Array:
    """Run grouped GEMM for routed tokens and reduce back to tokens.

    The valid-mask gating below zeroes the contributions of the routes to
    other ranks' experts and of the dropped padded routes.
    EP uses SparseCore ragged_gather + ragged_gather_reduce for token movement.
    """
    gmm2_res = gmm.expert_mlp(
        x,
        w1,
        w1_scale,
        w2,
        w2_scale,
        group_sizes,
        activation=activation,
        rhs_quant_dtype=rhs_quant_dtype,
        fused_mlp=fused_expert_mlp,
        weight_lookahead=weight_lookahead,
    )
    topk_weights = topk_weights_flat.reshape((num_tokens, topk))
    valid_mask = valid_mask_flat.reshape((num_tokens, topk))
    if use_sparse_core:
        if argsort_revert_indices.size <= onehot_moe_permute_threshold:
            # Use onehot + matmul for unpermutation, which can be faster
            # for small batch size.
            # `argsort_revert_indices` is the inverse of the sort, so scattering
            # through it is the gather by the (unmaterialised) forward one.
            topk_weights_sorted = (
                jnp.zeros_like(topk_weights_flat)
                .at[argsort_revert_indices]
                .set(topk_weights_flat)
            )
            valid_count = group_sizes.sum(dtype=jnp.int32)[None]
            if owner_output_mode == "on" and can_use_blockwise_onehot_unpermute(
                gmm2_res,
                token_indices_sorted,
                topk_weights_sorted,
                valid_count,
                num_tokens=num_tokens,
            ):
                logger.info_once(
                    "Selected owner_output blockwise one-hot unpermute: "
                    "routes=%d hidden=%d tokens=%d",
                    gmm2_res.shape[0],
                    gmm2_res.shape[1],
                    num_tokens,
                )
                return blockwise_onehot_unpermute(
                    gmm2_res,
                    token_indices_sorted,
                    topk_weights_sorted,
                    valid_count,
                    num_tokens=num_tokens,
                ).astype(x.dtype)
            # Rows past the computed prefix (non-local experts under EP,
            # skipped padded tokens) are never written by the GMM; zero them
            # so stale NaNs cannot spread through the matmul (0 * NaN == NaN).
            computed = jnp.arange(gmm2_res.shape[0], dtype=jnp.int32) < group_sizes.sum(
                dtype=jnp.int32
            )
            gmm2_res = jnp.where(computed[:, None], gmm2_res, 0)
            revert_indices = argsort_revert_indices.reshape(num_tokens, topk)
            onehot = jax.nn.one_hot(
                revert_indices, argsort_revert_indices.size, dtype=gmm2_res.dtype
            )
            combine = (onehot * topk_weights[..., None] * valid_mask[..., None]).sum(
                axis=1
            )
            return (combine @ gmm2_res).astype(x.dtype)
        return fused_moe_gmm.ragged_gather_reduce(
            gmm2_res,
            argsort_revert_indices,
            topk_weights_flat,
            valid_mask_flat,
            reduce_group_size=topk,
        ).astype(x.dtype)

    token_hidden = gmm2_res[argsort_revert_indices]
    token_topk_hidden = token_hidden.reshape((num_tokens, topk, gmm2_res.shape[-1]))
    token_topk_hidden = token_topk_hidden * jnp.expand_dims(topk_weights, axis=-1)
    token_topk_hidden = jnp.where(valid_mask[:, :, None], token_topk_hidden, 0)
    return token_topk_hidden.sum(axis=1).astype(x.dtype)


@functools.partial(
    jax.jit,
    static_argnames=(
        "topk",
        "activation",
        "use_sparse_core",
        "onehot_moe_permute_threshold",
        "rhs_quant_dtype",
        "skip_padded_tokens",
        "max_local_routes",
        "owner_output_mode",
        "dense_expert_threshold",
        "fused_expert_mlp",
        "weight_lookahead",
    ),
)
def fused_moe_func(
    hidden_states: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    experts_start: jax.Array,
    topk: int = 1,
    activation: str = "silu",
    use_sparse_core: bool = True,
    onehot_moe_permute_threshold: int = 0,
    rhs_quant_dtype: jnp.dtype | None = None,
    skip_padded_tokens: bool = False,
    max_local_routes: int = 0,
    owner_output_mode: str = "off",
    dense_expert_threshold: int = 0,
    fused_expert_mlp: bool = False,
    weight_lookahead: bool = False,
) -> jax.Array:
    """Run EP MoE with precomputed expert ids and weights.

    ``experts_start`` is the first global expert id owned by this shard,
    passed as a 0-d int32 array (real traced data, not a Python
    int/compile-time constant -- every EP rank owns a different value, and
    binding it as a constant would make each rank JIT-compile a structurally
    different program, which desyncs the in-graph EP collectives). The kernel
    remaps global ids to local ids with an elementwise subtract and masks
    non-local experts. ``use_sparse_core`` is a static flag selecting the
    SparseCore ragged gather/gather-reduce (vs the plain-JAX path).

    For packed weights, `rhs_quant_dtype` is used to specify the logical dtype of the
    weights. Currently, only INT4 logical weights packed inside INT32 or UINT32 carrier
    containers are supported. Weights must be packed along the contracting dimension
    (K-axis) in LSB-first order.

    ``max_local_routes`` > 0 promises that at most that many routes hit a local
    expert: the one-hot EP path then runs as
    `exchange_gmm.onehot_moe_local_routes` over the first ``max_local_routes``
    routes in expert order, which permutes, multiplies and combines only those
    rows, with the same results.

    ``owner_output_mode`` ("off" or "on", TPU_MOE_OWNER_OUTPUT_MODE's values):
    "on" lets the one-hot EP combine take the blockwise owner-output unpermute
    where it can, and leaves the local-routes path off. Steps of at most
    ``dense_expert_threshold`` tokens (TPU_MOE_DENSE_EXPERT_THRESHOLD's
    meaning; 0: none) take the dense-expert kernel where it admits them.
    ``fused_expert_mlp`` and ``weight_lookahead``: `gmm.expert_mlp`'s
    ``fused_mlp`` and ``weight_lookahead``.
    """

    # Compact 3D uint8 E4M3 block scales require global scales, which this
    # copy does not take.
    for name, scale in (("w1_scale", w1_scale), ("w2_scale", w2_scale)):
        if scale is not None and scale.ndim == 3 and scale.dtype == jnp.uint8:
            raise ValueError(
                f"Compact 3D uint8 {name} requires its corresponding global scale."
            )
    # Convert 3D scale [experts, blocks, N] to 4D [experts, blocks, 1, N]
    # expected by gmm_v2.
    if w1_scale is not None and w1_scale.ndim == 3:
        w1_scale = jnp.expand_dims(w1_scale, 2)
    if w2_scale is not None and w2_scale.ndim == 3:
        w2_scale = jnp.expand_dims(w2_scale, 2)

    num_tokens, hidden_size = hidden_states.shape

    # NVFP4 weights arrive as native float4_e2m1fn in gmm_v2's K-major layout
    # (unpacked once at load; see layers/adapter/fused_moe.load_kmajor_fp4). gmm_v2
    # picks the regime from the block size: block-16 -> W4A16, block >= MXU -> W4A8.
    _, padded_hidden_size, _ = w1.shape
    packing_factor = get_packing_factor(w1.dtype, rhs_quant_dtype)
    padded_hidden_size *= packing_factor

    assert topk_weights.shape == (num_tokens, topk)
    assert topk_ids.shape == (num_tokens, topk)

    # Pin topk_weights to hidden_states.dtype so the EP mask, GMM reduce, and
    # `where` propagate appropriately.
    topk_weights = topk_weights.astype(hidden_states.dtype)

    num_routes = num_tokens * topk
    # The local-routes path materializes only the routes it is promised, so
    # those (not all routes) decide whether its one-hot matmuls are cheap.
    local_routes = min(max_local_routes, num_routes)
    local_routes_path = (
        max_local_routes > 0
        and use_sparse_core
        and local_routes <= onehot_moe_permute_threshold
        and owner_output_mode != "on"
    )
    if (use_sparse_core and num_routes <= onehot_moe_permute_threshold) or (
        local_routes_path
    ):
        # The one-hot permute and unpermute are matmuls across all tokens, and
        # 0 * NaN == NaN: one token with a non-finite hidden state or routing
        # weight would turn every token's output into NaN. Zero those values
        # so the damage stays with that token.
        hidden_states = jnp.where(jnp.isfinite(hidden_states), hidden_states, 0)
        topk_weights = jnp.where(jnp.isfinite(topk_weights), topk_weights, 0)

    local_ids = topk_ids - experts_start
    valid = (local_ids >= 0) & (local_ids < w1.shape[0])
    topk_weights = jnp.where(valid, topk_weights, jnp.zeros_like(topk_weights))
    topk_ids = jnp.where(valid, local_ids, jnp.full_like(local_ids, -1))

    # Decode services also compile large prefill buckets. Apply the token
    # threshold before kernel admission so those buckets retain routed GMM.
    if 0 < num_tokens <= dense_expert_threshold and (
        can_use_dense_expert(
            hidden_states,
            w1,
            w2,
            w1_scale,
            w2_scale,
            None,
            None,
            activation=activation,
            rhs_quant_dtype=rhs_quant_dtype,
            skip_padded_tokens=skip_padded_tokens,
        )
    ):
        logger.info_once("Selected experimental dense-expert decode MoE")
        return dense_expert_moe(
            hidden_states, w1, w2, w1_scale, w2_scale, topk_weights, topk_ids
        )

    if local_routes_path:
        return exchange_gmm.onehot_moe_local_routes(
            hidden_states,
            w1,
            w1_scale,
            w2,
            w2_scale,
            topk_weights,
            topk_ids,
            max_local_routes=local_routes,
            padded_hidden_size=padded_hidden_size,
            activation=activation,
            rhs_quant_dtype=rhs_quant_dtype,
            skip_padded_tokens=skip_padded_tokens,
            fused_mlp=fused_expert_mlp,
            weight_lookahead=weight_lookahead,
        )[:num_tokens, :hidden_size]

    (
        x,
        group_sizes,
        argsort_revert_indices,
        topk_weights_flat,
        valid_mask,
        token_indices_sorted,
    ) = prepare_routed_gmm_inputs(
        hidden_states,
        topk_ids,
        topk_weights,
        local_num_experts=w1.shape[0],
        topk=topk,
        use_ep=True,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        skip_padded_tokens=skip_padded_tokens,
    )
    x = jnp.pad(x, ((0, 0), (0, padded_hidden_size - hidden_size)))
    x = moe_gmm(
        x,
        w1,
        w1_scale,
        w2,
        w2_scale,
        group_sizes,
        argsort_revert_indices,
        topk_weights_flat,
        valid_mask,
        token_indices_sorted,
        activation=activation,
        num_tokens=num_tokens,
        topk=topk,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        rhs_quant_dtype=rhs_quant_dtype,
        owner_output_mode=owner_output_mode,
        fused_expert_mlp=fused_expert_mlp,
        weight_lookahead=weight_lookahead,
    )
    return x[:num_tokens, :hidden_size]
