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
# Copied from src/vllm_torchtpu/layers/core/fused_moe_gmm.py at main f65982e8d
# (`gmm_wrapper`, and the two `gmm_wrapper` calls of `moe_gmm` as
# `expert_mlp`'s two-kernel path); modified for Qwen3.8-2.4T decode
# (models/qwen3_5/README.md, "Fused MoE copy").
"""The MoE expert GMMs of the ragged all-to-all exchange's local MoE: the
fused-MoE copy (`fused_moe.moe_gmm`) and its local-routes step
(`exchange_gmm.onehot_moe_local_routes`) run this module's `expert_mlp` for
every routed expert step.
"""

import jax
from jax import numpy as jnp

from vllm_torchtpu.logger import init_logger

from ..kernels.gmm_v2 import (
    get_packing_factor,
    gmm_v2,
    gmm_v2_mlp,
    mlp_unsupported_reason,
)

logger = init_logger(__name__)


def _is_fp4_weight(rhs: jax.Array) -> bool:
    return (
        jnp.issubdtype(rhs.dtype, jnp.floating)
        and jax.dtypes.itemsize_bits(rhs.dtype) == 4
    )


def gmm_wrapper(
    lhs,
    rhs,
    rhs_scale,
    rhs_bias,
    group_sizes,
    group_offset,
    zero_initialize=False,
    fuse_act=None,
    preferred_element_type=None,
    rhs_quant_dtype=None,
    rhs_global_scale=None,
    weight_lookahead=False,
):
    # `weight_lookahead`: keep two expert-weight buffers with lookahead instead
    # of three (gmm_v2's weight_lookahead).
    # fp4 weights: keep bf16 activations. Quantizing activations to fp8 collapses
    # fp4 accuracy (error compounds across MoE layers) with no decode speedup
    # (decode is weight-HBM-bound). fp8/int4 weights keep the default fp8 act.
    is_fp4_weight = _is_fp4_weight(rhs)
    return gmm_v2(
        lhs=lhs,
        rhs=rhs,
        rhs_scale=rhs_scale,
        rhs_bias=rhs_bias,
        group_sizes=group_sizes,
        group_offset=group_offset[0],
        zero_initialize=zero_initialize,
        fuse_act=fuse_act,
        preferred_element_type=preferred_element_type,
        maybe_quantize_lhs=not is_fp4_weight,
        rhs_quant_dtype=rhs_quant_dtype,
        rhs_global_scale=rhs_global_scale,
        weight_lookahead=weight_lookahead,
    )


# Largest routed-row count (static GMM rows) that runs gate/up and down as one
# kernel; the largest step timed had 3840. The rows are the exchange's received
# routes, so larger decode steps and prefill chunks keep the two kernels.
_MLP_KERNEL_MAX_ROWS = 4096


def expert_mlp(
    x: jax.Array,
    w1: jax.Array,
    w1_scale: jax.Array | None,
    w2: jax.Array,
    w2_scale: jax.Array | None,
    group_sizes: jax.Array,
    *,
    activation: str,
    rhs_quant_dtype: jnp.dtype | None = None,
    fused_mlp: bool = False,
    weight_lookahead: bool = False,
) -> jax.Array:
    """Gate/up GMM with the fused activation, then the down GMM, per routed row.

    With ``fused_mlp`` (decode path a2a_fused_expert_mlp), steps of up to
    _MLP_KERNEL_MAX_ROWS rows run both in one kernel (`gmm_v2_mlp`, same
    results), which streams every expert's weights once and keeps the
    activation in VMEM. ``weight_lookahead`` (a2a_weight_lookahead): the two
    `gmm_v2` calls keep two expert-weight buffers with lookahead instead of
    three (same results).
    """
    group_offset = jnp.array([0], dtype=jnp.int32)
    maybe_quantize_lhs = not _is_fp4_weight(w1)
    if fused_mlp:
        if x.shape[0] > _MLP_KERNEL_MAX_ROWS:
            reason = f"{x.shape[0]} routed rows exceed {_MLP_KERNEL_MAX_ROWS}"
        elif w1.dtype != w2.dtype:
            reason = f"w1 dtype {w1.dtype} differs from w2 dtype {w2.dtype}"
        else:
            reason = mlp_unsupported_reason(
                x,
                w1,
                w1_scale,
                w2,
                w2_scale,
                group_sizes,
                fuse_act=activation,
                maybe_quantize_lhs=maybe_quantize_lhs,
                rhs_quant_dtype=rhs_quant_dtype,
            )
        if reason is None:
            return gmm_v2_mlp(
                x,
                w1,
                w2,
                group_sizes,
                w1_scale,
                w2_scale,
                group_offset[0],
                fuse_act=activation,
                maybe_quantize_lhs=maybe_quantize_lhs,
                rhs_quant_dtype=rhs_quant_dtype,
            )
        logger.info_once("MoE expert MLP runs as two gmm_v2 kernels: %s", reason)
    gmm1_res = gmm_wrapper(
        x,
        w1,
        w1_scale,
        None,
        group_sizes,
        group_offset,
        zero_initialize=False,
        fuse_act=activation,
        rhs_quant_dtype=rhs_quant_dtype,
        weight_lookahead=weight_lookahead,
    )
    packing_factor = get_packing_factor(w2.dtype, rhs_quant_dtype)
    gmm1_res = gmm1_res[:, : w2.shape[1] * packing_factor]
    return gmm_wrapper(
        gmm1_res,
        w2,
        w2_scale,
        None,
        group_sizes,
        group_offset,
        zero_initialize=False,
        preferred_element_type=x.dtype,
        rhs_quant_dtype=rhs_quant_dtype,
        weight_lookahead=weight_lookahead,
    )
