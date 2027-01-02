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
"""``jax_op`` wrapper for GLM-Loop Decode EP32 MoE exchange.

Kept under ``adapter/`` so ``tpu_compiler`` automatically hashes this
custom-op boundary into the compile cache key alongside ``paired_moe_ops.py``,
and kept without ``from __future__ import annotations`` so ``jax_op`` sees
real ``jax.Array`` annotations.
"""

from typing import Any

import jax
import jax.numpy as jnp
import torch
from jax.sharding import PartitionSpec
from torch.tpu.pallas import jax_op

from vllm_torchtpu.distributed.ep_mesh import EP_AXIS_NAME

# Keyed by closure configuration so one exported program serves every MoE layer
# in the deployment.
_DECODE_EP32_OPS: dict[tuple, Any] = {}


def build_decode_ep32_op(
    mesh: jax.sharding.Mesh,
    *,
    renormalize: bool,
    mesh_expert_order: tuple[int, ...] | None,
    sharded_plan: bool,
    routed_scaling_factor: float,
    token_replica_groups: tuple[tuple[int, ...], ...],
    agq_min_local_tokens: int,
    has_shared_partial: bool = False,
    routed_output_scale: float = 1.0,
) -> Any:
    """Build or reuse a GLM-Loop Decode EP32 monolithic ``jax_op``.

    Dispatches Decode buckets ``T in (16, 32, 48)`` (``x.shape[0]`` in
    ``{512, 1024, 1536}`` across EP32) to ``glm52_moe.decode`` — preserving
    in-kernel TP2 shared-expert peer DMA, epilogue ``routed_output_scale``,
    and ``tp2_gather_output=True`` — and larger buckets (e.g. ``T=1024``) to
    ``fused_ep_moe_v2``.
    """
    from vllm_torchtpu.kernels.fused_moe import v2 as fused_moe_v2

    key = (
        renormalize,
        mesh_expert_order,
        sharded_plan,
        float(routed_scaling_factor),
        token_replica_groups,
        int(agq_min_local_tokens),
        bool(has_shared_partial),
        float(routed_output_scale),
    )
    cached = _DECODE_EP32_OPS.get(key)
    if cached is not None:
        return cached

    suffix = "" if not _DECODE_EP32_OPS else f"_{len(_DECODE_EP32_OPS)}"

    def call(
        x: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        gating: jax.Array,
        rank: jax.Array,
        score_bias: jax.Array,
        shared_partial: jax.Array | None = None,
    ) -> jax.Array:
        if w1.shape == (256, 6144, 4096) and x.shape in (
            (48 * 32, 6144),
            (32 * 32, 6144),
            (16 * 32, 6144),
        ):
            from vllm_torchtpu.kernels.experimental.glm52_moe.decode import decode

            return decode(
                x,
                w1,
                w2,
                w1_scale,
                w2_scale,
                gating,
                rank,
                score_bias,
                mesh=mesh,
                groups=token_replica_groups,
                mesh_ep_ranks=mesh_expert_order,
                scale=routed_scaling_factor,
                renormalize=renormalize,
                shared_partial=shared_partial,
                routed_output_scale=routed_output_scale,
            )
        extra_kw: dict[str, Any] = {"score_bias": score_bias}
        if shared_partial is not None:
            extra_kw["shared_partial"] = shared_partial
        return fused_moe_v2.fused_ep_moe_v2(
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            gating.astype(jnp.float32),
            rank=rank,
            topk=8,
            renormalize=renormalize,
            mesh=mesh,
            capacity=None,
            block=None,
            ragged_stride=None,
            weight_format=fused_moe_v2.WeightFormat("fp8"),
            rhs_qb=None,
            act_fn="silu",
            mesh_ep_ranks=mesh_expert_order,
            sharded_plan=sharded_plan,
            agq_min_local_tokens=agq_min_local_tokens,
            token_replica_groups=token_replica_groups,
            routed_output_scale=routed_output_scale,
            scoring_fn="sigmoid",
            routed_scaling_factor=routed_scaling_factor,
            **extra_kw,
        )

    def moe_with_bias(
        x: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        gating: jax.Array,
        rank: jax.Array,
        score_bias: jax.Array,
    ) -> jax.Array:
        return call(
            x, w1, w2, w1_scale, w2_scale, gating, rank, score_bias.astype(jnp.float32)
        )

    def moe_with_bias_and_shared(
        x: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        gating: jax.Array,
        rank: jax.Array,
        score_bias: jax.Array,
        shared_partial: jax.Array,
    ) -> jax.Array:
        return call(
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            gating,
            rank,
            score_bias.astype(jnp.float32),
            shared_partial=shared_partial,
        )

    spec = PartitionSpec(EP_AXIS_NAME)
    input_specs = (
        (spec,) * 7 + (PartitionSpec(),) + ((spec,) if has_shared_partial else ())
    )
    op = jax_op(
        f"pallas::glm_loop_decode_ep32_moe{suffix}",
        moe_with_bias_and_shared if has_shared_partial else moe_with_bias,
        mesh=mesh,
        input_partition_specs=input_specs,
        output_partition_specs=spec,
    )
    op.register_fake(lambda x, *_args, **_kwargs: torch.empty_like(x))
    _DECODE_EP32_OPS[key] = op
    return op
