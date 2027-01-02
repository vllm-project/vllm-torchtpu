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
"""Custom ``jax_op`` registrations for GLM-Loop's Paired EP4 FP8 MoE exchange.

Kept under ``experimental/adapter/`` so ``tpu_compiler`` automatically hashes
these custom-op boundaries, and kept without ``from __future__ import annotations``
so ``torch.tpu.pallas.jax_op`` receives concrete ``jax.Array`` annotations.
"""

import functools

import jax
import torch
from jax.sharding import PartitionSpec

from vllm_torchtpu.distributed.ep_mesh import EP_AXIS_NAME
from vllm_torchtpu.models.glm_loop.experimental.ops.paired_moe import (
    paired_ep_moe,
    paired_ep_moe_routed,
)


@functools.cache
def build_logits_ag_op(mesh: jax.sharding.Mesh):
    from torch.tpu.pallas import jax_op

    spec = PartitionSpec(EP_AXIS_NAME)
    world_size = mesh.shape[EP_AXIS_NAME]
    mapped = jax.shard_map(
        lambda x: jax.lax.all_gather(x, EP_AXIS_NAME, axis=0, tiled=True),
        mesh=mesh,
        in_specs=(spec,),
        out_specs=spec,
        check_vma=False,
    )

    def gather(x: jax.Array) -> jax.Array:
        return mapped(x)

    op = jax_op(
        "pallas::glm_loop_paired_ep_logits_all_gather",
        gather,
        mesh=mesh,
        input_partition_specs=(spec,),
        output_partition_specs=spec,
    )
    op.register_fake(lambda x: x.new_empty((x.shape[0] * world_size, *x.shape[1:])))
    return op


@functools.cache
def build_paired_moe_op(mesh: jax.sharding.Mesh, threshold: int, use_paired_rs: bool):
    from torch.tpu.pallas import jax_op

    spec = PartitionSpec(EP_AXIS_NAME)
    local = functools.partial(
        paired_ep_moe,
        axis_name=EP_AXIS_NAME,
        onehot_threshold=threshold,
        use_paired_rs=use_paired_rs,
    )
    mapped = jax.shard_map(
        local, mesh=mesh, in_specs=(spec,) * 8, out_specs=spec, check_vma=False
    )

    def moe(
        x: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        s1: jax.Array,
        s2: jax.Array,
        weights: jax.Array,
        ids: jax.Array,
        experts_start: jax.Array,
    ) -> jax.Array:
        return mapped(x, w1, w2, s1, s2, weights, ids, experts_start)

    mode = "paired" if use_paired_rs else "packed"
    op = jax_op(
        f"pallas::glm_loop_{mode}_ep_moe",
        moe,
        mesh=mesh,
        input_partition_specs=(spec,) * 8,
        output_partition_specs=spec,
    )
    op.register_fake(lambda x, *args: torch.empty_like(x))
    return op


@functools.cache
def build_shared_paired_moe_op(
    mesh: jax.sharding.Mesh,
    threshold: int,
    use_paired_rs: bool,
    routed_scale: float,
):
    from torch.tpu.pallas import jax_op

    spec = PartitionSpec(EP_AXIS_NAME)
    local = functools.partial(
        paired_ep_moe,
        axis_name=EP_AXIS_NAME,
        onehot_threshold=threshold,
        use_paired_rs=use_paired_rs,
        routed_scale=routed_scale,
    )
    mapped = jax.shard_map(
        local, mesh=mesh, in_specs=(spec,) * 12, out_specs=spec, check_vma=False
    )

    def moe_shared(
        x: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        s1: jax.Array,
        s2: jax.Array,
        weights: jax.Array,
        ids: jax.Array,
        experts_start: jax.Array,
        sw13: jax.Array,
        ss13: jax.Array,
        sw2: jax.Array,
        ss2: jax.Array,
    ) -> jax.Array:
        return mapped(
            x, w1, w2, s1, s2, weights, ids, experts_start, sw13, ss13, sw2, ss2
        )

    mode = "paired" if use_paired_rs else "packed"
    suffix = "" if routed_scale == 1.0 else f"_s{routed_scale!r}".replace(".", "_")
    op = jax_op(
        f"pallas::glm_loop_{mode}_ep_moe_shared{suffix}",
        moe_shared,
        mesh=mesh,
        input_partition_specs=(spec,) * 12,
        output_partition_specs=spec,
    )
    op.register_fake(lambda x, *args: torch.empty_like(x))
    return op


def _scale_tag(name: str, value: float) -> str:
    if value == 1.0:
        return ""
    return f"_{name}{value!r}".replace(".", "_").replace("-", "m")


@functools.cache
def build_routed_shared_paired_moe_op(
    mesh: jax.sharding.Mesh,
    threshold: int,
    use_paired_rs: bool,
    routed_scale: float,
    scoring_fn: str,
    renormalize: bool,
    weight_scale: float,
    truncate_logits_bf16: bool,
    has_score_bias: bool,
    gate_weight_transposed: bool = True,
):
    from torch.tpu.pallas import jax_op

    spec = PartitionSpec(EP_AXIS_NAME)
    local = functools.partial(
        paired_ep_moe_routed,
        axis_name=EP_AXIS_NAME,
        onehot_threshold=threshold,
        use_paired_rs=use_paired_rs,
        routed_scale=routed_scale,
        scoring_fn=scoring_fn,
        renormalize=renormalize,
        weight_scale=weight_scale,
        truncate_logits_bf16=truncate_logits_bf16,
        gate_weight_transposed=gate_weight_transposed,
    )
    mode = "paired" if use_paired_rs else "packed"
    suffix = (
        f"_{scoring_fn}_r{int(renormalize)}_t{int(truncate_logits_bf16)}"
        f"_b{int(has_score_bias)}_g{int(gate_weight_transposed)}"
        f"{_scale_tag('s', routed_scale)}"
        f"{_scale_tag('w', weight_scale)}"
    )
    op_name = f"pallas::glm_loop_{mode}_ep_moe_routed_shared{suffix}"

    if has_score_bias:
        mapped = jax.shard_map(
            local, mesh=mesh, in_specs=(spec,) * 12, out_specs=spec, check_vma=False
        )

        def moe_routed_bias(
            x: jax.Array,
            w1: jax.Array,
            w2: jax.Array,
            s1: jax.Array,
            s2: jax.Array,
            experts_start: jax.Array,
            sw13: jax.Array,
            ss13: jax.Array,
            sw2: jax.Array,
            ss2: jax.Array,
            gate_weight: jax.Array,
            score_bias: jax.Array,
        ) -> jax.Array:
            return mapped(
                x,
                w1,
                w2,
                s1,
                s2,
                experts_start,
                sw13,
                ss13,
                sw2,
                ss2,
                gate_weight,
                score_bias,
            )

        op = jax_op(
            op_name,
            moe_routed_bias,
            mesh=mesh,
            input_partition_specs=(spec,) * 12,
            output_partition_specs=spec,
        )
    else:
        mapped = jax.shard_map(
            local, mesh=mesh, in_specs=(spec,) * 11, out_specs=spec, check_vma=False
        )

        def moe_routed_nobias(
            x: jax.Array,
            w1: jax.Array,
            w2: jax.Array,
            s1: jax.Array,
            s2: jax.Array,
            experts_start: jax.Array,
            sw13: jax.Array,
            ss13: jax.Array,
            sw2: jax.Array,
            ss2: jax.Array,
            gate_weight: jax.Array,
        ) -> jax.Array:
            return mapped(
                x,
                w1,
                w2,
                s1,
                s2,
                experts_start,
                sw13,
                ss13,
                sw2,
                ss2,
                gate_weight,
            )

        op = jax_op(
            op_name,
            moe_routed_nobias,
            mesh=mesh,
            input_partition_specs=(spec,) * 11,
            output_partition_specs=spec,
        )
    op.register_fake(lambda x, *args: torch.empty_like(x))
    return op
