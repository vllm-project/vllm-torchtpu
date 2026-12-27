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
"""GLM-5.2 24-row SGL-JAX verify kernel on TorchTPU's one-axis EP mesh."""

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.experimental.glm52_moe.kernel import (
    FusedMoEBlockConfig,
    fused_ep_moe_v2,
)
from vllm_torchtpu.kernels.fused_moe.v2.layer import _relabel_expert_ids_to_mesh_order
from vllm_torchtpu.kernels.fused_moe.v2.token_parallel import TokenReplicaLayout


def _decode_block_config(local_rows: int) -> FusedMoEBlockConfig:
    if local_rows == 8:
        # MTP loop steps (T=16 across TP2 -> 8 distinct rows/EP rank, avg 8
        # tokens/expert across EP32): btc=bts=32 fits skewed experts in a single
        # pass while keeping bt=8 and num_bf=2 full cross-expert weight prefetch.
        return FusedMoEBlockConfig(bt=8, bf=1024, btc=32, bse=512, bts=32)
    if local_rows == 16:
        # Verify bucket T=32 across TP2 -> 16 distinct rows/EP rank (avg 16
        # tokens/expert across EP32): power-of-two btc=bts=64 covers skewed
        # experts in one tile while staying within the 64 MiB VMEM budget
        # (0 spills).
        return FusedMoEBlockConfig(bt=16, bf=1024, btc=64, bse=512, bts=64)
    if local_rows == 24:
        # Verify bucket T=48 across TP2 -> 24 distinct rows/EP rank (avg 24
        # tokens/expert across EP32): power-of-two btc=bts=64 avoids second
        # bts-tile stalls and cross-expert prefetch breaks on skewed experts
        # while staying within the 64 MiB VMEM budget (0 spills).
        return FusedMoEBlockConfig(bt=24, bf=1024, btc=64, bse=512, bts=64)
    raise ValueError(
        f"Unsupported glm52_moe.decode local_rows={local_rows}; expected 8, 16, or 24."
    )


def decode(
    x,
    w13,
    w2,
    s13,
    s2,
    logits,
    rank,
    bias,
    *,
    mesh,
    groups,
    scale,
    renormalize,
    mesh_ep_ranks=None,
):
    (axis,) = mesh.axis_names
    ep = mesh.shape[axis]
    layout = TokenReplicaLayout.create(
        ep=ep, input_rows=x.shape[0] // ep, groups=groups
    )
    shard = P(axis)

    @jax.shard_map(
        mesh=mesh,
        in_specs=(shard, shard, shard, P()),
        out_specs=(shard, shard, shard),
        check_vma=False,
    )
    def prepare(rows, gate, rank_buffer, correction):
        me = rank_buffer[0, 0]
        rows = layout.split(rows, me)
        gate = layout.split(gate, me, fill_value=-jnp.inf)
        scores = jax.nn.sigmoid(gate.astype(jnp.float32))
        _, ids = jax.lax.top_k(scores + correction, 8)
        weights = jnp.take_along_axis(scores, ids, axis=-1)
        ids = _relabel_expert_ids_to_mesh_order(
            ids, g_local=w13.shape[0] // ep, mesh_ep_ranks=mesh_ep_ranks
        )
        if renormalize:
            weights = weights / jnp.maximum(weights.sum(-1, keepdims=True), 1e-20)
        valid = jnp.any(jnp.isfinite(gate), axis=-1, keepdims=True)
        return rows, jnp.where(valid, weights * scale, 0), jnp.where(valid, ids, -1)

    rows, weights, ids = prepare(x, logits, rank, bias)
    block_config = _decode_block_config(layout.local_rows)
    out = fused_ep_moe_v2(
        mesh,
        rows,
        w13,
        w2,
        None,
        weights,
        ids,
        8,
        rank=rank,
        w1_scale=s13.astype(jnp.float32)[:, None, None, :],
        w2_scale=s2.astype(jnp.float32)[:, None, None, :],
        w3_scale=None,
        enable_act_quant=True,
        direct_scaled_dot=True,
        dp_axis_name=axis,
        block_config=block_config,
    )

    @jax.shard_map(mesh=mesh, in_specs=shard, out_specs=shard, check_vma=False)
    def restore(local):
        return layout.restore(local.reshape(layout.local_rows, x.shape[-1]), axis)

    return restore(out)
