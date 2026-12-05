# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The expert-TP storage of the routed experts, built in the workers from the
stock GMM arrays (``kernels/tp_weights.py``), before vLLM sizes the KV cache.

Each worker's stock arrays are its TP shard; the build sees them as one
global array per family over the kernel mesh (a worker's tensor is the shard
at its mesh position, no copy), so position ``k`` holds TP shard
``shard_of_rank[k]``. One op per layer makes the layer's blobs, after which
the caller may release the layer's stock arrays: one copy of the experts plus
one layer of transient memory.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.megakernel import bridge
from vllm_torchtpu.megakernel.deepseek_v41 import stock_weights
from vllm_torchtpu.megakernel.deepseek_v41.kernels import moe, tp_weights

ROUTED = "ffn.experts.routed_experts."
STOCK = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")


def shard_of_rank(kernel_rank: int, tp_rank: int, group: Any) -> tuple[int, ...]:
    """The TP shard each kernel rank holds, gathered over the TP group (CPU)."""
    pairs: list[Any] = [None] * torch.distributed.get_world_size(group)
    torch.distributed.all_gather_object(pairs, (kernel_rank, tp_rank), group=group)
    out = [0] * len(pairs)
    for k, t in pairs:
        out[k] = t
    if sorted(out) != list(range(len(out))):
        raise RuntimeError(f"kernel ranks and TP ranks do not pair up: {pairs}")
    return tuple(out)


def build(
    mesh: Any,
    axis: str,
    weights: stock_weights.StockWeights,
    shards: tuple[int, ...],
    layers: int,
    done: Callable[[list[torch.Tensor]], None] | None = None,
) -> list[torch.Tensor]:
    """This worker's ``x_w`` blobs ``[local_experts, blob_rows, blob_lanes]``
    u32 of each layer; ``done(arrays)`` runs on a layer's stock arrays once its
    blobs are materialized."""
    ranks = len(shards)
    spec = moe.MoESpec(rows=8, layout="tp", ranks=ranks, shard_of_rank=shards)
    layer_fn = tp_weights.layer_fn(mesh, spec, axis)

    def make(*arrays):
        stock = [a.reshape(ranks, a.shape[0] // ranks, *a.shape[1:]) for a in arrays]
        blobs = layer_fn(*stock)
        return (blobs.reshape(-1, *blobs.shape[2:]),)

    op = bridge.register_global_op(
        f"pallas::dsv41_expert_tp_layer_s{spec.split}",
        mesh,
        make,
        (P(axis),) * len(STOCK),
        (P(axis),),
    )
    out = []
    for layer in range(layers):
        arrays = [weights.layers[layer][ROUTED + name] for name in STOCK]
        (blobs,) = op(*arrays)
        bridge.materialize(blobs)
        out.append(blobs)
        if done is not None:
            done(arrays)
    return out
