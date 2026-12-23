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
"""Decode steps read a tensor-parallel copy of NemotronH's routed experts.

Under EP each rank holds whole experts, so a decode step's MoE time on a rank
is the number of its experts the step's tokens hit (the weights are read once
per hit expert; the rows are few). That count varies per rank and per step,
and the TP all-reduce that closes the layer waits for the busiest rank.

With this copy every rank also holds 1/n of every routed expert, split on the
intermediate dim (rank at EP-mesh index i holds columns [i*w, (i+1)*w) of the
up projection and the same rows of the down projection, zero past the
intermediate size). A decode step (a row bucket `kernels/tp_decode_moe.py`
takes) computes all its routed pairs against that slice in one
weight-streaming kernel: every rank reads the same experts, 1/n of each, and
returns a partial sum that the layer's TP all-reduce adds up exactly as it
adds the EP ranks' partials. Larger steps keep the EP path. The copy is built
once after load with one all-to-all per weight over the EP mesh
(`_exchange_op`), so it costs one more copy of the routed weights per rank and
no checkpoint reads. Nothing rebuilds it if the EP weights are replaced later
(a weight sync or reload), so the layers that take it are the ones whose
weights stay as loaded.

The down-projection sums run over a slice instead of the whole intermediate
dim and are added in the all-reduce, and the kernel scales the activation by
the routing weight (see its numerics note), so outputs are not bit-identical
to the EP path.
"""

import functools
from typing import Any

import jax
import jax.numpy as jnp
import torch
from jax import lax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from torch.tpu import pallas

from vllm_torchtpu import envs
from vllm_torchtpu.distributed.ep_mesh import build_ep_mesh, ep_rank_order, get_ep_group
from vllm_torchtpu.layers.core.fused_moe_gmm import (
    fused_moe_func,
    resolve_onehot_permute_threshold,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b.kernels.tp_decode_moe import (
    can_use_tp_decode_moe,
    tp_decode_moe,
)

logger = init_logger(__name__)

# The decode copy, registered on a RoutedExperts layer as non-persistent
# buffers: up [experts, hidden, w], down [experts, w, hidden].
W13_ATTR = "_tpu_decode_w13"
W2_ATTR = "_tpu_decode_w2"
# The op `fused_moe` calls, built with the copy (outside any trace).
OP_ATTR = "_tpu_decode_moe_op"
# The slice width is rounded up to whole lane tiles, the widths
# `can_use_tp_decode_moe` admits.
SLICE_ALIGN = 128

_OPS: dict[tuple, Any] = {}


def slice_width(intermediate: int, n: int) -> int:
    per_rank = -(-intermediate // n)
    return -(-per_rank // SLICE_ALIGN) * SLICE_ALIGN


def eligible(layer, n_ranks: int) -> str | None:
    """None when `layer` can take the copy, else why not."""
    from vllm.config import get_current_vllm_config_or_none
    from vllm.distributed.parallel_state import get_tp_group

    from vllm_torchtpu.layers.adapter.pipelined_fused_moe import (
        enable_pipelined_collective_and_compute,
    )

    cfg = layer.moe_config
    par = cfg.moe_parallel_config
    if not envs.NEMOTRON_H_DECODE_TP_EXPERTS:
        return "NEMOTRON_H_DECODE_TP_EXPERTS=0"
    ep = get_ep_group()
    if not par.use_ep or ep is None:
        return "expert parallelism is off"
    # The partials must be summed by the TP all-reduce that closes the layer.
    tp = get_tp_group()
    if tuple(ep.ranks) != tuple(tp.ranks) or n_ranks != tp.world_size:
        return "the EP group is not the TP group"
    if par.dp_size != 1 or par.pcp_size != 1 or cfg.is_sequence_parallel:
        return "data, context or sequence parallelism is on"
    # The copy is built once: EPLB or a weight sync would change the experts
    # out from under it.
    if par.enable_eplb:
        return "EPLB is on"
    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is not None and vllm_config.weight_transfer_config is not None:
        return "weight transfer is configured"
    if layer.global_num_experts % n_ranks:
        return "the experts do not divide evenly over the EP ranks"
    if enable_pipelined_collective_and_compute():
        return "the pipelined MoE collectives are on"
    if getattr(layer, "w13_bias", None) is not None:
        return "the experts have biases"
    if layer.w13_weight.dtype != torch.bfloat16:
        return f"the experts are {layer.w13_weight.dtype}, not bf16"
    return None


def by_ep_rank(order: tuple[int, ...]) -> list[int]:
    """Received block index (= sender's mesh index) of each EP rank's experts,
    given `order[i]`, the EP rank at mesh index i."""
    return [order.index(r) for r in range(len(order))]


def exchange_fn(mesh, order: tuple[int, ...]):
    """JAX function over the EP mesh: per mesh index, x [n, e, ...] (block i
    destined for mesh index i) -> [n * e, ...], block r (rows [r*e, (r+1)*e))
    received from the rank holding EP rank r's experts."""
    axis = mesh.axis_names[0]
    blocks = by_ep_rank(order)

    def body(x):
        received = lax.all_to_all(x, axis, 0, 0, tiled=True)
        return jnp.concatenate([received[p] for p in blocks])

    sharded = jax.shard_map(
        body, mesh=mesh, in_specs=P(axis), out_specs=P(axis), check_vma=False
    )

    # torch_tpu reads a jax_op's operand types from these annotations.
    def fn(x: jax.Array) -> jax.Array:
        return sharded(jax.device_put(x, NamedSharding(mesh, P(axis))))

    return fn


def _exchange_op(mesh, order: tuple[int, ...]):
    """`exchange_fn` as a torch op.

    The result comes out at the shape the layer keeps: torch_tpu hands a
    compiled program the buffer behind each argument, and a buffer of another
    shape behind a view is re-materialized before every forward
    (`vllm_torchtpu.utils.fresh_buffer`)."""
    key = ("exchange", mesh, order)
    op = _OPS.get(key)
    if op is not None:
        return op
    axis = mesh.axis_names[0]
    op = _OPS[key] = pallas.jax_op(
        f"pallas::nemotron_h_expert_exchange_{len(_OPS)}",
        exchange_fn(mesh, order),
        mesh=mesh,
        input_partition_specs=(P(axis),),
        output_partition_specs=P(axis),
    )
    return op


def split_up(w13: torch.Tensor, intermediate: int, n: int) -> torch.Tensor:
    """[e, hidden, >=intermediate] -> [n, e, hidden, w]: block i holds
    columns [i*w, (i+1)*w) of the unpadded intermediate dim, zero-filled past it."""
    w = slice_width(intermediate, n)
    up = torch.nn.functional.pad(w13[..., :intermediate], (0, n * w - intermediate))
    return up.reshape(*up.shape[:-1], n, w).permute(2, 0, 1, 3).contiguous()


def split_down(w2: torch.Tensor, intermediate: int, n: int) -> torch.Tensor:
    """[e, >=intermediate, hidden] -> [n, e, w, hidden], rows as `split_up`."""
    w = slice_width(intermediate, n)
    down = torch.nn.functional.pad(
        w2[:, :intermediate], (0, 0, 0, n * w - intermediate)
    )
    return (
        down.reshape(down.shape[0], n, w, down.shape[-1]).transpose(0, 1).contiguous()
    )


def attach(
    layer,
    intermediate: int,
    *,
    activation: str,
    skip_padded_tokens: bool,
    topk_weights_float32: bool,
) -> None:
    """Build `layer`'s decode copy from its EP weights and the op that reads
    it (`OP_ATTR`), or log why not.

    Collective over the EP group: every rank must call it for the same layers.
    """
    ep = get_ep_group()
    n = 0 if ep is None else int(ep.world_size)
    reason = eligible(layer, n)
    if reason is None and activation != "relu2_no_mul":
        reason = f"the experts' activation is {activation}, not relu2_no_mul"
    if reason is None and skip_padded_tokens:
        reason = "TPU_MOE_SKIP_PADDED_TOKENS is on"
    if reason is None and topk_weights_float32:
        # The decode kernel rounds the routing weights to bf16.
        reason = "tpu_moe_topk_weights_float32 is set"
    if reason is not None:
        logger.info_once("NemotronH decode TP experts off: %s", reason)
        return
    mesh = build_ep_mesh()
    order = ep_rank_order()
    assert mesh is not None and order is not None
    exchange = _exchange_op(mesh, tuple(order))
    e_local = layer.w13_weight.shape[0]
    w13 = exchange(split_up(layer.w13_weight.data, intermediate, n))
    w2 = exchange(split_down(layer.w2_weight.data, intermediate, n))
    layer.register_buffer(W13_ATTR, w13, persistent=False)
    layer.register_buffer(W2_ATTR, w2, persistent=False)
    setattr(
        layer,
        OP_ATTR,
        _get_op(
            topk=layer.moe_config.experts_per_token,
            activation=activation,
            topk_weights_float32=topk_weights_float32,
        ),
    )
    logger.info_once(
        "NemotronH decode TP experts: decode steps read 1/%d of all %d experts "
        "per rank (up %s, down %s)",
        n,
        n * e_local,
        tuple(getattr(layer, W13_ATTR).shape),
        tuple(getattr(layer, W2_ATTR).shape),
    )


def _moe(
    hidden_states: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_decode: jax.Array,
    w2_decode: jax.Array,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    experts_start: jax.Array,
    *,
    topk: int,
    activation: str,
    use_sparse_core: bool,
    onehot_moe_permute_threshold: int,
    topk_weights_float32: bool,
) -> jax.Array:
    decode = (hidden_states, w1_decode, w2_decode, topk_weights, topk_ids)
    if can_use_tp_decode_moe(*decode):
        return tp_decode_moe(*decode)
    return fused_moe_func(
        hidden_states,
        w1,
        w2,
        None,
        None,
        None,
        None,
        topk_weights,
        topk_ids,
        experts_start,
        topk=topk,
        activation=activation,
        use_ep=True,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        topk_weights_float32=topk_weights_float32,
    )


def _get_op(*, topk: int, activation: str, topk_weights_float32: bool):
    static = {
        "topk": topk,
        "activation": activation,
        "use_sparse_core": envs.USE_MOE_SPARSE_CORE,
        "onehot_moe_permute_threshold": resolve_onehot_permute_threshold(),
        "topk_weights_float32": topk_weights_float32,
    }
    key = ("moe", *sorted(static.items()))
    op = _OPS.get(key)
    if op is None:
        fn = functools.partial(_moe, **static)
        op = _OPS[key] = pallas.jax_op(
            f"pallas::nemotron_h_decode_tp_moe_{len(_OPS)}", fn
        )
        op.register_fake(
            lambda hidden_states, *args, **kwargs: torch.empty_like(hidden_states)
        )
    return op


def fused_moe(
    layer,
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    """`fused_moe_gmm` for a layer with the decode copy. Every bucket calls the
    same op with the same operands; the token count, concrete when the op
    lowers, picks the copy or the EP weights."""
    return getattr(layer, OP_ATTR)(
        hidden_states,
        layer.w13_weight,
        layer.w2_weight,
        getattr(layer, W13_ATTR),
        getattr(layer, W2_ATTR),
        topk_weights,
        topk_ids,
        layer._experts_start,
    )
