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
intermediate size; the up slice is zero-padded to whole lane tiles). A
decode step (a row bucket `kernels/tp_decode_moe.py` takes) computes all its
routed pairs against that slice in one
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

Larger steps also read the copy for a few hot experts (`HOT_EXPERTS` per
layer). Under EP the rank holding a hot expert computes all of its rows; on
random-token prompts one expert can take most of a layer's tokens, more than an
EP rank's mean share of the routed rows, which no placement of whole experts
can spread. Every rank runs those experts densely over all tokens on its slice,
beside the shared expert (`shared_and_hot_experts`), and the EP path skips
their pairs.
"""

import dataclasses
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
from vllm_torchtpu.layers.adapter import moe_routing
from vllm_torchtpu.layers.core import fused_moe_gmm
from vllm_torchtpu.layers.core.fused_moe_gmm import (
    fused_moe_func,
    moe_gmm,
    prepare_routed_gmm_inputs,
    resolve_onehot_permute_threshold,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b.adapter import (
    sequence_parallel,
    split_dense,
)
from vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b.adapter.split_dense import (
    combine,
    hot_weights,
)
from vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b.kernels import (
    ragged_gather_col_pairs as col_pairs,
)
from vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b.kernels import (
    ragged_gather_reduce_v2 as rgr_v2,
)
from vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b.kernels.tp_decode_moe import (
    can_use_tp_decode_moe,
    can_use_tp_decode_moe_all_reduce,
    shared_expert,
    tp_decode_moe,
    tp_decode_moe_all_reduce,
)

logger = init_logger(__name__)

# The decode copy, registered on a RoutedExperts layer as non-persistent
# buffers: up [experts, hidden, w], down [experts, w, hidden].
W13_ATTR = "_tpu_decode_w13"
W2_ATTR = "_tpu_decode_w2"
# The op `fused_moe` calls, built with the copy (outside any trace).
OP_ATTR = "_tpu_decode_moe_op"
# The keyword arguments `_get_op` built OP_ATTR with.
_STATICS_ATTR = "_tpu_decode_moe_statics"
# The layer's `Hot` experts.
HOT_ATTR = "_tpu_hot_experts"
# Prefix of the buffers holding the model's whole dense expert weights
# (`carried_weights`), and how many it holds.
FULL_ATTR = "_tpu_split_dense_"
FULL_COUNT_ATTR = "_tpu_split_dense_count"
# Of a runner whose layer `arm_split_dense` armed: its `LayerForward.split`.
SPLIT_FORWARD_ATTR = "_tpu_split_forward"
# The slice width is rounded up to whole bf16 sublane tiles (the down slice's
# rows) and the up slice is zero-padded to whole lane tiles (its columns), the
# shapes `can_use_tp_decode_moe` admits. Each rank streams its padded slice of
# every hit expert, so a narrower even split streams fewer down bytes: 1856
# over 8 ranks is 240 rows, not 256.
SLICE_ALIGN = 16
LANES = 128

_OPS: dict[tuple, Any] = {}

# Per MoE layer (decoder layer index), the experts (checkpoint ids) a large
# step runs on the copy; other layers keep them on the EP path. Dense compute
# of 3 experts over all tokens costs every rank their share of the experts for
# every token; it pays in the layers listed, where on the bench's random-token
# prompts single experts take a large share of a step's routed rows (served
# captures, all 8 TensorCores, layer by layer with and without them). The ids
# are each layer's three most-picked experts over 400 8192-token windows of
# those prompts (CPU reference routing): the same three carry >= 89% (most
# layers >= 95%) of the rows the step's own three most-picked would. Layers 1,
# 3 and 13 measured slower with them. Fitted together with
# expert_placement_tp8_ep8.json, which balances the rows these layers leave on
# the EP path; the layers still take it when that table is not loaded.
HOT_EXPERTS: dict[int, tuple[int, ...]] = {
    6: (44, 68, 2),
    8: (73, 54, 86),
    10: (32, 60, 85),
    15: (88, 26, 81),
    17: (10, 111, 14),
    20: (54, 16, 51),
    22: (3, 55, 61),
    24: (17, 87, 109),
    27: (88, 37, 18),
    29: (44, 42, 64),
    31: (1, 19, 28),
    34: (23, 4, 40),
    36: (70, 40, 65),
    38: (94, 88, 64),
    40: (100, 15, 81),
    43: (125, 103, 51),
    45: (88, 38, 41),
    47: (73, 100, 35),
    49: (90, 19, 109),
    51: (71, 92, 100),
}


@dataclasses.dataclass(frozen=True)
class Hot:
    """The experts a layer's large steps run on the copy: the fixed copy slots
    `slots`, or the `pick` experts each step's tokens pick most."""

    slots: tuple[int, ...] = ()
    pick: int = 0

    def __bool__(self) -> bool:
        return bool(self.slots or self.pick)


def _round_up(x: int, align: int) -> int:
    return -(-x // align) * align


def slice_width(intermediate: int, n: int) -> int:
    return _round_up(-(-intermediate // n), SLICE_ALIGN)


def up_width(intermediate: int, n: int) -> int:
    return _round_up(slice_width(intermediate, n), LANES)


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
    """[e, hidden, >=intermediate] -> [n, e, hidden, up_width]: block i holds
    columns [i*w, (i+1)*w) of the unpadded intermediate dim, zero-filled past
    it and past w."""
    w = slice_width(intermediate, n)
    up = torch.nn.functional.pad(w13[..., :intermediate], (0, n * w - intermediate))
    up = up.reshape(*up.shape[:-1], n, w)
    up = torch.nn.functional.pad(up, (0, up_width(intermediate, n) - w))
    return up.permute(2, 0, 1, 3).contiguous()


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
    setattr(layer, HOT_ATTR, hot_experts_for(layer))
    statics = {
        "topk": layer.moe_config.experts_per_token,
        "activation": activation,
        "topk_weights_float32": topk_weights_float32,
    }
    setattr(layer, OP_ATTR, _get_op(**statics))
    setattr(layer, _STATICS_ATTR, statics)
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
    decode_in_layer_op: bool,
    hot: Hot = Hot(),
) -> jax.Array:
    decode = (hidden_states, w1_decode, w2_decode, topk_weights, topk_ids)
    if can_use_tp_decode_moe(*decode):
        if decode_in_layer_op:
            # `_layer_body` computes these rows; this result is not read.
            return jnp.zeros_like(hidden_states)
        return tp_decode_moe(*decode)
    if hot:
        # `_layer_body` computes the hot experts' pairs on the copy.
        num_experts = w1_decode.shape[0]
        ids = hot_ids(hot, topk_ids, num_experts)
        topk_ids = drop_experts(topk_ids, ids, num_experts)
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


def _moe_carrying(
    hidden_states: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_decode: jax.Array,
    w2_decode: jax.Array,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    experts_start: jax.Array,
    shared_up: jax.Array,
    shared_down: jax.Array,
    hot_up: jax.Array,
    hot_down: jax.Array,
    *,
    topk: int,
    activation: str,
    use_sparse_core: bool,
    onehot_moe_permute_threshold: int,
    topk_weights_float32: bool,
    decode_in_layer_op: bool,
    hot: Hot = Hot(),
) -> jax.Array:
    """`_moe`, also handed the model's whole dense expert weights
    (`arm_split_dense`), which it does not read: every bucket's graph then
    takes them as inputs at the same place, as one compiled graph's buckets
    must."""
    return _moe(
        hidden_states,
        w1,
        w2,
        w1_decode,
        w2_decode,
        topk_weights,
        topk_ids,
        experts_start,
        topk=topk,
        activation=activation,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        topk_weights_float32=topk_weights_float32,
        decode_in_layer_op=decode_in_layer_op,
        hot=hot,
    )


def _moe_rows(
    rows: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_decode: jax.Array,
    w2_decode: jax.Array,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    experts_start: jax.Array,
    *,
    hidden: int,
    scale: float,
    topk: int,
    activation: str,
    use_sparse_core: bool,
    onehot_moe_permute_threshold: int,
    topk_weights_float32: bool,
    hot: Hot = Hot(),
) -> jax.Array:
    """The EP path of `_moe` for a split-stream bucket whose rows arrive as
    `split_dense.pack_routing`'s column pairs: the SparseCore gather reads
    them as they are (`ragged_gather_col_pairs`), routing columns included,
    which meet `w1`'s zero rows past `hidden` (`arm_split_dense`); the bf16
    rows give only shapes. Returns this rank's partial of the layer, its dense
    experts being in the residual already: the routed partial's `hidden`
    columns as `combine` scales them, bf16(scale * routed)."""
    hidden_states = split_dense.from_pairs(rows)
    num_tokens = hidden_states.shape[0]
    # The SparseCore gather reads the pairs; other permutes read the rows.
    ragged = use_sparse_core and num_tokens * topk > onehot_moe_permute_threshold
    if hot:
        num_experts = w1_decode.shape[0]
        ids = hot_ids(hot, topk_ids, num_experts)
        topk_ids = drop_experts(topk_ids, ids, num_experts)
    # `fused_moe_func`'s EP path for unquantized experts, with the gather
    # reading the column pairs (its torch op takes no such operand).
    topk_weights = topk_weights.astype(
        jnp.float32 if topk_weights_float32 else hidden_states.dtype
    )
    local_ids = topk_ids - experts_start
    valid = (local_ids >= 0) & (local_ids < w1.shape[0])
    topk_weights = jnp.where(valid, topk_weights, jnp.zeros_like(topk_weights))
    topk_ids = jnp.where(valid, local_ids, jnp.full_like(local_ids, -1))
    routed = prepare_routed_gmm_inputs(
        hidden_states,
        topk_ids,
        topk_weights,
        local_num_experts=w1.shape[0],
        topk=topk,
        use_ep=True,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        gather_rows=(
            functools.partial(
                col_pairs.ragged_gather_col_pairs, rows, dtype=hidden_states.dtype
            )
            if ragged
            else None
        ),
    )
    if ragged and fused_moe_gmm.ragged_gather_reduce is rgr_v2.ragged_gather_reduce_v2:
        return _scaled_routed_experts(
            *routed,
            w1,
            w2,
            activation=activation,
            topk=topk,
            scale=scale,
            hidden=hidden,
        )
    out = moe_gmm(
        routed[0],
        w1,
        None,
        None,
        w2,
        None,
        None,
        *routed[1:],
        activation=activation,
        num_tokens=num_tokens,
        topk=topk,
        use_ep=True,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
    )
    return rgr_v2.scale_bf16(out[:num_tokens, :hidden], scale)


def _scaled_routed_experts(
    x,
    group_sizes,
    argsort_revert_indices,
    topk_weights_flat,
    valid_mask_flat,
    token_indices_sorted,
    w1,
    w2,
    *,
    activation: str,
    topk: int,
    scale: float,
    hidden: int,
):
    """`moe_gmm`'s EP SparseCore path for unquantized experts (no scales,
    biases or packed weights: `_moe_rows`' operands), then
    `rgr_v2.scale_bf16` of its `hidden` columns, with the combine writing that
    bf16 output itself (`rgr_v2.ragged_gather_reduce_v2_scaled`): no float32
    sums in HBM and no TensorCore pass over them before the reduce-scatter."""
    del token_indices_sorted  # the combine reads the revert indices
    group_offset = jnp.array([0], dtype=jnp.int32)
    up = fused_moe_gmm.gmm_wrapper(
        x, w1, None, None, group_sizes, group_offset, fuse_act=activation
    )
    down = fused_moe_gmm.gmm_wrapper(
        up[:, : w2.shape[1]],
        w2,
        None,
        None,
        group_sizes,
        group_offset,
        preferred_element_type=x.dtype,
    )
    return rgr_v2.ragged_gather_reduce_v2_scaled(
        down,
        argsort_revert_indices,
        topk_weights_flat,
        valid_mask_flat,
        reduce_group_size=topk,
        scale=scale,
        hidden_size=hidden,
    )


def _get_rows_op(
    *,
    hidden: int,
    scale: float,
    topk: int,
    activation: str,
    topk_weights_float32: bool,
    hot: Hot = Hot(),
):
    """`_moe_rows` as a torch op."""
    static = {
        "hidden": hidden,
        "scale": scale,
        "topk": topk,
        "activation": activation,
        "use_sparse_core": envs.USE_MOE_SPARSE_CORE,
        "onehot_moe_permute_threshold": resolve_onehot_permute_threshold(),
        "topk_weights_float32": topk_weights_float32,
        "hot": hot,
    }
    key = ("rows", *sorted(static.items()))
    op = _OPS.get(key)
    if op is None:
        op = _OPS[key] = pallas.jax_op(
            f"pallas::nemotron_h_split_rows_moe_{len(_OPS)}",
            functools.partial(_moe_rows, **static),
        )
        op.register_fake(
            lambda rows, w1, *args, **kwargs: rows.new_empty(
                (rows.shape[0], hidden), dtype=w1.dtype
            )
        )
    return op


def _get_op(
    *,
    topk: int,
    activation: str,
    topk_weights_float32: bool,
    decode_in_layer_op: bool = False,
    hot: Hot = Hot(),
    carries: bool = False,
):
    static = {
        "topk": topk,
        "activation": activation,
        "use_sparse_core": envs.USE_MOE_SPARSE_CORE,
        "onehot_moe_permute_threshold": resolve_onehot_permute_threshold(),
        "topk_weights_float32": topk_weights_float32,
        "decode_in_layer_op": decode_in_layer_op,
        "hot": hot,
    }
    key = ("moe", carries, *sorted(static.items()))
    op = _OPS.get(key)
    if op is None:
        fn = functools.partial(_moe_carrying if carries else _moe, **static)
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


# ---------------------------------------------------------------------------
# Large steps: a few hot experts, on the copy.
# ---------------------------------------------------------------------------
def hot_experts_of(topk_ids: jax.Array, num_experts: int, k: int) -> jax.Array:
    """The k experts this step's tokens pick most ([k] ids). Every rank routes
    the same tokens, so every rank picks the same experts."""
    # The counts as a one-hot contraction on the MXU (exact: 0/1 summands in
    # f32): an 8192-token step's 49k picks reduce 8x faster than on the VPU.
    picks = jax.nn.one_hot(topk_ids.reshape(-1), num_experts, dtype=jnp.bfloat16)
    ones = jnp.ones((picks.shape[0],), jnp.bfloat16)
    counts = jnp.einsum("r,re->e", ones, picks, preferred_element_type=jnp.float32)
    return lax.top_k(counts, k)[1]


def _take(w: jax.Array, ids: jax.Array) -> jax.Array:
    """w[ids] as one dynamic slice per id: TPU lowers the gather of whole
    expert slices to a copy of all of `w`."""
    return jnp.stack(
        [lax.dynamic_index_in_dim(w, ids[j], keepdims=False) for j in range(len(ids))]
    )


def hot_ids(
    hot: Hot, topk_ids: jax.Array, num_experts: int
) -> tuple[int, ...] | jax.Array:
    """The copy slots of `hot`'s experts for this step: the fixed slots, or
    the [k] experts the step's tokens pick most."""
    if hot.slots:
        return hot.slots
    return hot_experts_of(topk_ids, num_experts, hot.pick)


def drop_experts(
    topk_ids: jax.Array, ids: tuple[int, ...] | jax.Array, num_experts: int
) -> jax.Array:
    """`topk_ids` with the pairs of experts `ids` moved to id `num_experts`,
    which no EP rank holds, so the EP path skips them."""
    # One elementwise compare per expert keeps [T, topk]'s layout; a compare
    # against a [k] axis is relaid out around the reduce.
    dropped = functools.reduce(jnp.logical_or, (topk_ids == e for e in ids))
    return jnp.where(dropped, num_experts, topk_ids)


def shared_and_hot_experts(
    x, shared_up_t, shared_down, up, down, topk_weights, topk_ids, ids, *, scale
):
    """`shared_expert` plus this rank's partial of experts `ids`' scaled
    routed output (`scale` x routing weight x expert), run densely over all
    tokens on their slices of the copy (`up` [k, H, wu], `down` [k, w, H]): a
    token that did not pick an expert has routing weight 0 for it. The
    experts' activations, scaled before their bf16 rounding, join the shared
    expert's in one down projection, so the result is rounded once."""
    f32 = jnp.float32
    rows, hidden = x.shape
    k, w = len(ids), down.shape[1]
    nt = (((1,), (1,)), ((), ()))
    u = _round_to_bf16(lax.dot_general(x, shared_up_t, nt, preferred_element_type=f32))
    a = _round_to_bf16(jnp.square(jnp.maximum(u, 0.0))).astype(jnp.bfloat16)
    # The up slice is zero past the down slice's w rows.
    uh = jnp.einsum("th,khn->tkn", x, up, preferred_element_type=f32)
    uh = uh[..., :w]
    weight = hot_weights(topk_weights, topk_ids, ids)
    ah = jnp.square(jnp.maximum(uh, 0.0)) * (scale * weight)[..., None]
    acts = jnp.concatenate([a, ah.astype(jnp.bfloat16).reshape(rows, k * w)], axis=1)
    weights = jnp.concatenate([shared_down, down.reshape(k * w, hidden)])
    y = _round_to_bf16(jnp.dot(acts, weights, preferred_element_type=f32))
    return y.astype(jnp.bfloat16)


def _round_to_bf16(v):
    return lax.reduce_precision(v, exponent_bits=8, mantissa_bits=7)


# ---------------------------------------------------------------------------
# The whole MoE layer, its TP all-reduce included (`arm_layer_all_reduce`).
# ---------------------------------------------------------------------------
def _layer_body(
    hidden_states,
    w1_decode,
    w2_decode,
    topk_weights,
    topk_ids,
    shared_up,
    shared_down,
    routed,
    rank,
    *,
    axis: str,
    n: int,
    max_rows: int,
    tile: int,
    scale: float,
    hot: Hot = Hot(),
    reduce: bool = True,
):
    """One rank's MoE layer output summed over mesh `axis`, inside shard_map;
    with `reduce` False, this rank's partial (`sequence_parallel` sums it).

    `routed` is the EP path's routed partial, read only for row counts the
    copy does not take; with `hot`, it leaves out the pairs of the hot
    experts, which `shared_and_hot_experts` adds from the copy. As vLLM's MoE
    runner: the shared expert's partial
    (`shared_expert` on this rank's `shared_up` [H, S] / `shared_down` [S, H]
    slices),
    bf16(shared + bf16(scale * routed)) (`combine`), then the TP all-reduce of
    `all_reduce.reduce_rows`; a decode step whose all-reduce is the two-shot
    kernel runs all of it in `tp_decode_moe_all_reduce`.
    """
    from vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b.adapter import (
        all_reduce,
    )

    rows, hidden = hidden_states.shape
    decode = (hidden_states, w1_decode, w2_decode, topk_weights, topk_ids)
    width = all_reduce.padded_width(hidden, n)
    shared_up_t = shared_up.T
    fused = reduce and all_reduce.takes_kernel(rows, max_rows, tile)
    fused = fused and can_use_tp_decode_moe_all_reduce(
        *decode, shared_up_t, shared_down, n_ranks=n, width=width, scale=scale
    )
    if fused:
        out = tp_decode_moe_all_reduce(
            *decode,
            shared_up_t,
            shared_down,
            rank,
            n_ranks=n,
            width=width,
            scale=scale,
        )
        return out[:, :hidden]
    if can_use_tp_decode_moe(*decode):
        routed = tp_decode_moe(*decode)
        shared = shared_expert(hidden_states, shared_up_t, shared_down)
    elif hot:
        ids = hot_ids(hot, topk_ids, w1_decode.shape[0])
        # Fixed slots are constant slices of the copy, taken per step like
        # picked ones: more operands on this op would reach every decode program.
        taken = jnp.asarray(ids, jnp.int32)
        shared = shared_and_hot_experts(
            hidden_states,
            shared_up_t,
            shared_down,
            _take(w1_decode, taken),
            _take(w2_decode, taken),
            topk_weights,
            topk_ids,
            ids,
            scale=scale,
        )
    else:
        shared = shared_expert(hidden_states, shared_up_t, shared_down)
    if not reduce:
        return combine(shared, routed, scale)
    return all_reduce.reduce_rows(
        combine(shared, routed, scale),
        rank,
        axis=axis,
        n=n,
        hidden=hidden,
        max_rows=max_rows,
        tile=tile,
    )


def _layer_op(
    mesh,
    n: int,
    max_rows: int,
    tile: int,
    scale: float,
    hot: Hot = Hot(),
    reduce: bool = True,
):
    key = ("layer", mesh, n, max_rows, tile, scale, hot, reduce)
    op = _OPS.get(key)
    if op is not None:
        return op
    axis = mesh.axis_names[0]
    specs = (P(axis),) * 9
    sharded = jax.shard_map(
        functools.partial(
            _layer_body,
            axis=axis,
            n=n,
            max_rows=max_rows,
            tile=tile,
            scale=scale,
            hot=hot,
            reduce=reduce,
        ),
        mesh=mesh,
        in_specs=specs,
        out_specs=P(axis),
        check_vma=False,
    )

    # torch_tpu reads a jax_op's operand types from these annotations.
    def fn(
        hidden_states: jax.Array,
        w1_decode: jax.Array,
        w2_decode: jax.Array,
        topk_weights: jax.Array,
        topk_ids: jax.Array,
        shared_up: jax.Array,
        shared_down: jax.Array,
        routed: jax.Array,
        rank: jax.Array,
    ) -> jax.Array:
        args = (
            hidden_states,
            w1_decode,
            w2_decode,
            topk_weights,
            topk_ids,
            shared_up,
            shared_down,
            routed,
            rank,
        )
        return sharded(
            *(jax.device_put(a, NamedSharding(mesh, s)) for a, s in zip(args, specs))
        )

    op = _OPS[key] = pallas.jax_op(
        f"pallas::nemotron_h_decode_moe_layer_{len(_OPS)}",
        fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=P(axis),
    )
    op.register_fake(
        lambda hidden_states, *args, **kwargs: torch.empty_like(hidden_states)
    )
    return op


def _full_weights_op(mesh, slots: tuple[int, ...]):
    """torch op: `split_dense.full_weights_body` over `mesh`, at load."""
    key = ("full", mesh, slots)
    op = _OPS.get(key)
    if op is not None:
        return op
    axis = mesh.axis_names[0]
    specs = (P(axis),) * 4
    outs = (P(axis),) * (4 if slots else 2)
    sharded = jax.shard_map(
        functools.partial(split_dense.full_weights_body, axis=axis, slots=slots),
        mesh=mesh,
        in_specs=specs,
        out_specs=outs,
        check_vma=False,
    )

    # torch_tpu reads a jax_op's operand types from these annotations.
    def fn(
        shared_up: jax.Array,
        shared_down: jax.Array,
        w1_decode: jax.Array,
        w2_decode: jax.Array,
    ) -> tuple[jax.Array, ...]:
        args = (shared_up, shared_down, w1_decode, w2_decode)
        return sharded(
            *(jax.device_put(a, NamedSharding(mesh, s)) for a, s in zip(args, specs))
        )

    op = _OPS[key] = pallas.jax_op(
        f"pallas::nemotron_h_split_dense_weights_{len(_OPS)}",
        fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=outs,
    )
    return op


def carried_weights(layer) -> tuple[torch.Tensor, ...]:
    """The model's whole dense expert weights if routed-experts `layer` holds
    them (`arm_split_dense`), else ()."""
    return tuple(
        getattr(layer, f"{FULL_ATTR}{i}")
        for i in range(getattr(layer, FULL_COUNT_ATTR, 0))
    )


def split_operands(mixer, owner) -> tuple[torch.Tensor, ...]:
    """What `mixer`'s layer hands its norm op (`sequence_parallel.
    _split_norm_body`) after the gate: its routed experts' weights in the
    order `LayerForward` first passes them, the model's whole dense expert
    weights (held by the layer of mixer `owner`), and its shared expert's
    TP slices."""
    layer = mixer.experts.routed_experts
    shared_mlp = mixer.experts.shared_experts._layer
    return (
        layer.w13_weight,
        layer.w2_weight,
        getattr(layer, W13_ATTR),
        getattr(layer, W2_ATTR),
        layer._experts_start,
        *carried_weights(owner.experts.routed_experts),
        shared_mlp.up_proj.weight,
        shared_mlp.down_proj.weight,
    )


def split_forward(mixer, rows, topk_weights, topk_ids):
    """vLLM's `NemotronHMoE.forward` (no latent projections, no
    sequence-parallel MoE) for a layer `arm_split_dense` armed, its rows as
    `split_dense.pack_routing`'s column pairs, its routing given and its dense
    experts already in the residual (`split_dense`)."""
    runner = mixer.experts
    split = getattr(runner, SPLIT_FORWARD_ATTR)
    return split(runner, rows, topk_weights, topk_ids)


class LayerForward:
    """A MoE runner's forward for a layer with the decode copy, the TP
    all-reduce included (`moe_runner.RUNNER_FORWARD_ATTR`).

    As vLLM's `MoERunner.forward` with this model's layers (no gate, input or
    output transform in the runner, a relu2 shared expert, the routed scale
    applied to the routed output): routing, the EP path's routed partial for
    steps the copy does not take, then `_layer_body`, which computes the
    shared expert's TP partial from its weights. Every bucket calls the same
    two ops with the same operands; a bucket whose residual stream is split
    (`sequence_parallel.shards_rows`) takes `partial_op`, the layer op that
    leaves the TP sum to the next layer's reduce-scatter.
    """

    def __init__(self, layer_op, ep_op, rank: torch.Tensor) -> None:
        self.layer_op = layer_op
        self.partial_op = None
        self.split_ep_op = None
        self.ep_op = ep_op
        self.rank = rank

    def _routed(self, runner, hidden_states, router_logits):
        layer = runner.routed_experts
        router_logits = runner.router.prepare_monolithic_logits(router_logits)
        topk_weights, topk_ids = moe_routing.route(
            layer,
            hidden_states,
            router_logits,
            topk_weights_float32=runner._quant_method._tpu_topk_weights_float32,
        )
        routed = self._ep(layer, hidden_states, topk_weights, topk_ids)
        return routed, topk_weights, topk_ids

    def _ep(self, layer, hidden_states, topk_weights, topk_ids):
        return self.ep_op(
            hidden_states,
            layer.w13_weight,
            layer.w2_weight,
            getattr(layer, W13_ATTR),
            getattr(layer, W2_ATTR),
            topk_weights,
            topk_ids,
            layer._experts_start,
            *carried_weights(layer),
        )

    def split(self, runner, rows, topk_weights, topk_ids):
        """The layer's partial on a split-stream bucket whose routing and
        dense experts its norm op computed (`split_forward`)."""
        layer = runner.routed_experts
        partial = self.split_ep_op(
            rows,
            layer.w13_weight,
            layer.w2_weight,
            getattr(layer, W13_ATTR),
            getattr(layer, W2_ATTR),
            topk_weights,
            topk_ids,
            layer._experts_start,
        )
        return runner._maybe_add_zero_expert_output(partial)

    def __call__(self, runner, hidden_states, router_logits):
        layer = runner.routed_experts
        shared_mlp = runner.shared_experts._layer
        routed, topk_weights, topk_ids = self._routed(
            runner, hidden_states, router_logits
        )
        w1_decode, w2_decode = getattr(layer, W13_ATTR), getattr(layer, W2_ATTR)
        layer_op = self.layer_op
        if sequence_parallel.shards_rows(hidden_states.shape[0]):
            layer_op = self.partial_op
        out = layer_op(
            hidden_states,
            w1_decode,
            w2_decode,
            topk_weights,
            topk_ids,
            shared_mlp.up_proj.weight,
            shared_mlp.down_proj.weight,
            routed,
            self.rank,
        )
        return runner._maybe_add_zero_expert_output(out)


def _layer_forward_refusal(runner, hidden: int) -> str | None:
    """None when `LayerForward` computes what `runner`'s stock forward does."""
    cfg = runner.moe_config
    if runner.gate is not None:
        return "the runner holds the gate"
    if runner.shared_experts is None or runner.shared_expert_gate is not None:
        return "no shared expert, or a gated one"
    reason = _shared_expert_refusal(runner.shared_experts._layer, hidden)
    if reason is not None:
        return reason
    if (
        runner.routed_input_transform is not None
        or runner.routed_output_transform is not None
    ):
        return "a routed input or output transform"
    if cfg.hidden_dim != hidden:
        return f"the MoE hidden dim {cfg.hidden_dim} is not {hidden}"
    if cfg.is_sequence_parallel or cfg.skip_final_all_reduce:
        return "the runner does not end in the TP all-reduce"
    return None


def _is_flipped_bf16_linear(linear) -> bool:
    """A bias-free bf16 linear that VllmUnquantizedLinearMethod runs, its
    weight flipped to [in, out] at load."""
    from vllm_torchtpu.layers.adapter.linear_common import (
        KEEP_VLLM_LAYOUT_ATTR,
        WEIGHT_FLIPPED_ATTR,
    )
    from vllm_torchtpu.layers.adapter.quantization.unquantized import (
        VllmUnquantizedLinearMethod,
    )

    weight = getattr(linear, "weight", None)
    return (
        isinstance(getattr(linear, "quant_method", None), VllmUnquantizedLinearMethod)
        and weight is not None
        and weight.dtype == torch.bfloat16
        and weight.dim() == 2
        and getattr(linear, WEIGHT_FLIPPED_ATTR, False)
        and not getattr(linear, KEEP_VLLM_LAYOUT_ATTR, False)
        and getattr(linear, "bias", None) is None
    )


def _shared_expert_refusal(mlp, hidden: int) -> str | None:
    """None when `shared_expert` computes what the shared expert module
    `mlp` (vLLM's NemotronHMLP: up_proj, relu2, down_proj) does."""
    from vllm.model_executor.layers.activation import ReLUSquaredActivation

    up, down = getattr(mlp, "up_proj", None), getattr(mlp, "down_proj", None)
    if not isinstance(getattr(mlp, "act_fn", None), ReLUSquaredActivation):
        return "the shared expert is not a relu2 MLP"
    if not (_is_flipped_bf16_linear(up) and _is_flipped_bf16_linear(down)):
        return "the shared expert's linears are not unquantized flipped bf16"
    shape = tuple(up.weight.shape)
    if shape[0] != hidden or tuple(down.weight.shape) != shape[::-1]:
        return f"shared expert weights {shape} / {tuple(down.weight.shape)}"
    return None


def hot_experts_for(layer) -> Hot:
    """The experts `layer`'s large steps run on the copy: with
    NEMOTRON_H_TP_HOT_EXPERTS set, that many most-picked per step; else the
    layer's `HOT_EXPERTS` entry, at the copy slots the placement gave them."""
    from vllm_torchtpu.layers.adapter import expert_placement

    pick = envs.NEMOTRON_H_TP_HOT_EXPERTS
    if pick is not None:
        if pick > layer.global_num_experts:
            raise ValueError(
                f"NEMOTRON_H_TP_HOT_EXPERTS={pick}: {layer.layer_name} has "
                f"{layer.global_num_experts} experts"
            )
        return Hot(pick=pick)
    ids = HOT_EXPERTS.get(expert_placement.layer_index(layer.layer_name), ())
    if any(e >= layer.global_num_experts for e in ids):
        raise ValueError(
            f"HOT_EXPERTS lists experts {ids} for {layer.layer_name}, which has "
            f"{layer.global_num_experts}"
        )
    order = expert_placement.expert_order(layer)
    return Hot(slots=tuple(ids if order is None else map(order.index, ids)))


def count_moe_layers(model) -> int:
    """The MoE runners in `model`."""
    from vllm_torchtpu.layers.adapter.custom_ops.moe_runner import VllmMoERunner

    return sum(isinstance(m, VllmMoERunner) for m in model.modules())


def arm_layer_all_reduce(model, decode_all_reduce) -> int:
    """Serve every MoE layer with the decode copy through `LayerForward`,
    whose decode steps run the TP all-reduce in the expert kernel; returns
    how many layers. Called by `DecodeAllReduce.setup` once its op passed
    the self-test, with its mesh, rank and row counts.

    Every rank must arm the same layers: the kernel's collectives start at
    entry.
    """
    from vllm_torchtpu.layers.adapter.custom_ops.moe_runner import (
        RUNNER_FORWARD_ATTR,
        VllmMoERunner,
    )

    ar = decode_all_reduce
    armed: list[tuple[LayerForward, float, Hot]] = []
    for runner in model.modules():
        if not isinstance(runner, VllmMoERunner):
            continue
        layer = runner.routed_experts
        if getattr(layer, OP_ATTR, None) is None:
            continue
        reason = _layer_forward_refusal(runner, ar.hidden)
        if reason is not None:
            logger.info_once("NemotronH MoE layer all-reduce stays apart: %s", reason)
            continue
        hot = getattr(layer, HOT_ATTR)
        ep_op = _get_op(
            **getattr(layer, _STATICS_ATTR), decode_in_layer_op=True, hot=hot
        )
        scale = float(runner.routed_scaling_factor)
        layer_op = _layer_op(ar.mesh, ar.n, ar.max_rows, ar.tile, scale, hot)
        forward = LayerForward(layer_op, ep_op, ar.rank)
        setattr(runner, RUNNER_FORWARD_ATTR, forward)
        armed.append((forward, scale, hot))
    # After every reducing op, so those keep the names they are built with.
    for forward, scale, hot in armed:
        forward.partial_op = _layer_op(
            ar.mesh, ar.n, ar.max_rows, ar.tile, scale, hot, reduce=False
        )
    if armed:
        logger.info(
            "NemotronH decode MoE: %d layers all-reduce in the expert kernel "
            "at %d..%d rows",
            len(armed),
            ar.tile,
            ar.max_rows,
        )
    return len(armed)


def _split_refusal(mixer, runner) -> str | None:
    """None when `split_dense.route` routes as `LayerForward` does
    (`moe_routing.route`) for `mixer`'s layer and its hot experts are fixed."""
    from vllm_torchtpu.kernels.router_topk import supports_biased

    layer = runner.routed_experts
    if getattr(layer, HOT_ATTR).pick:
        return "the hot experts are picked per step"
    if envs.TPU_MOE_ROUTER_TOPK != "rowmax":
        return "the router top-k is not the biased row-max kernel"
    if moe_routing._SIMULATION_STRATEGY is not None:
        return "routing is simulated"
    if (
        layer.custom_routing_function is not None
        or getattr(layer, "hash_indices_table", None) is not None
        or layer.capture_fn is not None
    ):
        return "a custom, hashed or captured routing"
    groups = layer.num_expert_group
    if layer.use_grouped_topk and groups > 1 and layer.topk_group < groups:
        return "grouped top-k routing"
    bias = layer.e_score_correction_bias
    if layer.scoring_func != "sigmoid" or bias is None or not layer.renormalize:
        return "not renormalized sigmoid scores with a score bias"
    if bias is not mixer.gate.e_score_correction_bias:
        return "the experts' score bias is not the gate's"
    topk = layer.moe_config.experts_per_token
    if not supports_biased(layer.global_num_experts, topk):
        return "the router shape is not the biased kernel's"
    if runner._quant_method._tpu_topk_weights_float32:
        return "tpu_moe_topk_weights_float32 is set"
    gate = mixer.gate
    if gate.weight.dtype != torch.float32:
        return f"the gate is {gate.weight.dtype}, not float32"
    if tuple(gate.weight.shape) != (layer.global_num_experts, layer.hidden_size):
        return f"the gate weight is laid out {tuple(gate.weight.shape)}, not [E, H]"
    # `split_dense.route` computes the logits in one bf16 pass, as the gate
    # does for a weight bf16 holds exactly; TpuGateLinear's bf16x3 tier for
    # other fp32 weights would pick some experts differently.
    if getattr(gate, "allow_tpu_bf16x3_router_gemm", False):
        return "the gate runs the bf16x3 router GEMM"
    return None


def arm_split_dense(model, decode_all_reduce) -> tuple[dict[Any, dict], int]:
    """The MoE decoder layers of `model` whose routing and dense experts can
    run on each rank's rows (`split_dense`): those `arm_layer_all_reduce`
    armed that `_split_refusal` admits, each -> its statics of
    `sequence_parallel._split_norm_body`; and the index of the decoder layer
    that holds the model's whole dense expert weights: every armed layer's
    shared expert and hot experts, gathered here from the ranks' slices
    (collective over the mesh: every rank must call it) and stacked over the
    layers. Its experts' op is handed them too (`_moe_carrying`), which puts
    them into every bucket's graph at the place the split-stream graph takes
    them first. Called once the split residual stream is armed
    (`sequence_parallel.arm_split`)."""
    from vllm_torchtpu.layers.adapter.custom_ops.moe_runner import (
        RUNNER_FORWARD_ATTR,
    )

    if not envs.NEMOTRON_H_SPLIT_DENSE_EXPERTS:
        logger.info_once(
            "NemotronH MoE routing and dense experts stay after the "
            "all-gather: NEMOTRON_H_SPLIT_DENSE_EXPERTS=0"
        )
        return {}, 0
    ar = decode_all_reduce
    armed = []  # (index, decoder layer, runner, hot)
    for index, decoder_layer in enumerate(model.model.layers):
        runner = getattr(decoder_layer.mixer, "experts", None)
        if not isinstance(getattr(runner, RUNNER_FORWARD_ATTR, None), LayerForward):
            continue
        hot = getattr(runner.routed_experts, HOT_ATTR)
        reason = _split_refusal(decoder_layer.mixer, runner)
        if reason is None and hot.slots and armed:
            k = next((len(h.slots) for *_, h in armed if h.slots), len(hot.slots))
            if len(hot.slots) != k:
                reason = "hot expert counts differ between layers"
        if reason is not None:
            logger.info_once(
                "NemotronH MoE routing and dense experts stay after the all-gather: %s",
                reason,
            )
            continue
        armed.append((index, decoder_layer, runner, hot))
    if not armed:
        return {}, 0
    shared_up, shared_down, hot_up, hot_down = [], [], [], []
    layers = {}
    for i, (_, decoder_layer, runner, hot) in enumerate(armed):
        layer = runner.routed_experts
        shared_mlp = runner.shared_experts._layer
        weights = _full_weights_op(ar.mesh, hot.slots)(
            shared_mlp.up_proj.weight,
            shared_mlp.down_proj.weight,
            getattr(layer, W13_ATTR),
            getattr(layer, W2_ATTR),
        )
        shared_up.append(weights[0])
        shared_down.append(weights[1])
        hot_layer = None
        if hot.slots:
            hot_layer = len(hot_up)
            hot_up.append(weights[2])
            hot_down.append(weights[3])
        del weights
        _pad_up_rows(
            layer,
            split_dense.packed_width(
                layer.hidden_size, layer.moe_config.experts_per_token
            ),
        )
        forward = getattr(runner, RUNNER_FORWARD_ATTR)
        scale = float(runner.routed_scaling_factor)
        statics = getattr(layer, _STATICS_ATTR)
        forward.split_ep_op = _get_rows_op(
            hidden=layer.hidden_size,
            scale=scale,
            topk=statics["topk"],
            activation=statics["activation"],
            topk_weights_float32=statics["topk_weights_float32"],
            hot=hot,
        )
        setattr(runner, SPLIT_FORWARD_ATTR, forward.split)
        if i == 0:
            forward.ep_op = _get_op(
                **getattr(layer, _STATICS_ATTR),
                decode_in_layer_op=True,
                hot=hot,
                carries=True,
            )
        layers[decoder_layer] = {
            "topk": layer.moe_config.experts_per_token,
            "weight_scale": float(layer.routed_scaling_factor),
            "scale": scale,
            "layer": i,
            "hot_layer": hot_layer,
            "slots": hot.slots,
        }
    # New tensors from torch.stack: writing each layer into slices of
    # preallocated buffers left torch_tpu re-materializing all of them (an
    # as_strided program over the 2.2 GB) before every forward.
    full = [torch.stack(shared_up), torch.stack(shared_down)]
    if hot_up:
        full += [torch.stack(hot_up), torch.stack(hot_down)]
    else:  # no hot experts anywhere: nothing reads these
        full += [shared_up[0].new_empty((0, 0, shared_up[0].shape[-1]))] * 2
    del shared_up, shared_down, hot_up, hot_down
    owner = armed[0][0]
    holder = armed[0][2].routed_experts
    for i, w in enumerate(full):
        holder.register_buffer(f"{FULL_ATTR}{i}", w, persistent=False)
    setattr(holder, FULL_COUNT_ATTR, len(full))
    logger.info(
        "NemotronH MoE: %d layers route and run their dense experts on each "
        "rank's rows beside the norm's all-gather on split-stream buckets "
        "(whole dense weights %s)",
        len(layers),
        [tuple(w.shape) for w in full],
    )
    return layers, owner


def _pad_up_rows(layer, width: int) -> None:
    """Zero-pad routed-experts `layer`'s up projection [E, H, I] to `width`
    rows: the split-stream EP path multiplies whole packed rows with it
    (`_moe_rows`). After the decode copy is built, which reads its H rows."""
    from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR

    w13 = layer.w13_weight
    padded = torch.nn.functional.pad(w13.data, (0, 0, 0, width - w13.shape[1]))
    layer.w13_weight = torch.nn.Parameter(padded, requires_grad=False)
    setattr(layer.w13_weight, WEIGHT_FLIPPED_ATTR, True)
