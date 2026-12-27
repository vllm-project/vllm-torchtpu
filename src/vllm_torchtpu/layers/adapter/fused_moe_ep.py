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
"""Torch bridge for the fused expert-parallel MoE kernel.

The default MoE path pays the expert-parallel exchange as two separate
collectives around a per-rank compute chain: vLLM all-gathers the tokens, this
rank routes them, permutes, runs two grouped matmuls, combines, and then vLLM
reduce-scatters the result. A phased profile of Qwen3.5-397B at 8k1k/c256 puts
that reduce-scatter at 1190 us per MoE layer and shows it fully exposed --
nothing in the layer is left to overlap it with -- while the symmetric
all-gather of the same 134 MB is hidden behind the compute at 36 us.

This path hands the whole layer to one SPMD program instead. The kernel selects
its own top-k, pushes each routed row straight to the rank that owns its
expert, runs the expert matmuls, and pushes results back, so the transport
overlaps the matmuls rather than bracketing them. It replaces, per layer: the
router's full 512-wide sort, both routed-row argsorts, the SparseCore permute,
both grouped matmuls, the combine, and both collectives.

``MOE_FUSED_EP_KERNEL_MIN_TOKENS`` decides once, at weight load, against the
scheduler's largest batch, whether to arm this for the deployment. Where it is
armed it serves every step, decode included.

Upstream's recipe instead picks per step and leaves decode on the grouped-matmul
path, on the reasoning that decode is weight-bandwidth bound with no transport
to hide. That is right for their configuration and wrong for Qwen3.5-397B at
DP8+EP, measured: arming everything gives 33,304 tok/s against 30,888 for the
grouped-matmul path, and decode gets *faster* too, 54.87 ms median TPOT against
56.86. At hidden 4096 the combine this replaces is worth paying a kernel for
even at decode. The 35B proxy predicts the opposite (TPOT +3.9%), which is the
usual story for anything that scales with hidden size.
"""

import functools
import math
from typing import Any

import jax
import jax.numpy as jnp
import torch
from jax import lax
from jax.sharding import PartitionSpec
from torch_tpu._internal.pallas import jax_op

import vllm_torchtpu.envs as envs
from vllm_torchtpu.distributed.ep_mesh import (
    EP_AXIS_NAME,
    build_ep_mesh,
    ep_mesh_index,
    ep_rank_order,
    ep_sorted_gather_group,
    ep_token_replica_groups,
)
from vllm_torchtpu.kernels.fused_moe.v2.host import (
    HIDDEN_LANE_BLOCK,
    PACK4,
    PRESUM_MAX_STRIDE,
    U32_SUBLANE_TILE,
    mesh_wire_hops,
    presum_smem_bytes,
    presum_supported,
    ragged_stride_bound,
    relay_smem_bytes,
    relay_tokens_bound,
    token_gather_smem_bytes,
)
from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import fresh_buffer, synchronize_tensors

logger = init_logger(__name__)

# The tile height the kernel slabs rows into, and the unit its ragged stride
# rounds to. The kernel's routing tables are built against this value, so it
# is not free to change here alone.
_TILE_M = 128

# SMEM used by the resident routing tables and Mosaic's scalar working set,
# excluding the two fixed token-gather windows. Measured by subtracting the
# former full token-gather scalar-prefetch table at the allocation boundary.
_SMEM_OVERHEAD_BYTES = 236 * 1024

# One op for every shape: `fused_ep_moe_v2` derives its routing block and ragged
# stride from the operands when they are not given, so nothing here has to vary
# with the token count -- which is what keeps the token count out of the traced
# graph.
FUSED_MOE_EP_OP_NAME = "pallas::fused_moe_ep"

# Ops are built at weight-load time and the compiled forward may only look them
# up: a `jax.sharding.Mesh` holds a numpy object array of TpuDevice, and Dynamo
# tries to turn anything it sees into a tensor, so the mesh must never appear in
# a traced frame.
#
# Keyed by what the op closes over rather than held in one slot, because
# `prebuild_fused_moe_ep` runs once per MoE layer and a single slot is
# last-writer-wins: a model whose layers disagree on topk, renormalize or the
# activation would run every layer through whichever one loaded last. Keyed
# rather than one object per layer because the op object is what torch_tpu
# exports and compiles, so a per-layer object re-exports the same program once
# per MoE layer -- 60 times on Qwen3.5-397B.
#
# WHICH layers are armed is a separate question, and not one this key can
# answer: two of prebuild's refusals -- the SMEM bound and the weight contract
# -- read things that are not in it. So prebuild hands the op back to the caller
# and the caller records it on the layer's own quant method; see
# `fused_moe_ep_supported`.
_OPS: dict[tuple, Any] = {}
# This is a fact about the mesh, not about a layer, so one copy for the process
# is what it is: every layer in a deployment sees the same EP group.
# This rank's mesh index, as a device tensor. The kernel needs it as data;
# see the note in fused_ep_moe_v2 on why a value computed inside the traced
# function turns into a `partition-id` XLA will not accept.
_RANK_BUFFER: Any = None

# The attribute prebuild's result is recorded under, on the quant method that
# owns the layer. vLLM builds one quant method per MoE layer
# (`Fp8Config.get_quant_method`), so this is per-layer state without a registry
# that has to be torn down between models in one process.
FUSED_MOE_EP_OP_ATTR = "_fused_moe_ep_op"


def _squeeze_channel_scale(
    scale: torch.Tensor, experts: int, channels: int
) -> torch.Tensor | None:
    """Our GMM scales are 4-D ``[E, blocks, 1, N]``; the kernel takes ``[E, N]``.

    Only the per-output-channel form (one block) converts: a real block-scaled
    weight is a different kernel format and is refused rather than silently
    flattened.
    """
    if scale is None:
        return None
    s = scale
    while s.ndim > 2:
        if s.shape[1] != 1:
            return None
        s = s.squeeze(1)
    if s.shape != (experts, channels):
        return None
    return s.contiguous()


def fused_moe_ep_supported(owner: Any) -> bool:
    """Whether `prebuild_fused_moe_ep` armed the fused path for this layer.

    `owner` is the layer's quant method -- one per MoE layer -- or anything
    else prebuild's result was recorded on. Asked per layer rather than per
    process because prebuild refuses on things that vary by layer, so a
    process-wide answer would let a refused layer run through an armed one's
    program.

    Takes no tensor on purpose. A per-step choice would have to branch on the
    token count, and vLLM traces the backbone once with that dimension dynamic,
    so the first bucket traced freezes the decision for every other bucket:
    measured, gating that way fused one of eleven buckets and gave back the
    whole win (30,667 tok/s against 33,304). vllm-torchtpu #474 exists to fix
    exactly that, by reading Dynamo's shape guards and retracing per bucket. It
    was tried here and reverted -- its warmup ladder goes out of step with a
    partition that falls mid-ladder ("artifact_compile_range_8_8 was left to a
    later trace (s18 >= 128) and never compiled"), and every request failed.
    Revisit if that PR lands with the ladder issue resolved; the gain on offer
    is decode steps skipping this kernel's ~180 us per-call fixed cost.
    """
    return getattr(owner, FUSED_MOE_EP_OP_ATTR, None) is not None


def _build_op(
    mesh,
    topk: int,
    renormalize: bool,
    activation: str,
    mesh_expert_order: tuple[int, ...] | None,
    sharded_plan: bool,
    weight_format="fp8",
    rhs_qb=None,
    scoring_fn="softmax",
    has_score_bias=False,
    routed_scaling_factor=1.0,
    has_hash_ids=False,
    *,
    token_replica_groups=None,
    sorted_gather=None,
):
    """The op for this closure, built once per distinct closure and reused.

    `sorted_gather` is `ep_sorted_gather_group()`'s (group, positions), or
    None for the single fused program. With it the op is a `_SortedGatherOp`.
    """
    from vllm_torchtpu.kernels.fused_moe.v2 import WeightFormat, fused_ep_moe_v2

    key = (
        topk,
        renormalize,
        activation,
        mesh_expert_order,
        sharded_plan,
        weight_format,
        rhs_qb,
        scoring_fn,
        has_score_bias,
        routed_scaling_factor,
        has_hash_ids,
        token_replica_groups,
        None if sorted_gather is None else sorted_gather[1],
    )
    cached = _OPS.get(key)
    if cached is not None:
        return cached

    # Each distinct closure gets its own torch op name: two `CustomOpDef`s
    # registered under one qualname do not raise, they silently share a
    # dispatch entry, and the second closure would then serve the first.
    name = FUSED_MOE_EP_OP_NAME if not _OPS else f"{FUSED_MOE_EP_OP_NAME}_{len(_OPS)}"

    routing_kw = dict(
        scoring_fn=scoring_fn, routed_scaling_factor=routed_scaling_factor
    )

    # Any: the layer, route or compute result depending on bias_kw's stage;
    # each wrapper below declares the one it returns.
    def call(x, w1, w2, w1_scale, w2_scale, gating, rank, **bias_kw) -> Any:
        # The router's top-k selector writes into an f32 accumulator ref, so a
        # bf16 gate output -- which is what the model's gate matmul produces --
        # fails inside the kernel on a dtype mismatch. Widen at the boundary;
        # softmax runs in f32 on this path anyway.
        return fused_ep_moe_v2(
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            gating.astype(jnp.float32),
            rank=rank,
            topk=topk,
            renormalize=renormalize,
            mesh=mesh,
            capacity=_TILE_M,
            block=None,
            ragged_stride=None,
            weight_format=WeightFormat(weight_format),
            rhs_qb=rhs_qb,
            act_fn=activation,
            mesh_ep_ranks=mesh_expert_order,
            sharded_plan=sharded_plan,
            token_replica_groups=token_replica_groups,
            **bias_kw,
            **routing_kw,
        )

    # Every operand is annotated jax.Array: torch_tpu infers static argnums
    # from the signature and refuses an unannotated one.
    def moe(
        x: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        gating: jax.Array,
        rank: jax.Array,
    ) -> jax.Array:
        return call(x, w1, w2, w1_scale, w2_scale, gating, rank)

    def moe_with_score_bias(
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
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            gating,
            rank,
            score_bias=score_bias.astype(jnp.float32),
        )

    def moe_with_hash_ids(
        x: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        gating: jax.Array,
        rank: jax.Array,
        hash_ids: jax.Array,
    ) -> jax.Array:
        return call(
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            gating,
            rank,
            hash_topk_ids=hash_ids.astype(jnp.int32),
        )

    assert not (has_score_bias and has_hash_ids)
    spec = PartitionSpec(EP_AXIS_NAME)
    # The score-correction bias is indexed by GLOBAL expert id and read by
    # every shard for its own tokens, so it is replicated where the other
    # The score-correction bias is indexed by GLOBAL expert id and read by
    # every shard for its own tokens, so it is replicated where the other
    # seven are sharded on axis 0. The spec tuple goes straight to shard_map,
    # so a heterogeneous tuple is what it wants; the bias is NOT closed over
    # as a constant because it differs per layer and `_OPS` would then key one
    # exported program per MoE layer.
    input_specs = (
        (spec,) * 7
        + ((PartitionSpec(),) if has_score_bias else ())
        + ((spec,) if has_hash_ids else ())
    )
    # Stock jax_op. It used to size its outputs from the export's avals, where
    # a shard_map result is recorded as replicated, so this rank's 2048 rows
    # came back claiming the mesh-wide 16384; `sharded_jax_op`, a local copy of
    # JaxCallable with that one line replaced, was the way around it. Torchtpu
    # takes output_partition_specs itself now, which is the same information
    # without a copy of anyone's source.
    if has_score_bias:
        fn = moe_with_score_bias
    elif has_hash_ids:
        fn = moe_with_hash_ids
    else:
        fn = moe
    op = jax_op(
        name,
        fn,
        mesh=mesh,
        # x, w1, w2, w1_scale, w2_scale, gating, rank [, score_bias | hash_ids]
        # -- and the single output is sharded on axis 0 like x.
        input_partition_specs=input_specs,
        output_partition_specs=spec,
    )

    # Replaces the fake jax_op installs, which resolves the output aval by
    # running a real `jax.export` every time Dynamo traces the op. This kernel
    # returns the rows it was given, so the answer is known without exporting.
    def _fake(x, *_args, **_kwargs):
        return torch.empty_like(x)

    op.register_fake(_fake)
    if sorted_gather is not None:
        op = _build_split_ops(
            name,
            call,
            mesh,
            input_specs,
            spec,
            topk,
            weight_format,
            has_score_bias,
            has_hash_ids,
            token_replica_groups,
            sorted_gather,
        )
    _OPS[key] = op
    return op


def _f32_block_scale(scale):
    """A four-bit weight's grouped-matmul block scale [E, K/block, 1, N] as
    the [E, K/block, N] f32 table the kernel takes; bf16 pairs (`scale_pairs`,
    MOE_REQUANTIZE_SCALE_DTYPE=bfloat16, [E, K/block, 1, N/2]) are widened
    first, exactly."""
    from vllm_torchtpu.kernels.megablox import scale_pairs

    if scale_pairs.is_packed(scale):
        scale = scale_pairs.unpack(scale)
    return scale.reshape(scale.shape[0], scale.shape[1], scale.shape[-1])


def _sp_block_scales(w1_scale, w2_scale):
    """(w1 scale, w2 scale, packed, row axis) for the SP op: bf16 pairs
    (`scale_pairs`, MOE_REQUANTIZE_SCALE_DTYPE=bfloat16) as installed, which
    the kernel widens a chunk at a time (`packed_scales`), and f32 tables as
    installed too, [E, K/block, 1, N], which the kernel reads at their row
    (`scale_row_axis`); a mixed pair as `_f32_block_scale`. Widening the
    pairs, or dropping the f32 tables' singleton axis (a relayout: ~32 MiB
    a MiniMax-M3.1 layer), would write a copy of every slot's tables on
    each call."""
    from vllm_torchtpu.kernels.megablox import scale_pairs

    packed = scale_pairs.is_packed(w1_scale), scale_pairs.is_packed(w2_scale)
    if all(packed):
        return w1_scale, w2_scale, True, False
    if not any(packed):
        return w1_scale, w2_scale, False, True
    return _f32_block_scale(w1_scale), _f32_block_scale(w2_scale), False, False


class _SortedGatherOp:
    """The fused layer as route, a torch all-gather, compute.

    Called exactly like the single op. The gather runs over
    `ep_sorted_gather_group`'s device-id ordered group while both programs
    keep the rank-ordered mesh; compute is told where each rank's rows
    landed. Holds no mesh, so it is safe to reach from a traced forward.
    """

    def __init__(self, route, compute, group):
        self.route = route
        self.compute = compute
        self.group = group

    def __call__(self, x, w1, w2, w1_scale, w2_scale, gating, rank, *extra):
        from torch.distributed import _functional_collectives as funcol

        operands = (x, w1, w2, w1_scale, w2_scale, gating, rank, *extra)
        q, router_weights, payload = self.route(*operands)
        q_g = funcol.wait_tensor(funcol.all_gather_tensor(q, 0, self.group))
        return self.compute(*operands, q_g, router_weights, payload)


def _build_split_ops(
    name,
    call,
    mesh,
    input_specs,
    spec,
    topk,
    weight_format,
    has_score_bias,
    has_hash_ids,
    token_replica_groups,
    sorted_gather,
):
    """`_SortedGatherOp` for the closure `call` was built for."""
    from vllm_torchtpu.kernels.fused_moe.v2 import WeightFormat
    from vllm_torchtpu.kernels.fused_moe.v2.host import weight_form
    from vllm_torchtpu.kernels.fused_moe.v2.layer import _exchange_layout
    from vllm_torchtpu.kernels.fused_moe.v2.token_parallel import replica_wire_rows

    group, positions = sorted_gather
    ep = mesh.shape[EP_AXIS_NAME]
    quantized = weight_form(WeightFormat(weight_format)).quantized_activations

    def extra_kw(extra):
        if has_score_bias:
            return dict(score_bias=extra.astype(jnp.float32))
        if has_hash_ids:
            return dict(hash_topk_ids=extra.astype(jnp.int32))
        return {}

    def route(
        x: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        gating: jax.Array,
        rank: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return call(x, w1, w2, w1_scale, w2_scale, gating, rank, stage="route")

    def route_extra(
        x: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        gating: jax.Array,
        rank: jax.Array,
        extra: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return call(
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            gating,
            rank,
            stage="route",
            **extra_kw(extra),
        )

    def compute(
        x: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        gating: jax.Array,
        rank: jax.Array,
        q_g: jax.Array,
        router_weights: jax.Array,
        payload: jax.Array,
    ) -> jax.Array:
        return call(
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            gating,
            rank,
            stage="compute",
            routed=(q_g, router_weights, payload),
            gather_positions=positions,
        )

    def compute_extra(
        x: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        gating: jax.Array,
        rank: jax.Array,
        extra: jax.Array,
        q_g: jax.Array,
        router_weights: jax.Array,
        payload: jax.Array,
    ) -> jax.Array:
        return call(
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            gating,
            rank,
            stage="compute",
            routed=(q_g, router_weights, payload),
            gather_positions=positions,
            **extra_kw(extra),
        )

    has_extra = has_score_bias or has_hash_ids
    route_op = jax_op(
        f"{name}_route",
        route_extra if has_extra else route,
        mesh=mesh,
        input_partition_specs=input_specs,
        output_partition_specs=(spec,) * 3,
    )
    # q_g is the whole gather on every rank: one block of mesh-wide rows per
    # shard, so it is sharded on axis 0 like the rest.
    compute_op = jax_op(
        f"{name}_compute",
        compute_extra if has_extra else compute,
        mesh=mesh,
        input_partition_specs=input_specs + (spec,) * 3,
        output_partition_specs=spec,
    )

    replica_width = len(token_replica_groups[0]) if token_replica_groups else 1

    # x.shape[0] is symbolic here, and must stay unguarded: see
    # replica_wire_rows, the padded row count route returns for that reason.
    def _route_fake(x, w1, *_args, **_kwargs):
        t_wire = replica_wire_rows(x.shape[0], replica_width, U32_SUBLANE_TILE)
        width = _exchange_layout(t_wire, topk, w1.shape[0] * ep, quantized)[-1]
        q_dtype = torch.float8_e4m3fn if quantized else torch.bfloat16
        return (
            x.new_empty(
                (t_wire, x.shape[1] // HIDDEN_LANE_BLOCK, HIDDEN_LANE_BLOCK),
                dtype=q_dtype,
            ),
            x.new_empty((t_wire, topk), dtype=torch.float32),
            x.new_empty((1, width), dtype=torch.int32),
        )

    def _compute_fake(x, *_args, **_kwargs):
        return torch.empty_like(x)

    route_op.register_fake(_route_fake)
    compute_op.register_fake(_compute_fake)
    logger.info_once(
        "Fused EP MoE: activation all-gather runs over the device-id ordered "
        "group | gather_positions=%s",
        positions,
    )
    return _SortedGatherOp(route_op, compute_op, group)


def fused_moe_ep(
    owner: Any,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    router_logits: torch.Tensor,
    score_bias: torch.Tensor | None = None,
    hash_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run one MoE layer through the fused EP kernel.

    Takes this rank's own tokens and returns this rank's own tokens: the
    dispatch and combine happen inside the program, so the caller must not
    all-gather the input or reduce-scatter the output. `owner` is the layer's
    quant method, the same object `fused_moe_ep_supported` was asked about;
    only call this when that said yes.

    `score_bias` is the layer's `e_score_correction_bias`, [global experts]
    f32, and `hash_ids` is `hash_topk_ids_operand`'s [tokens, topk] i32 table
    lookup. Each must be passed exactly when prebuild saw the corresponding
    thing on the layer -- prebuild built the op's signature around that.
    Getting it wrong is a torch arity error at the first call, not a wrong
    answer.
    """
    op = getattr(owner, FUSED_MOE_EP_OP_ATTR)
    if w1.dtype == torch.float4_e2m1fn_x2:
        # FP4 scales are already [E, K/block, N]. Even a single block must
        # retain its axis; the per-channel helper would incorrectly drop it.
        scales = (w1_scale, w2_scale)
    else:
        scales = (
            _squeeze_channel_scale_checked(w1_scale),
            _squeeze_channel_scale_checked(w2_scale),
        )
    # Simulate before masking: the padding mask writes NaN rows, which would
    # make the simulation's mean anchor NaN and leave every row unrouted.
    router_logits, score_bias, hash_ids = _simulated_routing_operands(
        router_logits, score_bias, hash_ids
    )
    if envs.TPU_MOE_SKIP_PADDED_TOKENS:
        router_logits = token_padding.mask_router_logits_for_padding(router_logits)
    extra = tuple(t for t in (score_bias, hash_ids) if t is not None)
    return op(hidden_states, w1, w2, *scales, router_logits, _RANK_BUFFER, *extra)


def _simulated_routing_operands(
    router_logits: torch.Tensor,
    score_bias: torch.Tensor | None,
    hash_ids: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """The kernel's routing operands, under `uniform_random` routing simulation.

    The fused kernel scores and selects experts itself, so
    `moe_routing.maybe_simulate_routing` never runs on this path. To make
    `VLLM_MOE_ROUTING_SIMULATION_STRATEGY=uniform_random` mean here what it
    means on the grouped-matmul path -- every token's experts drawn uniformly
    at random, so expert load is balanced in expectation -- the kernel is
    handed operands whose top-k IS that draw:

    - gating: `moe_routing.uniform_random_logits`, the f32 noise anchored to
      the real logits' mean that `moe_routing._uniform_random_routing` draws
      from.
    - score bias: zeros, so the correction bias cannot shift the draw.
    - hash ids (hash-routed layers): top-k of the same noise.

    The gate weights are the kernel's scoring of the noise rather than the
    grouped-matmul path's ones; the expert choice, which is what the simulation
    exists to control, is the same distribution. Profiling only: the model's
    output is meaningless, as `moe_routing` already warns at import.

    Returns the operands unchanged when no simulation is set.
    """
    from vllm_torchtpu.layers.adapter import moe_routing

    if not moe_routing.is_uniform_random_simulation():
        return router_logits, score_bias, hash_ids
    noise = moe_routing.uniform_random_logits(router_logits)
    if hash_ids is not None:
        hash_ids = torch.topk(noise, k=hash_ids.shape[-1], dim=-1).indices.to(
            torch.int32
        )
    if score_bias is not None:
        score_bias = torch.zeros_like(score_bias)
    return noise, score_bias, hash_ids


def register_fused_scale_buffers(layer) -> None:
    """Stage the fp4 weight scales as the `[E, K/block, N]` tables the op takes.

    The loader's tables are `[E, K/block, 1, N]`. A squeeze of one is a view,
    and torch_tpu materializes a view graph input with a program of its own
    before every step, in a layout the kernel then copies out of again inside
    the step. So each table is copied once into a base tensor of its own, and
    the 4-D parameter becomes a view of that copy rather than a second one.
    The tables are synced here because the loaders' own sync has already run.
    """
    tables = []
    for param, buf in (
        ("w13_weight_scale", "_tpu_fused_w13_scale"),
        ("w2_weight_scale", "_tpu_fused_w2_scale"),
    ):
        table = fresh_buffer(getattr(layer, param).squeeze(2))
        layer.register_buffer(buf, table, persistent=False)
        setattr(
            layer, param, torch.nn.Parameter(table.unsqueeze(2), requires_grad=False)
        )
        tables.append(table)
    if tables[0].device.type == "tpu":
        synchronize_tensors(tables)


# The buffer `register_score_bias_buffer` stages the bias operand under, and
# the name callers read back to hand to `fused_moe_ep`.
FUSED_MOE_EP_SCORE_BIAS_ATTR = "_tpu_fused_score_bias"


def register_score_bias_buffer(layer) -> torch.Tensor | None:
    """Stage `e_score_correction_bias` as the f32 operand the op takes.

    Done once at weight load for the same reason the scale buffers are: the
    parameter is f32 already on every checkpoint seen so far, but `.float()`
    inside the compiled forward would be a cast per layer per step on a
    tensor that never changes. Returns the buffer, or None when the layer has
    no bias -- which is also what `fused_moe_ep` wants to be handed.
    """
    bias = getattr(layer, "e_score_correction_bias", None)
    if bias is None:
        return None
    staged = bias.detach().to(torch.float32).contiguous()
    layer.register_buffer(FUSED_MOE_EP_SCORE_BIAS_ATTR, staged, persistent=False)
    return staged


def score_bias_operand(layer) -> torch.Tensor | None:
    """The staged bias for this layer, or None. Safe inside a traced forward."""
    return getattr(layer, FUSED_MOE_EP_SCORE_BIAS_ATTR, None)


def hash_topk_ids_operand(layer, input_ids: torch.Tensor | None) -> torch.Tensor | None:
    """DeepSeek-V4's per-token expert ids, or None for a top-k layer.

    The table lookup stays out here rather than moving into the kernel: it is
    one gather of `[tokens, topk]` int32 against a table the kernel would
    otherwise have to hold, and it is the same expression the grouped-matmul
    path routes with (`moe_routing._hash_moe_select`), so the two paths cannot
    drift into selecting different experts.

    `input_ids` must be this rank's OWN ids, one per row of the hidden states
    the kernel is about to be handed -- an armed layer owns its dispatch, so
    vLLM does not DP-gather the rows and the ids must not be gathered either.
    """
    table = getattr(layer, "hash_indices_table", None)
    if table is None:
        return None
    if input_ids is None:
        raise ValueError(
            "the fused EP MoE kernel is armed for a hash-routed layer, which "
            "selects its experts from input_ids, and none were supplied"
        )
    return table[input_ids.long().flatten()].to(torch.int32)


def _mesh_expert_order(ep: int) -> tuple[int, ...] | None:
    """Which EP rank's expert block belongs at each mesh index, or None.

    The tuple is static configuration closed into the JAX op. The router keeps
    its original EP-rank order; only the selected expert IDs are mapped inside
    the op after top-k.
    """
    order = ep_rank_order()
    if order is None:
        return None
    order = tuple(order)
    if tuple(sorted(order)) != tuple(range(ep)):
        raise ValueError(f"EP rank order must permute range({ep}); got {order}")
    if order == tuple(range(ep)):
        return None
    # A tuple, not a list: `info_once` keys its cache on the arguments.
    logger.info_once(
        "Fused EP MoE: EP ranks are not in device-id order, so the expert "
        "IDs are relabelled after top-k | ep_rank_at_mesh_index=%s",
        order,
    )
    return order


def _squeeze_channel_scale_checked(scale: torch.Tensor) -> torch.Tensor:
    """`_squeeze_channel_scale` without the shape arguments, for the hot path.

    Prebuild already proved the layout converts for THIS layer, so this only
    has to do it. The `shape[1] == 1` condition is what prebuild proved and is
    kept here anyway: without it a non-singleton axis makes `squeeze` a no-op
    and the loop cannot terminate, and the only in-trace way to say so --
    raising -- reaches the operator as `Unsupported: Observed exception` with
    the message discarded, because vLLM compiles the backbone with
    `fullgraph=True`.
    """
    s = scale
    while s.ndim > 2 and s.shape[1] == 1:
        s = s.squeeze(1)
    return s


def prebuild_fused_moe_ep(
    layer,
    topk: int,
    renormalize: bool,
    activation: str,
    *,
    weight_format="fp8",
    rhs_qb=None,
    weights=None,
    supplies_hash_ids=False,
) -> Any | None:
    """Resolve the mesh and build the fused-EP op for one layer.

    Called once per layer from `process_weights_after_loading`. Everything here
    is forbidden inside a compiled forward: mapping EP ranks to TPU device ids
    is an `all_gather_object`, and a `Mesh` cannot survive Dynamo's tracing.

    Returns the op to serve this layer with, or None on any refusal. The caller
    records it, which is what makes arming per layer rather than per process --
    several of the refusals below read things that vary by layer.

    `supplies_hash_ids` says the caller will pass `hash_topk_ids_operand` on
    every forward. Hash routing is a property of the LAYER, but whether it can
    be served is a property of the quant method calling this: only the
    DeepSeek-V4 MXFP4 method is handed `input_ids`, and arming a hash-routed
    layer under a method that is not would route every token by top-k instead,
    silently. So the layer's table alone does not admit it; the caller's
    promise does.

    `weights` optionally supplies (w1, w2, w1_scale, w2_scale) before they are
    installed on the layer. NVFP4 uses meta tensors describing the proposed
    requantized layout so admission precedes any lossy weight conversion.
    The caller must validate the actual prepared tensors before installing
    them; the built op closes over configuration, never these tensors.
    """
    if not envs.USE_MOE_FUSED_EP_KERNEL:
        return None
    if weight_format == "fp4" and not envs.MOE_FUSED_EP_ENABLE_W4A8:
        return None

    # The experts have to actually be expert-parallel. vLLM builds an EP group
    # for every MoE model whether or not `--enable-expert-parallel` was passed
    # (`initialize_model_parallel` gates only on `model_config.is_moe`), so the
    # mesh alone does not answer this. With the experts replicated, each rank
    # holds the WHOLE expert set, and the kernel would read its shard as one
    # 1/ep block of a global set ep times too large -- a mis-addressed expert
    # lookup, or a late shape error, never a clear refusal.
    if not layer.moe_config.moe_parallel_config.use_ep:
        logger.info_once(
            "Fused EP MoE not engaged: the experts are replicated rather than "
            "expert-parallel, so each shard would hold the whole expert set."
        )
        return None

    # The token-gather table remains in HBM and is streamed through two fixed
    # SMEM windows, so TP and a 4K bucket do not exceed the compile-time SMEM
    # limit. The fused EP program assigns disjoint slices of replicated TP
    # inputs and restores their outputs using native TP groups. The TPU MoERunner
    # patch suppresses its explicit PCP all-gather/reduce-scatter only for a
    # layer this function actually arms; refused layers keep the old fallback.
    # Consequently the kernel is the sole dispatch/combine owner under PCP,
    # independent of whether the separate GMM chunk pipeline is enabled.
    pcp = _pcp_size(layer)
    mesh = build_ep_mesh()
    if mesh is None:
        logger.info_once(
            "Fused EP MoE requested but there is no EP group; "
            "the grouped-matmul path serves every step."
        )
        return None
    ep = mesh.shape[EP_AXIS_NAME]
    # Collective over the world, so before any refusal that could differ by
    # rank; cached after the first layer.
    sorted_gather = (
        ep_sorted_gather_group() if envs.MOE_FUSED_EP_SORTED_GATHER else None
    )

    gather_bytes = token_gather_smem_bytes(_TILE_M)
    needed_smem = _SMEM_OVERHEAD_BYTES + gather_bytes
    smem = _smem_capacity_bytes()
    if needed_smem > smem:
        logger.warning_once(
            "Fused EP MoE not engaged: its fixed routing working set needs "
            "%d B of this chip's %d B SMEM (%d B for two streamed "
            "token-gather windows and about %d B for resident tables and "
            "compiler working memory).",
            needed_smem,
            smem,
            gather_bytes,
            _SMEM_OVERHEAD_BYTES,
        )
        return None
    global _RANK_BUFFER
    # The kernel's index is this rank's position in the mesh, which is ordered
    # by device id unless PCP or DCP is on, so it is not necessarily the EP rank;
    # `ep_rank_order` has the mapping.
    _RANK_BUFFER = torch.tensor(
        [[ep_mesh_index()]], dtype=torch.int32, device=layer.w13_weight.device
    )
    mesh_expert_order = _mesh_expert_order(ep)

    if weights is None:
        if weight_format == "fp4":
            weights = (
                layer.w13_weight,
                layer.w2_weight,
                layer.w13_weight_scale,
                layer.w2_weight_scale,
            )
        else:
            weights = (
                layer.w13_weight,
                layer.w2_weight,
                layer.w13_weight_scale_inv,
                layer.w2_weight_scale_inv,
            )
    w1, w2, w1_scale, w2_scale = weights
    local_experts, hidden = w1.shape[0], w1.shape[1]
    # Torch stores two FP4 output elements per byte; JAX sees the logical
    # width after the bridge converts the native FP4 tensor.
    inter = w1.shape[2] if weight_format == "fp4" else w1.shape[2] // 2

    # The threshold is applied here rather than per step: the op is shape
    # agnostic, so the only place a token count is known outside the traced
    # forward is the scheduler's cap. A deployment whose largest batch is below
    # the threshold never builds the op at all; one above it uses the kernel
    # for every step, decode included.
    max_node_tokens = _max_node_tokens(ep, pcp)
    if max_node_tokens < envs.MOE_FUSED_EP_KERNEL_MIN_TOKENS:
        logger.info_once(
            "Fused EP MoE not engaged: the largest node-wide batch is %d "
            "tokens, below MOE_FUSED_EP_KERNEL_MIN_TOKENS=%d.",
            max_node_tokens,
            envs.MOE_FUSED_EP_KERNEL_MIN_TOKENS,
        )
        return None

    # The kernel reads a token's expert id as `mesh_index * (e_total // ep) +
    # j`, so it assumes every shard owns the same contiguous block. vLLM does
    # not: `determine_expert_map` hands the first `global % ep` ranks one extra
    # expert, and EPLB gives a rank more experts still. The grouped-matmul path
    # copes because it subtracts a per-rank `experts_start`; this one would
    # address the wrong shard for every id past the first uneven boundary,
    # silently. `local_experts * ep` is exactly the `e_total` the kernel will
    # derive from the global weight, so requiring the gate width to match it is
    # the same check the kernel would make if it made one.
    if layer.global_num_experts != local_experts * ep:
        logger.warning_once(
            "Fused EP MoE not engaged: the kernel needs one equal contiguous "
            "expert block per shard, but %d global experts over ep=%d does "
            "not divide into this rank's %d.",
            layer.global_num_experts,
            ep,
            local_experts,
        )
        return None

    reason = fused_moe_ep_unsupported_reason(
        layer,
        weights,
        activation,
        weight_format=weight_format,
        rhs_qb=rhs_qb,
        supplies_hash_ids=supplies_hash_ids,
    )
    if reason is not None:
        logger.warning_once("Fused EP MoE not engaged: %s", reason)
        return None

    sharded_plan = envs.MOE_FUSED_EP_V2_SHARDED_PLAN
    token_replica_groups = ep_token_replica_groups(
        is_sequence_parallel=layer.moe_config.moe_parallel_config.is_sequence_parallel
    )
    scoring_fn, has_score_bias, routed_scale = _routing_config(layer)
    has_hash_ids = getattr(layer, "hash_indices_table", None) is not None
    op = _build_op(
        mesh,
        topk,
        renormalize,
        activation,
        mesh_expert_order,
        sharded_plan,
        weight_format,
        rhs_qb,
        scoring_fn,
        has_score_bias,
        routed_scale,
        has_hash_ids,
        token_replica_groups=token_replica_groups,
        sorted_gather=sorted_gather,
    )
    logger.info_once(
        "Fused EP MoE armed | hidden=%d inter=%d local_experts=%d ep=%d "
        "pcp=%d topk=%d capacity=%d sharded_plan=%s format=%s rhs_qb=%s "
        "act=%s scoring=%s score_bias=%s hash_routing=%s routed_scale=%s "
        "token_replica_groups=%s",
        hidden,
        inter,
        local_experts,
        ep,
        pcp,
        topk,
        _TILE_M,
        sharded_plan,
        weight_format,
        rhs_qb,
        activation,
        scoring_fn,
        has_score_bias,
        has_hash_ids,
        routed_scale,
        token_replica_groups,
    )
    # Chunked collection stops applying the moment this arms: the fused call
    # returns before `apply_monolithic` reaches the chunked path, and the
    # kernel exchanges inside its own program.
    if envs.TPU_MOE_COLLECTION_CHUNK_SIZE:
        logger.warning_once(
            "Fused EP MoE armed, so TPU_MOE_COLLECTION_CHUNK_SIZE=%s is not "
            "in effect for this layer: the kernel routes and exchanges inside "
            "its own program.",
            envs.TPU_MOE_COLLECTION_CHUNK_SIZE,
        )
    return op


def prebuild_fused_moe_ep_sp(layer, activation: str) -> Any | None:
    """The fused-EP op for a sequence-parallel step of a four-bit MoE layer,
    or None on a refusal.

    Under sequence parallelism each rank's rows are its own (no token
    replicas), so the op returns every rank its own rows' routed sum: no
    all-gather before it and no reduce-scatter after it. The caller routes
    (`moe_routing.route`, the step's own selection) and hands the picks over
    as hash ids in physical slot order, with each slot's router logit
    (`fused_moe_ep_sp`). The op runs on the Pallas TP all-reduce's
    rank-ordered mesh with its rank tensor, takes the layer's weights and
    block scales as installed for the grouped-matmul path (bf16-pair scales
    as they are, widened in the kernel, `_sp_block_scales`), redundant slots
    included, ships the results back on a bf16 wire and requantizes each
    weight chunk to e4m3 per column (`fused_ep_moe_v2`'s ``fp4_colscale``),
    as the grouped matmul's fp8 x fp8 prefill path does. Under the MK
    backbone layout (TPU_MINIMAX_M3_MK_BACKBONE, `mkb_layout.ep_row`) it
    takes the ``[L, ...]`` expert stacks and the layer's row, which the
    kernel reads in place.
    """
    from vllm.distributed import get_tp_group

    from vllm_torchtpu.distributed import pallas_all_reduce
    from vllm_torchtpu.kernels.fused_moe.v2 import WeightFormat, fused_ep_moe_v2
    from vllm_torchtpu.layers.adapter import mkb_layout, moe_routing

    armed = pallas_all_reduce.armed_for(get_tp_group().ranks)
    w13, w2, w13_scale, _ = mkb_layout.ep_operands(layer)
    stacked = mkb_layout.ep_row(layer) is not None
    lead = 1 if stacked else 0
    if (
        not layer.moe_config.moe_parallel_config.use_ep
        or w13.dtype != torch.float4_e2m1fn_x2
        or armed is None
        or not armed.rank_ordered
    ):
        logger.warning_once(
            "Fused EP SP MoE not engaged: needs NVFP4 expert-parallel experts and "
            "the Pallas TP all-reduce armed on a rank-ordered mesh"
        )
        return None
    mesh = armed.mesh
    hidden = w13.shape[lead + 1]
    inter = w2.shape[lead + 1]
    topk = layer.moe_config.experts_per_token
    slots = w13.shape[lead] * mesh.shape[EP_AXIS_NAME]
    needed_smem = _SMEM_OVERHEAD_BYTES + token_gather_smem_bytes(_SP_TILE_M)
    # The largest step that pre-sums sizes its list: the scheduler's cap
    # (unknown: 0), within the stride presum_supported accepts.
    cap = _max_node_tokens(1)
    # The chip pre-sum (opt-in, MOE_FUSED_EP_V2_SP_PRESUM_CHIPS) runs on a
    # mesh that pairs each chip's two cores; its relay list is sized by the
    # cap, within the largest step it takes.
    presum_chips = False
    if envs.MOE_FUSED_EP_V2_SHARDED_PLAN and (cap == 0 or cap >= _SP_PRESUM_MIN_TOKENS):
        stride = PRESUM_MAX_STRIDE
        if cap:
            stride = min(stride, ragged_stride_bound(cap, topk, slots, _SP_TILE_M))
        needed_smem += presum_smem_bytes(stride)
        presum_chips = envs.MOE_FUSED_EP_V2_SP_PRESUM_CHIPS and _pairs_chip_cores(mesh)
        if presum_chips:
            bound = relay_tokens_bound(topk, slots, _SP_TILE_M)
            needed_smem += relay_smem_bytes(min(cap, bound) if cap else bound)
    if needed_smem > _smem_capacity_bytes():
        logger.warning_once(
            "Fused EP SP MoE not engaged: %d B of SMEM needed", needed_smem
        )
        return None
    rhs_qb = hidden // w13_scale.shape[lead + 1]
    # The kernel rescores the picks from the logits, which equals the
    # caller's weights only for a plain top-k router.
    reason = _unsupported_routing_reason(layer, supplies_hash_ids=True)
    if layer.moe_config.moe_parallel_config.ep_size != mesh.shape[EP_AXIS_NAME]:
        reason = "the EP group is not the TP group the op's mesh spans"
    if rhs_qb % (U32_SUBLANE_TILE * PACK4) or hidden % rhs_qb or inter % rhs_qb:
        reason = f"weight block {rhs_qb} is not one the four-bit kernel takes"
    if reason is None and moe_routing._SIMULATION_STRATEGY is not None:
        reason = "VLLM_MOE_ROUTING_SIMULATION_STRATEGY is set"
    if reason is not None:
        logger.warning_once("Fused EP SP MoE not engaged: %s", reason)
        return None
    scoring_fn, _, routed_scale = _routing_config(layer)
    renormalize = layer.renormalize
    sharded_plan = envs.MOE_FUSED_EP_V2_SHARDED_PLAN
    # The routing payload (a few tens of KiB a rank) goes through the armed
    # Pallas gather where TPU_TP_PALLAS_SMALL_ALL_GATHER armed one: XLA's
    # all-gather of it is a synchronous all-reduce, 22 us a layer on
    # MiniMax-M3.1 8192-token prefill steps.
    small_exchange = armed.gather_op is not None
    wire_hops = _mesh_wire_hops(mesh)
    spec, whole = PartitionSpec(EP_AXIS_NAME), PartitionSpec()
    # A stack's expert dim is its second (`mkb_layout`).
    w_spec = PartitionSpec(None, EP_AXIS_NAME) if stacked else spec

    # Operands in the order the shared-in-combine SP path first reads the
    # module tensors after its router (minimax_m3 moe.py `sp_ep`): padding
    # mask, replica table, w13, w2, their scales, experts_start; the table and
    # experts_start are unread here.
    def run(
        x,
        x_scale,
        gating,
        slot_ids,
        is_padding,
        rx_table,
        w1,
        w2,
        w1_scale,
        w2_scale,
        experts_start,
        rank,
        layer_row,
    ):
        del rx_table, experts_start
        # Rows may come as [T, H / 128, 128] (`fused_moe_ep_sp`): the kernel's
        # own view of them, which this reshape and its inverse in the layer
        # cancel out of.
        x = x.reshape(x.shape[0], -1)
        gating = jax.shard_map(
            _mask_padded_rows,
            mesh=mesh,
            in_specs=(spec, whole, spec),
            out_specs=spec,
            check_vma=False,
        )(gating, is_padding, rank)
        w1_scale, w2_scale, packed, row_axis = _sp_block_scales(w1_scale, w2_scale)
        presum = (
            sharded_plan
            and x.shape[0] >= _SP_PRESUM_MIN_TOKENS
            and presum_supported(x.shape[0], topk, slots, _SP_TILE_M, hidden)
        )
        return fused_ep_moe_v2(
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            gating,
            topk=topk,
            renormalize=renormalize,
            mesh=mesh,
            capacity=_SP_TILE_M,
            height_rungs=_SP_HEIGHT_RUNGS,
            commit_slab=True,
            weight_format=WeightFormat.FP4,
            rhs_qb=rhs_qb,
            act_fn=activation,
            rank=rank,
            scoring_fn=scoring_fn,
            hash_topk_ids=slot_ids.astype(jnp.int32),
            routed_scaling_factor=routed_scale,
            wire_dtype=jnp.bfloat16,
            fp4_colscale=True,
            packed_scales=packed,
            scale_row_axis=row_axis,
            sharded_plan=sharded_plan,
            x_scale=x_scale,
            # Safe off only while the next remote-DMA kernel opens with a
            # barrier or sits behind a collective (the builder's
            # `tail_barrier`); under PCP the attention's streaming kernel can
            # follow this op with neither.
            tail_barrier=_pcp_size(layer) > 1,
            wire_hops=wire_hops,
            visit_ahead=True,
            presum_rows=presum,
            presum_chips=presum
            and presum_chips
            and presum_supported(
                x.shape[0], topk, slots, _SP_TILE_M, hidden, chips=True
            ),
            agq_min_local_tokens=_sp_agq_min_local_tokens(),
            # One SparseCore call for the slab tables: as one each, XLA issues
            # them one after another behind the shared expert, the second and
            # third with the TensorCore waiting in front of the kernel.
            one_scatter=True,
            fence_operands=envs.TPU_MOE_FUSED_EP_SP_FENCE_OPERANDS,
            small_exchange=small_exchange,
            layer=layer_row,
        )

    # jax_op reads the op's schema from the annotations: one signature per
    # layout, the stacked one taking the layer's row last.
    def moe(
        x: jax.Array,
        x_scale: jax.Array,
        gating: jax.Array,
        slot_ids: jax.Array,
        is_padding: jax.Array,
        rx_table: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        experts_start: jax.Array,
        rank: jax.Array,
    ) -> jax.Array:
        return run(
            x,
            x_scale,
            gating,
            slot_ids,
            is_padding,
            rx_table,
            w1,
            w2,
            w1_scale,
            w2_scale,
            experts_start,
            rank,
            None,
        )

    def moe_stacked(
        x: jax.Array,
        x_scale: jax.Array,
        gating: jax.Array,
        slot_ids: jax.Array,
        is_padding: jax.Array,
        rx_table: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        experts_start: jax.Array,
        rank: jax.Array,
        layer_row: jax.Array,
    ) -> jax.Array:
        return run(
            x,
            x_scale,
            gating,
            slot_ids,
            is_padding,
            rx_table,
            w1,
            w2,
            w1_scale,
            w2_scale,
            experts_start,
            rank,
            layer_row,
        )

    key = (
        topk,
        renormalize,
        activation,
        rhs_qb,
        scoring_fn,
        routed_scale,
        sharded_plan,
        stacked,
        hidden,
        slots,
        mesh,
        small_exchange,
        _pcp_size(layer),
    )
    op = _SP_OPS.get(key)
    if op is None:
        op = jax_op(
            f"{FUSED_MOE_EP_OP_NAME}_sp_{len(_SP_OPS)}",
            moe_stacked if stacked else moe,
            mesh=mesh,
            input_partition_specs=(spec, spec, spec, spec, whole, whole)
            + (w_spec,) * 4
            + (whole, spec)
            + ((whole,) if stacked else ()),
            output_partition_specs=spec,
        )
        op.register_fake(
            lambda x, *_args, **_kwargs: torch.empty(
                (x.shape[0], math.prod(x.shape[1:])),
                dtype=torch.bfloat16,
                device=x.device,
            )
        )
        _SP_OPS[key] = op
    logger.info_once(
        "Fused EP SP MoE armed | hidden=%d slots=%d topk=%d rhs_qb=%d act=%s "
        "scoring=%s routed_scale=%s sharded_plan=%s stacked=%s presum_chips=%s",
        hidden,
        slots,
        topk,
        rhs_qb,
        activation,
        scoring_fn,
        routed_scale,
        sharded_plan,
        stacked,
        presum_chips,
    )
    return op


def _mask_padded_rows(gating, is_padding, rank):
    """One shard's gating rows with the step's padded rows set to NaN (they
    then route nowhere). The mesh is in rank order, so this shard's rows are
    rows [rank * t, (rank + 1) * t) of the step's mask; the rank comes as
    data, as the kernel's does."""
    t = gating.shape[0]
    rows = lax.dynamic_slice(is_padding.reshape(-1), (rank[0, 0] * t,), (t,))
    return jnp.where(rows[:, None], jnp.nan, gating.astype(jnp.float32))


# The SP op's tile: an SP step's ~4096 routed rows per rank over 16 experts
# fill 256-row tiles, which halve the per-row weight requantization of 128-row
# ones. One tile height: a second (a 128-row tail) is a second copy of the FFN
# body, and the larger program costs every call more than the short tails save
# (13-17 us per call on served MiniMax-M3.1 routing). Its tiles ship
# through the HBM slab (`commit_slab`): there the wire is the longer of compute
# and transport, and shipping from the staging buffer stalls the tile loop on
# it. Measured on MiniMax-M3.1 prefill shapes (1024 rows/rank, ep 8, top-4):
# kernel 783 -> 686 us, same output bits.
_SP_TILE_M = 256
_SP_HEIGHT_RUNGS = 1
# Steps from which the SP op pre-sums a token's rows per expert shard
# (`fused_ep_moe_v2`'s ``presum_rows``). On MiniMax-M3.1 prefill shapes the
# kernel is bound by its bf16 return push at 8192 tokens (a 16.7% cut in
# pushed bytes: -41..-91 us per call on served routing samples) and by
# compute at 4096 and 6144 (the same cut: -1..-2 us), where the pre-sum's own
# work would be a net cost. With MOE_FUSED_EP_V2_SP_PRESUM_CHIPS those steps
# also pre-sum across a chip's two cores (`presum_chips`, where the mesh pairs
# them: `_pairs_chip_cores`): the return push is bound by the off-chip links.
_SP_PRESUM_MIN_TOKENS = 8192
# Local tokens from which the SP op's slab scatters wait for its activation
# all-gather (`fused_ep_moe_v2`'s ``agq_min_local_tokens``). Unfenced, XLA
# enqueues the all-gather behind the scatters, so the replica split, the
# routing exchange and the routing plan all run in front of it: on
# MiniMax-M3.1 prefill steps of 4096 and 6144 tokens (512 / 768 rows per rank)
# 67 / 85 us per layer ahead of a 109 / 160 us collective. Fenced from 512,
# those steps measure -0.9 / -3.0% step time.
_SP_AGQ_MIN_LOCAL_TOKENS = 512


def _sp_agq_min_local_tokens() -> int | None:
    """`_SP_AGQ_MIN_LOCAL_TOKENS`, or None (no fence) where libtpu's
    scheduler does not model the SparseCore offload queues
    (--xla_tpu_enable_sparse_core_offload_queuing_in_lhs=false). It then
    enqueues the unfenced scatters behind the all-gather rather than in front
    of it, and they run on the other SparseCore while it lands instead of
    after it: on MiniMax-M3.1 8192-token prefill steps, 28 -> 21 us per layer
    between the all-gather's end and the kernel. With the queues modeled,
    unfenced scatters put the all-gather behind the routing plan again. The
    flag comes from the deployment's libtpu arguments (MiniMax-M3.1's prefill
    leg sets it with --xla_tpu_sparse_core_all_gather_latency_multiplier=2);
    nothing in this tree sets it."""
    from vllm_torchtpu.env_override import libtpu_flag_value

    queuing = libtpu_flag_value("--xla_tpu_enable_sparse_core_offload_queuing_in_lhs")
    if queuing is not None and queuing.lower() in ("false", "0"):
        return None
    return _SP_AGQ_MIN_LOCAL_TOKENS


# `prebuild_fused_moe_ep_sp`'s ops, keyed by what they close over.
_SP_OPS: dict[tuple, Any] = {}


def fused_moe_ep_sp(
    op,
    layer,
    rows: torch.Tensor,
    row_scale: torch.Tensor,
    gating: torch.Tensor,
    slot_ids: torch.Tensor,
) -> torch.Tensor:
    """`prebuild_fused_moe_ep_sp`'s op on this rank's own e4m3 rows [T, H]
    (or [T, H / 128, 128], the view the kernel's all-gather sends, which
    spares it relaying [T, H] rows out) and their f32 scales [T, 1], which
    the kernel sends as they are: the
    routed sum for those rows, bf16. ``gating`` [T, slots] f32 holds each slot's
    router logit (-inf where nothing routes) and ``slot_ids`` [T, topk] the
    picked slots; the weights are the renormalized, scaled sigmoid scores at
    the picks, and padded rows route nowhere."""
    from vllm.distributed import get_tp_group

    from vllm_torchtpu.distributed import pallas_all_reduce
    from vllm_torchtpu.layers.adapter import mkb_layout, moe_redundant

    device = rows.device
    state = token_padding._padding_state
    if (
        state is not None
        and envs.TPU_MOE_NVFP4_SKIP_PADDED
        and envs.TPU_MOE_SKIP_PADDED_TOKENS
    ):
        # The whole buffer, unsliced: a slice would read it ahead of the op.
        is_padding = state.local_padding_mask
    else:
        is_padding = torch.zeros((rows.shape[0],), dtype=torch.bool, device=device)
    rx = moe_redundant.served_table(layer)
    if rx is None:
        rx = torch.zeros((1,), dtype=torch.int32, device=device)
    start = getattr(layer, "_experts_start", None)
    if start is None:
        start = torch.zeros((), dtype=torch.int32, device=device)
    # The layer's tensors, or the MK backbone's [L, ...] stacks and its row.
    stacked = mkb_layout.ep_row(layer) is not None
    return op(
        rows,
        row_scale,
        gating,
        slot_ids,
        is_padding,
        rx,
        *mkb_layout.ep_operands(layer),
        start,
        pallas_all_reduce.armed_rank(get_tp_group().ranks),
        *((mkb_layout.layer_operand(layer),) if stacked else ()),
    )


def fused_moe_ep_unsupported_reason(
    layer,
    weights,
    activation,
    *,
    weight_format="fp8",
    rhs_qb=None,
    supplies_hash_ids=False,
) -> str | None:
    """Validate prepared (or meta) weights and routing before installation."""
    w1, w2, w1_scale, w2_scale = weights
    if w1.ndim != 3 or w2.ndim != 3 or w2.shape[0] != w1.shape[0]:
        return f"weight rank/expert mismatch {tuple(w1.shape)} {tuple(w2.shape)}"
    local_experts, hidden = w1.shape[:2]
    inter = w1.shape[2] if weight_format == "fp4" else w1.shape[2] // 2
    packing = 2 if weight_format == "fp4" else 1
    if w2.shape[1] != inter or w2.shape[2] * packing != hidden:
        return f"w2 {tuple(w2.shape)} is not [E, {inter}, {hidden}]"
    from vllm_torchtpu.kernels.fused_moe.v2.kernel import ACT_FNS

    if activation not in ACT_FNS:
        return (
            f"activation {activation!r} is not wired to the kernel's ACT_FNS {ACT_FNS}"
        )
    if weight_format == "fp4":
        if w1.dtype != torch.float4_e2m1fn_x2 or w2.dtype != w1.dtype:
            return "the FP4 form requires native float4_e2m1fn_x2 weights"
        if not isinstance(rhs_qb, int) or rhs_qb <= 0:
            return "NVFP4 fused EP requires a positive integer block size"
        # Match the packed-row geometry used by the kernel's FP4 readers.
        packed_row_tile = U32_SUBLANE_TILE * PACK4
        if rhs_qb % packed_row_tile:
            return (
                f"NVFP4 fused EP block-{rhs_qb} must be a multiple of "
                f"the packed-weight row tile ({packed_row_tile})"
            )
        if hidden % rhs_qb or inter % rhs_qb:
            return (
                f"NVFP4 fused EP block-{rhs_qb} must divide both "
                f"hidden={hidden} and inter={inter}"
            )
        for name, scale, k, n in (
            ("w1_scale", w1_scale, hidden, 2 * inter),
            ("w2_scale", w2_scale, inter, hidden),
        ):
            if tuple(scale.shape) != (local_experts, k // rhs_qb, 1, n):
                return f"{name} is not the block-{rhs_qb} K-major scale layout"
    elif weight_format == "fp8":
        if w1.dtype != torch.float8_e4m3fn or w2.dtype != w1.dtype:
            return "the kernel's fp8 form takes float8_e4m3fn expert weights"
        if _squeeze_channel_scale(w1_scale, local_experts, 2 * inter) is None:
            return "w1_scale is not the per-output-channel form the kernel takes"
        if _squeeze_channel_scale(w2_scale, local_experts, hidden) is None:
            return "w2_scale is not the per-output-channel form the kernel takes"
    else:
        return f"unsupported fused EP weight format {weight_format!r}"
    # The kernel takes expert biases (`has_w1_bias`/`has_w2_bias`) but this
    # bridge does not pass them, and dropping a bias is silent: the output is
    # simply wrong by the bias term on every routed token. Refuse until they
    # are wired through as operands.
    if (
        getattr(layer, "w13_bias", None) is not None
        or getattr(layer, "w2_bias", None) is not None
    ):
        return "expert biases are not wired through the fused EP op"
    return _unsupported_routing_reason(layer, supplies_hash_ids=supplies_hash_ids)


def _routing_config(layer) -> tuple[str, bool, float]:
    """The three routing knobs the op closes over, read off the layer.

    Read here rather than taken from the caller so that the values baked into
    the op and the values `_unsupported_routing_reason` admitted are the same
    read of the same layer. A caller that passed its own could disagree with
    what was admitted and route every token differently, silently.
    """
    scoring_fn = layer.scoring_func
    has_bias = layer.e_score_correction_bias is not None
    scale = float(layer.routed_scaling_factor)
    return scoring_fn, has_bias, scale


def _unsupported_routing_reason(layer, *, supplies_hash_ids=False) -> str | None:
    """Why this layer's ROUTING cannot go through the kernel, or None.

    The fused path never calls `moe_routing.route`: the kernel scores with a
    plain softmax and selects top-k itself, with `renormalize` as its only
    option. Everything else `select_experts` can do -- a different scoring
    function, an expert-score correction bias, expert grouping, a supplied
    `custom_routing_function` -- is not that, and taking the fused path anyway
    routes tokens to a DIFFERENT set of experts with different gate weights,
    with nothing raised and nothing logged. Each of these is a refusal rather
    than a silent divergence.

    Hash routing is the one that is now served rather than refused: the
    caller looks the ids up and hands them to the kernel in place of its own
    selection. It is still refused for a caller that did not promise to supply
    them -- see `supplies_hash_ids` on `prebuild_fused_moe_ep`.
    """
    from vllm_torchtpu.kernels.fused_moe.v2.layer import SCORING_FNS
    from vllm_torchtpu.layers.adapter import moe_routing

    if layer.custom_routing_function is not None:
        return (
            "the layer supplies a custom_routing_function; the kernel "
            "routes with its own top-k"
        )
    scoring_fn, has_bias, _ = _routing_config(layer)
    if scoring_fn not in SCORING_FNS:
        return (
            f"scoring_func {scoring_fn!r}; the kernel's router scores "
            f"with {SCORING_FNS}"
        )
    if has_bias:
        bias = layer.e_score_correction_bias
        # The bias is an operand, not a constant, so it has to be a real
        # per-global-expert vector this rank can hand over whole.
        if bias.ndim != 1 or bias.shape[0] != layer.global_num_experts:
            return (
                f"e_score_correction_bias {tuple(bias.shape)} is not one "
                f"value per global expert [{layer.global_num_experts}]"
            )
    if (
        layer.use_grouped_topk
        and layer.num_expert_group > 1
        and layer.topk_group < layer.num_expert_group
    ):
        return "grouped top-k routing is not implemented in the kernel"
    table = getattr(layer, "hash_indices_table", None)
    if table is not None:
        if not supplies_hash_ids:
            return (
                "this layer routes by hash table and its quant method "
                "does not supply input_ids to the fused op"
            )
        if has_bias:
            # Nothing selects with the biased scores on this path, so a bias
            # here would be dropped rather than applied.
            return (
                "hash routing with an e_score_correction_bias: the table "
                "makes the selection the bias exists to shift"
            )
        topk = layer.moe_config.experts_per_token
        if table.ndim != 2 or table.shape[1] != topk:
            return (
                f"hash_indices_table {tuple(table.shape)} is not one row "
                f"per token id with the layer's topk={topk} expert ids"
            )
    # The routing simulator replaces the routing output wholesale, so a run
    # that asked for it and got real routing is a profiling result that is
    # quietly not the thing it claims to measure. The kernel routes by itself,
    # so it can only honour a strategy whose draw can be handed to it as
    # routing operands: `uniform_random` can (`_simulated_routing_operands`),
    # the others are refused.
    if (
        moe_routing._SIMULATION_STRATEGY is not None
        and not moe_routing.is_uniform_random_simulation()
    ):
        return (
            "VLLM_MOE_ROUTING_SIMULATION_STRATEGY is set to a strategy other "
            "than uniform_random and the kernel does its own routing, so the "
            "simulation would not be in effect"
        )
    return None


def _max_node_tokens(ep: int, pcp: int = 1) -> int:
    """The largest node-wide token count a step can carry, or 0 if unknown.

    A DP scheduler cap is per independent batch, so every DP rank contributes
    another cap's worth of tokens.  PCP ranks partition one scheduler batch;
    multiplying by the full flattened EP width would count the same logical
    tokens once per PCP shard. ``ep // pcp`` is the number of independent DP
    batches represented here.
    """
    from vllm.config import get_current_vllm_config

    try:
        cfg = get_current_vllm_config()
    except Exception:  # noqa: BLE001 - no config outside a served model
        return 0
    cap = cfg.scheduler_config.max_num_batched_tokens
    if not isinstance(cap, int):
        return 0
    pcp = max(int(pcp), 1)
    return int(cap) * max(ep // pcp, 1)


@functools.cache
def _mesh_wire_hops(mesh):
    """`mesh_wire_hops` of the mesh's devices as PJRT reports them (the
    serving mesh's own devices carry no coordinates)."""
    from vllm_torchtpu.distributed.pallas_all_reduce import chip_cores

    return mesh_wire_hops(chip_cores(mesh))


@functools.cache
def _pairs_chip_cores(mesh) -> bool:
    """Whether mesh positions 2c and 2c + 1 are the two cores of one chip."""
    from vllm_torchtpu.distributed.pallas_all_reduce import chip_cores

    devs = chip_cores(mesh)
    return len(devs) % 2 == 0 and all(
        a.coords == b.coords and a.core_on_chip != b.core_on_chip
        for a, b in zip(devs[::2], devs[1::2])
    )


def _smem_capacity_bytes() -> int:
    """This chip's scalar memory, or tpu7x's outside a device process."""
    try:
        from jax.experimental.pallas import tpu as pltpu

        return int(pltpu.get_tpu_info().smem_capacity_bytes)
    except Exception:  # noqa: BLE001 - CPU host, or an unknown device kind
        return 1024 * 1024


def _pcp_size(layer) -> int:
    """Returns the layer's configured prefill-context-parallel width."""
    return int(layer.moe_config.moe_parallel_config.pcp_size)
