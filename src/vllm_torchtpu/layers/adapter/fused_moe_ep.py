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
scheduler's largest batch, whether to arm this for the deployment. Armed
large-hidden layers serve every step, decode included; armed small-hidden/small-
intermediate layers (whose per-step exchange is too small to amortize the
kernel's fixed overhead) gate dispatch to padded per-rank token buckets at or
above ``FUSED_MOE_EP_SMALL_LAYER_MIN_TOKENS`` and fall back to the pipelined
grouped-matmul path below that threshold.

Upstream's recipe instead picks per step and leaves decode on the grouped-matmul
path, on the reasoning that decode is weight-bandwidth bound with no transport
to hide. That is right for their configuration and wrong for Qwen3.5-397B at
DP8+EP, measured: arming everything gives 33,304 tok/s against 30,888 for the
grouped-matmul path, and decode gets *faster* too, 54.87 ms median TPOT against
56.86. At hidden 4096 the combine this replaces is worth paying a kernel for
even at decode. The 35B proxy predicts the opposite (TPOT +3.9%), which is the
usual story for anything that scales with hidden size.
"""

from typing import Any

import jax
import jax.numpy as jnp
import torch
from jax.sharding import PartitionSpec
from torch.tpu.pallas import jax_op

import vllm_torchtpu.envs as envs
from vllm_torchtpu.compilation import shape_variants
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
    TILE_M,
    U32_SUBLANE_TILE,
    check_u32_sublane_tile,
    prefill_tile_rows,
    token_gather_smem_bytes,
    tpu_info_or_none,
)
from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import fresh_buffer, synchronize_tensors

logger = init_logger(__name__)

# SMEM used by the resident routing tables and Mosaic's scalar working set,
# excluding the two fixed token-gather windows. Measured by subtracting the
# former full token-gather scalar-prefetch table at the allocation boundary.
_SMEM_OVERHEAD_BYTES = 236 * 1024

# One op for every shape: `fused_ep_moe_v2` derives its routing block and ragged
# stride from the operands when they are not given, and its tile height too
# (capacity=None: host.step_tile_rows), so nothing here has to vary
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
# Per-layer minimum padded per-rank token bucket for armed layers (0 means
# serve every step, decode included). Recorded on the quant method at prebuild.
FUSED_MOE_EP_MIN_TOKENS_ATTR = "_fused_moe_ep_min_tokens"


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

    Takes no tensor on purpose: it answers whether the layer is armed at all
    (and therefore whether the plugin took ownership of MoE collectives from
    vLLM). Per-step token-bucket gating for armed small-expert layers lives in
    ``should_use_fused_moe_ep``, which relies on ``shape_variants`` to retrace
    per bucket cleanly during warmup.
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
    w1_scales_expert_second_minor=False,
    w2_scales_expert_second_minor=False,
    agq_min_local_tokens=1024,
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
        w1_scales_expert_second_minor,
        w2_scales_expert_second_minor,
        agq_min_local_tokens,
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
            # The kernel picks the tile height per step (host.step_tile_rows).
            capacity=None,
            block=None,
            ragged_stride=None,
            weight_format=WeightFormat(weight_format),
            rhs_qb=rhs_qb,
            act_fn=activation,
            mesh_ep_ranks=mesh_expert_order,
            sharded_plan=sharded_plan,
            agq_min_local_tokens=agq_min_local_tokens,
            token_replica_groups=token_replica_groups,
            w1_scales_expert_second_minor=w1_scales_expert_second_minor,
            w2_scales_expert_second_minor=w2_scales_expert_second_minor,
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
    *,
    is_sequence_parallel: bool = False,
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
        router_logits = token_padding.mask_router_logits_for_padding(
            router_logits, is_sequence_parallel
        )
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


# The minor-to-major order of an [E, blocks, N] scale table whose expert axis
# is second-minor: stored as [blocks, E, N].
_EXPERT_SECOND_MINOR = [2, 0, 1]


def _default_scale_layout(shape) -> list[int]:
    """The minor-to-major order torch_tpu gives an f32 table of `shape`."""
    from torch_tpu._internal.compile import tpu_torch_compile

    return tpu_torch_compile.get_default_layout(torch.float32, tuple(shape))[0]


def _staged_scale_layout(table) -> list[int] | None:
    """The minor-to-major order of `table`'s device buffer, if it has one."""
    from torch_tpu._internal.compile import tpu_torch_compile

    layout = tpu_torch_compile.get_device_layout_if_materialized(table)
    return None if layout is None else layout[0]


def _scales_expert_second_minor(scale) -> bool:
    """Whether the `[E, blocks, 1, N]` scale table `scale` is staged with its
    expert axis second-minor.

    `register_fused_scale_buffers` stages it as `[E, blocks, N]`, and torch_tpu
    picks that buffer's layout: the one with less padding, so `{2,0,1}` when
    `blocks` fills its sublane tiles worse than E does. It is asked here rather
    than predicted, because the op is built before the table is staged.
    """
    experts, blocks, _, n = scale.shape
    return _default_scale_layout((experts, blocks, n)) == _EXPERT_SECOND_MINOR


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
        _check_staged_scale_layouts(tables)


def _check_staged_scale_layouts(tables) -> None:
    """Warn if a staged scale table is not in the layout the op was built for.

    `prebuild_fused_moe_ep` reads each table expert-second-minor exactly when
    `_scales_expert_second_minor` says torch_tpu will stage it so. A table
    staged otherwise gives the same output, but XLA copies it on every call.
    """
    for table in tables:
        staged = _staged_scale_layout(table)
        expected = _default_scale_layout(table.shape)
        if staged is not None and (staged == _EXPERT_SECOND_MINOR) != (
            expected == _EXPERT_SECOND_MINOR
        ):
            logger.warning_once(
                "Fused EP MoE scale table %s was staged in layout %s, but the op "
                "was built for %s, so XLA copies it on every call.",
                tuple(table.shape),
                staged,
                expected,
            )


# The buffer `register_score_bias_buffer` stages the bias operand under, and
# the name callers read back to hand to `fused_moe_ep`.
FUSED_MOE_EP_SCORE_BIAS_ATTR = "_tpu_fused_score_bias"
# The buffer `register_folded_w2_scale_buffer` stages the per-expert-scaled
# `w2_weight_scale_inv` under for layers whose router folds a static
# `per_expert_scale` into routing weights (e.g. Gemma 4 26B MoE). Keeping the
# folded copy separate leaves `layer.w2_weight_scale_inv` untouched for
# small-batch fallback paths that still execute `custom_routing_function`.
FUSED_MOE_EP_FOLDED_W2_SCALE_ATTR = "_tpu_fused_folded_w2_scale"
# Per-layer minimum padded per-rank token bucket for small-hidden / small-inter
# layers where the fused-EP kernel's fixed setup overhead outweighs exchange
# savings at small token counts.
FUSED_MOE_EP_SMALL_LAYER_MAX_HIDDEN = 2816
FUSED_MOE_EP_SMALL_LAYER_MAX_INTER = 768
FUSED_MOE_EP_SMALL_LAYER_MIN_TOKENS = 256


def _extract_gemma4_per_expert_scale(layer) -> torch.Tensor | None:
    """Returns Gemma 4's static ``[global_num_experts]`` ``per_expert_scale``
    when ``layer.custom_routing_function`` is ``Gemma4Router.routing_function``
    and the layer otherwise matches standard softmax+renormalize routing.

    Returns ``None`` for all other custom routing functions so unsupported
    routers still fail closed.
    """
    from vllm.model_executor.models.gemma4 import Gemma4Router

    fn = getattr(layer, "custom_routing_function", None)
    if getattr(fn, "__func__", None) is not Gemma4Router.routing_function:
        return None
    router = getattr(fn, "__self__", None)
    if not isinstance(router, Gemma4Router):
        return None
    if not getattr(layer, "renormalize", False):
        return None
    if getattr(layer, "scoring_func", None) != "softmax":
        return None
    if float(getattr(layer, "routed_scaling_factor", 1.0)) != 1.0:
        return None
    if getattr(layer, "e_score_correction_bias", None) is not None:
        return None
    raw_scale = getattr(router, "per_expert_scale", None)
    if raw_scale is None or not isinstance(raw_scale, torch.Tensor):
        return None
    if raw_scale.ndim != 1 or raw_scale.shape[0] != layer.global_num_experts:
        return None
    return raw_scale


def register_folded_w2_scale_buffer(layer) -> torch.Tensor | None:
    """Pre-fold Gemma 4's ``router.per_expert_scale`` into a staged copy of
    ``layer.w2_weight_scale_inv`` for this rank's local experts.

    Because ``w2`` is linear in its output channels, multiplying ``w2_scale[e]``
    by ``per_expert_scale[e]`` at weight-load time is algebraically equivalent
    to multiplying the top-k routing weight by ``per_expert_scale[e]`` at every
    step, while leaving ``layer.w2_weight_scale_inv`` intact for fallback paths.
    """
    from vllm_torchtpu.layers.adapter import moe_routing

    per_expert_scale = _extract_gemma4_per_expert_scale(layer)
    if per_expert_scale is None:
        return None
    start = moe_routing.get_experts_start(layer)
    if start is None:
        raise ValueError(
            "cannot fold per_expert_scale without an expert-parallel shard offset"
        )
    w2_scale = layer.w2_weight_scale_inv
    local_experts = w2_scale.shape[0]
    end = start + local_experts
    local_scale = per_expert_scale.detach()[start:end].to(
        device=w2_scale.device, dtype=torch.float32
    )
    broadcast_shape = (local_experts, *([1] * (w2_scale.ndim - 1)))
    folded = (
        (w2_scale.detach().to(torch.float32) * local_scale.reshape(broadcast_shape))
        .to(w2_scale.dtype)
        .contiguous()
    )
    layer.register_buffer(FUSED_MOE_EP_FOLDED_W2_SCALE_ATTR, folded, persistent=False)
    if folded.device.type == "tpu":
        synchronize_tensors([folded])
    return folded


def folded_w2_scale_operand(layer, w2_scale: torch.Tensor) -> torch.Tensor:
    """Returns the pre-folded ``w2_scale`` buffer if staged, else ``w2_scale``."""
    staged = getattr(layer, FUSED_MOE_EP_FOLDED_W2_SCALE_ATTR, None)
    return w2_scale if staged is None else staged


def fused_moe_ep_min_tokens(layer) -> int:
    """Per-layer minimum padded per-rank token bucket for fused EP dispatch.

    Small-hidden / small-intermediate layers fall back to pipelined GMM below
    ``FUSED_MOE_EP_SMALL_LAYER_MIN_TOKENS`` unless simultaneous PCP > 1 and
    DP > 1 is configured (where pipelined GMM does not support the combined
    collective group, so fused EP must serve every step).
    """
    moe_parallel = layer.moe_config.moe_parallel_config
    pcp_size = int(getattr(moe_parallel, "pcp_size", 1))
    dp_size = int(getattr(moe_parallel, "dp_size", 1))
    if pcp_size > 1 and dp_size > 1:
        return 0
    w1 = layer.w13_weight
    hidden = int(w1.shape[1])
    inter = int(w1.shape[2]) // 2
    if (
        hidden <= FUSED_MOE_EP_SMALL_LAYER_MAX_HIDDEN
        and inter <= FUSED_MOE_EP_SMALL_LAYER_MAX_INTER
    ):
        return FUSED_MOE_EP_SMALL_LAYER_MIN_TOKENS
    return 0


def set_fused_moe_ep_min_tokens(owner: Any, layer: Any) -> int:
    """Compute and record the per-layer min-token threshold on ``owner``."""
    min_tokens = fused_moe_ep_min_tokens(layer)
    setattr(owner, FUSED_MOE_EP_MIN_TOKENS_ATTR, min_tokens)
    return min_tokens


def should_use_fused_moe_ep(owner: Any, num_tokens: int | torch.SymInt) -> bool:
    """Whether this forward call should dispatch to ``fused_moe_ep``.

    ``num_tokens`` is the padded per-rank token bucket (``x.shape[0]``).
    Armed layers with a non-zero ``FUSED_MOE_EP_MIN_TOKENS_ATTR`` gate fused
    EP to ``num_tokens >= min_tokens`` during ``shape_variants``-enabled runs,
    keeping small-batch decode on the lower-overhead fallback path.
    """
    if not fused_moe_ep_supported(owner):
        return False
    min_tokens = getattr(owner, FUSED_MOE_EP_MIN_TOKENS_ATTR, 0)
    if min_tokens > 0:
        return shape_variants.can_branch_on_token_count() and num_tokens >= min_tokens
    return True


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
    folds_per_expert_scale=False,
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

    `folds_per_expert_scale` says the caller folds a static per-expert routing
    scale (such as Gemma 4's ``per_expert_scale``) into its staged ``w2`` scale
    operand and passes that folded operand to ``fused_moe_ep``. Callers that do
    not (such as NVFP4 and MXFP4) leave this False so such layers are refused
    rather than silently dropping the per-expert scale.

    For FP4, each scale table is read in the layout torch_tpu will stage it
    in (`_scales_expert_second_minor`), so no caller has to predict it.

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

    # The token-gather windows are sized for the tile a prefill-sized step of
    # this layer's expert takes (the kernel's own rule), so a layer that stays
    # at TILE_M keeps that footprint.
    prefill_tile = prefill_tile_rows(
        local_experts, hidden, inter, weight_format, rhs_qb
    )
    gather_bytes = token_gather_smem_bytes(prefill_tile)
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

    # The deployment-wide threshold is applied here against the scheduler's
    # cap: a deployment whose largest batch is below the threshold never builds
    # the op at all. Armed layers with small hidden/intermediate sizes may
    # additionally gate small padded buckets per step via
    # `should_use_fused_moe_ep`.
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
        folds_per_expert_scale=folds_per_expert_scale,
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
        # Only FP4 has [E, blocks, N] scale tables.
        w1_scales_expert_second_minor=weight_format == "fp4"
        and _scales_expert_second_minor(w1_scale),
        w2_scales_expert_second_minor=weight_format == "fp4"
        and _scales_expert_second_minor(w2_scale),
        agq_min_local_tokens=envs.MOE_FUSED_EP_V2_AGQ_MIN_LOCAL_TOKENS,
    )
    logger.info_once(
        "Fused EP MoE armed | hidden=%d inter=%d local_experts=%d ep=%d "
        "pcp=%d topk=%d capacity=%d prefill_capacity=%d sharded_plan=%s "
        "format=%s rhs_qb=%s act=%s scoring=%s score_bias=%s hash_routing=%s "
        "routed_scale=%s token_replica_groups=%s",
        hidden,
        inter,
        local_experts,
        ep,
        pcp,
        topk,
        TILE_M,
        prefill_tile,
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


def fused_moe_ep_unsupported_reason(
    layer,
    weights,
    activation,
    *,
    weight_format="fp8",
    rhs_qb=None,
    supplies_hash_ids=False,
    folds_per_expert_scale=False,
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
        if (info := tpu_info_or_none()) is not None:
            try:
                check_u32_sublane_tile(info)
            except ValueError as exc:
                return str(exc)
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
    return _unsupported_routing_reason(
        layer,
        supplies_hash_ids=supplies_hash_ids,
        folds_per_expert_scale=folds_per_expert_scale,
    )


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


def _unsupported_routing_reason(
    layer,
    *,
    supplies_hash_ids=False,
    folds_per_expert_scale=False,
) -> str | None:
    """Why this layer's ROUTING cannot go through the kernel, or None.

    The fused path never calls `moe_routing.route`: the kernel scores with a
    plain softmax and selects top-k itself, with `renormalize` as its only
    option. Everything else `select_experts` can do -- a different scoring
    function, an expert-score correction bias, expert grouping, an arbitrary
    `custom_routing_function` -- is not that, and taking the fused path anyway
    routes tokens to a DIFFERENT set of experts with different gate weights,
    with nothing raised and nothing logged. Each of these is a refusal rather
    than a silent divergence.

    Two narrow exceptions require caller opt-in:
    - Hash routing (`supplies_hash_ids=True`): the caller looks the ids up and
      hands them to the kernel in place of its own selection.
    - Gemma 4's ``Gemma4Router.routing_function``
      (`folds_per_expert_scale=True`): softmax + top-k + renormalize with a
      static ``per_expert_scale`` that the caller folds into ``w2_scale``.
    """
    from vllm_torchtpu.kernels.fused_moe.v2.layer import SCORING_FNS
    from vllm_torchtpu.layers.adapter import moe_routing

    if layer.custom_routing_function is not None and (
        not folds_per_expert_scale or _extract_gemma4_per_expert_scale(layer) is None
    ):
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


def _smem_capacity_bytes() -> int:
    """This chip's scalar memory, or 1 MiB when no chip record is available."""
    info = tpu_info_or_none()
    return 1024 * 1024 if info is None else int(info.smem_capacity_bytes)


def _pcp_size(layer) -> int:
    """Returns the layer's configured prefill-context-parallel width."""
    return int(layer.moe_config.moe_parallel_config.pcp_size)
