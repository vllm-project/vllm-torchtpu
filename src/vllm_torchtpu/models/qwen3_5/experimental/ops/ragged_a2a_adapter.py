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
"""Torch bridge for the ragged all-to-all EP exchange (``TPU_MOE_RAGGED_A2A``).

For a layer armed at weight load (``prebuild_ragged_a2a_moe``), the quant
method owns the EP exchange (``supports_internal_mk``): vLLM hands it this
engine's tokens, routing runs locally, and ``ragged_a2a_core`` moves each
token only to the DP group members that host its experts. vLLM's
TP all-reduce still finishes the reduction, except where the layer's owner
combine returns the sum over TP.
"""

import functools
from collections.abc import Callable
from typing import Any

import jax
import torch
from jax.sharding import PartitionSpec
from torch.tpu import pallas
from vllm.config import get_current_vllm_config_or_none

import vllm_torchtpu.envs as envs  # noqa: E501  # experimental-env-read: Qwen3.8 decode switch (move as is)
from vllm_torchtpu.distributed.mesh_utils import get_pipeline_stage
from vllm_torchtpu.layers.adapter import expert_placement
from vllm_torchtpu.layers.adapter.pipelined_fused_moe import (
    enable_pipelined_collective_and_compute,
)
from vllm_torchtpu.logger import init_logger

from .. import decode_switches
from .exchange_gmm import resolve_onehot_permute_threshold
from .ragged_a2a_core import (
    CAPACITY_ROW_TILE,
    DP_AXIS,
    TP_AXIS,
    exchange_capacity,
    ragged_a2a_moe,
)

logger = init_logger(__name__)

# Set on a quant method whose layer prebuild_ragged_a2a_moe armed.
RAGGED_A2A_ARMED_ATTR = "_tpu_ragged_a2a_armed"
# Set on a layer by prebuild_ragged_a2a_moe: the exchange paths of its op
# (layer_exchange), resolved from the engine's config at weight load. The
# forwards pass them on: vLLM sets no current config while they run.
EXCHANGE_ATTR = "_tpu_ragged_a2a_exchange"
# Set on an owner-combine layer by the MoE runner around its routed forward:
# this rank's shared-expert partial, which the routed op adds before its TP sum.
OWNER_SHARED_OUTPUT_ATTR = "_tpu_owner_shared_output"
# Set on a layer by prebuild_ragged_a2a_moe: whether TPU_EXPERT_PLACEMENT
# places its experts, which picks the capacity factors of its op.
PLACED_ATTR = "_tpu_ragged_a2a_placed"

# The exchange keywords of a layer's op, as sorted (keyword, value) pairs.
Exchange = tuple[tuple[str, object], ...]

_MESH = None
_OPS: dict[tuple, Callable[..., Any]] = {}


def ragged_a2a_enabled() -> bool:
    """Whether MoE methods offer their layers to the exchange (process-wide)."""
    return envs.TPU_MOE_RAGGED_A2A  # noqa: E501  # experimental-env-read: Qwen3.8 decode switch (move as is)


def ragged_a2a_supported(quant_method: Any) -> bool:
    """Whether prebuild_ragged_a2a_moe armed this layer's quant method."""
    return getattr(quant_method, RAGGED_A2A_ARMED_ATTR, False) is True


def get_dp_tp_mesh():
    """A (dp, tp) mesh over the torch.distributed world, partition = rank.

    The exchange assumes vLLM's layout: global rank ``dp_rank * tp + tp_rank``
    and EP rank equal to the global rank. Checked here, outside any trace.
    """
    global _MESH
    if _MESH is not None:
        return _MESH
    import torch.distributed as dist
    from torch.tpu.pallas import get_pallas_mesh
    from vllm.distributed.parallel_state import get_dp_group, get_ep_group, get_tp_group

    from vllm_torchtpu.distributed.ep_mesh import ep_device_ids

    dp, tp, ep = get_dp_group(), get_tp_group(), get_ep_group()
    dp_size, tp_size = int(dp.world_size), int(tp.world_size)
    rank, world = int(dist.get_rank()), int(dist.get_world_size())
    _, stages = get_pipeline_stage()
    dp_rank, tp_rank = int(dp.rank_in_group), int(tp.rank_in_group)
    expected = {
        "world": (world, dp_size * tp_size),
        "pipeline stages": (stages, 1),
        "rank": (rank, dp_rank * tp_size + tp_rank),
        "dp group": (tuple(dp.ranks), tuple(range(tp_rank, world, tp_size))),
        "tp group": (
            tuple(tp.ranks),
            tuple(range(dp_rank * tp_size, (dp_rank + 1) * tp_size)),
        ),
        "ep group": (tuple(ep.ranks), tuple(range(world))),
    }
    bad = {k: v for k, v in expected.items() if v[0] != v[1]}
    if bad:
        raise NotImplementedError(
            f"TPU_MOE_RAGGED_A2A needs a rank-aligned DP x TP layout: {bad}"
        )
    # The EP group's devices in rank order; also records the placement the
    # compiled exchange depends on for the compile cache key.
    device_ids = ep_device_ids()
    mesh = get_pallas_mesh(axis_names=(DP_AXIS, TP_AXIS), mesh_shape=(dp_size, tp_size))
    mesh_ids = tuple(int(d.id) for d in mesh.devices.flat)
    if device_ids is not None and mesh_ids != tuple(device_ids):
        raise RuntimeError(
            "The ragged all-to-all mesh does not hold the EP group's devices in "
            f"rank order: mesh={mesh_ids}, ep={tuple(device_ids)}"
        )
    _MESH = mesh
    logger.info("Ragged A2A MoE mesh | dp=%d tp=%d", dp_size, tp_size)
    return _MESH


def _routed_rows_per_decode_step(topk: int) -> int:
    """Routed rows one exchange op sees in a full decode step, or 0 if unknown.

    A full decode step pads ``max_num_seqs x (1 + draft tokens)`` to its token
    bucket on every DP rank, and the full-size exchange receives the rows of
    all DP ranks before the MoE.
    """
    cfg = get_current_vllm_config_or_none()
    if cfg is None:
        return 0
    max_num_seqs = cfg.scheduler_config.max_num_seqs
    if not isinstance(max_num_seqs, int):
        return 0
    spec = cfg.speculative_config
    tokens = max_num_seqs * (1 + (spec.num_speculative_tokens if spec else 0))
    buckets = sorted(
        int(s) for s in cfg.compilation_config.compile_sizes or () if isinstance(s, int)
    )
    if buckets:
        tokens = min(tokens, buckets[-1])
        tokens = next(b for b in buckets if b >= tokens)
    return tokens * cfg.parallel_config.data_parallel_size * topk


def layer_exchange(
    switches: decode_switches.Switches, *, owner_combine: bool
) -> Exchange:
    """The keywords the op of a layer whose owner combine is ``owner_combine``
    takes from ``switches`` (``decode_switches.exchange_keywords``), as sorted
    pairs: they key the op cache and pass through the traced forward."""
    keywords = decode_switches.exchange_keywords(switches, owner_combine=owner_combine)
    return tuple(sorted(keywords.items()))


def capacity_factors(local_num_experts: int, *, placed: bool) -> tuple[float, float]:
    """The ``(rows, routes)`` capacity factors of a MoE layer's exchange: the
    env knobs where set, else the defaults for ``local_num_experts`` experts
    per rank.

    With at least 16 experts per rank, a layer ``TPU_EXPERT_PLACEMENT``
    places (``placed``) takes x2 / x2, a layer in linear placement x2.5 / x3.
    Fewer experts per rank let real routing load the busiest rank further
    above the mean: a placed layer takes x4 / x4 from 8 experts per rank and
    x7 / x7 below, a layer in linear placement x4 / x5 and x7 / x8.5. A
    placed layer's routes follow its rows, ``TPU_MOE_A2A_CAPACITY``
    included, unless ``TPU_MOE_A2A_ROUTE_CAPACITY`` is set. Tuned for 512
    experts, top-10 and TP 4, where 8, 16 and 32 DP members hold 16, 8 and 4
    experts per rank.
    """
    if local_num_experts >= 16:
        rows, routes = (2.0 if placed else 2.5), 3.0
    elif local_num_experts >= 8:
        rows, routes = 4.0, 5.0
    else:
        rows, routes = 7.0, 8.5
    if envs.TPU_MOE_A2A_CAPACITY is not None:  # noqa: E501  # experimental-env-read: Qwen3.8 decode switch (move as is)
        rows = envs.TPU_MOE_A2A_CAPACITY  # noqa: E501  # experimental-env-read: Qwen3.8 decode switch (move as is)
    if placed:
        routes = rows
    if envs.TPU_MOE_A2A_ROUTE_CAPACITY is not None:  # noqa: E501  # experimental-env-read: Qwen3.8 decode switch (move as is)
        routes = envs.TPU_MOE_A2A_ROUTE_CAPACITY  # noqa: E501  # experimental-env-read: Qwen3.8 decode switch (move as is)
    return rows, routes


def _get_op(
    *,
    topk,
    activation,
    rhs_quant_dtype,
    local_num_experts,
    shared=False,
    scaled=True,
    placed=False,
    exchange,
):
    key = (
        topk,
        activation,
        rhs_quant_dtype,
        local_num_experts,
        shared,
        scaled,
        placed,
        exchange,
    )
    op = _OPS.get(key)
    if op is not None:
        return op
    keywords = dict(exchange)
    mesh = get_dp_tp_mesh()
    # The full-size exchange receives into one region per DP member, sized for
    # all of that member's tokens: the local permute sees the all-gather
    # path's rows, so the threshold follows the full decode step.
    step_routed_rows = _routed_rows_per_decode_step(topk)
    onehot_threshold = resolve_onehot_permute_threshold(step_routed_rows)
    capacity_factor, route_factor = capacity_factors(local_num_experts, placed=placed)
    # Padded tokens reach the op unrouted (TPU_MOE_SKIP_PADDED_TOKENS drops
    # their routes at top-k), so the op never skips routes by weight.
    run = functools.partial(
        ragged_a2a_moe,
        mesh=mesh,
        topk=topk,
        activation=activation,
        use_sparse_core=envs.USE_MOE_SPARSE_CORE,  # noqa: E501  # experimental-env-read: main's MoE setting (move as is)
        onehot_moe_permute_threshold=onehot_threshold,
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=False,
        capacity_factor=capacity_factor,
        route_factor=route_factor,
        capacity_row_tile=CAPACITY_ROW_TILE,
        fp8_dispatch=envs.TPU_MOE_A2A_FP8_DISPATCH,  # noqa: E501  # experimental-env-read: Qwen3.8 decode switch (move as is)
        route_plan_kernel=envs.TPU_MOE_ROUTE_PLAN_KERNEL,  # noqa: E501  # experimental-env-read: Qwen3.8 decode switch (move as is)
        sc_dispatch=envs.TPU_MOE_A2A_SC_DISPATCH,  # noqa: E501  # experimental-env-read: Qwen3.8 decode switch (move as is)
        sc_dispatch_stages=envs.TPU_MOE_SC_DISPATCH_STAGE,  # noqa: E501  # experimental-env-read: Qwen3.8 decode switch (move as is)
        fp8_combine=envs.TPU_MOE_A2A_FP8_COMBINE,  # noqa: E501  # experimental-env-read: Qwen3.8 decode switch (move as is)
        scatter_stage_slots=envs.TPU_MOE_SCATTER_STAGE_SLOTS,  # noqa: E501  # experimental-env-read: Qwen3.8 decode switch (move as is)
        **keywords,
    )

    # torch_tpu infers static argnums from annotations: every operand is jax.Array.
    def fn(
        x: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        topk_weights: jax.Array,
        topk_ids: jax.Array,
        experts_start: jax.Array,
    ) -> jax.Array:
        return run(x, w1, w2, w1_scale, w2_scale, topk_weights, topk_ids, experts_start)

    def fn_shared(
        x: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        topk_weights: jax.Array,
        topk_ids: jax.Array,
        experts_start: jax.Array,
        shared_output: jax.Array,
    ) -> jax.Array:
        return run(
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            topk_weights,
            topk_ids,
            experts_start,
            shared=shared_output,
        )

    def fn_unscaled(
        x: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        topk_weights: jax.Array,
        topk_ids: jax.Array,
        experts_start: jax.Array,
    ) -> jax.Array:
        return run(x, w1, w2, None, None, topk_weights, topk_ids, experts_start)

    def fn_unscaled_shared(
        x: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        topk_weights: jax.Array,
        topk_ids: jax.Array,
        experts_start: jax.Array,
        shared_output: jax.Array,
    ) -> jax.Array:
        return run(
            x,
            w1,
            w2,
            None,
            None,
            topk_weights,
            topk_ids,
            experts_start,
            shared=shared_output,
        )

    if scaled:
        body = fn_shared if shared else fn
    else:
        body = fn_unscaled_shared if shared else fn_unscaled
    # One mesh axis per dimension: the operands carry two leading unit axes.
    spec = PartitionSpec(DP_AXIS, TP_AXIS)
    op = pallas.jax_op(
        f"pallas::qwen3_5_ragged_a2a_moe_{len(_OPS)}",
        body,
        mesh=mesh,
        input_partition_specs=(spec,) * (6 + 2 * scaled + shared),
        # A tuple of per-output specs: a bare PartitionSpec is not a tuple, so
        # torch_tpu would read its first axis name as the whole spec.
        output_partition_specs=(spec,),
    )
    # vLLM traces the token dimension as dynamic; the output matches x.
    op.register_fake(lambda x, *args, **kwargs: torch.empty_like(x))
    _OPS[key] = op
    logger.info_once(
        "Ragged A2A MoE armed | topk=%d activation=%s dp=%d tp=%d | one-hot "
        "permute threshold %d routed rows (full decode step: %d routed rows) | "
        "streamed combine %s, owner combine %s, row gather %s, row scatter %s, "
        "owner tail %s, routing dma %s, send index rows minor %s, plan kernel %s, "
        "fp8 dispatch %s, route plan kernel %s, sc dispatch %s, fp8 combine %s, "
        "scatter stage slots %d",
        topk,
        activation,
        mesh.shape[DP_AXIS],
        mesh.shape[TP_AXIS],
        onehot_threshold,
        step_routed_rows,
        "on" if keywords["streamed_combine"] else "off",
        "on" if keywords["owner_combine"] else "off",
        "on" if keywords["row_gather"] else "off",
        "on" if keywords["row_scatter"] else "off",
        "on" if keywords["owner_tail"] else "off",
        "on" if keywords["routing_dma"] else "off",
        "on" if keywords["send_index_rows_minor"] else "off",
        "on" if keywords["plan_kernel"] else "off",
        "on" if envs.TPU_MOE_A2A_FP8_DISPATCH else "off",  # noqa: E501  # experimental-env-read: Qwen3.8 decode switch (move as is)
        "on" if envs.TPU_MOE_ROUTE_PLAN_KERNEL else "off",  # noqa: E501  # experimental-env-read: Qwen3.8 decode switch (move as is)
        "on" if envs.TPU_MOE_A2A_SC_DISPATCH else "off",  # noqa: E501  # experimental-env-read: Qwen3.8 decode switch (move as is)
        "on" if envs.TPU_MOE_A2A_FP8_COMBINE else "off",  # noqa: E501  # experimental-env-read: Qwen3.8 decode switch (move as is)
        envs.TPU_MOE_SCATTER_STAGE_SLOTS,  # noqa: E501  # experimental-env-read: Qwen3.8 decode switch (move as is)
    )
    _log_capacity(
        mesh, topk, onehot_threshold, step_routed_rows, capacity_factor, route_factor
    )
    return op


def _log_capacity(
    mesh, topk, onehot_threshold, step_routed_rows, factor, route_factor
) -> None:
    """Log the capacity sizes of a full decode step (at op build, untraced)."""
    cfg = get_current_vllm_config_or_none()
    text = getattr(getattr(cfg, "model_config", None), "hf_text_config", None)
    num_experts = getattr(text, "num_experts", None) or getattr(
        text, "n_routed_experts", None
    )
    dp_size, tp_size = mesh.shape[DP_AXIS], mesh.shape[TP_AXIS]
    if not num_experts or not step_routed_rows:
        return
    decode_tokens = step_routed_rows // (dp_size * topk)
    rows, routes = exchange_capacity(
        dp_size=dp_size,
        tp_size=tp_size,
        num_tokens=decode_tokens,
        topk=topk,
        local_num_experts=num_experts // (dp_size * tp_size),
        factor=factor,
        onehot_moe_permute_threshold=onehot_threshold,
        use_sparse_core=envs.USE_MOE_SPARSE_CORE,  # noqa: E501  # experimental-env-read: main's MoE setting (move as is)
        route_factor=route_factor or None,
        row_tile=CAPACITY_ROW_TILE,
    )
    if rows >= dp_size * decode_tokens:
        logger.info(
            "Ragged A2A MoE capacity x%g | decode step: full-size exchange "
            "(capacity %d rows >= %d group tokens)",
            factor,
            rows,
            dp_size * decode_tokens,
        )
        return
    logger.info(
        "Ragged A2A MoE capacity x%g (routes x%g) | decode step: %d of %d rows, "
        "%d of %d routes per rank",
        factor,
        route_factor or factor,
        rows,
        dp_size * decode_tokens,
        routes,
        step_routed_rows,
    )


def ragged_a2a_unsupported_reason(layer, quant_method) -> str | None:
    """Why the ragged exchange cannot serve this layer, or None if it can.

    The exchange takes every token of this engine with linear expert placement
    over all ranks (a ``TPU_EXPERT_PLACEMENT`` table renumbers the experts
    before routing, so it keeps that) and returns the expert outputs the
    grouped-matmul path computes, rounded as that path rounds them.
    """
    config = layer.moe_config
    par = config.moe_parallel_config
    if not par.use_ep:
        return "needs expert parallelism"
    _, stages = get_pipeline_stage()
    if stages > 1:
        return f"does not take pipeline parallelism, got {stages} stages"
    world = torch.distributed.get_world_size()
    if par.ep_size != world or par.ep_rank != torch.distributed.get_rank():
        return (
            f"needs EP over every rank in rank order, got EP rank {par.ep_rank} "
            f"of {par.ep_size} on {world} ranks (a draft model replicated below "
            "the target's TP has EP over its DP group only)"
        )
    if enable_pipelined_collective_and_compute():
        return "TPU_MOE_COLLECTION_CHUNK_SIZE also owns the EP exchange; set one"
    if par.tp_size != 1:
        return (
            f"needs whole experts on every rank (MoE TP 1), got MoE TP "
            f"{par.tp_size} (TPU_MOE_HIERARCHICAL_EP)"
        )
    if config.is_sequence_parallel:
        return (
            "needs every token of an engine on each of its TP ranks, not "
            "sequence-parallel MoE"
        )
    if config.pcp_size > 1:
        return "does not take prefill context parallelism"
    if config.num_experts > 1 << 15:
        # A packed route holds the expert id in 15 bits (_gather_routing).
        return f"takes at most {1 << 15} experts, got {config.num_experts}"
    if config.num_experts % par.ep_size:
        # Every rank finds its first expert and each route's EP rank with one
        # local expert count (moe_routing.get_experts_start gives the first
        # ranks one more expert otherwise).
        return (
            f"needs the same number of experts on every EP rank, got "
            f"{config.num_experts} experts over {par.ep_size} ranks"
        )
    if quant_method._tpu_topk_weights_float32:
        return (
            "rounds the routing weights to the activation dtype; "
            "tpu_moe_topk_weights_float32 is set"
        )
    return None


def admit_ragged_a2a(layer, quant_method) -> None:
    """Refuse, naming the reason, a layer offered to the exchange that it
    cannot serve. Runs before the method installs its weights."""
    reason = ragged_a2a_unsupported_reason(layer, quant_method)
    if reason is not None:
        raise NotImplementedError(f"TPU_MOE_RAGGED_A2A {reason}")


def prebuild_ragged_a2a_moe(
    layer, quant_method, *, activation, rhs_quant_dtype=None, scaled=True
) -> None:
    """Arm ``quant_method`` for the exchange of ``layer`` (admitted by
    ``admit_ragged_a2a``) and build the mesh and ops at weight load, outside
    the traced forward. ``scaled=False``: the op for unscaled (bf16) experts.
    Decides the layer's owner combine (``decode_switches.arm_owner_combine``)
    for the op and the MoE runner from the current config's switches, which
    also give the exchange paths recorded in ``EXCHANGE_ATTR`` for the
    forwards, and sizes its capacities for the layer's experts per rank and
    placement (``capacity_factors``), the placement recorded in
    ``PLACED_ATTR`` for the forwards."""
    switches = decode_switches.get(get_current_vllm_config_or_none())
    owner_combine = decode_switches.arm_owner_combine(layer, switches)
    exchange = layer_exchange(switches, owner_combine=owner_combine)
    setattr(layer, EXCHANGE_ATTR, exchange)
    placed = expert_placement.expert_order(layer) is not None
    setattr(layer, PLACED_ATTR, placed)
    setattr(layer, OWNER_SHARED_OUTPUT_ATTR, None)
    for shared in (False, True) if owner_combine else (False,):
        _get_op(
            topk=layer.moe_config.experts_per_token,
            activation=activation,
            rhs_quant_dtype=rhs_quant_dtype,
            # The forward's w1 (ragged_a2a_fused_moe_gmm) is this weight.
            local_num_experts=layer.w13_weight.shape[0],
            shared=shared,
            scaled=scaled,
            placed=placed,
            exchange=exchange,
        )
    setattr(quant_method, RAGGED_A2A_ARMED_ATTR, True)


def ragged_a2a_fused_moe_gmm(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor | None,
    w2_scale: torch.Tensor | None,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    experts_start: torch.Tensor,
    topk: int,
    activation: str,
    exchange: Exchange,
    rhs_quant_dtype=None,
    shared_output: torch.Tensor | None = None,
    owner_combine: bool = False,
    placed: bool = False,
) -> torch.Tensor:
    """``fused_moe_gmm`` with local tokens in and out; the result still needs
    vLLM's TP all-reduce, except with ``owner_combine`` (the owner combine
    armed for the layer), where it is already summed over TP and includes
    ``shared_output`` (this rank's shared-expert partial) when given.
    Unscaled (bf16) experts pass ``None`` for both scales; ``placed`` and
    ``exchange``: the layer's ``PLACED_ATTR`` and ``EXCHANGE_ATTR``."""
    scaled = w1_scale is not None
    if scaled != (w2_scale is not None):
        raise ValueError("TPU_MOE_RAGGED_A2A needs both expert scales or neither")
    if shared_output is not None and not owner_combine:
        raise ValueError("shared_output needs the owner combine of the layer")
    op = _get_op(
        topk=topk,
        activation=activation,
        rhs_quant_dtype=rhs_quant_dtype,
        local_num_experts=w1.shape[0],
        shared=shared_output is not None,
        scaled=scaled,
        placed=placed,
        exchange=exchange,
    )
    scales = (
        (w1_scale, w2_scale) if w1_scale is not None and w2_scale is not None else ()
    )
    stacked = (
        hidden_states,
        w1,
        w2,
        *scales,
        topk_weights,
        topk_ids.to(torch.int32),
        experts_start.reshape(1),
    )
    if shared_output is not None:
        stacked += (shared_output.to(hidden_states.dtype),)
    out = op(*(t.reshape(1, 1, *t.shape) for t in stacked))
    return out.reshape(hidden_states.shape)
