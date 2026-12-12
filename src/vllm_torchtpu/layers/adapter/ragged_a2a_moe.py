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
"""Torch adapter for canonical Ragged A2A expert-parallel MoE exchange.

When ``TPU_MOE_RAGGED_A2A`` is enabled and a layer qualifies, the quant method
owns the EP dispatch/combine path (``supports_internal_mk``): routing runs on
this engine's local tokens and ``layers.core.ragged_a2a`` exchanges each
token only with DP peers hosting its routed experts, finishing with the fused
owner-combine reduction (including optional shared-expert partials).
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import importlib
import inspect
import itertools
from typing import TYPE_CHECKING, Any, cast

import jax
import torch
import torch.distributed as dist
from jax.sharding import Mesh, PartitionSpec
from vllm.config import get_current_vllm_config_or_none
from vllm.distributed.parallel_state import get_dp_group, get_ep_group, get_tp_group

from vllm_torchtpu import envs
from vllm_torchtpu.distributed.ep_mesh import ep_device_ids
from vllm_torchtpu.distributed.mesh_utils import get_pipeline_stage
from vllm_torchtpu.kernels.ragged_a2a.exchange_plan import (
    ExchangePlanGeometry,
    exchange_plan_supported,
    replica_plan_supported,
)
from vllm_torchtpu.kernels.ragged_a2a.row_copy import ROW_SUBLANES
from vllm_torchtpu.layers.adapter import expert_placement
from vllm_torchtpu.layers.core.fused_moe_gmm import (
    resolve_onehot_permute_threshold,
    resolve_owner_output_mode,
)
from vllm_torchtpu.layers.core.ragged_a2a import (
    DP_AXIS,
    MAX_RAGGED_A2A_TOPK,
    ROUTE_ORDER_BITS,
    TP_AXIS,
    RaggedA2AConfig,
    RaggedA2AInputs,
    RaggedA2AMesh,
    RaggedA2AWeights,
    exchange_capacity,
    ragged_a2a_moe,
)
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

logger = init_logger(__name__)

OWNER_FACTS_ATTR: str = "_tpu_owner_combine_facts"
OWNER_COMBINE_ATTR: str = "_tpu_owner_combine"
RAGGED_A2A_OP_SPEC_ATTR: str = "_ragged_a2a_op_spec"
EXPERTS_START_ATTR: str = "_experts_start"
EXPERT_REPLICAS_ATTR: str = "_expert_replicas"
EXPERT_REPLICA_PLAN_ATTR: str = "_expert_replica_plan"
# 2x the core exchange's ROW_SUBLANES tile: rounds per-rank row buffers to
# 32-row chunks for bulk transfers with low padding.
A2A_ROW_TILE: int = 2 * ROW_SUBLANES

# DP brackets for static capacity multipliers (row_factor, route_factor) over
# the uniform hypergeometric mean per-rank demand. Wider DP splits the expert
# table into narrower per-rank shards whose relative hot-expert load variance
# grows roughly with DP width, requiring more static headroom:
#   - <= 8 DP ranks: modest skew; placement trims margin (2.0/2.0 vs 2.5/3.0).
#   - 9..16 DP ranks: moderate skew on narrower shards (4.0/4.0 vs 4.0/5.0).
#   - > 16 DP ranks: wide EP where hot experts spike local load (7.0/7.0 vs 7.0/8.5).
# Tuned on TPU v7x decode sweeps of Qwen3 / DeepSeek MoE layers to keep
# steady-state overflow rare without sizing buffers to full DP * S. Other
# TPU generations are uncalibrated; any step exceeding static capacity takes
# the core in-graph jax.lax.cond fallback to the full-size exchange,
# preserving exact outputs.
_SMALL_DP_LIMIT: int = 8
_MEDIUM_DP_LIMIT: int = 16
_SMALL_FACTORS_PLACED: tuple[float, float] = (2.0, 2.0)
_SMALL_FACTORS_LINEAR: tuple[float, float] = (2.5, 3.0)
_MEDIUM_FACTORS_PLACED: tuple[float, float] = (4.0, 4.0)
_MEDIUM_FACTORS_LINEAR: tuple[float, float] = (4.0, 5.0)
_LARGE_FACTORS_PLACED: tuple[float, float] = (7.0, 7.0)
_LARGE_FACTORS_LINEAR: tuple[float, float] = (7.0, 8.5)
_SIGNATURE_ATTR: str = "__signature__"

_MESH_CACHE: dict[tuple[int, int, tuple[int, ...] | None], Mesh] = {}
_OPS: dict[RaggedA2AOpSpec, Callable[..., torch.Tensor]] = {}
_NEXT_OP_ID: itertools.count[int] = itertools.count()
# Module-global LIFO stack rather than ContextVar: Dynamo cannot trace
# ContextVar.get() under torch.compile(fullgraph=True) (see
# pipelined_fused_moe.py). Re-entrant across nested or interleaved layer scopes
# and cleaned in finally without mutating nn.Module attributes.
_OWNER_SHARED_OUTPUT_STACK: list[tuple[object, torch.Tensor | None]] = []


@dataclasses.dataclass(frozen=True, slots=True)
class OwnerCombineRunnerFacts:
    """Runner-owned facts captured by ``VllmMoERunner`` at construction.

    Mutable ``moe_config`` fields (``is_sequence_parallel``, ``pcp_size``,
    ``skip_final_all_reduce``) are read live at weight load instead of being
    frozen here, so post-init model patches take effect.
    """

    has_output_transform: bool
    scaling_factor: float
    zero_expert_router: bool
    has_shared_experts: bool = False


@dataclasses.dataclass(frozen=True, slots=True)
class OwnerCombineFacts:
    """Resolved layer facts used to decide fused owner-combine eligibility."""

    sequence_parallel: bool
    pcp_size: int
    skip_final_all_reduce: bool
    has_output_transform: bool
    scaling_factor: float
    zero_expert_router: bool


@dataclasses.dataclass(frozen=True, slots=True)
class RaggedA2AAdmission:
    """Layer-level admission facts checked before arming Ragged A2A."""

    use_ep: bool
    has_bias: bool
    topk_weights_float32: bool
    experts_per_token: int
    global_num_experts: int
    ep_size: int
    moe_tp_size: int = 1
    allow_fused_ep: bool = True
    served_by_other_kernel: bool = False


@dataclasses.dataclass(frozen=True, slots=True)
class RaggedA2AOpSpec:
    """Cache key and static configuration for one compiled Ragged A2A Torch op."""

    topk: int
    activation: str
    use_sparse_core: bool = True
    onehot_moe_permute_threshold: int = 0
    owner_output_mode_enabled: bool = False
    skip_padded_tokens: bool = False
    rhs_quant_dtype: Any = None
    scaled: bool = True
    placed: bool = False
    replicas: bool = False
    balanced: bool = False
    copies_per_rank: int = 0
    shared: bool = False
    dp_size: int = 0
    tp_size: int = 0
    device_ids: tuple[int, ...] | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class RaggedA2ABatch:
    """Dynamic per-step token, routing, and optional shared/replica tensors."""

    hidden_states: torch.Tensor
    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
    experts_start: torch.Tensor | None
    shared_output: torch.Tensor | None = None
    replicas: torch.Tensor | None = None
    replica_plan: torch.Tensor | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class RaggedA2AWeightTensors:
    """Expert MLP weight and optional block-scale tensors."""

    w1: torch.Tensor
    w2: torch.Tensor
    w1_scale: torch.Tensor | None = None
    w2_scale: torch.Tensor | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class RaggedA2ALayerInput:
    """Per-step routed activations passed from a quant method to Ragged A2A."""

    hidden_states: torch.Tensor
    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
    activation: str
    scaled: bool = True


def _stored_op_spec(owner: object) -> RaggedA2AOpSpec | None:
    """Return the exact ``RaggedA2AOpSpec`` attached to ``owner``, or None."""
    spec = getattr(owner, RAGGED_A2A_OP_SPEC_ATTR, None)
    return spec if type(spec) is RaggedA2AOpSpec else None


def ragged_a2a_enabled() -> bool:
    """Return whether ``TPU_MOE_RAGGED_A2A`` is enabled."""
    return bool(envs.TPU_MOE_RAGGED_A2A)


def ragged_a2a_skip_padded_tokens() -> bool:
    """Return whether armed Ragged A2A layers drop padded token routes."""
    return envs.ragged_a2a_skip_padded_tokens()


def ragged_a2a_supported(owner: object) -> bool:
    """Return whether Ragged A2A is armed for ``owner``."""
    return _stored_op_spec(owner) is not None


def ragged_a2a_should_skip_padded_tokens(owner: object) -> bool:
    """Return the arm-time frozen padded-route drop setting for ``owner``."""
    spec = _stored_op_spec(owner)
    return bool(spec.skip_padded_tokens) if spec is not None else False


def is_owner_combine_armed(layer: object) -> bool:
    """Return whether owner combine is currently armed on ``layer``."""
    return getattr(layer, OWNER_COMBINE_ATTR, False) is True


@contextlib.contextmanager
def owner_shared_output_scope(
    layer: object, shared: torch.Tensor | None
) -> Iterator[None]:
    """Scope ``shared`` for ``layer`` across ``forward_monolithic`` without mutation."""
    _OWNER_SHARED_OUTPUT_STACK.append((layer, shared))
    try:
        yield
    finally:
        _OWNER_SHARED_OUTPUT_STACK.pop()


def active_owner_shared_output(layer: object) -> torch.Tensor | None:
    """Return the active scoped shared-expert partial for ``layer``, or None."""
    for entry_layer, shared in reversed(_OWNER_SHARED_OUTPUT_STACK):
        if entry_layer is layer:
            return shared
    return None


def disarm_ragged_a2a(owner: object, layer: object) -> None:
    """Clear Ragged A2A and owner-combine state on ``owner`` and ``layer``."""
    setattr(owner, RAGGED_A2A_OP_SPEC_ATTR, None)
    setattr(layer, OWNER_COMBINE_ATTR, False)


def owner_combine_layer(facts: OwnerCombineFacts | None) -> bool:
    """Return whether ``facts`` permit fused owner-combine reduction."""
    if facts is None:
        return False
    return (
        not facts.sequence_parallel
        and facts.pcp_size == 1
        and not facts.skip_final_all_reduce
        and not facts.has_output_transform
        and facts.scaling_factor == 1.0
        and not facts.zero_expert_router
    )


def resolve_owner_combine_facts(layer: object) -> OwnerCombineFacts | None:
    """Resolve live ``OwnerCombineFacts`` from ``layer`` and its ``moe_config``."""
    attached = getattr(layer, OWNER_FACTS_ATTR, None)
    if attached is None:
        return None
    if type(attached) is OwnerCombineFacts:
        return attached
    if type(attached) is not OwnerCombineRunnerFacts:
        return None
    moe_config = cast("Any", layer).moe_config
    if moe_config is None:
        return None
    return OwnerCombineFacts(
        sequence_parallel=bool(moe_config.is_sequence_parallel),
        pcp_size=int(moe_config.pcp_size),
        skip_final_all_reduce=bool(moe_config.skip_final_all_reduce),
        has_output_transform=attached.has_output_transform,
        scaling_factor=attached.scaling_factor,
        zero_expert_router=attached.zero_expert_router,
    )


def _layer_has_shared_experts(layer: object) -> bool:
    """Return whether the runner attached shared experts to ``layer``."""
    attached = getattr(layer, OWNER_FACTS_ATTR, None)
    if type(attached) is OwnerCombineRunnerFacts:
        return attached.has_shared_experts
    return False


def arm_owner_combine(layer: object) -> bool:
    """Arm or disarm owner combine on ``layer`` from live runner and config facts."""
    armed = ragged_a2a_enabled() and owner_combine_layer(
        resolve_owner_combine_facts(layer)
    )
    setattr(layer, OWNER_COMBINE_ATTR, armed)
    return armed


def admission_from_layer(
    layer: object,
    *,
    has_bias: bool,
    topk_weights_float32: bool,
    allow_fused_ep: bool = True,
    served_by_other_kernel: bool = False,
) -> RaggedA2AAdmission:
    """Build ``RaggedA2AAdmission`` from live ``layer.moe_config`` metadata."""
    layer_any: Any = layer
    moe_config = layer_any.moe_config
    parallel = moe_config.moe_parallel_config
    return RaggedA2AAdmission(
        use_ep=bool(parallel.use_ep),
        has_bias=has_bias,
        topk_weights_float32=topk_weights_float32,
        experts_per_token=int(moe_config.experts_per_token),
        global_num_experts=int(layer_any.global_num_experts),
        ep_size=int(parallel.ep_size),
        moe_tp_size=int(parallel.tp_size),
        allow_fused_ep=allow_fused_ep,
        served_by_other_kernel=served_by_other_kernel,
    )


@dataclasses.dataclass(frozen=True, slots=True)
class RaggedA2AArmOptions:
    """Per-method arming knobs shared by NVFP4 and unquantized MoE methods."""

    scaled: bool
    placed: bool | None = None
    replicas: bool = False
    balanced: bool = False
    copies_per_rank: int = 0


def check_ragged_a2a_pipelined_conflict() -> None:
    """Reject ``TPU_MOE_COLLECTION_CHUNK_SIZE`` when Ragged A2A owns EP."""
    # Deferred: pipelined_fused_moe imports torch_tpu-adjacent adapter layers.
    pipelined_mod = importlib.import_module(
        "vllm_torchtpu.layers.adapter.pipelined_fused_moe"
    )
    if pipelined_mod.enable_pipelined_collective_and_compute():
        msg = (
            "TPU_MOE_RAGGED_A2A and TPU_MOE_COLLECTION_CHUNK_SIZE both own "
            "the EP exchange; set only one"
        )
        raise NotImplementedError(msg)


def ragged_a2a_refusal_reason(
    layer: object, admission: RaggedA2AAdmission
) -> str | None:
    """Return the first failing Ragged A2A admission guard, or None when admitted."""
    checks: tuple[tuple[bool, str], ...] = (
        (ragged_a2a_enabled(), "TPU_MOE_RAGGED_A2A=0"),
        (not envs.TPU_MOE_HIERARCHICAL_EP, "TPU_MOE_HIERARCHICAL_EP=1"),
        (admission.use_ep, "use_ep=False"),
        (admission.allow_fused_ep, "allow_fused_ep=False"),
        (admission.moe_tp_size == 1, f"moe_tp_size={admission.moe_tp_size}"),
        (admission.ep_size > 0, f"ep_size={admission.ep_size}"),
        (
            admission.global_num_experts > 0,
            f"global_num_experts={admission.global_num_experts}",
        ),
        (
            admission.ep_size > 0
            and admission.global_num_experts % admission.ep_size == 0,
            (
                f"global_num_experts={admission.global_num_experts} not divisible "
                f"by ep_size={admission.ep_size}"
            ),
        ),
        (not admission.has_bias, "has_bias=True"),
        (not admission.topk_weights_float32, "topk_weights_float32=True"),
        (
            1 <= admission.experts_per_token <= MAX_RAGGED_A2A_TOPK,
            f"experts_per_token={admission.experts_per_token}",
        ),
        (not admission.served_by_other_kernel, "served_by_other_kernel=True"),
        (
            owner_combine_layer(resolve_owner_combine_facts(layer)),
            "owner_combine_layer=False",
        ),
    )
    for ok, reason in checks:
        if not ok:
            return reason
    if dist.is_initialized():
        world_size = int(dist.get_world_size())
        if admission.ep_size != world_size:
            return (
                f"ep_size={admission.ep_size} does not span full "
                f"world_size={world_size}"
            )
    return None


def arm_ragged_a2a(
    owner: object,
    layer: object,
    activation_str: str,
    admission: RaggedA2AAdmission,
    options: RaggedA2AArmOptions,
) -> bool:
    """Validate guards, prebuild the Ragged A2A op spec, and arm owner combine.

    Both ``owner`` and ``layer`` are disarmed before prebuild so a prebuild
    error (for example ``stages > 1``) never leaves split-brain state.
    """
    if not ragged_a2a_enabled():
        disarm_ragged_a2a(owner, layer)
        return False
    reason = ragged_a2a_refusal_reason(layer, admission)
    if reason is not None:
        disarm_ragged_a2a(owner, layer)
        layer_name = getattr(layer, "layer_name", "<unnamed>")
        logger.warning_once(
            "Ragged A2A not armed for layer=%s (%s); staying on standard path.",
            layer_name,
            reason,
        )
        return False
    # Disarm first so any conflict or prebuild error (e.g. chunked collectives
    # or stages > 1) never leaves owner combine armed without a matching op.
    disarm_ragged_a2a(owner, layer)
    check_ragged_a2a_pipelined_conflict()
    has_shared = _layer_has_shared_experts(layer)
    resolved_placed = (
        expert_placement.expert_order(layer) is not None
        if options.placed is None
        else options.placed
    )
    layer_any: Any = layer
    spec = _build_layer_op_spec(
        topk=int(layer_any.moe_config.experts_per_token),
        activation=activation_str,
        scaled=options.scaled,
        placed=resolved_placed,
        has_shared_experts=has_shared,
    )
    if options.replicas or options.balanced or options.copies_per_rank:
        spec = dataclasses.replace(
            spec,
            replicas=options.replicas,
            balanced=options.balanced,
            copies_per_rank=options.copies_per_rank,
        )
    built_spec = prebuild_ragged_a2a_moe(spec, has_shared_experts=has_shared)
    setattr(owner, RAGGED_A2A_OP_SPEC_ATTR, built_spec)
    arm_owner_combine(layer)
    return True


@dataclasses.dataclass(frozen=True, slots=True)
class _MeshLayout:
    """Distributed rank and group layout validated before creating a mesh."""

    dp_size: int
    tp_size: int
    rank: int
    world: int
    stages: int
    dp_rank: int
    tp_rank: int
    dp_ranks: tuple[int, ...]
    tp_ranks: tuple[int, ...]
    ep_ranks: tuple[int, ...]


def _validate_dp_tp_mesh_layout(layout: _MeshLayout) -> None:
    """Reject multi-stage pipeline or non-rank-aligned ``DP x TP`` layouts."""
    expected = {
        "world": (layout.world, layout.dp_size * layout.tp_size),
        "pipeline stages": (layout.stages, 1),
        "rank": (layout.rank, layout.dp_rank * layout.tp_size + layout.tp_rank),
        "dp group": (
            layout.dp_ranks,
            tuple(range(layout.tp_rank, layout.world, layout.tp_size)),
        ),
        "tp group": (
            layout.tp_ranks,
            tuple(
                range(
                    layout.dp_rank * layout.tp_size,
                    (layout.dp_rank + 1) * layout.tp_size,
                )
            ),
        ),
        "ep group": (layout.ep_ranks, tuple(range(layout.world))),
    }
    bad = {key: val for key, val in expected.items() if val[0] != val[1]}
    if bad:
        msg = f"TPU_MOE_RAGGED_A2A needs a rank-aligned DP x TP layout: {bad}"
        raise NotImplementedError(msg)


def get_dp_tp_mesh() -> Mesh:
    """Build and cache a rank-aligned ``(dp, tp)`` Pallas mesh over the world.

    Validates single-stage rank-aligned ``DP x TP`` topology outside any trace,
    records EP device placement via ``ep_device_ids()`` for compile-cache
    keying, and caches meshes by ``(dp_size, tp_size, device_ids)``.
    """
    dp_group = get_dp_group()
    tp_group = get_tp_group()
    ep_group = get_ep_group()
    dp_size = int(dp_group.world_size)
    tp_size = int(tp_group.world_size)
    _, stages = get_pipeline_stage()
    _validate_dp_tp_mesh_layout(
        _MeshLayout(
            dp_size=dp_size,
            tp_size=tp_size,
            rank=int(dist.get_rank()),
            world=int(dist.get_world_size()),
            stages=int(stages),
            dp_rank=int(dp_group.rank_in_group),
            tp_rank=int(tp_group.rank_in_group),
            dp_ranks=tuple(dp_group.ranks),
            tp_ranks=tuple(tp_group.ranks),
            ep_ranks=tuple(ep_group.ranks),
        )
    )
    # Record EP device placement so compute_tpu_compilation_hash keys on the
    # baked-in DeviceAssignment; ep_mesh._ep_mesh_order keeps build_ep_mesh()
    # rank-ordered whenever TPU_MOE_RAGGED_A2A=1 to match this mesh.
    device_ids = ep_device_ids()
    cache_key = (dp_size, tp_size, device_ids)
    cached = _MESH_CACHE.get(cache_key)
    if cached is not None:
        return cached
    # ``torch.tpu.pallas`` is registered dynamically when the TPU backend loads;
    # accessing it via ``torch`` keeps CPU imports clean and matches peer mesh helpers.
    pallas_api = cast("Any", torch).tpu.pallas
    mesh: Mesh = pallas_api.get_pallas_mesh(
        axis_names=(DP_AXIS, TP_AXIS),
        mesh_shape=(dp_size, tp_size),
    )
    _MESH_CACHE[cache_key] = mesh
    logger.info(
        "Ragged A2A MoE mesh | dp=%d tp=%d | device_ids=%s",
        dp_size,
        tp_size,
        list(device_ids) if device_ids is not None else None,
    )
    return mesh


def capacity_factors(dp_size: int, *, placed: bool) -> tuple[float, float]:
    """Return adaptive ``(row_factor, route_factor)`` capacity multipliers."""
    if dp_size <= 0:
        msg = f"dp_size must be positive, got {dp_size}"
        raise ValueError(msg)
    if dp_size <= _SMALL_DP_LIMIT:
        return _SMALL_FACTORS_PLACED if placed else _SMALL_FACTORS_LINEAR
    if dp_size <= _MEDIUM_DP_LIMIT:
        return _MEDIUM_FACTORS_PLACED if placed else _MEDIUM_FACTORS_LINEAR
    return _LARGE_FACTORS_PLACED if placed else _LARGE_FACTORS_LINEAR


def supports_replica_balance(*, topk: int, slots_per_rank: int) -> bool:
    """Return whether ``exchange_plan`` can run per-step replica balancing.

    Checks both the ``replica_plan_table`` capacity envelope (at most 1024
    physical slots) and ``exchange_plan_supported`` (at most 64 EP ranks,
    power-of-two TP, ``topk <= 15``, ``topk * dp <= 255``) for decode buckets
    (``num_tokens=1``; per-step balancing applies to decode buckets
    ``S <= 128`` and falls back to static replica routing on larger prefill
    buckets).

    Args:
        topk: Active experts routed per token.
        slots_per_rank: Physical expert slots hosted per EP rank.

    Returns:
        True iff the active ``(dp, tp)`` mesh and slot geometry satisfy both
        ``replica_plan_supported`` and ``exchange_plan_supported``.
    """
    mesh = get_dp_tp_mesh()
    dp_size = int(mesh.shape[DP_AXIS])
    tp_size = int(mesh.shape[TP_AXIS])
    return replica_plan_supported(
        dp_size * tp_size, slots_per_rank
    ) and exchange_plan_supported(
        ExchangePlanGeometry(
            num_members=dp_size,
            tp_size=tp_size,
            num_tokens=1,
            topk=topk,
            slots_per_rank=slots_per_rank,
            order_bits=ROUTE_ORDER_BITS,
        )
    )


def _validate_replica_spec(spec: RaggedA2AOpSpec) -> None:
    """Reject unsupported replica or replica-plan op specifications."""
    if spec.copies_per_rank < 0:
        msg = f"copies_per_rank must be non-negative, got {spec.copies_per_rank}"
        raise ValueError(msg)
    if spec.copies_per_rank > 0 and not spec.replicas:
        msg = "copies_per_rank > 0 requires replicas on the layer"
        raise ValueError(msg)
    if spec.replicas and not spec.scaled:
        msg = "Expert replicas require scaled experts"
        raise ValueError(msg)
    if spec.balanced and not spec.replicas:
        msg = "replica_plan needs replicas on the layer"
        raise ValueError(msg)


def _operand_names(spec: RaggedA2AOpSpec) -> tuple[str, ...]:
    """Return the ordered Torch custom-op operand names for ``spec``."""
    names = ["x", "w1", "w2"]
    if spec.scaled:
        names.extend(("w1_scale", "w2_scale"))
    names.extend(("topk_weights", "topk_ids", "experts_start"))
    if spec.replicas:
        names.append("replica_table")
    if spec.balanced:
        names.append("replica_plan")
    if spec.shared:
        names.append("shared_output")
    return tuple(names)


def _build_jax_body(
    spec: RaggedA2AOpSpec,
    mesh: Mesh,
    config: RaggedA2AConfig,
) -> Callable[..., jax.Array]:
    """Create a ``pallas.jax_op`` callable with explicit ``jax.Array`` signature."""
    arg_names = _operand_names(spec)

    def _body(*operands: jax.Array) -> jax.Array:
        """Unpack flat custom-op operands and invoke ``ragged_a2a_moe``."""
        by_name = dict(zip(arg_names, operands, strict=True))
        inputs = RaggedA2AInputs(
            hidden_states=by_name["x"],
            topk_weights=by_name["topk_weights"],
            topk_ids=by_name["topk_ids"],
            experts_start=by_name["experts_start"],
            shared=by_name.get("shared_output"),
            replicas=by_name.get("replica_table"),
            replica_plan=by_name.get("replica_plan"),
        )
        weights = RaggedA2AWeights(
            w1=by_name["w1"],
            w2=by_name["w2"],
            w1_scale=by_name.get("w1_scale"),
            w2_scale=by_name.get("w2_scale"),
        )
        return ragged_a2a_moe(inputs, weights, mesh=mesh, config=config)

    params = [
        inspect.Parameter(
            name,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            annotation=jax.Array,
        )
        for name in arg_names
    ]
    setattr(
        _body,
        _SIGNATURE_ATTR,
        inspect.Signature(params, return_annotation=jax.Array),
    )
    return _body


def _log_capacity(
    mesh: Mesh,
    config: RaggedA2AConfig,
    step_routed_rows: int,
) -> None:
    """Log decode-step capacity sizing at op build time (outside any trace)."""
    cfg = get_current_vllm_config_or_none()
    if cfg is None or cfg.model_config is None:
        return
    num_experts = int(cfg.model_config.get_num_experts())
    dp_size = int(mesh.shape[DP_AXIS])
    tp_size = int(mesh.shape[TP_AXIS])
    if num_experts <= 0 or not step_routed_rows:
        return
    ep_size = dp_size * tp_size
    if num_experts % ep_size != 0:
        return
    decode_tokens = step_routed_rows // (dp_size * config.topk)
    if decode_tokens <= 0:
        return
    mesh_dims = RaggedA2AMesh(
        dp_size=dp_size,
        tp_size=tp_size,
        local_num_experts=(num_experts // ep_size) + config.copies_per_rank,
    )
    rows, routes = exchange_capacity(mesh_dims, decode_tokens, config)
    if rows >= dp_size * decode_tokens:
        logger.info(
            "Ragged A2A MoE capacity x%g | decode step: full-size exchange "
            "(capacity %d rows >= %d group tokens)",
            config.capacity_factor,
            rows,
            dp_size * decode_tokens,
        )
        return
    logger.info(
        "Ragged A2A MoE capacity x%g (routes x%g) | decode step: %d of %d rows, "
        "%d of %d routes per rank",
        config.capacity_factor,
        config.route_factor or config.capacity_factor,
        rows,
        dp_size * decode_tokens,
        routes,
        step_routed_rows,
    )


def _op_qualname(spec: RaggedA2AOpSpec) -> str:
    """Return a unique, monotonic custom-op name tagged with a short spec hash."""
    digest = hashlib.sha256(repr(spec).encode()).hexdigest()[:8]
    return f"pallas::ragged_a2a_moe_{next(_NEXT_OP_ID)}_{digest}"


def _routed_rows_per_decode_step(topk: int) -> int:
    """Resolve decode-step routed rows lazily so CPU imports avoid ``torch.tpu``."""
    fused_moe_mod = importlib.import_module("vllm_torchtpu.layers.adapter.fused_moe")
    return int(fused_moe_mod.routed_rows_per_decode_step(topk))


def _get_op(
    spec: RaggedA2AOpSpec,
    mesh: Mesh | None = None,
) -> Callable[..., torch.Tensor]:
    """Return the cached ``torch_tpu`` Pallas op for ``spec``, building if absent."""
    _validate_replica_spec(spec)
    if mesh is None:
        mesh = get_dp_tp_mesh()
        spec = dataclasses.replace(
            spec,
            dp_size=int(mesh.shape[DP_AXIS]),
            tp_size=int(mesh.shape[TP_AXIS]),
            device_ids=ep_device_ids(),
        )
    cached = _OPS.get(spec)
    if cached is not None:
        return cached
    step_routed_rows = _routed_rows_per_decode_step(spec.topk)
    cap_factor, route_factor = capacity_factors(
        int(mesh.shape[DP_AXIS]),
        placed=spec.placed,
    )
    # Padded tokens arrive unrouted (drop_padded_routes sets ID -1, weight 0),
    # so the kernel keeps skip_padded_tokens=False.
    config = RaggedA2AConfig(
        topk=spec.topk,
        activation=spec.activation,
        use_sparse_core=spec.use_sparse_core,
        onehot_moe_permute_threshold=spec.onehot_moe_permute_threshold,
        rhs_quant_dtype=spec.rhs_quant_dtype,
        skip_padded_tokens=False,
        capacity_factor=cap_factor,
        route_factor=route_factor,
        capacity_row_tile=A2A_ROW_TILE,
        owner_combine=True,
        copies_per_rank=spec.copies_per_rank,
        owner_output_mode_enabled=spec.owner_output_mode_enabled,
    )
    body = _build_jax_body(spec, mesh, config)
    num_inputs = len(_operand_names(spec))
    part_spec = PartitionSpec(DP_AXIS, TP_AXIS)
    # torch_tpu runtime consumes PartitionSpec tuples while its stub annotates
    # tuple[tuple[str, ...], ...]; cast bridges the stub without runtime change.
    in_specs = cast("tuple[tuple[str, ...], ...]", (part_spec,) * num_inputs)
    out_specs = cast("tuple[tuple[str, ...], ...]", (part_spec,))
    pallas_api = cast("Any", torch).tpu.pallas
    op = pallas_api.jax_op(
        _op_qualname(spec),
        body,
        mesh=mesh,
        input_partition_specs=in_specs,
        output_partition_specs=out_specs,
    )
    op.register_fake(lambda x, *_args, **_kwargs: torch.empty_like(x))
    _OPS[spec] = op
    logger.info_once(
        "Ragged A2A MoE armed | topk=%d activation=%s dp=%d tp=%d | "
        "use_sparse_core=%s onehot_threshold=%d step_routed_rows=%d | "
        "shared=%s replicas=%s balanced=%s copies_per_rank=%d",
        spec.topk,
        spec.activation,
        mesh.shape[DP_AXIS],
        mesh.shape[TP_AXIS],
        spec.use_sparse_core,
        spec.onehot_moe_permute_threshold,
        step_routed_rows,
        spec.shared,
        spec.replicas,
        spec.balanced,
        spec.copies_per_rank,
    )
    _log_capacity(mesh, config, step_routed_rows)
    return op


def _build_layer_op_spec(
    topk: int,
    activation: str,
    *,
    scaled: bool = True,
    placed: bool = False,
    has_shared_experts: bool = False,
) -> RaggedA2AOpSpec:
    """Freeze runtime knobs into a cache-keyed ``RaggedA2AOpSpec`` at weight load."""
    step_routed_rows = _routed_rows_per_decode_step(topk)
    return RaggedA2AOpSpec(
        topk=topk,
        activation=activation,
        use_sparse_core=bool(envs.USE_MOE_SPARSE_CORE),
        onehot_moe_permute_threshold=resolve_onehot_permute_threshold(step_routed_rows),
        owner_output_mode_enabled=resolve_owner_output_mode(),
        skip_padded_tokens=ragged_a2a_skip_padded_tokens(),
        scaled=scaled,
        placed=placed,
        shared=has_shared_experts,
    )


def resolve_prebuild_spec(
    spec: RaggedA2AOpSpec,
    *,
    has_shared_experts: bool = False,
) -> RaggedA2AOpSpec:
    """Return the validated ``RaggedA2AOpSpec`` variant compiled for a layer."""
    resolved = dataclasses.replace(spec, shared=has_shared_experts)
    _validate_replica_spec(resolved)
    return resolved


def prebuild_ragged_a2a_moe(
    spec: RaggedA2AOpSpec,
    *,
    has_shared_experts: bool = False,
) -> RaggedA2AOpSpec:
    """Build the mesh and custom op for ``spec`` at weight load, outside forward."""
    resolved = resolve_prebuild_spec(spec, has_shared_experts=has_shared_experts)
    mesh = get_dp_tp_mesh()
    built_spec = dataclasses.replace(
        resolved,
        dp_size=int(mesh.shape[DP_AXIS]),
        tp_size=int(mesh.shape[TP_AXIS]),
        device_ids=ep_device_ids(),
    )
    _get_op(built_spec, mesh=mesh)
    return built_spec


def build_ragged_a2a_call(
    owner: object,
    layer: torch.nn.Module,
    step: RaggedA2ALayerInput,
) -> tuple[RaggedA2ABatch, RaggedA2AWeightTensors, RaggedA2AOpSpec]:
    """Assemble validated ``RaggedA2A*`` inputs and the arm-time ``RaggedA2AOpSpec``."""
    layer_any: Any = layer
    stored_spec = _stored_op_spec(owner)
    if stored_spec is None:
        msg = "Ragged A2A layer was invoked before arming an op spec"
        raise RuntimeError(msg)
    if step.activation != stored_spec.activation:
        msg = (
            f"Ragged A2A activation mismatch: step={step.activation!r}, "
            f"armed={stored_spec.activation!r}"
        )
        raise ValueError(msg)
    if step.scaled != stored_spec.scaled:
        msg = (
            f"Ragged A2A scaled mismatch: step={step.scaled}, "
            f"armed={stored_spec.scaled}"
        )
        raise ValueError(msg)
    shared_output = active_owner_shared_output(layer)
    if (shared_output is not None) != stored_spec.shared:
        msg = (
            f"Ragged A2A shared_output mismatch: step has_shared="
            f"{shared_output is not None}, armed shared={stored_spec.shared}"
        )
        raise ValueError(msg)
    batch = RaggedA2ABatch(
        hidden_states=step.hidden_states,
        topk_weights=step.topk_weights,
        topk_ids=step.topk_ids,
        experts_start=layer.get_buffer(EXPERTS_START_ATTR),
        shared_output=shared_output,
        replicas=(
            layer.get_buffer(EXPERT_REPLICAS_ATTR) if stored_spec.replicas else None
        ),
        replica_plan=(
            layer.get_buffer(EXPERT_REPLICA_PLAN_ATTR) if stored_spec.balanced else None
        ),
    )
    weights = RaggedA2AWeightTensors(
        w1=layer_any.w13_weight,
        w2=layer_any.w2_weight,
        w1_scale=layer_any.w13_weight_scale if step.scaled else None,
        w2_scale=layer_any.w2_weight_scale if step.scaled else None,
    )
    return batch, weights, stored_spec


def run_ragged_a2a_layer(
    owner: object,
    layer: torch.nn.Module,
    step: RaggedA2ALayerInput,
) -> torch.Tensor:
    """Execute the armed Ragged A2A MoE op for ``layer`` and return local outputs."""
    batch, weights, stored_spec = build_ragged_a2a_call(owner, layer, step)
    return ragged_a2a_fused_moe_gmm(batch, weights, stored_spec)


def _validate_call_tensors(
    batch: RaggedA2ABatch,
    weights: RaggedA2AWeightTensors,
    spec: RaggedA2AOpSpec,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """Validate runtime tensors against ``spec`` and return start and scales."""
    if batch.experts_start is None:
        msg = "TPU_MOE_RAGGED_A2A needs expert parallelism"
        raise NotImplementedError(msg)
    if (weights.w1_scale is None) != (weights.w2_scale is None):
        msg = "TPU_MOE_RAGGED_A2A needs both expert scales or neither"
        raise ValueError(msg)
    if batch.replica_plan is not None and batch.replicas is None:
        msg = "replica_plan needs replicas on the layer"
        raise ValueError(msg)
    if spec.copies_per_rank < 0:
        msg = f"copies_per_rank must be non-negative, got {spec.copies_per_rank}"
        raise ValueError(msg)
    if spec.copies_per_rank > 0 and batch.replicas is None:
        msg = "copies_per_rank > 0 requires replicas on the layer"
        raise ValueError(msg)
    scales: tuple[torch.Tensor, ...] = (
        (weights.w1_scale, weights.w2_scale)
        if weights.w1_scale is not None and weights.w2_scale is not None
        else ()
    )
    spec_checks = (
        ("scaled", bool(scales), spec.scaled),
        ("replicas", batch.replicas is not None, spec.replicas),
        ("replica_plan", batch.replica_plan is not None, spec.balanced),
        ("shared_output", batch.shared_output is not None, spec.shared),
    )
    for field, actual, armed in spec_checks:
        if actual != armed:
            msg = f"Ragged A2A {field} mismatch: step={actual}, armed={armed}"
            raise ValueError(msg)
    if (
        batch.shared_output is not None
        and batch.shared_output.dtype != batch.hidden_states.dtype
    ):
        msg = (
            f"Ragged A2A shared_output dtype mismatch: "
            f"shared={batch.shared_output.dtype}, "
            f"hidden_states={batch.hidden_states.dtype}"
        )
        raise ValueError(msg)
    return batch.experts_start, scales


def ragged_a2a_fused_moe_gmm(
    batch: RaggedA2ABatch,
    weights: RaggedA2AWeightTensors,
    spec: RaggedA2AOpSpec,
) -> torch.Tensor:
    """Execute the prebuilt Ragged A2A MoE op for ``spec`` on local tokens."""
    experts_start, scales = _validate_call_tensors(batch, weights, spec)
    op = _OPS.get(spec)
    if op is None:
        msg = f"Ragged A2A op was not prebuilt for spec={spec!r}"
        raise RuntimeError(msg)
    operands: list[torch.Tensor] = [
        batch.hidden_states,
        weights.w1,
        weights.w2,
        *scales,
    ]
    operands.extend(
        (
            batch.topk_weights,
            batch.topk_ids.to(torch.int32),
            experts_start.reshape(1),
        )
    )
    if batch.replicas is not None:
        operands.append(batch.replicas)
    if batch.replica_plan is not None:
        operands.append(batch.replica_plan)
    if batch.shared_output is not None:
        operands.append(batch.shared_output)
    out: torch.Tensor = op(
        *(tensor.reshape(1, 1, *tensor.shape) for tensor in operands)
    )
    return out.reshape(batch.hidden_states.shape)
