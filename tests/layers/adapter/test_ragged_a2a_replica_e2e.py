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
"""TPU multi-chip E2E parity tests for multi-replica expert placement."""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pytest
import torch
import torch.distributed as dist
from torch._dynamo import utils as dynamo_utils
from vllm.config import (
    LoadConfig,
    ModelConfig,
    ParallelConfig,
    VllmConfig,
    get_current_vllm_config,
    set_current_vllm_config,
)
from vllm.distributed.parallel_state import (
    get_dp_group,
    get_ep_group,
    get_tp_group,
    initialize_model_parallel,
)
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.fused_moe.layer import FusedMoEFactory

from tests.distributed.tpu_test_utils import (
    launch_torchrun_workers,
    read_worker_results,
    run_in_isolated_process,
    run_torchrun_worker,
    torchrun_worker_env,
)
from vllm_torchtpu.kernels.megablox.exchange_plan import REPLICA_PLAN_SHAPE
from vllm_torchtpu.layers.adapter import (
    expert_placement,
    token_padding,
)
from vllm_torchtpu.layers.adapter import (
    ragged_a2a_moe as ragged_a2a_module,
)
from vllm_torchtpu.layers.adapter.quantization.nvfp4 import (
    VllmNvfp4Config,
    VllmNvfp4MoEMethod,
)
from vllm_torchtpu.layers.adapter.ragged_a2a_moe import (
    A2A_ROW_TILE,
    EXPERT_REPLICA_PLAN_ATTR,
    EXPERT_REPLICAS_ATTR,
    EXPERTS_START_ATTR,
    RAGGED_A2A_OP_SPEC_ATTR,
    RaggedA2AOpSpec,
    capacity_factors,
    ragged_a2a_supported,
)
from vllm_torchtpu.layers.core.ragged_a2a_moe import (
    RaggedA2AConfig,
    RaggedA2AMesh,
    exchange_capacity,
)

if TYPE_CHECKING:
    from vllm_torchtpu.layers.adapter.custom_ops.moe_runner import VllmMoERunner

_REPO_ROOT = Path(__file__).resolve().parents[3]
_E2E_WORLD_SIZE = 4
_E2E_NUM_EXPERTS = 16
_E2E_PER_RANK = _E2E_NUM_EXPERTS // _E2E_WORLD_SIZE
_E2E_COPIES_PER_RANK = 2
_E2E_SLOTS_PER_RANK = _E2E_PER_RANK + _E2E_COPIES_PER_RANK
_E2E_HIDDEN = 2048
_E2E_INTERMEDIATE = 512
_E2E_GROUP_SIZE = 16
# Block-256 meets the fused scatter MLP dequantization floor on both 128-column
# and 256-column TPU generations (2048 % 256 == 0, 512 % 256 == 0).
_E2E_REQUANT_BLOCK = "256"
_E2E_SEED = 20261204
_DUMMY_MODEL_SEED = 777
_E2E_LAYER_INDEX = 3
_E2E_UNLISTED_LAYER_INDEX = 4
_E2E_LAYER_PREFIX = f"model.layers.{_E2E_LAYER_INDEX}.ffn.experts"
_E2E_UNLISTED_LAYER_PREFIX = f"model.layers.{_E2E_UNLISTED_LAYER_INDEX}.ffn.experts"
_OPS_CACHE_ATTR = "_OPS"
_LAUNCH_TIMEOUT_SECONDS = 480
_NVFP4_SCALE_1 = 0.125
_NVFP4_SCALE_2 = 0.25
_BALANCED_EXPERT_BIAS = 2.5
_TOPK2_HOT_BIAS = 4.0
_OVERFLOW_EXPERT_BIAS = 20.0
_UNREPLICATED_PRIMARY_SLOT = 1  # Expert 0 in _PRIMARY_RANKS: zero copy slots.
_REPLICA_TABLE_ROWS = 3
_FP4_SIGN_FLIP_MASK = 0x88

# Non-identity primary permutation over 4 EP ranks x 4 primaries per rank.
_PRIMARY_RANKS: tuple[tuple[int, ...], ...] = (
    (15, 0, 10, 5),
    (1, 14, 6, 11),
    (12, 2, 7, 13),
    (3, 8, 9, 4),
)

# Multi-copy trailing slots: expert 15 has 3 copies, experts 1 and 12 have 2,
# and expert 3 has 1 copy, all on ranks distinct from each expert's primary.
# Expert 0 (primary slot 1) intentionally has zero copies for overflow testing.
_COPY_SLOTS: tuple[tuple[int, ...], ...] = (
    (1, 12),
    (15, 3),
    (15, 1),
    (15, 12),
)


@dataclasses.dataclass(frozen=True, slots=True)
class _ReplicaE2EScenario:
    """Topology and batch parameters for one multi-chip replica parity run."""

    dp_size: int
    tp_size: int
    topk: int
    num_tokens: int
    valid_tokens: int
    check_dummy: bool = False


@dataclasses.dataclass(frozen=True, slots=True)
class _RunnerBuildSpec:
    """Parameters for constructing one placed or unplaced NVFP4 runner."""

    placement_path: Path | None
    gate_weight: torch.Tensor
    topk: int
    shared_weight: torch.Tensor | None
    layer_prefix: str = _E2E_LAYER_PREFIX
    reset_cache: bool = True


@dataclasses.dataclass(frozen=True, slots=True)
class _MixedModelInputs:
    """Shared tensors and scenario for 2-layer placed/unlisted isolation checks."""

    checkpoint: dict[str, torch.Tensor]
    gate_weight: torch.Tensor
    shared_weight: torch.Tensor
    step_hidden: torch.Tensor
    step_bias: torch.Tensor
    perm_output: torch.Tensor
    scenario: _ReplicaE2EScenario


class _SharedLinearPartial(torch.nn.Module):
    """Minimal TP-partial shared-expert projection for owner-combine E2E parity."""

    def __init__(self, weight: torch.Tensor) -> None:
        """Initialize the shared projection with a fixed TP-sharded weight."""
        super().__init__()
        self.register_buffer("weight", weight)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Project ``hidden_states`` to a TP-partial shared-expert output."""
        return hidden_states @ self.weight


def _write_placement_files(work_dir: Path) -> tuple[Path, Path]:
    """Write matching permutation-only and multi-replica JSON files plus dummy config.

    Args:
        work_dir: Directory where JSON placement files and model config are written.

    Returns:
        Tuple ``(permutation_path, replica_path)``.
    """
    layer_key = str(_E2E_LAYER_INDEX)
    perm_table = {
        "experts": _E2E_NUM_EXPERTS,
        "shards": _E2E_WORLD_SIZE,
        "layers": {layer_key: [list(prim) for prim in _PRIMARY_RANKS]},
    }
    replica_table = {
        "experts": _E2E_NUM_EXPERTS,
        "shards": _E2E_WORLD_SIZE,
        "copies_per_rank": _E2E_COPIES_PER_RANK,
        "layers": {
            layer_key: [
                [*prim, *copies]
                for prim, copies in zip(_PRIMARY_RANKS, _COPY_SLOTS, strict=True)
            ]
        },
    }
    perm_path = work_dir / "placement_perm.json"
    replica_path = work_dir / "placement_replicas.json"
    perm_path.write_text(json.dumps(perm_table), encoding="utf-8")
    replica_path.write_text(json.dumps(replica_table), encoding="utf-8")

    dummy_model_dir = work_dir / "dummy_model"
    dummy_model_dir.mkdir(exist_ok=True)
    (dummy_model_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen2MoeForCausalLM"],
                "model_type": "qwen2_moe",
                "hidden_size": _E2E_HIDDEN,
                "intermediate_size": _E2E_INTERMEDIATE,
                "moe_intermediate_size": _E2E_INTERMEDIATE,
                "shared_expert_intermediate_size": _E2E_INTERMEDIATE,
                "num_experts": _E2E_NUM_EXPERTS,
                "num_experts_per_tok": 2,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "num_hidden_layers": 6,
                "vocab_size": 32000,
                "torch_dtype": "bfloat16",
            }
        ),
        encoding="utf-8",
    )
    return perm_path, replica_path


def _build_nvfp4_checkpoint_tensors(
    generator: torch.Generator,
) -> dict[str, torch.Tensor]:
    """Generate deterministic packed global NVFP4 expert weights and scales.

    Args:
        generator: Deterministic CPU PRNG shared across worker ranks.

    Returns:
        Mapping from MoE parameter name to global ``[E, ...]`` CPU tensor.
    """
    w13_packed = torch.randint(
        0,
        256,
        (_E2E_NUM_EXPERTS, 2 * _E2E_INTERMEDIATE, _E2E_HIDDEN // 2),
        dtype=torch.uint8,
        generator=generator,
    )
    w13_packed.bitwise_and_(0x88).bitwise_or_(0x11)
    w2_packed = torch.randint(
        0,
        256,
        (_E2E_NUM_EXPERTS, _E2E_HIDDEN, _E2E_INTERMEDIATE // 2),
        dtype=torch.uint8,
        generator=generator,
    )
    w2_packed.bitwise_and_(0x88).bitwise_or_(0x11)
    return {
        "w13_weight": w13_packed,
        "w2_weight": w2_packed,
        "w13_weight_scale": torch.full(
            (
                _E2E_NUM_EXPERTS,
                2 * _E2E_INTERMEDIATE,
                _E2E_HIDDEN // _E2E_GROUP_SIZE,
            ),
            _NVFP4_SCALE_1,
            dtype=torch.float8_e4m3fn,
        ),
        "w2_weight_scale": torch.full(
            (_E2E_NUM_EXPERTS, _E2E_HIDDEN, _E2E_INTERMEDIATE // _E2E_GROUP_SIZE),
            _NVFP4_SCALE_1,
            dtype=torch.float8_e4m3fn,
        ),
        "w13_weight_scale_2": torch.full(
            (_E2E_NUM_EXPERTS, 2), _NVFP4_SCALE_2, dtype=torch.float32
        ),
        "w2_weight_scale_2": torch.full(
            (_E2E_NUM_EXPERTS,), _NVFP4_SCALE_2, dtype=torch.float32
        ),
    }


def _copy_local_nvfp4_weights(
    runner: VllmMoERunner,
    checkpoint_tensors: dict[str, torch.Tensor],
    held_expert_ids: tuple[int, ...],
    *,
    perturb_copy_w2: bool = False,
) -> None:
    """Copy each local slot from its placed checkpoint expert ID onto ``runner``."""
    layer = runner.routed_experts
    indices = list(held_expert_ids)
    for name, global_tensor in checkpoint_tensors.items():
        param = layer.get_parameter(name)
        local_data = global_tensor[indices].clone()
        if perturb_copy_w2 and name == "w2_weight":
            local_data[_E2E_PER_RANK:].bitwise_xor_(_FP4_SIGN_FLIP_MASK)
        param.data.copy_(local_data.to(param.device))


def _populate_placed_nvfp4_weights(
    runner: VllmMoERunner,
    checkpoint_tensors: dict[str, torch.Tensor],
    held_expert_ids: tuple[int, ...],
    *,
    perturb_copy_w2: bool = False,
) -> None:
    """Load each local slot from its placed checkpoint expert ID and finalize.

    Args:
        runner: Real ``VllmMoERunner`` whose expert map matches ``held_expert_ids``.
        checkpoint_tensors: Global ``[E, ...]`` checkpoint expert tensors.
        held_expert_ids: Ordered checkpoint expert IDs held by this EP rank.
        perturb_copy_w2: When True, flip NVFP4 sign bits on copy slots of
            ``w2_weight`` while keeping primaries unchanged to prove copy slots
            serve routes on TPU.
    """
    _copy_local_nvfp4_weights(
        runner,
        checkpoint_tensors,
        held_expert_ids,
        perturb_copy_w2=perturb_copy_w2,
    )
    expert_placement.permute_routers(runner)
    expert_placement.check_routers_permuted()
    layer = runner.routed_experts
    layer.quant_method.process_weights_after_loading(layer)


def _build_placed_runner(
    spec: _RunnerBuildSpec,
) -> tuple[VllmMoERunner, expert_placement.Placement | None]:
    """Build a placed or unplaced NVFP4 ``VllmMoERunner`` from ``spec``.

    Args:
        spec: Placement path, gate/shared weights, top-k, and prefix options.

    Returns:
        Tuple ``(runner, parsed_placement)``.
    """
    if spec.placement_path is None:
        os.environ.pop("TPU_EXPERT_PLACEMENT", None)
        expert_placement.clear_cache()
        placement: expert_placement.Placement | None = None
    else:
        if spec.reset_cache:
            os.environ["TPU_EXPERT_PLACEMENT"] = str(spec.placement_path)
            expert_placement.clear_cache()
        placement = expert_placement.current()
        assert placement is not None
        if placement.copies_per_rank > 0:
            expert_placement.patch_copy_slot_hook()
    gate = torch.nn.Linear(
        _E2E_HIDDEN, _E2E_NUM_EXPERTS, bias=False, dtype=torch.float32
    )
    gate.weight.data.copy_(spec.gate_weight)
    gate.requires_grad_(requires_grad=False)
    shared = (
        _SharedLinearPartial(spec.shared_weight.clone())
        if spec.shared_weight is not None
        else None
    )
    quant_config = VllmNvfp4Config.from_config({"quant_algo": "NVFP4"})
    quant_config.set_configs(get_current_vllm_config())
    runner = FusedMoEFactory(
        gate=gate,
        shared_experts=shared,
        num_experts=_E2E_NUM_EXPERTS,
        top_k=spec.topk,
        hidden_size=_E2E_HIDDEN,
        intermediate_size=_E2E_INTERMEDIATE,
        params_dtype=torch.bfloat16,
        quant_config=quant_config,
        prefix=spec.layer_prefix,
    )
    return cast("VllmMoERunner", runner.to("tpu")), placement


def _run_compiled_steps(
    runner: VllmMoERunner,
    step_hidden: list[torch.Tensor],
    step_biases: list[torch.Tensor],
) -> tuple[list[torch.Tensor], int]:
    """Execute compiled MoE steps and return ``(outputs, compile_frames_delta)``.

    Args:
        runner: Prepared ``VllmMoERunner`` with renumbered gate weights.
        step_hidden: Per-step ``[S, H]`` bfloat16 hidden states on CPU.
        step_biases: Per-step ``[1, E]`` float32 primary-space logit biases on CPU.

    Returns:
        Tuple of per-step ``[S, H]`` bfloat16 outputs moved to CPU and the
        number of additional TorchDynamo frames compiled after step 0.
    """
    gate = runner.gate
    assert gate is not None
    runner.gate = None
    try:
        torch.compiler.reset()
        compiled = torch.compile(runner, backend="tpu", fullgraph=True, dynamic=False)
        outputs: list[torch.Tensor] = []
        frames_after_first = 0
        with torch.no_grad():
            for step_idx, (hidden_cpu, bias_cpu) in enumerate(
                zip(step_hidden, step_biases, strict=True)
            ):
                hidden_tpu = hidden_cpu.to("tpu")
                logits = gate(hidden_tpu.float()) + bias_cpu.to("tpu")
                with set_forward_context(
                    None, get_current_vllm_config(), num_tokens=hidden_cpu.shape[0]
                ):
                    result = compiled(hidden_tpu, logits)
                if step_idx == 0:
                    frames_after_first = int(dynamo_utils.counters["frames"]["total"])
                out = result[1] if isinstance(result, tuple) else result
                outputs.append(out.cpu())
        frames_delta = (
            int(dynamo_utils.counters["frames"]["total"]) - frames_after_first
        )
        return outputs, frames_delta
    finally:
        runner.gate = gate


def _assert_capacity_and_overflow_bounds(scenario: _ReplicaE2EScenario) -> None:
    """Assert by construction that capacity-fused routing and overflow are active."""
    cap_factor, route_factor = capacity_factors(scenario.dp_size, placed=True)
    cap_rows, _ = exchange_capacity(
        RaggedA2AMesh(
            dp_size=scenario.dp_size,
            tp_size=scenario.tp_size,
            local_num_experts=_E2E_SLOTS_PER_RANK,
        ),
        scenario.num_tokens,
        RaggedA2AConfig(
            topk=scenario.topk,
            activation="silu",
            use_sparse_core=True,
            onehot_moe_permute_threshold=0,
            capacity_factor=cap_factor,
            route_factor=route_factor,
            capacity_row_tile=A2A_ROW_TILE,
            owner_combine=True,
            copies_per_rank=_E2E_COPIES_PER_RANK,
        ),
    )
    group_tokens = scenario.dp_size * scenario.num_tokens
    group_valid = scenario.dp_size * scenario.valid_tokens
    assert cap_rows < group_tokens, (cap_rows, group_tokens)
    assert cap_rows < group_valid, (cap_rows, group_valid)


def _verify_dummy_copy_slot_seeding(
    work_dir: Path,
    gate_weight: torch.Tensor,
    scenario: _ReplicaE2EScenario,
) -> tuple[bool, bool]:
    """Verify ``load_format='dummy'`` seeds copy weights and scales identically.

    Args:
        work_dir: Shared directory holding placement JSON and dummy model config.
        gate_weight: Unpermuted ``[E, H]`` float32 router gate weight.
        scenario: Active parallel topology and top-k settings.

    Returns:
        Tuple ``(all_copy_slots_match, distinct_experts_differ)``.
    """
    replica_path = work_dir / "placement_replicas.json"
    model_cfg = ModelConfig(
        model=str(work_dir / "dummy_model"),
        dtype="bfloat16",
        max_model_len=1024,
        seed=_DUMMY_MODEL_SEED,
        skip_tokenizer_init=True,
    )
    dp_rank_cfg = int(get_dp_group().rank_in_group)
    dummy_cfg = VllmConfig(
        model_config=model_cfg,
        parallel_config=ParallelConfig(
            tensor_parallel_size=scenario.tp_size,
            data_parallel_size=scenario.dp_size,
            data_parallel_size_local=scenario.dp_size,
            data_parallel_rank=dp_rank_cfg,
            data_parallel_rank_local=dp_rank_cfg,
            enable_expert_parallel=True,
        ),
        load_config=LoadConfig(load_format="dummy"),
    )
    with set_current_vllm_config(dummy_cfg):
        runner, placement = _build_placed_runner(
            _RunnerBuildSpec(replica_path, gate_weight, scenario.topk, None)
        )
        assert placement is not None
        layer = runner.routed_experts
        expert_placement.permute_routers(runner)
        layer.quant_method.process_weights_after_loading(layer)

    tensors = {
        "w13_weight": layer.w13_weight.detach().cpu().view(torch.uint8),
        "w2_weight": layer.w2_weight.detach().cpu().view(torch.uint8),
        "w13_weight_scale": layer.w13_weight_scale.detach().cpu(),
        "w2_weight_scale": layer.w2_weight_scale.detach().cpu(),
    }
    group = get_ep_group()
    gathered: dict[str, list[torch.Tensor]] = {}
    for name, local_t in tensors.items():
        buf = [torch.empty_like(local_t) for _ in range(_E2E_WORLD_SIZE)]
        dist.all_gather(buf, local_t, group=group.cpu_group)
        gathered[name] = buf

    replicas = placement.replica_slots_array(_E2E_LAYER_INDEX)
    slots_per_rank = placement.slots_per_rank
    all_match = True
    for col in range(replicas.shape[1]):
        own_rank, own_local = divmod(int(replicas[0, col]), slots_per_rank)
        prim_rank, prim_local = divmod(int(replicas[1, col]), slots_per_rank)
        for name in tensors:
            if not torch.equal(
                gathered[name][own_rank][own_local],
                gathered[name][prim_rank][prim_local],
            ):
                all_match = False
    distinct_differ = not torch.equal(
        gathered["w13_weight"][0][0], gathered["w13_weight"][0][1]
    ) and not torch.equal(
        gathered["w13_weight_scale"][0][0], gathered["w13_weight_scale"][0][1]
    )
    return all_match, distinct_differ


def _build_e2e_step_inputs(
    generator: torch.Generator,
    dp_rank: int,
    scenario: _ReplicaE2EScenario,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Build deterministic multi-step hidden inputs and primary-space logit biases.

    Args:
        generator: Deterministic CPU PRNG shared across worker ranks.
        dp_rank: Calling worker's data-parallel rank.
        scenario: Active parallel topology, top-k, and token counts.

    Returns:
        Tuple ``(step_hidden, step_biases)`` covering balanced copy-slot routing,
        unbiased natural routing, and unreplicated-slot overflow fallback parity.
    """
    step_hidden: list[torch.Tensor] = []
    for _ in range(3):
        per_dp = [
            torch.randn((scenario.num_tokens, _E2E_HIDDEN), generator=generator).to(
                torch.bfloat16
            )
            for _ in range(scenario.dp_size)
        ]
        step_hidden.append(per_dp[dp_rank])

    balanced_bias = torch.zeros((1, _E2E_NUM_EXPERTS), dtype=torch.float32)
    if scenario.topk == 1:
        # Primary slots 4 and 12 hold replicated experts 1 and 3, exercising
        # non-overflow copy-slot balancing without exceeding row capacity.
        balanced_bias[0, 4] = _BALANCED_EXPERT_BIAS
        balanced_bias[0, 12] = _BALANCED_EXPERT_BIAS
    else:
        # Primary slot 0 holds expert 15 (replicated on all 4 ranks); topk>=2
        # varies per-token sums so exchange_plan balances across all 4 ranks.
        balanced_bias[0, 0] = _TOPK2_HOT_BIAS

    overflow_bias = torch.zeros((1, _E2E_NUM_EXPERTS), dtype=torch.float32)
    # Primary slot 1 holds unreplicated expert 0 (zero copy slots), forcing
    # group_valid > cap_rows overflow on both permutation and replica runners.
    overflow_bias[0, _UNREPLICATED_PRIMARY_SLOT] = _OVERFLOW_EXPERT_BIAS
    step_biases = [
        balanced_bias,
        torch.zeros_like(balanced_bias),
        overflow_bias,
    ]
    return step_hidden, step_biases


def _count_bf16_mismatches(
    got: torch.Tensor, want: torch.Tensor, valid_tokens: int
) -> int:
    """Count exact bfloat16 bit mismatches across valid rows."""
    diff = got[:valid_tokens].view(torch.uint16) != want[:valid_tokens].view(
        torch.uint16
    )
    return int(diff.sum().item())


def _make_vllm_config(scenario: _ReplicaE2EScenario, dp_rank: int) -> VllmConfig:
    """Create a fresh ``VllmConfig`` with an isolated forward-context registry."""
    return VllmConfig(
        parallel_config=ParallelConfig(
            tensor_parallel_size=scenario.tp_size,
            data_parallel_size=scenario.dp_size,
            data_parallel_size_local=scenario.dp_size,
            data_parallel_rank=dp_rank,
            data_parallel_rank_local=dp_rank,
            enable_expert_parallel=True,
        ),
    )


def _verify_block16_copy_slot_refusal(
    replica_path: Path,
    gate_weight: torch.Tensor,
    scenario: _ReplicaE2EScenario,
    dp_rank: int,
) -> bool:
    """Verify NVFP4 block-16 (unset ``MOE_REQUANTIZE_BLOCK_SIZE``) fails closed."""
    prev_block = os.environ.pop("MOE_REQUANTIZE_BLOCK_SIZE", None)
    try:
        with set_current_vllm_config(_make_vllm_config(scenario, dp_rank)):
            try:
                _build_placed_runner(
                    _RunnerBuildSpec(replica_path, gate_weight, scenario.topk, None)
                )
            except ValueError as err:
                return "MOE_REQUANTIZE_BLOCK_SIZE" in str(err)
            return False
    finally:
        if prev_block is not None:
            os.environ["MOE_REQUANTIZE_BLOCK_SIZE"] = prev_block
        expert_placement.clear_cache()


def _verify_mixed_placed_unlisted_model(
    rank: int,
    dp_rank: int,
    replica_path: Path,
    mixed: _MixedModelInputs,
) -> dict[str, Any]:
    """Verify a 2-layer model (layer 3 placed + layer 4 unlisted) stays isolated."""
    linear_ids = tuple(range(rank * _E2E_PER_RANK, (rank + 1) * _E2E_PER_RANK))
    topk = mixed.scenario.topk

    with set_current_vllm_config(_make_vllm_config(mixed.scenario, dp_rank)):
        unplaced_ref, _ = _build_placed_runner(
            _RunnerBuildSpec(
                None,
                mixed.gate_weight,
                topk,
                mixed.shared_weight,
                layer_prefix=_E2E_UNLISTED_LAYER_PREFIX,
            )
        )
        _copy_local_nvfp4_weights(unplaced_ref, mixed.checkpoint, linear_ids)
        unplaced_ref.routed_experts.quant_method.process_weights_after_loading(
            unplaced_ref.routed_experts
        )
        unplaced_ref_out, _ = _run_compiled_steps(
            unplaced_ref, [mixed.step_hidden], [mixed.step_bias]
        )

    with set_current_vllm_config(_make_vllm_config(mixed.scenario, dp_rank)):
        placed_runner, placement = _build_placed_runner(
            _RunnerBuildSpec(
                replica_path,
                mixed.gate_weight,
                topk,
                mixed.shared_weight,
                layer_prefix=_E2E_LAYER_PREFIX,
                reset_cache=True,
            )
        )
        assert placement is not None
        unlisted_runner, _ = _build_placed_runner(
            _RunnerBuildSpec(
                replica_path,
                mixed.gate_weight,
                topk,
                mixed.shared_weight,
                layer_prefix=_E2E_UNLISTED_LAYER_PREFIX,
                reset_cache=False,
            )
        )
        rep_ranks = placement.ranks(_E2E_LAYER_INDEX)
        assert rep_ranks is not None
        _copy_local_nvfp4_weights(placed_runner, mixed.checkpoint, rep_ranks[rank])
        _copy_local_nvfp4_weights(unlisted_runner, mixed.checkpoint, linear_ids)
        expert_placement.permute_routers(
            torch.nn.ModuleList([placed_runner, unlisted_runner])
        )
        expert_placement.check_routers_permuted()
        placed_layer = placed_runner.routed_experts
        unlisted_layer = unlisted_runner.routed_experts
        placed_layer.quant_method.process_weights_after_loading(placed_layer)
        unlisted_layer.quant_method.process_weights_after_loading(unlisted_layer)

        placed_spec = cast(
            "RaggedA2AOpSpec | None",
            placed_layer.quant_method.__dict__.get(RAGGED_A2A_OP_SPEC_ATTR),
        )
        unlisted_spec = cast(
            "RaggedA2AOpSpec | None",
            unlisted_layer.quant_method.__dict__.get(RAGGED_A2A_OP_SPEC_ATTR),
        )
        assert placed_spec is not None
        assert unlisted_spec is not None
        ops_cache = cast(
            "dict[RaggedA2AOpSpec, object]",
            ragged_a2a_module.__dict__[_OPS_CACHE_ATTR],
        )
        placed_start = placed_layer.get_buffer(EXPERTS_START_ATTR)
        unlisted_start = unlisted_layer.get_buffer(EXPERTS_START_ATTR)
        placed_out, _ = _run_compiled_steps(
            placed_runner, [mixed.step_hidden], [mixed.step_bias]
        )
        unlisted_out, _ = _run_compiled_steps(
            unlisted_runner, [mixed.step_hidden], [mixed.step_bias]
        )
    unlisted_gate = unlisted_runner.gate
    assert unlisted_gate is not None
    return {
        "mixed_placed_armed": ragged_a2a_supported(placed_layer.quant_method),
        "mixed_unlisted_armed": ragged_a2a_supported(unlisted_layer.quant_method),
        "mixed_placed_flag": placed_spec.placed,
        "mixed_unlisted_flag": unlisted_spec.placed,
        "mixed_placed_copies": placed_spec.copies_per_rank,
        "mixed_unlisted_copies": unlisted_spec.copies_per_rank,
        "mixed_placed_start": (
            int(placed_start.item()) if placed_start is not None else -1
        ),
        "mixed_unlisted_start": (
            int(unlisted_start.item()) if unlisted_start is not None else -1
        ),
        "mixed_distinct_ops": (
            placed_spec in ops_cache
            and unlisted_spec in ops_cache
            and placed_spec != unlisted_spec
        ),
        "mixed_unlisted_gate_unchanged": torch.equal(
            unlisted_gate.weight.detach().cpu(), mixed.gate_weight
        ),
        "mixed_placed_bit_mismatches": _count_bf16_mismatches(
            placed_out[0], mixed.perm_output, mixed.scenario.valid_tokens
        ),
        "mixed_unlisted_bit_mismatches": _count_bf16_mismatches(
            unlisted_out[0], unplaced_ref_out[0], mixed.scenario.valid_tokens
        ),
    }


def _collect_parity_metrics(
    runners: tuple[VllmMoERunner, VllmMoERunner],
    outputs: tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor],
    valid_tokens: int,
    dummy_checks: tuple[bool, bool],
    extra_checks: dict[str, Any],
) -> dict[str, Any]:
    """Assemble worker result dictionary from compiled outputs and layer state."""
    perm_runner, rep_runner = runners
    perm_outputs, rep_outputs, pert_output = outputs
    dummy_match, dummy_distinct = dummy_checks
    perm_layer = perm_runner.routed_experts
    rep_layer = rep_runner.routed_experts
    perm_method = perm_layer.quant_method
    rep_method = rep_layer.quant_method
    assert isinstance(perm_method, VllmNvfp4MoEMethod)
    assert isinstance(rep_method, VllmNvfp4MoEMethod)
    perm_spec = cast(
        "RaggedA2AOpSpec | None",
        perm_method.__dict__.get(RAGGED_A2A_OP_SPEC_ATTR),
    )
    rep_spec = cast(
        "RaggedA2AOpSpec | None",
        rep_method.__dict__.get(RAGGED_A2A_OP_SPEC_ATTR),
    )
    assert perm_spec is not None
    assert rep_spec is not None

    rep_replicas = rep_layer.get_buffer(EXPERT_REPLICAS_ATTR)
    rep_plan = rep_layer.get_buffer(EXPERT_REPLICA_PLAN_ATTR)
    rep_start = rep_layer.get_buffer(EXPERTS_START_ATTR)
    perm_start = perm_layer.get_buffer(EXPERTS_START_ATTR)
    return {
        "perm_armed": ragged_a2a_supported(perm_method),
        "rep_armed": ragged_a2a_supported(rep_method),
        "perm_slots": int(perm_layer.w13_weight.shape[0]),
        "rep_slots": int(rep_layer.w13_weight.shape[0]),
        "perm_copies": perm_spec.copies_per_rank,
        "rep_copies": rep_spec.copies_per_rank,
        "rep_shared": rep_spec.shared,
        "rep_balanced": rep_spec.balanced,
        "perm_experts_start": int(perm_start.item()) if perm_start is not None else -1,
        "rep_experts_start": int(rep_start.item()) if rep_start is not None else -1,
        "rep_table_shape": list(rep_replicas.shape) if rep_replicas is not None else [],
        "rep_plan_shape": list(rep_plan.shape) if rep_plan is not None else [],
        "bit_mismatches": [
            _count_bf16_mismatches(got, want, valid_tokens)
            for got, want in zip(rep_outputs, perm_outputs, strict=True)
        ],
        "perturbed_mismatches": _count_bf16_mismatches(
            pert_output, rep_outputs[0], valid_tokens
        ),
        "max_abs": [
            float(want[:valid_tokens].float().abs().max().item())
            for want in perm_outputs
        ],
        "dummy_copy_slots_match": dummy_match,
        "dummy_distinct_experts": dummy_distinct,
        **extra_checks,
    }


def _run_replica_parity_worker(
    rank: int, work_dir: Path, scenario: _ReplicaE2EScenario
) -> dict[str, Any]:
    """Compare multi-replica vs permutation-only NVFP4 placement on TPU.

    Args:
        rank: Calling worker's global EP rank.
        work_dir: Shared directory holding placement JSON files and model config.
        scenario: Parallelism, top-k, and token-count configuration.

    Returns:
        Dictionary of armed state, op spec fields, bitwise diffs, perturbation
        diffs proving copy-slot execution, and dummy/mixed/block-16 checks.
    """
    os.environ["TPU_MOE_RAGGED_A2A"] = "1"
    os.environ["TPU_MOE_SKIP_PADDED_TOKENS"] = "1"
    os.environ["MOE_REQUANTIZE_BLOCK_SIZE"] = _E2E_REQUANT_BLOCK
    _assert_capacity_and_overflow_bounds(scenario)

    perm_path = work_dir / "placement_perm.json"
    replica_path = work_dir / "placement_replicas.json"
    dp_rank_cfg = rank // scenario.tp_size
    with set_current_vllm_config(_make_vllm_config(scenario, dp_rank_cfg)):
        initialize_model_parallel(
            tensor_model_parallel_size=scenario.tp_size,
            pipeline_model_parallel_size=1,
        )
        dp_rank = int(get_dp_group().rank_in_group)
        tp_rank = int(get_tp_group().rank_in_group)
        padding_state = token_padding.TokenPaddingState.create(
            scenario.num_tokens, "tpu"
        )
        padding_state.update(scenario.valid_tokens, scenario.num_tokens)
        token_padding.set_padding_state(padding_state)
        try:
            gen = torch.Generator().manual_seed(_E2E_SEED)
            checkpoint = _build_nvfp4_checkpoint_tensors(gen)
            gate_weight = (
                torch.randn((_E2E_NUM_EXPERTS, _E2E_HIDDEN), generator=gen) * 0.05
            )
            shared_weights = [
                (torch.randn((_E2E_HIDDEN, _E2E_HIDDEN), generator=gen) * 0.05).to(
                    torch.bfloat16
                )
                for _ in range(scenario.tp_size)
            ]
            step_hidden, step_biases = _build_e2e_step_inputs(gen, dp_rank, scenario)

            with set_current_vllm_config(_make_vllm_config(scenario, dp_rank)):
                perm_runner, perm_placement = _build_placed_runner(
                    _RunnerBuildSpec(
                        perm_path, gate_weight, scenario.topk, shared_weights[tp_rank]
                    )
                )
                assert perm_placement is not None
                perm_ranks = perm_placement.ranks(_E2E_LAYER_INDEX)
                assert perm_ranks is not None
                _populate_placed_nvfp4_weights(
                    perm_runner, checkpoint, perm_ranks[rank]
                )
                perm_outputs, perm_frames_delta = _run_compiled_steps(
                    perm_runner, step_hidden, step_biases
                )

            with set_current_vllm_config(_make_vllm_config(scenario, dp_rank)):
                rep_runner, rep_placement = _build_placed_runner(
                    _RunnerBuildSpec(
                        replica_path,
                        gate_weight,
                        scenario.topk,
                        shared_weights[tp_rank],
                    )
                )
                assert rep_placement is not None
                rep_ranks = rep_placement.ranks(_E2E_LAYER_INDEX)
                assert rep_ranks is not None
                _populate_placed_nvfp4_weights(rep_runner, checkpoint, rep_ranks[rank])
                rep_outputs, rep_frames_delta = _run_compiled_steps(
                    rep_runner, step_hidden, step_biases
                )

            # Perturbation arm: flip only copy-slot w2 sign bits to prove copy
            # slots actively serve routes on the balanced step.
            with set_current_vllm_config(_make_vllm_config(scenario, dp_rank)):
                pert_runner, _ = _build_placed_runner(
                    _RunnerBuildSpec(
                        replica_path,
                        gate_weight,
                        scenario.topk,
                        shared_weights[tp_rank],
                    )
                )
                _populate_placed_nvfp4_weights(
                    pert_runner, checkpoint, rep_ranks[rank], perturb_copy_w2=True
                )
                pert_outputs, _ = _run_compiled_steps(
                    pert_runner, [step_hidden[0]], [step_biases[0]]
                )
            extra_checks: dict[str, Any] = {
                "perm_compile_frames_delta": perm_frames_delta,
                "rep_compile_frames_delta": rep_frames_delta,
            }
            if scenario.check_dummy:
                extra_checks["block16_refused"] = _verify_block16_copy_slot_refusal(
                    replica_path, gate_weight, scenario, dp_rank
                )
                extra_checks.update(
                    _verify_mixed_placed_unlisted_model(
                        rank,
                        dp_rank,
                        replica_path,
                        _MixedModelInputs(
                            checkpoint=checkpoint,
                            gate_weight=gate_weight,
                            shared_weight=shared_weights[tp_rank],
                            step_hidden=step_hidden[0],
                            step_bias=step_biases[0],
                            perm_output=perm_outputs[0],
                            scenario=scenario,
                        ),
                    )
                )
            dummy_checks = (
                _verify_dummy_copy_slot_seeding(work_dir, gate_weight, scenario)
                if scenario.check_dummy
                else (True, True)
            )
            return _collect_parity_metrics(
                (perm_runner, rep_runner),
                (perm_outputs, rep_outputs, pert_outputs[0]),
                scenario.valid_tokens,
                dummy_checks,
                extra_checks,
            )
        finally:
            token_padding.set_padding_state(None)


def _assert_mixed_and_block16_worker_checks(rank: int, check: dict[str, Any]) -> None:
    """Assert block-16 refusal and mixed 2-layer isolation metrics on ``rank``."""
    assert check["block16_refused"] is True, (rank, check)
    assert check["mixed_placed_armed"] is True, (rank, check)
    assert check["mixed_unlisted_armed"] is True, (rank, check)
    assert check["mixed_placed_flag"] is True, (rank, check)
    assert check["mixed_unlisted_flag"] is False, (rank, check)
    assert check["mixed_placed_copies"] == _E2E_COPIES_PER_RANK, (rank, check)
    assert check["mixed_unlisted_copies"] == 0, (rank, check)
    assert check["mixed_placed_start"] == rank * _E2E_SLOTS_PER_RANK, (rank, check)
    assert check["mixed_unlisted_start"] == rank * _E2E_PER_RANK, (rank, check)
    assert check["mixed_distinct_ops"] is True, (rank, check)
    assert check["mixed_unlisted_gate_unchanged"] is True, (rank, check)
    assert check["mixed_placed_bit_mismatches"] == 0, (rank, check)
    assert check["mixed_unlisted_bit_mismatches"] == 0, (rank, check)


def _run_e2e_scenario_in_child(
    tmp_path: Path, name: str, scenario: _ReplicaE2EScenario
) -> None:
    """Launch 4 TPU workers in an isolated child process and assert parity."""
    result_dir = tmp_path / name
    result_dir.mkdir()
    _write_placement_files(result_dir)
    env = torchrun_worker_env(_E2E_WORLD_SIZE)
    prev_pythonpath = env.get("PYTHONPATH", "")
    prefix_path = f"{_REPO_ROOT}:{_REPO_ROOT / 'src'}"
    env["PYTHONPATH"] = (
        f"{prefix_path}:{prev_pythonpath}" if prev_pythonpath else prefix_path
    )
    env["REPLICA_E2E_SCENARIO"] = json.dumps(dataclasses.asdict(scenario))
    completed = launch_torchrun_workers(
        Path(__file__).resolve(),
        result_dir,
        world_size=_E2E_WORLD_SIZE,
        env=env,
        cwd=_REPO_ROOT,
        timeout=_LAUNCH_TIMEOUT_SECONDS,
    )
    results = read_worker_results(result_dir, _E2E_WORLD_SIZE, completed)
    total_perturbed_diffs = 0
    for entry in results:
        rank = int(entry["rank"])
        check = entry["check"]
        assert check["perm_armed"] is True
        assert check["rep_armed"] is True
        assert check["perm_slots"] == _E2E_PER_RANK
        assert check["rep_slots"] == _E2E_SLOTS_PER_RANK
        assert check["perm_copies"] == 0
        assert check["rep_copies"] == _E2E_COPIES_PER_RANK
        assert check["rep_shared"] is True
        assert check["rep_balanced"] is True
        assert check["perm_experts_start"] == rank * _E2E_PER_RANK
        assert check["rep_experts_start"] == rank * _E2E_SLOTS_PER_RANK
        assert check["rep_table_shape"] == [
            _REPLICA_TABLE_ROWS,
            _E2E_WORLD_SIZE * _E2E_COPIES_PER_RANK,
        ]
        assert check["rep_plan_shape"] == list(REPLICA_PLAN_SHAPE)
        assert check["perm_compile_frames_delta"] == 0, (rank, check)
        assert check["rep_compile_frames_delta"] == 0, (rank, check)
        assert all(val > 0.0 for val in check["max_abs"]), check
        assert check["bit_mismatches"] == [0, 0, 0], (rank, check)
        if scenario.check_dummy:
            assert check["dummy_copy_slots_match"] is True, (rank, check)
            assert check["dummy_distinct_experts"] is True, (rank, check)
            _assert_mixed_and_block16_worker_checks(rank, check)
        total_perturbed_diffs += int(check["perturbed_mismatches"])
    assert total_perturbed_diffs > 0, (
        "Perturbing copy-slot w2 weights produced zero output diffs; copy slots "
        "were not exercised on the balanced step"
    )


def _run_e2e_scenario(tmp_path: Path, name: str, scenario: _ReplicaE2EScenario) -> None:
    """Spawn a fresh child for ``scenario`` so torch_tpu launch env stays isolated."""
    # Avoid sharing torch_tpu's memoized launch env with earlier 8-rank tests.
    run_in_isolated_process(
        functools.partial(_run_e2e_scenario_in_child, tmp_path, name, scenario),
        timeout=_LAUNCH_TIMEOUT_SECONDS + 30,
    )


@pytest.mark.multichip
@pytest.mark.spawns_tpu_workers
def test_nvfp4_multi_replica_placement_bitwise_parity(tmp_path: Path) -> None:
    """Verify multi-replica NVFP4 placement matches permutation-only bit-for-bit.

    Runs on ``DP2 x TP2`` with shared experts, balanced copy-slot routing,
    unreplicated-slot overflow fallback, copy-slot weight perturbation proof,
    and ``load_format='dummy'`` cross-rank weight+scale parity.

    Args:
        tmp_path: Temporary directory for JSON placement files and worker outputs.
    """
    _run_e2e_scenario(
        tmp_path,
        "ragged_a2a_replica_e2e_dp2_tp2",
        _ReplicaE2EScenario(
            dp_size=2,
            tp_size=2,
            topk=1,
            num_tokens=32,
            valid_tokens=24,
            check_dummy=True,
        ),
    )


@pytest.mark.multichip
@pytest.mark.spawns_tpu_workers
def test_nvfp4_multi_replica_topk2_shared_parity(tmp_path: Path) -> None:
    """Verify top-k=2 owner-order packing and shared-expert parity with replicas.

    Runs on ``DP4 x TP1`` (``rows=288 < slots=320``, ``valid=304 > 288``) so
    ``ROUTE_ORDER_BITS`` owner-order packing, 4-rank replica bisection,
    shared-expert owner combine, and unreplicated-slot overflow all execute.

    Args:
        tmp_path: Temporary directory for JSON placement files and worker outputs.
    """
    _run_e2e_scenario(
        tmp_path,
        "ragged_a2a_replica_e2e_dp4_tp1_topk2",
        _ReplicaE2EScenario(
            dp_size=4,
            tp_size=1,
            topk=2,
            num_tokens=80,
            valid_tokens=76,
            check_dummy=False,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--result-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.worker:
        scenario_data = json.loads(os.environ["REPLICA_E2E_SCENARIO"])
        active_scenario = _ReplicaE2EScenario(**scenario_data)
        run_torchrun_worker(
            args.result_dir,
            lambda rank: _run_replica_parity_worker(
                rank, args.result_dir, active_scenario
            ),
        )
