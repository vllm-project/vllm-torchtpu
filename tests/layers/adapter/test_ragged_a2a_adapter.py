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
"""Tests for the TPU_MOE_RAGGED_A2A adapter, owner combine, and E2E parity."""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import dataclasses
import functools
import gc
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import MagicMock

import pytest
import torch
from torch._dynamo import utils as dynamo_utils
from vllm.config import (
    DeviceConfig,
    ParallelConfig,
    VllmConfig,
    get_current_vllm_config,
    set_current_vllm_config,
)
from vllm.distributed.parallel_state import (
    get_dp_group,
    get_tp_group,
    initialize_model_parallel,
)
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.layer import FusedMoEFactory
from vllm.model_executor.layers.fused_moe.router.zero_expert_router import (
    ZeroExpertRouter,
)
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExperts

from tests.distributed.tpu_test_utils import (
    launch_torchrun_workers,
    read_worker_results,
    run_in_isolated_process,
    run_torchrun_worker,
    torchrun_worker_env,
)
from vllm_torchtpu import envs
from vllm_torchtpu.distributed import ep_mesh
from vllm_torchtpu.layers.adapter import (
    expert_placement,
    moe_routing,
    token_padding,
)
from vllm_torchtpu.layers.adapter import ragged_a2a_moe as ragged_a2a_module
from vllm_torchtpu.layers.adapter.custom_ops import (
    moe_runner as moe_runner_module,
)
from vllm_torchtpu.layers.adapter.custom_ops.moe_runner import VllmMoERunner
from vllm_torchtpu.layers.adapter.quantization.configs import VllmQuantConfig
from vllm_torchtpu.layers.adapter.quantization.nvfp4 import (
    VllmNvfp4Config,
    VllmNvfp4MoEMethod,
)
from vllm_torchtpu.layers.adapter.quantization.unquantized import (
    VllmUnquantizedConfig,
    VllmUnquantizedFusedMoEMethod,
)
from vllm_torchtpu.layers.adapter.ragged_a2a_moe import (
    A2A_ROW_TILE,
    EXPERTS_START_ATTR,
    MAX_RAGGED_A2A_TOPK,
    OWNER_COMBINE_ATTR,
    OWNER_FACTS_ATTR,
    RAGGED_A2A_OP_SPEC_ATTR,
    OwnerCombineFacts,
    OwnerCombineRunnerFacts,
    RaggedA2AAdmission,
    RaggedA2AArmOptions,
    RaggedA2ABatch,
    RaggedA2ALayerInput,
    RaggedA2AOpSpec,
    RaggedA2AWeightTensors,
    active_owner_shared_output,
    arm_owner_combine,
    arm_ragged_a2a,
    build_ragged_a2a_call,
    capacity_factors,
    disarm_ragged_a2a,
    get_dp_tp_mesh,
    is_owner_combine_armed,
    owner_combine_layer,
    owner_shared_output_scope,
    prebuild_ragged_a2a_moe,
    ragged_a2a_enabled,
    ragged_a2a_fused_moe_gmm,
    ragged_a2a_refusal_reason,
    ragged_a2a_should_skip_padded_tokens,
    ragged_a2a_skip_padded_tokens,
    ragged_a2a_supported,
    resolve_owner_combine_facts,
    resolve_prebuild_spec,
    supports_replica_balance,
)
from vllm_torchtpu.layers.core.ragged_a2a import (
    DP_AXIS,
    TP_AXIS,
    RaggedA2AConfig,
    RaggedA2AMesh,
    exchange_capacity,
)
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

if TYPE_CHECKING:
    from collections.abc import Iterator

    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig


@pytest.fixture(autouse=True, scope="module")
def _reclaim_adapter_cpu_caches() -> Iterator[None]:
    """Reset TorchDynamo and release CPU caches before sibling CI modules run."""
    yield
    torch.compiler.reset()
    jax_mod = sys.modules.get("jax")
    xla_bridge = sys.modules.get("jax._src.xla_bridge")
    if (
        jax_mod is not None
        and xla_bridge is not None
        and xla_bridge.backends_are_initialized()
    ):
        jax_mod.clear_caches()
    gc.collect()
    with contextlib.suppress(OSError):
        ctypes.CDLL("libc.so.6").malloc_trim(0)


_REPO_ROOT = Path(__file__).resolve().parents[3]
_E2E_WORLD_SIZE = 4
_E2E_DP_SIZE = 2
_E2E_TP_SIZE = 2
_E2E_NUM_EXPERTS = 8
_E2E_TOPK = 2
_E2E_CAPACITY_TOPK = 1
_E2E_HIDDEN = 128
_E2E_INTERMEDIATE = 256
_E2E_TOKENS = 8
_E2E_VALID_TOKENS = 5
_E2E_CAPACITY_TOKENS = 64
_E2E_CAPACITY_VALID_TOKENS = 56
_E2E_GROUP_SIZE = 16
_E2E_SEED = 20261203
_E2E_STEPS = 2
_LAUNCH_TIMEOUT_SECONDS = 480
_PARITY_TOLERANCE_BF16 = 5e-2
_PARITY_TOLERANCE_NVFP4 = 8e-2
_PARITY_MAX_REL_ERR = 0.1
_PARITY_MIN_SIGNAL_RATIO = 5.0
_TEST_NUM_EXPERTS = 8
_TEST_EP_SIZE = 2
_TEST_EP_RANK = 1
_TEST_ONEHOT_THRESHOLD = 64
_EXPECTED_DISTINCT_SPECS = 3

_CAPACITY_CASES: tuple[tuple[int, bool, tuple[float, float]], ...] = (
    (1, False, (2.5, 3.0)),
    (4, False, (2.5, 3.0)),
    (8, False, (2.5, 3.0)),
    (8, True, (2.0, 2.0)),
    (9, False, (4.0, 5.0)),
    (16, False, (4.0, 5.0)),
    (16, True, (4.0, 4.0)),
    (17, False, (7.0, 8.5)),
    (32, False, (7.0, 8.5)),
    (32, True, (7.0, 7.0)),
)


@dataclasses.dataclass(frozen=True, slots=True)
class _ParityCase:
    """Inputs and geometry for one compiled TPU E2E parity comparison."""

    quant_kind: str
    rank: int
    vllm_config: VllmConfig
    topk: int
    valid_tokens: int
    step_inputs: list[tuple[torch.Tensor, torch.Tensor]]
    shared_weight: torch.Tensor | None
    weights_payload: dict[str, torch.Tensor] | tuple[torch.Tensor, torch.Tensor]


def _make_moe_config(
    *,
    num_experts: int = _TEST_NUM_EXPERTS,
    ep_size: int = _TEST_EP_SIZE,
    ep_rank: int = _TEST_EP_RANK,
    use_ep: bool = True,
) -> FusedMoEConfig:
    """Build a real CPU ``FusedMoEConfig`` for adapter unit tests."""
    parallel_config = FusedMoEParallelConfig(
        tp_size=1,
        pcp_size=1,
        dp_size=ep_size if use_ep else 1,
        ep_size=ep_size if use_ep else 1,
        tp_rank=0,
        pcp_rank=0,
        dp_rank=ep_rank if use_ep else 0,
        ep_rank=ep_rank if use_ep else 0,
        sp_size=1,
        use_ep=use_ep,
        all2all_backend="allgather_reducescatter",
        enable_eplb=False,
    )
    return FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=2,
        hidden_dim=16,
        intermediate_size=16,
        num_local_experts=max(1, num_experts // parallel_config.ep_size),
        num_logical_experts=num_experts,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
        routing_method=RoutingMethodType.Default,
        moe_parallel_config=parallel_config,
        in_dtype=torch.bfloat16,
    )


def _valid_facts() -> OwnerCombineFacts:
    """Return an ``OwnerCombineFacts`` instance that qualifies for owner combine."""
    return OwnerCombineFacts(
        sequence_parallel=False,
        pcp_size=1,
        skip_final_all_reduce=False,
        has_output_transform=False,
        scaling_factor=1.0,
        zero_expert_router=False,
    )


def _valid_runner_facts(*, has_shared_experts: bool = False) -> OwnerCombineRunnerFacts:
    """Return qualifying runner-owned facts for live config resolution tests."""
    return OwnerCombineRunnerFacts(
        has_output_transform=False,
        scaling_factor=1.0,
        zero_expert_router=False,
        has_shared_experts=has_shared_experts,
    )


def _assert_disqualifiers() -> None:
    """Verify every field of ``OwnerCombineFacts`` can disqualify owner combine."""
    assert owner_combine_layer(_valid_facts()) is True
    assert owner_combine_layer(None) is False
    disqualified = (
        OwnerCombineFacts(
            sequence_parallel=True,
            pcp_size=1,
            skip_final_all_reduce=False,
            has_output_transform=False,
            scaling_factor=1.0,
            zero_expert_router=False,
        ),
        OwnerCombineFacts(
            sequence_parallel=False,
            pcp_size=2,
            skip_final_all_reduce=False,
            has_output_transform=False,
            scaling_factor=1.0,
            zero_expert_router=False,
        ),
        OwnerCombineFacts(
            sequence_parallel=False,
            pcp_size=1,
            skip_final_all_reduce=True,
            has_output_transform=False,
            scaling_factor=1.0,
            zero_expert_router=False,
        ),
        OwnerCombineFacts(
            sequence_parallel=False,
            pcp_size=1,
            skip_final_all_reduce=False,
            has_output_transform=True,
            scaling_factor=1.0,
            zero_expert_router=False,
        ),
        OwnerCombineFacts(
            sequence_parallel=False,
            pcp_size=1,
            skip_final_all_reduce=False,
            has_output_transform=False,
            scaling_factor=2.0,
            zero_expert_router=False,
        ),
        OwnerCombineFacts(
            sequence_parallel=False,
            pcp_size=1,
            skip_final_all_reduce=False,
            has_output_transform=False,
            scaling_factor=1.0,
            zero_expert_router=True,
        ),
    )
    for facts in disqualified:
        assert owner_combine_layer(facts) is False


def _assert_env_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ``TPU_MOE_RAGGED_A2A`` and scoped ``ragged_a2a_skip_padded_tokens``."""
    monkeypatch.delenv("TPU_MOE_RAGGED_A2A", raising=False)
    monkeypatch.delenv("TPU_MOE_SKIP_PADDED_TOKENS", raising=False)
    assert envs.TPU_MOE_RAGGED_A2A is False
    assert ragged_a2a_enabled() is False
    assert envs.TPU_MOE_SKIP_PADDED_TOKENS is False
    assert ragged_a2a_skip_padded_tokens() is False

    # Enabling TPU_MOE_RAGGED_A2A enables scoped Ragged A2A padding skip while
    # keeping global envs.TPU_MOE_SKIP_PADDED_TOKENS False for other MoE layers.
    monkeypatch.setenv("TPU_MOE_RAGGED_A2A", "1")
    assert envs.TPU_MOE_RAGGED_A2A is True
    assert ragged_a2a_enabled() is True
    assert envs.TPU_MOE_SKIP_PADDED_TOKENS is False
    assert ragged_a2a_skip_padded_tokens() is True

    monkeypatch.setenv("TPU_MOE_SKIP_PADDED_TOKENS", "0")
    assert envs.TPU_MOE_SKIP_PADDED_TOKENS is False
    assert ragged_a2a_skip_padded_tokens() is False

    monkeypatch.setenv("TPU_MOE_RAGGED_A2A", "0")
    monkeypatch.setenv("TPU_MOE_SKIP_PADDED_TOKENS", "1")
    assert envs.TPU_MOE_RAGGED_A2A is False
    assert envs.TPU_MOE_SKIP_PADDED_TOKENS is True
    assert ragged_a2a_skip_padded_tokens() is True

    # Explicit TPU_MOE_SKIP_PADDED_TOKENS must not eagerly parse TPU_MOE_RAGGED_A2A.
    monkeypatch.setenv("TPU_MOE_RAGGED_A2A", "not_a_bool")
    monkeypatch.setenv("TPU_MOE_SKIP_PADDED_TOKENS", "0")
    assert ragged_a2a_skip_padded_tokens() is False
    monkeypatch.setenv("TPU_MOE_SKIP_PADDED_TOKENS", "1")
    assert ragged_a2a_skip_padded_tokens() is True
    monkeypatch.setenv("TPU_MOE_SKIP_PADDED_TOKENS", "")
    with pytest.raises(ValueError, match="TPU_MOE_RAGGED_A2A"):
        _ = ragged_a2a_skip_padded_tokens()

    # Whitespace-only TPU_MOE_SKIP_PADDED_TOKENS is treated as unset.
    monkeypatch.setenv("TPU_MOE_SKIP_PADDED_TOKENS", "   ")
    monkeypatch.setenv("TPU_MOE_RAGGED_A2A", "1")
    assert ragged_a2a_skip_padded_tokens() is True
    monkeypatch.setenv("TPU_MOE_RAGGED_A2A", "bogus")
    with pytest.raises(ValueError, match="TPU_MOE_RAGGED_A2A"):
        _ = ragged_a2a_skip_padded_tokens()


def _assert_supports_internal_mk_none_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify unbound ``supports_internal_mk.fget(None)`` stays False."""
    nvfp4_fget = VllmNvfp4MoEMethod.supports_internal_mk.fget
    unquant_fget = VllmUnquantizedFusedMoEMethod.supports_internal_mk.fget
    assert nvfp4_fget is not None
    assert unquant_fget is not None
    for flag in ("0", "1"):
        monkeypatch.setenv("TPU_MOE_RAGGED_A2A", flag)
        assert nvfp4_fget(None) is False
        assert unquant_fget(None) is False


def _assert_runner_split_brain_and_disarm(
    runner: VllmMoERunner,
    layer: RoutedExperts,
    method: VllmUnquantizedFusedMoEMethod,
    moe_config: FusedMoEConfig,
    valid_admission: RaggedA2AAdmission,
) -> None:
    """Verify split-brain refusal, post-load ``skip_final_all_reduce``, and disarm."""
    reduced_prop = VllmMoERunner.__dict__["_fused_output_is_reduced"]
    assert reduced_prop.fget is not None
    owner_armed_fn = VllmMoERunner.__dict__["_owner_combine_armed"]

    # Split-brain protection: owner combine alone without an armed op spec on
    # the quant method must NOT arm _owner_combine_armed or _fused_output_is_reduced.
    assert arm_owner_combine(layer) is True
    assert is_owner_combine_armed(layer) is True
    assert owner_armed_fn(runner) is False

    # Arming the op spec alongside owner combine activates both runner hooks.
    setattr(
        method,
        RAGGED_A2A_OP_SPEC_ATTR,
        RaggedA2AOpSpec(topk=2, activation="silu", skip_padded_tokens=True),
    )
    assert ragged_a2a_should_skip_padded_tokens(method) is True
    assert owner_armed_fn(runner) is True
    assert reduced_prop.fget(runner) is True

    # Conversely, op spec armed without owner combine flag must return False.
    setattr(layer, OWNER_COMBINE_ATTR, False)
    assert owner_armed_fn(runner) is False
    setattr(layer, OWNER_COMBINE_ATTR, True)

    # Post-init mutation of skip_final_all_reduce must prevent new arming and
    # fail closed on an already-armed runner so TP reduction cannot diverge.
    assert owner_armed_fn(runner) is True
    moe_config.skip_final_all_reduce = True
    live_facts = resolve_owner_combine_facts(layer)
    assert live_facts is not None
    assert live_facts.skip_final_all_reduce is True
    with pytest.raises(ValueError, match="skip_final_all_reduce"):
        owner_armed_fn(runner)
    with pytest.raises(ValueError, match="skip_final_all_reduce"):
        reduced_prop.fget(runner)
    assert ragged_a2a_refusal_reason(layer, valid_admission) is not None
    assert arm_owner_combine(layer) is False
    assert is_owner_combine_armed(layer) is False

    # Disarm clears stale state cleanly on both quant method and layer.
    setattr(method, RAGGED_A2A_OP_SPEC_ATTR, RaggedA2AOpSpec(topk=2, activation="silu"))
    setattr(layer, OWNER_COMBINE_ATTR, True)
    disarm_ragged_a2a(method, layer)
    assert ragged_a2a_supported(method) is False
    assert ragged_a2a_should_skip_padded_tokens(method) is False
    assert is_owner_combine_armed(layer) is False


def _assert_admission_and_runner_agreement(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify admission refusals, live config resolution, and runner state."""
    moe_config = _make_moe_config(num_experts=8, ep_size=2, ep_rank=0)
    method = VllmUnquantizedFusedMoEMethod(moe_config)
    layer = RoutedExperts.__new__(RoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.moe_config = moe_config
    layer.quant_method = method
    setattr(layer, OWNER_FACTS_ATTR, _valid_runner_facts())
    runner = VllmMoERunner.__new__(VllmMoERunner)
    torch.nn.Module.__init__(runner)
    runner.routed_experts = layer
    runner.moe_config = moe_config

    monkeypatch.setenv("TPU_MOE_RAGGED_A2A", "0")
    monkeypatch.delenv("TPU_MOE_HIERARCHICAL_EP", raising=False)
    assert is_owner_combine_armed(layer) is False
    assert arm_owner_combine(layer) is False
    assert is_owner_combine_armed(layer) is False

    monkeypatch.setenv("TPU_MOE_RAGGED_A2A", "1")
    valid_admission = RaggedA2AAdmission(
        use_ep=True,
        has_bias=False,
        topk_weights_float32=False,
        experts_per_token=MAX_RAGGED_A2A_TOPK,
        global_num_experts=8,
        ep_size=2,
        moe_tp_size=1,
        allow_fused_ep=True,
    )
    assert ragged_a2a_refusal_reason(layer, valid_admission) is None

    monkeypatch.setenv("TPU_MOE_HIERARCHICAL_EP", "1")
    assert ragged_a2a_refusal_reason(layer, valid_admission) is not None
    monkeypatch.setenv("TPU_MOE_HIERARCHICAL_EP", "0")

    refused = (
        RaggedA2AAdmission(
            use_ep=False,
            has_bias=False,
            topk_weights_float32=False,
            experts_per_token=2,
            global_num_experts=8,
            ep_size=2,
        ),
        RaggedA2AAdmission(
            use_ep=True,
            has_bias=True,
            topk_weights_float32=False,
            experts_per_token=2,
            global_num_experts=8,
            ep_size=2,
        ),
        RaggedA2AAdmission(
            use_ep=True,
            has_bias=False,
            topk_weights_float32=True,
            experts_per_token=2,
            global_num_experts=8,
            ep_size=2,
        ),
        RaggedA2AAdmission(
            use_ep=True,
            has_bias=False,
            topk_weights_float32=False,
            experts_per_token=MAX_RAGGED_A2A_TOPK + 1,
            global_num_experts=8,
            ep_size=2,
        ),
        RaggedA2AAdmission(
            use_ep=True,
            has_bias=False,
            topk_weights_float32=False,
            experts_per_token=2,
            global_num_experts=8,
            ep_size=2,
            served_by_other_kernel=True,
        ),
        RaggedA2AAdmission(
            use_ep=True,
            has_bias=False,
            topk_weights_float32=False,
            experts_per_token=2,
            global_num_experts=8,
            ep_size=2,
            moe_tp_size=2,
        ),
        RaggedA2AAdmission(
            use_ep=True,
            has_bias=False,
            topk_weights_float32=False,
            experts_per_token=2,
            global_num_experts=10,
            ep_size=4,
        ),
        RaggedA2AAdmission(
            use_ep=True,
            has_bias=False,
            topk_weights_float32=False,
            experts_per_token=2,
            global_num_experts=8,
            ep_size=2,
            allow_fused_ep=False,
        ),
    )
    for admission in refused:
        assert ragged_a2a_refusal_reason(layer, admission) is not None
    _assert_runner_split_brain_and_disarm(
        runner, layer, method, moe_config, valid_admission
    )


def _assert_build_call_mismatches_fail_fast(
    method: VllmUnquantizedFusedMoEMethod,
    layer: RoutedExperts,
    step: RaggedA2ALayerInput,
    shared_partial: torch.Tensor,
) -> None:
    """Verify missing shared scope, activation, or scaled mismatches fail fast."""
    ops_cache = vars(ragged_a2a_module)["_OPS"]
    ops_before = len(ops_cache)
    with pytest.raises(ValueError, match="shared_output mismatch"):
        build_ragged_a2a_call(method, layer, step)
    assert len(ops_cache) == ops_before

    nested_partial = torch.full((4, 16), 3.0, dtype=torch.bfloat16)
    with owner_shared_output_scope(layer, shared_partial):
        with pytest.raises(ValueError, match="activation mismatch"):
            build_ragged_a2a_call(
                method,
                layer,
                dataclasses.replace(step, activation="gelu"),
            )
        with pytest.raises(ValueError, match="scaled mismatch"):
            build_ragged_a2a_call(
                method,
                layer,
                dataclasses.replace(step, scaled=False),
            )
        with owner_shared_output_scope(layer, nested_partial):
            assert active_owner_shared_output(layer) is nested_partial
        assert active_owner_shared_output(layer) is shared_partial
    assert active_owner_shared_output(layer) is None


def _assert_shared_helper_reads_registered_buffer() -> None:
    """Verify ``build_ragged_a2a_call`` reads ``_experts_start`` from ``_buffers``."""
    moe_config = _make_moe_config(
        num_experts=_TEST_NUM_EXPERTS,
        ep_size=_TEST_EP_SIZE,
        ep_rank=_TEST_EP_RANK,
    )
    layer = RoutedExperts.__new__(RoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.moe_config = moe_config
    layer.global_num_experts = _TEST_NUM_EXPERTS
    layer.w13_weight = torch.nn.Parameter(
        torch.zeros((4, 16, 32), dtype=torch.bfloat16), requires_grad=False
    )
    layer.w2_weight = torch.nn.Parameter(
        torch.zeros((4, 16, 16), dtype=torch.bfloat16), requires_grad=False
    )
    layer.w13_weight_scale = torch.nn.Parameter(
        torch.ones((4, 1, 1, 32), dtype=torch.float32), requires_grad=False
    )
    layer.w2_weight_scale = torch.nn.Parameter(
        torch.ones((4, 1, 1, 16), dtype=torch.float32), requires_grad=False
    )
    moe_routing.register_experts_start_buffer(layer, device=torch.device("cpu"))
    assert EXPERTS_START_ATTR not in layer.__dict__

    shared_partial = torch.ones((4, 16), dtype=torch.bfloat16)
    method = VllmUnquantizedFusedMoEMethod(moe_config)
    spec = RaggedA2AOpSpec(
        topk=2,
        activation="silu",
        use_sparse_core=False,
        onehot_moe_permute_threshold=_TEST_ONEHOT_THRESHOLD,
        owner_output_mode_enabled=True,
        skip_padded_tokens=True,
        scaled=True,
        placed=True,
        shared=True,
    )
    setattr(method, RAGGED_A2A_OP_SPEC_ATTR, spec)
    step = RaggedA2ALayerInput(
        hidden_states=torch.zeros((4, 16), dtype=torch.bfloat16),
        topk_weights=torch.full((4, 2), 0.5, dtype=torch.bfloat16),
        topk_ids=torch.zeros((4, 2), dtype=torch.int32),
        activation="silu",
        scaled=True,
    )
    _assert_build_call_mismatches_fail_fast(method, layer, step, shared_partial)

    with owner_shared_output_scope(layer, shared_partial):
        batch, weights, returned_spec = build_ragged_a2a_call(method, layer, step)
    expected_start = (_TEST_NUM_EXPERTS // _TEST_EP_SIZE) * _TEST_EP_RANK
    assert batch.experts_start is not None
    assert int(batch.experts_start.item()) == expected_start
    assert batch.shared_output is shared_partial
    assert weights.w1 is layer.w13_weight
    assert weights.w1_scale is layer.w13_weight_scale
    assert returned_spec is spec
    assert returned_spec.use_sparse_core is False
    assert returned_spec.onehot_moe_permute_threshold == _TEST_ONEHOT_THRESHOLD
    assert returned_spec.owner_output_mode_enabled is True
    assert returned_spec.skip_padded_tokens is True
    assert returned_spec.placed is True

    def _trace_buffer_read(x: torch.Tensor, shared: torch.Tensor) -> torch.Tensor:
        """Trace registered buffer and scoped shared handoff via ``torch.compile``."""
        with owner_shared_output_scope(layer, shared):
            traced_batch, _, _ = build_ragged_a2a_call(
                method,
                layer,
                RaggedA2ALayerInput(
                    hidden_states=x,
                    topk_weights=step.topk_weights,
                    topk_ids=step.topk_ids,
                    activation="silu",
                    scaled=True,
                ),
            )
        assert traced_batch.experts_start is not None
        assert traced_batch.shared_output is not None
        return x + traced_batch.experts_start.to(x.dtype) + traced_batch.shared_output

    torch.compiler.reset()
    try:
        compiled = torch.compile(_trace_buffer_read, backend="eager", fullgraph=True)
        out = compiled(
            torch.ones((4, 16), dtype=torch.bfloat16),
            torch.full((4, 16), 2.0, dtype=torch.bfloat16),
        )
    finally:
        torch.compiler.reset()
    assert torch.all(out == float(3 + expected_start))
    assert active_owner_shared_output(layer) is None

    unarmed_method = VllmUnquantizedFusedMoEMethod(moe_config)
    with pytest.raises(RuntimeError, match="arming an op spec"):
        build_ragged_a2a_call(unarmed_method, layer, step)


def test_build_ragged_a2a_call_requires_experts_start_buffer() -> None:
    """Verify missing ``_experts_start`` buffer raises ``AttributeError`` directly."""
    moe_config = _make_moe_config(
        num_experts=_TEST_NUM_EXPERTS,
        ep_size=_TEST_EP_SIZE,
        ep_rank=_TEST_EP_RANK,
    )
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        method = VllmUnquantizedFusedMoEMethod(moe_config)
    spec = RaggedA2AOpSpec(topk=2, activation="silu", scaled=False, shared=False)
    setattr(method, RAGGED_A2A_OP_SPEC_ATTR, spec)
    layer = RoutedExperts.__new__(RoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.w13_weight = torch.nn.Parameter(
        torch.zeros((4, 16, 32), dtype=torch.bfloat16), requires_grad=False
    )
    layer.w2_weight = torch.nn.Parameter(
        torch.zeros((4, 16, 16), dtype=torch.bfloat16), requires_grad=False
    )
    step = RaggedA2ALayerInput(
        hidden_states=torch.zeros((4, 16), dtype=torch.bfloat16),
        topk_weights=torch.full((4, 2), 0.5, dtype=torch.bfloat16),
        topk_ids=torch.zeros((4, 2), dtype=torch.int32),
        activation="silu",
        scaled=False,
    )
    with pytest.raises(AttributeError, match=EXPERTS_START_ATTR):
        build_ragged_a2a_call(method, layer, step)


def _assert_mesh_layout_rejections() -> None:
    """Verify ``_validate_dp_tp_mesh_layout`` rejects multi-stage PP and bad groups."""
    mesh_layout_cls = ragged_a2a_module.__dict__["_MeshLayout"]
    validate_layout = ragged_a2a_module.__dict__["_validate_dp_tp_mesh_layout"]
    valid = mesh_layout_cls(
        dp_size=2,
        tp_size=2,
        rank=0,
        world=4,
        stages=1,
        dp_rank=0,
        tp_rank=0,
        dp_ranks=(0, 2),
        tp_ranks=(0, 1),
        ep_ranks=(0, 1, 2, 3),
    )
    validate_layout(valid)
    with pytest.raises(NotImplementedError, match="pipeline stages"):
        validate_layout(dataclasses.replace(valid, stages=2))
    with pytest.raises(NotImplementedError, match="dp group"):
        validate_layout(dataclasses.replace(valid, dp_ranks=(0, 1)))
    with pytest.raises(NotImplementedError, match="ep group"):
        validate_layout(dataclasses.replace(valid, ep_ranks=(0, 2, 1, 3)))


def _assert_op_spec_cache_and_replica_validation() -> None:
    """Verify op-spec cache keys, monotonic op naming, prebuild resolution, replicas."""
    validate_replica = ragged_a2a_module.__dict__["_validate_replica_spec"]
    with pytest.raises(ValueError, match="non-negative"):
        validate_replica(
            RaggedA2AOpSpec(
                topk=2,
                activation="silu",
                scaled=True,
                replicas=True,
                copies_per_rank=-1,
            )
        )
    with pytest.raises(ValueError, match="copies_per_rank > 0 requires replicas"):
        validate_replica(
            RaggedA2AOpSpec(
                topk=2,
                activation="silu",
                scaled=True,
                replicas=False,
                copies_per_rank=1,
            )
        )
    with pytest.raises(ValueError, match="scaled"):
        validate_replica(
            RaggedA2AOpSpec(topk=2, activation="silu", scaled=False, replicas=True)
        )
    with pytest.raises(ValueError, match="replicas"):
        validate_replica(
            RaggedA2AOpSpec(
                topk=2, activation="silu", scaled=True, replicas=False, balanced=True
            )
        )
    validate_replica(
        RaggedA2AOpSpec(
            topk=2, activation="silu", scaled=True, replicas=True, balanced=True
        )
    )

    spec_a = RaggedA2AOpSpec(
        topk=2, activation="silu", use_sparse_core=True, onehot_moe_permute_threshold=0
    )
    spec_b = RaggedA2AOpSpec(
        topk=2, activation="silu", use_sparse_core=False, onehot_moe_permute_threshold=0
    )
    spec_c = RaggedA2AOpSpec(
        topk=2,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=128,
    )
    assert len({spec_a, spec_b, spec_c}) == _EXPECTED_DISTINCT_SPECS

    op_qualname = ragged_a2a_module.__dict__["_op_qualname"]
    first_name = op_qualname(spec_a)
    second_name = op_qualname(spec_a)
    assert first_name != second_name

    resolved_no_shared = resolve_prebuild_spec(spec_a, has_shared_experts=False)
    resolved_shared = resolve_prebuild_spec(spec_a, has_shared_experts=True)
    assert resolved_no_shared.shared is False
    assert resolved_shared.shared is True
    assert resolved_no_shared != resolved_shared
    with pytest.raises(ValueError, match="scaled"):
        resolve_prebuild_spec(
            RaggedA2AOpSpec(topk=2, activation="silu", scaled=False, replicas=True),
            has_shared_experts=False,
        )


def test_ragged_a2a_fused_moe_gmm_validation_and_prebuilt_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify input validation, dtype checks, and prebuilt ``_OPS`` lookup."""
    hidden = torch.zeros((4, 8), dtype=torch.bfloat16)
    w1 = torch.zeros((2, 8, 8), dtype=torch.bfloat16)
    w2 = torch.zeros((2, 4, 8), dtype=torch.bfloat16)
    scale = torch.ones((2, 1, 1, 8), dtype=torch.float32)
    weights = torch.zeros((4, 2), dtype=torch.bfloat16)
    ids = torch.zeros((4, 2), dtype=torch.int32)
    start = torch.zeros((), dtype=torch.int32)
    unscaled_spec = RaggedA2AOpSpec(topk=2, activation="silu", scaled=False)

    with pytest.raises(NotImplementedError, match="expert parallelism"):
        ragged_a2a_fused_moe_gmm(
            RaggedA2ABatch(hidden, weights, ids, None),
            RaggedA2AWeightTensors(w1, w2),
            unscaled_spec,
        )
    with pytest.raises(ValueError, match="both expert scales"):
        ragged_a2a_fused_moe_gmm(
            RaggedA2ABatch(hidden, weights, ids, start),
            RaggedA2AWeightTensors(w1, w2, w1_scale=scale, w2_scale=None),
            unscaled_spec,
        )
    with pytest.raises(ValueError, match="replica_plan needs replicas"):
        ragged_a2a_fused_moe_gmm(
            RaggedA2ABatch(hidden, weights, ids, start, replica_plan=ids),
            RaggedA2AWeightTensors(w1, w2),
            unscaled_spec,
        )
    with pytest.raises(ValueError, match="non-negative"):
        ragged_a2a_fused_moe_gmm(
            RaggedA2ABatch(hidden, weights, ids, start),
            RaggedA2AWeightTensors(w1, w2),
            dataclasses.replace(unscaled_spec, copies_per_rank=-1),
        )
    with pytest.raises(ValueError, match="copies_per_rank > 0 requires replicas"):
        ragged_a2a_fused_moe_gmm(
            RaggedA2ABatch(hidden, weights, ids, start),
            RaggedA2AWeightTensors(w1, w2),
            dataclasses.replace(unscaled_spec, copies_per_rank=1),
        )
    with pytest.raises(ValueError, match="scaled mismatch"):
        ragged_a2a_fused_moe_gmm(
            RaggedA2ABatch(hidden, weights, ids, start),
            RaggedA2AWeightTensors(w1, w2),
            RaggedA2AOpSpec(topk=2, activation="silu", scaled=True),
        )
    shared_spec = RaggedA2AOpSpec(topk=2, activation="silu", scaled=False, shared=True)
    with pytest.raises(ValueError, match="shared_output dtype mismatch"):
        ragged_a2a_fused_moe_gmm(
            RaggedA2ABatch(
                hidden,
                weights,
                ids,
                start,
                shared_output=torch.zeros((4, 8), dtype=torch.float32),
            ),
            RaggedA2AWeightTensors(w1, w2),
            shared_spec,
        )

    # Missing prebuilt op must fail loudly without calling _get_op or mesh build.
    monkeypatch.setattr(ragged_a2a_module, "_OPS", {})

    def _forbid_get_op(_spec: RaggedA2AOpSpec) -> object:
        """Fail if forward attempts to build a new op at trace/run time."""
        msg = "_get_op must not be invoked during forward"
        raise AssertionError(msg)

    monkeypatch.setattr(ragged_a2a_module, "_get_op", _forbid_get_op)
    with pytest.raises(RuntimeError, match="was not prebuilt"):
        ragged_a2a_fused_moe_gmm(
            RaggedA2ABatch(hidden, weights, ids, start),
            RaggedA2AWeightTensors(w1, w2),
            unscaled_spec,
        )

    # Prebuilt op executes cleanly through _OPS[spec] under fullgraph compile.
    def _fake_op(x: torch.Tensor, *_operands: torch.Tensor) -> torch.Tensor:
        """Return ``x + 1`` to verify direct prebuilt op dispatch."""
        return x + 1.0

    monkeypatch.setattr(ragged_a2a_module, "_OPS", {unscaled_spec: _fake_op})

    def _run(x: torch.Tensor) -> torch.Tensor:
        """Invoke ``ragged_a2a_fused_moe_gmm`` inside ``torch.compile``."""
        return ragged_a2a_fused_moe_gmm(
            RaggedA2ABatch(x, weights, ids, start),
            RaggedA2AWeightTensors(w1, w2),
            unscaled_spec,
        )

    torch.compiler.reset()
    try:
        out = torch.compile(_run, backend="eager", fullgraph=True)(hidden)
    finally:
        torch.compiler.reset()
    torch.testing.assert_close(out, torch.ones_like(hidden))


class _PreparingRouter(torch.nn.Module):
    """Concrete router implementing ``prepare_monolithic_logits`` for CPU tests."""

    def prepare_monolithic_logits(self, router_logits: torch.Tensor) -> torch.Tensor:
        """Offset router logits to prove ``_apply_quant_method`` invokes this hook."""
        return router_logits + 1.0


class _OwnerCombineRoutedStub(torch.nn.Module):
    """Concrete routed-experts module verifying owner-combine shared folding."""

    def __init__(self, moe_config: FusedMoEConfig) -> None:
        """Initialize the routed-experts test module."""
        super().__init__()
        self.moe_config = moe_config
        self.quant_method = VllmUnquantizedFusedMoEMethod(moe_config)
        setattr(
            self.quant_method,
            RAGGED_A2A_OP_SPEC_ATTR,
            RaggedA2AOpSpec(topk=2, activation="silu", shared=True),
        )
        setattr(self, OWNER_COMBINE_ATTR, True)

    def forward_monolithic(
        self,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        x_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Combine hidden states, prepared logits, and any owner-combine shared sum."""
        _ = (input_ids, x_scale)
        out = x + router_logits.sum(dim=-1, keepdim=True)
        shared = active_owner_shared_output(self)
        if shared is not None:
            out = out + shared
        return out


class _ScaleSharedExpert(torch.nn.Module):
    """Concrete shared-expert module adding a scaled residual."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Return ``2 * hidden_states`` as the shared-expert partial."""
        return hidden_states * 2.0


def _assert_apply_quant_option_guards(
    runner: VllmMoERunner,
    x: torch.Tensor,
    logits: torch.Tensor,
    expected: torch.Tensor,
) -> None:
    """Verify positional/keyword option binding and async wait on owner combine."""
    apply_fn = VllmMoERunner.__dict__["_apply_quant_method"]
    scale = torch.full((4, 1), 3.0, dtype=torch.float32)
    overlap_disabled = False
    overlap_enabled = True
    with pytest.raises(NotImplementedError, match="hidden_states_scale"):
        apply_fn(runner, x, logits, x, None, hidden_states_scale=scale)
    # Match upstream positional order (shared_experts_overlapping, hidden_states_scale).
    with pytest.raises(NotImplementedError, match="hidden_states_scale"):
        apply_fn(runner, x, logits, x, None, overlap_disabled, scale)
    with pytest.raises(TypeError, match="unexpected keyword"):
        apply_fn(runner, x, logits, x, None, bogus_flag=True)
    with pytest.raises(TypeError, match="multiple values"):
        apply_fn(
            runner, x, logits, x, None, overlap_enabled, shared_experts_overlapping=True
        )
    wait_calls: list[int] = []
    shared_attr = "_shared_experts"
    shared_holder = getattr(runner, shared_attr)
    shared_holder.wait = lambda: wait_calls.append(1)
    shared_out_ov, fused_out_ov = apply_fn(
        runner, x, logits, x, None, shared_experts_overlapping=True
    )
    assert shared_out_ov is None
    assert wait_calls == [1]
    torch.testing.assert_close(fused_out_ov, expected)
    shared_out_pos, fused_out_pos = apply_fn(
        runner, x, logits, x, None, overlap_enabled
    )
    assert shared_out_pos is None
    assert wait_calls == [1, 1]
    torch.testing.assert_close(fused_out_pos, expected)


def _assert_runner_owner_combine_dynamo_fullgraph() -> None:
    """Verify owner-combine Dynamo tracing, scale rejection, and post-load disarm."""
    moe_config = _make_moe_config(num_experts=8, ep_size=1, ep_rank=0, use_ep=False)
    runner = VllmMoERunner.__new__(VllmMoERunner)
    torch.nn.Module.__init__(runner)
    runner.moe_config = moe_config
    runner_any: Any = runner
    runner_any.router = _PreparingRouter()
    runner_any.routed_experts = _OwnerCombineRoutedStub(moe_config)
    shared_attr = "_shared_experts"
    setattr(
        runner,
        shared_attr,
        SharedExperts(
            _ScaleSharedExpert(),
            moe_config,
            enable_dbo=False,
            mk_can_overlap_shared_experts=lambda: False,
        ),
    )
    apply_fn = VllmMoERunner.__dict__["_apply_quant_method"]
    combine_fn = VllmMoERunner.__dict__["_maybe_combine"]
    owner_armed_fn = VllmMoERunner.__dict__["_owner_combine_armed"]
    reduced_prop = VllmMoERunner.__dict__["_fused_output_is_reduced"]
    assert reduced_prop.fget is not None

    x = torch.ones((4, 8), dtype=torch.float32)
    logits = torch.zeros((4, 4), dtype=torch.float32)

    def _step(step_x: torch.Tensor, step_logits: torch.Tensor) -> torch.Tensor:
        """Execute owner-combine quant method and combine inside one trace."""
        shared_out, fused_out = apply_fn(runner, step_x, step_logits, step_x, None)
        combined = combine_fn(runner, shared_out, fused_out)
        assert isinstance(combined, tuple)
        assert combined[0] is None
        return combined[1]

    torch.compiler.reset()
    try:
        compiled = torch.compile(_step, backend="eager", fullgraph=True)
        out = compiled(x, logits)
    finally:
        torch.compiler.reset()
    # x (1) + prepared logits sum (4 * 1) + shared (2 * 1) = 7.
    expected = torch.full((4, 8), 7.0, dtype=torch.float32)
    torch.testing.assert_close(out, expected)
    assert active_owner_shared_output(runner.routed_experts) is None

    _assert_apply_quant_option_guards(runner, x, logits, expected)

    # Mutating skip_final_all_reduce post-load must fail closed on every hook.
    moe_config.skip_final_all_reduce = True
    with pytest.raises(ValueError, match="skip_final_all_reduce"):
        owner_armed_fn(runner)
    with pytest.raises(ValueError, match="skip_final_all_reduce"):
        reduced_prop.fget(runner)
    with pytest.raises(ValueError, match="skip_final_all_reduce"):
        apply_fn(runner, x, logits, x, None)
    with pytest.raises(ValueError, match="skip_final_all_reduce"):
        combine_fn(runner, x, x)


def test_owner_combine_layer_disqualifiers() -> None:
    """Verify every field of ``OwnerCombineFacts`` can disqualify owner combine."""
    _assert_disqualifiers()


@pytest.mark.parametrize("case", _CAPACITY_CASES)
def test_capacity_factors_brackets(
    case: tuple[int, bool, tuple[float, float]],
) -> None:
    """Verify adaptive capacity multipliers across DP brackets and placement."""
    dp_size, placed, expected = case
    assert capacity_factors(dp_size, placed=placed) == expected


def test_capacity_factors_rejects_nonpositive_dp() -> None:
    """Verify ``capacity_factors`` raises ``ValueError`` for non-positive DP."""
    with pytest.raises(ValueError, match="dp_size"):
        capacity_factors(0, placed=False)


def test_ragged_a2a_env_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ``TPU_MOE_RAGGED_A2A`` and scoped ``ragged_a2a_skip_padded_tokens``."""
    _assert_env_defaults(monkeypatch)


def test_supports_internal_mk_none_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify unbound ``supports_internal_mk.fget(None)`` stays False."""
    _assert_supports_internal_mk_none_guard(monkeypatch)


def test_admission_and_runner_agreement(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify admission refusals, live config resolution, and runner state."""
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        _assert_admission_and_runner_agreement(monkeypatch)


def test_build_ragged_a2a_call_buffers_and_fail_fast() -> None:
    """Verify ``build_ragged_a2a_call`` buffer reads, tracing, and mismatch checks."""
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        _assert_shared_helper_reads_registered_buffer()


def test_dp_tp_mesh_layout_rejections() -> None:
    """Verify ``_validate_dp_tp_mesh_layout`` rejects multi-stage PP and bad groups."""
    _assert_mesh_layout_rejections()


def test_op_spec_cache_and_replica_validation() -> None:
    """Verify op-spec cache keys, monotonic op naming, prebuild resolution, replicas."""
    _assert_op_spec_cache_and_replica_validation()


def test_runner_owner_combine_dynamo_fullgraph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify owner-combine Dynamo tracing, option guards, and unarmed passthrough."""
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        _assert_runner_owner_combine_dynamo_fullgraph()

    # Unarmed runners pass through verbatim to super()._apply_quant_method
    # without binding or injecting extra kwargs.
    recorded: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def _fake_upstream_apply(
        _self: object, *args: object, **kwargs: object
    ) -> tuple[None, torch.Tensor]:
        """Record exact forwarded positional and keyword arguments."""
        recorded.append((args, kwargs))
        return None, cast("torch.Tensor", args[0])

    monkeypatch.setattr(MoERunner, "_apply_quant_method", _fake_upstream_apply)
    unarmed_runner = VllmMoERunner.__new__(VllmMoERunner)
    torch.nn.Module.__init__(unarmed_runner)
    unarmed_runner.moe_config = _make_moe_config(
        num_experts=8, ep_size=1, ep_rank=0, use_ep=False
    )
    unarmed_any: Any = unarmed_runner
    unarmed_any.routed_experts = SimpleNamespace(quant_method=SimpleNamespace())
    x = torch.ones((2, 4), dtype=torch.bfloat16)
    logits = torch.zeros((2, 4), dtype=torch.float32)
    apply_fn = VllmMoERunner.__dict__["_apply_quant_method"]
    shared_out, fused_out = apply_fn(unarmed_runner, x, logits, None, None)
    assert shared_out is None
    assert fused_out is x
    assert recorded == [((x, logits, None, None), {})]


def test_ragged_a2a_supported_rejects_magic_mock() -> None:
    """Verify MagicMock owners and layers never arm Ragged A2A or owner combine."""
    plain_mock = MagicMock()
    nvfp4_mock = MagicMock(spec=VllmNvfp4MoEMethod)
    unquant_mock = MagicMock(spec=VllmUnquantizedFusedMoEMethod)
    mock_spec_holder = SimpleNamespace(
        _ragged_a2a_op_spec=MagicMock(spec=RaggedA2AOpSpec)
    )
    assert ragged_a2a_supported(plain_mock) is False
    assert ragged_a2a_supported(nvfp4_mock) is False
    assert ragged_a2a_supported(unquant_mock) is False
    assert ragged_a2a_supported(mock_spec_holder) is False
    assert ragged_a2a_should_skip_padded_tokens(plain_mock) is False
    assert ragged_a2a_should_skip_padded_tokens(nvfp4_mock) is False
    assert ragged_a2a_should_skip_padded_tokens(mock_spec_holder) is False
    assert is_owner_combine_armed(MagicMock()) is False

    layer = torch.nn.Module()
    step = RaggedA2ALayerInput(
        hidden_states=torch.zeros((2, 4), dtype=torch.bfloat16),
        topk_weights=torch.zeros((2, 2), dtype=torch.bfloat16),
        topk_ids=torch.zeros((2, 2), dtype=torch.int32),
        activation="silu",
        scaled=True,
    )
    with pytest.raises(RuntimeError, match="arming an op spec"):
        build_ragged_a2a_call(plain_mock, layer, step)
    with pytest.raises(RuntimeError, match="arming an op spec"):
        build_ragged_a2a_call(nvfp4_mock, layer, step)


_REPLICA_BALANCE_CASES: tuple[tuple[int, int, int, int, bool], ...] = (
    # Columns: dp_size, tp_size, topk, slots_per_rank, expected.
    (2, 2, 2, 6, True),
    # exchange_plan caps topk at 15 (4-bit route counter), below MAX_RAGGED_A2A_TOPK=16.
    (4, 2, 15, 16, True),
    (4, 2, 16, 16, False),
    # Non-power-of-two tp_size is outside exchange_plan.
    (4, 3, 2, 4, False),
    # exchange_plan caps dp_size * topk at 255.
    (16, 1, 8, 16, True),
    (32, 1, 8, 8, False),
    # replica_plan_table caps total physical slots at 1024; exchange_plan caps
    # EP ranks (dp_size * tp_size) at 64.
    (16, 4, 2, 16, True),
    (16, 4, 2, 17, False),
    (16, 4, 2, 32, False),
    (32, 4, 2, 4, False),
    (64, 4, 2, 4, False),
)


@pytest.mark.parametrize("case", _REPLICA_BALANCE_CASES)
def test_supports_replica_balance_envelope(
    monkeypatch: pytest.MonkeyPatch,
    case: tuple[int, int, int, int, bool],
) -> None:
    """Verify ``supports_replica_balance`` checks both exchange and replica plan caps.

    Args:
        monkeypatch: Pytest monkeypatch fixture for mesh stubbing.
        case: Tuple ``(dp_size, tp_size, topk, slots_per_rank, expected)``.
    """
    dp_size, tp_size, topk, slots_per_rank, expected = case
    fake_mesh = SimpleNamespace(shape={DP_AXIS: dp_size, TP_AXIS: tp_size})
    monkeypatch.setattr(ragged_a2a_module, "get_dp_tp_mesh", lambda: fake_mesh)
    assert (
        supports_replica_balance(topk=topk, slots_per_rank=slots_per_rank) is expected
    )


class _SharedLinearPartial(torch.nn.Module):
    """Minimal TP-partial shared-expert projection for E2E parity checks."""

    def __init__(self, weight: torch.Tensor) -> None:
        """Initialize the shared projection with a fixed TP-sharded weight."""
        super().__init__()
        self.register_buffer("weight", weight)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Project ``hidden_states`` to a TP-partial shared-expert output."""
        return hidden_states @ self.weight


def _populate_unquantized_weights(
    runner: VllmMoERunner,
    w13_global: torch.Tensor,
    w2_global: torch.Tensor,
    ep_rank: int,
) -> None:
    """Copy this rank's unquantized expert slice into ``runner`` and finalize it."""
    local_experts = _E2E_NUM_EXPERTS // _E2E_WORLD_SIZE
    start = ep_rank * local_experts
    end = start + local_experts
    layer = runner.routed_experts
    w13_param = layer.get_parameter("w13_weight")
    w2_param = layer.get_parameter("w2_weight")
    w13_param.data.copy_(w13_global[start:end].to(w13_param.device))
    w2_param.data.copy_(w2_global[start:end].to(w2_param.device))
    layer.quant_method.process_weights_after_loading(layer)


def _populate_nvfp4_weights(
    runner: VllmMoERunner,
    packed_tensors: dict[str, torch.Tensor],
    ep_rank: int,
) -> None:
    """Copy this rank's NVFP4 expert slice into ``runner`` and finalize it."""
    local_experts = _E2E_NUM_EXPERTS // _E2E_WORLD_SIZE
    start = ep_rank * local_experts
    end = start + local_experts
    layer = runner.routed_experts
    for name, global_tensor in packed_tensors.items():
        param = layer.get_parameter(name)
        param.data.copy_(global_tensor[start:end].to(param.device))
    layer.quant_method.process_weights_after_loading(layer)


def _build_nvfp4_synthetic_tensors(
    generator: torch.Generator,
) -> dict[str, torch.Tensor]:
    """Generate deterministic packed NVFP4 expert weights and scales."""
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
            (_E2E_NUM_EXPERTS, 2 * _E2E_INTERMEDIATE, _E2E_HIDDEN // _E2E_GROUP_SIZE),
            0.125,
            dtype=torch.float8_e4m3fn,
        ),
        "w2_weight_scale": torch.full(
            (_E2E_NUM_EXPERTS, _E2E_HIDDEN, _E2E_INTERMEDIATE // _E2E_GROUP_SIZE),
            0.125,
            dtype=torch.float8_e4m3fn,
        ),
        "w13_weight_scale_2": torch.full(
            (_E2E_NUM_EXPERTS, 2), 1.125, dtype=torch.float32
        ),
        "w2_weight_scale_2": torch.full(
            (_E2E_NUM_EXPERTS,), 1.125, dtype=torch.float32
        ),
    }


def _make_moe_runner(
    quant_config: QuantizationConfig,
    shared_experts: torch.nn.Module | None,
    prefix: str,
    *,
    top_k: int = _E2E_TOPK,
) -> VllmMoERunner:
    """Construct a real ``VllmMoERunner`` via ``FusedMoEFactory``."""
    if isinstance(quant_config, VllmQuantConfig):
        quant_config.set_configs(get_current_vllm_config())
    runner = FusedMoEFactory(
        num_experts=_E2E_NUM_EXPERTS,
        top_k=top_k,
        hidden_size=_E2E_HIDDEN,
        intermediate_size=_E2E_INTERMEDIATE,
        params_dtype=torch.bfloat16,
        quant_config=quant_config,
        prefix=prefix,
        shared_experts=shared_experts,
    )
    return cast("VllmMoERunner", runner.to("tpu"))


def _is_ragged_a2a_armed(runner: VllmMoERunner) -> bool:
    """Return whether ``runner`` armed Ragged A2A on its quant method."""
    method = runner.routed_experts.quant_method
    assert isinstance(method, (VllmNvfp4MoEMethod, VllmUnquantizedFusedMoEMethod))
    return ragged_a2a_supported(method)


def _run_nvfp4_default_path_check(
    *,
    rank: int,
    vllm_config: VllmConfig,
    step_inputs: list[tuple[torch.Tensor, torch.Tensor]],
    nvfp4_weights: dict[str, torch.Tensor],
    valid_tokens: int,
) -> dict[str, Any]:
    """Verify ``TPU_MOE_RAGGED_A2A=0`` keeps NVFP4 default routes untouched on TPU."""
    num_tokens = step_inputs[0][0].shape[0]
    outputs: dict[str, list[torch.Tensor]] = {}
    armed_flags: dict[str, bool] = {}
    for skip_flag in ("0", "1"):
        os.environ["TPU_MOE_RAGGED_A2A"] = "0"
        os.environ["TPU_MOE_SKIP_PADDED_TOKENS"] = skip_flag
        runner = _make_moe_runner(
            VllmNvfp4Config.from_config({"quant_algo": "NVFP4"}),
            shared_experts=None,
            prefix=f"model.layers.nvfp4_default_skip_{skip_flag}",
            top_k=_E2E_TOPK,
        )
        _populate_nvfp4_weights(runner, nvfp4_weights, rank)
        armed_flags[skip_flag] = _is_ragged_a2a_armed(runner)
        torch.compiler.reset()
        compiled = torch.compile(runner, backend="tpu", fullgraph=True, dynamic=False)
        run_out: list[torch.Tensor] = []
        for hidden_cpu, logits_cpu in step_inputs:
            with set_forward_context(None, vllm_config, num_tokens=num_tokens):
                res = compiled(hidden_cpu.to("tpu"), logits_cpu.to("tpu"))
            out_t = res[1] if isinstance(res, tuple) else res
            run_out.append(out_t.cpu().float())
        outputs[skip_flag] = run_out
    padded_nonzero = all(
        bool(out[valid_tokens:].abs().max().item() > 0.0) for out in outputs["1"]
    )
    full_errs = [
        float((a - b).abs().max())
        for a, b in zip(outputs["1"], outputs["0"], strict=True)
    ]
    return {
        "armed_skip_0": armed_flags["0"],
        "armed_skip_1": armed_flags["1"],
        "padded_nonzero": padded_nonzero,
        "max_abs_err": max(full_errs),
    }


def _inject_padded_nans(hidden: torch.Tensor, valid_tokens: int) -> torch.Tensor:
    """Clone ``hidden`` and fill padded tail rows with ``NaN`` to test isolation."""
    poisoned = hidden.clone()
    poisoned[valid_tokens:] = float("nan")
    return poisoned


def _run_pair_parity(case: _ParityCase) -> dict[str, Any]:
    """Compare ``TPU_MOE_RAGGED_A2A=1`` (with padded NaNs) against ``0``."""
    quant_config: QuantizationConfig = (
        VllmNvfp4Config.from_config({"quant_algo": "NVFP4"})
        if case.quant_kind == "nvfp4"
        else VllmUnquantizedConfig()
    )
    outputs: dict[str, list[torch.Tensor]] = {}
    armed_flags: dict[str, bool] = {}
    owner_flags: dict[str, bool] = {}
    num_tokens = case.step_inputs[0][0].shape[0]
    for mode in ("0", "1"):
        os.environ["TPU_MOE_RAGGED_A2A"] = mode
        os.environ["TPU_MOE_SKIP_PADDED_TOKENS"] = "1"
        shared_mod = (
            _SharedLinearPartial(case.shared_weight.to("tpu"))
            if case.shared_weight is not None
            else None
        )
        runner = _make_moe_runner(
            quant_config,
            shared_experts=shared_mod,
            prefix=(
                f"model.layers.{case.quant_kind}_{mode}_"
                f"k{case.topk}_{case.shared_weight is not None}"
            ),
            top_k=case.topk,
        )
        if case.quant_kind == "nvfp4":
            assert isinstance(case.weights_payload, dict)
            _populate_nvfp4_weights(runner, case.weights_payload, case.rank)
        else:
            assert isinstance(case.weights_payload, tuple)
            w13_global, w2_global = case.weights_payload
            _populate_unquantized_weights(runner, w13_global, w2_global, case.rank)
        armed_flags[mode] = _is_ragged_a2a_armed(runner)
        owner_flags[mode] = is_owner_combine_armed(runner.routed_experts)

        torch.compiler.reset()
        compiled = torch.compile(runner, backend="tpu", fullgraph=True, dynamic=False)
        dynamo_counters = dynamo_utils.counters
        mode_outputs: list[torch.Tensor] = []
        frames_after_first = 0
        for step_idx, (hidden_cpu, logits_cpu) in enumerate(case.step_inputs):
            step_hidden = (
                _inject_padded_nans(hidden_cpu, case.valid_tokens)
                if mode == "1"
                else hidden_cpu
            )
            with set_forward_context(None, case.vllm_config, num_tokens=num_tokens):
                res = compiled(step_hidden.to("tpu"), logits_cpu.to("tpu"))
            if step_idx == 0:
                frames_after_first = int(dynamo_counters["frames"]["total"])
            combined = (
                res[0] + res[1]
                if isinstance(res, tuple) and res[0] is not None
                else (res[1] if isinstance(res, tuple) else res)
            )
            mode_outputs.append(combined.cpu().float())
        if mode == "1":
            compile_frames_delta = (
                int(dynamo_counters["frames"]["total"]) - frames_after_first
            )
        outputs[mode] = mode_outputs

    valid_finite = all(
        bool(torch.isfinite(out[: case.valid_tokens]).all().item())
        for out in outputs["1"]
    )
    valid_errs = [
        float((a[: case.valid_tokens] - b[: case.valid_tokens]).abs().max())
        for a, b in zip(outputs["1"], outputs["0"], strict=True)
    ]
    ref_max_abs = min(float(b[: case.valid_tokens].abs().max()) for b in outputs["0"])
    return {
        "armed_on": armed_flags["1"],
        "armed_off": armed_flags["0"],
        "owner_on": owner_flags["1"],
        "valid_finite": valid_finite,
        "max_abs_err": max(valid_errs),
        "ref_max_abs": ref_max_abs,
        "compile_frames_delta": compile_frames_delta,
    }


def _build_capacity_and_overflow_inputs(
    generator: torch.Generator, dp_rank: int
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Build step 1 (balanced capacity-fit) and step 2 (forced overflow) inputs."""
    step_inputs: list[tuple[torch.Tensor, torch.Tensor]] = []
    # Step 1: uniform balanced routing across all 8 experts (fits capacity).
    dp_hidden_fit = [
        torch.randn((_E2E_CAPACITY_TOKENS, _E2E_HIDDEN), generator=generator).to(
            torch.bfloat16
        )
        for _ in range(_E2E_DP_SIZE)
    ]
    balanced_logits = torch.full(
        (_E2E_CAPACITY_TOKENS, _E2E_NUM_EXPERTS), -4.0, dtype=torch.float32
    )
    row_idx = torch.arange(_E2E_CAPACITY_TOKENS)
    balanced_logits[row_idx, row_idx % _E2E_NUM_EXPERTS] = 4.0
    step_inputs.append((dp_hidden_fit[dp_rank], balanced_logits))

    # Step 2: every valid token across both DP ranks targets expert 0 (112 rows >
    # max capacity 96), forcing the jax.lax.cond overflow fallback path.
    dp_hidden_ovf = [
        torch.randn((_E2E_CAPACITY_TOKENS, _E2E_HIDDEN), generator=generator).to(
            torch.bfloat16
        )
        for _ in range(_E2E_DP_SIZE)
    ]
    overflow_logits = torch.full(
        (_E2E_CAPACITY_TOKENS, _E2E_NUM_EXPERTS), -4.0, dtype=torch.float32
    )
    overflow_logits[:, 0] = 4.0
    step_inputs.append((dp_hidden_ovf[dp_rank], overflow_logits))
    return step_inputs


def _run_e2e_parity_worker(rank: int) -> dict[str, Any]:
    """Run DP2 x TP2 real-runner E2E parity for unquantized and NVFP4 MoE layers."""
    dp_rank_cfg = rank // _E2E_TP_SIZE
    vllm_config = VllmConfig(
        parallel_config=ParallelConfig(
            tensor_parallel_size=_E2E_TP_SIZE,
            data_parallel_size=_E2E_DP_SIZE,
            data_parallel_size_local=_E2E_DP_SIZE,
            data_parallel_rank=dp_rank_cfg,
            data_parallel_rank_local=dp_rank_cfg,
            enable_expert_parallel=True,
        ),
    )
    with set_current_vllm_config(vllm_config):
        initialize_model_parallel(
            tensor_model_parallel_size=_E2E_TP_SIZE,
            pipeline_model_parallel_size=1,
        )
        dp_rank = int(get_dp_group().rank_in_group)
        tp_rank = int(get_tp_group().rank_in_group)
        cap_mesh = RaggedA2AMesh(
            dp_size=_E2E_DP_SIZE,
            tp_size=_E2E_TP_SIZE,
            local_num_experts=_E2E_NUM_EXPERTS // _E2E_WORLD_SIZE,
        )
        cap_factor, route_factor = capacity_factors(_E2E_DP_SIZE, placed=False)
        cap_rows, _ = exchange_capacity(
            cap_mesh,
            _E2E_CAPACITY_TOKENS,
            RaggedA2AConfig(
                topk=_E2E_CAPACITY_TOPK,
                activation="silu",
                use_sparse_core=True,
                onehot_moe_permute_threshold=0,
                capacity_factor=cap_factor,
                route_factor=route_factor,
                capacity_row_tile=A2A_ROW_TILE,
                owner_combine=True,
            ),
        )
        assert cap_rows < _E2E_DP_SIZE * _E2E_CAPACITY_TOKENS
        assert cap_rows < _E2E_DP_SIZE * _E2E_CAPACITY_VALID_TOKENS

        padding_state = token_padding.TokenPaddingState.create(
            _E2E_CAPACITY_TOKENS, "tpu"
        )
        token_padding.set_padding_state(padding_state)
        try:
            gen = torch.Generator().manual_seed(_E2E_SEED)
            w13_bf16 = (
                torch.randn(
                    (_E2E_NUM_EXPERTS, 2 * _E2E_INTERMEDIATE, _E2E_HIDDEN),
                    generator=gen,
                )
                * 0.05
            ).to(torch.bfloat16)
            w2_bf16 = (
                torch.randn(
                    (_E2E_NUM_EXPERTS, _E2E_HIDDEN, _E2E_INTERMEDIATE),
                    generator=gen,
                )
                * 0.05
            ).to(torch.bfloat16)
            nvfp4_weights = _build_nvfp4_synthetic_tensors(gen)
            shared_weights = [
                (torch.randn((_E2E_HIDDEN, _E2E_HIDDEN), generator=gen) * 0.05).to(
                    torch.bfloat16
                )
                for _ in range(_E2E_TP_SIZE)
            ]
            step_inputs: list[tuple[torch.Tensor, torch.Tensor]] = []
            for _ in range(_E2E_STEPS):
                dp_hidden = [
                    torch.randn((_E2E_TOKENS, _E2E_HIDDEN), generator=gen).to(
                        torch.bfloat16
                    )
                    for _ in range(_E2E_DP_SIZE)
                ]
                dp_logits = [
                    torch.randn((_E2E_TOKENS, _E2E_NUM_EXPERTS), generator=gen).to(
                        torch.float32
                    )
                    for _ in range(_E2E_DP_SIZE)
                ]
                step_inputs.append((dp_hidden[dp_rank], dp_logits[dp_rank]))
            cap_inputs = _build_capacity_and_overflow_inputs(gen, dp_rank)

            padding_state.update(_E2E_VALID_TOKENS, _E2E_TOKENS)
            result: dict[str, Any] = {
                "unquantized": _run_pair_parity(
                    _ParityCase(
                        quant_kind="unquantized",
                        rank=rank,
                        vllm_config=vllm_config,
                        topk=_E2E_TOPK,
                        valid_tokens=_E2E_VALID_TOKENS,
                        step_inputs=step_inputs,
                        shared_weight=None,
                        weights_payload=(w13_bf16, w2_bf16),
                    )
                ),
                "unquantized_shared": _run_pair_parity(
                    _ParityCase(
                        quant_kind="unquantized",
                        rank=rank,
                        vllm_config=vllm_config,
                        topk=_E2E_TOPK,
                        valid_tokens=_E2E_VALID_TOKENS,
                        step_inputs=step_inputs,
                        shared_weight=shared_weights[tp_rank],
                        weights_payload=(w13_bf16, w2_bf16),
                    )
                ),
                "nvfp4": _run_pair_parity(
                    _ParityCase(
                        quant_kind="nvfp4",
                        rank=rank,
                        vllm_config=vllm_config,
                        topk=_E2E_TOPK,
                        valid_tokens=_E2E_VALID_TOKENS,
                        step_inputs=step_inputs,
                        shared_weight=None,
                        weights_payload=nvfp4_weights,
                    )
                ),
                "nvfp4_shared": _run_pair_parity(
                    _ParityCase(
                        quant_kind="nvfp4",
                        rank=rank,
                        vllm_config=vllm_config,
                        topk=_E2E_TOPK,
                        valid_tokens=_E2E_VALID_TOKENS,
                        step_inputs=step_inputs,
                        shared_weight=shared_weights[tp_rank],
                        weights_payload=nvfp4_weights,
                    )
                ),
            }

            result["nvfp4_default_path"] = _run_nvfp4_default_path_check(
                rank=rank,
                vllm_config=vllm_config,
                step_inputs=step_inputs,
                nvfp4_weights=nvfp4_weights,
                valid_tokens=_E2E_VALID_TOKENS,
            )

            padding_state.update(_E2E_CAPACITY_VALID_TOKENS, _E2E_CAPACITY_TOKENS)
            result["unquantized_capacity_overflow"] = _run_pair_parity(
                _ParityCase(
                    quant_kind="unquantized",
                    rank=rank,
                    vllm_config=vllm_config,
                    topk=_E2E_CAPACITY_TOPK,
                    valid_tokens=_E2E_CAPACITY_VALID_TOKENS,
                    step_inputs=cap_inputs,
                    shared_weight=shared_weights[tp_rank],
                    weights_payload=(w13_bf16, w2_bf16),
                )
            )
            result["nvfp4_capacity_overflow"] = _run_pair_parity(
                _ParityCase(
                    quant_kind="nvfp4",
                    rank=rank,
                    vllm_config=vllm_config,
                    topk=_E2E_CAPACITY_TOPK,
                    valid_tokens=_E2E_CAPACITY_VALID_TOKENS,
                    step_inputs=cap_inputs,
                    shared_weight=shared_weights[tp_rank],
                    weights_payload=nvfp4_weights,
                )
            )
        finally:
            token_padding.set_padding_state(None)

        fp32_config = VllmConfig(
            parallel_config=ParallelConfig(
                tensor_parallel_size=_E2E_TP_SIZE,
                data_parallel_size=_E2E_DP_SIZE,
                data_parallel_size_local=_E2E_DP_SIZE,
                data_parallel_rank=dp_rank_cfg,
                data_parallel_rank_local=dp_rank_cfg,
                enable_expert_parallel=True,
            ),
            additional_config={"tpu_moe_topk_weights_float32": True},
        )
        os.environ["TPU_MOE_RAGGED_A2A"] = "1"
        with set_current_vllm_config(fp32_config):
            fp32_unquant = _make_moe_runner(
                VllmUnquantizedConfig(), None, prefix="model.layers.fp32_unquant"
            )
            _populate_unquantized_weights(fp32_unquant, w13_bf16, w2_bf16, rank)
            fp32_nvfp4 = _make_moe_runner(
                VllmNvfp4Config.from_config({"quant_algo": "NVFP4"}),
                None,
                prefix="model.layers.fp32_nvfp4",
            )
            _populate_nvfp4_weights(fp32_nvfp4, nvfp4_weights, rank)
        result["fp32_unquantized_armed"] = _is_ragged_a2a_armed(fp32_unquant)
        result["fp32_nvfp4_armed"] = _is_ragged_a2a_armed(fp32_nvfp4)
        return result


def _run_e2e_parity_in_child(tmp_path: Path) -> None:
    """Launch 4 TPU workers in an isolated child process so launch env stays fresh."""
    result_dir = tmp_path / "ragged_a2a_e2e"
    result_dir.mkdir()
    env = torchrun_worker_env(_E2E_WORLD_SIZE)
    prev_pythonpath = env.get("PYTHONPATH", "")
    prefix_path = f"{_REPO_ROOT}:{_REPO_ROOT / 'src'}"
    env["PYTHONPATH"] = (
        f"{prefix_path}:{prev_pythonpath}" if prev_pythonpath else prefix_path
    )
    completed = launch_torchrun_workers(
        Path(__file__).resolve(),
        result_dir,
        world_size=_E2E_WORLD_SIZE,
        env=env,
        cwd=_REPO_ROOT,
        timeout=_LAUNCH_TIMEOUT_SECONDS,
    )
    results = read_worker_results(result_dir, _E2E_WORLD_SIZE, completed)
    for entry in results:
        check = entry["check"]
        assert check["fp32_unquantized_armed"] is False
        assert check["fp32_nvfp4_armed"] is False
        default_nvfp4 = check["nvfp4_default_path"]
        assert default_nvfp4["armed_skip_0"] is False
        assert default_nvfp4["armed_skip_1"] is False
        assert default_nvfp4["padded_nonzero"] is True
        assert default_nvfp4["max_abs_err"] == 0.0, (entry["rank"], default_nvfp4)
        for key, tol in (
            ("unquantized", _PARITY_TOLERANCE_BF16),
            ("unquantized_shared", _PARITY_TOLERANCE_BF16),
            ("unquantized_capacity_overflow", _PARITY_TOLERANCE_BF16),
            ("nvfp4", _PARITY_TOLERANCE_NVFP4),
            ("nvfp4_shared", _PARITY_TOLERANCE_NVFP4),
            ("nvfp4_capacity_overflow", _PARITY_TOLERANCE_NVFP4),
        ):
            metrics = check[key]
            assert metrics["armed_on"] is True
            assert metrics["armed_off"] is False
            assert metrics["owner_on"] is True
            assert metrics["valid_finite"] is True
            assert metrics["compile_frames_delta"] == 0, (entry["rank"], key, metrics)
            assert metrics["ref_max_abs"] >= _PARITY_MIN_SIGNAL_RATIO * tol, (
                entry["rank"],
                key,
                metrics,
            )
            assert metrics["max_abs_err"] <= tol, (entry["rank"], key, metrics)
            assert (
                metrics["max_abs_err"] / metrics["ref_max_abs"] <= _PARITY_MAX_REL_ERR
            ), (
                entry["rank"],
                key,
                metrics,
            )


@pytest.mark.multichip
@pytest.mark.spawns_tpu_workers
def test_nvfp4_and_unquantized_ragged_a2a_e2e_parity(tmp_path: Path) -> None:
    """Verify NVFP4 and unquantized E2E parity with Ragged A2A on DP2 x TP2."""
    # Spawn a fresh child so torch_tpu's memoized launch env does not inherit
    # an 8-rank topology from earlier multichip tests in this pytest session.
    run_in_isolated_process(
        functools.partial(_run_e2e_parity_in_child, tmp_path),
        timeout=_LAUNCH_TIMEOUT_SECONDS + 30,
    )


def test_moe_runner_fused_output_not_reduced_by_stale_decode_armed_attr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify stale _fused_moe_decode_armed does not mark output reduced."""
    moe_config = _make_moe_config(num_experts=8, ep_size=1, ep_rank=0, use_ep=False)
    runner = VllmMoERunner.__new__(VllmMoERunner)
    torch.nn.Module.__init__(runner)
    runner.moe_config = moe_config
    runner_any: Any = runner
    cpu_cfg = VllmConfig(device_config=DeviceConfig(device="cpu"))
    with set_current_vllm_config(cpu_cfg):
        routed = _OwnerCombineRoutedStub(moe_config)
    setattr(routed, OWNER_COMBINE_ATTR, False)
    runner_any.routed_experts = routed
    monkeypatch.setattr(runner, "_fused_moe_decode_armed", True, raising=False)
    monkeypatch.setattr(envs, "USE_MOE_FUSED_EP_KERNEL", False)
    monkeypatch.setattr(
        moe_runner_module, "_upstream_fused_output_is_reduced", lambda _: False
    )
    reduced_prop = VllmMoERunner.__dict__["_fused_output_is_reduced"]
    assert reduced_prop.fget is not None
    assert reduced_prop.fget(runner) is False


def test_tpu_platform_forwards_ragged_a2a_and_skip_env_vars() -> None:
    """Verify Ray DP worker env forwarding includes Ragged A2A and padding skip."""
    assert "TPU_MOE_RAGGED_A2A" in TpuPlatform.additional_env_vars
    assert "TPU_MOE_SKIP_PADDED_TOKENS" in TpuPlatform.additional_env_vars


def _patch_fake_mesh_env(
    monkeypatch: pytest.MonkeyPatch,
    state: dict[str, Any],
) -> None:
    """Install lightweight distributed and Pallas mesh hooks driven by ``state``."""

    def _dp_group() -> SimpleNamespace:
        """Return fake DP group matching current ``state``."""
        dp, tp = state["dp_size"], state["tp_size"]
        return SimpleNamespace(
            world_size=dp,
            rank_in_group=0,
            ranks=tuple(range(0, dp * tp, tp)),
        )

    def _tp_group() -> SimpleNamespace:
        """Return fake TP group matching current ``state``."""
        tp = state["tp_size"]
        return SimpleNamespace(world_size=tp, rank_in_group=0, ranks=tuple(range(tp)))

    def _ep_group() -> SimpleNamespace:
        """Return fake EP group spanning ``dp * tp`` ranks."""
        world = state["dp_size"] * state["tp_size"]
        return SimpleNamespace(world_size=world, ranks=tuple(range(world)))

    def _fake_layout(group: SimpleNamespace) -> SimpleNamespace:
        """Return fake CP-group layout carrying current ``device_ids``."""
        return SimpleNamespace(ranks=tuple(group.ranks), device_ids=state["device_ids"])

    def _fake_get_pallas_mesh(
        *, axis_names: tuple[str, ...], mesh_shape: tuple[int, ...]
    ) -> SimpleNamespace:
        """Record mesh construction and return a distinct mesh object."""
        state["built"] += 1
        return SimpleNamespace(
            axis_names=axis_names,
            mesh_shape=mesh_shape,
            shape=dict(zip(axis_names, mesh_shape, strict=True)),
            device_ids=state["device_ids"],
            build_id=state["built"],
        )

    monkeypatch.setattr(ragged_a2a_module, "get_dp_group", _dp_group)
    monkeypatch.setattr(ragged_a2a_module, "get_tp_group", _tp_group)
    monkeypatch.setattr(ragged_a2a_module, "get_ep_group", _ep_group)
    monkeypatch.setattr(ep_mesh, "get_ep_group", _ep_group)
    monkeypatch.setattr(ep_mesh, "get_cp_group_layout", _fake_layout)
    monkeypatch.setattr(ragged_a2a_module, "get_pipeline_stage", lambda: (0, 1))
    monkeypatch.setattr(ragged_a2a_module.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(
        ragged_a2a_module.dist,
        "get_world_size",
        lambda: state["dp_size"] * state["tp_size"],
    )
    fake_pallas = SimpleNamespace(get_pallas_mesh=_fake_get_pallas_mesh)
    monkeypatch.setattr(
        torch, "tpu", SimpleNamespace(pallas=fake_pallas), raising=False
    )


def test_get_dp_tp_mesh_records_placement_keys_cache_and_aligns_ep_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ``get_dp_tp_mesh`` populates placement key, caches by key, aligns EP."""
    monkeypatch.setattr(ragged_a2a_module, "_MESH_CACHE", {})
    monkeypatch.setattr(ep_mesh, "_GATHERED_DEVICE_IDS", {})
    monkeypatch.setattr(ep_mesh, "_PLACEMENT_KEY_READ", False)

    # Rank-order alignment under TPU_MOE_RAGGED_A2A=1 avoids conflicting
    # DeviceAssignments with build_ep_mesh on mixed-quant models.
    tpu7x_ids = (0, 1, 4, 5, 6, 7, 2, 3)
    ep_mesh_order_fn = vars(ep_mesh)["_ep_mesh_order"]
    monkeypatch.setattr(ep_mesh, "get_pcp_world_size", lambda: 1)
    monkeypatch.setattr(ep_mesh, "get_dcp_world_size", lambda: 1)
    monkeypatch.setenv("MOE_FUSED_EP_SORTED_GATHER", "0")
    monkeypatch.setenv("TPU_MOE_RAGGED_A2A", "0")
    assert ep_mesh_order_fn(tpu7x_ids) == (0, 1, 6, 7, 2, 3, 4, 5)
    monkeypatch.setenv("TPU_MOE_RAGGED_A2A", "1")
    assert ep_mesh_order_fn(tpu7x_ids) == tuple(range(8))

    state: dict[str, Any] = {
        "dp_size": 2,
        "tp_size": 2,
        "device_ids": (0, 1, 4, 5),
        "built": 0,
    }
    _patch_fake_mesh_env(monkeypatch, state)

    expected_second_build = 2
    expected_third_build = 3
    mesh_a1 = get_dp_tp_mesh()
    mesh_a2 = get_dp_tp_mesh()
    assert mesh_a1 is mesh_a2
    assert state["built"] == 1
    assert ep_mesh.ep_device_placement_key() == (((0, 1, 2, 3), (0, 1, 4, 5)),)

    # Different device_ids or (dp, tp) geometry must miss cache and build a new mesh.
    monkeypatch.setattr(ep_mesh, "_PLACEMENT_KEY_READ", False)
    state["device_ids"] = (0, 1, 2, 3)
    mesh_b = get_dp_tp_mesh()
    assert mesh_b is not mesh_a1
    assert state["built"] == expected_second_build

    state["dp_size"] = 4
    state["tp_size"] = 1
    mesh_c = get_dp_tp_mesh()
    assert mesh_c is not mesh_b
    assert state["built"] == expected_third_build


def test_arm_ragged_a2a_atomic_on_prebuild_failure_and_freezes_knobs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ``arm_ragged_a2a`` stays disarmed on failure and freezes static knobs."""
    moe_config = _make_moe_config(num_experts=8, ep_size=2, ep_rank=0)
    expected_onehot = 192
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        method = VllmUnquantizedFusedMoEMethod(moe_config)
        layer = RoutedExperts.__new__(RoutedExperts)
        torch.nn.Module.__init__(layer)
        layer.moe_config = moe_config
        layer.global_num_experts = 8
        layer.quant_method = method
        setattr(layer, OWNER_FACTS_ATTR, _valid_runner_facts(has_shared_experts=True))

        admission = RaggedA2AAdmission(
            use_ep=True,
            has_bias=False,
            topk_weights_float32=False,
            experts_per_token=2,
            global_num_experts=8,
            ep_size=2,
        )
        monkeypatch.setenv("TPU_MOE_RAGGED_A2A", "1")
        monkeypatch.delenv("TPU_MOE_SKIP_PADDED_TOKENS", raising=False)
        monkeypatch.delenv("TPU_MOE_COLLECTION_CHUNK_SIZE", raising=False)
        monkeypatch.delenv("TPU_MOE_HIERARCHICAL_EP", raising=False)

        # Pre-seed stale state; failing prebuild (e.g. stages > 1) must disarm both.
        setattr(
            method,
            RAGGED_A2A_OP_SPEC_ATTR,
            RaggedA2AOpSpec(topk=2, activation="silu"),
        )
        setattr(layer, OWNER_COMBINE_ATTR, True)

        def _raise_pp2(
            _spec: RaggedA2AOpSpec, *, has_shared_experts: bool = False
        ) -> RaggedA2AOpSpec:
            """Simulate multi-stage PP failure in ``prebuild_ragged_a2a_moe``."""
            _ = has_shared_experts
            msg = "TPU_MOE_RAGGED_A2A needs a rank-aligned DP x TP layout: stages=2"
            raise NotImplementedError(msg)

        monkeypatch.setattr(ragged_a2a_module, "prebuild_ragged_a2a_moe", _raise_pp2)
        with pytest.raises(NotImplementedError, match="stages=2"):
            arm_ragged_a2a(
                method, layer, "silu", admission, RaggedA2AArmOptions(scaled=False)
            )
        assert ragged_a2a_supported(method) is False
        assert is_owner_combine_armed(layer) is False

        # Successful arm freezes use_sparse_core, onehot threshold, owner_output_mode,
        # and skip_padded_tokens onto the op spec at arm time.
        monkeypatch.setenv("USE_MOE_SPARSE_CORE", "0")
        monkeypatch.setenv("TPU_MOE_OWNER_OUTPUT_MODE", "on")
        monkeypatch.setattr(
            ragged_a2a_module,
            "resolve_onehot_permute_threshold",
            lambda _rows: expected_onehot,
        )
        monkeypatch.setattr(
            ragged_a2a_module,
            "prebuild_ragged_a2a_moe",
            lambda spec, *, has_shared_experts=False: resolve_prebuild_spec(
                spec, has_shared_experts=has_shared_experts
            ),
        )
        assert (
            arm_ragged_a2a(
                method, layer, "silu", admission, RaggedA2AArmOptions(scaled=False)
            )
            is True
        )
        assert ragged_a2a_supported(method) is True
        assert is_owner_combine_armed(layer) is True
        frozen = getattr(method, RAGGED_A2A_OP_SPEC_ATTR)
        assert isinstance(frozen, RaggedA2AOpSpec)
        assert frozen.use_sparse_core is False
        assert frozen.onehot_moe_permute_threshold == expected_onehot
        assert frozen.owner_output_mode_enabled is True
        assert frozen.skip_padded_tokens is True
        assert frozen.shared is True


def test_vllm_moe_runner_init_attaches_owner_facts_before_placement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify real ``VllmMoERunner.__init__`` attaches ``OWNER_FACTS_ATTR`` early."""
    moe_config = _make_moe_config(num_experts=8, ep_size=2, ep_rank=0)
    seen_during_placement: list[OwnerCombineRunnerFacts | None] = []

    def _record_placement(runner: VllmMoERunner) -> None:
        """Capture ``OWNER_FACTS_ATTR`` at the exact moment placement applies."""
        seen_during_placement.append(
            getattr(runner.routed_experts, OWNER_FACTS_ATTR, None)
        )

    monkeypatch.setattr(expert_placement, "apply", _record_placement)

    class _ZeroRouter(ZeroExpertRouter):
        """Minimal ``ZeroExpertRouter`` subclass for runner-init classification."""

        def __init__(self) -> None:
            """Skip base initialization."""

    cases: tuple[tuple[object, object, float, object, OwnerCombineRunnerFacts], ...] = (
        (
            _PreparingRouter(),
            None,
            1.0,
            None,
            OwnerCombineRunnerFacts(
                has_output_transform=False,
                scaling_factor=1.0,
                zero_expert_router=False,
                has_shared_experts=False,
            ),
        ),
        (
            _ZeroRouter(),
            torch.nn.Identity(),
            2.5,
            _ScaleSharedExpert(),
            OwnerCombineRunnerFacts(
                has_output_transform=True,
                scaling_factor=2.5,
                zero_expert_router=True,
                has_shared_experts=True,
            ),
        ),
    )

    for router, out_transform, scale, shared, expected_facts in cases:
        seen_during_placement.clear()

        def _base_init(
            self: torch.nn.Module,
            *,
            _router: object = router,
            _transform: object = out_transform,
            _scale: float = scale,
            _shared: object = shared,
        ) -> None:
            """Initialize the guaranteed ``MoERunner`` fields on ``self``."""
            torch.nn.Module.__init__(self)
            runner_any: Any = self
            runner_any.moe_config = moe_config
            runner_any.router = _router
            runner_any.routed_output_transform = _transform
            runner_any.routed_scaling_factor = _scale
            shared_attr = "_shared_experts"
            setattr(self, shared_attr, _shared)
            runner_any.routed_experts = SimpleNamespace(
                _ensure_moe_quant_config_init=lambda: None,
                quant_method=SimpleNamespace(is_monolithic=True),
                capture_fn=None,
            )

        monkeypatch.setattr(MoERunner, "__init__", _base_init)
        runner = VllmMoERunner()
        attached = getattr(runner.routed_experts, OWNER_FACTS_ATTR, None)
        assert attached == expected_facts
        # OWNER_FACTS_ATTR must already be attached before expert_placement.apply().
        assert seen_during_placement == [expected_facts]


def test_slotted_owner_and_property_model_config_no_dict_probing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ``ragged_a2a_supported`` handles slotted objects and ``_log_capacity``."""

    @dataclasses.dataclass(slots=True)
    class _SlottedOwner:
        """Minimal slotted class without ``__dict__``."""

        name: str = "unarmed"

    assert ragged_a2a_supported(_SlottedOwner()) is False
    assert is_owner_combine_armed(_SlottedOwner()) is False
    assert resolve_owner_combine_facts(_SlottedOwner()) is None

    # _log_capacity must use cfg.model_config.get_num_experts() rather than __dict__.
    class _PropertyModelConfig:
        """Model config exposing expert count solely through ``get_num_experts``."""

        def get_num_experts(self) -> int:
            """Return expert count for Mixtral/property-backed configs."""
            return 16

    logged: list[str] = []
    monkeypatch.setattr(
        ragged_a2a_module,
        "get_current_vllm_config_or_none",
        lambda: SimpleNamespace(model_config=_PropertyModelConfig()),
    )
    monkeypatch.setattr(
        ragged_a2a_module.logger,
        "info",
        lambda fmt, *args: logged.append(fmt % args),
    )
    fake_mesh = cast("Any", SimpleNamespace(shape={"dp": 2, "tp": 2}))
    cfg = RaggedA2AConfig(
        topk=2,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=0,
        capacity_factor=2.5,
        route_factor=3.0,
        capacity_row_tile=A2A_ROW_TILE,
        owner_combine=True,
    )
    log_capacity_fn = vars(ragged_a2a_module)["_log_capacity"]
    log_capacity_fn(fake_mesh, cfg, step_routed_rows=256)
    assert any("Ragged A2A MoE capacity" in entry for entry in logged)


class _FakeJaxOp:
    """Minimal ``pallas.jax_op`` stub for CPU prebuild and forward tests."""

    def __call__(self, x: torch.Tensor, *_operands: torch.Tensor) -> torch.Tensor:
        """Return ``x + 1`` for forward-path verification."""
        return x + 1.0

    def register_fake(self, _fn: object) -> None:
        """Accept fake-tensor registration without side effects."""


def test_ragged_a2a_refuses_partial_world_ep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify partial-world EP (e.g. replicated MTP draft) is refused cleanly."""
    moe_config = _make_moe_config(num_experts=8, ep_size=2, ep_rank=0)
    layer = RoutedExperts.__new__(RoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.moe_config = moe_config
    setattr(layer, OWNER_FACTS_ATTR, _valid_runner_facts())
    monkeypatch.setenv("TPU_MOE_RAGGED_A2A", "1")
    monkeypatch.delenv("TPU_MOE_HIERARCHICAL_EP", raising=False)
    monkeypatch.setattr(ragged_a2a_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(ragged_a2a_module.dist, "get_world_size", lambda: 4)

    draft_admission = RaggedA2AAdmission(
        use_ep=True,
        has_bias=False,
        topk_weights_float32=False,
        experts_per_token=2,
        global_num_experts=8,
        ep_size=2,
        moe_tp_size=1,
    )
    reason = ragged_a2a_refusal_reason(layer, draft_admission)
    assert reason == "ep_size=2 does not span full world_size=4"
    full_world_admission = dataclasses.replace(draft_admission, ep_size=4)
    assert ragged_a2a_refusal_reason(layer, full_world_admission) is None


def _assert_traced_forward_uses_stamped_spec(
    monkeypatch: pytest.MonkeyPatch,
    spec: RaggedA2AOpSpec,
) -> None:
    """Verify forward uses ``_OPS[spec]`` under fullgraph compile with zero mesh I/O."""
    hidden = torch.zeros((4, 8), dtype=torch.bfloat16)
    w1 = torch.zeros((2, 8, 8), dtype=torch.bfloat16)
    w2 = torch.zeros((2, 4, 8), dtype=torch.bfloat16)
    weights = torch.zeros((4, 2), dtype=torch.bfloat16)
    ids = torch.zeros((4, 2), dtype=torch.int32)
    start = torch.zeros((), dtype=torch.int32)

    def _forbid_mesh() -> object:
        """Fail if forward attempts to query or rebuild the distributed mesh."""
        msg = "get_dp_tp_mesh must not run in forward"
        raise AssertionError(msg)

    monkeypatch.setattr(ragged_a2a_module, "get_dp_tp_mesh", _forbid_mesh)

    def _run_traced(x: torch.Tensor) -> torch.Tensor:
        """Invoke ``ragged_a2a_fused_moe_gmm`` using mesh-stamped ``spec``."""
        return ragged_a2a_fused_moe_gmm(
            RaggedA2ABatch(x, weights, ids, start),
            RaggedA2AWeightTensors(w1, w2),
            spec,
        )

    torch.compiler.reset()
    try:
        out = torch.compile(_run_traced, backend="eager", fullgraph=True)(hidden)
    finally:
        torch.compiler.reset()
    torch.testing.assert_close(out, torch.ones_like(hidden))


def test_prebuild_ragged_a2a_moe_keys_ops_by_mesh_and_validates_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify prebuild validates live mesh first and keys ``_OPS`` by mesh."""
    monkeypatch.setattr(ragged_a2a_module, "_MESH_CACHE", {})
    monkeypatch.setattr(ragged_a2a_module, "_OPS", {})
    monkeypatch.setattr(ep_mesh, "_GATHERED_DEVICE_IDS", {})
    monkeypatch.setattr(ep_mesh, "_PLACEMENT_KEY_READ", False)
    state: dict[str, Any] = {
        "dp_size": 2,
        "tp_size": 2,
        "device_ids": (0, 1, 4, 5),
        "built": 0,
    }
    _patch_fake_mesh_env(monkeypatch, state)
    jax_op_calls: list[str] = []

    def _fake_jax_op(name: str, *_args: object, **_kwargs: object) -> _FakeJaxOp:
        """Record custom-op builds and return a minimal callable stub."""
        jax_op_calls.append(name)
        return _FakeJaxOp()

    monkeypatch.setattr(
        cast("Any", torch).tpu.pallas, "jax_op", _fake_jax_op, raising=False
    )
    base_spec = RaggedA2AOpSpec(topk=2, activation="silu", scaled=False)
    spec_a1 = prebuild_ragged_a2a_moe(base_spec)
    spec_a2 = prebuild_ragged_a2a_moe(base_spec)
    assert spec_a1 == spec_a2
    assert (spec_a1.dp_size, spec_a1.tp_size) == (_E2E_DP_SIZE, _E2E_TP_SIZE)
    assert spec_a1.device_ids == (0, 1, 4, 5)
    assert len(jax_op_calls) == 1

    # Different device_ids or (dp, tp) geometry must miss _OPS and build distinct ops.
    monkeypatch.setattr(ep_mesh, "_PLACEMENT_KEY_READ", False)
    state["device_ids"] = (0, 1, 2, 3)
    spec_b = prebuild_ragged_a2a_moe(base_spec)
    assert spec_b != spec_a1
    assert spec_b.device_ids == (0, 1, 2, 3)
    expected_two_ops = 2
    assert len(jax_op_calls) == expected_two_ops

    state["dp_size"] = 4
    state["tp_size"] = 1
    spec_c = prebuild_ragged_a2a_moe(base_spec)
    assert spec_c != spec_b
    assert (spec_c.dp_size, spec_c.tp_size) == (4, 1)
    assert len(jax_op_calls) == _EXPECTED_DISTINCT_SPECS
    assert len(vars(ragged_a2a_module)["_OPS"]) == _EXPECTED_DISTINCT_SPECS

    # Live mesh validation must run even when an identical base spec is cached.
    monkeypatch.setattr(ragged_a2a_module, "get_pipeline_stage", lambda: (0, 2))
    with pytest.raises(NotImplementedError, match="pipeline stages"):
        prebuild_ragged_a2a_moe(base_spec)

    _assert_traced_forward_uses_stamped_spec(monkeypatch, spec_a1)


def test_ragged_a2a_skip_padded_tokens_enable_envs_cache_immutable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ``ragged_a2a_skip_padded_tokens`` stays atomic under env caching."""
    orig_getattr = envs.__getattr__
    assert "_TPU_MOE_SKIP_PADDED_TOKENS_EXPLICIT" not in envs.environment_variables
    assert "_TPU_MOE_SKIP_PADDED_TOKENS_EXPLICIT" not in dir(envs)

    try:
        # Case A: RAGGED_A2A=1, SKIP unset -> frozen True even if SKIP mutates later.
        monkeypatch.setenv("TPU_MOE_RAGGED_A2A", "1")
        monkeypatch.delenv("TPU_MOE_SKIP_PADDED_TOKENS", raising=False)
        envs.enable_envs_cache()
        assert ragged_a2a_skip_padded_tokens() is True
        monkeypatch.setenv("TPU_MOE_SKIP_PADDED_TOKENS", "1")
        assert envs.TPU_MOE_SKIP_PADDED_TOKENS is False
        assert ragged_a2a_skip_padded_tokens() is True
        monkeypatch.setenv("TPU_MOE_SKIP_PADDED_TOKENS", "0")
        assert ragged_a2a_skip_padded_tokens() is True
    finally:
        envs.__getattr__ = orig_getattr

    try:
        # Case B: RAGGED_A2A=1, SKIP=0 -> frozen False even if SKIP is deleted later.
        monkeypatch.setenv("TPU_MOE_RAGGED_A2A", "1")
        monkeypatch.setenv("TPU_MOE_SKIP_PADDED_TOKENS", "0")
        envs.enable_envs_cache()
        assert ragged_a2a_skip_padded_tokens() is False
        monkeypatch.delenv("TPU_MOE_SKIP_PADDED_TOKENS", raising=False)
        assert ragged_a2a_skip_padded_tokens() is False
        monkeypatch.setenv("TPU_MOE_SKIP_PADDED_TOKENS", "1")
        assert ragged_a2a_skip_padded_tokens() is False
    finally:
        envs.__getattr__ = orig_getattr


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--result-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.worker:
        run_torchrun_worker(args.result_dir, _run_e2e_parity_worker)
