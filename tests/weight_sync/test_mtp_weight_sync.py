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
"""CPU unit tests for MTP draft-model Raiden weight sync."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from vllm_torchtpu.weight_sync import manifest_generator as mg
from vllm_torchtpu.weight_sync import raiden_worker_sync as rws


class RMSNorm(nn.Module):
    def __init__(self, h: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(h, dtype=torch.bfloat16))


class ReplicatedLinear(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(out_dim, in_dim, dtype=torch.bfloat16))


class RoutedExperts(nn.Module):
    def __init__(self, e: int, h: int, inter: int = 12) -> None:
        super().__init__()
        self.w13_weight = nn.Parameter(torch.ones(e, 2 * inter, h, dtype=torch.bfloat16))
        self.w2_weight = nn.Parameter(torch.ones(e, h, inter, dtype=torch.bfloat16))
        self.moe_config = SimpleNamespace(
            ep_size=1,
            tp_size=1,
            use_ep=False,
            is_ep_enabled=False,
            is_dp_enabled=False,
            num_experts=e,
            num_local_experts=e,
            intermediate_size_per_partition=inter,
            hidden_size=h,
            hidden_dim=h,
        )


class ExpertsWrapper(nn.Module):
    def __init__(self, e: int, h: int) -> None:
        super().__init__()
        self.routed_experts = RoutedExperts(e, h)


class MLP(nn.Module):
    def __init__(self, e: int, h: int) -> None:
        super().__init__()
        self.experts = ExpertsWrapper(e, h)


class Layer(nn.Module):
    def __init__(self, e: int, h: int) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(h)
        self.mlp = MLP(e, h)


class TargetModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = ReplicatedLinear(16, 32)
        self.model.layers = nn.ModuleList([Layer(4, 16)])
        self.lm_head = ReplicatedLinear(16, 32)


class DraftModel(nn.Module):
    def __init__(self, shared_embed: nn.Module, shared_lm_head: nn.Module) -> None:
        super().__init__()
        self.embed_tokens = shared_embed
        self.lm_head = shared_lm_head
        self.pre_fc_norm_embedding = RMSNorm(16)
        self.fc = ReplicatedLinear(32, 16)
        self.layers = nn.ModuleList([Layer(4, 16)])


def test_mtp_manifest_and_raiden_lifecycle() -> None:
    target = TargetModel()
    draft = DraftModel(target.model.embed_tokens, target.lm_head)
    vllm_cfg = SimpleNamespace(
        speculative_config=SimpleNamespace(method="mtp", draft_tensor_parallel_size=1)
    )
    coords = rws.ShardingCoords(
        tp_rank=0, tp_size=1, dp_rank=0, dp_size=1, ep_rank=0, ep_size=1
    )

    manifest = mg.generate_manifest_dict(
        target, vllm_config=vllm_cfg, draft_model=draft, tp_size=1, dp_size=1, ep_size=1
    )
    target_keys = [k for rule in manifest["rules"] for k in rule["target_keys"]]
    assert "mtp.fc.weight" in target_keys
    assert "mtp.pre_fc_norm_embedding.weight" in target_keys
    assert "mtp.layers.0.mlp.experts.routed_experts.w13_weight" in target_keys
    # Shared embed_tokens & lm_head must be deduplicated by id(param)
    assert "mtp.embed_tokens.weight" not in target_keys
    assert "mtp.lm_head.weight" not in target_keys

    variables = rws.collect_variables_from_manifest(
        target,
        coords=coords,
        vllm_config=vllm_cfg,
        draft_model=draft,
        tp_size=1,
        dp_size=1,
        ep_size=1,
    )
    raw_names = [v.name for v in variables]

    # Target & draft routed experts both bind cleanly alongside non-expert MTP params
    assert "model.layers.0.mlp.experts.routed_experts.w13_weight" in raw_names
    assert "mtp.layers.0.mlp.experts.routed_experts.w13_weight" in raw_names
    assert "mtp.fc.weight" in raw_names
    assert "mtp.pre_fc_norm_embedding.weight" in raw_names

    wms = rws.weight_mesh_shapes(
        target, coords=coords, vllm_config=vllm_cfg, draft_model=draft
    )
    assert "model.layers.0.mlp.experts.routed_experts.w13_weight" in wms
    assert "mtp.layers.0.mlp.experts.routed_experts.w13_weight" in wms
    assert "mtp.fc.weight" in wms

    sync = rws.RaidenWorkerSync("rollout", tp_size=1, dp_size=1)
    sync._sync = object()
    sync._bound_model = target
    sync._bound_draft_model = draft
    sync.variables = variables
    sync._bound_ptrs = [v.tensor.data_ptr() for v in variables]
    assert [d["name"] for d in sync.variable_dicts()] == raw_names
    sync.check_bound_ptrs_unchanged()


def test_non_mtp_speculative_still_rejected() -> None:
    target = TargetModel()
    vllm_cfg = SimpleNamespace(
        speculative_config=SimpleNamespace(method="eagle3")
    )
    with pytest.raises(NotImplementedError, match="eagle3"):
        mg.generate_manifest_dict(target, vllm_config=vllm_cfg, tp_size=1, dp_size=1)
