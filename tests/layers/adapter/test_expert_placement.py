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
"""Host-side checks for TPU_EXPERT_PLACEMENT (layers/adapter/expert_placement.py)."""

import json
import operator
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.experimental.pallas import tpu as pltpu
from vllm.config import DeviceConfig, LoadConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers import fused_moe as fused_moe_pkg
from vllm.model_executor.layers.fused_moe import (
    expert_map_manager as emm_module,
)
from vllm.model_executor.layers.fused_moe import (
    layer as fused_moe_layer_module,
)
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.expert_map_manager import ExpertMapManager

from vllm_torchtpu import model_loader_patches
from vllm_torchtpu import tpu_info as tpu_info_module
from vllm_torchtpu.kernels.ragged_a2a.exchange_plan import (
    REPLICA_INSTANCES,
    REPLICA_PLAN_SHAPE,
    replica_plan_table,
)
from vllm_torchtpu.layers.adapter import expert_placement, moe_routing
from vllm_torchtpu.layers.adapter import ragged_a2a_moe as ragged_a2a_module
from vllm_torchtpu.layers.adapter.quantization.nvfp4 import (
    VllmNvfp4Config,
    VllmNvfp4MoEMethod,
)
from vllm_torchtpu.layers.adapter.quantization.unquantized import (
    VllmUnquantizedFusedMoEMethod,
)
from vllm_torchtpu.layers.adapter.ragged_a2a_moe import (
    EXPERT_REPLICA_PLAN_ATTR,
    EXPERT_REPLICAS_ATTR,
    EXPERTS_START_ATTR,
    MAX_RAGGED_A2A_TOPK,
    OWNER_COMBINE_ATTR,
    OWNER_FACTS_ATTR,
    RAGGED_A2A_OP_SPEC_ATTR,
    OwnerCombineFacts,
    RaggedA2ALayerInput,
    RaggedA2AOpSpec,
    build_ragged_a2a_call,
    is_owner_combine_armed,
    ragged_a2a_supported,
)
from vllm_torchtpu.layers.core.ragged_a2a import DP_AXIS, TP_AXIS
from vllm_torchtpu.layers.core.ragged_a2a.slots import primary_to_physical_slots

# Rank 0 holds experts 7, 0, 5, 2 in slots 0-3; rank 1 holds 1, 6, 3, 4 in
# slots 4-7.
ORDER = (7, 0, 5, 2, 1, 6, 3, 4)
SLOT = [1, 4, 3, 6, 7, 2, 5, 0]


def _table(experts=8, shards=2, layers=None):
    layers = layers or {"3": [list(ORDER[:4]), list(ORDER[4:])]}
    return {"experts": experts, "shards": shards, "layers": layers}


@pytest.fixture(autouse=True)
def _fresh_state(monkeypatch):
    expert_placement.clear_cache()
    monkeypatch.setattr(expert_placement, "_APPLIED_LAYERS", {})
    monkeypatch.setattr(expert_placement, "_PERMUTED_LAYERS", set())
    yield
    expert_placement.clear_cache()


@pytest.fixture(autouse=True)
def _target_has_six_layers(monkeypatch):
    import vllm.config

    # Laid out like a multimodal config (Qwen3.5-MoE, for example): the depth
    # is on the text config only.
    text_config = SimpleNamespace(num_hidden_layers=6)
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(text_config=text_config),
            hf_text_config=text_config,
        )
    )
    monkeypatch.setattr(vllm.config, "get_current_vllm_config", lambda: config)
    expert_placement._target_layers.cache_clear()
    yield
    expert_placement._target_layers.cache_clear()


@pytest.fixture
def placement_file(tmp_path, monkeypatch):
    path = tmp_path / "placement.json"
    path.write_text(json.dumps(_table()))
    monkeypatch.setenv("TPU_EXPERT_PLACEMENT", str(path))
    return path


class _Experts(torch.nn.Module):
    """The RoutedExperts attributes placement and routing read."""

    def __init__(self, name, rank, experts, shards, score_bias, hash_table):
        super().__init__()
        self.layer_name = name
        self.global_num_experts = experts
        self.expert_map_manager = SimpleNamespace(
            global_num_experts=experts,
            ep_size=shards,
            ep_rank=rank,
            local_num_experts=experts // shards,
            num_fused_shared_experts=0,
            expert_mask=None,
            placement_strategy="linear",
            _expert_map=torch.arange(experts, dtype=torch.int32),
        )
        self.expert_map_manager.expert_map = self.expert_map_manager._expert_map
        self.moe_config = SimpleNamespace(
            experts_per_token=2,
            moe_parallel_config=SimpleNamespace(enable_eplb=False),
        )
        self.renormalize = True
        self.scoring_func = "sqrtsoftplus"
        self.use_grouped_topk = False
        self.num_expert_group = None
        self.topk_group = None
        self.routed_scaling_factor = 1.0
        self.custom_routing_function = None
        self.e_score_correction_bias = score_bias
        self.hash_indices_table = hash_table

    def update_expert_map_info(self):
        self.register_buffer("_expert_map", self.expert_map_manager._expert_map)


class _Runner(torch.nn.Module):
    """A MoE layer as the TPU MoE runner holds it: gate plus routed experts."""

    def __init__(
        self, name, rank=0, experts=8, shards=2, hidden=3, hash_layer=False, bias=False
    ):
        super().__init__()
        gen = torch.Generator().manual_seed(rank)
        self.gate = torch.nn.Linear(hidden, experts, bias=bias)
        self.gate.weight.data.copy_(torch.randn(experts, hidden, generator=gen))
        score_bias = None
        hash_table = None
        if hash_layer:
            hash_table = torch.nn.Parameter(
                torch.randint(0, experts, (5, 2), dtype=torch.int32, generator=gen),
                requires_grad=False,
            )
            self.gate.tid2eid = hash_table
        else:
            score_bias = torch.nn.Parameter(
                torch.randn(experts, generator=gen), requires_grad=False
            )
            self.gate.e_score_correction_bias = score_bias
        self.routed_experts = _Experts(
            name, rank, experts, shards, score_bias, hash_table
        )


def _model(*runners):
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList(runners)
    return model


def test_slot_order_and_table_invert_each_other():
    p = expert_placement.parse(_table())
    assert p.slot_order(3) == ORDER
    assert p.slot_table(3) == SLOT
    assert p.ranks(4) is None


@pytest.mark.parametrize(
    "layers",
    [
        {"3": [[7, 0, 5, 2], [1, 6, 3, 3]]},  # 4 missing, 3 twice
        {"3": [[7, 0, 5], [1, 6, 3, 4, 2]]},  # uneven ranks
        {"3": [[7, 0, 5, 2]]},  # one rank short
        {"3": [[7, 7, 5, 2], [1, 6, 3, 4]]},  # 0 missing, 7 twice on rank 0
        {"3": [[7, 0, 5, 2, 3], [1, 6, 3, 4, 7]]},  # replicas: not a permutation
    ],
)
def test_a_table_that_is_not_a_permutation_is_refused(layers):
    with pytest.raises(ValueError):
        expert_placement.parse(_table(layers=layers))


_RANKS = [list(ORDER[:4]), list(ORDER[4:])]


@pytest.mark.parametrize(
    "table, reason",
    [
        ({"experts": 8, "shards": 0, "layers": {}}, "must be positive"),
        ({"experts": 0, "shards": 2, "layers": {}}, "must be positive"),
        ({"experts": -8, "shards": 2, "layers": {}}, "must be positive"),
        (_table(layers={"-1": _RANKS}), "negative"),
        (_table(layers={"3": _RANKS, "03": _RANKS}), "listed twice"),
        (_table(layers={"x": _RANKS}), "not a layer index"),
    ],
)
def test_a_malformed_table_is_refused(table, reason):
    with pytest.raises(ValueError, match=reason):
        expert_placement.parse(table)


def test_a_table_file_that_repeats_a_key_is_refused(tmp_path, monkeypatch):
    path = tmp_path / "placement.json"
    path.write_text(
        '{"experts": 8, "shards": 2, "layers": '
        '{"3": [[7, 0, 5, 2], [1, 6, 3, 4]], "3": [[0, 1, 2, 3], [4, 5, 6, 7]]}}'
    )
    monkeypatch.setenv("TPU_EXPERT_PLACEMENT", str(path))
    with pytest.raises(ValueError, match="appears twice"):
        expert_placement.current()


def test_layer_index_reads_module_prefixes_and_checkpoint_names():
    assert expert_placement.layer_index("model.layers.12.ffn.experts") == 12
    assert expert_placement.layer_index("layers.3.ffn.experts.17.w1.weight") == 3
    assert expert_placement.layer_index("model.sublayers.3.x") is None
    # A drafter's MoE layer i is layer 6 + i after the 6-layer target: DSpark's
    # module `layers.7` and checkpoint `mtp.1.*`, and Qwen3.5 / Qwen3-Next MTP's
    # module and checkpoint `mtp.layers.1.*`.
    assert expert_placement.layer_index("model.layers.7.ffn.experts") == 7
    assert expert_placement.layer_index("mtp.1.ffn.experts.1.w1.weight") == 7
    assert expert_placement.layer_index("mtp.layers.1.mlp.experts") == 7
    name = "mtp.layers.1.mlp.experts.3.gate_proj.weight"
    assert expert_placement.layer_index(name) == 7


def test_the_target_depth_is_read_from_the_text_config():
    import vllm.config

    model_config = vllm.config.get_current_vllm_config().model_config
    assert not hasattr(model_config.hf_config, "num_hidden_layers")
    assert expert_placement._target_layers() == 6


def test_apply_maps_slots_and_gates_the_fetch_filter(placement_file):
    assert expert_placement.fetch_filter_ids("layers.3.ffn.experts.0.w1") is None
    runner = _Runner("model.layers.3.ffn.experts", rank=1)
    assert expert_placement.apply(runner)
    layer = runner.routed_experts
    assert layer._expert_map.tolist() == [-1, 0, -1, 2, 3, -1, 1, -1]
    assert expert_placement.expert_order(layer) == ORDER
    # The filter keeps rank 1's experts because the expert map was built for
    # rank 1; it is never handed a rank of its own to disagree with.
    assert expert_placement.fetch_filter_ids(
        "layers.3.ffn.experts.0.w1.weight"
    ) == frozenset({1, 6, 3, 4})
    # Unlisted layers and drafter layers keep the default filter.
    assert expert_placement.fetch_filter_ids("layers.4.ffn.experts.0.w1") is None
    assert expert_placement.fetch_filter_ids("mtp.0.ffn.experts.0.w1") is None


def test_the_expert_map_is_built_on_the_host(placement_file):
    """The runner is built under the target device; the map must not be
    scattered there."""
    runner = _Runner("model.layers.3.ffn.experts", rank=1)
    with torch.device("meta"):
        assert expert_placement.apply(runner)
    layer = runner.routed_experts
    assert layer._expert_map.device == torch.device("cpu")
    assert layer._expert_map.tolist() == [-1, 0, -1, 2, 3, -1, 1, -1]


def test_a_single_shard_without_an_expert_map_is_placed(tmp_path, monkeypatch):
    path = tmp_path / "placement.json"
    path.write_text(json.dumps(_table(shards=1, layers={"3": [list(ORDER)]})))
    monkeypatch.setenv("TPU_EXPERT_PLACEMENT", str(path))
    runner = _Runner("model.layers.3.ffn.experts", shards=1)
    # With one shard vLLM builds no expert map.
    runner.routed_experts.expert_map_manager.expert_map = None
    assert expert_placement.apply(runner)
    # The one rank holds every expert, each in its slot.
    assert runner.routed_experts._expert_map.tolist() == SLOT
    assert expert_placement.expert_order(runner.routed_experts) == ORDER


def test_a_second_model_load_starts_from_no_placement_state(
    placement_file, monkeypatch
):
    import vllm.config

    expert_placement.apply(_Runner("model.layers.3.ffn.experts"))
    assert expert_placement.has_applied_layers()
    assert expert_placement.layer_index("mtp.0.ffn.experts") == 6
    expert_placement.reset_model_state()
    assert not expert_placement.has_applied_layers()
    # The next model's depth is read afresh for its drafter's layer numbers.
    text_config = SimpleNamespace(num_hidden_layers=4)
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(text_config=text_config),
            hf_text_config=text_config,
        )
    )
    monkeypatch.setattr(vllm.config, "get_current_vllm_config", lambda: config)
    assert expert_placement.layer_index("mtp.0.ffn.experts") == 4
    # The table read is kept across model loads.
    assert expert_placement.current() is not None


def test_the_fetch_filter_follows_the_rank_the_map_was_built_for(placement_file):
    expert_placement.apply(_Runner("model.layers.3.ffn.experts", rank=0))
    assert expert_placement.fetch_filter_ids(
        "layers.3.ffn.experts.5.w2.weight"
    ) == frozenset({7, 0, 5, 2})


def test_the_checkpoint_fetch_skips_by_placement_only_in_placed_layers(
    placement_file,
):
    skip = model_loader_patches._should_skip
    contiguous = {0, 1, 2, 3}  # rank 0's block without a placement
    # Nothing applied yet: the contiguous block decides.
    assert skip("model.layers.3.ffn.experts.7.w1.weight", contiguous)
    assert expert_placement.apply(_Runner("model.layers.3.ffn.experts", rank=0))
    # Placed layer 3: rank 0 holds 7, 0, 5, 2.
    assert not skip("model.layers.3.ffn.experts.7.w1.weight", contiguous)
    assert skip("model.layers.3.ffn.experts.1.w1.weight", contiguous)
    assert not skip("model.layers.3.ffn.experts.2.w2.weight_scale", contiguous)
    # Unplaced layer 4: the contiguous block still decides.
    assert not skip("model.layers.4.ffn.experts.1.w1.weight", contiguous)
    assert skip("model.layers.4.ffn.experts.7.w1.weight", contiguous)
    # Only per-expert weight suffixes are ever skipped.
    assert not skip("model.layers.3.ffn.experts.1.w1.input_scale", contiguous)
    assert not skip("model.layers.3.ffn.gate.weight", contiguous)


def test_unlisted_and_unplaced_layers_are_untouched(placement_file, monkeypatch):
    runner = _Runner("model.layers.4.ffn.experts")
    assert not expert_placement.apply(runner)
    assert expert_placement.expert_order(runner.routed_experts) is None
    assert runner.routed_experts.expert_map_manager._expert_map.tolist() == list(
        range(8)
    )
    monkeypatch.delenv("TPU_EXPERT_PLACEMENT")
    # Without a placement apply reads nothing off the layer.
    assert not expert_placement.apply(SimpleNamespace())
    assert not expert_placement.has_applied_layers()


def test_a_table_for_another_mesh_is_refused(placement_file):
    runner = _Runner("model.layers.3.ffn.experts", experts=16, shards=4)
    with pytest.raises(ValueError, match="is for 2 ranks x 8 experts"):
        expert_placement.apply(runner)


@pytest.mark.parametrize(
    "change, reason",
    [
        (lambda r: setattr(r, "gate", None), "outside the MoE layer"),
        (
            lambda r: setattr(r.routed_experts, "use_grouped_topk", True)
            or setattr(r.routed_experts, "num_expert_group", 4),
            "groups of contiguous",
        ),
        (
            lambda r: setattr(r.routed_experts, "custom_routing_function", len),
            "custom routing function",
        ),
        (
            lambda r: setattr(
                r.routed_experts.moe_config.moe_parallel_config, "enable_eplb", True
            ),
            "already places",
        ),
    ],
)
def test_routing_a_renumbering_would_change_is_refused(placement_file, change, reason):
    runner = _Runner("model.layers.3.ffn.experts")
    change(runner)
    with pytest.raises(ValueError, match=reason):
        expert_placement.apply(runner)


def test_drafter_layers_take_their_mtp_tensors(tmp_path, monkeypatch):
    path = tmp_path / "drafter.json"
    layers = {"7": [list(ORDER[:4]), list(ORDER[4:])]}
    path.write_text(json.dumps(_table(layers=layers)))
    monkeypatch.setenv("TPU_EXPERT_PLACEMENT", str(path))
    assert expert_placement.apply(_Runner("model.layers.7.ffn.experts", rank=1))
    # A 6-layer target: mtp.1 is module layers.7.
    name = "mtp.1.ffn.experts.0.w1.weight"
    assert expert_placement.fetch_filter_ids(name) == frozenset({1, 6, 3, 4})
    assert expert_placement.fetch_filter_ids("mtp.0.ffn.experts.0.w1") is None


def test_an_mtp_layers_drafter_is_layer_n_not_target_layer_0(tmp_path, monkeypatch):
    # Qwen3.5 / Qwen3-Next MTP: module and checkpoint `mtp.layers.0.*` are
    # layer 6 of the 6-layer target's table, not target layer 0.
    path = tmp_path / "drafter.json"
    layers = {
        "0": [[0, 1, 2, 3], [4, 5, 6, 7]],
        "6": [list(ORDER[:4]), list(ORDER[4:])],
    }
    path.write_text(json.dumps(_table(layers=layers)))
    monkeypatch.setenv("TPU_EXPERT_PLACEMENT", str(path))
    runner = _Runner("mtp.layers.0.mlp.experts", rank=1)
    assert expert_placement.apply(runner)
    assert expert_placement.expert_order(runner.routed_experts) == ORDER
    assert runner.routed_experts._expert_map.tolist() == [-1, 0, -1, 2, 3, -1, 1, -1]
    name = "mtp.layers.0.mlp.experts.1.gate_proj.weight"
    assert expert_placement.fetch_filter_ids(name) == frozenset({1, 6, 3, 4})
    # Target layer 0 was never applied in this process.
    assert expert_placement.fetch_filter_ids("model.layers.0.mlp.experts.1.w1") is None


@pytest.mark.parametrize("bias", [False, True])
def test_permute_routers_renumbers_gate_rows_and_score_bias(placement_file, bias):
    runner = _Runner("model.layers.3.ffn.experts", bias=bias)
    weight = runner.gate.weight.detach().clone()
    gate_bias = None if runner.gate.bias is None else runner.gate.bias.detach().clone()
    score_bias = runner.routed_experts.e_score_correction_bias.detach().clone()
    model = _model(runner)
    assert expert_placement.apply(runner)
    expert_placement.permute_routers(model)
    rows = list(ORDER)
    torch.testing.assert_close(runner.gate.weight.detach(), weight[rows])
    torch.testing.assert_close(
        runner.routed_experts.e_score_correction_bias.detach(), score_bias[rows]
    )
    if bias:
        torch.testing.assert_close(runner.gate.bias.detach(), gate_bias[rows])
    expert_placement.check_routers_permuted()


def test_a_score_bias_that_is_the_gate_bias_is_permuted_once(placement_file):
    # vLLM's K2 Horizon passes its gate's own bias as e_score_correction_bias.
    runner = _Runner("model.layers.3.ffn.experts", bias=True)
    del runner.gate.e_score_correction_bias
    runner.routed_experts.e_score_correction_bias = runner.gate.bias
    bias = runner.gate.bias.detach().clone()
    model = _model(runner)
    assert expert_placement.apply(runner)
    expert_placement.permute_routers(model)
    torch.testing.assert_close(runner.gate.bias.detach(), bias[list(ORDER)])


def test_permute_routers_maps_hash_table_ids_to_slots(placement_file):
    runner = _Runner("model.layers.3.ffn.experts", hash_layer=True)
    table = runner.routed_experts.hash_indices_table.detach().clone()
    model = _model(runner)
    expert_placement.apply(runner)
    expert_placement.permute_routers(model)
    permuted = runner.routed_experts.hash_indices_table
    assert permuted.dtype == torch.int32
    assert permuted.tolist() == [[SLOT[e] for e in row] for row in table.tolist()]


@pytest.mark.parametrize(
    "scoring, one_group",
    [
        ("sqrtsoftplus", False),  # DeepSeek-V4
        # DeepSeek-V2-style grouped top-k over a single group, as in GLM-5.
        ("sigmoid", True),
    ],
)
def test_routing_in_slot_order_selects_the_same_experts(
    placement_file, scoring, one_group
):
    """The renumbered router picks the same experts, with the same weights,
    as the checkpoint's: only their ids change, to the slots holding them."""
    runner = _Runner("model.layers.3.ffn.experts")
    layer = runner.routed_experts
    if one_group:
        layer.use_grouped_topk = True
        layer.num_expert_group = layer.topk_group = 1
    x = torch.randn(16, 3, generator=torch.Generator().manual_seed(7))

    def route():
        logits = runner.gate(x).detach()
        return moe_routing.select_experts(
            hidden_states=x,
            router_logits=logits,
            topk=2,
            renormalize=True,
            scoring_fn=scoring,
            layer=layer,
        )

    weights, ids = route()
    model = _model(runner)
    expert_placement.apply(runner)
    expert_placement.permute_routers(model)
    placed_weights, slots = route()
    assert slots.tolist() == [[SLOT[e] for e in row] for row in ids.tolist()]
    torch.testing.assert_close(placed_weights, weights)


def test_each_router_is_renumbered_once(placement_file):
    runner = _Runner("model.layers.3.ffn.experts")
    weight = runner.gate.weight.detach().clone()
    model = _model(runner)
    expert_placement.apply(runner)
    expert_placement.permute_routers(model)
    expert_placement.permute_routers(model)
    torch.testing.assert_close(runner.gate.weight.detach(), weight[list(ORDER)])


def test_a_placed_layer_whose_router_was_not_renumbered_is_refused(placement_file):
    runner = _Runner("model.layers.3.ffn.experts")
    expert_placement.apply(runner)
    with pytest.raises(RuntimeError, match=r"MoE layers \[3\].*permute_routers"):
        expert_placement.check_routers_permuted()
    expert_placement.permute_routers(_model(runner))
    expert_placement.check_routers_permuted()


def test_listed_layers_the_process_never_built_are_reported(tmp_path, monkeypatch):
    path = tmp_path / "two_layers.json"
    held = [list(ORDER[:4]), list(ORDER[4:])]
    path.write_text(json.dumps(_table(layers={"3": held, "4": held})))
    monkeypatch.setenv("TPU_EXPERT_PLACEMENT", str(path))
    warnings = []
    monkeypatch.setattr(
        expert_placement.logger, "warning", lambda *args: warnings.append(args)
    )
    runner = _Runner("model.layers.3.ffn.experts")
    expert_placement.apply(runner)
    expert_placement.permute_routers(_model(runner))
    expert_placement.check_routers_permuted()
    assert len(warnings) == 1 and warnings[0][2] == [4]


def test_the_loader_renumbers_routers_before_post_processing(
    placement_file, monkeypatch
):
    """No model code: the model-loader patch renumbers every placed router
    between the checkpoint write and process_weights_after_loading."""
    from vllm.model_executor.model_loader import base_loader

    from vllm_torchtpu import model_loader_patches

    seen = []

    def post_process(model, model_config, target_device):
        seen.append(model.layers[0].gate.weight.detach().clone())

    monkeypatch.setattr(base_loader, "process_weights_after_loading", post_process)
    model_loader_patches.patch_expert_placement_routers()
    model_loader_patches.patch_expert_placement_routers()
    assert base_loader.process_weights_after_loading.__wrapped__ is post_process
    runner = _Runner("model.layers.3.ffn.experts")
    weight = runner.gate.weight.detach().clone()
    expert_placement.apply(runner)
    base_loader.process_weights_after_loading(_model(runner), None, None)
    torch.testing.assert_close(seen[0], weight[list(ORDER)])
    expert_placement.check_routers_permuted()


def test_a_gate_weight_split_is_built_from_the_renumbered_rows(
    placement_file, monkeypatch, tensor_parallel_group
):
    """TpuGateLinear splits its weight after the loader patch renumbers it."""
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe import GateLinear
    from vllm.model_executor.model_loader import base_loader

    def post_process(model, model_config, target_device):
        for module in model.modules():
            quant_method = getattr(module, "quant_method", None)
            if quant_method is not None:
                quant_method.process_weights_after_loading(module)

    monkeypatch.setattr(base_loader, "process_weights_after_loading", post_process)
    model_loader_patches.patch_expert_placement_routers()
    runner = _Runner("model.layers.3.ffn.experts", hidden=16)
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig("cpu"))):
        gate = GateLinear(
            16, 8, bias=False, params_dtype=torch.float32,
            out_dtype=torch.float32, prefix="gate",
        )  # fmt: skip
    gate.weight.data.copy_(runner.gate.weight.detach())
    gate.e_score_correction_bias = runner.gate.e_score_correction_bias
    runner.gate = gate
    weight = gate.weight.detach().clone()
    expert_placement.apply(runner)
    base_loader.process_weights_after_loading(_model(runner), None, None)
    torch.testing.assert_close(
        gate._bf16x3_weight.double().sum(0),
        weight[list(ORDER)].double(),
        rtol=0,
        atol=0,
    )


def test_a_gate_with_tensors_the_renumbering_misses_is_refused(placement_file):
    runner = _Runner("model.layers.3.ffn.experts")
    runner.gate.weight_scale = torch.nn.Parameter(torch.ones(1), requires_grad=False)
    model = _model(runner)
    expert_placement.apply(runner)
    with pytest.raises(ValueError, match="weight_scale"):
        expert_placement.permute_routers(model)


def test_a_table_is_read_once_per_process(placement_file):
    """A table rewritten mid-startup must not place some layers one way and
    the rest another: every reader keeps the first read."""
    placement = expert_placement.current()
    placement_file.write_text(
        json.dumps(_table(layers={"3": [[0, 1, 2, 3], [4, 5, 6, 7]]}))
    )
    assert expert_placement.current() == placement
    expert_placement.clear_cache()
    assert expert_placement.current() != placement


def test_a_gs_table_without_gcloud_says_so(monkeypatch):
    def missing(*_args, **_kwargs):
        raise FileNotFoundError("gcloud")

    monkeypatch.setattr(subprocess, "run", missing)
    with pytest.raises(RuntimeError, match="gcloud"):
        expert_placement._read("gs://bucket/placement.json")


def test_a_stalled_gs_read_times_out(monkeypatch):
    calls = []

    def stalled(cmd, **kwargs):
        calls.append(kwargs)
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", stalled)
    with pytest.raises(RuntimeError, match="gs://bucket/placement.json.*timed out"):
        expert_placement._read("gs://bucket/placement.json")
    assert 0 < calls[0]["timeout"] < float("inf")


_MULTI_COPY_EXPERTS = 8
_MULTI_COPY_SHARDS = 4
_MULTI_COPY_PER_RANK = 2
_MULTI_COPY_COPIES = 1
_MULTI_COPY_SLOTS = _MULTI_COPY_PER_RANK + _MULTI_COPY_COPIES
_MULTI_COPY_LAYER = 3
_SINGLE_COPY_SLOTS = 5
_EIGHT_SHARDS = 8
_NINE_SHARDS = 9
_SIXTEEN_EXPERTS = 16
_EIGHTEEN_EXPERTS = 18
_GATE_HIDDEN = 4
_HASH_VOCAB = 5
_REPLICA_ROWS = 3


def _make_real_moe_config(
    num_experts: int,
    ep_size: int,
    local_slots: int,
    *,
    ep_rank: int = 0,
) -> FusedMoEConfig:
    """Build a real vLLM ``FusedMoEConfig`` on CPU for placement tests."""
    parallel_cfg = FusedMoEParallelConfig(
        tp_size=1,
        pcp_size=1,
        dp_size=ep_size,
        ep_size=ep_size,
        tp_rank=0,
        pcp_rank=0,
        dp_rank=ep_rank,
        ep_rank=ep_rank,
        sp_size=1,
        use_ep=True,
        all2all_backend="allgather_reducescatter",
        enable_eplb=False,
    )
    return FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=2,
        hidden_dim=64,
        intermediate_size=16,
        num_local_experts=local_slots,
        num_logical_experts=num_experts,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
        routing_method=RoutingMethodType.Default,
        moe_parallel_config=parallel_cfg,
        in_dtype=torch.bfloat16,
        has_bias=False,
    )


def _make_real_nvfp4_method(
    moe_config: FusedMoEConfig, *, allow_fused_ep: bool = True
) -> VllmNvfp4MoEMethod:
    """Build a real ``VllmNvfp4MoEMethod`` on CPU."""
    quant_cfg = VllmNvfp4Config.from_config({"quant_algo": "NVFP4"})
    method = VllmNvfp4MoEMethod(quant_cfg, moe_config)
    method.allow_fused_ep = allow_fused_ep
    return method


def _valid_owner_facts() -> OwnerCombineFacts:
    """Return an ``OwnerCombineFacts`` instance satisfying every guard."""
    return OwnerCombineFacts(
        sequence_parallel=False,
        pcp_size=1,
        skip_final_all_reduce=False,
        has_output_transform=False,
        scaling_factor=1.0,
        zero_expert_router=False,
    )


def _write_json(tmp_path: Path, name: str, payload: dict[str, object]) -> Path:
    """Write ``payload`` to ``tmp_path / name`` as JSON and return the path.

    Args:
        tmp_path: Temporary directory for test files.
        name: Output filename.
        payload: JSON-serializable placement dictionary.

    Returns:
        Path to the written JSON file.
    """
    path = tmp_path / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _load_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    payload: dict[str, object],
) -> expert_placement.Placement:
    """Write a JSON placement file, activate it via env, and parse it.

    Args:
        tmp_path: Temporary directory for test files.
        name: Filename for the placement table.
        monkeypatch: Pytest monkeypatch fixture for environment isolation.
        payload: Placement dictionary to serialize.

    Returns:
        Parsed ``Placement`` loaded through ``expert_placement.current``.
    """
    path = _write_json(tmp_path, name, payload)
    monkeypatch.setenv("TPU_EXPERT_PLACEMENT", str(path))
    expert_placement.clear_cache()
    loaded = expert_placement.current()
    assert loaded is not None
    return loaded


def _make_copy_runner(
    rank: int,
    local_slots: int,
    *,
    layer_idx: int = _MULTI_COPY_LAYER,
    hash_layer: bool = False,
    bias: bool = True,
) -> _Runner:
    """Build a test MoE runner configured for 4-rank copy-slot placement checks.

    Args:
        rank: EP rank index.
        local_slots: Local expert count allocated on the manager.
        layer_idx: Transformer layer index embedded in the module prefix.
        hash_layer: Whether to attach a hash routing table instead of score bias.
        bias: Whether the linear gate carries a bias vector.

    Returns:
        Configured ``_Runner`` with real ``FusedMoEConfig`` and NVFP4 quant method.
    """
    runner = _Runner(
        f"model.layers.{layer_idx}.ffn.experts",
        rank=rank,
        experts=_MULTI_COPY_EXPERTS,
        shards=_MULTI_COPY_SHARDS,
        hidden=_GATE_HIDDEN,
        hash_layer=hash_layer,
        bias=bias,
    )
    layer = runner.routed_experts
    layer.global_num_experts = _MULTI_COPY_EXPERTS
    layer.expert_map_manager.local_num_experts = local_slots
    moe_config = _make_real_moe_config(
        num_experts=_MULTI_COPY_EXPERTS,
        ep_size=_MULTI_COPY_SHARDS,
        local_slots=local_slots,
        ep_rank=rank,
    )
    layer.moe_config = moe_config
    layer.quant_method = _make_real_nvfp4_method(moe_config)
    setattr(layer, OWNER_FACTS_ATTR, _valid_owner_facts())
    return runner


_MULTI_COPY_TABLE: dict[str, object] = {
    "experts": _MULTI_COPY_EXPERTS,
    "shards": _MULTI_COPY_SHARDS,
    "copies_per_rank": _MULTI_COPY_COPIES,
    "layers": {
        "3": [
            [7, 0, 1],
            [5, 2, 7],
            [1, 6, 7],
            [3, 4, 5],
        ]
    },
}


def test_expert_placement_compat_and_multi_copy_schemas(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check permutation, single-copy, and multi-copy JSON parsing and tables.

    Args:
        tmp_path: Temporary directory for real JSON placement files.
        monkeypatch: Pytest monkeypatch fixture for environment isolation.
    """
    # Permutation-only tables: copies_per_rank omitted or 0.
    for idx, extra in enumerate(({}, {"copies_per_rank": 0})):
        perm = _load_file(
            tmp_path, monkeypatch, f"perm_{idx}.json", {**_table(), **extra}
        )
        assert perm.copies_per_rank == 0
        assert perm.per_rank == len(ORDER) // 2
        assert perm.slots_per_rank == len(ORDER) // 2
        assert perm.placed_layers == (_MULTI_COPY_LAYER,)
        assert perm.primary_order(_MULTI_COPY_LAYER) == ORDER
        assert perm.slot_order(_MULTI_COPY_LAYER) == ORDER
        assert perm.slot_table(_MULTI_COPY_LAYER) == SLOT

    # Single-copy backward compatibility.
    single_copy = _load_file(
        tmp_path,
        monkeypatch,
        "single_copy.json",
        {
            "experts": _MULTI_COPY_EXPERTS,
            "shards": 2,
            "copies_per_rank": 1,
            "layers": {"3": [[7, 0, 5, 2, 1], [1, 6, 3, 4, 7]]},
        },
    )
    assert single_copy.copies_per_rank == 1
    assert single_copy.per_rank == len(ORDER) // 2
    assert single_copy.slots_per_rank == _SINGLE_COPY_SLOTS
    assert single_copy.primary_order(_MULTI_COPY_LAYER) == ORDER
    assert single_copy.slot_order(_MULTI_COPY_LAYER) == (7, 0, 5, 2, 1, 1, 6, 3, 4, 7)
    assert single_copy.slot_table(_MULTI_COPY_LAYER) == SLOT

    # Multi-copy up to REPLICA_INSTANCES (8): expert 0 copied on all 7 other ranks.
    eight_rank_layers = [
        [2 * r, 2 * r + 1, 2 if r == 0 else 0] for r in range(_EIGHT_SHARDS)
    ]
    max_copy = _load_file(
        tmp_path,
        monkeypatch,
        "max_copy.json",
        {
            "experts": _SIXTEEN_EXPERTS,
            "shards": _EIGHT_SHARDS,
            "copies_per_rank": 1,
            "layers": {"3": eight_rank_layers},
        },
    )
    assert max_copy.per_rank == _MULTI_COPY_PER_RANK
    assert max_copy.slots_per_rank == _MULTI_COPY_SLOTS
    assert max_copy.primary_order(_MULTI_COPY_LAYER) == tuple(range(_SIXTEEN_EXPERTS))
    assert len(max_copy.slot_order(_MULTI_COPY_LAYER)) == (
        _EIGHT_SHARDS * _MULTI_COPY_SLOTS
    )
    rep_arr = max_copy.replica_slots_array(_MULTI_COPY_LAYER)
    assert rep_arr.shape == (_REPLICA_ROWS, _EIGHT_SHARDS)
    assert rep_arr.dtype == np.int32
    expected_own = [
        r * _MULTI_COPY_SLOTS + _MULTI_COPY_PER_RANK for r in range(_EIGHT_SHARDS)
    ]
    expected_prim = [_MULTI_COPY_SLOTS, *[0] * (REPLICA_INSTANCES - 1)]
    expected_idx = [1, *list(range(1, REPLICA_INSTANCES))]
    assert rep_arr[0].tolist() == expected_own
    assert rep_arr[1].tolist() == expected_prim
    assert rep_arr[2].tolist() == expected_idx


_NINE_RANK_OVER_INSTANCES = [
    [2 * r, 2 * r + 1, 2 if r == 0 else 0] for r in range(_NINE_SHARDS)
]
_BAD_COPY_SCHEMA_CASES: tuple[tuple[str, dict[str, object], str], ...] = (
    (
        "too_many_instances",
        {
            "experts": _EIGHTEEN_EXPERTS,
            "shards": _NINE_SHARDS,
            "copies_per_rank": 1,
            "layers": {"3": _NINE_RANK_OVER_INSTANCES},
        },
        "instances",
    ),
    (
        "duplicate_copy_on_rank",
        {
            "experts": _MULTI_COPY_EXPERTS,
            "shards": _MULTI_COPY_SHARDS,
            "copies_per_rank": 2,
            "layers": {
                "3": [
                    [0, 1, 2, 2],
                    [2, 3, 0, 4],
                    [4, 5, 0, 6],
                    [6, 7, 0, 2],
                ]
            },
        },
        "duplicate",
    ),
    (
        "copies_own_primary",
        {
            "experts": _MULTI_COPY_EXPERTS,
            "shards": 2,
            "copies_per_rank": 1,
            "layers": {"3": [[7, 0, 5, 2, 0], [1, 6, 3, 4, 7]]},
        },
        "own primary",
    ),
    (
        "copy_above_range",
        {
            "experts": _MULTI_COPY_EXPERTS,
            "shards": 2,
            "copies_per_rank": 1,
            "layers": {"3": [[7, 0, 5, 2, 8], [1, 6, 3, 4, 7]]},
        },
        "outside",
    ),
    (
        "copy_below_range",
        {
            "experts": _MULTI_COPY_EXPERTS,
            "shards": 2,
            "copies_per_rank": 1,
            "layers": {"3": [[7, 0, 5, 2, -1], [1, 6, 3, 4, 7]]},
        },
        "outside",
    ),
    (
        "negative_copies_per_rank",
        {
            "experts": _MULTI_COPY_EXPERTS,
            "shards": 2,
            "copies_per_rank": -1,
            "layers": {"3": [[7, 0, 5, 2], [1, 6, 3, 4]]},
        },
        "copies_per_rank",
    ),
    (
        "bool_copies_per_rank",
        {
            "experts": _MULTI_COPY_EXPERTS,
            "shards": 2,
            "copies_per_rank": True,
            "layers": {"3": [[7, 0, 5, 2, 1], [1, 6, 3, 4, 7]]},
        },
        "copies_per_rank",
    ),
    (
        "short_rank_slots",
        {
            "experts": _MULTI_COPY_EXPERTS,
            "shards": 2,
            "copies_per_rank": 1,
            "layers": {"3": [[7, 0, 5, 2], [1, 6, 3, 4]]},
        },
        "ranks of 5",
    ),
    (
        "bool_expert_id",
        {
            "experts": _MULTI_COPY_EXPERTS,
            "shards": 2,
            "copies_per_rank": 1,
            "layers": {"3": [[7, False, 5, 2, 1], [1, 6, 3, 4, 7]]},
        },
        "integer expert IDs",
    ),
    (
        "bool_experts_count",
        {
            "experts": True,
            "shards": 1,
            "layers": {"3": [[0]]},
        },
        "must be integers",
    ),
    (
        "non_list_ranks",
        {
            "experts": _MULTI_COPY_EXPERTS,
            "shards": 2,
            "layers": {"3": "not_a_list"},
        },
        "ranks of 4",
    ),
)


@pytest.mark.parametrize(
    ("case_name", "table", "pattern"),
    _BAD_COPY_SCHEMA_CASES,
    ids=[case[0] for case in _BAD_COPY_SCHEMA_CASES],
)
def test_expert_placement_invalid_copy_schema_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case_name: str,
    table: dict[str, object],
    pattern: str,
) -> None:
    """Verify fail-closed ``ValueError`` refusals for malformed copy schemas."""
    path = _write_json(tmp_path, f"bad_{case_name}.json", table)
    monkeypatch.setenv("TPU_EXPERT_PLACEMENT", str(path))
    expert_placement.clear_cache()
    with pytest.raises(ValueError, match=pattern):
        expert_placement.current()


_APPLY_ENV_REFUSAL_CASES: tuple[
    tuple[str, dict[str, str | None], type[Exception], str], ...
] = (
    (
        "ragged_a2a_off",
        {"TPU_MOE_RAGGED_A2A": "0"},
        ValueError,
        "TPU_MOE_RAGGED_A2A",
    ),
    (
        "hierarchical_ep",
        {"TPU_MOE_HIERARCHICAL_EP": "1"},
        ValueError,
        "TPU_MOE_HIERARCHICAL_EP",
    ),
    (
        "fused_ep_kernel",
        {"USE_MOE_FUSED_EP_KERNEL": "1"},
        ValueError,
        "USE_MOE_FUSED_EP_KERNEL",
    ),
    (
        "fused_ep_impl_adaptive",
        {"MOE_FUSED_EP_KERNEL_IMPL": "adaptive"},
        ValueError,
        "MOE_FUSED_EP_KERNEL_IMPL",
    ),
    (
        "collection_chunk_size",
        {"TPU_MOE_COLLECTION_CHUNK_SIZE": "128"},
        NotImplementedError,
        "TPU_MOE_COLLECTION_CHUNK_SIZE",
    ),
    (
        "requant_block_unset",
        {"MOE_REQUANTIZE_BLOCK_SIZE": None, "TPU_ACCELERATOR_TYPE": None},
        ValueError,
        "MOE_REQUANTIZE_BLOCK_SIZE",
    ),
    (
        "requant_block_16",
        {"MOE_REQUANTIZE_BLOCK_SIZE": "16", "TPU_ACCELERATOR_TYPE": None},
        ValueError,
        "MOE_REQUANTIZE_BLOCK_SIZE",
    ),
    (
        "v7x_requant_block_128",
        {"MOE_REQUANTIZE_BLOCK_SIZE": "128", "TPU_ACCELERATOR_TYPE": "tpu7x-8"},
        ValueError,
        "MOE_REQUANTIZE_BLOCK_SIZE >= 256",
    ),
)


@pytest.mark.parametrize(
    "case",
    _APPLY_ENV_REFUSAL_CASES,
    ids=[case[0] for case in _APPLY_ENV_REFUSAL_CASES],
)
def test_expert_placement_copy_apply_env_refusals(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: tuple[str, dict[str, str | None], type[Exception], str],
) -> None:
    """Verify env-flag and block-size refusals in ``expert_placement.apply``."""
    _case_name, env_updates, exc_type, pattern = case
    _load_file(tmp_path, monkeypatch, "apply_multi.json", _MULTI_COPY_TABLE)
    monkeypatch.setenv("TPU_MOE_RAGGED_A2A", "1")
    monkeypatch.setenv("MOE_REQUANTIZE_BLOCK_SIZE", "256")
    for var in (
        "TPU_MOE_HIERARCHICAL_EP",
        "USE_MOE_FUSED_EP_KERNEL",
        "MOE_FUSED_EP_KERNEL_IMPL",
        "TPU_MOE_COLLECTION_CHUNK_SIZE",
        "TPU_ACCELERATOR_TYPE",
    ):
        monkeypatch.delenv(var, raising=False)
    for var, value in env_updates.items():
        if value is None:
            monkeypatch.delenv(var, raising=False)
        else:
            monkeypatch.setenv(var, value)
    with pytest.raises(exc_type, match=pattern):
        expert_placement.apply(_make_copy_runner(rank=1, local_slots=_MULTI_COPY_SLOTS))


def test_expert_placement_copy_apply_live_tpu_fp32_and_packed_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify live 256-col TPU precedence, float32 topk refusal, and 2048 slot cap."""
    _load_file(tmp_path, monkeypatch, "apply_multi.json", _MULTI_COPY_TABLE)
    monkeypatch.setenv("TPU_MOE_RAGGED_A2A", "1")
    monkeypatch.setenv("MOE_REQUANTIZE_BLOCK_SIZE", "128")

    # A live initialized 256-column TPU backend must take precedence over a
    # stale/unrecognized TPU_ACCELERATOR_TYPE env var rather than dropping to
    # the 128 CPU floor.
    tpu_7x_info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    with monkeypatch.context() as live_mp:
        live_mp.setenv("TPU_ACCELERATOR_TYPE", "stale-or-unrecognized-chip")
        live_mp.setattr(
            tpu_info_module.xla_bridge, "backends_are_initialized", lambda: True
        )
        live_mp.setattr(
            tpu_info_module.xla_bridge,
            "get_backend",
            lambda: SimpleNamespace(platform="tpu"),
        )
        live_mp.setattr(tpu_info_module.pltpu, "get_tpu_info", lambda: tpu_7x_info)
        with pytest.raises(ValueError, match="MOE_REQUANTIZE_BLOCK_SIZE >= 256"):
            expert_placement.apply(
                _make_copy_runner(rank=1, local_slots=_MULTI_COPY_SLOTS)
            )

    monkeypatch.delenv("TPU_ACCELERATOR_TYPE", raising=False)
    monkeypatch.setenv("MOE_REQUANTIZE_BLOCK_SIZE", "256")
    fp32_cfg = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        additional_config={"tpu_moe_topk_weights_float32": True},
    )
    with (
        set_current_vllm_config(fp32_cfg),
        pytest.raises(ValueError, match="topk_weights_float32=True"),
    ):
        expert_placement.apply(_make_copy_runner(rank=1, local_slots=_MULTI_COPY_SLOTS))

    # Physical slots = 16 * (128 + 1) = 2064 > 2048 packed Ragged A2A limit.
    over_shards = 16
    over_per_rank = 128
    over_experts = over_shards * over_per_rank
    over_ranks = [
        [
            *range(r * over_per_rank, (r + 1) * over_per_rank),
            ((r + 1) % over_shards) * over_per_rank,
        ]
        for r in range(over_shards)
    ]
    _load_file(
        tmp_path,
        monkeypatch,
        "over_2048_slots.json",
        {
            "experts": over_experts,
            "shards": over_shards,
            "copies_per_rank": 1,
            "layers": {"3": over_ranks},
        },
    )
    big_runner = _Runner(
        f"model.layers.{_MULTI_COPY_LAYER}.ffn.experts",
        rank=0,
        experts=over_experts,
        shards=over_shards,
        hidden=_GATE_HIDDEN,
    )
    big_layer = big_runner.routed_experts
    big_layer.global_num_experts = over_experts
    big_layer.expert_map_manager.local_num_experts = over_per_rank + 1
    big_moe_cfg = _make_real_moe_config(
        num_experts=over_experts,
        ep_size=over_shards,
        local_slots=over_per_rank + 1,
    )
    big_layer.moe_config = big_moe_cfg
    big_layer.quant_method = _make_real_nvfp4_method(big_moe_cfg)
    setattr(big_layer, OWNER_FACTS_ATTR, _valid_owner_facts())
    with pytest.raises(ValueError, match="2048"):
        expert_placement.apply(big_runner)


class _NoReplicaNvfp4Method(VllmNvfp4MoEMethod):
    """NVFP4 subclass explicitly opting out of copy-slot replicas."""

    supports_expert_replicas: bool = False


def _mutate_sequence_parallel(layer: _Experts) -> None:
    """Attach sequence-parallel owner-combine facts to ``layer``."""
    setattr(
        layer,
        OWNER_FACTS_ATTR,
        OwnerCombineFacts(
            sequence_parallel=True,
            pcp_size=1,
            skip_final_all_reduce=False,
            has_output_transform=False,
            scaling_factor=1.0,
            zero_expert_router=False,
        ),
    )


def _mutate_missing_owner_facts(layer: _Experts) -> None:
    """Remove ``OWNER_FACTS_ATTR`` from ``layer``."""
    delattr(layer, OWNER_FACTS_ATTR)
    layer.routed_scaling_factor = 1.0


def _mutate_unquantized_method(layer: _Experts) -> None:
    """Attach an unquantized MoE quant method to ``layer``."""
    cpu_cfg = VllmConfig(device_config=DeviceConfig(device="cpu"))
    with set_current_vllm_config(cpu_cfg):
        layer.quant_method = VllmUnquantizedFusedMoEMethod(layer.moe_config)


def _mutate_no_replica_nvfp4(layer: _Experts) -> None:
    """Attach an NVFP4 subclass that disables expert replicas."""
    quant_cfg = VllmNvfp4Config.from_config({"quant_algo": "NVFP4"})
    layer.quant_method = _NoReplicaNvfp4Method(quant_cfg, layer.moe_config)


def _mutate_use_ep_false(layer: _Experts) -> None:
    """Disable expert parallelism on ``layer``."""
    layer.moe_config.moe_parallel_config.use_ep = False


def _mutate_moe_tp_gt_1(layer: _Experts) -> None:
    """Set ``moe_parallel_config.tp_size = 2`` on ``layer``."""
    layer.moe_config.moe_parallel_config.tp_size = 2


def _mutate_has_bias(layer: _Experts) -> None:
    """Enable expert bias on ``layer``."""
    layer.moe_config.has_bias = True


def _mutate_topk_above_limit(layer: _Experts) -> None:
    """Exceed ``MAX_RAGGED_A2A_TOPK`` on ``layer``."""
    layer.moe_config.experts_per_token = MAX_RAGGED_A2A_TOPK + 1


def _mutate_quant_method_none(layer: _Experts) -> None:
    """Clear ``quant_method`` on ``layer``."""
    layer.quant_method = None


def _mutate_allow_fused_ep_false(layer: _Experts) -> None:
    """Attach an NVFP4 quant method with ``allow_fused_ep=False``."""
    layer.quant_method = _make_real_nvfp4_method(layer.moe_config, allow_fused_ep=False)


_LAYER_REFUSAL_MUTATORS = {
    "sequence_parallel": _mutate_sequence_parallel,
    "missing_owner_facts": _mutate_missing_owner_facts,
    "use_ep_false": _mutate_use_ep_false,
    "moe_tp_gt_1": _mutate_moe_tp_gt_1,
    "has_bias": _mutate_has_bias,
    "topk_above_limit": _mutate_topk_above_limit,
    "quant_method_none": _mutate_quant_method_none,
    "unquantized_method": _mutate_unquantized_method,
    "allow_fused_ep_false": _mutate_allow_fused_ep_false,
    "supports_expert_replicas_false": _mutate_no_replica_nvfp4,
}


def _make_disqualified_copy_runner(case_name: str) -> _Runner:
    """Build one invalid copy-slot runner matching ``case_name``."""
    if case_name == "unsized_local_slots":
        return _make_copy_runner(rank=1, local_slots=_MULTI_COPY_PER_RANK)
    runner = _make_copy_runner(rank=1, local_slots=_MULTI_COPY_SLOTS)
    _LAYER_REFUSAL_MUTATORS[case_name](runner.routed_experts)
    return runner


_APPLY_LAYER_REFUSAL_CASES: tuple[tuple[str, str], ...] = (
    ("sequence_parallel", "owner_combine_layer=False"),
    ("missing_owner_facts", "owner_combine_layer=False"),
    ("use_ep_false", "use_ep=False"),
    ("moe_tp_gt_1", "moe_tp_size=2"),
    ("has_bias", "has_bias=True"),
    ("topk_above_limit", "experts_per_token="),
    ("quant_method_none", "no quant_method"),
    ("unquantized_method", "quant method"),
    ("allow_fused_ep_false", "allow_fused_ep"),
    ("supports_expert_replicas_false", "does not support Ragged A2A copy slots"),
    ("unsized_local_slots", "holds 2 experts on rank 1, the placement 3"),
)


@pytest.mark.parametrize(
    ("case_name", "pattern"),
    _APPLY_LAYER_REFUSAL_CASES,
    ids=[case[0] for case in _APPLY_LAYER_REFUSAL_CASES],
)
def test_expert_placement_copy_apply_layer_refusals(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case_name: str,
    pattern: str,
) -> None:
    """Verify per-layer fail-closed ``expert_placement.apply`` guards."""
    _load_file(tmp_path, monkeypatch, "apply_multi.json", _MULTI_COPY_TABLE)
    monkeypatch.setenv("TPU_MOE_RAGGED_A2A", "1")
    monkeypatch.setenv("MOE_REQUANTIZE_BLOCK_SIZE", "256")
    runner = _make_disqualified_copy_runner(case_name)
    with pytest.raises(ValueError, match=pattern):
        expert_placement.apply(runner)


_HOST_MAP_ATTR = "_tpu_expert_map_host"
_HOST_MAP_SOURCE_ATTR = "_tpu_expert_map_source"
_HOST_MAP_VERSION_ATTR = "_tpu_expert_map_version"
_HOST_MAP_PATCH_ATTR = "_tpu_host_expert_map_patch"
_FACTORY_ATTR = "FusedMoEFactory"
_CALC_MAPS_ATTR = "_calculate_expert_maps"
_FACTORY_STATE_ATTR = "_FACTORY_STATE"
_APPLIED_LAYERS_ATTR = "_APPLIED_LAYERS"
_OP_SPEC_ATTR = "_ragged_a2a_op_spec"
_ATTACH_BUFFERS_ATTR = "_attach_replica_buffers"
_ARM_RAGGED_A2A_ATTR = "_arm_ragged_a2a"
_SEED_DUMMY_ATTR = "_seed_dummy_placed_weights"
_SIZE_COPY_SLOTS_ATTR = "_size_copy_slots"


class _PatchedMapManager(SimpleNamespace):
    """Test double carrying the host expert-map patch class marker."""

    _tpu_host_expert_map_patch: bool = True


def _assert_partial_placement_spec_isolation(
    placed_layer: _Experts,
    unlisted_runner: _Runner,
) -> None:
    """Verify placed vs unlisted layers produce distinct ``placed`` op specs."""
    assert expert_placement.apply(unlisted_runner) is False
    unlisted_layer = unlisted_runner.routed_experts
    assert expert_placement.applied_layer_placement(placed_layer) is not None
    assert expert_placement.applied_layer_placement(unlisted_layer) is None

    build_layer_op_spec = vars(ragged_a2a_module)["_build_layer_op_spec"]
    placed_spec = build_layer_op_spec(
        topk=2,
        activation="silu",
        scaled=True,
        placed=expert_placement.applied_layer_placement(placed_layer) is not None,
    )
    unlisted_spec = build_layer_op_spec(
        topk=2,
        activation="silu",
        scaled=True,
        placed=expert_placement.applied_layer_placement(unlisted_layer) is not None,
    )
    assert placed_spec.placed is True
    assert unlisted_spec.placed is False

    dummy_x = torch.zeros((4, 8), dtype=torch.bfloat16)
    dummy_w = torch.zeros((4, 2), dtype=torch.bfloat16)
    dummy_ids = torch.zeros((4, 2), dtype=torch.int32)
    step = RaggedA2ALayerInput(
        hidden_states=dummy_x,
        topk_weights=dummy_w,
        topk_ids=dummy_ids,
        activation="silu",
        scaled=False,
    )
    for lay, expected_placed in ((placed_layer, True), (unlisted_layer, False)):
        lay.w13_weight = torch.nn.Parameter(torch.zeros((1,)), requires_grad=False)
        lay.w2_weight = torch.nn.Parameter(torch.zeros((1,)), requires_grad=False)
        lay.register_buffer(
            EXPERTS_START_ATTR, torch.tensor(0, dtype=torch.int32), persistent=False
        )
        spec = build_layer_op_spec(
            topk=2,
            activation="silu",
            scaled=False,
            placed=expert_placement.applied_layer_placement(lay) is not None,
        )
        setattr(lay.quant_method, _OP_SPEC_ATTR, spec)
        _, _, opts = build_ragged_a2a_call(lay.quant_method, lay, step)
        assert opts.placed is expected_placed


def _assert_nvfp4_copy_slot_arm_refusal(
    layer: _Experts,
) -> None:
    """Verify NVFP4 ``_arm_ragged_a2a`` fails closed when copy slots cannot arm."""
    arm_fn = VllmNvfp4MoEMethod.__dict__[_ARM_RAGGED_A2A_ATTR]
    with pytest.raises(ValueError, match="cannot arm for this layer"):
        arm_fn(layer.quant_method, layer, "silu", served_by_other_kernel=True)
    assert ragged_a2a_supported(layer.quant_method) is False


def test_expert_placement_multi_copy_apply_and_router_permutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check successful multi-copy ``apply``, host cache sync, and router permute.

    Args:
        tmp_path: Temporary directory for JSON placement files.
        monkeypatch: Pytest monkeypatch fixture for environment isolation.
    """
    placement = _load_file(tmp_path, monkeypatch, "apply_multi.json", _MULTI_COPY_TABLE)
    monkeypatch.setenv("TPU_MOE_RAGGED_A2A", "1")
    monkeypatch.setenv("MOE_REQUANTIZE_BLOCK_SIZE", "256")

    valid_runner = _make_copy_runner(rank=1, local_slots=_MULTI_COPY_SLOTS, bias=True)
    orig_mgr = valid_runner.routed_experts.expert_map_manager
    mgr = _PatchedMapManager(**vars(orig_mgr))
    valid_runner.routed_experts.expert_map_manager = mgr
    orig_weight = valid_runner.gate.weight.detach().clone()
    assert valid_runner.gate.bias is not None
    orig_bias = valid_runner.gate.bias.detach().clone()
    orig_score_bias = (
        valid_runner.routed_experts.e_score_correction_bias.detach().clone()
    )

    assert expert_placement.apply(valid_runner) is True
    layer = valid_runner.routed_experts
    expected_map = [-1, -1, 1, -1, -1, 0, -1, 2]
    # Rank 1 holds primaries [5, 2] at slots 0, 1 and copy [7] at slot 2.
    assert layer.get_buffer("_expert_map").tolist() == expected_map
    assert mgr.__dict__[_HOST_MAP_ATTR] == expected_map
    expected_dev_map = mgr.__dict__["_expert_map"]
    assert mgr.__dict__[_HOST_MAP_SOURCE_ATTR] is expected_dev_map
    assert mgr.__dict__[_HOST_MAP_VERSION_ATTR] == int(
        operator.attrgetter("_version")(expected_dev_map)
    )
    assert expert_placement.fetch_filter_ids(
        "layers.3.ffn.experts.7.w1.weight"
    ) == frozenset({5, 2, 7})
    prim_order = placement.primary_order(_MULTI_COPY_LAYER)
    assert prim_order == ORDER
    assert len(placement.slot_order(_MULTI_COPY_LAYER)) == (
        _MULTI_COPY_SHARDS * _MULTI_COPY_SLOTS
    )
    assert expert_placement.expert_order(layer) == prim_order

    # Partial-placement unlisted layer receives placed=False vs layer 3 placed=True.
    unlisted_runner = _make_copy_runner(
        rank=1, local_slots=_MULTI_COPY_PER_RANK, layer_idx=4, bias=False
    )
    _assert_partial_placement_spec_isolation(layer, unlisted_runner)
    _assert_nvfp4_copy_slot_arm_refusal(layer)

    expert_placement.permute_routers(_model(valid_runner))
    rows = list(prim_order)
    torch.testing.assert_close(valid_runner.gate.weight.detach(), orig_weight[rows])
    torch.testing.assert_close(valid_runner.gate.bias.detach(), orig_bias[rows])
    torch.testing.assert_close(
        layer.e_score_correction_bias.detach(), orig_score_bias[rows]
    )
    expert_placement.check_routers_permuted()

    # Hash-routed layer renumbers hash_indices_table strictly in primary slot space.
    expert_placement.reset_model_state()
    hash_runner = _make_copy_runner(
        rank=2, local_slots=_MULTI_COPY_SLOTS, hash_layer=True, bias=False
    )
    orig_hash = hash_runner.routed_experts.hash_indices_table.detach().clone()
    assert orig_hash.shape == (_HASH_VOCAB, 2)
    assert expert_placement.apply(hash_runner) is True
    expert_placement.permute_routers(_model(hash_runner))
    slot_tbl = placement.slot_table(_MULTI_COPY_LAYER)
    assert hash_runner.routed_experts.hash_indices_table.tolist() == [
        [slot_tbl[e] for e in row] for row in orig_hash.tolist()
    ]
    expert_placement.check_routers_permuted()


def test_expert_placement_replica_plan_and_primary_slots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ``primary_to_physical_slots``, ``replica_slots_array``, and plan table.

    Args:
        tmp_path: Temporary directory for JSON placement files.
        monkeypatch: Pytest monkeypatch fixture for environment isolation.
    """
    primary_ranks = [
        [15, 0, 10, 5],
        [1, 14, 6, 11],
        [12, 2, 7, 13],
        [3, 8, 9, 4],
    ]
    copy_ranks = [[1, 12], [15, 3], [15, 1], [15, 12]]
    num_experts = 16
    num_shards = 4
    per_rank = 4
    copies = 2
    slots_per_rank = per_rank + copies
    inst_slot_offset = 8
    held_row_offset = 16
    group_row_offset = 32
    plan_lanes = 128

    placement = _load_file(
        tmp_path,
        monkeypatch,
        "replica_plan.json",
        {
            "experts": num_experts,
            "shards": num_shards,
            "copies_per_rank": copies,
            "layers": {
                "3": [
                    [*prim, *extra]
                    for prim, extra in zip(primary_ranks, copy_ranks, strict=True)
                ]
            },
        },
    )
    assert placement.per_rank == per_rank
    assert placement.slots_per_rank == slots_per_rank

    primary_ids = jnp.array([-1, *range(num_experts)], dtype=jnp.int32)
    phys_ids = primary_to_physical_slots(
        primary_ids, primary_per_rank=per_rank, copies_per_rank=copies
    )
    expected_phys = [
        -1,
        *[
            (idx // per_rank) * slots_per_rank + (idx % per_rank)
            for idx in range(num_experts)
        ],
    ]
    assert phys_ids.tolist() == expected_phys

    replica_slots = placement.replica_slots_array(_MULTI_COPY_LAYER)
    assert replica_slots.shape == (_REPLICA_ROWS, num_shards * copies)
    assert replica_slots.dtype == np.int32
    phys_by_expert = {
        expert: (slot // per_rank) * slots_per_rank + (slot % per_rank)
        for expert, slot in enumerate(placement.slot_table(_MULTI_COPY_LAYER))
    }
    expected_own = [
        r * slots_per_rank + per_rank + c
        for r in range(num_shards)
        for c in range(copies)
    ]
    expected_prim = [phys_by_expert[e] for extra in copy_ranks for e in extra]
    assert replica_slots[0].tolist() == expected_own
    assert replica_slots[1].tolist() == expected_prim
    assert replica_slots[2].tolist() == [1, 1, 1, 1, 2, 2, 3, 2]

    assert placement.replica_plan_refusal_reason(_MULTI_COPY_LAYER) is None
    plan = placement.replica_plan_for_layer(_MULTI_COPY_LAYER)
    expected_plan = replica_plan_table(
        replica_slots, slots_per_rank=slots_per_rank, ep_size=num_shards
    )
    assert plan.shape == REPLICA_PLAN_SHAPE
    assert plan.dtype == np.int32
    np.testing.assert_array_equal(plan, expected_plan)
    for expert_id, expected_ranks in (
        (15, [0, 1, 2, 3]),
        (1, [1, 0, 2]),
        (12, [2, 0, 3]),
        (3, [3, 1]),
    ):
        prim_phys = phys_by_expert[expert_id]
        gid = int(
            plan[group_row_offset + prim_phys // plan_lanes, prim_phys % plan_lanes]
        )
        assert gid >= 0
        ranks_row = [int(r) for r in plan[:8, gid] if int(r) >= 0]
        slots_row = [
            int(s) for s in plan[inst_slot_offset:held_row_offset, gid] if int(s) >= 0
        ]
        assert ranks_row == expected_ranks
        assert slots_row[0] == prim_phys


def _make_real_map_manager(
    ep_rank: int,
    *,
    ep_size: int = _MULTI_COPY_SHARDS,
    global_num_experts: int = _MULTI_COPY_EXPERTS,
) -> ExpertMapManager:
    """Build a real vLLM ``ExpertMapManager`` on CPU for placement hook checks."""
    dp_size = max(1, ep_size // 2)
    parallel_cfg = FusedMoEParallelConfig(
        tp_size=1,
        pcp_size=1,
        dp_size=dp_size,
        ep_size=ep_size,
        tp_rank=0,
        pcp_rank=0,
        dp_rank=ep_rank // max(1, ep_size // dp_size),
        ep_rank=ep_rank,
        sp_size=1,
        use_ep=True,
        all2all_backend="allgather_reducescatter",
        enable_eplb=False,
    )
    return ExpertMapManager(
        max_num_batched_tokens=32,
        top_k=2,
        global_num_experts=global_num_experts,
        num_redundant_experts=0,
        num_expert_group=None,
        moe_parallel_config=parallel_cfg,
        placement_strategy="linear",
        enable_eplb=False,
    )


def _assert_hook_manager_sizing(
    wrapped: object,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify real ``ExpertMapManager`` sizing and fused-shared refusal via hook."""
    rank_layout = [[7, 0, 1], [5, 2, 7], [1, 6, 7], [3, 4, 5]]
    _load_file(
        tmp_path,
        monkeypatch,
        "hook_copy.json",
        {
            "experts": _MULTI_COPY_EXPERTS,
            "shards": _MULTI_COPY_SHARDS,
            "copies_per_rank": _MULTI_COPY_COPIES,
            "layers": {"3": rank_layout},
        },
    )
    assert callable(wrapped)
    for ep_rank, held in enumerate(rank_layout):
        placed_mgr = wrapped(ep_rank, prefix="model.layers.3.ffn.experts")
        assert isinstance(placed_mgr, ExpertMapManager)
        assert placed_mgr.local_num_experts == _MULTI_COPY_SLOTS
        expected_host = [
            held.index(expert_id) if expert_id in held else -1
            for expert_id in range(_MULTI_COPY_EXPERTS)
        ]
        # Verify host cache sync immediately after hook sizing, before any
        # lazy refresh inside map_global_to_local.
        placed_dev_map = placed_mgr.__dict__["_expert_map"]
        assert placed_mgr.__dict__[_HOST_MAP_ATTR] == expected_host
        assert placed_mgr.__dict__[_HOST_MAP_SOURCE_ATTR] is placed_dev_map
        assert placed_mgr.__dict__[_HOST_MAP_VERSION_ATTR] == int(
            operator.attrgetter("_version")(placed_dev_map)
        )
        for expert_id, expected_local in enumerate(expected_host):
            assert placed_mgr.map_global_to_local(expert_id) == expected_local

        unlisted_mgr = wrapped(ep_rank, prefix="model.layers.4.ffn.experts")
        assert isinstance(unlisted_mgr, ExpertMapManager)
        assert unlisted_mgr.local_num_experts == _MULTI_COPY_PER_RANK

    # Mesh-size mismatches (ep_size or global_num_experts) and fused shared
    # experts must fail closed before resizing _local_num_experts.
    size_copy_slots = expert_placement.__dict__[_SIZE_COPY_SLOTS_ATTR]
    bad_ep_mgr = _make_real_map_manager(ep_rank=0, ep_size=2)
    orig_ep_local = bad_ep_mgr.local_num_experts
    with pytest.raises(ValueError, match="4 ranks x 8 experts"):
        size_copy_slots(bad_ep_mgr, "model.layers.3.ffn.experts")
    assert bad_ep_mgr.local_num_experts == orig_ep_local

    bad_experts_mgr = _make_real_map_manager(
        ep_rank=0, global_num_experts=_MULTI_COPY_EXPERTS * 2
    )
    orig_exp_local = bad_experts_mgr.local_num_experts
    with pytest.raises(ValueError, match="4 ranks x 8 experts"):
        size_copy_slots(bad_experts_mgr, "model.layers.3.ffn.experts")
    assert bad_experts_mgr.local_num_experts == orig_exp_local

    fused_mgr = _make_real_map_manager(ep_rank=0)
    fused_mgr.num_fused_shared_experts = 1
    orig_local = fused_mgr.local_num_experts
    with pytest.raises(ValueError, match="fuses shared experts"):
        size_copy_slots(fused_mgr, "model.layers.3.ffn.experts")
    assert fused_mgr.local_num_experts == orig_local


def _assert_late_import_refresh(
    monkeypatch: pytest.MonkeyPatch,
    original_factory: object,
) -> None:
    """Verify ``refresh_copy_slot_hook`` rebinds a late-imported module."""
    late_mod = types.ModuleType("_test_late_factory_mod")
    setattr(late_mod, _FACTORY_ATTR, original_factory)
    monkeypatch.setitem(sys.modules, "_test_late_factory_mod", late_mod)
    expert_placement.refresh_copy_slot_hook()
    assert late_mod.__dict__[_FACTORY_ATTR] is fused_moe_layer_module.FusedMoEFactory


def test_copy_slot_hook_sizing_and_host_cache_sync(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Ragged-A2A gating, deferred install, and real ``ExpertMapManager`` sizing.

    Args:
        tmp_path: Temporary directory for JSON placement files.
        monkeypatch: Pytest monkeypatch fixture for environment isolation.
    """
    orig_calc = emm_module.ExpertMapManager.__dict__[_CALC_MAPS_ATTR]
    while bool(orig_calc.__dict__.get("_tpu_copy_slot_hook", False)):
        orig_calc = orig_calc.__dict__["__wrapped__"]
    factory_state = expert_placement.__dict__[_FACTORY_STATE_ATTR]
    seen_prefixes: list[str] = []

    def _recording_factory(
        ep_rank: int | None, prefix: str = "", *, fail: bool = False
    ) -> ExpertMapManager | str:
        """Record active thread-local prefix and optionally build a map manager."""
        seen_prefixes.append(str(factory_state.__dict__.get("prefix", "")))
        if fail:
            msg = "factory boom"
            raise RuntimeError(msg)
        if ep_rank is None:
            return prefix
        return _make_real_map_manager(ep_rank)

    def _calc_with_host_cache(self: ExpertMapManager) -> None:
        """Run original map calculation and populate host cache like the registry."""
        orig_calc(self)
        dev_map = self.__dict__["_expert_map"]
        setattr(self, _HOST_MAP_SOURCE_ATTR, dev_map)
        setattr(
            self, _HOST_MAP_VERSION_ATTR, int(operator.attrgetter("_version")(dev_map))
        )
        setattr(self, _HOST_MAP_ATTR, dev_map.tolist())

    monkeypatch.setattr(fused_moe_layer_module, _FACTORY_ATTR, _recording_factory)
    monkeypatch.setattr(fused_moe_pkg, _FACTORY_ATTR, _recording_factory)
    monkeypatch.setattr(
        emm_module.ExpertMapManager, _CALC_MAPS_ATTR, _calc_with_host_cache
    )
    monkeypatch.setattr(
        emm_module.ExpertMapManager, _HOST_MAP_PATCH_ATTR, True, raising=False
    )

    monkeypatch.delenv("TPU_EXPERT_PLACEMENT", raising=False)
    monkeypatch.setenv("TPU_MOE_RAGGED_A2A", "1")
    assert expert_placement.install_copy_slot_hook() is False

    # With TPU_MOE_RAGGED_A2A=0, hook returns False with zero factory mutation.
    monkeypatch.setenv("TPU_EXPERT_PLACEMENT", str(tmp_path / "missing_yet.json"))
    monkeypatch.setenv("TPU_MOE_RAGGED_A2A", "0")
    assert expert_placement.install_copy_slot_hook() is False
    assert fused_moe_layer_module.FusedMoEFactory is _recording_factory
    assert (
        emm_module.ExpertMapManager.__dict__[_CALC_MAPS_ATTR] is _calc_with_host_cache
    )

    # Deferred install must succeed without opening the placement file at activation.
    monkeypatch.setenv("TPU_MOE_RAGGED_A2A", "1")
    monkeypatch.setitem(sys.modules, "_test_non_module_sentinel_entry", object())
    alias_mod = types.ModuleType("_test_alias_factory_mod")
    setattr(alias_mod, _FACTORY_ATTR, _recording_factory)
    monkeypatch.setitem(sys.modules, "_test_alias_factory_mod", alias_mod)

    assert expert_placement.install_copy_slot_hook() is None
    assert expert_placement.install_copy_slot_hook() is None
    assert alias_mod.__dict__[_FACTORY_ATTR] is fused_moe_layer_module.FusedMoEFactory

    _assert_late_import_refresh(monkeypatch, _recording_factory)

    # Positional prefix, keyword prefix, and exception prefix restoration.
    wrapped = fused_moe_layer_module.FusedMoEFactory
    assert wrapped(None, "model.layers.3.ffn.experts") == "model.layers.3.ffn.experts"
    assert (
        wrapped(None, prefix="model.layers.5.ffn.experts")
        == "model.layers.5.ffn.experts"
    )
    with pytest.raises(RuntimeError, match="factory boom"):
        wrapped(None, prefix="model.layers.9.ffn.experts", fail=True)
    assert seen_prefixes == [
        "model.layers.3.ffn.experts",
        "model.layers.5.ffn.experts",
        "model.layers.9.ffn.experts",
    ]
    assert factory_state.__dict__.get("prefix", "") == ""
    _assert_hook_manager_sizing(wrapped, tmp_path, monkeypatch)


class _DummySeedLayer(torch.nn.Module):
    """Real ``torch.nn.Module`` holding packed NVFP4 params and scales on CPU."""

    def __init__(
        self,
        layer_name: str,
        local_slots: int,
        *,
        num_experts: int = _MULTI_COPY_EXPERTS,
        ep_size: int = _MULTI_COPY_SHARDS,
        scale_dtype: torch.dtype = torch.float8_e4m3fn,
    ) -> None:
        """Register NVFP4 packed weights and block/global scale parameters.

        Args:
            layer_name: Placed MoE layer prefix.
            local_slots: Physical expert slots on this EP rank.
            num_experts: Total logical experts in the MoE layer.
            ep_size: Expert-parallel shard count.
            scale_dtype: Dtype of the per-block E4M3 scales (``float8_e4m3fn``
                or bitcast ``uint8``).
        """
        super().__init__()
        self.layer_name = layer_name
        self.moe_config = _make_real_moe_config(
            num_experts=num_experts,
            ep_size=ep_size,
            local_slots=local_slots,
        )
        self.w13_weight = torch.nn.Parameter(
            torch.zeros((local_slots, 16, 32), dtype=torch.uint8), requires_grad=False
        )
        self.w2_weight = torch.nn.Parameter(
            torch.zeros((local_slots, 32, 8), dtype=torch.uint8), requires_grad=False
        )
        self.w13_weight_scale = torch.nn.Parameter(
            torch.zeros((local_slots, 16, 4), dtype=scale_dtype),
            requires_grad=False,
        )
        self.w2_weight_scale = torch.nn.Parameter(
            torch.zeros((local_slots, 32, 1), dtype=scale_dtype),
            requires_grad=False,
        )
        self.w13_weight_scale_2 = torch.nn.Parameter(
            torch.zeros((local_slots, 2), dtype=torch.float32), requires_grad=False
        )
        self.w2_weight_scale_2 = torch.nn.Parameter(
            torch.zeros((local_slots,), dtype=torch.float32), requires_grad=False
        )


def _assert_unbalanced_attach_fallback(
    unbal_placement: expert_placement.Placement,
    unbal_copies_per_rank: int,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify ``_attach_replica_buffers`` fallbacks on unbalanced/unsupported plans."""
    attach_buffers = VllmNvfp4MoEMethod.__dict__[_ATTACH_BUFFERS_ATTR].__func__
    unlisted_lay = _DummySeedLayer("model.layers.5.ffn.experts", _MULTI_COPY_PER_RANK)
    assert attach_buffers(unlisted_lay, None) == (False, False, 0)
    assert unlisted_lay.get_buffer(EXPERT_REPLICAS_ATTR) is None
    assert unlisted_lay.get_buffer(EXPERT_REPLICA_PLAN_ATTR) is None

    ep_rank = 2
    unbal_lay = _DummySeedLayer(
        "model.layers.3.ffn.experts",
        unbal_placement.slots_per_rank,
        num_experts=unbal_placement.experts,
        ep_size=unbal_placement.shards,
    )
    supported_mesh = SimpleNamespace(shape={DP_AXIS: 2, TP_AXIS: 2})
    monkeypatch.setattr(ragged_a2a_module, "get_dp_tp_mesh", lambda: supported_mesh)
    caplog.clear()
    assert attach_buffers(unbal_lay, (unbal_placement, 3, ep_rank)) == (
        True,
        False,
        unbal_copies_per_rank,
    )
    assert int(unbal_lay.get_buffer("_experts_start").item()) == (
        ep_rank * unbal_placement.slots_per_rank
    )
    rep_buf = unbal_lay.get_buffer(EXPERT_REPLICAS_ATTR)
    assert rep_buf is not None
    assert list(rep_buf.shape) == [
        _REPLICA_ROWS,
        unbal_placement.shards * unbal_copies_per_rank,
    ]
    assert unbal_lay.get_buffer(EXPERT_REPLICA_PLAN_ATTR) is None
    assert "falling back to static replica routing" in caplog.text

    # Non-power-of-two tp_size puts the mesh outside exchange_plan.
    unsupported_mesh = SimpleNamespace(shape={DP_AXIS: 4, TP_AXIS: 3})
    monkeypatch.setattr(ragged_a2a_module, "get_dp_tp_mesh", lambda: unsupported_mesh)
    caplog.clear()
    assert attach_buffers(unbal_lay, (unbal_placement, 3, ep_rank)) == (
        True,
        False,
        unbal_copies_per_rank,
    )
    assert unbal_lay.get_buffer(EXPERT_REPLICA_PLAN_ATTR) is None
    assert "dp=4 tp=3" in caplog.text
    assert "slots_per_rank=" in caplog.text


def test_nvfp4_replica_balance_fallback_and_dummy_seeding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify unbalanced plan fallback, unsupported-geometry warning, and dummy seed.

    Args:
        tmp_path: Temporary directory for JSON placement files.
        monkeypatch: Pytest monkeypatch fixture for environment isolation.
        caplog: Pytest log capture fixture verifying fallback warnings.
    """
    # 1. Per-layer balance table refusal (>16 active instances on rank 0) on CPU.
    per_rank = 20
    unbal_experts = 80
    unbal_shards = 4
    unbal_copies_per_rank = 6
    base_prim = [
        list(range(r * per_rank, (r + 1) * per_rank)) for r in range(unbal_shards)
    ]
    unbal_copies = [
        [20, 21, 22, 23, 24, 25],
        [0, 1, 2, 3, 4, 5],
        [6, 7, 8, 9, 10, 11],
        [12, 13, 14, 15, 16, 17],
    ]
    unbal_ranks = [
        [*prim, *extra] for prim, extra in zip(base_prim, unbal_copies, strict=True)
    ]
    unbal_placement = _load_file(
        tmp_path,
        monkeypatch,
        "unbal_nvfp4.json",
        {
            "experts": unbal_experts,
            "shards": unbal_shards,
            "copies_per_rank": unbal_copies_per_rank,
            "layers": {"3": unbal_ranks, "4": unbal_ranks},
        },
    )
    for layer_idx in (3, 4):
        rep_arr = unbal_placement.replica_slots_array(layer_idx)
        assert rep_arr.shape == (_REPLICA_ROWS, unbal_shards * unbal_copies_per_rank)
        refusal = unbal_placement.replica_plan_refusal_reason(layer_idx)
        assert refusal is not None
        assert "rank 0" in refusal
        with pytest.raises(ValueError, match="rank"):
            unbal_placement.replica_plan_for_layer(layer_idx)

    _assert_unbalanced_attach_fallback(
        unbal_placement, unbal_copies_per_rank, monkeypatch, caplog
    )

    # 2. Dummy weight + per-expert scale seeding produces bitwise parity across ranks.
    rank_layout = [[7, 0, 1], [5, 2, 7], [1, 6, 7], [3, 4, 5]]
    placement = _load_file(
        tmp_path,
        monkeypatch,
        "dummy_seed.json",
        {
            "experts": _MULTI_COPY_EXPERTS,
            "shards": _MULTI_COPY_SHARDS,
            "copies_per_rank": _MULTI_COPY_COPIES,
            "layers": {"3": rank_layout},
        },
    )
    dummy_cfg = VllmConfig(
        load_config=LoadConfig(load_format="dummy"),
        device_config=DeviceConfig(device="cpu"),
    )
    seed_dummy = VllmNvfp4MoEMethod.__dict__[_SEED_DUMMY_ATTR]
    applied_layers = expert_placement.__dict__[_APPLIED_LAYERS_ATTR]
    seeded_layers: list[_DummySeedLayer] = []
    with set_current_vllm_config(dummy_cfg):
        for ep_rank in range(_MULTI_COPY_SHARDS):
            monkeypatch.setitem(applied_layers, 3, ep_rank)
            lay = _DummySeedLayer("model.layers.3.ffn.experts", _MULTI_COPY_SLOTS)
            method = _make_real_nvfp4_method(lay.moe_config)
            seed_dummy(method, lay)
            seeded_layers.append(lay)

    replicas = placement.replica_slots_array(3)
    for col in range(replicas.shape[1]):
        own_rank, own_local = divmod(int(replicas[0, col]), _MULTI_COPY_SLOTS)
        prim_rank, prim_local = divmod(int(replicas[1, col]), _MULTI_COPY_SLOTS)
        for attr in (
            "w13_weight",
            "w2_weight",
            "w13_weight_scale",
            "w2_weight_scale",
            "w13_weight_scale_2",
            "w2_weight_scale_2",
        ):
            own_t = (
                seeded_layers[own_rank]
                .get_parameter(attr)[own_local : own_local + 1]
                .view(torch.uint8)
            )
            prim_t = (
                seeded_layers[prim_rank]
                .get_parameter(attr)[prim_local : prim_local + 1]
                .view(torch.uint8)
            )
            assert torch.equal(own_t, prim_t), (attr, col)
    # Distinct experts must receive distinct seeded weights and scales.
    assert not torch.equal(
        seeded_layers[0].w13_weight[0:1].view(torch.uint8),
        seeded_layers[0].w13_weight[1:2].view(torch.uint8),
    )
    assert not torch.equal(
        seeded_layers[0].w13_weight_scale[0:1].view(torch.uint8),
        seeded_layers[0].w13_weight_scale[1:2].view(torch.uint8),
    )


def _seed_dummy_rank_layers(
    monkeypatch: pytest.MonkeyPatch,
    scale_dtype: torch.dtype,
) -> list[_DummySeedLayer]:
    """Seed all EP ranks of layer 3 under ``load_format='dummy'``."""
    dummy_cfg = VllmConfig(
        load_config=LoadConfig(load_format="dummy"),
        device_config=DeviceConfig(device="cpu"),
    )
    seed_dummy = VllmNvfp4MoEMethod.__dict__[_SEED_DUMMY_ATTR]
    applied_layers = expert_placement.__dict__[_APPLIED_LAYERS_ATTR]
    layers: list[_DummySeedLayer] = []
    with set_current_vllm_config(dummy_cfg):
        for ep_rank in range(_MULTI_COPY_SHARDS):
            monkeypatch.setitem(applied_layers, 3, ep_rank)
            lay = _DummySeedLayer(
                "model.layers.3.ffn.experts",
                _MULTI_COPY_SLOTS,
                scale_dtype=scale_dtype,
            )
            seed_dummy(_make_real_nvfp4_method(lay.moe_config), lay)
            layers.append(lay)
    return layers


def test_nvfp4_dummy_seeding_uint8_e4m3_scales(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify dummy seeding writes bitcast E4M3FN bytes for ``uint8`` scales."""
    rank_layout = [[7, 0, 1], [5, 2, 7], [1, 6, 7], [3, 4, 5]]
    placement = _load_file(
        tmp_path,
        monkeypatch,
        "dummy_seed_u8.json",
        {
            "experts": _MULTI_COPY_EXPERTS,
            "shards": _MULTI_COPY_SHARDS,
            "copies_per_rank": _MULTI_COPY_COPIES,
            "layers": {"3": rank_layout},
        },
    )
    fp8_layers = _seed_dummy_rank_layers(monkeypatch, torch.float8_e4m3fn)
    u8_layers = _seed_dummy_rank_layers(monkeypatch, torch.uint8)
    expected_scales = {0.25, 0.5, 0.75, 1.0}
    min_distinct_scales = 1

    for fp8_lay, u8_lay in zip(fp8_layers, u8_layers, strict=True):
        for attr in ("w13_weight_scale", "w2_weight_scale"):
            fp8_param = fp8_lay.get_parameter(attr)
            u8_param = u8_lay.get_parameter(attr)
            assert u8_param.dtype == torch.uint8
            assert torch.equal(u8_param.data, fp8_param.data.view(torch.uint8))
            decoded = {
                float(v)
                for v in u8_param.data.view(torch.float8_e4m3fn)
                .to(torch.float32)
                .flatten()
                .tolist()
            }
            assert decoded <= expected_scales
            assert len(decoded) > min_distinct_scales

    replicas = placement.replica_slots_array(3)
    for col in range(replicas.shape[1]):
        own_rank, own_local = divmod(int(replicas[0, col]), _MULTI_COPY_SLOTS)
        prim_rank, prim_local = divmod(int(replicas[1, col]), _MULTI_COPY_SLOTS)
        for attr in ("w13_weight_scale", "w2_weight_scale"):
            own_t = u8_layers[own_rank].get_parameter(attr)[own_local : own_local + 1]
            prim_t = u8_layers[prim_rank].get_parameter(attr)[
                prim_local : prim_local + 1
            ]
            assert torch.equal(own_t, prim_t), (attr, col)


def test_nvfp4_arm_ragged_a2a_sets_placed_false_on_unlisted_layer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _arm_ragged_a2a runs real admission/arming and sets placed=False."""
    _load_file(
        tmp_path,
        monkeypatch,
        "partial_unlisted.json",
        {
            "experts": _MULTI_COPY_EXPERTS,
            "shards": _MULTI_COPY_SHARDS,
            "copies_per_rank": _MULTI_COPY_COPIES,
            "layers": {"3": [[7, 0, 1], [5, 2, 7], [1, 6, 7], [3, 4, 5]]},
        },
    )
    monkeypatch.setenv("TPU_MOE_RAGGED_A2A", "1")
    monkeypatch.setenv("MOE_REQUANTIZE_BLOCK_SIZE", "128")
    cpu_cfg = VllmConfig(device_config=DeviceConfig(device="cpu"))
    with set_current_vllm_config(cpu_cfg):
        runner = _make_copy_runner(
            rank=0, local_slots=_MULTI_COPY_PER_RANK, layer_idx=5
        )
    assert expert_placement.apply(runner) is False
    lay = runner.routed_experts
    method = lay.quant_method
    assert isinstance(method, VllmNvfp4MoEMethod)
    captured: list[RaggedA2AOpSpec] = []

    def _record_prebuild(
        spec: RaggedA2AOpSpec, *, has_shared_experts: bool = False
    ) -> RaggedA2AOpSpec:
        """Record the built spec without requiring distributed TPU mesh init."""
        _ = has_shared_experts
        captured.append(spec)
        return spec

    monkeypatch.setattr(ragged_a2a_module, "prebuild_ragged_a2a_moe", _record_prebuild)
    VllmNvfp4MoEMethod.__dict__[_ARM_RAGGED_A2A_ATTR](
        method, lay, "silu", served_by_other_kernel=False
    )
    assert len(captured) == 1
    assert captured[0].placed is False
    assert captured[0].replicas is False
    assert captured[0].copies_per_rank == 0
    assert ragged_a2a_supported(method) is True
    assert is_owner_combine_armed(lay) is True


def test_nvfp4_copies_refusal_raises_reason_without_standard_path_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify copies > 0 refusals disarm cleanly and fail closed with ValueError."""
    _load_file(
        tmp_path,
        monkeypatch,
        "copies_refusal.json",
        {
            "experts": _MULTI_COPY_EXPERTS,
            "shards": _MULTI_COPY_SHARDS,
            "copies_per_rank": _MULTI_COPY_COPIES,
            "layers": {"3": [[7, 0, 1], [5, 2, 7], [1, 6, 7], [3, 4, 5]]},
        },
    )
    monkeypatch.setenv("TPU_MOE_RAGGED_A2A", "1")
    monkeypatch.setenv("MOE_REQUANTIZE_BLOCK_SIZE", "256")
    cpu_cfg = VllmConfig(device_config=DeviceConfig(device="cpu"))
    with set_current_vllm_config(cpu_cfg):
        runner = _make_copy_runner(rank=0, local_slots=_MULTI_COPY_SLOTS)
        assert expert_placement.apply(runner) is True
    lay = runner.routed_experts
    method = lay.quant_method
    assert isinstance(method, VllmNvfp4MoEMethod)
    # Pre-arm sentinel state to prove real disarm_ragged_a2a clears both sides.
    setattr(method, RAGGED_A2A_OP_SPEC_ATTR, RaggedA2AOpSpec(topk=2, activation="silu"))
    setattr(lay, OWNER_COMBINE_ATTR, True)
    caplog.clear()
    with pytest.raises(ValueError, match="served_by_other_kernel=True"):
        VllmNvfp4MoEMethod.__dict__[_ARM_RAGGED_A2A_ATTR](
            method, lay, "silu", served_by_other_kernel=True
        )
    assert "staying on standard path" not in caplog.text
    assert ragged_a2a_supported(method) is False
    assert is_owner_combine_armed(lay) is False

    # Unsupported mesh topology (e.g. stages > 1 -> NotImplementedError in
    # get_dp_tp_mesh) propagates NotImplementedError and leaves layer disarmed.
    lay.w13_weight = torch.nn.Parameter(torch.zeros((1,)), requires_grad=False)
    setattr(method, RAGGED_A2A_OP_SPEC_ATTR, RaggedA2AOpSpec(topk=2, activation="silu"))
    setattr(lay, OWNER_COMBINE_ATTR, True)

    def _reject_mesh() -> object:
        """Simulate multi-stage pipeline mesh rejection."""
        msg = "TPU_MOE_RAGGED_A2A needs a rank-aligned DP x TP layout: stages=2"
        raise NotImplementedError(msg)

    monkeypatch.setattr(ragged_a2a_module, "get_dp_tp_mesh", _reject_mesh)
    with pytest.raises(NotImplementedError, match="stages=2"):
        VllmNvfp4MoEMethod.__dict__[_ARM_RAGGED_A2A_ATTR](
            method, lay, "silu", served_by_other_kernel=False
        )
    assert ragged_a2a_supported(method) is False
    assert is_owner_combine_armed(lay) is False

    # Chunked pipelined collectives also propagate NotImplementedError cleanly.
    valid_mesh = SimpleNamespace(shape={DP_AXIS: 2, TP_AXIS: 2})
    monkeypatch.setattr(ragged_a2a_module, "get_dp_tp_mesh", lambda: valid_mesh)
    monkeypatch.setenv("TPU_MOE_COLLECTION_CHUNK_SIZE", "128")
    setattr(method, RAGGED_A2A_OP_SPEC_ATTR, RaggedA2AOpSpec(topk=2, activation="silu"))
    setattr(lay, OWNER_COMBINE_ATTR, True)
    with pytest.raises(NotImplementedError, match="TPU_MOE_COLLECTION_CHUNK_SIZE"):
        VllmNvfp4MoEMethod.__dict__[_ARM_RAGGED_A2A_ATTR](
            method, lay, "silu", served_by_other_kernel=False
        )
    assert ragged_a2a_supported(method) is False
    assert is_owner_combine_armed(lay) is False


def test_replica_plan_refusal_reason_matches_table_limits() -> None:
    """Verify ``replica_plan_refusal_reason`` covers slots, groups, and rank caps."""
    # 1. Total physical slots > 1024 (16 ranks * 65 slots = 1040).
    over_slots_ranks = [
        [*range(r * 64, (r + 1) * 64), ((r + 1) % 16) * 64] for r in range(16)
    ]
    over_slots = expert_placement.parse(
        {
            "experts": 1024,
            "shards": 16,
            "copies_per_rank": 1,
            "layers": {"3": over_slots_ranks},
        }
    )
    slots_reason = over_slots.replica_plan_refusal_reason(3)
    assert slots_reason is not None
    assert "1024" in slots_reason
    with pytest.raises(ValueError, match="1024"):
        over_slots.replica_plan_for_layer(3)

    # 2. Distinct replicated experts > 128 (32 ranks * 5 distinct copies = 160).
    over_groups_ranks = [
        [
            *range(r * 10, (r + 1) * 10),
            *[((r + 1) % 32) * 10 + k for k in range(5)],
        ]
        for r in range(32)
    ]
    over_groups = expert_placement.parse(
        {
            "experts": 320,
            "shards": 32,
            "copies_per_rank": 5,
            "layers": {"3": over_groups_ranks},
        }
    )
    groups_reason = over_groups.replica_plan_refusal_reason(3)
    assert groups_reason is not None
    assert "128" in groups_reason
    with pytest.raises(ValueError, match="128"):
        over_groups.replica_plan_for_layer(3)
