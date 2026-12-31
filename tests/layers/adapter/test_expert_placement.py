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

import functools
import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from vllm.config import set_current_vllm_config
from vllm.distributed import parallel_state
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    MoEActivation,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.expert_map_manager import ExpertMapManager

import vllm_torchtpu
from vllm_torchtpu import model_loader_patches
from vllm_torchtpu.layers.adapter import expert_placement, moe_routing
from vllm_torchtpu.layers.adapter.custom_ops.routed_experts import VllmRoutedExperts
from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8Config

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


# ---- copy slots ----

VALIDATION = (
    Path(expert_placement.__file__).resolve().parents[2]
    / "models"
    / "qwen3_5"
    / "validation"
)
DP8_TABLE = VALIDATION / "expert_placement_dp8_ep8.json"
TP8_TABLE = VALIDATION / "expert_placement_tp8_ep8_agentx_corr_c32.json"
LAYER = "model.layers.3.mlp.experts"


def _copies_table(copy_order=True):
    """ORDER's ranks, each with one copy: rank 0 copies expert 1 (rank 1's),
    rank 1 copies expert 7 (rank 0's)."""
    table = _table(layers={"3": [[*ORDER[:4], 1], [*ORDER[4:], 7]]})
    table["copies_per_rank"] = 1
    if copy_order:
        table["copy_order"] = {"3": [7, 1]}
    return table


def _use_table(tmp_path, monkeypatch, table):
    path = tmp_path / "placement.json"
    path.write_text(json.dumps(table))
    monkeypatch.setenv("TPU_EXPERT_PLACEMENT", str(path))


@pytest.mark.parametrize(
    "table",
    [_table(), json.loads(DP8_TABLE.read_text())],
    ids=["small", "qwen3_5_dp8_ep8"],
)
def test_a_table_without_copies_has_no_copy_slots(table):
    placement = expert_placement.parse(table)
    assert placement.copies_per_rank == 0 and placement.copy_order == {}
    assert placement.slots_per_rank == placement.per_rank
    for layer, ranks in placement.layers.items():
        assert placement.slot_order(layer) == tuple(e for held in ranks for e in held)


def test_copy_slots_extend_the_primaries():
    placement = expert_placement.parse(_copies_table())
    assert (placement.per_rank, placement.slots_per_rank) == (4, 5)
    # The router's slot numbering sees the primaries only.
    assert placement.slot_order(3) == ORDER
    assert placement.slot_table(3) == SLOT
    gid, prim, copy = placement.holder_tables(3, 0)
    assert gid == [0, 1, 2, 3, 4]  # rank 0's slots, the copy of expert 1 last
    assert prim == [0, 0, 0, 0, 1, 1, 1, 1]
    # Expert 7 (id 0) has its copy on rank 1, expert 1 (id 4) on rank 0.
    assert copy == [1, -1, -1, -1, 0, -1, -1, -1]
    assert placement.holder_tables(3, 1)[0] == [4, 5, 6, 7, 0]


def test_hot_order_follows_copy_order_else_rank_order():
    assert expert_placement.parse(_copies_table()).hot_order(3) == [0, 4]
    assert expert_placement.parse(_copies_table(copy_order=False)).hot_order(3) == [
        4,
        0,
    ]


@pytest.mark.parametrize(
    "change,match",
    [
        ({"copies_per_rank": True}, "copies_per_rank"),
        ({"copies_per_rank": -1}, "copies_per_rank"),
        ({"copies_per_rank": "1"}, "copies_per_rank"),
        ({"layers": {"3": [[7, 0, 5, 2], [1, 6, 3, 4]]}}, "ranks of 5"),
        ({"layers": {"3": [[7, 0, 5, 2, 0], [1, 6, 3, 4, 7]]}}, "own primary"),
        ({"layers": {"3": [[7, 0, 5, 2, 8], [1, 6, 3, 4, 7]]}}, "outside"),
        ({"layers": {"3": [[7, 0, 5, 2, 1], [1, 6, 3, 4, 0]]}}, "copy_order"),
        ({"layers": {"3": [[7, 0, 5, 2, 6], [1, 6, 3, 4, 6]]}}, "own primary"),
        ({"copy_order": {"3": [7]}}, "exactly the layer"),
        ({"copy_order": {"4": [7, 1]}}, "does not place"),
        ({"copy_order": [7, 1]}, "must be an object"),
        ({"layers": {"3": [[7, 0, 5, 2, 1], [7, 6, 3, 4, 2]]}}, "exactly once"),
    ],
)
def test_malformed_copy_tables_are_refused(change, match):
    with pytest.raises(ValueError, match=match):
        expert_placement.parse({**_copies_table(), **change})


def test_a_copied_expert_has_one_copy():
    """Three ranks of two primaries and one copy: expert 4 (rank 2's) may be
    copied once, not on both other ranks."""
    table = {
        "experts": 6,
        "shards": 3,
        "copies_per_rank": 1,
        "layers": {"3": [[0, 1, 4], [2, 3, 5], [4, 5, 0]]},
    }
    expert_placement.parse(table)
    table["layers"]["3"][1][2] = 4
    with pytest.raises(ValueError, match="copies an expert twice"):
        expert_placement.parse(table)


def _canonical_digest(table: dict) -> str:
    """The data that defines a placement: shape, per-layer rank lists and copy
    order. The constants below are this digest of the two tables the measured
    runs read, computed from those files in their original format (before they
    were carried into this directory), so the tables here hold the same
    placements."""
    per_rank = table["experts"] // table["shards"]
    order = table.get("copy_order", {})
    canonical = {
        "experts": table["experts"],
        "shards": table["shards"],
        "slots_per_rank": per_rank + table.get("copies_per_rank", 0),
        "primaries_per_rank": per_rank,
        "layers": {
            str(int(n)): {
                "cores": ranks,
                "copy_order": [int(e) for e in order.get(n, [])],
            }
            for n, ranks in table["layers"].items()
        },
    }
    blob = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


MEASURED_RUN_DIGESTS = {
    DP8_TABLE: "da314f13b961c219b6a4d6d95dbf32cf0a88dbf66a7b84ec2f1491085e510232",
    TP8_TABLE: "d75857cc53b361c11c5e85edb8bbaaec3e726b9fe8ac156b95494fd69d16b320",
}


@pytest.mark.parametrize("path", [DP8_TABLE, TP8_TABLE], ids=["dp8_ep8", "tp8"])
def test_tables_hold_the_measured_runs_placements(path):
    table = json.loads(path.read_text())
    assert _canonical_digest(table) == MEASURED_RUN_DIGESTS[path]
    expert_placement.parse(table, str(path))


def test_the_tp8_table_copies_32_experts_per_layer():
    placement = expert_placement.parse(json.loads(TP8_TABLE.read_text()))
    assert (placement.experts, placement.shards) == (512, 8)
    assert (placement.per_rank, placement.slots_per_rank) == (64, 68)
    assert sorted(placement.layers) == list(range(60))
    for layer in placement.layers:
        _, prim, copy = placement.holder_tables(layer, 0)
        copied = [v for v in range(512) if copy[v] >= 0]
        assert len(copied) == 32 == len(placement.hot_order(layer))
        assert all(copy[v] != prim[v] for v in copied)


class _ModelExperts(RoutedExperts):
    """A model's own experts class (vLLM's `routed_experts_cls`), which the
    out-of-tree swap, keyed by class name, does not replace."""


def _routed_experts(monkeypatch, name, rank, *, experts=8, shards=2, cls=None):
    """A real vLLM RoutedExperts layer of EP rank `rank` (FP8, on the host),
    built after its map manager and config, as vLLM's FusedMoEFactory builds
    it."""
    monkeypatch.setattr(
        parallel_state, "_TP", SimpleNamespace(world_size=1, rank_in_group=0)
    )
    for target in (
        "vllm.distributed.get_tensor_model_parallel_world_size",
        "vllm.distributed.parallel_state.get_tensor_model_parallel_world_size",
        "vllm.model_executor.layers.quantization.fp8."
        "get_tensor_model_parallel_world_size",
    ):
        monkeypatch.setattr(target, lambda: 1)
    parallel = FusedMoEParallelConfig(
        tp_size=1,
        pcp_size=1,
        dp_size=shards,
        ep_size=shards,
        tp_rank=0,
        pcp_rank=0,
        dp_rank=rank,
        ep_rank=rank,
        sp_size=1,
        use_ep=True,
        all2all_backend="allgather_reducescatter",
        enable_eplb=False,
    )
    manager = ExpertMapManager(
        max_num_batched_tokens=16,
        top_k=2,
        global_num_experts=experts,
        num_redundant_experts=0,
        num_expert_group=None,
        moe_parallel_config=parallel,
        placement_strategy="linear",
        enable_eplb=False,
    )
    config = FusedMoEConfig(
        num_experts=experts,
        experts_per_token=2,
        hidden_dim=128,
        intermediate_size=128,
        num_local_experts=manager.local_num_experts,
        num_logical_experts=experts,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
        routing_method=RoutingMethodType.Renormalize,
        moe_parallel_config=parallel,
        in_dtype=torch.bfloat16,
    )
    quant = VllmFp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=[128, 128],
    )
    quant.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(enable_expert_parallel=True),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(expert_dtype="fp8")),
        load_config=SimpleNamespace(load_format="auto"),
    )
    with set_current_vllm_config(quant.vllm_config):
        return (cls or RoutedExperts)(
            name, torch.bfloat16, config, quant, expert_map_manager=manager
        )


def _placed(layer):
    gate = torch.nn.Linear(128, layer.global_num_experts, bias=False)
    return expert_placement.apply(SimpleNamespace(routed_experts=layer, gate=gate))


@pytest.mark.parametrize(
    "rank, held",
    [(0, [7, 0, 5, 2, 1]), (1, [1, 6, 3, 4, 7])],
)
def test_a_copies_table_sizes_a_placed_layers_weights(
    tmp_path, monkeypatch, rank, held
):
    """vLLM's RoutedExperts(...) builds the TPU class, which gives a placed
    layer its primaries and its copy before create_weights allocates them;
    `apply` then maps the copy to the last slot."""
    _use_table(tmp_path, monkeypatch, _copies_table())
    layer = _routed_experts(monkeypatch, LAYER, rank)
    assert type(layer) is VllmRoutedExperts
    assert layer.w13_weight.shape[0] == layer.w2_weight.shape[0] == 5
    assert layer.local_num_experts == layer.moe_config.num_local_experts == 5
    assert layer.expert_map_manager.local_num_experts == 5
    assert _placed(layer)
    want = [-1] * 8
    for slot, expert in enumerate(held):
        want[expert] = slot
    assert layer._expert_map.tolist() == want
    assert expert_placement.primary_experts(layer) == 4
    assert expert_placement.expert_order(layer) == ORDER
    assert expert_placement.fetch_filter_ids("layers.3.mlp.experts.0.w1") == (
        frozenset(held)
    )


@pytest.mark.parametrize(
    "table, name",
    [(None, LAYER), ("permutation", LAYER), ("copies", "model.layers.2.mlp.experts")],
    ids=["no_table", "permutation", "unplaced_layer"],
)
def test_other_layers_and_tables_keep_vllms_slot_count(
    tmp_path, monkeypatch, table, name
):
    if table is None:
        monkeypatch.setenv("TPU_EXPERT_PLACEMENT", "")
    else:
        _use_table(
            tmp_path, monkeypatch, _copies_table() if table == "copies" else _table()
        )
    layer = _routed_experts(monkeypatch, name, rank=1)
    assert type(layer) is VllmRoutedExperts
    assert layer.w13_weight.shape[0] == 4
    assert layer.moe_config.num_local_experts == 4
    assert layer.expert_map_manager.local_num_experts == 4


def test_sizing_leaves_vllms_map_and_its_host_copy(tmp_path, monkeypatch):
    """The copy-slot count is the only change before `apply`: the map manager
    keeps the map vLLM built, so the host copy the host-lookup patch keeps for
    it stays current and the map manager's log line reads no device tensor."""
    cls = ExpertMapManager
    for attr in (
        "_calculate_expert_maps",
        "map_global_to_local",
        "get_compressed_map_string",
    ):
        monkeypatch.setattr(cls, attr, getattr(cls, attr))
    for attr in (
        "_tpu_expert_map_source",
        "_tpu_expert_map_version",
        "_tpu_expert_map_host",
        "_tpu_host_expert_map_patch",
    ):
        monkeypatch.setattr(cls, attr, None, raising=False)
    vllm_torchtpu._patch_expert_map_host_lookup()
    _use_table(tmp_path, monkeypatch, _copies_table())
    manager = _routed_experts(monkeypatch, LAYER, rank=1).expert_map_manager
    assert manager.local_num_experts == 5
    assert manager._expert_map is manager._tpu_expert_map_source
    assert manager._expert_map.tolist() == [-1, -1, -1, -1, 0, 1, 2, 3]


def test_a_layer_vllm_does_not_build_as_routed_experts_is_refused(
    tmp_path, monkeypatch
):
    """A model's own experts class keeps vLLM's 4 slots, so its weights have
    no room for the copy and `apply` refuses the layer."""
    _use_table(tmp_path, monkeypatch, _copies_table())
    layer = _routed_experts(monkeypatch, LAYER, rank=0, cls=_ModelExperts)
    assert type(layer) is _ModelExperts and layer.w13_weight.shape[0] == 4
    with pytest.raises(
        ValueError, match=r"holds 4 experts on rank 0, the placement 5 \(copy slots"
    ):
        _placed(layer)


@pytest.mark.parametrize("rank", [0, 3, 7])
def test_a_tp8_layer_holds_68_slots_with_its_copies_last(monkeypatch, rank):
    """The TP8 table: 64 primaries and 4 copies per rank, so a placed layer gets
    68 slots and `apply` maps the rank's copies to slots 64-67."""
    monkeypatch.setenv("TPU_EXPERT_PLACEMENT", str(TP8_TABLE))
    name = "language_model.model.layers.17.mlp.experts"
    layer = _routed_experts(monkeypatch, name, rank, experts=512, shards=8)
    assert layer.w13_weight.shape[0] == 68
    assert _placed(layer)
    held = expert_placement.current().ranks(17)[rank]
    expert_map = layer._expert_map.tolist()
    assert [expert_map[e] for e in held] == list(range(68))
    assert sum(slot >= 0 for slot in expert_map) == 68


def test_a_permutation_layer_gets_no_primary_count(placement_file):
    runner = _Runner(LAYER)
    assert expert_placement.apply(runner)
    assert not hasattr(runner.routed_experts, expert_placement.PRIMARY_EXPERTS_ATTR)


def _fp8_runner(name, slots):
    runner = _Runner(name)
    layer = runner.routed_experts
    layer.expert_map_manager.local_num_experts = slots
    layer.moe_config.moe_parallel_config.use_ep = True
    layer.w13_weight = torch.zeros(slots, 1, 1)
    return runner


@pytest.mark.parametrize("table", ["none", "permutation", "copies"])
def test_the_fp8_method_bounds_the_grouped_path_to_a_layers_primaries(
    tmp_path, monkeypatch, table
):
    """The FP8 method passes the grouped path the primaries `apply` recorded on
    a placed layer of a copies table, every slot of a layer the table does not
    place, and nothing without copies; the op it prebuilds takes the same, and
    the method's top-k weight dtype, so it is the op the forward looks up."""
    from vllm_torchtpu.layers.adapter.quantization import fp8

    if table == "none":
        monkeypatch.setenv("TPU_EXPERT_PLACEMENT", "")
    else:
        _use_table(
            tmp_path, monkeypatch, _copies_table() if table == "copies" else _table()
        )
    placed = _fp8_runner(LAYER, 5 if table == "copies" else 4)
    assert expert_placement.apply(placed) is (table != "none")
    unplaced = _fp8_runner("model.layers.2.mlp.experts", 4)
    prebuilt = []
    monkeypatch.setattr(
        fp8, "prebuild_fused_moe_kernel", lambda **kw: prebuilt.append(kw)
    )
    # vLLM builds one quant method per MoE layer.
    methods = [object.__new__(fp8.VllmFp8MoEMethodTPU) for _ in range(2)]
    assert methods[0]._gmm_primary_experts is None  # before the weights load
    methods[0]._tpu_topk_weights_float32 = True
    for method, runner in zip(methods, (placed, unplaced)):
        method._prebuild_grouped_path(runner.routed_experts, "silu")
    want = (4, 4) if table == "copies" else (None, None)
    assert tuple(m._gmm_primary_experts for m in methods) == want
    assert [kw["num_primary_experts"] for kw in prebuilt] == list(want)
    assert [kw["topk_weights_float32"] for kw in prebuilt] == [True, False]


@pytest.mark.parametrize("table", ["permutation", "copies"])
def test_the_grouped_op_needs_the_bound_under_copies_only_when_built(
    tmp_path, monkeypatch, table
):
    """Under a copies table an op without num_primary_experts is refused when
    it would be built; a cached op is returned without reading the table, so
    the compiled forward's lookups never reach the table read."""
    from vllm_torchtpu.layers.adapter import fused_moe

    _use_table(
        tmp_path, monkeypatch, _copies_table() if table == "copies" else _table()
    )
    monkeypatch.setattr(fused_moe, "_fused_moe_kernel_cache", {})
    built = []

    class Op:
        """Stands in for the registered custom op."""

        def __init__(self, name, fn):
            built.append(fn)

        def register_fake(self, fake):
            del fake

    monkeypatch.setattr(fused_moe.pallas, "jax_op", Op)
    get = functools.partial(
        fused_moe._get_fused_moe_custom_op,
        topk=2,
        activation="silu",
        use_ep=True,
        skip_padded_tokens=False,
        has_row_info=False,
    )
    bound = 4 if table == "copies" else None
    if table == "copies":
        with pytest.raises(ValueError, match="holds copies"):
            get()
    op = get(num_primary_experts=bound)
    assert len(built) == 1
    assert built[0].keywords["num_primary_experts"] == bound
    if table == "copies":
        # Another bound is another program and another cache entry.
        other = get(num_primary_experts=5)
        assert other is not op
        assert len(built) == 2
        assert built[1].keywords["num_primary_experts"] == 5

    def no_table_read():
        raise AssertionError("the table was read on a cached lookup")

    monkeypatch.setattr(fused_moe.expert_placement, "has_copies", no_table_read)
    assert get(num_primary_experts=bound) is op
