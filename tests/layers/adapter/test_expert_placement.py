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
import subprocess
from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu import model_loader_patches
from vllm_torchtpu.layers.adapter import expert_placement, moe_routing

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


def test_replica_placement_override_apply_and_to_slots(tmp_path, monkeypatch):
    # 8 experts, 2 shards, extra_per_rank=1 -> 5 slots per rank (10 total).
    # Expert 7 replicated on both ranks; expert 0 replicated on both ranks.
    table = {
        "experts": 8,
        "shards": 2,
        "extra_per_rank": 1,
        "layers": {"3": [[0, 1, 2, 3, 7], [0, 4, 5, 6, 7]]},
    }
    path = tmp_path / "replicas.json"
    path.write_text(json.dumps(table))
    monkeypatch.setenv("TPU_EXPERT_PLACEMENT", str(path))

    runner = _Runner("model.layers.3.ffn.experts", rank=1)
    layer = runner.routed_experts
    layer.moe_config.moe_parallel_config.use_ep = True
    layer.moe_config.moe_parallel_config.ep_size = 2
    assert expert_placement.local_num_experts_override(layer, 4) == 5
    # Non-listed layer keeps default local count.
    other = _Runner("model.layers.4.ffn.experts", rank=1).routed_experts
    other.moe_config.moe_parallel_config.use_ep = True
    other.moe_config.moe_parallel_config.ep_size = 2
    assert expert_placement.local_num_experts_override(other, 4) == 4

    # Simulate allocated weight with 5 local slots before apply().
    layer.w13_weight = torch.nn.Parameter(torch.empty(5, 3, 6), requires_grad=False)
    gate_w = runner.gate.weight.detach().clone()
    assert expert_placement.apply(runner)
    # Rank 1 holds [0, 4, 5, 6, 7] in local slots 0..4.
    assert layer._expert_map.tolist() == [0, -1, -1, -1, 1, 2, 3, 4]
    assert expert_placement.num_slots(layer) == 10
    assert expert_placement.expert_order(layer) is None
    assert expert_placement.fetch_filter_ids("layers.3.ffn.experts.0.w1") == frozenset(
        {0, 4, 5, 6, 7}
    )

    # Replica layers skip router permutation and still satisfy check_routers_permuted.
    expert_placement.permute_routers(_model(runner))
    torch.testing.assert_close(runner.gate.weight.detach(), gate_w)
    expert_placement.check_routers_permuted()

    expert_placement.register_slots_buffer(layer, device=torch.device("cpu"))
    assert layer._expert_slot_table.shape == (8, 2)
    assert layer._expert_rep_counts.tolist() == [2, 1, 1, 1, 1, 1, 1, 2]

    # Expert 0 has slots [0, 5], expert 7 has slots [4, 9], negative passes
    # through, and out-of-range non-negative ids map to -1.
    topk_ids = torch.tensor([[0, 0, -1], [0, 7, 8]], dtype=torch.int32)
    mapped = expert_placement.to_slots(layer, topk_ids)
    assert mapped.tolist() == [[0, 5, -1], [5, 4, -1]]

    # On TPU device, 2-D topk_ids routes through _eplb_to_slots_op.
    fake_tpu_ids = SimpleNamespace(device=SimpleNamespace(type="tpu"), ndim=2)
    dispatched = []

    def _stub_lut(ids, tbl, rc):
        dispatched.append((ids, tbl.shape, rc.shape))
        return torch.zeros((2, 3), dtype=torch.int32)

    monkeypatch.setattr(expert_placement, "_eplb_to_slots_op", _stub_lut)

    # Use a small wrapper to test the TPU dispatch guard in to_slots.
    class _FakeTpuTensor:
        dtype = torch.int32
        ndim = 2
        device = fake_tpu_ids.device

        def to(self, dtype):
            return self

    out = expert_placement.to_slots(layer, _FakeTpuTensor())  # type: ignore[arg-type]
    assert len(dispatched) == 1 and dispatched[0][1:] == ((8, 2), (8,))
    assert out.shape == (2, 3)


@pytest.mark.parametrize(
    "bad_layers,match",
    [
        ({"3": [[0, 1, 2, 3, 0], [4, 5, 6, 7, 1]]}, "duplicate experts"),
        ({"3": [[0, 1, 2, 3, 8], [4, 5, 6, 7, 0]]}, "out-of-range"),
        ({"3": [[0, 1, 2, 3, 4], [0, 1, 2, 3, 5]]}, "omits experts"),
    ],
)
def test_replica_parse_rejects_malformed_tables(bad_layers, match):
    table = {"experts": 8, "shards": 2, "extra_per_rank": 1, "layers": bad_layers}
    with pytest.raises(ValueError, match=match):
        expert_placement.parse(table)


@pytest.mark.parametrize(
    "use_ep,ep_size",
    [
        (False, 2),
        (True, 4),
    ],
)
def test_replica_local_num_experts_override_rejects_ep_mismatch(
    tmp_path, monkeypatch, use_ep, ep_size
):
    table = {
        "experts": 8,
        "shards": 2,
        "extra_per_rank": 1,
        "layers": {"3": [[0, 1, 2, 3, 7], [0, 4, 5, 6, 7]]},
    }
    path = tmp_path / "replicas.json"
    path.write_text(json.dumps(table))
    monkeypatch.setenv("TPU_EXPERT_PLACEMENT", str(path))

    layer = _Runner("model.layers.3.ffn.experts", rank=0).routed_experts
    layer.moe_config.moe_parallel_config.use_ep = use_ep
    layer.moe_config.moe_parallel_config.ep_size = ep_size
    with pytest.raises(ValueError, match="replica placement is for EP 2"):
        expert_placement.local_num_experts_override(layer, 4)


@pytest.mark.parametrize("with_undersized_weight", [False, True])
def test_replica_apply_rejects_undersized_or_missing_w13_weight(
    tmp_path, monkeypatch, with_undersized_weight
):
    table = {
        "experts": 8,
        "shards": 2,
        "extra_per_rank": 1,
        "layers": {"3": [[0, 1, 2, 3, 7], [0, 4, 5, 6, 7]]},
    }
    path = tmp_path / "replicas.json"
    path.write_text(json.dumps(table))
    monkeypatch.setenv("TPU_EXPERT_PLACEMENT", str(path))

    runner = _Runner("model.layers.3.ffn.experts", rank=0)
    layer = runner.routed_experts
    if with_undersized_weight:
        layer.w13_weight = torch.nn.Parameter(torch.empty(4, 3, 6), requires_grad=False)
    with pytest.raises(
        ValueError,
        match="allocated 4 local experts on rank 0, replica placement needs 5",
    ):
        expert_placement.apply(runner)


def test_replica_placement_rank1_route_and_gmm_matches_unplaced(tmp_path, monkeypatch):
    """Rank 1 of a replica table gets experts_start = ep_rank * per_rank (5),
    so route() + local GMM matches the unplaced MoE reference."""
    import torch.nn.functional as F

    from vllm_torchtpu.layers.adapter import moe_routing

    monkeypatch.setattr(moe_routing, "_ROUTER_TOPK", "sort")
    table = {
        "experts": 8,
        "shards": 2,
        "extra_per_rank": 1,
        "layers": {"3": [[0, 1, 2, 3, 7], [0, 4, 5, 6, 7]]},
    }
    path = tmp_path / "replicas.json"
    path.write_text(json.dumps(table))
    monkeypatch.setenv("TPU_EXPERT_PLACEMENT", str(path))

    torch.manual_seed(0)
    num_tokens, hidden, inter, topk = 6, 8, 4, 2
    x = torch.randn(num_tokens, hidden, dtype=torch.float32)
    w1_global = torch.randn(8, hidden, 2 * inter, dtype=torch.float32) * 0.2
    w2_global = torch.randn(8, inter, hidden, dtype=torch.float32) * 0.2

    def _build_ep_runner(rank: int):
        r = _Runner("model.layers.3.ffn.experts", rank=rank, hidden=hidden)
        layer = r.routed_experts
        layer.moe_config.moe_parallel_config.use_ep = True
        layer.moe_config.moe_parallel_config.ep_size = 2
        layer.moe_config.ep_size = 2
        layer.moe_config.ep_rank = rank
        layer.moe_config.experts_per_token = topk
        layer.global_num_experts = 8
        layer.renormalize = True
        layer.scoring_func = "softmax"
        layer.e_score_correction_bias = None
        layer.capture_fn = None
        layer._tpu_routing_counts = None
        layer.w13_weight = torch.nn.Parameter(
            torch.empty(5, hidden, 2 * inter), requires_grad=False
        )
        assert expert_placement.apply(r)
        expert_placement.register_slots_buffer(layer, device=torch.device("cpu"))
        moe_routing.register_experts_start_buffer(layer, device=torch.device("cpu"))
        return r

    r0 = _build_ep_runner(0)
    r1 = _build_ep_runner(1)
    assert int(r0.routed_experts._experts_start.item()) == 0
    assert int(r1.routed_experts._experts_start.item()) == 5

    logits = torch.randn(num_tokens, 8, dtype=torch.float32)

    def _gmm_cpu_ref(x_in, w1, w2, topk_weights, topk_ids, experts_start):
        out = torch.zeros_like(x_in)
        local_ids = topk_ids - experts_start
        for t in range(x_in.shape[0]):
            for k_i in range(topk_ids.shape[1]):
                lid = int(local_ids[t, k_i].item())
                if 0 <= lid < w1.shape[0]:
                    h = x_in[t] @ w1[lid]
                    act = F.silu(h[:inter]) * h[inter:]
                    out[t] += topk_weights[t, k_i] * (act @ w2[lid])
        return out

    # Rank 1 routes to physical slots via to_slots and runs local GMM with start=5.
    w1_r0 = w1_global[[0, 1, 2, 3, 7]]
    w2_r0 = w2_global[[0, 1, 2, 3, 7]]
    w1_r1 = w1_global[[0, 4, 5, 6, 7]]
    w2_r1 = w2_global[[0, 4, 5, 6, 7]]

    tw0, tids0 = moe_routing.route(r0.routed_experts, x, logits)
    tw1, tids1 = moe_routing.route(r1.routed_experts, x, logits)
    assert torch.equal(tw0, tw1) and torch.equal(tids0, tids1)
    # Specifically ensure slot 9 (rank 1's replica of expert 7) or slots 5..9 are hit.
    assert ((tids1 >= 5) & (tids1 <= 9)).any()

    out0 = _gmm_cpu_ref(
        x, w1_r0, w2_r0, tw0, tids0, int(r0.routed_experts._experts_start)
    )
    out1 = _gmm_cpu_ref(
        x, w1_r1, w2_r1, tw1, tids1, int(r1.routed_experts._experts_start)
    )

    # Compare against unplaced model (all 8 experts starting at 0, without placement).
    monkeypatch.delenv("TPU_EXPERT_PLACEMENT")
    unplaced = _Runner(
        "model.layers.3.ffn.experts", rank=0, hidden=hidden
    ).routed_experts
    unplaced.moe_config.moe_parallel_config.use_ep = False
    unplaced.moe_config.experts_per_token = topk
    unplaced.renormalize = True
    unplaced.scoring_func = "softmax"
    unplaced.e_score_correction_bias = None
    unplaced.capture_fn = None
    unplaced._tpu_routing_counts = None
    tw_ref, tids_ref = moe_routing.route(unplaced, x, logits)
    ref_out = _gmm_cpu_ref(x, w1_global, w2_global, tw_ref, tids_ref, 0)

    torch.testing.assert_close(out0 + out1, ref_out, rtol=1e-5, atol=1e-5)


def test_replica_placement_refuses_gateless_but_allows_route_variants(
    tmp_path, monkeypatch
):
    """Replica layers still refuse gateless runners (which may bypass route()),
    while permitting grouped top-k and custom routing that run through route()."""
    table = {
        "experts": 8,
        "shards": 2,
        "extra_per_rank": 1,
        "layers": {"3": [[0, 1, 2, 3, 7], [0, 4, 5, 6, 7]]},
    }
    path = tmp_path / "replicas.json"
    path.write_text(json.dumps(table))
    monkeypatch.setenv("TPU_EXPERT_PLACEMENT", str(path))

    gateless = _Runner("model.layers.3.ffn.experts", rank=0)
    gateless.gate = None
    gateless.routed_experts.w13_weight = torch.nn.Parameter(
        torch.empty(5, 3, 6), requires_grad=False
    )
    with pytest.raises(ValueError, match="outside the MoE layer"):
        expert_placement.apply(gateless)

    grouped = _Runner("model.layers.3.ffn.experts", rank=0)
    grouped.routed_experts.use_grouped_topk = True
    grouped.routed_experts.num_expert_group = 4
    grouped.routed_experts.w13_weight = torch.nn.Parameter(
        torch.empty(5, 3, 6), requires_grad=False
    )
    assert expert_placement.apply(grouped)

    expert_placement.reset_model_state()
    custom = _Runner("model.layers.3.ffn.experts", rank=1)
    custom.routed_experts.custom_routing_function = lambda **kw: None
    custom.routed_experts.w13_weight = torch.nn.Parameter(
        torch.empty(5, 3, 6), requires_grad=False
    )
    assert expert_placement.apply(custom)


def test_replica_fill_dummy_fp4_experts_matches_across_ranks(tmp_path, monkeypatch):
    """Replica layers expose slot_experts() so dummy FP4 initialization seeds
    every replica of the same checkpoint expert identically across ranks."""
    from vllm_torchtpu.layers.adapter.fused_moe import fill_dummy_fp4_experts

    table = {
        "experts": 8,
        "shards": 2,
        "extra_per_rank": 1,
        "layers": {"3": [[0, 1, 2, 3, 7], [0, 4, 5, 6, 7]]},
    }
    path = tmp_path / "replicas.json"
    path.write_text(json.dumps(table))
    monkeypatch.setenv("TPU_EXPERT_PLACEMENT", str(path))

    def _init_rank(rank: int):
        r = _Runner("model.layers.3.ffn.experts", rank=rank)
        layer = r.routed_experts
        layer.moe_config.moe_parallel_config.use_ep = True
        layer.moe_config.moe_parallel_config.ep_size = 2
        layer.moe_config.ep_size = 2
        layer.moe_config.ep_rank = rank
        layer.w13_weight = torch.nn.Parameter(
            torch.zeros(5, 16, 8, dtype=torch.uint8), requires_grad=False
        )
        layer.w2_weight = torch.nn.Parameter(
            torch.zeros(5, 8, 8, dtype=torch.uint8), requires_grad=False
        )
        assert expert_placement.apply(r)
        assert expert_placement.expert_order(layer) is None
        assert expert_placement.slot_experts(layer) == (0, 1, 2, 3, 7, 0, 4, 5, 6, 7)
        fill_dummy_fp4_experts(layer, [layer.w13_weight.data, layer.w2_weight.data], 42)
        return layer

    l0 = _init_rank(0)
    expert_placement.reset_model_state()
    l1 = _init_rank(1)

    # Expert 0 is in slot 0 on both ranks; expert 7 is in slot 4 on both ranks.
    assert torch.equal(l0.w13_weight[0], l1.w13_weight[0])
    assert torch.equal(l0.w2_weight[0], l1.w2_weight[0])
    assert torch.equal(l0.w13_weight[4], l1.w13_weight[4])
    assert torch.equal(l0.w2_weight[4], l1.w2_weight[4])
    # Distinct experts on the same rank differ.
    assert not torch.equal(l0.w13_weight[0], l0.w13_weight[4])
