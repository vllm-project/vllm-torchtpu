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
"""Copy slots in TPU_EXPERT_PLACEMENT tables (layers/adapter/expert_placement.py).

A table without copies must behave exactly as main's permutation tables did,
so the parser is checked against a verbatim copy of main's parser from before
copies existed; a table with copies is checked for its semantics, its strict
validation, the slot count a placed layer gets before vLLM allocates its
weights (on a real RoutedExperts), and `apply`.
"""

import functools
import hashlib
import json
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
from vllm_torchtpu.layers.adapter import expert_placement as ep
from vllm_torchtpu.layers.adapter.custom_ops.routed_experts import VllmRoutedExperts
from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8Config

pytestmark = pytest.mark.cpu_test

VALIDATION = (
    Path(ep.__file__).resolve().parents[2] / "models" / "qwen3_5" / "validation"
)
DP8_TABLE = VALIDATION / "expert_placement_dp8_ep8.json"
TP8_TABLE = VALIDATION / "expert_placement_tp8_ep8_agentx_corr_c32.json"

# Rank 0: primaries 7, 0, 5, 2 then a copy of 1; rank 1: primaries 1, 6, 3, 4
# then a copy of 7.
ORDER = (7, 0, 5, 2, 1, 6, 3, 4)
SLOT = [1, 4, 3, 6, 7, 2, 5, 0]
LAYER = "model.layers.3.mlp.experts"


def _permutation():
    return {"experts": 8, "shards": 2, "layers": {"3": [[7, 0, 5, 2], [1, 6, 3, 4]]}}


def _copies(copy_order=True):
    table = {
        "experts": 8,
        "shards": 2,
        "copies_per_rank": 1,
        "layers": {"3": [[7, 0, 5, 2, 1], [1, 6, 3, 4, 7]]},
    }
    if copy_order:
        table["copy_order"] = {"3": [7, 1]}
    return table


# Main's parser before copy slots existed, verbatim apart from its name and
# its return value, so that permutation tables can be compared field by field.
def _base_parse(table: dict, source: str = "<dict>"):
    """Validate a placement table: each listed layer permutes its experts over
    the ranks, experts / shards to a rank."""
    experts = int(table["experts"])
    shards = int(table["shards"])
    if experts <= 0 or shards <= 0:
        raise ValueError(
            f"expert placement {source}: experts and shards must be positive, "
            f"not {experts} and {shards}"
        )
    if experts % shards:
        raise ValueError(
            f"expert placement {source}: {experts} experts do not divide over "
            f"{shards} ranks"
        )
    per_rank = experts // shards
    layers = {}
    for key, ranks in table["layers"].items():
        try:
            layer = int(key)
        except ValueError:
            raise ValueError(
                f"expert placement {source}: layer key {key!r} is not a layer index"
            ) from None
        if layer < 0:
            raise ValueError(f"expert placement {source}: layer {key} is negative")
        if layer in layers:
            raise ValueError(
                f"expert placement {source}: layer {layer} is listed twice"
            )
        if len(ranks) != shards or any(len(held) != per_rank for held in ranks):
            raise ValueError(
                f"expert placement {source}: layer {key} must list {shards} "
                f"ranks of {per_rank} experts each"
            )
        ranks = tuple(tuple(int(e) for e in held) for held in ranks)
        if sorted(e for held in ranks for e in held) != list(range(experts)):
            raise ValueError(
                f"expert placement {source}: layer {key} must hold each of the "
                f"{experts} experts exactly once"
            )
        layers[layer] = ranks
    return experts, shards, layers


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


@pytest.fixture(autouse=True)
def _fresh_state(monkeypatch):
    ep.clear_cache()
    monkeypatch.setattr(ep, "_APPLIED_LAYERS", {})
    monkeypatch.setattr(ep, "_PERMUTED_LAYERS", set())
    yield
    ep.clear_cache()


@pytest.fixture(autouse=True)
def _target_has_six_layers(monkeypatch):
    import vllm.config

    text_config = SimpleNamespace(num_hidden_layers=6)
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(text_config=text_config),
            hf_text_config=text_config,
        )
    )
    monkeypatch.setattr(vllm.config, "get_current_vllm_config", lambda: config)
    ep._target_layers.cache_clear()
    yield
    ep._target_layers.cache_clear()


def _use(tmp_path, monkeypatch, table):
    path = tmp_path / "placement.json"
    path.write_text(json.dumps(table))
    monkeypatch.setenv("TPU_EXPERT_PLACEMENT", str(path))
    return path


# ---- tables without copies are main's tables ----


@pytest.mark.parametrize(
    "table",
    [_permutation(), json.loads(DP8_TABLE.read_text())],
    ids=["small", "qwen3_5_dp8_ep8"],
)
def test_permutation_tables_parse_as_before(table):
    experts, shards, layers = _base_parse(table)
    placement = ep.parse(table)
    assert (placement.experts, placement.shards, placement.layers) == (
        experts,
        shards,
        layers,
    )
    assert placement.copies_per_rank == 0 and placement.copy_order == {}
    for layer, ranks in layers.items():
        order = tuple(e for held in ranks for e in held)
        assert placement.slot_order(layer) == order
        slot = [0] * experts
        for s, e in enumerate(order):
            slot[e] = s
        assert placement.slot_table(layer) == slot


def test_a_primary_listed_twice_is_still_refused():
    table = _permutation()
    table["layers"]["3"][1][0] = 7  # expert 7 twice, expert 1 never
    with pytest.raises(ValueError, match="exactly once"):
        ep.parse(table)
    with pytest.raises(ValueError, match="exactly once"):
        ep.parse({**_copies(), "layers": {"3": [[7, 0, 5, 2, 1], [7, 6, 3, 4, 2]]}})


# ---- copy slots ----


def test_copy_slots_extend_the_primaries():
    placement = ep.parse(_copies())
    assert (placement.per_rank, placement.slots_per_rank) == (4, 5)
    # The router and every kernel but the few-token one see the primaries only.
    assert placement.slot_order(3) == ORDER
    assert placement.slot_table(3) == SLOT
    gid, prim, copy = placement.holder_tables(3, 0)
    assert gid == [0, 1, 2, 3, 4]  # rank 0's slots, the copy of expert 1 last
    assert prim == [0, 0, 0, 0, 1, 1, 1, 1]
    # Expert 7 (id 0) has its copy on rank 1, expert 1 (id 4) on rank 0.
    assert copy == [1, -1, -1, -1, 0, -1, -1, -1]
    assert placement.holder_tables(3, 1)[0] == [4, 5, 6, 7, 0]


def test_hot_order_follows_copy_order_else_rank_order():
    assert ep.parse(_copies()).hot_order(3) == [0, 4]
    assert ep.parse(_copies(copy_order=False)).hot_order(3) == [4, 0]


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
    ],
)
def test_malformed_copy_tables_are_refused(change, match):
    with pytest.raises(ValueError, match=match):
        ep.parse({**_copies(), **change})


def test_a_copied_expert_has_one_copy():
    """Three ranks of two primaries and one copy: expert 4 (rank 2's) may be
    copied once, not on both other ranks."""
    table = {
        "experts": 6,
        "shards": 3,
        "copies_per_rank": 1,
        "layers": {"3": [[0, 1, 4], [2, 3, 5], [4, 5, 0]]},
    }
    ep.parse(table)
    table["layers"]["3"][1][2] = 4
    with pytest.raises(ValueError, match="copies an expert twice"):
        ep.parse(table)


# ---- the Qwen3.5 tables ----


@pytest.mark.parametrize("path", [DP8_TABLE, TP8_TABLE], ids=["dp8_ep8", "tp8"])
def test_tables_hold_the_measured_runs_placements(path):
    table = json.loads(path.read_text())
    assert _canonical_digest(table) == MEASURED_RUN_DIGESTS[path]
    ep.parse(table, str(path))


def test_the_tp8_table_copies_32_experts_per_layer():
    placement = ep.parse(json.loads(TP8_TABLE.read_text()))
    assert (placement.experts, placement.shards) == (512, 8)
    assert (placement.per_rank, placement.slots_per_rank) == (64, 68)
    assert sorted(placement.layers) == list(range(60))
    for layer in placement.layers:
        _, prim, copy = placement.holder_tables(layer, 0)
        copied = [v for v in range(512) if copy[v] >= 0]
        assert len(copied) == 32 == len(placement.hot_order(layer))
        assert all(copy[v] != prim[v] for v in copied)


# ---- a placed layer's slot count before its weights exist ----


class _Experts(torch.nn.Module):
    def __init__(self, rank, local):
        super().__init__()
        self.layer_name = LAYER
        self.global_num_experts = 8
        self.expert_map_manager = SimpleNamespace(
            global_num_experts=8,
            ep_size=2,
            ep_rank=rank,
            local_num_experts=local,
            num_fused_shared_experts=0,
            expert_mask=None,
            placement_strategy="linear",
            expert_map=None,
            _expert_map=None,
        )
        self.moe_config = SimpleNamespace(
            moe_parallel_config=SimpleNamespace(enable_eplb=False)
        )
        self.use_grouped_topk = False
        self.num_expert_group = None
        self.custom_routing_function = None

    def update_expert_map_info(self):
        pass


def _runner(rank, local):
    return SimpleNamespace(
        gate=torch.nn.Linear(3, 8), routed_experts=_Experts(rank, local)
    )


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
    )
    with set_current_vllm_config(quant.vllm_config):
        return (cls or RoutedExperts)(
            name, torch.bfloat16, config, quant, expert_map_manager=manager
        )


def _placed(layer):
    gate = torch.nn.Linear(128, layer.global_num_experts, bias=False)
    return ep.apply(SimpleNamespace(routed_experts=layer, gate=gate))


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
    _use(tmp_path, monkeypatch, _copies())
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
    assert ep.primary_experts(layer) == 4
    assert ep.expert_order(layer) == ORDER
    assert ep.fetch_filter_ids("layers.3.mlp.experts.0.w1") == frozenset(held)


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
        _use(tmp_path, monkeypatch, _copies() if table == "copies" else _permutation())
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
    _use(tmp_path, monkeypatch, _copies())
    manager = _routed_experts(monkeypatch, LAYER, rank=1).expert_map_manager
    assert manager.local_num_experts == 5
    assert manager._expert_map is manager._tpu_expert_map_source
    assert manager._expert_map.tolist() == [-1, -1, -1, -1, 0, 1, 2, 3]


def test_a_layer_vllm_does_not_build_as_routed_experts_is_refused(
    tmp_path, monkeypatch
):
    """A model's own experts class keeps vLLM's 4 slots, so its weights have
    no room for the copy and `apply` refuses the layer."""
    _use(tmp_path, monkeypatch, _copies())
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
    held = ep.current().ranks(17)[rank]
    expert_map = layer._expert_map.tolist()
    assert [expert_map[e] for e in held] == list(range(68))
    assert sum(slot >= 0 for slot in expert_map) == 68


def test_a_permutation_layer_gets_no_primary_count(tmp_path, monkeypatch):
    _use(tmp_path, monkeypatch, _permutation())
    runner = _runner(rank=0, local=4)
    assert ep.apply(runner)
    assert not hasattr(runner.routed_experts, ep.PRIMARY_EXPERTS_ATTR)


def _fp8_layer(name, slots):
    layer = _Experts(rank=0, local=slots)
    layer.layer_name = name
    layer.moe_config.experts_per_token = 2
    layer.moe_config.moe_parallel_config.use_ep = True
    layer.w13_weight = torch.zeros(slots, 1, 1)
    return layer


@pytest.mark.parametrize("table", ["none", "permutation", "copies"])
def test_the_fp8_method_bounds_the_grouped_path_to_a_layers_primaries(
    tmp_path, monkeypatch, table
):
    """The FP8 method passes the grouped path the primaries `apply` recorded on
    a placed layer of a copies table, every slot of a layer the table does not
    place, and nothing without copies; the op it prebuilds takes the same."""
    from vllm_torchtpu.layers.adapter.quantization import fp8

    if table == "none":
        monkeypatch.setenv("TPU_EXPERT_PLACEMENT", "")
    else:
        _use(tmp_path, monkeypatch, _copies() if table == "copies" else _permutation())
    slots = 5 if table == "copies" else 4
    placed = _fp8_layer(LAYER, slots)
    runner = SimpleNamespace(gate=torch.nn.Linear(3, 8), routed_experts=placed)
    assert ep.apply(runner) is (table != "none")
    unplaced = _fp8_layer("model.layers.2.mlp.experts", 4)
    prebuilt = []
    monkeypatch.setattr(
        fp8, "prebuild_fused_moe_kernel", lambda **kw: prebuilt.append(kw)
    )
    # vLLM builds one quant method per MoE layer.
    methods = [object.__new__(fp8.VllmFp8MoEMethodTPU) for _ in range(2)]
    assert methods[0]._gmm_primary_experts is None  # before the weights load
    for method, layer in zip(methods, (placed, unplaced)):
        method._prebuild_grouped_path(layer, "silu")
    want = (4, 4) if table == "copies" else (None, None)
    assert tuple(m._gmm_primary_experts for m in methods) == want
    assert [kw["num_primary_experts"] for kw in prebuilt] == list(want)


@pytest.mark.parametrize("table", ["permutation", "copies"])
def test_the_grouped_op_needs_the_bound_under_copies_only_when_built(
    tmp_path, monkeypatch, table
):
    """Under a copies table an op without num_primary_experts is refused when
    it would be built; a cached op is returned without reading the table, so
    the compiled forward's lookups never reach the table read."""
    from vllm_torchtpu.layers.adapter import fused_moe

    _use(tmp_path, monkeypatch, _copies() if table == "copies" else _permutation())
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
    )
    bound = 4 if table == "copies" else None
    if table == "copies":
        with pytest.raises(ValueError, match="holds copies"):
            get()
    op = get(num_primary_experts=bound)
    assert len(built) == 1

    def no_table_read():
        raise AssertionError("the table was read on a cached lookup")

    monkeypatch.setattr(fused_moe.expert_placement, "has_copies", no_table_read)
    assert get(num_primary_experts=bound) is op
