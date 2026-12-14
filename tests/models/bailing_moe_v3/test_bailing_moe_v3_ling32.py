# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""CPU tests for the Ling-3.2 additions: config backport, plans, grouped routing
and MLA block sizes."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm_torchtpu.kernels.mla.v2 import tuned_params
from vllm_torchtpu.kernels.mla.v2.tuned_params import TuningKey, get_tuned_params
from vllm_torchtpu.layers.adapter import moe_routing
from vllm_torchtpu.models.bailing_moe_v3.adapter import routing
from vllm_torchtpu.models.bailing_moe_v3.kernels import mla_tuned_params
from vllm_torchtpu.models.bailing_moe_v3.model import ARCHITECTURES
from vllm_torchtpu.models.bailing_moe_v3.patch import (
    backport_vl_config_mrope_section,
    maybe_patch_bailing_moe_v3,
)

pytestmark = pytest.mark.usefixtures("cpu_model_tests")


@pytest.fixture
def shared_tables(monkeypatch):
    """The installs below write process state; restore it after each test."""
    monkeypatch.setattr(moe_routing, "select_experts", moe_routing.select_experts)
    monkeypatch.setattr(
        tuned_params, "tuned_params_mapping", dict(tuned_params.tuned_params_mapping)
    )


@pytest.fixture
def vl_config_cls(monkeypatch):
    from vllm.transformers_utils.configs.bailing_moe_v3_vl import BailingMoeV3VLConfig

    # Restores the unpatched constructor after the test.
    monkeypatch.setattr(BailingMoeV3VLConfig, "__init__", BailingMoeV3VLConfig.__init__)
    return BailingMoeV3VLConfig


def test_vl_config_takes_mrope_section_from_text_config(vl_config_cls):
    text_config = {"mrope_section": [8, 12, 12]}
    with pytest.raises(ValueError, match="conflicting M-RoPE sections"):
        vl_config_cls(text_config=text_config)

    backport_vl_config_mrope_section()
    backport_vl_config_mrope_section()

    config = vl_config_cls(text_config=text_config)
    assert config.mrope_section == [8, 12, 12]
    assert config.text_config.rope_parameters["mrope_section"] == [8, 12, 12]
    assert vl_config_cls().mrope_section == [12, 10, 10]
    with pytest.raises(ValueError, match="conflicting M-RoPE sections"):
        vl_config_cls(text_config=text_config, mrope_section=[12, 10, 10])


def test_plans_match_snapshots_and_name_variants():
    from vllm_torchtpu.models.bailing_moe_v3 import plans, variants

    snapshots = Path(plans.__file__).parent / "validation" / "plan_snapshots"
    for name, plan in plans.PLANS.items():
        snapshot = json.loads((snapshots / f"{name}.json").read_text())
        assert snapshot.pop("plan") == name
        assert snapshot == plan
        assert plan["variant"] in variants.VARIANTS
    assert {p.stem for p in snapshots.glob("*.json")} == set(plans.PLANS)


@pytest.mark.usefixtures("shared_tables")
@pytest.mark.parametrize("architecture", [*ARCHITECTURES, "DeepseekV3ForCausalLM"])
def test_patch_installs_routing_and_mla_params_for_bailing_only(architecture):
    shared_select_experts = moe_routing.select_experts
    ling_keys = set(mla_tuned_params.MIXED_TUNED_PARAMS)
    assert not ling_keys & set(tuned_params.tuned_params_mapping)

    for _ in range(2):  # idempotent
        result = maybe_patch_bailing_moe_v3(SimpleNamespace(architecture=architecture))

    bailing = architecture in ARCHITECTURES
    assert result is (None if bailing else False)
    wrapped = moe_routing.select_experts
    assert (wrapped is not shared_select_experts) == bailing
    assert getattr(wrapped, "_tpu_bailing_rowmax", False) == bailing
    assert (ling_keys <= set(tuned_params.tuned_params_mapping)) == bailing


def _ling_mixed_key(max_num_tokens: int) -> TuningKey:
    return TuningKey(
        case="mixed",
        max_num_tokens=max_num_tokens,
        actual_num_q_heads=4,
        actual_lkv_dim=512,
        actual_r_dim=64,
        q_dtype="bfloat16",
        kv_dtype="bfloat16",
        page_size_per_kv_packing=111,
        kv_packing=2,
        max_num_seqs=32,
        pages_per_seq=640,
    )


@pytest.mark.usefixtures("shared_tables")
@pytest.mark.parametrize(
    "max_num_tokens,num_queries_per_block,num_kv_pages_per_block",
    [(64, 64, 4), (256, 256, 4), (1024, 512, 4), (8192, 512, 8)],
)
def test_ling_mixed_tuned_params(
    max_num_tokens: int, num_queries_per_block: int, num_kv_pages_per_block: int
) -> None:
    mla_tuned_params.install()
    tuned = get_tuned_params(_ling_mixed_key(max_num_tokens))

    assert tuned.num_queries_per_block == num_queries_per_block
    assert tuned.num_kv_pages_per_block == num_kv_pages_per_block
    assert tuned.q_split == 1


@pytest.mark.usefixtures("shared_tables")
def test_ling_mixed_tuned_params_require_the_served_pool_geometry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tuned_params, "logger", MagicMock())
    mla_tuned_params.install()

    tuned = get_tuned_params(
        replace(_ling_mixed_key(8192), page_size_per_kv_packing=64)
    )

    assert tuned.num_kv_pages_per_block == 1
    assert tuned.num_queries_per_block == 16


def _routing_layer(
    topk,
    renormalize,
    *,
    num_expert_group,
    topk_group,
    scoring_func,
    e_score_correction_bias,
    routed_scaling_factor,
    use_grouped_topk=True,
):
    return SimpleNamespace(
        use_grouped_topk=use_grouped_topk,
        num_expert_group=num_expert_group,
        topk_group=topk_group,
        renormalize=renormalize,
        scoring_func=scoring_func,
        custom_routing_function=None,
        e_score_correction_bias=e_score_correction_bias,
        routed_scaling_factor=routed_scaling_factor,
        moe_config=SimpleNamespace(experts_per_token=topk),
        capture_fn=None,
    )


@pytest.mark.usefixtures("shared_tables")
@pytest.mark.parametrize("scoring_func", ["sigmoid", "softmax"])
@pytest.mark.parametrize("with_bias", [True, False], ids=["bias", "no_bias"])
@pytest.mark.parametrize("renormalize", [True, False], ids=["renorm", "no_renorm"])
@pytest.mark.parametrize(
    "n_experts,n_group,topk_group,topk",
    [(512, 8, 4, 8), (256, 8, 4, 8), (64, 4, 2, 6)],
    ids=["ling", "deepseek", "small"],
)
def test_grouped_rowmax_matches_vllm_grouped_topk(
    monkeypatch,
    scoring_func,
    with_bias,
    renormalize,
    n_experts,
    n_group,
    topk_group,
    topk,
):
    """The sort-free grouped path selects the experts vLLM's grouped_topk does,
    with the same weights."""
    from vllm.model_executor.layers.fused_moe.router import grouped_topk_router

    grouped_topk = grouped_topk_router.grouped_topk
    monkeypatch.setattr(
        grouped_topk_router,
        "grouped_topk",
        getattr(grouped_topk, "__wrapped__", grouped_topk),
    )
    routing.install()
    torch.manual_seed(n_experts + topk)
    logits = torch.randn(96, n_experts)
    layer = _routing_layer(
        topk=topk,
        renormalize=renormalize,
        num_expert_group=n_group,
        topk_group=topk_group,
        scoring_func=scoring_func,
        e_score_correction_bias=torch.randn(n_experts) * 0.1 if with_bias else None,
        routed_scaling_factor=2.5,
    )
    hidden = torch.zeros(logits.shape[0], 16, dtype=torch.bfloat16)

    def run(impl):
        monkeypatch.setattr(moe_routing, "_ROUTER_TOPK", impl)
        weights, ids = moe_routing.route(layer, hidden, logits)
        ids, order = ids.long().sort(dim=-1)
        return weights.gather(1, order), ids

    ref_weights, ref_ids = run("sort")
    weights, ids = run("rowmax")
    assert weights.dtype == ref_weights.dtype == torch.bfloat16
    assert torch.equal(ids, ref_ids)
    torch.testing.assert_close(weights, ref_weights, rtol=0, atol=0)


def test_grouped_rowmax_select_keeps_a_duplicated_group_maximum():
    """A group whose best score appears twice scores twice that value, as
    ``topk(2).sum()`` does, rather than the max plus the next distinct value."""
    # Group 0: 0.9 twice (top-2 sum 1.8); group 1: 1.0 and 0.1 (sum 1.1).
    scores = torch.tensor([[0.9, 0.9, 0.0, 0.0, 1.0, 0.1, 0.0, 0.0]])
    _, ids = routing.grouped_rowmax_select(scores, 2, 1, 2, top2_group_score=True)
    assert sorted(ids[0].tolist()) == [0, 1]
    _, ids = routing.grouped_rowmax_select(scores, 2, 1, 2, top2_group_score=False)
    assert sorted(ids[0].tolist()) == [4, 5]


@pytest.mark.usefixtures("shared_tables")
@pytest.mark.parametrize(
    "case", ["rowmax", "sort", "ungrouped", "one_group", "hash", "simulation"]
)
def test_grouped_rowmax_leaves_every_other_route_to_the_shared_path(monkeypatch, case):
    """Only grouped top-k under rowmax leaves the shared `select_experts`."""
    calls = []

    def shared(*args, **kwargs):
        calls.append(kwargs["layer"])
        return "shared"

    monkeypatch.setattr(moe_routing, "select_experts", shared)
    impl = "sort" if case == "sort" else "rowmax"
    monkeypatch.setattr(moe_routing, "_ROUTER_TOPK", impl)
    if case == "simulation":
        monkeypatch.setattr(moe_routing, "_SIMULATION_STRATEGY", object())
    routing.install()
    layer = _routing_layer(
        topk=2,
        renormalize=True,
        num_expert_group=1 if case == "one_group" else 2,
        topk_group=1,
        scoring_func="sigmoid",
        e_score_correction_bias=None,
        routed_scaling_factor=1.0,
        use_grouped_topk=case != "ungrouped",
    )
    input_ids = None
    if case == "hash":
        layer.hash_indices_table = torch.zeros(8, 2, dtype=torch.int32)
        input_ids = torch.zeros(3, dtype=torch.int32)

    out = moe_routing.select_experts(
        torch.zeros(3, 4),
        torch.randn(3, 8),
        topk=2,
        renormalize=True,
        scoring_fn="sigmoid",
        layer=layer,
        input_ids=input_ids,
    )

    assert calls == ([] if case == "rowmax" else [layer])
    if case == "rowmax":
        weights, ids = out
        assert ids.dtype == torch.int32 and ids.shape == (3, 2)
        torch.testing.assert_close(weights.sum(-1), torch.ones(3))
    else:
        assert out == "shared"
