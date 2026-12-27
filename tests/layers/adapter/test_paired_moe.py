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
"""EP4 must own dispatch and combine together, only on an eligible stage."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import jax.numpy as jnp
import pytest
import torch
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.layers.adapter import paired_moe as bridge
from vllm_torchtpu.layers.core import paired_moe as core


@pytest.fixture
def layer(monkeypatch):
    for name, value in {
        "VLLM_TPU_DEVICE_ORDER": "0,2,4,6,1,3,5,7",
        "USE_MOE_SPARSE_CORE": True,
        "USE_MOE_FUSED_EP_KERNEL": False,
        "TPU_USE_ROUTING_MOE": False,
        "TPU_MOE_SKIP_PADDED_TOKENS": False,
        "TPU_MOE_EP_HIER_RS": "off",
        "TPU_MOE_DENSE_EXPERT_THRESHOLD": 0,
    }.items():
        monkeypatch.setattr(bridge.envs, name, value)
    monkeypatch.setattr(bridge.vllm_envs, "VLLM_MOE_ROUTING_SIMULATION_STRATEGY", None)
    group = NS(ranks=[0, 4, 8, 12])
    monkeypatch.setattr(bridge, "get_ep_group", lambda: group)
    monkeypatch.setattr(bridge, "get_dp_group", lambda: group)
    monkeypatch.setattr(bridge, "get_pipeline_stage", lambda: (1, 4))
    monkeypatch.setattr(bridge, "get_chip_version", lambda: pltpu.ChipVersion.TPU_7X)
    monkeypatch.setattr(bridge, "resolve_onehot_permute_threshold", lambda: 511)
    monkeypatch.setattr(bridge, "ep_device_ids", lambda: (4, 5, 2, 3))
    monkeypatch.setattr(bridge, "get_stage_mesh", lambda names, shape, g, ids: ids)
    monkeypatch.setattr(
        bridge, "_build_op", lambda mesh, threshold, paired: (mesh, threshold, paired)
    )
    return NS(
        global_num_experts=256,
        moe_config=NS(
            moe_parallel_config=NS(
                use_ep=True, ep_size=4, dp_size=4, tp_size=1, pcp_size=1
            ),
            is_sequence_parallel=False,
            experts_per_token=8,
        ),
        use_grouped_topk=False,
        custom_routing_function=None,
        w13_weight=NS(shape=(64, 6144, 4096), dtype=torch.float8_e4m3fn),
        w2_weight=NS(shape=(64, 2048, 6144), dtype=torch.float8_e4m3fn),
        w13_weight_scale_inv=NS(shape=(64, 1, 1, 4096)),
        w2_weight_scale_inv=NS(shape=(64, 1, 1, 6144)),
    )


@pytest.mark.parametrize(
    "order,ids,paired",
    [
        ("", (0, 4, 2, 6), False),
        ("", (4, 5, 2, 3), False),
        ("0,2,4,6,1,3,5,7", (4, 5, 2, 3), True),
        ("0,2,4,6,1,3,5,7", (0, 1, 2, 4), False),
    ],
)
def test_select_reduction_in_ep_rank_order(layer, monkeypatch, order, ids, paired):
    monkeypatch.setattr(bridge.envs, "VLLM_TPU_DEVICE_ORDER", order)
    monkeypatch.setattr(bridge, "ep_device_ids", lambda: ids)
    assert bridge.prebuild_paired_moe(layer, "silu") == (ids, 511, paired)


@pytest.mark.parametrize("order", ["", "0,2,4,6,1,3,5,7"])
@pytest.mark.parametrize("ep_rank", range(4))
@pytest.mark.parametrize("global_num_experts", [253, 255, 256, 257, 259])
def test_all_ranks_agree_before_device_gather(
    layer, monkeypatch, order, ep_rank, global_num_experts
):
    layer.global_num_experts = global_num_experts
    layer.moe_config.ep_rank = ep_rank
    # Linear placement gives one extra expert to each of the first ranks.
    base, remainder = divmod(global_num_experts, 4)
    local = base + int(ep_rank < remainder)
    for tensor in (
        layer.w13_weight,
        layer.w2_weight,
        layer.w13_weight_scale_inv,
        layer.w2_weight_scale_inv,
    ):
        tensor.shape = (local, *tensor.shape[1:])

    monkeypatch.setattr(bridge.envs, "VLLM_TPU_DEVICE_ORDER", order)
    device_ids = Mock(return_value=(4, 5, 2, 3))
    monkeypatch.setattr(bridge, "ep_device_ids", device_ids)
    op = bridge.prebuild_paired_moe(layer, "silu")
    if global_num_experts == 256:
        device_ids.assert_called_once_with()
        assert op == (device_ids.return_value, 511, bool(order))
    else:
        device_ids.assert_not_called()
        assert op is None


def test_decline_missing_global_expert_count(layer, monkeypatch):
    del layer.global_num_experts
    device_ids = Mock()
    monkeypatch.setattr(bridge, "ep_device_ids", device_ids)
    assert bridge.prebuild_paired_moe(layer, "silu") is None
    device_ids.assert_not_called()


@pytest.mark.parametrize("ids", [None, (0, 1, 0, 1), (0, 1, 2), (0, 1, 2, 3, 3)])
def test_decline_invalid_mesh(layer, monkeypatch, ids):
    monkeypatch.setattr(bridge, "ep_device_ids", lambda: ids)
    assert bridge.prebuild_paired_moe(layer, "silu") is None


def test_decline_mismatched_dp(layer, monkeypatch):
    monkeypatch.setattr(bridge, "get_dp_group", lambda: NS(ranks=[4, 0, 8, 12]))
    assert bridge.prebuild_paired_moe(layer, "silu") is None


@pytest.mark.parametrize("tokens", [16, 1024])
@pytest.mark.parametrize("paired", [False, True])
def test_one_hidden_gather_and_one_reduction(monkeypatch, tokens, paired):
    x = NS(shape=(tokens, 6144), dtype=jnp.bfloat16)
    collectives = Mock()
    pack, experts, paired_rs = Mock(), Mock(), Mock()
    monkeypatch.setattr(core, "lax", collectives)
    monkeypatch.setattr(core.packed_lhs, "pack", pack)
    monkeypatch.setattr(core, "fused_moe_func", experts)
    monkeypatch.setattr(core, "paired_reduce_scatter", paired_rs)
    core.paired_ep_moe(
        x,
        *(Mock() for _ in range(7)),
        axis_name="ep",
        onehot_threshold=511,
        use_paired_rs=paired,
    )
    packed = tokens == 1024
    assert pack.call_count == int(packed)
    assert experts.call_args.kwargs["lhs_prepacked"] is packed
    collectives.all_gather.assert_called_once_with(
        pack.return_value if packed else x, "ep", axis=0, tiled=True
    )
    collectives.switch.assert_not_called()
    if paired and packed:
        paired_rs.assert_called_once_with(experts.return_value, axis_name="ep")
        collectives.psum_scatter.assert_not_called()
    else:
        paired_rs.assert_not_called()
        collectives.psum_scatter.assert_called_once_with(
            experts.return_value, "ep", scatter_dimension=0, tiled=True
        )


@pytest.mark.parametrize(
    "name,value",
    [
        ("USE_MOE_SPARSE_CORE", False),
        ("TPU_MOE_SKIP_PADDED_TOKENS", True),
        ("USE_MOE_FUSED_EP_KERNEL", True),
        ("TPU_USE_ROUTING_MOE", True),
        ("TPU_MOE_EP_HIER_RS", "bf16"),
    ],
)
def test_decline_conflicts(layer, monkeypatch, name, value):
    monkeypatch.setattr(bridge.envs, name, value)
    assert bridge.prebuild_paired_moe(layer, "silu") is None


def test_decline_unsupported_model(layer):
    assert bridge.prebuild_paired_moe(layer, "gelu") is None
    layer.w13_weight_scale_inv.shape = (64, 48, 1, 4096)
    assert bridge.prebuild_paired_moe(layer, "silu") is None
    layer.w13_weight_scale_inv.shape = (64, 1, 1, 4096)
    layer.moe_config.moe_parallel_config.pcp_size = 2
    assert bridge.prebuild_paired_moe(layer, "silu") is None
