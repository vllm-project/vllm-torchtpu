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
"""DeepseekV41MoE: EPLB and mega-MoE guards, the V4 factory binding, SP
input-id gathering for hash routing, and the bias_vl mirror."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_torchtpu.models.deepseek_v41.experimental.adapter.quantization import (
    deepseek_v41 as moe_quant,
)


def test_moe_init_rejects_eplb():
    """Verify DeepseekV41MoE raises when enable_eplb is True."""
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(enable_eplb=True),
        kernel_config=SimpleNamespace(moe_backend="native"),
    )
    with pytest.raises(NotImplementedError, match="does not support EPLB"):
        moe_quant.DeepseekV41MoE(vllm_config)


def test_moe_init_rejects_mega_moe_backend(monkeypatch):
    """Verify DeepseekV41MoE raises when moe_backend is in MEGA_MOE_BACKENDS."""
    monkeypatch.setattr(
        moe_quant.v4_upstream, "MEGA_MOE_BACKENDS", ["mega_v1", "mega_v2"]
    )
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(enable_eplb=False),
        kernel_config=SimpleNamespace(moe_backend="mega_v1"),
    )
    with pytest.raises(NotImplementedError, match="requires the native V4 MoE backend"):
        moe_quant.DeepseekV41MoE(vllm_config)


def test_moe_init_success_wraps_factory(monkeypatch):
    """Verify DeepseekV41MoE __init__ wraps FusedMoEFactory with scale option."""
    captured_options = {}

    def mock_super_init(self, vllm_config, *args, **kwargs):
        self.gate = SimpleNamespace(bias_vl=None)

    monkeypatch.setattr(moe_quant.v4_upstream, "MEGA_MOE_BACKENDS", ["mega_backend"])
    monkeypatch.setattr(
        moe_quant.DeepseekV4MoE,
        "__init__",
        mock_super_init,
    )

    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(enable_eplb=False),
        kernel_config=SimpleNamespace(moe_backend="native"),
    )

    class DummyFactory:
        def __call__(self, **options):
            captured_options.update(options)
            return "factory_result"

    monkeypatch.setattr(moe_quant.v4_upstream, "FusedMoEFactory", DummyFactory())

    orig_device_hooks = moe_quant.device_hooks

    def mock_device_hooks(target, **replacements):
        if "FusedMoEFactory" in replacements:
            replacements["FusedMoEFactory"](foo="bar")
        return orig_device_hooks(target, **replacements)

    monkeypatch.setattr(moe_quant, "device_hooks", mock_device_hooks)

    moe = moe_quant.DeepseekV41MoE(vllm_config)
    assert isinstance(moe, moe_quant.DeepseekV41MoE)
    assert captured_options.get("apply_routed_scale_to_output") is True
    assert captured_options.get("foo") == "bar"


@pytest.mark.parametrize(
    "use_sp,has_input_ids,has_tid2eid,do_naive,expect_gather",
    [
        (True, True, True, True, True),  # All 4 conditions met -> all_gather
        (False, True, True, True, False),  # Not SP -> skip
        (True, False, True, True, False),  # input_ids is None -> skip
        (True, True, False, True, False),  # tid2eid is None -> skip
        (True, True, True, False, False),  # do_naive is False -> skip
    ],
)
def test_moe_forward_sp_input_ids_gathering(
    monkeypatch, use_sp, has_input_ids, has_tid2eid, do_naive, expect_gather
):
    """Verify input_ids is all-gathered under SP hash-routing when do_naive is True."""
    ep_group = Mock()
    ep_group.all_gather.side_effect = lambda x, dim: torch.cat([x, x], dim=dim)
    monkeypatch.setattr(moe_quant, "get_ep_group", lambda: ep_group)

    captured_args = {}

    def mock_super_forward(
        self, hidden_states, input_ids=None, mega_gate_metadata=None
    ):
        captured_args["hidden_states"] = hidden_states
        captured_args["input_ids"] = input_ids
        return "super_forward_out"

    monkeypatch.setattr(moe_quant.DeepseekV4MoE, "forward", mock_super_forward)

    moe = object.__new__(moe_quant.DeepseekV41MoE)
    moe.use_sequence_parallel = use_sp
    moe.gate = SimpleNamespace(tid2eid=torch.tensor([0, 1, 2]) if has_tid2eid else None)
    moe.experts = SimpleNamespace(do_naive_dispatch_combine=do_naive)

    hidden = torch.randn(4, 16)
    input_ids = torch.tensor([10, 20]) if has_input_ids else None

    out = moe.forward(hidden, input_ids=input_ids)
    assert out == "super_forward_out"
    assert captured_args["hidden_states"] is hidden

    if expect_gather:
        ep_group.all_gather.assert_called_once_with(input_ids, dim=0)
        assert captured_args["input_ids"] is not None
        torch.testing.assert_close(
            captured_args["input_ids"], torch.tensor([10, 20, 10, 20])
        )
    else:
        ep_group.all_gather.assert_not_called()
        assert captured_args["input_ids"] is input_ids


@pytest.mark.parametrize(
    "layer,language_only,expected",
    [(3, False, True), (43, False, False), (3, True, False)],
)
def test_moe_init_mirrors_bias_vl_onto_the_experts(
    monkeypatch, layer, language_only, expected
):
    """Target layers get bias_vl on the experts; DSpark draft layers and
    language-only servers do not."""
    bias_vl = torch.nn.Parameter(torch.zeros(4), requires_grad=False)
    experts = SimpleNamespace()

    def mock_super_init(self, vllm_config, *args, **kwargs):
        self.prefix = f"model.layers.{layer}.ffn"
        self.gate = SimpleNamespace(bias_vl=bias_vl)
        self.image_sentinel_lo = 129264
        self.experts = SimpleNamespace(routed_experts=experts)

    monkeypatch.setattr(moe_quant.DeepseekV4MoE, "__init__", mock_super_init)
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(enable_eplb=False),
        kernel_config=SimpleNamespace(moe_backend="native"),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(num_hidden_layers=43),
            multimodal_config=SimpleNamespace(language_model_only=language_only),
        ),
    )
    moe_quant.DeepseekV41MoE(vllm_config)
    if expected:
        assert experts.bias_vl is bias_vl
        assert (experts.image_sentinel_lo, experts.image_sentinel_hi) == (
            129264,
            129269,
        )
    else:
        assert vars(experts) == {}
