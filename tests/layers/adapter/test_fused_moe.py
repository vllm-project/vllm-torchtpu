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

from enum import Enum
from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.layers.adapter.fused_moe import get_fused_moe_activation


class _Activation(Enum):
    SILU = "silu"


@pytest.mark.parametrize("activation", ["silu", _Activation.SILU])
def test_get_fused_moe_activation_preserves_standard_activations(activation):
    assert get_fused_moe_activation(activation, object()) == "silu"


@pytest.mark.parametrize(
    "linear_beta,expected",
    [
        (None, "situ:4.0:none"),
        (25.0, "situ:4.0:25.0"),
    ],
)
def test_get_fused_moe_activation_encodes_situ(linear_beta, expected):
    moe_config = SimpleNamespace(
        activation_situ_beta=4.0,
        activation_situ_linear_beta=linear_beta,
    )

    assert get_fused_moe_activation("situ", moe_config) == expected


def test_get_fused_moe_activation_requires_situ_beta():
    moe_config = SimpleNamespace(
        activation_situ_beta=None,
        activation_situ_linear_beta=None,
    )

    with pytest.raises(AssertionError):
        get_fused_moe_activation("situ", moe_config)


@pytest.mark.tpu_test
def test_get_fused_moe_activation_compiles():
    @torch.compile(fullgraph=True)
    def compiled_fn(x, activation):
        act_str = get_fused_moe_activation(activation, None)
        if act_str == "silu":
            return x * 2
        return x

    res = compiled_fn(torch.ones(1).to("tpu"), _Activation.SILU)
    assert res.cpu() == 2.0


class _Op:
    """Stands in for the registered custom op; keeps the function it wraps."""

    def __init__(self, name, fn):
        self.name, self.fn = name, fn

    def register_fake(self, fake):
        del fake


@pytest.mark.parametrize("stream,tuned", [(True, False), (False, True), (True, True)])
def test_the_op_bakes_the_gmm_schedule_into_the_op_it_builds(
    monkeypatch, stream, tuned
):
    """The fused MoE op takes the grouped matmul schedule set when it is built,
    each part into its own keyword, and its cache is keyed on it: setting the
    schedule after an op exists builds a new op, and the op built before keeps
    the default schedule."""
    from vllm_torchtpu.layers.adapter import fused_moe as bridge
    from vllm_torchtpu.layers.core import fused_moe_gmm

    monkeypatch.setattr(bridge, "_fused_moe_kernel_cache", {})
    monkeypatch.setattr(bridge.pallas, "jax_op", _Op)
    monkeypatch.setattr(
        fused_moe_gmm, "_GMM_FP8_MOE_SCHEDULE", fused_moe_gmm.GmmFp8MoeSchedule()
    )

    def get():
        return bridge._get_fused_moe_custom_op(topk=4, activation="silu", use_ep=True)

    before = get()
    fused_moe_gmm.set_gmm_fp8_moe_schedule(rhs_stream=stream, tuned_fp8_moe=tuned)
    after = get()
    assert after is not before and get() is after
    assert before.fn.keywords["gmm_rhs_stream"] is False
    assert before.fn.keywords["gmm_tuned_fp8_moe"] is False
    assert after.fn.keywords["gmm_rhs_stream"] is stream
    assert after.fn.keywords["gmm_tuned_fp8_moe"] is tuned
