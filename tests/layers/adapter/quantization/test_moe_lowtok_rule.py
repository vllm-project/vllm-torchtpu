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
"""When the few-token MoE kernel serves a model, and up to how many rows.

It is a rule, not an option: a model's rule sets a row cap per measured
expert-parallel size (fused_moe_gmm.set_lowtok_row_caps), and the Qwen3.5 rule
sets EP8's for the checkpoint and device it was measured on (Qwen3.5-397B-A17B
on TPU7x). Every other model, other Qwen3.5 checkpoints and other
expert-parallel sizes included, keeps the default MoE path, which is what main
does without this kernel. Which layers the rule arms at load is tested in
tests/models/qwen3_5/test_qwen3_5_measured_levers.py.
"""

from types import SimpleNamespace

import pytest

from vllm_torchtpu.kernels.experimental.moe_lowtok import MOE_LOWTOK_MAX_TOKENS
from vllm_torchtpu.kernels.quantized_matmul import util
from vllm_torchtpu.layers.core import fused_moe_gmm
from vllm_torchtpu.models.qwen3_5 import hooks

pytestmark = pytest.mark.cpu_test

QWEN3_5 = "Qwen3_5MoeForConditionalGeneration"
# The checkpoint the kernel was measured on (Qwen3.5-397B-A17B's text config)
# and main's CI checkpoint (Qwen3.5-35B-A3B's).
QWEN3_5_397B = dict(hooks._CALIBRATED_SHAPE)
QWEN3_5_35B = {"num_experts": 256, "hidden_size": 2048, "num_hidden_layers": 40}
# The module's own defaults, read when pytest imports this file to collect it,
# before any test runs: the fixture below sets the same values for each test.
DEFAULT_ROW_CAPS = dict(fused_moe_gmm._LOWTOK_ROW_CAPS)
DEFAULT_MAX_TOKENS = fused_moe_gmm._MOE_LOWTOK_MAX_TOKENS


@pytest.fixture(autouse=True)
def _unarmed(monkeypatch):
    """Every setting the rule changes, and the armed row cap the tests read,
    starts at main's default and is restored after each test."""
    monkeypatch.setattr(hooks, "_chip_family", lambda: "7x")
    monkeypatch.setattr(fused_moe_gmm, "_LOWTOK_ROW_CAPS", {})
    monkeypatch.setattr(fused_moe_gmm, "_MOE_LOWTOK_MAX_TOKENS", 0)
    monkeypatch.setattr(
        fused_moe_gmm, "_GMM_FP8_MOE_SCHEDULE", fused_moe_gmm.GmmFp8MoeSchedule()
    )
    monkeypatch.setattr(util, "RECIPROCAL_SCALE", False)
    monkeypatch.setattr(fused_moe_gmm, "NONEP_PERMUTE", "sorts")


def _model(arch=QWEN3_5, shape=None):
    text = SimpleNamespace(**(QWEN3_5_397B if shape is None else shape))
    return SimpleNamespace(architectures=[arch], hf_text_config=text)


def _caps() -> dict[int, int]:
    return {ep: fused_moe_gmm.lowtok_row_cap(ep) for ep in (1, 2, 4, 8, 16)}


NONE = {1: 0, 2: 0, 4: 0, 8: 0, 16: 0}


def test_no_model_rule_no_row_cap():
    """Main's grouped path is unchanged until a model's rule sets a cap: the
    module's defaults hold no cap, and with them every size looks up 0."""
    assert (DEFAULT_ROW_CAPS, DEFAULT_MAX_TOKENS) == ({}, 0)
    assert _caps() == NONE
    assert fused_moe_gmm._MOE_LOWTOK_MAX_TOKENS == 0


def test_the_qwen3_5_rule_sets_the_ep8_cap_on_the_measured_checkpoint():
    assert hooks.apply_kernel_numerics(_model()) is True
    assert _caps() == {**NONE, 8: 448}


@pytest.mark.parametrize(
    "model",
    [
        _model(shape=QWEN3_5_35B),
        _model(arch="DeepseekV3ForCausalLM"),
        None,
    ],
    ids=["qwen3_5_35b", "other_model", "no_model"],
)
def test_the_rule_sets_no_cap_for_another_model(model):
    assert hooks.apply_kernel_numerics(model) is False
    assert _caps() == NONE


@pytest.mark.parametrize("chip", ["v6e", "v5p", None])
def test_the_rule_sets_no_cap_on_another_device(monkeypatch, chip):
    monkeypatch.setattr(hooks, "_chip_family", lambda: chip)
    assert hooks.apply_kernel_numerics(_model()) is False
    assert _caps() == NONE


@pytest.mark.parametrize("rows", [0, MOE_LOWTOK_MAX_TOKENS + 1])
def test_a_cap_the_kernel_is_not_built_for_is_refused(rows):
    with pytest.raises(ValueError, match="few-token MoE row cap at EP8"):
        fused_moe_gmm.set_lowtok_row_caps({8: rows})
    assert _caps() == NONE
