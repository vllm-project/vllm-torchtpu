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
"""Mistral-Small-4's MLA patches: the FP8 `kv_b_proj` dequant, the TP8 tuned
block sizes, and the architecture gate that installs both only for this
model (`src/vllm_torchtpu/models/mistral4/{patch.py,kernels/}`)."""

from types import SimpleNamespace
from unittest.mock import patch as mock_patch

import pytest
import torch

from vllm_torchtpu import patch_registry
from vllm_torchtpu.kernels.mla.v2 import tuned_params
from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import VllmMLAAttention
from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.models import mistral4
from vllm_torchtpu.models.mistral4 import patch
from vllm_torchtpu.models.mistral4.kernels import mla_dequant, mla_tuned_params


def test_per_tensor_fp8_kv_b_proj_reaches_upstream_split_dequantized():
    """A per-tensor FP8 checkpoint's kv_b_proj, requantized per output channel
    and flipped to (k, n) by the TPU method, splits into the right W_UK / W_UV:
    upstream's own per-tensor branch would transpose it once more."""
    from vllm.model_executor.layers.attention.mla_attention import split_kv_b_proj
    from vllm.model_executor.layers.quantization.fp8 import Fp8LinearMethod

    lora, heads, nope, v = 4, 2, 3, 5
    n_out = heads * (nope + v)
    reference = torch.randn(n_out, lora)
    scale = reference.abs().amax(dim=1) / 448.0
    quantized = (reference / scale[:, None]).to(torch.float8_e4m3fn)
    dequantized = quantized.to(torch.float32) * scale[:, None]

    attention = VllmMLAAttention.__new__(VllmMLAAttention)
    torch.nn.Module.__init__(attention)
    attention.dcp_q_replicate = False
    kv_b_proj = attention.kv_b_proj = torch.nn.Module()
    flipped = torch.nn.Parameter(quantized.T.contiguous(), requires_grad=False)
    kv_b_proj.weight = flipped
    kv_b_proj.weight_scale = torch.nn.Parameter(scale, requires_grad=False)
    kv_b_proj.weight_block_size = (1, lora)
    quant_method = Fp8LinearMethod.__new__(Fp8LinearMethod)
    quant_method.block_quant = False
    quant_method.use_marlin = quant_method.use_deep_gemm = False
    kv_b_proj.quant_method = quant_method
    setattr(kv_b_proj, WEIGHT_FLIPPED_ATTR, True)
    split = {}

    def upstream_process(_self):
        # Takes the bound `self` the mocked call passes: the moved function
        # calls `MLAAttention.process_weights_after_loading(self)` explicitly
        # (no `__class__` cell for zero-arg `super()` outside the class body),
        # unlike `VllmMLAAttention`'s own method under the original PR's test.
        split["uk"], split["uv"] = split_kv_b_proj(
            kv_b_proj, torch.float32, lora, heads, nope, v
        )
        raise RuntimeError("stop after upstream")

    with (
        mock_patch(
            "vllm.model_executor.layers.attention.mla_attention.MLAAttention.process_weights_after_loading",
            side_effect=upstream_process,
        ),
        pytest.raises(RuntimeError, match="stop after upstream"),
    ):
        # Call the moved function directly (not `install()`): this exercises
        # the dequant logic without mutating the shared
        # `VllmTPUMLAAttention` class, which every model's attention layer
        # would otherwise pick up for the rest of this test process.
        mla_dequant._process_weights_after_loading_with_dequant(attention)
    expected_uk, expected_uv = dequantized.T.reshape(lora, heads, nope + v).split(
        [nope, v], dim=-1
    )
    torch.testing.assert_close(split["uk"], expected_uk)
    torch.testing.assert_close(split["uv"], expected_uv)
    assert kv_b_proj.weight is flipped
    assert kv_b_proj.quant_method is quant_method


def test_dequant_install_is_idempotent_and_scoped_to_the_class(monkeypatch):
    cls = mla_dequant.VllmTPUMLAAttention
    original = cls.process_weights_after_loading
    # `monkeypatch.setattr` records `original` for teardown even though
    # `install()` below reassigns the attribute directly (not through
    # monkeypatch), so other test files in this pytest process still see the
    # unmodified method.
    monkeypatch.setattr(cls, "process_weights_after_loading", original)

    mla_dequant.install()
    patched = cls.process_weights_after_loading
    assert patched is mla_dequant._process_weights_after_loading_with_dequant

    mla_dequant.install()
    assert cls.process_weights_after_loading is patched


def test_tuned_params_install_adds_entries_without_removing_defaults():
    before = dict(tuned_params.tuned_params_mapping)
    try:
        mla_tuned_params.install()
        for key, value in mla_tuned_params.MISTRAL4_TUNED_PARAMS.items():
            assert tuned_params.tuned_params_mapping[key] == value
        for key, value in before.items():
            assert tuned_params.tuned_params_mapping[key] == value
    finally:
        tuned_params.tuned_params_mapping.clear()
        tuned_params.tuned_params_mapping.update(before)


def test_maybe_patch_mistral4_gates_on_the_text_architecture(monkeypatch):
    calls = []
    monkeypatch.setattr(
        mla_tuned_params, "install", lambda: calls.append("tuned_params")
    )
    monkeypatch.setattr(mla_dequant, "install", lambda: calls.append("dequant"))

    assert patch.maybe_patch_mistral4(None) is False
    assert calls == []

    unrelated = SimpleNamespace(
        hf_text_config=SimpleNamespace(architectures=["LlamaForCausalLM"])
    )
    assert patch.maybe_patch_mistral4(unrelated) is False
    assert calls == []

    mistral4_config = SimpleNamespace(
        hf_text_config=SimpleNamespace(architectures=["MistralLarge3ForCausalLM"])
    )
    assert patch.maybe_patch_mistral4(mistral4_config) is None
    assert calls == ["tuned_params", "dequant"]


def test_register_adds_the_patch_once(monkeypatch):
    monkeypatch.setattr(patch_registry, "PATCHES", patch_registry.PATCHES)
    mistral4.register()
    mistral4.register()

    entries = [p for p in patch_registry.PATCHES if p.target == mistral4._PATCH_TARGET]
    assert len(entries) == 1
    assert entries[0].stages == ("platform_activation", "model_load")
    assert entries[0].model_config is True
