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
"""Mistral Large 3's NVFP4 patch: installed for its architecture only, and
routes only NVFP4 layers to the model-owned methods."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationStrategy,
    QuantizationType,
)
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase

from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
    VllmCompressedTensorsConfig,
)
from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe import (  # noqa: E501
    VllmCompressedTensorsMoEMethod,
)
from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU
from vllm_torchtpu.layers.adapter.quantization.unquantized import (
    VllmUnquantizedLinearMethod,
)
from vllm_torchtpu.models.mistral_large_3_675b_instruct_2512 import patch
from vllm_torchtpu.models.mistral_large_3_675b_instruct_2512.adapter.quantization.compressed_tensors_moe_w4a4_nvfp4 import (  # noqa: E501
    VllmCompressedTensorsW4A4Nvfp4MoEMethod,
)
from vllm_torchtpu.models.mistral_large_3_675b_instruct_2512.adapter.quantization.compressed_tensors_w4a4_nvfp4 import (  # noqa: E501
    VllmCompressedTensorsW4A4Nvfp4LinearMethod,
)

MISTRAL_LARGE_3 = SimpleNamespace(
    architecture="MistralLarge3ForCausalLM",
    hf_text_config=SimpleNamespace(architectures=["MistralLarge3ForCausalLM"]),
)
# The checkpoint with its vision encoder resolves to vLLM's Pixtral wrapper.
MISTRAL_LARGE_3_PIXTRAL = SimpleNamespace(
    architecture="PixtralForConditionalGeneration",
    hf_text_config=SimpleNamespace(architectures=["MistralLarge3ForCausalLM"]),
)


def nvfp4_args() -> QuantizationArgs:
    return QuantizationArgs(
        num_bits=4,
        type=QuantizationType.FLOAT,
        strategy=QuantizationStrategy.TENSOR_GROUP,
        group_size=16,
        symmetric=True,
    )


@pytest.fixture(autouse=True)
def shared_classes(monkeypatch):
    """Undo the patch on the shared classes after each test."""
    monkeypatch.setattr(
        VllmCompressedTensorsConfig,
        "get_quant_method",
        VllmCompressedTensorsConfig.__dict__["get_quant_method"],
    )
    monkeypatch.setattr(
        VllmCompressedTensorsMoEMethod,
        "get_moe_method",
        VllmCompressedTensorsMoEMethod.__dict__["get_moe_method"],
    )
    monkeypatch.setattr(
        VllmCompressedTensorsConfig, patch._INSTALLED, False, raising=False
    )


@pytest.fixture
def linear_layer():
    layer = LinearBase.__new__(LinearBase)
    torch.nn.Module.__init__(layer)
    layer.output_size = 32
    layer.input_size = 64
    return layer


class FakeRoutedExperts(RoutedExperts):
    def __init__(self):
        torch.nn.Module.__init__(self)


def test_register_adds_the_patch_once(monkeypatch):
    from vllm_torchtpu import patch_registry
    from vllm_torchtpu.models import mistral_large_3_675b_instruct_2512 as pkg

    monkeypatch.setattr(patch_registry, "PATCHES", patch_registry.PATCHES)
    pkg.register()
    pkg.register()

    entries = [p for p in patch_registry.PATCHES if p.target == pkg._PATCH_TARGET]
    assert len(entries) == 1
    assert entries[0].stages == ("platform_activation", "model_load")
    assert entries[0].model_config is True


@pytest.mark.parametrize(
    "model_config",
    [
        None,
        SimpleNamespace(architecture="DeepseekV3ForCausalLM"),
        SimpleNamespace(
            architecture="PixtralForConditionalGeneration",
            hf_text_config=SimpleNamespace(architectures=["MistralForCausalLM"]),
        ),
    ],
)
def test_other_models_keep_the_shared_methods(model_config):
    get_quant_method = VllmCompressedTensorsConfig.__dict__["get_quant_method"]
    get_moe_method = VllmCompressedTensorsMoEMethod.__dict__["get_moe_method"]

    assert patch.maybe_patch_mistral_large_3(model_config) is False
    assert VllmCompressedTensorsConfig.__dict__["get_quant_method"] is get_quant_method
    assert VllmCompressedTensorsMoEMethod.__dict__["get_moe_method"] is get_moe_method


@pytest.mark.parametrize("model_config", [MISTRAL_LARGE_3, MISTRAL_LARGE_3_PIXTRAL])
def test_installs_once_for_mistral_large_3(model_config):
    assert patch.maybe_patch_mistral_large_3(model_config) is None
    wrapped = VllmCompressedTensorsConfig.__dict__["get_quant_method"]
    assert patch.maybe_patch_mistral_large_3(model_config) is None
    assert VllmCompressedTensorsConfig.__dict__["get_quant_method"] is wrapped
    assert wrapped.__name__ == "nvfp4_get_quant_method"


def test_linear_nvfp4_gets_the_model_method(linear_layer):
    patch.maybe_patch_mistral_large_3(MISTRAL_LARGE_3)
    cfg = VllmCompressedTensorsConfig(
        target_scheme_map={
            "proj": {"weights": nvfp4_args(), "input_activations": nvfp4_args()}
        },
        ignore=["skip"],
        quant_format="nvfp4-pack-quantized",
    )
    method = cfg.get_quant_method(linear_layer, "proj")
    assert isinstance(method, VllmCompressedTensorsW4A4Nvfp4LinearMethod)
    assert method.group_size == 16
    # An ignored layer stays unquantized, as on the shared path.
    skipped = cfg.get_quant_method(linear_layer, "skip")
    assert isinstance(skipped, VllmUnquantizedLinearMethod)


def test_linear_other_schemes_take_the_shared_path(linear_layer):
    patch.maybe_patch_mistral_large_3(MISTRAL_LARGE_3)
    fp8 = QuantizationArgs(num_bits=8, type=QuantizationType.FLOAT)
    cfg = VllmCompressedTensorsConfig(
        target_scheme_map={"proj": {"weights": fp8}}, ignore=[], quant_format="dense"
    )
    method = cfg.get_quant_method(linear_layer, "proj")
    assert isinstance(method, VllmFp8LinearMethodTPU)


def _moe_config(scheme_dicts):
    """A config whose gate/up/down projections have `scheme_dicts`."""
    config = MagicMock(spec=VllmCompressedTensorsConfig)
    config._is_nvfp4_format = VllmCompressedTensorsConfig._is_nvfp4_format
    names = ["layer.0.gate_proj", "layer.0.up_proj", "layer.0.down_proj"]
    by_name = dict(zip(names, scheme_dicts))
    config.get_scheme_dict.side_effect = lambda layer, name: by_name[name]
    return config


def test_moe_nvfp4_gets_the_model_method():
    patch.maybe_patch_mistral_large_3(MISTRAL_LARGE_3)
    scheme = {"weights": nvfp4_args(), "input_activations": nvfp4_args()}
    config = _moe_config([scheme, scheme, scheme])
    config.get_moe_config.return_value = MagicMock(is_act_and_mul=True)

    method = VllmCompressedTensorsMoEMethod.get_moe_method(
        config, FakeRoutedExperts(), "layer"
    )

    assert isinstance(method, VllmCompressedTensorsW4A4Nvfp4MoEMethod)
    config._add_fused_moe_to_target_scheme_map.assert_called_once()


def test_moe_other_schemes_take_the_shared_path(monkeypatch):
    shared = MagicMock(return_value="shared")
    monkeypatch.setattr(
        VllmCompressedTensorsMoEMethod, "get_moe_method", staticmethod(shared)
    )
    patch.maybe_patch_mistral_large_3(MISTRAL_LARGE_3)
    nvfp4 = {"weights": nvfp4_args()}
    fp8 = {"weights": QuantizationArgs(num_bits=8, type=QuantizationType.FLOAT)}
    layer = FakeRoutedExperts()

    # FP8, ignored (None), and mixed schemes: the shared method decides.
    for scheme_dicts in ([fp8, fp8, fp8], [None, None, None], [fp8, nvfp4, nvfp4]):
        config = _moe_config(scheme_dicts)
        assert (
            VllmCompressedTensorsMoEMethod.get_moe_method(config, layer, "layer")
            == "shared"
        )
        shared.assert_called_with(config, layer, "layer")
    assert shared.call_count == 3
