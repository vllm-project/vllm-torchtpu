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
from unittest.mock import MagicMock

import pytest
import torch
from vllm.model_executor.layers.fused_moe import RoutedExperts

from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
    VllmCompressedTensorsConfig,
)
from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe import (  # noqa: E501
    VllmCompressedTensorsMoEMethod,
)
from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a16 import (  # noqa: E501
    VllmCompressedTensorsW4A16MoEMethod,
)
from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4an_mxfp4 import (  # noqa: E501
    VllmCompressedTensorsW4ANMxfp4MoEMethod,
)
from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8MoEMethodTPU
from vllm_torchtpu.layers.adapter.quantization.int8 import VllmInt8MoEMethodTPU


class FakeQuantArgs:
    """Mock for QuantizationArgs from compressed-tensors."""

    def __init__(
        self,
        num_bits=4,
        strategy="group",
        group_size=16,
        symmetric=True,
        dynamic=False,
        quant_type="int",
        actorder="none",
        format="int4",
    ):
        self.num_bits = num_bits
        self.strategy = strategy
        self.group_size = group_size
        self.symmetric = symmetric
        self.dynamic = dynamic
        self.type = quant_type
        self.actorder = actorder
        self.format = format

    def __getitem__(self, key):
        if key == "format":
            return self.format
        raise KeyError(key)

    def get(self, key, default=None):
        if key == "format":
            return self.format
        return default


class FakeActivation:
    """Mimics MoEActivation enum."""

    def __init__(self, value):
        self.value = value


# Need to mock vllm.model_executor.layers.fused_moe.RoutedExperts isinstance check
# Because VllmCompressedTensorsMoEMethod.get_moe_method asserts
# isinstance(layer, RoutedExperts)
class FakeRoutedExperts(RoutedExperts):
    """Subclass RoutedExperts to pass isinstance check without triggering full vLLM
    config requirements.
    """

    def __init__(self, experts_per_token=2):
        torch.nn.Module.__init__(self)
        self.moe_config = MagicMock()
        self.moe_config.experts_per_token = experts_per_token
        self.moe_config.moe_parallel_config = MagicMock()
        self.moe_config.moe_parallel_config.use_ep = False
        self.moe_config.activation = FakeActivation("silu")
        self.use_grouped_topk = False


class TestCompressedTensorsConfigRouting:
    """Verify that VllmCompressedTensorsConfig correctly routes configs."""

    def test_get_moe_method_routing(self, monkeypatch):
        # We need to mock _is_int4_w4aN, _is_weight_fp8 to make them independent of full
        # configs, or use correct FakeQuantArgs
        config = MagicMock(spec=VllmCompressedTensorsConfig)

        # Monkeypatch _is_mxfp4
        config._is_mxfp4 = MagicMock(return_value=False)

        # 1. Test W4A16 routing
        weight_quant = FakeQuantArgs(
            num_bits=4, strategy="group", group_size=16, format="pack"
        )  # using int4
        input_quant = None
        scheme_dict = {"weights": weight_quant, "input_activations": input_quant}
        config.get_scheme_dict.return_value = scheme_dict

        # Monkey patch routing methods
        monkeypatch.setattr(
            "vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors._is_int4_w4aN",
            lambda w: w.num_bits == 4 and w.format != "mxfp4",
        )
        monkeypatch.setattr(
            "vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors._is_weight_fp8",
            lambda w: w.format == "float8",
        )
        monkeypatch.setattr(
            "vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors._build_fp8_config",
            MagicMock(),
        )
        monkeypatch.setattr(
            "vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_wna16.select_wna16_moe_backend",
            MagicMock(return_value=(None, None)),
        )

        layer = FakeRoutedExperts(experts_per_token=2)

        method = VllmCompressedTensorsMoEMethod.get_moe_method(
            config, layer, "model.layers.0.block"
        )
        assert isinstance(method, VllmCompressedTensorsW4A16MoEMethod)

        # 2. Test W4A8 routing (should route to the same runner)
        input_quant_8 = FakeQuantArgs(
            num_bits=8, strategy="token", dynamic=True, format="int8"
        )
        scheme_dict_w4a8 = {"weights": weight_quant, "input_activations": input_quant_8}
        config.get_scheme_dict.return_value = scheme_dict_w4a8

        method_w4a8 = VllmCompressedTensorsMoEMethod.get_moe_method(
            config, layer, "model.layers.0.block"
        )
        assert isinstance(method_w4a8, VllmCompressedTensorsW4A16MoEMethod)

        # 3. Test MXFP4 routing
        weight_quant_mxfp4 = FakeQuantArgs(num_bits=4, format="mxfp4")
        scheme_dict_mxfp4 = {"weights": weight_quant_mxfp4, "input_activations": None}
        config.get_scheme_dict.return_value = scheme_dict_mxfp4
        config._is_mxfp4 = MagicMock(return_value=True)

        method_mxfp4 = VllmCompressedTensorsMoEMethod.get_moe_method(
            config, layer, "model.layers.0.block"
        )
        assert isinstance(method_mxfp4, VllmCompressedTensorsW4ANMxfp4MoEMethod)

        # 4. Test FP8 routing
        config._is_mxfp4 = MagicMock(return_value=False)
        weight_quant_fp8 = FakeQuantArgs(num_bits=8, format="float8")
        scheme_dict_fp8 = {"weights": weight_quant_fp8, "input_activations": None}
        config.get_scheme_dict.return_value = scheme_dict_fp8

        method_fp8 = VllmCompressedTensorsMoEMethod.get_moe_method(
            config, layer, "model.layers.0.block"
        )
        assert isinstance(method_fp8, VllmFp8MoEMethodTPU)
        assert not isinstance(method_fp8, VllmInt8MoEMethodTPU)

        # 5. Test channel-wise W8A8 INT8 routing
        weight_quant_int8 = FakeQuantArgs(
            num_bits=8, strategy="channel", quant_type="int", format="int8"
        )
        input_quant_int8 = FakeQuantArgs(
            num_bits=8, strategy="token", dynamic=True, format="int8"
        )
        config.get_scheme_dict.return_value = {
            "weights": weight_quant_int8,
            "input_activations": input_quant_int8,
        }

        method_int8 = VllmCompressedTensorsMoEMethod.get_moe_method(
            config, layer, "model.layers.0.block"
        )
        assert isinstance(method_int8, VllmInt8MoEMethodTPU)

        # 6. Test unsupported strategy routing fallback
        weight_quant_unsupported = FakeQuantArgs(num_bits=16, format="unknown")
        scheme_dict_unsupported = {
            "weights": weight_quant_unsupported,
            "input_activations": None,
        }
        config.get_scheme_dict.return_value = scheme_dict_unsupported

        with pytest.raises(RuntimeError, match="Unsupported TPU FusedMoe scheme"):
            VllmCompressedTensorsMoEMethod.get_moe_method(
                config, layer, "model.layers.0.block"
            )


def _compressed_tensors_fp8_config(weights: dict) -> VllmCompressedTensorsConfig:
    """llm-compressor FP8 `quantization_config`, reduced to what MoE dispatch reads."""
    return VllmCompressedTensorsConfig.from_config(
        {
            "config_groups": {
                "group_0": {
                    "weights": {"type": "float", **weights},
                    "targets": ["Linear"],
                }
            },
            "format": "float-quantized",
            "quant_method": "compressed-tensors",
        }
    )


@pytest.mark.parametrize(
    "weights,w13_scale_shape,w2_scale_shape",
    [
        # One scale per 128x128 block of the 2 experts' [512, 256] w13 / [256, 256] w2.
        pytest.param(
            {"strategy": "block", "block_structure": [128, 128]},
            (2, 4, 2),
            (2, 2, 2),
            id="block",
        ),
        # Channel and tensor already used `weight_scale`; they must keep doing so.
        pytest.param({"strategy": "channel"}, (2, 512, 1), (2, 256, 1), id="channel"),
        pytest.param({"strategy": "tensor"}, (2, 2), (2,), id="tensor"),
    ],
)
def test_fp8_experts_register_compressed_tensors_scale_names(
    make_fp8_experts, weights, w13_scale_shape, w2_scale_shape
):
    """compressed-tensors names every scale `weight_scale`; the fused layer must
    register that name, not the DeepSeek-style `weight_scale_inv`."""
    quant = _compressed_tensors_fp8_config(weights)
    layer = make_fp8_experts(quant, 256, tp_size=1, tp_rank=0)

    assert isinstance(layer.quant_method, VllmFp8MoEMethodTPU)
    params = dict(layer.named_parameters())
    assert not [name for name in params if name.endswith("weight_scale_inv")]
    assert params["w13_weight_scale"].shape == w13_scale_shape
    assert params["w2_weight_scale"].shape == w2_scale_shape
    # Expert loaders pass the checkpoint's own tensor name to the loader.
    w2_scale = params["w2_weight_scale"]
    scales = torch.arange(w2_scale[0].numel(), dtype=torch.float32).reshape(
        w2_scale.shape[1:]
    )
    for proj in ("gate", "up", "down"):
        list(layer.load_weights([(f"0.{proj}_proj.weight_scale", scales)]))
    torch.testing.assert_close(w2_scale[0], scales)
    gate, up = params["w13_weight_scale"][0].reshape(2, *scales.shape)
    torch.testing.assert_close(gate, scales)
    torch.testing.assert_close(up, scales)

    layer.quant_method.process_weights_after_loading(layer)
    params = dict(layer.named_parameters())
    assert "w13_weight_scale" not in params and "w2_weight_scale" not in params
    assert "w13_weight_scale_inv" in params and "w2_weight_scale_inv" in params
