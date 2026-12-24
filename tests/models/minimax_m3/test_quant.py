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
"""CPU unit and shared-contract tests for MiniMax-M3.1 MXFP8 and NVFP4 paths."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.model_loader.utils import configure_quant_config

import vllm_torchtpu.envs as envs
from vllm_torchtpu.layers.adapter.quantization.unquantized import (
    VllmUnquantizedLinearMethod,
)
from vllm_torchtpu.models.minimax_m3.model import (
    MiniMaxM3Model,
    MiniMaxM3SparseForConditionalGeneration,
)
from vllm_torchtpu.models.minimax_m3.quant import (
    MXFP8_BLOCK_SIZE,
    VllmMiniMaxNvfp4MoEMethod,
    VllmMxfp8Config,
    VllmMxfp8LinearMethod,
    dequantize_mxfp8_to_bf16,
    nvfp4_global_scale_to_scale2,
)


class _FakeActivation:
    def __init__(self, value: str) -> None:
        self.value = value


class _FakeRoutedExperts(RoutedExperts):
    """Minimal RoutedExperts subclass for isolated CPU contract tests."""

    def __init__(
        self,
        num_experts: int = 2,
        experts_per_token: int = 2,
        activation: str = "silu",
        use_ep: bool = False,
    ) -> None:
        torch.nn.Module.__init__(self)
        self.moe_config = MagicMock()
        self.moe_config.num_experts = num_experts
        self.moe_config.experts_per_token = experts_per_token
        self.moe_config.ep_size = 1
        self.moe_config.ep_rank = 0
        self.moe_config.is_sequence_parallel = False
        self.moe_config.has_bias = False
        self.moe_config.is_act_and_mul = True
        self.moe_config.moe_parallel_config = MagicMock()
        self.moe_config.moe_parallel_config.use_ep = use_ep
        self.global_num_experts = num_experts
        self.expert_placement_strategy = "linear"
        self.activation = _FakeActivation(activation)
        self.use_grouped_topk = False
        self.capture_fn = None


def test_dequantize_mxfp8_to_bf16() -> None:
    torch.manual_seed(0)
    n, k = 16, MXFP8_BLOCK_SIZE * 4
    w_fp8 = torch.randn(n, k).to(torch.float8_e4m3fn)
    exponents = torch.randint(120, 134, (n, k // MXFP8_BLOCK_SIZE), dtype=torch.uint8)

    got = dequantize_mxfp8_to_bf16(w_fp8, exponents)
    assert got.dtype == torch.bfloat16
    assert got.shape == (n, k)

    scale = (2.0 ** (exponents.to(torch.float32) - 127.0)).repeat_interleave(
        MXFP8_BLOCK_SIZE, dim=1
    )
    expected = (w_fp8.to(torch.float32) * scale).to(torch.bfloat16)
    torch.testing.assert_close(got, expected, rtol=0.0, atol=0.0)

    with pytest.raises(ValueError, match="uint8"):
        dequantize_mxfp8_to_bf16(w_fp8, exponents.to(torch.int32))


@pytest.mark.parametrize("scale_dtype", [torch.uint8, torch.float8_e8m0fnu])
def test_vllm_mxfp8_linear_method_lifecycle(
    tensor_parallel_group, scale_dtype: torch.dtype
) -> None:
    """VllmMxfp8LinearMethod create -> process ([K, N] BF16, drops scale) -> apply."""
    del tensor_parallel_group
    torch.manual_seed(7)
    n, k = 16, MXFP8_BLOCK_SIZE * 2
    layer = torch.nn.Module()
    method = VllmMxfp8LinearMethod(block_size=MXFP8_BLOCK_SIZE)
    method.create_weights(
        layer,
        input_size_per_partition=k,
        output_partition_sizes=[n],
        input_size=k,
        output_size=n,
        params_dtype=torch.bfloat16,
    )
    assert layer.weight.shape == (n, k)
    assert layer.weight.dtype == torch.float8_e4m3fn
    assert layer.weight_scale.shape == (n, k // MXFP8_BLOCK_SIZE)
    assert layer.weight_scale.dtype == torch.uint8

    w_fp8 = torch.randn(n, k).to(torch.float8_e4m3fn)
    exponents = torch.randint(124, 131, (n, k // MXFP8_BLOCK_SIZE), dtype=torch.uint8)
    layer.weight.data.copy_(w_fp8)
    if scale_dtype == torch.uint8:
        layer.weight_scale.data.copy_(exponents)
    else:
        layer.weight_scale = torch.nn.Parameter(
            exponents.view(torch.float8_e8m0fnu).clone(), requires_grad=False
        )

    method.process_weights_after_loading(layer)
    assert not hasattr(layer, "weight_scale")
    assert layer.weight.shape == (k, n)
    assert layer.weight.dtype == torch.bfloat16

    expected_w = dequantize_mxfp8_to_bf16(w_fp8, exponents).transpose(0, 1)
    torch.testing.assert_close(layer.weight.data, expected_w, rtol=0.0, atol=0.0)

    x = torch.randn(3, k, dtype=torch.bfloat16)
    bias = torch.randn(n, dtype=torch.bfloat16)
    torch.testing.assert_close(
        method.apply(layer, x), torch.matmul(x, expected_w), rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(
        method.apply(layer, x, bias=bias),
        torch.matmul(x, expected_w) + bias,
        rtol=0.0,
        atol=0.0,
    )


def test_nvfp4_global_scale_to_scale2() -> None:
    gs = torch.tensor([2.0, 0.25, 4.0], dtype=torch.float32)
    s2 = nvfp4_global_scale_to_scale2(gs)
    torch.testing.assert_close(
        s2, torch.tensor([0.5, 4.0, 0.25], dtype=torch.float32), rtol=0.0, atol=0.0
    )

    with pytest.raises(ValueError, match="non-zero"):
        nvfp4_global_scale_to_scale2(torch.tensor([1.0, 0.0], dtype=torch.float32))


def test_minimax_nvfp4_locks_w4a16_and_builds_compact_u8_scales(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MiniMax NVFP4 locks out fused EP W4A8 and emits compact 3D uint8 E4M3 scales."""
    monkeypatch.setattr(envs, "MOE_REQUANTIZE_BLOCK_SIZE", None)
    monkeypatch.setattr(envs, "USE_MOE_FUSED_EP_KERNEL", True)
    monkeypatch.setattr(envs, "MOE_FUSED_EP_ENABLE_W4A8", True)

    e_cnt, two_i, h_dim, group_size = 2, 32, 64, 16
    inter = two_i // 2
    layer = _FakeRoutedExperts(num_experts=e_cnt, activation="silu", use_ep=True)

    # Raw E4M3 block scales stored as uint8 (compressed-tensors format).
    raw_w13_fp8 = torch.full(
        (e_cnt, two_i, h_dim // group_size), 1.5, dtype=torch.float8_e4m3fn
    )
    raw_w2_fp8 = torch.full(
        (e_cnt, h_dim, inter // group_size), 0.75, dtype=torch.float8_e4m3fn
    )
    # compressed-tensors stores quant scales (`weight_global_scale`); reciprocal is 1/s.
    raw_g13 = torch.tensor([[2.0, 4.0], [8.0, 0.5]], dtype=torch.float32)
    raw_g2 = torch.tensor([2.0, 4.0], dtype=torch.float32)

    layer.w13_weight = torch.nn.Parameter(
        torch.randint(0, 256, (e_cnt, two_i, h_dim // 2), dtype=torch.uint8),
        requires_grad=False,
    )
    layer.w2_weight = torch.nn.Parameter(
        torch.randint(0, 256, (e_cnt, h_dim, inter // 2), dtype=torch.uint8),
        requires_grad=False,
    )
    layer.w13_weight_scale = torch.nn.Parameter(
        raw_w13_fp8.view(torch.uint8).clone(), requires_grad=False
    )
    layer.w2_weight_scale = torch.nn.Parameter(
        raw_w2_fp8.view(torch.uint8).clone(), requires_grad=False
    )
    layer.w13_weight_scale_2 = torch.nn.Parameter(raw_g13.clone(), requires_grad=False)
    layer.w2_weight_scale_2 = torch.nn.Parameter(raw_g2.clone(), requires_grad=False)

    method = VllmMiniMaxNvfp4MoEMethod(VllmMxfp8Config(), layer.moe_config)
    assert method.allow_fused_ep is False
    assert method._use_compact_u8_scales is True

    with (
        patch(
            "vllm_torchtpu.layers.adapter.quantization.nvfp4._prebuild_w4a8"
        ) as mock_prebuild_w4a8,
        patch(
            "vllm_torchtpu.layers.adapter.quantization.nvfp4.load_kmajor_fp4"
        ) as mock_load,
        patch(
            "vllm_torchtpu.layers.adapter.quantization.nvfp4.moe_routing.register_experts_start_buffer"
        ),
        patch(
            "vllm_torchtpu.layers.adapter.quantization.nvfp4.prebuild_fused_moe_kernel"
        ) as mock_prebuild,
    ):
        mock_load.side_effect = lambda t: torch.zeros(
            t.shape[0], t.shape[-1] * 2, t.shape[1], dtype=torch.uint8
        )
        method.process_weights_after_loading(layer)

        mock_prebuild_w4a8.assert_not_called()
        mock_prebuild.assert_called_once_with(
            topk_weights_float32=False,
            topk=2,
            activation="silu",
            use_ep=True,
            has_global_scale=True,
        )

    assert layer.w13_weight_scale.dtype == torch.uint8
    assert layer.w13_weight_scale.shape == (e_cnt, h_dim // group_size, two_i)
    assert layer.w2_weight_scale.dtype == torch.uint8
    assert layer.w2_weight_scale.shape == (e_cnt, inter // group_size, h_dim)
    assert layer.w13_global_scale.dtype == torch.float32
    assert layer.w13_global_scale.shape == (e_cnt, 1, two_i)
    assert layer.w2_global_scale.dtype == torch.float32
    assert layer.w2_global_scale.shape == (e_cnt, 1, h_dim)

    # Effective scale (compact uint8 E4M3 * FP32 global scale) must match 1/raw_g.
    eff_w13 = (
        layer.w13_weight_scale.view(torch.float8_e4m3fn).to(torch.float32)
        * layer.w13_global_scale
    )
    exp_g13 = torch.cat(
        [
            (1.0 / raw_g13[:, 0:1]).unsqueeze(-1).expand(-1, 1, inter),
            (1.0 / raw_g13[:, 1:2]).unsqueeze(-1).expand(-1, 1, inter),
        ],
        dim=-1,
    )
    exp_w13 = raw_w13_fp8.to(torch.float32).transpose(-1, -2) * exp_g13
    torch.testing.assert_close(eff_w13, exp_w13, rtol=0.0, atol=0.0)

    eff_w2 = (
        layer.w2_weight_scale.view(torch.float8_e4m3fn).to(torch.float32)
        * layer.w2_global_scale
    )
    exp_w2 = raw_w2_fp8.to(torch.float32).transpose(-1, -2) * (1.0 / raw_g2).view(
        -1, 1, 1
    )
    torch.testing.assert_close(eff_w2, exp_w2, rtol=0.0, atol=0.0)


def test_minimax_nvfp4_apply_forwards_global_scales_to_fused_moe_gmm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """process_weights_after_loading -> apply_monolithic forwards global scales."""
    monkeypatch.setattr(envs, "USE_MOE_FUSED_EP_KERNEL", True)
    monkeypatch.setattr(envs, "MOE_FUSED_EP_ENABLE_W4A8", True)
    monkeypatch.setattr(envs, "MOE_REQUANTIZE_BLOCK_SIZE", None)

    e_cnt, two_i, h_dim, group_size = 2, 32, 64, 16
    inter = two_i // 2
    layer = _FakeRoutedExperts(
        num_experts=e_cnt, experts_per_token=2, activation="silu"
    )
    layer.w13_weight = torch.nn.Parameter(
        torch.zeros(e_cnt, two_i, h_dim // 2, dtype=torch.uint8), requires_grad=False
    )
    layer.w2_weight = torch.nn.Parameter(
        torch.zeros(e_cnt, h_dim, inter // 2, dtype=torch.uint8), requires_grad=False
    )
    layer.w13_weight_scale = torch.nn.Parameter(
        torch.full((e_cnt, two_i, h_dim // group_size), 1.0, dtype=torch.float8_e4m3fn)
        .view(torch.uint8)
        .clone(),
        requires_grad=False,
    )
    layer.w2_weight_scale = torch.nn.Parameter(
        torch.full((e_cnt, h_dim, inter // group_size), 1.0, dtype=torch.float8_e4m3fn)
        .view(torch.uint8)
        .clone(),
        requires_grad=False,
    )
    layer.w13_weight_scale_2 = torch.nn.Parameter(
        torch.ones(e_cnt, 2, dtype=torch.float32), requires_grad=False
    )
    layer.w2_weight_scale_2 = torch.nn.Parameter(
        torch.ones(e_cnt, dtype=torch.float32), requires_grad=False
    )

    method = VllmMiniMaxNvfp4MoEMethod(VllmMxfp8Config(), layer.moe_config)
    with (
        patch(
            "vllm_torchtpu.layers.adapter.quantization.nvfp4.load_kmajor_fp4",
            side_effect=lambda t: torch.zeros(
                t.shape[0], t.shape[-1] * 2, t.shape[1], dtype=torch.uint8
            ),
        ),
        patch(
            "vllm_torchtpu.layers.adapter.quantization.nvfp4.moe_routing.register_experts_start_buffer",
            side_effect=lambda lyr, device=None: lyr.register_buffer(
                "_experts_start", torch.tensor(0, dtype=torch.int32)
            ),
        ),
        patch(
            "vllm_torchtpu.layers.adapter.quantization.nvfp4.prebuild_fused_moe_kernel"
        ),
    ):
        method.process_weights_after_loading(layer)
    assert method._compact_u8_active is True

    x = torch.randn(4, h_dim, dtype=torch.bfloat16)
    router_logits = torch.randn(4, e_cnt, dtype=torch.bfloat16)
    expected_out = torch.ones(4, h_dim, dtype=torch.bfloat16)

    with (
        patch(
            "vllm_torchtpu.layers.adapter.quantization.nvfp4.enable_pipelined_collective_and_compute",
            return_value=False,
        ),
        patch(
            "vllm_torchtpu.layers.adapter.quantization.nvfp4.moe_routing.route",
            return_value=(
                torch.full((4, 2), 0.5, dtype=torch.float32),
                torch.zeros((4, 2), dtype=torch.int32),
            ),
        ),
        patch(
            "vllm_torchtpu.layers.adapter.fused_moe_ep.fused_moe_ep",
        ) as mock_fused_ep,
        patch(
            "vllm_torchtpu.layers.adapter.quantization.nvfp4.fused_moe_gmm",
            return_value=expected_out,
        ) as mock_gmm,
    ):
        out = method.apply_monolithic(layer, x, router_logits)

    assert torch.equal(out, expected_out)
    mock_fused_ep.assert_not_called()
    mock_gmm.assert_called_once()
    call_kwargs = mock_gmm.call_args.kwargs
    assert call_kwargs["w1_global_scale"] is layer.w13_global_scale
    assert call_kwargs["w2_global_scale"] is layer.w2_global_scale


def test_vllm_mxfp8_config_from_config_and_get_quant_method() -> None:
    """VllmMxfp8Config normalizes VL prefixes and validates Linear vs NVFP4 MoE."""
    cfg = VllmMxfp8Config.from_config(
        {
            "activation_scheme": "dynamic",
            "weight_block_size": [1, 32],
            "ignored_layers": [
                "language_model.lm_head",
                "language_model.model.dspark.layers.0.self_attn.o_proj",
                "model.layers.0.self_attn.index_q_proj",
            ],
            "group_size": 16,
            "moe_quant_algo": "NVFP4",
            "moe_quant_format": "nvfp4-pack-quantized",
        }
    )
    assert "lm_head" in cfg.ignored_layers
    assert "model.layers.0.self_attn.o_proj" not in cfg.ignored_layers
    assert "model.layers.0.self_attn.index_q_proj" in cfg.ignored_layers

    linear = LinearBase.__new__(LinearBase)
    torch.nn.Module.__init__(linear)
    assert isinstance(
        cfg.get_quant_method(linear, "model.layers.0.self_attn.o_proj"),
        VllmMxfp8LinearMethod,
    )
    assert isinstance(
        cfg.get_quant_method(linear, "lm_head"),
        VllmUnquantizedLinearMethod,
    )

    # Verify packed_modules_mapping["qkv_proj"] covers all 5 fused shards via
    # configure_quant_config: all-ignored -> unquantized, none-ignored -> MXFP8,
    # partial indexer-only ignore -> ValueError (shard precision mismatch).
    qkv_prefix = "model.layers.0.self_attn.qkv_proj"
    configure_quant_config(cfg, MiniMaxM3SparseForConditionalGeneration)
    with pytest.raises(ValueError):
        cfg.get_quant_method(linear, qkv_prefix)

    cfg_all_qkv_ignored = VllmMxfp8Config.from_config(
        {
            "ignored_layers": [
                "language_model.model.layers.0.self_attn.q_proj",
                "language_model.model.layers.0.self_attn.k_proj",
                "language_model.model.layers.0.self_attn.v_proj",
                "language_model.model.layers.0.self_attn.index_q_proj",
                "language_model.model.layers.0.self_attn.index_k_proj",
            ],
        }
    )
    configure_quant_config(cfg_all_qkv_ignored, MiniMaxM3SparseForConditionalGeneration)
    assert isinstance(
        cfg_all_qkv_ignored.get_quant_method(linear, qkv_prefix),
        VllmUnquantizedLinearMethod,
    )

    cfg_none_ignored = VllmMxfp8Config.from_config({"ignored_layers": []})
    configure_quant_config(cfg_none_ignored, MiniMaxM3SparseForConditionalGeneration)
    assert isinstance(
        cfg_none_ignored.get_quant_method(linear, qkv_prefix),
        VllmMxfp8LinearMethod,
    )

    moe_layer = _FakeRoutedExperts()
    with patch.object(cfg, "get_moe_config", return_value=moe_layer.moe_config):
        moe_method = cfg.get_quant_method(
            moe_layer, "model.layers.3.block_sparse_moe.experts"
        )
    assert isinstance(moe_method, VllmMiniMaxNvfp4MoEMethod)
    assert moe_method.allow_fused_ep is False

    # Unsupported / unquantized routed expert configs raise NotImplementedError.
    for bad_cfg, match in (
        ({"moe_quant_algo": None}, "moe_quant_algo"),
        ({"moe_quant_algo": "FP8"}, "moe_quant_algo"),
        (
            {"moe_quant_algo": "NVFP4", "moe_quant_format": "custom-nvfp4"},
            "moe_quant_format",
        ),
        ({"moe_quant_algo": "NVFP4", "group_size": 32}, "group_size"),
        (
            {
                "moe_quant_algo": "NVFP4",
                "ignored_layers": ["model.layers.3.block_sparse_moe.experts"],
            },
            "unquantized routed",
        ),
    ):
        cfg_bad = VllmMxfp8Config.from_config(bad_cfg)
        with pytest.raises(NotImplementedError, match=match):
            cfg_bad.get_quant_method(
                moe_layer, "model.layers.3.block_sparse_moe.experts"
            )

    # Non-1 row block size raises on quantized linears but keeps ignored_layers intact.
    cfg_bad_row = VllmMxfp8Config.from_config(
        {"weight_block_size": [2, 32], "ignored_layers": ["lm_head"]}
    )
    assert isinstance(
        cfg_bad_row.get_quant_method(linear, "lm_head"), VllmUnquantizedLinearMethod
    )
    with pytest.raises(NotImplementedError, match="row block size 1"):
        cfg_bad_row.get_quant_method(linear, "model.layers.0.self_attn.o_proj")


def test_minimax_load_weights_remaps_mxfp8_and_nvfp4_suffixes() -> None:
    """load_weights strips VL prefix, skips unused keys, and remaps quant suffixes."""
    model = MiniMaxM3Model.__new__(MiniMaxM3Model)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(num_local_experts=2)

    recorded: dict[str, tuple[torch.Tensor, tuple[object, ...], dict[str, object]]] = {}

    def _make_param(key: str, shape: tuple[int, ...], dtype: torch.dtype):
        p = torch.nn.Parameter(torch.zeros(shape, dtype=dtype), requires_grad=False)

        def _loader(param, loaded_weight, *args, **kwargs):
            recorded[key] = (loaded_weight.clone(), args, kwargs)

        p.weight_loader = _loader  # type: ignore[attr-defined]
        return p

    fake_params = {
        "layers.0.self_attn.qkv_proj.weight_scale": _make_param(
            "qkv_scale", (4, 2), torch.uint8
        ),
        "layers.3.block_sparse_moe.experts.w13_weight": _make_param(
            "e_w13", (2, 4, 2), torch.uint8
        ),
        "layers.3.block_sparse_moe.experts.w13_weight_scale_2": _make_param(
            "e_s2", (2, 2), torch.float32
        ),
    }

    wrapper = MiniMaxM3SparseForConditionalGeneration.__new__(
        MiniMaxM3SparseForConditionalGeneration
    )
    torch.nn.Module.__init__(wrapper)
    wrapper.model = model

    raw_scale_inv_u8 = torch.tensor([[127, 128], [126, 129]], dtype=torch.uint8)
    raw_scale_inv = raw_scale_inv_u8.view(torch.float8_e8m0fnu)
    raw_packed = torch.ones((4, 2), dtype=torch.uint8)
    raw_gscale = torch.tensor(2.0, dtype=torch.float32)

    weights = [
        ("vision_tower.blocks.0.weight", torch.zeros(2)),
        ("language_model.model.dspark.layers.0.weight", torch.zeros(2)),
        ("model.mtp.layers.0.weight", torch.zeros(2)),
        (
            "language_model.model.layers.3.block_sparse_moe.experts.0.w1.input_global_scale",
            torch.tensor(1.0),
        ),
        (
            "language_model.model.layers.0.self_attn.q_proj.weight_scale_inv",
            raw_scale_inv,
        ),
        (
            "language_model.model.layers.3.block_sparse_moe.experts.0.w1.weight_packed",
            raw_packed,
        ),
        (
            "language_model.model.layers.3.block_sparse_moe.experts.0.w1.weight_global_scale",
            raw_gscale,
        ),
    ]

    with (
        patch.object(
            MiniMaxM3Model, "named_parameters", return_value=list(fake_params.items())
        ),
        patch.object(
            MiniMaxM3Model,
            "get_expert_mapping",
            return_value=[("experts.w13_weight", "experts.0.w1.weight", 0, "w1")],
        ),
    ):
        loaded = wrapper.load_weights(weights)

    assert "model.layers.0.self_attn.qkv_proj.weight_scale" in loaded
    assert "model.layers.3.block_sparse_moe.experts.w13_weight" in loaded
    assert "model.layers.3.block_sparse_moe.experts.w13_weight_scale_2" in loaded
    assert recorded["qkv_scale"][0].dtype == torch.uint8
    assert torch.equal(recorded["qkv_scale"][0], raw_scale_inv_u8)
    assert recorded["qkv_scale"][1] == ("q",)
    assert torch.equal(recorded["e_w13"][0], raw_packed)
    assert recorded["e_w13"][2] == {"shard_id": "w1", "expert_id": 0}
    assert torch.equal(recorded["e_s2"][0], raw_gscale)
    assert recorded["e_s2"][2] == {"shard_id": "w1", "expert_id": 0}


def test_minimax_unused_checkpoint_weight_skips_vision_and_draft() -> None:
    """IO-layer unused filter skips vision/draft heads and keeps text/MoE."""
    is_unused = MiniMaxM3SparseForConditionalGeneration.is_unused_checkpoint_weight
    assert is_unused("vision_tower.blocks.0.attn.qkv.weight")
    assert is_unused("multi_modal_projector.linear.weight")
    assert is_unused("patch_merge_mlp.fc1.weight")
    assert is_unused("language_model.model.dspark.layers.0.self_attn.q_proj.weight")
    assert is_unused("model.mtp.layers.0.weight")
    assert not is_unused("language_model.model.layers.0.self_attn.q_proj.weight")
    assert not is_unused(
        "language_model.model.layers.3.block_sparse_moe.experts.0.w1.weight_global_scale"
    )


def test_minimax_nvfp4_rejects_moe_requantize_block_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """VllmMiniMaxNvfp4MoEMethod fails fast if MOE_REQUANTIZE_BLOCK_SIZE is set."""
    monkeypatch.setattr(envs, "MOE_REQUANTIZE_BLOCK_SIZE", 128)
    layer = _FakeRoutedExperts(num_experts=2, activation="silu", use_ep=True)
    method = VllmMiniMaxNvfp4MoEMethod(VllmMxfp8Config(), layer.moe_config)
    with pytest.raises(ValueError, match="MOE_REQUANTIZE_BLOCK_SIZE"):
        method.process_weights_after_loading(layer)


def test_minimax_nvfp4_dummy_load_format_skips_zero_scale_inversion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under --load-format dummy, zeroed scale_2 tensors bypass reciprocal check."""
    from vllm_torchtpu.layers.adapter.quantization.nvfp4 import VllmNvfp4MoEMethod
    from vllm_torchtpu.models.minimax_m3 import quant as quant_mod

    layer = _FakeRoutedExperts(num_experts=2, activation="silu", use_ep=True)
    layer.w13_weight_scale_2 = torch.nn.Parameter(
        torch.zeros((2, 2), dtype=torch.float32), requires_grad=False
    )
    layer.w2_weight_scale_2 = torch.nn.Parameter(
        torch.zeros((2,), dtype=torch.float32), requires_grad=False
    )
    method = VllmMiniMaxNvfp4MoEMethod(VllmMxfp8Config(), layer.moe_config)
    dummy_cfg = SimpleNamespace(load_config=SimpleNamespace(load_format="dummy"))
    super_calls: list[object] = []

    monkeypatch.setattr(quant_mod, "get_current_vllm_config_or_none", lambda: dummy_cfg)
    monkeypatch.setattr(
        VllmNvfp4MoEMethod,
        "process_weights_after_loading",
        lambda self, lyr: super_calls.append(lyr),
    )
    method.process_weights_after_loading(layer)
    assert super_calls == [layer]


def test_minimax_nvfp4_non_dummy_vllm_config_inverts_scales(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With a non-dummy vllm_config (real checkpoint load), scales are inverted."""
    from vllm_torchtpu.layers.adapter.quantization.nvfp4 import VllmNvfp4MoEMethod
    from vllm_torchtpu.models.minimax_m3 import quant as quant_mod

    layer = _FakeRoutedExperts(num_experts=2, activation="silu", use_ep=True)
    layer.w13_weight_scale_2 = torch.nn.Parameter(
        torch.tensor([[2.0, 4.0], [8.0, 16.0]], dtype=torch.float32),
        requires_grad=False,
    )
    layer.w2_weight_scale_2 = torch.nn.Parameter(
        torch.tensor([2.0, 4.0], dtype=torch.float32), requires_grad=False
    )
    method = VllmMiniMaxNvfp4MoEMethod(VllmMxfp8Config(), layer.moe_config)
    auto_cfg = SimpleNamespace(load_config=SimpleNamespace(load_format="auto"))
    super_calls: list[object] = []

    monkeypatch.setattr(quant_mod, "get_current_vllm_config_or_none", lambda: auto_cfg)
    monkeypatch.setattr(
        VllmNvfp4MoEMethod,
        "process_weights_after_loading",
        lambda self, lyr: super_calls.append(lyr),
    )
    method.process_weights_after_loading(layer)
    assert super_calls == [layer]
    torch.testing.assert_close(
        layer.w13_weight_scale_2.data,
        torch.tensor([[0.5, 0.25], [0.125, 0.0625]], dtype=torch.float32),
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        layer.w2_weight_scale_2.data,
        torch.tensor([0.5, 0.25], dtype=torch.float32),
        rtol=0.0,
        atol=0.0,
    )
