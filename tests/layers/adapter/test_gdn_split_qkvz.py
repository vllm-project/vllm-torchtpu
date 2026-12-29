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
"""Unit tests for load-time GDN `in_proj_qkvz` splitting (`TPU_GDN_SPLIT_QKVZ_PROJ`)."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_torchtpu.experimental.export import weight_mapper
from vllm_torchtpu.kernels.quantized_matmul.util import xla_quantized_matmul
from vllm_torchtpu.layers.adapter.custom_ops import gdn_attention_op
from vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op import (
    VllmGatedDeltaNetAttention,
)
from vllm_torchtpu.layers.adapter.linear_common import (
    SPLIT_QKVZ_APPLIED_ATTR,
    WEIGHT_FLIPPED_ATTR,
    _split_quantized_matmul_2_jax,
)
from vllm_torchtpu.layers.adapter.quantization.fp8 import (
    ATTN_OUT_FENCE_OP_ATTR,
    VllmFp8LinearMethodTPU,
)
from vllm_torchtpu.weight_sync import manifest_generator

pytestmark = pytest.mark.cpu_test


def _make_gdn_attn(
    *,
    hidden_size: int = 32,
    num_k_heads: int = 2,
    num_v_heads: int = 4,
    head_k_dim: int = 8,
    head_v_dim: int = 8,
    tp_size: int = 1,
    flipped: bool = True,
    weight_dtype: torch.dtype = torch.float8_e4m3fn,
    scale_ndim: int = 1,
    with_bias: bool = False,
    with_base_layer: bool = False,
    with_attn_out_fence: bool = False,
    use_fp8_quant_method: bool = True,
    w8a16_max_rows: int = 0,
) -> tuple[VllmGatedDeltaNetAttention, int, int]:
    """Build a minimal `VllmGatedDeltaNetAttention` for load-time split tests."""
    attn = VllmGatedDeltaNetAttention.__new__(VllmGatedDeltaNetAttention)
    torch.nn.Module.__init__(attn)
    attn.prefix = "layers.0.linear_attn"
    attn.num_k_heads = num_k_heads
    attn.num_v_heads = num_v_heads
    attn.head_k_dim = head_k_dim
    attn.head_v_dim = head_v_dim
    attn.key_dim = num_k_heads * head_k_dim
    attn.value_dim = num_v_heads * head_v_dim
    attn.tp_size = tp_size
    attn.gqa_interleaved_layout = False
    attn._split_qkvz_proj_enabled = True
    attn._split_qkvz_ready = False
    attn._qkv_w = None
    attn._z_w = None
    attn._qkv_s = None
    attn._z_s = None

    qkv_size = attn.tp_head_geometry.local_conv_dim(head_k_dim, head_v_dim)
    z_size = attn.value_dim // tp_size
    total_out = qkv_size + z_size

    gen = torch.Generator().manual_seed(17)
    w_kn = torch.randn((hidden_size, total_out), generator=gen).to(weight_dtype)
    w = w_kn if flipped else w_kn.transpose(0, 1).contiguous()
    if scale_ndim == 1:
        s = torch.rand((total_out,), generator=gen, dtype=torch.float32) * 0.1 + 0.01
    else:
        s = torch.ones((1, 1, 1, total_out), dtype=torch.float32)

    proj = torch.nn.Module()
    proj.weight = torch.nn.Parameter(w, requires_grad=False)
    proj.weight_scale = torch.nn.Parameter(s, requires_grad=False)
    proj.bias = (
        torch.nn.Parameter(torch.zeros(total_out), requires_grad=False)
        if with_bias
        else None
    )
    if use_fp8_quant_method:
        quant_method = VllmFp8LinearMethodTPU.__new__(VllmFp8LinearMethodTPU)
        quant_method.w8a16_max_rows = w8a16_max_rows
        proj.quant_method = quant_method
    else:
        proj.quant_method = SimpleNamespace(w8a16_max_rows=w8a16_max_rows)
    if with_attn_out_fence:
        setattr(proj, ATTN_OUT_FENCE_OP_ATTR, lambda x: x)
    if flipped:
        setattr(proj, WEIGHT_FLIPPED_ATTR, True)
    if with_base_layer:
        proj.base_layer = torch.nn.Module()
    attn.in_proj_qkvz = proj

    conv = torch.nn.Module()
    conv.weight = torch.nn.Parameter(torch.ones((qkv_size, 1, 4)), requires_grad=False)
    attn.conv1d = conv
    return attn, qkv_size, z_size


class TestSplitQuantizedMatmul2Jax:
    @pytest.mark.parametrize("w8a16_max_rows", [0, 16], ids=["w8a8", "w8a16"])
    def test_matches_merged_xla_quantized_matmul(self, w8a16_max_rows: int) -> None:
        rng = np.random.default_rng(123 + w8a16_max_rows)
        m, k, n0, n1 = 16, 64, 48, 32
        x = jnp.asarray(rng.standard_normal((m, k)), dtype=jnp.bfloat16)
        w0 = jnp.asarray(rng.standard_normal((k, n0)), dtype=jnp.float8_e4m3fn)
        w1 = jnp.asarray(rng.standard_normal((k, n1)), dtype=jnp.float8_e4m3fn)
        s0 = jnp.asarray(rng.uniform(0.01, 0.1, size=(n0,)), dtype=jnp.float32)
        s1 = jnp.asarray(rng.uniform(0.01, 0.1, size=(n1,)), dtype=jnp.float32)

        out0, out1 = _split_quantized_matmul_2_jax(
            x, w0, s0, w1, s1, w8a16_max_rows=w8a16_max_rows
        )
        w_merged = jnp.concatenate([w0, w1], axis=1)
        s_merged = jnp.concatenate([s0, s1], axis=0)
        ref = xla_quantized_matmul(
            x, w_merged, s_merged, quantize_activation=(w8a16_max_rows == 0)
        )
        np.testing.assert_array_equal(np.asarray(out0), np.asarray(ref[:, :n0]))
        np.testing.assert_array_equal(np.asarray(out1), np.asarray(ref[:, n0:]))

    def test_validates_shapes_and_dtypes(self) -> None:
        x = jnp.zeros((4, 16), dtype=jnp.bfloat16)
        w0 = jnp.zeros((16, 8), dtype=jnp.float8_e4m3fn)
        s0 = jnp.ones((8,), dtype=jnp.float32)
        w1 = jnp.zeros((16, 4), dtype=jnp.float8_e4m3fn)
        s1 = jnp.ones((4,), dtype=jnp.float32)

        with pytest.raises(ValueError, match="hidden dim"):
            _split_quantized_matmul_2_jax(
                x, w0, s0, jnp.zeros((8, 4), dtype=jnp.float8_e4m3fn), s1
            )
        with pytest.raises(ValueError, match="dtypes must match"):
            _split_quantized_matmul_2_jax(
                x, w0, s0, jnp.zeros((16, 4), dtype=jnp.int8), s1
            )
        with pytest.raises(ValueError, match="1-D matching output dims"):
            _split_quantized_matmul_2_jax(
                x, w0, jnp.ones((1, 8), dtype=jnp.float32), w1, s1
            )


class TestGdnSplitQkvzLoadAndForward:
    @pytest.mark.parametrize("flipped", [True, False], ids=["kn_flipped", "nk_vllm"])
    def test_load_time_split_frees_merged_and_is_idempotent(
        self, flipped: bool
    ) -> None:
        attn, qkv_size, z_size = _make_gdn_attn(flipped=flipped)
        orig_w = attn.in_proj_qkvz.weight.clone()
        orig_kn = orig_w if flipped else orig_w.transpose(0, 1).contiguous()
        orig_s = attn.in_proj_qkvz.weight_scale.clone()

        with patch.object(
            gdn_attention_op, "fresh_buffer", side_effect=lambda t: t.clone()
        ):
            attn.process_weights_after_loading()
            # Re-entering must be a no-op (reload/dummy_loader safety).
            attn.process_weights_after_loading()

        assert attn._split_qkvz_ready is True
        assert getattr(attn.in_proj_qkvz, SPLIT_QKVZ_APPLIED_ATTR, False) is True
        assert attn.in_proj_qkvz.weight.numel() == 0
        assert attn.in_proj_qkvz.weight_scale.numel() == 0
        assert attn._qkv_w is not None and attn._z_w is not None
        assert attn._qkv_s is not None and attn._z_s is not None
        assert torch.equal(
            attn._qkv_w.view(torch.uint8), orig_kn[:, :qkv_size].view(torch.uint8)
        )
        assert torch.equal(
            attn._z_w.view(torch.uint8), orig_kn[:, qkv_size:].view(torch.uint8)
        )
        assert torch.equal(attn._qkv_s, orig_s[:qkv_size])
        assert torch.equal(attn._z_s, orig_s[qkv_size:])
        assert attn._qkv_w.shape == (32, qkv_size)
        assert attn._z_w.shape == (32, z_size)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"with_bias": True},
            {"weight_dtype": torch.bfloat16},
            {"scale_ndim": 4},
            {"with_base_layer": True},
            {"use_fp8_quant_method": False},
            {"with_attn_out_fence": True},
        ],
        ids=[
            "bias",
            "bf16_weight",
            "block_scale",
            "lora_base_layer",
            "other_quant_method",
            "attn_out_fence",
        ],
    )
    def test_skips_ineligible_in_proj_qkvz(self, kwargs: dict) -> None:
        attn, _, _ = _make_gdn_attn(**kwargs)
        orig_numel = attn.in_proj_qkvz.weight.numel()
        with patch.object(
            gdn_attention_op, "fresh_buffer", side_effect=lambda t: t.clone()
        ):
            attn.process_weights_after_loading()

        assert attn._split_qkvz_ready is False
        assert getattr(attn.in_proj_qkvz, SPLIT_QKVZ_APPLIED_ATTR, False) is False
        assert attn.in_proj_qkvz.weight.numel() == orig_numel

    @pytest.mark.parametrize(
        ("flag", "pcp_enabled", "lora_config", "weight_transfer_config", "expected"),
        [
            (False, False, None, None, False),
            (True, True, None, None, False),
            (True, False, object(), None, False),
            (True, False, None, object(), False),
            (True, False, None, None, True),
        ],
        ids=["flag_off", "pcp_on", "lora_on", "rl_sync_on", "eligible"],
    )
    def test_should_enable_split_qkvz_guards(
        self,
        flag: bool,
        pcp_enabled: bool,
        lora_config: object,
        weight_transfer_config: object,
        expected: bool,
    ) -> None:
        attn, _, _ = _make_gdn_attn()
        vllm_cfg = SimpleNamespace(
            lora_config=lora_config,
            weight_transfer_config=weight_transfer_config,
        )
        with patch.object(gdn_attention_op.envs, "TPU_GDN_SPLIT_QKVZ_PROJ", flag):
            assert (
                attn._should_enable_split_qkvz(vllm_cfg, pcp_enabled=pcp_enabled)
                is expected
            )

    def test_project_inputs_uses_split_op_without_calling_merged_linear(self) -> None:
        attn, qkv_size, z_size = _make_gdn_attn(w8a16_max_rows=16)
        with patch.object(
            gdn_attention_op, "fresh_buffer", side_effect=lambda t: t.clone()
        ):
            attn.process_weights_after_loading()

        attn.in_proj_qkvz.forward = MagicMock(
            side_effect=AssertionError("merged in_proj_qkvz must not be called")
        )
        num_tokens = 6
        attn.in_proj_ba = MagicMock(
            return_value=(torch.ones((num_tokens, 8), dtype=torch.bfloat16), None)
        )
        hidden = torch.randn((num_tokens, 32), dtype=torch.bfloat16)
        expected_qkv = torch.randn((num_tokens, qkv_size), dtype=torch.bfloat16)
        expected_z = torch.randn((num_tokens, z_size), dtype=torch.bfloat16)

        with patch.object(
            gdn_attention_op,
            "split_quantized_matmul_2",
            return_value=(expected_qkv, expected_z),
        ) as mock_split:
            mixed_qkv, z, b, a = attn._project_inputs(hidden)

        mock_split.assert_called_once()
        _, call_kwargs = mock_split.call_args
        assert call_kwargs["w8a16_max_rows"] == 16
        assert torch.equal(mixed_qkv, expected_qkv)
        assert z.shape == (
            num_tokens,
            attn.num_v_heads // attn.tp_size,
            attn.head_v_dim,
        )
        assert torch.equal(z.reshape(num_tokens, z_size), expected_z)
        assert b.shape == (num_tokens, 4) and a.shape == (num_tokens, 4)

    def test_manifest_generator_rejects_split_qkvz(self) -> None:
        mod = SimpleNamespace(
            checkpoint_sizes=[16, 16, 32, 32],
            replication_factors=[1, 1, 1, 1],
        )
        setattr(mod, SPLIT_QKVZ_APPLIED_ATTR, True)
        param = torch.empty(0, dtype=torch.float8_e4m3fn)

        with pytest.raises(NotImplementedError, match="TPU_GDN_SPLIT_QKVZ_PROJ"):
            manifest_generator._gdn_rule(
                "layers.0.linear_attn.in_proj_qkvz.weight",
                "weight",
                param,
                mod,
                mod_prefix="layers.0.linear_attn.in_proj_qkvz",
                tp_size=1,
                to_hf=lambda k: k,
                packed={"in_proj_qkvz": ("in_proj_qkv", "in_proj_z")},
            )

    @pytest.mark.parametrize(
        "weight_name",
        [
            "model.layers.0.linear_attn.in_proj_qkvz.weight",
            "model.layers.0.linear_attn._qkv_w",
            "model.layers.0.linear_attn._z_w",
        ],
    )
    def test_aot_weight_mapper_rejects_split_qkvz(
        self, monkeypatch: pytest.MonkeyPatch, weight_name: str
    ) -> None:
        monkeypatch.setenv("TPU_GDN_SPLIT_QKVZ_PROJ", "1")
        with pytest.raises(NotImplementedError, match="TPU_GDN_SPLIT_QKVZ_PROJ"):
            weight_mapper.infer_weight_sharding(weight_name, [2048, 4608])
