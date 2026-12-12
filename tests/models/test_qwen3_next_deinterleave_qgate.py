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
"""Unit tests for Qwen3NextAttention load-time qkv_proj [q, gate] de-interleave."""

from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.models import qwen3_next

import vllm_torchtpu.envs as envs
from vllm_torchtpu.layers.adapter.linear_common import (
    DEINTERLEAVE_QGATE_APPLIED_ATTR,
    DEINTERLEAVE_QGATE_ATTR,
    WEIGHT_FLIPPED_ATTR,
)
from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU
from vllm_torchtpu.models.vllm import qwen3_next_patch


def _make_fp8_linear_layer(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    register_scale_inv: bool = False,
) -> torch.nn.Module:
    layer = torch.nn.Module()
    layer.logical_widths = None
    layer.register_parameter(
        "weight", torch.nn.Parameter(weight.clone(), requires_grad=False)
    )
    if register_scale_inv:
        layer.register_parameter(
            "weight_scale_inv",
            torch.nn.Parameter(weight_scale.clone(), requires_grad=False),
        )
    layer.register_parameter(
        "weight_scale", torch.nn.Parameter(weight_scale.clone(), requires_grad=False)
    )
    if bias is not None:
        layer.register_parameter(
            "bias", torch.nn.Parameter(bias.clone(), requires_grad=False)
        )
    else:
        layer.register_parameter("bias", None)
    return layer


@pytest.mark.cpu_test
@pytest.mark.parametrize("use_bias", [False, True])
def test_process_weights_after_loading_deinterleaves_per_channel_and_is_idempotent(
    use_bias: bool,
):
    """Real VllmFp8LinearMethodTPU.process_weights_after_loading path."""
    torch.manual_seed(0)
    tokens, hidden = 16, 128
    num_heads, num_kv_heads, head_dim = 8, 2, 32
    q_size = num_heads * head_dim
    kv_size = num_kv_heads * head_dim
    n_out = 2 * q_size + 2 * kv_size

    x = torch.randn(tokens, hidden, dtype=torch.bfloat16)
    w_fp8 = torch.randn(n_out, hidden, dtype=torch.float32).to(torch.float8_e4m3fn)
    s_1d = torch.rand(n_out, 1, dtype=torch.float32) * 0.1 + 0.01
    b = torch.randn(n_out, dtype=torch.float32) if use_bias else None

    method = VllmFp8LinearMethodTPU(Fp8Config(is_checkpoint_fp8_serialized=True))

    # Untagged reference layer processed by the same FP8 loader (accounts for
    # any dequant/requant rounding identically).
    ref_layer = _make_fp8_linear_layer(w_fp8, s_1d, b)
    method.process_weights_after_loading(ref_layer)
    qkv_ref = (x.float() @ ref_layer.weight.float()) * ref_layer.weight_scale + (
        ref_layer.bias if ref_layer.bias is not None else 0.0
    )
    qg_ref, k_ref, v_ref = qkv_ref.split([2 * q_size, kv_size, kv_size], dim=-1)
    q_ref, gate_ref = torch.chunk(
        qg_ref.view(tokens, num_heads, 2 * head_dim), 2, dim=-1
    )
    q_ref = q_ref.reshape(tokens, q_size)
    gate_ref = gate_ref.reshape(tokens, q_size)

    # Tagged layer processed by the same FP8 loader.
    layer = _make_fp8_linear_layer(w_fp8, s_1d, b)
    setattr(layer, DEINTERLEAVE_QGATE_ATTR, (num_heads, head_dim))
    method.process_weights_after_loading(layer)

    assert getattr(layer, DEINTERLEAVE_QGATE_APPLIED_ATTR, False) is True
    assert layer.weight.shape == (hidden, n_out)
    assert layer.weight_scale.shape == (n_out,)

    # Contiguous split on the processed layer must be bit-identical to ref.
    qkv_got = (x.float() @ layer.weight.float()) * layer.weight_scale + (
        layer.bias if layer.bias is not None else 0.0
    )
    q_got, gate_got, k_got, v_got = qkv_got.split(
        [q_size, q_size, kv_size, kv_size], dim=-1
    )
    torch.testing.assert_close(q_got, q_ref, atol=0, rtol=0)
    torch.testing.assert_close(gate_got, gate_ref, atol=0, rtol=0)
    torch.testing.assert_close(k_got, k_ref, atol=0, rtol=0)
    torch.testing.assert_close(v_got, v_ref, atol=0, rtol=0)

    # Second call returns early on WEIGHT_FLIPPED_ATTR (reload no-op).
    w_snap = layer.weight.data.clone()
    s_snap = layer.weight_scale.data.clone()
    b_snap = layer.bias.data.clone() if layer.bias is not None else None
    method.process_weights_after_loading(layer)
    torch.testing.assert_close(layer.weight.data, w_snap, atol=0, rtol=0)
    torch.testing.assert_close(layer.weight_scale.data, s_snap, atol=0, rtol=0)
    if b_snap is not None:
        assert layer.bias is not None
        torch.testing.assert_close(layer.bias.data, b_snap, atol=0, rtol=0)

    # Also verify the DEINTERLEAVE_QGATE_APPLIED_ATTR guard directly: if
    # WEIGHT_FLIPPED_ATTR is cleared on an already-deinterleaved [n_out, n_in]
    # weight (with checkpoint-shaped [n_out, 1] scale), the de-interleave block
    # must not permute rows a second time. Compare against an untagged control
    # layer processed from the same [n_out, n_in] tensors for exact parity.
    w_ckpt_reordered = w_snap.t().contiguous()
    s_ckpt_reordered = s_snap.unsqueeze(-1).contiguous()
    ctrl_layer = _make_fp8_linear_layer(w_ckpt_reordered, s_ckpt_reordered, b_snap)
    method.process_weights_after_loading(ctrl_layer)

    layer.weight.data = w_ckpt_reordered.clone()
    layer.weight_scale.data = s_ckpt_reordered.clone()
    setattr(layer, WEIGHT_FLIPPED_ATTR, False)
    method.process_weights_after_loading(layer)
    torch.testing.assert_close(
        layer.weight.data, ctrl_layer.weight.data, atol=0, rtol=0
    )
    torch.testing.assert_close(
        layer.weight_scale.data, ctrl_layer.weight_scale.data, atol=0, rtol=0
    )
    if b_snap is not None:
        assert layer.bias is not None
        assert ctrl_layer.bias is not None
        torch.testing.assert_close(
            layer.bias.data, ctrl_layer.bias.data, atol=0, rtol=0
        )


@pytest.mark.cpu_test
def test_process_weights_after_loading_skips_non_1d_runtime_scale(monkeypatch):
    """Non-1D runtime block scales (REQUANTIZE_BLOCK_SIZE) must skip reorder."""
    torch.manual_seed(1)
    monkeypatch.setattr(envs, "REQUANTIZE_BLOCK_SIZE", 128)
    monkeypatch.setattr(envs, "ENABLE_QUANTIZED_MATMUL_KERNEL", True)

    hidden, num_heads, num_kv_heads, head_dim = 256, 4, 2, 32
    n_out = 2 * num_heads * head_dim + 2 * num_kv_heads * head_dim
    w_fp8 = torch.randn(n_out, hidden, dtype=torch.float32).to(torch.float8_e4m3fn)
    s_2d = torch.rand(n_out // 128, hidden // 128, dtype=torch.float32) + 0.05

    method = VllmFp8LinearMethodTPU(
        Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])
    )
    ref_layer = _make_fp8_linear_layer(w_fp8, s_2d, register_scale_inv=True)
    method.process_weights_after_loading(ref_layer)

    layer = _make_fp8_linear_layer(w_fp8, s_2d, register_scale_inv=True)
    setattr(layer, DEINTERLEAVE_QGATE_ATTR, (num_heads, head_dim))
    method.process_weights_after_loading(layer)

    assert layer.weight_scale.ndim > 1
    assert getattr(layer, DEINTERLEAVE_QGATE_APPLIED_ATTR, False) is False
    torch.testing.assert_close(
        layer.weight.float(), ref_layer.weight.float(), atol=0, rtol=0
    )


@pytest.mark.cpu_test
def test_process_weights_after_loading_skips_mismatched_bias():
    """If bias shape disagrees with ckpt_n_out, skip the whole reorder."""
    torch.manual_seed(2)
    hidden, num_heads, num_kv_heads, head_dim = 128, 4, 2, 32
    n_out = 2 * num_heads * head_dim + 2 * num_kv_heads * head_dim
    w_fp8 = torch.randn(n_out, hidden, dtype=torch.float32).to(torch.float8_e4m3fn)
    s_1d = torch.rand(n_out, 1, dtype=torch.float32) + 0.05
    bad_bias = torch.randn(n_out - 1, dtype=torch.float32)

    method = VllmFp8LinearMethodTPU(Fp8Config(is_checkpoint_fp8_serialized=True))
    ref_layer = _make_fp8_linear_layer(w_fp8, s_1d, bad_bias)
    method.process_weights_after_loading(ref_layer)

    layer = _make_fp8_linear_layer(w_fp8, s_1d, bad_bias)
    setattr(layer, DEINTERLEAVE_QGATE_ATTR, (num_heads, head_dim))
    method.process_weights_after_loading(layer)

    assert getattr(layer, DEINTERLEAVE_QGATE_APPLIED_ATTR, False) is False
    torch.testing.assert_close(
        layer.weight.float(), ref_layer.weight.float(), atol=0, rtol=0
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    (
        "attn_output_gate",
        "use_fused_qk_norm_rope_gate",
        "lora_enabled",
        "is_fp8_method",
        "expect_tagged",
    ),
    [
        (True, False, False, True, True),
        (True, True, False, True, False),
        (True, False, True, True, False),
        (True, False, False, False, False),
        (False, False, False, True, False),
    ],
)
def test_real_qwen3_next_attention_patch_tagging_and_dispatch(
    monkeypatch,
    attn_output_gate: bool,
    use_fused_qk_norm_rope_gate: bool,
    lora_enabled: bool,
    is_fp8_method: bool,
    expect_tagged: bool,
):
    """Patch the real upstream Qwen3NextAttention class and restore via monkeypatch."""
    tokens, num_heads, num_kv_heads, head_dim = 4, 4, 2, 16
    q_size = num_heads * head_dim
    kv_size = num_kv_heads * head_dim
    attn_cls = qwen3_next.Qwen3NextAttention

    monkeypatch.setattr(attn_cls, "__init__", qwen3_next_patch.UPSTREAM_ATTN_INIT)
    monkeypatch.setattr(
        attn_cls, "_project_qkv_gate", qwen3_next_patch.UPSTREAM_PROJECT_QKV_GATE
    )
    monkeypatch.setattr(envs, "TPU_QWEN3_NEXT_DEINTERLEAVE_QGATE", True)
    monkeypatch.setattr(envs, "TPU_MOE_SEQUENCE_PARALLEL", False)
    fake_vllm_cfg = SimpleNamespace(
        lora_config=SimpleNamespace(max_loras=1) if lora_enabled else None
    )
    monkeypatch.setattr(
        qwen3_next_patch,
        "get_current_vllm_config_or_none",
        lambda: fake_vllm_cfg,
    )

    quant_method = (
        VllmFp8LinearMethodTPU(Fp8Config(is_checkpoint_fp8_serialized=True))
        if is_fp8_method
        else SimpleNamespace()
    )

    def _stub_init(self):
        self.attn_output_gate = attn_output_gate
        self.use_fused_qk_norm_rope_gate = use_fused_qk_norm_rope_gate
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_proj = SimpleNamespace(quant_method=quant_method)
        self.q_norm = lambda t: t * 2.0
        self.k_norm = lambda t: t * 3.0
        self.rotary_emb = lambda pos, q, k: (q + 1.0, k + 1.0)

    monkeypatch.setattr(attn_cls, "__init__", _stub_init)
    qwen3_next_patch.maybe_patch_qwen3_next()

    attn = attn_cls()
    if expect_tagged:
        assert getattr(attn.qkv_proj, DEINTERLEAVE_QGATE_ATTR) == (
            num_heads,
            head_dim,
        )
    else:
        assert not hasattr(attn.qkv_proj, DEINTERLEAVE_QGATE_ATTR)

    if expect_tagged:
        qkv = torch.randn(tokens, 2 * q_size + 2 * kv_size)
        pos = torch.arange(tokens)

        # Before load-time de-interleave is applied -> upstream interleaved split.
        q_fb, k_fb, v_fb, gate_fb = attn._project_qkv_gate(qkv, pos)
        qg_ref, k_ref, v_ref = qkv.split([2 * q_size, kv_size, kv_size], dim=-1)
        q_inter, gate_inter = torch.chunk(
            qg_ref.view(tokens, num_heads, 2 * head_dim), 2, dim=-1
        )
        torch.testing.assert_close(
            q_fb, q_inter.reshape(tokens, q_size) * 2.0 + 1.0, atol=0, rtol=0
        )
        torch.testing.assert_close(
            gate_fb, gate_inter.reshape(tokens, q_size), atol=0, rtol=0
        )
        torch.testing.assert_close(k_fb, k_ref * 3.0 + 1.0, atol=0, rtol=0)
        torch.testing.assert_close(v_fb, v_ref, atol=0, rtol=0)

        # After load-time de-interleave is applied -> contiguous split path.
        setattr(attn.qkv_proj, DEINTERLEAVE_QGATE_APPLIED_ATTR, True)
        q_fast, k_fast, v_fast, gate_fast = attn._project_qkv_gate(qkv, pos)
        q_exp, gate_exp, k_exp, v_exp = qkv.split(
            [q_size, q_size, kv_size, kv_size], dim=-1
        )
        torch.testing.assert_close(q_fast, q_exp * 2.0 + 1.0, atol=0, rtol=0)
        torch.testing.assert_close(k_fast, k_exp * 3.0 + 1.0, atol=0, rtol=0)
        torch.testing.assert_close(v_fast, v_exp, atol=0, rtol=0)
        torch.testing.assert_close(gate_fast, gate_exp, atol=0, rtol=0)
