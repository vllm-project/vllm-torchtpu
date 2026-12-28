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
"""Qwen3.5 decoder forward whose input norm quantizes for the mixer projection
(TPU_ADD_RMSNORM_FP8_MAX_ROWS) and whose attention prologue is one op
(TPU_QK_NORM_ROPE_MAX_ROWS)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from vllm.model_executor.models.qwen3_5 import Qwen3_5DecoderLayer
from vllm.model_executor.models.qwen3_next import Qwen3NextDecoderLayer

from vllm_torchtpu import envs
from vllm_torchtpu.models.vllm import qwen3_5_norm_fp8_patch as patch

_MOE = SimpleNamespace(hf_text_config=SimpleNamespace(model_type="qwen3_5_moe_text"))


class _Norm(nn.Module):
    """Residual add + RMS norm with TpuGemmaRMSNorm's forward_fused contract;
    `qa` set: the producer quantized for `linear`."""

    def __init__(self, qa: object | None = None) -> None:
        super().__init__()
        self.qa = qa
        self.linears: list[object] = []

    def forward(self, x, residual=None):
        if residual is not None:
            x = x + residual
            residual = x
        y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
        return y if residual is None else (y, residual)

    def forward_fused(self, x, residual, linear, *, write_y=False):
        self.linears.append(linear)
        if residual is None:
            return None, self(x), x
        y, residual = self(x, residual)
        if self.qa is None:
            return None, y, residual
        return self.qa, y if write_y else None, residual


def _layer(cls, layer_type, input_norm, mixer_calls):
    layer = cls.__new__(cls)
    nn.Module.__init__(layer)
    layer.input_layernorm = input_norm
    layer.post_attention_layernorm = _Norm()
    layer.use_attn_reduce_scatter_for_moe = False
    layer.qk_norm_rope_op = None
    layer.layer_type = layer_type
    layer.layer_scale = True
    layer.attn_layer_scale = torch.tensor([0.1])
    layer.ffn_layer_scale = torch.tensor([0.2])
    layer.mlp = lambda h: 3 * h
    proj = SimpleNamespace(name="in_proj")

    def linear_attn(hidden_states, qkvz_input=None):
        mixer_calls.append((hidden_states, qkvz_input))
        return 2 * hidden_states

    def self_attn(hidden_states, positions):
        mixer_calls.append((hidden_states, None))
        if not isinstance(hidden_states, torch.Tensor):
            return torch.ones(4, 8)
        return 2 * hidden_states

    if layer_type == "linear_attention":
        layer.linear_attn = linear_attn
        layer.linear_attn.in_proj_qkvz = proj
    else:
        layer.self_attn = self_attn
        layer.self_attn.qkv_proj = proj
    return layer, proj


def test_maybe_patch_gates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(envs, "TPU_ADD_RMSNORM_FP8_MAX_ROWS", 0)
    assert patch.maybe_patch_qwen3_5_norm_fp8(_MOE) is None
    monkeypatch.setattr(envs, "TPU_ADD_RMSNORM_FP8_MAX_ROWS", 64)
    assert patch.maybe_patch_qwen3_5_norm_fp8(None) is False
    other = SimpleNamespace(hf_text_config=SimpleNamespace(model_type="llama"))
    assert patch.maybe_patch_qwen3_5_norm_fp8(other) is False
    monkeypatch.setattr(envs, "TPU_ATTN_MOE_OVERLAP", True)
    with pytest.raises(ValueError, match="TPU_ATTN_MOE_OVERLAP"):
        patch.maybe_patch_qwen3_5_norm_fp8(_MOE)
    monkeypatch.setattr(envs, "TPU_ATTN_MOE_OVERLAP", False)
    monkeypatch.setattr(envs, "TPU_MOE_SEQUENCE_PARALLEL", True)
    with pytest.raises(ValueError, match="TPU_MOE_SEQUENCE_PARALLEL"):
        patch.maybe_patch_qwen3_5_norm_fp8(_MOE)
    monkeypatch.setattr(envs, "TPU_MOE_SEQUENCE_PARALLEL", False)
    monkeypatch.setattr(Qwen3_5DecoderLayer, "forward", Qwen3_5DecoderLayer.forward)
    monkeypatch.setattr(Qwen3_5DecoderLayer, "__init__", Qwen3_5DecoderLayer.__init__)
    assert patch.maybe_patch_qwen3_5_norm_fp8(_MOE) is None
    assert Qwen3_5DecoderLayer.forward is patch._norm_fp8_forward
    assert Qwen3_5DecoderLayer.__init__ is patch._patched_init


def test_maybe_patch_applies_for_the_qk_flag_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(envs, "TPU_ADD_RMSNORM_FP8_MAX_ROWS", 0)
    monkeypatch.setattr(envs, "TPU_QK_NORM_ROPE_MAX_ROWS", 64)
    monkeypatch.setattr(Qwen3_5DecoderLayer, "forward", Qwen3_5DecoderLayer.forward)
    monkeypatch.setattr(Qwen3_5DecoderLayer, "__init__", Qwen3_5DecoderLayer.__init__)
    assert patch.maybe_patch_qwen3_5_norm_fp8(_MOE) is None
    assert Qwen3_5DecoderLayer.forward is patch._norm_fp8_forward


def _attn(**overrides):
    """A Qwen3NextAttention stand-in at Qwen3.5-35B's per-rank TP4 sizes."""
    norm = patch.TpuGemmaRMSNorm.__new__(patch.TpuGemmaRMSNorm)
    norm.variance_epsilon = 1e-6
    fields = dict(
        attn_output_gate=True,
        use_fused_output_gate=False,
        rotary_emb=SimpleNamespace(
            _in_graph_spec=object(), is_neox_style=True, rotary_dim=64
        ),
        q_norm=norm,
        k_norm=norm,
        head_dim=256,
        num_heads=4,
        num_kv_heads=1,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


@pytest.mark.parametrize(
    "override,reason",
    [
        (
            {
                "rotary_emb": SimpleNamespace(
                    _in_graph_spec=None, is_neox_style=True, rotary_dim=64
                )
            },
            "in-graph RoPE",
        ),
        ({"use_fused_output_gate": True}, "the unfused output gate"),
        ({"head_dim": 192}, "128-multiple head_dim"),
        ({"q_norm": nn.Identity()}, "Gemma q/k norms"),
    ],
)
def test_qk_op_refuses_layers_it_cannot_take(override, reason) -> None:
    with pytest.raises(ValueError, match=reason):
        patch._build_qk_norm_rope_op(_attn(**override))


def test_attention_forward_feeds_the_op_and_gates_the_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`_attention_forward` hands the op qkv, the norm multipliers and the
    rope rows, gives attention its q and k with qkv's v slice, and multiplies
    the attention output by sigmoid(gate) before o_proj, as upstream."""
    torch.manual_seed(0)
    t, d = 4, 8
    qkv = torch.randn(t, 2 * 2 * d + 2 * d)
    q, k, gate = torch.randn(t, 2 * d), torch.randn(t, d), torch.randn(t, 2 * d)
    qw, kw, cos_sin = torch.randn(d), torch.randn(d), torch.randn(t, 4)
    seen = {}

    def op(*args):
        seen["op"] = args
        return q, k, gate

    def attention(q_in, k_in, v_in):
        seen["attn"] = (q_in, k_in, v_in)
        return q_in + 1

    monkeypatch.setattr(
        patch.rope_in_graph, "in_graph_cos_sin", lambda rope, pos, dtype: cos_sin
    )
    attn = SimpleNamespace(
        qkv_proj=lambda x: (qkv, None),
        q_size=2 * d,
        kv_size=d,
        rotary_emb=object(),
        q_norm=SimpleNamespace(_get_f32_weight=lambda: qw),
        k_norm=SimpleNamespace(_get_f32_weight=lambda: kw),
        attn=attention,
        o_proj=lambda x: (2 * x, None),
    )
    out = patch._attention_forward(attn, op, torch.arange(t), torch.randn(t, 16))
    assert seen["op"][0] is qkv and seen["op"][1] is qw and seen["op"][2] is kw
    assert seen["op"][3] is cos_sin
    assert seen["attn"][0] is q and seen["attn"][1] is k
    torch.testing.assert_close(seen["attn"][2], qkv[:, 5 * d :], rtol=0, atol=0)
    torch.testing.assert_close(out, 2 * ((q + 1) * torch.sigmoid(gate)))


@pytest.mark.parametrize("layer_type", ["linear_attention", "full_attention"])
@pytest.mark.parametrize("with_residual", [False, True])
def test_unfused_forward_matches_upstream(layer_type, with_residual) -> None:
    """With no quantized activation the forward is upstream's."""
    torch.manual_seed(0)
    x = torch.randn(4, 8)
    res = torch.randn(4, 8) if with_residual else None
    up, _ = _layer(Qwen3NextDecoderLayer, layer_type, _Norm(), [])
    ours, proj = _layer(Qwen3_5DecoderLayer, layer_type, _Norm(), [])
    up_out = Qwen3NextDecoderLayer.forward(up, x, res, torch.arange(4))
    out = patch._norm_fp8_forward(ours, x, res, torch.arange(4))
    torch.testing.assert_close(out[0], up_out[0], rtol=0, atol=0)
    torch.testing.assert_close(out[1], up_out[1], rtol=0, atol=0)
    assert ours.input_layernorm.linears == [proj]


def test_gdn_gets_the_quantized_activation_and_the_normed_rows() -> None:
    qa = object()
    calls: list[tuple[object, object]] = []
    layer, _ = _layer(Qwen3_5DecoderLayer, "linear_attention", _Norm(qa), calls)
    patch._norm_fp8_forward(layer, torch.randn(4, 8), torch.randn(4, 8), None)
    ((hidden_states, qkvz_input),) = calls
    assert qkvz_input is qa
    assert isinstance(hidden_states, torch.Tensor)


def test_attention_gets_the_quantized_activation() -> None:
    qa = object()
    calls: list[tuple[object, object]] = []
    layer, _ = _layer(Qwen3_5DecoderLayer, "full_attention", _Norm(qa), calls)
    patch._norm_fp8_forward(layer, torch.randn(4, 8), torch.randn(4, 8), None)
    assert calls == [(qa, None)]
