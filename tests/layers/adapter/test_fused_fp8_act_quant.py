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
"""Unit tests for opt-in 1-pass Pallas FP8 activation quantization fusion."""

from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)

from vllm_torchtpu.layers.adapter import fused_fp8_act_quant as mod
from vllm_torchtpu.layers.adapter.quantization.fp8 import (
    KEEP_VLLM_LAYOUT_ATTR,
    VllmFp8LinearMethodTPU,
)


def _fake_fp8_qm(w8a16_max_rows: int = 0) -> VllmFp8LinearMethodTPU:
    qm = VllmFp8LinearMethodTPU.__new__(VllmFp8LinearMethodTPU)
    qm.w8a16_max_rows = w8a16_max_rows
    return qm


def _fake_linear(
    cls,
    k: int,
    n: int,
    *,
    scale_ndim: int = 1,
    bias: bool = False,
    keep_layout: bool = False,
    w8a16_max_rows: int = 0,
    dtype: torch.dtype = torch.float8_e4m3fn,
):
    lin = cls.__new__(cls)
    torch.nn.Module.__init__(lin)
    lin.quant_method = _fake_fp8_qm(w8a16_max_rows=w8a16_max_rows)
    lin.bias = torch.zeros(n) if bias else None
    lin.skip_bias_add = False
    lin.gather_output = False
    lin.input_is_parallel = True
    lin.reduce_results = False
    lin.tp_size = 1
    lin.weight = torch.zeros((k, n), dtype=dtype)
    lin.weight_scale = (
        torch.ones((n,), dtype=torch.float32)
        if scale_ndim == 1
        else torch.ones((1, 4, 1, n), dtype=torch.float32)
    )
    if keep_layout:
        setattr(lin, KEEP_VLLM_LAYOUT_ATTR, True)
    return lin


def _fake_mlp(hidden: int = 256, inter: int = 256, **down_kw):
    mlp = torch.nn.Module()
    mlp.gate_up_proj = _fake_linear(MergedColumnParallelLinear, hidden, 2 * inter)
    mlp.down_proj = _fake_linear(RowParallelLinear, inter, hidden, **down_kw)
    act_fn = SiluAndMul.__new__(SiluAndMul)
    torch.nn.Module.__init__(act_fn)
    mlp.act_fn = act_fn
    mlp.expert_gate = None
    mlp.calls = []
    mlp.forward = lambda x: (mlp.calls.append(x.shape[0]), x)[1]
    return mlp


def test_mode_parsing_and_invalid_raises(monkeypatch):
    monkeypatch.delenv("TPU_FUSED_FP8_MLP", raising=False)
    assert mod.get_fused_fp8_mlp_mode() == "off"
    for valid in ("off", "silu", "mlp", "all", " MLP "):
        monkeypatch.setenv("TPU_FUSED_FP8_MLP", valid)
        assert mod.get_fused_fp8_mlp_mode() == valid.strip().lower()
    monkeypatch.setenv("TPU_FUSED_FP8_MLP", "bogus")
    with pytest.raises(ValueError, match="TPU_FUSED_FP8_MLP"):
        mod.get_fused_fp8_mlp_mode()


def test_pick_bm_respects_alignment_and_vmem_budget():
    assert mod._pick_bm(16384, 8704, 10) == 256
    assert mod._pick_bm(16384, 5120, 18) == 256
    assert mod._pick_bm(128, 5120, 14) == 128
    assert mod._pick_bm(64, 5120, 14) == 64
    assert mod._pick_bm(16, 5120, 14) == 16
    assert mod._pick_bm(96, 5120, 14) == 32
    assert mod._pick_bm(12, 5120, 14) == 0
    # Huge width that cannot fit even bm=8 in 24 MiB returns 0
    assert mod._pick_bm(256, 262144, 18) == 0


def test_min_rows_env_override(monkeypatch):
    monkeypatch.delenv("TPU_FUSED_FP8_MLP_MIN_ROWS", raising=False)
    assert mod.get_fused_fp8_mlp_min_rows() == 128
    monkeypatch.setenv("TPU_FUSED_FP8_MLP_MIN_ROWS", "1")
    assert mod.get_fused_fp8_mlp_min_rows() == 1
    assert mod._can_run_fused_rows(torch.zeros((16, 256), dtype=torch.bfloat16), 1)
    assert not mod._can_run_fused_rows(
        torch.zeros((16, 256), dtype=torch.bfloat16), 128
    )


def test_eligibility_guards():
    assert mod._is_eligible_mlp(_fake_mlp(), require_gate_up=True)
    assert not mod._is_eligible_mlp(_fake_mlp(bias=True), require_gate_up=False)
    assert not mod._is_eligible_mlp(_fake_mlp(scale_ndim=4), require_gate_up=False)
    assert not mod._is_eligible_mlp(_fake_mlp(keep_layout=True), require_gate_up=False)
    assert not mod._is_eligible_mlp(_fake_mlp(w8a16_max_rows=16), require_gate_up=False)
    assert not mod._is_eligible_mlp(_fake_mlp(dtype=torch.int8), require_gate_up=False)
    assert not mod._is_eligible_mlp(_fake_mlp(inter=192), require_gate_up=False)
    m_gate = _fake_mlp()
    m_gate.expert_gate = SimpleNamespace()
    assert not mod._is_eligible_mlp(m_gate, require_gate_up=False)


def test_patch_off_is_noop_and_silu_is_idempotent(monkeypatch):
    root = torch.nn.Module()
    root.mlp = _fake_mlp()
    orig = root.mlp.forward

    monkeypatch.setenv("TPU_FUSED_FP8_MLP", "off")
    assert mod.patch_fused_fp8_mlp(root) == 0
    assert root.mlp.forward is orig

    monkeypatch.setenv("TPU_FUSED_FP8_MLP", "silu")
    assert mod.patch_fused_fp8_mlp(root) == 1
    wrapped = root.mlp.forward
    assert wrapped is not orig
    # Small batch M=64 falls back to orig forward
    x_small = torch.zeros((64, 256), dtype=torch.bfloat16)
    root.mlp.forward(x_small)
    assert root.mlp.calls == [64]
    # Second call does not double-wrap
    mod.patch_fused_fp8_mlp(root)
    assert root.mlp.forward is wrapped


def test_decoder_layer_wrapped_in_mlp_mode_and_skips_layer_scale(monkeypatch):
    def _make_layer(layer_scale: bool = False):
        layer = torch.nn.Module()
        layer.layer_type = "full_attention"
        layer.layer_scale = layer_scale
        layer.use_attn_reduce_scatter_for_moe = False
        norm = GemmaRMSNorm.__new__(GemmaRMSNorm)
        torch.nn.Module.__init__(norm)
        norm.weight = torch.nn.Parameter(torch.zeros(256))
        norm.variance_epsilon = 1e-6
        layer.post_attention_layernorm = norm
        layer.input_layernorm = norm
        layer.mlp = _fake_mlp()
        layer.self_attn = torch.nn.Module()
        return layer

    root = torch.nn.Module()
    root.ok_layer = _make_layer(layer_scale=False)
    root.scaled_layer = _make_layer(layer_scale=True)
    orig_scaled_fwd = root.scaled_layer.forward

    monkeypatch.setenv("TPU_FUSED_FP8_MLP", "mlp")
    # ok_layer wrapped at decoder level (1); scaled_layer uses silu-only MLP (1)
    assert mod.patch_fused_fp8_mlp(root) == 2
    assert getattr(root.ok_layer, "_tpu_fused_fp8_wrapped", False)
    assert not getattr(root.scaled_layer, "_tpu_fused_fp8_wrapped", False)
    assert root.scaled_layer.forward == orig_scaled_fwd
    assert getattr(root.scaled_layer.mlp, "_tpu_fused_fp8_wrapped", False)


def test_gdn_merged_in_proj_qkvz_both_layouts(monkeypatch):
    def _make_gdn_layer(keep_vllm_layout: bool):
        layer = torch.nn.Module()
        layer.layer_type = "linear_attention"
        layer.layer_scale = False
        layer.use_attn_reduce_scatter_for_moe = False
        norm = GemmaRMSNorm.__new__(GemmaRMSNorm)
        torch.nn.Module.__init__(norm)
        norm.weight = torch.nn.Parameter(torch.zeros(256))
        norm.variance_epsilon = 1e-6
        layer.post_attention_layernorm = norm
        layer.input_layernorm = norm
        layer.mlp = _fake_mlp(hidden=256, inter=256)
        attn = torch.nn.Module()
        if keep_vllm_layout:
            qkvz = _fake_linear(MergedColumnParallelLinear, 512, 256, keep_layout=True)
            qkvz.weight_scale = torch.ones((512,), dtype=torch.float32)
        else:
            qkvz = _fake_linear(MergedColumnParallelLinear, 256, 512, keep_layout=False)
        attn.in_proj_qkvz = qkvz
        layer.linear_attn = attn
        return layer

    for keep in (True, False):
        layer = _make_gdn_layer(keep_vllm_layout=keep)
        orig_qkvz = layer.linear_attn.in_proj_qkvz.forward
        monkeypatch.setenv("TPU_FUSED_FP8_MLP", "all")
        wrapped, in_mode = mod._wrap_decoder_layer(
            layer, fuse_input_norm=True, min_rows=128
        )
        assert wrapped and in_mode == "gdn"
        assert layer.linear_attn.in_proj_qkvz.forward != orig_qkvz


def test_patch_skips_draft_models(monkeypatch):
    class Qwen3_5MTP(torch.nn.Module):
        pass

    draft = Qwen3_5MTP()
    draft.mlp = _fake_mlp()
    orig = draft.mlp.forward
    monkeypatch.setenv("TPU_FUSED_FP8_MLP", "all")
    assert mod.patch_fused_fp8_mlp(draft) == 0
    assert draft.mlp.forward is orig
