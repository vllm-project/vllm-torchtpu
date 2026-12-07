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
from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNormGated
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)

from vllm_torchtpu.layers.adapter import fused_fp8_act_quant as mod
from vllm_torchtpu.layers.adapter.quantization.fp8 import (
    ATTN_OUT_FENCE_OP_ATTR,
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
    for valid in ("off", "silu", "mlp", "all", "outproj", "full", " MLP "):
        monkeypatch.setenv("TPU_FUSED_FP8_MLP", valid)
        assert mod.get_fused_fp8_mlp_mode() == valid.strip().lower()
    monkeypatch.setenv("TPU_FUSED_FP8_MLP", "bogus")
    with pytest.raises(ValueError, match="TPU_FUSED_FP8_MLP"):
        mod.get_fused_fp8_mlp_mode()


def test_pick_bm_respects_alignment_and_vmem_budget():
    assert mod._pick_bm(16384, 3072, 10) == 512
    assert mod._pick_bm(16384, 8704, 10) == 256
    assert mod._pick_bm(16384, 5120, 14) == 256
    assert mod._pick_bm(16384, 5120, 18) == 256
    assert mod._pick_bm(128, 5120, 14) == 128
    assert mod._pick_bm(64, 5120, 14) == 64
    assert mod._pick_bm(16, 5120, 14) == 16
    assert mod._pick_bm(96, 5120, 14) == 32
    assert mod._pick_bm(12, 5120, 14) == 0
    # Huge width that cannot fit even bm=8 in 24 MiB returns 0
    assert mod._pick_bm(256, 262144, 18) == 0
    # 1-D scale used whenever bm is a positive multiple of 128; 2-D fallback otherwise
    assert mod._scale_shape(128, 128) == (128,)
    assert mod._scale_shape(256, 256) == (256,)
    assert mod._scale_shape(16384, 256) == (16384,)
    assert mod._scale_shape(64, 64) == (64, 1)
    assert mod._scale_shape(192, 64) == (192, 1)
    assert mod._scale_shape(16, 0) == (16, 1)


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
    for mode in ("all", "outproj", "full"):
        monkeypatch.setenv("TPU_FUSED_FP8_MLP", mode)
        assert mod.patch_fused_fp8_mlp(draft) == 0
        assert draft.mlp.forward is orig


def _fake_gdn_attn(
    *,
    num_v_heads: int = 4,
    tp_size: int = 2,
    head_v_dim: int = 128,
    group_size: int | None = None,
    norm_before_gate: bool = True,
    activation: str = "silu",
    norm_bias: bool = False,
    fence: bool = False,
    weight_dim: int | None = None,
):
    attn = torch.nn.Module()
    attn.num_v_heads = num_v_heads
    attn.tp_size = tp_size
    attn.head_v_dim = head_v_dim
    norm = RMSNormGated.__new__(RMSNormGated)
    torch.nn.Module.__init__(norm)
    norm.eps = 1e-6
    norm.group_size = group_size
    norm.norm_before_gate = norm_before_gate
    norm.activation = activation
    norm.weight = torch.nn.Parameter(torch.ones(weight_dim or head_v_dim))
    norm.bias = torch.zeros(head_v_dim) if norm_bias else None
    attn.norm = norm
    in_dim = (num_v_heads // tp_size) * head_v_dim
    out_proj = _fake_linear(RowParallelLinear, in_dim, 256)
    if fence:
        setattr(out_proj, ATTN_OUT_FENCE_OP_ATTR, object())
    attn.out_proj = out_proj
    attn.orig_calls = []
    attn._apply_output_projection = lambda x, z, n: (attn.orig_calls.append(n), x)[1]
    return attn


def _fake_gqa_attn(*, attn_output_gate: bool = True, fence: bool = False):
    class Qwen3NextAttention(torch.nn.Module):
        pass

    attn = Qwen3NextAttention()
    attn.attn_output_gate = attn_output_gate
    attn.qkv_proj = lambda x: (x, None)
    attn._project_qkv_gate = lambda qkv, pos: (qkv, qkv, qkv, qkv)
    attn.attn = lambda q, k, v: q
    o_proj = _fake_linear(RowParallelLinear, 256, 256)
    if fence:
        setattr(o_proj, ATTN_OUT_FENCE_OP_ATTR, object())
    o_proj.calls = []
    o_proj.forward = lambda x: (o_proj.calls.append(x.shape[0]), (x, None))[1]
    attn.o_proj = o_proj
    attn.forward = lambda positions, hidden_states: hidden_states
    return attn


def test_gdn_and_gqa_output_proj_guards_and_modes(monkeypatch):
    # Guard rejections on GDN
    for bad_kw in (
        {"group_size": 64},
        {"norm_before_gate": False},
        {"activation": "sigmoid"},
        {"norm_bias": True},
        {"fence": True},
        {"weight_dim": 256},
    ):
        assert not mod._wrap_gdn_output_proj(_fake_gdn_attn(**bad_kw), min_rows=128)
    assert mod._wrap_gdn_output_proj(_fake_gdn_attn(activation="swish"), min_rows=128)

    # Guard rejections on GQA
    assert not mod._wrap_gqa_output_proj(
        _fake_gqa_attn(attn_output_gate=False), min_rows=128
    )
    assert not mod._wrap_gqa_output_proj(_fake_gqa_attn(fence=True), min_rows=128)

    # all mode leaves output projections untouched
    root_all = torch.nn.Module()
    root_all.mlp = _fake_mlp()
    root_all.gdn = _fake_gdn_attn()
    root_all.gqa = _fake_gqa_attn()
    monkeypatch.setenv("TPU_FUSED_FP8_MLP", "all")
    assert mod.patch_fused_fp8_mlp(root_all) == 1
    assert not getattr(root_all.gdn, "_tpu_fused_fp8_out_wrapped", False)
    assert not getattr(root_all.gqa, "_tpu_fused_fp8_out_wrapped", False)

    # outproj mode patches only output projections (leaves MLP untouched)
    root = torch.nn.Module()
    root.mlp = _fake_mlp()
    root.gdn = _fake_gdn_attn()
    root.gqa = _fake_gqa_attn()
    orig_mlp = root.mlp.forward

    monkeypatch.setenv("TPU_FUSED_FP8_MLP", "outproj")
    assert mod.patch_fused_fp8_mlp(root) == 2
    assert root.mlp.forward is orig_mlp
    assert getattr(root.gdn, "_tpu_fused_fp8_out_wrapped", False)
    assert getattr(root.gqa, "_tpu_fused_fp8_out_wrapped", False)
    # Idempotent
    assert mod.patch_fused_fp8_mlp(root) == 0
    # Small-batch fallbacks invoke original paths
    x_gdn = torch.zeros((64, 2, 128), dtype=torch.bfloat16)
    root.gdn._apply_output_projection(x_gdn, x_gdn, 64)
    assert root.gdn.orig_calls == [64]
    x_gqa = torch.zeros((64, 256), dtype=torch.bfloat16)
    root.gqa(torch.zeros(64), x_gqa)
    assert root.gqa.o_proj.calls == [64]

    # full mode patches MLP + GDN out + GQA out
    root2 = torch.nn.Module()
    root2.mlp = _fake_mlp()
    root2.gdn = _fake_gdn_attn()
    root2.gqa = _fake_gqa_attn()
    monkeypatch.setenv("TPU_FUSED_FP8_MLP", "full")
    assert mod.patch_fused_fp8_mlp(root2) == 3
    assert getattr(root2.mlp, "_tpu_fused_fp8_wrapped", False)
    assert getattr(root2.gdn, "_tpu_fused_fp8_out_wrapped", False)
    assert getattr(root2.gqa, "_tpu_fused_fp8_out_wrapped", False)


def test_gqa_5d_gate_dispatch_and_guards(monkeypatch):
    def _make_gqa(
        *,
        num_heads: int = 12,
        num_kv_heads: int = 2,
        head_dim: int = 256,
        q_size: int | None = None,
        fused_rope_gate: bool = False,
    ):
        class Qwen3NextAttention(torch.nn.Module):
            pass

        in_dim = num_heads * head_dim
        kv_dim = num_kv_heads * head_dim
        attn = Qwen3NextAttention()
        attn.attn_output_gate = True
        attn.num_heads = num_heads
        attn.num_kv_heads = num_kv_heads
        attn.head_dim = head_dim
        attn.q_size = in_dim if q_size is None else q_size
        attn.use_fused_qk_norm_rope_gate = fused_rope_gate
        attn.qkv_proj = lambda x: (
            torch.zeros((x.shape[0], 2 * in_dim + 2 * kv_dim), dtype=x.dtype),
            None,
        )
        attn._project_qkv_gate = lambda qkv, pos: (
            torch.zeros((qkv.shape[0], in_dim), dtype=qkv.dtype),
            None,
            None,
            torch.zeros((qkv.shape[0], in_dim), dtype=qkv.dtype),
        )
        attn.attn = lambda q, k, v: q
        attn.o_proj = _fake_linear(RowParallelLinear, in_dim, 256)
        attn.forward = lambda positions, hidden_states: hidden_states
        return attn

    calls_2d, calls_5d = [], []
    monkeypatch.setattr(
        mod,
        "_get_sigmoid_gate_op",
        lambda: (
            lambda a, g: (
                calls_2d.append(a.shape[0]),
                (
                    torch.zeros_like(a, dtype=torch.float8_e4m3fn),
                    torch.ones(a.shape[0]),
                ),
            )[1]
        ),
    )
    monkeypatch.setattr(
        mod,
        "_get_sigmoid_gate_5d_op",
        lambda: (
            lambda a, qkv, nkv, qpk, hd: (
                calls_5d.append((a.shape[0], qkv.shape[1], nkv, qpk, hd)),
                (
                    torch.zeros_like(a, dtype=torch.float8_e4m3fn),
                    torch.ones(a.shape[0]),
                ),
            )[1]
        ),
    )
    monkeypatch.setattr(
        mod,
        "_get_fp8_dot_op",
        lambda: (
            lambda xq, xs, w, ws: torch.zeros(
                (xq.shape[0], w.shape[1]), dtype=torch.bfloat16
            )
        ),
    )

    # TP=2 (12Q/2KV, hd=256): M=256 takes 5-D path; M=192 falls back to 2-D
    gqa = _make_gqa()
    assert mod._wrap_gqa_output_proj(gqa, min_rows=128)
    gqa(torch.zeros(256), torch.zeros((256, 256), dtype=torch.bfloat16))
    gqa(torch.zeros(192), torch.zeros((192, 256), dtype=torch.bfloat16))
    assert calls_5d == [(256, 7168, 2, 6, 256)]
    assert calls_2d == [192]

    # Guarded configs (odd q_per_kv, fused Triton rope+gate, mismatched q_size) use 2-D
    for bad_kw in (
        {"num_heads": 6, "num_kv_heads": 2},
        {"fused_rope_gate": True},
        {"q_size": 1024},
    ):
        calls_2d.clear()
        calls_5d.clear()
        g = _make_gqa(**bad_kw)
        assert mod._wrap_gqa_output_proj(g, min_rows=128)
        g(torch.zeros(128), torch.zeros((128, 256), dtype=torch.bfloat16))
        assert calls_5d == []
        assert calls_2d == [128]


def test_wrap_gdn_raw_qkvz_and_3d_routing(monkeypatch):
    import types

    calls_3d = []
    calls_2d = []

    def _fake_3d(x, z_src, weight, eps, z_offset):
        del weight, eps
        calls_3d.append((x.shape, z_src.shape, z_offset))
        return (
            torch.zeros(x.shape, dtype=torch.float8_e4m3fn),
            torch.ones(x.shape[0], dtype=torch.float32),
        )

    def _fake_2d(x, z, weight, eps):
        del weight, eps
        calls_2d.append((x.shape, z.shape))
        return (
            torch.zeros(x.shape, dtype=torch.float8_e4m3fn),
            torch.ones((x.shape[0], 1), dtype=torch.float32),
        )

    monkeypatch.setattr(mod, "_get_rmsnorm_gated_3d_op", lambda: _fake_3d)
    monkeypatch.setattr(mod, "_get_rmsnorm_gated_op", lambda: _fake_2d)
    monkeypatch.setattr(
        mod,
        "_get_fp8_dot_op",
        lambda: (
            lambda xq, xs, w, ws: torch.zeros(
                (xq.shape[0], w.shape[1]), dtype=torch.bfloat16
            )
        ),
    )

    def _make_gdn(qkv_dim=5120, pcp_cfg=False, pcp_active=False, n_v=48, tp=2):
        local_v = n_v // tp
        out_in = local_v * 128
        g = _fake_gdn_attn(num_v_heads=n_v, tp_size=tp, head_v_dim=128)
        g.head_k_dim = 128
        g.value_dim = n_v * 128
        g.kv_cache = None
        g._pcp_streaming_configured = pcp_cfg
        g._has_active_pooled_pcp_state = lambda _kv: pcp_active
        g.tp_head_geometry = types.SimpleNamespace(
            local_conv_dim=lambda _dk, _dv: qkv_dim
        )
        g.in_proj_qkvz = lambda h: (
            torch.zeros((h.shape[0], qkv_dim + out_in), dtype=h.dtype),
            None,
        )
        g.in_proj_ba = lambda h: (
            torch.zeros((h.shape[0], 2 * local_v), dtype=h.dtype),
            None,
        )
        g.proj_calls = []
        g.eager_calls = []

        def _fwd_proj(mq, z, b, a):
            del b, a
            g.proj_calls.append((mq.shape, z.shape))
            core = torch.zeros((mq.shape[0], local_v, 128), dtype=mq.dtype)
            return g._apply_output_projection(core, z, mq.shape[0])

        def _orig_fwd(h):
            g.eager_calls.append(h.shape[0])
            return torch.zeros((h.shape[0], 256), dtype=h.dtype)

        g.forward_projected = _fwd_proj
        g.forward = _orig_fwd
        return g

    gdn = _make_gdn()
    assert mod._wrap_gdn_output_proj(gdn, min_rows=128)
    assert gdn._tpu_fused_gdn_qkvz_3d_enabled
    # M=128 and M=256 bypass split([5120, 3072]) and pass raw [M, 8192]
    gdn.forward(torch.zeros((128, 256), dtype=torch.bfloat16))
    gdn.forward(torch.zeros((256, 256), dtype=torch.bfloat16))
    # M=64 falls back to orig_forward
    gdn.forward(torch.zeros((64, 256), dtype=torch.bfloat16))
    assert gdn.proj_calls == [
        ((128, 8192), (128, 8192)),
        ((256, 8192), (256, 8192)),
    ]
    assert gdn.eager_calls == [64]
    assert calls_3d == [
        ((128, 3072), (128, 8192), 5120),
        ((256, 3072), (256, 8192), 5120),
    ]
    # Direct already-sliced z at M=128 uses 3-D x with z_offset=0; M=136 uses 2-D
    calls_3d.clear()
    gdn._apply_output_projection(
        torch.zeros((128, 24, 128), dtype=torch.bfloat16),
        torch.zeros((128, 24, 128), dtype=torch.bfloat16),
        128,
    )
    gdn._apply_output_projection(
        torch.zeros((136, 24, 128), dtype=torch.bfloat16),
        torch.zeros((136, 24, 128), dtype=torch.bfloat16),
        136,
    )
    assert calls_3d == [((128, 3072), (128, 3072), 0)]
    assert calls_2d == [((136, 3072), (136, 3072))]

    # Guarded configs: unaligned qkv_dim, PCP configured, non-multiple-of-8 local heads
    for bad_kw in ({"qkv_dim": 5184}, {"pcp_cfg": True}, {"n_v": 24, "tp": 2}):
        gb = _make_gdn(**bad_kw)
        assert mod._wrap_gdn_output_proj(gb, min_rows=128)
        assert not gb._tpu_fused_gdn_qkvz_3d_enabled
        gb.forward(torch.zeros((256, 256), dtype=torch.bfloat16))
        assert gb.eager_calls == [256]

    # Active pooled PCP state falls back cleanly at runtime
    gp = _make_gdn(pcp_active=True)
    assert mod._wrap_gdn_output_proj(gp, min_rows=128)
    gp.forward(torch.zeros((256, 256), dtype=torch.bfloat16))
    assert gp.eager_calls == [256]


def test_split_half_rows_preserves_256_alignment_and_row_offset():
    assert mod._split_half_rows(256) == (128, 128)
    assert mod._split_half_rows(512) == (256, 256)
    assert mod._split_half_rows(768) == (512, 256)
    assert mod._split_half_rows(3328) == (1536, 1792)
    assert mod._split_half_rows(16384) == (8192, 8192)
    assert mod._split_half_rows(16640) == (8192, 8448)
    assert mod._split_half_rows(19200) == (9728, 9472)
    for m in range(256, 20481, 256):
        h0, h1 = mod._split_half_rows(m)
        assert h0 + h1 == m
        assert h0 > 0 and h1 > 0
        assert abs(h0 - h1) <= 256
        for width, bpe in ((5120, 18), (8704, 10), (3072, 10), (3072, 14)):
            bm0 = mod._pick_bm(h0, width, bpe)
            bm1 = mod._pick_bm(h1, width, bpe)
            assert mod._use_1d_scale(bm0) and mod._use_1d_scale(bm1)
            assert h0 % bm1 == 0
            if m >= 512:
                assert bm0 >= 256 and bm1 >= 256


def _fake_bf16_linear(
    cls,
    k: int,
    n: int,
    *,
    flipped: bool = True,
    keep_layout: bool = False,
    reduce_results: bool = False,
    tp_size: int = 1,
    bias: bool = False,
    seed: int = 0,
):
    from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
    from vllm_torchtpu.layers.adapter.quantization.unquantized import (
        VllmUnquantizedLinearMethod,
    )

    gen = torch.Generator().manual_seed(seed)
    lin = cls.__new__(cls)
    torch.nn.Module.__init__(lin)
    qm = VllmUnquantizedLinearMethod.__new__(VllmUnquantizedLinearMethod)
    lin.quant_method = qm
    lin.bias = torch.zeros(n, dtype=torch.bfloat16) if bias else None
    lin.skip_bias_add = False
    lin.gather_output = False
    lin.input_is_parallel = True
    lin.reduce_results = reduce_results
    lin.tp_size = tp_size
    w_kn = (torch.randn((k, n), generator=gen) * 0.05).to(torch.bfloat16)
    if flipped and not keep_layout:
        lin.weight = torch.nn.Parameter(w_kn, requires_grad=False)
        setattr(lin, WEIGHT_FLIPPED_ATTR, True)
    else:
        lin.weight = torch.nn.Parameter(w_kn.t().contiguous(), requires_grad=False)
        if keep_layout:
            setattr(lin, KEEP_VLLM_LAYOUT_ATTR, True)
            setattr(lin, WEIGHT_FLIPPED_ATTR, False)

    def _apply(layer, x, b=None):
        if getattr(layer, KEEP_VLLM_LAYOUT_ATTR, False) or not getattr(
            layer, WEIGHT_FLIPPED_ATTR, False
        ):
            return torch.nn.functional.linear(x, layer.weight, b)
        out = torch.matmul(x, layer.weight)
        return out if b is None else out + b

    qm.apply = _apply

    def _fwd(x):
        out = qm.apply(lin, x, lin.bias)
        if isinstance(lin, RowParallelLinear) and lin.reduce_results and lin.tp_size > 1:
            out = mod.tensor_model_parallel_all_reduce(out)
        return out, None

    lin.forward = _fwd
    return lin


def _fake_gemma_norm(dim: int, eps: float = 1e-6, seed: int = 1):
    gen = torch.Generator().manual_seed(seed)
    norm = GemmaRMSNorm.__new__(GemmaRMSNorm)
    torch.nn.Module.__init__(norm)
    norm.weight = torch.nn.Parameter(
        (torch.randn(dim, generator=gen) * 0.1).to(torch.bfloat16), requires_grad=False
    )
    norm.variance_epsilon = eps
    norm.variance_size_override = None

    def _fwd(x, residual=None):
        if residual is not None:
            residual = (x.float() + residual.float()).to(x.dtype)
            xf = residual.float()
        else:
            xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        out = (xf * inv * (1.0 + norm.weight.float())).to(x.dtype)
        return (out, residual) if residual is not None else out

    norm.forward = _fwd
    return norm


def _make_bf16_gqa(
    *,
    hidden: int = 256,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 128,
    tp_size: int = 2,
    reduce_results: bool = True,
    keep_layout: bool = False,
    seed: int = 10,
):
    class Qwen3NextAttention(torch.nn.Module):
        pass

    q_size = num_heads * head_dim
    kv_size = num_kv_heads * head_dim
    total_out = 2 * q_size + 2 * kv_size
    attn = Qwen3NextAttention()
    attn.attn_output_gate = True
    attn.num_heads = num_heads
    attn.num_kv_heads = num_kv_heads
    attn.head_dim = head_dim
    attn.q_size = q_size
    attn.kv_size = kv_size
    attn.use_fused_qk_norm_rope_gate = False
    attn.qkv_proj = _fake_bf16_linear(
        MergedColumnParallelLinear,
        hidden,
        total_out,
        flipped=not keep_layout,
        keep_layout=keep_layout,
        seed=seed,
    )
    attn.o_proj = _fake_bf16_linear(
        RowParallelLinear,
        q_size,
        hidden,
        reduce_results=reduce_results,
        tp_size=tp_size,
        seed=seed + 1,
    )
    attn.q_norm = _fake_gemma_norm(head_dim, seed=seed + 2)
    attn.k_norm = _fake_gemma_norm(head_dim, seed=seed + 3)
    attn.rotary_emb = type(
        "_Rot",
        (),
        {
            "rotary_dim": 64,
            "is_neox_style": True,
            "head_size": head_dim,
            "__call__": lambda self, pos, q, k: (q, k),
        },
    )()

    def _proj(qkv, positions):
        qg, k, v = qkv.split([2 * q_size, kv_size, kv_size], dim=-1)
        qg = qg.view(-1, num_heads, 2 * head_dim)
        q, gate = qg.chunk(2, dim=-1)
        q = attn.q_norm(q).reshape(-1, q_size)
        gate = gate.reshape(-1, q_size)
        k = attn.k_norm(k.view(-1, num_kv_heads, head_dim)).reshape(-1, kv_size)
        q, k = attn.rotary_emb(positions, q, k)
        return q, k, v, gate

    attn._project_qkv_gate = _proj
    attn.attn = lambda q, k, v: q
    attn.kv_cache = None

    def _fwd(positions, hidden_states):
        qkv, _ = attn.qkv_proj(hidden_states)
        q, k, v, gate = attn._project_qkv_gate(qkv, positions)
        out = attn.attn(q, k, v)
        if gate is not None:
            out = out * torch.sigmoid(gate)
        res, _ = attn.o_proj(out)
        return res

    attn.forward = _fwd
    return attn


def _make_bf16_gdn(
    *,
    hidden: int = 256,
    num_v_heads: int = 4,
    tp_size: int = 2,
    head_k_dim: int = 64,
    head_v_dim: int = 64,
    qkv_size: int = 256,
    keep_qkvz_layout: bool = True,
    pcp_active: bool = False,
    seed: int = 40,
):
    local_nv = num_v_heads // tp_size
    out_in = local_nv * head_v_dim
    gdn = torch.nn.Module()
    gdn.num_v_heads = num_v_heads
    gdn.tp_size = tp_size
    gdn.head_k_dim = head_k_dim
    gdn.head_v_dim = head_v_dim
    gdn.value_dim = num_v_heads * head_v_dim
    gdn.tp_head_geometry = SimpleNamespace(local_conv_dim=lambda hk, hv: qkv_size)
    gdn._pcp_streaming_configured = False
    gdn.kv_cache = None
    gdn._pcp_active = pcp_active
    gdn._has_active_pooled_pcp_state = lambda kv: gdn._pcp_active
    gdn.in_proj_qkvz = _fake_bf16_linear(
        MergedColumnParallelLinear,
        hidden,
        qkv_size + out_in,
        flipped=not keep_qkvz_layout,
        keep_layout=keep_qkvz_layout,
        seed=seed,
    )
    gdn.in_proj_ba = _fake_bf16_linear(
        MergedColumnParallelLinear, hidden, 2 * local_nv, seed=seed + 1
    )
    gdn.out_proj = _fake_bf16_linear(
        RowParallelLinear,
        out_in,
        hidden,
        reduce_results=True,
        tp_size=tp_size,
        seed=seed + 2,
    )
    norm = RMSNormGated.__new__(RMSNormGated)
    torch.nn.Module.__init__(norm)
    norm.weight = torch.nn.Parameter(
        torch.ones(head_v_dim, dtype=torch.bfloat16), requires_grad=False
    )
    norm.eps = 1e-6
    norm.forward = lambda x, z: (x * torch.nn.functional.silu(z)).to(x.dtype)
    gdn.norm = norm

    def _apply_out(core_attn_out, z, num_tokens):
        c3 = core_attn_out.view(num_tokens, local_nv, head_v_dim)
        y = gdn.norm(c3, z).reshape(num_tokens, out_in)
        out, _ = gdn.out_proj(y)
        return out

    def _fwd_proj(mixed_qkv, z, b, a):
        m = mixed_qkv.size(0)
        core = mixed_qkv[:, :out_in].view(m, local_nv, head_v_dim) + b.mean(
            dim=-1, keepdim=True
        ).unsqueeze(-1)
        return gdn._apply_output_projection(core, z, m)

    def _fwd(hidden_states):
        mixed_qkvz, _ = gdn.in_proj_qkvz(hidden_states)
        ba, _ = gdn.in_proj_ba(hidden_states)
        mixed_qkv, z = mixed_qkvz.split([qkv_size, out_in], dim=-1)
        z = z.reshape(z.size(0), local_nv, head_v_dim)
        b, a = ba.chunk(2, dim=-1)
        return gdn.forward_projected(mixed_qkv, z, b.contiguous(), a.contiguous())

    gdn._apply_output_projection = _apply_out
    gdn.forward_projected = _fwd_proj
    gdn.forward = _fwd
    return gdn


def _make_bf16_stack(hidden: int = 256, inter: int = 128, tp_size: int = 2):
    container = torch.nn.Module()
    container.use_sequence_parallel = False
    container.start_layer = 0
    container.end_layer = 3
    container.aux_hidden_state_layers = ()
    layers = torch.nn.ModuleList()
    for i, ltype in enumerate(
        ("linear_attention", "full_attention", "linear_attention")
    ):
        lyr = torch.nn.Module()
        lyr.layer_type = ltype
        lyr.layer_scale = False
        lyr.use_attn_reduce_scatter_for_moe = False
        lyr.input_layernorm = _fake_gemma_norm(hidden, seed=100 + i)
        lyr.post_attention_layernorm = _fake_gemma_norm(hidden, seed=110 + i)
        if ltype == "linear_attention":
            lyr.linear_attn = _make_bf16_gdn(
                hidden=hidden,
                tp_size=tp_size,
                keep_qkvz_layout=(i == 0),
                seed=200 + i * 10,
            )
        else:
            lyr.self_attn = _make_bf16_gqa(
                hidden=hidden, tp_size=tp_size, seed=200 + i * 10
            )
        mlp = torch.nn.Module()
        mlp.expert_gate = None
        mlp.gate_up_proj = _fake_bf16_linear(
            MergedColumnParallelLinear, hidden, 2 * inter, seed=300 + i * 10
        )
        mlp.down_proj = _fake_bf16_linear(
            RowParallelLinear,
            inter,
            hidden,
            reduce_results=True,
            tp_size=tp_size,
            seed=305 + i * 10,
        )
        act_fn = SiluAndMul.__new__(SiluAndMul)
        torch.nn.Module.__init__(act_fn)
        act_fn.forward = lambda x: torch.nn.functional.silu(x[:, :inter]) * x[:, inter:]
        mlp.act_fn = act_fn
        mlp.forward = lambda x, _m=mlp: _m.down_proj(_m.act_fn(_m.gate_up_proj(x)[0]))[0]
        lyr.mlp = mlp

        def _lyr_fwd(hidden_states, residual, positions, _l=lyr, **kwargs):
            if residual is None:
                residual = hidden_states
                h = _l.input_layernorm(hidden_states)
            else:
                h, residual = _l.input_layernorm(hidden_states, residual)
            if _l.layer_type == "linear_attention":
                h = _l.linear_attn(hidden_states=h)
            else:
                h = _l.self_attn(hidden_states=h, positions=positions)
            h, residual = _l.post_attention_layernorm(h, residual)
            h = _l.mlp(h)
            return h, residual

        lyr.forward = _lyr_fwd
        layers.append(lyr)
    container.layers = layers
    return container


def _run_stack(container, x, positions):
    h, res = x, None
    aux = {}
    aux_layers = getattr(container, "aux_hidden_state_layers", ()) or ()
    for idx, lyr in enumerate(container.layers):
        if idx in aux_layers:
            aux[idx] = (h.clone(), res.clone())
        h, res = lyr(h, res, positions)
    return h, res, aux


def test_bf16_gqa_pre_attn_patch_parity_and_guards(monkeypatch):
    monkeypatch.setenv("TPU_FUSED_FP8_MLP", "off")
    monkeypatch.setenv("TPU_GQA_FUSED_PRE_ATTN", "1")
    monkeypatch.setenv("TPU_PREFILL_SPLIT_M_AR_OVERLAP", "0")
    monkeypatch.setattr(mod, "tensor_model_parallel_all_reduce", lambda x: x)

    pre_calls = []
    monkeypatch.setattr(
        mod,
        "_eval_gqa_rope_cos_sin_128",
        lambda rope, pos, qkv, m, rdim: (
            torch.ones((m, 128), dtype=torch.float32),
            torch.zeros((m, 128), dtype=torch.float32),
        ),
    )

    def _fake_pre_op(qkv, cos, sin, qw, kw, eps, nkv, qpk, hd, rdim, is_gemma):
        pre_calls.append((qkv.shape[0], qkv.shape[1], nkv, qpk, hd, rdim, is_gemma))
        qs = nkv * qpk * hd
        kvs = nkv * hd
        return qkv[:, :qs], qkv[:, 2 * qs : 2 * qs + kvs], qkv[:, 2 * qs + kvs :]

    monkeypatch.setattr(
        mod, "_get_gqa_qk_norm_rope_5d_kv_packed_op", lambda: _fake_pre_op
    )
    post_calls = []

    def _fake_post_op(attn_out, qkv, nkv, qpk, hd, row_offset, out_rows):
        post_calls.append((attn_out.shape, qkv.shape, nkv, qpk, hd, row_offset, out_rows))
        qs = nkv * qpk * hd
        a_sl = attn_out[row_offset : row_offset + out_rows]
        g_sl = qkv[row_offset : row_offset + out_rows, qs : 2 * qs]
        return a_sl * torch.sigmoid(g_sl)

    monkeypatch.setattr(
        mod, "_get_sigmoid_gate_bf16_5d_contig_slice_op", lambda: _fake_post_op
    )

    for keep_layout in (False, True):
        attn = _make_bf16_gqa(keep_layout=keep_layout, seed=7)
        x_small = torch.randn((64, 256), dtype=torch.bfloat16)
        pos_small = torch.arange(64)
        ref_small = attn(pos_small, x_small)

        root = torch.nn.Module()
        root.self_attn = attn
        assert mod.patch_fused_fp8_mlp(root) == 1
        assert attn._tpu_gqa_fused_pre_attn_enabled
        assert attn._tpu_qkv_deinterleaved
        # Idempotent second call
        assert mod.patch_fused_fp8_mlp(root) == 0

        # Small batch uses de-interleaved _project_qkv_gate_contig: 0 ULP vs original
        got_small = attn(pos_small, x_small)
        assert torch.equal(got_small, ref_small)

        # M=128 dispatches to fused 5D pre-attn kernel and keeps gate slice aligned
        x_big = torch.randn((128, 256), dtype=torch.bfloat16)
        attn(torch.arange(128), x_big)
        assert pre_calls[-1] == (128, 1536, 2, 2, 128, 64, True)
        assert post_calls[-1] == ((128, 512), (128, 1536), 2, 2, 128, 0, 128)

    # Draft models are skipped even when TPU_GQA_FUSED_PRE_ATTN=1
    class Qwen3MtpModel(torch.nn.Module):
        pass

    draft = Qwen3MtpModel()
    draft.self_attn = _make_bf16_gqa(seed=9)
    assert mod.patch_fused_fp8_mlp(draft) == 0
    assert not getattr(draft.self_attn, "_tpu_bf16_attn_wrapped", False)


def test_bf16_split_m_ar_overlap_parity_aux_and_guards(monkeypatch):
    ar_shapes = []

    def _fake_ar(x):
        ar_shapes.append(tuple(x.shape))
        return x * 0.5

    monkeypatch.setattr(mod, "tensor_model_parallel_all_reduce", _fake_ar)
    monkeypatch.setattr(mod, "optimization_barrier_pair_op", lambda: (lambda a, b: (a, b)))
    monkeypatch.setattr(
        mod, "_get_concat_rows_inplace_op", lambda: (lambda a, b: torch.cat([a, b], dim=0))
    )
    monkeypatch.setenv("TPU_FUSED_FP8_MLP", "off")
    monkeypatch.setenv("TPU_GQA_FUSED_PRE_ATTN", "0")
    monkeypatch.setenv("TPU_PREFILL_SPLIT_M_AR_OVERLAP", "1")
    monkeypatch.setenv("TPU_PREFILL_SPLIT_M_MIN_ROWS", "256")

    gen = torch.Generator().manual_seed(99)
    x512 = torch.randn((512, 256), generator=gen).to(torch.bfloat16)
    pos512 = torch.arange(512)

    ref_model = _make_bf16_stack()
    ref_h, ref_res, _ = _run_stack(ref_model, x512, pos512)

    for pct in (50, 44):
        monkeypatch.setenv("TPU_PREFILL_SPLIT_M_FIRST_PCT", str(pct))
        ar_shapes.clear()
        test_model = _make_bf16_stack()
        assert mod.patch_fused_fp8_mlp(test_model) == 3
        assert mod.patch_fused_fp8_mlp(test_model) == 0
        got_h, got_res, _ = _run_stack(test_model, x512, pos512)
        assert torch.equal(got_h, ref_h)
        assert torch.equal(got_res, ref_res)
        # 3 layers x 2 ARs/layer x 2 waves = 12 half-size ARs (256 rows each for M=512)
        assert len(ar_shapes) == 12
        assert all(s == (256, 256) for s in ar_shapes)

        # Dynamic aux_hidden_state_layers rejoin after layer 0 and re-enter at layer 1
        ref_model.aux_hidden_state_layers = (1,)
        test_model.aux_hidden_state_layers = (1,)
        rh_a, rr_a, r_aux = _run_stack(ref_model, x512, pos512)
        gh_a, gr_a, g_aux = _run_stack(test_model, x512, pos512)
        assert torch.equal(gh_a, rh_a)
        assert torch.equal(gr_a, rr_a)
        assert torch.equal(g_aux[1][0], r_aux[1][0])
        assert torch.equal(g_aux[1][1], r_aux[1][1])
        ref_model.aux_hidden_state_layers = ()

        # Small batch M=128 falls back to full-M AR
        x128 = x512[:128]
        rh_s, rr_s, _ = _run_stack(ref_model, x128, torch.arange(128))
        ar_shapes.clear()
        gh_s, gr_s, _ = _run_stack(test_model, x128, torch.arange(128))
        assert torch.equal(gh_s, rh_s)
        assert torch.equal(gr_s, rr_s)
        assert ar_shapes == [(128, 256)] * 6

        # Active pooled PCP state on layer 2 rejoins cleanly with 0-ULP parity
        test_model.layers[2].linear_attn._pcp_active = True
        gh_p, gr_p, _ = _run_stack(test_model, x512, pos512)
        assert torch.equal(gh_p, ref_h)
        assert torch.equal(gr_p, ref_res)

    # Asymmetric split: M=1536, FIRST_PCT=44 -> align=512 -> h0=512, h1=1024
    monkeypatch.setenv("TPU_PREFILL_SPLIT_M_FIRST_PCT", "44")
    x1536 = torch.randn((1536, 256), generator=gen).to(torch.bfloat16)
    pos1536 = torch.arange(1536)
    rh_15, rr_15, _ = _run_stack(ref_model, x1536, pos1536)
    ar_shapes.clear()
    asym = _make_bf16_stack()
    assert mod.patch_fused_fp8_mlp(asym) == 3
    gh_15, gr_15, _ = _run_stack(asym, x1536, pos1536)
    assert torch.equal(gh_15, rh_15)
    assert torch.equal(gr_15, rr_15)
    assert ar_shapes == [(512, 256), (1024, 256)] * 6

    # Combined G3a pre-attn + N13a 5D post-attn + split-M wraps GQA once without double-wrapping
    monkeypatch.setenv("TPU_GQA_FUSED_PRE_ATTN", "1")
    monkeypatch.setattr(
        mod,
        "_eval_gqa_rope_cos_sin_128",
        lambda rope, pos, qkv, m, rdim: None,
    )
    split_post_calls = []

    def _fake_split_post_op(attn_out, qkv, nkv, qpk, hd, row_offset, out_rows):
        split_post_calls.append((row_offset, out_rows, nkv, qpk, hd))
        qs = nkv * qpk * hd
        a_sl = attn_out[row_offset : row_offset + out_rows]
        g_sl = qkv[row_offset : row_offset + out_rows, qs : 2 * qs]
        return a_sl * torch.sigmoid(g_sl)

    monkeypatch.setattr(
        mod, "_get_sigmoid_gate_bf16_5d_contig_slice_op", lambda: _fake_split_post_op
    )
    combo = _make_bf16_stack()
    assert mod.patch_fused_fp8_mlp(combo) == 4  # 1 gqa_pre + 3 split_m layers
    assert combo.layers[1].self_attn._tpu_gqa_fused_pre_attn_enabled
    assert combo.layers[1].self_attn._tpu_bf16_gqa_fused_post_attn_enabled
    gh_c, gr_c, _ = _run_stack(combo, x512, pos512)
    assert torch.equal(gh_c, ref_h)
    assert torch.equal(gr_c, ref_res)
    assert split_post_calls == [(0, 256, 2, 2, 128), (256, 256, 2, 2, 128)]

    # All-or-nothing guard: ineligible layer leaves zero modules mutated
    monkeypatch.setenv("TPU_GQA_FUSED_PRE_ATTN", "0")
    bad = _make_bf16_stack()
    orig_gdn_fwd = bad.layers[0].linear_attn.forward
    bad.layers[2].layer_scale = True
    assert mod.patch_fused_fp8_mlp(bad) == 0
    assert bad.layers[0].linear_attn.forward is orig_gdn_fwd
    assert not getattr(bad.layers[0].linear_attn, "_tpu_bf16_attn_wrapped", False)

    # FP8 MLP stack is untouched when TPU_FUSED_FP8_MLP=off
    fp8_root = torch.nn.Module()
    fp8_root.mlp = _fake_mlp()
    assert mod.patch_fused_fp8_mlp(fp8_root) == 0


def test_bf16_fused_add_rmsnorm_and_k4a_ba_parity(monkeypatch):
    norm_calls = []
    ba_calls = []

    def _fake_addnorm(x, residual, weight, eps, is_gemma):
        norm_calls.append((tuple(x.shape), bool(is_gemma)))
        rn = (x.float() + residual.float()).to(x.dtype)
        xf = rn.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        wf = weight.float() + 1.0 if is_gemma else weight.float()
        return (xf * inv * wf).to(x.dtype), rn

    def _fake_addnorm_ba(x, residual, weight, w_ba, eps, is_gemma):
        ba_calls.append((tuple(x.shape), tuple(w_ba.shape), bool(is_gemma)))
        y, rn = _fake_addnorm(x, residual, weight, eps, is_gemma)
        ba = torch.matmul(y, w_ba)
        return y, rn, ba

    monkeypatch.setattr(mod, "tensor_model_parallel_all_reduce", lambda x: x * 0.5)
    monkeypatch.setattr(mod, "optimization_barrier_pair_op", lambda: (lambda a, b: (a, b)))
    monkeypatch.setattr(
        mod, "_get_concat_rows_inplace_op", lambda: (lambda a, b: torch.cat([a, b], dim=0))
    )
    monkeypatch.setattr(mod, "_get_add_rmsnorm_pure_bf16_op", lambda: _fake_addnorm)
    monkeypatch.setattr(mod, "_get_add_rmsnorm_ba_pure_bf16_op", lambda: _fake_addnorm_ba)

    monkeypatch.setenv("TPU_FUSED_FP8_MLP", "off")
    monkeypatch.setenv("TPU_GQA_FUSED_PRE_ATTN", "0")
    monkeypatch.setenv("TPU_PREFILL_SPLIT_M_AR_OVERLAP", "1")
    monkeypatch.setenv("TPU_PREFILL_SPLIT_M_MIN_ROWS", "256")
    monkeypatch.setenv("TPU_PREFILL_SPLIT_M_FIRST_PCT", "50")
    monkeypatch.setenv("TPU_BF16_FUSED_ADD_RMSNORM", "1")

    gen = torch.Generator().manual_seed(77)
    x512 = torch.randn((512, 256), generator=gen).to(torch.bfloat16)
    pos512 = torch.arange(512)
    ref = _make_bf16_stack()
    ref_h, ref_res, _ = _run_stack(ref, x512, pos512)

    cand = _make_bf16_stack()
    # 3 post_norm wraps + 3 split-M layers = 6; idempotent on 2nd call
    assert mod.patch_fused_fp8_mlp(cand) == 6
    assert mod.patch_fused_fp8_mlp(cand) == 0
    # Standalone input_layernorm stays unwrapped outside split-M
    assert not getattr(cand.layers[0].input_layernorm, "_tpu_bf16_addnorm_wrapped", False)
    assert getattr(cand.layers[0].post_attention_layernorm, "_tpu_bf16_addnorm_wrapped", False)

    # M=512 split-M: 0-ULP parity; layer 1 (GQA) uses addnorm x2, layer 2 (GDN) uses K4a addnorm_ba x2
    got_h, got_res, _ = _run_stack(cand, x512, pos512)
    assert torch.equal(got_h, ref_h)
    assert torch.equal(got_res, ref_res)
    assert len(ba_calls) == 2
    assert all(c == ((256, 256), (256, 4), True) for c in ba_calls)
    # 3 layers x 2 post_norm waves + 1 GQA x 2 input_norm waves + 2 nested inside _fake_addnorm_ba = 10
    assert len(norm_calls) == 10

    # Non-split M=128: post_norm runs fused (3 calls), input_norm stays native (0 K4a calls)
    norm_calls.clear()
    ba_calls.clear()
    x128 = x512[:128]
    rh128, rr128, _ = _run_stack(ref, x128, torch.arange(128))
    gh128, gr128, _ = _run_stack(cand, x128, torch.arange(128))
    assert torch.equal(gh128, rh128)
    assert torch.equal(gr128, rr128)
    assert len(norm_calls) == 3
    assert len(ba_calls) == 0

    # Small M=64 < min_rows: 0 fused calls, falls back cleanly
    norm_calls.clear()
    x64 = x512[:64]
    rh64, rr64, _ = _run_stack(ref, x64, torch.arange(64))
    gh64, gr64, _ = _run_stack(cand, x64, torch.arange(64))
    assert torch.equal(gh64, rh64)
    assert torch.equal(gr64, rr64)
    assert len(norm_calls) == 0

    # Default OFF leaves stack untouched
    monkeypatch.setenv("TPU_BF16_FUSED_ADD_RMSNORM", "0")
    monkeypatch.setenv("TPU_PREFILL_SPLIT_M_AR_OVERLAP", "0")
    off_m = _make_bf16_stack()
    assert mod.patch_fused_fp8_mlp(off_m) == 0


def test_bf16_gqa_sigmoid_gate_5d_asymmetric_and_guards(monkeypatch):
    monkeypatch.setenv("TPU_FUSED_FP8_MLP", "off")
    monkeypatch.setenv("TPU_GQA_FUSED_PRE_ATTN", "1")
    monkeypatch.setenv("TPU_PREFILL_SPLIT_M_AR_OVERLAP", "1")
    monkeypatch.setenv("TPU_PREFILL_SPLIT_M_MIN_ROWS", "256")
    monkeypatch.setenv("TPU_PREFILL_SPLIT_M_FIRST_PCT", "44")
    monkeypatch.setenv("TPU_BF16_FUSED_ADD_RMSNORM", "0")
    monkeypatch.setattr(mod, "tensor_model_parallel_all_reduce", lambda x: x)
    monkeypatch.setattr(
        mod, "optimization_barrier_pair_op", lambda: (lambda a, b: (a, b))
    )
    monkeypatch.setattr(
        mod, "_get_concat_rows_inplace_op", lambda: (lambda a, b: torch.cat((a, b), 0))
    )
    monkeypatch.setattr(
        mod,
        "_eval_gqa_rope_cos_sin_128",
        lambda rope, pos, qkv, m, rdim: None,
    )

    calls = []

    def _fake_post(attn_out, qkv, nkv, qpk, hd, row_offset, out_rows):
        calls.append((attn_out.shape[0], row_offset, out_rows))
        qs = nkv * qpk * hd
        return attn_out[row_offset : row_offset + out_rows] * torch.sigmoid(
            qkv[row_offset : row_offset + out_rows, qs : 2 * qs]
        )

    monkeypatch.setattr(
        mod, "_get_sigmoid_gate_bf16_5d_contig_slice_op", lambda: _fake_post
    )

    torch.manual_seed(29)
    ref = _make_bf16_stack()
    torch.manual_seed(29)
    cand = _make_bf16_stack()
    assert mod.patch_fused_fp8_mlp(cand) == 4

    # Asymmetric split-M (M=1536 -> 512 + 1024): 0-ULP parity
    x_asym = torch.randn((1536, 256), dtype=torch.bfloat16) * 0.25
    pos_asym = torch.arange(1536)
    rh, rr, _ = _run_stack(ref, x_asym, pos_asym)
    gh, gr, _ = _run_stack(cand, x_asym, pos_asym)
    assert torch.equal(gh, rh)
    assert torch.equal(gr, rr)
    assert calls == [(1536, 0, 512), (1536, 512, 1024)]

    # M=64 (< 128 alignment floor) bypasses 5D post-attn op cleanly
    calls.clear()
    x64 = x_asym[:64]
    rh64, rr64, _ = _run_stack(ref, x64, torch.arange(64))
    gh64, gr64, _ = _run_stack(cand, x64, torch.arange(64))
    assert torch.equal(gh64, rh64)
    assert torch.equal(gr64, rr64)
    assert calls == []

    # TPU_GQA_FUSED_PRE_ATTN=0 does NOT attach BF16 5D post-attn or kv-packed op
    monkeypatch.setenv("TPU_GQA_FUSED_PRE_ATTN", "0")
    no_gqa = _make_bf16_stack()
    mod.patch_fused_fp8_mlp(no_gqa)
    assert not no_gqa.layers[1].self_attn._tpu_bf16_gqa_fused_post_attn_enabled
    assert not getattr(
        no_gqa.layers[1].self_attn, "_tpu_bf16_gqa_kv_packed_enabled", False
    )

    # TPU_GQA_FUSED_PRE_ATTN=1 wires packed-KV pre-attn op on BF16 GQA only
    monkeypatch.setenv("TPU_GQA_FUSED_PRE_ATTN", "1")
    with_gqa = _make_bf16_stack()
    called_packed = []
    monkeypatch.setattr(
        mod,
        "_get_gqa_qk_norm_rope_5d_kv_packed_op",
        lambda: called_packed.append(1) or (lambda *a: None),
    )
    monkeypatch.setattr(
        mod,
        "_get_gqa_qk_norm_rope_5d_op",
        lambda: (_ for _ in ()).throw(
            AssertionError("BF16 must use kv_packed pre-attn op")
        ),
    )
    mod.patch_fused_fp8_mlp(with_gqa)
    assert with_gqa.layers[1].self_attn._tpu_bf16_gqa_kv_packed_enabled
    assert len(called_packed) == 1


def _attach_fake_bf16_gdn_epilogue(gdn, *, qkv_size: int = 256):
    local_nv = gdn.num_v_heads // gdn.tp_size
    out_in = local_nv * gdn.head_v_dim
    qkvz_dim = qkv_size + out_in
    epi_calls = []
    norm_calls = []
    raw_proj_calls = []
    state = {"fire_epi": True}

    orig_norm = gdn.norm.forward

    def _tracked_norm(x, z):
        norm_calls.append(tuple(x.shape))
        return orig_norm(x, z)

    gdn.norm.forward = _tracked_norm
    gdn._tpu_gdn_bf16_epi_slot = [None]
    gdn._tpu_gdn_bf16_epi_qkvz_dim = qkvz_dim

    def _bf16_epi_op(mixed_qkvz, b, a):
        m = mixed_qkvz.size(0)
        epi_calls.append(m)
        core = mixed_qkvz[:, :out_in].view(m, local_nv, gdn.head_v_dim) + b.mean(
            dim=-1, keepdim=True
        ).unsqueeze(-1)
        z = mixed_qkvz[:, qkv_size:].reshape(m, local_nv, gdn.head_v_dim)
        return orig_norm(core, z).reshape(m, out_in)

    gdn._gdn_pooled_bf16_op = _bf16_epi_op

    def _apply_out(core_attn_out, z, num_tokens):
        slot = gdn._tpu_gdn_bf16_epi_slot
        if slot is not None and core_attn_out is slot[0]:
            out, _ = gdn.out_proj(core_attn_out)
            return out
        if isinstance(z, torch.Tensor) and z.shape == (num_tokens, qkvz_dim):
            z = z[:, qkv_size:].reshape(num_tokens, local_nv, gdn.head_v_dim)
        c3 = core_attn_out.view(num_tokens, local_nv, gdn.head_v_dim)
        y = gdn.norm(c3, z).reshape(num_tokens, out_in)
        out, _ = gdn.out_proj(y)
        return out

    def _fwd_proj(mixed_qkv, z, b, a):
        m = mixed_qkv.size(0)
        is_raw = z is mixed_qkv and mixed_qkv.shape == (m, qkvz_dim)
        raw_proj_calls.append((m, is_raw))
        if (
            state["fire_epi"]
            and gdn._gdn_pooled_bf16_op is not None
            and is_raw
            and m >= 1024
            and m % 256 == 0
            and mixed_qkv.dtype == torch.bfloat16
            and b.dtype == torch.bfloat16
            and a.dtype == torch.bfloat16
        ):
            y_bf16 = gdn._gdn_pooled_bf16_op(mixed_qkv, b, a)
            gdn._tpu_gdn_bf16_epi_slot[0] = y_bf16
            try:
                return gdn._apply_output_projection(y_bf16, z, m)
            finally:
                gdn._tpu_gdn_bf16_epi_slot[0] = None
        if is_raw:
            mixed_qkv = mixed_qkv[:, :qkv_size]
        core = mixed_qkv[:, :out_in].view(m, local_nv, gdn.head_v_dim) + b.mean(
            dim=-1, keepdim=True
        ).unsqueeze(-1)
        return gdn._apply_output_projection(core, z, m)

    def _fwd(hidden_states):
        mixed_qkvz, _ = gdn.in_proj_qkvz(hidden_states)
        ba, _ = gdn.in_proj_ba(hidden_states)
        b, a = ba.chunk(2, dim=-1)
        b, a = b.contiguous(), a.contiguous()
        m = hidden_states.size(0)
        if (
            gdn._gdn_pooled_bf16_op is not None
            and m >= 1024
            and m % 256 == 0
            and mixed_qkvz.shape == (m, qkvz_dim)
            and mixed_qkvz.dtype == torch.bfloat16
            and b.dtype == torch.bfloat16
            and a.dtype == torch.bfloat16
        ):
            mixed_qkvz = mixed_qkvz.reshape(m, qkvz_dim)
            return gdn.forward_projected(mixed_qkvz, mixed_qkvz, b, a)
        mixed_qkv, z = mixed_qkvz.split([qkv_size, out_in], dim=-1)
        z = z.reshape(z.size(0), local_nv, gdn.head_v_dim)
        return gdn.forward_projected(mixed_qkv, z, b, a)

    gdn._apply_output_projection = _apply_out
    gdn.forward_projected = _fwd_proj
    gdn.forward = _fwd
    return epi_calls, norm_calls, raw_proj_calls, state


def test_bf16_gdn_split_m_fused_bf16_epilogue_glue(monkeypatch):
    ba_calls = []

    def _fake_addnorm(x, residual, weight, eps, is_gemma):
        rn = (x.float() + residual.float()).to(x.dtype)
        xf = rn.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        wf = weight.float() + 1.0 if is_gemma else weight.float()
        return (xf * inv * wf).to(x.dtype), rn

    def _fake_addnorm_ba(x, residual, weight, w_ba, eps, is_gemma):
        ba_calls.append(tuple(x.shape))
        y, rn = _fake_addnorm(x, residual, weight, eps, is_gemma)
        return y, rn, torch.matmul(y, w_ba)

    monkeypatch.setattr(mod, "tensor_model_parallel_all_reduce", lambda x: x * 0.5)
    monkeypatch.setattr(
        mod, "optimization_barrier_pair_op", lambda: lambda a, b: (a, b)
    )
    monkeypatch.setattr(
        mod,
        "_get_concat_rows_inplace_op",
        lambda: lambda a, b: torch.cat([a, b], dim=0),
    )
    monkeypatch.setattr(mod, "_get_add_rmsnorm_pure_bf16_op", lambda: _fake_addnorm)
    monkeypatch.setattr(
        mod, "_get_add_rmsnorm_ba_pure_bf16_op", lambda: _fake_addnorm_ba
    )

    monkeypatch.setenv("TPU_FUSED_FP8_MLP", "off")
    monkeypatch.setenv("TPU_GQA_FUSED_PRE_ATTN", "0")
    monkeypatch.setenv("TPU_PREFILL_SPLIT_M_AR_OVERLAP", "1")
    monkeypatch.setenv("TPU_PREFILL_SPLIT_M_MIN_ROWS", "1280")
    monkeypatch.setenv("TPU_PREFILL_SPLIT_M_FIRST_PCT", "50")
    monkeypatch.setenv("TPU_BF16_FUSED_ADD_RMSNORM", "1")

    ref = _make_bf16_stack()
    cand = _make_bf16_stack()
    epi0, norm0, raw0, state0 = _attach_fake_bf16_gdn_epilogue(
        cand.layers[0].linear_attn
    )
    epi2, norm2, raw2, state2 = _attach_fake_bf16_gdn_epilogue(
        cand.layers[2].linear_attn
    )
    assert mod.patch_fused_fp8_mlp(cand) == 6

    out_waves0 = []
    out_waves2 = []
    orig_apply0 = cand.layers[0].linear_attn.out_proj.quant_method.apply
    orig_apply2 = cand.layers[2].linear_attn.out_proj.quant_method.apply

    def _wrap_out(orig, log):
        def _fn(layer, x, bias=None):
            log.append(x.size(0))
            return orig(layer, x, bias)

        return _fn

    cand.layers[0].linear_attn.out_proj.quant_method.apply = _wrap_out(
        orig_apply0, out_waves0
    )
    cand.layers[2].linear_attn.out_proj.quant_method.apply = _wrap_out(
        orig_apply2, out_waves2
    )

    def _clear():
        for lst in (
            ba_calls,
            epi0,
            norm0,
            raw0,
            epi2,
            norm2,
            raw2,
            out_waves0,
            out_waves2,
        ):
            lst.clear()

    gen = torch.Generator().manual_seed(117)
    # 1. Asymmetric split-M (M=1792 -> 1024 + 768): Spec B + split-M + K4a all fire
    x1792 = torch.randn((1792, 256), generator=gen).to(torch.bfloat16) * 0.25
    rh, rr, _ = _run_stack(ref, x1792, torch.arange(1792))
    gh, gr, _ = _run_stack(cand, x1792, torch.arange(1792))
    assert torch.equal(gh, rh)
    assert torch.equal(gr, rr)
    assert epi0 == [1792] and epi2 == [1792]
    assert raw0 == [(1792, True)] and raw2 == [(1792, True)]
    assert norm0 == [] and norm2 == []
    assert out_waves0 == [1024, 768] and out_waves2 == [1024, 768]
    assert ba_calls == [(1024, 256), (768, 256)]
    assert cand.layers[0].linear_attn._tpu_gdn_bf16_epi_slot[0] is None
    assert cand.layers[2].linear_attn._tpu_gdn_bf16_epi_slot[0] is None

    # 2. Non-epilogue raw-z fallback (e.g. warmup / no kv_cache): split-M still runs
    _clear()
    state0["fire_epi"] = False
    state2["fire_epi"] = False
    gh_fb, gr_fb, _ = _run_stack(cand, x1792, torch.arange(1792))
    assert torch.equal(gh_fb, rh)
    assert torch.equal(gr_fb, rr)
    assert epi0 == [] and epi2 == []
    assert raw0 == [(1792, True)] and raw2 == [(1792, True)]
    assert norm0 == [(1024, 2, 64), (768, 2, 64)]
    assert norm2 == [(1024, 2, 64), (768, 2, 64)]
    assert out_waves0 == [1024, 768] and out_waves2 == [1024, 768]
    assert ba_calls == [(1024, 256), (768, 256)]

    # 3. 1024 <= M < split_min_rows: Spec B fires via orig_apply (no norm, no split-M)
    _clear()
    state0["fire_epi"] = True
    state2["fire_epi"] = True
    x1024 = x1792[:1024]
    rh1024, rr1024, _ = _run_stack(ref, x1024, torch.arange(1024))
    gh1024, gr1024, _ = _run_stack(cand, x1024, torch.arange(1024))
    assert torch.equal(gh1024, rh1024)
    assert torch.equal(gr1024, rr1024)
    assert epi0 == [1024] and epi2 == [1024]
    assert norm0 == [] and norm2 == []
    assert out_waves0 == [1024] and out_waves2 == [1024]
    assert ba_calls == []

    # 4. M=512 < 1024 with split_min_rows=256: pre-split path, split-M + K4a active
    _clear()
    monkeypatch.setenv("TPU_PREFILL_SPLIT_M_MIN_ROWS", "256")
    cand_s = _make_bf16_stack()
    epi_s0, norm_s0, raw_s0, _ = _attach_fake_bf16_gdn_epilogue(
        cand_s.layers[0].linear_attn
    )
    epi_s2, norm_s2, raw_s2, _ = _attach_fake_bf16_gdn_epilogue(
        cand_s.layers[2].linear_attn
    )
    assert mod.patch_fused_fp8_mlp(cand_s) == 6
    x512 = x1792[:512]
    rh512, rr512, _ = _run_stack(ref, x512, torch.arange(512))
    gh512, gr512, _ = _run_stack(cand_s, x512, torch.arange(512))
    assert torch.equal(gh512, rh512)
    assert torch.equal(gr512, rr512)
    assert epi_s0 == [] and epi_s2 == []
    assert raw_s0 == [(512, False)] and raw_s2 == [(512, False)]
    assert norm_s0 == [(256, 2, 64), (256, 2, 64)]
    assert norm_s2 == [(256, 2, 64), (256, 2, 64)]
    assert ba_calls == [(256, 256), (256, 256)]

    # 5. Spec B off (_gdn_pooled_bf16_op is None): _bf16_gdn_forward pre-splits qkvz
    _clear()
    cand.layers[0].linear_attn._gdn_pooled_bf16_op = None
    cand.layers[2].linear_attn._gdn_pooled_bf16_op = None
    gh_off, gr_off, _ = _run_stack(cand, x1792, torch.arange(1792))
    assert torch.equal(gh_off, rh)
    assert torch.equal(gr_off, rr)
    assert raw0 == [(1792, False)] and raw2 == [(1792, False)]
    assert out_waves0 == [1024, 768] and out_waves2 == [1024, 768]
    assert ba_calls == [(1024, 256), (768, 256)]


def test_a5_pick_silu_mul_bm_and_prepad_ba_weight():
    assert mod._pick_silu_mul_bm(64, 8704) == 64
    assert mod._pick_silu_mul_bm(128, 8704) == 128
    assert mod._pick_silu_mul_bm(256, 8704) == 128
    assert mod._pick_silu_mul_bm(512, 8704) == 128
    assert mod._pick_silu_mul_bm(8192, 8704) == 256
    assert mod._pick_silu_mul_bm(16640, 8704) == 256

    x = torch.randn(16, 256, dtype=torch.bfloat16)
    for flipped in (False, True):
        lin = _fake_bf16_linear(MergedColumnParallelLinear, 256, 48, seed=17)
        w_ref = lin.weight.detach().clone()
        if tuple(w_ref.shape) == (48, 256):
            w_ref = w_ref.transpose(0, 1).contiguous()
        if flipped:
            lin.weight = torch.nn.Parameter(w_ref.clone(), requires_grad=False)
            setattr(lin, mod.WEIGHT_FLIPPED_ATTR, True)
            setattr(lin, KEEP_VLLM_LAYOUT_ATTR, False)
        else:
            lin.weight = torch.nn.Parameter(
                w_ref.transpose(0, 1).contiguous(), requires_grad=False
            )
            setattr(lin, mod.WEIGHT_FLIPPED_ATTR, False)
        ref_out = torch.matmul(x, w_ref)

        new_flipped, orig_out = mod._prepad_ba_linear_weight(lin, 256, flipped)
        assert (new_flipped, orig_out) == (True, 48)
        assert tuple(lin.weight.shape) == (256, 128)
        assert torch.equal(lin.weight[:, :48], w_ref)
        assert torch.count_nonzero(lin.weight[:, 48:]) == 0
        assert mod._is_eligible_bf16_ba_linear(lin, 256) == (True, True)
        assert mod._prepad_ba_linear_weight(lin, 256, True) == (True, 48)
        out, bias = lin(x)
        assert bias is None and torch.equal(out, ref_out)

    w_reload = torch.randn(48, 256, dtype=torch.bfloat16)
    lin.weight = torch.nn.Parameter(w_reload.clone(), requires_grad=False)
    setattr(lin, mod.WEIGHT_FLIPPED_ATTR, False)
    assert mod._prepad_ba_linear_weight(lin, 256, False) == (True, 48)
    out2, _ = lin(x)
    assert torch.equal(out2, torch.matmul(x, w_reload.transpose(0, 1)))
