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
