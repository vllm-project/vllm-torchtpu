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

import hashlib
import inspect
from types import SimpleNamespace

import pytest
import torch
import vllm
from vllm.model_executor.layers.linear import QKVParallelLinear
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.model_loader.utils import process_weights_after_loading
from vllm.model_executor.models import qwen3_next

from vllm_torchtpu import additional_config_flags
from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.layers.adapter.quantization.fp8 import (
    VllmFp8Config,
    VllmFp8LinearMethodTPU,
)
from vllm_torchtpu.models.qwen3_5 import patch as patch_mod
from vllm_torchtpu.weight_sync.manifest_generator import generate_manifest_dict

# Tracks upstream vLLM v0.34.0 (pyproject.toml pin).
PINNED_VLLM_VERSION = "0.34.0"
PINNED_PROJECT_QKV_GATE_HASH = (
    "247836978691287d1a3ed00303b4b8b98c52b41ae446e9be473449fe36e9983e"
)
requires_pinned_vllm = pytest.mark.skipif(
    vllm.__version__ != PINNED_VLLM_VERSION,
    reason=f"patched _project_qkv_gate tracks vLLM {PINNED_VLLM_VERSION}",
)


def _mock_tp(monkeypatch, tp_size: int, tp_rank: int) -> None:
    for target in (
        "vllm.distributed",
        "vllm.distributed.parallel_state",
        "vllm.model_executor.layers.linear",
        "vllm.model_executor.parameter",
        "vllm.model_executor.layers.quantization.utils.fp8_utils",
    ):
        monkeypatch.setattr(
            f"{target}.get_tensor_model_parallel_world_size",
            lambda: tp_size,
            raising=False,
        )
        monkeypatch.setattr(
            f"{target}.get_tensor_model_parallel_rank",
            lambda: tp_rank,
            raising=False,
        )


def _make_vllm_config(
    *,
    enabled: bool = True,
    lora_enabled: bool = False,
    weight_transfer_enabled: bool = False,
):
    return SimpleNamespace(
        additional_config={
            additional_config_flags.QWEN3_NEXT_DEINTERLEAVE_QGATE_KEY: enabled
        },
        lora_config=SimpleNamespace(max_loras=1) if lora_enabled else None,
        weight_transfer_config=(
            SimpleNamespace(engine="raiden") if weight_transfer_enabled else None
        ),
    )


def _make_model_config(arch: str = "Qwen3_5MoeForConditionalGeneration"):
    return SimpleNamespace(
        architecture=arch,
        dtype=torch.bfloat16,
        quantization=None,
        word_embeddings_untied_by_checkpoint=False,
    )


def _make_attention_stub(
    qkv_proj: torch.nn.Module,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    attn_output_gate: bool = True,
    use_fused_qk_norm_rope_gate: bool = False,
) -> qwen3_next.Qwen3NextAttention:
    attn = qwen3_next.Qwen3NextAttention.__new__(qwen3_next.Qwen3NextAttention)
    torch.nn.Module.__init__(attn)
    attn.attn_output_gate = attn_output_gate
    attn.use_fused_qk_norm_rope_gate = use_fused_qk_norm_rope_gate
    attn.num_heads = num_heads
    attn.num_kv_heads = num_kv_heads
    attn.head_dim = head_dim
    attn.q_size = num_heads * head_dim
    attn.kv_size = num_kv_heads * head_dim
    attn.qkv_proj = qkv_proj
    attn.q_norm = lambda t: t * 2.0
    attn.k_norm = lambda t: t * 3.0
    attn.rotary_emb = lambda pos, q, k: (q + 1.0, k + 1.0)
    return attn


def _make_fp8_linear_layer(
    weight: torch.Tensor,
    weight_scale: torch.Tensor | None,
    bias: torch.Tensor | None = None,
    *,
    register_scale_inv: bool = False,
) -> torch.nn.Module:
    layer = torch.nn.Module()
    layer.logical_widths = None
    layer.register_parameter(
        "weight", torch.nn.Parameter(weight.clone(), requires_grad=False)
    )
    if weight_scale is not None:
        if register_scale_inv:
            layer.register_parameter(
                "weight_scale_inv",
                torch.nn.Parameter(weight_scale.clone(), requires_grad=False),
            )
        layer.register_parameter(
            "weight_scale",
            torch.nn.Parameter(weight_scale.clone(), requires_grad=False),
        )
    if bias is not None:
        layer.register_parameter(
            "bias", torch.nn.Parameter(bias.clone(), requires_grad=False)
        )
    else:
        layer.register_parameter("bias", None)
    return layer


def _restore_upstream_attn(monkeypatch) -> None:
    attn_cls = qwen3_next.Qwen3NextAttention
    monkeypatch.setattr(
        attn_cls, "_project_qkv_gate", patch_mod.UPSTREAM_PROJECT_QKV_GATE
    )
    monkeypatch.setattr(
        attn_cls,
        "process_weights_after_loading",
        patch_mod.UPSTREAM_PROCESS_WEIGHTS,
        raising=False,
    )


@pytest.mark.cpu_test
@requires_pinned_vllm
def test_upstream_project_qkv_gate_unchanged():
    """Fail when upstream Qwen3NextAttention._project_qkv_gate drifts."""
    actual_hash = hashlib.sha256(
        inspect.getsource(patch_mod.UPSTREAM_PROJECT_QKV_GATE).encode("utf-8")
    ).hexdigest()
    assert actual_hash == PINNED_PROJECT_QKV_GATE_HASH, (
        "Upstream Qwen3NextAttention._project_qkv_gate has drifted. "
        "Re-sync src/vllm_torchtpu/models/qwen3_5/patch.py."
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("enabled", "arch", "lora_enabled", "weight_transfer_enabled", "expect_patched"),
    [
        (False, "Qwen3_5MoeForConditionalGeneration", False, False, False),
        (True, "LlamaForCausalLM", False, False, False),
        (True, "Qwen3_5MoeForConditionalGeneration", True, False, False),
        (True, "Qwen3_5MoeForConditionalGeneration", False, True, False),
        (True, "Qwen3_5MoeForConditionalGeneration", False, False, True),
        (True, "Qwen3NextForCausalLM", False, False, True),
    ],
)
def test_patch_install_guards(
    monkeypatch,
    enabled: bool,
    arch: str,
    lora_enabled: bool,
    weight_transfer_enabled: bool,
    expect_patched: bool,
):
    """Qwen3NextAttention stays unpatched when opted out, non-Qwen3, LoRA, or RL."""
    _restore_upstream_attn(monkeypatch)
    vllm_cfg = _make_vllm_config(
        enabled=enabled,
        lora_enabled=lora_enabled,
        weight_transfer_enabled=weight_transfer_enabled,
    )
    model_cfg = _make_model_config(arch)

    result = patch_mod.maybe_patch_qwen3_next_deinterleave_qgate(model_cfg, vllm_cfg)
    attn_cls = qwen3_next.Qwen3NextAttention
    if expect_patched:
        assert result is None
        assert attn_cls._project_qkv_gate is patch_mod._patched_project_qkv_gate
        assert (
            attn_cls.process_weights_after_loading
            is patch_mod._patched_process_weights_after_loading
        )
    else:
        assert result is False
        assert attn_cls._project_qkv_gate is patch_mod.UPSTREAM_PROJECT_QKV_GATE
        assert (
            getattr(attn_cls, "process_weights_after_loading", None)
            is patch_mod.UPSTREAM_PROCESS_WEIGHTS
        )


@pytest.mark.cpu_test
@pytest.mark.parametrize("use_bias", [False, True])
def test_real_qkv_parallel_linear_tp2_parity_and_idempotency(
    monkeypatch, use_bias: bool
):
    """Load real gated QKVParallelLinear shards at tp_size=2 and verify parity."""
    torch.manual_seed(0)
    _restore_upstream_attn(monkeypatch)
    monkeypatch.setattr(
        patch_mod, "get_current_vllm_config_or_none", lambda: _make_vllm_config()
    )

    tp_size = 2
    tokens, hidden = 8, 128
    total_num_heads = 8
    total_num_kv_heads = 4
    head_dim = 32
    q_heads_per_rank = total_num_heads // tp_size
    kv_heads_per_rank = total_num_kv_heads // tp_size

    # In Qwen3NextAttention with attn_output_gate=True, q_proj produces
    # 2 * num_heads * head_dim rows (interleaved [q, gate] per head), so
    # QKVParallelLinear is created with total_num_heads * 2.
    q_w = torch.randn(total_num_heads * 2 * head_dim, hidden).to(torch.float8_e4m3fn)
    k_w = torch.randn(total_num_kv_heads * head_dim, hidden).to(torch.float8_e4m3fn)
    v_w = torch.randn(total_num_kv_heads * head_dim, hidden).to(torch.float8_e4m3fn)
    q_s = torch.rand(total_num_heads * 2 * head_dim, 1) * 0.1 + 0.01
    k_s = torch.rand(total_num_kv_heads * head_dim, 1) * 0.1 + 0.01
    v_s = torch.rand(total_num_kv_heads * head_dim, 1) * 0.1 + 0.01
    q_b = torch.randn(total_num_heads * 2 * head_dim) if use_bias else None
    k_b = torch.randn(total_num_kv_heads * head_dim) if use_bias else None
    v_b = torch.randn(total_num_kv_heads * head_dim) if use_bias else None

    quant = VllmFp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
    )
    quant.is_channel_quant = True
    x = torch.randn(tokens, hidden, dtype=torch.bfloat16)
    pos = torch.arange(tokens)

    for tp_rank in range(tp_size):
        _mock_tp(monkeypatch, tp_size, tp_rank)

        def _build_raw_qkv() -> QKVParallelLinear:
            layer = QKVParallelLinear(
                hidden_size=hidden,
                head_size=head_dim,
                total_num_heads=total_num_heads * 2,
                total_num_kv_heads=total_num_kv_heads,
                bias=use_bias,
                quant_config=quant,
                params_dtype=torch.bfloat16,
            )
            for sid, w, s, b in (
                ("q", q_w, q_s, q_b),
                ("k", k_w, k_s, k_b),
                ("v", v_w, v_s, v_b),
            ):
                layer.weight.weight_loader(layer.weight, w, sid)
                layer.weight_scale.weight_loader(layer.weight_scale, s, sid)
                if b is not None:
                    layer.bias.weight_loader(layer.bias, b, sid)
            return layer

        # Reference: process weights with upstream Qwen3NextAttention
        # (no de-interleave).
        _restore_upstream_attn(monkeypatch)
        model_cfg = _make_model_config()
        ref_qkv_proj = _build_raw_qkv()
        ref_attn = _make_attention_stub(
            ref_qkv_proj,
            num_heads=q_heads_per_rank,
            num_kv_heads=kv_heads_per_rank,
            head_dim=head_dim,
        )
        process_weights_after_loading(ref_attn, model_cfg, torch.device("cpu"))
        assert not getattr(
            ref_qkv_proj, patch_mod._DEINTERLEAVE_QGATE_APPLIED_ATTR, False
        )
        qkv_ref_in = (
            x.float() @ ref_qkv_proj.weight.float()
        ) * ref_qkv_proj.weight_scale + (
            ref_qkv_proj.bias if ref_qkv_proj.bias is not None else 0.0
        )
        q_ref, k_ref, v_ref, gate_ref = ref_attn._project_qkv_gate(qkv_ref_in, pos)

        # Patched: vLLM's real process_weights_after_loading runs child
        # quant_method first (flipping weight + squeezing scale to 1-D), then
        # finalize_model_weights invokes Qwen3NextAttention's post-load hook.
        patch_mod.maybe_patch_qwen3_next_deinterleave_qgate(
            model_cfg, _make_vllm_config()
        )
        qkv_proj = _build_raw_qkv()
        attn = _make_attention_stub(
            qkv_proj,
            num_heads=q_heads_per_rank,
            num_kv_heads=kv_heads_per_rank,
            head_dim=head_dim,
        )
        process_weights_after_loading(attn, model_cfg, torch.device("cpu"))
        assert getattr(qkv_proj, patch_mod._DEINTERLEAVE_QGATE_APPLIED_ATTR, False)
        assert getattr(qkv_proj, WEIGHT_FLIPPED_ATTR, False)

        qkv_got_in = (x.float() @ qkv_proj.weight.float()) * qkv_proj.weight_scale + (
            qkv_proj.bias if qkv_proj.bias is not None else 0.0
        )
        q_got, k_got, v_got, gate_got = attn._project_qkv_gate(qkv_got_in, pos)
        torch.testing.assert_close(q_got, q_ref, atol=0, rtol=0)
        torch.testing.assert_close(gate_got, gate_ref, atol=0, rtol=0)
        torch.testing.assert_close(k_got, k_ref, atol=0, rtol=0)
        torch.testing.assert_close(v_got, v_ref, atol=0, rtol=0)

        # Second call to process_weights_after_loading is a no-op (idempotent).
        w_snap = qkv_proj.weight.data.clone()
        s_snap = qkv_proj.weight_scale.data.clone()
        process_weights_after_loading(attn, model_cfg, torch.device("cpu"))
        torch.testing.assert_close(qkv_proj.weight.data, w_snap, atol=0, rtol=0)
        torch.testing.assert_close(qkv_proj.weight_scale.data, s_snap, atol=0, rtol=0)


@pytest.mark.cpu_test
def test_unflipped_weight_layout_and_unquantized_parity(monkeypatch):
    """Handles unflipped [n_out, n_in] weights without a weight_scale."""
    torch.manual_seed(1)
    _restore_upstream_attn(monkeypatch)
    monkeypatch.setattr(
        patch_mod, "get_current_vllm_config_or_none", lambda: _make_vllm_config()
    )
    patch_mod.maybe_patch_qwen3_next_deinterleave_qgate(
        _make_model_config(), _make_vllm_config()
    )

    tokens, hidden, num_heads, num_kv_heads, head_dim = 4, 64, 4, 2, 16
    n_out = 2 * num_heads * head_dim + 2 * num_kv_heads * head_dim
    w = torch.randn(n_out, hidden, dtype=torch.float32)
    x = torch.randn(tokens, hidden, dtype=torch.float32)
    pos = torch.arange(tokens)

    ref_proj = _make_fp8_linear_layer(w, weight_scale=None)
    ref_attn = _make_attention_stub(
        ref_proj, num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim
    )
    q_ref, k_ref, v_ref, gate_ref = ref_attn._project_qkv_gate(x @ w.t(), pos)

    proj = _make_fp8_linear_layer(w, weight_scale=None)
    attn = _make_attention_stub(
        proj, num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim
    )
    attn.process_weights_after_loading()
    assert getattr(proj, patch_mod._DEINTERLEAVE_QGATE_APPLIED_ATTR, False)
    assert not getattr(proj, WEIGHT_FLIPPED_ATTR, False)

    q_got, k_got, v_got, gate_got = attn._project_qkv_gate(x @ proj.weight.t(), pos)
    torch.testing.assert_close(q_got, q_ref, atol=0, rtol=0)
    torch.testing.assert_close(gate_got, gate_ref, atol=0, rtol=0)
    torch.testing.assert_close(k_got, k_ref, atol=0, rtol=0)
    torch.testing.assert_close(v_got, v_ref, atol=0, rtol=0)


@pytest.mark.cpu_test
def test_skips_non_1d_runtime_scale(monkeypatch):
    """Non-1D runtime block scales (REQUANTIZE_BLOCK_SIZE) must skip reorder."""
    torch.manual_seed(2)
    _restore_upstream_attn(monkeypatch)
    monkeypatch.setenv("REQUANTIZE_BLOCK_SIZE", "128")
    monkeypatch.setenv("ENABLE_QUANTIZED_MATMUL_KERNEL", "1")
    monkeypatch.setattr(
        patch_mod, "get_current_vllm_config_or_none", lambda: _make_vllm_config()
    )
    patch_mod.maybe_patch_qwen3_next_deinterleave_qgate(
        _make_model_config(), _make_vllm_config()
    )

    hidden, num_heads, num_kv_heads, head_dim = 256, 4, 2, 32
    n_out = 2 * num_heads * head_dim + 2 * num_kv_heads * head_dim
    w_fp8 = torch.randn(n_out, hidden).to(torch.float8_e4m3fn)
    s_2d = torch.rand(n_out // 128, hidden // 128) + 0.05

    method = VllmFp8LinearMethodTPU(
        Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])
    )
    proj = _make_fp8_linear_layer(w_fp8, s_2d, register_scale_inv=True)
    method.process_weights_after_loading(proj)
    w_before = proj.weight.data.clone()

    attn = _make_attention_stub(
        proj, num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim
    )
    attn.process_weights_after_loading()

    assert proj.weight_scale.ndim > 1
    assert not getattr(proj, patch_mod._DEINTERLEAVE_QGATE_APPLIED_ATTR, False)
    torch.testing.assert_close(proj.weight.data, w_before, atol=0, rtol=0)


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "case",
    [
        "mismatched_bias",
        "too_small_n_out",
        "fused_gate",
        "non_gated",
        "lora_runtime",
        "lora_base_layer",
        "weight_transfer_runtime",
    ],
)
def test_skip_guards_leave_weights_unchanged(monkeypatch, case: str):
    """Unsupported shapes, fused gate, non-gated, LoRA, and RL skip cleanly."""
    torch.manual_seed(3)
    _restore_upstream_attn(monkeypatch)
    monkeypatch.setattr(
        patch_mod,
        "get_current_vllm_config_or_none",
        lambda: _make_vllm_config(
            lora_enabled=(case == "lora_runtime"),
            weight_transfer_enabled=(case == "weight_transfer_runtime"),
        ),
    )
    patch_mod.maybe_patch_qwen3_next_deinterleave_qgate(
        _make_model_config(), _make_vllm_config()
    )

    hidden, num_heads, num_kv_heads, head_dim = 128, 4, 2, 32
    n_out = 2 * num_heads * head_dim + 2 * num_kv_heads * head_dim
    w_fp8 = torch.randn(n_out, hidden).to(torch.float8_e4m3fn)
    s_1d = torch.rand(n_out, 1) + 0.05
    bad_bias = torch.randn(n_out - 1) if case == "mismatched_bias" else None

    method = VllmFp8LinearMethodTPU(Fp8Config(is_checkpoint_fp8_serialized=True))
    proj = _make_fp8_linear_layer(w_fp8, s_1d, bad_bias)
    method.process_weights_after_loading(proj)
    if case == "lora_base_layer":
        proj.base_layer = SimpleNamespace()
    w_before = proj.weight.data.clone()

    attn = _make_attention_stub(
        proj,
        num_heads=num_heads * 4 if case == "too_small_n_out" else num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        attn_output_gate=(case != "non_gated"),
        use_fused_qk_norm_rope_gate=(case == "fused_gate"),
    )
    attn.process_weights_after_loading()

    assert not getattr(proj, patch_mod._DEINTERLEAVE_QGATE_APPLIED_ATTR, False)
    torch.testing.assert_close(proj.weight.data, w_before, atol=0, rtol=0)

    if case == "fused_gate":
        # Even if the applied marker were forced, fused_gate must still run
        # the upstream fused path rather than contiguous split.
        setattr(proj, patch_mod._DEINTERLEAVE_QGATE_APPLIED_ATTR, True)
        called: list[bool] = []

        def _fake_fused(*args, **kwargs):
            called.append(True)
            return (
                torch.zeros(4, attn.q_size),
                torch.zeros(4, attn.kv_size),
                torch.zeros(4, attn.q_size),
            )

        attn.rotary_emb = SimpleNamespace(
            cos_sin_cache=torch.zeros(1), rotary_dim=head_dim
        )
        attn.q_norm = SimpleNamespace(
            weight=torch.ones(head_dim), variance_epsilon=1e-6
        )
        attn.k_norm = SimpleNamespace(
            weight=torch.ones(head_dim), variance_epsilon=1e-6
        )
        monkeypatch.setattr(qwen3_next, "fused_qk_rmsnorm_rope_gate", _fake_fused)
        attn._project_qkv_gate(torch.randn(4, n_out), torch.arange(4))
        assert called == [True]


@pytest.mark.cpu_test
def test_manifest_generator_rejects_deinterleaved_qkv_proj(monkeypatch):
    """Raiden RL weight sync must fail closed on a de-interleaved qkv_proj."""
    _mock_tp(monkeypatch, tp_size=1, tp_rank=0)
    qkv = QKVParallelLinear(
        hidden_size=64,
        head_size=16,
        total_num_heads=8,
        total_num_kv_heads=2,
        bias=False,
        params_dtype=torch.bfloat16,
    )
    setattr(qkv, patch_mod._DEINTERLEAVE_QGATE_APPLIED_ATTR, True)
    wrapper = torch.nn.Module()
    wrapper.qkv_proj = qkv

    with pytest.raises(NotImplementedError, match="de-interleaved"):
        generate_manifest_dict(wrapper, tp_size=1)
