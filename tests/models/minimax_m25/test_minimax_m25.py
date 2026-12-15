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
"""CPU tests of the MiniMax-M2 model directory."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.config import (
    CompilationMode,
    DeviceConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.models import minimax_m2 as upstream_mm2
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype

import vllm_torchtpu.models.minimax_m25.model as mm_model
from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8Config
from vllm_torchtpu.models.minimax_m25.model import (
    MiniMaxM2Attention,
    MiniMaxM2ForCausalLM,
    _mtp_mapper,
    qk_rms_norm_tp,
)

pytestmark = pytest.mark.usefixtures("cpu_model_tests")


def test_register_points_at_the_model_directory():
    from vllm.model_executor.models import ModelRegistry

    from vllm_torchtpu.models import register_model_directories

    register_model_directories()
    model_cls = ModelRegistry.models["MiniMaxM2ForCausalLM"].load_model_cls()
    assert model_cls is MiniMaxM2ForCausalLM


def _rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    x = x.double()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w.double()


def _run_sharded_qk_norm(
    monkeypatch: pytest.MonkeyPatch,
    qs: list[torch.Tensor],
    ks: list[torch.Tensor],
    qws: list[torch.Tensor],
    kws: list[torch.Tensor],
    eps: float,
    tp_size: int,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Run ``qk_rms_norm_tp`` across simulated TP ranks, validating and summing
    the actual tensors each rank passes to ``tensor_model_parallel_all_reduce``."""
    tokens = qs[0].shape[0]
    if tp_size == 1:

        def _unexpected_all_reduce(v: torch.Tensor) -> torch.Tensor:
            raise AssertionError(
                f"unexpected all-reduce at tp_size=1 with tensor shape {tuple(v.shape)}"
            )

        monkeypatch.setattr(
            mm_model, "tensor_model_parallel_all_reduce", _unexpected_all_reduce
        )
        return [qk_rms_norm_tp(qs[0], ks[0], qws[0], kws[0], eps, tp_size)]

    expected_local = [
        torch.stack((a.float().pow(2).mean(-1), b.float().pow(2).mean(-1)), dim=-1)
        for a, b in zip(qs, ks)
    ]

    # Pass 1: capture each rank's actual collective input and validate it.
    captured: list[torch.Tensor] = []

    def _capture_all_reduce(v: torch.Tensor) -> torch.Tensor:
        assert v.dtype == torch.float32
        assert v.shape == (tokens, 2)
        captured.append(v.detach().clone())
        return torch.ones_like(v)

    monkeypatch.setattr(
        mm_model, "tensor_model_parallel_all_reduce", _capture_all_reduce
    )
    for r in range(tp_size):
        qk_rms_norm_tp(qs[r], ks[r], qws[r], kws[r], eps, tp_size)

    assert len(captured) == tp_size
    for r in range(tp_size):
        torch.testing.assert_close(captured[r], expected_local[r])

    # Reduce the captured tensors (not a precomputed constant).
    reduced = sum(captured[1:], captured[0])

    # Pass 2: feed the reduced sum back, asserting each rank passes the same input.
    call_idx = 0

    def _replay_all_reduce(v: torch.Tensor) -> torch.Tensor:
        nonlocal call_idx
        assert v.dtype == torch.float32
        assert v.shape == (tokens, 2)
        assert torch.equal(v, captured[call_idx])
        call_idx += 1
        return reduced

    monkeypatch.setattr(
        mm_model, "tensor_model_parallel_all_reduce", _replay_all_reduce
    )
    outs = [
        qk_rms_norm_tp(qs[r], ks[r], qws[r], kws[r], eps, tp_size)
        for r in range(tp_size)
    ]
    assert call_idx == tp_size
    return outs


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
def test_qk_norm_over_shards_equals_full_width_norm(monkeypatch, tp_size):
    """Each TP rank's slice, normalized with the all-reduced variance, is the
    matching slice of the RMSNorm over all heads (MiniMax-M2.5: 48 Q and 8 KV
    heads of 128)."""
    gen = torch.Generator().manual_seed(0)
    tokens, q_dim, k_dim, eps = 5, 48 * 128, 8 * 128, 1e-6
    q = torch.randn(tokens, q_dim, generator=gen).bfloat16()
    k = torch.randn(tokens, k_dim, generator=gen).bfloat16() * 3
    qw = (1 + 0.1 * torch.randn(q_dim, generator=gen)).bfloat16()
    kw = (1 + 0.1 * torch.randn(k_dim, generator=gen)).bfloat16()
    qs, ks = list(q.chunk(tp_size, -1)), list(k.chunk(tp_size, -1))
    qws, kws = list(qw.chunk(tp_size, -1)), list(kw.chunk(tp_size, -1))

    outs = _run_sharded_qk_norm(monkeypatch, qs, ks, qws, kws, eps, tp_size)
    q_out = torch.cat([o[0] for o in outs], -1)
    k_out = torch.cat([o[1] for o in outs], -1)
    assert q_out.dtype == k_out.dtype == torch.bfloat16
    torch.testing.assert_close(q_out.double(), _rms(q, qw, eps), atol=0.02, rtol=0.01)
    torch.testing.assert_close(k_out.double(), _rms(k, kw, eps), atol=0.06, rtol=0.01)


def test_qk_norm_with_replicated_kv_heads(monkeypatch):
    """TP 16 over 8 KV heads: every K slice is held by two ranks, so the
    all-reduced K variance counts each slice twice and its mean is still the
    full-width one."""
    gen = torch.Generator().manual_seed(1)
    tp_size, tokens, q_dim, k_dim, eps = 16, 3, 48 * 128, 8 * 128, 1e-6
    q = torch.randn(tokens, q_dim, generator=gen).bfloat16()
    k = torch.randn(tokens, k_dim, generator=gen).bfloat16()
    qw = (1 + 0.1 * torch.randn(q_dim, generator=gen)).bfloat16()
    kw = (1 + 0.1 * torch.randn(k_dim, generator=gen)).bfloat16()
    replicas = tp_size // 8
    qs, qws = list(q.chunk(tp_size, -1)), list(qw.chunk(tp_size, -1))
    ks = [c for c in k.chunk(8, -1) for _ in range(replicas)]
    kws = [c for c in kw.chunk(8, -1) for _ in range(replicas)]

    outs = _run_sharded_qk_norm(monkeypatch, qs, ks, qws, kws, eps, tp_size)
    k_out = torch.cat([outs[r][1] for r in range(0, tp_size, replicas)], -1)
    q_out = torch.cat([o[0] for o in outs], -1)
    torch.testing.assert_close(q_out.double(), _rms(q, qw, eps), atol=0.02, rtol=0.01)
    torch.testing.assert_close(k_out.double(), _rms(k, kw, eps), atol=0.02, rtol=0.01)


class _TraceableGqaAttention(nn.Module):
    """Pure-torch GQA attention so ``MiniMaxM2Attention.forward`` traces under
    ``torch.compile(..., fullgraph=True)`` on CPU."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        **kwargs,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads or num_heads
        self.head_size = head_size
        self.scale = scale

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        tokens = q.shape[0]
        qh = q.view(tokens, self.num_heads, self.head_size).transpose(0, 1)
        kh = k.view(tokens, self.num_kv_heads, self.head_size).transpose(0, 1)
        vh = v.view(tokens, self.num_kv_heads, self.head_size).transpose(0, 1)
        repeat = self.num_heads // self.num_kv_heads
        kh = kh.repeat_interleave(repeat, dim=0)
        vh = vh.repeat_interleave(repeat, dim=0)
        scores = torch.matmul(qh.float(), kh.float().transpose(-2, -1)) * self.scale
        probs = torch.softmax(scores, dim=-1).to(v.dtype)
        out = torch.matmul(probs, vh)
        return out.transpose(0, 1).reshape(tokens, self.num_heads * self.head_size)


@pytest.fixture
def cpu_dist_env(monkeypatch, request):
    """Patch vLLM platform to CPU before initializing the single-rank gloo group."""
    monkeypatch.setattr(current_platform, "device_name", "cpu")
    monkeypatch.setattr(current_platform, "device_type", "cpu")
    request.getfixturevalue("dist_ctx")


@torch.no_grad()
def test_attention_forward_fullgraph_matches_eager_reference(monkeypatch, cpu_dist_env):
    """``MiniMaxM2Attention.forward`` traces with ``fullgraph=True`` and matches
    an eager reference applying full-width Q/K RMSNorm before partial RoPE."""
    monkeypatch.setattr(upstream_mm2, "Attention", _TraceableGqaAttention)

    vllm_config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    vllm_config.compilation_config.mode = CompilationMode.NONE
    eps = 1e-6
    gen = torch.Generator().manual_seed(7)

    with set_current_vllm_config(vllm_config), set_default_torch_dtype(torch.bfloat16):
        attn = MiniMaxM2Attention(
            hidden_size=32,
            num_heads=4,
            num_kv_heads=2,
            rotary_dim=8,
            rope_parameters={"rope_theta": 5_000_000.0},
            max_position_embeddings=64,
            head_dim=16,
            rms_norm_eps=eps,
            qkv_bias=False,
            prefix="model.layers.0.self_attn",
        )
        # Non-uniform norm weights make norm-before-RoPE distinct from RoPE-before-norm.
        for name, param in attn.named_parameters():
            if "norm" in name:
                param.copy_(
                    (1.0 + 0.4 * torch.randn(param.shape, generator=gen)).to(
                        param.dtype
                    )
                )
            else:
                param.copy_(
                    (0.2 * torch.randn(param.shape, generator=gen)).to(param.dtype)
                )

    tokens = 5
    positions = torch.tensor([3, 7, 11, 19, 23], dtype=torch.long)
    hidden_states = torch.randn(tokens, 32, generator=gen).bfloat16()

    compiled = torch.compile(attn, backend="eager", fullgraph=True)
    actual = compiled(positions, hidden_states)

    # Explicit eager reference: QKV split -> full-width Q/K RMSNorm -> partial RoPE
    # -> GQA attention -> output projection.
    qkv, _ = attn.qkv_proj(hidden_states)
    q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
    q_normed = _rms(q, attn.q_norm.weight, eps).to(hidden_states.dtype)
    k_normed = _rms(k, attn.k_norm.weight, eps).to(hidden_states.dtype)
    q_rot, k_rot = attn.rotary_emb(positions, q_normed, k_normed)
    expected, _ = attn.o_proj(attn.attn(q_rot, k_rot, v))

    # Sanity check: reversing norm and RoPE produces a measurably different output.
    q_bad, k_bad = attn.rotary_emb(positions, q, k)
    q_bad = _rms(q_bad, attn.q_norm.weight, eps).to(hidden_states.dtype)
    k_bad = _rms(k_bad, attn.k_norm.weight, eps).to(hidden_states.dtype)
    wrong_order, _ = attn.o_proj(attn.attn(q_bad, k_bad, v))
    assert not torch.allclose(
        wrong_order.float(), expected.float(), atol=2e-2, rtol=1e-2
    )

    assert actual.shape == expected.shape
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual.float(), expected.float(), atol=2e-2, rtol=1e-2)


def _make_tiny_model(
    monkeypatch: pytest.MonkeyPatch, *, num_mtp_modules: int
) -> tuple[MiniMaxM2ForCausalLM, VllmConfig]:
    monkeypatch.setattr(upstream_mm2, "Attention", lambda *a, **kw: nn.Identity())
    cfg = SimpleNamespace(
        model_type="minimax_m2",
        hidden_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        rotary_dim=64,
        rope_parameters={"rope_theta": 5_000_000.0},
        max_position_embeddings=512,
        rms_norm_eps=1e-6,
        attention_bias=False,
        intermediate_size=128,
        num_local_experts=2,
        num_experts_per_tok=1,
        vocab_size=256,
        num_hidden_layers=1,
        num_mtp_modules=num_mtp_modules,
        scoring_func="sigmoid",
        use_routing_bias=True,
    )
    vllm_config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    vllm_config.model_config = SimpleNamespace(
        hf_config=cfg, max_model_len=512, dtype=torch.bfloat16, head_dtype=None
    )
    vllm_config.compilation_config.mode = CompilationMode.NONE
    vllm_config.quant_config = VllmFp8Config(
        is_checkpoint_fp8_serialized=True,
        weight_block_size=[128, 128],
        ignored_layers=["embed_tokens", "lm_head", "block_sparse_moe.gate"],
    )
    monkeypatch.setattr(VllmFp8Config, "vllm_config", vllm_config, raising=False)
    with set_current_vllm_config(vllm_config), set_default_torch_dtype(torch.bfloat16):
        model = MiniMaxM2ForCausalLM(vllm_config=vllm_config)
    return model, vllm_config


def _tiny_checkpoint_weights(seed: int) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)

    def _fp8(shape: tuple[int, ...]) -> torch.Tensor:
        return torch.randn(shape, generator=gen).clamp(-4, 4).to(torch.float8_e4m3fn)

    def _scale(shape: tuple[int, ...]) -> torch.Tensor:
        return (0.5 + torch.rand(shape, generator=gen)).to(torch.float32)

    def _bf16(shape: tuple[int, ...]) -> torch.Tensor:
        return torch.randn(shape, generator=gen).to(torch.bfloat16)

    weights: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": _bf16((256, 256)),
        "model.layers.0.self_attn.q_proj.weight": _fp8((512, 256)),
        "model.layers.0.self_attn.q_proj.weight_scale_inv": _scale((4, 2)),
        "model.layers.0.self_attn.k_proj.weight": _fp8((256, 256)),
        "model.layers.0.self_attn.k_proj.weight_scale_inv": _scale((2, 2)),
        "model.layers.0.self_attn.v_proj.weight": _fp8((256, 256)),
        "model.layers.0.self_attn.v_proj.weight_scale_inv": _scale((2, 2)),
        "model.layers.0.self_attn.o_proj.weight": _fp8((256, 512)),
        "model.layers.0.self_attn.o_proj.weight_scale_inv": _scale((2, 4)),
        "model.layers.0.self_attn.q_norm.weight": _bf16((512,)),
        "model.layers.0.self_attn.k_norm.weight": _bf16((256,)),
        "model.layers.0.block_sparse_moe.gate.weight": torch.randn(
            (2, 256), generator=gen, dtype=torch.float32
        ),
        "model.layers.0.block_sparse_moe.e_score_correction_bias": torch.randn(
            (2,), generator=gen, dtype=torch.float32
        ),
        "model.layers.0.input_layernorm.weight": _bf16((256,)),
        "model.layers.0.post_attention_layernorm.weight": _bf16((256,)),
        "model.norm.weight": _bf16((256,)),
        "lm_head.weight": _bf16((256, 256)),
    }
    for e in range(2):
        weights[f"model.layers.0.block_sparse_moe.experts.{e}.w1.weight"] = _fp8(
            (128, 256)
        )
        weights[f"model.layers.0.block_sparse_moe.experts.{e}.w1.weight_scale_inv"] = (
            _scale((1, 2))
        )
        weights[f"model.layers.0.block_sparse_moe.experts.{e}.w3.weight"] = _fp8(
            (128, 256)
        )
        weights[f"model.layers.0.block_sparse_moe.experts.{e}.w3.weight_scale_inv"] = (
            _scale((1, 2))
        )
        weights[f"model.layers.0.block_sparse_moe.experts.{e}.w2.weight"] = _fp8(
            (256, 128)
        )
        weights[f"model.layers.0.block_sparse_moe.experts.{e}.w2.weight_scale_inv"] = (
            _scale((2, 1))
        )
    return weights


def test_load_weights_stacks_qkv_loads_moe_and_drops_mtp_layers(
    monkeypatch, cpu_dist_env
):
    """``MiniMaxM2ForCausalLM.load_weights`` stacks Q/K/V weights and FP8 block
    scales, loads MoE experts/router/bias, and drops MTP layers when configured."""
    model, vllm_config = _make_tiny_model(monkeypatch, num_mtp_modules=2)
    weights = _tiny_checkpoint_weights(seed=11)
    mtp_weights = {
        "model.layers.1.self_attn.q_proj.weight": torch.zeros(
            (512, 256), dtype=torch.float8_e4m3fn
        ),
        "model.layers.1.block_sparse_moe.gate.weight": torch.zeros(
            (2, 256), dtype=torch.float32
        ),
        "model.layers.2.self_attn.k_proj.weight": torch.zeros(
            (256, 256), dtype=torch.float8_e4m3fn
        ),
        "model.layers.2.block_sparse_moe.experts.0.w1.weight": torch.zeros(
            (128, 256), dtype=torch.float8_e4m3fn
        ),
    }

    with set_current_vllm_config(vllm_config):
        loaded = model.load_weights({**weights, **mtp_weights}.items())

    # MTP keys were dropped and never reported as loaded.
    assert not any(
        name.startswith(("model.layers.1.", "model.layers.2.")) for name in loaded
    )
    assert "model.layers.0.self_attn.qkv_proj.weight" in loaded
    assert "model.layers.0.self_attn.qkv_proj.weight_scale_inv" in loaded
    assert "model.layers.0.block_sparse_moe.experts.routed_experts.w13_weight" in loaded
    assert "model.layers.0.block_sparse_moe.experts.routed_experts.w2_weight" in loaded
    assert "model.layers.0.block_sparse_moe.gate.weight" in loaded
    assert "model.layers.0.block_sparse_moe.e_score_correction_bias" in loaded

    # Verify stacked QKV weight and block-scale slices preserve Q, K, V order.
    attn = model.model.layers[0].self_attn
    qkv_w = attn.qkv_proj.weight.data
    assert torch.equal(
        qkv_w[:512].view(torch.uint8),
        weights["model.layers.0.self_attn.q_proj.weight"].view(torch.uint8),
    )
    assert torch.equal(
        qkv_w[512:768].view(torch.uint8),
        weights["model.layers.0.self_attn.k_proj.weight"].view(torch.uint8),
    )
    assert torch.equal(
        qkv_w[768:1024].view(torch.uint8),
        weights["model.layers.0.self_attn.v_proj.weight"].view(torch.uint8),
    )

    qkv_s = attn.qkv_proj.weight_scale_inv.data
    torch.testing.assert_close(
        qkv_s[:4], weights["model.layers.0.self_attn.q_proj.weight_scale_inv"]
    )
    torch.testing.assert_close(
        qkv_s[4:6], weights["model.layers.0.self_attn.k_proj.weight_scale_inv"]
    )
    torch.testing.assert_close(
        qkv_s[6:8], weights["model.layers.0.self_attn.v_proj.weight_scale_inv"]
    )

    # Verify MoE router, bias, and expert FP8 weights/scales loaded into right slots.
    moe = model.model.layers[0].block_sparse_moe
    torch.testing.assert_close(
        moe.gate.weight.data, weights["model.layers.0.block_sparse_moe.gate.weight"]
    )
    torch.testing.assert_close(
        moe.e_score_correction_bias.data,
        weights["model.layers.0.block_sparse_moe.e_score_correction_bias"],
    )
    routed = moe.experts.routed_experts
    for e in range(2):
        assert torch.equal(
            routed.w13_weight.data[e, :128].view(torch.uint8),
            weights[f"model.layers.0.block_sparse_moe.experts.{e}.w1.weight"].view(
                torch.uint8
            ),
        )
        assert torch.equal(
            routed.w13_weight.data[e, 128:].view(torch.uint8),
            weights[f"model.layers.0.block_sparse_moe.experts.{e}.w3.weight"].view(
                torch.uint8
            ),
        )
        assert torch.equal(
            routed.w2_weight.data[e].view(torch.uint8),
            weights[f"model.layers.0.block_sparse_moe.experts.{e}.w2.weight"].view(
                torch.uint8
            ),
        )
        torch.testing.assert_close(
            routed.w13_weight_scale_inv.data[e, :1],
            weights[f"model.layers.0.block_sparse_moe.experts.{e}.w1.weight_scale_inv"],
        )
        torch.testing.assert_close(
            routed.w13_weight_scale_inv.data[e, 1:],
            weights[f"model.layers.0.block_sparse_moe.experts.{e}.w3.weight_scale_inv"],
        )
        torch.testing.assert_close(
            routed.w2_weight_scale_inv.data[e],
            weights[f"model.layers.0.block_sparse_moe.experts.{e}.w2.weight_scale_inv"],
        )


def test_load_weights_without_mtp_modules_does_not_drop_extra_layers(
    monkeypatch, cpu_dist_env
):
    """When ``num_mtp_modules == 0``, ``_mtp_mapper`` drops nothing and
    ``load_weights`` loads layer-0 cleanly while refusing stray layer-1 keys."""
    model, vllm_config = _make_tiny_model(monkeypatch, num_mtp_modules=0)
    assert not _mtp_mapper(model.config).orig_to_new_prefix

    weights = _tiny_checkpoint_weights(seed=13)
    with set_current_vllm_config(vllm_config):
        loaded = model.load_weights(weights.items())
    assert "model.layers.0.self_attn.qkv_proj.weight" in loaded
    assert "model.layers.0.block_sparse_moe.experts.routed_experts.w13_weight" in loaded

    extra_layer = {
        "model.layers.1.self_attn.q_proj.weight": torch.zeros(
            (512, 256), dtype=torch.float8_e4m3fn
        )
    }
    with (
        set_current_vllm_config(vllm_config),
        pytest.raises(ValueError, match=r"model\.layers\.1"),
    ):
        model.load_weights(extra_layer.items())
