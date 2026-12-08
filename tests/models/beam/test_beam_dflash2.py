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
"""Tests of the TPU Beam DFlash2 drafter decoder layer."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import parallel_state
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype

import vllm_torchtpu.models.beam.dflash2 as dflash2
from tests.models.beam.test_beam import BF16, FP8_QUANTIZATION_CONFIG, _randn
from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
    VllmCompressedTensorsConfig,
)
from vllm_torchtpu.models.beam import ops
from vllm_torchtpu.models.beam.dflash2 import (
    DFlash2BeamDecoderLayer,
    conv_residual_norm,
)
from vllm_torchtpu.spec_decode.dflash2_layers import grouped_conv

NUM_SPEC_TOKENS = 3
BLOCK_SIZE = 1 + NUM_SPEC_TOKENS


def _cfg(**overrides):
    layers = overrides.get("num_hidden_layers", 2)
    base = dict(
        hidden_size=64, intermediate_size=128, num_hidden_layers=layers,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        max_position_embeddings=1048576, rms_norm_eps=1e-6,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        is_causal=False, layer_types=["sliding_attention"] * layers,
        sliding_window=64, dflash_config=dict(conv_kernel_size=2, conv_group_size=16),
    )  # fmt: skip
    return SimpleNamespace(**(base | overrides))


SMALL = _cfg()
RELEASED = _cfg(
    hidden_size=5120, intermediate_size=17408, num_hidden_layers=5,
    num_attention_heads=40, num_key_value_heads=8, head_dim=128, sliding_window=4096,
)  # fmt: skip


class _BlockAttention(nn.Module):
    """Non-causal block-diagonal attention stub."""

    def __init__(self, num_heads, head_size, scale, *, num_kv_heads, prefix, **kw):
        super().__init__()
        self.layer_name, self.scale = prefix, scale
        self.num_heads, self.num_kv_heads = num_heads, num_kv_heads
        self.head_size = head_size
        self.per_layer_sliding_window = kw.get("per_layer_sliding_window")
        self.quant_config = kw.get("quant_config")

    def forward(self, q, k, v):
        t, group, dtype = q.shape[0], self.num_heads // self.num_kv_heads, q.dtype
        q = q.view(t, self.num_heads, self.head_size).float()
        k, v = (
            x.view(t, self.num_kv_heads, self.head_size)
            .repeat_interleave(group, 1)
            .float()
            for x in (k, v)
        )
        block = torch.arange(t, device=q.device) // BLOCK_SIZE
        scores = torch.einsum("thd,shd->hts", q, k) * self.scale
        scores = scores.masked_fill(block[:, None] != block[None, :], -torch.inf)
        return torch.einsum("hts,shd->thd", scores.softmax(-1), v).flatten(1).to(dtype)


@pytest.fixture
def build_layer(monkeypatch, request):
    import vllm.model_executor.layers.rotary_embedding as rope_mod

    monkeypatch.setattr(rope_mod, "_ROPE_DICT", {})
    monkeypatch.setattr(current_platform, "device_name", "cpu")
    monkeypatch.setattr(current_platform, "device_type", "cpu")
    request.getfixturevalue("dist_ctx")
    monkeypatch.setattr(dflash2, "Attention", _BlockAttention)

    def build(hf_config, *, device="cpu", quant_config=None, layer_idx=0, prefix=None):
        vc = VllmConfig(device_config=DeviceConfig(device="cpu"))
        vc.model_config = SimpleNamespace(
            dtype=BF16, head_dtype=None, max_model_len=256
        )
        vc.speculative_config = SimpleNamespace(
            draft_model_config=SimpleNamespace(hf_config=hf_config),
            num_speculative_tokens=NUM_SPEC_TOKENS,
        )
        vc.quant_config = quant_config
        with (
            set_current_vllm_config(vc),
            set_default_torch_dtype(BF16),
            torch.device(device),
        ):
            return DFlash2BeamDecoderLayer(
                vc, hf_config, layer_idx, prefix or f"layers.{layer_idx}"
            ), vc

    return build


@pytest.fixture
def small_layer(build_layer):
    layer, vc = build_layer(SMALL)
    gen = torch.Generator().manual_seed(0)
    for name, param in layer.named_parameters():
        scale = (
            0.1 if param.ndim == 1 or "base_kernel" in name else param.shape[-1] ** -0.5
        )
        param.data.copy_(
            _randn(gen, *param.shape, scale=scale) + (1.0 if param.ndim == 1 else 0.0)
        )
    starts = torch.arange(3) * 37 + 5
    args = (
        (starts[:, None] + torch.arange(BLOCK_SIZE)).flatten(),
        _randn(gen, 3 * BLOCK_SIZE, SMALL.hidden_size),
        _randn(gen, 3 * BLOCK_SIZE, SMALL.hidden_size),
        _randn(gen, SMALL.hidden_size, scale=0.1) + 1.0,
    )
    return layer, vc, gen, args


def _ref_sublayer(conv, fn, hidden, residual, norm_weight, eps):
    coeff = conv.kernel_projection(hidden).reshape(
        hidden.shape[0], 2, conv.taps, conv.num_groups
    )
    x = grouped_conv(
        hidden, coeff[:, 0], conv.base_kernel[0], conv.block_size, conv.group_size
    )
    return conv_residual_norm(
        fn(x), coeff[:, 1], conv.base_kernel[1], residual, norm_weight, eps,
        conv.block_size, conv.group_size,
    )  # fmt: skip


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@torch.no_grad()
def test_decoder_layer_matches_hand_composition(small_layer, compiled):
    """Forward (eager and compiled) matches hand-composed ops and keeps BF16 RoPE."""
    layer, vc, _, args = small_layer
    positions, hidden, residual, next_norm_w = args
    attn = layer.self_attn
    assert attn.causal is False and layer.attention_conv.block_size == BLOCK_SIZE
    assert attn.attn.per_layer_sliding_window == SMALL.sliding_window
    assert (
        attn.attn.quant_config is None and attn.rotary_emb.cos_sin_cache.dtype == BF16
    )

    fn = (
        torch.compile(layer, backend="eager", fullgraph=True, dynamic=False)
        if compiled
        else layer
    )
    actual = fn(*args)
    assert attn.rotary_emb.cos_sin_cache.dtype == BF16

    def ref_attn(x):
        q, k, v = attn.qkv_proj(x)[0].split(
            [attn.q_size, attn.kv_size, attn.kv_size], -1
        )
        q, k = ops.beam_qk_norm_rope(
            q, k, q_weight=attn.q_norm.weight, k_weight=attn.k_norm.weight,
            eps=attn.rms_norm_eps, positions=positions, rotary_emb=attn.rotary_emb,
        )  # fmt: skip
        return attn.o_proj(attn.attn(q, k, v))[0]

    def ref_mlp(x):
        with set_current_vllm_config(vc):
            return layer.mlp.down_proj(SiluAndMul()(layer.mlp.gate_up_proj(x)[0]))[0]

    mid_h, mid_r = _ref_sublayer(
        layer.attention_conv, ref_attn, hidden, residual,
        layer.post_attention_layernorm.weight, layer.rms_norm_eps,
    )  # fmt: skip
    expected = _ref_sublayer(
        layer.mlp_conv, ref_mlp, mid_h, mid_r, next_norm_w, layer.rms_norm_eps
    )
    for value, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(value, ref, rtol=0, atol=0)


@torch.no_grad()
def test_decoder_layer_keeps_requests_apart(small_layer):
    """Perturbing one block leaves other blocks intact."""
    layer, _, gen, (positions, hidden, residual, next_norm_w) = small_layer
    out_h, out_r = layer(positions, hidden, residual, next_norm_w)
    mid = slice(BLOCK_SIZE, 2 * BLOCK_SIZE)
    changed_in = hidden.clone()
    changed_in[mid] = _randn(gen, BLOCK_SIZE, SMALL.hidden_size, scale=10.0)
    ch_h, ch_r = layer(positions, changed_in, residual, next_norm_w)
    for orig, changed in ((out_h, ch_h), (out_r, ch_r)):
        assert not torch.equal(changed[mid], orig[mid])
        assert torch.equal(changed[:BLOCK_SIZE], orig[:BLOCK_SIZE])
        assert torch.equal(changed[2 * BLOCK_SIZE :], orig[2 * BLOCK_SIZE :])


@pytest.mark.parametrize(
    ("overrides", "tp_size", "exc", "match"),
    [
        ({"sliding_window": None}, 1, ValueError, '"use_sliding_window": true'),
        ({"is_causal": True}, 1, ValueError, "non-causal sliding_attention"),
        (
            {"layer_types": ["full_attention", "sliding_attention"]},
            1, ValueError, "sliding_attention",
        ),
        (
            {"dflash_config": {"conv_kernel_size": 2, "conv_group_size": 7}},
            1, ValueError, "divide",
        ),
        (
            {"rope_parameters": {"rope_type": "yarn", "rope_theta": 10000.0}},
            1, NotImplementedError, "default RoPE",
        ),
        ({}, 3, NotImplementedError, r"tensor_parallel_size in \[1, 2\]"),
    ],
    ids=["window-none", "causal", "full-attn", "group-size", "rope-type", "tp"],
)  # fmt: skip
def test_decoder_layer_rejects_invalid_configs(
    build_layer, monkeypatch, overrides, tp_size, exc, match
):
    monkeypatch.setattr(
        dflash2, "get_tensor_model_parallel_world_size", lambda: tp_size
    )
    with pytest.raises(exc, match=match):
        build_layer(_cfg(**overrides))


def test_decoder_layer_shards_heads_at_tp2(build_layer, monkeypatch):
    """At TP=2, attention shards per-rank head counts and projection widths cleanly."""
    monkeypatch.setattr(
        parallel_state, "_TP", SimpleNamespace(rank_in_group=0, world_size=2)
    )
    layer, _ = build_layer(SMALL)
    attn = layer.self_attn
    assert attn.num_heads == 2 and attn.num_kv_heads == 1
    assert attn.q_size == 32 and attn.kv_size == 16
    assert attn.attn.num_heads == 2 and attn.attn.num_kv_heads == 1
    assert attn.qkv_proj.weight.shape == (64, SMALL.hidden_size)
    assert attn.o_proj.weight.shape == (SMALL.hidden_size, 32)


def test_decoder_layer_stays_unquantized_bf16_under_fp8(build_layer):
    """Draft linears and attention stay unquantized BF16 when target uses FP8."""
    layer, _ = build_layer(
        SMALL,
        quant_config=VllmCompressedTensorsConfig.from_config(FP8_QUANTIZATION_CONFIG),
    )
    linears = [m for m in layer.modules() if isinstance(m, LinearBase)]
    assert linears
    for linear in linears:
        assert type(linear.quant_method) is UnquantizedLinearMethod, linear.prefix
    assert layer.self_attn.attn.quant_config is None
    assert {p.dtype for p in layer.parameters()} == {BF16}


def test_decoder_layer_matches_upstream_on_meta(build_layer, monkeypatch):
    """Imports on CPU and matches upstream parameters, RoPE, and attention config."""
    import vllm.models.beam.nvidia.dflash2 as upstream_dflash2

    monkeypatch.setattr(upstream_dflash2, "Attention", _BlockAttention)
    tpu_layer, vc = build_layer(
        RELEASED, device="meta", layer_idx=4, prefix="layers.56"
    )
    with (
        set_current_vllm_config(vc),
        set_default_torch_dtype(BF16),
        torch.device("meta"),
    ):
        up_layer = upstream_dflash2.DFlash2BeamDecoderLayer(
            vc, RELEASED, 4, "layers.56"
        )

    def sig(mod):
        return {
            n: (p.shape, p.dtype, p.requires_grad) for n, p in mod.named_parameters()
        }

    assert sig(tpu_layer) == sig(up_layer)
    tpu_attn, up_attn = tpu_layer.self_attn, up_layer.self_attn
    assert (
        tpu_attn.attn.layer_name
        == up_attn.attn.layer_name
        == "layers.56.self_attn.attn"
    )
    assert tpu_attn.rotary_emb.cos_sin_cache.shape[0] == 256
    assert (
        tpu_attn.rotary_emb.cos_sin_cache.dtype
        == up_attn.rotary_emb.cos_sin_cache.dtype
    )
    for attr in ("base", "is_neox_style", "rotary_dim", "head_size"):
        assert getattr(tpu_attn.rotary_emb, attr) == getattr(up_attn.rotary_emb, attr)
    for attr in ("scale", "num_heads", "num_kv_heads", "per_layer_sliding_window"):
        assert getattr(tpu_attn.attn, attr) == getattr(up_attn.attn, attr)


@pytest.mark.tpu_test
@torch.no_grad()
def test_decoder_layer_on_tpu_matches_cpu(small_layer):
    """Compiled on TPU, the decoder layer matches CPU within BF16 layer tolerance."""
    layer, _, _, args = small_layer
    expected = layer(*args)
    compiled = torch.compile(
        layer.to("tpu"), backend="tpu", fullgraph=True, dynamic=False
    )
    for value, ref in zip(
        compiled(*(a.to("tpu") for a in args)), expected, strict=True
    ):
        val_cpu = value.cpu()
        assert val_cpu.shape == ref.shape and val_cpu.dtype == ref.dtype
        error = (val_cpu.float() - ref.float()).norm() / ref.float().norm()
        # conv_residual_norm's residual is bit-exact; its norm and RoPE can
        # differ by 1 ULP in BF16, and BF16 linears/softmax accumulate rounding.
        assert error.item() <= 2e-2
