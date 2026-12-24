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
"""Tests of the TPU Beam DFlash2 drafter decoder layer and model."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import parallel_state
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)
from vllm.model_executor.model_loader.utils import configure_quant_config
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig

import vllm_torchtpu.models.beam.dflash2 as dflash2
from tests.models.beam.test_beam import BF16, FP8_QUANTIZATION_CONFIG, FP32, _randn
from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
    VllmCompressedTensorsConfig,
)
from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8Config
from vllm_torchtpu.models.beam import ops
from vllm_torchtpu.models.beam.dflash2 import (
    DFlash2BeamDecoderLayer,
    DFlash2BeamForCausalLM,
    conv_residual_norm,
)
from vllm_torchtpu.spec_decode.dflash2_layers import grouped_conv

NUM_SPEC_TOKENS = 3
BLOCK_SIZE = 1 + NUM_SPEC_TOKENS
TARGET_LAYERS = 52


def _cfg(**overrides):
    layers = overrides.get("num_hidden_layers", 2)
    vocab = overrides.get("vocab_size", 100)
    dflash = dict(
        block_size=16,
        mask_token_id=vocab - 1,
        final_logit_softcapping=30.0,
        target_layer_ids=[1, 3],
        selector_rank=8,
        selector_top_k=3,
        conv_kernel_size=2,
        conv_group_size=16,
    )
    if "dflash_config" in overrides:
        dflash = overrides.pop("dflash_config")
    base = dict(
        vocab_size=vocab,
        hidden_size=64, intermediate_size=128, num_hidden_layers=layers,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        max_position_embeddings=1048576, rms_norm_eps=1e-6,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        is_causal=False, layer_types=["sliding_attention"] * layers,
        sliding_window=64, dflash_config=dflash,
    )  # fmt: skip
    return SimpleNamespace(**(base | overrides))


SMALL = _cfg()
RELEASED = _cfg(
    vocab_size=151936,
    hidden_size=5120, intermediate_size=17408, num_hidden_layers=5,
    num_attention_heads=40, num_key_value_heads=8, head_dim=128, sliding_window=4096,
    dflash_config=dict(
        block_size=16, mask_token_id=151935, final_logit_softcapping=30.0,
        target_layer_ids=[4, 16, 28, 40, 46], selector_rank=256, selector_top_k=16,
        conv_kernel_size=2, conv_group_size=16,
    ),
)  # fmt: skip


class _RecordingImpl:
    def __init__(self):
        self.calls = []
        self.has_kv_update_only_kernel = False

    def forward(self, **kwargs):
        self.calls.append(kwargs)


class _BlockAttention(nn.Module):
    """Non-causal block-diagonal attention stub."""

    def __init__(self, num_heads, head_size, scale, *, num_kv_heads, prefix, **kw):
        super().__init__()
        self.layer_name, self.scale = prefix, scale
        self.num_heads, self.num_kv_heads = num_heads, num_kv_heads
        self.head_size = head_size
        self.per_layer_sliding_window = kw.get("per_layer_sliding_window")
        self.quant_config = kw.get("quant_config")
        self.kv_cache = torch.zeros(1)
        self.impl = _RecordingImpl()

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


def _param_sig(mod):
    return {n: (p.shape, p.dtype, p.requires_grad) for n, p in mod.named_parameters()}


def _init_weights(module, gen, *, dummy=False):
    with torch.no_grad():
        for name, param in module.named_parameters():
            if dummy:
                param.zero_()
            else:
                scale = (
                    0.1
                    if param.ndim == 1 or "base_kernel" in name
                    else param.shape[-1] ** -0.5
                )
                param.copy_(
                    _randn(gen, *param.shape, scale=scale)
                    + (1.0 if param.ndim == 1 else 0.0)
                )


def _setup_builder(monkeypatch, request):
    import vllm.model_executor.layers.rotary_embedding as rope_mod

    monkeypatch.setattr(rope_mod, "_ROPE_DICT", {})
    monkeypatch.setattr(current_platform, "device_name", "cpu")
    monkeypatch.setattr(current_platform, "device_type", "cpu")
    request.getfixturevalue("dist_ctx")
    monkeypatch.setattr(dflash2, "Attention", _BlockAttention)

    def make(hf_config, *, device="cpu", quant_config=None, ctor):
        vc = VllmConfig(device_config=DeviceConfig(device="cpu"))
        vc.model_config = SimpleNamespace(
            dtype=BF16,
            head_dtype=None,
            max_model_len=256,
            get_total_num_hidden_layers=lambda: TARGET_LAYERS,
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
            return ctor(vc), vc

    return make


@pytest.fixture
def build_layer(monkeypatch, request):
    make = _setup_builder(monkeypatch, request)

    def build(hf_config, *, device="cpu", quant_config=None, layer_idx=0, prefix=None):
        return make(
            hf_config,
            device=device,
            quant_config=quant_config,
            ctor=lambda vc: DFlash2BeamDecoderLayer(
                vc, hf_config, layer_idx, prefix or f"layers.{layer_idx}"
            ),
        )

    return build


@pytest.fixture
def build_drafter(monkeypatch, request):
    make = _setup_builder(monkeypatch, request)

    def build(hf_config, *, device="cpu", quant_config=None):
        return make(
            hf_config,
            device=device,
            quant_config=quant_config,
            ctor=lambda vc: DFlash2BeamForCausalLM(vllm_config=vc),
        )

    return build


@pytest.fixture
def small_layer(build_layer):
    layer, vc = build_layer(SMALL)
    gen = torch.Generator().manual_seed(0)
    _init_weights(layer, gen)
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


def _upstream_meta(vc, monkeypatch, cls_name, *args, **kwargs):
    import vllm.models.beam.nvidia.dflash2 as upstream_dflash2

    monkeypatch.setattr(upstream_dflash2, "Attention", _BlockAttention)
    with (
        set_current_vllm_config(vc),
        set_default_torch_dtype(BF16),
        torch.device("meta"),
    ):
        return getattr(upstream_dflash2, cls_name)(*args, **kwargs)


def test_decoder_layer_matches_upstream_on_meta(build_layer, monkeypatch):
    """Imports on CPU and matches upstream parameters, RoPE, and attention config."""
    tpu_layer, vc = build_layer(
        RELEASED, device="meta", layer_idx=4, prefix="layers.56"
    )
    up_layer = _upstream_meta(
        vc, monkeypatch, "DFlash2BeamDecoderLayer", vc, RELEASED, 4, "layers.56"
    )

    assert _param_sig(tpu_layer) == _param_sig(up_layer)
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


def _derive_checkpoint_shapes(up_model, config) -> dict[str, tuple[int, ...]]:
    """Inverts ``hf_to_vllm_mapper`` over upstream params (skipping embed_tokens)."""
    stacked = up_model.model.hf_to_vllm_mapper.orig_to_new_stacked
    q_size = config.num_attention_heads * config.head_dim
    kv_size = config.num_key_value_heads * config.head_dim
    shapes: dict[str, tuple[int, ...]] = {}
    for name, param in up_model.model.named_parameters():
        if name == "embed_tokens.weight":
            continue
        for orig, (new, shard) in stacked.items():
            if name.endswith(f"{new}.weight"):
                rows = (
                    (q_size if shard == "q" else kv_size)
                    if new == ".qkv_proj"
                    else param.shape[0] // 2
                )
                shapes[f"{name[: -len(f'{new}.weight')]}{orig}.weight"] = (
                    rows,
                    param.shape[1],
                )
        if not any(name.endswith(f"{new}.weight") for new, _ in stacked.values()):
            shapes[name] = tuple(param.shape)
    return shapes


def test_drafter_matches_upstream_and_loads_on_meta(build_drafter, monkeypatch):
    """Full-size meta drafter matches upstream params/mapper and loads all weights."""
    tpu_model, vc = build_drafter(RELEASED, device="meta")
    up_model = _upstream_meta(vc, monkeypatch, "DFlash2BeamForCausalLM", vllm_config=vc)

    assert _param_sig(tpu_model) == _param_sig(up_model)
    # 6 top-level + 5 * 12 per layer + 2 aliased (embed_tokens, lm_head) = 68.
    assert len(dict(tpu_model.named_parameters())) == 68
    assert tpu_model.model.hf_to_vllm_mapper == up_model.model.hf_to_vllm_mapper
    assert tpu_model.has_own_embed_tokens is False
    assert tpu_model.has_own_lm_head is False
    assert tpu_model.speculator_config_class is DFlash2SpeculatorConfig
    assert not hasattr(tpu_model, "precompute_and_store_context_kv")
    assert not getattr(tpu_model, "owns_context_kv", False)

    shapes = _derive_checkpoint_shapes(up_model, RELEASED)
    # 6 top-level + 5 * 15 unstacked per layer (q/k/v + gate/up split) = 81.
    assert len(shapes) == 81
    loaded = tpu_model.load_weights(
        (name, torch.zeros(shape, dtype=BF16, device="meta"))
        for name, shape in shapes.items()
    )
    assert loaded == {name for name, _ in tpu_model.named_parameters()}
    assert tpu_model.get_draft_kv_cache_layer_names() == [
        f"model.layers.{layer}.self_attn.attn" for layer in range(52, 57)
    ]
    assert tpu_model.get_draft_attn_causal() == [False] * 5


def test_drafter_stays_unquantized_and_leaves_fp8_config_untouched(
    build_drafter, monkeypatch
):
    """Shared FP8 target quant_config is never mutated; draft stays BF16."""
    quant_config = VllmCompressedTensorsConfig.from_config(FP8_QUANTIZATION_CONFIG)
    model, vc = build_drafter(SMALL, quant_config=quant_config)
    for cls in (VllmCompressedTensorsConfig, VllmFp8Config):
        monkeypatch.setattr(cls, "vllm_config", vc, raising=False)
    mapper_calls = []
    monkeypatch.setattr(quant_config, "apply_vllm_mapper", mapper_calls.append)
    packed_before = quant_config.packed_modules_mapping

    configure_quant_config(quant_config, DFlash2BeamForCausalLM)

    assert mapper_calls == []
    assert quant_config.packed_modules_mapping is packed_before
    linears = [m for m in model.modules() if isinstance(m, LinearBase)]
    assert linears
    for linear in linears:
        assert type(linear.quant_method) is UnquantizedLinearMethod, linear.prefix
    for mod in (model.model.embed_tokens, model.lm_head):
        assert type(mod.quant_method) is UnquantizedEmbeddingMethod
    assert {p.dtype for p in model.parameters()} == {BF16}


def _loaded_small_drafter(build_drafter, *, dummy=False):
    model, vc = build_drafter(SMALL)
    gen = torch.Generator().manual_seed(0)
    _init_weights(model, gen, dummy=dummy)
    model.process_weights_after_loading()
    return model, vc, gen


def _assert_context_weights_unaliased(model):
    kv_w = model.model._context_kv_weight
    kn_w = model.model._context_k_norm_weight
    assert kv_w.is_contiguous() and kn_w.is_contiguous()
    source_ptrs = {
        p.untyped_storage().data_ptr()
        for layer in model.model.layers
        for p in (layer.self_attn.qkv_proj.weight, layer.self_attn.k_norm.weight)
    }
    assert kv_w.untyped_storage().data_ptr() not in source_ptrs
    assert kn_w.untyped_storage().data_ptr() not in source_ptrs


def _hook_inputs(gen):
    tokens = 5
    width = SMALL.hidden_size * len(SMALL.dflash_config["target_layer_ids"])
    positions = torch.tensor([3, 4, 5, 40, 41], dtype=torch.int32)
    return _randn(gen, tokens, width), positions


def _ref_candidates(model, hidden, cap, top_k):
    raw = F.linear(hidden.to(BF16), model.lm_head.weight.to(BF16))
    raw[:, SMALL.vocab_size :] = -torch.inf
    vals, ids = raw.topk(top_k + 1, dim=-1)
    assert torch.all(vals[:, :-1] > vals[:, 1:])
    vals, ids = vals[:, :top_k], ids[:, :top_k]
    return ids.to(torch.int64), torch.tanh(vals.float() / cap) * cap, vals.float()


@pytest.mark.parametrize(
    ("tp_size", "compiled", "kv_update_only"),
    [(1, False, False), (1, True, False), (1, True, True), (2, False, False)],
    ids=["tp1-eager", "tp1-compiled", "tp1-kv-only-compiled", "tp2-eager"],
)
@torch.no_grad()
def test_context_kv_hook_writes_every_layer(
    build_drafter, monkeypatch, tp_size, compiled, kv_update_only
):
    """Hook runs fc -> hidden_norm -> matmul -> context_kv and writes each layer."""
    monkeypatch.setattr(
        parallel_state, "_TP", SimpleNamespace(rank_in_group=0, world_size=tp_size)
    )
    # Also checks dummy-weight process_weights_after_loading avoids aliasing.
    dummy_model, _, _ = _loaded_small_drafter(build_drafter, dummy=True)
    _assert_context_weights_unaliased(dummy_model)
    model, _, gen = _loaded_small_drafter(build_drafter)
    _assert_context_weights_unaliased(model)
    for layer in model.model.layers:
        layer.self_attn.attn.impl.has_kv_update_only_kernel = kv_update_only
    target_hidden, positions = _hook_inputs(gen)
    tokens, width = target_hidden.shape
    kv_heads_local = SMALL.num_key_value_heads // tp_size
    assert model.model._context_kv_weight.shape == (
        SMALL.hidden_size,
        SMALL.num_hidden_layers * 2 * kv_heads_local * SMALL.head_dim,
    )
    metadata = tuple(object() for _ in range(SMALL.num_hidden_layers))
    fn = model.tpu_precompute_and_store_context_kv
    if compiled:
        torch._dynamo.reset()
        fn = torch.compile(fn, backend="eager", fullgraph=True, dynamic=False)
    out = fn(target_hidden, positions, metadata)

    normed = ops.beam_rms_norm(
        F.linear(target_hidden, model.model.fc.weight),
        model.model.hidden_norm.weight,
        model.model.hidden_norm.variance_epsilon,
    )
    torch.testing.assert_close(out, normed, rtol=0, atol=0)
    # ops.context_kv is pinned separately in test_beam_dflash2_ops.py.
    expected_kv = torch.cat(
        [
            layer.self_attn.qkv_proj.weight[layer.self_attn.q_size :]
            for layer in model.model.layers
        ]
    )
    kv = F.linear(normed, expected_kv).view(
        tokens, SMALL.num_hidden_layers, 2, kv_heads_local, SMALL.head_dim
    )
    k_norm = torch.stack(
        [layer.self_attn.k_norm.weight for layer in model.model.layers]
    )
    keys, values = ops.context_kv(
        kv,
        k_norm,
        eps=model.model.layers[0].self_attn.k_norm.variance_epsilon,
        positions=positions,
        rotary_emb=model.model.layers[0].self_attn.rotary_emb,
    )
    q_heads_local = SMALL.num_attention_heads // tp_size
    for i, layer in enumerate(model.model.layers):
        attn = layer.self_attn.attn
        (call,) = attn.impl.calls
        assert call["layer"] is attn and call["kv_cache"] is attn.kv_cache
        assert call["attn_metadata"] is metadata[i]
        assert call["kv_update_only"] is kv_update_only
        assert torch.equal(
            call["query"],
            torch.zeros(tokens, q_heads_local, SMALL.head_dim, dtype=BF16),
        )
        torch.testing.assert_close(call["key"], keys[i], rtol=0, atol=0)
        torch.testing.assert_close(call["value"], values[i], rtol=0, atol=0)

    if tp_size == 2:
        vocab_local = model.lm_head.num_embeddings_per_partition
        assert vocab_local < SMALL.vocab_size
        # At TP=2, shard=64, the final packed gather + FP32 top-k dominates.
        assert model.candidate_head_hbm_bytes(4, 2) == (
            4 * 2 * vocab_local * 4 * torch.int32.itemsize
        )
    else:
        with pytest.raises(ValueError, match=f"expects {width} concatenated target"):
            model.combine_hidden_states(target_hidden[:, : SMALL.hidden_size])


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("input_embedding_scale", 2.0),
        ("input_embedding_scale", 0.0),
        ("attention_value_scale", 0.5),
        ("attention_value_scale", True),
        ("output_multiplier", 0.5),
        ("output_multiplier", float("nan")),
        ("selector_top_k", 129),
    ],
)
def test_drafter_rejects_unsupported_dflash_config(build_drafter, key, value):
    cfg = _cfg(dflash_config={**SMALL.dflash_config, key: value})
    with pytest.raises(NotImplementedError, match=key):
        build_drafter(cfg)


@pytest.mark.parametrize("scale_value", [None, 1.0])
def test_drafter_allows_default_amd_scales(build_drafter, scale_value):
    dflash = {
        **SMALL.dflash_config,
        "input_embedding_scale": scale_value,
        "attention_value_scale": scale_value,
        "output_multiplier": scale_value,
    }
    build_drafter(_cfg(dflash_config=dflash))


@pytest.mark.parametrize(
    ("tp_size", "shard_vocab", "head_bytes", "expected_per_draft"),
    [
        (8, 128, 2, 8 * 128 * 16),  # gather + final FP32 top-k dominates
        (1, 512, 2, 512 * 12),  # full-shard top-k branch (<= 4096)
        (1, 4205, 2, 4096 * 12),  # stage-2 top-k dominates just past 4096
        (8, 18992, 2, (18992 + 19008) * 2),  # unaligned pad copy dominates
        (1, 151936, 2, 2 * 151936 * 2),  # mask copy dominates (4 B/logit)
        (1, 151936, 4, 2 * 151936 * 4),  # FP32 head (8 B/logit)
    ],
)
def test_candidate_head_hbm_bytes_branches(
    build_drafter, monkeypatch, tp_size, shard_vocab, head_bytes, expected_per_draft
):
    model, _ = build_drafter(SMALL, device="meta")
    monkeypatch.setattr(model.lm_head, "tp_size", tp_size)
    monkeypatch.setattr(model.lm_head, "num_embeddings_per_partition", shard_vocab)
    assert model.candidate_head_hbm_bytes(4, head_bytes) == 4 * expected_per_draft


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@torch.no_grad()
def test_compute_candidates_two_stage_and_tp_gather(
    build_drafter, monkeypatch, compiled
):
    """Two-stage _extract_candidates handles tail padding, masking, and TP merge."""
    vocab = 16897  # padded to 16960 -> shard=4240 at TP=4 (4240 % 32 == 16 != 0)
    cfg = _cfg(
        vocab_size=vocab,
        num_attention_heads=8,
        num_key_value_heads=4,
        dflash_config={**SMALL.dflash_config, "mask_token_id": vocab - 1},
    )
    monkeypatch.setattr(
        parallel_state, "_TP", SimpleNamespace(rank_in_group=3, world_size=4)
    )
    model, vc = build_drafter(cfg)
    gen = torch.Generator().manual_seed(0)
    _init_weights(model, gen)
    hidden = _randn(gen, 3, SMALL.hidden_size) * 12.0
    assert isinstance(model.lm_head.org_vocab_start_index, torch.Tensor)
    assert model.lm_head.num_embeddings_per_partition == 4240
    num_pad = int(model.lm_head.num_org_vocab_padding.item())
    assert num_pad == 63
    # Make a padding row dominate hidden[0] so unmasked padding fails loudly.
    model.lm_head.weight[-1].copy_(hidden[0] * 100.0)

    shard_logits = F.linear(hidden, model.lm_head.weight)
    start = int(model.lm_head.org_vocab_start_index.item())
    shard_logits[:, -num_pad:] = -torch.inf
    peer_val = float(shard_logits.max().item()) + 1.0
    peer_id = 7

    def fake_all_gather(tensor, dim=-1):
        width = tensor.shape[-1] // 2
        low_vals = torch.full((tensor.shape[0], width), -50.0, dtype=torch.float32)
        low_ids = torch.arange(width, dtype=torch.int32).expand_as(low_vals)
        rank0_vals = low_vals.clone()
        rank0_vals[:, 0] = peer_val
        rank0_ids = low_ids.clone()
        rank0_ids[:, 0] = peer_id
        rank0 = torch.cat([rank0_vals.view(torch.int32), rank0_ids], dim=-1)
        low = torch.cat([low_vals.view(torch.int32), low_ids], dim=-1)
        return torch.cat([rank0, low, low, tensor], dim=dim)

    monkeypatch.setattr(dflash2, "tensor_model_parallel_all_gather", fake_all_gather)
    cand_fn = model.compute_candidates
    if compiled:
        torch._dynamo.reset()
        cand_fn = torch.compile(cand_fn, backend="eager", fullgraph=True, dynamic=False)
    with set_current_vllm_config(vc):
        ids, values = cand_fn(hidden)

    top_k = model.model.candidate_selector.top_k
    cap = float(cfg.dflash_config["final_logit_softcapping"])
    vals_ref, ids_ref = shard_logits.topk(top_k - 1, dim=-1)
    ids_ref = torch.cat(
        [torch.full((hidden.shape[0], 1), peer_id, dtype=torch.int64), ids_ref + start],
        dim=-1,
    )
    vals_ref = torch.cat(
        [torch.full((hidden.shape[0], 1), peer_val, dtype=FP32), vals_ref.float()],
        dim=-1,
    )
    vals_ref = torch.tanh(vals_ref / cap) * cap
    assert torch.equal(ids, ids_ref)
    torch.testing.assert_close(values, vals_ref, rtol=1e-5, atol=1e-5)
    assert ids.dtype == torch.int64 and values.dtype == FP32


@pytest.mark.parametrize("case", ["added-vocab", "larger-head"])
def test_compute_candidates_rejects_extra_head_rows(build_drafter, monkeypatch, case):
    model, vc = build_drafter(SMALL, device="meta")
    if case == "added-vocab":
        si = model.lm_head.shard_indices
        monkeypatch.setattr(
            model.lm_head,
            "shard_indices",
            replace(
                si,
                added_vocab_end_index=si.added_vocab_start_index + 4,
                padded_added_vocab_end_index=si.padded_added_vocab_start_index + 4,
            ),
        )
        match = "added vocabulary"
    else:
        monkeypatch.setattr(
            model.lm_head, "org_vocab_size", model.logits_processor.org_vocab_size + 8
        )
        match = "org_vocab_size"
    with set_current_vllm_config(vc), pytest.raises(NotImplementedError, match=match):
        model.compute_candidates(torch.empty((2, SMALL.hidden_size), device="meta"))


@torch.no_grad()
def test_compute_candidates_keeps_unpadded_replicated_vocab(build_drafter):
    """Unpadded replicated lm_head keeps tail vocab tokens despite stale padding."""
    model, vc = build_drafter(SMALL)
    assert model.lm_head.tp_size == 1
    assert model.lm_head.num_org_vocab_padding.item() == 28  # 128 - 100
    gen = torch.Generator().manual_seed(0)
    _init_weights(model, gen)
    # Mirror populate_draft_lm_head_from_target: unpadded weight, stale padding buf.
    model.lm_head.weight = nn.Parameter(
        model.lm_head.weight[: SMALL.vocab_size].detach().clone(), requires_grad=False
    )
    hidden = _randn(gen, 2, SMALL.hidden_size)
    tail_id = SMALL.vocab_size - 1
    model.lm_head.weight[tail_id].copy_(hidden[0] * 100.0)
    with set_current_vllm_config(vc):
        ids, _ = model.compute_candidates(hidden)
    assert ids[0, 0].item() == tail_id


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@torch.no_grad()
def test_drafter_contract_and_forward_trace(build_drafter, compiled):
    """Checks forward vs hand composition, embeds, compiled top-k softcap."""
    model, vc, gen = _loaded_small_drafter(build_drafter)
    tokens = 2 * BLOCK_SIZE
    input_ids = torch.randint(SMALL.vocab_size, (tokens,), generator=gen)
    positions = torch.arange(tokens, dtype=torch.int32)
    fn = model.forward
    if compiled:
        torch._dynamo.reset()
        fn = torch.compile(fn, backend="eager", fullgraph=True, dynamic=False)
    hidden = fn(input_ids, positions)
    assert hidden.shape == (tokens, SMALL.hidden_size) and hidden.dtype == BF16

    embeds = model.embed_input_ids(input_ids)
    torch.testing.assert_close(
        model(None, positions, inputs_embeds=embeds), hidden, rtol=0, atol=0
    )
    layers = model.model.layers
    ref_h = ops.beam_rms_norm(
        embeds,
        layers[0].input_layernorm.weight,
        layers[0].input_layernorm.variance_epsilon,
    )
    ref_r = embeds
    next_ws = [layer.input_layernorm.weight for layer in layers[1:]] + [
        model.model.norm.weight
    ]
    for layer, next_w in zip(layers, next_ws, strict=True):
        ref_h, ref_r = layer(positions, ref_h, ref_r, next_w)
    torch.testing.assert_close(hidden, ref_h, rtol=0, atol=0)

    # Scale so raw top logits exceed soft_cap=30 without saturating to 30.0.
    scaled_hidden = hidden * 12.0
    cap = float(SMALL.dflash_config["final_logit_softcapping"])
    top_k = model.model.candidate_selector.top_k
    assert top_k == SMALL.dflash_config["selector_top_k"]
    cand_fn = model.compute_candidates
    if compiled:
        torch._dynamo.reset()
        cand_fn = torch.compile(cand_fn, backend="eager", fullgraph=True, dynamic=False)
    with set_current_vllm_config(vc):
        ids, values = cand_fn(scaled_hidden)
        full_logits = model.compute_logits(scaled_hidden[:1])
    assert full_logits is not None and full_logits.shape == (1, SMALL.vocab_size)
    exp_raw = F.linear(scaled_hidden[:1], model.lm_head.weight)[:, : SMALL.vocab_size]
    torch.testing.assert_close(
        full_logits, torch.tanh(exp_raw / cap) * cap, rtol=0, atol=0
    )
    exp_ids, exp_vals, raw_top_vals = _ref_candidates(model, scaled_hidden, cap, top_k)
    assert raw_top_vals.abs().max().item() > cap and values.abs().max().item() < cap
    assert ids.shape == (tokens, top_k) and ids.dtype == torch.int64
    assert values.shape == (tokens, top_k) and values.dtype == FP32
    assert torch.all(values[:, :-1] >= values[:, 1:])
    torch.testing.assert_close(values, exp_vals, rtol=1e-5, atol=1e-5)
    assert torch.equal(ids, exp_ids)


@pytest.mark.tpu_test
@torch.no_grad()
def test_drafter_forward_and_context_hook_on_tpu_matches_cpu(build_drafter):
    """Compiled on TPU, drafter forward and context hook match CPU within tol."""
    model, _, gen = _loaded_small_drafter(build_drafter)
    tokens = 2 * BLOCK_SIZE
    input_ids = torch.randint(SMALL.vocab_size, (tokens,), generator=gen)
    positions = torch.arange(tokens, dtype=torch.int32)
    exp_hidden = model(input_ids, positions)

    target_hidden, ctx_positions = _hook_inputs(gen)
    ctx_tokens = target_hidden.shape[0]
    cpu_md = tuple(object() for _ in range(SMALL.num_hidden_layers))
    exp_normed = model.tpu_precompute_and_store_context_kv(
        target_hidden, ctx_positions, cpu_md
    )
    exp_kvs = [
        (layer.self_attn.attn.impl.calls[-1]["key"],
         layer.self_attn.attn.impl.calls[-1]["value"])
        for layer in model.model.layers
    ]  # fmt: skip

    model = model.to("tpu")
    model.process_weights_after_loading()
    _assert_context_weights_unaliased(model)
    for layer in model.model.layers:
        layer.self_attn.attn.impl.calls.clear()

    torch._dynamo.reset()
    fwd_tpu = torch.compile(model.forward, backend="tpu", fullgraph=True, dynamic=False)
    act_hidden = fwd_tpu(input_ids.to("tpu"), positions.to("tpu")).cpu()
    # BF16 linears, softmax, and RoPE accumulate small rounding diffs vs CPU.
    err = (act_hidden.float() - exp_hidden.float()).norm() / exp_hidden.float().norm()
    assert err.item() <= 2e-2

    tpu_md = tuple(object() for _ in range(SMALL.num_hidden_layers))
    torch._dynamo.reset()
    ctx_tpu = torch.compile(
        model.tpu_precompute_and_store_context_kv,
        backend="tpu",
        fullgraph=True,
        dynamic=False,
    )
    act_normed = ctx_tpu(target_hidden.to("tpu"), ctx_positions.to("tpu"), tpu_md).cpu()
    norm_err = (
        act_normed.float() - exp_normed.float()
    ).norm() / exp_normed.float().norm()
    assert norm_err.item() <= 5e-4
    for i, (layer, (exp_k, exp_v)) in enumerate(
        zip(model.model.layers, exp_kvs, strict=True)
    ):
        (call,) = layer.self_attn.attn.impl.calls
        assert call["attn_metadata"] is tpu_md[i]
        assert torch.equal(
            call["query"].cpu(),
            torch.zeros(
                ctx_tokens, SMALL.num_attention_heads, SMALL.head_dim, dtype=BF16
            ),
        )
        act_k, act_v = call["key"].cpu(), call["value"].cpu()
        # TPU RoPE can leave 1-ULP BF16 diffs; GEMM rounding keeps K and V <= 5e-4.
        k_err = (act_k.float() - exp_k.float()).norm() / exp_k.float().norm()
        v_err = (act_v.float() - exp_v.float()).norm() / exp_v.float().norm()
        assert k_err.item() <= 5e-4 and v_err.item() <= 5e-4
