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
"""CPU unit tests for the TPU Ergo model (`src/vllm_torchtpu/models/ergo/`).

Covers registration, the config checks, checkpoint loading, routing, the
loaded routed experts and a two-layer forward pass.
"""

import hashlib
import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.config import (
    CompilationMode,
    DeviceConfig,
    ModelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.model_loader.weight_utils import finalize_model_weights
from vllm.model_executor.models import ModelRegistry
from vllm.model_executor.models.config import MODELS_CONFIG_MAP
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype

import vllm_torchtpu.models.ergo.model as ergo_model
from tests.models.ergo import ergo_test_utils as U
from vllm_torchtpu.layers.adapter import moe_routing
from vllm_torchtpu.models import register_model_directories
from vllm_torchtpu.models.ergo import ops
from vllm_torchtpu.models.ergo.config import TPUErgoConfig
from vllm_torchtpu.models.ergo.hf_config import ErgoConfig
from vllm_torchtpu.models.ergo.quantization import ErgoMxfp8Config
from vllm_torchtpu.models.vllm import register_models

BF16, FP32, FP8 = U.BF16, U.FP32, U.FP8


_SAFETENSORS_DTYPES = {FP32: "F32", BF16: "BF16", FP8: "F8_E4M3", torch.uint8: "U8"}


def test_checkpoint_tensors_match_released_headers():
    """`_checkpoint_tensors` names exactly the released checkpoint's tensors,
    with their dtypes and shapes.

    The digest is sha256 of the sorted "name|dtype|shape" lines read from the
    safetensors headers of Amazon-FMR/Ergo-mxfp8 (revision b6194d88).
    """
    lines = sorted(
        f"{name}|{_SAFETENSORS_DTYPES[dtype]}|{','.join(map(str, shape))}"
        for name, shape, dtype in U.checkpoint_tensors(U.hf_config())
    )
    assert len(lines) == 1275
    digest = hashlib.sha256("\n".join(lines).encode()).hexdigest()
    assert digest == "2760fae717d473eccfdf27c771f70dc24f6876078cac9543eb1f1cf412e6433a"


def test_ergo_resolves_to_this_package():
    register_models()
    register_model_directories()
    model_cls = ModelRegistry.models["ErgoForCausalLM"].load_model_cls()
    assert model_cls is ergo_model.ErgoForCausalLM
    assert MODELS_CONFIG_MAP["ErgoForCausalLM"] is TPUErgoConfig


def test_released_config_parses_as_mxfp8_ergo(tmp_path):
    """vLLM reads the released config.json as an ErgoConfig with the TPU MXFP8
    quant method and an FP32 head."""
    register_models()
    (tmp_path / "config.json").write_text(json.dumps(U.RELEASED_CONFIG))
    model_config = ModelConfig(model=str(tmp_path), skip_tokenizer_init=True)
    assert isinstance(model_config.hf_config, ErgoConfig)
    assert model_config.architecture == "ErgoForCausalLM"
    assert model_config.quantization == "mxfp8"
    assert model_config.dtype == U.BF16
    assert model_config.head_dtype == U.FP32
    # No model-wide window: the local layers set theirs.
    assert model_config.get_sliding_window() is None


UNSUPPORTED_FLAGS = ("TPU_MOE_SEQUENCE_PARALLEL", "VLLM_TPU_BLOCK_MAJOR_KV")


@pytest.fixture
def clean_check_flags(monkeypatch):
    for name in UNSUPPORTED_FLAGS:
        monkeypatch.delenv(name, raising=False)


_PARALLEL_DEFAULTS = dict(
    tensor_parallel_size=16,
    enable_expert_parallel=True,
    expert_placement_strategy="linear",
    data_parallel_size=1,
    pipeline_parallel_size=1,
    prefill_context_parallel_size=1,
    decode_context_parallel_size=1,
    enable_eplb=False,
)


def _config_for_checks(
    dtype=BF16,
    quantization="mxfp8",
    speculative_config=None,
    lora_config=None,
    **overrides,
):
    """A VllmConfig stand-in for the served layout (TP16 + EP).

    `overrides` set parallel_config fields, or else ErgoConfig fields.
    """
    parallel = {
        key: overrides.pop(key, value) for key, value in _PARALLEL_DEFAULTS.items()
    }
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=U.hf_config(**overrides), dtype=dtype, quantization=quantization
        ),
        parallel_config=SimpleNamespace(**parallel),
        speculative_config=speculative_config,
        lora_config=lora_config,
    )


def test_config_accepts_served_layouts(clean_check_flags):
    TPUErgoConfig.verify_and_update_config(_config_for_checks())
    TPUErgoConfig.verify_and_update_config(
        _config_for_checks(tensor_parallel_size=1, enable_expert_parallel=False)
    )


REJECTED_CONFIGS = {  # id: (overrides, error match)
    "dtype": ({"dtype": torch.float16}, "--dtype bfloat16"),
    "bf16_experts": ({"quantization": None}, "MXFP8 checkpoint"),
    "spec": ({"speculative_config": object()}, "--speculative-config"),
    "lora": ({"lora_config": object()}, "--enable-lora"),
    "pp": ({"pipeline_parallel_size": 2}, "--pipeline-parallel-size 1"),
    "pcp": ({"prefill_context_parallel_size": 2}, "context parallelism"),
    "dcp": ({"decode_context_parallel_size": 2}, "context parallelism"),
    "dp": ({"data_parallel_size": 2}, "--data-parallel-size 1"),
    "eplb": ({"enable_eplb": True}, "--enable-eplb"),
    "tp_experts": ({"enable_expert_parallel": False}, "--enable-expert-parallel"),
    "placement": ({"expert_placement_strategy": "round_robin"}, "linear expert"),
    "ep_size": ({"tensor_parallel_size": 3}, "divide num_experts"),
    "kv_heads": ({"num_key_value_heads": 6}, "KV heads"),
    "no_post_norm": ({"moe_expert_output_rms_norm": False}, "output_rms_norm"),
    "routing": ({"moe_routing_method": "softmax_topk"}, "sigmoid_topk"),
    "latent": ({"moe_latent_size": 1024}, "latent MoE"),
    "tied": ({"tie_word_embeddings": True}, "untied"),
}


@pytest.mark.parametrize(
    "overrides,match", REJECTED_CONFIGS.values(), ids=REJECTED_CONFIGS.keys()
)
def test_config_rejects_unsupported(clean_check_flags, overrides, match):
    with pytest.raises(NotImplementedError, match=match):
        TPUErgoConfig.verify_and_update_config(_config_for_checks(**overrides))


@pytest.mark.parametrize("flag", UNSUPPORTED_FLAGS)
def test_config_rejects_unsupported_flag(clean_check_flags, monkeypatch, flag):
    monkeypatch.setenv(flag, "1")
    with pytest.raises(NotImplementedError, match=f"unset {flag}"):
        TPUErgoConfig.verify_and_update_config(_config_for_checks())


def test_layer_kinds_follow_config():
    """48 local + 16 global layers; layer 0 dense, the rest MoE."""
    config = U.hf_config()
    local = [config.is_local_layer(i) for i in range(64)]
    assert sum(local) == 48
    assert [i for i in range(64) if not local[i]] == list(range(3, 64, 4))
    assert [config.is_moe_layer(i) for i in range(3)] == [False, True, True]


class _SequenceAttention(nn.Module):
    """Causal GQA over one sequence, with vLLM's window semantics (a key is
    visible while `q - k < window`)."""

    def __init__(
        self, num_heads, head_size, scale, num_kv_heads, per_layer_sliding_window,
        **unused_kwargs,
    ) -> None:  # fmt: skip
        super().__init__()
        self.num_heads, self.head_size, self.scale = num_heads, head_size, scale
        self.num_kv_heads = num_kv_heads
        self.window = per_layer_sliding_window

    def forward(self, q, k, v):
        tokens = q.shape[0]
        q = q.float().view(tokens, self.num_heads, self.head_size)
        group = self.num_heads // self.num_kv_heads
        k, v = (
            t.float()
            .view(tokens, self.num_kv_heads, self.head_size)
            .repeat_interleave(group, dim=1)
            for t in (k, v)
        )
        distance = torch.arange(tokens)[:, None] - torch.arange(tokens)[None, :]
        visible = distance >= 0
        if self.window is not None:
            visible &= distance < self.window
        scores = torch.einsum("qhd,khd->hqk", q, k) * self.scale
        probs = scores.masked_fill(~visible, float("-inf")).softmax(-1)
        out = torch.einsum("hqk,khd->qhd", probs, v)
        return out.reshape(tokens, -1).to(BF16)


@pytest.fixture
def build_ergo(monkeypatch, request):
    """Builds ErgoForCausalLM on the host at TP=1, or as EP rank `ep_rank` of
    `ep_size` (the experts only), and loads checkpoint tensors into it."""
    monkeypatch.setattr(current_platform, "device_name", "cpu")
    monkeypatch.setattr(current_platform, "device_type", "cpu")
    request.getfixturevalue("dist_ctx")
    # The attention backend needs a forward context; one causal sequence here.
    monkeypatch.setattr(ergo_model, "Attention", _SequenceAttention)

    def build(config, tensors, *, device="cpu", ep=None):
        vllm_config = VllmConfig(device_config=DeviceConfig(device="cpu"))
        vllm_config.model_config = SimpleNamespace(
            hf_config=config, max_model_len=4096, dtype=BF16, head_dtype=None
        )
        vllm_config.compilation_config.mode = CompilationMode.NONE
        vllm_config.quant_config = ErgoMxfp8Config()
        if ep is not None:
            rank, size = ep
            vllm_config.parallel_config.enable_expert_parallel = True
            monkeypatch.setattr(
                ergo_model,
                "get_ep_group",
                lambda: SimpleNamespace(rank_in_group=rank, world_size=size),
            )
        with (
            set_current_vllm_config(vllm_config),
            set_default_torch_dtype(BF16),
            torch.device(device),
        ):
            model = ergo_model.ErgoForCausalLM(vllm_config=vllm_config)
        with set_current_vllm_config(vllm_config):
            loaded = model.load_weights(iter(tensors))
            if device != "meta":
                # As vLLM's loader: quant methods first, then module hooks.
                for module in model.modules():
                    quant_method = getattr(module, "quant_method", None)
                    if quant_method is not None:
                        quant_method.process_weights_after_loading(module)
                finalize_model_weights(model)
        return model, loaded

    return build


def test_released_checkpoint_loads_into_every_parameter(build_ergo):
    """Every released tensor loads into the full-size meta model, filling it."""
    config = U.hf_config()
    tensors = (
        (name, torch.zeros(shape, dtype=dtype, device="meta"))
        for name, shape, dtype in U.checkpoint_tensors(config)
    )
    model, loaded = build_ergo(config, tensors, device="meta")
    assert loaded == {name for name, _ in model.named_parameters()}
    experts = model.model.layers[1].feed_forward.experts
    assert experts.up_proj.shape == (256, 4096, 8192)
    assert model.model.layers[1].feed_forward.gate.weight.shape == (8192, 256)
    assert model.model.embed_tokens.weight.dtype == FP32
    assert model.lm_head.weight.dtype == BF16


def _tiny_moe_case(build_ergo, ep=None):
    config = U.hf_config(**U.TINY_CONFIG)
    tensors = U.random_checkpoint(config)
    model, _ = build_ergo(config, tensors.items(), ep=ep)
    gen = torch.Generator().manual_seed(3)
    x = torch.randn(9, config.hidden_size, generator=gen).to(BF16)
    return config, tensors, model.model.layers[1].feed_forward, x


def test_router_selects_sigmoid_topk_with_bias(build_ergo):
    config, tensors, moe, x = _tiny_moe_case(build_ergo)
    prefix = "layers.1.feed_forward"
    logits = moe.gate(x)
    assert logits.dtype == FP32
    torch.testing.assert_close(
        logits.double(),
        x.double() @ tensors[f"{prefix}.gate_kernel"].double(),
        rtol=1e-5,
        atol=1e-5,
    )
    weights, ids = moe_routing.select_experts(
        x.float(),
        logits,
        topk=config.num_experts_per_tok,
        renormalize=True,
        scoring_fn="sigmoid",
        layer=moe.gate,
    )
    ref_ids, ref_weights = U.routing(config, tensors, prefix, x)
    assert torch.equal(ids.long().sort(-1).values, ref_ids.sort(-1).values)
    order = ids.long().argsort(-1)
    torch.testing.assert_close(
        weights.double().gather(-1, order),
        ref_weights.gather(-1, ref_ids.argsort(-1)),
        rtol=1e-6,
        atol=1e-6,
    )
    assert weights.dtype == FP32


def test_routed_experts_torch_twin_matches_reference(build_ergo):
    """`ErgoExperts` (loaded and laid out for gmm_v2) on the host against the
    plain per-route reference read from the checkpoint layout."""
    config, tensors, moe, x = _tiny_moe_case(build_ergo)
    prefix = "layers.1.feed_forward"
    ids, weights = U.routing(config, tensors, prefix, x)
    got = moe.experts(x, weights.float(), ids.int())
    assert got.dtype == BF16
    expected = U.reference_moe_routed(
        x, U.experts_of(tensors, prefix), ids, weights.float(), config.rms_norm_eps
    )
    U.assert_bf16_close(got, expected)


def test_moe_layer_adds_shared_expert_at_boundary(build_ergo):
    """`ErgoMoE` returns the routed sum and the raw shared expert output."""
    config, tensors, moe, x = _tiny_moe_case(build_ergo)
    prefix = "layers.1.feed_forward"
    routed, shared = moe(x)
    up = x.double() @ tensors[f"{prefix}.shared_up_proj"].double()
    act = torch.relu(up.to(BF16).double()).square().to(BF16).double()
    expected_shared = act @ tensors[f"{prefix}.shared_down_proj"].double()
    U.assert_bf16_close(shared, expected_shared)
    ids, weights = U.routing(config, tensors, prefix, x)
    expected = U.reference_moe_routed(
        x, U.experts_of(tensors, prefix), ids, weights.float(), config.rms_norm_eps
    )
    U.assert_bf16_close(routed, expected)


def test_tiny_model_forward_runs_with_fp32_residual(build_ergo):
    """Two layers (dense local, MoE global) run end to end on the host, the
    residual coefficients come from the checkpoint scales, and the last
    layer applies the final norm."""
    config = U.hf_config(**U.TINY_CONFIG, global_attention_every_n_layers=2)
    tensors = U.random_checkpoint(config)
    model, _ = build_ergo(config, tensors.items())
    layer = model.model.layers[0]
    assert layer.attention.rotary_emb is not None
    assert model.model.layers[1].attention.rotary_emb is None
    branch, residual = ops.residual_coefficients(
        tensors["layers.0.post_ffn_residual.scale"]
    )
    assert torch.equal(layer.post_ffn_residual.branch_coefficient, branch)
    assert torch.equal(layer.post_ffn_residual.residual_coefficient, residual)
    input_ids = torch.tensor([3, 17, 255, 0, 511])
    hidden = model(input_ids, torch.arange(5))
    assert hidden.dtype == BF16 and hidden.shape == (5, config.hidden_size)
    assert torch.isfinite(hidden.float()).all()
    rms = hidden.float().square().mean(-1).sqrt()
    norm_weight = tensors["norm.weight"].float()
    assert torch.allclose(rms, norm_weight.square().mean().sqrt().expand(5), rtol=0.1)
