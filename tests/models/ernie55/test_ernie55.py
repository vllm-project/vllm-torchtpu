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
"""CPU unit tests of the ERNIE 5.5 TPU model's pure pieces: config, checkpoint
mapping, FP8 dequantization, routing, the DSA window merge, VHA and multimax.

References follow vLLM-ERNIE (``vllm_ernie/models/ernie5_5``).
"""

import json

import pytest
import torch

from vllm_torchtpu.models.ernie55.hf_config import (
    DSA_LAYER_TYPE,
    HCA_LAYER_TYPE,
    Ernie5_5Config,
)
from vllm_torchtpu.models.ernie55.indexer import hadamard_matrix, merge_window_topk
from vllm_torchtpu.models.ernie55.loading import (
    ROWS,
    Fp8Dequantizer,
    checkpoint_to_param,
    dequantize_block_fp8,
)
from vllm_torchtpu.models.ernie55.model import multimax
from vllm_torchtpu.models.ernie55.moe import split_feature_routing

# The published config's fields these tests read (ERNIE-5.5-Flash-Preview).
_CONFIG = {
    "num_hidden_layers": 8,
    "compress_ratios": [128] * 7 + [-2],
    "rope_scaling": {
        "beta_fast": 32,
        "beta_slow": 1,
        "factor": 16,
        "original_max_position_embeddings": 65536,
        "type": "yarn",
    },
    "rope_theta": 8000000,
    "quantization_config": {
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "quant_method": "fp8",
        "expert_dtype": "mxfp4",
        "scale_fmt": "ue8m0",
        "weight_block_size": [128, 128],
    },
}


def test_config_describes_layers_for_dsv4_attention():
    config = Ernie5_5Config(**json.loads(json.dumps(_CONFIG)))
    assert config.layer_types == [HCA_LAYER_TYPE] * 7 + [DSA_LAYER_TYPE]
    assert config.compress_rates == {HCA_LAYER_TYPE: 128}
    assert [config.is_dsa_layer(i) for i in (0, 6, 7)] == [False, False, True]
    assert config.rope_parameters["rope_type"] == "yarn"
    assert "type" not in config.rope_parameters
    assert config.mla_rope_parameters == {"rope_type": "default", "rope_theta": 8e6}


def test_config_exposes_expert_dtype_for_dsv4_quant_config():
    config = Ernie5_5Config(**json.loads(json.dumps(_CONFIG)))
    assert config.expert_dtype == "fp4"
    bad = json.loads(json.dumps(_CONFIG))
    bad["quantization_config"]["expert_dtype"] = "nvfp4"
    with pytest.raises(ValueError, match="expert_dtype"):
        Ernie5_5Config(**bad)


@pytest.mark.parametrize(
    "ckpt, expected",
    [
        (
            "model.layers.3.input_layernorm.weight",
            ("model.layers.3.attn_norm.weight", None),
        ),
        (
            "model.layers.3.self_attention_hyper_connection.alpha_res",
            ("model.layers.3.hc_attn_scale", (ROWS, 2)),
        ),
        (
            "model.layers.3.mlp_hyper_connection.bias",
            ("model.layers.3.hc_ffn_base", None),
        ),
        (
            "model.layers.0.self_attn.core_attention.compressor.linear_wgate.weight",
            ("model.layers.0.attn.compressor.fused_wkv_wgate.weight", 1),
        ),
        (
            "model.layers.0.self_attn.linear_o_group_proj_scale_inv",
            ("model.layers.0.attn.wo_a.weight_scale_inv", None),
        ),
        (
            "model.layers.0.self_attn.linear_o_group_proj",
            ("model.layers.0.attn.wo_a.weight", None),
        ),
        (
            "model.layers.7.self_attn.core_attention.softmax_offset",
            ("model.layers.7.attn.attn_sink", None),
        ),
        (
            "model.layers.7.self_attn.kv_a_proj_with_mqa.weight_scale_inv",
            ("model.layers.7.attn.fused_qkv_a_proj.weight_scale_inv", 1),
        ),
        (
            "model.layers.7.self_attn.core_attention.indexer.wq_b.weight",
            ("model.layers.7.attn.indexer.wq_b.weight", None),
        ),
        (
            "model.layers.1.block_sparse_moe.gate.weight_1",
            ("model.layers.1.ffn.gate.weight", (ROWS, 1)),
        ),
        (
            "model.layers.1.block_sparse_moe.shared_experts.w3.weight",
            ("model.layers.1.ffn.shared_experts.gate_up_proj.weight", 1),
        ),
        (
            "model.layers.1.block_sparse_moe.experts.5.w2.weight_scale_inv",
            ("model.layers.1.ffn.experts.5.w2.weight_scale_inv", None),
        ),
        ("model.lm_head.multimax_ts", ("multimax_ts", None)),
    ],
)
def test_checkpoint_names_map_to_parameters(ckpt, expected):
    name, shard_id, _ = checkpoint_to_param(ckpt, num_layers=43)
    assert (name, shard_id) == expected


@pytest.mark.parametrize(
    "ckpt",
    [
        "model.mtp.layers.0.self_attn.o_proj.weight",
        "model.layers.7.self_attn.core_attention.indexer.linear_gate.weight",
        "model.layers.7.self_attn.core_attention.indexer.flashindexer_bias",
        "model.layers.43.input_layernorm.weight",
    ],
)
def test_unserved_checkpoint_tensors_are_dropped(ckpt):
    assert checkpoint_to_param(ckpt, num_layers=43) is None


def test_unknown_checkpoint_tensor_raises():
    with pytest.raises(ValueError, match="Unknown ERNIE 5.5"):
        checkpoint_to_param("model.layers.0.mystery.weight", num_layers=43)


def test_mhc_mixer_is_transposed():
    _, _, transform = checkpoint_to_param(
        "model.layers.0.self_attention_hyper_connection.mapping_proj.weight", 43
    )
    weight = torch.arange(6.0).reshape(3, 2)
    assert torch.equal(transform(weight), weight.t())


def test_fp8_dequantizer_pairs_bf16_targets_and_passes_fp8_ones():
    weight = torch.randn(256, 128).to(torch.float8_e4m3fn)
    scale = torch.tensor([[2.0**-3], [2.0**-5]])
    params = {
        "a.kv_b_proj.weight": torch.nn.Parameter(torch.empty(256, 128)),
        "a.q_b_proj.weight": torch.nn.Parameter(torch.empty(256, 128)),
        "a.q_b_proj.weight_scale_inv": torch.nn.Parameter(torch.empty(2, 1)),
    }
    dequantize = Fp8Dequantizer(params, (128, 128))
    out = list(
        dequantize(
            [
                ("a.kv_b_proj.weight", weight, None),
                ("a.q_b_proj.weight", weight, None),
                ("a.kv_b_proj.weight_scale_inv", scale, None),
                ("a.q_b_proj.weight_scale_inv", scale, None),
            ]
        )
    )
    names = [name for name, _, _ in out]
    assert names == [
        "a.q_b_proj.weight",
        "a.kv_b_proj.weight",
        "a.q_b_proj.weight_scale_inv",
    ]
    expected = weight.float() * scale.repeat_interleave(128, 0)
    assert torch.equal(out[1][1], expected.to(torch.bfloat16))
    dequantize.check_drained()
    assert torch.equal(
        dequantize_block_fp8(weight, scale, (128, 128)), expected.to(torch.bfloat16)
    )


def test_split_feature_routing_matches_reference():
    torch.manual_seed(0)
    tokens, experts, topk = 5, 16, 3
    logits = torch.randn(tokens, 2 * experts)
    bias = torch.randn(experts) * 0.1
    scale = torch.rand(experts) * 4 + 1
    scores = logits[:, :experts].sigmoid() + logits[:, experts:].sigmoid()
    weights, ids = split_feature_routing(
        logits, scores, topk, True, bias=bias, scale=scale
    )
    # vLLM-ERNIE's `_ernie5_5_routing_torch`.
    ref_ids = torch.topk(scores + bias, topk, dim=-1).indices
    ref_w = scores.gather(1, ref_ids)
    ref_w = ref_w / ref_w.sum(-1, keepdim=True).clamp_min(1e-20) * scale[ref_ids]
    assert torch.equal(ids, ref_ids.int())
    torch.testing.assert_close(weights, ref_w)


def _reference_rows(scores, positions, topk, window):
    """vLLM-ERNIE: top-k by score over [0, seq - window), then the window."""
    rows = []
    for t, p in enumerate(positions.tolist()):
        seq = p + 1
        older = max(seq - window, 0)
        chosen = torch.topk(scores[t, :older], min(older, topk)).indices.tolist()
        rows.append((set(chosen), list(range(seq - min(seq, window), seq))))
    return rows


@pytest.mark.parametrize("positions", [[0, 2, 5, 9], [3, 6, 12, 40]])
def test_merge_window_topk_matches_reference_selection(positions):
    torch.manual_seed(1)
    topk, window, max_pos = 4, 3, 64
    positions_t = torch.tensor(positions)
    scores = torch.randn(len(positions), max_pos)
    # What the causal top-(k + w) kernel returns: positions <= p by score,
    # unsorted, -1 / -inf padded.
    width = topk + window
    ids = torch.full((len(positions), width), -1, dtype=torch.int32)
    vals = torch.full((len(positions), width), -torch.inf)
    for t, p in enumerate(positions):
        n = min(p + 1, width)
        top = torch.topk(scores[t, : p + 1], n)
        perm = torch.randperm(n)
        ids[t, :n] = top.indices[perm].int()
        vals[t, :n] = top.values[perm]
    rows, selected = merge_window_topk(ids, vals, positions_t, topk, window)
    for t, (chosen, window_ids) in enumerate(
        _reference_rows(scores, positions_t, topk, window)
    ):
        n = len(chosen)
        assert set(rows[t, :n].tolist()) == chosen
        assert rows[t, n : n + len(window_ids)].tolist() == window_ids
        assert (rows[t, n + len(window_ids) :] == -1).all()
        assert set(selected[t, :n].tolist()) == chosen
        assert (selected[t, n:] == -1).all()


def test_hadamard_is_orthonormal():
    h = hadamard_matrix(128)
    torch.testing.assert_close(h @ h.t(), torch.eye(128), atol=1e-6, rtol=0)
    with pytest.raises(ValueError):
        hadamard_matrix(96)


def test_multimax_matches_reference_expression():
    logits = torch.linspace(-10, 30, 101)
    ranges = torch.tensor([15.625, 15.9375, 8.75, 0.3671875])
    ts = torch.tensor([-0.1337890625, 0.279296875, -0.09765625, -0.0301513671875])
    r, t = ranges, ts
    expected = (
        logits
        + t[0] * (r[0] - logits).relu()
        + t[1] * (logits - r[1]).relu()
        + t[2] * (r[2] - logits).relu().square()
        + t[3] * (logits - r[3]).relu().square()
    )
    torch.testing.assert_close(multimax(logits, ranges, ts), expected)


def test_vha_mixes_heads_like_reference(monkeypatch, request):
    from vllm.platforms import current_platform

    from vllm_torchtpu.models.ernie55.hca import VHAPostMix

    # Keep the single-rank Gloo group on CPU.
    monkeypatch.setattr(current_platform, "device_name", "cpu")
    monkeypatch.setattr(current_platform, "device_type", "cpu")
    request.getfixturevalue("dist_ctx")

    torch.manual_seed(2)
    heads, rank = 8, 4
    vha = VHAPostMix(heads, rank)
    vha.U.data = torch.randn(heads, rank)
    vha.V.data = torch.randn(heads, rank)
    o = torch.randn(3, heads, 16)
    mix = torch.eye(heads) + vha.V @ vha.U.t()
    torch.testing.assert_close(vha(o), torch.matmul(mix, o), atol=1e-5, rtol=1e-5)


def test_config_hook_serves_fp8_mxfp4_with_dsv4_quant_config(monkeypatch):
    from types import SimpleNamespace

    from vllm_torchtpu.models.ernie55.adapter import quantization
    from vllm_torchtpu.models.ernie55.config import _serve_with_dsv4_quant_config

    registered = []
    monkeypatch.setattr(quantization, "register", lambda: registered.append(True))
    hf_config = Ernie5_5Config(**json.loads(json.dumps(_CONFIG)))
    model_config = SimpleNamespace(hf_config=hf_config, quantization="fp8")
    _serve_with_dsv4_quant_config(model_config)
    assert registered == [True]
    assert model_config.quantization == quantization.ERNIE55_FP8
    assert hf_config.quantization_config["quant_method"] == quantization.ERNIE55_FP8
    assert hf_config.quantization_config["weight_block_size"] == [128, 128]
    quant_config = quantization.Ernie55Fp8Config.from_config(
        hf_config.quantization_config
    )
    assert isinstance(quant_config, quantization.Ernie55Fp8Config)


def test_register_adds_patch_callbacks_once(monkeypatch):
    import importlib

    from vllm_torchtpu import patch_registry
    from vllm_torchtpu.models import ernie55

    monkeypatch.setattr(patch_registry, "PATCHES", patch_registry.PATCHES)
    before = len(patch_registry.PATCHES)
    ernie55.register()
    ernie55.register()
    added = patch_registry.PATCHES[before:]
    assert [(p.target.split(":")[1], p.stages, p.model_config) for p in added] == [
        ("register_hf_config", ("pre_register",), False),
        ("maybe_patch_ernie55", ("platform_activation", "model_load"), True),
    ]
    for p in added:
        module, name = p.target.split(":")
        assert callable(getattr(importlib.import_module(module), name))


def test_patch_installs_only_for_ernie55(monkeypatch):
    from types import SimpleNamespace

    from vllm_torchtpu.kernels.deepseek_v4.compress_and_store import (
        kernel as compress_kernel,
    )
    from vllm_torchtpu.kernels.mla.sparse import native_sc_gather
    from vllm_torchtpu.layers.adapter.quantization import fp8
    from vllm_torchtpu.models.ernie55 import patch
    from vllm_torchtpu.models.ernie55.adapter import quantization
    from vllm_torchtpu.models.ernie55.config import ARCHITECTURE

    shared = {
        (compress_kernel, "compress_norm_rope_store"),
        (native_sc_gather, "dsa_gather_native_sc"),
        (fp8, "_process_fp8_linear_weights"),
    }
    for module, name in shared:  # restored after the test
        monkeypatch.setattr(module, name, getattr(module, name))
    registered = []
    monkeypatch.setattr(quantization, "register", lambda: registered.append(True))
    originals = {key: getattr(*key) for key in shared}

    for model_config in (None, SimpleNamespace(architectures=["Qwen2ForCausalLM"])):
        assert patch.maybe_patch_ernie55(model_config) is False
    assert not registered
    assert all(getattr(*key) is fn for key, fn in originals.items())

    ernie = SimpleNamespace(architectures=[ARCHITECTURE])
    assert patch.maybe_patch_ernie55(ernie) is None
    assert registered == [True]
    assert all(getattr(*key) is not fn for key, fn in originals.items())
    assert all(
        getattr(*key).__module__.startswith("vllm_torchtpu.models.ernie55.")
        for key in shared
    )


def test_hca_inverse_rope_undoes_interleaved_rope():
    from types import SimpleNamespace

    from vllm_torchtpu.models.ernie55.hca import Ernie55HCAAttention

    torch.manual_seed(3)
    tokens, heads, head_dim, rope_dim = 5, 2, 16, 8
    angles = torch.rand(32, rope_dim // 2) * 6
    cache = torch.cat([angles.cos(), angles.sin()], dim=-1)
    attn = Ernie55HCAAttention.__new__(Ernie55HCAAttention)
    object.__setattr__(attn, "rotary_emb", SimpleNamespace(cos_sin_cache=cache))
    positions = torch.tensor([0, 3, 7, 7, 31])
    o = torch.randn(tokens, heads, head_dim)
    # Forward interleaved (GPT-J) RoPE on the trailing rope_dim channels.
    cos, sin = (t[:, None, :] for t in cache[positions].chunk(2, dim=-1))
    pe = o[..., -rope_dim:].unflatten(-1, (rope_dim // 2, 2))
    even, odd = pe[..., 0], pe[..., 1]
    roped = torch.cat(
        [
            o[..., :-rope_dim],
            torch.stack([even * cos - odd * sin, odd * cos + even * sin], -1).flatten(
                -2
            ),
        ],
        dim=-1,
    )
    torch.testing.assert_close(attn._inverse_rope(roped, positions), o)
