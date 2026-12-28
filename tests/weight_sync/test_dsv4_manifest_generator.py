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
"""CPU unit tests for DeepSeek-V4 Raiden weight-sync manifest generation."""

from __future__ import annotations

import re
import types

import pytest
import torch
import torch.nn as nn

from vllm_torchtpu.weight_sync.manifest_generator import (
    FP4_PACKED_DTYPE,
    generate_manifest_dict,
)


def _make_cls(name: str, base: type = nn.Module) -> type:
    return type(name, (base,), {})


VocabParallelEmbedding = _make_cls("VocabParallelEmbedding")
ParallelLMHead = _make_cls("ParallelLMHead")
RMSNorm = _make_cls("RMSNorm")
GateLinear = _make_cls("GateLinear")
ReplicatedLinear = _make_cls("ReplicatedLinear")
MergedColumnParallelLinear = _make_cls("MergedColumnParallelLinear")
RowParallelLinear = _make_cls("RowParallelLinear")
RoutedExperts = _make_cls("RoutedExperts")
DeepseekV4GroupedWoA = _make_cls("DeepseekV4GroupedWoA")
DeepseekV4CompressorKVScoreLinear = _make_cls("DeepseekV4CompressorKVScoreLinear")
VllmDeepseekV4MLAAttention = _make_cls("VllmDeepseekV4MLAAttention")
VllmDeepseekCompressor = _make_cls("VllmDeepseekCompressor")
VllmDeepseekV4Indexer = _make_cls("VllmDeepseekV4Indexer")
DeepseekV4DecoderLayer = _make_cls("DeepseekV4DecoderLayer")
DeepseekV4Model = _make_cls("DeepseekV4Model")
DeepseekV4ForCausalLM = _make_cls("DeepseekV4ForCausalLM")
VllmFp8LinearMethodTPU = _make_cls("VllmFp8LinearMethodTPU", object)
VllmDeepseekV4Mxfp4MoEMethod = _make_cls("VllmDeepseekV4Mxfp4MoEMethod", object)


def _fp8_linear(cls: type, in_dim: int, out_dim: int) -> nn.Module:
    m = cls()
    m.quant_method = VllmFp8LinearMethodTPU()
    m.weight = nn.Parameter(
        torch.empty((in_dim, out_dim), dtype=torch.float8_e4m3fn), requires_grad=False
    )
    m.weight_scale = nn.Parameter(
        torch.empty((out_dim,), dtype=torch.float32), requires_grad=False
    )
    return m


def _norm(dim: int) -> nn.Module:
    m = RMSNorm()
    m.weight = nn.Parameter(torch.empty((dim,), dtype=torch.bfloat16), requires_grad=False)
    return m


def _compressor() -> nn.Module:
    c = VllmDeepseekCompressor()
    lin = DeepseekV4CompressorKVScoreLinear()
    lin.weight = nn.Parameter(torch.empty((512, 1024), dtype=torch.bfloat16), requires_grad=False)
    c.fused_wkv_wgate = lin
    c.norm = _norm(512)
    c.ape = nn.Parameter(torch.empty((4, 512), dtype=torch.float32), requires_grad=False)
    return c


def _make_dsv4_layer(*, is_csa: bool, is_hash: bool) -> nn.Module:
    layer = DeepseekV4DecoderLayer()
    layer.attn_norm = _norm(512)
    layer.ffn_norm = _norm(512)
    for k in ("hc_attn_fn", "hc_ffn_fn"):
        setattr(layer, k, nn.Parameter(torch.empty((24, 2048), dtype=torch.float32), requires_grad=False))
    for k in ("hc_attn_base", "hc_ffn_base"):
        setattr(layer, k, nn.Parameter(torch.empty((24,), dtype=torch.float32), requires_grad=False))
    for k in ("hc_attn_scale", "hc_ffn_scale"):
        setattr(layer, k, nn.Parameter(torch.empty((3,), dtype=torch.float32), requires_grad=False))

    attn = VllmDeepseekV4MLAAttention()
    attn.q_norm = _norm(512)
    attn.kv_norm = _norm(512)
    attn.attn_sink = nn.Parameter(torch.empty((64,), dtype=torch.float32), requires_grad=False)
    attn.fused_wqa_wkv = _fp8_linear(MergedColumnParallelLinear, 512, 1024)
    attn.wq_b = _fp8_linear(ReplicatedLinear, 512, 1024)
    attn.wo_a = _fp8_linear(DeepseekV4GroupedWoA, 512, 512)
    attn.wo_b = _fp8_linear(RowParallelLinear, 512, 512)
    attn.compressor = _compressor()
    if is_csa:
        idx = VllmDeepseekV4Indexer()
        idx.wq_b = _fp8_linear(ReplicatedLinear, 512, 512)
        wp = ReplicatedLinear()
        wp.weight = nn.Parameter(torch.empty((64, 512), dtype=torch.bfloat16), requires_grad=False)
        idx.weights_proj = wp
        idx.compressor = _compressor()
        attn.indexer = idx
    layer.attn = attn

    ffn = nn.Module()
    gate = GateLinear()
    gate.weight = nn.Parameter(torch.empty((16, 512), dtype=torch.bfloat16), requires_grad=False)
    if is_hash:
        gate.tid2eid = nn.Parameter(torch.empty((1024, 2), dtype=torch.int32), requires_grad=False)
    else:
        gate.e_score_correction_bias = nn.Parameter(
            torch.empty((16,), dtype=torch.float32), requires_grad=False
        )
    ffn.gate = gate

    se = nn.Module()
    se.gate_up_proj = _fp8_linear(MergedColumnParallelLinear, 512, 1024)
    se.down_proj = _fp8_linear(RowParallelLinear, 512, 512)
    ffn.shared_experts = se

    exp = nn.Module()
    # Mirror FusedMoEFactory aliasing the same shared_experts module instance.
    shared_alias = nn.Module()
    shared_alias._layer = se
    exp._shared_experts = shared_alias

    re_mod = RoutedExperts()
    re_mod.quant_method = VllmDeepseekV4Mxfp4MoEMethod()
    re_mod.moe_config = types.SimpleNamespace(
        num_experts=16,
        num_logical_experts=16,
        has_bias=False,
        intermediate_size_per_partition=512,
        hidden_dim=512,
        ep_size=16,
        tp_size=1,
        moe_parallel_config=types.SimpleNamespace(use_ep=True),
    )
    re_mod.w13_weight = nn.Parameter(
        torch.empty((1, 512, 512), dtype=FP4_PACKED_DTYPE), requires_grad=False
    )
    re_mod.w2_weight = nn.Parameter(
        torch.empty((1, 512, 256), dtype=FP4_PACKED_DTYPE), requires_grad=False
    )
    re_mod.w13_weight_scale = nn.Parameter(
        torch.empty((1, 1, 1, 1024), dtype=torch.float32), requires_grad=False
    )
    re_mod.w2_weight_scale = nn.Parameter(
        torch.empty((1, 1, 1, 512), dtype=torch.float32), requires_grad=False
    )
    if not is_hash:
        re_mod.e_score_correction_bias = nn.Parameter(
            torch.empty((16,), dtype=torch.float32), requires_grad=False
        )
    exp.routed_experts = re_mod
    ffn.experts = exp
    layer.ffn = ffn
    return layer


def _build_mini_dsv4() -> nn.Module:
    top = DeepseekV4ForCausalLM()
    top.hf_to_vllm_mapper = types.SimpleNamespace(
        orig_to_new_prefix={
            "layers.": "model.layers.",
            "embed.": "model.embed.",
            "norm.": "model.norm.",
            "hc_head": "model.hc_head",
        },
        orig_to_new_regex={re.compile(r"\.scale$"): ".weight_scale_inv"},
        orig_to_new_suffix={"head.weight": "lm_head.weight"},
        orig_to_new_substr={".shared_experts.w2": ".shared_experts.down_proj"},
        orig_to_new_renaming=None,
        orig_to_new_stacked=None,
    )
    backbone = DeepseekV4Model()
    backbone.embed_tokens = VocabParallelEmbedding()
    backbone.embed_tokens.weight = nn.Parameter(
        torch.empty((1024, 512), dtype=torch.bfloat16), requires_grad=False
    )
    backbone.layers = nn.ModuleList(
        [
            _make_dsv4_layer(is_csa=False, is_hash=True),
            _make_dsv4_layer(is_csa=True, is_hash=False),
        ]
    )
    backbone.norm = _norm(512)
    backbone.hc_head_fn = nn.Parameter(
        torch.empty((4, 2048), dtype=torch.float32), requires_grad=False
    )
    backbone.hc_head_base = nn.Parameter(
        torch.empty((4,), dtype=torch.float32), requires_grad=False
    )
    backbone.hc_head_scale = nn.Parameter(
        torch.empty((1,), dtype=torch.float32), requires_grad=False
    )
    top.model = backbone
    top.lm_head = ParallelLMHead()
    top.lm_head.weight = nn.Parameter(
        torch.empty((1024, 512), dtype=torch.bfloat16), requires_grad=False
    )
    return top


def test_dsv4_manifest_generation_ep16_tp1():
    model = _build_mini_dsv4()
    mc = types.SimpleNamespace(
        quantization="deepseek_v4_fp8",
        hf_config=types.SimpleNamespace(
            quantization_config={"quant_method": "deepseek_v4_fp8"}
        ),
    )
    pc = types.SimpleNamespace(
        tensor_parallel_size=1,
        data_parallel_size=16,
        enable_expert_parallel=True,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        enable_eplb=False,
    )

    manifest = generate_manifest_dict(
        model, parallel_config=pc, model_config=mc, tp_size=1, dp_size=16, ep_size=16
    )

    assert manifest["stripes"] == {"tp_size": 1, "ep_size": 16, "moe_tp_size": 1}
    targets = {k for r in manifest["rules"] for k in r["target_keys"]}
    # mHC scales are admitted; non-trainable routing buffers are skipped.
    assert "model.hc_head_scale" in targets
    assert "model.layers.0.hc_attn_scale" in targets
    assert "model.layers.1.ffn.experts.routed_experts.w13_weight" in targets
    assert "model.layers.1.ffn.experts.routed_experts.w13_weight_scale" in targets
    assert "model.layers.0.ffn.shared_experts.gate_up_proj.weight" in targets
    assert not any(k.endswith(("tid2eid", "e_score_correction_bias")) for k in targets)
    # Aliased shared_experts parameters are deduplicated into tied_keys.
    tied_aliases = {pair[1] for pair in manifest["tied_keys"]}
    assert "model.layers.0.ffn.experts._shared_experts._layer.gate_up_proj.weight" in tied_aliases


def test_dsv4_fp8_linear_rejects_tp_gt_1():
    model = _build_mini_dsv4()
    mc = types.SimpleNamespace(
        quantization="deepseek_v4_fp8",
        hf_config=types.SimpleNamespace(
            quantization_config={"quant_method": "deepseek_v4_fp8"}
        ),
    )
    with pytest.raises(NotImplementedError, match="requires tp=1"):
        generate_manifest_dict(model, model_config=mc, tp_size=2, dp_size=8, ep_size=16)


def test_raiden_bound_variables_canonical_sort_order():
    """Untied lm_head.weight must sort after model.layers.* (not before model.embed_tokens.*)."""
    from vllm_torchtpu.weight_sync.raiden_worker_sync import (
        collect_variables_from_manifest,
    )

    model = _build_mini_dsv4()
    mc = types.SimpleNamespace(
        quantization="deepseek_v4_fp8",
        hf_config=types.SimpleNamespace(
            quantization_config={"quant_method": "deepseek_v4_fp8"}
        ),
    )
    pc = types.SimpleNamespace(
        tensor_parallel_size=1,
        data_parallel_size=16,
        enable_expert_parallel=True,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        enable_eplb=False,
    )
    bound = collect_variables_from_manifest(
        model, parallel_config=pc, model_config=mc, tp_size=1, dp_size=16, ep_size=16
    )
    names = [v.name for v in bound]
    assert names == sorted(names, key=lambda n: n.removeprefix("model."))
    assert names.index("model.embed_tokens.weight") == 0
    assert names.index("model.layers.1.attn_norm.weight") < names.index("lm_head.weight")
    assert names.index("lm_head.weight") < names.index("model.norm.weight")
