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
"""CPU unit tests for the model-agnostic ``weight_mapping`` manifest generator."""

from __future__ import annotations

import json
import re
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

from tests.weight_sync._fakes import (
    ColumnParallelLinear,
    GdnColumnParallelLinear,
    GdnInterleavedColumnParallelLinear,
    Qwen2ForCausalLM,
    Qwen3_5MoeForCausalLM,
    ReplicatedLinear,
    RoutedExperts,
    build_qwen2_hf_weights,
    build_qwen35_hf_weights,
)
from vllm_torchtpu.weight_sync.manifest_generator import (
    generate_manifest,
    generate_manifest_dict,
)
from vllm_torchtpu.weight_sync.weight_conversion import (
    from_hf,
    invert_manifest,
    to_hf,
    validate_manifest,
)
from vllm_torchtpu.weight_sync.weight_installer import slice_tensor_for_shard


def _rule_map(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        r["target_keys"][0]: r
        for r in manifest["rules"]
        if len(r["target_keys"]) == 1 and not r["target_keys"][0].startswith("__tmp__:")
    }


def _assert_round_trip(
    manifest_json: str, hf_weights: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    converted = from_hf(manifest_json, hf_weights)
    assert not any(k.startswith("__tmp__:") for k in converted)
    inv = invert_manifest(manifest_json)
    validate_manifest(inv)
    recovered = to_hf(json.dumps(inv), converted)
    assert set(recovered) == set(hf_weights)
    for k, orig in hf_weights.items():
        assert torch.equal(recovered[k], orig), f"Round-trip mismatch for {k}"
    return converted


@pytest.mark.parametrize(
    "tp_size,num_heads,num_kv_heads,tie_word_embeddings,padded_vocab",
    [
        (1, 8, 2, True, 64),
        (2, 8, 2, True, 64),
        (4, 8, 2, True, 64),  # GQA KV replication (num_kv_head_replicas=2)
        (2, 4, 4, False, 72),  # Pure MHA + untied lm_head + vocab padding
    ],
)
def test_qwen2_dense_parity_and_roundtrip(
    tp_size: int,
    num_heads: int,
    num_kv_heads: int,
    tie_word_embeddings: bool,
    padded_vocab: int,
) -> None:
    model = Qwen2ForCausalLM(
        vocab_size=64,
        padded_vocab_size=padded_vocab,
        hidden_size=64,
        intermediate_size=128,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        tp_size=tp_size,
        tie_word_embeddings=tie_word_embeddings,
    )
    manifest_json = generate_manifest(model, tp_size=tp_size)
    manifest = json.loads(manifest_json)
    validate_manifest(manifest)
    assert manifest["stripes"] == {"tp_size": tp_size}
    assert manifest["expert_axis_grouped"] is False
    if tp_size > num_kv_heads:
        assert "repeat" in [
            next(iter(op)) for r in manifest["rules"] for op in r["ops"]
        ]
    assert manifest["tied_keys"] == (
        [["model.embed_tokens.weight", "lm_head.weight"]] if tie_word_embeddings else []
    )

    hf = build_qwen2_hf_weights(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        tie_word_embeddings=tie_word_embeddings,
    )
    converted = _assert_round_trip(manifest_json, hf)
    rules = _rule_map(manifest)

    # Bit-exact parity across every TP rank via contiguous slicing
    kv_rep = max(1, tp_size // num_kv_heads)
    pad_vocab = padded_vocab - 64
    embed_global = hf["model.embed_tokens.weight"]
    if pad_vocab > 0:
        embed_global = torch.cat(
            [embed_global, torch.zeros(pad_vocab, 64, dtype=embed_global.dtype)], dim=0
        )
    lm_head_global = None
    if not tie_word_embeddings:
        lm_head_global = hf["lm_head.weight"]
        if pad_vocab > 0:
            lm_head_global = torch.cat(
                [
                    lm_head_global,
                    torch.zeros(pad_vocab, 64, dtype=lm_head_global.dtype),
                ],
                dim=0,
            )

    for r in range(tp_size):
        coords = {"tp": (r, tp_size)}
        q_w = hf["model.layers.0.self_attn.q_proj.weight"].chunk(tp_size, dim=0)[r]
        k_w = hf["model.layers.0.self_attn.k_proj.weight"].chunk(
            tp_size // kv_rep, dim=0
        )[r // kv_rep]
        v_w = hf["model.layers.0.self_attn.v_proj.weight"].chunk(
            tp_size // kv_rep, dim=0
        )[r // kv_rep]
        ref_qkv = torch.cat([q_w, k_w, v_w], dim=0).transpose(0, 1).contiguous()
        act_qkv = slice_tensor_for_shard(
            "model.layers.0.self_attn.qkv_proj.weight",
            converted["model.layers.0.self_attn.qkv_proj.weight"],
            rules["model.layers.0.self_attn.qkv_proj.weight"]["sharding"],
            coords,
        )
        assert torch.equal(act_qkv, ref_qkv)

        # Equal-width fused-column fast path (gate_up_proj)
        g_w = hf["model.layers.0.mlp.gate_proj.weight"].chunk(tp_size, dim=0)[r]
        u_w = hf["model.layers.0.mlp.up_proj.weight"].chunk(tp_size, dim=0)[r]
        ref_gu = torch.cat([g_w, u_w], dim=0).transpose(0, 1).contiguous()
        act_gu = slice_tensor_for_shard(
            "model.layers.0.mlp.gate_up_proj.weight",
            converted["model.layers.0.mlp.gate_up_proj.weight"],
            rules["model.layers.0.mlp.gate_up_proj.weight"]["sharding"],
            coords,
        )
        assert torch.equal(act_gu, ref_gu)

        # Row-parallel flipped projections (o_proj, down_proj -> sharded [tp, None])
        for row_k in (
            "model.layers.0.self_attn.o_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
        ):
            ref_row = hf[row_k].chunk(tp_size, dim=1)[r].transpose(0, 1).contiguous()
            act_row = slice_tensor_for_shard(
                row_k, converted[row_k], rules[row_k]["sharding"], coords
            )
            assert torch.equal(act_row, ref_row)

        # Vocab-parallel embedding (and untied lm_head), including right padding
        act_emb = slice_tensor_for_shard(
            "model.embed_tokens.weight",
            converted["model.embed_tokens.weight"],
            rules["model.embed_tokens.weight"]["sharding"],
            coords,
        )
        assert torch.equal(act_emb, embed_global.chunk(tp_size, dim=0)[r])
        if lm_head_global is not None:
            act_lm = slice_tensor_for_shard(
                "lm_head.weight",
                converted["lm_head.weight"],
                rules["lm_head.weight"]["sharding"],
                coords,
            )
            assert torch.equal(act_lm, lm_head_global.chunk(tp_size, dim=0)[r])


@pytest.mark.parametrize(
    "tp_size,dp_size,ep_size,moe_tp_size,qkvz_flipped",
    [
        (1, 1, 1, 1, False),
        (2, 1, 1, 2, False),
        (4, 1, 1, 4, True),  # GDN K/Q replication (tp=4, num_k_heads=2)
        (2, 1, 2, 1, False),
        (2, 2, 2, 2, False),  # Hybrid EP=2 + MoE-TP=2
    ],
)
def test_qwen35_moe_2d_parity_and_roundtrip(
    tp_size: int, dp_size: int, ep_size: int, moe_tp_size: int, qkvz_flipped: bool
) -> None:
    model = Qwen3_5MoeForCausalLM(
        tp_size=tp_size,
        ep_size=ep_size,
        moe_tp_size=moe_tp_size,
        qkvz_flipped=qkvz_flipped,
    )
    manifest_json = generate_manifest(
        model,
        tp_size=tp_size,
        dp_size=dp_size,
        ep_size=ep_size,
        expert_axis_grouped=False,
    )
    manifest = json.loads(manifest_json)
    assert manifest["expert_axis_grouped"] is False
    assert manifest["stripes"] == {
        "tp_size": tp_size,
        "ep_size": ep_size,
        "moe_tp_size": moe_tp_size,
    }
    hf = build_qwen35_hf_weights()
    converted = _assert_round_trip(manifest_json, hf)
    rules = _rule_map(manifest)

    # Independent per-(ep, moe_tp)-rank value parity for RoutedExperts w13 & w2
    # (nested under mlp.experts.routed_experts to match VllmMoERunner).
    w13_key = "model.layers.0.mlp.experts.routed_experts.w13_weight"
    w2_key = "model.layers.0.mlp.experts.routed_experts.w2_weight"
    assert (
        rules[w13_key]["source_keys"][0]
        == "model.layers.0.mlp.experts.0.gate_proj.weight"
    )
    assert (
        rules[w2_key]["source_keys"][0]
        == "model.layers.0.mlp.experts.0.down_proj.weight"
    )
    w13 = converted[w13_key]
    w2 = converted[w2_key]
    num_e, inter_total, hidden = 4, 192, 64
    e_per_ep = num_e // ep_size
    unpadded = inter_total // moe_tp_size
    aligned = ((unpadded + 127) // 128) * 128
    pad_amt = aligned - unpadded
    routed0 = model.model.layers[0].mlp.experts.routed_experts
    for ep_r in range(ep_size):
        for mtp_r in range(moe_tp_size):
            coords = {"ep": (ep_r, ep_size), "moe_tp": (mtp_r, moe_tp_size)}
            local_w13 = slice_tensor_for_shard(
                w13_key,
                w13,
                rules[w13_key]["sharding"],
                coords,
            )
            local_w2 = slice_tensor_for_shard(
                w2_key,
                w2,
                rules[w2_key]["sharding"],
                coords,
            )
            assert local_w13.shape == routed0.w13_weight.shape
            assert local_w2.shape == routed0.w2_weight.shape
            # Reference per VllmUnquantizedFusedMoEMethod PWAL:
            # slice per (ep_r, mtp_r), right-pad each half to 128, transpose.
            ref_w13_list, ref_w2_list = [], []
            for e in range(ep_r * e_per_ep, (ep_r + 1) * e_per_ep):
                g_e = hf[f"model.layers.0.mlp.experts.{e}.gate_proj.weight"]
                u_e = hf[f"model.layers.0.mlp.experts.{e}.up_proj.weight"]
                d_e = hf[f"model.layers.0.mlp.experts.{e}.down_proj.weight"]
                g_s = g_e[mtp_r * unpadded : (mtp_r + 1) * unpadded, :]
                u_s = u_e[mtp_r * unpadded : (mtp_r + 1) * unpadded, :]
                d_s = d_e[:, mtp_r * unpadded : (mtp_r + 1) * unpadded]
                if pad_amt:
                    z1 = torch.zeros(pad_amt, hidden, dtype=g_s.dtype)
                    g_s = torch.cat([g_s, z1], dim=0)
                    u_s = torch.cat([u_s, z1], dim=0)
                    z2 = torch.zeros(hidden, pad_amt, dtype=d_s.dtype)
                    d_s = torch.cat([d_s, z2], dim=1)
                ref_w13_list.append(torch.cat([g_s, u_s], dim=0).T)
                ref_w2_list.append(d_s.T)
            assert torch.equal(local_w13, torch.stack(ref_w13_list, dim=0))
            assert torch.equal(local_w2, torch.stack(ref_w2_list, dim=0))

    # Independent per-TP-rank value parity for GDN in_proj_qkvz (with K/Q replication
    # when tp_size=4 > num_k_heads=2) and 3D conv1d.
    qkvz = converted["model.layers.0.linear_attn.in_proj_qkvz.weight"]
    conv = converted["model.layers.0.linear_attn.conv1d.weight"]
    hf_qkv = hf["model.layers.0.linear_attn.in_proj_qkv.weight"]
    hf_z = hf["model.layers.0.linear_attn.in_proj_z.weight"]
    hf_conv = hf["model.layers.0.linear_attn.conv1d.weight"]
    q_w, k_w, v_w = torch.split(hf_qkv, [16, 16, 32], dim=0)
    cq, ck, cv = torch.split(hf_conv, [16, 16, 32], dim=0)
    k_rep = max(1, tp_size // 2)  # num_k_heads=2
    q_rep_w = q_w.reshape(2, 8, hidden).repeat_interleave(k_rep, dim=0)
    k_rep_w = k_w.reshape(2, 8, hidden).repeat_interleave(k_rep, dim=0)
    cq_rep = cq.reshape(2, 8, 1, 4).repeat_interleave(k_rep, dim=0)
    ck_rep = ck.reshape(2, 8, 1, 4).repeat_interleave(k_rep, dim=0)
    q_per = (2 * k_rep) // tp_size
    v_per = 32 // tp_size
    for r in range(tp_size):
        local_qkvz = slice_tensor_for_shard(
            "model.layers.0.linear_attn.in_proj_qkvz.weight",
            qkvz,
            rules["model.layers.0.linear_attn.in_proj_qkvz.weight"]["sharding"],
            {"tp": (r, tp_size)},
        )
        ref_qkvz = torch.cat(
            [
                q_rep_w[r * q_per : (r + 1) * q_per].reshape(-1, hidden),
                k_rep_w[r * q_per : (r + 1) * q_per].reshape(-1, hidden),
                v_w[r * v_per : (r + 1) * v_per],
                hf_z[r * v_per : (r + 1) * v_per],
            ],
            dim=0,
        )
        if qkvz_flipped:
            ref_qkvz = ref_qkvz.T
        assert torch.equal(local_qkvz, ref_qkvz)

        local_conv = slice_tensor_for_shard(
            "model.layers.0.linear_attn.conv1d.weight",
            conv,
            rules["model.layers.0.linear_attn.conv1d.weight"]["sharding"],
            {"tp": (r, tp_size)},
        )
        ref_conv = torch.cat(
            [
                cq_rep[r * q_per : (r + 1) * q_per].reshape(-1, 1, 4),
                ck_rep[r * q_per : (r + 1) * q_per].reshape(-1, 1, 4),
                cv[r * v_per : (r + 1) * v_per],
            ],
            dim=0,
        )
        assert torch.equal(local_conv, ref_conv)


def test_qwen35_moe_canonical_3d_stacked_roundtrip() -> None:
    """Default expert_axis_grouped=True emits 3D stacked expert keys (no stack op)."""
    model = Qwen3_5MoeForCausalLM(tp_size=2, ep_size=2, moe_tp_size=1)
    manifest_json = generate_manifest(model, tp_size=2, dp_size=1, ep_size=2)
    manifest = json.loads(manifest_json)
    assert manifest["expert_axis_grouped"] is True

    w13_rule = _rule_map(manifest)[
        "model.layers.0.mlp.experts.routed_experts.w13_weight"
    ]
    assert w13_rule["source_keys"] == [
        "model.layers.0.mlp.experts.gate_proj.weight",
        "model.layers.0.mlp.experts.up_proj.weight",
    ]
    assert all("stack" not in op for op in w13_rule["ops"])

    hf_2d = build_qwen35_hf_weights()
    hf_3d = {k: v for k, v in hf_2d.items() if ".mlp.experts." not in k}
    for li in (0, 1):
        pfx = f"model.layers.{li}.mlp.experts"
        for proj in ("gate_proj", "up_proj", "down_proj"):
            hf_3d[f"{pfx}.{proj}.weight"] = torch.stack(
                [hf_2d[f"{pfx}.{e}.{proj}.weight"] for e in range(4)], dim=0
            )
    _assert_round_trip(manifest_json, hf_3d)


@pytest.mark.parametrize("tp_size", [1, 2, 4])
def test_gdn_interleaved_ba_parity_and_roundtrip(tp_size: int) -> None:
    m = nn.Module()
    m.in_proj_ba = GdnInterleavedColumnParallelLinear(
        input_size=16,
        num_kq_heads=2,
        num_v_heads=4,
        group_sizes=[2, 2],
        replicated_segments=[False, False],
        tp_size=tp_size,
        flipped=True,
    )
    manifest_json = generate_manifest(m, tp_size=tp_size)
    hf_w = torch.randn(8, 16, dtype=torch.bfloat16)
    converted = _assert_round_trip(manifest_json, {"in_proj_ba.weight": hf_w})
    sharding = _rule_map(json.loads(manifest_json))["in_proj_ba.weight"]["sharding"]
    # Reference: HF layout is [num_kq_heads=2, n_segs=2, seg_w=2, hidden=16];
    # each TP rank owns [b_local, a_local] transposed (flipped=True).
    grouped = hf_w.reshape(2, 2, 2, 16)
    b_all = grouped[:, 0].reshape(4, 16)
    a_all = grouped[:, 1].reshape(4, 16)
    seg_per_rank = 4 // tp_size
    for r in range(tp_size):
        local = slice_tensor_for_shard(
            "in_proj_ba.weight",
            converted["in_proj_ba.weight"],
            sharding,
            {"tp": (r, tp_size)},
        )
        ref = torch.cat(
            [
                b_all[r * seg_per_rank : (r + 1) * seg_per_rank],
                a_all[r * seg_per_rank : (r + 1) * seg_per_rank],
            ],
            dim=0,
        ).T
        assert torch.equal(local, ref)


@pytest.mark.parametrize("use_mapper", [False, True])
def test_qwen35_vlm_prefix_and_hf_to_vllm_mapper_roundtrip(use_mapper: bool) -> None:
    class Qwen3_5MoeForConditionalGeneration(nn.Module):
        def __init__(self, lm: nn.Module) -> None:
            super().__init__()
            self.language_model = lm
            if use_mapper:
                self.hf_to_vllm_mapper = SimpleNamespace(
                    orig_to_new_prefix={
                        "model.language_model.": "language_model.model.",
                        "lm_head.": "language_model.lm_head.",
                        "custom.embed.": "language_model.model.embed_tokens.",
                    }
                )

    vlm = Qwen3_5MoeForConditionalGeneration(Qwen3_5MoeForCausalLM())
    manifest_json = generate_manifest(vlm, expert_axis_grouped=False)
    manifest = json.loads(manifest_json)
    src_keys = {k for r in manifest["rules"] for k in r["source_keys"]}
    assert (
        "custom.embed.weight"
        if use_mapper
        else "model.language_model.embed_tokens.weight"
    ) in src_keys
    assert "lm_head.weight" in src_keys

    hf = {}
    for k, v in build_qwen35_hf_weights().items():
        if use_mapper and k == "model.embed_tokens.weight":
            hf["custom.embed.weight"] = v
        elif k.startswith("model."):
            hf["model.language_model." + k[len("model.") :]] = v
        else:
            hf[k] = v
    _assert_round_trip(manifest_json, hf)


def test_model_agnostic_reflection_and_config_edge_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Layer reflection works on unregistered Llama-like models, unquantized config,
    square experts, None optional submodules, and TORCH_TPU_DP_SIZE."""

    class LlamaForCausalLM(Qwen2ForCausalLM):
        pass

    m = LlamaForCausalLM()
    assert len(generate_manifest_dict(m)["rules"]) > 0

    # Unquantized model.quant_config allowed; quantized rejected
    class VllmUnquantizedConfig:
        @staticmethod
        def get_name() -> str:
            return "tpu-unquantized"

    m.quant_config = VllmUnquantizedConfig()
    assert generate_manifest_dict(m)["schema_version"] == "weight_mapping"
    m.quant_config = SimpleNamespace(get_name=lambda: "fp8")
    with pytest.raises(NotImplementedError, match="Quantization"):
        generate_manifest(m)

    # TORCH_TPU_DP_SIZE env override for DP/EP inference
    from vllm_torchtpu.weight_sync.manifest_generator import _resolve_parallel

    pc = SimpleNamespace(
        tensor_parallel_size=2, data_parallel_size=1, enable_expert_parallel=True
    )
    m_dp = Qwen2ForCausalLM(tp_size=2)
    monkeypatch.delenv("TORCH_TPU_DP_SIZE", raising=False)
    assert _resolve_parallel(m_dp, pc, None, None, None) == (2, 1, 2)
    monkeypatch.setenv("TORCH_TPU_DP_SIZE", "2")
    assert _resolve_parallel(m_dp, pc, None, None, None) == (2, 2, 4)

    # TPU_MOE_HIERARCHICAL_EP fails closed
    monkeypatch.setenv("TPU_MOE_HIERARCHICAL_EP", "1")
    with pytest.raises(NotImplementedError, match="TPU_MOE_HIERARCHICAL_EP"):
        generate_manifest(m_dp)
    monkeypatch.delenv("TPU_MOE_HIERARCHICAL_EP")

    # Cross-layer MoE stripe disagreement raises ValueError
    m_bad = Qwen3_5MoeForCausalLM(tp_size=2, ep_size=2, moe_tp_size=1)
    m_bad.model.layers[1].mlp.experts.routed_experts.moe_config.ep_size = 1
    m_bad.model.layers[1].mlp.experts.routed_experts.w13_weight = nn.Parameter(
        torch.zeros(4, 64, 512, dtype=torch.bfloat16), requires_grad=False
    )
    with pytest.raises(ValueError, match="MoE stripes"):
        generate_manifest(m_bad, tp_size=2, ep_size=2)

    # Square routed experts: UnquantizedFusedMoEMethod vs ambiguous fail-closed
    class UnquantizedFusedMoEMethod(nn.Module):
        pass

    m_sq = Qwen3_5MoeForCausalLM(
        hidden_size=128, num_experts=2, moe_intermediate_size=128
    )
    exp = m_sq.model.layers[0].mlp.experts.routed_experts
    exp.w13_weight = nn.Parameter(
        torch.zeros(2, 256, 128, dtype=torch.bfloat16), requires_grad=False
    )
    exp.w2_weight = nn.Parameter(
        torch.zeros(2, 128, 128, dtype=torch.bfloat16), requires_grad=False
    )
    exp.quant_method = UnquantizedFusedMoEMethod()
    w2_rule = _rule_map(generate_manifest_dict(m_sq))[
        "model.layers.0.mlp.experts.routed_experts.w2_weight"
    ]
    assert all("transpose" not in op for op in w2_rule["ops"])
    exp.quant_method = None
    with pytest.raises(NotImplementedError, match="ambiguous square"):
        generate_manifest(m_sq)

    # Passing only vllm_config still extracts parallel_config and model_config
    vc_only = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=2),
        model_config=None,
    )
    with pytest.raises(NotImplementedError, match="PP"):
        generate_manifest(Qwen2ForCausalLM(), vllm_config=vc_only)
    vc_quant = SimpleNamespace(
        parallel_config=None,
        model_config=SimpleNamespace(quantization="fp8"),
    )
    with pytest.raises(NotImplementedError, match="Quantization"):
        generate_manifest(Qwen2ForCausalLM(), vllm_config=vc_quant)

    # Optional submodules set to None are skipped cleanly
    m_opt = Qwen3_5MoeForCausalLM(num_experts=2, moe_intermediate_size=64)
    m_opt.model.layers[0].self_attn = None
    m_opt.model.layers[0].mlp.shared_expert = None
    m_opt.model.layers[0].mlp.shared_expert_gate = None
    m_opt.model.layers[1].self_attn.q_norm = None
    assert generate_manifest_dict(m_opt)["schema_version"] == "weight_mapping"


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"model_config": SimpleNamespace(quantization="fp8")}, "Quantization"),
        ({"model_config": SimpleNamespace(quantization="awq")}, "Quantization"),
        (
            {
                "model_config": SimpleNamespace(
                    hf_config=SimpleNamespace(quantization_config={"a": 1})
                )
            },
            "Quantization",
        ),
        ({"vllm_config": SimpleNamespace(lora_config=object())}, "LoRA"),
        ({"vllm_config": SimpleNamespace(speculative_config=object())}, "Speculative"),
        ({"parallel_config": SimpleNamespace(pipeline_parallel_size=2)}, "PP"),
        ({"parallel_config": SimpleNamespace(prefill_context_parallel_size=2)}, "PCP"),
        ({"parallel_config": SimpleNamespace(enable_eplb=True)}, "EPLB"),
        (
            {
                "parallel_config": SimpleNamespace(
                    eplb_config=SimpleNamespace(num_redundant_experts=1)
                )
            },
            "EPLB",
        ),
    ],
)
def test_fail_closed_config_guards(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(NotImplementedError, match=match):
        generate_manifest(Qwen2ForCausalLM(), **kwargs)


def test_dcp_allowed_and_matches_dcp1() -> None:
    for tp_size, dcp_size in ((4, 2), (8, 4)):
        model = Qwen2ForCausalLM(tp_size=tp_size)
        pc_dcp1 = SimpleNamespace(
            tensor_parallel_size=tp_size,
            data_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_expert_parallel=False,
            enable_eplb=False,
            eplb_config=None,
        )
        pc_dcp = SimpleNamespace(
            tensor_parallel_size=tp_size,
            data_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=dcp_size,
            enable_expert_parallel=False,
            enable_eplb=False,
            eplb_config=None,
        )
        assert generate_manifest(model, parallel_config=pc_dcp) == generate_manifest(
            model, parallel_config=pc_dcp1
        )


def test_fail_closed_model_and_runtime_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    # Quantized dtype, method, scale param
    m = Qwen2ForCausalLM()
    m.model.layers[0].self_attn.o_proj.weight = nn.Parameter(
        torch.zeros(64, 64, dtype=torch.int8), requires_grad=False
    )
    with pytest.raises(NotImplementedError, match="Unsupported dtype"):
        generate_manifest(m)

    class VllmFp8LinearMethodTPU:
        pass

    m2 = Qwen2ForCausalLM()
    m2.model.layers[0].self_attn.o_proj.quant_method = VllmFp8LinearMethodTPU()
    with pytest.raises(NotImplementedError, match="Quantized method"):
        generate_manifest(m2)

    m_scale = nn.Module()
    layer = ReplicatedLinear(16, 16)
    layer.weight_scale = nn.Parameter(
        torch.ones(16, dtype=torch.float32), requires_grad=False
    )
    m_scale.proj = layer
    with pytest.raises(NotImplementedError, match="Quantization scale parameter"):
        generate_manifest(m_scale)

    # LoRA module, vision/MTP prefix, unrecognized nn.Linear, GQA head padding
    class ColumnParallelLinearWithLoRA(ColumnParallelLinear):
        pass

    m_lora = nn.Module()
    m_lora.proj = ColumnParallelLinearWithLoRA(16, 16)
    with pytest.raises(NotImplementedError, match="LoRA"):
        generate_manifest(m_lora)

    for attr in ("visual", "mtp"):
        mv = nn.Module()
        setattr(mv, attr, ReplicatedLinear(16, 16))
        with pytest.raises(NotImplementedError, match="vision/MTP"):
            generate_manifest(mv)

    m_unk = nn.Module()
    m_unk.unknown = nn.Linear(16, 16, bias=False)
    with pytest.raises(NotImplementedError, match="Unsupported layer"):
        generate_manifest(m_unk)

    m_gqa = Qwen2ForCausalLM(num_heads=8, num_kv_heads=2, tp_size=2)
    m_gqa.model.layers[0].self_attn.orig_total_num_heads = 7
    m_gqa.model.layers[0].self_attn.total_num_heads = 8
    with pytest.raises(NotImplementedError, match="zero-padding"):
        generate_manifest(m_gqa, tp_size=2)

    # RoutedExperts bias, swigluoai, non-divisible TP
    m_bias = Qwen3_5MoeForCausalLM(num_experts=2, moe_intermediate_size=64)
    m_bias.model.layers[0].mlp.experts.routed_experts = RoutedExperts(
        num_experts=2, hidden_size=64, intermediate_size=64, has_bias=True
    )
    with pytest.raises(NotImplementedError, match="bias"):
        generate_manifest(m_bias)

    m_swi = Qwen3_5MoeForCausalLM(num_experts=2, moe_intermediate_size=64)
    m_swi.model.layers[0].mlp.experts.routed_experts.activation = "swigluoai"
    with pytest.raises(NotImplementedError, match="swigluoai"):
        generate_manifest(m_swi)

    m_div = Qwen2ForCausalLM(intermediate_size=10, tp_size=1)
    m_div.model.layers[0].mlp.gate_up_proj.tp_size = 4
    with pytest.raises(ValueError, match="evenly divisible"):
        generate_manifest(m_div, tp_size=4)

    # Quantized GDN modules & unexpected packed_modules_mapping length
    m_gdn = nn.Module()
    proj = GdnColumnParallelLinear(
        input_size=16, num_k_heads=2, num_v_heads=2, d_k=4, d_v=4, include_z=True
    )
    proj.quant_method = VllmFp8LinearMethodTPU()
    m_gdn.in_proj_qkvz = proj
    with pytest.raises(NotImplementedError, match="Quantized method"):
        generate_manifest(m_gdn)

    m_gdn_pack = nn.Module()
    m_gdn_pack.packed_modules_mapping = {"in_proj_qkvz": ["a", "b", "c"]}
    m_gdn_pack.in_proj_qkvz = GdnColumnParallelLinear(
        input_size=16, num_k_heads=2, num_v_heads=2, d_k=4, d_v=4, include_z=True
    )
    with pytest.raises(NotImplementedError, match="packed_modules_mapping"):
        generate_manifest(m_gdn_pack)

    # hf_to_vllm_mapper non-prefix fields fail closed
    for mapper_attr in (
        "orig_to_new_substr",
        "orig_to_new_suffix",
        "orig_to_new_regex",
        "orig_to_new_renaming",
        "orig_to_new_stacked",
    ):
        m_map = Qwen2ForCausalLM()
        m_map.hf_to_vllm_mapper = SimpleNamespace(**{mapper_attr: {"a": "b"}})
        with pytest.raises(NotImplementedError, match=mapper_attr):
            generate_manifest(m_map)

    # Standard orig_to_new_stacked mirroring packed_modules_mapping succeeds
    # (matches real upstream Qwen2Model / LlamaModel / Qwen3_5Model).
    m_q2_stacked = Qwen2ForCausalLM(tp_size=2)
    m_q2_stacked.hf_to_vllm_mapper = SimpleNamespace(
        orig_to_new_stacked={
            ".q_proj": (".qkv_proj", "q"),
            ".k_proj": (".qkv_proj", "k"),
            ".v_proj": (".qkv_proj", "v"),
            ".gate_proj": (".gate_up_proj", 0),
            ".up_proj": (".gate_up_proj", 1),
        }
    )
    _assert_round_trip(
        generate_manifest(m_q2_stacked, tp_size=2), build_qwen2_hf_weights()
    )

    m_q35_stacked = Qwen3_5MoeForCausalLM()
    m_q35_stacked.hf_to_vllm_mapper = SimpleNamespace(
        orig_to_new_stacked={
            ".in_proj_qkv": (".in_proj_qkvz", (0, 1, 2)),
            ".in_proj_z": (".in_proj_qkvz", 3),
            ".in_proj_b": (".in_proj_ba", 0),
            ".in_proj_a": (".in_proj_ba", 1),
        }
    )
    assert generate_manifest_dict(m_q35_stacked)["schema_version"] == "weight_mapping"

    # Qwen3MoeForCausalLM-style same-parent scoped orig_to_new_stacked passes.
    m_q3moe_stacked = Qwen3_5MoeForCausalLM()
    m_q3moe_stacked.hf_to_vllm_mapper = SimpleNamespace(
        orig_to_new_stacked={
            ".q_proj": (".qkv_proj", "q"),
            ".k_proj": (".qkv_proj", "k"),
            ".v_proj": (".qkv_proj", "v"),
            ".mlp.gate_proj": (".mlp.gate_up_proj", 0),
            ".mlp.up_proj": (".mlp.gate_up_proj", 1),
            ".shared_expert.gate_proj": (".shared_expert.gate_up_proj", 0),
            ".shared_expert.up_proj": (".shared_expert.gate_up_proj", 1),
        }
    )
    assert generate_manifest_dict(m_q3moe_stacked)["schema_version"] == "weight_mapping"

    # TpuGateLinear (bf16, UnquantizedLinearMethod) passes; fp32 _TpuGateLinearMethod
    # or cached _bf16x3_weight buffer fails closed.
    class TpuGateLinear(ReplicatedLinear):
        def __init__(self, out_dim: int, in_dim: int) -> None:
            super().__init__(out_dim, in_dim)
            self.allow_tpu_bf16x3_router_gemm = False
            self._bf16x3_weight = None

    class _TpuGateLinearMethod:
        pass

    m_tpu_gate = Qwen3_5MoeForCausalLM()
    gate = m_tpu_gate.model.layers[0].mlp.gate
    tpu_gate = TpuGateLinear(gate.weight.shape[0], gate.weight.shape[1])
    tpu_gate.weight.data.copy_(gate.weight.data)
    m_tpu_gate.model.layers[0].mlp.gate = tpu_gate
    assert generate_manifest_dict(m_tpu_gate)["schema_version"] == "weight_mapping"

    tpu_gate.quant_method = _TpuGateLinearMethod()
    with pytest.raises(NotImplementedError, match="_TpuGateLinearMethod"):
        generate_manifest(m_tpu_gate)

    tpu_gate.quant_method = None
    tpu_gate.allow_tpu_bf16x3_router_gemm = True
    tpu_gate._bf16x3_weight = torch.zeros(
        3, gate.weight.shape[0], gate.weight.shape[1], dtype=torch.bfloat16
    )
    with pytest.raises(NotImplementedError, match="_bf16x3_weight"):
        generate_manifest(m_tpu_gate)

    # Uncovered, reordered, partial, fan-out, non-contiguous, cross-module, or
    # malformed orig_to_new_stacked entries still fail closed.
    for bad_stacked in (
        {".foo_proj": (".unknown_fused", 0)},
        {".gate_proj": (".gate_up_proj", 1), ".up_proj": (".gate_up_proj", 0)},
        {".gate_proj": (".gate_up_proj", 0)},
        {".gate_proj": (".gate_up_proj", [0, 1])},
        {".in_proj_qkv": (".in_proj_qkvz", (0, 2)), ".in_proj_z": (".in_proj_qkvz", 1)},
        {"layers.0.self_attn.q_proj.": ("layers.0.self_attn.qkv_proj.", "q")},
        {
            ".mlp.gate_proj": (".other.gate_up_proj", 0),
            ".mlp.up_proj": (".other.gate_up_proj", 1),
        },
        {"..gate_proj": ("..gate_up_proj", 0), "..up_proj": ("..gate_up_proj", 1)},
    ):
        m_bad_stacked = Qwen3_5MoeForCausalLM()
        m_bad_stacked.hf_to_vllm_mapper = SimpleNamespace(
            orig_to_new_stacked=bad_stacked
        )
        with pytest.raises(NotImplementedError, match="orig_to_new_stacked"):
            generate_manifest(m_bad_stacked)

    # QKVParallelLinear v_head_size != head_size and output-width mismatch fail fast
    m_vhs = Qwen2ForCausalLM()
    m_vhs.model.layers[0].self_attn.qkv_proj.v_head_size = (
        m_vhs.model.layers[0].self_attn.qkv_proj.head_size * 2
    )
    with pytest.raises(NotImplementedError, match="v_head_size"):
        generate_manifest(m_vhs)

    m_bad_qkv = Qwen2ForCausalLM()
    qkv = m_bad_qkv.model.layers[0].self_attn.qkv_proj
    qkv.weight = torch.nn.Parameter(
        torch.zeros(qkv.weight.shape[0], qkv.weight.shape[1] + 8, dtype=torch.bfloat16)
    )
    with pytest.raises(ValueError, match="parameter output width"):
        generate_manifest(m_bad_qkv)

    # Explicit ep_size / dp_size disagreeing with live MoE layer fail fast
    m_moe_cfg = Qwen3_5MoeForCausalLM(tp_size=2, ep_size=2, moe_tp_size=1)
    with pytest.raises(ValueError, match="explicit ep_size=64"):
        generate_manifest(m_moe_cfg, tp_size=2, ep_size=64)
    with pytest.raises(ValueError, match="explicit dp_size=7"):
        generate_manifest(m_moe_cfg, tp_size=2, dp_size=7)

    # Runtime guards: _tpu_dp_vocab, placement, fused shared, env var
    m_vocab = Qwen2ForCausalLM()
    m_vocab.model.embed_tokens._tpu_dp_vocab = True
    with pytest.raises(NotImplementedError, match="_tpu_dp_vocab"):
        generate_manifest(m_vocab)

    m_place = Qwen3_5MoeForCausalLM(num_experts=2, moe_intermediate_size=64)
    m_place.model.layers[
        0
    ].mlp.experts.routed_experts.expert_placement_strategy = "round_robin"
    with pytest.raises(NotImplementedError, match="expert_placement_strategy"):
        generate_manifest(m_place)

    m_fused = Qwen3_5MoeForCausalLM(num_experts=2, moe_intermediate_size=64)
    m_fused.model.layers[
        0
    ].mlp.experts.routed_experts.expert_map_manager = SimpleNamespace(
        num_fused_shared_experts=1
    )
    with pytest.raises(NotImplementedError, match="fused shared experts"):
        generate_manifest(m_fused)

    monkeypatch.setenv("TPU_EXPERT_PLACEMENT", "round_robin")
    with pytest.raises(NotImplementedError, match="TPU_EXPERT_PLACEMENT"):
        generate_manifest(Qwen2ForCausalLM())


def test_equal_width_gdn_in_proj_qkvz_tp2_round_trip() -> None:
    """Equal-width GDN in_proj_qkvz at TP=2 stays invertible (no mixed tmp/real)."""
    from tests.weight_sync._fakes import GdnColumnParallelLinear

    class _EqualWidthGdnModel(torch.nn.Module):
        packed_modules_mapping = {"in_proj_qkvz": ["in_proj_qkv", "in_proj_z"]}

        def __init__(self) -> None:
            super().__init__()
            self.in_proj_qkvz = GdnColumnParallelLinear(
                input_size=16,
                num_k_heads=2,
                num_v_heads=2,
                d_k=4,
                d_v=4,
                include_z=True,
                tp_size=2,
                flipped=True,
            )

    model = _EqualWidthGdnModel()
    manifest_json = generate_manifest(model, tp_size=2)
    hf = {
        "in_proj_qkv.weight": torch.arange(24 * 16, dtype=torch.bfloat16).reshape(
            24, 16
        ),
        "in_proj_z.weight": torch.arange(
            24 * 16, 32 * 16, dtype=torch.bfloat16
        ).reshape(8, 16),
    }
    converted = _assert_round_trip(manifest_json, hf)
    assert converted["in_proj_qkvz.weight"].shape == (16, 32)


def test_tpu_fused_rmsnorm_matches_rmsnorm_manifest_rule() -> None:
    """OOT `TpuFusedRMSNorm` emits the same replicated norm rule as `RMSNorm`."""

    class TpuFusedRMSNorm(torch.nn.Module):
        def __init__(self, weight: torch.nn.Parameter) -> None:
            super().__init__()
            self.weight = weight

    base = Qwen2ForCausalLM()
    with_oot = Qwen2ForCausalLM()
    orig = with_oot.model.layers[0].post_attention_layernorm
    with_oot.model.layers[0].post_attention_layernorm = TpuFusedRMSNorm(orig.weight)

    assert generate_manifest(with_oot) == generate_manifest(base)


def test_transformers_backend_mapper_and_tp_aware_rmsnorm() -> None:
    """Transformers-backend regex normalization and TPAwareRMSNorm round-trip."""

    class TPAwareRMSNorm(nn.Module):
        def __init__(self, hidden_size: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.bfloat16))
            self.tp_size = 2

    m = Qwen2ForCausalLM(tp_size=2)
    m.model.base_model_prefix = "model"
    m.model.norm = TPAwareRMSNorm(m.model.norm.weight.shape[0])
    m.hf_to_vllm_mapper = SimpleNamespace(
        orig_to_new_regex={
            re.compile(r"^(?!model\.)((embed_tokens|layers|norm).*)"): r"model.\1",
            re.compile(r"^(model\.)((?!embed_tokens|layers|norm).+)"): r"\2",
            re.compile(r"^model\.(.+\.)*(lm_head.+)"): r"\2",
            re.compile(r"(?<!\.attn)\.attn\.([qkv]_(?:scale|zero_point))$"): (
                r".attn.attn.\1"
            ),
        },
        orig_to_new_stacked={
            "model.layers.0.self_attn.q_proj": (
                "model.layers.0.self_attn.qkv_proj",
                "q",
            ),
            "model.layers.0.self_attn.k_proj": (
                "model.layers.0.self_attn.qkv_proj",
                "k",
            ),
            "model.layers.0.self_attn.v_proj": (
                "model.layers.0.self_attn.qkv_proj",
                "v",
            ),
            "model.layers.0.mlp.gate_proj": ("model.layers.0.mlp.gate_up_proj", 0),
            "model.layers.0.mlp.up_proj": ("model.layers.0.mlp.gate_up_proj", 1),
        },
    )
    _assert_round_trip(generate_manifest(m, tp_size=2), build_qwen2_hf_weights())

    # Non-"model" base_model_prefix inverts "model." -> "<bmp>."
    m_bmp = Qwen2ForCausalLM(tp_size=1)
    m_bmp.model.base_model_prefix = "transformer"
    m_bmp.hf_to_vllm_mapper = SimpleNamespace(
        orig_to_new_regex={
            re.compile(r"^transformer\.(.+)"): r"model.\1",
            re.compile(r"^(?!model\.)((embed_tokens|layers|norm).*)"): r"model.\1",
            re.compile(r"^(model\.)((?!embed_tokens|layers|norm).+)"): r"\2",
            re.compile(r"^model\.(.+\.)*(lm_head.+)"): r"\2",
        },
    )
    hf_bmp = {
        ("transformer." + k[len("model.") :] if k.startswith("model.") else k): v
        for k, v in build_qwen2_hf_weights().items()
    }
    _assert_round_trip(generate_manifest(m_bmp, tp_size=1), hf_bmp)

    # Mismatched base_model_prefix or conflicting orig_to_new_prefix fails closed
    for bad_bmp in ("model", "backbone"):
        m_bad_bmp = Qwen2ForCausalLM()
        m_bad_bmp.model.base_model_prefix = bad_bmp
        m_bad_bmp.hf_to_vllm_mapper = SimpleNamespace(
            orig_to_new_regex={re.compile(r"^transformer\.(.+)"): r"model.\1"}
        )
        with pytest.raises(NotImplementedError, match="orig_to_new_regex"):
            generate_manifest(m_bad_bmp)

    m_conflict = Qwen2ForCausalLM()
    m_conflict.model.base_model_prefix = "transformer"
    m_conflict.hf_to_vllm_mapper = SimpleNamespace(
        orig_to_new_prefix={"other.": "model."},
        orig_to_new_regex={re.compile(r"^transformer\.(.+)"): r"model.\1"},
    )
    with pytest.raises(NotImplementedError, match="Conflicting prefix inversion"):
        generate_manifest(m_conflict)

    # Non-pattern objects with a `.pattern` attribute fail closed.
    class _FakePattern:
        pattern = r"^model\.(.+\.)*(lm_head.+)"

    m_fake_pat = Qwen2ForCausalLM()
    m_fake_pat.hf_to_vllm_mapper = SimpleNamespace(
        orig_to_new_regex={_FakePattern(): r"\2"}
    )
    with pytest.raises(NotImplementedError, match="orig_to_new_regex"):
        generate_manifest(m_fake_pat)


def test_transformers_legacy_orig_to_new_renaming(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Legacy Transformers WeightRenaming entries pass; model-specific ones fail."""
    import sys

    class _WeightRenaming:
        def __init__(self, src: list[str], dst: list[str]) -> None:
            self.source_patterns = src
            self.target_patterns = dst

    legacy_gamma = _WeightRenaming([r"LayerNorm\.gamma"], ["LayerNorm.weight"])
    custom_rename = _WeightRenaming([r"\.block_sparse_moe\."], [".mlp."])

    fake_conv = SimpleNamespace(
        WeightRenaming=_WeightRenaming,
        get_model_conversion_mapping=lambda _model, *, add_legacy=True: (
            [legacy_gamma, custom_rename] if add_legacy else [custom_rename]
        ),
    )
    fake_pkg = SimpleNamespace(conversion_mapping=fake_conv)
    monkeypatch.setitem(sys.modules, "transformers", fake_pkg)
    monkeypatch.setitem(sys.modules, "transformers.conversion_mapping", fake_conv)

    m_ok = Qwen2ForCausalLM()
    m_ok.hf_to_vllm_mapper = SimpleNamespace(orig_to_new_renaming=[legacy_gamma])
    _assert_round_trip(generate_manifest(m_ok), build_qwen2_hf_weights())

    m_bad = Qwen2ForCausalLM()
    m_bad.hf_to_vllm_mapper = SimpleNamespace(
        orig_to_new_renaming=[legacy_gamma, custom_rename]
    )
    with pytest.raises(NotImplementedError, match="orig_to_new_renaming"):
        generate_manifest(m_bad)

    boom = RuntimeError("broken transformers mapping")

    def _raise_mapping(_model, *, add_legacy=True):
        raise boom

    broken_conv = SimpleNamespace(
        WeightRenaming=_WeightRenaming,
        get_model_conversion_mapping=_raise_mapping,
    )
    broken_pkg = SimpleNamespace(conversion_mapping=broken_conv)
    monkeypatch.setitem(sys.modules, "transformers", broken_pkg)
    monkeypatch.setitem(sys.modules, "transformers.conversion_mapping", broken_conv)

    with pytest.raises(NotImplementedError, match="could not be verified") as exc_info:
        generate_manifest(m_ok)
    assert exc_info.value.__cause__ is boom

    m_conv = Qwen2ForCausalLM()
    m_conv.weight_converters = [object()]
    with pytest.raises(NotImplementedError, match="weight_converters"):
        generate_manifest(m_conv)

    m_vlm_conv = Qwen2ForCausalLM()
    m_vlm_conv.language_model = SimpleNamespace(weight_converters=[object()])
    with pytest.raises(NotImplementedError, match="weight_converters"):
        generate_manifest(m_vlm_conv)


def test_transformers_legacy_orig_to_new_renaming_real_transformers() -> None:
    """Verify `_validate_orig_to_new_renaming` against real Transformers APIs."""
    from transformers import Qwen2Config, Qwen2Model
    from transformers.conversion_mapping import (
        WeightRenaming,
        get_model_conversion_mapping,
    )

    from vllm_torchtpu.weight_sync.manifest_generator import (
        _renaming_key,
        _validate_orig_to_new_renaming,
    )

    hf_model = Qwen2Model(
        Qwen2Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
    )
    non_legacy_keys = {
        k
        for m in get_model_conversion_mapping(hf_model, add_legacy=False)
        if isinstance(m, WeightRenaming) and (k := _renaming_key(m)) is not None
    }
    legacy_entries = [
        m
        for m in get_model_conversion_mapping(hf_model, add_legacy=True)
        if isinstance(m, WeightRenaming)
        and (k := _renaming_key(m)) is not None
        and k not in non_legacy_keys
    ]
    assert legacy_entries
    _validate_orig_to_new_renaming(legacy_entries, SimpleNamespace(model=hf_model))


def test_transformers_orig_to_new_regex_real_vllm() -> None:
    """Verify `_validate_and_invert_orig_to_new_regex` against real vLLM regexes."""
    from transformers import Qwen2Config, Qwen2Model
    from vllm.model_executor.models.transformers.base import (
        NESTED_ATTN_SCALE_MAPPER,
        Base,
    )

    from vllm_torchtpu.weight_sync.manifest_generator import (
        _validate_and_invert_orig_to_new_regex,
    )

    assert NESTED_ATTN_SCALE_MAPPER.orig_to_new_regex
    assert (
        _validate_and_invert_orig_to_new_regex(
            NESTED_ATTN_SCALE_MAPPER.orig_to_new_regex,
            SimpleNamespace(model=None),
        )
        == []
    )

    for bmp, expected in [
        ("model", []),
        ("transformer", [("model.", "transformer.")]),
    ]:
        hf_model = Qwen2Model(
            Qwen2Config(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
            )
        )
        hf_model.base_model_prefix = bmp
        wrapper = Base.__new__(Base)
        torch.nn.Module.__init__(wrapper)
        wrapper.model = hf_model
        wrapper.config = hf_model.config
        wrapper._create_hf_to_vllm_mapper()
        assert wrapper.hf_to_vllm_mapper.orig_to_new_regex
        assert (
            _validate_and_invert_orig_to_new_regex(
                wrapper.hf_to_vllm_mapper.orig_to_new_regex,
                wrapper,
            )
            == expected
        )
