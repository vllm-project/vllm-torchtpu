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
"""Unit and numerical tests for GLM-5.4 Route A support in vLLM TorchTPU."""

from __future__ import annotations

import pickle
import sys
import types
from types import SimpleNamespace
from unittest.mock import sentinel

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm_torchtpu.layers.adapter.cp_mla_attention import (
    merge_attn_lse_pair,
    merge_rank0_window_lse,
)
from vllm_torchtpu.models.glm_loop.kv_config import GlmLoopKVCacheOptions
from vllm_torchtpu.models.glm_loop.layout import (
    check_glm_loop_gate_weights,
    compute_glm_loop_damp_beta,
    expand_glm_loop_config,
    remap_glm_loop_weight_name,
    resolve_glm_loop_layout,
)


def _glm54_indexer_types() -> list[str]:
    types = ["full", "full", "full"]
    for i in range(3, 78):
        types.append("full" if (i - 2) % 4 == 0 else "shared")
    return types


def test_glm54_layout_expansion_and_weight_remapping() -> None:
    cfg = SimpleNamespace(
        num_hidden_layers=78,
        loop_prelude_layers=26,
        loop_layers=28,
        loop_cycles=2,
        loop_coda_layers=24,
        index_topk=2048,
        loop_swa_window=128,
        indexer_types=_glm54_indexer_types(),
        quantization_config={
            "quant_method": "fp8",
            "ignored_layers": [
                "model.language_model.layers.26.mlp.gate",
                "model.layers.54.self_attn.kv_a_proj_with_mqa",
                "lm_head",
            ],
        },
    )
    layout = expand_glm_loop_config(cfg)
    # Idempotency check
    layout2 = expand_glm_loop_config(cfg)
    assert layout == layout2
    assert cfg.num_hidden_layers == 106
    assert cfg.loop_physical_num_hidden_layers == 78
    assert layout.region_boundaries == (26, 54, 82)
    assert len(cfg.index_topk_pattern) == 106
    # Cycle 1 slots (54..81) must all skip indexer
    assert set(cfg.index_topk_pattern[54:82]) == {"S"}
    # Coda slot 82 corresponds to physical layer 54 (index 54 -> (54-2)%4 == 0 -> F)
    assert cfg.index_topk_pattern[82] == "F"
    # Quantization exclusion expanded to Cycle 0 (26), Cycle 1 (54), and Coda (82)
    ignored = set(cfg.quantization_config["ignored_layers"])
    assert "model.layers.26.mlp.gate" in ignored
    assert "model.layers.54.mlp.gate" in ignored
    assert "model.layers.82.self_attn.kv_a_proj_with_mqa" in ignored

    # Weight remapping boundary checks
    assert (
        remap_glm_loop_weight_name("model.layers.0.input_layernorm.weight", layout)
        == "model.layers.0.input_layernorm.weight"
    )
    assert remap_glm_loop_weight_name("model.layers.53.mlp.gate.weight", layout) == (
        "model.layers.53.mlp.gate.weight"
    )
    assert remap_glm_loop_weight_name("model.layers.54.mlp.gate.weight", layout) == (
        "model.layers.82.mlp.gate.weight"
    )
    assert remap_glm_loop_weight_name("model.layers.77.mlp.gate.weight", layout) == (
        "model.layers.105.mlp.gate.weight"
    )
    # MTP layer 78 MUST be dropped before coda shift
    assert remap_glm_loop_weight_name("model.layers.78.eh_proj.weight", layout) is None
    assert remap_glm_loop_weight_name("loop_region_gate_1_0.weight", layout) == (
        "model.loop_damp_gates.0.weight"
    )
    assert remap_glm_loop_weight_name("loop_region_gate_1_1.bias", layout) == (
        "model.loop_damp_gates.1.bias"
    )

    good_gates = [
        "model.loop_damp_gates.0.weight",
        "model.loop_damp_gates.0.bias",
        "model.loop_damp_gates.1.weight",
        "model.loop_damp_gates.1.bias",
    ]
    check_glm_loop_gate_weights(layout, good_gates)
    with pytest.raises(RuntimeError, match="missing damp gates"):
        check_glm_loop_gate_weights(layout, good_gates[:-1])


def test_glm54_cropped_slot_buffers_and_aliases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check actual Top-K storage and Cycle 1 source links without allocating MoE."""
    from scripts.glm54_bench.prepare import build_config
    from vllm_torchtpu.models.glm_loop import layers as glm_layers

    cfg = SimpleNamespace(**build_config())
    layout = expand_glm_loop_config(cfg)
    shared = torch.empty((2, cfg.index_topk), dtype=torch.int32, device="cpu")

    def make_source(*, topk_indices_buffer, **kwargs):
        return SimpleNamespace(
            hidden_size=cfg.hidden_size,
            routed_scaling_factor=1.0,
            self_attn=SimpleNamespace(topk_indices_buffer=topk_indices_buffer),
            input_layernorm=nn.Identity(),
            post_attention_layernorm=nn.Identity(),
            mlp=nn.Identity(),
        )

    # Keep the real later-cycle decoder so it binds the source modules itself.
    monkeypatch.setattr(glm_layers, "DeepseekV2DecoderLayer", make_source)
    monkeypatch.setattr(glm_layers, "DeepseekV2MLAAttention", SimpleNamespace)
    monkeypatch.setattr(glm_layers, "GlmLoopLaterCycleMLAAttention", SimpleNamespace)
    builder = glm_layers.GlmLoopSlotBuilder(sentinel.vllm_config, cfg, layout, shared)
    layers = [builder.build(f"model.layers.{i}") for i in range(cfg.num_hidden_layers)]
    assert len(layers) == 18
    buffers = [layer.self_attn.topk_indices_buffer for layer in layers]
    # Original layers 26 and 30 anchor separate Top-K tables for both cycles.
    anchor26, anchor30 = buffers[4], buffers[8]
    assert len({b.data_ptr() for b in (shared, anchor26, anchor30)}) == 3
    for i in (0, 1, 2, 3, 16, 17):
        assert buffers[i] is shared
    for i in (4, 5, 6, 7, 10, 11, 12, 13):
        assert buffers[i] is anchor26
    for i in (8, 9, 14, 15):
        assert buffers[i] is anchor30
    for i in range(6):
        src, dst = layers[4 + i], layers[10 + i]
        assert dst.self_attn.source is src.self_attn
        assert dst.mlp is src.mlp
        assert dst.input_layernorm is src.input_layernorm
        assert dst.post_attention_layernorm is src.post_attention_layernorm


def test_kv_cache_options_toggle() -> None:
    cfg_default = SimpleNamespace(additional_config={})
    assert GlmLoopKVCacheOptions.from_vllm_config(cfg_default).swa is True
    cfg_false = SimpleNamespace(additional_config={"loop_kv_cache_swa": False})
    assert GlmLoopKVCacheOptions.from_vllm_config(cfg_false).swa is False
    cfg_bad = SimpleNamespace(additional_config={"loop_kv_cache_swa": "yes"})
    with pytest.raises(ValueError, match="must be a boolean"):
        GlmLoopKVCacheOptions.from_vllm_config(cfg_bad)


@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64], ids=str
)
@torch.no_grad()
def test_damp_beta_matches_default_rms_norm(dtype: torch.dtype) -> None:
    hidden_size = 8
    gate = nn.Linear(hidden_size, 1, bias=False, dtype=dtype)
    gate.weight.fill_(1 / hidden_size)
    levels = torch.tensor([0.0, 0.01, 0.1, 1.0, 1e-8], dtype=dtype)
    random_rows = torch.randn(
        4, hidden_size, dtype=dtype, generator=torch.Generator().manual_seed(17)
    )
    x = torch.cat((levels[:, None].expand(-1, hidden_size), random_rows))

    expected = torch.sigmoid(gate(F.rms_norm(x, (hidden_size,), eps=None)))
    actual = compute_glm_loop_damp_beta(gate, x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=torch.finfo(dtype).eps)
    if dtype == torch.bfloat16:
        # The 0.01 row gives 0.52734375 with BF16 epsilon.
        assert actual[1].item() == expected[1].item() == 0.73046875


def test_damp_beta_matches_fp32_reference() -> None:
    rng = np.random.default_rng(17)
    x_np = rng.standard_normal((16, 128)).astype(np.float32)
    w_np = rng.standard_normal((1, 128)).astype(np.float32) * 0.1
    b_np = rng.standard_normal((1,)).astype(np.float32) * 0.2

    eps = float(torch.finfo(torch.float32).eps)
    rms = np.sqrt(np.mean(x_np * x_np, axis=-1, keepdims=True) + eps)
    ref = 1.0 / (1.0 + np.exp(-((x_np / rms) @ w_np.T + b_np)))

    gate = nn.Linear(128, 1, bias=True)
    with torch.no_grad():
        gate.weight.copy_(torch.from_numpy(w_np))
        gate.bias.copy_(torch.from_numpy(b_np))
    got = compute_glm_loop_damp_beta(gate, torch.from_numpy(x_np)).detach().numpy()
    np.testing.assert_allclose(got, ref, atol=1e-5, rtol=1e-5)

    # Also verify BF16 stays within 1.5 ULP (~5e-3; 0.5 ULP at [0.5, 1) is 3.9e-3)
    gate_bf16 = gate.to(torch.bfloat16)
    with torch.no_grad():
        got_bf16 = (
            compute_glm_loop_damp_beta(
                gate_bf16, torch.from_numpy(x_np).to(torch.bfloat16)
            )
            .float()
            .numpy()
        )
    assert np.max(np.abs(got_bf16 - ref)) < 5e-3


def test_dual_bank_lse_merge_and_dcp2_rank0_equivalence() -> None:
    """Verify Dual-Bank LSE merge (with overlapping tokens) and DCP2 rank-0 merge."""
    rng = np.random.default_rng(2026)
    T, H, D, V = 6, 8, 32, 24
    scale = D**-0.5
    q = rng.standard_normal((T, H, D)).astype(np.float32)
    # Prefix bank split across DCP rank 0 (6 keys) and rank 1 (6 keys)
    k_p0 = rng.standard_normal((T, 6, D)).astype(np.float32)
    v_p0 = rng.standard_normal((T, 6, V)).astype(np.float32)
    k_p1 = rng.standard_normal((T, 6, D)).astype(np.float32)
    v_p1 = rng.standard_normal((T, 6, V)).astype(np.float32)
    # Window bank overlaps 2 keys with prefix bank (not deduplicated, per spec!)
    k_win = np.concatenate(
        [k_p0[:, :2, :], rng.standard_normal((T, 4, D)).astype(np.float32)], axis=1
    )
    v_win = np.concatenate(
        [v_p0[:, :2, :], rng.standard_normal((T, 4, V)).astype(np.float32)], axis=1
    )

    def _bank_attn(q_, k_, v_):
        scores = np.einsum("thd,tkd->thk", q_, k_) * scale
        m = np.max(scores, axis=-1, keepdims=True)
        ex = np.exp(scores - m)
        denom = np.sum(ex, axis=-1, keepdims=True)
        out = np.einsum("thk,tkv->thv", ex / denom, v_)
        lse = (m + np.log(denom)).squeeze(-1)
        return out, lse

    # Exact unified softmax over [prefix_rank0, prefix_rank1, window]
    k_all = np.concatenate([k_p0, k_p1, k_win], axis=1)
    v_all = np.concatenate([v_p0, v_p1, v_win], axis=1)
    exact_out, exact_lse = _bank_attn(q, k_all, v_all)

    o_p0, l_p0 = _bank_attn(q, k_p0, v_p0)
    o_p1, l_p1 = _bank_attn(q, k_p1, v_p1)
    o_win, l_win = _bank_attn(q, k_win, v_win)

    # Simulate DCP2 with BOTH Python int rank and 0-d bool tensor (graph-identical path)
    for use_tensor_flag in (False, True):
        flag0: int | torch.Tensor = (
            torch.tensor(True, dtype=torch.bool) if use_tensor_flag else 0
        )
        flag1: int | torch.Tensor = (
            torch.tensor(False, dtype=torch.bool) if use_tensor_flag else 1
        )
        r0_o, r0_l = merge_rank0_window_lse(
            flag0,
            torch.from_numpy(o_p0),
            torch.from_numpy(l_p0),
            torch.from_numpy(o_win),
            torch.from_numpy(l_win),
        )
        r1_o, r1_l = merge_rank0_window_lse(
            flag1,
            torch.from_numpy(o_p1),
            torch.from_numpy(l_p1),
            torch.from_numpy(o_win),
            torch.from_numpy(l_win),
        )
        # Cross-rank DCP combine
        combined_o, combined_l = merge_attn_lse_pair(r0_o, r0_l, r1_o, r1_l)
        np.testing.assert_allclose(combined_o.numpy(), exact_out, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(combined_l.numpy(), exact_lse, atol=1e-5, rtol=1e-5)

    # Both the empty prefix and the masked window can contain undefined values.
    l_p0_empty = np.full_like(l_p0, -np.inf)
    exact_no_p0, lse_no_p0 = _bank_attn(
        q, np.concatenate([k_p1, k_win], axis=1), np.concatenate([v_p1, v_win], axis=1)
    )
    r0_o, r0_l = merge_rank0_window_lse(
        torch.tensor(True),
        torch.full_like(torch.from_numpy(o_p0), torch.nan),
        torch.from_numpy(l_p0_empty),
        torch.from_numpy(o_win),
        torch.from_numpy(l_win),
    )
    r1_o, r1_l = merge_rank0_window_lse(
        torch.tensor(False),
        torch.from_numpy(o_p1),
        torch.from_numpy(l_p1),
        torch.full_like(torch.from_numpy(o_win), torch.nan),
        torch.from_numpy(l_win),
    )
    torch.testing.assert_close(r1_o, torch.from_numpy(o_p1))
    combined_o, combined_l = merge_attn_lse_pair(r0_o, r0_l, r1_o, r1_l)
    np.testing.assert_allclose(combined_o.numpy(), exact_no_p0, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(combined_l.numpy(), lse_no_p0, atol=1e-5, rtol=1e-5)


def test_dual_bank_empty_heads_return_zero_and_negative_infinity() -> None:
    out = torch.tensor([[[torch.nan], [2.0]]], dtype=torch.bfloat16)
    lse = torch.tensor([[-torch.inf, 0.0]])
    merged, merged_lse = merge_attn_lse_pair(out, lse, out, lse)
    torch.testing.assert_close(merged, torch.tensor([[[0.0], [2.0]]], dtype=out.dtype))
    torch.testing.assert_close(merged_lse, torch.logaddexp(lse, lse))


@pytest.mark.parametrize("input_scale", [1.0, 0.01])
def test_small_scale_glm_loop_forward_numerical_parity(input_scale: float) -> None:
    """Small-scale end-to-end GlmLoop forward (P=2, L=2, K=2, C=2 -> 8 slots)
    with weight sharing, Cycle 1 Dual-Bank Attention (Bank A Top-K + Bank B SWA),
    and region damp gates compared against an independent FP32 NumPy reference."""
    rng = np.random.default_rng(54)
    P, L, K, C = 2, 2, 2, 2
    phys_layers = P + L + C
    T, H, D, window, topk = 10, 32, 16, 4, 6
    scale = D**-0.5

    # Physical weights: Q/K/V/O + FFN per physical layer, plus 2 damp gates
    Wq = [
        rng.standard_normal((H, D)).astype(np.float32) * 0.1 for _ in range(phys_layers)
    ]
    Wk = [
        rng.standard_normal((H, D)).astype(np.float32) * 0.1 for _ in range(phys_layers)
    ]
    Wv = [
        rng.standard_normal((H, H)).astype(np.float32) * 0.1 for _ in range(phys_layers)
    ]
    Wff = [
        rng.standard_normal((H, H)).astype(np.float32) * 0.05
        for _ in range(phys_layers)
    ]
    gates_np = [
        (
            rng.standard_normal((1, H)).astype(np.float32) * 0.15,
            rng.standard_normal((1,)).astype(np.float32) * 0.1,
        )
        for _ in range(K)
    ]
    x0 = rng.standard_normal((T, H)).astype(np.float32) * input_scale
    # Deterministic causal Top-K indices per Cycle 0 slot (prefix indices <= pos)
    topk_per_slot = {}
    for s in range(P + L):
        idx = np.full((T, topk), -1, dtype=np.int32)
        for t in range(T):
            avail = np.arange(t + 1, dtype=np.int32)
            chosen = avail if len(avail) <= topk else avail[-topk:]
            idx[t, : len(chosen)] = chosen
        topk_per_slot[s] = idx

    cfg = SimpleNamespace(
        loop_prelude_layers=P,
        loop_layers=L,
        loop_cycles=K,
        loop_coda_layers=C,
        index_topk=topk,
        loop_swa_window=window,
    )
    layout = resolve_glm_loop_layout(cfg)

    def _single_bank(q, k_cache, v_cache, indices):
        out = np.zeros((T, H), dtype=np.float32)
        lse = np.full((T,), -np.inf, dtype=np.float32)
        for t in range(T):
            valid = indices[t][indices[t] >= 0]
            if len(valid) == 0:
                continue
            sc = (q[t] @ k_cache[valid].T) * scale
            m = np.max(sc)
            ex = np.exp(sc - m)
            denom = np.sum(ex)
            out[t] = (ex / denom) @ v_cache[valid]
            lse[t] = m + np.log(denom)
        return out, lse

    # 1. Independent FP32 NumPy reference
    h_ref = x0.copy()
    kv_cache_ref: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    eps = float(torch.finfo(torch.float32).eps)
    for s in range(P):
        q, k, v = h_ref @ Wq[s], h_ref @ Wk[s], h_ref @ Wv[s]
        kv_cache_ref[s] = (k, v)
        attn, _ = _single_bank(q, k, v, topk_per_slot[s])
        h_ref = h_ref + attn + (h_ref + attn) @ Wff[s]

    for c in range(K):
        cin = h_ref.copy()
        w_g, b_g = gates_np[c]
        rms = np.sqrt(np.mean(cin * cin, axis=-1, keepdims=True) + eps)
        beta = 1.0 / (1.0 + np.exp(-((cin / rms) @ w_g.T + b_g)))
        for offset in range(L):
            slot = P + c * L + offset
            p_idx = layout.effective_to_physical[slot]
            q, k, v = h_ref @ Wq[p_idx], h_ref @ Wk[p_idx], h_ref @ Wv[p_idx]
            kv_cache_ref[slot] = (k, v)
            if c == 0:
                attn, _ = _single_bank(q, k, v, topk_per_slot[slot])
            else:
                src_slot = P + offset
                src_k, src_v = kv_cache_ref[src_slot]
                # Exact concatenated [Bank A (Cycle 0 topk), Bank B (Cycle 1 SWA)]
                attn = np.zeros((T, H), dtype=np.float32)
                for t in range(T):
                    a_idx = topk_per_slot[src_slot][t]
                    a_idx = a_idx[a_idx >= 0]
                    b_idx = np.array(
                        [t - j for j in range(window) if t - j >= 0], dtype=np.int32
                    )
                    k_cat = np.concatenate([src_k[a_idx], k[b_idx]], axis=0)
                    v_cat = np.concatenate([src_v[a_idx], v[b_idx]], axis=0)
                    sc = (q[t] @ k_cat.T) * scale
                    sc -= np.max(sc)
                    pr = np.exp(sc) / np.sum(np.exp(sc))
                    attn[t] = pr @ v_cat
            h_ref = h_ref + attn + (h_ref + attn) @ Wff[p_idx]
        h_ref = cin + beta * (h_ref - cin)

    for offset in range(C):
        slot = P + K * L + offset
        p_idx = layout.effective_to_physical[slot]
        q, k, v = h_ref @ Wq[p_idx], h_ref @ Wk[p_idx], h_ref @ Wv[p_idx]
        attn, _ = _single_bank(q, k, v, topk_per_slot[P + L - 1])
        h_ref = h_ref + attn + (h_ref + attn) @ Wff[p_idx]

    # 2. Torch execution via compute_glm_loop_damp_beta + merge_attn_lse_pair
    # Verify both exact FP32 algebraic parity (< 1e-4) and BF16 stability (< 5e-2).
    win_idx = np.full((T, window), -1, dtype=np.int32)
    for t in range(T):
        for j in range(window):
            if t - j >= 0:
                win_idx[t, j] = t - j

    for dtype, atol, rtol in (
        (torch.float32, 1e-4, 1e-4),
        (torch.bfloat16, 1e-1, 5e-2),
    ):
        with torch.no_grad():
            h_t = torch.from_numpy(x0).to(dtype)
            gates_t = []
            for w_g, b_g in gates_np:
                g = nn.Linear(H, 1, bias=True).to(dtype)
                g.weight.copy_(torch.from_numpy(w_g).to(dtype))
                g.bias.copy_(torch.from_numpy(b_g).to(dtype))
                gates_t.append(g)

            kv_cache_t: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

            def _torch_bank(q_t, k_t, v_t, indices, _dtype=dtype):
                out, lse = _single_bank(
                    q_t.float().numpy(),
                    k_t.float().numpy(),
                    v_t.float().numpy(),
                    indices,
                )
                return torch.from_numpy(out).to(_dtype), torch.from_numpy(lse)

            state_cin: torch.Tensor | None = None
            state_beta: torch.Tensor | None = None
            for slot in range(layout.effective_layers):
                if slot in layout.region_boundaries:
                    ends_cycle = (
                        slot >= layout.first_coda_slot or layout.cycle_index(slot) > 0
                    )
                    if ends_cycle and state_cin is not None:
                        assert state_beta is not None
                        h_t = state_cin + state_beta * (h_t - state_cin)
                        state_cin, state_beta = None, None
                    if slot < layout.first_coda_slot:
                        cycle = layout.cycle_index(slot)
                        state_beta = compute_glm_loop_damp_beta(gates_t[cycle], h_t)
                        state_cin = h_t
                        h_t = h_t.clone()

                p_idx = layout.effective_to_physical[slot]
                wq = torch.from_numpy(Wq[p_idx]).to(dtype)
                wk = torch.from_numpy(Wk[p_idx]).to(dtype)
                wv = torch.from_numpy(Wv[p_idx]).to(dtype)
                wff = torch.from_numpy(Wff[p_idx]).to(dtype)
                q_t, k_t, v_t = h_t @ wq, h_t @ wk, h_t @ wv
                kv_cache_t[slot] = (k_t, v_t)

                if slot in dict(layout.alias_pairs):
                    src_slot = dict(layout.alias_pairs)[slot]
                    src_k, src_v = kv_cache_t[src_slot]
                    p_out, p_lse = _torch_bank(
                        q_t, src_k, src_v, topk_per_slot[src_slot]
                    )
                    w_out, w_lse = _torch_bank(q_t, k_t, v_t, win_idx)
                    merged, _ = merge_attn_lse_pair(
                        p_out.unsqueeze(1),
                        p_lse.unsqueeze(1),
                        w_out.unsqueeze(1),
                        w_lse.unsqueeze(1),
                    )
                    attn_t = merged.squeeze(1)
                else:
                    idx_key = slot if slot < P + L else (P + L - 1)
                    attn_t, _ = _torch_bank(q_t, k_t, v_t, topk_per_slot[idx_key])
                h_t = h_t + attn_t + (h_t + attn_t) @ wff

            np.testing.assert_allclose(
                h_t.float().numpy(), h_ref, atol=atol * input_scale, rtol=rtol
            )


def test_glm_loop_control_plane_hooks_are_picklable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Spawn multiprocessing pickles SpeculativeConfig.hf_config_override."""

    class _DummyPretrainedConfig:
        def __init__(self, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)

        def update(self, mapping):
            for k, v in mapping.items():
                setattr(self, k, v)

    class _DummyVerifyAndUpdateConfig:
        pass

    class _DummySpeculativeConfig:
        @staticmethod
        def hf_config_override(hf_config, transformers_mtp_overrides=None):
            return ("orig", hf_config, transformers_mtp_overrides)

    try:
        from vllm.config.speculative import SpeculativeConfig as spec_cls
    except Exception:
        tf_mod = types.ModuleType("transformers")
        tf_mod.PretrainedConfig = _DummyPretrainedConfig  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "transformers", tf_mod)

        for mod_name in (
            "vllm",
            "vllm.model_executor",
            "vllm.model_executor.models",
            "vllm.model_executor.models.config",
            "vllm.config",
            "vllm.config.speculative",
        ):
            if mod_name not in sys.modules:
                monkeypatch.setitem(sys.modules, mod_name, types.ModuleType(mod_name))
        sys.modules["vllm.model_executor.models.config"].VerifyAndUpdateConfig = (  # type: ignore[attr-defined]
            _DummyVerifyAndUpdateConfig
        )
        sys.modules["vllm.config.speculative"].SpeculativeConfig = (  # type: ignore[attr-defined]
            _DummySpeculativeConfig
        )
        spec_cls = _DummySpeculativeConfig

    import vllm_torchtpu.models.glm_loop.config as glm_cfg

    orig_saved = glm_cfg._ORIG_SPEC_HF_CONFIG_OVERRIDE
    orig_attr = spec_cls.__dict__["hf_config_override"]
    try:
        glm_cfg._patch_speculative_hf_config_override()
        # Idempotent second call must not wrap again or clobber saved orig.
        first_orig = glm_cfg._ORIG_SPEC_HF_CONFIG_OVERRIDE
        glm_cfg._patch_speculative_hf_config_override()
        assert glm_cfg._ORIG_SPEC_HF_CONFIG_OVERRIDE is first_orig

        override_fn = spec_cls.hf_config_override
        assert override_fn is glm_cfg._patched_hf_config_override
        assert "<locals>" not in override_fn.__qualname__
        assert pickle.loads(pickle.dumps(override_fn)) is override_fn
        assert (
            pickle.loads(pickle.dumps(glm_cfg._patched_is_deepseek_mla))
            is glm_cfg._patched_is_deepseek_mla
        )

        # Verify glm_loop override behavior and non-glm_loop delegation.
        text_cfg = glm_cfg.GlmLoopTextConfig()
        loop_cfg = glm_cfg.GlmLoopConfig(text_config=text_cfg)
        mtp_cfg = override_fn(loop_cfg)
        assert mtp_cfg.model_type == "glm_loop_mtp"
        assert mtp_cfg.num_hidden_layers == 78
        assert mtp_cfg.architectures == ["GlmLoopMTPModel"]

        if spec_cls is _DummySpeculativeConfig:
            other = SimpleNamespace(model_type="llama")
            assert override_fn(other, None) == ("orig", other, None)
    finally:
        spec_cls.hf_config_override = orig_attr
        glm_cfg._ORIG_SPEC_HF_CONFIG_OVERRIDE = orig_saved


def test_glm_loop_compile_prefix_is_set_for_persistent_cache() -> None:
    """GLM-Loop backbones and GlmLoopMTP set deterministic self.prefix for cache."""
    import ast
    from pathlib import Path

    root = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "vllm_torchtpu"
        / "models"
        / "glm_loop"
    )
    for rel, cls_name in (
        ("modeling_generic.py", "GlmLoopGenericModel"),
        ("experimental/modeling_prefill_pp4.py", "GlmLoopPrefillPP4Model"),
        ("experimental/modeling_decode_dcp.py", "GlmLoopDecodeDCPModel"),
    ):
        tree = ast.parse((root / rel).read_text())
        cls = next(
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.ClassDef) and n.name == cls_name
        )
        init = next(
            n
            for n in cls.body
            if isinstance(n, ast.FunctionDef) and n.name == "__init__"
        )
        assigns_prefix = any(
            isinstance(n, ast.Assign)
            and any(
                isinstance(t, ast.Attribute)
                and isinstance(t.value, ast.Name)
                and t.value.id == "self"
                and t.attr == "prefix"
                for t in n.targets
            )
            for n in ast.walk(init)
        )
        assert assigns_prefix, f"{cls_name}.__init__ must set self.prefix"

    mtp_src = (root / "mtp.py").read_text()

    mtp_tree = ast.parse(mtp_src)
    mtp_cls = next(
        n
        for n in ast.walk(mtp_tree)
        if isinstance(n, ast.ClassDef) and n.name == "GlmLoopMTP"
    )
    mtp_init = next(
        n
        for n in mtp_cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "__init__"
    )
    prefix_stmt_idx = None
    super_stmt_idx = None
    for idx, stmt in enumerate(mtp_init.body):
        for node in ast.walk(stmt):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "__setattr__"
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and node.args[1].value == "prefix"
            ) or (
                isinstance(node, ast.Assign)
                and any(
                    isinstance(t, ast.Attribute)
                    and isinstance(t.value, ast.Name)
                    and t.value.id == "self"
                    and t.attr == "prefix"
                    for t in node.targets
                )
            ):
                prefix_stmt_idx = idx
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "__init__"
                and isinstance(node.func.value, ast.Call)
                and isinstance(node.func.value.func, ast.Name)
                and node.func.value.func.id == "super"
            ):
                super_stmt_idx = idx
    assert prefix_stmt_idx is not None, "GlmLoopMTP.__init__ must set self.prefix"
    assert super_stmt_idx is not None and prefix_stmt_idx < super_stmt_idx, (
        "GlmLoopMTP.__init__ must set self.prefix before super().__init__"
    )


def test_glm_loop_post_load_precasts_rms_norm_only_for_pp1_and_mtp(monkeypatch):
    """Target backbone pre-casts RMSNorm weights to fp32 only when PP == 1
    (protecting PP > 1 prefill throughput); GlmLoopMTP always pre-casts."""
    from types import SimpleNamespace

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.layernorm import RMSNorm

    from vllm_torchtpu.models.glm_loop import model as glm_model_mod
    from vllm_torchtpu.models.glm_loop import mtp as glm_mtp_mod
    from vllm_torchtpu.models.glm_loop.model import GlmLoopForCausalLM
    from vllm_torchtpu.models.glm_loop.mtp import GlmLoopMTP
    from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

    TpuPlatform.import_ir_kernels()
    priority = TpuPlatform.get_default_ir_op_priority(vllm_config=None)
    prebuild_calls: list[int] = []
    monkeypatch.setattr(
        glm_model_mod, "prebuild_dcp_mla_ops", lambda r: prebuild_calls.append(r)
    )
    monkeypatch.setattr(
        glm_mtp_mod, "prebuild_dcp_mla_ops", lambda r: prebuild_calls.append(r)
    )

    def _make_target():
        obj = GlmLoopForCausalLM.__new__(GlmLoopForCausalLM)
        torch.nn.Module.__init__(obj)
        with set_current_vllm_config(VllmConfig()):
            norm = RMSNorm(16, eps=1e-6)
        norm.weight.data = norm.weight.data.to(torch.bfloat16)
        obj.norm = norm
        obj.config = SimpleNamespace(kv_lora_rank=512)
        obj._loaded_weights = None
        return obj

    with priority.set_priority():
        # PP == 1 casts RMSNorm weights to fp32.
        monkeypatch.setattr(
            glm_model_mod, "get_pp_group", lambda: SimpleNamespace(world_size=1)
        )
        t_pp1 = _make_target()
        t_pp1.process_weights_after_loading()
        assert t_pp1.norm.weight.dtype == torch.float32

        # PP == 2 leaves RMSNorm weights in bf16.
        monkeypatch.setattr(
            glm_model_mod, "get_pp_group", lambda: SimpleNamespace(world_size=2)
        )
        t_pp2 = _make_target()
        t_pp2.process_weights_after_loading()
        assert t_pp2.norm.weight.dtype == torch.bfloat16

        # GlmLoopMTP casts unconditionally.
        mtp = GlmLoopMTP.__new__(GlmLoopMTP)
        torch.nn.Module.__init__(mtp)
        with set_current_vllm_config(VllmConfig()):
            mtp.norm = RMSNorm(16, eps=1e-6)
        mtp.norm.weight.data = mtp.norm.weight.data.to(torch.bfloat16)
        mtp.config = SimpleNamespace(kv_lora_rank=512)
        mtp.process_weights_after_loading()
        assert mtp.norm.weight.dtype == torch.float32

    assert prebuild_calls == [512, 512, 512]
