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

import numpy as np
import pytest
import torch
import torch.nn as nn

from vllm_torchtpu.layers.adapter.cp_mla_attention import (
    merge_attn_lse_pair,
    merge_rank0_window_lse,
)
from vllm_torchtpu.models.vllm.glm_loop.kv_config import GlmLoopKVCacheOptions
from vllm_torchtpu.models.vllm.glm_loop.layout import (
    check_glm_loop_gate_weights,
    compute_glm_loop_damp_beta,
    expand_glm_loop_config,
    remap_glm_loop_weight_name,
    resolve_glm_loop_layout,
    resolve_glm_loop_pp_plan,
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


def test_kv_cache_options_toggle() -> None:
    cfg_default = SimpleNamespace(additional_config={})
    assert GlmLoopKVCacheOptions.from_vllm_config(cfg_default).swa is True
    cfg_false = SimpleNamespace(additional_config={"loop_kv_cache_swa": False})
    assert GlmLoopKVCacheOptions.from_vllm_config(cfg_false).swa is False
    cfg_bad = SimpleNamespace(additional_config={"loop_kv_cache_swa": "yes"})
    with pytest.raises(ValueError, match="must be a boolean"):
        GlmLoopKVCacheOptions.from_vllm_config(cfg_bad)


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

    # Also test empty rank-0 prefix (-inf LSE) merges cleanly with window + rank 1
    l_p0_empty = np.full_like(l_p0, -np.inf)
    exact_no_p0, _ = _bank_attn(
        q, np.concatenate([k_p1, k_win], axis=1), np.concatenate([v_p1, v_win], axis=1)
    )
    r0_o, r0_l = merge_rank0_window_lse(
        torch.tensor(True),
        torch.zeros_like(torch.from_numpy(o_p0)),
        torch.from_numpy(l_p0_empty),
        torch.from_numpy(o_win),
        torch.from_numpy(l_win),
    )
    r1_o, r1_l = merge_rank0_window_lse(
        torch.tensor(False),
        torch.from_numpy(o_p1),
        torch.from_numpy(l_p1),
        torch.from_numpy(o_win),
        torch.from_numpy(l_win),
    )
    combined_o, _ = merge_attn_lse_pair(r0_o, r0_l, r1_o, r1_l)
    np.testing.assert_allclose(combined_o.numpy(), exact_no_p0, atol=1e-5, rtol=1e-5)


def test_small_scale_glm_loop_forward_numerical_parity() -> None:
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
    x0 = rng.standard_normal((T, H)).astype(np.float32)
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

            np.testing.assert_allclose(h_t.float().numpy(), h_ref, atol=atol, rtol=rtol)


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

    import vllm_torchtpu.models.vllm.glm_loop.config as glm_cfg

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
    """GlmLoopModel and GlmLoopMTP set deterministic self.prefix for compile cache."""
    import ast
    from pathlib import Path

    root = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "vllm_torchtpu"
        / "models"
        / "vllm"
        / "glm_loop"
    )
    model_src = (root / "model.py").read_text()
    mtp_src = (root / "mtp.py").read_text()

    model_tree = ast.parse(model_src)
    model_cls = next(
        n
        for n in ast.walk(model_tree)
        if isinstance(n, ast.ClassDef) and n.name == "GlmLoopModel"
    )
    model_init = next(
        n
        for n in model_cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "__init__"
    )
    model_assigns_prefix = any(
        isinstance(n, ast.Assign)
        and any(
            isinstance(t, ast.Attribute)
            and isinstance(t.value, ast.Name)
            and t.value.id == "self"
            and t.attr == "prefix"
            for t in n.targets
        )
        for n in ast.walk(model_init)
    )
    assert model_assigns_prefix, "GlmLoopModel.__init__ must set self.prefix"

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


def test_glm54_looping_pp4_plan_78l_and_12l() -> None:
    """Verify Looping PP4 partitioning and hop routing on 78L and pruned 12L."""
    # Full 78-layer (106 logical) GLM-5.4: 26 / 14 / 14 / 24
    cfg_78 = SimpleNamespace(
        num_hidden_layers=78,
        loop_prelude_layers=26,
        loop_layers=28,
        loop_cycles=2,
        loop_coda_layers=24,
        index_topk=2048,
        loop_swa_window=128,
        indexer_types=_glm54_indexer_types(),
    )
    layout_78 = expand_glm_loop_config(cfg_78)
    plans_78 = [
        resolve_glm_loop_pp_plan(layout_78, 4, r, cfg_78.index_topk_pattern)
        for r in range(4)
    ]
    assert plans_78[0].stage_passes == ((0, 26),)
    assert plans_78[1].stage_passes == ((26, 40), (54, 68))
    assert plans_78[2].stage_passes == ((40, 54), (68, 82))
    assert plans_78[3].stage_passes == ((82, 106),)
    assert plans_78[0].hop_route == ((0, 0), (1, 0), (2, 0), (1, 1), (2, 1), (3, 0))
    # All 106 logical slots partitioned cleanly with no overlap or gaps.
    all_owned = sorted(s for p in plans_78 for s in p.owned_slots)
    assert all_owned == list(range(106))

    # Verify per-hop Top-K & cycle_input metadata on 78L:
    # L26 is 'F', L40 is 'S', L54 (slot 82) is 'F'.
    hops_78 = plans_78[0].hops
    assert len(hops_78) == 5
    assert [(h.src_stage, h.src_pass, h.dst_stage, h.dst_pass) for h in hops_78] == [
        (0, 0, 1, 0),
        (1, 0, 2, 0),
        (2, 0, 1, 1),
        (1, 1, 2, 1),
        (2, 1, 3, 0),
    ]
    assert [h.carries_topk for h in hops_78] == [False, True, False, False, False]
    assert [h.carries_cycle_input for h in hops_78] == [
        False,
        False,
        False,
        True,
        False,
    ]

    # Pruned 12-physical / 18-logical layer test config (4 / 3 / 3 / 2)
    # where PP2 starts with 'S' and PP3 starts with 'S' to test general Top-K.
    cfg_12 = SimpleNamespace(
        num_hidden_layers=12,
        loop_prelude_layers=4,
        loop_layers=6,
        loop_cycles=2,
        loop_coda_layers=2,
        index_topk=2048,
        loop_swa_window=128,
        indexer_types=[
            "full",
            "full",
            "full",
            "shared",  # PP0: 0..3
            "full",
            "shared",
            "shared",  # PP1: 4..6
            "shared",
            "full",
            "shared",  # PP2: 7..9 (starts with 'S'!)
            "shared",
            "full",  # PP3: 10..11 (starts with 'S'!)
        ],
    )
    layout_12 = expand_glm_loop_config(cfg_12)
    plans_12 = [
        resolve_glm_loop_pp_plan(layout_12, 4, r, cfg_12.index_topk_pattern)
        for r in range(4)
    ]
    assert plans_12[0].stage_passes == ((0, 4),)
    assert plans_12[1].stage_passes == ((4, 7), (10, 13))
    assert plans_12[2].stage_passes == ((7, 10), (13, 16))
    assert plans_12[3].stage_passes == ((16, 18),)
    assert [h.carries_topk for h in plans_12[0].hops] == [
        False,
        True,
        False,
        False,
        True,
    ]

    # Unsupported PP sizes and invalid bounds fail loudly.
    with pytest.raises(NotImplementedError, match="pp_size >= 4"):
        resolve_glm_loop_pp_plan(layout_78, 2, 0, cfg_78.index_topk_pattern)
    with pytest.raises(NotImplementedError, match="pp_size >= 4"):
        resolve_glm_loop_pp_plan(layout_78, 3, 0, cfg_78.index_topk_pattern)
    with pytest.raises(ValueError, match="out of range"):
        resolve_glm_loop_pp_plan(layout_78, 4, 4, cfg_78.index_topk_pattern)


def test_glm_loop_pp4_interleaved_dual_inflight_matches_pp1() -> None:
    """Verify Looping PP4 with two interleaved in-flight microbatches matches PP1.

    Executes two distinct microbatches (M0, M1) through the exact interleaved
    PP0 -> PP1(c0) -> PP2(c0) -> PP1(c1) -> PP2(c1) -> PP3 schedule where
    PP1/PP2 run c0(M1) before c1(M0), asserting exact parity with PP1 and zero
    cross-microbatch state overwrite of damp gates or per-anchor Top-K tables.
    """
    rng = np.random.default_rng(5404)
    P, L, K, C = 4, 6, 2, 2
    phys_layers = P + L + C
    T, H, D, window, topk = 10, 32, 16, 4, 6
    scale = D**-0.5

    Wq = [
        torch.from_numpy(rng.standard_normal((H, D)).astype(np.float32) * 0.1)
        for _ in range(phys_layers)
    ]
    Wk = [
        torch.from_numpy(rng.standard_normal((H, D)).astype(np.float32) * 0.1)
        for _ in range(phys_layers)
    ]
    Wv = [
        torch.from_numpy(rng.standard_normal((H, H)).astype(np.float32) * 0.1)
        for _ in range(phys_layers)
    ]
    Wff = [
        torch.from_numpy(rng.standard_normal((H, H)).astype(np.float32) * 0.05)
        for _ in range(phys_layers)
    ]
    gates = []
    for _ in range(K):
        g = nn.Linear(H, 1, bias=True)
        with torch.no_grad():
            g.weight.copy_(
                torch.from_numpy(rng.standard_normal((1, H)).astype(np.float32) * 0.15)
            )
            g.bias.copy_(
                torch.from_numpy(rng.standard_normal((1,)).astype(np.float32) * 0.1)
            )
        gates.append(g)

    cfg = SimpleNamespace(
        num_hidden_layers=phys_layers,
        loop_prelude_layers=P,
        loop_layers=L,
        loop_cycles=K,
        loop_coda_layers=C,
        index_topk=topk,
        loop_swa_window=window,
        indexer_types=[
            "full",
            "full",
            "full",
            "shared",
            "full",
            "shared",
            "shared",
            "shared",
            "full",
            "shared",
            "full",
            "shared",
        ],
    )
    layout = expand_glm_loop_config(cfg)
    plans = [
        resolve_glm_loop_pp_plan(layout, 4, r, cfg.index_topk_pattern) for r in range(4)
    ]
    alias_sources = dict(layout.alias_pairs)

    win_idx = np.full((T, window), -1, dtype=np.int32)
    for t in range(T):
        for j in range(window):
            if t - j >= 0:
                win_idx[t, j] = t - j

    def _make_topk(seed: int) -> dict[int, np.ndarray]:
        r_loc = np.random.default_rng(seed)
        table: dict[int, np.ndarray] = {}
        active = None
        for slot in range(layout.effective_layers):
            if cfg.index_topk_pattern[slot] == "F":
                idx = np.full((T, topk), -1, dtype=np.int32)
                for t in range(T):
                    avail = np.arange(t + 1, dtype=np.int32)
                    chosen = (
                        avail
                        if len(avail) <= topk
                        else np.sort(r_loc.choice(avail, size=topk, replace=False))
                    )
                    idx[t, : len(chosen)] = chosen
                active = idx
            assert active is not None
            table[slot] = active.copy()
        return table

    def _bank_attn(q_t, k_t, v_t, indices):
        q_np, k_np, v_np = q_t.numpy(), k_t.numpy(), v_t.numpy()
        out = np.zeros((T, H), dtype=np.float32)
        lse = np.full((T,), -np.inf, dtype=np.float32)
        for t in range(T):
            valid = indices[t][indices[t] >= 0]
            sc = (q_np[t] @ k_np[valid].T) * scale
            m = np.max(sc)
            ex = np.exp(sc - m)
            denom = np.sum(ex)
            out[t] = (ex / denom) @ v_np[valid]
            lse[t] = m + np.log(denom)
        return torch.from_numpy(out), torch.from_numpy(lse)

    def _run_layer(slot, h, kv_store, topk_idx):
        p = layout.effective_to_physical[slot]
        q, k, v = h @ Wq[p], h @ Wk[p], h @ Wv[p]
        kv_store[slot] = (k, v)
        if slot in alias_sources:
            src_k, src_v = kv_store[alias_sources[slot]]
            po, pl = _bank_attn(q, src_k, src_v, topk_idx)
            wo, wl = _bank_attn(q, k, v, win_idx)
            merged, _ = merge_attn_lse_pair(
                po.unsqueeze(1), pl.unsqueeze(1), wo.unsqueeze(1), wl.unsqueeze(1)
            )
            attn = merged.squeeze(1)
        else:
            attn, _ = _bank_attn(q, k, v, topk_idx)
        return h + attn + (h + attn) @ Wff[p]

    microbatches = [
        (
            torch.from_numpy(rng.standard_normal((T, H)).astype(np.float32)),
            _make_topk(101),
        ),
        (
            torch.from_numpy(rng.standard_normal((T, H)).astype(np.float32)),
            _make_topk(202),
        ),
    ]

    # Reference PP1 execution per microbatch.
    pp1_outputs = []
    with torch.no_grad():
        for x0, topk_map in microbatches:
            h = x0.clone()
            kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            cin: torch.Tensor | None = None
            beta: torch.Tensor | None = None
            for slot in range(layout.effective_layers):
                if slot in layout.region_boundaries:
                    ends = (
                        slot >= layout.first_coda_slot or layout.cycle_index(slot) > 0
                    )
                    if ends and cin is not None:
                        assert beta is not None
                        h = cin + beta * (h - cin)
                        cin, beta = None, None
                    if slot < layout.first_coda_slot:
                        c_idx = layout.cycle_index(slot)
                        beta = compute_glm_loop_damp_beta(gates[c_idx], h)
                        cin = h.clone()
                src_slot = alias_sources.get(slot, slot)
                h = _run_layer(slot, h, kv, topk_map[src_slot])
            pp1_outputs.append(h)

    # Interleaved Looping PP4 execution: c0(M0) -> c0(M1) -> c1(M0) -> c1(M1)
    # on PP1 and PP2, with separate per-microbatch KV stores & snapshotted state.
    with torch.no_grad():
        pp0_out = []
        for x0, topk_map in microbatches:
            h = x0.clone()
            kv_p0: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            for slot in range(*plans[0].stage_passes[0]):
                h = _run_layer(slot, h, kv_p0, topk_map[slot])
            pp0_out.append(h)

        # PP1 Cycle 0 for M0, then M1 (interleaved!)
        pp1_kv = [{}, {}]
        pp1_saved_cin = [None, None]
        pp1_saved_topk: list[dict[int, np.ndarray]] = [{}, {}]
        pp1_to_pp2_c0 = []
        for mb_idx, (_, topk_map) in enumerate(microbatches):
            h = pp0_out[mb_idx].clone()
            pp1_saved_cin[mb_idx] = h.clone()
            for slot in range(*plans[1].stage_passes[0]):
                h = _run_layer(slot, h, pp1_kv[mb_idx], topk_map[slot])
                pp1_saved_topk[mb_idx][slot] = topk_map[slot].copy()
            # Carry L38-equivalent Top-K to PP2 (last slot of PP1 Cycle 0).
            last_c0 = plans[1].stage_passes[0][1] - 1
            pp1_to_pp2_c0.append((h, pp1_saved_topk[mb_idx][last_c0].copy()))

        # PP2 Cycle 0 for M0, then M1 (interleaved!)
        pp2_kv = [{}, {}]
        pp2_saved_topk: list[dict[int, np.ndarray]] = [{}, {}]
        pp2_to_pp1_c0 = []
        for mb_idx, (_, topk_map) in enumerate(microbatches):
            h, incoming_topk = pp1_to_pp2_c0[mb_idx]
            active_topk = incoming_topk
            for slot in range(*plans[2].stage_passes[0]):
                if cfg.index_topk_pattern[slot] == "F":
                    active_topk = topk_map[slot]
                h = _run_layer(slot, h, pp2_kv[mb_idx], active_topk)
                pp2_saved_topk[mb_idx][slot] = active_topk.copy()
            pp2_to_pp1_c0.append(h)

        # PP1 Cycle 1 for M0, then M1 (using snapshotted cin & local Top-K!)
        pp1_to_pp2_c1 = []
        for mb_idx in range(2):
            h = pp2_to_pp1_c0[mb_idx].clone()
            cin0 = pp1_saved_cin[mb_idx]
            assert cin0 is not None
            beta0 = compute_glm_loop_damp_beta(gates[0], cin0)
            h = cin0 + beta0 * (h - cin0)
            cin1 = h.clone()
            for slot in range(*plans[1].stage_passes[1]):
                src = alias_sources[slot]
                h = _run_layer(slot, h, pp1_kv[mb_idx], pp1_saved_topk[mb_idx][src])
            pp1_to_pp2_c1.append((h, cin1))

        # PP2 Cycle 1 for M0, then M1 -> apply Cycle 1 damp gate -> PP3 Coda
        pp4_outputs = []
        for mb_idx, (_, topk_map) in enumerate(microbatches):
            h, cin1 = pp1_to_pp2_c1[mb_idx]
            for slot in range(*plans[2].stage_passes[1]):
                src = alias_sources[slot]
                h = _run_layer(slot, h, pp2_kv[mb_idx], pp2_saved_topk[mb_idx][src])
            beta1 = compute_glm_loop_damp_beta(gates[1], cin1)
            h = cin1 + beta1 * (h - cin1)
            kv_p3: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            for slot in range(*plans[3].stage_passes[0]):
                h = _run_layer(slot, h, kv_p3, topk_map[slot])
            pp4_outputs.append(h)

    for mb_idx in range(2):
        np.testing.assert_allclose(
            pp4_outputs[mb_idx].numpy(),
            pp1_outputs[mb_idx].numpy(),
            atol=1e-4,
            rtol=1e-4,
        )


def test_stage_pass_classes_have_distinct_forward_for_aot_cache():
    """Cycle 0 and Cycle 1 stage passes must use distinct classes and forward
    functions so vLLM's AOT compile cache (_model_hash_key(self.forward)) does
    not collide across cycles on PP1/PP2."""
    from vllm_torchtpu.models.vllm.glm_loop.model import (
        _STAGE_PASS_CLASSES,
        _GlmLoopCycle0StagePass,
        _GlmLoopCycle1StagePass,
    )

    assert (_GlmLoopCycle0StagePass, _GlmLoopCycle1StagePass) == _STAGE_PASS_CLASSES
    assert _GlmLoopCycle0StagePass is not _GlmLoopCycle1StagePass
    assert _GlmLoopCycle0StagePass.forward is not _GlmLoopCycle1StagePass.forward
    assert (
        _GlmLoopCycle0StagePass.forward.__code__
        is not _GlmLoopCycle1StagePass.forward.__code__
    )
