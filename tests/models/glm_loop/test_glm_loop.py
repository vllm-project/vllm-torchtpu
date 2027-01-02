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
"""CPU unit tests for GLM-Loop Modeling V2 bring-up under models/glm_loop/."""

from __future__ import annotations

import ast
import pickle
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import sentinel

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from vllm.model_executor.models.interfaces import SupportsKVCacheGrouping, supports_pp
from vllm.v1.kv_cache_interface import (
    KVCacheTensor,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_torchtpu.layers.adapter.attention import VllmTPUDeepseekV32IndexerBackend
from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import VllmTPUMLAAttention
from vllm_torchtpu.models.glm_loop import config as glm_cfg
from vllm_torchtpu.models.glm_loop import layers as glm_layers
from vllm_torchtpu.models.glm_loop import model as glm_model
from vllm_torchtpu.models.glm_loop import modeling_generic as glm_generic
from vllm_torchtpu.models.glm_loop import mtp as glm_mtp
from vllm_torchtpu.models.glm_loop import weights as glm_weights
from vllm_torchtpu.models.glm_loop.adapter.dual_bank_mla import (
    GlmLoopDualBankMLAAttention,
    merge_attn_lse_pair,
)
from vllm_torchtpu.models.glm_loop.entry import TPUGlmLoopConfig
from vllm_torchtpu.models.glm_loop.kv_config import GlmLoopKVCacheOptions
from vllm_torchtpu.models.glm_loop.layout import (
    check_glm_loop_gate_weights,
    compute_glm_loop_damp_beta,
    expand_glm_loop_config,
    remap_glm_loop_weight_name,
    resolve_glm_loop_layout,
)
from vllm_torchtpu.platforms.tpu_platform import _override_supported_kv_cache_layouts
from vllm_torchtpu.runner.kv_cache_manager import _resolve_attention_regions


def _build_cropped_text_config() -> glm_cfg.GlmLoopTextConfig:
    """12-physical -> 18-effective cropped config (P=4, L=6, K=2, C=2)."""
    # Full indexers at physical 0, 1, 2, 4 (cycle0 anchor 0), 8 (cycle0 anchor 1), 10.
    indexer_types = [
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
    ]
    return glm_cfg.GlmLoopTextConfig(
        num_hidden_layers=12,
        loop_prelude_layers=4,
        loop_layers=6,
        loop_cycles=2,
        loop_coda_layers=2,
        indexer_types=indexer_types,
    )


def _glm_loop_module_imports(path: Path, package: str) -> set[str]:
    """Return every ``vllm_torchtpu.models.glm_loop.*`` module imported by ``path``.

    Resolves both absolute and relative imports so relative imports cannot
    bypass tiering checks.
    """
    tree = ast.parse(path.read_text())
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("vllm_torchtpu.models.glm_loop"):
                    found.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                base = package.split(".")
                resolved_parts = base[: len(base) - (node.level - 1)]
                if node.module:
                    resolved_parts.append(node.module)
                resolved = ".".join(resolved_parts)
                if resolved.startswith("vllm_torchtpu.models.glm_loop"):
                    found.add(resolved)
                    for alias in node.names:
                        found.add(f"{resolved}.{alias.name}")
            elif node.module and node.module.startswith(
                "vllm_torchtpu.models.glm_loop"
            ):
                found.add(node.module)
    return found


def test_glm_loop_v2_module_boundaries() -> None:
    """Enforce one-way Modeling V2 dependency boundaries inside models/glm_loop/."""
    assert glm_model.__file__ is not None
    pkg_dir = Path(glm_model.__file__).resolve().parent
    allowed: dict[str, set[str]] = {
        "layout.py": set(),
        "kv_config.py": set(),
        "weights.py": {"vllm_torchtpu.models.glm_loop.layout"},
        "layers.py": {
            "vllm_torchtpu.models.glm_loop.adapter.dual_bank_mla",
            "vllm_torchtpu.models.glm_loop.kv_config",
            "vllm_torchtpu.models.glm_loop.layout",
        },
        "modeling_generic.py": {
            "vllm_torchtpu.models.glm_loop.layers",
            "vllm_torchtpu.models.glm_loop.layout",
        },
        "model.py": {
            "vllm_torchtpu.models.glm_loop.experimental",
            "vllm_torchtpu.models.glm_loop.layers",
            "vllm_torchtpu.models.glm_loop.layout",
            "vllm_torchtpu.models.glm_loop.modeling_generic",
            "vllm_torchtpu.models.glm_loop.weights",
        },
        "mtp.py": {
            "vllm_torchtpu.models.glm_loop.layers",
            "vllm_torchtpu.models.glm_loop.layout",
            "vllm_torchtpu.models.glm_loop.weights",
        },
    }
    for filename, expected in allowed.items():
        actual = _glm_loop_module_imports(
            pkg_dir / filename, "vllm_torchtpu.models.glm_loop"
        )
        assert actual <= expected, (
            f"models/glm_loop/{filename} imported disallowed modules: "
            f"{sorted(actual - expected)}"
        )


def test_glm_loop_layout_expansion_and_weight_remapping() -> None:
    """Verify 78 -> 106 slot expansion, index_topk_pattern, and weight remap."""
    indexer_types = [
        "full" if (i < 3 or (i - 2) % 4 == 0) else "shared" for i in range(78)
    ]
    cfg = glm_cfg.GlmLoopTextConfig(
        num_hidden_layers=78,
        loop_prelude_layers=26,
        loop_layers=28,
        loop_cycles=2,
        loop_coda_layers=24,
        indexer_types=indexer_types,
        quantization_config={
            "ignored_layers": [
                "model.layers.26.mlp.gate",
                "model.layers.54.self_attn.kv_a_proj_with_mqa",
                "model.layers.78.eh_proj",
            ]
        },
    )
    layout = expand_glm_loop_config(cfg)
    # Idempotent second call
    layout2 = expand_glm_loop_config(cfg)
    assert layout2 == layout
    assert cfg.num_hidden_layers == 106
    assert cfg.loop_physical_num_hidden_layers == 78
    assert layout.region_boundaries == (26, 54, 82)
    assert len(cfg.index_topk_pattern) == 106
    # Cycle 1 slots (54..81) must all skip indexer
    assert set(cfg.index_topk_pattern[54:82]) == {"S"}
    # Coda slot 82 corresponds to physical layer 54 ((54-2)%4 == 0 -> F)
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
    # MTP layer 78 must be dropped before coda shift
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


def test_glm_loop_cropped_slot_buffers_and_aliases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check Top-K storage isolation and Cycle 1 weight-sharing links."""
    cfg = _build_cropped_text_config()
    layout = expand_glm_loop_config(cfg)
    shared = torch.empty((2, cfg.index_topk), dtype=torch.int32, device="cpu")

    def make_source(*, topk_indices_buffer, **kwargs):
        del kwargs
        return SimpleNamespace(
            hidden_size=cfg.hidden_size,
            routed_scaling_factor=1.0,
            self_attn=SimpleNamespace(topk_indices_buffer=topk_indices_buffer),
            input_layernorm=nn.Identity(),
            post_attention_layernorm=nn.Identity(),
            mlp=nn.Identity(),
        )

    monkeypatch.setattr(glm_layers, "DeepseekV2DecoderLayer", make_source)
    monkeypatch.setattr(glm_layers, "DeepseekV2MLAAttention", SimpleNamespace)
    monkeypatch.setattr(glm_layers, "GlmLoopLaterCycleMLAAttention", SimpleNamespace)
    builder = glm_layers.GlmLoopSlotBuilder(sentinel.vllm_config, cfg, layout, shared)
    layers = [builder.build(f"model.layers.{i}") for i in range(cfg.num_hidden_layers)]
    assert len(layers) == 18
    buffers = [layer.self_attn.topk_indices_buffer for layer in layers]
    anchor0, anchor1 = buffers[4], buffers[8]
    assert len({b.data_ptr() for b in (shared, anchor0, anchor1)}) == 3
    for i in (0, 1, 2, 3, 16, 17):
        assert buffers[i] is shared
    for i in (4, 5, 6, 7, 10, 11, 12, 13):
        assert buffers[i] is anchor0
    for i in (8, 9, 14, 15):
        assert buffers[i] is anchor1
    for i in range(6):
        src, dst = layers[4 + i], layers[10 + i]
        assert dst.self_attn.source is src.self_attn
        assert dst.mlp is src.mlp
        assert dst.input_layernorm is src.input_layernorm
        assert dst.post_attention_layernorm is src.post_attention_layernorm


def test_expand_glm_loop_config_rejects_unknown_indexer_type() -> None:
    cfg = _build_cropped_text_config()
    cfg.indexer_types[3] = "FULL"
    with pytest.raises(ValueError, match="must be one of"):
        expand_glm_loop_config(cfg)


def test_kv_cache_options_toggle() -> None:
    cfg_default = SimpleNamespace(additional_config={})
    assert GlmLoopKVCacheOptions.from_vllm_config(cfg_default).swa is True
    cfg_false = SimpleNamespace(additional_config={"loop_kv_cache_swa": False})
    assert GlmLoopKVCacheOptions.from_vllm_config(cfg_false).swa is False
    cfg_bad = SimpleNamespace(additional_config={"loop_kv_cache_swa": "yes"})
    with pytest.raises(ValueError, match="must be a bool"):
        GlmLoopKVCacheOptions.from_vllm_config(cfg_bad)


@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64], ids=str
)
def test_damp_beta_matches_default_rms_norm(dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    x = torch.randn(8, 64, dtype=dtype)
    gate = nn.Linear(64, 1, bias=True).to(dtype)
    got = compute_glm_loop_damp_beta(gate, x)
    ref = torch.sigmoid(gate(F.rms_norm(x, (64,), eps=None)))
    torch.testing.assert_close(got, ref)


def test_damp_beta_matches_fp32_reference() -> None:
    rng = np.random.default_rng(7)
    x_np = rng.standard_normal((16, 64)).astype(np.float32) * 0.05
    w_np = rng.standard_normal((1, 64)).astype(np.float32) * 0.2
    b_np = rng.standard_normal((1,)).astype(np.float32) * 0.1
    eps = float(torch.finfo(torch.float32).eps)
    rms = np.sqrt(np.mean(x_np * x_np, axis=-1, keepdims=True) + eps)
    ref = 1.0 / (1.0 + np.exp(-((x_np / rms) @ w_np.T + b_np)))
    with torch.no_grad():
        gate_bf16 = nn.Linear(64, 1, bias=True).to(torch.bfloat16)
        gate_bf16.weight.copy_(torch.from_numpy(w_np).to(torch.bfloat16))
        gate_bf16.bias.copy_(torch.from_numpy(b_np).to(torch.bfloat16))
        got_bf16 = (
            compute_glm_loop_damp_beta(
                gate_bf16, torch.from_numpy(x_np).to(torch.bfloat16)
            )
            .float()
            .numpy()
        )
    assert np.max(np.abs(got_bf16 - ref)) < 5e-3


@pytest.mark.parametrize("input_scale", [1.0, 0.01])
def test_small_scale_glm_loop_merge_and_damping_math_parity(input_scale: float) -> None:
    """Verify the dual-bank LSE merge (`merge_attn_lse_pair`) and region
    damp-beta (`compute_glm_loop_damp_beta`) math against an independent FP32
    NumPy reference across a P=2, L=2, K=2, C=2 schedule. Real Pallas ops on
    split KV caches are exercised by `test_dual_bank_mla_ops_prefill_and_decode_tpu`."""
    rng = np.random.default_rng(54)
    P, L, K, C = 2, 2, 2, 2
    phys_layers = P + L + C
    T, H, D, window, topk = 10, 32, 16, 4, 6
    scale = D**-0.5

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


def test_get_kv_cache_groups_blnhc_pairs_full_and_isolates_swa() -> None:
    """Under BLNHC, Full MLA + Indexer share one group and SWA forms another."""
    idx_spec = VllmTPUDeepseekV32IndexerBackend.customize_spec(
        MLAAttentionSpec(
            block_size=1024, num_kv_heads=1, head_size=129, dtype=torch.uint8
        )
    )
    mla_kw = dict(
        block_size=1024,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.float8_e4m3fn,
        cache_dtype_str="fp8",
    )
    specs = {
        "layers.0.indexer": idx_spec,
        "layers.0.mla": MLAAttentionSpec(**mla_kw),
        "layers.1.mla": SlidingWindowMLASpec(**mla_kw, sliding_window=128),
    }
    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        cache_config=SimpleNamespace(
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLNHC
        ),
        model_config=SimpleNamespace(max_model_len=8192),
    )
    groups = glm_model.GlmLoopForCausalLM.get_kv_cache_groups(vllm_config, specs)
    assert len(groups) == 2
    # Full MLA comes before smaller Indexer so SWA offsets overlay MLA only.
    assert groups[0].layer_names == ["layers.0.mla", "layers.0.indexer"]
    assert groups[1].layer_names == ["layers.1.mla"]


def test_glm_loop_control_plane_hooks_are_picklable() -> None:
    """Patched SpeculativeConfig / MLA hooks must be module-level and picklable."""
    from vllm.config.speculative import SpeculativeConfig

    orig_saved = glm_cfg._ORIG_SPEC_HF_CONFIG_OVERRIDE
    orig_attr = SpeculativeConfig.__dict__["hf_config_override"]
    try:
        glm_cfg._patch_speculative_hf_config_override()
        first_orig = glm_cfg._ORIG_SPEC_HF_CONFIG_OVERRIDE
        glm_cfg._patch_speculative_hf_config_override()
        assert glm_cfg._ORIG_SPEC_HF_CONFIG_OVERRIDE is first_orig

        override_fn = SpeculativeConfig.hf_config_override
        assert override_fn is glm_cfg._patched_hf_config_override
        assert "<locals>" not in override_fn.__qualname__
        assert pickle.loads(pickle.dumps(override_fn)) is override_fn
        assert (
            pickle.loads(pickle.dumps(glm_cfg._patched_is_deepseek_mla))
            is glm_cfg._patched_is_deepseek_mla
        )

        text_cfg = glm_cfg.GlmLoopTextConfig()
        loop_cfg = glm_cfg.GlmLoopConfig(text_config=text_cfg)
        mtp_cfg = override_fn(loop_cfg)
        assert mtp_cfg.model_type == "glm_loop_mtp"
        assert mtp_cfg.num_hidden_layers == 78
        assert mtp_cfg.architectures == ["GlmLoopMTPModel"]
    finally:
        SpeculativeConfig.hf_config_override = orig_attr
        glm_cfg._ORIG_SPEC_HF_CONFIG_OVERRIDE = orig_saved


def test_glm_loop_compile_prefix_is_set_for_persistent_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GlmLoopModel and GlmLoopMTP set deterministic self.prefix during init."""
    from vllm.config.compilation import CompilationMode

    cfg = _build_cropped_text_config()
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=cfg),
        quant_config=None,
        compilation_config=SimpleNamespace(mode=CompilationMode.NONE),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8),
        parallel_config=SimpleNamespace(
            eplb_config=SimpleNamespace(num_redundant_experts=0)
        ),
    )
    fake_pp = SimpleNamespace(is_first_rank=False, is_last_rank=False)
    monkeypatch.setattr(glm_generic, "get_pp_group", lambda: fake_pp)
    monkeypatch.setattr(
        glm_generic,
        "make_layers",
        lambda n, fn, prefix="": (0, n, nn.ModuleList(nn.Identity() for _ in range(n))),
    )
    monkeypatch.setattr(
        glm_generic.current_platform, "device_type", "cpu", raising=False
    )

    assert glm_model.GlmLoopModel is glm_generic.GlmLoopModel
    assert glm_model.GlmLoopGenericModel is glm_generic.GlmLoopModel
    model = glm_model.GlmLoopModel(vllm_config=vllm_config)
    assert model.prefix == "model"
    model_named = glm_model.GlmLoopModel(vllm_config=vllm_config, prefix="custom")
    assert model_named.prefix == "custom"

    observed_prefix_in_super: list[str | None] = []

    def fake_super_init(self, *, vllm_config, prefix=""):
        nn.Module.__init__(self)
        observed_prefix_in_super.append(getattr(self, "prefix", None))
        self._seen_super_prefix = prefix
        self._seen_model_config = vllm_config.model_config

    monkeypatch.setattr(glm_mtp.DeepSeekMTP, "__init__", fake_super_init)

    @dataclass
    class _FakeMtpVllmConfig:
        model_config: object
        speculative_config: object
        compilation_config: object

    draft_cfg = SimpleNamespace(name="draft")
    mtp_vllm_config = _FakeMtpVllmConfig(
        model_config=SimpleNamespace(name="target"),
        speculative_config=SimpleNamespace(draft_model_config=draft_cfg),
        compilation_config=SimpleNamespace(mode=CompilationMode.NONE),
    )
    mtp_default = glm_mtp.GlmLoopMTP(vllm_config=mtp_vllm_config)
    assert observed_prefix_in_super == ["mtp"]
    assert mtp_default.prefix == "mtp"
    assert mtp_default._seen_super_prefix == "mtp"
    assert mtp_default._seen_model_config is draft_cfg

    mtp_named = glm_mtp.GlmLoopMTP(vllm_config=mtp_vllm_config, prefix="draft_mtp")
    assert observed_prefix_in_super == ["mtp", "draft_mtp"]
    assert mtp_named.prefix == "draft_mtp"


@pytest.mark.parametrize("dcp", [1, 2])
def test_dual_bank_mla_satisfies_loop_source_protocol_and_validates_regions(
    monkeypatch: pytest.MonkeyPatch, dcp: int
) -> None:
    """Real GlmLoopLaterCycleMLAAttention construction (with real MLAModules)
    binds GlmLoopDualBankMLAAttention, satisfies LoopSourceAttentionLayer,
    sets dcp_sharded=(dcp == 1), rejects non-VllmTPUMLAAttention cores, and
    integrates with KVCacheManager's fail-fast _resolve_attention_regions."""

    def _make_stub_tpu_mla(layer_name: str) -> VllmTPUMLAAttention:
        inst = object.__new__(VllmTPUMLAAttention)
        nn.Module.__init__(inst)
        inst.layer_name = layer_name
        inst.use_sparse = True
        return inst

    prelude_core = _make_stub_tpu_mla("model.layers.0.self_attn.mla_attn")
    prelude_core2 = _make_stub_tpu_mla("model.layers.1.self_attn.mla_attn")
    src_core = _make_stub_tpu_mla("model.layers.4.self_attn.mla_attn")
    dst_core = _make_stub_tpu_mla("model.layers.10.self_attn.mla_attn")
    captured_mla_modules = []

    class _FakeWrapper(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            # 9th positional arg is mla_modules
            captured_mla_modules.append(args[8])
            self.mla_attn = dst_core

    monkeypatch.setattr(glm_layers, "MultiHeadLatentAttentionWrapper", _FakeWrapper)

    source_attn = SimpleNamespace(
        hidden_size=64,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        qk_head_dim=24,
        v_head_dim=16,
        q_lora_rank=32,
        kv_lora_rank=16,
        num_heads=4,
        num_local_heads=4,
        scaling=0.25,
        max_position_embeddings=1024,
        is_v32=True,
        fused_qkv_a_proj=nn.Identity(),
        q_a_layernorm=nn.Identity(),
        q_b_proj=nn.Identity(),
        kv_a_layernorm=nn.Identity(),
        kv_b_proj=nn.Identity(),
        o_proj=nn.Identity(),
        rotary_emb=nn.Identity(),
        mla_attn=SimpleNamespace(mla_attn=src_core),
    )
    vllm_config = SimpleNamespace(
        cache_config=None,
        quant_config=None,
        additional_config={"loop_kv_cache_swa": True},
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp),
    )
    topk_buf = torch.zeros((4, 8), dtype=torch.int32)
    later = glm_layers.GlmLoopLaterCycleMLAAttention(
        vllm_config=vllm_config,
        source=source_attn,
        prefix="model.layers.10.self_attn",
        topk_indices_buffer=topk_buf,
        window=128,
    )
    assert len(captured_mla_modules) == 1
    assert captured_mla_modules[0].indexer_rotary_emb is None
    assert captured_mla_modules[0].topk_indices_buffer is topk_buf

    bound = later.mla_attn.mla_attn
    assert isinstance(bound, GlmLoopDualBankMLAAttention)
    assert getattr(src_core, "loop_source_layer_name", None) is None
    assert bound.loop_source_layer_name == "model.layers.4.self_attn.mla_attn"
    assert bound.source_mla is src_core
    assert src_core not in list(bound.modules())
    assert bound.sliding_window == 128
    assert bound.dcp_sharded is (dcp == 1)

    # Verify KVCacheManager's fail-fast region validation recognizes the real class:
    # non-colliding prelude layout passes; same-offset aliasing raises ValueError.
    src_core2 = _make_stub_tpu_mla("model.layers.5.self_attn.mla_attn")
    dst_core2 = _make_stub_tpu_mla("model.layers.11.self_attn.mla_attn")
    GlmLoopDualBankMLAAttention.bind(
        dst_core2,
        source_mla=src_core2,
        window_size=128,
        swa_kv_cache=True,
        dcp_sharded=True,
    )
    mla_page = 16 * 576
    ctx = {
        prelude_core.layer_name: prelude_core,
        prelude_core2.layer_name: prelude_core2,
        src_core.layer_name: src_core,
        src_core2.layer_name: src_core2,
        bound.layer_name: bound,
        dst_core2.layer_name: dst_core2,
    }
    full_stride = 4 * mla_page
    non_colliding_tensors = [
        KVCacheTensor(
            2 * full_stride,
            [
                prelude_core.layer_name,
                prelude_core2.layer_name,
                src_core.layer_name,
                src_core2.layer_name,
            ],
            mla_page,
            full_stride,
            0,
        ),
        KVCacheTensor(
            2 * full_stride,
            [bound.layer_name, dst_core2.layer_name],
            mla_page,
            full_stride,
            0,
        ),
    ]
    mla_spec = MLAAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.float8_e4m3fn,
        cache_dtype_str="fp8",
        page_size_padded=mla_page,
    )
    resolved = _resolve_attention_regions(
        non_colliding_tensors, ctx, lambda _n: mla_spec, {}
    )
    assert resolved[bound.layer_name] != resolved[src_core.layer_name]
    assert resolved[dst_core2.layer_name] != resolved[src_core2.layer_name]

    layer_stride = 2 * mla_page
    colliding_tensors = [
        KVCacheTensor(
            2 * layer_stride,
            [src_core.layer_name, src_core2.layer_name],
            layer_stride,
            mla_page,
            0,
        ),
        KVCacheTensor(
            2 * layer_stride,
            [bound.layer_name, dst_core2.layer_name],
            layer_stride,
            mla_page,
            0,
        ),
    ]
    resolved_col = _resolve_attention_regions(
        colliding_tensors, ctx, lambda _n: mla_spec, {}
    )
    assert resolved_col[bound.layer_name] != resolved_col[src_core.layer_name]
    assert resolved_col[dst_core2.layer_name] != resolved_col[src_core2.layer_name]

    # Non-VllmTPUMLAAttention cores must fail loudly instead of silently skipping bind.
    bad_source = SimpleNamespace(
        **{**source_attn.__dict__, "mla_attn": SimpleNamespace(mla_attn=nn.Identity())}
    )
    with pytest.raises(TypeError, match="VllmTPUMLAAttention"):
        glm_layers.GlmLoopLaterCycleMLAAttention(
            vllm_config=vllm_config,
            source=bad_source,
            prefix="model.layers.10.self_attn",
            topk_indices_buffer=topk_buf,
            window=128,
        )


def test_verify_and_update_model_config_and_is_deepseek_mla() -> None:
    """TPUGlmLoopConfig.verify_and_update_model_config expands nested configs
    idempotently, strips mrope_section, and _patched_is_deepseek_mla detects MLA."""
    text_cfg = _build_cropped_text_config()
    outer_cfg = glm_cfg.GlmLoopConfig(
        text_config=text_cfg,
        quantization_config={
            "ignored_layers": ["model.language_model.layers.4.mlp.gate"]
        },
    )
    arch_calls = 0

    def _get_arch():
        nonlocal arch_calls
        arch_calls += 1
        return f"arch_{arch_calls}"

    model_config = SimpleNamespace(
        hf_config=outer_cfg,
        hf_text_config=text_cfg,
        get_model_arch_config=_get_arch,
        model_arch_config=None,
    )
    TPUGlmLoopConfig.verify_and_update_model_config(model_config)
    assert text_cfg.num_hidden_layers == 18
    assert "mrope_section" not in text_cfg.rope_parameters
    ignored_first = list(outer_cfg.quantization_config["ignored_layers"])
    assert "model.layers.4.mlp.gate" in ignored_first
    assert "model.layers.10.mlp.gate" in ignored_first
    assert model_config.model_arch_config == "arch_1"

    # Second call must be idempotent on config fields and exclusions.
    TPUGlmLoopConfig.verify_and_update_model_config(model_config)
    assert text_cfg.num_hidden_layers == 18
    assert outer_cfg.quantization_config["ignored_layers"] == ignored_first
    assert model_config.model_arch_config == "arch_2"

    # _patched_is_deepseek_mla returns True for GLM-Loop text config with kv_lora_rank.
    assert glm_cfg._patched_is_deepseek_mla(SimpleNamespace(hf_text_config=text_cfg))
    no_mla = SimpleNamespace(model_type="glm_loop_text", kv_lora_rank=None)
    assert not glm_cfg._patched_is_deepseek_mla(SimpleNamespace(hf_text_config=no_mla))


def test_speculative_hf_config_override_passthrough_and_exclusions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Patched SpeculativeConfig.hf_config_override passes non-GLM configs
    through unchanged and rewrites GLM-Loop ignored_layers."""
    from copy import deepcopy

    from vllm.config.speculative import SpeculativeConfig

    current_fn = SpeculativeConfig.hf_config_override
    if getattr(current_fn, "_glm_loop_patched", False):
        unpatched_fn = glm_cfg._ORIG_SPEC_HF_CONFIG_OVERRIDE
    else:
        unpatched_fn = current_fn
    assert unpatched_fn is not None
    assert not getattr(unpatched_fn, "_glm_loop_patched", False)

    monkeypatch.setattr(
        SpeculativeConfig, "hf_config_override", staticmethod(unpatched_fn)
    )
    monkeypatch.setattr(glm_cfg, "_ORIG_SPEC_HF_CONFIG_OVERRIDE", None)
    glm_cfg._patch_speculative_hf_config_override()

    # (a) Non-GLM config pass-through matches unpatched original.
    ds_cfg_patched = SimpleNamespace(
        model_type="deepseek_v3",
        architectures=["DeepseekV3ForCausalLM"],
        num_nextn_predict_layers=1,
        update=lambda d: ds_cfg_patched.__dict__.update(d),
    )
    ds_cfg_unpatched = deepcopy(ds_cfg_patched)
    ds_cfg_unpatched.update = lambda d: ds_cfg_unpatched.__dict__.update(d)

    got = SpeculativeConfig.hf_config_override(ds_cfg_patched)
    expected = unpatched_fn(ds_cfg_unpatched)
    assert got.model_type == expected.model_type
    assert got.architectures == expected.architectures
    assert got.n_predict == expected.n_predict

    # (b) GLM-Loop config rewrites model.language_model.* and adds mtp.* entries.
    loop_cfg = glm_cfg.GlmLoopConfig(
        text_config=glm_cfg.GlmLoopTextConfig(),
        quantization_config={
            "ignored_layers": ["model.language_model.layers.3.mlp.gate"]
        },
    )
    mtp_cfg = SpeculativeConfig.hf_config_override(loop_cfg)
    ignored = set(mtp_cfg.quantization_config["ignored_layers"])
    assert "model.layers.3.mlp.gate" in ignored
    assert "mtp.model.layers.3.mlp.gate" in ignored


@pytest.mark.parametrize("coda_layers", [2, 0])
def test_glm_loop_model_forward_and_enter_region(
    monkeypatch: pytest.MonkeyPatch, coda_layers: int
) -> None:
    """Run real GlmLoopModel.forward and _enter_region against NumPy reference."""
    rng = np.random.default_rng(123)
    P_l, L, K, C = 2, 2, 2, coda_layers
    T, H = 5, 16
    cfg = SimpleNamespace(
        loop_prelude_layers=P_l,
        loop_layers=L,
        loop_cycles=K,
        loop_coda_layers=C,
        loop_swa_window=128,
    )
    layout = resolve_glm_loop_layout(cfg)
    weights = [
        rng.standard_normal((H, H)).astype(np.float32) * 0.1
        for _ in range(layout.effective_layers)
    ]
    gates_np = [
        (
            rng.standard_normal((1, H)).astype(np.float32) * 0.2,
            rng.standard_normal((1,)).astype(np.float32) * 0.05,
        )
        for _ in range(K)
    ]
    x0 = rng.standard_normal((T, H)).astype(np.float32)

    class _SimpleLayer(nn.Module):
        def __init__(self, w: np.ndarray) -> None:
            super().__init__()
            self.w = torch.from_numpy(w)

        def forward(self, positions, hidden_states, residual):
            del positions
            if residual is None:
                residual = hidden_states
                cur = hidden_states
            else:
                cur = hidden_states + residual
                residual = cur
            return cur @ self.w, residual

    model = object.__new__(glm_generic.GlmLoopModel)
    nn.Module.__init__(model)
    model.loop_layout = layout
    model.start_layer = 0
    model.end_layer = layout.effective_layers
    model.aux_hidden_state_layers = ()
    model.layers = nn.ModuleList(_SimpleLayer(w) for w in weights)
    model.loop_damp_gates = nn.ModuleList()
    with torch.no_grad():
        for w_g, b_g in gates_np:
            g = nn.Linear(H, 1, bias=True)
            g.weight.copy_(torch.from_numpy(w_g))
            g.bias.copy_(torch.from_numpy(b_g))
            model.loop_damp_gates.append(g)

    class _SumNorm(nn.Module):
        def forward(self, h, r=None):
            return (h + r, r) if r is not None else h

    model.norm = _SumNorm()
    monkeypatch.setattr(
        glm_generic,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )

    # Independent NumPy reference of the exact region/damping schedule.
    h_ref = x0.copy()
    eps = float(torch.finfo(torch.float32).eps)
    for s in range(P_l):
        h_ref = h_ref + h_ref @ weights[s]
    for c in range(K):
        cin = h_ref.copy()
        w_g, b_g = gates_np[c]
        rms = np.sqrt(np.mean(cin * cin, axis=-1, keepdims=True) + eps)
        beta = 1.0 / (1.0 + np.exp(-((cin / rms) @ w_g.T + b_g)))
        for off in range(L):
            slot = P_l + c * L + off
            h_ref = h_ref + h_ref @ weights[slot]
        h_ref = cin + beta * (h_ref - cin)
    for off in range(C):
        slot = P_l + K * L + off
        h_ref = h_ref + h_ref @ weights[slot]

    positions_2d = torch.arange(T).unsqueeze(0).expand(3, T)
    with torch.no_grad():
        out = model.forward(None, positions_2d, inputs_embeds=torch.from_numpy(x0))
    np.testing.assert_allclose(out.numpy(), h_ref, atol=1e-5, rtol=1e-5)


def test_glm_loop_backbone_selection_seam(monkeypatch: pytest.MonkeyPatch) -> None:
    """GlmLoopForCausalLM implements SupportsKVCacheGrouping/SupportsPP and
    instantiates its backbone via resolve_glm_loop_backbone_cls."""
    assert issubclass(glm_model.GlmLoopForCausalLM, SupportsKVCacheGrouping)
    assert supports_pp(glm_model.GlmLoopForCausalLM)
    assert (
        glm_model.resolve_glm_loop_backbone_cls(sentinel.vllm_config)
        is glm_generic.GlmLoopModel
    )

    cfg = _build_cropped_text_config()
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=cfg),
        quant_config=None,
    )
    instantiated: list[tuple[str, str]] = []

    class _FakeBackbone(nn.Module):
        def __init__(self, *, vllm_config, prefix=""):
            super().__init__()
            del vllm_config
            instantiated.append(("custom", prefix))
            self.layers = nn.ModuleList()

    monkeypatch.setattr(
        glm_model, "resolve_glm_loop_backbone_cls", lambda _cfg: _FakeBackbone
    )
    monkeypatch.setattr(
        glm_model,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=False),
    )
    monkeypatch.setattr(glm_model, "LogitsProcessor", lambda vocab_size: nn.Identity())

    lm = glm_model.GlmLoopForCausalLM(vllm_config=vllm_config, prefix="target")
    assert isinstance(lm.model, _FakeBackbone)
    assert instantiated == [("custom", "target.model")]


def test_glm_loop_set_moe_parameters_deduplicates_shared_later_cycles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Later-cycle slots share Cycle 0's MoE modules; set_moe_parameters must
    count each unique DeepseekV2MoE once and pass it to extract_moe_parameters."""

    class _FakeMoE(nn.Module):
        def __init__(self, experts: object) -> None:
            super().__init__()
            self.experts = experts

    shared_moe = _FakeMoE(sentinel.shared_experts)
    unique_moe = _FakeMoE(sentinel.coda_experts)
    dense_mlp = nn.Identity()

    monkeypatch.setattr(glm_model, "DeepseekV2MoE", _FakeMoE)
    extracted: list[object] = []

    stub = object.__new__(glm_model.GlmLoopForCausalLM)
    nn.Module.__init__(stub)
    stub.config = SimpleNamespace(n_group=4)
    stub.model = SimpleNamespace(
        layers=[
            SimpleNamespace(mlp=dense_mlp),
            SimpleNamespace(mlp=shared_moe),
            SimpleNamespace(mlp=shared_moe),  # Cycle 1 alias of Cycle 0 MoE
            SimpleNamespace(mlp=unique_moe),
        ]
    )
    stub.extract_moe_parameters = lambda mlp: extracted.append(mlp)

    stub.set_moe_parameters()
    assert stub.num_expert_groups == 4
    assert stub.num_moe_layers == 2
    assert stub.moe_mlp_layers == [shared_moe, unique_moe]
    assert stub.moe_layers == [sentinel.shared_experts, sentinel.coda_experts]
    assert extracted == [unique_moe]


def test_glm_loop_later_cycle_decoder_layer_and_mla_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise GlmLoopLaterCycleDecoderLayer.forward (residual=None and
    residual!=None) and GlmLoopLaterCycleMLAAttention.forward."""
    seen_attn: list[tuple[torch.Tensor, torch.Tensor]] = []

    class _FakeLaterAttn(nn.Module):
        def __init__(self, **kwargs) -> None:
            super().__init__()
            del kwargs

        def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor):
            seen_attn.append((positions, hidden_states))
            return hidden_states * 2.0

    class _FakeNorm(nn.Module):
        def __init__(self, scale: float) -> None:
            super().__init__()
            self.scale = scale

        def forward(
            self, x: torch.Tensor, residual: torch.Tensor | None = None
        ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
            if residual is None:
                return x * self.scale
            new_res = x + residual
            return new_res * self.scale, new_res

    class _FakeMlp(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 1.0

    real_later_attn_cls = glm_layers.GlmLoopLaterCycleMLAAttention
    monkeypatch.setattr(glm_layers, "DeepseekV2MLAAttention", SimpleNamespace)
    monkeypatch.setattr(glm_layers, "GlmLoopLaterCycleMLAAttention", _FakeLaterAttn)

    source = SimpleNamespace(
        hidden_size=4,
        routed_scaling_factor=1.0,
        self_attn=SimpleNamespace(),
        input_layernorm=_FakeNorm(0.5),
        post_attention_layernorm=_FakeNorm(0.25),
        mlp=_FakeMlp(),
    )
    layer = glm_layers.GlmLoopLaterCycleDecoderLayer(
        vllm_config=sentinel.vllm_config,
        prefix="model.layers.10",
        source=source,
        topk_indices_buffer=torch.zeros((2, 4), dtype=torch.int32),
        window=128,
    )
    pos = torch.tensor([0, 1])
    x = torch.tensor([[2.0, 4.0], [6.0, 8.0]])

    # Case 1: residual=None
    h1, r1 = layer(pos, x, None)
    assert seen_attn[-1][0] is pos
    # input_ln: res=x, h=0.5*x; attn: 2*(0.5*x)=x; post_ln: res=x+x=2x, h=0.25*(2x)=0.5x
    # mlp: 0.5x + 1
    torch.testing.assert_close(r1, 2.0 * x)
    torch.testing.assert_close(h1, 0.5 * x + 1.0)

    # Case 2: residual != None
    res_in = torch.ones_like(x)
    h2, r2 = layer(pos, x, res_in)
    assert seen_attn[-1][0] is pos
    # input_ln: new_res = x + 1, h = 0.5*(x+1); attn: (x+1); post_ln: res=2*(x+1),
    # h = 0.25 * 2*(x+1) = 0.5*(x+1); mlp: 0.5*(x+1) + 1
    torch.testing.assert_close(r2, 2.0 * (x + res_in))
    torch.testing.assert_close(h2, 0.5 * (x + res_in) + 1.0)

    # Also exercise real GlmLoopLaterCycleMLAAttention.forward directly.
    mla_stub = object.__new__(real_later_attn_cls)
    nn.Module.__init__(mla_stub)
    wrapper_seen: list[tuple[object, ...]] = []
    mla_stub.mla_attn = lambda p, h, l4: (wrapper_seen.append((p, h, l4)), h * 3.0)[1]
    mla_out = mla_stub.forward(pos, x, llama_4_scaling=None)
    assert wrapper_seen == [(pos, x, None)]
    torch.testing.assert_close(mla_out, x * 3.0)


def test_glm_loop_remap_checkpoint_weights_and_gate_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify weights.py remapping and GlmLoopForCausalLM gate validation."""
    cfg = glm_cfg.GlmLoopTextConfig(
        num_hidden_layers=78,
        loop_prelude_layers=26,
        loop_layers=28,
        loop_cycles=2,
        loop_coda_layers=24,
    )
    layout = resolve_glm_loop_layout(cfg)
    t = torch.zeros(1)
    raw = [
        ("model.language_model.layers.54.self_attn.indexers_proj.weight", t),
        ("model.visual.patch_embed.weight", t),
        ("visual.merger.weight", t),
        ("model.language_model.layers.78.eh_proj.weight", t),
        ("model.language_model.loop_region_gate_1_0.weight", t),
    ]
    remapped = [
        name for name, _ in glm_weights.remap_glm_loop_checkpoint_weights(raw, layout)
    ]
    assert remapped == [
        "model.layers.82.self_attn.indexer.weights_proj.weight",
        "model.loop_damp_gates.0.weight",
    ]

    monkeypatch.setattr(
        glm_model, "get_pp_group", lambda: SimpleNamespace(world_size=1)
    )
    monkeypatch.setattr(glm_model, "prebuild_dcp_mla_ops", lambda _rank: None)

    stub = object.__new__(glm_model.GlmLoopForCausalLM)
    nn.Module.__init__(stub)
    stub.config = cfg
    stub.model = SimpleNamespace(loop_layout=layout)
    stub._loaded_weights = {"model.loop_damp_gates.0.weight"}
    with pytest.raises(RuntimeError, match="missing damp gates"):
        stub.process_weights_after_loading()
    assert stub._loaded_weights is None

    stub._loaded_weights = {
        "model.loop_damp_gates.0.weight",
        "model.loop_damp_gates.0.bias",
        "model.loop_damp_gates.1.weight",
        "model.loop_damp_gates.1.bias",
    }
    stub.process_weights_after_loading()
    assert stub._loaded_weights is None


def test_glm_loop_mtp_normalize_load_and_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify GlmLoopMTP weight normalization, filtering, and 2D position collapse."""
    assert (
        glm_mtp.GlmLoopMTP._normalize_weight_name(
            "model.language_model.layers.78.self_attn.indexers_proj.weight"
        )
        == "model.layers.78.self_attn.indexer.weights_proj.weight"
    )

    captured_weights: list[str] = []
    captured_positions: list[torch.Tensor] = []

    def fake_super_load(self, weights):
        del self
        names = [n for n, _ in weights]
        captured_weights.extend(names)
        return set(names)

    def fake_super_forward(self, *, positions, **kwargs):
        del self, kwargs
        captured_positions.append(positions)
        return positions

    monkeypatch.setattr(glm_mtp.DeepSeekMTP, "load_weights", fake_super_load)
    monkeypatch.setattr(glm_mtp.DeepSeekMTP, "forward", fake_super_forward)

    mtp = object.__new__(glm_mtp.GlmLoopMTP)
    t = torch.zeros(1)
    loaded = mtp.load_weights(
        [
            ("model.visual.x", t),
            ("visual.y", t),
            ("loop_region_gate_1_0.weight", t),
            ("model.language_model.loop_region_gate_1_1.bias", t),
            ("model.language_model.layers.78.eh_proj.weight", t),
            ("model.language_model.layers.78.self_attn.indexers_proj.weight", t),
        ]
    )
    assert captured_weights == [
        "model.layers.78.eh_proj.weight",
        "model.layers.78.self_attn.indexer.weights_proj.weight",
    ]
    assert loaded == set(captured_weights)

    pos_2d = torch.tensor([[1, 2, 3], [1, 2, 3], [1, 2, 3]])
    mtp.forward(None, pos_2d, torch.zeros(3, 4))
    assert captured_positions[0].ndim == 1
    torch.testing.assert_close(captured_positions[0], torch.tensor([1, 2, 3]))


@pytest.mark.parametrize(
    ("arch", "disable_hma", "swa", "expected"),
    [
        ("GlmLoopForCausalLM", False, True, ["BLNHC"]),
        ("GlmLoopForConditionalGeneration", False, True, ["BLNHC"]),
        ("GlmLoopForCausalLM", True, True, ["LBNHC", "BLNHC"]),
        ("GlmLoopForCausalLM", False, False, ["LBNHC", "BLNHC"]),
        ("DeepseekV3ForCausalLM", False, True, ["LBNHC", "BLNHC"]),
    ],
)
def test_tpu_platform_override_supported_kv_cache_layouts(
    arch: str, disable_hma: bool, swa: bool, expected: list[str]
) -> None:
    """Verify GLM-Loop BLNHC layout override and fallback conditions."""
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(architectures=[arch]),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=disable_hma),
        additional_config={"loop_kv_cache_swa": swa},
    )
    got = _override_supported_kv_cache_layouts(vllm_config, ["LBNHC", "BLNHC"])
    assert got == expected


def test_tpu_glm_loop_config_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify TPUGlmLoopConfig fail-fast guards on unsupported configs."""
    from vllm_torchtpu import envs

    def _make_cfg(
        *,
        window: int = 128,
        pp: int = 1,
        pcp: int = 1,
        spec_method: str | None = None,
        additional: dict | None = None,
        cache_config: object = None,
    ) -> SimpleNamespace:
        return SimpleNamespace(
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(
                    loop_swa_window=window,
                    kv_lora_rank=512,
                    qk_rope_head_dim=64,
                )
            ),
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=pp,
                prefill_context_parallel_size=pcp,
                decode_context_parallel_size=1,
            ),
            additional_config=additional or {},
            cache_config=cache_config,
            speculative_config=(
                None if spec_method is None else SimpleNamespace(method=spec_method)
            ),
        )

    assert GlmLoopDualBankMLAAttention.supported_pcp_sharding_plans == frozenset()
    monkeypatch.setattr(envs, "TPU_MOE_SEQUENCE_PARALLEL", False)
    TPUGlmLoopConfig.verify_and_update_config(_make_cfg())
    TPUGlmLoopConfig.verify_and_update_config(_make_cfg(spec_method="mtp"))

    with pytest.raises(ValueError, match="positive multiple of 128"):
        TPUGlmLoopConfig.verify_and_update_config(_make_cfg(window=64))
    with pytest.raises(NotImplementedError, match="GLM Loop"):
        TPUGlmLoopConfig.verify_and_update_config(_make_cfg(pp=2))
    with pytest.raises(NotImplementedError, match="prefill-context-parallel-size 1"):
        TPUGlmLoopConfig.verify_and_update_config(_make_cfg(pcp=2))
    with pytest.raises(ValueError, match="speculative method 'mtp'"):
        TPUGlmLoopConfig.verify_and_update_config(_make_cfg(spec_method="eagle3"))

    # Baseline (generic) backbone rejects unified sparse MLA KV cache.
    monkeypatch.setattr(envs, "TPU_SPARSE_MLA_UNIFIED_CACHE", True)
    with pytest.raises(NotImplementedError, match="split-bank MLA"):
        TPUGlmLoopConfig.verify_and_update_config(
            _make_cfg(cache_config=SimpleNamespace(block_size=1024, cache_dtype="fp8"))
        )
    monkeypatch.setattr(envs, "TPU_SPARSE_MLA_UNIFIED_CACHE", False)
    TPUGlmLoopConfig.verify_and_update_config(
        _make_cfg(cache_config=SimpleNamespace(block_size=1024, cache_dtype="fp8"))
    )

    monkeypatch.setattr(envs, "TPU_MOE_SEQUENCE_PARALLEL", True)
    with pytest.raises(ValueError, match="TPU_MOE_SEQUENCE_PARALLEL"):
        TPUGlmLoopConfig.verify_and_update_config(_make_cfg())


def test_glm_loop_config_sub_configs() -> None:
    """GlmLoopConfig exposes text_config and vision_config sub-configs."""
    assert glm_cfg.GlmLoopConfig.sub_configs == {
        "text_config": glm_cfg.GlmLoopTextConfig,
        "vision_config": glm_cfg.GlmLoopVisionConfig,
    }
