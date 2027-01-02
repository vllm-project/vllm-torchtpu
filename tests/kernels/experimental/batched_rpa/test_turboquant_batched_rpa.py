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
"""Tests for zero-kernel-change Hadamard + native FP4 TurboQuant in Batched RPA."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.kv_cache_layout import KVCacheLayout as VllmKVCacheLayout

from vllm_torchtpu.kernels.experimental.batched_rpa import configs
from vllm_torchtpu.kernels.experimental.batched_rpa import wrapper as rpa_batched
from vllm_torchtpu.layers.adapter import attention as attn_adapter
from vllm_torchtpu.layers.adapter.turboquant_config import check_turboquant_config
from vllm_torchtpu.layers.core import turboquant as tq


def _cosine_and_rel_l2(got: np.ndarray, ref: np.ndarray) -> tuple[float, float]:
    got_f = got.astype(np.float64).reshape(-1)
    ref_f = ref.astype(np.float64).reshape(-1)
    cos = float(
        np.dot(got_f, ref_f) / (np.linalg.norm(got_f) * np.linalg.norm(ref_f) + 1e-12)
    )
    rel_l2 = float(np.linalg.norm(got_f - ref_f) / (np.linalg.norm(ref_f) + 1e-12))
    return cos, rel_l2


def _causal_gqa_ref(
    q: jax.Array,  # [T_q, H_q, D]
    k: jax.Array,  # [T_kv, H_kv, D]
    v: jax.Array,  # [T_kv, H_kv, D]
    q_offset: int,
    sm_scale: float,
) -> jax.Array:
    """Exact fp32 causal GQA attention reference for a single sequence."""
    t_q, h_q, d = q.shape
    t_kv, h_kv, _ = k.shape
    group = h_q // h_kv
    q_g = q.astype(jnp.float32).reshape(t_q, h_kv, group, d)
    scores = jnp.einsum("thgd,shd->hgts", q_g, k.astype(jnp.float32)) * sm_scale
    q_pos = q_offset + jnp.arange(t_q)[:, None]
    k_pos = jnp.arange(t_kv)[None, :]
    probs = jax.nn.softmax(jnp.where(k_pos <= q_pos, scores, -1e30), axis=-1)
    return jnp.einsum("hgts,shd->thgd", probs, v.astype(jnp.float32)).reshape(
        t_q, h_q, d
    )


def _fake_gqa_vllm_config(
    *,
    cache_dtype: str = "turboquant_4bit_nc",
    head_size: int = 128,
    backend: AttentionBackendEnum | None = None,
    is_hybrid: bool = False,
    skip_layers: list[str] | None = None,
    hf_text_config: object | None = None,
    kv_transfer_config: object | None = None,
    kv_offloading_size: float | None = None,
) -> Any:
    return SimpleNamespace(
        cache_config=SimpleNamespace(
            cache_dtype=cache_dtype,
            kv_cache_dtype_skip_layers=skip_layers or [],
            kv_offloading_size=kv_offloading_size,
            get_resolved_kv_cache_layout=lambda: VllmKVCacheLayout.LBHNC,
        ),
        model_config=SimpleNamespace(
            use_mla=False,
            is_hybrid=is_hybrid,
            hf_text_config=hf_text_config,
            get_head_size=lambda: head_size,
        ),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        attention_config=SimpleNamespace(backend=backend),
        kv_transfer_config=kv_transfer_config,
    )


@pytest.mark.parametrize("head_dim", [128, 256])
def test_fp4_hadamard_roundtrip(head_dim: int) -> None:
    """bf16 Hadamard + native FP4 preserves outlier-heavy and all-zero KV rows."""
    rng = np.random.default_rng(42 + head_dim)
    x = rng.standard_normal((64, 4, head_dim)).astype(np.float32)
    x[:, :, 0] *= 25.0
    x[:, :, head_dim // 2] *= 18.0
    x[0] = 0.0  # Exercises _FP4_SCALE_EPS floor (e.g. KV-sharing zero rows).
    h_bf16 = jnp.asarray(tq.hadamard_matrix(head_dim), dtype=jnp.bfloat16)
    packed, scale = tq.quantize_fp4_hadamard_per_token(jnp.asarray(x), h_bf16)
    assert packed.dtype == jnp.uint8
    assert packed.shape == (64, 4, head_dim // 2)
    assert scale.dtype == jnp.bfloat16
    assert scale.shape == (64, 4)

    recon = np.asarray(tq.dequant_fp4_hadamard_per_token_ref(packed, scale, h_bf16))
    assert np.isfinite(recon).all()
    assert np.allclose(recon[0], 0.0)
    cos, rel_l2 = _cosine_and_rel_l2(recon, x)
    assert cos > 0.99, f"head_dim={head_dim}: cos={cos:.6f}"
    assert rel_l2 < 0.15, f"head_dim={head_dim}: rel_l2={rel_l2:.6f}"


@pytest.mark.parametrize("head_dim", [128, 256])
def test_v_3bit_hadamard_roundtrip(head_dim: int) -> None:
    """bf16 Hadamard + 2+1 bit-plane 3-bit V preserves outlier-heavy and zero rows."""
    rng = np.random.default_rng(142 + head_dim)
    x = rng.standard_normal((64, 4, head_dim)).astype(np.float32)
    x[:, :, 0] *= 25.0
    x[:, :, head_dim // 2] *= 18.0
    x[0] = 0.0
    h_bf16 = jnp.asarray(tq.hadamard_matrix(head_dim), dtype=jnp.bfloat16)
    packed, scale = tq.quantize_v_3bit_hadamard_per_token(jnp.asarray(x), h_bf16)
    assert packed.dtype == jnp.uint8
    assert packed.shape == (64, 4, (3 * head_dim) // 8)
    assert scale.dtype == jnp.bfloat16
    assert scale.shape == (64, 4)

    recon = np.asarray(tq.dequant_v_3bit_hadamard_per_token_ref(packed, scale, h_bf16))
    assert np.isfinite(recon).all()
    assert np.allclose(recon[0], 0.0)
    cos, rel_l2 = _cosine_and_rel_l2(recon, x)
    assert cos > 0.97, f"head_dim={head_dim}: cos={cos:.6f}"
    assert rel_l2 < 0.25, f"head_dim={head_dim}: rel_l2={rel_l2:.6f}"


def test_check_turboquant_config_gqa() -> None:
    """Validate GQA TurboQuant config gating and CUSTOM backend auto-selection."""
    for preset in ("turboquant_4bit_nc", "turboquant_3bit_nc"):
        cfg = _fake_gqa_vllm_config(cache_dtype=preset)
        check_turboquant_config(cfg)
        assert cfg.attention_config.backend == AttentionBackendEnum.CUSTOM

    with pytest.raises(NotImplementedError, match="CUSTOM"):
        check_turboquant_config(
            _fake_gqa_vllm_config(backend=AttentionBackendEnum.FLASH_ATTN)
        )
    with pytest.raises(NotImplementedError, match="hybrid"):
        check_turboquant_config(_fake_gqa_vllm_config(is_hybrid=True))
    with pytest.raises(NotImplementedError, match="head_dim"):
        check_turboquant_config(_fake_gqa_vllm_config(head_size=64))
    mixed_cfg = _fake_gqa_vllm_config(head_size=256)

    class _FakeArchConfig:
        total_num_hidden_layers = 2

        def __getitem__(self, idx: int) -> SimpleNamespace:
            return SimpleNamespace(head_size=256 if idx == 0 else 96)

    mixed_cfg.model_config.model_arch_config = _FakeArchConfig()
    with pytest.raises(NotImplementedError, match="head_dim"):
        check_turboquant_config(mixed_cfg)
    with pytest.raises(NotImplementedError, match="skip_layers"):
        check_turboquant_config(_fake_gqa_vllm_config(skip_layers=["layers.0"]))
    with pytest.raises(NotImplementedError, match="kv_transfer_config"):
        check_turboquant_config(
            _fake_gqa_vllm_config(
                kv_transfer_config=SimpleNamespace(
                    kv_connector="TPURaidenOffloadingConnector"
                )
            )
        )
    with pytest.raises(NotImplementedError, match="kv_offloading_size"):
        check_turboquant_config(_fake_gqa_vllm_config(kv_offloading_size=16.0))


def test_batched_rpa_kv_cache_shape_uint8_guard(monkeypatch) -> None:
    """`torch.uint8` only uses the packed TQ shape when TQ is active in config."""
    from jax.experimental.pallas import tpu as pltpu

    monkeypatch.setattr(
        attn_adapter, "get_chip_version", lambda: pltpu.ChipVersion.TPU_7X
    )
    tq_cfg = _fake_gqa_vllm_config(cache_dtype="turboquant_4bit_nc")
    monkeypatch.setattr(attn_adapter, "get_current_vllm_config_or_none", lambda: tq_cfg)
    monkeypatch.setattr(attn_adapter, "get_current_vllm_config", lambda: tq_cfg)
    # TPU v7x, H_kv=4, D=128, unified K4V4: K(64B)+V(64B)+scales(4B)=132B -> align 160B.
    literal_k4v4_shape = (4, 4, 40, 4, 128)
    expected = attn_adapter.PallasBatchedRPAAttentionBackend.get_kv_cache_shape(
        4, 128, 4, 128, "turboquant_4bit_nc"
    )
    got_u8 = attn_adapter.PallasBatchedRPAAttentionBackend.get_kv_cache_shape(
        4, 128, 4, 128, torch.uint8
    )
    assert expected == literal_k4v4_shape
    assert got_u8 == literal_k4v4_shape
    assert (
        attn_adapter.PallasBatchedRPAAttentionBackend.get_kv_cache_page_size_bytes(
            128, 4, 128, "turboquant_4bit_nc"
        )
        == 4 * 40 * 4 * 128
    )
    assert attn_adapter.PallasBatchedRPAAttentionBackend.get_kv_cache_shape(
        4, 128, 4, 256, "turboquant_4bit_nc"
    ) == (4, 4, 72, 4, 128)

    # Unified K4V3: K(64B)+V(48B)+scales(4B)=116B -> align 128B (2.0x FP8).
    tq3_cfg = _fake_gqa_vllm_config(cache_dtype="turboquant_3bit_nc")
    monkeypatch.setattr(
        attn_adapter, "get_current_vllm_config_or_none", lambda: tq3_cfg
    )
    monkeypatch.setattr(attn_adapter, "get_current_vllm_config", lambda: tq3_cfg)
    literal_k4v3_shape = (4, 4, 32, 4, 128)
    assert (
        attn_adapter.PallasBatchedRPAAttentionBackend.get_kv_cache_shape(
            4, 128, 4, 128, "turboquant_3bit_nc"
        )
        == literal_k4v3_shape
    )
    assert (
        attn_adapter.PallasBatchedRPAAttentionBackend.get_kv_cache_shape(
            4, 128, 4, 128, torch.uint8
        )
        == literal_k4v3_shape
    )
    assert attn_adapter.PallasBatchedRPAAttentionBackend.get_kv_cache_shape(
        4, 128, 4, 256, "turboquant_3bit_nc"
    ) == (4, 4, 64, 4, 128)

    fp8_cfg = _fake_gqa_vllm_config(cache_dtype="fp8")
    monkeypatch.setattr(
        attn_adapter, "get_current_vllm_config_or_none", lambda: fp8_cfg
    )
    monkeypatch.setattr(attn_adapter, "get_current_vllm_config", lambda: fp8_cfg)
    non_tq_u8 = attn_adapter.PallasBatchedRPAAttentionBackend.get_kv_cache_shape(
        4, 128, 4, 128, torch.uint8
    )
    assert non_tq_u8 == (4, 8, 32, 4, 128)


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    ("num_q_heads", "num_kv_heads", "head_dim", "packed_k4v3"),
    [
        (32, 4, 128, False),  # Qwen3-30B Unified K4V4
        (32, 4, 128, True),  # Qwen3-30B Unified K4V3
        (4, 1, 256, False),  # D=256 Unified K4V4
        (4, 1, 256, True),  # D=256 Unified K4V3
    ],
)
def test_batched_rpa_turboquant_prefill_then_decode(
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    packed_k4v3: bool,
) -> None:
    """Prefill then decode with unified K4V4/K4V3 matches exact dequant ref."""
    page_size, prefill_len, num_seqs, pages_per_seq = 256, 300, 2, 4
    total_pages = num_seqs * pages_per_seq
    sm_scale = 1.0 / math.sqrt(head_dim)
    h_bf16 = jnp.asarray(tq.hadamard_matrix(head_dim), dtype=jnp.bfloat16)

    rng = np.random.default_rng(100 + head_dim)
    q_pre = rng.standard_normal((num_seqs * prefill_len, num_q_heads, head_dim)).astype(
        np.float32
    )
    k_pre = rng.standard_normal(
        (num_seqs * prefill_len, num_kv_heads, head_dim)
    ).astype(np.float32)
    v_pre = rng.standard_normal(
        (num_seqs * prefill_len, num_kv_heads, head_dim)
    ).astype(np.float32)
    k_pre[:, :, 0] *= 15.0
    v_pre[:, :, 1] *= 12.0
    q_dec = rng.standard_normal((num_seqs, num_q_heads, head_dim)).astype(np.float32)
    k_dec = rng.standard_normal((num_seqs, num_kv_heads, head_dim)).astype(np.float32)
    v_dec = rng.standard_normal((num_seqs, num_kv_heads, head_dim)).astype(np.float32)

    kv_cache_shape = rpa_batched.get_kv_cache_shape(
        total_num_pages=total_pages,
        page_size=page_size,
        actual_num_kv_heads=num_kv_heads,
        actual_head_dim=head_dim,
        kv_dtype=jnp.uint8,
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
        use_per_token_scale=True,
        scale_dtype=jnp.dtype(jnp.bfloat16),
        packed_k4v3=packed_k4v3,
        packed_k4v4=not packed_k4v3,
    )
    kv_cache = jnp.full(kv_cache_shape, 0xFF, dtype=jnp.uint8)
    page_indices = jnp.arange(total_pages, dtype=jnp.int32)

    def _run_step(q_arr, k_arr, v_arr, cache, kv_lens, cu_q_lens, dist):
        q_j = jnp.asarray(q_arr, dtype=jnp.bfloat16)
        k_u8, k_sc = tq.quantize_fp4_hadamard_per_token(jnp.asarray(k_arr), h_bf16)
        if packed_k4v3:
            v_u8, v_sc = tq.quantize_v_3bit_hadamard_per_token(
                jnp.asarray(v_arr), h_bf16
            )
            v_dq = tq.dequant_v_3bit_hadamard_per_token_ref(v_u8, v_sc, h_bf16)
        else:
            v_u8, v_sc = tq.quantize_fp4_hadamard_per_token(jnp.asarray(v_arr), h_bf16)
            v_dq = tq.dequant_fp4_hadamard_per_token_ref(v_u8, v_sc, h_bf16)
        q_rot = tq.rotate(q_j, h_bf16).astype(jnp.bfloat16)
        out_rot, new_cache = rpa_batched.ragged_paged_attention(
            q_rot,
            k_u8,
            v_u8,
            cache,
            kv_lens,
            page_indices,
            cu_q_lens,
            dist,
            sm_scale=sm_scale,
            use_per_token_scale=True,
            per_token_scale_dtype=jnp.dtype(jnp.bfloat16),
            packed_k4v3=packed_k4v3,
            packed_k4v4=not packed_k4v3,
            dynamic_k_scale=k_sc,
            dynamic_v_scale=v_sc,
            kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
        )
        out = np.asarray(
            tq.rotate(out_rot.astype(jnp.bfloat16), h_bf16).astype(jnp.float32)
        )
        k_dq = tq.dequant_fp4_hadamard_per_token_ref(k_u8, k_sc, h_bf16)
        return out, new_cache, q_j, k_dq, v_dq

    out_pre, kv_cache, q_pre_j, k_pre_dq, v_pre_dq = _run_step(
        q_pre,
        k_pre,
        v_pre,
        kv_cache,
        jnp.array([prefill_len, prefill_len], dtype=jnp.int32),
        jnp.array([0, prefill_len, 2 * prefill_len], dtype=jnp.int32),
        jnp.array([0, 0, num_seqs], dtype=jnp.int32),
    )
    out_dec, _, q_dec_j, k_dec_dq, v_dec_dq = _run_step(
        q_dec,
        k_dec,
        v_dec,
        kv_cache,
        jnp.array([prefill_len + 1, prefill_len + 1], dtype=jnp.int32),
        jnp.array([0, 1, 2], dtype=jnp.int32),
        jnp.array([num_seqs, num_seqs, num_seqs], dtype=jnp.int32),
    )

    for s in range(num_seqs):
        sl = slice(s * prefill_len, (s + 1) * prefill_len)
        for tag, got, q_s, k_dq, v_dq, k_fp, v_fp, q_off in [
            (
                "prefill",
                out_pre[sl],
                q_pre_j[sl],
                k_pre_dq[sl],
                v_pre_dq[sl],
                jnp.asarray(k_pre[sl]),
                jnp.asarray(v_pre[sl]),
                0,
            ),
            (
                "decode",
                out_dec[s : s + 1],
                q_dec_j[s : s + 1],
                jnp.concatenate([k_pre_dq[sl], k_dec_dq[s : s + 1]], axis=0),
                jnp.concatenate([v_pre_dq[sl], v_dec_dq[s : s + 1]], axis=0),
                jnp.concatenate(
                    [jnp.asarray(k_pre[sl]), jnp.asarray(k_dec[s : s + 1])], axis=0
                ),
                jnp.concatenate(
                    [jnp.asarray(v_pre[sl]), jnp.asarray(v_dec[s : s + 1])], axis=0
                ),
                prefill_len,
            ),
        ]:
            ref_dq = np.asarray(_causal_gqa_ref(q_s, k_dq, v_dq, q_off, sm_scale))
            ref_fp = np.asarray(_causal_gqa_ref(q_s, k_fp, v_fp, q_off, sm_scale))
            cos_dq, l2_dq = _cosine_and_rel_l2(got, ref_dq)
            cos_fp, _ = _cosine_and_rel_l2(got, ref_fp)
            assert cos_dq > 0.999 and l2_dq < 0.04, (
                f"{tag} seq {s} vs dequant ref: cos={cos_dq:.6f}, rel_l2={l2_dq:.6f}"
            )
            # Measured bf16-ref cosine on 15x-outlier synthetic KV is ~0.97-0.98.
            assert cos_fp > 0.95, f"{tag} seq {s} vs bf16 ref: cos={cos_fp:.6f}"


@pytest.mark.tpu_test
@pytest.mark.parametrize("preset", ["turboquant_4bit_nc", "turboquant_3bit_nc"])
def test_pallas_rpa_kernel_batched_turboquant_wiring(preset: str) -> None:
    """Exercise `_pallas_rpa_kernel_batched(..., turboquant_preset=...)` wiring."""
    from jax.sharding import Mesh

    num_q_heads, num_kv_heads, head_dim, page_size = 8, 4, 128, 128
    seq_len, total_pages = 160, 4
    sm_scale = 1.0 / math.sqrt(head_dim)
    rng = np.random.default_rng(77)
    q = jnp.asarray(
        rng.standard_normal((seq_len, num_q_heads, head_dim)), dtype=jnp.bfloat16
    )
    k = jnp.asarray(
        rng.standard_normal((seq_len, num_kv_heads, head_dim)), dtype=jnp.bfloat16
    )
    v = jnp.asarray(
        rng.standard_normal((seq_len, num_kv_heads, head_dim)), dtype=jnp.bfloat16
    )
    kv_shape = attn_adapter.PallasBatchedRPAAttentionBackend.get_kv_cache_shape(
        total_pages, page_size, num_kv_heads, head_dim, preset
    )
    kv_cache = jnp.full(kv_shape, 0xFF, dtype=jnp.uint8)
    mesh = Mesh(np.asarray(jax.devices()[:1]).reshape(1, 1), ("data", "model"))
    _, out = attn_adapter._pallas_rpa_kernel_batched(
        kv_cache,
        q,
        k,
        v,
        jnp.array([seq_len], dtype=jnp.int32),
        jnp.arange(total_pages, dtype=jnp.int32),
        jnp.array([0, seq_len], dtype=jnp.int32),
        jnp.array([0, 0, 1], dtype=jnp.int32),
        None,
        None,
        None,
        None,
        mesh=mesh,
        sliding_window=None,
        sm_scale=sm_scale,
        skip_kv_update=False,
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
        turboquant_preset=preset,
    )
    h_bf16 = jnp.asarray(tq.hadamard_matrix(head_dim), dtype=jnp.bfloat16)
    k_u8, k_sc = tq.quantize_fp4_hadamard_per_token(k, h_bf16)
    k_dq = tq.dequant_fp4_hadamard_per_token_ref(k_u8, k_sc, h_bf16)
    if preset == "turboquant_3bit_nc":
        v_u8, v_sc = tq.quantize_v_3bit_hadamard_per_token(v, h_bf16)
        v_dq = tq.dequant_v_3bit_hadamard_per_token_ref(v_u8, v_sc, h_bf16)
    else:
        v_u8, v_sc = tq.quantize_fp4_hadamard_per_token(v, h_bf16)
        v_dq = tq.dequant_fp4_hadamard_per_token_ref(v_u8, v_sc, h_bf16)
    ref = np.asarray(_causal_gqa_ref(q, k_dq, v_dq, 0, sm_scale))
    cos, rel_l2 = _cosine_and_rel_l2(np.asarray(out), ref)
    assert cos > 0.999 and rel_l2 < 0.04, f"cos={cos:.6f}, rel_l2={rel_l2:.6f}"


@pytest.mark.parametrize(
    ("preset", "expected_words_per_tok"),
    [
        ("turboquant_4bit_nc", 160),
        ("turboquant_3bit_nc", 128),
    ],
)
def test_pallas_rpa_kernel_impl_4d_shared_pool_turboquant(
    monkeypatch, preset: str, expected_words_per_tok: int
) -> None:
    """4-D shared SEQ_ALONG_LANE pool (non-hybrid HMA) re-views cleanly for TQ."""
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh

    import vllm_torchtpu.layers.adapter.attention as attn_adapter

    monkeypatch.setattr(
        attn_adapter, "get_chip_version", lambda: pltpu.ChipVersion.TPU_7X
    )
    num_blocks, page_size, head_dim = 4, 128, 128
    # SWA Hkv=4 and Full Hkv=2 share a 4-D pool sized for the Hkv=4 layer.
    pool_shape = (num_blocks, expected_words_per_tok, 4, page_size)
    mesh = Mesh(np.asarray(jax.devices()[:1]).reshape(1, 1), ("data", "model"))
    for num_kv_heads in (4, 2):
        expected_native = attn_adapter._per_token_fp4_kv_cache_shape(
            1, page_size, num_kv_heads, head_dim, preset=preset
        )
        assert expected_native == (
            1,
            num_kv_heads,
            expected_words_per_tok // 4,
            4,
            page_size,
        )
        pages_per_pool = int(np.prod(pool_shape[1:])) // int(np.prod(expected_native))
        assert pages_per_pool == (4 // num_kv_heads)
        seen: list[tuple[int, ...]] = []

        def _fake_rpa(q, k, v, kv_cache, *args, _seen=seen, **kwargs):
            _seen.append(tuple(kv_cache.shape))
            return jnp.zeros_like(q), kv_cache

        kv_pool = jnp.zeros(pool_shape, dtype=jnp.uint8)
        q = jnp.zeros((4, 8, head_dim), dtype=jnp.bfloat16)
        k = jnp.zeros((4, num_kv_heads, head_dim), dtype=jnp.bfloat16)
        v = jnp.zeros((4, num_kv_heads, head_dim), dtype=jnp.bfloat16)
        new_pool, out = attn_adapter._pallas_rpa_kernel_impl(
            kv_pool,
            q,
            k,
            v,
            jnp.array([4], dtype=jnp.int32),
            jnp.arange(num_blocks, dtype=jnp.int32),
            jnp.array([0, 4], dtype=jnp.int32),
            jnp.array([0, 0, 1], dtype=jnp.int32),
            None,
            None,
            None,
            None,
            mesh=mesh,
            sliding_window=None,
            skip_kv_update=False,
            rpa_func=_fake_rpa,
            shard=False,
            kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
            turboquant_preset=preset,
        )
        assert seen == [(num_blocks * pages_per_pool, *expected_native[1:])]
        assert tuple(new_pool.shape) == pool_shape
        assert tuple(out.shape) == tuple(q.shape)


def test_validate_inputs_packed_k4v4_k4v3_errors() -> None:
    """validate_inputs rejects mutually exclusive flags and unaligned head_dims."""
    base_serve = dict(
        num_seqs=1,
        page_size=128,
        total_q_tokens=4,
        num_page_indices=1,
        dtype_q=jnp.bfloat16,
        dtype_kv=jnp.uint8,
        dtype_out=jnp.bfloat16,
        per_token_scale=True,
        per_token_scale_dtype=jnp.dtype(jnp.bfloat16),
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
    )
    kv_lens = jnp.array([4], dtype=jnp.int32)
    page_indices = jnp.array([0], dtype=jnp.int32)
    cu_q_lens = jnp.array([0, 4], dtype=jnp.int32)
    distribution = jnp.array([0, 0, 1], dtype=jnp.int32)

    def _run_validate(head_dim: int, *, packed_k4v3: bool, packed_k4v4: bool) -> None:
        serve = configs.ServingConfigs(
            **base_serve, packed_k4v3=packed_k4v3, packed_k4v4=packed_k4v4
        )
        model = configs.ModelConfigs(
            num_q_heads=4, num_kv_heads=2, head_dim=head_dim, mask_value=-1e30
        )
        cfg = configs.RpaConfigs(
            block=configs.BlockSizes(bq_sz=128, bq_c_sz=128, bkv_sz=128, batch_size=1),
            model=model,
            serve=serve,
            mode=configs.RpaCase.MIXED,
            vmem_limit_bytes=32 * 1024 * 1024,
        )
        q = jnp.zeros((4, 4, head_dim), dtype=jnp.bfloat16)
        k = jnp.zeros((4, 2, head_dim // 2), dtype=jnp.uint8)
        v_dim = (3 * head_dim) // 8 if packed_k4v3 else head_dim // 2
        v = jnp.zeros((4, 2, v_dim), dtype=jnp.uint8)
        kv_cache = jnp.zeros((1, 2, 32, 4, 128), dtype=jnp.uint8)
        cfg.validate_inputs(
            q, k, v, kv_cache, kv_lens, page_indices, cu_q_lens, distribution
        )

    with pytest.raises(ValueError, match="mutually exclusive"):
        _run_validate(128, packed_k4v3=True, packed_k4v4=True)

    with pytest.raises(ValueError, match="head_dim % 128 == 0"):
        _run_validate(64, packed_k4v3=True, packed_k4v4=False)

    with pytest.raises(ValueError, match="head_dim % 64 == 0"):
        _run_validate(32, packed_k4v3=False, packed_k4v4=True)
