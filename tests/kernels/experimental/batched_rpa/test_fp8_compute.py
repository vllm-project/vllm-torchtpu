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
"""CPU unit tests for batched_rpa FP8 compute configs and softmax/PV math."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.experimental.batched_rpa import (
    configs,
    flash_attention,
    utils,
)


@pytest.fixture(autouse=True)
def _patch_broadcast_minor(monkeypatch):
    """Avoid TPU-only pltpu.get_tpu_info() lookup when exercising math on CPU."""
    monkeypatch.setattr(
        utils,
        "broadcast_minor",
        lambda src, shape: jnp.broadcast_to(src, shape),
    )


def _make_serve_cfg(**overrides) -> configs.ServingConfigs:
    base = dict(
        num_seqs=4,
        page_size=128,
        total_q_tokens=16,
        num_page_indices=16,
        dtype_q=jnp.bfloat16,
        dtype_kv=jnp.float8_e4m3fn,
        dtype_out=jnp.float32,
        kv_layout=configs.KVLayout.HEAD_ALONG_SUBLANE,
    )
    base.update(overrides)
    return configs.ServingConfigs(**base)


def _run_two_step_flash_attn(
    q: jnp.ndarray,
    k_tiles: list[jnp.ndarray],
    v_tiles: list[jnp.ndarray],
    *,
    serve_cfg: configs.ServingConfigs,
    sm_scale: float = 0.125,
    soft_cap: float | None = None,
    mode: configs.RpaCase = configs.RpaCase.MIXED,
    k_scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Runs two KV tiles through flash_attention_qk_softmax + flash_attention_pv."""
    b, kv_heads, tq, head_dim = q.shape
    s = (
        k_tiles[0].shape[-1]
        if serve_cfg.kv_layout == configs.KVLayout.SEQ_ALONG_LANE
        else k_tiles[0].shape[-2]
    )
    rpa_cfg = configs.RpaConfigs(
        block=configs.BlockSizes(bq_sz=tq, bq_c_sz=tq, bkv_sz=s, batch_size=b),
        model=configs.ModelConfigs(
            num_q_heads=kv_heads,
            num_kv_heads=kv_heads,
            head_dim=head_dim,
            sm_scale=sm_scale,
            soft_cap=soft_cap,
            mask_value=-1e9,
        ),
        serve=serve_cfg,
        mode=mode,
        vmem_limit_bytes=1 << 24,
    )
    # 2 steps, each batch item finishes on step 1 (so step 0 carries state -> step 1).
    is_last_k = jnp.array([[False] * b, [True] * b], dtype=jnp.bool_)
    m_prev = jnp.full((kv_heads, tq, 1), -jnp.inf, dtype=jnp.float32)
    l_prev = jnp.zeros((kv_heads, tq, 1), dtype=jnp.float32)
    o_prev = jnp.zeros((kv_heads, tq, head_dim), dtype=jnp.float32)
    custom_mask = [jnp.ones((kv_heads, tq, s), dtype=jnp.bool_) for _ in range(b)]

    o_last = l_last = m_last = None
    for step_idx in range(2):
        p, alpha_list, m_next, l_next, m_prev, l_prev = (
            flash_attention.flash_attention_qk_softmax(
                jnp.asarray(step_idx),
                q,
                k_tiles[step_idx],
                m_prev,
                l_prev,
                is_last_k,
                custom_mask=custom_mask,
                cfgs=rpa_cfg,
                bq_start=0,
                k_scale=k_scale,
            )
        )
        o_next, o_prev = flash_attention.flash_attention_pv(
            p,
            v_tiles[step_idx],
            alpha_list,
            o_prev,
            jnp.asarray(step_idx),
            is_last_k,
            cfgs=rpa_cfg,
        )
        o_last, l_last, m_last = o_next, l_next, m_next

    assert o_last is not None and l_last is not None and m_last is not None
    # Single-batch-item slice (b_idx=0 carries step 0 -> step 1 when b==1).
    out = np.asarray(o_last[0] / l_last[0], dtype=np.float32)
    lse = np.asarray(
        m_last[0] + jnp.log(jnp.maximum(l_last[0], 1e-9)), dtype=np.float32
    )
    return out, lse


def test_serving_configs_fp8_predicates():
    off_cfg = _make_serve_cfg(fp8_mode="")
    assert not off_cfg.use_fp8_qk(is_decode=False)
    assert not off_cfg.use_fp8_pv(is_decode=False)
    assert not off_cfg.matmuls_are_8bit(is_decode=False)

    prefill_cfg = _make_serve_cfg(
        fp8_mode="prefill", fp8_q_mode="dynamic", fp8_p_scale=256.0
    )
    assert prefill_cfg.use_fp8_qk(is_decode=False)
    assert prefill_cfg.use_fp8_pv(is_decode=False)
    assert prefill_cfg.matmuls_are_8bit(is_decode=False)
    assert not prefill_cfg.use_fp8_qk(is_decode=True)
    assert not prefill_cfg.use_fp8_pv(is_decode=True)
    assert not prefill_cfg.matmuls_are_8bit(is_decode=True)

    all_cfg = _make_serve_cfg(fp8_mode="all", fp8_q_mode="static1", fp8_p_scale=256.0)
    assert all_cfg.matmuls_are_8bit(is_decode=False)
    assert all_cfg.matmuls_are_8bit(is_decode=True)

    # Disabled when KV cache is BF16 or per-token scales are enabled for PV.
    bf16_kv = _make_serve_cfg(dtype_kv=jnp.bfloat16, fp8_mode="all")
    assert not bf16_kv.use_fp8_qk(is_decode=False)
    assert not bf16_kv.use_fp8_pv(is_decode=False)
    assert not bf16_kv.matmuls_are_8bit(is_decode=False)

    pts_cfg = _make_serve_cfg(per_token_scale=True, fp8_mode="all")
    assert pts_cfg.use_fp8_qk(is_decode=False)
    assert not pts_cfg.use_fp8_pv(is_decode=False)
    assert not pts_cfg.matmuls_are_8bit(is_decode=False)

    q_off = _make_serve_cfg(fp8_mode="prefill", fp8_q_mode="off", fp8_p_scale=256.0)
    assert not q_off.use_fp8_qk(is_decode=False)
    assert q_off.use_fp8_pv(is_decode=False)
    assert not q_off.matmuls_are_8bit(is_decode=False)

    with pytest.raises(ValueError, match="non-negative"):
        _make_serve_cfg(fp8_p_scale=-1.0)
    with pytest.raises(ValueError, match="exceeds"):
        _make_serve_cfg(fp8_p_scale=500.0)
    with pytest.raises(ValueError, match="Unsupported batched_rpa fp8_mode"):
        _make_serve_cfg(fp8_mode="bogus").use_fp8_qk(is_decode=False)


@pytest.mark.parametrize(
    "kv_layout",
    [configs.KVLayout.HEAD_ALONG_SUBLANE, configs.KVLayout.SEQ_ALONG_LANE],
)
@pytest.mark.parametrize("fp8_q_mode", ["dynamic", "static1"])
@pytest.mark.parametrize("kv_scales", [(None, None), (0.5, 0.25)])
def test_flash_attention_fp8_matches_bf16_reference(kv_layout, fp8_q_mode, kv_scales):
    rng = np.random.default_rng(7)
    b, kv_heads, tq, s, head_dim = 1, 2, 8, 16, 32
    q = jnp.asarray(
        rng.normal(0.0, 1.0, (b, kv_heads, tq, head_dim)), dtype=jnp.bfloat16
    )
    k0_raw = jnp.asarray(
        rng.normal(0.0, 1.0, (b, kv_heads, s, head_dim)), dtype=jnp.float8_e4m3fn
    )
    k1_raw = jnp.asarray(
        rng.normal(0.0, 1.0, (b, kv_heads, s, head_dim)), dtype=jnp.float8_e4m3fn
    )
    v0_raw = jnp.asarray(
        rng.normal(0.0, 1.0, (b, kv_heads, s, head_dim)), dtype=jnp.float8_e4m3fn
    )
    v1_raw = jnp.asarray(
        rng.normal(0.0, 1.0, (b, kv_heads, s, head_dim)), dtype=jnp.float8_e4m3fn
    )

    if kv_layout == configs.KVLayout.SEQ_ALONG_LANE:
        k_tiles = [jnp.swapaxes(k0_raw, -1, -2), jnp.swapaxes(k1_raw, -1, -2)]
        v_tiles = [jnp.swapaxes(v0_raw, -1, -2), jnp.swapaxes(v1_raw, -1, -2)]
    else:
        k_tiles = [k0_raw, k1_raw]
        v_tiles = [v0_raw, v1_raw]

    k_scale, v_scale = kv_scales
    ref_cfg = _make_serve_cfg(
        kv_layout=kv_layout, scale_k=k_scale, scale_v=v_scale, fp8_mode=""
    )
    fp8_cfg = _make_serve_cfg(
        kv_layout=kv_layout,
        scale_k=k_scale,
        scale_v=v_scale,
        fp8_mode="prefill",
        fp8_q_mode=fp8_q_mode,
        fp8_p_scale=256.0,
    )
    ref_out, _ = _run_two_step_flash_attn(
        q, k_tiles, v_tiles, serve_cfg=ref_cfg, k_scale=k_scale
    )
    fp8_out, _ = _run_two_step_flash_attn(
        q, k_tiles, v_tiles, serve_cfg=fp8_cfg, k_scale=k_scale
    )

    rel_l2 = np.linalg.norm(fp8_out - ref_out) / (np.linalg.norm(ref_out) + 1e-8)
    assert np.all(np.isfinite(fp8_out))
    assert rel_l2 < 0.08


def test_flash_attention_fp8_return_lse_and_soft_cap_fallback():
    rng = np.random.default_rng(19)
    b, kv_heads, tq, s, head_dim = 1, 2, 4, 16, 32
    q = jnp.asarray(
        rng.normal(0.0, 1.0, (b, kv_heads, tq, head_dim)), dtype=jnp.bfloat16
    )
    k_tiles = [
        jnp.asarray(
            rng.normal(0.0, 1.0, (b, kv_heads, s, head_dim)), dtype=jnp.float8_e4m3fn
        )
        for _ in range(2)
    ]
    v_tiles = [
        jnp.asarray(
            rng.normal(0.0, 1.0, (b, kv_heads, s, head_dim)), dtype=jnp.float8_e4m3fn
        )
        for _ in range(2)
    ]

    for return_lse, soft_cap in [(True, None), (False, 30.0)]:
        ref_cfg = _make_serve_cfg(return_lse=return_lse, scale_v=0.5, fp8_mode="")
        fp8_cfg = _make_serve_cfg(
            return_lse=return_lse,
            scale_v=0.5,
            fp8_mode="prefill",
            fp8_q_mode="dynamic",
            fp8_p_scale=256.0,
        )
        ref_out, ref_lse = _run_two_step_flash_attn(
            q, k_tiles, v_tiles, serve_cfg=ref_cfg, soft_cap=soft_cap
        )
        fp8_out, fp8_lse = _run_two_step_flash_attn(
            q, k_tiles, v_tiles, serve_cfg=fp8_cfg, soft_cap=soft_cap
        )
        rel_l2 = np.linalg.norm(fp8_out - ref_out) / (np.linalg.norm(ref_out) + 1e-8)
        assert rel_l2 < 0.08
        if return_lse:
            # LSE must remain in natural-log unscaled units for DCP merging.
            np.testing.assert_allclose(fp8_lse, ref_lse, atol=0.15, rtol=0.05)


def test_p_scale_256_reduces_bos_sink_underflow():
    """Verify p_scale=256 cuts E4M3 underflow under a strong BOS sink."""
    rng = np.random.default_rng(123)
    b, kv_heads, tq, s, head_dim = 1, 1, 4, 16, 32
    q = jnp.ones((b, kv_heads, tq, head_dim), dtype=jnp.bfloat16)
    k0 = np.full((b, kv_heads, s, head_dim), 0.1, dtype=np.float32)
    # Token 0 acts as a strong BOS attention sink (~7.6 logit units higher than
    # other tokens -> p ~ 5e-4, which flushes to 0 in E4M3 at p_scale=1.0 but
    # maps to ~0.128 in normal E4M3 range at p_scale=256.0).
    k0[:, :, 0, :] = 2.0
    k1 = np.full((b, kv_heads, s, head_dim), 0.1, dtype=np.float32)
    k_tiles = [
        jnp.asarray(k0, dtype=jnp.float8_e4m3fn),
        jnp.asarray(k1, dtype=jnp.float8_e4m3fn),
    ]
    v0 = rng.normal(0.0, 1.0, (b, kv_heads, s, head_dim)).astype(np.float32)
    v0[:, :, 0, :] = 0.0  # Zero BOS value so non-BOS weights dominate output accuracy.
    v1 = rng.normal(0.0, 1.0, (b, kv_heads, s, head_dim)).astype(np.float32)
    v_tiles = [
        jnp.asarray(v0, dtype=jnp.float8_e4m3fn),
        jnp.asarray(v1, dtype=jnp.float8_e4m3fn),
    ]

    ref_out, _ = _run_two_step_flash_attn(
        q, k_tiles, v_tiles, serve_cfg=_make_serve_cfg(fp8_mode="")
    )
    out_p1, _ = _run_two_step_flash_attn(
        q,
        k_tiles,
        v_tiles,
        serve_cfg=_make_serve_cfg(
            fp8_mode="prefill", fp8_q_mode="dynamic", fp8_p_scale=1.0
        ),
    )
    out_p256, _ = _run_two_step_flash_attn(
        q,
        k_tiles,
        v_tiles,
        serve_cfg=_make_serve_cfg(
            fp8_mode="prefill", fp8_q_mode="dynamic", fp8_p_scale=256.0
        ),
    )
    err_p1 = float(np.linalg.norm(out_p1 - ref_out))
    err_p256 = float(np.linalg.norm(out_p256 - ref_out))
    assert err_p256 < err_p1 * 0.5
