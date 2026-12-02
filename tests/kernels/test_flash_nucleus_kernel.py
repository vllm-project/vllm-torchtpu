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
"""Unit tests for the pure-JAX FlashNucleus monoid, sampler, and exact fallback."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.flash_nucleus import (
    CERT_PROB_MARGIN,
    DEFAULT_K_LANE,
    LANE_WIDTH,
    flash_nucleus_exact,
    flash_nucleus_sample_from_monoid,
    flash_nucleus_shard_xla,
    flash_nucleus_single_shard_exact,
)
from vllm_torchtpu.kernels.flash_nucleus.kernel import _apply_logit_postprocess


def exact_support_mask(
    logits: np.ndarray,
    temperatures: np.ndarray,
    top_k: np.ndarray,
    top_p: np.ndarray,
) -> np.ndarray:
    """Reference per-row boolean support mask matching top-k then top-p."""
    rows, vocab = logits.shape
    mask = np.zeros((rows, vocab), dtype=bool)
    for b in range(rows):
        if temperatures[b] <= 1e-5:
            mask[b, int(np.argmax(logits[b]))] = True
            continue
        z = logits[b].astype(np.float64) / float(temperatures[b])
        keep = np.isfinite(z)
        k = int(top_k[b])
        if 0 < k < vocab:
            kth = np.partition(z[keep], -k)[-k]
            keep = keep & (z >= kth)
        p = float(top_p[b])
        if p < 1.0:
            z_k = np.where(keep, z, -np.inf)
            z_k = z_k - np.max(z_k)
            probs = np.exp(z_k)
            probs /= np.sum(probs)
            order = np.argsort(-probs, kind="stable")
            cs = np.cumsum(probs[order])
            cut_idx = int(np.searchsorted(cs, p, side="left"))
            cut_idx = min(cut_idx, len(order) - 1)
            p_cut = probs[order[cut_idx]]
            keep = keep & (probs >= p_cut - 1e-6)
        mask[b] = keep
    return mask


def exact_ref_log_probs(
    logits: np.ndarray,
    temperatures: np.ndarray,
    tokens: np.ndarray,
) -> np.ndarray:
    """Reference float64 ``log_softmax(logits / T, dim=-1)[b, tokens[b]]``."""
    out = np.empty((logits.shape[0],), dtype=np.float64)
    for b in range(logits.shape[0]):
        inv_t = 1.0 if temperatures[b] <= 1e-5 else 1.0 / float(temperatures[b])
        z = logits[b].astype(np.float64) * inv_t
        m = np.max(z)
        lse = m + np.log(np.sum(np.exp(z - m)))
        out[b] = z[int(tokens[b])] - lse
    return out


def test_apply_logit_postprocess_applies_softcap_before_scale():
    raw = jnp.array([-40.0, -3.5, 0.0, 2.25, 45.0], dtype=jnp.float32)
    got = _apply_logit_postprocess(
        raw, out_dtype=jnp.bfloat16, scale=0.75, soft_cap=30.0
    )
    cap_then_scale = (
        (
            jnp.float32(30.0)
            * jnp.tanh(raw.astype(jnp.bfloat16).astype(jnp.float32) / jnp.float32(30.0))
        ).astype(jnp.bfloat16)
        * jnp.bfloat16(0.75)
    ).astype(jnp.float32)
    scale_then_cap = (
        (
            jnp.float32(30.0)
            * jnp.tanh(
                (raw.astype(jnp.bfloat16) * jnp.bfloat16(0.75)).astype(jnp.float32)
                / jnp.float32(30.0)
            )
        )
        .astype(jnp.bfloat16)
        .astype(jnp.float32)
    )
    np.testing.assert_array_equal(np.asarray(got), np.asarray(cap_then_scale))
    assert not np.allclose(np.asarray(got), np.asarray(scale_then_cap))

    raw_fine = jnp.array([-3.123456, 2.345678, 12.987654], dtype=jnp.float32)
    got_fp32 = _apply_logit_postprocess(
        raw_fine, out_dtype=jnp.float32, scale=0.75, soft_cap=30.0
    )
    ref_fp32 = (30.0 * np.tanh(np.asarray(raw_fine, np.float64) / 30.0)) * 0.75
    np.testing.assert_allclose(np.asarray(got_fp32), ref_fp32, atol=1e-6)
    got_bf16 = _apply_logit_postprocess(
        raw_fine, out_dtype=jnp.bfloat16, scale=0.75, soft_cap=30.0
    )
    assert np.max(np.abs(np.asarray(got_fp32) - np.asarray(got_bf16))) > 1e-3


def test_certification_theorem_peaked_uniform_and_lane_overflow():
    rng = np.random.default_rng(7)
    vocab = 2048
    logits = rng.normal(-6.0, 1.0, size=(3, vocab)).astype(np.float32)
    # Row 0: peaked -> certifies top_p=0.95.
    logits[0, [5, 130, 517, 1029]] = [10.0, 9.0, 8.0, 7.0]
    # Row 1: uniform across 2048 tokens -> cannot certify top_p=0.95 with 512 cands.
    logits[1, :] = 1.0
    # Row 2: 6 top tokens on lane 7 (> DEFAULT_K_LANE=4) -> top_k=6 uncertified.
    for i in range(6):
        logits[2, 7 + i * LANE_WIDTH] = 12.0 - 0.1 * i

    temps = jnp.array([1.0, 1.0, 1.0], dtype=jnp.float32)
    top_k = jnp.array([0, 0, 6], dtype=jnp.int32)
    top_p = jnp.array([0.95, 0.95, 1.0], dtype=jnp.float32)
    monoid = flash_nucleus_shard_xla(
        jnp.asarray(logits),
        jnp.ones((3,), dtype=jnp.float32),
        jnp.int32(0),
        jnp.int32(0),
        k_lane=DEFAULT_K_LANE,
    )
    m_s, l_s, th_s, gid_s, cv_s, ci_s, _, gi_s, _ = monoid
    u = jnp.asarray(
        rng.uniform(0.0, 1.0, size=(3, DEFAULT_K_LANE * LANE_WIDTH)), jnp.float32
    )
    toks, cert, lps = flash_nucleus_sample_from_monoid(
        m_s, l_s, th_s, gid_s, cv_s, ci_s, gi_s, temps, top_k, top_p, u
    )
    assert list(np.asarray(cert)) == [True, False, False]
    assert int(toks[0]) in {5, 130, 517, 1029}
    ref_lp0 = exact_ref_log_probs(
        logits[:1], np.asarray(temps[:1]), np.asarray(toks[:1])
    )
    np.testing.assert_allclose(np.asarray(lps[:1]), ref_lp0, atol=1e-5)


def test_cert_prob_margin_enforces_strict_boundary():
    """Tests that CERT_PROB_MARGIN blocks certification right at m_cert while
    allowing top_p strictly below m_cert - CERT_PROB_MARGIN."""
    vocab = 1024
    logits = np.zeros((2, vocab), dtype=np.float32)
    logits[:, :64] = 4.0
    # 64 tokens at 4.0 sit strictly above theta_cert = 0.0 (960 excluded tokens).
    exp4 = np.exp(4.0)
    m_cert = float((64.0 * exp4) / (64.0 * exp4 + 960.0))

    monoid = flash_nucleus_shard_xla(
        jnp.asarray(logits),
        jnp.ones((2,), dtype=jnp.float32),
        jnp.int32(0),
        jnp.int32(0),
    )
    m_s, l_s, th_s, gid_s, cv_s, ci_s, _, gi_s, _ = monoid
    u = jnp.full((2, DEFAULT_K_LANE * LANE_WIDTH), 0.5, dtype=jnp.float32)
    # Row 0 sits inside the margin band: only CERT_PROB_MARGIN blocks it.
    # Row 1 sits strictly below m_cert - CERT_PROB_MARGIN: must certify.
    top_p = jnp.array(
        [m_cert - 0.5 * CERT_PROB_MARGIN, m_cert - 2.0 * CERT_PROB_MARGIN],
        dtype=jnp.float32,
    )
    toks, cert, _ = flash_nucleus_sample_from_monoid(
        m_s,
        l_s,
        th_s,
        gid_s,
        cv_s,
        ci_s,
        gi_s,
        jnp.ones((2,), dtype=jnp.float32),
        jnp.zeros((2,), dtype=jnp.int32),
        top_p,
        u,
    )
    assert list(np.asarray(cert)) == [False, True]
    assert 0 <= int(toks[1]) < 64


@pytest.mark.parametrize("weight_transposed", [False, True])
@pytest.mark.parametrize("with_gumbel", [False, True])
def test_single_shard_exact_modes_ties_padding_and_fallback(
    weight_transposed, with_gumbel
):
    rng = np.random.default_rng(19)
    batch, hidden, valid_v, shard_v = 12, 32, 700, 768
    num_pad = shard_v - valid_v
    x_np = rng.normal(0.0, 0.5, size=(batch, hidden)).astype(np.float32)
    w_np = rng.normal(0.0, 0.5, size=(shard_v, hidden)).astype(np.float32)
    # Dedicate hidden columns 0, 1, 2 to exact deterministic test rows so
    # random rows stay independent.
    x_np[:, :3] = 0.0
    w_np[:, :3] = -2.0
    # Row 0: exact argmax tie between IDs 11 and 300 -> lowest ID 11 wins.
    x_np[0] = 0.0
    x_np[0, 0] = 1.0
    w_np[11, 0] = 6.0
    w_np[300, 0] = 6.0
    # Row 10: 6 strong tokens on lane 3 (> k_lane=4) -> lane overflow forces
    # _exact_fallback_chunk on a narrow 6-token top_k=6 support.
    lane3_ids = [3 + i * LANE_WIDTH for i in range(5)] + [3 + 5 * LANE_WIDTH]
    assert lane3_ids[-1] < valid_v
    x_np[10] = 0.0
    x_np[10, 1] = 1.0
    for i, tid in enumerate(lane3_ids):
        w_np[tid, 1] = 10.0 - 0.1 * i
    # Row 11: 6 equal strong tokens on lane 5 (> k_lane=4) + moderate tail ->
    # only 4 fit in candidates (~65% mass), forcing _exact_fallback_chunk on a
    # narrow top_p=0.85 support (only the 6 lane-5 tokens).
    lane5_ids = [5 + i * LANE_WIDTH for i in range(6)]
    assert lane5_ids[-1] < valid_v
    x_np[11] = 0.0
    x_np[11, 2] = 1.0
    w_np[:, 2] = -6.0
    for tid in lane5_ids:
        w_np[tid, 2] = 10.0
    # Make trailing padded columns huge to confirm masking on fast & fallback paths.
    w_np[valid_v:, :] = 50.0
    # Row 9: uniform logits trigger exact micro-batched fallback on chunk 1.
    x_np[9] = 0.0

    temps = np.array(
        [0.0, 1.0, 0.8, 1.2, 0.9, 1.0, 0.7, 1.1, 1.0, 1.0, 1.0, 1.0], np.float32
    )
    # Row 8 passes top_k == valid_v (vLLM InputBatch convention for disabled top_k).
    top_k = np.array([0, 0, 16, 0, 64, 0, 8, 0, valid_v, 0, 6, 0], np.int32)
    top_p = np.array(
        [1.0, 0.9, 0.95, 1.0, 0.85, 0.95, 1.0, 1.0, 0.5, 0.95, 1.0, 0.85], np.float32
    )

    w_arg = w_np.T if weight_transposed else w_np
    u = rng.uniform(0.0, 1.0, size=(batch, DEFAULT_K_LANE * LANE_WIDTH)).astype(
        np.float32
    )
    s0 = rng.integers(1, 1 << 30, size=(batch,), dtype=np.uint32)
    s1 = rng.integers(1, 1 << 30, size=(batch,), dtype=np.uint32)

    toks, cert, lps = flash_nucleus_single_shard_exact(
        jnp.asarray(x_np),
        jnp.asarray(w_arg),
        jnp.asarray(temps),
        jnp.asarray(top_k),
        jnp.asarray(top_p),
        jnp.asarray(u),
        jnp.asarray(s0),
        jnp.asarray(s1),
        jnp.int32(num_pad),
        weight_transposed=weight_transposed,
        scale=0.9,
        soft_cap=30.0,
        with_gumbel=with_gumbel,
    )
    toks_np = np.asarray(toks)
    cert_np = np.asarray(cert)
    lps_np = np.asarray(lps)
    assert int(toks_np[0]) == 11
    assert bool(cert_np[0])
    assert bool(cert_np[3]) is with_gumbel  # pure_temp certifies iff with_gumbel
    assert not bool(cert_np[9])  # uniform row triggers exact fallback
    assert not bool(cert_np[10])  # lane-overflow top_k=6 triggers exact fallback
    assert not bool(cert_np[11])  # lane-overflow top_p=0.85 triggers exact fallback
    assert np.all((toks_np >= 0) & (toks_np < valid_v))

    ref_logits = (30.0 * np.tanh((x_np @ w_np[:valid_v].T) / 30.0)) * 0.9
    ref_lps = exact_ref_log_probs(ref_logits, temps, toks_np)
    np.testing.assert_allclose(lps_np, ref_lps, atol=1e-5)
    support = exact_support_mask(ref_logits, temps, top_k, top_p)
    # Confirm fallback rows 10 and 11 have strict narrow supports (6 tokens each).
    assert int(support[10].sum()) == 6
    assert int(support[11].sum()) == 6
    for b in range(batch):
        assert support[b, int(toks_np[b])], (
            f"row {b} token {toks_np[b]} outside support"
        )

    # Prove _exact_microbatched_fallback actually overrides fast_tok: on rows
    # 10 and 11 only the first 4 lane tokens fit in candidates (k_lane=4), so
    # fast_tok can never return the 5th/6th token. Sweeping seeds must hit them
    # while staying inside the exact 6-token support.
    if not weight_transposed and not with_gumbel:
        fb_fn = jax.jit(
            lambda s0_i, s1_i: flash_nucleus_single_shard_exact(
                jnp.asarray(x_np[10:12]),
                jnp.asarray(w_arg),
                jnp.asarray(temps[10:12]),
                jnp.asarray(top_k[10:12]),
                jnp.asarray(top_p[10:12]),
                jnp.asarray(u[10:12]),
                s0_i,
                s1_i,
                jnp.int32(num_pad),
                weight_transposed=False,
                scale=0.9,
                soft_cap=30.0,
                with_gumbel=False,
            )[0]
        )
        seen10, seen11 = set(), set()
        for draw in range(40):
            d_s0 = jnp.asarray([100 + draw * 2, 101 + draw * 2], dtype=jnp.uint32)
            d_s1 = jnp.asarray([500 + draw * 3, 501 + draw * 3], dtype=jnp.uint32)
            out_pair = np.asarray(fb_fn(d_s0, d_s1))
            seen10.add(int(out_pair[0]))
            seen11.add(int(out_pair[1]))
        assert seen10.issubset(set(lane3_ids))
        assert seen11.issubset(set(lane5_ids))
        assert seen10 & set(lane3_ids[4:]), f"row 10 never drew evicted ids: {seen10}"
        assert seen11 & set(lane5_ids[4:]), f"row 11 never drew evicted ids: {seen11}"


def test_pure_temp_tail_token_log_prob_and_fp32_logit_retention():
    """Verifies exact log_prob on an evicted pure-temp tail token (via gz_s),
    keep_fp32_logits on bf16 weights, and mixed bf16/fp32 operand precision."""
    # 1. Pure-temp Gumbel draw landing outside top-k_lane candidates (k_lane=1, V=1024).
    rng = np.random.default_rng(101)
    vocab = 1024
    logits = np.full((1, vocab), -10.0, dtype=np.float32)
    logits[0, :LANE_WIDTH] = -9.9
    s0 = jnp.array([12345], dtype=jnp.uint32)
    s1 = jnp.array([67890], dtype=jnp.uint32)
    monoid = flash_nucleus_shard_xla(
        jnp.asarray(logits),
        jnp.array([1.0], dtype=jnp.float32),
        jnp.int32(0),
        jnp.int32(0),
        k_lane=1,
        with_gumbel=True,
        seed0=s0,
        seed1=s1,
    )
    m_s, l_s, th_s, gid_s, cv_s, ci_s, _, gi_s, gz_s = monoid
    toks, cert, lps = flash_nucleus_sample_from_monoid(
        m_s,
        l_s,
        th_s,
        gid_s,
        cv_s,
        ci_s,
        gi_s,
        jnp.array([1.0], dtype=jnp.float32),
        jnp.array([0], dtype=jnp.int32),
        jnp.array([1.0], dtype=jnp.float32),
        jnp.full((1, LANE_WIDTH), 0.5, dtype=jnp.float32),
        has_gumbel=True,
        gumbel_z=gz_s,
    )
    assert bool(cert[0])
    # With 128 head tokens at -9.9 and 896 tail tokens at -10.0, the draw lands in tail.
    assert int(toks[0]) not in set(np.asarray(ci_s[0]).tolist())
    ref_lp = exact_ref_log_probs(logits, np.array([1.0], np.float32), np.asarray(toks))
    np.testing.assert_allclose(np.asarray(lps), ref_lp, atol=1e-5)

    # 2. keep_fp32_logits on bf16 weights skips intermediate bf16 logit truncation
    # on both certified rows and a non-uniform exact fallback row (row 4).
    batch, hidden, shard_v = 5, 64, 768
    x_bf = jnp.asarray(rng.normal(0.0, 0.5, size=(batch, hidden)), dtype=jnp.bfloat16)
    w_bf = jnp.asarray(rng.normal(0.0, 0.5, size=(shard_v, hidden)), dtype=jnp.bfloat16)
    temps = jnp.array([0.0, 0.7, 1.0, 1.3, 0.9], dtype=jnp.float32)
    top_k = jnp.array([0, 16, 0, 0, 600], dtype=jnp.int32)
    top_p = jnp.array([1.0, 0.95, 1.0, 0.9, 0.95], dtype=jnp.float32)
    u = jnp.asarray(
        rng.uniform(0.0, 1.0, size=(batch, DEFAULT_K_LANE * LANE_WIDTH)), jnp.float32
    )
    seed0 = jnp.asarray(rng.integers(1, 1 << 30, size=(batch,), dtype=np.uint32))
    seed1 = jnp.asarray(rng.integers(1, 1 << 30, size=(batch,), dtype=np.uint32))
    tok_f32, cert_f32, lp_f32 = flash_nucleus_single_shard_exact(
        x_bf,
        w_bf,
        temps,
        top_k,
        top_p,
        u,
        seed0,
        seed1,
        jnp.int32(0),
        weight_transposed=False,
        keep_fp32_logits=True,
        scale=0.9,
        soft_cap=30.0,
        with_gumbel=True,
    )
    tok_bf, cert_bf, lp_bf = flash_nucleus_single_shard_exact(
        x_bf,
        w_bf,
        temps,
        top_k,
        top_p,
        u,
        seed0,
        seed1,
        jnp.int32(0),
        weight_transposed=False,
        keep_fp32_logits=False,
        scale=0.9,
        soft_cap=30.0,
        with_gumbel=True,
    )
    assert not bool(np.asarray(cert_f32)[4]) and not bool(np.asarray(cert_bf)[4])
    raw_f64 = np.asarray(x_bf, np.float64) @ np.asarray(w_bf, np.float64).T
    ref_f32_logits = (30.0 * np.tanh(raw_f64 / 30.0)) * 0.9
    np.testing.assert_allclose(
        np.asarray(lp_f32),
        exact_ref_log_probs(ref_f32_logits, np.asarray(temps), np.asarray(tok_f32)),
        atol=1e-5,
    )
    ref_bf_logits = np.asarray(
        _apply_logit_postprocess(
            jnp.asarray(raw_f64, jnp.float32),
            out_dtype=jnp.bfloat16,
            scale=0.9,
            soft_cap=30.0,
        )
    )
    np.testing.assert_allclose(
        np.asarray(lp_bf),
        exact_ref_log_probs(ref_bf_logits, np.asarray(temps), np.asarray(tok_bf)),
        atol=1e-5,
    )
    assert np.max(np.abs(np.asarray(lp_f32) - np.asarray(lp_bf))) > 1e-4
    assert abs(float(np.asarray(lp_f32)[4]) - float(np.asarray(lp_bf)[4])) > 1e-4

    # 3. Mixed bf16/fp32 operands match fp64 reference on CPU (TPU MXU
    # Precision.HIGHEST mantissa preservation is tested in
    # tests/kernels/test_flash_nucleus_pallas.py and
    # tests/runner/test_flash_nucleus.py).
    w_f32 = jnp.asarray(
        rng.normal(0.0, 0.5, size=(shard_v, hidden))
        + rng.uniform(-1e-3, 1e-3, size=(shard_v, hidden)),
        dtype=jnp.float32,
    )
    tok_mix, cert_mix, lp_mix = flash_nucleus_single_shard_exact(
        x_bf,
        w_f32,
        temps,
        top_k,
        top_p,
        u,
        seed0,
        seed1,
        jnp.int32(0),
        weight_transposed=False,
        keep_fp32_logits=True,
        with_gumbel=True,
    )
    assert not bool(np.asarray(cert_mix)[4])
    ref_mix = np.asarray(x_bf, np.float64) @ np.asarray(w_f32, np.float64).T
    np.testing.assert_allclose(
        np.asarray(lp_mix),
        exact_ref_log_probs(ref_mix, np.asarray(temps), np.asarray(tok_mix)),
        atol=1e-5,
    )


def test_flash_nucleus_exact_rank_parity_and_unbiased_tail():
    """Verifies exact 1-based inclusive selected_token_ranks across greedy ties,
    certified top-k/top-p, uniform fallback, and pure-temp evicted tail tokens
    without changing already-certified sampled tokens (no selection bias)."""
    rng = np.random.default_rng(202)
    batch, hidden, valid_v, shard_v = 5, 32, 700, 768
    num_pad = shard_v - valid_v
    x_np = rng.normal(0.0, 0.4, size=(batch, hidden)).astype(np.float32)
    w_np = rng.normal(0.0, 0.4, size=(shard_v, hidden)).astype(np.float32)
    x_np[:, :2] = 0.0
    w_np[:, :2] = -2.0
    # Row 0: 3-way greedy tie -> inclusive rank must be 3.
    x_np[0] = 0.0
    x_np[0, 0] = 1.0
    w_np[[11, 200, 500], 0] = 6.0
    # Row 2: flat-ish distribution so pure-temp Gumbel lands outside k_lane=1.
    x_np[2] = 0.0
    x_np[2, 1] = 1.0
    w_np[:, 1] = -10.0
    w_np[:LANE_WIDTH, 1] = -9.9
    # Row 4: all-zero uniform greedy row (m_star == theta_cert) -> rank == valid_v.
    x_np[4] = 0.0
    w_np[valid_v:, :] = 50.0

    temps = jnp.array([0.0, 1.0, 1.0, 1.0, 0.0], dtype=jnp.float32)
    top_k = jnp.array([0, 16, 0, 0, 0], dtype=jnp.int32)
    top_p = jnp.array([1.0, 0.95, 1.0, 0.95, 1.0], dtype=jnp.float32)
    u = jnp.asarray(rng.uniform(0.0, 1.0, size=(batch, LANE_WIDTH)), jnp.float32)
    s0 = jnp.array([1, 2, 12345, 4, 5], dtype=jnp.uint32)
    s1 = jnp.array([6, 7, 67890, 9, 10], dtype=jnp.uint32)

    tok_no, cert_no, lp_no, _ = flash_nucleus_exact(
        jnp.asarray(x_np),
        jnp.asarray(w_np),
        temps,
        top_k,
        top_p,
        u,
        s0,
        s1,
        jnp.int32(0),
        jnp.int32(num_pad),
        weight_transposed=False,
        k_lane=1,
        with_gumbel=True,
        need_rank=jnp.zeros((batch,), dtype=jnp.bool_),
    )
    tok_rk, cert_rk, lp_rk, ranks = flash_nucleus_exact(
        jnp.asarray(x_np),
        jnp.asarray(w_np),
        temps,
        top_k,
        top_p,
        u,
        s0,
        s1,
        jnp.int32(0),
        jnp.int32(num_pad),
        weight_transposed=False,
        k_lane=1,
        with_gumbel=True,
        need_rank=jnp.ones((batch,), dtype=jnp.bool_),
    )
    assert bool(cert_no[2]) and bool(cert_rk[2])
    assert int(tok_no[2]) >= LANE_WIDTH  # confirms pure-temp draw landed in tail
    np.testing.assert_array_equal(np.asarray(tok_rk), np.asarray(tok_no))
    np.testing.assert_array_equal(np.asarray(lp_rk), np.asarray(lp_no))

    ref_logits = x_np @ w_np[:valid_v].T
    tok_np = np.asarray(tok_rk)
    ranks_np = np.asarray(ranks)
    expected_ranks = np.array(
        [int(np.sum(ref_logits[b] >= ref_logits[b, tok_np[b]])) for b in range(batch)],
        dtype=np.int32,
    )
    assert int(expected_ranks[0]) == 3
    assert int(expected_ranks[4]) == valid_v
    np.testing.assert_array_equal(ranks_np, expected_ranks)
    np.testing.assert_allclose(
        np.asarray(lp_rk),
        exact_ref_log_probs(ref_logits, np.asarray(temps), tok_np),
        atol=1e-5,
    )

    # Mixed per-row need_rank ([True, False]) must NOT trigger fallback for an
    # inactive padded/uniform row (row 4 has s_vals == theta_cert, so fast_rank
    # is 0 instead of valid_v=700 when fallback is skipped).
    pair = np.array([0, 4], dtype=np.int32)
    _, _, _, ranks_mixed = flash_nucleus_exact(
        jnp.asarray(x_np[pair]),
        jnp.asarray(w_np),
        temps[pair],
        top_k[pair],
        top_p[pair],
        u[pair],
        s0[pair],
        s1[pair],
        jnp.int32(0),
        jnp.int32(num_pad),
        weight_transposed=False,
        k_lane=1,
        with_gumbel=True,
        need_rank=jnp.array([True, False], dtype=jnp.bool_),
    )
    assert np.asarray(ranks_mixed).tolist() == [3, 0]


def test_tp_shard_exact_two_device_merge_skew_padding_and_fallback():
    """Runs flash_nucleus_tp_shard_exact on 2 host XLA devices in a child process
    to verify real TP=2 shard_map monoid merging, an all-padded trailing shard,
    remote-shard winning tokens, and exact TP fallback all-gather."""
    repo_root = str(Path(__file__).resolve().parents[2])
    script = f"""
import sys
sys.path.insert(0, {repo_root!r})

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, PartitionSpec as P

from tests.kernels.test_flash_nucleus_kernel import (
    exact_ref_log_probs,
    exact_support_mask,
)
from vllm_torchtpu.kernels.flash_nucleus import flash_nucleus_tp_shard_exact

assert jax.device_count() == 2, f"expected 2 host devices, got {{jax.device_count()}}"
tp_size = 2
mesh = Mesh(np.array(jax.devices()[:tp_size]), ("tp",))

rng = np.random.default_rng(31)
batch, hidden, shard_v, k_send = 5, 32, 256, 128

def _build_mapped():
    def _per_shard(x, w, t, tk, tp, uc, seed0, seed1, vs, npad):
        return flash_nucleus_tp_shard_exact(
            x, w, t, tk, tp, uc, seed0, seed1, vs[0], npad[0],
            tp_axis_name="tp", tp_size=tp_size, k_send=k_send,
            weight_transposed=False, with_gumbel=True,
        )

    return jax.jit(
        jax.shard_map(
            _per_shard,
            mesh=mesh,
            in_specs=(
                P(), P("tp", None), P(), P(), P(), P(), P(), P(), P("tp"), P("tp")
            ),
            out_specs=(P(), P(), P()),
            check_vma=False,
        )
    )

mapped = _build_mapped()

def _run_case(x_np, w_full, num_pads, temps, top_k, top_p, *, s0=None, s1=None):
    vstarts = np.arange(tp_size, dtype=np.int32) * shard_v
    u = rng.uniform(0.0, 1.0, size=(batch, tp_size * k_send)).astype(np.float32)
    if s0 is None:
        s0 = rng.integers(1, 1 << 30, size=(batch,), dtype=np.uint32)
    if s1 is None:
        s1 = rng.integers(1, 1 << 30, size=(batch,), dtype=np.uint32)
    toks, cert, lps = mapped(
        jnp.asarray(x_np), jnp.asarray(w_full), jnp.asarray(temps),
        jnp.asarray(top_k), jnp.asarray(top_p), jnp.asarray(u),
        jnp.asarray(s0), jnp.asarray(s1), jnp.asarray(vstarts), jnp.asarray(num_pads),
    )
    return np.asarray(toks), np.asarray(cert), np.asarray(lps)

# Case A: shard 1 is all-padded, shard 0 has SentencePiece concentration.
x_a = rng.normal(0.0, 0.5, size=(batch, hidden)).astype(np.float32)
w_a = rng.normal(0.0, 0.5, size=(tp_size * shard_v, hidden)).astype(np.float32)
w_a[0:64, :] += 2.0
w_a[shard_v:, :] = 50.0  # all-padded shard 1 must be ignored
temps_a = np.array([0.0, 1.0, 0.8, 1.0, 1.0], dtype=np.float32)
topk_a = np.array([0, 64, 0, 0, 256], dtype=np.int32)  # row 4: top_k == valid_vocab
topp_a = np.array([1.0, 0.95, 0.9, 1.0, 1.0], dtype=np.float32)
toks_a, cert_a, lps_a = _run_case(
    x_a, w_a, np.array([0, shard_v], np.int32), temps_a, topk_a, topp_a
)
assert np.all((toks_a >= 0) & (toks_a < shard_v))
assert bool(cert_a[0]) and bool(cert_a[1]) and bool(cert_a[3]) and bool(cert_a[4])
logits_a = x_a @ w_a[:shard_v].T
np.testing.assert_allclose(
    lps_a, exact_ref_log_probs(logits_a, temps_a, toks_a), atol=1e-5
)
sup_a = exact_support_mask(logits_a, temps_a, topk_a, topp_a)
for b in range(batch):
    assert sup_a[b, int(toks_a[b])], (
        f"case A row {{b}} tok {{toks_a[b]}} outside support"
    )

# Case B: active shard 1 holds the winning tokens + uncertified fallback row.
valid_v = tp_size * shard_v - 37
x_b = rng.normal(0.0, 0.4, size=(batch, hidden)).astype(np.float32)
w_b = rng.normal(0.0, 0.4, size=(tp_size * shard_v, hidden)).astype(np.float32)
x_b[:, :2] = 0.0
w_b[:, :2] = -2.0
# Rows 0, 1, 2: winning tokens live exclusively on shard 1 (ids 260, 261, 262).
x_b[:3] = 0.0
x_b[:3, 0] = 1.0
w_b[shard_v + 4, 0] = 10.0
w_b[shard_v + 5, 0] = 9.0
w_b[shard_v + 6, 0] = 8.0
# Row 4: 160 equal strong tokens on shard 1 (> k_send=128) -> forces TP fallback
# all-gather; the 32 evicted tokens [shard_v + 128, shard_v + 160) can only be
# sampled if the exact TP fallback runs instead of fast_tok.
x_b[4] = 0.0
x_b[4, 1] = 1.0
w_b[:, 1] = -8.0
w_b[shard_v : shard_v + 160, 1] = 8.0
w_b[valid_v:, :] = 50.0  # trailing padding on shard 1
temps_b = np.array([0.0, 0.8, 1.0, 1.0, 1.0], dtype=np.float32)
topk_b = np.array([0, 3, 0, 0, 160], dtype=np.int32)
topp_b = np.array([1.0, 1.0, 0.8, 1.0, 1.0], dtype=np.float32)
toks_b, cert_b, lps_b = _run_case(
    x_b, w_b, np.array([0, 37], np.int32), temps_b, topk_b, topp_b
)
assert int(toks_b[0]) == shard_v + 4  # proves shard 1 argmax merged cleanly
assert int(toks_b[1]) in {{shard_v + 4, shard_v + 5, shard_v + 6}}
assert int(toks_b[2]) in {{shard_v + 4, shard_v + 5, shard_v + 6}}
assert not bool(cert_b[4])  # proves TP fallback ran when shard 1 > k_send
assert shard_v <= int(toks_b[4]) < shard_v + 160
logits_b = x_b @ w_b[:valid_v].T
np.testing.assert_allclose(
    lps_b, exact_ref_log_probs(logits_b, temps_b, toks_b), atol=1e-5
)
sup_b = exact_support_mask(logits_b, temps_b, topk_b, topp_b)
for b in range(batch):
    assert sup_b[b, int(toks_b[b])], (
        f"case B row {{b}} tok {{toks_b[b]}} outside support"
    )
seen_row4 = {{int(toks_b[4])}}
for draw in range(48):
    d_s0 = np.full((batch,), 700 + draw * 5, dtype=np.uint32)
    d_s1 = np.full((batch,), 900 + draw * 7, dtype=np.uint32)
    t_draw, _, lp_draw = _run_case(
        x_b, w_b, np.array([0, 37], np.int32), temps_b, topk_b, topp_b, s0=d_s0, s1=d_s1
    )
    tok4 = int(t_draw[4])
    assert shard_v <= tok4 < shard_v + 160
    np.testing.assert_allclose(
        lp_draw[4:5], exact_ref_log_probs(logits_b[4:5], temps_b[4:5], t_draw[4:5]),
        atol=1e-5,
    )
    seen_row4.add(tok4)
assert seen_row4 & set(range(shard_v + k_send, shard_v + 160)), (
    f"row 4 never drew evicted ids beyond k_send: {{sorted(seen_row4)[-5:]}}"
)
print("TP2_HOST_SHARD_MAP_OK")
"""
    env = dict(os.environ)
    prev_flags = env.get("XLA_FLAGS", "")
    env["XLA_FLAGS"] = f"{prev_flags} --xla_force_host_platform_device_count=2".strip()
    env["JAX_PLATFORMS"] = "cpu"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "TP2_HOST_SHARD_MAP_OK" in proc.stdout
