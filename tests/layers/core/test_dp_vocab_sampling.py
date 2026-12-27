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
"""Unit tests for EP-sharded exact candidate sampling JAX core."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.sharding import Mesh

from vllm_torchtpu.layers.adapter.sample import top_k_top_p as _TK
from vllm_torchtpu.layers.core import dp_vocab_sampling as core


def _ref_probs(
    logits_f32: np.ndarray,
    temps: np.ndarray,
    top_k: np.ndarray,
    top_p: np.ndarray,
) -> np.ndarray:
    t_logits = torch.from_numpy(np.array(logits_f32, dtype=np.float32))
    t_temps = torch.from_numpy(np.array(temps, dtype=np.float32))[:, None]
    t_tk = torch.from_numpy(np.array(top_k, dtype=np.int32))[:, None]
    t_tp = torch.from_numpy(np.array(top_p, dtype=np.float32))[:, None]
    safe_t = torch.where(t_temps <= _TK.SAMPLING_EPS, torch.ones_like(t_temps), t_temps)
    return _TK.apply_top_k_top_p_probs(t_logits / safe_t, t_tk, t_tp).numpy()


def _ep_layout() -> tuple[Mesh, int, int, int]:
    devices = jax.devices()
    if len(devices) >= 8:
        return Mesh(np.array(devices[:8]), axis_names=("d",)), 4, 2, 8
    return Mesh(np.array(devices[:1]), axis_names=("d",)), 1, 1, 1


def _run_ep(
    mesh: Mesh,
    dp: int,
    tp: int,
    full_logits_by_dp: np.ndarray,
    temps_by_dp: np.ndarray,
    topk_by_dp: np.ndarray,
    topp_by_dp: np.ndarray,
    drafts_by_dp: np.ndarray,
    seeds_by_dp: np.ndarray,
    *,
    vocab_size: int = 1000,
    padded_vocab: int = 1024,
    kc: int = 24,
    dtype=jnp.bfloat16,
    ep_order: tuple[int, ...] | None = None,
    force_full: bool = False,
):
    ep = dp * tp
    rows = full_logits_by_dp.shape[1]
    v_shard = padded_vocab // ep
    padded = np.full((dp, rows, padded_vocab), -1e9, dtype=np.float32)
    padded[:, :, :vocab_size] = full_logits_by_dp
    padded_j = jnp.asarray(padded, dtype=dtype)

    order = ep_order if ep_order is not None else tuple(range(ep))
    local_list, all_t_list, vs_list, ve_list = [], [], [], []
    t_list, k_list, p_list, d_list, s_list = [], [], [], [], []
    for mesh_idx in range(ep):
        ep_rank = order[mesh_idx]
        dp_rank = ep_rank // tp
        v_start = ep_rank * v_shard
        v_end = min(v_start + v_shard, vocab_size)
        local_list.append(
            padded_j[:, :, v_start : v_start + v_shard].reshape(dp * rows, v_shard)
        )
        all_t_list.append(
            jnp.asarray(temps_by_dp.reshape(dp * rows), dtype=jnp.float32)
        )
        vs_list.append(jnp.int32(v_start))
        ve_list.append(jnp.int32(v_end))
        t_list.append(jnp.asarray(temps_by_dp[dp_rank], dtype=jnp.float32))
        k_list.append(jnp.asarray(topk_by_dp[dp_rank], dtype=jnp.int32))
        p_list.append(jnp.asarray(topp_by_dp[dp_rank], dtype=jnp.float32))
        d_list.append(jnp.asarray(drafts_by_dp[dp_rank], dtype=jnp.int32))
        s_list.append(jnp.asarray(seeds_by_dp[dp_rank], dtype=jnp.int32))

    outs = core.ep_candidate_sample(
        jnp.stack(local_list),
        jnp.stack(all_t_list),
        jnp.stack(vs_list),
        jnp.stack(ve_list),
        jnp.stack(t_list),
        jnp.stack(k_list),
        jnp.stack(p_list),
        jnp.stack(d_list),
        jnp.stack(s_list),
        mesh=mesh,
        axis_name="d",
        dp_size=dp,
        tp_size=tp,
        vocab_size=vocab_size,
        kc=kc,
        ep_order=ep_order,
        force_full=force_full,
    )
    inv = [order.index(r) for r in range(ep)]
    return [np.asarray(o)[inv] for o in outs], np.asarray(
        padded_j[:, :, :vocab_size], dtype=np.float32
    )


def test_ep_candidate_sample_peaked_fast_path_ties_and_tp_parity():
    mesh, dp, tp, ep = _ep_layout()
    rows, vocab = 12, 1000
    rng = np.random.default_rng(101)
    orders: list[tuple[int, ...] | None] = [None]
    if ep == 8:
        orders.append((0, 1, 4, 5, 6, 7, 2, 3))

    for ep_order in orders:
        logits = rng.normal(0, 1.0, (dp, rows, vocab)).astype(np.float32)
        for d in range(dp):
            for r in range(rows):
                hot = rng.choice(vocab, size=10, replace=False)
                logits[d, r, hot] += rng.uniform(6.0, 12.0, size=10)
        # Cross-shard exact tie on DP 0 row 0 -> lowest token id (17) wins.
        logits[0, 0, :] = -5.0
        logits[0, 0, 17] = 8.0
        logits[0, 0, 513] = 8.0

        temps = np.full((dp, rows), 1.0, dtype=np.float32)
        temps[0, 0] = 0.0
        temps[0, 3] = 0.7
        topk = np.zeros((dp, rows), dtype=np.int32)
        topp = np.full((dp, rows), 0.95, dtype=np.float32)
        topp[0, 4] = 0.01
        drafts = rng.integers(0, vocab, size=(dp, rows), dtype=np.int32)
        drafts[:, -2:] = -1
        drafts[0, 1] = int(np.argmax(logits[0, 1]))
        drafts[0, 2] = int(np.argmin(logits[0, 2]))
        seeds = rng.integers(0, 2**30, size=(dp, 2), dtype=np.int32)

        kc = 24 if ep == 8 else 128
        (sampled, dprob, rec, greedy, fast), logits_q = _run_ep(
            mesh,
            dp,
            tp,
            logits,
            temps,
            topk,
            topp,
            drafts,
            seeds,
            kc=kc,
            ep_order=ep_order,
        )
        assert np.all(fast == 1)
        for d in range(dp):
            r0 = d * tp
            if tp > 1:
                r1 = r0 + 1
                assert np.array_equal(sampled[r0], sampled[r1])
                assert np.array_equal(dprob[r0], dprob[r1])
                assert np.array_equal(rec[r0], rec[r1])
                assert np.array_equal(greedy[r0], greedy[r1])
            ref_g = np.argmax(logits_q[d], axis=-1)
            assert np.array_equal(greedy[r0], ref_g)
            if d == 0:
                assert greedy[r0][0] == 17 and sampled[r0][0] == 17
            rp = _ref_probs(logits_q[d], temps[d], topk[d], topp[d])
            for r in range(rows):
                if drafts[d, r] < 0:
                    assert dprob[r0][r] == 0.0
                else:
                    assert abs(dprob[r0][r] - rp[r, drafts[d, r]]) < 2e-5
                    if temps[d, r] > 1e-5:
                        assert rp[r, sampled[r0][r]] > 0.0
                        if rec[r0][r] != greedy[r0][r]:
                            assert rec[r0][r] != drafts[d, r]
                            assert rp[r, rec[r0][r]] > 0.0


def test_ep_candidate_sample_fallback_on_uniform_ties_and_pure_temp():
    mesh, dp, tp, ep = _ep_layout()
    rows, vocab = 8, 1000
    rng = np.random.default_rng(202)
    kc = 24 if ep == 8 else 64
    temps = np.ones((dp, rows), dtype=np.float32)
    drafts = rng.integers(0, vocab, size=(dp, rows), dtype=np.int32)
    seeds = rng.integers(0, 2**30, size=(dp, 2), dtype=np.int32)

    # 1. High-entropy near-uniform logits with top_p=0.95 -> lossless fallback.
    logits_u = rng.normal(0, 0.05, (dp, rows, vocab)).astype(np.float32)
    topk_0 = np.zeros((dp, rows), dtype=np.int32)
    topp_95 = np.full((dp, rows), 0.95, dtype=np.float32)
    (s_u, dp_u, r_u, _, f_u), lq_u = _run_ep(
        mesh, dp, tp, logits_u, temps, topk_0, topp_95, drafts, seeds, kc=kc
    )
    assert np.all(f_u == 0)
    for d in range(dp):
        if tp > 1:
            assert np.array_equal(s_u[d * tp], s_u[d * tp + 1])
            assert np.array_equal(r_u[d * tp], r_u[d * tp + 1])
        rp = _ref_probs(lq_u[d], temps[d], topk_0[d], topp_95[d])
        for r in range(rows):
            assert abs(dp_u[d * tp][r] - rp[r, drafts[d, r]]) < 1e-6

    # 2. Boundary ties overflowing one shard's kc under top_k -> lossless fallback.
    logits_tie = np.full((dp, rows, vocab), -10.0, dtype=np.float32)
    logits_tie[0, 0, : kc + 10] = 5.0
    topk_k = np.full((dp, rows), 20, dtype=np.int32)
    topp_90 = np.full((dp, rows), 0.9, dtype=np.float32)
    (_, dp_t, _, _, f_t), lq_t = _run_ep(
        mesh, dp, tp, logits_tie, temps, topk_k, topp_90, drafts, seeds, kc=kc
    )
    assert np.all(f_t == 0)
    rp0 = _ref_probs(lq_t[0], temps[0], topk_k[0], topp_90[0])
    assert abs(dp_t[0][0] - rp0[0, drafts[0, 0]]) < 1e-6

    # 3. pure_temp (top_k=0, top_p=1.0) -> lossless fallback.
    topp_1 = np.ones((dp, rows), dtype=np.float32)
    (_, dp_p, _, _, f_p), lq_p = _run_ep(
        mesh, dp, tp, logits_u, temps, topk_0, topp_1, drafts, seeds, kc=kc
    )
    assert np.all(f_p == 0)
    for d in range(dp):
        rp = _ref_probs(lq_p[d], temps[d], topk_0[d], topp_1[d])
        for r in range(rows):
            assert abs(dp_p[d * tp][r] - rp[r, drafts[d, r]]) < 1e-6


@pytest.mark.parametrize(
    "vocab_size,force_full",
    [
        pytest.param(900, False, id="fast_vocab_lt_padded"),
        pytest.param(1024, False, id="fast_vocab_eq_padded"),
        pytest.param(900, True, id="full_fallback"),
    ],
)
def test_ep_candidate_sample_bf16_low_temp_no_ftz_underflow(vocab_size, force_full):
    """Adversarial P0-2 regression: BF16 T=0.2 peaked logits where the sole
    valid recovery token has p ~ 1.86e-38 must always recover token 20 and
    never return -1 (padding) or masked token 0."""
    mesh, dp, tp, ep = _ep_layout()
    rows, padded_vocab = 4, 1024
    v_shard = padded_vocab // ep
    kc = 24 if ep == 8 else 64
    logits = np.full((dp, rows, vocab_size), -10.0, dtype=np.float32)
    logits[:, :, 10] = 20.0
    logits[:, :, 20] = 2.625  # scaled diff -86.875 -> p ~ 1.86e-38

    padded = np.full((dp, rows, padded_vocab), -1e9, dtype=np.float32)
    padded[:, :, :vocab_size] = logits
    padded_j = jnp.asarray(padded, dtype=jnp.bfloat16)
    local = jnp.stack(
        [
            padded_j[:, :, r * v_shard : (r + 1) * v_shard].reshape(dp * rows, v_shard)
            for r in range(ep)
        ]
    )
    all_t = jnp.full((ep, dp * rows), 0.2, dtype=jnp.float32)
    vs = jnp.asarray([r * v_shard for r in range(ep)], dtype=jnp.int32)
    ve = jnp.asarray(
        [min((r + 1) * v_shard, vocab_size) for r in range(ep)], dtype=jnp.int32
    )
    t_arr = jnp.full((ep, rows), 0.2, dtype=jnp.float32)
    k_arr = jnp.full((ep, rows), 2, dtype=jnp.int32)
    p_arr = jnp.ones((ep, rows), dtype=jnp.float32)
    d_arr = jnp.full((ep, rows), 10, dtype=jnp.int32)

    jit_fn = jax.jit(
        lambda s: core.ep_candidate_sample(
            local,
            all_t,
            vs,
            ve,
            t_arr,
            k_arr,
            p_arr,
            d_arr,
            s,
            mesh=mesh,
            axis_name="d",
            dp_size=dp,
            tp_size=tp,
            vocab_size=vocab_size,
            kc=kc,
            force_full=force_full,
        )
    )

    rng = np.random.default_rng(2026 + vocab_size + int(force_full))
    iters = 30  # 30 * dp * 4 >= 120 draws (480 draws on 8-device EP)
    for _ in range(iters):
        seeds_dp = rng.integers(0, 2**30, size=(dp, 2), dtype=np.int32)
        seeds_ep = jnp.asarray(np.repeat(seeds_dp, tp, axis=0))
        sampled, _, rec, greedy, fast = [np.asarray(o) for o in jit_fn(seeds_ep)]
        assert np.all(fast == (0 if force_full else 1))
        assert np.all(greedy == 10)
        assert np.all((sampled == 10) | (sampled == 20))
        assert np.all(rec == 20), f"bad recovery tokens: {np.unique(rec)}"


@pytest.mark.parametrize("force_full", [False, True])
def test_ep_candidate_sample_all_neginf_pure_temp_returns_greedy(force_full):
    """P0-2 regression: all -inf logits with pure_temp must return greedy_id (0),
    never placeholder -1, on both fast (all_vocab_in_cands) and full fallback."""
    mesh, dp, tp, ep = _ep_layout()
    rows, vocab_size, padded_vocab = 2, 900, 1024
    kc = 24 if ep == 8 else 64
    logits = np.full((dp, rows, vocab_size), -np.inf, dtype=np.float32)
    temps = np.ones((dp, rows), dtype=np.float32)
    topk = np.zeros((dp, rows), dtype=np.int32)
    topp = np.ones((dp, rows), dtype=np.float32)
    drafts = np.full((dp, rows), 5, dtype=np.int32)
    seeds = np.full((dp, 2), 7, dtype=np.int32)

    (sampled, dprob, rec, greedy, _), _ = _run_ep(
        mesh,
        dp,
        tp,
        logits,
        temps,
        topk,
        topp,
        drafts,
        seeds,
        vocab_size=vocab_size,
        padded_vocab=padded_vocab,
        kc=kc,
        force_full=force_full,
    )
    assert np.all(greedy == 0)
    assert np.all(sampled == 0)
    assert np.all(rec == 0)
    assert np.all(dprob == 0.0)


def test_ep_candidate_sample_posinf_nan_and_near_one_topp_fallback():
    """P1-2 & P1-4 regression: +inf, NaN, and top_p=0.999999 (within conservative
    1e-5 margin of 1.0) all trigger lossless full-vocab fallback."""
    mesh, dp, tp, ep = _ep_layout()
    rows, vocab = 4, 1000
    kc = 24 if ep == 8 else 64
    temps = np.ones((dp, rows), dtype=np.float32)
    topk = np.zeros((dp, rows), dtype=np.int32)
    topp = np.full((dp, rows), 0.95, dtype=np.float32)
    drafts = np.full((dp, rows), 77, dtype=np.int32)
    seeds = np.full((dp, 2), 19, dtype=np.int32)

    # 1. +inf in BF16 logits must fall back and preserve +inf token 77.
    logits_posinf = np.full((dp, rows, vocab), -5.0, dtype=np.float32)
    logits_posinf[:, :, 77] = np.inf
    (s_inf, dp_inf, r_inf, g_inf, f_inf), _ = _run_ep(
        mesh, dp, tp, logits_posinf, temps, topk, topp, drafts, seeds, kc=kc
    )
    assert np.all(f_inf == 0)
    assert np.all(g_inf == 77)
    assert np.all(s_inf == 77)
    assert np.all(r_inf == 77)
    assert np.allclose(dp_inf, 1.0)

    # 2. NaN in BF16 logits must trigger fallback (fast == 0).
    logits_nan = np.full((dp, rows, vocab), -5.0, dtype=np.float32)
    logits_nan[:, :, 10] = 8.0
    logits_nan[0, 0, 500] = np.nan
    (_, _, _, _, f_nan), _ = _run_ep(
        mesh, dp, tp, logits_nan, temps, topk, topp, drafts, seeds, kc=kc
    )
    assert np.all(f_nan == 0)

    # 3. top_p = 0.999999 with peaked logits falls back due to fixed 1e-5 margin.
    logits_peaked = np.full((dp, rows, vocab), -20.0, dtype=np.float32)
    logits_peaked[:, :, 10] = 8.0
    logits_peaked[:, :, 20] = 6.0
    topp_near_one = np.full((dp, rows), 0.999999, dtype=np.float32)
    (_, _, _, _, f_near_one), _ = _run_ep(
        mesh, dp, tp, logits_peaked, temps, topk, topp_near_one, drafts, seeds, kc=kc
    )
    assert np.all(f_near_one == 0)


def test_ep_candidate_sample_monte_carlo_tvd():
    mesh, dp, tp, ep = _ep_layout()
    rows, vocab, padded = 16, 1000, 1024
    v_shard = padded // ep
    kc = 24 if ep == 8 else 64
    rng = np.random.default_rng(303)

    logits_mc = np.full((dp, rows, vocab), -20.0, dtype=np.float32)
    active_ids = np.array([10, 150, 300, 450, 700, 950])
    active_vals = np.array([3.0, 2.5, 2.0, 1.5, 1.0, -3.0], dtype=np.float32)
    logits_mc[:, :, active_ids] = active_vals

    padded_mc = np.full((dp, rows, padded), -1e9, dtype=np.float32)
    padded_mc[:, :, :vocab] = logits_mc
    padded_j = jnp.asarray(padded_mc, dtype=jnp.bfloat16)
    local_mc = jnp.stack(
        [
            padded_j[:, :, r * v_shard : (r + 1) * v_shard].reshape(dp * rows, v_shard)
            for r in range(ep)
        ]
    )
    all_t = jnp.ones((ep, dp * rows), dtype=jnp.float32)
    vs = jnp.asarray([r * v_shard for r in range(ep)], dtype=jnp.int32)
    ve = jnp.asarray(
        [min((r + 1) * v_shard, vocab) for r in range(ep)], dtype=jnp.int32
    )
    t_arr = jnp.ones((ep, rows), dtype=jnp.float32)
    k_arr = jnp.zeros((ep, rows), dtype=jnp.int32)
    p_arr = jnp.full((ep, rows), 0.95, dtype=jnp.float32)
    d_arr = jnp.full((ep, rows), 10, dtype=jnp.int32)

    jit_fn = jax.jit(
        lambda s: core.ep_candidate_sample(
            local_mc,
            all_t,
            vs,
            ve,
            t_arr,
            k_arr,
            p_arr,
            d_arr,
            s,
            mesh=mesh,
            axis_name="d",
            dp_size=dp,
            tp_size=tp,
            vocab_size=vocab,
            kc=kc,
        )
    )

    sample_counts = np.zeros(vocab, dtype=np.int64)
    rec_counts = np.zeros(vocab, dtype=np.int64)
    iters = 160 if dp == 4 else 640
    for _ in range(iters):
        s_dp = rng.integers(0, 2**30, size=(dp, 2), dtype=np.int32)
        s_ep = jnp.asarray(np.repeat(s_dp, tp, axis=0))
        s_out, _, r_out, _, f_out = jit_fn(s_ep)
        assert int(f_out[0]) == 1
        for d in range(dp):
            np.add.at(sample_counts, np.asarray(s_out[d * tp]), 1)
            np.add.at(rec_counts, np.asarray(r_out[d * tp]), 1)

    exact_p = _ref_probs(
        np.asarray(padded_j[0, :, :vocab], dtype=np.float32),
        np.ones(rows, dtype=np.float32),
        np.zeros(rows, dtype=np.int32),
        np.full(rows, 0.95, dtype=np.float32),
    )[0]
    tvd_s = 0.5 * np.abs(sample_counts / sample_counts.sum() - exact_p).sum()
    exact_rec = exact_p.copy()
    exact_rec[10] = 0.0
    exact_rec /= exact_rec.sum()
    tvd_r = 0.5 * np.abs(rec_counts / rec_counts.sum() - exact_rec).sum()
    assert tvd_s < 0.015 and tvd_r < 0.015
    assert sample_counts[950] == 0 and rec_counts[950] == 0 and rec_counts[10] == 0


@pytest.mark.parametrize(
    ("shard_vocab", "valid_end", "kc"),
    [(1000, 973, 32), (4840, 4840, 32), (19360, 19300, 64)],
)
def test_extract_shard_topk_bf16_radix_exact(shard_vocab, valid_end, kc):
    """3-stage BF16 radix top-k matches exact sorted top-k multiset and
    boundary upper bound across peaked, uniform, tied, signed-zero, bf16_min,
    and masked-tail inputs."""
    rng = np.random.default_rng(707 + shard_vocab)
    arr = rng.normal(0.0, 2.5, size=(8, shard_vocab)).astype(np.float32)
    bf16_min = float(jnp.finfo(jnp.bfloat16).min)
    # Row 1: kc + 50 equal ties scattered across blocks
    arr[1, :] = -10.0
    arr[1, np.linspace(0, valid_end - 1, kc + 50, dtype=int)] = 4.25
    # Row 2: signed zeros & negative values
    arr[2, :] = -5.0
    arr[2, :20] = -0.0
    arr[2, 20:40] = +0.0
    # Row 3: fewer than kc finite tokens
    arr[3, :] = -np.inf
    arr[3, [5, 300, 777]] = [2.0, -1.0, 0.5]
    # Row 4: all -inf
    arr[4, :] = -np.inf
    # Row 5: huge invalid tail values that MUST be masked out
    if valid_end < shard_vocab:
        arr[5, valid_end:] = 100.0
    # Row 6 (P1-2): >= kc -inf entries at lower cols + 5 valid bf16_min entries
    arr[6, :] = -np.inf
    arr[6, kc + 8 : kc + 13] = bf16_min
    # Row 7 (P1-2): >= kc -inf at lower cols + (kc + 5) valid bf16_min entries
    arr[7, :] = -np.inf
    arr[7, kc + 8 : 2 * kc + 13] = bf16_min

    local_bf16 = jnp.asarray(arr, dtype=jnp.bfloat16)
    valid_col = jnp.arange(shard_vocab)[None, :] < valid_end
    local_f32 = jnp.where(valid_col, local_bf16.astype(jnp.float32), -jnp.inf)

    vals, cols, boundary = core._extract_shard_topk(
        local_f32, valid_col, kc, local_raw=local_bf16
    )
    vals_np = np.asarray(vals)
    cols_np = np.asarray(cols)
    bnd_np = np.asarray(boundary)
    ref_f32 = np.asarray(local_f32)

    for r in range(arr.shape[0]):
        ref_sorted = np.sort(ref_f32[r])[::-1][:kc]
        got_sorted = np.sort(vals_np[r])[::-1]
        assert np.array_equal(got_sorted, ref_sorted), (
            r,
            got_sorted[:8],
            ref_sorted[:8],
        )
        assert float(bnd_np[r]) == float(ref_sorted[-1])
        valid_ids = cols_np[r][cols_np[r] >= 0]
        assert len(valid_ids) == len(set(valid_ids.tolist()))
        assert all(0 <= c < valid_end for c in valid_ids.tolist())
        for v, c in zip(vals_np[r], cols_np[r]):
            if c >= 0:
                assert float(v) == float(ref_f32[r, c])
            else:
                assert v == -np.inf
    # Explicitly verify P1-2 row 6 retained all 5 valid bf16_min columns.
    row6_valid = sorted(cols_np[6][cols_np[6] >= 0].tolist())
    assert row6_valid == list(range(kc + 8, kc + 13))
    assert int(np.sum(cols_np[7] >= 0)) == kc
    assert float(bnd_np[7]) == bf16_min
