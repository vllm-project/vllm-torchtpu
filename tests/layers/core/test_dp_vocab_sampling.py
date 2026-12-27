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
"""Unit tests for EP-sharded exact distributed sampling JAX core."""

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


def _pack_all_meta(
    temps_by_dp: np.ndarray,
    topk_by_dp: np.ndarray,
    topp_by_dp: np.ndarray,
    drafts_by_dp: np.ndarray,
    seeds_by_dp: np.ndarray,
) -> jax.Array:
    dp, rows = temps_by_dp.shape
    t_bits = np.asarray(temps_by_dp, dtype=np.float32).view(np.int32).reshape(dp * rows)
    k_i32 = np.asarray(topk_by_dp, dtype=np.int32).reshape(dp * rows)
    p_bits = np.asarray(topp_by_dp, dtype=np.float32).view(np.int32).reshape(dp * rows)
    d_i32 = np.asarray(drafts_by_dp, dtype=np.int32).reshape(dp * rows)
    s0 = np.repeat(np.asarray(seeds_by_dp[:, 0], dtype=np.int32), rows)
    s1 = np.repeat(np.asarray(seeds_by_dp[:, 1], dtype=np.int32), rows)
    return jnp.asarray(np.stack([t_bits, k_i32, p_bits, d_i32, s0, s1], axis=-1))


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
    dtype=jnp.bfloat16,
    ep_order: tuple[int, ...] | None = None,
):
    ep = dp * tp
    rows = full_logits_by_dp.shape[1]
    v_shard = padded_vocab // ep
    padded = np.full((dp, rows, padded_vocab), -1e9, dtype=np.float32)
    padded[:, :, :vocab_size] = full_logits_by_dp
    padded_j = jnp.asarray(padded, dtype=dtype)
    all_meta = _pack_all_meta(
        temps_by_dp, topk_by_dp, topp_by_dp, drafts_by_dp, seeds_by_dp
    )

    order = ep_order if ep_order is not None else tuple(range(ep))
    local_list, meta_list, vs_list, ve_list, er_list = [], [], [], [], []
    for mesh_idx in range(ep):
        ep_rank = order[mesh_idx]
        # Mirror VocabParallelEmbedding: empty trailing shards clamp start.
        v_start = min(ep_rank * v_shard, vocab_size)
        v_end = min((ep_rank + 1) * v_shard, vocab_size)
        raw_start = ep_rank * v_shard
        local_list.append(
            padded_j[:, :, raw_start : raw_start + v_shard].reshape(dp * rows, v_shard)
        )
        meta_list.append(all_meta)
        vs_list.append(jnp.int32(v_start))
        ve_list.append(jnp.int32(v_end))
        er_list.append(jnp.int32(ep_rank))

    outs = core.ep_vocab_sample(
        jnp.stack(local_list),
        jnp.stack(meta_list),
        jnp.stack(vs_list),
        jnp.stack(ve_list),
        jnp.stack(er_list),
        mesh=mesh,
        axis_name="d",
        dp_size=dp,
        tp_size=tp,
        ep_order=ep_order,
    )
    inv = [order.index(r) for r in range(ep)]
    return [np.asarray(o)[inv] for o in outs], np.asarray(
        padded_j[:, :, :vocab_size], dtype=np.float32
    )


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
def test_ep_vocab_sample_peaked_skewed_ties_and_tp_parity(dtype):
    """Covers peaked, BPE shard-0 skewed, mixed greedy/top_k/top_p/pure_temp,
    cross-shard exact ties, and non-identity physical EP rank ordering."""
    mesh, dp, tp, ep = _ep_layout()
    rows, vocab = 12, 1000
    rng = np.random.default_rng(101)
    orders: list[tuple[int, ...] | None] = [None]
    if ep == 8:
        orders.append((0, 1, 4, 5, 6, 7, 2, 3))

    for ep_order in orders:
        logits = rng.normal(0, 1.0, (dp, rows, vocab)).astype(np.float32)
        # Heavy shard-0 BPE skew: 80 hot tokens concentrated in [0..127].
        logits[:, :, :80] += rng.uniform(3.0, 7.0, (dp, rows, 80))
        # Cross-shard exact tie on DP 0 row 0 -> lowest token id (17) wins.
        logits[0, 0, :] = -5.0
        logits[0, 0, 17] = 8.0
        logits[0, 0, 513] = 8.0

        temps = np.full((dp, rows), 1.0, dtype=np.float32)
        temps[0, 0] = 0.0
        temps[0, 3] = 0.7
        topk = np.zeros((dp, rows), dtype=np.int32)
        topk[0, 5:8] = 25
        topp = np.full((dp, rows), 0.95, dtype=np.float32)
        topp[0, 4] = 0.01
        topp[0, 8:10] = 1.0
        drafts = rng.integers(0, vocab, size=(dp, rows), dtype=np.int32)
        drafts[:, -2:] = -1
        drafts[0, 1] = int(np.argmax(logits[0, 1]))
        drafts[0, 2] = int(np.argmin(logits[0, 2]))
        seeds = rng.integers(0, 2**30, size=(dp, 2), dtype=np.int32)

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
            dtype=dtype,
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


def test_ep_vocab_sample_uniform_ties_pure_temp_and_empty_trailing_shards():
    """Exactness on high-entropy uniform logits, boundary ties overflowing a
    shard, pure_temp, near-1 top_p, and trailing empty padding shards."""
    mesh, dp, tp, _ = _ep_layout()
    rows, vocab = 8, 1000
    rng = np.random.default_rng(202)
    temps = np.ones((dp, rows), dtype=np.float32)
    drafts = rng.integers(0, vocab, size=(dp, rows), dtype=np.int32)
    seeds = rng.integers(0, 2**30, size=(dp, 2), dtype=np.int32)

    # 1. High-entropy near-uniform logits with top_p=0.95 & top_p=0.999999.
    logits_u = rng.normal(0, 0.05, (dp, rows, vocab)).astype(np.float32)
    topk_0 = np.zeros((dp, rows), dtype=np.int32)
    for tp_val in (0.95, 0.999999, 1.0):
        topp_arr = np.full((dp, rows), tp_val, dtype=np.float32)
        (s_u, dp_u, r_u, _, f_u), lq_u = _run_ep(
            mesh, dp, tp, logits_u, temps, topk_0, topp_arr, drafts, seeds
        )
        assert np.all(f_u == 1)
        for d in range(dp):
            if tp > 1:
                assert np.array_equal(s_u[d * tp], s_u[d * tp + 1])
                assert np.array_equal(r_u[d * tp], r_u[d * tp + 1])
            rp = _ref_probs(lq_u[d], temps[d], topk_0[d], topp_arr[d])
            for r in range(rows):
                assert abs(dp_u[d * tp][r] - rp[r, drafts[d, r]]) < 2e-5
                assert rp[r, s_u[d * tp][r]] > 0.0

    # 2. Boundary ties overflowing one shard under top_k + top_p.
    logits_tie = np.full((dp, rows, vocab), -10.0, dtype=np.float32)
    logits_tie[0, 0, :60] = 5.0
    topk_k = np.full((dp, rows), 20, dtype=np.int32)
    topp_90 = np.full((dp, rows), 0.9, dtype=np.float32)
    (_, dp_t, _, _, f_t), lq_t = _run_ep(
        mesh, dp, tp, logits_tie, temps, topk_k, topp_90, drafts, seeds
    )
    assert np.all(f_t == 1)
    rp0 = _ref_probs(lq_t[0], temps[0], topk_k[0], topp_90[0])
    assert abs(dp_t[0][0] - rp0[0, drafts[0, 0]]) < 2e-5

    # 3. Trailing empty padding shards (vocab=700 < 1024 -> shards 6 & 7 empty).
    logits_small = rng.normal(0.0, 2.0, (dp, rows, 700)).astype(np.float32)
    drafts_small = rng.integers(0, 700, size=(dp, rows), dtype=np.int32)
    topp_95 = np.full((dp, rows), 0.95, dtype=np.float32)
    (s_s, dp_s, r_s, g_s, _), lq_s = _run_ep(
        mesh,
        dp,
        tp,
        logits_small,
        temps,
        topk_0,
        topp_95,
        drafts_small,
        seeds,
        vocab_size=700,
        padded_vocab=1024,
    )
    assert np.all((s_s >= 0) & (s_s < 700))
    assert np.all((r_s >= 0) & (r_s < 700))
    for d in range(dp):
        if tp > 1:
            assert np.array_equal(s_s[d * tp], s_s[d * tp + 1])
            assert np.array_equal(r_s[d * tp], r_s[d * tp + 1])
        assert np.array_equal(g_s[d * tp], np.argmax(lq_s[d], axis=-1))
        rp = _ref_probs(lq_s[d], temps[d], topk_0[d], topp_95[d])
        for r in range(rows):
            assert abs(dp_s[d * tp][r] - rp[r, drafts_small[d, r]]) < 2e-5


@pytest.mark.parametrize("vocab_size", [900, 1024])
def test_ep_vocab_sample_bf16_low_temp_no_ftz_underflow(vocab_size):
    """Low-temperature BF16 FTZ regression: peaked logits at T=0.2 where the
    sole valid recovery token has p ~ 1.86e-38 must always recover token 20
    and never return -1 (padding) or masked token 0."""
    mesh, dp, tp, ep = _ep_layout()
    rows, padded_vocab = 4, 1024
    v_shard = padded_vocab // ep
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
    vs = jnp.asarray([min(r * v_shard, vocab_size) for r in range(ep)], dtype=jnp.int32)
    ve = jnp.asarray(
        [min((r + 1) * v_shard, vocab_size) for r in range(ep)], dtype=jnp.int32
    )
    er = jnp.asarray(list(range(ep)), dtype=jnp.int32)
    temps_dp = np.full((dp, rows), 0.2, dtype=np.float32)
    topk_dp = np.full((dp, rows), 2, dtype=np.int32)
    topp_dp = np.ones((dp, rows), dtype=np.float32)
    drafts_dp = np.full((dp, rows), 10, dtype=np.int32)

    jit_fn = jax.jit(
        lambda meta_ep: core.ep_vocab_sample(
            local,
            meta_ep,
            vs,
            ve,
            er,
            mesh=mesh,
            axis_name="d",
            dp_size=dp,
            tp_size=tp,
        )
    )

    rng = np.random.default_rng(2026 + vocab_size)
    for _ in range(30):
        seeds_dp = rng.integers(0, 2**30, size=(dp, 2), dtype=np.int32)
        meta = _pack_all_meta(temps_dp, topk_dp, topp_dp, drafts_dp, seeds_dp)
        meta_ep = jnp.broadcast_to(meta[None], (ep, dp * rows, 6))
        sampled, _, rec, greedy, fast = [np.asarray(o) for o in jit_fn(meta_ep)]
        assert np.all(fast == 1)
        assert np.all(greedy == 10)
        assert np.all((sampled == 10) | (sampled == 20))
        assert np.all(rec == 20), f"bad recovery tokens: {np.unique(rec)}"


def test_ep_vocab_sample_all_neginf_posinf_and_nan():
    """All -inf returns greedy_id (0), +inf preserves +inf dominance with
    draft_prob=1.0, and NaN entries are excluded from the finite sampling mask
    whenever another finite candidate exists."""
    mesh, dp, tp, _ = _ep_layout()
    seeds = np.full((dp, 2), 19, dtype=np.int32)

    # 1. All -inf logits with pure_temp -> greedy_id (0), never -1.
    logits_ninf = np.full((dp, 2, 900), -np.inf, dtype=np.float32)
    (sn, dpn, rn, gn, _), _ = _run_ep(
        mesh,
        dp,
        tp,
        logits_ninf,
        np.ones((dp, 2), dtype=np.float32),
        np.zeros((dp, 2), dtype=np.int32),
        np.ones((dp, 2), dtype=np.float32),
        np.full((dp, 2), 5, dtype=np.int32),
        seeds,
        vocab_size=900,
    )
    assert np.all(gn == 0)
    assert np.all(sn == 0)
    assert np.all(rn == 0)
    assert np.all(dpn == 0.0)

    # 2. +inf dominance preserves token 77 with draft_prob=1.0.
    logits_posinf = np.full((dp, 4, 1000), -5.0, dtype=np.float32)
    logits_posinf[:, :, 77] = np.inf
    (s_inf, dp_inf, r_inf, g_inf, _), _ = _run_ep(
        mesh,
        dp,
        tp,
        logits_posinf,
        np.ones((dp, 4), dtype=np.float32),
        np.zeros((dp, 4), dtype=np.int32),
        np.full((dp, 4), 0.95, dtype=np.float32),
        np.full((dp, 4), 77, dtype=np.int32),
        seeds,
    )
    assert np.all(g_inf == 77)
    assert np.all(s_inf == 77)
    assert np.all(r_inf == 77)
    assert np.allclose(dp_inf, 1.0)

    # 3. NaN logits are excluded from kept mask and never sampled.
    logits_nan = np.full((dp, 4, 1000), -5.0, dtype=np.float32)
    logits_nan[:, :, 10] = 8.0
    logits_nan[:, :, 20] = 7.0
    logits_nan[0, 0, 500] = np.nan
    (s_nan, _, r_nan, _, _), _ = _run_ep(
        mesh,
        dp,
        tp,
        logits_nan,
        np.ones((dp, 4), dtype=np.float32),
        np.zeros((dp, 4), dtype=np.int32),
        np.full((dp, 4), 0.95, dtype=np.float32),
        np.full((dp, 4), 10, dtype=np.int32),
        seeds,
    )
    assert np.all((s_nan == 10) | (s_nan == 20))
    assert np.all(r_nan == 20)


def test_ep_vocab_sample_monte_carlo_tvd():
    mesh, dp, tp, ep = _ep_layout()
    rows, vocab, padded = 16, 1000, 1024
    v_shard = padded // ep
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
    vs = jnp.asarray([r * v_shard for r in range(ep)], dtype=jnp.int32)
    ve = jnp.asarray(
        [min((r + 1) * v_shard, vocab) for r in range(ep)], dtype=jnp.int32
    )
    er = jnp.asarray(list(range(ep)), dtype=jnp.int32)
    temps_dp = np.ones((dp, rows), dtype=np.float32)
    topk_dp = np.zeros((dp, rows), dtype=np.int32)
    topp_dp = np.full((dp, rows), 0.95, dtype=np.float32)
    drafts_dp = np.full((dp, rows), 10, dtype=np.int32)

    jit_fn = jax.jit(
        lambda meta_ep: core.ep_vocab_sample(
            local_mc,
            meta_ep,
            vs,
            ve,
            er,
            mesh=mesh,
            axis_name="d",
            dp_size=dp,
            tp_size=tp,
        )
    )

    sample_counts = np.zeros(vocab, dtype=np.int64)
    rec_counts = np.zeros(vocab, dtype=np.int64)
    iters = 160 if dp == 4 else 640
    for _ in range(iters):
        s_dp = rng.integers(0, 2**30, size=(dp, 2), dtype=np.int32)
        meta = _pack_all_meta(temps_dp, topk_dp, topp_dp, drafts_dp, s_dp)
        meta_ep = jnp.broadcast_to(meta[None], (ep, dp * rows, 6))
        s_out, _, r_out, _, f_out = jit_fn(meta_ep)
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


def test_ep_vocab_sample_bf16_non_pow2_temps_and_zero_top_p():
    """BF16 top-p cutoff compares directly against raw logits so non-power-of-2
    temperatures never drop the cutoff token (draft_prob collapse) and
    top_p == 0.0 matches float32 by yielding an empty mask."""
    mesh, dp, tp, _ = _ep_layout()
    rows, vocab = 16, 1000
    seeds = np.full((dp, 2), 41, dtype=np.int32)
    topk_0 = np.zeros((dp, rows), dtype=np.int32)
    topp_95 = np.full((dp, rows), 0.95, dtype=np.float32)

    # 1. Non-power-of-2 temperatures across typical LLM logit magnitudes:
    #    rows 0..7 are single-peak (draft_prob must be 1.0),
    #    rows 8..15 are 2-token boundary rows (draft on boundary token 20).
    peak_vals = np.linspace(10.0, 24.0, 8, dtype=np.float32)
    logits = np.full((dp, rows, vocab), -10.0, dtype=np.float32)
    drafts = np.full((dp, rows), 10, dtype=np.int32)
    for idx, val in enumerate(peak_vals):
        logits[:, idx, 10] = val
        logits[:, 8 + idx, 10] = val
        logits[:, 8 + idx, 20] = val - 0.5
        drafts[:, 8 + idx] = 20

    for temp_val in (0.3, 0.6, 0.7, 0.9, 1.1, 1.3):
        temps = np.full((dp, rows), temp_val, dtype=np.float32)
        (sampled, dprob, rec, greedy, fast), logits_q = _run_ep(
            mesh, dp, tp, logits, temps, topk_0, topp_95, drafts, seeds
        )
        assert np.all(fast == 1)
        for d in range(dp):
            r0 = d * tp
            rp = _ref_probs(logits_q[d], temps[d], topk_0[d], topp_95[d])
            for r in range(rows):
                expected_dp = float(rp[r, drafts[d, r]])
                assert abs(float(dprob[r0][r]) - expected_dp) < 1e-5, (
                    f"T={temp_val} dp={d} row={r}: got {dprob[r0][r]}, "
                    f"expected {expected_dp}"
                )
            assert np.all(sampled[r0][:8] == 10)
            assert np.all(greedy[r0] == 10)
            if tp > 1:
                assert np.array_equal(sampled[r0], sampled[r0 + 1])
                assert np.array_equal(rec[r0], rec[r0 + 1])

    # 2. top_p == 0.0 must match between BF16 and F32 (empty mask -> greedy, dp=0).
    logits_z = np.full((dp, 4, vocab), -10.0, dtype=np.float32)
    logits_z[:, :, 10] = 4.0
    logits_z[:, :, 20] = 3.5
    logits_z[:, :, 30] = 3.0
    temps_1 = np.ones((dp, 4), dtype=np.float32)
    topk_z = np.zeros((dp, 4), dtype=np.int32)
    topp_0 = np.zeros((dp, 4), dtype=np.float32)
    drafts_z = np.full((dp, 4), 20, dtype=np.int32)
    for dt in (jnp.bfloat16, jnp.float32):
        (sz, dpz, rz, gz, _), _ = _run_ep(
            mesh, dp, tp, logits_z, temps_1, topk_z, topp_0, drafts_z, seeds, dtype=dt
        )
        assert np.all(gz == 10)
        assert np.all(sz == 10)
        assert np.all(rz == 10)
        assert np.all(dpz == 0.0)


@pytest.mark.parametrize(
    ("temp_val", "logit_val"),
    [(2e-5, 1000.0), (1.0, 1.00663296e8)],
)
def test_ep_vocab_sample_shift_invariance_and_low_temp_precision(temp_val, logit_val):
    """Subtracting global max M from scaled logits preserves shift invariance
    and full Gumbel precision under extreme offsets or near-epsilon temps."""
    mesh, dp, tp, ep = _ep_layout()
    rows, vocab, padded = 8, 1000, 1024
    v_shard = padded // ep
    tied_ids = np.array([5, 130, 260, 390, 520, 650, 780, 910], dtype=np.int32)

    logits = np.full((dp, rows, vocab), -1e9, dtype=np.float32)
    logits[:, :, tied_ids] = logit_val
    padded_arr = np.full((dp, rows, padded), -1e9, dtype=np.float32)
    padded_arr[:, :, :vocab] = logits
    padded_j = jnp.asarray(padded_arr, dtype=jnp.float32)
    local = jnp.stack(
        [
            padded_j[:, :, r * v_shard : (r + 1) * v_shard].reshape(dp * rows, v_shard)
            for r in range(ep)
        ]
    )
    vs = jnp.asarray([r * v_shard for r in range(ep)], dtype=jnp.int32)
    ve = jnp.asarray(
        [min((r + 1) * v_shard, vocab) for r in range(ep)], dtype=jnp.int32
    )
    er = jnp.asarray(list(range(ep)), dtype=jnp.int32)
    temps_dp = np.full((dp, rows), temp_val, dtype=np.float32)
    topk_dp = np.zeros((dp, rows), dtype=np.int32)
    topp_dp = np.ones((dp, rows), dtype=np.float32)
    drafts_dp = np.full((dp, rows), -1, dtype=np.int32)

    jit_fn = jax.jit(
        lambda meta_ep: core.ep_vocab_sample(
            local,
            meta_ep,
            vs,
            ve,
            er,
            mesh=mesh,
            axis_name="d",
            dp_size=dp,
            tp_size=tp,
        )
    )

    rng = np.random.default_rng(707)
    counts = np.zeros(len(tied_ids), dtype=np.int64)
    id_to_idx = {int(tid): i for i, tid in enumerate(tied_ids)}
    iters = 50 if dp == 4 else 200  # 1,600 draws -> expected 200 per token (12.5%)
    for _ in range(iters):
        s_dp = rng.integers(0, 2**30, size=(dp, 2), dtype=np.int32)
        meta = _pack_all_meta(temps_dp, topk_dp, topp_dp, drafts_dp, s_dp)
        meta_ep = jnp.broadcast_to(meta[None], (ep, dp * rows, 6))
        s_out = np.asarray(jit_fn(meta_ep)[0])
        for d in range(dp):
            for tok in s_out[d * tp]:
                counts[id_to_idx[int(tok)]] += 1

    fracs = counts / counts.sum()
    assert np.all((fracs > 0.07) & (fracs < 0.20)), (
        f"Non-uniform draws at T={temp_val}, logit={logit_val}: {counts.tolist()}"
    )
