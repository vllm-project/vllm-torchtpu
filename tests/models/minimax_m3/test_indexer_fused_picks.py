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
"""TPU_MINIMAX_M3_INDEXER_FUSED_PICKS, interpret mode: the 4-bit MSA
indexer's large (prefill) class picks its candidates in the super-tile
scoring kernel (slot lists' first pass + emit) and re-picks only the 128-row
blocks a slot ran out for; a prefill step's packed candidates equal the
separate slot kernel's (TPU_MINIMAX_M3_PREFILL_CANDIDATES_SLOTS) bit for bit.
Default off."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu import envs
from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp, msa_fp4, msa_indexer

FUSED = "TPU_MINIMAX_M3_INDEXER_FUSED_PICKS"
SERVED = {
    "TPU_MINIMAX_M3_INDEXER_PREFILL_OPT": "unpair+chunk16",
    "TPU_MINIMAX_M3_INDEXER_K20": "ds+fb",
    "TPU_MINIMAX_M3_KV4_INDEXER_LARGE_BLOCK_Q": "128",
    "TPU_MINIMAX_M3_K29_GLUE": "nocat",
}


def _inputs(dcp, q_lens, ctx, seed, crowd=False):
    page, d = 128, 128
    rng = np.random.default_rng(seed)
    q_lens, ctx = np.asarray(q_lens), np.asarray(ctx)
    reqs, g = len(q_lens), dcp // 2
    t = int(q_lens.sum())
    seq_lens = ctx + q_lens
    logical = -(-seq_lens // (dcp * page))
    max_seqs = reqs + 1
    pps = int(logical.max()) + 1
    num_pages = int(logical.sum()) + 2
    tables = np.zeros((max_seqs, pps), np.int32)
    perm = rng.permutation(np.arange(1, num_pages))
    at = 0
    for j in range(reqs):
        tables[j, : logical[j]] = perm[at : at + logical[j]]
        at += logical[j]
    sl = np.zeros(max_seqs, np.int32)
    sl[:reqs] = seq_lens
    cu = np.full(max_seqs + 1, t, np.int32)
    cu[: reqs + 1] = np.concatenate([[0], np.cumsum(q_lens)])
    dist = np.array([0, 0, reqs], np.int32)
    kv = jnp.asarray(rng.integers(0, 256, (num_pages, page // 8, 4, 2 * g * d), np.uint8))
    nib = rng.integers(0, 16, (num_pages, page, d), np.uint8)
    scale = rng.uniform(0.05, 0.2, (num_pages, page)).astype(np.float32)
    if crowd:
        # Request 0's columns 5, 37, 69, ... (one column slot) get index keys
        # of all max nibbles at a large scale: they outscore the rest for
        # most rows, so that slot's list fills and runs out (fallback).
        hot = tables[0, 5 : logical[0] : 32]
        nib[hot] = 15
        scale[hot] = 1.0
    idx = msa_fp4.pack_rows(jnp.asarray(nib), jnp.asarray(scale))
    sc = jnp.asarray(rng.uniform(0.02, 0.1, (num_pages, msa_fp4.SCALE_ROWS, page)), jnp.float32)
    iq = jnp.asarray(rng.standard_normal((t, g, d)), jnp.bfloat16)
    if crowd:
        iq = jnp.abs(iq)
    k = jnp.asarray(rng.standard_normal((t, g, d)), jnp.bfloat16)
    ik = jnp.asarray(rng.standard_normal((t, d)), jnp.bfloat16)
    meta = [jnp.asarray(x) for x in (sl, tables.reshape(-1), cu, dist)]
    return (k, k, iq, ik, kv, idx, *meta), sc


def _candidates(monkeypatch, env, args, sc, dcp, rank):
    for key, v in env.items():
        monkeypatch.setenv(key, v)
    jax.clear_caches()  # jitted pieces read the env at trace time
    out = msa_dcp.msa_write_and_candidates_dcp(
        *args, topk=16, init_blocks=1, local_blocks=1, rank=rank, dcp=dcp,
        scale_cache=sc, interpret=True,
    )  # fmt: skip
    return np.asarray(out[-1])


def _spy(monkeypatch):
    """Record each fused fallback call's (flagged, live) 128-row blocks."""
    calls = []
    real = msa_dcp.prefill_fused_fallback

    def spy(scores, pos, ps, pb, live_rows, **kw):
        done = np.asarray(pb)[kw["topk"]].reshape(-1, 128)
        live = max(1, -(-int(live_rows) // 128))
        calls.append((int((done[:live].min(axis=1) == 0).sum()), live))
        return real(scores, pos, ps, pb, live_rows, **kw)

    monkeypatch.setattr(msa_dcp, "prefill_fused_fallback", spy)
    return calls


CASES = {
    # (dcp, rank, st, depth, q_lens, ctx, crowd)
    # Requests past 64 / 32 local pages: several 32-page groups per
    # super-tile (lists carried across grid steps).
    "dcp2-st4-d6": (2, 1, "st4", 6, [700, 9, 140, 3], [17000, 9000, 700, 3000], False),
    "dcp2-st2-d2": (2, 0, "st2", 2, [300, 9, 260, 3], [17500, 300, 9000, 3000], False),
    "dcp4-st3-d1": (4, 3, "st3", 1, [300, 9, 140, 3], [34000, 9000, 700, 3000], False),
    "dcp2-st4-d3-crowd": (2, 0, "st4", 3, [500, 3, 9], [18000, 3000, 900], True),
    # Two 128-row lane blocks per tile (served block_q is 1024).
    "dcp2-st2-d2-bq256": (2, 1, "st2", 2, [300, 9, 260, 3], [17500, 300, 9000, 3000], False),
}
BLOCK_Q = {"dcp2-st2-d2-bq256": "256"}


@pytest.mark.parametrize("case", list(CASES))
def test_fused_picks_bitwise(case, monkeypatch):
    dcp, rank, st, depth, q_lens, ctx, crowd = CASES[case]
    monkeypatch.setattr(msa_indexer, "DEFAULT_PAGES_PER_STEP", 32)
    args, sc = _inputs(dcp, q_lens, ctx, seed=len(case), crowd=crowd)
    base = {
        **SERVED,
        "TPU_MINIMAX_M3_KV4_INDEXER_LARGE_BLOCK_Q": BLOCK_Q.get(case, "128"),
        "TPU_MINIMAX_M3_INDEXER_BSL": st,
        "TPU_MINIMAX_M3_PREFILL_CANDIDATES_SLOTS": str(depth),
        FUSED: "0",
    }
    ref = _candidates(monkeypatch, base, args, sc, dcp, rank)
    calls = _spy(monkeypatch)
    got = _candidates(monkeypatch, {**base, FUSED: "1"}, args, sc, dcp, rank)
    assert len(calls) == 1, "the fused path did not run"
    flagged, live = calls[0]
    assert live >= 4
    if depth <= 2 or crowd:
        assert flagged > 0, "no block fell back: the fallback is untested"
    if depth == 6 and not crowd:
        assert flagged < live
    assert np.isfinite(ref).any()
    np.testing.assert_array_equal(got.view(np.uint32), ref.view(np.uint32))


def test_fused_picks_off_or_unfit(monkeypatch):
    """Default off, and on without super-tiles: no fused path."""
    monkeypatch.delenv(FUSED, raising=False)
    assert envs.TPU_MINIMAX_M3_INDEXER_FUSED_PICKS is False
    monkeypatch.setattr(msa_indexer, "DEFAULT_PAGES_PER_STEP", 32)
    args, sc = _inputs(2, [300, 9, 3], [3000, 900, 400], seed=5)
    calls = _spy(monkeypatch)
    env = {**SERVED, "TPU_MINIMAX_M3_PREFILL_CANDIDATES_SLOTS": "6"}
    off = _candidates(monkeypatch, {**env, "TPU_MINIMAX_M3_INDEXER_BSL": "st4"}, args, sc, 2, 1)
    monkeypatch.delenv("TPU_MINIMAX_M3_INDEXER_BSL")
    unfit = _candidates(monkeypatch, {**env, FUSED: "1"}, args, sc, 2, 1)
    assert calls == []
    np.testing.assert_array_equal(off.view(np.uint32), unfit.view(np.uint32))


C16 = {
    "TPU_MINIMAX_M3_INDEXER_PREFILL_OPT": "unpair+chunk16",
    "TPU_MINIMAX_M3_INDEXER_K20": "ds+fb",
    "TPU_MINIMAX_M3_KV4_INDEXER_LARGE_BLOCK_Q": "1024",
    "TPU_MINIMAX_M3_INDEXER_LARGE_PAGES_PER_STEP": "64",
    "TPU_MINIMAX_M3_INDEXER_COL_LOOKUP": "1",
    "TPU_MINIMAX_M3_INDEX_FOLD_OPT": "gather+compose",
    "TPU_MINIMAX_M3_PREFILL_CANDIDATES_SLOTS": "6",
}


def test_c16_shape_bitwise_vs_off(monkeypatch):
    """c16 per-rank prefill (DCP2, G=1, 1024-row tiles, 64-page groups): a
    16K-token step of two 8K requests (16 tiles: st4 makes 4 super-tiles)
    beside two decode rows. BSL st4 and st4 + FUSED_PICKS give the packed
    candidates of the path with both off, bit for bit."""
    monkeypatch.delenv("TPU_MINIMAX_M3_K29_GLUE", raising=False)
    args, sc = _inputs(2, [8192, 8180, 1, 3], [3000, 1500, 700, 3000], seed=16)
    off = {**C16, "TPU_MINIMAX_M3_INDEXER_BSL": "", FUSED: "0"}
    ref = _candidates(monkeypatch, off, args, sc, 2, 1)
    assert np.isfinite(ref).any()
    st4 = _candidates(monkeypatch, {**off, "TPU_MINIMAX_M3_INDEXER_BSL": "st4"}, args, sc, 2, 1)
    np.testing.assert_array_equal(st4.view(np.uint32), ref.view(np.uint32))
    calls = _spy(monkeypatch)
    fused = _candidates(
        monkeypatch, {**off, "TPU_MINIMAX_M3_INDEXER_BSL": "st4", FUSED: "1"}, args, sc, 2, 1
    )
    assert len(calls) == 1, "the fused path did not run"
    assert calls[0][1] == 16 * 1024 // 128  # 16 live 1024-row tiles
    np.testing.assert_array_equal(fused.view(np.uint32), ref.view(np.uint32))


def test_stacked_layer_bitwise(monkeypatch):
    """layer= (KV stacks, `kernels.stacked`): with BSL st4 + FUSED_PICKS on,
    the middle layer of 3-layer kv / index / scale stacks gives the per-layer
    call's candidates and written rows; the fused path runs in both."""
    monkeypatch.setattr(msa_indexer, "DEFAULT_PAGES_PER_STEP", 32)
    (k, v, iq, ik, kv, idx, *meta), sc = _inputs(2, [700, 9, 140, 3], [9000, 900, 700, 3000], seed=3)
    env = {
        **SERVED,
        "TPU_MINIMAX_M3_INDEXER_BSL": "st4",
        "TPU_MINIMAX_M3_PREFILL_CANDIDATES_SLOTS": "6",
        FUSED: "1",
    }
    for key, val in env.items():
        monkeypatch.setenv(key, val)
    stack = lambda x: jnp.stack([x + 1, x, x + 2]) if x.dtype != jnp.float32 else jnp.stack([x * 2, x, x * 3])  # noqa: E731
    kw = dict(topk=16, init_blocks=1, local_blocks=1, rank=1, dcp=2, interpret=True)
    calls = _spy(monkeypatch)
    jax.clear_caches()
    want = msa_dcp.msa_write_and_candidates_dcp(k, v, iq, ik, kv, idx, *meta, scale_cache=sc, **kw)
    got = msa_dcp.msa_write_and_candidates_dcp(
        k, v, iq, ik, stack(kv), stack(idx), *meta, scale_cache=stack(sc), layer=1, scale_share=1, **kw
    )
    assert len(calls) == 2, "the fused path did not run"
    assert np.isfinite(np.asarray(want[-1])).any()
    np.testing.assert_array_equal(np.asarray(got[-1]).view(np.uint32), np.asarray(want[-1]).view(np.uint32))
    for i in range(len(want) - 1):
        if want[i] is not None:
            np.testing.assert_array_equal(np.asarray(got[i][1]), np.asarray(want[i]))
