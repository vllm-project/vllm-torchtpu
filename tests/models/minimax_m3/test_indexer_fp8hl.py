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
"""TPU_MINIMAX_M3_INDEXER_PREFILL_OPT "fp8hl", interpret mode: the 4-bit MSA
indexer's large (prefill) super-tiles score fp8 hi + lo queries of rows scaled
to a fixed max, and the prefill candidates carry each row's own scale again.
Not bit-identical: the picks and their scores match the bf16 queries' within
the queries' rounding. Off unless asked for."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp, msa_fp4, msa_indexer

SERVED = {
    "TPU_MINIMAX_M3_INDEXER_K20": "ds+fb",
    "TPU_MINIMAX_M3_KV4_INDEXER_LARGE_BLOCK_Q": "128",
    "TPU_MINIMAX_M3_INDEXER_BSL": "st4",
    "TPU_MINIMAX_M3_PREFILL_CANDIDATES_SLOTS": "6",
}
BASE_OPT = "unpair+chunk16"


def _inputs(dcp, q_lens, ctx, seed):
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
    kv = jnp.asarray(
        rng.integers(0, 256, (num_pages, page // 8, 4, 2 * g * d), np.uint8)
    )
    nib = rng.integers(0, 16, (num_pages, page, d), np.uint8)
    scale = rng.uniform(0.05, 0.2, (num_pages, page)).astype(np.float32)
    idx = msa_fp4.pack_rows(jnp.asarray(nib), jnp.asarray(scale))
    sc = jnp.asarray(
        rng.uniform(0.02, 0.1, (num_pages, msa_fp4.SCALE_ROWS, page)), jnp.float32
    )
    # Rows of very different magnitudes: the per-row scale must come back.
    mag = np.exp(rng.uniform(-3.0, 3.0, (t, g, 1))).astype(np.float32)
    iq = jnp.asarray(rng.standard_normal((t, g, d)) * mag, jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((t, g, d)), jnp.bfloat16)
    ik = jnp.asarray(rng.standard_normal((t, d)), jnp.bfloat16)
    meta = [jnp.asarray(x) for x in (sl, tables.reshape(-1), cu, dist)]
    return (k, k, iq, ik, kv, idx, *meta), sc


def _candidates(monkeypatch, opt, args, sc, dcp, rank):
    for key, v in {**SERVED, "TPU_MINIMAX_M3_INDEXER_PREFILL_OPT": opt}.items():
        monkeypatch.setenv(key, v)
    jax.clear_caches()  # jitted pieces read the env at trace time
    out = msa_dcp.msa_write_and_candidates_dcp(
        *args, topk=16, init_blocks=1, local_blocks=1, rank=rank, dcp=dcp,
        scale_cache=sc, interpret=True,
    )  # fmt: skip
    return np.asarray(out[-1])


def _split(packed, g):
    p = packed.reshape(packed.shape[0], g, 32)
    return p[..., :16], p[..., 16:]


CASES = {
    # (dcp, rank, q_lens, ctx): the large requests span several super-tiles
    # and 32-page groups; dcp 4 folds two index heads per rank.
    "dcp2": (2, 1, [700, 9, 140, 3], [17000, 9000, 700, 3000]),
    "dcp4": (4, 3, [300, 9, 140, 3], [34000, 9000, 700, 3000]),
}


@pytest.mark.parametrize("case", list(CASES))
def test_fp8hl_candidates_close(case, monkeypatch):
    dcp, rank, q_lens, ctx = CASES[case]
    monkeypatch.setattr(msa_indexer, "DEFAULT_PAGES_PER_STEP", 32)
    args, sc = _inputs(dcp, q_lens, ctx, seed=len(case))
    g = dcp // 2
    ref = _candidates(monkeypatch, BASE_OPT, args, sc, dcp, rank)
    got = _candidates(monkeypatch, BASE_OPT + "+fp8hl", args, sc, dcp, rank)
    assert not np.array_equal(got.view(np.uint32), ref.view(np.uint32)), (
        "fp8hl did not run"
    )
    rs, rb = _split(ref, g)
    gs, gb = _split(got, g)
    # The picked blocks: nearly all the same (a near-tie may swap one).
    hit = (rb[..., :, None] == gb[..., None, :]).any(-1) | (rb < 0)
    assert hit.mean() > 0.99, hit.mean()
    # Each block picked by both carries the same score up to the query
    # rounding, in the row's own scale (a lost per-row scale is off by
    # its factor, up to e^3 here).
    checked = 0
    for r in range(ref.shape[0]):
        for h in range(g):
            real = rs[r, h][np.isfinite(rs[r, h]) & (np.abs(rs[r, h]) < 1e28)]
            for blk in np.intersect1d(rb[r, h][rb[r, h] >= 0], gb[r, h]):
                a = rs[r, h][rb[r, h] == blk][0]
                b = gs[r, h][gb[r, h] == blk][0]
                if not np.isfinite(a) or abs(a) >= 1e28:  # forced / masked: as is
                    assert a == b
                    continue
                assert abs(b - a) <= 2e-2 * np.abs(real).max(), (r, h, blk, a, b)
                checked += 1
    assert checked > ref.shape[0]


def test_fp8hl_off_by_default(monkeypatch):
    """Without the item the large class keeps the bf16 queries: no scaled
    rows; with it, they are scaled once per large-class call."""
    monkeypatch.setattr(msa_indexer, "DEFAULT_PAGES_PER_STEP", 32)
    assert not msa_indexer.PrefillOpt().fp8hl
    calls = []
    real = msa_indexer._scaled_rows

    def spy(q):
        calls.append(q.shape)
        return real(q)

    monkeypatch.setattr(msa_indexer, "_scaled_rows", spy)
    args, sc = _inputs(2, [300, 9, 3], [3000, 900, 400], seed=5)
    _candidates(monkeypatch, BASE_OPT, args, sc, 2, 0)
    assert calls == []
    _candidates(monkeypatch, BASE_OPT + "+fp8hl", args, sc, 2, 0)
    assert len(calls) == 1


def test_split_query_holds_the_scaled_rows():
    q = jnp.asarray(
        np.random.default_rng(0).standard_normal((64, 128)) * 3.0, jnp.float32
    )
    x, factor = msa_indexer._scaled_rows(q)
    np.testing.assert_allclose(
        np.abs(np.asarray(x)).max(1), msa_indexer._FP8_Q_MAX, rtol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(x * factor[:, None]), np.asarray(q), rtol=1e-6
    )
    hl = msa_indexer._split_query(x).astype(jnp.float32)
    back = np.asarray(hl[:, :128] + hl[:, 128:])
    err = np.abs(back - np.asarray(x)).max(1) / msa_indexer._FP8_Q_MAX
    assert err.max() < 2.0**-8, err.max()
