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
"""indexer_fp8_scores, interpret mode: with indexer_prescaled_keys the
large (prefill) class scores e4m3 prescaled keys against e4m3 queries. Off
(default) leaves the levers as they were; on (modes 1 and 2), the scores
of every page a row sees stay close to the bf16 scores and the top-16 pages
per row mostly agree (not bitwise: GSM8K gates it). DCP 1, four folded
index heads (the PP 8 TP 1 stages), and a DCP 2 step through the full
candidates path."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.models.minimax_m3.experimental import test_indexer_score_levers as lv
from tests.models.minimax_m3.experimental import test_msa_index_reuse as t
from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    msa,
    msa_dcp,
    msa_fp4,
    msa_indexer,
)

FP8 = "indexer_fp8_scores"
LEVERS = {lv.CLIP: "on", lv.KEYS: "2"}


def _pin(monkeypatch, env):
    model_plan.pin_value(FP8, None, monkeypatch)
    lv._pin(monkeypatch, env)


def test_knob_default_off():
    assert model_plan.KNOBS[FP8].default == 0


def test_fp8_query_rows():
    rng = np.random.default_rng(3)
    q = rng.standard_normal((64, 128)).astype(np.float32)
    q *= np.exp2(rng.integers(-12, 12, (64, 1))).astype(np.float32)
    q[5] = 0.0
    q8, rs = msa_indexer._fp8_query_rows(jnp.asarray(q))
    q8 = np.asarray(q8.astype(jnp.float32))
    rs = np.asarray(rs)
    assert rs.shape == (8, 64) and (rs == rs[:1]).all()
    m, e = np.frexp(rs[0])
    assert (m == 0.5).all()  # powers of two
    assert np.abs(q8).max() <= 256  # e4m3 max 448
    back = q8 * rs[0][:, None]
    amax = np.abs(q).max(axis=1, keepdims=True)
    # e4m3 relative rounding, subnormals below 2^-6 of the scaled row.
    assert (np.abs(back - q) <= 2**-4 * np.abs(q) + amax * 2**-12).all()


def _scores(monkeypatch, env, g=4, bq=256, q=700, ctx=600, seed=83):
    """The large class's scores and the visible-page mask (DCP 1)."""
    rng, num_tokens, (seq_lens, tables, cu_q) = lv._step(monkeypatch, 1, seed, [q], [ctx])
    layer = t._layer(rng, num_tokens, 1, g, "fp4")
    dist = jnp.asarray([0, 0, 1], jnp.int32)
    _, index, _, _ = msa_dcp.msa_write_and_candidates_dcp(
        layer["k"], layer["v"], layer["iq"], layer["ik"], layer["kv"][0],
        layer["index"][0], seq_lens, tables, cu_q, dist, topk=t.TOPK, rank=0,
        dcp=1, scale_cache=layer["scale"][0], interpret=True, **t.CONFIG,
    )  # fmt: skip
    iq = msa_fp4.rotate_queries_unless(layer["iq"], False)
    folded = iq.reshape(g * num_tokens, 1, -1)
    q_lens = cu_q[1:] - cu_q[:-1]
    _pin(monkeypatch, {**lv.BASE, "kv4_indexer_large_block_q": str(bq), **env})
    plan = msa_indexer.class_plan(
        folded, index, seq_lens, tables, g * cu_q, dist[2],
        **msa.block_score_options(g), interpret=True,
    )  # fmt: skip
    positions = lambda ts, tr, b: msa_dcp._tile_positions(  # noqa: E731
        ts, tr, b, folded_cu=g * cu_q, q_lens=q_lens, seq_lens=seq_lens,
        num_heads=g,
    )  # fmt: skip
    opts = dict(block_size=t.PAGE, topk=t.TOPK, rank=0, dcp=1, **t.CONFIG)
    levers, _ = msa_dcp._score_levers(plan, index, seq_lens, positions, opts)
    got = np.asarray(plan.large(**levers).scores)
    rows = g * q
    pos = ctx + np.arange(rows) // g
    vis = np.arange(got.shape[0])[:, None] <= (pos // t.PAGE)[None, :]
    return levers, got[:, :rows], vis


def test_off_unchanged(monkeypatch):
    """Pinned 0: no fp8 lever, the levers' scores as before (bitwise)."""
    levers, ref, vis = _scores(monkeypatch, LEVERS)
    model_plan.pin_value(FP8, "0", monkeypatch)
    levers0, got, _ = _scores(monkeypatch, {**LEVERS, FP8: "0"})
    assert "fp8_scores" not in levers0 and set(levers0) == set(levers)
    np.testing.assert_array_equal(np.where(vis, got, 0), np.where(vis, ref, 0))


@pytest.mark.parametrize("mode", ["1", "2"])
def test_on_close_and_picks_overlap(mode, monkeypatch):
    _, ref, vis = _scores(monkeypatch, LEVERS)
    levers, got, _ = _scores(monkeypatch, {**LEVERS, FP8: mode})
    assert levers["fp8_scores"] == int(mode)
    assert np.isfinite(got[vis]).all()
    # Error relative to each row's score spread over its visible pages.
    r = np.where(vis, ref, np.nan)
    spread = np.nanstd(r, axis=0) + 1e-6
    err = np.nanmax(np.abs(np.where(vis, got, np.nan) - r), axis=0) / spread
    assert np.median(err) < 0.1 and err.max() < 0.5, (np.median(err), err.max())
    # Top-4 visible pages per row (rows that see more than 4 of the step's
    # ~11 pages; the exos bench checks top-16 at the served shape).
    k = 4
    rows = np.nonzero(vis.sum(0) > k)[0]
    neg = np.where(vis, 0, -np.inf)
    top_ref = np.argsort(-(ref + neg)[:, rows], axis=0, kind="stable")[:k]
    top_got = np.argsort(-(got + neg)[:, rows], axis=0, kind="stable")[:k]
    overlap = np.mean(
        [len(set(top_ref[:, i]) & set(top_got[:, i])) / k for i in range(len(rows))]
    )
    assert len(rows) > 1000 and overlap > 0.9, (len(rows), overlap)


def test_on_full_candidates_dcp2(monkeypatch):
    """The full candidates path (DCP 2, decode rows next to the large
    request) runs with the knob on; the caches stay bitwise."""
    rng, num_tokens, meta = lv._step(monkeypatch, 2, 71, [1100, 1, 3], [300, 40, 300])
    layer = t._layer(rng, num_tokens, 2, 1, "fp4")
    base = {**lv.BASE, **LEVERS, "kv4_indexer_large_block_q": "128"}
    _pin(monkeypatch, base)
    ref_caches, ref = t._full(layer, meta, 2)
    _pin(monkeypatch, {**base, FP8: "1"})
    caches, cands = t._full(layer, meta, 2)
    for r in range(2):
        for a, b in zip(caches[r], ref_caches[r]):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    ref, cands = np.asarray(ref), np.asarray(cands)
    assert cands.shape == ref.shape
    assert np.mean(cands == ref) > 0.5
