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
"""indexer_tile_clip / indexer_prescaled_keys / indexer_fused_picks,
interpret mode: the 4-bit MSA indexer's large (prefill) class with each
score lever, and all of them, gives the same candidates and caches bit for
bit as the base prefill config (picks v2, unpaired 8-page dots, one body for
all ring slots), at DCP 1 with four folded index heads (the PP 8 TP 1
stages), DCP 2 and DCP 4 (the TP 8 prefill shapes); the scores the kernel
still writes are the same in every column a row can see. All default off."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.models.minimax_m3.experimental import test_msa_index_reuse as t
from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    msa,
    msa_dcp,
    msa_fp4,
    msa_indexer,
)

CLIP, KEYS, FUSE = "indexer_tile_clip", "indexer_prescaled_keys", "indexer_fused_picks"
BASE = {
    "idx_prefill_picks_v2": "on",
    "indexer_prefill_opt": "unpair+chunk8",
    "indexer_k20": "ds",
}
ALL = {CLIP: "on", KEYS: "2", FUSE: "on"}
_SLOTS = (*BASE, CLIP, KEYS, FUSE, "kv4_indexer_large_block_q")


def test_knobs_default_off():
    for slot, off in ((CLIP, False), (KEYS, 0), (FUSE, False)):
        assert model_plan.KNOBS[slot].default == off


def _pin(monkeypatch, env):
    for k in _SLOTS:
        model_plan.pin_value(k, None, monkeypatch)
    for k, v in env.items():
        model_plan.pin_value(k, v, monkeypatch)
    jax.clear_caches()  # the knobs are read at trace time


def _step(monkeypatch, dcp, seed, q_lens, ctx_lens):
    """A step of `q_lens` new tokens over `ctx_lens` (4-page groups; one
    descending page run)."""
    monkeypatch.setattr(t, "Q_LENS", q_lens)
    monkeypatch.setattr(t, "CTX_LENS", ctx_lens)
    monkeypatch.setattr(t, "PAGES", 48)
    monkeypatch.setattr(msa_indexer, "DEFAULT_PAGES_PER_STEP", 4)
    rng, num_tokens, (seq_lens, tables, cu_q) = t._setup(seed, dcp)
    tab = np.asarray(tables).reshape(t.MAX_SEQS, -1).copy()
    n, logical = len(q_lens), tab.shape[1]
    tab[:n] = np.arange(1, 1 + n * logical).reshape(n, logical)
    tab[0] = tab[0][::-1]  # a descending run: per-page copies
    return rng, num_tokens, (seq_lens, jnp.asarray(tab.reshape(-1)), cu_q)


def _run(monkeypatch, dcp, g, seed, bq, envs, q_lens, ctx_lens):
    """Candidates and caches of one step under BASE + each of `envs`,
    checked against BASE alone."""
    rng, num_tokens, meta = _step(monkeypatch, dcp, seed, q_lens, ctx_lens)
    layer = t._layer(rng, num_tokens, dcp, g, "fp4")
    base = {**BASE, "kv4_indexer_large_block_q": str(bq)}
    _pin(monkeypatch, base)
    ref_caches, ref = t._full(layer, meta, dcp)
    assert np.isfinite(np.asarray(ref)).any()
    for env in envs:
        _pin(monkeypatch, {**base, **env})
        caches, cands = t._full(layer, meta, dcp)
        np.testing.assert_array_equal(np.asarray(cands), np.asarray(ref), str(env))
        for r in range(dcp):
            for a, b in zip(caches[r], ref_caches[r]):
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


ARMS = [{CLIP: "on"}, {KEYS: "1"}, {FUSE: "on"}, ALL]


@pytest.mark.parametrize("dcp,g", [(2, 1), (4, 2)], ids=["dcp2", "dcp4"])
def test_levers_bitwise_dcp(dcp, g, monkeypatch):
    """TP 8 prefill-like ranks: one large request and two decode rows."""
    _run(monkeypatch, dcp, g, 70 + g, 128, ARMS, [1100, 1, 3], [300, 40, 300])


def test_levers_bitwise_tp1(monkeypatch):
    """PP 8 TP 1-like: DCP 1, four folded index heads, 256-row tiles,
    top-16 (the transposed pack)."""
    monkeypatch.setattr(t, "TOPK", 16)
    _run(monkeypatch, 1, 4, 81, 256, ARMS, [700, 2], [600, 30])


def test_levers_fallbacks_bitwise(monkeypatch):
    """Two large requests: one block-table row of prescaled pages is too
    few (the call falls back to unpacking), two fit; a VMEM tile block of
    fewer pages than a request has picks unfused."""
    monkeypatch.setattr(msa_indexer, "FUSED_PICKS_MAX_BYTES", 4 * 128 * 4)
    _run(
        monkeypatch, 2, 1, 75, 128,
        [{KEYS: "1"}, {KEYS: "2"}, {FUSE: "on", CLIP: "on"}],
        [700, 400, 1], [300, 900, 40],
    )  # fmt: skip


def test_scores_visible_bitwise(monkeypatch):
    """The large class's scores with indexer_tile_clip and
    indexer_prescaled_keys equal the base scores in every page a tile's
    rows see (DCP 1, four folded heads, one request)."""
    g, bq, q, ctx = 4, 256, 700, 600
    rng, num_tokens, (seq_lens, tables, cu_q) = _step(monkeypatch, 1, 83, [q], [ctx])
    layer = t._layer(rng, num_tokens, 1, g, "fp4")
    dist = jnp.asarray([0, 0, 1], jnp.int32)
    # The step's writes, then the rotated folded index queries.
    _, index, _, _ = msa_dcp.msa_write_and_candidates_dcp(
        layer["k"], layer["v"], layer["iq"], layer["ik"], layer["kv"][0],
        layer["index"][0], seq_lens, tables, cu_q, dist, topk=t.TOPK, rank=0,
        dcp=1, scale_cache=layer["scale"][0], interpret=True, **t.CONFIG,
    )  # fmt: skip
    iq = msa_fp4.rotate_queries_unless(layer["iq"], False)
    folded = iq.reshape(g * num_tokens, 1, -1)
    q_lens = cu_q[1:] - cu_q[:-1]

    def scores(env):
        _pin(monkeypatch, {**BASE, "kv4_indexer_large_block_q": str(bq), **env})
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
        pairs = (("tile_lens", CLIP), ("prescaled", KEYS))
        want = {k for k, slot in pairs if slot in env}
        assert set(levers) == want
        return np.asarray(plan.large(**levers).scores)

    ref = scores({})
    rows = g * q
    pos = ctx + np.arange(rows) // g
    for env in ({CLIP: "on"}, {KEYS: "1"}, {CLIP: "on", KEYS: "2"}):
        got = scores(env)
        for t0 in range(0, rows, bq):
            last = pos[min(t0 + bq, rows) - 1]
            vis = last // t.PAGE + 1
            np.testing.assert_array_equal(
                got[:vis, t0 : min(t0 + bq, rows)],
                ref[:vis, t0 : min(t0 + bq, rows)],
                str(env),
            )
