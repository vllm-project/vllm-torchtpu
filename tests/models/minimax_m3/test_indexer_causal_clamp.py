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
"""TPU_MINIMAX_M3_INDEXER_CAUSAL_CLAMP, interpret mode: the 4-bit MSA
indexer's large (prefill) tiles score only up to their latest token's page
and give the same candidates and caches bit for bit; default off.

`msa_dcp.candidates_dcp` hands `msa_indexer.CausalPages` (the requests' full
lengths, the DCP rank) to `_class_candidates`, which passes it to the large
class; `_spied` records what the large class received and can clamp a page
too tight (the negative control)."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.models.minimax_m3 import test_msa_index_reuse as t
from vllm_torchtpu import envs
from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp, msa_indexer

ENV = "TPU_MINIMAX_M3_INDEXER_CAUSAL_CLAMP"
BSL = "TPU_MINIMAX_M3_INDEXER_BSL"
K20 = "TPU_MINIMAX_M3_INDEXER_K20"
OPT = "TPU_MINIMAX_M3_INDEXER_PREFILL_OPT"
BQ = "TPU_MINIMAX_M3_KV4_INDEXER_LARGE_BLOCK_Q"


def test_flag_default_off(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    assert envs.TPU_MINIMAX_M3_INDEXER_CAUSAL_CLAMP is False
    assert not msa_indexer.causal_clamp_enabled()
    monkeypatch.setenv(ENV, "1")
    assert msa_indexer.causal_clamp_enabled()


def test_tile_visible_pages():
    """Rows of a 1000-token chunk over 300 tokens of context, 128-row tiles,
    128-token blocks, DCP2: a tile sees local pages up to its latest
    token's block (block b on rank b % 2)."""
    cu = jnp.asarray([0, 1000, 1000], jnp.int32)
    seq_lens = jnp.asarray([1300, 0], jnp.int32)
    tiles = jnp.arange(8, dtype=jnp.int32)
    row0 = tiles * 128
    seq = jnp.zeros_like(tiles)
    for rank in (0, 1):
        got = msa_indexer.tile_visible_pages(
            msa_indexer.CausalPages(seq_lens, rank, 2, 128), cu, seq, row0, 128
        )
        last = np.minimum(np.asarray(row0) + 128, 1000) - 1 + 300
        block = last // 128
        want = np.where(block >= rank, (block - rank) // 2 + 1, 0)
        np.testing.assert_array_equal(np.asarray(got), want)
    # two folded heads: a tile spanning the head boundary sees all pages
    cu2 = jnp.asarray([0, 2000, 2000], jnp.int32)
    got = msa_indexer.tile_visible_pages(
        msa_indexer.CausalPages(seq_lens, 0, 1, 128, heads=2),
        cu2, jnp.zeros(16, jnp.int32), jnp.arange(16, dtype=jnp.int32) * 128, 128,
    )
    assert int(got[7]) == 1299 // 128 + 1  # rows 896..1023 span heads 0 and 1
    assert int(got[0]) == (127 + 300) // 128 + 1
    assert int(got[8]) == (1024 - 1000 + 127 + 300) // 128 + 1


def _spied(monkeypatch, shrink=0, seen=None):
    """Record the CausalPages the large class gets from the caller, and
    optionally clamp `shrink` pages too tight."""
    orig_plan = msa_indexer.class_plan

    def plan(*pa, **pk):
        p = orig_plan(*pa, **pk)

        def large(*la, causal=None, **lk):
            if seen is not None:
                seen.append(causal)
            return p.large(*la, causal=causal, **lk)

        return p._replace(large=large)

    monkeypatch.setattr(msa_indexer, "class_plan", plan)
    if shrink:
        orig_vis = msa_indexer.tile_visible_pages
        monkeypatch.setattr(
            msa_indexer,
            "tile_visible_pages",
            lambda *a, **k: jnp.maximum(orig_vis(*a, **k) - shrink, 0),
        )


def _run(monkeypatch, dcp, g, seed, ctx, env, shrink=0, seen=None):
    """Candidates and caches of a 1100-token chunk over `ctx` tokens of
    context beside two decode rows (4-page groups), served env vs `env`."""
    monkeypatch.setattr(t, "Q_LENS", [1100, 1, 3])
    monkeypatch.setattr(t, "CTX_LENS", [ctx, 40, 300])
    monkeypatch.setattr(t, "PAGES", 32)
    monkeypatch.setattr(msa_indexer, "DEFAULT_PAGES_PER_STEP", 4)
    rng, num_tokens, (seq_lens, tables, cu_q) = t._setup(seed, dcp)
    tab = np.asarray(tables).reshape(t.MAX_SEQS, -1).copy()
    n, logical = 3, tab.shape[1]
    tab[:n] = np.arange(1, 1 + n * logical).reshape(n, logical)
    tab[1] = tab[1][::-1]
    meta = (seq_lens, jnp.asarray(tab.reshape(-1)), cu_q)
    layer = t._layer(rng, num_tokens, dcp, g, "fp4")
    served = {BQ: "128", K20: "ds+fb", OPT: "unpair+chunk16"}
    out = []
    for e in (served, {**served, **env}):
        with monkeypatch.context() as m:
            for k in (ENV, BSL, BQ, K20, OPT):
                m.delenv(k, raising=False)
            for k, v in e.items():
                m.setenv(k, v)
            _spied(m, shrink, seen)
            jax.clear_caches()
            out.append(t._full(layer, meta, dcp))
    (ref_caches, ref), (caches, cands) = out
    assert np.isfinite(np.asarray(ref)).any()
    np.testing.assert_array_equal(np.asarray(cands), np.asarray(ref))
    for r in range(dcp):
        for a, b in zip(caches[r], ref_caches[r]):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize(
    "dcp,g,ctx,extra",
    [
        (2, 1, 100, {}),
        (2, 1, 900, {}),
        (2, 1, 100, {BSL: "st4"}),
        (4, 2, 100, {}),
    ],
    ids=["dcp2-short", "dcp2-long", "dcp2-st4", "dcp4-g2"],
)
def test_clamp_bitwise(dcp, g, ctx, extra, monkeypatch):
    _run(monkeypatch, dcp, g, 80 + g, ctx, {ENV: "1", **extra})


def test_clamp_negative_control(monkeypatch):
    """One page too tight changes the candidates: the clamp path runs and
    the bitwise tests above would catch a wrong bound."""
    with pytest.raises(AssertionError):
        _run(monkeypatch, 2, 1, 81, 100, {ENV: "1"}, shrink=1)


def test_flag_off_ignores_causal(monkeypatch):
    """With the flag off, a passed CausalPages changes nothing even when
    deliberately wrong (the off program is the served one)."""
    _run(monkeypatch, 2, 1, 81, 100, {}, shrink=3)


def test_caller_passes_causal_pages(monkeypatch):
    """`candidates_dcp` gives the large class this rank's CausalPages: the
    full lengths, the DCP width and block size, the folded index heads."""
    seen = []
    _run(monkeypatch, 4, 2, 82, 100, {ENV: "1"}, seen=seen)
    assert seen and all(c is not None for c in seen)
    for c in seen:
        assert (c.dcp, c.heads) == (4, 2)
        assert c.seq_lens.shape == (t.MAX_SEQS,)
    ranks = sorted({int(np.asarray(c.rank)) for c in seen})
    assert ranks == [0, 1, 2, 3], ranks


# ---- with TPU_MINIMAX_M3_INDEXER_FUSED_PICKS (BSL super-tiles that pick
# as they score): the clamp bounds the fused kernel's work too ----

FUSED_CASES = {
    # (dcp, rank, st, q_lens, ctx): a long chunk over short context (the
    # clamp's case) and a short chunk over long context, beside decode rows.
    "dcp2-st4-long-chunk": (2, 1, "st4", [1500, 9, 3], [200, 900, 400]),
    "dcp2-st4-long-ctx": (2, 0, "st4", [700, 9, 140, 3], [9000, 900, 700, 3000]),
    "dcp4-st3": (4, 3, "st3", [1100, 9, 3], [300, 900, 400]),
    # ~36 local pages: the late tiles take two 32-page groups.
    "dcp2-st4-two-groups": (2, 1, "st4", [9000, 9, 3], [100, 900, 400]),
}


def _fused_run(monkeypatch, case, env, shrink=0, seen=None):
    from tests.models.minimax_m3 import test_indexer_fused_picks as fp

    dcp, rank, st, q_lens, ctx = FUSED_CASES[case]
    # 32-page groups: the fused picks' column slots (`fused_picks_fit`).
    monkeypatch.setattr(msa_indexer, "DEFAULT_PAGES_PER_STEP", 32)
    args, sc = fp._inputs(dcp, q_lens, ctx, seed=7)
    base = {**fp.SERVED, BSL: st, "TPU_MINIMAX_M3_PREFILL_CANDIDATES_SLOTS": "6",
            fp.FUSED: "1"}  # fmt: skip
    out = []
    for e in (base, {**base, **env}):
        with monkeypatch.context() as m:
            m.delenv(ENV, raising=False)
            _spied(m, shrink, seen)
            calls = fp._spy(m)
            out.append(fp._candidates(m, e, args, sc, dcp, rank))
            assert calls, "the fused path did not run"
    ref, got = out
    assert np.isfinite(ref).any()
    return ref.view(np.uint32), got.view(np.uint32)


@pytest.mark.parametrize("case", list(FUSED_CASES))
def test_clamp_with_fused_picks_bitwise(case, monkeypatch):
    np.testing.assert_array_equal(*_fused_run(monkeypatch, case, {ENV: "1"}))


def test_clamp_with_fused_picks_negative_control(monkeypatch):
    """A bound tight enough to drop a 32-page group changes the fused path's
    candidates: the clamp reaches the fused kernel. (A bound a page or two
    tight inside a group is not seen here, likely because the skipped
    pages' ring slots still hold the same request's pages from the tile
    before.)"""
    seen = []
    ref, got = _fused_run(
        monkeypatch, "dcp2-st4-two-groups", {ENV: "1"}, shrink=12, seen=seen
    )
    assert seen and all(c is not None for c in seen)
    assert (ref != got).any()
