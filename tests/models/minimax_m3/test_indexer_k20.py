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
"""TPU_MINIMAX_M3_INDEXER_K20, interpret mode: the 4-bit MSA indexer's large
(prefill) class with the K20 page-copy and picks-glue items gives the same
candidates and caches bit for bit as without them; default off."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.models.minimax_m3 import test_msa_index_reuse as t
from vllm_torchtpu import envs
from vllm_torchtpu.models.minimax_m3.kernels import msa_indexer

ENV = "TPU_MINIMAX_M3_INDEXER_K20"
K17 = "TPU_MINIMAX_M3_INDEXER_K17"
OPT = "TPU_MINIMAX_M3_INDEXER_PREFILL_OPT"
BQ = "TPU_MINIMAX_M3_KV4_INDEXER_LARGE_BLOCK_Q"


def test_parse(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    assert envs.TPU_MINIMAX_M3_INDEXER_K20 == ""
    assert msa_indexer.k20_opt() == ()
    monkeypatch.setenv(ENV, "fb+fw+r4+pp")
    assert msa_indexer.k20_opt() == ("fb", "fw", "r4", "pp")
    assert msa_indexer._k20_ring(msa_indexer.k20_opt(), 3) == 4
    for bad in ("r1", "rx", "fast"):
        monkeypatch.setenv(ENV, bad)
        with pytest.raises(ValueError):
            msa_indexer.k20_opt()


def _run(monkeypatch, dcp, g, seed, base_env, env):
    """Candidates and caches of a 1100-token chunk beside two decode rows
    (4-page groups; contiguous page runs so that "cr" groups occur) under
    `base_env`, then under `env`."""
    monkeypatch.setattr(t, "Q_LENS", [1100, 1, 3])
    monkeypatch.setattr(t, "CTX_LENS", [900, 40, 300])
    monkeypatch.setattr(t, "PAGES", 32)
    monkeypatch.setattr(msa_indexer, "DEFAULT_PAGES_PER_STEP", 4)
    rng, num_tokens, (seq_lens, tables, cu_q) = t._setup(seed, dcp)
    tab = np.asarray(tables).reshape(t.MAX_SEQS, -1).copy()
    n, logical = 3, tab.shape[1]
    tab[:n] = np.arange(1, 1 + n * logical).reshape(n, logical)
    tab[1] = tab[1][::-1]  # a descending run: per-page copies
    meta = (seq_lens, jnp.asarray(tab.reshape(-1)), cu_q)
    layer = t._layer(rng, num_tokens, dcp, g, "fp4")
    out = []
    for e in (base_env, env):
        for k in (ENV, K17, BQ):
            monkeypatch.delenv(k, raising=False)
        monkeypatch.setenv(OPT, "unpair+chunk16")
        for k, v in e.items():
            monkeypatch.setenv(k, v)
        jax.clear_caches()  # block_scores is jitted; the env is read at trace time
        out.append(t._full(layer, meta, dcp))
    (ref_caches, ref), (caches, cands) = out
    assert np.isfinite(np.asarray(ref)).any()
    np.testing.assert_array_equal(np.asarray(cands), np.asarray(ref))
    for r in range(dcp):
        for a, b in zip(caches[r], ref_caches[r]):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("dcp,g", [(2, 1), (4, 2)], ids=["dcp2", "dcp4"])
def test_copies_glue_bitwise(dcp, g, monkeypatch):
    """fb + fw + cr + r4 + pp vs off, 128-row tiles."""
    _run(monkeypatch, dcp, g, 70 + g, {BQ: "128"}, {BQ: "128", ENV: "fb+fw+cr+r4+pp"})


def test_sub_spread_skip_bitwise(monkeypatch):
    """K17 sub128 in 512-row tiles with sp + sk (+ fb, pp) vs 128-row tiles."""
    _run(
        monkeypatch, 4, 2, 80, {BQ: "128"},
        {BQ: "512", K17: "sub128", ENV: "sp+sk+fb+fw+pp"},
    )  # fmt: skip


def test_one_body_bitwise(monkeypatch):
    """ds + fb (one body per count) + pq vs off, 128-row tiles, DCP 4."""
    _run(monkeypatch, 4, 2, 90, {BQ: "128"}, {BQ: "128", ENV: "ds+fb+pq"})


def test_one_body_sub_bitwise(monkeypatch):
    """ds + fb + sk + pq with K17 sub128 in 512-row tiles vs 128-row tiles."""
    _run(
        monkeypatch, 4, 2, 91, {BQ: "128"},
        {BQ: "512", K17: "sub128", ENV: "ds+fb+sk+pq"},
    )  # fmt: skip
