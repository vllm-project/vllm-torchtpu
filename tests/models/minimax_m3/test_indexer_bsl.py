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
"""TPU_MINIMAX_M3_INDEXER_BSL, interpret mode: the 4-bit MSA indexer's large
(prefill) class with super-tiles ("st<N>": a page group fetched once per run
of up to N tiles, scored per tile, copied to each tile's columns) gives the
same candidates and caches bit for bit as without; default off."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.models.minimax_m3 import test_msa_index_reuse as t
from vllm_torchtpu import envs
from vllm_torchtpu.models.minimax_m3.kernels import msa_indexer

ENV = "TPU_MINIMAX_M3_INDEXER_BSL"
K20 = "TPU_MINIMAX_M3_INDEXER_K20"
OPT = "TPU_MINIMAX_M3_INDEXER_PREFILL_OPT"
BQ = "TPU_MINIMAX_M3_KV4_INDEXER_LARGE_BLOCK_Q"


def test_parse(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    assert envs.TPU_MINIMAX_M3_INDEXER_BSL == ""
    assert msa_indexer.bsl_opt() == msa_indexer.BslOpt()
    monkeypatch.setenv(ENV, "st4")
    assert msa_indexer.bsl_opt() == msa_indexer.BslOpt(4, ())
    monkeypatch.setenv(ENV, "st8+probe_nowait")
    assert msa_indexer.bsl_opt() == msa_indexer.BslOpt(8, ("probe_nowait",))
    for bad in ("st1", "st9", "st", "probe_nowait", "x"):
        monkeypatch.setenv(ENV, bad)
        with pytest.raises(ValueError):
            msa_indexer.bsl_opt()


def _run(monkeypatch, dcp, g, seed, base_env, env):
    """Candidates and caches of a 1100-token chunk beside two decode rows
    (4-page groups; ascending and descending page runs) under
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
        for k in (ENV, BQ, K20):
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


@pytest.mark.parametrize(
    "dcp,g,st", [(2, 1, "st4"), (4, 2, "st3")], ids=["dcp2-st4", "dcp4-st3"]
)
def test_super_tiles_bitwise(dcp, g, st, monkeypatch):
    """Super-tiles (with the served ds+fb) vs served, 128-row tiles: runs of
    st tiles with a partial last run, beside the small (decode) class."""
    served = {BQ: "128", K20: "ds+fb"}
    _run(monkeypatch, dcp, g, 70 + g, served, {**served, ENV: st})


def test_super_tiles_reached(monkeypatch):
    """The super-tile path runs (a probe that drops its output copies changes
    the candidates), so the bitwise tests above exercise it."""
    served = {BQ: "128", K20: "ds+fb"}
    with pytest.raises(AssertionError):
        _run(monkeypatch, 2, 1, 72, served, {**served, ENV: "st4+probe_noout"})
