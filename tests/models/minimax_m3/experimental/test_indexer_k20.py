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
(prefill) class with one body for all ring slots ("ds") and unpredicated
copies of full ahead groups ("fb") gives the same candidates and caches bit
for bit as without them; default off."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.models.minimax_m3.experimental import test_msa_index_reuse as t
from vllm_torchtpu.models.minimax_m3.experimental import envs, settings
from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_indexer

ENV = "TPU_MINIMAX_M3_INDEXER_K20"
OPT = "TPU_MINIMAX_M3_INDEXER_PREFILL_OPT"
BQ = "TPU_MINIMAX_M3_KV4_INDEXER_LARGE_BLOCK_Q"


def test_parse(monkeypatch):
    monkeypatch.delitem(settings.ACTIVE, ENV, raising=False)
    assert envs.TPU_MINIMAX_M3_INDEXER_K20 == ""
    assert msa_indexer.k20_opt() == ()
    monkeypatch.setitem(settings.ACTIVE, ENV, "ds+fb")
    assert msa_indexer.k20_opt() == ("ds", "fb")
    for bad in ("r4", "pp", "fast"):
        monkeypatch.setitem(settings.ACTIVE, ENV, bad)
        with pytest.raises(ValueError):
            msa_indexer.k20_opt()


def _run(monkeypatch, dcp, g, seed, base_env, env):
    """Candidates and caches of a 1100-token chunk beside two decode rows
    (4-page groups; ascending and descending page runs) under
    `base_env`, then under `env`."""
    monkeypatch.setattr(t, "Q_LENS", [1100, 1, 3])
    monkeypatch.setattr(t, "CTX_LENS", [900, 40, 300])
    monkeypatch.setattr(t, "PAGES", 128)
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
        for k in (ENV, BQ):
            monkeypatch.delitem(settings.ACTIVE, k, raising=False)
        monkeypatch.setitem(settings.ACTIVE, OPT, "unpair+chunk16")
        for k, v in e.items():
            monkeypatch.setitem(settings.ACTIVE, k, v)
        jax.clear_caches()  # block_scores is jitted; the env is read at trace time
        out.append(t._full(layer, meta, dcp))
    (ref_caches, ref), (caches, cands) = out
    assert np.isfinite(np.asarray(ref)).any()
    np.testing.assert_array_equal(np.asarray(cands), np.asarray(ref))
    for r in range(dcp):
        for a, b in zip(caches[r], ref_caches[r]):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


# The bitwise runs take over the CPU job's 600 s per-test limit in interpret
# mode; they run on the TPU agent.
@pytest.mark.tpu_test
@pytest.mark.parametrize("dcp,g", [(2, 1), (4, 2)], ids=["dcp2", "dcp4"])
def test_one_body_full_bitwise(dcp, g, monkeypatch):
    """ds + fb vs off, 128-row tiles."""
    _run(monkeypatch, dcp, g, 90 + g, {BQ: "128"}, {BQ: "128", ENV: "ds+fb"})


@pytest.mark.tpu_test
def test_one_body_bitwise(monkeypatch):
    """ds alone vs off, 128-row tiles, DCP 4."""
    _run(monkeypatch, 4, 2, 95, {BQ: "128"}, {BQ: "128", ENV: "ds"})
