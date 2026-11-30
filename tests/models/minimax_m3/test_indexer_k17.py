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
"""TPU_MINIMAX_M3_INDEXER_K17, interpret mode: the 4-bit MSA indexer's large
(prefill) class with unpaired pages, in 2N- or 4N-row tiles scored as N-row
sub-tiles ("sub<N>"), gives the same candidates and caches bit for bit as
N-row tiles, at DCP 2 and DCP 4 (folded index heads); default off."""

import jax
import numpy as np
import pytest

from tests.models.minimax_m3 import test_msa_index_reuse as t
from vllm_torchtpu import envs
from vllm_torchtpu.models.minimax_m3.kernels import msa_indexer

ENV = "TPU_MINIMAX_M3_INDEXER_K17"
OPT = "TPU_MINIMAX_M3_INDEXER_PREFILL_OPT"
BQ = "TPU_MINIMAX_M3_KV4_INDEXER_LARGE_BLOCK_Q"


def test_parse(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    assert envs.TPU_MINIMAX_M3_INDEXER_K17 == ""
    assert msa_indexer.k17_opt() == ()
    monkeypatch.setenv(ENV, "sub1024")
    assert msa_indexer.k17_opt() == ("sub1024",)
    assert msa_indexer._k17_sub_rows(msa_indexer.k17_opt()) == 1024
    for bad in ("sub100", "subx", "fast"):
        monkeypatch.setenv(ENV, bad)
        with pytest.raises(ValueError):
            msa_indexer.k17_opt()


@pytest.mark.parametrize("dcp,g", [(2, 1), (4, 2)], ids=["dcp2", "dcp4"])
@pytest.mark.parametrize("tile", [256, 512], ids=["x2", "x4"])
def test_sub_bitwise(dcp, g, tile, monkeypatch):
    """A 1100-token chunk beside two decode rows: 128-row tiles vs `tile`-row
    tiles scored as 128-row sub-tiles; same candidates and caches."""
    monkeypatch.setattr(t, "Q_LENS", [1100, 1, 3])
    monkeypatch.setattr(t, "CTX_LENS", [1300, 40, 300])
    rng, num_tokens, meta = t._setup(40 + g, dcp)
    layer = t._layer(rng, num_tokens, dcp, g, "fp4")
    monkeypatch.setenv(OPT, "unpair+chunk16")
    monkeypatch.setenv(BQ, "128")
    monkeypatch.delenv(ENV, raising=False)
    ref_caches, ref = t._full(layer, meta, dcp)
    monkeypatch.setenv(BQ, str(tile))
    monkeypatch.setenv(ENV, "sub128")
    jax.clear_caches()  # block_scores is jitted; the env is read at trace time
    caches, cands = t._full(layer, meta, dcp)
    assert np.isfinite(np.asarray(ref)).any()
    np.testing.assert_array_equal(np.asarray(cands), np.asarray(ref))
    for r in range(dcp):
        for a, b in zip(caches[r], ref_caches[r]):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("dcp,g", [(2, 1), (4, 2)], ids=["dcp2", "dcp4"])
def test_cn_bitwise(dcp, g, monkeypatch):
    """K17 "cn": the large class's candidates read by hand at the row block's
    scan width; same candidates and caches."""
    monkeypatch.setattr(t, "Q_LENS", [1100, 1, 3])
    monkeypatch.setattr(t, "CTX_LENS", [1300, 40, 300])
    rng, num_tokens, meta = t._setup(50 + g, dcp)
    layer = t._layer(rng, num_tokens, dcp, g, "fp4")
    monkeypatch.setenv(OPT, "unpair+chunk16")
    monkeypatch.setenv(BQ, "256")
    monkeypatch.delenv(ENV, raising=False)
    ref_caches, ref = t._full(layer, meta, dcp)
    monkeypatch.setenv(ENV, "cn")
    jax.clear_caches()
    caches, cands = t._full(layer, meta, dcp)
    np.testing.assert_array_equal(np.asarray(cands), np.asarray(ref))
    for r in range(dcp):
        for a, b in zip(caches[r], ref_caches[r]):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("dcp,g", [(2, 1), (4, 2)], ids=["dcp2", "dcp4"])
def test_pk_sub_bitwise(dcp, g, monkeypatch):
    """K17 "pk" (per-class picks gather) with "sub128" in 512-row tiles vs the
    served 128-row tiles: same candidates."""
    monkeypatch.setattr(t, "Q_LENS", [1100, 1, 3])
    monkeypatch.setattr(t, "CTX_LENS", [1300, 40, 300])
    rng, num_tokens, meta = t._setup(60 + g, dcp)
    layer = t._layer(rng, num_tokens, dcp, g, "fp4")
    monkeypatch.setenv(OPT, "unpair+chunk16")
    monkeypatch.setenv(BQ, "128")
    monkeypatch.delenv(ENV, raising=False)
    _, ref = t._full(layer, meta, dcp)
    monkeypatch.setenv(BQ, "512")
    monkeypatch.setenv(ENV, "sub128+pk")
    jax.clear_caches()
    _, cands = t._full(layer, meta, dcp)
    np.testing.assert_array_equal(np.asarray(cands), np.asarray(ref))
