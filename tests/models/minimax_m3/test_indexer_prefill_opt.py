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
"""TPU_MINIMAX_M3_INDEXER_PREFILL_OPT, interpret mode: the 4-bit MSA
indexer's large (prefill) class scored with unpaired pages or another chunk
of pages per dot gives the same candidates and caches bit for bit, at one KV
head per rank (DCP 2) and two (DCP 4, folded index heads); default off."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.models.minimax_m3 import test_msa_index_reuse as t
from vllm_torchtpu import envs
from vllm_torchtpu.models.minimax_m3.kernels import msa_indexer

ENV = "TPU_MINIMAX_M3_INDEXER_PREFILL_OPT"
BQ = "TPU_MINIMAX_M3_KV4_INDEXER_LARGE_BLOCK_Q"
K20 = "TPU_MINIMAX_M3_INDEXER_K20"


def test_parse(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    assert envs.TPU_MINIMAX_M3_INDEXER_PREFILL_OPT == ""
    assert msa_indexer.prefill_opt() == msa_indexer.PrefillOpt()
    monkeypatch.setenv(ENV, "unpair+chunk16")
    assert msa_indexer.prefill_opt() == msa_indexer.PrefillOpt(unpair=True, chunk=16)
    monkeypatch.setenv(ENV, "chunk16+tiles4")
    assert msa_indexer.prefill_opt() == msa_indexer.PrefillOpt(chunk=16, tiles=4)
    for bad in ("chunk3", "pair", "chunk128", "tiles3"):
        monkeypatch.setenv(ENV, bad)
        with pytest.raises(ValueError):
            msa_indexer.prefill_opt()


def test_default_tiles(monkeypatch):
    """`fp8_tiles_per_step`'s default: 4 tiles with K20 "ds", up to 4096 rows
    a step, else 2; an explicit tiles<N> overrides it."""
    cache = jax.ShapeDtypeStruct((64, 17, 4, 128), jnp.uint8)  # folded 4-bit

    def tiles(block_q, rows=32768):
        return msa_indexer.fp8_tiles_per_step(cache, block_q, True, rows)

    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setenv(K20, "ds+fb")
    assert (tiles(1024), tiles(2048), tiles(4096)) == (4, 2, 2)
    assert tiles(1024, rows=2048) == 2
    monkeypatch.setenv(K20, "fb")
    assert tiles(1024) == 2
    monkeypatch.setenv(ENV, "tiles4")
    assert tiles(2048) == 4


def test_chunk_override():
    assert msa_indexer._v3_chunk(64, 1024, 128) == 8
    assert msa_indexer._v3_chunk(64, 1024, 128, 16) == 16
    assert msa_indexer._v3_chunk(32, 1024, 128, 64) == 32


@pytest.mark.parametrize("dcp,g", [(2, 1), (4, 2)], ids=["dcp2", "dcp4"])
@pytest.mark.parametrize("opt", ["unpair", "chunk4", "unpair,chunk16"])
def test_candidates_bitwise(dcp, g, opt, monkeypatch):
    """A 300-token chunk in 128-row large tiles (the served path above 64
    rows), 32 pages per step: same candidates and caches."""
    monkeypatch.setattr(t, "Q_LENS", [300, 1, 3])
    monkeypatch.setattr(t, "CTX_LENS", [1300, 40, 300])
    rng, num_tokens, meta = t._setup(40 + g, dcp)
    layer = t._layer(rng, num_tokens, dcp, g, "fp4")
    monkeypatch.setenv(BQ, "128")
    monkeypatch.delenv(ENV, raising=False)
    ref_caches, ref = t._full(layer, meta, dcp)
    monkeypatch.setenv(ENV, opt)
    caches, cands = t._full(layer, meta, dcp)
    assert np.isfinite(np.asarray(ref)).any()
    np.testing.assert_array_equal(np.asarray(cands), np.asarray(ref))
    for r in range(dcp):
        for a, b in zip(caches[r], ref_caches[r]):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_split_query_maxima():
    """fp8 queries split into hi + lo against exact 4-bit keys, token scales
    after the dot in packed bf16: each page's maxima of its own scaled
    scores, to the split query's error (2e-3) plus three bf16 roundings
    (score, scale, product: 3 x 2^-8), well under the error of one fp8 query
    (3 mantissa bits)."""
    rng = np.random.default_rng(0)
    pages, S, D, bq = 8, 128, 128, 64
    keys = rng.integers(-8, 8, (pages, S, D)).astype(np.float32)
    q = rng.standard_normal((bq, D)).astype(np.float32) * 64
    scales = rng.uniform(0.05, 0.2, (S, pages)).astype(np.float32)
    got = msa_indexer._chunk_maxima_split(
        msa_indexer._split_query(jnp.asarray(q)),
        lambda j: jnp.asarray(keys[j]).astype(jnp.float8_e4m3fn),
        pages,
        jnp.asarray(scales),
    )
    want = (np.einsum("psd,qd->psq", keys, q) * scales.T[:, :, None]).max(axis=1)
    err = np.abs(np.asarray(got) - want).max() / np.abs(want).max()
    assert err < 2e-3 + 3 * 2.0**-8, err


@pytest.mark.parametrize("dcp,g", [(2, 1), (4, 2)], ids=["dcp2", "dcp4"])
def test_fp8_queries_k20_bitwise(dcp, g, monkeypatch):
    """TPU_MINIMAX_M3_INDEXER_V2=1 (split fp8 queries): the large class takes
    the K20 levers; same candidates and caches with K20 on and off."""
    monkeypatch.setattr(t, "Q_LENS", [300, 1, 3])
    monkeypatch.setattr(t, "CTX_LENS", [1300, 40, 300])
    rng, num_tokens, meta = t._setup(50 + g, dcp)
    layer = t._layer(rng, num_tokens, dcp, g, "fp4")
    monkeypatch.setenv(BQ, "128")
    monkeypatch.setenv(msa_indexer.INDEXER_V2_ENV, "1")
    monkeypatch.setenv(ENV, "unpair+chunk16")
    monkeypatch.delenv(K20, raising=False)
    ref_caches, ref = t._full(layer, meta, dcp)
    monkeypatch.setenv(K20, "ds+fb")
    caches, cands = t._full(layer, meta, dcp)
    assert np.isfinite(np.asarray(ref)).any()
    np.testing.assert_array_equal(np.asarray(cands), np.asarray(ref))
    for r in range(dcp):
        for a, b in zip(caches[r], ref_caches[r]):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("dcp,g", [(2, 1), (4, 2)], ids=["dcp2", "dcp4"])
@pytest.mark.parametrize("tiles", ["tiles2", "tiles4"])
def test_fp8_queries_tiles_bitwise(dcp, g, tiles, monkeypatch):
    """Split fp8 queries: several large tiles of a request per grid step
    (`_kernel_v3_tiles`; 5 tiles of 128 rows, so a step's last tiles lie
    past the request and its last query copy is clamped to the step's last
    rows) give the same candidates and caches as one tile per step. 608
    tokens: the multi-tile kernel needs whole packed bf16 row tiles."""
    monkeypatch.setattr(t, "Q_LENS", [600, 1, 4])
    monkeypatch.setattr(t, "PAGES", 64)
    monkeypatch.setattr(t, "CTX_LENS", [1300, 40, 300])
    rng, num_tokens, meta = t._setup(60 + g, dcp)
    layer = t._layer(rng, num_tokens, dcp, g, "fp4")
    monkeypatch.setenv(BQ, "128")
    monkeypatch.setenv(msa_indexer.INDEXER_V2_ENV, "1")
    monkeypatch.setenv(K20, "ds+fb")
    monkeypatch.setenv(ENV, "unpair+chunk16+tiles1")
    ref_caches, ref = t._full(layer, meta, dcp)
    monkeypatch.setenv(ENV, f"unpair+chunk16+{tiles}")
    caches, cands = t._full(layer, meta, dcp)
    assert np.isfinite(np.asarray(ref)).any()
    np.testing.assert_array_equal(np.asarray(cands), np.asarray(ref))
    for r in range(dcp):
        for a, b in zip(caches[r], ref_caches[r]):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("dcp,g", [(2, 1), (4, 2)], ids=["dcp2", "dcp4"])
@pytest.mark.parametrize("tiles", ["tiles2", "tiles4"])
def test_fp8_queries_tiles_full_groups_bitwise(dcp, g, tiles, monkeypatch):
    """`test_fp8_queries_tiles_bitwise` over a context of 36 pages per rank:
    the request's last lead tile (5 tiles of 128 rows) has no follower and a
    full page group, which it scores with its own rows only."""
    monkeypatch.setattr(t, "Q_LENS", [600, 1, 4])
    monkeypatch.setattr(t, "PAGES", 128)
    monkeypatch.setattr(t, "CTX_LENS", [36 * t.PAGE * dcp - 600, 40, 300])
    rng, num_tokens, meta = t._setup(70 + g, dcp)
    layer = t._layer(rng, num_tokens, dcp, g, "fp4")
    monkeypatch.setenv(BQ, "128")
    monkeypatch.setenv(msa_indexer.INDEXER_V2_ENV, "1")
    monkeypatch.setenv(K20, "ds+fb")
    monkeypatch.setenv(ENV, "unpair+chunk16+tiles1")
    ref_caches, ref = t._full(layer, meta, dcp)
    monkeypatch.setenv(ENV, f"unpair+chunk16+{tiles}")
    caches, cands = t._full(layer, meta, dcp)
    assert np.isfinite(np.asarray(ref)).any()
    np.testing.assert_array_equal(np.asarray(cands), np.asarray(ref))
    for r in range(dcp):
        for a, b in zip(caches[r], ref_caches[r]):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("tiles", ["tiles2", "tiles4"])
def test_fp8_queries_tiles_table_runs_bitwise(tiles, monkeypatch):
    """`test_fp8_queries_tiles_bitwise` with a block table of 64 pages per
    request row (DCP 2): it fits whole table runs, so the multi-tile kernel
    copies only the runs its work items read (more work items than ring
    slots, so step 1 waits for runs too) where one tile per step
    scalar-prefetches the whole table."""
    dcp, g = 2, 1
    monkeypatch.setattr(t, "Q_LENS", [600, 1, 4])
    monkeypatch.setattr(t, "PAGES", 200)
    monkeypatch.setattr(t, "CTX_LENS", [64 * t.PAGE * dcp - 600, 40, 300])
    rng, num_tokens, meta = t._setup(80 + g, dcp)
    table = meta[1]
    pages_per_step = msa_indexer.DEFAULT_PAGES_PER_STEP
    pages_per_seq = table.shape[0] // t.MAX_SEQS
    assert msa_indexer.table_runs_fit(table, pages_per_seq, pages_per_step)
    assert pages_per_seq // pages_per_step * 2 > msa_indexer._RING_SLOTS
    layer = t._layer(rng, num_tokens, dcp, g, "fp4")
    monkeypatch.setenv(BQ, "128")
    monkeypatch.setenv(msa_indexer.INDEXER_V2_ENV, "1")
    monkeypatch.setenv(K20, "ds+fb")
    monkeypatch.setenv(ENV, "unpair+chunk16+tiles1")
    ref_caches, ref = t._full(layer, meta, dcp)
    monkeypatch.setenv(ENV, f"unpair+chunk16+{tiles}")
    caches, cands = t._full(layer, meta, dcp)
    assert np.isfinite(np.asarray(ref)).any()
    np.testing.assert_array_equal(np.asarray(cands), np.asarray(ref))
    for r in range(dcp):
        for a, b in zip(caches[r], ref_caches[r]):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
