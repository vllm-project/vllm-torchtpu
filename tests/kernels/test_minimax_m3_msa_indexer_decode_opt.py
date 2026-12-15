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
"""TPU_MINIMAX_M3_INDEXER_DECODE_OPT items noclamp / full / counts / tail<N> /
defer / lanes / ds / spread / pages<N> / even / oneclass / vout / half / unpair /
pp<N> / pmin<N> / nb / cs<counts>: the decode
(token-major, transposed) block_scores tiles give the same bits as the default
kernel on a folded 4-bit index cache (Pallas interpret mode)."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa, msa_fp4, msa_indexer

S, D = 128, 128


def _case(seed, ctx, max_num_seqs, pages_per_seq, q_lens=None):
    rng = np.random.default_rng(seed)
    num = len(ctx)
    pool = max_num_seqs * pages_per_seq + 8
    bt = rng.permutation(pool)[: max_num_seqs * pages_per_seq].astype(np.int32)
    seq_lens = np.zeros(max_num_seqs, np.int32)
    seq_lens[:num] = ctx
    cu = np.zeros(max_num_seqs + 1, np.int32)
    q_lens = [8] * num if q_lens is None else q_lens
    cu[1 : num + 1] = np.cumsum(q_lens)
    cu[num + 1 :] = cu[num]
    key = jax.random.PRNGKey(seed)
    nib = jax.random.randint(key, (pool, S, D), 0, 16, jnp.int32).astype(jnp.uint8)
    scl = jax.random.uniform(
        jax.random.fold_in(key, 1), (pool, D), jnp.float32, 0.01, 0.03
    )
    cache = msa_fp4.pack_rows(nib, scl)
    q = jax.random.normal(jax.random.fold_in(key, 2), (int(cu[num]), 1, D), jnp.float32)
    args = (
        q.astype(jnp.bfloat16),
        cache,
        jnp.asarray(seq_lens),
        jnp.asarray(bt),
        jnp.asarray(cu),
        jnp.asarray(num, jnp.int32),
    )
    return args, cu


def _run(monkeypatch, spec, args, lower=False):
    monkeypatch.setenv("TPU_MINIMAX_M3_INDEXER_DECODE_OPT", spec)
    jax.clear_caches()
    opts = msa.block_score_options(1)
    f = jax.jit(
        functools.partial(
            msa_indexer.block_scores.__wrapped__, interpret=True, fp8_q=False, **opts
        )
    )
    if lower:
        return f.lower(*args).as_text()
    return np.asarray(f(*args), np.float32)


def _valid(out, cu, ctx):
    return [out[cu[i] : cu[i + 1], 0, : -(-int(c) // S)] for i, c in enumerate(ctx)]


# Requests: 1 to 4 page groups of 128 pages, last groups with 1..4 live
# chunks of 32 pages; pages_per_seq not a multiple of 128 (the clamp case).
CTX = [128 * 300 + 5, 128 * 150, 128 * 33 + 1, 128 * 130, 128 * 470 + 77]


@pytest.mark.parametrize(
    "spec",
    [
        "noclamp",
        "noclamp,full",
        "noclamp,full,counts",
        "full,counts,tail16",
        "noclamp,tail8",
        "noclamp,defer",
        "defer,counts",
        "noclamp,lanes",
        "noclamp,lanes,defer",
        "noclamp,lanes,full",
        "lanes,defer,counts",
        "noclamp,lanes,unpair",
        "noclamp,lanes,unpair,ds,pp3,counts",
        "noclamp,defer,lanes,ds,spread,nb",
        "noclamp,defer,lanes,ds,spread,pages256,unpair,pp3,pmin384,oneclass,vout,nb,cs34568",
        "noclamp,lanes,ds,spread,unpair,pp3,nb",
    ],
)
def test_decode_opt_same_bits(monkeypatch, spec):
    args, cu = _case(3, CTX, 6, 471)
    base = _valid(_run(monkeypatch, "", args), cu, CTX)
    got = _valid(_run(monkeypatch, spec, args), cu, CTX)
    for b, g in zip(base, got):
        assert np.isfinite(b).all()
        np.testing.assert_array_equal(g, b)
    # The item reaches the kernel: its lowering differs from the default's.
    assert _run(monkeypatch, spec, args, lower=True) != _run(
        monkeypatch, "", args, lower=True
    )


@pytest.mark.parametrize(
    "spec",
    [
        "noclamp,defer,lanes,ds",
        "noclamp,defer,lanes,spread",
        "noclamp,defer,lanes,pages256",
        "noclamp,defer,lanes,ds,spread,pages256",
        "noclamp,defer,lanes,ds,spread,pages512,counts",
        "noclamp,lanes,ds,spread,pages256",
        "noclamp,defer,lanes,ds,spread,pages256,even",
        "noclamp,defer,lanes,ds,spread,pages256,even,oneclass",
        "noclamp,defer,lanes,ds,spread,pages256,even,vout",
        "noclamp,defer,lanes,ds,spread,pages256,even,half",
        "noclamp,lanes,ds,spread,pages256,even,oneclass,half",
        "noclamp,defer,lanes,ds,spread,pages256,even,oneclass,vout,half",
        "noclamp,defer,lanes,ds,pp3",
        "noclamp,defer,lanes,ds,pages256,even,pp3",
        "noclamp,defer,lanes,ds,spread,pages256,even,oneclass,vout,nb",
        "noclamp,defer,lanes,ds,spread,pages256,even,nball",
        "noclamp,lanes,ds,spread,pages512,counts,nb",
        "noclamp,defer,lanes,ds,spread,pages256,oneclass,vout,nb,cs34568",
        # Composes with `even` and `half` (nb's bodies replace half's).
        "noclamp,defer,lanes,ds,spread,pages256,even,half,oneclass,vout,nb,cs34568",
    ],
)
def test_decode_opt_wide_groups_same_bits(monkeypatch, spec):
    # Rows of 512 pages: 256- and 512-page groups divide them.
    args, cu = _case(4, CTX, 6, 512)
    base = _valid(_run(monkeypatch, "", args), cu, CTX)
    got = _valid(_run(monkeypatch, spec, args), cu, CTX)
    for b, g in zip(base, got):
        assert np.isfinite(b).all()
        np.testing.assert_array_equal(g, b)
    assert _run(monkeypatch, spec, args, lower=True) != _run(
        monkeypatch, "noclamp,defer,lanes", args, lower=True
    )


# Requests of at most half a 256-page group (DCP 8 decode contexts, 2-4 live
# chunks: nb's bodies for an ahead group of at most half), and one of 200
# pages (the bodies for a larger ahead group, a 5-6 chunk body).
SMALL_CTX = [128 * 90 + 3, 128 * 100, 128 * 33 + 1, 128 * 120, 128 * 128, 128 * 64]


@pytest.mark.parametrize(
    "ctx", [SMALL_CTX, SMALL_CTX[:5], SMALL_CTX[:3] + [128 * 200] + SMALL_CTX[3:]]
)
def test_decode_opt_small_groups_same_bits(monkeypatch, ctx):
    args, cu = _case(6, ctx, 8, 512)
    spec = "noclamp,defer,lanes,ds,spread,pages256,oneclass,vout,nb,cs34568"
    base = _valid(_run(monkeypatch, "", args), cu, ctx)
    got = _valid(_run(monkeypatch, spec, args), cu, ctx)
    for b, g in zip(base, got):
        assert np.isfinite(b).all()
        np.testing.assert_array_equal(g, b)


def test_decode_opt_oneclass_long_request_same_bits(monkeypatch):
    # A 40-row request on a decode-sized step: the large class by default,
    # several decode tiles with "oneclass" (unrounded queries in both).
    q_lens = [8, 40, 8, 8, 8]
    args, cu = _case(5, CTX, 6, 512, q_lens)
    assert not msa_indexer.is_prefill_step(int(cu[-1]), 6)
    spec = "noclamp,defer,lanes,ds,spread,pages256,even"
    base = _valid(_run(monkeypatch, spec, args), cu, CTX)
    got = _valid(_run(monkeypatch, spec + ",oneclass", args), cu, CTX)
    for b, g in zip(base, got):
        assert np.isfinite(b).all()
        np.testing.assert_array_equal(g, b)


# Requests whose next group's live pages fit in half a 256-page group, or not,
# after bodies of every chunk count: the half bodies' issue choice and the
# step-0 half issue (1 to 9 live chunks of 32 pages a group, groups ahead
# that are empty, half full and full).
HALF_CTX = [128 * 40, 128 * 256 + 3, 128 * 100, 128 * 300, 128 * 129, 128 * 1]


def test_decode_opt_half_same_bits(monkeypatch):
    spec = "noclamp,defer,lanes,ds,spread,pages256,even,oneclass,vout"
    args, cu = _case(6, HALF_CTX, 6, 512)
    base = _valid(_run(monkeypatch, spec, args), cu, HALF_CTX)
    got = _valid(_run(monkeypatch, spec + ",half", args), cu, HALF_CTX)
    for b, g in zip(base, got):
        assert np.isfinite(b).all()
        np.testing.assert_array_equal(g, b)
    assert _run(monkeypatch, spec + ",half", args, lower=True) != _run(
        monkeypatch, spec, args, lower=True
    )


def test_decode_opt_pages_keep_score_width(monkeypatch):
    # 471-page rows: no 256-page grid, the default groups stay.
    args, _ = _case(3, CTX, 6, 471)
    plain = _run(monkeypatch, "noclamp,defer,lanes", args, lower=True)
    assert _run(monkeypatch, "noclamp,defer,lanes,pages256", args, lower=True) == plain


def test_decode_opt_pages_min_rows(monkeypatch):
    """``pmin<N>``: calls of fewer than N query rows (here 40) keep the
    default groups; from N rows ``pages`` applies."""
    args, cu = _case(4, CTX, 6, 512)
    plain = _run(monkeypatch, "noclamp,defer,lanes", args, lower=True)
    wide = _run(monkeypatch, "noclamp,defer,lanes,pages256", args, lower=True)
    assert wide != plain
    pmin41 = _run(monkeypatch, "noclamp,defer,lanes,pages256,pmin41", args, lower=True)
    assert pmin41 == plain
    pmin40 = _run(monkeypatch, "noclamp,defer,lanes,pages256,pmin40", args, lower=True)
    assert pmin40 == wide


def test_decode_opt_parse(monkeypatch):
    monkeypatch.setenv(
        "TPU_MINIMAX_M3_INDEXER_DECODE_OPT", "noclamp,full,counts,tail16"
    )
    o = msa_indexer.decode_opt()
    assert (o.noclamp, o.full, o.every_count, o.tail) == (True, True, True, 16)
    monkeypatch.setenv("TPU_MINIMAX_M3_INDEXER_DECODE_OPT", "ds+spread+pages256+even")
    o = msa_indexer.decode_opt()
    assert (o.dyn_slot, o.spread, o.pages, o.even_counts) == (True, True, 256, True)
    assert not o.half
    monkeypatch.setenv("TPU_MINIMAX_M3_INDEXER_DECODE_OPT", "pages256+half")
    assert msa_indexer.decode_opt().half
    monkeypatch.setenv(
        "TPU_MINIMAX_M3_INDEXER_DECODE_OPT", "pages256+pmin384+pp3+unpair"
    )
    o = msa_indexer.decode_opt()
    assert (o.pages, o.pages_min_rows, o.per_pair, o.unpair) == (256, 384, 3, True)
    monkeypatch.setenv("TPU_MINIMAX_M3_INDEXER_DECODE_OPT", "ds+nb")
    assert msa_indexer.decode_opt().next_bodies == 1
    monkeypatch.setenv("TPU_MINIMAX_M3_INDEXER_DECODE_OPT", "ds+nball")
    assert msa_indexer.decode_opt().next_bodies == 2
    monkeypatch.setenv("TPU_MINIMAX_M3_INDEXER_DECODE_OPT", "ds+cs8543")
    assert msa_indexer.decode_opt().count_set == (3, 4, 5, 8)
    for bad in ("tail5", "pages192", "pp0", "pmin"):
        monkeypatch.setenv("TPU_MINIMAX_M3_INDEXER_DECODE_OPT", bad)
        with pytest.raises(ValueError):
            msa_indexer.decode_opt()
