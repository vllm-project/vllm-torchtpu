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
defer / lanes / ds / spread / pages<N> / even / oneclass / vout / half /
loop<N> / iloop / flat<N>: the decode (token-major, transposed) block_scores
tiles give the same bits as the default kernel on a folded 4-bit index cache
(Pallas interpret mode)."""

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
    q = jax.random.normal(
        jax.random.fold_in(key, 2), (int(cu[num]), 1, D), jnp.float32
    )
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


_SERVED = "noclamp,defer,lanes,ds,spread,pages256,even,oneclass,vout,half"


@pytest.mark.parametrize("ctx", [HALF_CTX, CTX])
def test_decode_opt_loop_same_bits(monkeypatch, ctx):
    # The chunk loop on a step of 48 score rows (6 requests x 8): every live
    # chunk count a group can have, groups ahead empty, half full and full.
    args, cu = _case(7, ctx, 6, 512)
    base = _valid(_run(monkeypatch, _SERVED, args), cu, ctx)
    got = _valid(_run(monkeypatch, _SERVED + ",loop64", args), cu, ctx)
    for b, g in zip(base, got):
        assert np.isfinite(b).all()
        np.testing.assert_array_equal(g, b)
    assert _run(monkeypatch, _SERVED + ",loop64", args, lower=True) != _run(
        monkeypatch, _SERVED, args, lower=True
    )


@pytest.mark.parametrize("extra", ["iloop", "iloop,loop64"])
def test_decode_opt_issue_loop_same_bits(monkeypatch, extra):
    # Copies outside scored chunks issued in loops up to the ahead group's
    # live pages, with and without the half bodies (moot with iloop).
    args, cu = _case(8, HALF_CTX, 6, 512)
    spec = _SERVED.replace(",half", "")
    base = _valid(_run(monkeypatch, _SERVED, args), cu, HALF_CTX)
    for s in (_SERVED, spec):
        got = _valid(_run(monkeypatch, s + "," + extra, args), cu, HALF_CTX)
        for b, g in zip(base, got):
            np.testing.assert_array_equal(g, b)
    assert _run(monkeypatch, spec + "," + extra, args, lower=True) != _run(
        monkeypatch, spec, args, lower=True
    )


def test_decode_opt_loop_rows_bound(monkeypatch):
    # A step of more score rows than the bound keeps the count bodies, and
    # so does a step without `spread` (the loop's chunks issue their own
    # shares of the ahead group).
    args, _ = _case(7, HALF_CTX, 6, 512)
    assert _run(monkeypatch, _SERVED + ",loop40", args, lower=True) == _run(
        monkeypatch, _SERVED, args, lower=True
    )
    spec = _SERVED.replace(",spread", "")
    assert _run(monkeypatch, spec + ",loop64", args, lower=True) == _run(
        monkeypatch, spec, args, lower=True
    )


FLAT_BASE = _SERVED


@pytest.mark.parametrize("flat", ["flat8", "flat4", "flat16"])
@pytest.mark.parametrize(
    "ctx",
    [
        CTX,  # requests of 1 and 2 page groups, live chunks of 1..32 pages
        HALF_CTX,  # 1-page and exactly-256-page requests
        [128 * 31 + 3],  # one request: the last step repeats its last chunk
    ],
)
def test_decode_opt_flat_same_bits(monkeypatch, flat, ctx):
    # The decode tiles as one chunk stream: the same bits page for page.
    args, cu = _case(7, ctx, 6, 512)
    base = _valid(_run(monkeypatch, FLAT_BASE, args), cu, ctx)
    got = _valid(_run(monkeypatch, FLAT_BASE + "," + flat, args), cu, ctx)
    for b, g in zip(base, got):
        assert np.isfinite(b).all()
        np.testing.assert_array_equal(g, b)
    assert _run(monkeypatch, FLAT_BASE + "," + flat, args, lower=True) != _run(
        monkeypatch, FLAT_BASE, args, lower=True
    )


def test_decode_opt_flat_min_rows(monkeypatch):
    # Classes of fewer query rows than flatmin<N> keep the per-request kernel.
    args, _ = _case(7, HALF_CTX, 6, 512)
    plain = _run(monkeypatch, FLAT_BASE, args, lower=True)
    rows = int(args[0].shape[0])
    for min_rows, same in ((rows + 1, True), (rows, False)):
        spec = f"{FLAT_BASE},flat8,flatmin{min_rows}"
        assert (_run(monkeypatch, spec, args, lower=True) == plain) == same


def test_decode_opt_loop_yields_to_flat(monkeypatch):
    # A class both loop<N> and flat<N> apply to takes the flat stream; below
    # flatmin<N> it keeps the chunk loop.
    args, _ = _case(7, HALF_CTX, 6, 512)
    rows = int(args[0].shape[0])
    loop = _run(monkeypatch, f"{FLAT_BASE},loop64", args, lower=True)
    flat = _run(monkeypatch, f"{FLAT_BASE},flat8,flatmin{rows}", args, lower=True)
    both = f"{FLAT_BASE},loop64,flat8,flatmin"
    assert _run(monkeypatch, f"{both}{rows}", args, lower=True) == flat
    assert _run(monkeypatch, f"{both}{rows + 1}", args, lower=True) == loop


def test_decode_opt_flat4_max_rows(monkeypatch):
    # Classes of at most flat4max<N> query rows walk 4 chunks per step under
    # flat8: the flat4 program and its bits; larger classes keep flat8's.
    args, cu = _case(7, CTX, 6, 512)
    rows = int(args[0].shape[0])
    base = _valid(_run(monkeypatch, FLAT_BASE, args), cu, CTX)
    spec = f"{FLAT_BASE},flat8,flat4max{rows}"
    got = _valid(_run(monkeypatch, spec, args), cu, CTX)
    for b, g in zip(base, got):
        np.testing.assert_array_equal(g, b)
    flat4 = _run(monkeypatch, f"{FLAT_BASE},flat4", args, lower=True)
    flat8 = _run(monkeypatch, f"{FLAT_BASE},flat8", args, lower=True)
    assert _run(monkeypatch, spec, args, lower=True) == flat4
    below = f"{FLAT_BASE},flat8,flat4max{rows - 1}"
    assert _run(monkeypatch, below, args, lower=True) == flat8


def test_decode_opt_flat16_min_rows(monkeypatch):
    # Classes of at least flat16min<N> query rows walk 16 chunks per step
    # under flat8: the flat16 program; smaller classes keep flat8's.
    args, _ = _case(7, CTX, 6, 512)
    rows = int(args[0].shape[0])
    flat16 = _run(monkeypatch, f"{FLAT_BASE},flat16", args, lower=True)
    flat8 = _run(monkeypatch, f"{FLAT_BASE},flat8", args, lower=True)
    spec = f"{FLAT_BASE},flat8,flat16min{rows}"
    assert _run(monkeypatch, spec, args, lower=True) == flat16
    above = f"{FLAT_BASE},flat8,flat16min{rows + 1}"
    assert _run(monkeypatch, above, args, lower=True) == flat8


def test_decode_opt_pages_keep_score_width(monkeypatch):
    # 471-page rows: no 256-page grid, the default groups stay.
    args, _ = _case(3, CTX, 6, 471)
    plain = _run(monkeypatch, "noclamp,defer,lanes", args, lower=True)
    assert _run(monkeypatch, "noclamp,defer,lanes,pages256", args, lower=True) == plain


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
    assert msa_indexer.decode_opt().loop_rows == 0
    monkeypatch.setenv("TPU_MINIMAX_M3_INDEXER_DECODE_OPT", "pages256+loop64")
    assert msa_indexer.decode_opt().loop_rows == 64
    monkeypatch.setenv("TPU_MINIMAX_M3_INDEXER_DECODE_OPT", "iloop")
    assert msa_indexer.decode_opt().issue_loop
    monkeypatch.setenv("TPU_MINIMAX_M3_INDEXER_DECODE_OPT", "flat8+flatmin256")
    o = msa_indexer.decode_opt()
    assert (o.flat, o.flat_min_rows) == (8, 256)
    monkeypatch.setenv("TPU_MINIMAX_M3_INDEXER_DECODE_OPT", "flat8+flat4max64")
    o = msa_indexer.decode_opt()
    assert (o.flat, o.flat4_max_rows) == (8, 64)
    monkeypatch.setenv("TPU_MINIMAX_M3_INDEXER_DECODE_OPT", "flat16+flatmin512")
    assert msa_indexer.decode_opt().flat == 16
    monkeypatch.setenv("TPU_MINIMAX_M3_INDEXER_DECODE_OPT", "flat8+flat16min512")
    o = msa_indexer.decode_opt()
    assert (o.flat, o.flat16_min_rows) == (8, 512)
    for bad in ("tail5", "pages192", "loop0", "loop", "flat6"):
        monkeypatch.setenv("TPU_MINIMAX_M3_INDEXER_DECODE_OPT", bad)
        with pytest.raises(ValueError):
            msa_indexer.decode_opt()
