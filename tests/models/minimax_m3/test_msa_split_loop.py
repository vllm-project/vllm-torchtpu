# SPDX-License-Identifier: Apache-2.0
"""c32 split indexer, gridless (interpret mode, c32 decode env): `msa_dcp.split_candidates(loop=True)` gives the
served call's bits, and `msa_dcp.split_indexer_plan` (plan + the served static configuration) drives
`mkb.indexer_loop.block_scores_loop_call` to the served partial block scores.

One rank of the c32 layout: DCP 2 (rank 1), 4 lanes (part 1, so vdcp 8), one KV head per rank, all 4 index heads
folded (32-row transposed tiles, 256-page groups), 4-bit index pages with folded scales. T=32 has no large class;
T=64 traces the large/small conditional (every request has at most 32 tokens, so the small branch runs)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.experimental.mkb import indexer_loop
from vllm_torchtpu.models.minimax_m3.kernels import msa, msa_dcp, msa_fp4

PAGE, D, TOPK, HEADS = 128, 128, 16, 4
DCP, PARTS, RANK, PART, CACHE_HEADS = 2, 4, 1, 1, 1
SPLIT_WIDTH = 512  # pages per request of a part's table: two 256-page groups
# c32 C32_ENV (kernels/experimental/mkb/c32_attn.py), the items the split indexer reads.
C32_INDEXER_ENV = {
    "TPU_MINIMAX_M3_INDEXER_DECODE_OPT": "noclamp+defer+lanes+ds+spread+pages256+even",
    "TPU_MINIMAX_M3_INDEX_FOLD_OPT": "gather+compose+lookup+heads",
    "TPU_MINIMAX_M3_INDEXER_COL_LOOKUP": "1",
    "TPU_MINIMAX_M3_DECODE_GLUE_K25": "merge+fold",
    "TPU_MINIMAX_M3_DCP_CANDIDATES_SLOTS": "6",
}
# (contexts, query tokens per request, padding tokens). One context past 256 local pages of the part (two groups).
CASES = {
    32: ([300_000, 9_000, 700, 40_000], [8, 6, 8, 8], 2),
    64: ([5_000, 300_000, 130, 70_000, 9_000, 1_000, 22_000, 3_000], [8, 8, 5, 8, 8, 8, 8, 8], 3),
}


@pytest.fixture
def c32_env(monkeypatch):
    for k, v in C32_INDEXER_ENV.items():
        monkeypatch.setenv(k, v)
    jax.clear_caches()
    yield
    jax.clear_caches()


def _step(T, seed=0):
    ctx, q, pad = CASES[T]
    assert sum(q) + pad == T
    rng = np.random.default_rng(seed + T)
    reqs, max_seqs = len(ctx), len(ctx) + 1
    seq_lens = np.asarray(ctx) + np.asarray(q)
    logical = -(-seq_lens // (DCP * PAGE))  # this DCP rank's pages per request
    pps = SPLIT_WIDTH * PARTS
    assert logical.max() <= pps
    num_pages = 640
    tables = np.zeros((max_seqs, pps), np.int32)
    for j in range(reqs):
        tables[j, : logical[j]] = rng.integers(1, num_pages, logical[j])
    sl = np.zeros(max_seqs, np.int32)
    sl[:reqs] = seq_lens
    cu = np.full(max_seqs + 1, sum(q), np.int32)
    cu[0] = 0
    cu[1 : reqs + 1] = np.cumsum(q)
    dist = np.array([0, 0, reqs], np.int32)
    nib = rng.integers(0, 16, (num_pages, PAGE, D), np.uint8)
    scale = rng.uniform(0.05, 0.2, (num_pages, PAGE)).astype(np.float32)
    idx = msa_fp4.pack_rows(jnp.asarray(nib), jnp.asarray(scale))
    sc = jnp.asarray(rng.uniform(0.02, 0.1, (num_pages, msa_fp4.SCALE_ROWS, PAGE)), jnp.float32)
    iq = jnp.asarray(rng.standard_normal((T, HEADS, D)), jnp.bfloat16)
    meta = tuple(jnp.asarray(x) for x in (sl, tables.reshape(-1), cu, dist))
    return iq, idx, sc, meta, sum(q)


SPLIT_KW = dict(rank=RANK, part=PART, parts=PARTS, dcp=DCP, cache_heads=CACHE_HEADS)


@pytest.mark.parametrize("T", [32, 64])
def test_split_candidates_loop_bitwise(c32_env, T):
    iq, idx, sc, (sl, tb, cu, dist), _ = _step(T)
    run = jax.jit(
        lambda loop: msa_dcp.split_candidates(
            iq, idx, sl, tb, cu, dist, topk=TOPK, init_blocks=1, local_blocks=1, scale_cache=sc,
            interpret=True, loop=loop, **SPLIT_KW),
        static_argnums=0,
    )  # fmt: skip
    # The loop really replaces the small class's gridded call (the large class keeps its own at T=64).
    loop_jaxpr = str(jax.make_jaxpr(lambda: run(True))())
    served_jaxpr = str(jax.make_jaxpr(lambda: run(False))())
    assert "mkb_indexer_loop" in loop_jaxpr and "mkb_indexer_loop" not in served_jaxpr
    name = "minimax_m3_msa_block_scores"
    assert loop_jaxpr.count(name) < served_jaxpr.count(name) and (T > 32 or loop_jaxpr.count(name) == 0)
    want, got = np.asarray(run(False)), np.asarray(run(True))
    assert want.shape == (HEADS, T, 2 * TOPK)
    assert np.isfinite(want[:, :, :TOPK]).any()
    np.testing.assert_array_equal(got, want)


def _plan_and_served(T):
    iq, idx, sc, (sl, tb, cu, dist), _ = _step(T)
    sp = msa_dcp.split_indexer_plan(T, HEADS, idx, sl, tb, cu, dist, scale_cache=sc, **SPLIT_KW)
    riq = msa_fp4.rotate_queries(iq)
    served = msa.partial_block_scores(
        riq, idx, sp.lens, sp.tables, cu, dist[2], shards=1, interpret=True, scale_cache=sc,
        scale_row=msa_fp4.index_scale_row(CACHE_HEADS))  # fmt: skip
    folded, _ = msa.fold_index_heads(riq, sp.lens, cu)
    q_rows = jnp.pad(folded.astype(jnp.float32), ((0, sp.plan.q_pad), (0, 0)))
    return sp, q_rows, idx, served, np.asarray(cu)


@pytest.mark.parametrize("T", [32, 64])
def test_split_plan_drives_loop(c32_env, T):
    sp, q_rows, idx, served, cu = _plan_and_served(T)
    ip = sp.plan
    # The c32 small class: 32-row tiles (4 heads x 8 rows), 256-page groups, the served v3 options.
    assert (ip.block_q, ip.pages_per_step, ip.slots, ip.pages_per_seq) == (32, 256, 3, SPLIT_WIDTH)
    assert ip.max_tiles == indexer_loop.decode_max_tiles(HEADS * T, sp.lens.shape[0], 32)
    opts = ip.v3_kwargs()
    for name in ("transposed", "noclamp", "defer", "lane_maxima", "even_counts", "dyn_slot"):
        assert opts[name] is True, name
    assert opts["issue_chunks"] == 256 // 32 and opts["q_heads"] == 0
    assert sp.max_large == (0 if T == 32 else 1) and not bool(jnp.any(sp.is_large))
    scores = indexer_loop.block_scores_loop_call(
        ip.work, ip.tile_info, ip.seq_pages, ip.nwork, q_rows, idx, ip.table, max_tiles=ip.max_tiles,
        pages_per_seq=ip.pages_per_seq, block_q=ip.block_q, pages_per_step=ip.pages_per_step, slots=ip.slots,
        interpret=True, **opts)  # fmt: skip
    got = jnp.pad(scores[sp.col_rows], ((0, 0), (0, sp.width - scores.shape[1])))
    got = np.asarray(got).reshape(HEADS, T, -1)
    want = np.asarray(served)
    assert got.shape == want.shape
    # Each real token's live pages (the kernel writes no others).
    lens = np.asarray(sp.lens)
    live = 0
    for r in range(len(CASES[T][0])):
        pages = -(-int(lens[r]) // PAGE)
        g, w = got[:, cu[r] : cu[r + 1], :pages], want[:, cu[r] : cu[r + 1], :pages]
        assert np.isfinite(w).all()
        np.testing.assert_array_equal(g, w)
        live += w.size
    assert live > 0


# Flat walk (indexer_loop.block_scores_flat_*): per decode opt group width, chunks per loop step.
FLAT_CASES = [("pages256", 8), ("pages256", 6), ("pages128", 4), ("pages128", 2)]


@pytest.mark.parametrize("T", [32, 64])
@pytest.mark.parametrize("pages,chunks", FLAT_CASES)
def test_flat_walk_matches_loop_bitwise(c32_env, monkeypatch, T, pages, chunks):
    """The flat walk writes the loop body's scores on every real token's live pages, bit for bit (contexts with
    1- and 2-group requests, tail chunks of 1..32 live pages, and steps whose last slots run past the last chunk)."""
    monkeypatch.setenv("TPU_MINIMAX_M3_INDEXER_DECODE_OPT", C32_INDEXER_ENV["TPU_MINIMAX_M3_INDEXER_DECODE_OPT"]
                       .replace("pages256", pages))
    iq, idx, sc, (sl, tb, cu, dist), _ = _step(T)
    sp = msa_dcp.split_indexer_plan(T, HEADS, idx, sl, tb, cu, dist, scale_cache=sc, **SPLIT_KW)
    ip = sp.plan
    assert ip.pages_per_step == int(pages[5:])
    folded, _ = msa.fold_index_heads(msa_fp4.rotate_queries(iq), sp.lens, cu)
    q_rows = jnp.pad(folded.astype(jnp.float32), ((0, ip.q_pad), (0, 0)))
    common = dict(max_tiles=ip.max_tiles, pages_per_seq=ip.pages_per_seq, block_q=ip.block_q,
                  pages_per_step=ip.pages_per_step, slots=ip.slots, interpret=True)
    ops = (ip.work, ip.tile_info, ip.seq_pages, ip.nwork, q_rows, idx, ip.table)
    want = np.asarray(indexer_loop.block_scores_loop_call(*ops, **common, **ip.v3_kwargs()))
    got = np.asarray(indexer_loop.block_scores_flat_call(*ops, **common, chunks=chunks))
    cols = np.asarray(sp.col_rows).reshape(HEADS, T)
    lens, cu_ = np.asarray(sp.lens), np.asarray(cu)
    live = 0
    for r in range(len(CASES[T][0])):
        pages_r = -(-int(lens[r]) // PAGE)
        rows = cols[:, cu_[r] : cu_[r + 1]].reshape(-1)
        assert np.isfinite(want[rows, :pages_r]).all()
        np.testing.assert_array_equal(got[rows, :pages_r], want[rows, :pages_r])
        live += rows.size * pages_r
    assert live > 0


def test_ws_idx_flat_spec():
    """MKB_WS_IDX_FLAT parsing (ws_period.idx_flat_chunks): off, every bucket, per-bucket lists with K overrides."""
    from vllm_torchtpu.kernels.experimental.mkb import ws_period

    f = ws_period.idx_flat_chunks
    assert f("", 64, 256) == 0 and f("0", 64, 256) == 0
    assert f("1", 64, 256) == 8 and f("1", 32, 128) == 4
    assert f("32+48:6", 48, 128) == 6 and f("32+48:6", 32, 128) == 4 and f("32+48:6", 64, 256) == 0
    with pytest.raises(ValueError):
        f("64:1", 64, 256)
