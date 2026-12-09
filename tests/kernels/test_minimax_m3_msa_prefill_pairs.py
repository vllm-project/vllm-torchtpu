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
"""MiniMax M3 page-major MSA prefill attention (``TPU_MINIMAX_M3_MSA_PREFILL_PAIRS``).

The page-major kernel must give each token the softmax over exactly the slots
of its selected pages it may see (its local page up to its position), against
a float64 reference and against the tile kernel it replaces."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa_attention_lse as lse_mod
from vllm_torchtpu.models.minimax_m3.kernels import (
    msa_dcp,
    msa_dcp_heads,
    msa_fp4,
    msa_prefill_pairs,
)

S, D, HG, TOPK = 128, 128, 16, 16
PAGES = 40  # pages per sequence


def _inputs(num_heads, num_tokens, seed, pool=None):
    """One request whose last `num_tokens` positions are prefilled; each token
    selects its own (local) block and 15 earlier ones from a pool of `pool`
    blocks (all earlier blocks by default)."""
    rng = np.random.default_rng(seed)
    seq_len = PAGES * S
    pos = np.arange(seq_len - num_tokens, seq_len)
    sel = np.full((num_tokens, num_heads, TOPK), -1, np.int32)
    for h in range(num_heads):
        blocks = rng.choice(PAGES - 3, size=pool or PAGES - 3, replace=False)
        for i, p in enumerate(pos):
            own = p // S
            others = [b for b in blocks if b < own]
            pick = rng.choice(others, size=min(TOPK - 1, len(others)), replace=False)
            row = np.concatenate([[own], pick])
            # Some tokens select fewer blocks, some none at all.
            keep = TOPK - (i % 5) if i % 7 else 0
            sel[i, h, : min(keep, len(row))] = row[: min(keep, len(row))]
    q = rng.standard_normal((num_tokens, num_heads * HG, D)).astype(np.float32) * 0.5
    nib = rng.integers(0, 16, size=(PAGES, S, num_heads * 2 * D)).astype(np.uint8)
    sc = rng.uniform(0.01, 0.03, size=(PAGES, msa_fp4.scale_rows(num_heads), S))
    table = rng.permutation(PAGES).astype(np.int32)
    return dict(
        q=jnp.asarray(q, jnp.bfloat16),
        kv=msa_fp4.pack_rows(jnp.asarray(nib)),
        nib=nib,
        sc=jnp.asarray(sc, jnp.float32),
        sel=jnp.asarray(sel),
        seq_lens=jnp.asarray([seq_len], jnp.int32),
        block_tables=jnp.asarray(table[None]),
        cu_q_lens=jnp.asarray([0, num_tokens], jnp.int32),
        pos=pos,
        table=table,
    )


def _attend(x, q_head_major=False):
    q = x["q"].transpose(1, 0, 2) if q_head_major else x["q"]
    out, lse = msa_dcp.msa_attend_selected_dcp(
        q,
        x["kv"],
        x["sel"],
        x["seq_lens"],
        x["block_tables"],
        x["cu_q_lens"],
        sm_scale=D**-0.5,
        rank=0,
        dcp=1,
        scale_cache=x["sc"],
        q_head_major=q_head_major,
        interpret=True,
    )
    return np.asarray(out.astype(jnp.float32)), np.asarray(lse)


def _reference(x):
    """float64 ``(out [H, T, D], lse [H, T])`` of the bf16 queries."""
    q = np.asarray(x["q"].astype(jnp.float32), np.float64)
    nib = x["nib"].astype(np.int64)
    vals = np.where(nib >= 8, nib - 16, nib).astype(np.float64)
    sc = np.asarray(x["sc"], np.float64)
    sel = np.asarray(x["sel"])
    num_tokens, num_heads, _ = sel.shape
    out = np.zeros((num_heads * HG, num_tokens, D))
    lse = np.full((num_heads * HG, num_tokens), -np.inf)
    for t, p in enumerate(x["pos"]):
        for h in range(num_heads):
            blocks = sel[t, h][sel[t, h] >= 0]
            if blocks.size == 0:
                continue
            ks, vs = [], []
            for b in blocks:
                page = x["table"][b]
                seen = S if b != p // S else p % S + 1
                k = (
                    vals[page, :seen, h * 2 * D : h * 2 * D + D]
                    * sc[page, 2 * h, :seen, None]
                )
                v = vals[page, :seen, h * 2 * D + D : (h + 1) * 2 * D]
                ks.append(k)
                vs.append(v * sc[page, 2 * h + 1, :seen, None])
            k, v = np.concatenate(ks), np.concatenate(vs)
            for g in range(HG):
                s = k @ q[t, h * HG + g] * D**-0.5
                m = s.max()
                w = np.exp(s - m)
                out[h * HG + g, t] = w @ v / w.sum()
                lse[h * HG + g, t] = m + np.log(w.sum())
    return out, lse


@pytest.fixture
def prefill_config(monkeypatch):
    monkeypatch.setattr(msa_dcp, "_MIN_CANDIDATE_TOKENS", 64)
    monkeypatch.setattr(msa_dcp, "DCP_SMALL_BATCH_TOKENS", 64)
    monkeypatch.setattr(lse_mod, "PREFILL_PAGE_CACHE_SLOTS", 512)
    monkeypatch.setattr(lse_mod, "PREFILL_PAGES_PER_STEP", 32)
    monkeypatch.setattr(lse_mod, "PREFILL_BLOCK_Q", 16)
    monkeypatch.setattr(lse_mod, "PAGE_CACHE_TILE_PAGES", 64)
    monkeypatch.setattr(lse_mod, "MAX_FREE", True)
    monkeypatch.setattr(lse_mod, "MAX_FREE_BF16_QUERIES", True)
    monkeypatch.delenv(lse_mod.ADAPTIVE_ENV, raising=False)
    # Several grid steps (chunks) at test sizes.
    monkeypatch.setattr(msa_prefill_pairs, "CHUNK_TOKENS", 128)
    return monkeypatch


@pytest.mark.parametrize(
    "num_heads,num_tokens,q_head_major", [(1, 300, True), (2, 200, False)]
)
def test_pairs_match_reference_and_tile_kernel(
    prefill_config, num_heads, num_tokens, q_head_major
):
    x = _inputs(num_heads, num_tokens, seed=num_heads)
    jax.clear_caches()
    tile_out, tile_lse = _attend(x, q_head_major)
    prefill_config.setenv("TPU_MINIMAX_M3_MSA_PREFILL_PAIRS", "1")
    jax.clear_caches()
    out, lse = _attend(x, q_head_major)
    ref_out, ref_lse = _reference(x)
    seen = np.isfinite(ref_lse)
    assert not seen.all() and seen.any()
    np.testing.assert_array_equal(np.isfinite(lse), seen)
    np.testing.assert_array_equal(out[~seen], 0.0)
    np.testing.assert_allclose(lse[seen], ref_lse[seen], atol=2e-3)
    scale = np.abs(ref_out).max()
    np.testing.assert_allclose(out, ref_out, atol=1e-2 * scale)
    # No farther from the reference than the tile kernel.
    assert np.abs(out - ref_out).max() <= 2 * np.abs(tile_out - ref_out).max()
    np.testing.assert_allclose(lse[seen], tile_lse[seen], atol=2e-3)


def test_narrow_steps_keep_the_tiles(prefill_config):
    x = _inputs(1, 128, seed=4)
    jax.clear_caches()
    tile_out, tile_lse = _attend(x)
    # Fewer distinct pages per 16-token tile than the threshold: the tiles run.
    prefill_config.setenv("TPU_MINIMAX_M3_MSA_PREFILL_PAIRS", "1000")
    jax.clear_caches()
    out, lse = _attend(x)
    np.testing.assert_array_equal(out, tile_out)
    np.testing.assert_array_equal(lse, tile_lse)


@pytest.mark.parametrize("threshold", ["1", "1000"])
def test_head_parallel_pairs_or_tiles(prefill_config, threshold):
    """The head-parallel calls' dispatch: page-major past the threshold, the
    tile kernel it wraps (bit for bit) below it."""
    x = _inputs(1, 200, seed=5)
    keys = x["sel"][:, 0]
    attend = functools.partial(
        lse_mod.msa_sparse_attention_lse,
        sm_scale=D**-0.5,
        block_q=8,
        pages_per_step=64,
        page_cache_slots=512,
        head=0,
        scale_cache=x["sc"],
        k_scale_row=0,
        v_scale_row=1,
        head_major=True,
        interpret=True,
    )
    args = (
        x["q"],
        x["kv"],
        keys,
        jnp.asarray(x["pos"] // S, jnp.int32),
        jnp.asarray(x["pos"] % S + 1, jnp.int32),
        x["block_tables"][0],
    )
    prefill_config.setenv("TPU_MINIMAX_M3_MSA_PREFILL_PAIRS", threshold)
    jax.clear_caches()
    out, lse = msa_dcp_heads.pairs_or_tiles(
        attend, *args, sm_scale=D**-0.5, scale_cache=x["sc"], interpret=True
    )
    tile_out, tile_lse = attend(*args)
    out, tile_out = (np.asarray(o.astype(jnp.float32)) for o in (out, tile_out))
    if threshold == "1000":
        np.testing.assert_array_equal(out, tile_out)
        np.testing.assert_array_equal(np.asarray(lse), np.asarray(tile_lse))
        return
    ref_out, ref_lse = _reference(x)
    np.testing.assert_allclose(out, ref_out, atol=1e-2 * np.abs(ref_out).max())
    seen = np.isfinite(ref_lse)
    np.testing.assert_array_equal(np.isfinite(np.asarray(lse)), seen)
    np.testing.assert_allclose(np.asarray(lse)[seen], ref_lse[seen], atol=2e-3)


def test_pair_plan_orders_pages_and_local_pairs():
    keys = jnp.asarray([[[5, 2, -1], [2, 7, 5], [5, -1, -1], [-1, -1, -1]]], jnp.int32)
    local = jnp.asarray([[5, 2, 9, -1]], jnp.int32)
    pairs, starts, meta = msa_prefill_pairs._plan(keys, local, key_bound=16)
    bits = msa_prefill_pairs._tok_bits(4)
    num_pairs, num_pages = (int(v) for v in meta[0])
    assert (num_pairs, num_pages) == (6, 3)
    p = np.asarray(pairs[0, :num_pairs])
    got = [(k, loc, t) for k, loc, t in zip(p >> (bits + 1), (p >> bits) & 1, p & 3)]
    # Page 2: token 0, then token 1 (local); page 5: tokens 1, 2, then 0 (local).
    assert got == [(2, 0, 0), (2, 1, 1), (5, 0, 1), (5, 0, 2), (5, 1, 0), (7, 0, 1)]
    np.testing.assert_array_equal(np.asarray(starts[0, : num_pages + 1]), [0, 2, 5, 6])


def test_pairs_need_max_free(prefill_config):
    """With the max-free softmax off the dispatch keeps the tiles; the kernel
    itself refuses."""
    x = _inputs(1, 128, seed=3)
    prefill_config.setattr(lse_mod, "MAX_FREE_BF16_QUERIES", False)
    jax.clear_caches()
    tile_out, tile_lse = _attend(x)
    prefill_config.setenv("TPU_MINIMAX_M3_MSA_PREFILL_PAIRS", "1")
    jax.clear_caches()  # the dispatch reads its state when the program is traced
    out, lse = _attend(x)
    np.testing.assert_array_equal(out, tile_out)
    np.testing.assert_array_equal(lse, tile_lse)
    keys = x["sel"][:, 0]
    with pytest.raises(ValueError, match="max-free"):
        msa_prefill_pairs.msa_sparse_attention_lse_pairs(
            x["q"],
            x["kv"],
            keys,
            keys[:, 0],
            keys[:, 0],
            x["block_tables"][0],
            sm_scale=D**-0.5,
            scale_cache=x["sc"],
            interpret=True,
        )


@pytest.mark.parametrize(
    "opt", ["lmask", "lmask+lean", "lmask+tsum+fuse+lean", "tsum", "pb32", "all"]
)
def test_pairs_levers_keep_the_outputs(prefill_config, opt):
    """TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_OPT levers give the incumbent's bits
    ("pb32": its 32-pair blocks forced)."""
    if opt == "all":
        opt = "+".join(msa_prefill_pairs._LEVERS)
    prefill_config.setattr(msa_prefill_pairs, "_PB32_COST", 0.0)
    x = _inputs(1, 300, seed=7)
    pos = x["pos"]
    args = (
        x["q"],
        x["kv"],
        x["sel"][:, 0],
        jnp.asarray(pos // S, jnp.int32),
        jnp.asarray(pos % S + 1, jnp.int32),
        jnp.asarray(x["table"]),
    )
    run = functools.partial(
        msa_prefill_pairs.msa_sparse_attention_lse_pairs,
        *args,
        sm_scale=D**-0.5,
        scale_cache=x["sc"],
        interpret=True,
    )
    want, got = run(opt=""), run(opt=opt)
    for w, g in zip(want, got):
        np.testing.assert_array_equal(np.asarray(g), np.asarray(w))


def test_pairs_levers_reject_unknown():
    assert msa_prefill_pairs.levers("lmask+tsum") == {"lmask", "tsum"}
    with pytest.raises(ValueError):
        msa_prefill_pairs.levers("lmask+nope")


def test_wide_blocks_pay_counts_live_pages():
    # Chunk 0: pages of 40 and 24 pairs (16-wide: 3 + 2 blocks, 32-wide: 2 + 1);
    # chunk 1: no pages. Words past a chunk's pages hold its pair count.
    starts = jnp.asarray([[0, 40, 64, 64, 64], [0, 0, 0, 0, 0]], jnp.int32)
    meta = jnp.asarray([[64, 2, 2], [0, 0, 0]], jnp.int32)
    assert not msa_prefill_pairs._wide_blocks_pay(starts, meta)  # 1.7 * 3 > 5
    full = jnp.asarray([[0, 64, 128, 128, 128], [0, 0, 0, 0, 0]], jnp.int32)
    meta = jnp.asarray([[128, 2, 2], [0, 0, 0]], jnp.int32)
    assert msa_prefill_pairs._wide_blocks_pay(full, meta)  # 1.7 * 4 < 8
