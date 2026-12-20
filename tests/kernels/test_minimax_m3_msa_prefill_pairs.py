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


def test_pairs_take_a_step_that_selects_nothing(prefill_config):
    # Under a threshold below 1 there is no dispatch: the kernel runs.
    x = _inputs(1, 128, seed=6)
    x["sel"] = jnp.full_like(x["sel"], -1)
    prefill_config.setenv("TPU_MINIMAX_M3_MSA_PREFILL_PAIRS", "0.5")
    jax.clear_caches()
    out, lse = _attend(x)
    np.testing.assert_array_equal(out, 0.0)
    np.testing.assert_array_equal(lse, -np.inf)


@pytest.mark.parametrize("threshold", ["0.5", "1", "1000"])
def test_head_parallel_pairs_or_tiles(prefill_config, threshold):
    """The head-parallel calls' dispatch: page-major past the threshold, the
    tile kernel it wraps (bit for bit) below it, and no dispatch at all under
    a threshold below 1."""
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
    dispatch = functools.partial(
        msa_dcp_heads.pairs_or_tiles,
        attend,
        sm_scale=D**-0.5,
        scale_cache=x["sc"],
        interpret=True,
    )
    top = {e.primitive.name for e in jax.make_jaxpr(dispatch)(*args).jaxpr.eqns}
    assert ("cond" in top) == (threshold != "0.5")
    out, lse = dispatch(*args)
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
    # Four tokens of a 128-token chunk select (the rest select nothing).
    keys = np.full((1, 128, 8), -1, np.int32)
    keys[0, :3, :3] = [[5, 2, -1], [2, 7, 5], [5, -1, -1]]
    local = np.full((1, 128), -1, np.int32)
    local[0, :3] = [5, 2, 9]
    info, page_keys, blocks, meta = msa_prefill_pairs._plan(
        jnp.asarray(keys),
        jnp.asarray(local),
        key_bound=16,
        heads=HG,
        interpret=True,
    )
    num_pairs, num_segments, num_local, full_blocks, end = (int(v) for v in meta)
    turn = msa_prefill_pairs._TURN
    assert (num_pairs, num_segments, num_local) == (6, 5, 2)
    assert (full_blocks, end) == (3, turn + 2)
    words = np.asarray(info)[: 2 * turn * 16].reshape(-1, 16) // HG
    # Pages 2, 5, 7 (tokens 0; 1, 2; 1) a block each, then the local pairs a
    # turn on: page 2 token 1, page 5 token 0. Every other word: the dummy
    # token (a whole chunk).
    want = np.full(words.shape, 128)
    want[0, 0], want[1, :2], want[2, 0] = 0, [1, 2], 1
    want[turn, 0], want[turn + 1, 0] = 1, 0
    np.testing.assert_array_equal(words, want)
    # One block a segment (first pairs 0, 1, 3; 4, 5), the local ones a turn on.
    words = np.asarray(blocks)
    np.testing.assert_array_equal(words[:3], [0, 1 | 1 << 16, 3 | 2 << 16])
    np.testing.assert_array_equal(words[3:turn], 4 | 2 << 16)
    np.testing.assert_array_equal(words[turn : turn + 2], [4 | 3 << 16, 5 | 4 << 16])
    np.testing.assert_array_equal(words[turn + 2 : 3 * turn + 1], 6 | 4 << 16)
    np.testing.assert_array_equal(np.asarray(page_keys[:num_segments]), [2, 5, 7, 2, 5])
    # A token's visible slots at its first row >> 3.
    limits = msa_prefill_pairs._limit_rows(jnp.asarray([3, 7, 1], jnp.int32), HG)
    rows = np.array([0, 1, 2]) * HG >> 3
    np.testing.assert_array_equal(np.asarray(limits)[rows], [3, 7, 1])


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


@pytest.mark.parametrize("pool", [None, 20])
def test_pairs_identity_table(prefill_config, pool):
    """With an identity page table the kernel reads keys as pages and copies
    runs of consecutive pages at once: the same outputs, bit for bit, as
    through the table, on runs that are whole, broken by unselected pages
    (``pool``) and past the last segment."""
    x = _inputs(1, 384, seed=11, pool=pool)
    x["table"] = np.arange(PAGES, dtype=np.int32)
    pos = x["pos"]
    args = (
        x["q"],
        x["kv"],
        x["sel"][:, 0],
        jnp.asarray(pos // S, jnp.int32),
        jnp.asarray(pos % S + 1, jnp.int32),
        jnp.asarray(x["table"]),
    )
    attend = functools.partial(
        msa_prefill_pairs.msa_sparse_attention_lse_pairs,
        sm_scale=D**-0.5,
        scale_cache=x["sc"],
        interpret=True,
    )
    out, lse = attend(*args)
    out_id, lse_id = attend(*args, identity_table=True)
    np.testing.assert_array_equal(np.asarray(out_id), np.asarray(out))
    np.testing.assert_array_equal(np.asarray(lse_id), np.asarray(lse))
    ref_out, ref_lse = _reference(x)
    np.testing.assert_allclose(
        np.asarray(out_id.astype(jnp.float32)),
        ref_out,
        atol=1e-2 * np.abs(ref_out).max(),
    )
    seen = np.isfinite(ref_lse)
    np.testing.assert_allclose(np.asarray(lse_id)[seen], ref_lse[seen], atol=2e-3)


@pytest.mark.parametrize("heads", [4, 12])
def test_pairs_few_query_heads(prefill_config, heads):
    """Fewer query heads than the kernel's row alignment (head-parallel calls
    split a KV head's queries): the same rows as the full head set's."""
    x = _inputs(1, 200, seed=6)
    pos = x["pos"]
    args = (
        x["kv"],
        x["sel"][:, 0],
        jnp.asarray(pos // S, jnp.int32),
        jnp.asarray(pos % S + 1, jnp.int32),
        x["block_tables"][0],
    )
    attend = functools.partial(
        msa_prefill_pairs.msa_sparse_attention_lse_pairs,
        sm_scale=D**-0.5,
        scale_cache=x["sc"],
        interpret=True,
    )
    full_out, full_lse = attend(x["q"], *args)
    out, lse = attend(x["q"][:, :heads], *args)
    np.testing.assert_array_equal(np.asarray(out), np.asarray(full_out)[:heads])
    np.testing.assert_array_equal(np.asarray(lse), np.asarray(full_lse)[:heads])


def test_pairs_kv_heads_in_one_call(prefill_config):
    """Every KV head in one call (``selected [T, G, K]``): each head's rows
    are its own call's, bit for bit."""
    x = _inputs(2, 200, seed=7)
    pos = x["pos"]
    args = (
        jnp.asarray(pos // S, jnp.int32),
        jnp.asarray(pos % S + 1, jnp.int32),
        x["block_tables"][0],
    )
    attend = functools.partial(
        msa_prefill_pairs.msa_sparse_attention_lse_pairs,
        sm_scale=D**-0.5,
        scale_cache=x["sc"],
        interpret=True,
    )
    out, lse = attend(x["q"], x["kv"], x["sel"], *args)
    for h in range(2):
        rows = slice(h * HG, (h + 1) * HG)
        out_h, lse_h = attend(
            x["q"][:, rows],
            x["kv"],
            x["sel"][:, h],
            *args,
            head=h,
            k_scale_row=2 * h,
            v_scale_row=2 * h + 1,
        )
        np.testing.assert_array_equal(np.asarray(out)[rows], np.asarray(out_h))
        np.testing.assert_array_equal(np.asarray(lse)[rows], np.asarray(lse_h))


def _plan_reference(keys, local_page, key_bound, heads):
    """`msa_prefill_pairs._plan`'s lists and meta of one chunk, in numpy."""
    c, k = keys.shape
    bits, key_bits = (max(1, (v - 1).bit_length()) for v in (c, key_bound))
    tok = np.arange(c)[:, None]
    word = ((keys == local_page[:, None]) << key_bits | keys) << bits | tok
    pairs = np.sort(word[keys >= 0].astype(np.int64))
    segment = pairs >> bits
    new = np.concatenate([[True], segment[1:] != segment[:-1]])[: pairs.size]
    first = np.flatnonzero(new)
    width = c * k + 1024
    info = np.full(width, c * heads)
    info[: pairs.size] = (pairs & ((1 << bits) - 1)) * heads
    num_local = int(np.sum(segment[first] >> key_bits))
    full_pages = first.size - num_local
    ends = np.append(first[1:], pairs.size)
    turn, ahead = msa_prefill_pairs._TURN, msa_prefill_pairs._AHEAD
    blocks, lists = [], []
    for lo, hi in ((0, full_pages), (full_pages, first.size)):
        for g in range(lo, hi):
            blocks += [first[g] + j | g << 16 for j in range(0, ends[g] - first[g], 16)]
        lists.append(len(blocks))
        pad = first[full_pages] if lo == 0 and full_pages < first.size else pairs.size
        whole = -(-len(blocks) // turn) * turn + (ahead * turn + 1 if lo else 0)
        blocks += [pad | (hi - 1) << 16] * (whole - len(blocks))
    meta = [pairs.size, first.size, num_local, *lists]
    page_keys = (segment & ((1 << key_bits) - 1))[first]
    # Block-major tokens: block j's pairs at words [16 j, 16 j + 16), the rest
    # the dummy token, up to the last turn.
    starts = np.array(blocks) & 0xFFFF
    executed = -(-lists[1] // turn) * turn
    tokens = np.full((executed, 16), c * heads)
    for j in range(executed):
        size = starts[j + 1] - starts[j]
        tokens[j, :size] = info[starts[j] : starts[j] + size]
    return tokens.reshape(-1), np.array(blocks, np.int32), page_keys, meta


@pytest.mark.parametrize(
    "chunks,tokens,topk,key_bound,pages",
    [
        (2, 128, 8, 1 << 6, None),  # few pages: long segments
        (1, 384, 16, 1 << 12, None),  # a padded tile
        (2, 1024, 16, 1 << 17, None),  # 17-bit keys, long block lists
        (1, 1024, 24, 1 << 17, None),  # two tiles
        (3, 1024, 16, 1 << 17, None),  # three chunks, long block lists
        (
            1,
            1024,
            40,
            1 << 17,
            None,
        ),  # four tiles: the long block list's farthest moves
        (2, 1024, 16, 1 << 17, (64, 64)),  # as served: short lists, all chunks at once
        (2, 1024, 16, 1 << 17, (64, None)),  # a short list beside a long one
        (3, 1024, 16, 1 << 17, (0, 64, 64)),  # short lists beside one with no pair
        (2, 1024, 40, 1 << 17, (256, 4)),  # token lists of 3 tiles and of 1
    ],
)
def test_pair_plan_matches_reference(chunks, tokens, topk, key_bound, pages):
    """The sorted pairs, page segments and counts of every chunk against a
    numpy sort, with local pages, padded slots and tokens that select
    nothing. `pages`: each chunk's keys drawn from that many pages (short
    block lists; 0: the chunk selects nothing; None: from every key)."""
    rng = np.random.default_rng(tokens + topk)
    pages = pages or (None,) * chunks
    keys = np.stack(
        [rng.integers(0, p or key_bound, size=(tokens, topk)) for p in pages]
    ).astype(np.int32)
    # Distinct keys per token; the token's own page among them for most.
    keys = np.sort(keys, axis=-1)
    keys[..., 1:][keys[..., 1:] == keys[..., :-1]] = -1
    local = np.where(rng.random((chunks, tokens)) < 0.8, keys[..., 0], -1)
    keys[:, : tokens // 7, topk // 2 :] = -1
    keys[-1, -tokens // 5 :] = -1
    empty = [p == 0 for p in pages]
    keys[empty], local[empty] = -1, -1
    words, page_keys, blocks, meta = msa_prefill_pairs._plan(
        jnp.asarray(keys),
        jnp.asarray(local),
        key_bound=key_bound,
        heads=HG,
        interpret=True,
    )
    width = tokens * topk + 1024
    padded = msa_prefill_pairs._padded_words(tokens, topk, key_bound)
    n = msa_prefill_pairs._META
    for c in range(chunks):
        if empty[c]:
            assert np.asarray(meta[n * c : n * c + n]).tolist() == [0] * n
            continue
        ref_words, ref_blocks, ref_keys, ref_meta = _plan_reference(
            keys[c], local[c], key_bound, HG
        )
        at = slice(c * width, (c + 1) * width)
        assert np.asarray(meta[n * c : n * c + n]).tolist() == ref_meta
        np.testing.assert_array_equal(
            np.asarray(words[c * padded : c * padded + ref_words.size]), ref_words
        )
        np.testing.assert_array_equal(
            np.asarray(blocks[at])[: ref_blocks.size], ref_blocks
        )
        np.testing.assert_array_equal(
            np.asarray(page_keys[at])[: ref_meta[1]], ref_keys
        )


def _union_counts(sel, block_q, max_tiles=64):
    """`union_inflation`'s distinct pages and entries over the sampled tiles."""
    t, g, k = sel.shape
    keys = np.pad(sel, ((0, -t % block_q), (0, 0), (0, 0)), constant_values=-1)
    keys = keys.transpose(1, 0, 2).reshape(g, -1, block_q * k)
    keys = np.sort(keys[:, :: max(1, keys.shape[1] // max_tiles)], axis=-1)
    first = np.ones(keys.shape, bool)
    first[..., 1:] = keys[..., 1:] != keys[..., :-1]
    return np.float32(((keys >= 0) & first).sum()), np.float32((keys >= 0).sum())


@pytest.mark.parametrize("tokens, heads", [(1024, 1), (2048, 4), (3072, 2), (8192, 4)])
def test_union_inflation_kernel(tokens, heads):
    """The kernel's decision is the sorted count's (at its float32 compare),
    at thresholds around the exact ratio, with one and with several KV heads."""
    rng = np.random.default_rng(tokens + heads)
    sel = rng.integers(0, 400, size=(tokens, heads, TOPK)).astype(np.int32)
    # Neighbouring tokens share most pages; some slots select nothing.
    shared = np.repeat(sel[::8], 8, axis=0)[:tokens]
    sel = np.where(rng.random(sel.shape) < 0.6, shared, sel)
    sel = np.where(rng.random(sel.shape) < 0.1, -1, sel).astype(np.int32)
    block_q = msa_prefill_pairs.PAIR_BLOCK
    distinct, entries = _union_counts(sel, block_q)
    ratio = float(distinct) * block_q / float(entries)
    for threshold in (0.5, 2.1, ratio, ratio * (1 - 1e-6), ratio * (1 + 1e-6), 1000.0):
        got = lse_mod.union_inflation(
            jnp.asarray(sel), block_q, float(threshold), interpret=True
        )
        want = distinct * np.float32(block_q) > np.float32(threshold) * entries
        assert bool(got) == bool(want), threshold


@pytest.mark.parametrize("heads", [12, 16])
def test_pairs_planned_ahead(prefill_config, heads):
    """A plan made ahead (`plan_pairs`, as `pairs_or_tiles` makes it before its
    branch) gives the same outputs bit for bit, padded head counts included."""
    x = _inputs(1, 200, seed=7)
    pos = x["pos"]
    q = x["q"][:, :heads]
    args = (
        x["sel"][:, 0],
        jnp.asarray(pos // S, jnp.int32),
        jnp.asarray(pos % S + 1, jnp.int32),
        x["block_tables"][0],
    )
    attend = functools.partial(
        msa_prefill_pairs.msa_sparse_attention_lse_pairs,
        sm_scale=D**-0.5,
        scale_cache=x["sc"],
        interpret=True,
    )
    out, lse = attend(q, x["kv"], *args)
    plan = msa_prefill_pairs.plan_pairs(q, *args, interpret=True)
    planned_out, planned_lse = attend(q, x["kv"], *args, plan=plan)
    np.testing.assert_array_equal(np.asarray(planned_out), np.asarray(out))
    np.testing.assert_array_equal(np.asarray(planned_lse), np.asarray(lse))
