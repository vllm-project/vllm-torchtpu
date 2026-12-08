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
    limit = jnp.asarray([[3, 7, 1, 0]], jnp.int32)
    info, starts, page_keys, meta, limits = msa_prefill_pairs._plan(
        keys, local, limit, key_bound=16, heads=HG
    )
    num_pairs, num_segments, num_local = (int(v) for v in meta[0])
    assert (num_pairs, num_segments, num_local) == (6, 5, 2)
    words = np.asarray(info[0])
    # Pages 2, 5, 7 (tokens 0; 1, 2; 1), then the local pairs: page 2 token 1,
    # page 5 token 0.
    np.testing.assert_array_equal(words[:num_pairs] // HG, [0, 1, 2, 1, 1, 0])
    # Past the pairs: the dummy token (a whole chunk).
    np.testing.assert_array_equal(words[num_pairs:], 4 * HG)
    np.testing.assert_array_equal(
        np.asarray(starts[0, : num_segments + 1]), [0, 1, 3, 4, 5, 6]
    )
    np.testing.assert_array_equal(
        np.asarray(page_keys[0, :num_segments]), [2, 5, 7, 2, 5]
    )
    # A token's visible slots at its first row >> 3; the dummy token's: none.
    rows = np.arange(5) * HG >> 3
    np.testing.assert_array_equal(np.asarray(limits[0])[rows], [3, 7, 1, 0, 0])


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


@pytest.mark.parametrize(
    "width,key_bound", [(4096, 1 << 12), (16384, 1 << 17), (4096, 1 << 20)]
)
def test_page_starts_one_word_or_two_operands(width, key_bound):
    """The page starts sorted as one word (index and key fit 31 bits, as served:
    14 + 17) or as a two-operand sort (they do not) give the same pages in the
    same order."""
    rng = np.random.default_rng(7)
    key = np.sort(rng.integers(0, key_bound, size=(2, width)), axis=1).astype(np.int32)
    key[:, -101] = key_bound - 1  # the largest key, on the last page
    new = np.concatenate([np.ones((2, 1), bool), key[:, 1:] != key[:, :-1]], axis=1)
    new[:, -100:] = False  # pairs past the last page
    index = jnp.arange(width, dtype=jnp.int32)[None]
    starts, page_keys = msa_prefill_pairs._page_starts(
        jnp.asarray(new), index, jnp.asarray(key), key_bound
    )
    for row in range(2):
        first = np.flatnonzero(new[row])
        np.testing.assert_array_equal(np.asarray(starts[row, : first.size]), first)
        np.testing.assert_array_equal(
            np.asarray(page_keys[row, : first.size]), key[row, first]
        )


@pytest.mark.parametrize(
    "num_heads,num_tokens,q_head_major", [(1, 600, True), (2, 520, False)]
)
def test_wide_steps_bit_for_bit(prefill_config, num_heads, num_tokens, q_head_major):
    """TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_CHUNK: wider steps (queries and outputs
    streamed in tiles, a 16-bit pair index) give the default steps' values bit
    for bit; a step's pages are in more tokens' blocks, so fewer blocks run."""
    x = _inputs(num_heads, num_tokens, seed=10 + num_heads)
    prefill_config.setenv("TPU_MINIMAX_M3_MSA_PREFILL_PAIRS", "1")
    jax.clear_caches()
    out, lse = _attend(x, q_head_major)
    # 128-token default steps (the fixture); 512 tokens wide: several wide
    # steps plus a short last one.
    prefill_config.setenv("TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_CHUNK", "512")
    assert msa_prefill_pairs._wide_chunk(HG, num_tokens, TOPK, PAGES) == 512
    jax.clear_caches()
    wide_out, wide_lse = _attend(x, q_head_major)
    np.testing.assert_array_equal(wide_out, out)
    np.testing.assert_array_equal(wide_lse, lse)
    ref_out, _ = _reference(x)
    np.testing.assert_allclose(wide_out, ref_out, atol=1e-2 * np.abs(ref_out).max())


def test_wide_steps_fallback():
    """Wide steps only where they are wider than the default and their block
    words fit: otherwise the default steps (0)."""
    import os

    old = os.environ.get("TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_CHUNK")
    try:
        os.environ["TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_CHUNK"] = "2048"
        w = msa_prefill_pairs._wide_chunk
        assert w(16, 8192, 16, 31318) == 2048
        assert msa_prefill_pairs._pair_bits(2048 * 16) == 16
        assert w(16, 8192, 16, 1 << 16) == 0  # pages past a 15-bit field
        assert w(16, 900, 16, 1000) == 0  # one default step holds the call
        assert w(32, 8192, 16, 1000) == 1024  # 2,048 at 16 heads: 1,024 at 32
        os.environ["TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_CHUNK"] = "0"
        assert w(16, 8192, 16, 1000) == 0
    finally:
        if old is None:
            os.environ.pop("TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_CHUNK", None)
        else:
            os.environ["TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_CHUNK"] = old


@pytest.mark.parametrize(
    "variant,chunk",
    [
        ("24", "0"),
        ("32", "512"),
        ("xlukt", "0"),
        ("12+sumacc", "512"),
        ("32+xlukt", "0"),
        ("32+sumacc", "0"),
        ("32+xlukt+sumacc", "512"),
    ],
)
def test_turn_variants_bit_for_bit(prefill_config, variant, chunk):
    """TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_TURN: other turn lengths, K^T through
    the XLU and the separate sum accumulator give the default kernel's values
    bit for bit, at default and wide steps."""
    x = _inputs(1, 600, seed=21)
    prefill_config.setenv("TPU_MINIMAX_M3_MSA_PREFILL_PAIRS", "1")
    prefill_config.setenv("TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_CHUNK", chunk)
    prefill_config.delenv("TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_TURN", raising=False)
    jax.clear_caches()
    out, lse = _attend(x, q_head_major=True)
    prefill_config.setenv("TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_TURN", variant)
    jax.clear_caches()
    var_out, var_lse = _attend(x, q_head_major=True)
    np.testing.assert_array_equal(var_out, out)
    np.testing.assert_array_equal(var_lse, lse)


def test_turn_variant_parse(monkeypatch):
    """The turn variant's spelling: parts joined by '+', "" the default."""
    env = "TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_TURN"
    for value, want in [
        ("", (msa_prefill_pairs._TURN, False, False)),
        ("32", (32, False, False)),
        ("32+xlukt+sumacc", (32, True, True)),
        ("sumacc+12", (12, False, True)),
        ("xlukt", (msa_prefill_pairs._TURN, True, False)),
    ]:
        monkeypatch.setenv(env, value)
        assert msa_prefill_pairs._turn_variant() == want
    for bad in ("0", "32+fast", "x"):
        monkeypatch.setenv(env, bad)
        with pytest.raises(ValueError):
            msa_prefill_pairs._turn_variant()


@pytest.mark.parametrize(
    "num_heads,num_tokens,q_head_major", [(1, 300, True), (2, 200, False)]
)
def test_static_pairs_match_conditional_pairs(
    prefill_config, num_heads, num_tokens, q_head_major
):
    # TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_STATIC drops the union test and the
    # conditional: same outputs as a threshold every step exceeds.
    x = _inputs(num_heads, num_tokens, seed=10 + num_heads)
    prefill_config.setenv("TPU_MINIMAX_M3_MSA_PREFILL_PAIRS", "0.001")
    jax.clear_caches()
    out, lse = _attend(x, q_head_major)
    prefill_config.setenv("TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_STATIC", "1")
    jax.clear_caches()
    s_out, s_lse = _attend(x, q_head_major)
    np.testing.assert_array_equal(s_out, out)
    np.testing.assert_array_equal(s_lse, lse)


def test_static_pairs_no_selected_pages(prefill_config):
    # A step whose tokens select nothing on this rank: zeros and -inf LSE,
    # as the tile kernel gives.
    x = _inputs(2, 128, seed=7)
    x["sel"] = jnp.full_like(x["sel"], -1)
    jax.clear_caches()
    tile_out, tile_lse = _attend(x)
    prefill_config.setenv("TPU_MINIMAX_M3_MSA_PREFILL_PAIRS", "0.001")
    prefill_config.setenv("TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_STATIC", "1")
    jax.clear_caches()
    out, lse = _attend(x)
    np.testing.assert_array_equal(out, tile_out)
    np.testing.assert_array_equal(np.isfinite(lse), np.isfinite(tile_lse))
    assert not np.isfinite(lse).any()


def test_pairs_min_tokens_short_steps(prefill_config):
    # TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_MIN_TOKENS: a step below the prefill
    # bound (here 256 tokens) takes the pairs kernel from that many tokens;
    # unset, it keeps its decode-sized tiles bit for bit.
    prefill_config.setattr(msa_dcp, "_MIN_CANDIDATE_TOKENS", 256)
    prefill_config.setattr(msa_dcp, "DCP_SMALL_BATCH_TOKENS", 256)
    x = _inputs(1, 200, seed=21)
    jax.clear_caches()
    tile_out, tile_lse = _attend(x)
    prefill_config.setenv("TPU_MINIMAX_M3_MSA_PREFILL_PAIRS", "0.001")
    prefill_config.setenv("TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_STATIC", "1")
    jax.clear_caches()
    off_out, off_lse = _attend(x)
    np.testing.assert_array_equal(off_out, tile_out)
    np.testing.assert_array_equal(off_lse, tile_lse)
    prefill_config.setenv("TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_MIN_TOKENS", "128")
    jax.clear_caches()
    out, lse = _attend(x)
    ref_out, ref_lse = _reference(x)
    seen = np.isfinite(ref_lse)
    np.testing.assert_array_equal(np.isfinite(lse), seen)
    np.testing.assert_allclose(lse[seen], ref_lse[seen], atol=2e-3)
    np.testing.assert_allclose(out, ref_out, atol=1e-2 * np.abs(ref_out).max())
    assert not np.array_equal(out, tile_out)  # the pairs kernel ran
