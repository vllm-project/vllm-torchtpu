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
"""msa_prefill_pairs_v2 (the r5 page-major prefill kernel,
`msa_prefill_pairs_v2`): the page-major tests of
test_minimax_m3_msa_prefill_pairs against the v2 module (reference and tile
kernel agreement, the head-parallel dispatch, few query heads, split calls
with the single call's bits), and the knob's routing."""

import functools

import numpy as np
import pytest

from tests.models.minimax_m3.experimental import (
    test_minimax_m3_msa_prefill_pairs as base,
)
from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    msa_prefill_pairs,
    msa_prefill_pairs_v2,
)


@pytest.fixture
def prefill_config(monkeypatch):
    # The base tests call the module they name: the v2 one here.
    monkeypatch.setattr(base, "msa_prefill_pairs", msa_prefill_pairs_v2)
    model_plan.pin_value("msa_prefill_pairs_v2", "1", monkeypatch)
    monkeypatch.setattr(base.msa_dcp, "_MIN_CANDIDATE_TOKENS", 64)
    monkeypatch.setattr(base.msa_dcp, "DCP_SMALL_BATCH_TOKENS", 64)
    monkeypatch.setattr(base.lse_mod, "PREFILL_PAGE_CACHE_SLOTS", 512)
    monkeypatch.setattr(base.lse_mod, "PREFILL_PAGES_PER_STEP", 32)
    monkeypatch.setattr(base.lse_mod, "PREFILL_BLOCK_Q", 16)
    monkeypatch.setattr(base.lse_mod, "PAGE_CACHE_TILE_PAGES", 64)
    monkeypatch.setattr(base.lse_mod, "MAX_FREE", True)
    monkeypatch.setattr(base.lse_mod, "MAX_FREE_BF16_QUERIES", True)
    monkeypatch.setattr(base.lse_mod, "_DECODE_MAX_TOKENS", 64)
    model_plan.pin_value(base.lse_mod.ADAPTIVE_SLOT, None, monkeypatch)
    # Several grid steps (chunks) at test sizes.
    monkeypatch.setattr(msa_prefill_pairs_v2, "CHUNK_TOKENS", 128)
    return monkeypatch


def test_knob_routes_the_kernel(monkeypatch):
    assert msa_prefill_pairs.kernel_module() is msa_prefill_pairs
    model_plan.pin_value("msa_prefill_pairs_v2", "1", monkeypatch)
    assert msa_prefill_pairs.kernel_module() is msa_prefill_pairs_v2
    assert msa_prefill_pairs_v2.PAIR_BLOCK == msa_prefill_pairs.PAIR_BLOCK


@pytest.mark.parametrize(
    "num_heads,num_tokens,q_head_major", [(1, 300, True), (2, 200, False)]
)
def test_pairs_match_reference_and_tile_kernel(
    prefill_config, num_heads, num_tokens, q_head_major
):
    calls = []
    real = msa_prefill_pairs_v2.msa_sparse_attention_lse_pairs
    prefill_config.setattr(
        msa_prefill_pairs_v2,
        "msa_sparse_attention_lse_pairs",
        lambda *a, **k: calls.append(1) or real(*a, **k),
    )
    base.test_pairs_match_reference_and_tile_kernel(
        prefill_config, num_heads, num_tokens, q_head_major
    )
    assert calls, "the v2 kernel did not run"


@pytest.mark.parametrize("threshold", ["1", "1000"])
def test_head_parallel_pairs_or_tiles(prefill_config, threshold):
    base.test_head_parallel_pairs_or_tiles(prefill_config, threshold)


@pytest.mark.parametrize("heads", [4, 12])
def test_pairs_few_query_heads(prefill_config, heads):
    base.test_pairs_few_query_heads(prefill_config, heads)


@pytest.mark.parametrize("num_tokens,q_head_major", [(600, False), (520, True)])
def test_pairs_split_calls_same_bits(prefill_config, num_tokens, q_head_major):
    base.test_pairs_split_calls_same_bits(prefill_config, num_tokens, q_head_major)


def test_v2_close_to_v1(prefill_config):
    """The v2 kernel against the v1 kernel on one call (another summation
    order: close, not bit-identical)."""

    import jax
    import jax.numpy as jnp

    x = base._inputs(1, 300, seed=9)
    args = (
        x["q"],
        x["kv"],
        x["sel"][:, 0],
        jnp.asarray(x["pos"] // base.S, jnp.int32),
        jnp.asarray(x["pos"] % base.S + 1, jnp.int32),
        x["block_tables"][0],
    )
    kw = dict(sm_scale=base.D**-0.5, scale_cache=x["sc"], interpret=True)
    prefill_config.setattr(msa_prefill_pairs, "CHUNK_TOKENS", 128)
    jax.clear_caches()
    v1 = functools.partial(msa_prefill_pairs.msa_sparse_attention_lse_pairs, **kw)(*args)
    v2 = msa_prefill_pairs_v2.msa_sparse_attention_lse_pairs(*args, **kw)
    o1, o2 = (np.asarray(r[0].astype(jnp.float32)) for r in (v1, v2))
    np.testing.assert_allclose(o2, o1, atol=1e-2 * np.abs(o1).max())
    l1, l2 = np.asarray(v1[1]), np.asarray(v2[1])
    seen = np.isfinite(l1)
    np.testing.assert_array_equal(np.isfinite(l2), seen)
    np.testing.assert_allclose(l2[seen], l1[seen], atol=2e-3)


def _lever_inputs(seed=11):
    """Three 128-token chunks of one request (16 query heads, one KV head)
    from a mid-page position, so each chunk holds partial local pages: chunk
    0 picks from 60 pages (copied by page, segments of ~32 pairs: many last
    blocks of at most 8 pairs), chunk 1 from 1000 (copied by block, most segments of one
    to four pairs), chunk 2 from 20 (copied by page, long segments). Every
    seventh token selects nothing, others fewer than 16 pages."""
    import jax.numpy as jnp

    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_fp4

    rng = np.random.default_rng(seed)
    pages, chunk, s, d = 1024, 128, base.S, base.D
    pos = 1000 * s + 37 + np.arange(3 * chunk)
    sel = np.full((3 * chunk, base.TOPK), -1, np.int32)
    pools = [rng.choice(1000, size=n, replace=False) for n in (60, 1000, 20)]
    for i, p in enumerate(pos):
        pick = rng.choice(pools[i // chunk], base.TOPK - 1, replace=False)
        row = np.concatenate([[p // s], pick])
        keep = base.TOPK - (i % 5) if i % 7 else 0
        sel[i, :keep] = row[:keep]
    q = rng.standard_normal((3 * chunk, base.HG, d)).astype(np.float32) * 0.5
    nib = rng.integers(0, 16, size=(pages, s, 2 * d)).astype(np.uint8)
    sc = rng.uniform(0.01, 0.03, size=(pages, msa_fp4.scale_rows(1), s))
    args = (
        jnp.asarray(q, jnp.bfloat16),
        msa_fp4.pack_rows(jnp.asarray(nib)),
        jnp.asarray(sel),
        jnp.asarray(pos // s, jnp.int32),
        jnp.asarray(pos % s + 1, jnp.int32),
        jnp.asarray(rng.permutation(pages).astype(np.int32)),
    )
    return args, dict(sm_scale=d**-0.5, scale_cache=jnp.asarray(sc, jnp.float32))


def _copy_modes(args, heads):
    """Each chunk's copy mode (`_kernel`: by page when its blocks, padded to
    whole turns, number at least twice its page segments), segments whose
    last block holds at most 8 pairs, and local segments, from the plan."""
    v2 = msa_prefill_pairs_v2
    q, _, sel, local_page, local_limit, table = args
    n, c = sel.shape[0] // 128, 128
    _, starts, _, meta, _ = v2._plan(
        sel.reshape(n, c, -1),
        local_page.reshape(n, c),
        local_limit.reshape(n, c),
        table.shape[0],
        heads,
    )
    modes = []
    for row, (_, pages, local) in zip(np.asarray(starts), np.asarray(meta)):
        sizes = np.diff(row[: pages + 1])
        turns = -(-(-(-sizes // v2.PAIR_BLOCK)).sum() // v2._TURN)
        by_page = turns * v2._TURN >= v2._PAGE_COPY_MIN_BLOCKS * pages
        tails = (sizes - 1) % v2.PAIR_BLOCK < 8
        modes.append((bool(by_page), int(tails.sum()), int(local)))
    return modes


def test_unpack_hoist_same_bits(prefill_config):
    """msa_prefill_pairs_unpack_hoist (by-page chunks unpack each page's K^T
    and V once) gives the knob-off bits: out and lse array_equal, on chunks
    copied by page and by block, with local pages and many segments of at
    most 8 pairs; the knob routes through the plan."""
    import jax
    import jax.numpy as jnp

    args, kw = _lever_inputs()
    modes = _copy_modes(args, base.HG)
    assert [m[0] for m in modes] == [True, False, True], modes
    assert all(m[1] >= 8 and m[2] >= 1 for m in modes), modes
    jax.clear_caches()
    attend = msa_prefill_pairs_v2.msa_sparse_attention_lse_pairs
    off = attend(*args, **kw, interpret=True, unpack_hoist=False)
    model_plan.pin_value("msa_prefill_pairs_unpack_hoist", "1", prefill_config)
    on = attend(*args, **kw, interpret=True)
    for a, b in zip(off, on):
        a, b = (np.asarray(x.astype(jnp.float32)) for x in (a, b))
        assert np.array_equal(a, b, equal_nan=True)
    out, lse = (np.asarray(x.astype(jnp.float32)) for x in off)
    seen = np.isfinite(lse)
    assert seen.any() and not seen.all()
    assert np.abs(out[:, seen.all(axis=0)]).max() > 0


@pytest.mark.parametrize("turn,unroll", [(8, 2), (8, 4), (16, 1)])
def test_turn_and_copy_loops_same_bits(prefill_config, turn, unroll):
    """Smaller turns (several of them hold whole-page and local blocks
    together) and other copy loop steps give the same bits: out and lse
    array_equal, on chunks copied by page and by block."""
    import jax
    import jax.numpy as jnp

    args, kw = _lever_inputs()
    jax.clear_caches()
    attend = msa_prefill_pairs_v2.msa_sparse_attention_lse_pairs
    want = attend(*args, **kw, interpret=True, unpack_hoist=False)
    v2 = msa_prefill_pairs_v2
    prefill_config.setattr(v2, "_TURN", turn)
    prefill_config.setattr(v2, "_RING", 1 << ((v2._AHEAD + 1) * turn).bit_length())
    prefill_config.setattr(v2, "_UNPACKED", 1 << turn.bit_length())
    prefill_config.setattr(v2, "_PAGE_UNROLL", unroll)
    modes = _copy_modes(args, base.HG)
    assert {m[0] for m in modes} == {True, False}, modes
    jax.clear_caches()
    got = attend(*args, **kw, interpret=True, unpack_hoist=False)
    for a, b in zip(want, got):
        a, b = (np.asarray(x.astype(jnp.float32)) for x in (a, b))
        assert np.array_equal(a, b, equal_nan=True)


@pytest.mark.parametrize("mode", ["p", "vsel", "min"])
def test_pairs_mask_same_bits(prefill_config, mode):
    """msa_pairs_mask (how local blocks mask their scores) gives the knob-off
    bits: out and lse array_equal on chunks copied by page and by block, each
    with local pages; the knob is off by default."""
    import jax
    import jax.numpy as jnp

    assert model_plan.value("msa_pairs_mask") == "off"
    args, kw = _lever_inputs()
    modes = _copy_modes(args, base.HG)
    assert {m[0] for m in modes} == {True, False} and all(m[2] for m in modes)
    attend = msa_prefill_pairs_v2.msa_sparse_attention_lse_pairs
    jax.clear_caches()
    off = attend(*args, **kw, interpret=True, unpack_hoist=False)
    model_plan.pin_value("msa_pairs_mask", mode, prefill_config)
    jax.clear_caches()
    on = attend(*args, **kw, interpret=True, unpack_hoist=False)
    for a, b in zip(off, on):
        a, b = (np.asarray(x.astype(jnp.float32)) for x in (a, b))
        assert np.array_equal(a, b, equal_nan=True), mode
    lse = np.asarray(off[1])
    assert np.isfinite(lse).any() and not np.isfinite(lse).all()


@pytest.mark.parametrize("q_head_major", [False])
def test_local_heads_pairs_in_place_same_bits(prefill_config, q_head_major):
    """msa_local_heads_glue / msa_local_heads_pairs_merge
    (`msa_sparse_attention_lse_pairs_heads`): the KV heads' queries read from
    the whole q and their outputs written into one out, in calls of one KV
    head or of all of them (one plan sort), split at MAX_CALL_TOKENS rows
    with a padded tail, with and without the unpack hoist: out and lse
    array_equal to the per-head calls' slices and concatenate."""
    import jax
    import jax.numpy as jnp

    prefill_config.setattr(msa_prefill_pairs_v2, "MAX_CALL_TOKENS", 256)
    model_plan.pin_value("msa_prefill_pairs", "1", prefill_config)
    x = base._inputs(2, 300, seed=13)
    attend = functools.partial(
        base.msa_dcp.msa_attend_selected_dcp, q_head_major=q_head_major
    )
    q = x["q"].transpose(1, 0, 2) if q_head_major else x["q"]
    args = (q, x["kv"], x["sel"], x["seq_lens"], x["block_tables"], x["cu_q_lens"])
    kw = dict(sm_scale=base.D**-0.5, rank=0, dcp=1, scale_cache=x["sc"], interpret=True)
    calls = []
    real = msa_prefill_pairs_v2._pairs_call
    prefill_config.setattr(
        msa_prefill_pairs_v2,
        "_pairs_call",
        lambda *a, **k: calls.append(k.get("chunks_per_head", 0)) or real(*a, **k),
    )
    jax.clear_caches()
    want = attend(*args, **kw)
    assert calls == [0, 0, 0, 0], calls  # 2 KV heads x 2 split calls
    seen = np.isfinite(np.asarray(want[1]))
    assert seen.any() and not seen.all()
    for per_call, hoist in ((1, False), (2, True)):
        model_plan.pin_value("msa_prefill_pairs_unpack_hoist", hoist, prefill_config)
        calls.clear()
        jax.clear_caches()
        got = attend(*args, **kw, pairs_heads_per_call=per_call)
        assert len(calls) == 2 * 2 // per_call and all(calls), calls
        for a, b in zip(want, got):
            a, b = (np.asarray(v.astype(jnp.float32)) for v in (a, b))
            assert np.array_equal(a, b, equal_nan=True), (per_call, hoist)


def test_unrotate_rows_masked_same_bits(monkeypatch):
    """msa_local_heads_glue's one-pass lse mask + transpose + unrotation
    (`unrotate_head_major_rows_masked`) against the XLA glue of
    `msa_local_heads`, bit for bit; None for steps outside its rows."""
    import jax.numpy as jnp

    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_fp4

    monkeypatch.setattr(msa_fp4, "ROT_INTERPRET", True)
    monkeypatch.setattr(msa_fp4, "_ROT_MIN_ROWS", 256)
    monkeypatch.setattr(msa_fp4, "_ROT_BLOCK", 128)
    monkeypatch.setattr(msa_fp4, "_ROT_BLOCK_ROWS", 8 * 128)
    rng = np.random.default_rng(3)
    heads, rows = 16, 256
    out = jnp.asarray(rng.standard_normal((heads, rows, 128)), jnp.bfloat16)
    lse = rng.standard_normal((heads, rows)).astype(np.float32)
    lse[:, ::7] = -np.inf
    lse[3, 5] = np.nan
    lse = jnp.asarray(lse)
    # Rows with lse -inf hold junk, as the tile kernel's do.
    want = jnp.where((lse > -jnp.inf)[..., None], out, jnp.zeros_like(out))
    want = msa_fp4.unrotate_output(jnp.swapaxes(want, 0, 1))
    got = msa_fp4.unrotate_head_major_rows_masked(out, lse)
    assert got.shape == (rows, heads * 128)
    np.testing.assert_array_equal(
        np.asarray(got.reshape(want.shape).astype(jnp.float32)),
        np.asarray(want.astype(jnp.float32)),
    )
    assert msa_fp4.unrotate_head_major_rows_masked(out[:, :200], lse[:, :200]) is None


def test_int32_table_takes_a_cache_past_the_packed_cap(prefill_config):
    """The v2 kernel reads physical pages only through the table: with an
    int32 table (pt16 off) a cache over `page_table.MAX_PAGES` pages runs and
    matches the reference (the cap is the packed table's 16-bit ids)."""
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import page_table

    prefill_config.setattr(page_table, "MAX_PAGES", 1)
    calls = []
    real = msa_prefill_pairs_v2.msa_sparse_attention_lse_pairs
    prefill_config.setattr(
        msa_prefill_pairs_v2,
        "msa_sparse_attention_lse_pairs",
        lambda *a, **k: calls.append(1) or real(*a, **k),
    )
    base.test_pairs_match_reference_and_tile_kernel(prefill_config, 1, 300, True)
    assert calls, "the v2 kernel did not run"


def _page_starts_two_operand(new, index, key):
    """`_page_starts`' two-operand sort (the reference for the one-word one)."""
    import jax
    import jax.numpy as jnp

    return jax.lax.sort(
        (jnp.where(new, index, msa_prefill_pairs_v2._NONE), key),
        dimension=1,
        is_stable=False,
        num_keys=1,
    )


@pytest.mark.parametrize("key_bound", [163840, 1 << 17])
def test_page_starts_one_word_at_32_bits(key_bound):
    """A served TP1 plan (16,384 pairs a row, 163,840 page keys: 14 + 18 bits)
    sorts one 32-bit word: the same starts and keys as the two-operand sort
    on every page the kernel reads ([0, pages)), the last pair and the
    largest key included."""
    import jax.numpy as jnp

    rng = np.random.default_rng(5)
    rows, width = 3, 16384
    index = jnp.broadcast_to(jnp.arange(width, dtype=jnp.int32), (rows, width))
    new = rng.random((rows, width)) < 0.05
    new[:, -1] = True  # index 2^14 - 1
    key = rng.integers(0, key_bound, size=(rows, width)).astype(np.int32)
    key[:, -1] = key_bound - 1
    new, key = jnp.asarray(new), jnp.asarray(key)
    starts, keys = msa_prefill_pairs_v2._page_starts(new, index, key, key_bound)
    want_starts, want_keys = _page_starts_two_operand(new, index, key)
    for r, pages in enumerate(np.asarray(new.sum(axis=1))):
        np.testing.assert_array_equal(starts[r, :pages], want_starts[r, :pages])
        np.testing.assert_array_equal(keys[r, :pages], want_keys[r, :pages])


def test_page_starts_all_ones_page_word():
    """At 2^18 keys and 2^14 pairs the last pair of the largest key packs to
    the all-ones word that also marks no page: that page is still found, last,
    with its start and key."""
    import jax.numpy as jnp

    rows, width, key_bound = 1, 16384, 1 << 18
    index = jnp.arange(width, dtype=jnp.int32)[None]
    new = np.zeros((rows, width), bool)
    new[0, [3, width - 1]] = True
    key = np.zeros((rows, width), np.int32)
    key[0, 3], key[0, width - 1] = 7, key_bound - 1
    starts, keys = msa_prefill_pairs_v2._page_starts(
        jnp.asarray(new), index, jnp.asarray(key), key_bound
    )
    np.testing.assert_array_equal(np.asarray(starts[0, :2]), [3, width - 1])
    np.testing.assert_array_equal(np.asarray(keys[0, :2]), [7, key_bound - 1])


def test_plan_pick_major_same_bits():
    """`_plan` of the keys pick-major (``[N, K, C]``, the heads call's plan
    rows) equals it of the same keys token-major (``[N, C, K]``), bit for
    bit: its one-operand sort cannot observe the order of the pairs.
    Missing picks (-1), local pages and a padding token."""
    import jax.numpy as jnp

    v2 = msa_prefill_pairs_v2
    rng = np.random.default_rng(5)
    n, c, k, bound = 4, 256, 8, 4096
    keys = np.stack(
        [rng.permutation(bound)[: c * k].reshape(c, k) for _ in range(n)]
    ).astype(np.int32)
    keys[rng.random(keys.shape) < 0.2] = -1
    local_page = keys[:, :, 0].copy()
    local_page[:, ::3] = rng.integers(0, bound, local_page[:, ::3].shape)
    local_page[:, -1] = -1
    limit = rng.integers(1, 129, (n, c)).astype(np.int32)
    want = v2._plan(
        jnp.asarray(keys), jnp.asarray(local_page), jnp.asarray(limit), bound, 16
    )
    got = v2._plan(
        jnp.asarray(keys.transpose(0, 2, 1)),
        jnp.asarray(local_page),
        jnp.asarray(limit),
        bound,
        16,
        pick_major=True,
    )
    for a, b in zip(want, got):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert int(np.asarray(want[3])[:, 2].sum()) > 0  # some local segments
