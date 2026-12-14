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
"""`msa_dcp._tile_candidates` (decode candidates picked in the indexer's tile
rows) against the gathered-rows path on CPU (interpret mode), bit for bit:
decode requests, unaligned and partial ones, padding tokens, a request past
128 blocks on the rank (two column chunks) and a large-class request."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp, msa_fp4, msa_indexer

_DECODE_ROWS = 8


@pytest.mark.parametrize(
    "q_lens,ctx,pad",
    [
        ([8, 8, 8, 8, 8], [5000, 9000, 700, 3000, 140000], 0),  # 2 chunks
        ([8, 8, 3, 8], [5000, 9000, 700, 3000], 5),  # unaligned rows, padding
        ([8, 8, 8, 8], [5000, 9000, 700, 3000], 8),  # aligned rows, padding
        ([8, 1, 8, 8, 8], [70000, 300, 20000, 3000, 9000], 3),
        ([40, 8, 8, 8], [5000, 9000, 700, 3000], 0),  # a large request
    ],
)
@pytest.mark.parametrize("decode_opt", ["", "oneclass"])
@pytest.mark.parametrize("static_max_rows", [None, 128])
def test_tile_picks_match_gathered(
    monkeypatch, q_lens, ctx, pad, decode_opt, static_max_rows
):
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_CANDIDATES_SLOTS", "6")
    if static_max_rows is not None:
        # Blocks past the straight-line ones picked in the kernel's loop.
        monkeypatch.setattr(msa_dcp, "_SLOT_STATIC_MAX_ROWS", static_max_rows)
    monkeypatch.setenv("TPU_MINIMAX_M3_INDEXER_DECODE_OPT", decode_opt)
    tiled = []
    tile_candidates = msa_dcp._tile_candidates
    monkeypatch.setattr(
        msa_dcp,
        "_tile_candidates",
        lambda *a, **kw: tiled.append(1) or tile_candidates(*a, **kw),
    )
    dcp, page, d, topk = 8, 128, 128, 16
    g = dcp // 2
    rng = np.random.default_rng(sum(q_lens) + pad)
    q_lens, ctx = np.array(q_lens), np.array(ctx)
    reqs = len(q_lens)
    t = int(q_lens.sum()) + pad
    max_seqs = 8
    # The conditional (decode) form.
    assert not msa_indexer.is_prefill_step(g * t, max_seqs, g * _DECODE_ROWS)
    seq_lens = ctx + q_lens
    logical = -(-seq_lens // (dcp * page))
    # As served, block-table rows far wider than the contexts (the kernels'
    # page groups span 32 to 256 columns).
    pps = 256
    # The kernels' DMA waits name up to 256 pages of the cache.
    num_pages = max(int(logical.sum()) + 2, 320)
    tables = np.zeros((max_seqs, pps), np.int32)
    perm = rng.permutation(np.arange(1, num_pages))
    at = 0
    for j in range(reqs):
        tables[j, : logical[j]] = perm[at : at + logical[j]]
        at += logical[j]
    sl = np.zeros(max_seqs, np.int32)
    sl[:reqs] = seq_lens
    cu = np.full(max_seqs + 1, t - pad, np.int32)
    cu[: reqs + 1] = np.concatenate([[0], np.cumsum(q_lens)])
    dist = np.array([0, 0, reqs], np.int32)
    kv = jnp.asarray(
        rng.integers(0, 256, (num_pages, page // 8, 4, 2 * g * d), np.uint8)
    )
    # Coarse scales: many exactly tied block scores.
    nib = rng.integers(0, 16, (num_pages, page, d), np.uint8)
    scale = (rng.integers(1, 4, (num_pages, page)) / 16).astype(np.float32)
    idx = msa_fp4.pack_rows(jnp.asarray(nib), jnp.asarray(scale))
    sc = jnp.asarray(
        rng.uniform(0.02, 0.1, (num_pages, msa_fp4.SCALE_ROWS, page)), jnp.float32
    )
    iq = jnp.asarray(rng.standard_normal((t, g, d)), jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((t, g, d)), jnp.bfloat16)
    ik = jnp.asarray(rng.standard_normal((t, d)), jnp.bfloat16)
    meta = [jnp.asarray(x) for x in (sl, tables.reshape(-1), cu, dist)]
    outs = []
    for min_tokens in (1 << 30, 1):
        monkeypatch.setattr(msa_dcp, "_TILE_PICKS_MIN_TOKENS", min_tokens)
        monkeypatch.setattr(msa_dcp, "_TILE_PICKS_ONE_CLASS_MIN_TOKENS", min_tokens)
        for rank in (0, 5):
            out = msa_dcp.msa_write_and_candidates_dcp(
                k, k, iq, ik, kv, idx, *meta, topk=topk, init_blocks=0,
                local_blocks=1, rank=rank, dcp=dcp, scale_cache=sc, interpret=True,
                decode_rows=_DECODE_ROWS,
            )  # fmt: skip
            outs.append(np.asarray(out[-1]))
    assert len(tiled) == 2
    assert outs[0].shape == (t, g * 2 * topk)
    # "oneclass" scores a long request in decode tiles, which the two paths
    # pad differently (scores may move by an ulp): its tokens are left out.
    keep = np.ones(t, bool)
    if decode_opt:
        for j in np.flatnonzero(q_lens > _DECODE_ROWS):
            keep[cu[j] : cu[j + 1]] = False
    for gathered, tile in zip(outs[:2], outs[2:]):
        np.testing.assert_array_equal(
            tile[keep].view(np.uint32), gathered[keep].view(np.uint32)
        )


@pytest.mark.parametrize("pair", [2, 1])
@pytest.mark.parametrize("live_rows", [1000, 640])
def test_live_tail_matches_full(live_rows, pair):
    """`decode_candidates_packed(live_rows=, static_rows=)`: blocks past the
    static ones, picked in the traced loop (whole pairs and a lone block, or
    one block at a time as `_tile_candidates` runs them), equal the
    all-blocks call on every live row."""
    rng = np.random.default_rng(live_rows)
    rows, cols, dcp, rank = 1024, 256, 8, 3
    scores = jnp.asarray(
        (np.round(rng.standard_normal((rows, 1, cols)) * 4) / 4).astype(np.float32)
    )
    pos = jnp.asarray(rng.integers(0, cols * dcp * 128, rows), jnp.int32)
    kw = dict(
        block_size=128, topk=16, init_blocks=1, local_blocks=1, rank=rank, dcp=dcp,
        depth=6, interpret=True,
    )  # fmt: skip
    full = np.asarray(msa_dcp.decode_candidates_packed(scores, pos, **kw))
    live = np.asarray(
        msa_dcp.decode_candidates_packed(
            scores,
            pos,
            live_rows=jnp.int32(live_rows),
            static_rows=128,
            pair=pair,
            **kw,
        )
    )
    np.testing.assert_array_equal(
        live[:live_rows].view(np.uint32), full[:live_rows].view(np.uint32)
    )


@pytest.mark.parametrize("ordered", [True, False])
def test_token_rows_match_gather(ordered):
    rng = np.random.default_rng(int(ordered))
    picks = jnp.asarray(rng.standard_normal((96, 32)), jnp.float32)
    pad_row = 70
    at = np.arange(64, dtype=np.int32)
    at[56:] = pad_row  # padding tokens
    if not ordered:
        at[8:40] += 3  # a request's rows starting mid-tile
    at = jnp.asarray(at)
    got = msa_dcp._token_rows(picks, at, jnp.int32(pad_row))
    np.testing.assert_array_equal(np.asarray(got), np.asarray(picks[at]))


@pytest.mark.parametrize("tokens", [16, 48, 256])
def test_token_major_q_rows_match_xla(tokens):
    rng = np.random.default_rng(tokens)
    iq = jnp.asarray(rng.standard_normal((tokens, 4, 128)), jnp.bfloat16)
    got = msa_dcp.token_major_q_rows(iq, 64, interpret=True)
    ref = jnp.pad(iq.reshape(tokens * 4, 128).astype(jnp.float32), ((0, 64), (0, 0)))
    np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))
