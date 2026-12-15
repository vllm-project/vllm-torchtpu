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
"""MiniMax M3 MSA (kernels/msa.py) against a float64 reference of the
indexer and block-sparse attention of HF's MiniMaxM3VLIndexer."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa

HK, GROUP, D = 2, 2, 16
BLOCK, TOPK, LOCAL = 4, 3, 1
# Context capacity per request, in tokens.
MAX_TOKENS = 48
SCALE = D**-0.5


def _reference(q, iq, ik, k, v, pos):
    """MSA output [H, D] of one token at ``pos`` over its request's rows."""
    ctx = np.arange(pos + 1)
    out = np.zeros((HK * GROUP, D))
    for h in range(HK):
        scores = ik[ctx] @ iq[h]
        nblocks = pos // BLOCK + 1
        block_scores = np.array(
            [scores[b * BLOCK : (b + 1) * BLOCK].max() for b in range(nblocks)]
        )
        block_scores[max(0, nblocks - LOCAL) :] = np.inf
        keep_blocks = np.argsort(-block_scores, kind="stable")[:TOPK]
        keep = np.isin(ctx // BLOCK, keep_blocks)
        for g in range(GROUP):
            head = h * GROUP + g
            logits = (k[ctx, h] @ q[head]) * SCALE
            logits = np.where(keep, logits, -np.inf)
            p = np.exp(logits - logits.max())
            out[head] = (p / p.sum()) @ v[ctx, h]
    return out


def _case(rng, page):
    """Three requests in one step: a prefix-cached chunk, a decode and a new
    prefill that crosses TOPK * BLOCK, plus padding tokens."""
    # (cached tokens, new tokens) per request.
    reqs = [(24, 6), (40, 1), (0, 14)]
    pages_per_req = MAX_TOKENS // page
    num_pages = 1 + len(reqs) * pages_per_req
    tables = 1 + rng.permutation(num_pages - 1).reshape(len(reqs), pages_per_req)
    # Unwritten slots hold NaN: MSA must never read them.
    main = np.full((num_pages, page, HK, 2, D), np.nan)
    index = np.full((num_pages, page, HK, 2, D), np.nan)
    toks = {"q": [], "iq": [], "ik": [], "pos": [], "want": []}
    for r, (cached, new) in enumerate(reqs):
        n = cached + new
        k, v = rng.normal(size=(2, n, HK, D))
        ik = rng.normal(size=(n, D))
        q = rng.normal(size=(new, HK * GROUP, D))
        iq = rng.normal(size=(new, HK, D))
        for p in range(n):
            page_id, slot = tables[r, p // page], p % page
            main[page_id, slot, :, 0], main[page_id, slot, :, 1] = k[p], v[p]
            if p < cached:
                index[page_id, slot, 0, 0] = ik[p]
        for t in range(new):
            p = cached + t
            toks["q"].append(q[t])
            toks["iq"].append(iq[t])
            toks["ik"].append(ik[p])
            toks["pos"].append(p)
            toks["want"].append(_reference(q[t], iq[t], ik, k, v, p))
    lens = [new for _, new in reqs]
    qsl = np.concatenate([[0], np.cumsum(lens)])
    return {
        "page": page,
        "tables": tables,
        "main": main,
        "index": index,
        "qsl": qsl,
        "seq_lens": np.array([c + n for c, n in reqs]),
        **{key: np.array(val) for key, val in toks.items()},
    }


@pytest.mark.parametrize("page", [2, BLOCK])
@pytest.mark.parametrize(("token_chunk", "mixed_chunk"), [(4, 2), (32, 8), (32, 32)])
def test_msa_matches_reference(page, token_chunk, mixed_chunk):
    case = _case(np.random.default_rng(0), page)
    pad = 3
    num_real = case["pos"].shape[0]

    def padded(x):
        return np.concatenate([x, np.zeros((pad, *x.shape[1:]), x.dtype)])

    want = case["want"]
    # dense_out carries the reference for tokens MSA leaves dense.
    dense_out = padded(np.where(case["pos"][:, None, None] < TOPK * BLOCK, want, 7.0))
    f32 = jnp.float32
    out, index_pool = msa.msa_attention(
        q=jnp.asarray(padded(case["q"]), f32),
        index_q=jnp.asarray(padded(case["iq"]), f32),
        index_k=jnp.asarray(padded(case["ik"]), f32),
        dense_out=jnp.asarray(dense_out, f32),
        positions=jnp.asarray(padded(case["pos"]), jnp.int32),
        query_start_loc=jnp.asarray(case["qsl"], jnp.int32),
        seq_lens=jnp.asarray(case["seq_lens"], jnp.int32),
        block_tables=jnp.asarray(case["tables"].reshape(-1), jnp.int32),
        main_pool=jnp.asarray(case["main"], f32),
        index_pool=jnp.asarray(case["index"], f32),
        num_kv_heads=HK,
        block_size=BLOCK,
        topk_blocks=TOPK,
        local_blocks=LOCAL,
        scale=SCALE,
        token_chunk=token_chunk,
        kv_tile=2 * BLOCK,
        mixed_chunk=mixed_chunk,
        mixed_kv_tile=3 * BLOCK,
    )
    out = np.asarray(out)
    assert np.isfinite(out[:num_real]).all()
    np.testing.assert_allclose(out[:num_real], want, rtol=2e-5, atol=2e-5)
    # The new index keys landed in their slots.
    index_pool = np.asarray(index_pool)
    req = np.searchsorted(case["qsl"][1:], np.arange(num_real), side="right")
    for t, (r, p) in enumerate(zip(req, case["pos"])):
        page_id = case["tables"][r, p // page]
        np.testing.assert_array_equal(
            index_pool[page_id, p % page, 0, 0], case["ik"][t].astype(np.float32)
        )


def test_dense_tokens_skip_msa():
    """A step whose tokens all see at most TOPK blocks returns dense_out."""
    rng = np.random.default_rng(1)
    num_tokens = 5
    pool = jnp.zeros((4, BLOCK, HK, 2, D), jnp.float32)
    dense_out = jnp.asarray(rng.normal(size=(num_tokens, HK * GROUP, D)), jnp.float32)
    out, _ = msa.msa_attention(
        q=jnp.zeros_like(dense_out),
        index_q=jnp.zeros((num_tokens, HK, D), jnp.float32),
        index_k=jnp.zeros((num_tokens, D), jnp.float32),
        dense_out=dense_out,
        positions=jnp.arange(num_tokens, dtype=jnp.int32),
        query_start_loc=jnp.asarray([0, num_tokens], jnp.int32),
        seq_lens=jnp.asarray([num_tokens], jnp.int32),
        block_tables=jnp.asarray([1, 2, 3], jnp.int32),
        main_pool=pool,
        index_pool=pool,
        num_kv_heads=HK,
        block_size=BLOCK,
        topk_blocks=TOPK,
        local_blocks=LOCAL,
        scale=SCALE,
    )
    np.testing.assert_array_equal(np.asarray(out), np.asarray(dense_out))


def test_msa_jits():
    """The kernel traces with every shape static, as the jax_op runs it."""
    case = _case(np.random.default_rng(2), BLOCK)
    fn = jax.jit(
        msa.msa_attention,
        static_argnames=(
            "num_kv_heads",
            "block_size",
            "topk_blocks",
            "local_blocks",
            "scale",
            "token_chunk",
            "kv_tile",
            "mixed_chunk",
            "mixed_kv_tile",
        ),
    )
    out, _ = fn(
        q=jnp.asarray(case["q"], jnp.bfloat16),
        index_q=jnp.asarray(case["iq"], jnp.bfloat16),
        index_k=jnp.asarray(case["ik"], jnp.bfloat16),
        dense_out=jnp.zeros(case["q"].shape, jnp.bfloat16),
        positions=jnp.asarray(case["pos"], jnp.int32),
        query_start_loc=jnp.asarray(case["qsl"], jnp.int32),
        seq_lens=jnp.asarray(case["seq_lens"], jnp.int32),
        block_tables=jnp.asarray(case["tables"].reshape(-1), jnp.int32),
        main_pool=jnp.asarray(np.nan_to_num(case["main"]), jnp.bfloat16),
        index_pool=jnp.asarray(np.nan_to_num(case["index"]), jnp.bfloat16),
        num_kv_heads=HK,
        block_size=BLOCK,
        topk_blocks=TOPK,
        local_blocks=LOCAL,
        scale=SCALE,
        token_chunk=8,
        kv_tile=2 * BLOCK,
        mixed_chunk=4,
        mixed_kv_tile=BLOCK,
    )
    assert out.dtype == jnp.bfloat16
    assert np.isfinite(np.asarray(out, np.float32)).all()


def test_page_larger_than_block_refused():
    pool = jnp.zeros((2, 2 * BLOCK, HK, 2, D), jnp.float32)
    with pytest.raises(NotImplementedError, match="block-size"):
        msa.msa_attention(
            q=jnp.zeros((1, HK * GROUP, D), jnp.float32),
            index_q=jnp.zeros((1, HK, D), jnp.float32),
            index_k=jnp.zeros((1, D), jnp.float32),
            dense_out=jnp.zeros((1, HK * GROUP, D), jnp.float32),
            positions=jnp.zeros((1,), jnp.int32),
            query_start_loc=jnp.asarray([0, 1], jnp.int32),
            seq_lens=jnp.asarray([1], jnp.int32),
            block_tables=jnp.asarray([1], jnp.int32),
            main_pool=pool,
            index_pool=pool,
            num_kv_heads=HK,
            block_size=BLOCK,
            topk_blocks=TOPK,
            local_blocks=LOCAL,
            scale=SCALE,
        )
