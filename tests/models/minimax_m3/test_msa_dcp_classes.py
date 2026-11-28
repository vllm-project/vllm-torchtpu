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
"""DCP candidates of a prefill-sized step, picked per indexer tile class,
against the token-order path (interpret mode)."""

import jax.numpy as jnp
import numpy as np
import pytest

from tests.models.minimax_m3.packing import pack
from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp, msa_fp4, msa_indexer

PAGE = 128
HEAD_DIM = 128
TOPK = 16


def _caches(dtype, num_pages, rng, heads=1):
    if dtype == "int4":
        kv = msa_fp4.pack_rows(
            jnp.asarray(
                rng.integers(0, 16, (num_pages, PAGE, heads * 2 * HEAD_DIM)), jnp.uint8
            )
        )
        index = msa_fp4.pack_rows(
            jnp.asarray(rng.integers(0, 16, (num_pages, PAGE, HEAD_DIM)), jnp.uint8),
            jnp.asarray(rng.uniform(0.5, 1.5, (num_pages, HEAD_DIM)), jnp.float32),
        )
        scales = jnp.asarray(rng.uniform(0.5, 1.5, (num_pages, 8, PAGE)), jnp.float32)
        return kv, index, scales
    kv = pack(rng.standard_normal((num_pages, PAGE, heads * 2 * HEAD_DIM)), dtype)
    index = pack(rng.standard_normal((num_pages, PAGE, HEAD_DIM)), dtype)
    return kv, index, None


@pytest.mark.parametrize(
    "dtype,rank,dcp,heads,pages_per_seq",
    [
        (jnp.bfloat16, 0, 2, 1, 16),
        (jnp.bfloat16, 1, 2, 1, 16),
        (jnp.float8_e4m3fn, 0, 2, 1, 16),
        (jnp.float8_e4m3fn, 1, 2, 1, 16),
        ("int4", 0, 2, 1, 16),
        ("int4", 1, 2, 1, 16),
        # DCP 8 at 4 KV heads: the heads fold into the query rows.
        (jnp.float8_e4m3fn, 5, 8, 4, 16),
        ("int4", 3, 8, 4, 16),
        # DCP 4 at 2 KV heads (the c64 mixed steps' shape).
        ("int4", 1, 4, 2, 16),
        # Over 256 pages per request: the decode rows score 256-page groups
        # (`msa.wide_page_groups`), the first request in two of them.
        (jnp.float8_e4m3fn, 1, 2, 1, 264),
        ("int4", 0, 2, 1, 264),
    ],
)
def test_class_candidates_match_token_order(
    dtype, rank, dcp, heads, pages_per_seq, monkeypatch
):
    rng = np.random.default_rng(rank)
    q_lens = [8, 9, 300]
    ctx_lens = [3000 if pages_per_seq <= 256 else 2 * PAGE * 260, 700, 2100]
    num_seqs = len(q_lens)
    max_num_seqs = num_seqs + 1
    num_real = sum(q_lens)
    num_tokens = num_real + 13
    assert msa_indexer.is_prefill_step(num_tokens * heads, max_num_seqs)
    num_pages = max_num_seqs * pages_per_seq + 1
    perm = rng.permutation(np.arange(1, num_pages))
    block_tables = perm[: max_num_seqs * pages_per_seq].astype(np.int32)
    seq_lens = np.zeros(max_num_seqs, np.int32)
    seq_lens[:num_seqs] = np.array(ctx_lens) + np.array(q_lens)
    cu_q = np.full(max_num_seqs + 1, num_real, np.int32)
    cu_q[: num_seqs + 1] = np.concatenate([[0], np.cumsum(q_lens)])
    dist = np.array([1, 2, num_seqs], np.int32)
    kv, index, scales = _caches(dtype, num_pages, rng, heads)
    x = [
        jnp.asarray(rng.standard_normal((num_tokens, heads, HEAD_DIM)), jnp.bfloat16)
        for _ in range(4)
    ]
    ik = jnp.asarray(rng.standard_normal((num_tokens, HEAD_DIM)), jnp.bfloat16)

    def run():
        return msa_dcp.msa_write_and_candidates_dcp(
            x[0],
            x[1],
            x[3],
            ik,
            kv,
            index,
            *(jnp.asarray(a) for a in (seq_lens, block_tables, cu_q, dist)),
            topk=TOPK,
            init_blocks=1,
            local_blocks=1,
            rank=rank,
            dcp=dcp,
            scale_cache=scales,
            interpret=True,
        )[-1]

    got = np.asarray(run())
    monkeypatch.setattr(msa_indexer, "is_prefill_step", lambda *_: False)
    want = np.asarray(run())
    np.testing.assert_array_equal(got[:num_real], want[:num_real])


@pytest.mark.parametrize("num_tokens,heads", [(1000, 2), (7680, 2), (40, 4), (37, 2)])
def test_fold_rotated_queries_match_xla(num_tokens, heads):
    rng = np.random.default_rng(num_tokens)
    q = jnp.asarray(
        3 * rng.standard_normal((num_tokens, heads, HEAD_DIM)), jnp.bfloat16
    )
    pad = 512
    want = jnp.pad(
        msa_fp4.rotate_queries(q)
        .reshape(num_tokens * heads, HEAD_DIM)
        .astype(jnp.float32),
        ((0, pad), (0, 0)),
    )
    got = msa_dcp.fold_rotated_queries(q, pad, interpret=True)
    np.testing.assert_array_equal(
        np.asarray(got).view(np.uint32), np.asarray(want).view(np.uint32)
    )


@pytest.mark.parametrize("heads", [1, 2, 4])
@pytest.mark.parametrize("num_tokens,tight", [(640, False), (1000, False), (640, True)])
def test_unfold_candidates_matches_column_gather(heads, num_tokens, tight):
    """`msa_dcp.unfold_candidates` against each folded row's column, read
    directly: requests of varied lengths in two classes, runs of requests
    that share a shift, padding rows past the last request, and (`tight`)
    tables ending in a partial lane column that holds picks, as row-major
    picks may."""
    rng = np.random.default_rng(heads * num_tokens)
    q_lens = [8] * 6 + list(rng.integers(1, 9, 10)) + [130, 3, 250]
    cu = np.concatenate([[0], np.cumsum(q_lens)])
    num_real = cu[-1]
    assert num_real < num_tokens
    lo, hi = heads * cu[:-1], heads * cu[1:]
    req_class = np.array([q > 64 for q in q_lens], np.int32)
    # Each class's requests in order, at aligned starts as `_class_scores`
    # tiles them (requests 0-5 share one shift), and padded columns after.
    shift = np.zeros(len(q_lens), np.int64)
    widths = []
    for c in (0, 1):
        reqs = np.flatnonzero(req_class == c)
        cols = [-(-(hi[r] - lo[r] // 8 * 8) // 64) * 64 for r in reqs]
        col = 64 if tight and sum(cols) % 128 == 0 else 0
        for r, n in zip(reqs, cols):
            shift[r] = col - lo[r] // 8 * 8
            col += n
        widths.append(col if tight else -(-col // 128) * 128 + 128)
    picks = [
        (
            rng.standard_normal((TOPK, w)).astype(np.float32),
            rng.integers(-1, 5000, (TOPK, w)).astype(np.int32),
        )
        for w in widths
    ]
    got = np.asarray(
        msa_dcp.unfold_candidates(
            [tuple(jnp.asarray(x) for x in p) for p in picks],
            jnp.asarray(req_class),
            jnp.asarray(lo, jnp.int32),
            jnp.asarray(hi, jnp.int32),
            jnp.asarray(shift, jnp.int32),
            heads=heads,
            num_tokens=num_tokens,
            interpret=True,
        )
    )
    want = np.concatenate(
        [np.full((TOPK, num_tokens), -np.inf), np.full((TOPK, num_tokens), -1.0)]
    )
    want = np.tile(want, (heads, 1)).astype(np.float32)
    for r in range(len(q_lens)):
        s, b = picks[req_class[r]]
        for f in range(lo[r], hi[r]):
            t, h = divmod(f, heads)
            col = f + shift[r]
            want[2 * TOPK * h : 2 * TOPK * (h + 1), t] = np.concatenate(
                [s[:, col], b[:, col].astype(np.float32)]
            )
    np.testing.assert_array_equal(got, want)
