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
"""RPA v3 run one block of query rows at a time on `query_rows_metadata`:
the cut against a brute-force reference, and the calls against one call
over the whole bucket at the served mixed-step shapes."""

import random

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel as K
from vllm_torchtpu.kernels.ragged_paged_attention.v3.query_rows import (
    query_rows_metadata,
)

MAX_SEQS, PAGES_PER_SEQ = 32, 64


def _metadata(
    q_lens, contexts, num_decode, pages, num_verify=0, pad_cu_with_zeros=False
):
    n = len(q_lens)
    cu = np.concatenate([[0], np.cumsum(q_lens)]).tolist()
    cu += [0 if pad_cu_with_zeros else cu[-1]] * (MAX_SEQS - n)
    kv_lens = [c + q for c, q in zip(contexts, q_lens)] + [0] * (MAX_SEQS - n)
    dist = [num_decode, num_decode + num_verify, n]
    return tuple(jnp.asarray(x, jnp.int32) for x in (kv_lens, pages, cu, dist))


def test_query_rows_metadata_matches_brute_force():
    rng = random.Random(0)
    tokens, num_blocks = 8192, 4
    rows = tokens // num_blocks
    cut = jax.jit(query_rows_metadata, static_argnames=("lo", "rows"))
    for _ in range(200):
        num_decode = rng.randint(0, 20)
        # Verify windows: a fixed-length segment after the decodes.
        num_verify = rng.randint(0, 4)
        window = rng.choice([2, 4, 8])
        q_lens = (
            [1] * num_decode
            + [window] * num_verify
            + [rng.randint(1, 5000) for _ in range(rng.randint(0, 3))]
        )
        while sum(q_lens) > tokens:
            longest = q_lens.index(max(q_lens))
            q_lens[longest] //= 2
        contexts = [rng.randint(0, 3000) for _ in q_lens]
        pages = np.asarray(
            [rng.randint(1, 1000) for _ in range(MAX_SEQS * PAGES_PER_SEQ)]
        )
        md = _metadata(
            q_lens, contexts, num_decode, pages, num_verify, rng.random() < 0.5
        )
        cu = np.asarray(md[2]).tolist()
        for b in range(num_blocks):
            lo, hi = b * rows, (b + 1) * rows
            kv_lens, got_pages, got_cu, dist = (
                np.asarray(x) for x in cut(*md, lo=lo, rows=rows)
            )
            reqs = [r for r in range(len(q_lens)) if cu[r] < hi and cu[r + 1] > lo]
            assert dist[2] == len(reqs)
            got_pages = got_pages.reshape(MAX_SEQS, PAGES_PER_SEQ)
            for s, r in enumerate(reqs):
                end = min(cu[r + 1], hi)
                assert got_cu[s] == max(cu[r], lo) - lo
                assert got_cu[s + 1] == end - lo
                assert kv_lens[s] == contexts[r] + q_lens[r] - (cu[r + 1] - end)
                np.testing.assert_array_equal(
                    got_pages[s], pages.reshape(MAX_SEQS, -1)[r]
                )
            assert not kv_lens[len(reqs) :].any()
            assert not got_pages[len(reqs) :].any()
            # Only requests whole in the rows keep their fixed-length segment.
            cut_first = bool(reqs) and cu[reqs[0]] < lo
            for i, end in enumerate((num_decode, num_decode + num_verify)):
                whole = sum(r < end and cu[r + 1] <= hi for r in reqs)
                assert dist[i] == (0 if cut_first else whole)


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "prompts",
    [[(4958, 0)], [(4958, 0), (3207, 1751)]],
    ids=["one-prompt", "two-prompts"],
)
def test_row_block_calls_match_one_call(prompts):
    """20 decode rows and prefill chunks in the 8192 bucket, as the served
    mixed step runs them: four row-block calls give the whole call's output
    and KV cache, bit for bit (each query row sees the same keys in the same
    KV blocks; only the grouping of query rows into calls differs)."""
    if jax.default_backend() != "tpu":
        pytest.skip("Requires TPU backend.")
    rng = np.random.default_rng(len(prompts))
    dtype = jnp.bfloat16
    num_q_heads, num_kv_heads, head_dim, page_size = 12, 1, 128, 128
    tokens, num_blocks = 8192, 4
    num_decode = 20
    q_lens = [1] * num_decode + [q for q, _ in prompts]
    contexts = [5396] * num_decode + [prefix for _, prefix in prompts]
    total_pages = MAX_SEQS * PAGES_PER_SEQ
    md = _metadata(q_lens, contexts, num_decode, rng.permutation(total_pages))

    def r(*shape):
        return jnp.asarray(rng.standard_normal(shape, dtype=np.float32), dtype)

    q = r(tokens, num_q_heads, head_dim)
    k = r(tokens, num_kv_heads, head_dim)
    v = r(tokens, num_kv_heads, head_dim)
    cache = r(
        *K.get_kv_cache_shape(total_pages, page_size, num_kv_heads, head_dim, dtype)
    )

    def call(q, k, v, cache, metadata):
        return K.ragged_paged_attention(
            jnp.copy(q),
            jnp.copy(k),
            jnp.copy(v),
            jnp.copy(cache),
            *metadata,
            sm_scale=head_dim**-0.5,
        )

    want, want_cache = call(q, k, v, cache, md)
    rows = tokens // num_blocks
    got, got_cache = [], cache
    for b in range(num_blocks):
        sl = slice(b * rows, (b + 1) * rows)
        metadata = query_rows_metadata(*md, lo=b * rows, rows=rows)
        out, got_cache = call(q[sl], k[sl], v[sl], got_cache, metadata)
        got.append(out)
    real = sum(q_lens)
    got_out = np.asarray(jnp.concatenate(got)[:real].astype(jnp.float32))
    np.testing.assert_array_equal(got_out, np.asarray(want[:real].astype(jnp.float32)))
    assert np.array_equal(np.asarray(got_cache), np.asarray(want_cache))
