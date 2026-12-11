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
"""A small RPA v3 call whose DECODE ring pairs sequences writes the DECODE output
token-major to an output of its own and merges in the MIXED rows when there are
any. Checked against the reference for an odd last pair, mixed rows after it, no
DECODE rows at all, and padding tokens, which come out zero."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel as K
from vllm_torchtpu.kernels.ragged_paged_attention.v3.util import get_tpu_version


@pytest.mark.tpu_test
# (DECODE sequences, MIXED sequence's q tokens; 0: none), in 16 tokens.
@pytest.mark.parametrize(
    "num_decode, mixed_q_len", [(1, 0), (3, 0), (16, 0), (7, 5), (0, 9), (6, 10)]
)
def test_dense_decode_out_matches_reference(num_decode, mixed_q_len, monkeypatch):
    if jax.default_backend() != "tpu":
        pytest.skip("Requires TPU backend.")
    if get_tpu_version() < 7:
        pytest.skip("The dense DECODE output is built on tpu7x and later.")
    monkeypatch.setenv("TPU_NO_CODE_FUNCTIONS_MAX_TOKENS", "64")
    jax.clear_caches()  # the ring is chosen at trace time
    rng = np.random.default_rng(num_decode * 100 + mixed_q_len)
    dtype = jnp.bfloat16
    num_tokens = max_num_seqs = 16
    num_q_heads, num_kv_heads, head_dim = 12, 1, 128
    page_size, pages_per_seq = 128, 8
    total_pages = max_num_seqs * pages_per_seq
    num_seqs = num_decode + (1 if mixed_q_len else 0)
    q_lens = [1] * num_decode + ([mixed_q_len] if mixed_q_len else [])
    kv_lens = np.zeros(max_num_seqs, np.int32)
    kv_lens[:num_seqs] = [900 + 13 * i for i in range(num_decode)] + (
        [300 + mixed_q_len] if mixed_q_len else []
    )
    cu_q_lens = np.zeros(max_num_seqs + 1, np.int32)
    cu_q_lens[1 : num_seqs + 1] = np.cumsum(q_lens)
    cu_q_lens[num_seqs + 1 :] = cu_q_lens[num_seqs]
    num_valid_tokens = int(cu_q_lens[num_seqs])

    def r(*shape):
        return jnp.asarray(rng.standard_normal(shape, dtype=np.float32), dtype)

    q = r(num_tokens, num_q_heads, head_dim)
    k = r(num_tokens, num_kv_heads, head_dim)
    v = r(num_tokens, num_kv_heads, head_dim)
    cache = r(
        *K.get_kv_cache_shape(total_pages, page_size, num_kv_heads, head_dim, dtype)
    )
    args = (
        jnp.asarray(kv_lens),
        jnp.asarray(rng.permutation(total_pages), jnp.int32),
        jnp.asarray(cu_q_lens),
        jnp.asarray([num_decode, num_decode, num_seqs], jnp.int32),
    )

    def run(fn):
        out, new_cache = fn(
            jnp.copy(q),
            jnp.copy(k),
            jnp.copy(v),
            jnp.copy(cache),
            *args,
            sm_scale=head_dim**-0.5,
        )
        return np.asarray(out.astype(jnp.float32)), np.asarray(
            new_cache.astype(jnp.float32)
        )

    out, new_cache = run(K.ragged_paged_attention)
    ref_out, ref_cache = run(K.ref_ragged_paged_attention)
    np.testing.assert_allclose(
        out[:num_valid_tokens], ref_out[:num_valid_tokens], atol=2e-2, rtol=0
    )
    np.testing.assert_array_equal(out[num_valid_tokens:], 0.0)
    np.testing.assert_array_equal(new_cache, ref_cache)
