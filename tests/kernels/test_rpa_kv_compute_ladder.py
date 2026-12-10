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
"""RPA v3's single-chunk blocks (DECODE's default) compute at the smallest
`get_kv_compute_ladder` size that covers their valid keys. Checked against the
reference at context lengths on and around every rung of the ladder."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel as K


@pytest.mark.parametrize(
    "bkv_csz, row_align, num_kv_heads, expected",
    [
        (8192, 128, 1, (1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192)),
        (8192, 128, 2, (2048, 4096, 6144, 8192)),
        (4096, 128, 8, (4096,)),
        (512, 128, 1, (128, 256, 384, 512)),
        (256, 128, 1, (128, 256)),
        (128, 128, 1, (128,)),
        (1536, 256, 1, (256, 512, 768, 1024, 1280, 1536)),
        (128, 32, 1, (32, 64, 96, 128)),
    ],
)
def test_kv_compute_ladder(bkv_csz, row_align, num_kv_heads, expected):
    ladder = K.get_kv_compute_ladder(bkv_csz, row_align, num_kv_heads)
    assert ladder == expected
    assert all(size % row_align == 0 for size in ladder)


@pytest.mark.tpu_test
def test_decode_matches_reference_on_every_ladder_rung():
    if jax.default_backend() != "tpu":
        pytest.skip("Requires TPU backend.")
    rng = np.random.default_rng(0)
    dtype = jnp.bfloat16
    num_q_heads, num_kv_heads, head_dim = 12, 1, 128
    page_size, pages_per_seq = 128, 16
    max_kv = page_size * pages_per_seq
    ladder = K.get_kv_compute_ladder(max_kv, page_size, num_kv_heads)
    # Each rung exactly, one past it, and the shortest context.
    kv_lens = sorted({1, *ladder, *(n + 1 for n in ladder[:-1])})
    num_seqs = len(kv_lens)
    total_pages = num_seqs * pages_per_seq
    sm_scale = head_dim**-0.5

    def r(*shape):
        return jnp.asarray(rng.standard_normal(shape, dtype=np.float32), dtype)

    q = r(num_seqs, num_q_heads, head_dim)
    k = r(num_seqs, num_kv_heads, head_dim)
    v = r(num_seqs, num_kv_heads, head_dim)
    cache_shape = K.get_kv_cache_shape(
        total_pages, page_size, num_kv_heads, head_dim, dtype
    )
    cache = r(*cache_shape)
    args = (
        jnp.asarray(kv_lens, jnp.int32),
        jnp.asarray(rng.permutation(total_pages), jnp.int32),
        jnp.arange(num_seqs + 1, dtype=jnp.int32),
        jnp.asarray([num_seqs] * 3, jnp.int32),
    )
    block_sizes = K.get_default_block_sizes(
        dtype,
        dtype,
        num_q_heads,
        num_kv_heads,
        head_dim,
        page_size,
        num_seqs,
        num_seqs,
        pages_per_seq,
        case=K.RpaCase.DECODE,
    )
    assert block_sizes["bkv_sz"] == block_sizes["bkv_csz"] == max_kv

    def run(fn):
        out, _ = fn(
            jnp.copy(q),
            jnp.copy(k),
            jnp.copy(v),
            jnp.copy(cache),
            *args,
            sm_scale=sm_scale,
        )
        return np.asarray(out.astype(jnp.float32))

    out = run(K.ragged_paged_attention)
    ref = run(K.ref_ragged_paged_attention)
    np.testing.assert_allclose(out, ref, atol=2e-2, rtol=0)
