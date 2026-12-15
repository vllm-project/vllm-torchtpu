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
"""RPA v3's decode stage against the reference: output and KV cache write-back.

Decode rows walk page-aligned blocks (a sliding-window row starts at the page of
its first key in the window) through a ring of KV buffers. The rows' kv_lens put
windows on both sides of page and block boundaries, and the block sizes cover one
block per row, several blocks and compute chunks per row, and blocks too large
for the prefetch ring (double buffering).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel as K

KV_LENS = [1, 63, 64, 65, 300, 513, 700, 1023, 1500]


def _require_tpu() -> None:
    if jax.default_backend() != "tpu":
        pytest.skip(f"Requires TPU backend, found {jax.default_backend()!r}.")


@pytest.mark.tpu_test
@pytest.mark.parametrize("sliding_window", [None, 100, 512])
@pytest.mark.parametrize("page_size", [16, 64])
@pytest.mark.parametrize(
    "d_block_pages",
    [
        None,  # the default decode blocks
        (2, 1),  # several blocks and compute chunks per row
        (64, 64),  # 4 x 6 MiB buffers at page 64, over VMEM / 4: double buffering
    ],
)
def test_decode_stage_matches_reference(sliding_window, page_size, d_block_pages):
    _require_tpu()
    rng = np.random.default_rng(0)
    dtype = jnp.bfloat16
    num_q_heads, num_kv_heads, head_dim = 8, 2, 128
    num_seqs = len(KV_LENS)
    pages_per_seq = -(-max(KV_LENS) // page_size)
    total_pages = num_seqs * pages_per_seq + 3
    sm_scale = head_dim**-0.5

    cache_shape = K.get_kv_cache_shape(
        total_pages, page_size, num_kv_heads, head_dim, dtype
    )
    cache = jnp.asarray(rng.standard_normal(cache_shape), dtype)
    # Each row gets its own pages, shuffled over the pool.
    page_indices = jnp.asarray(
        rng.permutation(total_pages)[: num_seqs * pages_per_seq], jnp.int32
    )
    q = jnp.asarray(rng.standard_normal((num_seqs, num_q_heads, head_dim)), dtype)
    k = jnp.asarray(rng.standard_normal((num_seqs, num_kv_heads, head_dim)), dtype)
    v = jnp.asarray(rng.standard_normal((num_seqs, num_kv_heads, head_dim)), dtype)
    kv_lens = jnp.asarray(KV_LENS, jnp.int32)
    cu_q_lens = jnp.arange(num_seqs + 1, dtype=jnp.int32)
    distribution = jnp.asarray([num_seqs] * 3, jnp.int32)

    kwargs = dict(sm_scale=sm_scale, sliding_window=sliding_window)
    block_kwargs = {}
    if d_block_pages is not None:
        bkv_pages, bkv_c_pages = d_block_pages
        block_kwargs["d_block_sizes"] = (
            1,
            bkv_pages * page_size,
            1,
            bkv_c_pages * page_size,
        )

    args = (q, k, v, cache, kv_lens, page_indices, cu_q_lens, distribution)
    # The kernel donates its inputs: give each call its own copies.
    ref_out, ref_cache = K.ref_ragged_paged_attention(
        *[jnp.copy(a) for a in args], **kwargs
    )
    out, new_cache = K.ragged_paged_attention(
        *[jnp.copy(a) for a in args], **kwargs, **block_kwargs
    )

    np.testing.assert_allclose(
        np.asarray(out, np.float32), np.asarray(ref_out, np.float32), atol=2e-2
    )
    np.testing.assert_array_equal(
        np.asarray(new_cache, np.float32), np.asarray(ref_cache, np.float32)
    )
