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
"""RPA v3's mixed stage: causal chunks that a query block sees whole skip the mask.

Chunks below a block's causal diagonal run without building a mask, and the masks
left use chunk-relative int16 positions. A sliding window wider than every sequence
drops no key but keeps every chunk on the masked, absolute-position path, so the two
calls must agree bit for bit. Rows place chunk starts and ends on and off compute
chunk and page boundaries; the page tables span less than and more than 32767 tokens.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel as K

# (q_len, kv_len): a chunk on a 512-token prefix, a one-token row, a fresh
# 513-token chunk, a chunk starting and ending inside compute chunks, a short
# chunk on a 1024-token prefix, a long fresh chunk.
ROWS = [(512, 1024), (1, 777), (513, 513), (1000, 2047), (130, 1154), (1500, 1500)]


def _require_tpu() -> None:
    if jax.default_backend() != "tpu":
        pytest.skip(f"Requires TPU backend, found {jax.default_backend()!r}.")


def _inputs(rows, pages_per_seq, page_size, num_kv_heads, rng):
    dtype = jnp.bfloat16
    num_q_heads, head_dim = 4 * num_kv_heads, 128
    num_seqs = len(rows)
    num_tokens = sum(q for q, _ in rows)
    pages_used = [-(-kv // page_size) for _, kv in rows]
    total_pages = sum(pages_used) + 3
    cache_shape = K.get_kv_cache_shape(
        total_pages, page_size, num_kv_heads, head_dim, dtype
    )
    cache = jnp.asarray(rng.standard_normal(cache_shape), dtype)
    page_indices = np.zeros((num_seqs, pages_per_seq), np.int32)
    perm = rng.permutation(total_pages)
    used = 0
    for r, n in enumerate(pages_used):
        page_indices[r, :n] = perm[used : used + n]
        used += n
    q = jnp.asarray(rng.standard_normal((num_tokens, num_q_heads, head_dim)), dtype)
    k = jnp.asarray(rng.standard_normal((num_tokens, num_kv_heads, head_dim)), dtype)
    v = jnp.asarray(rng.standard_normal((num_tokens, num_kv_heads, head_dim)), dtype)
    kv_lens = jnp.asarray([kv for _, kv in rows], jnp.int32)
    cu_q_lens = jnp.asarray(np.cumsum([0] + [q for q, _ in rows]), jnp.int32)
    distribution = jnp.asarray([0, 0, num_seqs], jnp.int32)
    return (
        q,
        k,
        v,
        cache,
        kv_lens,
        jnp.asarray(page_indices.reshape(-1)),
        cu_q_lens,
        distribution,
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("pages_per_seq", [32, 1024])  # 4096 / 131072 tokens
@pytest.mark.parametrize(
    "m_block_sizes", [(512, 2048, 128, 512), (256, 1024, 256, 256), (64, 512, 32, 256)]
)
@pytest.mark.parametrize("num_kv_heads", [1, 2])
def test_mixed_stage_unmasked_chunks_are_bit_exact(
    pages_per_seq, m_block_sizes, num_kv_heads
):
    _require_tpu()
    page_size = 128
    rng = np.random.default_rng(0)
    args = _inputs(ROWS, pages_per_seq, page_size, num_kv_heads, rng)
    kwargs = dict(
        sm_scale=128**-0.5,
        m_block_sizes=m_block_sizes,
        d_block_sizes=(1, 2048, 1, 2048),
    )
    # The kernel donates its inputs: give each call its own copies.
    out, cache = K.ragged_paged_attention(*[jnp.copy(a) for a in args], **kwargs)
    wide = pages_per_seq * page_size
    masked_out, masked_cache = K.ragged_paged_attention(
        *[jnp.copy(a) for a in args], sliding_window=wide, **kwargs
    )
    np.testing.assert_array_equal(
        np.asarray(out, np.float32), np.asarray(masked_out, np.float32)
    )
    np.testing.assert_array_equal(
        np.asarray(cache, np.float32), np.asarray(masked_cache, np.float32)
    )

    ref_out, ref_cache = K.ref_ragged_paged_attention(
        *[jnp.copy(a) for a in args], sm_scale=kwargs["sm_scale"]
    )
    # bf16 outputs a few ulps apart where they are large (seen: 0.031 near 2).
    np.testing.assert_allclose(
        np.asarray(out, np.float32),
        np.asarray(ref_out, np.float32),
        atol=2e-2,
        rtol=2e-2,
    )
    np.testing.assert_array_equal(
        np.asarray(cache, np.float32), np.asarray(ref_cache, np.float32)
    )
