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
"""RPA v3's DECODE kernel computes DECODE_SEQS_PER_STEP sequences per step and
fetches each step's KV blocks DECODE_KV_SLOTS - 1 steps ahead through a ring of
slots. Checked against the reference, outputs and the updated cache, for fewer
sequences than one step or the ring holds, a last step with fewer sequences, a
few laps of the ring, and context lengths on and around page boundaries, paired
across compute chunk sizes."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel as K


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "num_seqs", [1, 2, 3, K.DECODE_KV_SLOTS * K.DECODE_SEQS_PER_STEP, 7, 13]
)
# A compute chunk smaller than the block keeps the double buffer.
@pytest.mark.parametrize("bkv_csz_div", [1, 2])
# Two sequences per step only in programs without shared code functions.
@pytest.mark.parametrize("no_code_functions_max_tokens", ["0", "64"])
def test_decode_kv_ring_matches_reference(
    num_seqs, bkv_csz_div, no_code_functions_max_tokens, monkeypatch
):
    if jax.default_backend() != "tpu":
        pytest.skip("Requires TPU backend.")
    monkeypatch.setenv("TPU_NO_CODE_FUNCTIONS_MAX_TOKENS", no_code_functions_max_tokens)
    jax.clear_caches()  # the ring is chosen at trace time
    rng = np.random.default_rng(num_seqs)
    dtype = jnp.bfloat16
    num_q_heads, num_kv_heads, head_dim = 12, 1, 128
    page_size, pages_per_seq = 128, 8
    kv_lens = [1, 128, 129, 1000, 1024, 513, 255, 900, 7, 640, 384, 1023, 2]
    kv_lens = kv_lens[:num_seqs]
    total_pages = 128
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
    page_indices = rng.permutation(total_pages)[: num_seqs * pages_per_seq]
    args = (
        jnp.asarray(kv_lens, jnp.int32),
        jnp.asarray(page_indices, jnp.int32),
        jnp.arange(num_seqs + 1, dtype=jnp.int32),
        jnp.asarray([num_seqs] * 3, jnp.int32),
    )

    # One block covers a sequence, which is what selects the ring.
    max_kv = pages_per_seq * page_size
    ring_blocks = {"d_block_sizes": (1, max_kv, 1, max_kv // bkv_csz_div)}

    def run(fn, **kwargs):
        out, new_cache = fn(
            jnp.copy(q),
            jnp.copy(k),
            jnp.copy(v),
            jnp.copy(cache),
            *args,
            sm_scale=sm_scale,
            **kwargs,
        )
        return np.asarray(out.astype(jnp.float32)), np.asarray(
            new_cache.astype(jnp.float32)
        )

    out, new_cache = run(K.ragged_paged_attention, **ring_blocks)
    ref_out, ref_cache = run(K.ref_ragged_paged_attention)
    np.testing.assert_allclose(out, ref_out, atol=2e-2, rtol=0)
    np.testing.assert_array_equal(new_cache, ref_cache)
