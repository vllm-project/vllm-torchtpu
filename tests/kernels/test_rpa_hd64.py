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
"""Tests for the hd64 (head_dim 64) RPA kernel."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel_hd64 as K64

pytestmark = pytest.mark.tpu_test

_HEAD_DIM, _Q_HEADS, _KV_HEADS, _PAGE, _BLOCK = 64, 8, 2, 128, 16
# Explicit block sizes, so the test does not depend on the tuned table: KV
# blocks of 6 pages (768 tokens). 1024 and 1300 span two blocks and end inside
# the second; 3072 fills four blocks exactly.
_KV_PAGES_PER_BLOCK, _QUERIES_PER_BLOCK = 6, 16
_KV_LENS = (1024, 1300, 3072)


@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
@pytest.mark.parametrize("stage", ["decode", "mixed", "prefill"])
def test_hd64_non_causal_matches_reference(stage, dtype_name):
    # A non-causal query attends to all of its sequence's KV, which must stop at
    # `kv_len`: the last KV block also holds slots past the sequence's end.
    rng = np.random.default_rng(0)
    num_reqs, max_seqs = len(_KV_LENS), 8
    pages_per_seq = -(-max(_KV_LENS) // _PAGE)
    num_pages = max_seqs * pages_per_seq + 4

    dtype = getattr(jnp, dtype_name)

    def rand(shape):
        return jnp.asarray(rng.standard_normal(shape, dtype=np.float32), dtype)

    q = rand((128, _Q_HEADS, _HEAD_DIM))
    k = rand((128, _KV_HEADS, _HEAD_DIM))
    v = rand((128, _KV_HEADS, _HEAD_DIM))
    kv_cache = rand(
        K64.get_kv_cache_shape(num_pages, _PAGE, _KV_HEADS, _HEAD_DIM, dtype)
    )
    pages = jnp.asarray(
        rng.permutation(num_pages)[: max_seqs * pages_per_seq], jnp.int32
    )
    lens = jnp.asarray(list(_KV_LENS) + [0] * (max_seqs - num_reqs), jnp.int32)
    # One query per request in DECODE, a block of queries otherwise.
    q_len = 1 if stage == "decode" else _BLOCK
    cu_q = [i * q_len for i in range(num_reqs + 1)]
    cu_q = jnp.asarray(cu_q + [cu_q[-1]] * (max_seqs - num_reqs), jnp.int32)
    # Every request in one segment: DECODE, MIXED, or the fixed-length PREFILL.
    distribution = jnp.asarray(
        {
            "decode": [num_reqs, num_reqs, num_reqs],
            "mixed": [0, 0, num_reqs],
            "prefill": [0, num_reqs, num_reqs],
        }[stage],
        jnp.int32,
    )
    kwargs = dict(sm_scale=_HEAD_DIM**-0.5, use_causal_mask=False)

    out, _ = K64.ragged_paged_attention_hd64(
        q,
        k,
        v,
        kv_cache.copy(),  # donated
        lens,
        pages,
        cu_q,
        distribution,
        chunk_prefill_size=_BLOCK if stage == "prefill" else None,
        num_kv_pages_per_block=_KV_PAGES_PER_BLOCK,
        num_queries_per_block=_QUERIES_PER_BLOCK,
        **kwargs,
    )
    # Reference in f32, on the f32 cache layout (kv_packing=1: one head per
    # 32-bit word).
    f32_cache_shape = (*kv_cache.shape[:2], -1, 1, kv_cache.shape[-1])
    want, _ = K64.ref_ragged_paged_attention_hd64(
        q.astype(jnp.float32),
        k.astype(jnp.float32),
        v.astype(jnp.float32),
        kv_cache.astype(jnp.float32).reshape(f32_cache_shape),
        lens,
        pages,
        cu_q,
        distribution,
        **kwargs,
    )

    n = num_reqs * q_len
    got = np.asarray(out[:n], np.float32)
    want = np.asarray(want[:n], np.float32)
    rel = np.linalg.norm(got - want) / np.linalg.norm(want)
    # Measured on v7x: ~2.2e-3 (f32, whose matmuls run at the default bf16-pass
    # precision) and ~2.8e-3 (bf16). Without the kv_len bound: ~0.17.
    assert rel < (5e-3 if dtype_name == "float32" else 1e-2), rel
