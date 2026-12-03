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
"""Non-causal attention in the hd64 (head_dim 64) RPA kernel.

A non-causal query attends to all of its sequence's KV, which must stop at
`kv_len`: the last KV block also holds slots past the sequence's end.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel_hd64 as K64

pytestmark = pytest.mark.tpu_test

_HEAD_DIM, _Q_HEADS, _KV_HEADS, _PAGE, _BLOCK = 64, 8, 2, 128, 16


@pytest.mark.parametrize("stage", ["decode", "mixed", "prefill"])
@pytest.mark.parametrize(
    "kv_lens",
    [(1300, 2600, 3100), (1024, 2048, 3072)],
    ids=["unaligned", "aligned"],
)
def test_hd64_non_causal_matches_reference(stage, kv_lens):
    rng = np.random.default_rng(0)
    num_reqs, max_seqs = len(kv_lens), 8
    pages_per_seq = -(-max(kv_lens) // _PAGE)
    num_pages = max_seqs * pages_per_seq + 4

    def rand(shape):
        return jnp.asarray(rng.standard_normal(shape, dtype=np.float32))

    q = rand((128, _Q_HEADS, _HEAD_DIM))
    k = rand((128, _KV_HEADS, _HEAD_DIM))
    v = rand((128, _KV_HEADS, _HEAD_DIM))
    kv_cache = rand(
        K64.get_kv_cache_shape(num_pages, _PAGE, _KV_HEADS, _HEAD_DIM, jnp.float32)
    )
    pages = jnp.asarray(
        rng.permutation(num_pages)[: max_seqs * pages_per_seq], jnp.int32
    )
    lens = jnp.asarray(list(kv_lens) + [0] * (max_seqs - num_reqs), jnp.int32)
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
        **kwargs,
    )
    want, _ = K64.ref_ragged_paged_attention_hd64(
        q, k, v, kv_cache, lens, pages, cu_q, distribution, **kwargs
    )

    n = num_reqs * q_len
    got = np.asarray(out[:n], np.float32)
    want = np.asarray(want[:n], np.float32)
    rel = np.linalg.norm(got - want) / np.linalg.norm(want)
    # TPU matmuls run f32 at the default (bf16-pass) precision: ~2e-3 relative.
    assert rel < 5e-3, rel
