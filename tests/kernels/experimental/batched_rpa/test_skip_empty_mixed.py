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
"""The empty MIXED pass is skipped at run time without changing results.

One compiled program serves an all-decode distribution (MIXED range empty, so
the MIXED schedule and attention kernels are skipped) and a mixed distribution
(MIXED kernels run). Both must match a numpy reference and leave every
protected KV-cache location bit-for-bit intact.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.experimental.batched_rpa import configs, wrapper

pytestmark = pytest.mark.tpu_test

_HEADS, _HEAD_DIM, _PAGE = 16, 256, 256
_MAX_SEQS = 8
_LAYOUT = configs.KVLayout.SEQ_ALONG_LANE


def _workload(q_lens, kv_lengths, seed):
    rng = np.random.default_rng(seed)
    pages_per_seq = (max(kv_lengths) + _PAGE - 1) // _PAGE + 1
    num_seqs = len(q_lens)
    total_tokens = sum(q_lens)
    cache_shape = wrapper.get_kv_cache_shape(
        _MAX_SEQS * pages_per_seq + 2,
        _PAGE,
        1,
        _HEAD_DIM,
        jnp.float8_e4m3fn,
        kv_layout=_LAYOUT,
    )

    def random_array(shape, dtype):
        return (rng.standard_normal(shape) * 0.5).astype(dtype)

    q = random_array((total_tokens, _HEADS, _HEAD_DIM), jnp.bfloat16)
    k = random_array((total_tokens, 1, _HEAD_DIM), jnp.float8_e4m3fn)
    v = random_array((total_tokens, 1, _HEAD_DIM), jnp.float8_e4m3fn)
    before = random_array(cache_shape, jnp.float8_e4m3fn)
    expected_cache = before.copy()
    page_table = rng.permutation(cache_shape[0])[: _MAX_SEQS * pages_per_seq]
    page_table = page_table.reshape(_MAX_SEQS, pages_per_seq).astype(np.int32)
    kv_lens = np.zeros(_MAX_SEQS, dtype=np.int32)
    kv_lens[:num_seqs] = kv_lengths
    cu_q_lens = np.full(_MAX_SEQS + 1, total_tokens, dtype=np.int32)
    cu_q_lens[: num_seqs + 1] = np.cumsum((0, *q_lens))
    reference = np.empty(q.shape, dtype=np.float32)
    protected = np.ones((cache_shape[0], _PAGE), dtype=bool)

    for seq, (q_len, kv_len) in enumerate(zip(q_lens, kv_lengths)):
        start, end = cu_q_lens[seq : seq + 2]
        history_len = kv_len - q_len
        # The partially filled final page beyond kv_len is scratch.
        tail = kv_len % _PAGE
        if tail:
            protected[page_table[seq, kv_len // _PAGE], tail:] = False
        for token, pos in enumerate(range(history_len, kv_len), start):
            page = page_table[seq, pos // _PAGE]
            expected_cache[page, :, :, :, pos % _PAGE] = np.stack(
                (k[token, 0], v[token, 0])
            ).reshape(2, _HEAD_DIM // 4, 4)
        logical_kv = np.stack(
            [
                expected_cache[
                    page_table[seq, pos // _PAGE], :, :, :, pos % _PAGE
                ].reshape(2, _HEAD_DIM)
                for pos in range(kv_len)
            ]
        ).astype(np.float32)
        scores = (
            np.einsum("qhd,kd->qhk", q[start:end].astype(np.float32), logical_kv[:, 0])
            * _HEAD_DIM**-0.5
        )
        visible = np.arange(kv_len)[None, :] <= history_len + np.arange(q_len)[:, None]
        scores = np.where(visible[:, None, :], scores, -np.inf)
        weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
        weights /= weights.sum(axis=-1, keepdims=True)
        reference[start:end] = np.einsum("qhk,kd->qhd", weights, logical_kv[:, 1])

    inputs = tuple(
        jnp.asarray(x)
        for x in (q, k, v, before, kv_lens, page_table.ravel(), cu_q_lens)
    )
    return inputs, reference, expected_cache, protected


def _check(output, cache, reference, expected_cache, protected, cu_q_lens, n):
    actual = np.asarray(output.astype(jnp.float32))
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, reference, atol=2e-3, rtol=2e-2)
    for seq in range(n):
        start, end = cu_q_lens[seq : seq + 2]
        rel = np.linalg.norm(actual[start:end] - reference[start:end]) / np.linalg.norm(
            reference[start:end]
        )
        assert rel < 0.02, f"seq {seq}: relative L2 = {rel}"
    np.testing.assert_array_equal(
        np.asarray(cache).transpose(0, 4, 1, 2, 3)[protected],
        expected_cache.transpose(0, 4, 1, 2, 3)[protected],
    )


@pytest.mark.parametrize(
    ("bucket", "q_lens", "kv_lengths"),
    [
        (1, (1, 1, 1, 1), (1025, 4, 300, 2049)),
        (4, (1, 3, 3, 4), (1025, 1025, 4, 1030)),
    ],
)
def test_one_program_serves_all_decode_and_mixed(bucket, q_lens, kv_lengths):
    """Run the same compiled executable with an empty and a non-empty MIXED range."""
    inputs, reference, expected_cache, protected = _workload(q_lens, kv_lengths, 7)
    num_seqs = len(q_lens)
    cu_q_lens = np.asarray(inputs[6])

    def attend(q, k, v, cache, kv_lens, pages, cu, distribution):
        return wrapper.ragged_paged_attention(
            q,
            k,
            v,
            cache,
            kv_lens,
            pages,
            cu,
            distribution,
            sm_scale=_HEAD_DIM**-0.5,
            kv_layout=_LAYOUT,
            decode_query_size=bucket,
        )

    all_decode = jnp.asarray([num_seqs, num_seqs, num_seqs], jnp.int32)
    mixed = jnp.asarray([1, 1, num_seqs], jnp.int32)
    compiled = jax.jit(attend).lower(*inputs, all_decode).compile()

    out_decode, cache_decode = jax.block_until_ready(compiled(*inputs, all_decode))
    _check(
        out_decode,
        cache_decode,
        reference,
        expected_cache,
        protected,
        cu_q_lens,
        num_seqs,
    )

    out_mixed, cache_mixed = jax.block_until_ready(compiled(*inputs, mixed))
    _check(
        out_mixed,
        cache_mixed,
        reference,
        expected_cache,
        protected,
        cu_q_lens,
        num_seqs,
    )
