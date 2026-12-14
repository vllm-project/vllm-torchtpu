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
"""Attention sinks in the RPA v3 kernel (head_dim != 64)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel as K

# MiMo-V2-Flash's per-device sliding-window layer under TP8: 8 query heads on one
# KV head, Q/K heads 192 wide, V heads 128 wide (zero-padded to 192 by the
# attention backend), a 128-token window.
_Q_HEADS, _KV_HEADS, _HEAD_DIM, _V_DIM, _WINDOW = 8, 1, 192, 128, 128
_PAGE, _PAGES_PER_SEQ = 128, 8
# A decode, a short chunk inside the window and a chunk that crosses it.
_Q_LENS, _KV_LENS = (1, 16, 300), (700, 100, 900)


def _case(dtype, rng, q_heads=_Q_HEADS):
    num_reqs, max_seqs = len(_Q_LENS), 4
    num_pages = max_seqs * _PAGES_PER_SEQ + 2
    tokens = 512

    def rand(shape):
        return rng.standard_normal(shape, dtype=np.float32)

    v = rand((tokens, _KV_HEADS, _HEAD_DIM))
    v[..., _V_DIM:] = 0
    shape = K.get_kv_cache_shape(num_pages, _PAGE, _KV_HEADS, _HEAD_DIM, dtype)
    # [pages, page, K and V slots, lanes]: slot 0 holds K, slot 1 V (merge_kv's order).
    cache = np.zeros((*shape[:2], shape[2] * shape[3], shape[4]), np.float32)
    cache[:, :, 0, :_HEAD_DIM] = rand(cache.shape[:2] + (_HEAD_DIM,))
    cache[:, :, 1, :_V_DIM] = rand(cache.shape[:2] + (_V_DIM,))
    cache = cache.reshape(shape)
    pages = rng.permutation(num_pages)[: max_seqs * _PAGES_PER_SEQ].astype(np.int32)
    cu_q = np.zeros(max_seqs + 1, np.int32)
    cu_q[1 : num_reqs + 1] = np.cumsum(_Q_LENS)
    cu_q[num_reqs + 1 :] = cu_q[num_reqs]
    lens = np.zeros(max_seqs, np.int32)
    lens[:num_reqs] = _KV_LENS
    return (
        jnp.asarray(rand((tokens, q_heads, _HEAD_DIM)), dtype),
        jnp.asarray(rand((tokens, _KV_HEADS, _HEAD_DIM)), dtype),
        jnp.asarray(v, dtype),
        jnp.asarray(cache, dtype),
        jnp.asarray(lens),
        jnp.asarray(pages),
        jnp.asarray(cu_q),
        jnp.asarray([1, 1, num_reqs], jnp.int32),
        jnp.asarray(rng.standard_normal(q_heads) * 2, jnp.float32),
    )


def _f64_attention(q, k, v, sinks, window, sm_scale):
    """One request's attention in float64: the sink is a softmax logit with no value."""
    q_len, kv_len = q.shape[0], k.shape[0]
    s = np.einsum("qhd,kd->hqk", q, k) * sm_scale
    q_pos = kv_len - q_len + np.arange(q_len)[:, None]
    k_pos = np.arange(kv_len)[None, :]
    s = np.where((k_pos <= q_pos) & (q_pos < k_pos + window), s, -np.inf)
    s = np.concatenate(
        [np.broadcast_to(sinks[:, None, None], (*s.shape[:2], 1)), s], -1
    )
    p = np.exp(s - s.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    return np.einsum("hqk,kd->qhd", p[..., 1:], v)


def test_reference_sink_matches_float64():
    """The JAX reference against a float64 oracle; runs on CPU."""
    rng = np.random.default_rng(0)
    q, k, v, cache, lens, pages, cu_q, dist, sinks = _case(jnp.float32, rng)
    sm_scale = _HEAD_DIM**-0.5
    with jax.default_device(jax.devices("cpu")[0]):
        got, _ = K.ref_ragged_paged_attention(
            q,
            k,
            v,
            cache,
            lens,
            pages,
            cu_q,
            dist,
            sinks,
            sm_scale=sm_scale,
            sliding_window=_WINDOW,
        )
    for i, (q_len, kv_len) in enumerate(zip(_Q_LENS, _KV_LENS)):
        start = int(cu_q[i])
        n_pages = -(-kv_len // _PAGE)
        page_ids = np.asarray(pages[i * _PAGES_PER_SEQ : i * _PAGES_PER_SEQ + n_pages])
        ctx = np.asarray(cache, np.float64)[page_ids]
        ctx = ctx.reshape(-1, cache.shape[2] * cache.shape[3], cache.shape[4])[:kv_len]
        kk, vv = ctx[:, 0, :_HEAD_DIM].copy(), ctx[:, 1, :_HEAD_DIM].copy()
        kk[kv_len - q_len :] = np.asarray(k[start : start + q_len, 0], np.float64)
        vv[kv_len - q_len :] = np.asarray(v[start : start + q_len, 0], np.float64)
        want = _f64_attention(
            np.asarray(q[start : start + q_len], np.float64),
            kk,
            vv,
            np.asarray(sinks, np.float64),
            _WINDOW,
            sm_scale,
        )
        np.testing.assert_allclose(
            np.asarray(got[start : start + q_len]), want, atol=1e-4
        )


@pytest.mark.tpu_test
@pytest.mark.parametrize("q_heads", [2, 4, _Q_HEADS])
@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
def test_kernel_sink_matches_reference(dtype_name, q_heads):
    dtype = getattr(jnp, dtype_name)
    rng = np.random.default_rng(0)
    q, k, v, cache, lens, pages, cu_q, dist, sinks = _case(dtype, rng, q_heads)
    kwargs = dict(sm_scale=_HEAD_DIM**-0.5, sliding_window=_WINDOW)
    n = sum(_Q_LENS)
    want, _ = K.ref_ragged_paged_attention(
        q.astype(jnp.float32),
        k.astype(jnp.float32),
        v.astype(jnp.float32),
        cache.astype(jnp.float32).reshape(*cache.shape[:2], -1, 1, cache.shape[-1]),
        lens,
        pages,
        cu_q,
        dist,
        sinks,
        **kwargs,
    )
    got, _ = K.ragged_paged_attention(
        q, k, v, cache.copy(), lens, pages, cu_q, dist, sinks, **kwargs
    )
    got = np.asarray(got[:n], np.float32)
    want = np.asarray(want[:n], np.float32)
    # The narrower V's zero padding stays zero.
    assert not np.any(got[..., _V_DIM:])
    rel = np.linalg.norm(got - want) / np.linalg.norm(want)
    # Without the sink the error is ~0.1 on these inputs (sinks ~ N(0, 4)).
    assert rel < (5e-3 if dtype_name == "float32" else 1e-2), rel
