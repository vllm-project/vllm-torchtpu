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
"""`msa_attention_pairs.msa_sparse_attention_pairs` (interpret) against a
float64 reference of each token's selected pages, its own page up to its
limit: a small call, and a 1,024-token window over more page keys than fit a
signed 31-bit sort key (the sign-flipped key's top bit set)."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import (
    msa_attention_lse,
    msa_attention_pairs,
)

H, D, S, TOPK = 8, 128, 128, 16
SM_SCALE = D**-0.5


@pytest.fixture(autouse=True)
def _max_free(monkeypatch):
    monkeypatch.setattr(msa_attention_lse, "MAX_FREE_BF16_QUERIES", True)


def _nibbles(pages):
    """uint8 [P, S / 8, 4, W] -> signed int4 values [P, S, W]."""
    p, rows, _, w = pages.shape
    words = np.ascontiguousarray(pages.transpose(0, 1, 3, 2)).view("<u4")[..., 0]
    shifts = np.arange(8, dtype=np.uint32) * 4
    nib = (words[:, :, None, :] >> shifts[None, None, :, None]) & 0xF
    nib = nib.reshape(p, rows * 8, w).astype(np.int64)
    return np.where(nib >= 8, nib - 16, nib).astype(np.float64)


def _reference(q, kv, keys, local, limit, table, sc):
    q = np.asarray(jnp.asarray(q, jnp.bfloat16).astype(jnp.float32), np.float64)
    num_tokens = q.shape[0]
    out = np.zeros((H, num_tokens, D))
    lse = np.zeros((H, num_tokens))
    for t in range(num_tokens):
        ks = list(dict.fromkeys(k for k in keys[t] if k >= 0))
        pg = table[np.array(ks)]
        vals = _nibbles(kv[pg])
        kk = vals[..., :D] * sc[pg, 0][..., None]
        vv = vals[..., D:] * sc[pg, 1][..., None]
        vis = np.stack([np.arange(S) < (limit[t] if k == local[t] else S) for k in ks])
        s = np.einsum("hd,nsd->hns", q[t], kk) * SM_SCALE
        s = np.where(vis[None], s, -np.inf).reshape(H, -1)
        w = np.exp(s)
        out[:, t] = w @ vv.reshape(-1, D) / w.sum(-1, keepdims=True)
        lse[:, t] = np.log(w.sum(-1))
    return out, lse


def _case(seed, num_tokens, num_keys, used_keys, num_pages):
    rng = np.random.default_rng(seed)
    used = rng.choice(num_keys - 1, used_keys, replace=False)
    used[0] = num_keys - 1  # the highest key
    keys = np.stack([rng.choice(used, TOPK, replace=False) for _ in range(num_tokens)])
    keys[rng.random(keys.shape) < 0.1] = -1
    local = keys[:, 0].copy()
    local[rng.random(num_tokens) < 0.2] = -1
    keys[:, 0] = np.where(local >= 0, local, keys[:, 0])
    limit = rng.integers(1, S + 1, num_tokens)
    table = np.zeros(num_keys, np.int32)
    table[used] = rng.permutation(num_pages)[:used_keys]
    q = rng.standard_normal((num_tokens, H, D)).astype(np.float32) * 2
    kv = rng.integers(0, 256, (num_pages, S // 8, 4, 2 * D), dtype=np.uint8)
    sc = np.zeros((num_pages, 8, S), np.float32)
    sc[:, :2] = rng.uniform(0.01, 0.05, (num_pages, 2, S))
    return (
        q,
        kv,
        keys.astype(np.int32),
        local.astype(np.int32),
        limit.astype(np.int32),
        table,
        sc,
    )


def test_window_fits_16k_keys():
    # 16,384 keys x 2,048 tokens fill the sort key's 25 (page key, token)
    # bits.
    for num_keys, window in ((16384, 2048), (16385, 1024)):
        assert window == msa_attention_pairs._max_window(
            16, D, S, num_keys, num_pages=128, return_lse=True
        )


@pytest.mark.parametrize(
    "num_tokens, num_keys, used_keys, num_pages, window",
    [
        (256, 512, 40, 48, 2048),
        # 20,000 keys at a 1,024-token window: keys past 16,383 set the sort
        # key's top bit.
        (1024, 20000, 24, 32, 1024),
        # 16,384 keys at a 2,048-token window: the last token's pair with the
        # last key, seen whole, is the all-ones sort key (`_NO_PAIR`).
        (2048, 16384, 24, 32, 2048),
    ],
)
def test_matches_reference(num_tokens, num_keys, used_keys, num_pages, window):
    q, kv, keys, local, limit, table, sc = _case(
        0, num_tokens, num_keys, used_keys, num_pages
    )
    last = num_tokens - 1
    keys[last] = np.where(keys[last] == num_keys - 1, -1, keys[last])
    keys[last, 1] = num_keys - 1
    local[last] = -1
    out, lse = msa_attention_pairs.msa_sparse_attention_pairs(
        jnp.asarray(q, jnp.bfloat16),
        jnp.asarray(kv),
        jnp.asarray(keys),
        jnp.asarray(local),
        jnp.asarray(limit),
        jnp.asarray(table),
        sm_scale=SM_SCALE,
        scale_cache=jnp.asarray(sc),
        window=window,
        return_lse=True,
        interpret=True,
    )
    ref_out, ref_lse = _reference(q, kv, keys, local, limit, table, sc)
    out = np.asarray(out.astype(jnp.float32))
    assert np.abs(out - ref_out).max() <= 1e-2 * np.abs(ref_out).max()
    np.testing.assert_allclose(np.asarray(lse), ref_lse, rtol=0, atol=1e-3)
