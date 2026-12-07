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
"""`msa_attention_lse` page copies: cache rows holding one KV head are copied
whole, rows holding several are sliced at the group's head. Both match a
float64 oracle (interpret), and a one-head cache gives the same bits as the
same head's block inside a two-head cache."""

import os

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa_attention_lse

INTERPRET = os.environ.get("INTERPRET", "1") == "1"
S, D, K, HG = 128, 128, 8, 4
POOL, NKEYS, T = 24, 16, 32


def make(heads, seed=0):
    rng = np.random.default_rng(seed)
    sel = np.full((T, K), -1, np.int32)
    for t in range(T):
        m = int(rng.integers(1, K + 1))
        sel[t, :m] = rng.choice(NKEYS, size=m, replace=False)
    sel[-4:] = -1  # padding tokens: no page
    local = sel[:, 0].copy()
    ll = (rng.integers(0, 4000, size=T) % S + 1).astype(np.int32)
    pt = rng.permutation(POOL)[:NKEYS].astype(np.int32)
    q = rng.standard_normal((T, HG, D)).astype(np.float32)
    rows = (rng.standard_normal((POOL, S, heads * 2 * D)) * 0.7).astype(np.float32)
    return q, rows, sel, local, ll, pt


def as_inputs(q, rows, sel, local, ll, pt):
    kv = jnp.asarray(rows, jnp.bfloat16).reshape(POOL, S // 2, 2, rows.shape[-1])
    return (
        jnp.asarray(q, jnp.bfloat16),
        kv,
        jnp.asarray(sel),
        jnp.asarray(local),
        jnp.asarray(ll),
        jnp.asarray(pt),
    )


def oracle(q, rows, sel, local, ll, pt, head):
    q = np.asarray(jnp.asarray(q, jnp.bfloat16).astype(jnp.float32), np.float64)
    rows = np.asarray(jnp.asarray(rows, jnp.bfloat16).astype(jnp.float32), np.float64)
    rows = rows[..., head * 2 * D : (head + 1) * 2 * D]
    out = np.zeros((T, HG, D))
    lse = np.full((T, HG), -np.inf)
    for t in range(T):
        keys = np.unique(sel[t][sel[t] >= 0])
        if keys.size == 0:
            continue
        ks, vs = [], []
        for k in keys:
            lim = ll[t] if k == local[t] else S
            ks.append(rows[pt[k], :lim, :D])
            vs.append(rows[pt[k], :lim, D:])
        kk, vv = np.concatenate(ks), np.concatenate(vs)
        s = q[t] @ kk.T / np.sqrt(D)
        m = s.max(axis=1, keepdims=True)
        p = np.exp(s - m)
        out[t] = (p @ vv) / p.sum(axis=1, keepdims=True)
        lse[t] = m[:, 0] + np.log(p.sum(axis=1))
    return out, lse


def run(inputs, head, **kw):
    o, l = msa_attention_lse.msa_sparse_attention_lse(
        *inputs, sm_scale=1 / np.sqrt(D), block_q=8, pages_per_step=8,
        head=head, interpret=INTERPRET, **kw,
    )
    return np.asarray(o.astype(jnp.float32), np.float64), np.asarray(l, np.float64)


def check(got, want):
    (o, l), (oo, lo) = got, want
    fin = np.isfinite(lo)
    assert np.array_equal(np.isfinite(l), fin)
    assert np.all(np.where(fin[..., None], True, o == 0))
    err = float(np.sqrt(np.mean((o - oo) ** 2)) / np.sqrt(np.mean(oo**2)))
    lerr = float(np.max(np.abs(np.where(fin, l, 0) - np.where(fin, lo, 0))))
    assert err < 2e-2 and lerr < 5e-2, (err, lerr)


@pytest.mark.parametrize("cache_kw", [{}, {"page_cache_slots": 32}])
@pytest.mark.parametrize("heads,head", [(1, 0), (2, 0), (2, 1)])
def test_matches_oracle(heads, head, cache_kw):
    raw = make(heads, seed=heads * 10 + head)
    check(run(as_inputs(*raw), head, **cache_kw), oracle(*raw, head))


@pytest.mark.parametrize("head", [0, 1])
def test_one_head_rows_equal_head_block(head):
    """Whole one-head rows and the same head sliced out of two-head rows: the
    same bytes reach the kernel, so the same bits come out."""
    q, rows, sel, local, ll, pt = make(2, seed=7)
    one = rows[..., head * 2 * D : (head + 1) * 2 * D]
    got = run(as_inputs(q, one, sel, local, ll, pt), 0)
    want = run(as_inputs(q, rows, sel, local, ll, pt), head)
    np.testing.assert_array_equal(got[0], want[0])
    np.testing.assert_array_equal(got[1], want[1])
