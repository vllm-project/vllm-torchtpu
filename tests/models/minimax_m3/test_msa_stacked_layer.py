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
"""Stacked-layer caches (`kernels.stacked`) for the MSA attention kernel:
``layer=l`` on ``[L, ...]`` kv / scale stacks gives the per-layer call's bits
(interpret), for a static and a traced layer, streamed (table rows) and page
cache calls."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa_attention_lse, msa_fp4

T, H, D, S, P, L = 64, 8, 128, 128, 40, 3


def _layers(seed):
    out = []
    for l in range(L):
        k1, k2 = jax.random.split(jax.random.PRNGKey(seed * 10 + l))
        nib = jax.random.randint(k1, (P, S, 2 * D), 0, 16, jnp.int32)
        kv = msa_fp4.pack_rows(nib.astype(jnp.uint8))
        sc = jax.random.uniform(k2, (P, msa_fp4.SCALE_ROWS, S), jnp.float32, 0.01, 0.03)
        out.append((kv, sc))
    return out


def _same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and np.array_equal(a.view(np.uint8), b.view(np.uint8))


@pytest.mark.parametrize(
    "kw",
    [
        dict(block_q=8, pages_per_step=16),  # streamed, table rows
        dict(page_cache_slots=256, step_widths=(4, 8)),  # page cache
    ],
    ids=["streamed", "page_cache"],
)
def test_attention_stacked_layer_matches_per_layer(kw):
    rng = np.random.default_rng(3)
    q = jnp.asarray(rng.standard_normal((T, H, D)) * 0.5, jnp.bfloat16)
    sel = np.full((T, 16), -1, np.int32)
    for t in range(T):
        sel[t, :12] = np.sort(rng.choice(P, 12, replace=False))[::-1]
    rest = (jnp.asarray(sel), jnp.asarray(sel[:, 0]), jnp.full((T,), 70, jnp.int32),
            jnp.asarray(rng.permutation(P).astype(np.int32)))
    layers = _layers(1)
    kv = jnp.stack([x[0] for x in layers])
    sc = jnp.stack([x[1] for x in layers])
    kw = dict(sm_scale=D**-0.5, head=0, head_major=True, interpret=True, **kw)
    f = msa_attention_lse.msa_sparse_attention_lse
    traced = jax.jit(lambda l: f(q, kv, *rest, scale_cache=sc, layer=l, **kw))
    firsts = []
    for l in range(L):
        ref = f(q, layers[l][0], *rest, scale_cache=layers[l][1], **kw)
        for got in (f(q, kv, *rest, scale_cache=sc, layer=l, **kw), traced(jnp.int32(l))):
            assert all(_same(a, b) for a, b in zip(got, ref))
        firsts.append(np.asarray(ref[0]))
    assert not np.array_equal(firsts[0], firsts[1])


def test_attention_stacked_rejects_non_f32_scales():
    layers = _layers(2)
    kv = jnp.stack([x[0] for x in layers])
    sc = jnp.stack([x[1] for x in layers]).astype(jnp.bfloat16)
    sel = jnp.zeros((T, 16), jnp.int32)
    with pytest.raises(ValueError, match="float32"):
        msa_attention_lse.msa_sparse_attention_lse(
            jnp.zeros((T, H, D), jnp.bfloat16), kv, sel, sel[:, 0],
            jnp.ones((T,), jnp.int32), jnp.arange(P, dtype=jnp.int32),
            sm_scale=D**-0.5, scale_cache=sc, head_major=True, interpret=True, layer=0)


def test_attention_stacked_scale_share():
    """scale_share=2: the scale stack has one row per 2 layers (KV_STACK scale pages); layer l reads row l // 2."""
    rng = np.random.default_rng(5)
    q = jnp.asarray(rng.standard_normal((T, H, D)) * 0.5, jnp.bfloat16)
    sel = np.full((T, 16), -1, np.int32)
    for t in range(T):
        sel[t, :12] = np.sort(rng.choice(P, 12, replace=False))[::-1]
    rest = (jnp.asarray(sel), jnp.asarray(sel[:, 0]), jnp.full((T,), 70, jnp.int32),
            jnp.asarray(rng.permutation(P).astype(np.int32)))
    layers = _layers(3)
    kv = jnp.stack([x[0] for x in layers])
    sc = jnp.stack([layers[0][1], layers[2][1]])  # rows for layers {0, 1} and {2}
    kw = dict(sm_scale=D**-0.5, head=0, head_major=True, interpret=True, block_q=8, pages_per_step=16)
    f = msa_attention_lse.msa_sparse_attention_lse
    for l in range(L):
        ref = f(q, layers[l][0], *rest, scale_cache=sc[l // 2], **kw)
        got = f(q, kv, *rest, scale_cache=sc, layer=l, scale_share=2, **kw)
        assert all(_same(a, b) for a, b in zip(got, ref))
