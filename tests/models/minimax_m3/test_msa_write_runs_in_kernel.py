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
"""Token runs found in the MSA write kernel
(TPU_MINIMAX_M3_MSA_WRITE_RUNS_IN_KERNEL_MAX_TOKENS), interpret mode: the
4-bit and fp8 writes put the same cache bytes as with XLA's `token_runs`
(one / two KV heads, runs crossing a page, dropped tokens, a run cap)."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa, msa_fp4, msa_write

PAGE, D = 128, 128
ENV = "TPU_MINIMAX_M3_MSA_WRITE_RUNS_IN_KERNEL_MAX_TOKENS"


def _case(rng, heads, q_lens, starts, pages_total=24):
    """Tokens of requests with `q_lens` new rows from slot `starts`, each
    request's tokens in consecutive pages; one token dropped (page -1)."""
    pages, pos = [], []
    free = list(rng.permutation(np.arange(1, pages_total)))
    for q, s in zip(q_lens, starts):
        first = free.pop()
        second = free.pop()
        for i in range(q):
            p = s + i
            pages.append(first if p < PAGE else second)
            pos.append(p)
    pages = np.asarray(pages, np.int32)
    pages[1] = -1  # a token of another DCP rank
    kv = rng.integers(0, 256, (pages_total, PAGE // 8, 4, 2 * heads * D), np.uint8)
    idx = rng.integers(0, 256, (pages_total, PAGE // 8 + 1, 4, D), np.uint8)
    sc = rng.uniform(0.0, 1.0, (pages_total, msa_fp4.SCALE_ROWS, PAGE)).astype(
        np.float32
    )
    t = len(pos)
    k = rng.standard_normal((t, heads, D)) * rng.uniform(0.1, 4.0, (t, heads, 1))
    v = rng.standard_normal((t, heads, D))
    ik = rng.standard_normal((t, D))
    k[0, 0] = 0.0  # an all-zero vector: scale 0
    as_bf16 = lambda x: jnp.asarray(x, jnp.bfloat16)  # noqa: E731
    return (
        tuple(jnp.asarray(x) for x in (kv, idx, sc)),
        (as_bf16(k), as_bf16(v), as_bf16(ik)),
        jnp.asarray(pages),
        jnp.asarray(pos, jnp.int32),
    )


@pytest.mark.parametrize(
    "heads,q_lens,starts,row0",
    [
        (1, [8, 8, 8], [3, 120, 64], 0),  # c48 decode, one run crossing a page
        (2, [8, 8], [0, 125], 0),  # c64 (two KV heads per rank)
        (1, [8] * 9, [8 * i for i in range(9)], 0),  # 72 tokens
        # A layer's rows of a shared scale page (TPU_MINIMAX_M3_KV4_SHARED_SCALES).
        (1, [8, 8, 8], [3, 120, 64], 2),
        (2, [8, 8], [0, 125], 4),
    ],
)
def test_runs_in_kernel_bitwise(monkeypatch, heads, q_lens, starts, row0):
    rng = np.random.default_rng(heads * 10 + len(q_lens))
    caches, (k, v, ik), pages, pos = _case(rng, heads, q_lens, starts)
    caches = (*caches[:2], msa_fp4.with_row0(caches[2], row0))
    monkeypatch.setenv(ENV, "0")
    ref = msa.write_fp4(*caches, k, v, ik, pages, pos, max_num_seqs=len(q_lens) + 1,
                        interpret=True)  # fmt: skip
    monkeypatch.setenv(ENV, "512")
    got = msa.write_fp4(*caches, k, v, ik, pages, pos, max_num_seqs=len(q_lens) + 1,
                        interpret=True)  # fmt: skip
    for a, b in zip(ref, got):
        a, b = msa_fp4.pages_of(a), msa_fp4.pages_of(b)
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert msa_fp4.split_scales(got[2])[1] == row0
    assert not np.array_equal(np.asarray(ref[0]), np.asarray(caches[0]))


def test_runs_in_kernel_fp8_and_cap():
    rng = np.random.default_rng(5)
    q_lens, starts = [8, 8, 8, 8], [3, 124, 40, 90]
    _, _, pages, pos = _case(rng, 1, q_lens, starts)
    t = pages.shape[0]
    kv = jnp.asarray(rng.standard_normal((24, PAGE // 4, 4, 2 * D)), jnp.float8_e4m3fn)
    rows = jnp.asarray(rng.standard_normal((t, 2 * D)), jnp.float8_e4m3fn)
    slots = pos % PAGE
    for max_runs in (16, 3):  # 3 < the 5 runs: later runs are not written
        ref = msa_write.write_runs([msa_write.Rows(kv, rows)], pages, slots,
                                   max_runs=max_runs, interpret=True)[0]  # fmt: skip
        got = msa_write.write_runs([msa_write.Rows(kv, rows)], pages, slots,
                                   max_runs=max_runs, interpret=True,
                                   runs_in_kernel=True)[0]  # fmt: skip
        np.testing.assert_array_equal(
            np.asarray(ref).view(np.uint8), np.asarray(got).view(np.uint8)
        )


@pytest.mark.parametrize("runs_in_kernel", [False, True])
def test_write_runs_stacked_layer(runs_in_kernel):
    """layer=l on [L, ...] cache stacks (kernels.stacked): layer l gets the
    per-layer write's bytes, the other layers keep theirs; 4-bit rows with
    folded scales plus per-slot values (the served kv / index / scale targets)."""
    import jax

    rng = np.random.default_rng(11)
    L = 3
    layers = []
    for _ in range(L):
        caches, (k, v, ik), pages, pos = _case(rng, 1, [8, 8, 8], [3, 120, 64])
        layers.append(caches)
    kv, idx, sc = (jnp.stack([c[i] for c in layers]) for i in range(3))
    t = pages.shape[0]
    slots = pos % PAGE
    rows = jnp.asarray(rng.integers(0, 16, (t, 2 * D)), jnp.uint8)
    irows = jnp.asarray(rng.integers(0, 16, (t, D)), jnp.uint8)
    iscale = jnp.asarray(rng.uniform(0.1, 1.0, (t,)), jnp.float32)
    vals = jnp.asarray(rng.uniform(0.1, 1.0, (t, 2)), jnp.float32)

    def targets(kv_c, idx_c, sc_c):
        return [msa_write.Rows(kv_c, rows, bits=4), msa_write.Rows(idx_c, irows, bits=4, scales=iscale),
                msa_write.SlotValues(sc_c, vals)]

    kw = dict(max_runs=8, interpret=True, runs_in_kernel=runs_in_kernel)
    traced = jax.jit(lambda l, a, b, c: msa_write.write_runs(targets(a, b, c), pages, slots, layer=l, **kw))
    for l in range(L):
        ref = msa_write.write_runs(targets(kv[l], idx[l], sc[l]), pages, slots, **kw)
        for got in (msa_write.write_runs(targets(kv, idx, sc), pages, slots, layer=l, **kw),
                    traced(jnp.int32(l), kv, idx, sc)):
            for g, r, orig in zip(got, ref, (kv, idx, sc)):
                g, r, orig = np.asarray(g), np.asarray(r), np.asarray(orig)
                assert g.shape == orig.shape
                np.testing.assert_array_equal(g[l].view(np.uint8), r.view(np.uint8))
                others = [i for i in range(L) if i != l]
                np.testing.assert_array_equal(g[others].view(np.uint8), orig[others].view(np.uint8))
        assert not np.array_equal(np.asarray(ref[0]), np.asarray(kv[l]))


def test_write_fp4_runs_stacked_layer():
    """write_fp4_runs(layer=l) on [L, ...] stacks: layer l gets the per-layer
    call's bytes, the other layers keep theirs (static and traced layer)."""
    import jax

    rng = np.random.default_rng(12)
    L = 3
    layers = []
    for _ in range(L):
        caches, (k, v, ik), pages, pos = _case(rng, 1, [8, 8], [3, 120])
        layers.append(caches)
    stacks = [jnp.stack([c[i] for c in layers]) for i in range(3)]
    slots = pos % PAGE
    kw = dict(max_runs=8, interpret=True)
    f = msa_write.write_fp4_runs
    traced = jax.jit(lambda l, a, b, c: f(a, b, c, 0, k, v, ik, pages, slots, layer=l, **kw))
    for l in range(L):
        ref = f(*layers[l], 0, k, v, ik, pages, slots, **kw)
        for got in (f(*stacks, 0, k, v, ik, pages, slots, layer=l, **kw), traced(jnp.int32(l), *stacks)):
            for g, r, orig in zip(got, ref, stacks):
                g, r, orig = np.asarray(g), np.asarray(r), np.asarray(orig)
                np.testing.assert_array_equal(g[l].view(np.uint8), r.view(np.uint8))
                others = [i for i in range(L) if i != l]
                np.testing.assert_array_equal(g[others].view(np.uint8), orig[others].view(np.uint8))


def test_write_runs_stacked_scale_share():
    """scale_share=2: the SlotValues (scale page) target's stack has one row per 2 layers: layer l writes scale row
    l // 2 (its values rows), kv / index rows at l; every other row untouched."""
    rng = np.random.default_rng(13)
    L = 4
    layers = []
    for _ in range(L):
        caches, (k, v, ik), pages, pos = _case(rng, 1, [8, 8], [3, 120])
        layers.append(caches)
    kv, idx = (jnp.stack([c[i] for c in layers]) for i in range(2))
    sc = jnp.stack([layers[0][2], layers[2][2]])
    t = pages.shape[0]
    slots = pos % PAGE
    rows = jnp.asarray(rng.integers(0, 16, (t, 2 * D)), jnp.uint8)
    irows = jnp.asarray(rng.integers(0, 16, (t, D)), jnp.uint8)
    iscale = jnp.asarray(rng.uniform(0.1, 1.0, (t,)), jnp.float32)
    vals = jnp.asarray(rng.uniform(0.1, 1.0, (t, 2)), jnp.float32)

    def targets(a, b, c, row0=0):
        return [msa_write.Rows(a, rows, bits=4), msa_write.Rows(b, irows, bits=4, scales=iscale),
                msa_write.SlotValues(c, vals, row0)]

    for l in range(L):
        row0 = 2 * (l % 2)
        ref = msa_write.write_runs(targets(kv[l], idx[l], sc[l // 2], row0), pages, slots, max_runs=8, interpret=True)
        got = msa_write.write_runs(targets(kv, idx, sc, row0), pages, slots, max_runs=8, interpret=True,
                                   layer=l, scale_share=2)
        np.testing.assert_array_equal(np.asarray(got[0])[l].view(np.uint8), np.asarray(ref[0]).view(np.uint8))
        np.testing.assert_array_equal(np.asarray(got[2])[l // 2].view(np.uint8), np.asarray(ref[2]).view(np.uint8))
        other = 1 - l // 2
        np.testing.assert_array_equal(np.asarray(got[2])[other].view(np.uint8), np.asarray(sc)[other].view(np.uint8))
