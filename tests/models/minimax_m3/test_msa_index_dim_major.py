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
"""TPU_MINIMAX_M3_INDEX_DIM_MAJOR (`msa_fp4.index_dim_major`), interpret mode:
both 4-bit write paths store the index keys dim-major (the same nibbles and
scales as the token-major writes, transposed per page), and the indexer's
decode and prefill tiles give the same score bits from dim-major pages as
from token-major ones."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa, msa_fp4, msa_indexer, msa_write

PAGE, D, PAGES = 128, 128, 64
FLAG = "TPU_MINIMAX_M3_INDEX_DIM_MAJOR"
SERVED = {
    "TPU_MINIMAX_M3_INDEXER_DECODE_OPT": "noclamp+defer+lanes+ds+spread+pages256+even",
    "TPU_MINIMAX_M3_INDEXER_PREFILL_OPT": "unpair+chunk16",
    "TPU_MINIMAX_M3_INDEXER_BSL": "st4",
    "TPU_MINIMAX_M3_INDEXER_K20": "ds+fb",
    "TPU_MINIMAX_M3_KV4_INDEXER_LARGE_BLOCK_Q": "1024",
}


def _to_dim_major(idx):
    return msa_fp4.pack_rows_dim_major(
        msa_fp4.unpack_rows(idx), msa_fp4.folded_scales(idx)
    )


def _batch(rng, q_lens, num_tokens):
    """Requests of `q_lens` rows at random slots over two pages each; padding
    tokens and every third request (another DCP rank) on page -1."""
    free = list(rng.permutation(np.arange(1, PAGES)))
    pages = np.full(num_tokens, -1, np.int32)
    pos = np.zeros(num_tokens, np.int32)
    t = 0
    for i, q in enumerate(q_lens):
        first, second = free.pop(), free.pop()
        start = int(rng.integers(0, PAGE))
        for j in range(q):
            pos[t] = start + j
            if i % 3 != 2:
                pages[t] = first if start + j < PAGE else second
            t += 1
    return jnp.asarray(pages), jnp.asarray(pos)


def _caches(rng, heads):
    kv = jnp.asarray(
        rng.integers(0, 256, (PAGES, PAGE // 8, 4, 2 * heads * D)), jnp.uint8
    )
    idx = jnp.asarray(rng.integers(0, 256, (PAGES, PAGE // 8 + 1, 4, D)), jnp.uint8)
    # Finite slot scales: the token-major -> dim-major conversion goes through f32.
    idx = msa_fp4.pack_rows(
        msa_fp4.unpack_rows(idx),
        jnp.asarray(rng.uniform(0.01, 0.03, (PAGES, PAGE)), jnp.float32),
    )
    sc = jnp.asarray(
        rng.uniform(0.0, 1.0, (PAGES, msa_fp4.SCALE_ROWS, PAGE)), jnp.float32
    )
    return kv, idx, sc


def _keys(rng, num_tokens, heads):
    k = jnp.asarray(rng.standard_normal((num_tokens, heads, D)), jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((num_tokens, heads, D)), jnp.bfloat16)
    ik = rng.standard_normal((num_tokens, D))
    ik[0] = 0.0  # scale 0
    return k, v, jnp.asarray(ik, jnp.bfloat16)


def _same(a, b):
    np.testing.assert_array_equal(
        np.asarray(msa_fp4.pages_of(a)).view(np.uint8),
        np.asarray(msa_fp4.pages_of(b)).view(np.uint8),
    )


@pytest.mark.parametrize("in_kernel", ["0", "512"])
@pytest.mark.parametrize(
    "q_lens,num_tokens",
    [([8, 8], 16), ([8] * 11, 96), ([8] * 25, 200), ([8, 100, 8], 128)],
)
def test_write_fp4_dim_major(monkeypatch, in_kernel, q_lens, num_tokens):
    """`msa.write_fp4` (the in-kernel quantize where it fits, else XLA +
    `write_runs`): dim-major index pages = token-major writes transposed."""
    rng = np.random.default_rng(num_tokens + len(q_lens))
    pages, pos = _batch(rng, q_lens, num_tokens)
    kv, idx, sc = _caches(rng, 1)
    k, v, ik = _keys(rng, num_tokens, 1)
    monkeypatch.setenv("TPU_MINIMAX_M3_MSA_WRITE_RUNS_IN_KERNEL_MAX_TOKENS", in_kernel)
    write = functools.partial(msa.write_fp4, max_num_seqs=32, interpret=True)
    monkeypatch.setenv(FLAG, "0")
    want = write(kv, idx, sc, k, v, ik, pages, pos)
    monkeypatch.setenv(FLAG, "1")
    got = write(kv, _to_dim_major(idx), sc, k, v, ik, pages, pos)
    _same(got[0], want[0])
    _same(got[1], _to_dim_major(want[1]))
    _same(got[2], want[2])


@pytest.mark.parametrize("heads,row0", [(1, 0), (2, 2)])
@pytest.mark.parametrize(
    "q_lens,num_tokens", [([8] * 6, 48), ([8] * 30, 240), ([100] * 5, 512)]
)
def test_write_fp4_runs_dim_major(monkeypatch, heads, row0, q_lens, num_tokens):
    rng = np.random.default_rng(num_tokens + heads)
    pages, pos = _batch(rng, q_lens, num_tokens)
    kv, idx, sc = _caches(rng, heads)
    k, v, ik = _keys(rng, num_tokens, heads)
    write = functools.partial(msa_write.write_fp4_runs, max_runs=64, interpret=True)
    monkeypatch.setenv(FLAG, "0")
    want = write(kv, idx, sc, row0, k, v, ik, pages, pos % PAGE)
    monkeypatch.setenv(FLAG, "1")
    got = write(kv, _to_dim_major(idx), sc, row0, k, v, ik, pages, pos % PAGE)
    _same(got[0], want[0])
    _same(got[1], _to_dim_major(want[1]))
    _same(got[2], want[2])


def _scores_case(seed, q_lens, ctx, pages_per_seq, max_num_seqs, heads=2):
    rng = np.random.default_rng(seed)
    num = len(q_lens)
    pool = max_num_seqs * pages_per_seq + 8
    bt = rng.permutation(pool)[: max_num_seqs * pages_per_seq].astype(np.int32)
    seq_lens = np.zeros(max_num_seqs, np.int32)
    seq_lens[:num] = ctx
    cu = np.zeros(max_num_seqs + 1, np.int32)
    cu[1 : num + 1] = np.cumsum(q_lens)
    cu[num + 1 :] = cu[num]
    key = jax.random.PRNGKey(seed)
    nib = jax.random.randint(key, (pool, PAGE, D), 0, 16, jnp.int32).astype(jnp.uint8)
    scl = jax.random.uniform(
        jax.random.fold_in(key, 1), (pool, PAGE), jnp.float32, 0.01, 0.03
    )
    q = jax.random.normal(
        jax.random.fold_in(key, 2), (int(cu[num]), heads, D), jnp.float32
    )
    folded, _ = msa.fold_index_heads(q, jnp.asarray(seq_lens), jnp.asarray(cu))
    meta = (
        jnp.asarray(seq_lens),
        jnp.asarray(bt),
        heads * jnp.asarray(cu),
        jnp.asarray(num, jnp.int32),
    )
    return folded[:, None].astype(jnp.bfloat16), nib, scl, meta


def _class_scores(monkeypatch, flag, q, cache, meta):
    for k, v in SERVED.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv(FLAG, flag)
    jax.clear_caches()
    seq_lens, bt, cu, num = meta

    @jax.jit
    def run(q, cache):
        plan = msa_indexer.class_plan(
            q,
            cache,
            seq_lens,
            bt,
            cu,
            num,
            interpret=True,
            fp8_q=False,
            **msa.block_score_options(2),
        )
        return plan.small().scores, plan.large().scores

    return [np.asarray(x) for x in run(q, cache)]


@pytest.mark.parametrize(
    "q_lens,ctx",
    [
        ([8] * 5, [128 * 300 + 5, 128 * 150, 128 * 33 + 1, 128 * 130, 128 * 470 + 77]),
        ([8, 8, 1100], [128 * 200 + 3, 128 * 90, 128 * 120 + 50]),
    ],
)
def test_block_scores_dim_major_same_bits(monkeypatch, q_lens, ctx):
    q, nib, scl, meta = _scores_case(5, q_lens, ctx, 512, 6)
    token_major = msa_fp4.pack_rows(nib, scl)
    dim_major = msa_fp4.pack_rows_dim_major(nib, scl)
    want = _class_scores(monkeypatch, "0", q, token_major, meta)
    got = _class_scores(monkeypatch, "1", q, dim_major, meta)
    # Pages past a request's live pages are never written (VMEM may differ
    # between runs): compare the entries the token-major run wrote.
    for w, g, scored in zip(want, got, (True, max(q_lens) > 128)):
        assert w.shape == g.shape
        mask = np.isfinite(w) & (w != 0)
        assert mask.any() == scored
        np.testing.assert_array_equal(g[mask], w[mask])


def test_dim_major_refuses_kernel_v2(monkeypatch):
    q, nib, scl, meta = _scores_case(6, [8, 8], [128 * 40, 128 * 50], 64, 4)
    monkeypatch.setenv(FLAG, "1")
    seq_lens, bt, cu, num = meta
    with pytest.raises(NotImplementedError):
        msa_indexer.block_scores.__wrapped__(
            q,
            msa_fp4.pack_rows_dim_major(nib, scl),
            seq_lens,
            bt,
            cu,
            num,
            kernel="v2",
            large_kernel="v2",
            interpret=True,
            fp8_q=False,
        )
