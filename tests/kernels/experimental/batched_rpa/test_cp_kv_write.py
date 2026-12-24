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
"""`cp_kv_write.write_new_kv_cp` in interpret mode: the pool after the write
equals, byte for byte, a NumPy write of each new token owned by the rank
(interleave = page size) into its page, every other byte untouched (but the
lanes past a page's new tokens, zeroed in SEQ_ALONG_LANE); for both
KV layouts, sequences that cross a page boundary, a full-page prefill chunk,
padding slots and every rank."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402

from vllm_torchtpu.kernels.experimental.batched_rpa import (  # noqa: E402
    configs,
    cp_kv_write,
    wrapper,
)

PAGE, D, CP = 128, 256, 4
MAX_SEQS, PAGES_PER_SEQ, NUM_PAGES = 12, 6, 80
FP8 = jnp.float8_e4m3fn
SEQ = configs.KVLayout.SEQ_ALONG_LANE
HEAD = configs.KVLayout.HEAD_ALONG_SUBLANE


@pytest.fixture(autouse=True)
def _tpu7x_info(monkeypatch):
    """prepare_inputs reads the chip's lane and sublane counts; on CPU, give
    it tpu7x's."""
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(wrapper.pltpu, "get_tpu_info", lambda: info)


def _step(t, q_lens, cached, seed):
    """A step's metadata, a shuffled page table and fp8 new tokens/pool."""
    rng = np.random.default_rng(seed)
    n = len(q_lens)
    cu = np.zeros(MAX_SEQS + 1, np.int32)
    cu[1 : n + 1] = np.cumsum(q_lens)
    cu[n + 1 :] = cu[n]
    kv_lens = np.zeros(MAX_SEQS, np.int32)
    kv_lens[:n] = np.asarray(cached) + np.asarray(q_lens)
    # Padding slots carry stale lengths the write must ignore.
    kv_lens[n:] = 1000
    pages = rng.permutation(NUM_PAGES)[: MAX_SEQS * PAGES_PER_SEQ].astype(np.int32)
    keys = rng.standard_normal((t, 1, D)).astype(np.float32)
    values = rng.standard_normal((t, 1, D)).astype(np.float32)
    dist = np.array([n, n, n], np.int32)
    return cu, kv_lens, pages, jnp.asarray(keys, FP8), jnp.asarray(values, FP8), dist


def _pool(layout, seed):
    shape = wrapper.get_kv_cache_shape(NUM_PAGES, PAGE, 1, D, FP8, layout)
    raw = np.random.default_rng(seed).integers(0, 255, shape, np.uint8)
    return jnp.asarray(raw).view(FP8)


def _expected(pool, layout, rank, cu, kv_lens, pages, keys, values, n):
    out = np.asarray(pool.view(jnp.uint8)).copy()
    kv = np.stack(
        [
            np.asarray(keys.view(jnp.uint8))[:, 0],
            np.asarray(values.view(jnp.uint8))[:, 0],
        ],
        1,
    )
    for s in range(n):
        q_len = cu[s + 1] - cu[s]
        for j in range(q_len):
            pos = kv_lens[s] - q_len + j
            gpage = pos // PAGE
            if gpage % CP != rank:
                continue
            phys = pages[s * PAGES_PER_SEQ + gpage // CP]
            tok = kv[cu[s] + j]  # [2, D]
            if layout == SEQ:
                out[phys, :, :, :, pos % PAGE] = tok.reshape(2, D // 4, 4)
                if j == q_len - 1 or (pos + 1) % PAGE == 0:
                    # Lanes past the page's last new token are zeroed, as
                    # the attention pass's stitch leaves them.
                    out[phys, :, :, :, pos % PAGE + 1 :] = 0
            else:  # the row's packed K/V slots past V are padding, written zero
                out[phys, pos % PAGE, 0] = np.concatenate([tok, np.zeros_like(tok)])
    return out


CASES = [
    # (tokens, q_lens, cached lengths)
    (64, [4] * 12, [100 + 37 * i for i in range(12)]),
    (64, [4, 4, 4], [126, 127, 128 * CP - 2]),  # each crosses a page boundary
    (128, [128], [128 * 5 + 17]),  # a page-long chunk over two pages
    (64, [1, 7, 20, 4, 3], [0, 5, 300, 1023, 128 * CP]),
    (64, [], []),
]


@pytest.mark.parametrize("layout", [SEQ, HEAD])
@pytest.mark.parametrize("case", range(len(CASES)))
def test_write_matches_numpy(layout, case):
    t, q_lens, cached = CASES[case]
    cu, kv_lens, pages, keys, values, dist = _step(t, q_lens, cached, case)
    for rank in range(CP):
        pool = _pool(layout, case * 10 + rank)
        want = _expected(
            pool, layout, rank, cu, kv_lens, pages, keys, values, len(q_lens)
        )
        got = jax.jit(
            lambda *a, r=rank: cp_kv_write.write_new_kv_cp(
                *a, cp_group_size=CP, cp_rank=r, kv_layout=layout, interpret=True
            )
        )(pool, keys, values, kv_lens, pages, cu, dist)
        np.testing.assert_array_equal(np.asarray(got.view(jnp.uint8)), want)


def test_write_catches_wrong_rank():
    """Positive control: the pool written as another rank would write it
    differs from this rank's expected pool."""
    t, q_lens, cached = CASES[0]
    cu, kv_lens, pages, keys, values, dist = _step(t, q_lens, cached, 0)
    pool = _pool(SEQ, 0)
    want = _expected(pool, SEQ, 0, cu, kv_lens, pages, keys, values, 12)
    got = cp_kv_write.write_new_kv_cp(
        pool,
        keys,
        values,
        kv_lens,
        pages,
        cu,
        dist,
        cp_group_size=CP,
        cp_rank=1,
        kv_layout=SEQ,
        interpret=True,
    )
    assert not np.array_equal(np.asarray(got.view(jnp.uint8)), want)


@pytest.mark.parametrize(
    "tokens,page,layout,cp,ok",
    [
        (128, 128, SEQ, 8, True),
        (64, 256, SEQ, 8, False),  # the stitch takes one 128-lane tile
        (64, 64, HEAD, 2, True),
        (128, 64, HEAD, 2, False),  # a chunk could reach a rank's next page
        (64, 128, SEQ, 1, False),  # one rank owns consecutive pages
    ],
)
def test_supports(tokens, page, layout, cp, ok):
    assert cp_kv_write.supports(tokens, page, layout, cp) is ok


def _cache_pass_jaxpr(t, scope, writes_shape=(4, MAX_SEQS)):
    """make_jaxpr of a CP pass over SEQ_ALONG_LANE pages given page writes
    (none for writes_shape None)."""
    cu, kv_lens, pages, keys, values, dist = _step(t, [4], [300], 0)
    queries = jnp.zeros((t, 2, D), jnp.bfloat16)
    writes = None if writes_shape is None else jnp.zeros(writes_shape, jnp.int32)
    return jax.make_jaxpr(
        lambda pool, w: wrapper.ragged_paged_attention.__wrapped__(
            queries,
            keys,
            values,
            pool,
            kv_lens,
            pages,
            cu,
            dist,
            sm_scale=D**-0.5,
            k_scale=1.0,
            v_scale=1.0,
            cp_group_size=CP,
            cp_rank=jnp.array([1], jnp.int32),
            attention_scope=scope,
            decode_query_size=4,
            return_lse=True,
            kv_layout=SEQ,
            init_lse=False,
            kv_page_writes=w,
        )
    )(_pool(SEQ, 0), writes)


def test_cache_pass_writes_in_its_decode_kernel_only():
    """With kv_page_writes, the decode kernel takes the writes and the
    distribution as two more scalar operands; the mixed kernel does not."""

    def operands(writes_shape):
        closed = _cache_pass_jaxpr(64, configs.AttentionScope.CACHE_ONLY, writes_shape)
        return {
            eqn.params["name"].split("-")[0]: len(eqn.invars)
            for eqn in closed.jaxpr.eqns
            if eqn.primitive.name == "pallas_call"
            and eqn.params["name"].startswith(("RPAd-", "RPAm-"))
        }

    plain, writing = operands(None), operands((4, MAX_SEQS))
    assert writing == {"RPAd": plain["RPAd"] + 2, "RPAm": plain["RPAm"]}


@pytest.mark.parametrize(
    "t,scope,writes_shape",
    [
        (64, configs.AttentionScope.NEW_TOKENS_ONLY, (4, MAX_SEQS)),
        (256, configs.AttentionScope.CACHE_ONLY, (4, MAX_SEQS)),
        (64, configs.AttentionScope.CACHE_ONLY, (4, MAX_SEQS - 1)),
    ],
)
def test_cache_pass_rejects_writes_it_cannot_take(t, scope, writes_shape):
    with pytest.raises(ValueError, match="kv_page_writes"):
        _cache_pass_jaxpr(t, scope, writes_shape)
