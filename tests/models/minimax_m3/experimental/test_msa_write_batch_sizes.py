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
"""4-bit MSA writes (`msa.write_fp4`), interpret mode, against an XLA
reference over batches shorter and longer than a run's row window (decode
buckets 8 to 96 tokens, a 200-token batch, a prefill-like run filling most of
a page), with both run finders."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa, msa_fp4, msa_write

PAGE, D, PAGES = 128, 128, 64
SLOT = "msa_write_runs_in_kernel_max_tokens"


def _batch(rng, q_lens, num_tokens, num_pages=PAGES):
    """Requests of `q_lens` rows at random slots, each over two pages; tokens
    past the requests padded (page -1), every third request on another DCP
    rank (page -1)."""
    free = list(rng.permutation(np.arange(1, num_pages)))
    pages = np.full(num_tokens, -1, np.int32)
    pos = np.zeros(num_tokens, np.int32)
    t = 0
    for i, q in enumerate(q_lens):
        first, second = free.pop(), free.pop()
        start = int(rng.integers(0, PAGE))
        for j in range(q):
            p = start + j
            pos[t] = p
            if i % 3 != 2:
                pages[t] = first if p < PAGE else second
            t += 1
    return jnp.asarray(pages), jnp.asarray(pos)


def _reference(kv, idx, sc, k, v, ik, pages, pos, row0=0):
    """The same writes as numpy scatters over unpacked caches."""
    k_nib, k_scale = msa_fp4.quantize(msa_fp4.rotate_keys(k))
    v_nib, v_scale = msa_fp4.quantize(msa_fp4.rotate_keys(v))
    i_nib, i_scale = msa_fp4.quantize(msa_fp4.rotate_keys(ik))
    t = k.shape[0]
    kv_rows = np.asarray(jnp.concatenate([k_nib, v_nib], -1).reshape(t, -1))
    kv_nib = np.array(msa_fp4.unpack_rows(kv))
    idx_nib = np.array(msa_fp4.unpack_rows(idx))
    idx_scale = np.array(msa_fp4.folded_scales(idx))
    sc = np.array(sc)
    scales = np.stack([np.asarray(k_scale), np.asarray(v_scale)], -1).reshape(t, -1)
    for i, (page, p) in enumerate(zip(np.asarray(pages), np.asarray(pos))):
        if page < 0:
            continue
        slot = p % PAGE
        kv_nib[page, slot] = kv_rows[i]
        idx_nib[page, slot] = np.asarray(i_nib)[i]
        idx_scale[page, slot] = np.asarray(i_scale)[i]
        sc[page, row0 : row0 + scales.shape[1], slot] = scales[i]
    return (
        msa_fp4.pack_rows(jnp.asarray(kv_nib)),
        msa_fp4.pack_rows(jnp.asarray(idx_nib), jnp.asarray(idx_scale)),
        jnp.asarray(sc),
    )


@pytest.mark.parametrize("in_kernel", ["0", "512"])
@pytest.mark.parametrize(
    "q_lens,num_tokens",
    [
        ([8], 8),
        ([8, 8], 16),
        ([8, 8, 8], 32),
        ([8] * 4, 32),
        ([8] * 6, 48),
        ([8] * 7, 64),
        ([8] * 11, 96),
        ([8] * 16, 136),
        ([8] * 25, 200),
        ([8, 100, 8], 128),  # a long run inside a short batch
    ],
)
def test_write_fp4_matches_reference(monkeypatch, in_kernel, q_lens, num_tokens):
    rng = np.random.default_rng(num_tokens + len(q_lens))
    pages, pos = _batch(rng, q_lens, num_tokens)
    kv = jnp.asarray(rng.integers(0, 256, (PAGES, PAGE // 8, 4, 2 * D)), jnp.uint8)
    idx = jnp.asarray(rng.integers(0, 256, (PAGES, PAGE // 8 + 1, 4, D)), jnp.uint8)
    sc = jnp.asarray(
        rng.uniform(0.0, 1.0, (PAGES, msa_fp4.SCALE_ROWS, PAGE)), jnp.float32
    )
    k = jnp.asarray(rng.standard_normal((num_tokens, 1, D)), jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((num_tokens, 1, D)), jnp.bfloat16)
    ik = jnp.asarray(rng.standard_normal((num_tokens, D)), jnp.bfloat16)
    model_plan.pin_value(SLOT, in_kernel, monkeypatch)
    got = msa.write_fp4(
        kv, idx, sc, k, v, ik, pages, pos, max_num_seqs=32, interpret=True
    )
    want = _reference(kv, idx, sc, k, v, ik, pages, pos)
    for a, b in zip(got, want):
        np.testing.assert_array_equal(
            np.asarray(msa_fp4.pages_of(a)).view(np.uint8),
            np.asarray(b).view(np.uint8),
        )


@pytest.mark.parametrize("q_lens,num_tokens", [([8] * 96, 768), ([8] * 128, 1024)])
def test_write_fp4_wide_decode_in_kernel(monkeypatch, q_lens, num_tokens):
    """Decode batches past 64 requests (mns 128, mbt 1024) with the in-kernel
    runs at msa_write_runs_in_kernel_max_tokens=1024."""
    rng = np.random.default_rng(num_tokens)
    n = 2 * len(q_lens) + 2
    pages, pos = _batch(rng, q_lens, num_tokens, n)
    kv = jnp.asarray(rng.integers(0, 256, (n, PAGE // 8, 4, 2 * D)), jnp.uint8)
    idx = jnp.asarray(rng.integers(0, 256, (n, PAGE // 8 + 1, 4, D)), jnp.uint8)
    sc = jnp.asarray(
        rng.uniform(0.0, 1.0, (n, msa_fp4.SCALE_ROWS, PAGE)), jnp.float32
    )
    k = jnp.asarray(rng.standard_normal((num_tokens, 1, D)), jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((num_tokens, 1, D)), jnp.bfloat16)
    ik = jnp.asarray(rng.standard_normal((num_tokens, D)), jnp.bfloat16)
    model_plan.pin_value(SLOT, "1024", monkeypatch)
    got = msa.write_fp4(
        kv, idx, sc, k, v, ik, pages, pos, max_num_seqs=len(q_lens), interpret=True
    )
    want = _reference(kv, idx, sc, k, v, ik, pages, pos)
    for a, b in zip(got, want):
        np.testing.assert_array_equal(
            np.asarray(msa_fp4.pages_of(a)).view(np.uint8),
            np.asarray(b).view(np.uint8),
        )


@pytest.mark.parametrize("heads", [1, 2])
@pytest.mark.parametrize(
    "q_lens,num_tokens,row0",
    [
        ([8, 8], 16, 0),
        ([8] * 6, 48, 0),
        ([8] * 11, 96, 2),
        ([8, 100, 8], 128, 0),
        ([8] * 30, 240, 0),  # past one run window
        ([100] * 5, 512, 2),
    ],
)
def test_write_fp4_runs_matches_reference(heads, q_lens, num_tokens, row0):
    """The in-kernel quantize (`msa_write.write_fp4_runs`) against the XLA reference."""
    rng = np.random.default_rng(num_tokens + heads)
    pages, pos = _batch(rng, q_lens, num_tokens)
    kv = jnp.asarray(
        rng.integers(0, 256, (PAGES, PAGE // 8, 4, 2 * heads * D)), jnp.uint8
    )
    idx = jnp.asarray(rng.integers(0, 256, (PAGES, PAGE // 8 + 1, 4, D)), jnp.uint8)
    sc = jnp.asarray(
        rng.uniform(0.0, 1.0, (PAGES, msa_fp4.SCALE_ROWS, PAGE)), jnp.float32
    )
    k = rng.standard_normal((num_tokens, heads, D)) * rng.uniform(
        0.1, 4.0, (num_tokens, heads, 1)
    )
    k[0, 0] = 0.0  # scale 0
    k = jnp.asarray(k, jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((num_tokens, heads, D)), jnp.bfloat16)
    ik = jnp.asarray(rng.standard_normal((num_tokens, D)), jnp.bfloat16)
    got = msa_write.write_fp4_runs(
        kv, idx, sc, row0, k, v, ik, pages, pos % PAGE, max_runs=64, interpret=True
    )
    want = _reference(kv, idx, sc, k, v, ik, pages, pos, row0)
    for a, b in zip(got, want):
        np.testing.assert_array_equal(
            np.asarray(a).view(np.uint8), np.asarray(b).view(np.uint8)
        )


def test_write_fp4_runs_many_runs():
    """More runs than `write_fp4_runs` keeps copies in flight, twice over (its
    buffer ring wraps): 1- to 6-token requests (4 KV heads) at random slots,
    page crossings included, 512 tokens."""
    heads, num_tokens, pool = 4, 512, 320
    rng = np.random.default_rng(11)
    free = list(rng.permutation(pool))
    pages = np.full(num_tokens, -1, np.int32)
    pos = np.zeros(num_tokens, np.int32)
    t = 0
    while t < num_tokens - 6:
        first, second = free.pop(), free.pop()
        start = int(rng.integers(0, PAGE))
        for j in range(int(rng.integers(1, 7))):
            pos[t] = start + j
            pages[t] = first if start + j < PAGE else second
            t += 1
    runs = int(np.sum(np.diff(np.concatenate([[-1], pages[:t]])) != 0))
    assert runs > 2 * msa_write._FP4_DEPTH
    kv = jnp.asarray(
        rng.integers(0, 256, (pool, PAGE // 8, 4, 2 * heads * D)), jnp.uint8
    )
    idx = jnp.asarray(rng.integers(0, 256, (pool, PAGE // 8 + 1, 4, D)), jnp.uint8)
    sc = jnp.asarray(
        rng.uniform(0.0, 1.0, (pool, msa_fp4.SCALE_ROWS, PAGE)), jnp.float32
    )
    k = jnp.asarray(rng.standard_normal((num_tokens, heads, D)), jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((num_tokens, heads, D)), jnp.bfloat16)
    ik = jnp.asarray(rng.standard_normal((num_tokens, D)), jnp.bfloat16)
    pages, pos = jnp.asarray(pages), jnp.asarray(pos)
    got = msa_write.write_fp4_runs(
        kv, idx, sc, 0, k, v, ik, pages, pos % PAGE, max_runs=runs, interpret=True
    )
    want = _reference(kv, idx, sc, k, v, ik, pages, pos)
    for a, b in zip(got, want):
        np.testing.assert_array_equal(
            np.asarray(a).view(np.uint8), np.asarray(b).view(np.uint8)
        )


def test_write_fp4_runs_without_runs():
    """A call whose tokens all go to another DCP rank (page -1) leaves the caches
    as they were (`write_fp4_runs` skips its run-table copy then)."""
    rng = np.random.default_rng(7)
    kv = jnp.asarray(rng.integers(0, 256, (PAGES, PAGE // 8, 4, 2 * D)), jnp.uint8)
    idx = jnp.asarray(rng.integers(0, 256, (PAGES, PAGE // 8 + 1, 4, D)), jnp.uint8)
    sc = jnp.asarray(
        rng.uniform(0.0, 1.0, (PAGES, msa_fp4.SCALE_ROWS, PAGE)), jnp.float32
    )
    k, v = (jnp.asarray(rng.standard_normal((16, 1, D)), jnp.bfloat16) for _ in "kv")
    ik = jnp.asarray(rng.standard_normal((16, D)), jnp.bfloat16)
    pages = jnp.full((16,), -1, jnp.int32)
    got = msa_write.write_fp4_runs(
        kv, idx, sc, 0, k, v, ik, pages, jnp.arange(16) % PAGE, max_runs=16,
        interpret=True,
    )  # fmt: skip
    for a, b in zip(got, (kv, idx, sc)):
        np.testing.assert_array_equal(
            np.asarray(a).view(np.uint8), np.asarray(b).view(np.uint8)
        )


@pytest.mark.parametrize("in_kernel", [False, True])
@pytest.mark.parametrize("first_start", range(0, PAGE, 16))
def test_decode_runs_at_every_slot(in_kernel, first_start):
    """Decode requests (1 to 8 rows, 4 KV heads) starting at every slot of a
    page between them, page crossings included: the two-word-row merge of
    short runs (`msa_write._merge_word_rows`) against the XLA reference."""
    heads, num_tokens = 4, 128
    rng = np.random.default_rng(first_start)
    free = list(rng.permutation(np.arange(1, PAGES)))
    pages = np.full(num_tokens, -1, np.int32)
    pos = np.zeros(num_tokens, np.int32)
    for i, start in enumerate(range(first_start, first_start + 16)):
        first, second = free.pop(), free.pop()
        for j in range(int(rng.integers(1, 9))):
            pos[8 * i + j] = start + j
            pages[8 * i + j] = first if start + j < PAGE else second
    pages, pos = jnp.asarray(pages), jnp.asarray(pos)
    kv = jnp.asarray(
        rng.integers(0, 256, (PAGES, PAGE // 8, 4, 2 * heads * D)), jnp.uint8
    )
    idx = jnp.asarray(rng.integers(0, 256, (PAGES, PAGE // 8 + 1, 4, D)), jnp.uint8)
    sc = jnp.asarray(
        rng.uniform(0.0, 1.0, (PAGES, msa_fp4.SCALE_ROWS, PAGE)), jnp.float32
    )
    k, v = (
        jnp.asarray(rng.standard_normal((num_tokens, heads, D)), jnp.bfloat16)
        for _ in "kv"
    )
    ik = jnp.asarray(rng.standard_normal((num_tokens, D)), jnp.bfloat16)
    if in_kernel:
        got = msa_write.write_fp4_runs(
            kv, idx, sc, 0, k, v, ik, pages, pos % PAGE, max_runs=64, interpret=True
        )
    else:
        got = msa.write_fp4_xla(kv, idx, sc, k, v, ik, pages, pos, interpret=True)
    want = _reference(kv, idx, sc, k, v, ik, pages, pos)
    for a, b in zip(got, want):
        np.testing.assert_array_equal(
            np.asarray(msa_fp4.pages_of(a)).view(np.uint8),
            np.asarray(b).view(np.uint8),
        )
