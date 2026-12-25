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
"""`prepare_physical_rows` against a NumPy reference, and the uncapped
SparseCore sparse MLA call on its rows against the [tokens, topk] rows.

Runs on TPU, or on CPU in the Pallas TPU interpreter (with the CPU stand-in
for the SparseCore gather).
"""

import os
import sys
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
import sparse_mla_cpu_interpret as cpu_interpret  # noqa: E402

from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_mla  # noqa: E402


def _inputs(
    rng,
    num_tokens,
    topk,
    max_num_seqs,
    pages_per_seq,
    ctx_pages,
    total_pages,
    page_size,
    used_tokens,
    pad_frac,
):
    """Top-k over each token's sequence context, -1 padding, garbage rows for
    the bucket's padding tokens, and a page table of page ids."""
    page_indices = rng.integers(0, total_pages, max_num_seqs * pages_per_seq)
    cuts = np.sort(rng.choice(np.arange(used_tokens + 1), max_num_seqs - 1))
    cu_q_lens = np.concatenate([[0], cuts, [used_tokens]]).astype(np.int32)
    seq = np.searchsorted(cu_q_lens[1:], np.arange(used_tokens), side="right")
    topk_indices = rng.integers(-3, 1 << 24, (num_tokens, topk))
    for t in range(used_tokens):
        n = ctx_pages[seq[t] % len(ctx_pages)] * page_size
        topk_indices[t] = rng.integers(0, n, topk)
    topk_indices[:used_tokens][rng.random((used_tokens, topk)) < pad_frac] = -1
    return (
        topk_indices.astype(np.int32),
        page_indices.astype(np.int32),
        cu_q_lens,
    )


def _reference(topk_indices, page_indices, cu_q_lens, page_size, total_pages):
    num_tokens, topk = topk_indices.shape
    max_num_seqs = cu_q_lens.shape[0] - 1
    pages_per_seq = page_indices.shape[0] // max_num_seqs
    table = page_indices.reshape(max_num_seqs, pages_per_seq)
    seq = np.repeat(np.arange(max_num_seqs), np.diff(cu_q_lens))
    seq = np.concatenate([seq, np.full(num_tokens - seq.size, max_num_seqs - 1)])
    logical = np.clip(topk_indices // page_size, 0, pages_per_seq - 1)
    rows = table[seq[:, None], logical] * page_size + topk_indices % page_size
    flat = np.arange(num_tokens * topk, dtype=np.int32).reshape(num_tokens, topk)
    pad_page, pad_offset = sparse_mla.scatter_padding_slots(
        jnp.asarray(flat), total_pages, page_size
    )
    pad_rows = np.asarray(pad_page) * page_size + np.asarray(pad_offset)
    return np.where(topk_indices == -1, pad_rows, rows)


def _rows(topk_indices, page_indices, cu_q_lens, chunk, page_size, total_pages):
    with cpu_interpret.cpu_interpret_context():
        kv_lens, rows = sparse_mla.prepare_gather_indices(
            jnp.asarray(topk_indices),
            jnp.asarray(page_indices),
            jnp.asarray(cu_q_lens),
            page_size=page_size,
            total_num_pages=total_pages,
            linear_chunk_tokens=chunk,
        )
        rows = [np.asarray(r) for r in rows]
    num_tokens, topk = topk_indices.shape
    assert len(rows) == -(-num_tokens // chunk)
    for i, r in enumerate(rows):
        assert r.shape == (min(chunk, num_tokens - i * chunk) * topk // 128, 128)
    np.testing.assert_array_equal(np.asarray(kv_lens), (topk_indices != -1).sum(axis=1))
    return np.concatenate(rows).reshape(num_tokens, topk)


CASES = {
    # 1M-token page rows, contexts across 1 and 2 table chunks, -1 padding.
    "long": (256, 2048, 4, 4096, [430, 7, 129, 255], 22843, 256, 256, 0.02, 64),
    # Pages past 2^16: one page id per table word.
    "wide_pool": (96, 256, 3, 600, [600, 1, 300], 70000, 256, 90, 0.05, 32),
    # Tokens not a multiple of 8, a ragged last chunk, garbage padding tokens.
    "ragged": (37, 384, 5, 300, [300, 2, 64, 129, 200], 1536, 64, 30, 0.1, 24),
    # Every slot of some tokens is -1 (empty rows).
    "empty_rows": (64, 128, 2, 64, [1, 64], 512, 16, 64, 0.6, 64),
}


@pytest.mark.parametrize("case", list(CASES))
def test_physical_rows_match_reference(case):
    (
        num_tokens,
        topk,
        max_num_seqs,
        pages_per_seq,
        ctx_pages,
        total_pages,
        page_size,
        used,
        pad_frac,
        chunk,
    ) = CASES[case]
    rng = np.random.default_rng(0)
    topk_indices, page_indices, cu_q_lens = _inputs(
        rng,
        num_tokens,
        topk,
        max_num_seqs,
        pages_per_seq,
        ctx_pages,
        total_pages,
        page_size,
        used,
        pad_frac,
    )
    got = _rows(topk_indices, page_indices, cu_q_lens, chunk, page_size, total_pages)
    want = _reference(topk_indices, page_indices, cu_q_lens, page_size, total_pages)
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("rows_chunk", [0, 32])
@pytest.mark.parametrize("windowed", [False, True])
@pytest.mark.parametrize("is_dcp_mode", [False, True])
@pytest.mark.parametrize("case", list(CASES))
def test_token_major_rows_match_reference(case, is_dcp_mode, windowed, rows_chunk):
    """The [tokens, topk] form `prepare_gather_indices` returns without
    `linear_chunk_tokens` (the DCP path) holds the same rows, from the
    table-resident kernel and, past its table budget, the windowed walk."""
    num_tokens, topk, max_num_seqs, pages_per_seq, ctx_pages, total_pages = CASES[case][
        :6
    ]
    page_size, used, pad_frac = CASES[case][6:9]
    rng = np.random.default_rng(1)
    topk_indices, page_indices, cu_q_lens = _inputs(
        rng,
        num_tokens,
        topk,
        max_num_seqs,
        pages_per_seq,
        ctx_pages,
        total_pages,
        page_size,
        used,
        pad_frac,
    )
    budget = 0 if windowed else sparse_mla._PHYS_TOKEN_MAJOR_TABLE_BYTES
    with (
        cpu_interpret.cpu_interpret_context(),
        mock.patch.object(sparse_mla, "_PHYS_TOKEN_MAJOR_TABLE_BYTES", budget),
    ):
        kv_lens, rows = sparse_mla.prepare_gather_indices(
            jnp.asarray(topk_indices),
            jnp.asarray(page_indices),
            jnp.asarray(cu_q_lens),
            page_size=page_size,
            total_num_pages=total_pages,
            is_dcp_mode=is_dcp_mode,
            num_valid_tokens=jnp.int32(used),
            rows_chunk_tokens=rows_chunk,
        )
    want_lens = (topk_indices != -1).sum(axis=1)
    if is_dcp_mode:
        want_lens = np.where(np.arange(num_tokens) < used, want_lens, 0)
    np.testing.assert_array_equal(np.asarray(kv_lens), want_lens)
    want = _reference(topk_indices, page_indices, cu_q_lens, page_size, total_pages)
    np.testing.assert_array_equal(np.asarray(rows), want)


def test_physical_rows_reference_catches_a_wrong_page():
    """Positive control: one page-table entry the top-k reaches, changed only
    for the kernel, must show up in the comparison."""
    (
        num_tokens,
        topk,
        max_num_seqs,
        pages_per_seq,
        ctx_pages,
        total_pages,
        page_size,
        used,
        pad_frac,
        chunk,
    ) = CASES["long"]
    rng = np.random.default_rng(0)
    topk_indices, page_indices, cu_q_lens = _inputs(
        rng,
        num_tokens,
        topk,
        max_num_seqs,
        pages_per_seq,
        ctx_pages,
        total_pages,
        page_size,
        used,
        pad_frac,
    )
    want = _reference(topk_indices, page_indices, cu_q_lens, page_size, total_pages)
    wrong = page_indices.copy()
    wrong[200] = (wrong[200] + 1) % total_pages  # sequence 0, second table chunk
    got = _rows(topk_indices, wrong, cu_q_lens, chunk, page_size, total_pages)
    assert (got != want).sum() > 0


def _finite_words(rng, shape):
    """u32 words of four finite fp8 e4m3fn bytes."""
    return rng.integers(0, 1 << 32, shape, dtype=np.uint32) & np.uint32(0xBFBFBFBF)


@pytest.mark.parametrize("num_tokens,used", [(128, 128), (128, 77)])
def test_sparse_attention_on_physical_rows_is_bitwise(num_tokens, used):
    """The uncapped SparseCore call reads `prepare_physical_rows`' rows and
    attends exactly as on the [tokens, topk] rows it replaces."""
    heads, nope, rope, topk, page_size, pages_per_seq, total_pages = (
        16,
        512,
        64,
        512,
        64,
        16,
        128,
    )
    rng = np.random.default_rng(1)
    topk_indices, page_indices, cu_q_lens = _inputs(
        rng,
        num_tokens,
        topk,
        4,
        pages_per_seq,
        [16, 9, 3, 12],
        total_pages,
        page_size,
        used,
        0.05,
    )
    distribution = jnp.array([0, 4, 4], jnp.int32)
    q = jnp.asarray(rng.standard_normal((num_tokens, heads, nope)) * 0.25, jnp.bfloat16)
    q_pe = jnp.asarray(
        rng.standard_normal((num_tokens, heads, rope)) * 0.25, jnp.bfloat16
    )
    cache_nope = jnp.asarray(_finite_words(rng, (total_pages, page_size, 128)))
    cache_rope = jnp.asarray(_finite_words(rng, (total_pages, page_size // 8, 128)))

    def run(linear):
        with (
            cpu_interpret.cpu_interpret_context(),
            mock.patch.object(
                sparse_mla, "linear_physical_rows_supported", return_value=linear
            ),
        ):
            out = sparse_mla.sparse_ragged_paged_attention(
                q,
                cache_nope,
                cache_rope,
                jnp.asarray(topk_indices),
                jnp.asarray(page_indices),
                jnp.asarray(cu_q_lens),
                distribution,
                sm_scale=(nope + rope) ** -0.5,
                k_scale=1.0,
                cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
                gather_and_attention_chunk_size=64,
                plain_body_levers=sparse_mla.PLAIN_BODY_DEFAULT,
                q_pe=q_pe,
                packed_rope=True,
                packed_gather=True,
            )
            return np.asarray(jax.lax.bitcast_convert_type(out, jnp.uint16))

    want = run(False)
    got = run(True)
    rows = cu_q_lens[-1]
    assert np.isfinite(
        np.asarray(jax.lax.bitcast_convert_type(want, jnp.bfloat16), np.float32)[:rows]
    ).all()
    np.testing.assert_array_equal(got[:rows], want[:rows])
