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
"""Tests for GLM-5.3-Flash pool scoring and top-512 selection.

CPU tests check the pure-JAX scorer and selector against NumPy. The TPU tests
check the packed FP8 MQA kernel (with ``fp32_head_reduce``) and the SparseCore
selectors against the same references.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax._src import tpu_info
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.deepseek_v4.sparsecore_topk import supports_topk_width
from vllm_torchtpu.kernels.glm53_dsa import kpool, selection
from vllm_torchtpu.kernels.index_selection.fp8.cache import (
    PackedFP8Layout,
    write_fp8_record_words,
)
from vllm_torchtpu.kernels.index_selection.fp8.dense_logits import (
    fp8_paged_mqa_logits,
)

H = kpool.INDEX_N_HEADS
D = kpool.INDEX_HEAD_DIM
K = kpool.INDEX_KPOOL
TOPK = kpool.INDEX_TOPK_POOLS
PAGE = 128


def _bf16(x):
    return jnp.asarray(x, jnp.float32).astype(jnp.bfloat16)


def _build_case(seed, seq_lens, query_positions, pages_per_request=None):
    """Two-level fixture: pooled records for each request plus query rows.

    Returns a dict with the packed cache, block table, queries and the NumPy
    view of every visible pool key.
    """
    rng = np.random.default_rng(seed)
    num_requests = len(seq_lens)
    max_pools = max(s // K for s in seq_lens)
    pages = pages_per_request or -(-max_pools // PAGE)
    layout = PackedFP8Layout(pages=num_requests * pages + 1, page_size=PAGE)
    bank = jnp.zeros((layout.pages * layout.page_rows, 128), jnp.int32)
    # Shuffled physical pages, page 0 left unused.
    physical = rng.permutation(np.arange(1, layout.pages))[: num_requests * pages]
    block_table = physical.reshape(num_requests, pages).astype(np.int32)
    key_values, key_scales = [], []
    for r, seq in enumerate(seq_lens):
        n = seq // K
        pooled = _bf16(rng.standard_normal((n, D)) * rng.uniform(0.5, 4.0, (n, 1)))
        values, scales = kpool.ue8m0_quantize(pooled)
        words = kpool.pack_index_records(values, scales)
        pools = np.arange(n)
        records = block_table[r, pools // PAGE] * PAGE + pools % PAGE
        (bank,) = write_fp8_record_words(
            (bank,), jnp.asarray(records, jnp.int32), words, layout
        )
        key_values.append(np.asarray(values.astype(jnp.float32), np.float64))
        key_scales.append(np.asarray(scales, np.float64))
    rows_request = np.concatenate(
        [np.full(len(p), r) for r, p in enumerate(query_positions)]
    )
    positions = np.concatenate(query_positions).astype(np.int32)
    tokens = len(positions)
    q = _bf16(rng.standard_normal((tokens, H, D)))
    q8, q_scale = kpool.quantize_query(q)
    weights = jnp.asarray(rng.standard_normal((tokens, H)), jnp.float32)
    weights = kpool.indexer_weights(weights, q_scale)
    seq = np.asarray(seq_lens, np.int32)[rows_request]
    lengths = kpool.visible_pools(jnp.asarray(positions), jnp.asarray(seq))
    starts = np.concatenate([[0], np.cumsum([len(p) for p in query_positions])])
    return dict(
        bank=bank,
        layout=layout,
        block_table=jnp.asarray(block_table),
        q8=q8,
        weights=weights,
        ones=jnp.ones((tokens, H), jnp.float32),
        lengths=lengths,
        query_start_loc=jnp.asarray(starts, jnp.int32),
        positions=positions,
        rows_request=rows_request,
        key_values=key_values,
        key_scales=key_scales,
        width=pages * PAGE,
    )


def _numpy_scores(case):
    """sum_h relu(q . k) * w, times the key scale, in float64."""
    return _numpy_head_sums(case)[0]


def _numpy_term_scale(case):
    """sum_h |relu(q . k) * w| * k_scale in float64 (0 where not visible).

    The natural scale of a score's rounding error: the head sum cancels.
    """
    return _numpy_head_sums(case)[1]


def _numpy_head_sums(case):
    q = np.asarray(case["q8"].astype(jnp.float32), np.float64)
    w = np.asarray(case["weights"], np.float64)
    lengths = np.asarray(case["lengths"])
    out = np.full((q.shape[0], case["width"]), -np.inf)
    scale = np.zeros((q.shape[0], case["width"]))
    for t in range(q.shape[0]):
        r = case["rows_request"][t]
        n = lengths[t]
        keys = case["key_values"][r][:n]
        terms = np.maximum(q[t] @ keys.T, 0.0) * w[t][:, None]
        k_scale = case["key_scales"][r][:n]
        out[t, :n] = terms.sum(0) * k_scale
        scale[t, :n] = np.abs(terms).sum(0) * k_scale
    return out, scale


def _scores(case, fp32_head_reduce=True):
    return selection.paged_index_scores_reference(
        case["q8"],
        case["bank"],
        case["weights"],
        case["lengths"],
        case["block_table"],
        query_start_loc=case["query_start_loc"],
        max_model_len=case["width"],
        q_scale=case["ones"],
        cache_layout=case["layout"],
        fp32_head_reduce=fp32_head_reduce,
    )


def _top_sets(ids):
    return [set(int(i) for i in row if i >= 0) for row in np.asarray(ids)]


SEQ_LENS = [4100, 2600]
QUERY_POSITIONS = [
    # Decode-like rows near the end and early prefill rows of request 0.
    [4099, 4098, 4097, 4096, 2047, 2051, 100, 3],
    # A verify window of request 1.
    [2596, 2597, 2598, 2599],
]


def test_scorer_matches_numpy_fp32_head_reduce():
    case = _build_case(0, SEQ_LENS, QUERY_POSITIONS)
    got = np.asarray(_scores(case))
    ref = _numpy_scores(case)
    finite = np.isfinite(ref)
    np.testing.assert_array_equal(np.isfinite(got), finite)
    np.testing.assert_allclose(got[finite], ref[finite], rtol=2e-5, atol=1e-6)


def test_top512_set_equality_and_visibility():
    case = _build_case(1, SEQ_LENS, QUERY_POSITIONS)
    scores = _scores(case)
    lengths = np.asarray(case["lengths"])
    ids = selection.select_pools(scores, case["lengths"], TOPK)
    assert ids.shape == (len(lengths), TOPK) and ids.dtype == jnp.int32
    ref = _numpy_scores(case)
    for t, chosen in enumerate(_top_sets(ids)):
        n = int(lengths[t])
        assert n == min(
            SEQ_LENS[case["rows_request"][t]] // K, (case["positions"][t] + 1) // K
        )
        assert all(i < n for i in chosen)
        assert len(chosen) == min(n, TOPK)
        expected = set(np.argsort(-ref[t][:n], kind="stable")[:TOPK].tolist())
        if n <= TOPK:
            assert chosen == set(range(n))
        else:
            assert chosen == expected


def test_bf16_head_reduce_overlap():
    case = _build_case(2, SEQ_LENS, QUERY_POSITIONS)
    f32 = _top_sets(selection.select_pools(_scores(case, True), case["lengths"]))
    bf16 = _top_sets(selection.select_pools(_scores(case, False), case["lengths"]))
    for a, b in zip(f32, bf16):
        assert len(a & b) >= 0.9 * len(a)


def test_select_pools_short_widths_and_padding():
    scores = jnp.asarray(np.random.default_rng(3).standard_normal((3, 64)), jnp.float32)
    lengths = jnp.asarray([64, 10, 0], jnp.int32)
    ids = np.asarray(selection.select_pools(scores, lengths, k=TOPK))
    assert ids.shape == (3, TOPK)
    assert _top_sets(ids) == [set(range(64)), set(range(10)), set()]


def test_supports_topk_width():
    assert supports_topk_width(TOPK)
    assert supports_topk_width(4096) and supports_topk_width(16)
    assert not supports_topk_width(0)
    assert not supports_topk_width(520)
    assert not supports_topk_width(4112)


def test_end_to_end_short_sequence_selects_every_token():
    """kpool records -> score -> top-512 -> expansion is causal at <= 2051 tokens."""
    rng = np.random.default_rng(4)
    seq = 2050
    ring = jnp.zeros((1, 2, 8, D), jnp.bfloat16)
    ape = jnp.asarray(rng.standard_normal((K, D)), jnp.float32)
    positions = jnp.arange(seq, dtype=jnp.int32)
    slots = jnp.zeros(seq, jnp.int32)
    k = _bf16(rng.standard_normal((seq, D)))
    gate = _bf16(rng.standard_normal((seq, D)))
    words, complete, _ = kpool.compress_pools(k, gate, ape, positions, slots, ring)
    layout = PackedFP8Layout(pages=5, page_size=PAGE)
    block_table = jnp.asarray([[3, 1, 4, 0, 2]], jnp.int32)
    records_per_block = PAGE
    record_ids = kpool.index_record_ids(
        positions, complete, jnp.tile(block_table, (seq, 1)), records_per_block
    )
    bank = jnp.zeros((layout.pages * layout.page_rows, 128), jnp.int32)
    (bank,) = write_fp8_record_words((bank,), record_ids, words, layout)
    rows = jnp.asarray([seq - 1, seq - 2, 1000, 0], jnp.int32)
    q8, q_scale = kpool.quantize_query(_bf16(rng.standard_normal((4, H, D))))
    weights = kpool.indexer_weights(
        jnp.asarray(rng.standard_normal((4, H)), jnp.float32), q_scale
    )
    lengths = kpool.visible_pools(rows, jnp.full((4,), seq, jnp.int32))
    scores = selection.paged_index_scores_reference(
        q8,
        bank,
        weights,
        lengths,
        block_table,
        query_start_loc=jnp.asarray([0, 4], jnp.int32),
        max_model_len=5 * PAGE,
        q_scale=jnp.ones((4, H), jnp.float32),
        cache_layout=layout,
    )
    ids = selection.select_pools(scores, lengths)
    tokens = kpool.expand_pools_and_append_tail(ids, rows)
    np.testing.assert_array_equal(
        np.asarray(tokens), np.asarray(kpool.causal_token_rows(rows, 2176))
    )


@pytest.mark.parametrize("query_size", [4, 8, 16, 32])
@pytest.mark.parametrize("bank_dtype", [jnp.int32, jnp.uint32])
def test_dense_logits_fp32_head_reduce_interpret(monkeypatch, bank_dtype, query_size):
    """The packed FP8 MQA kernel's FP32 path in Pallas interpret mode on CPU.

    The BF16 path packs head pairs with a TPU-only primitive and is covered by
    the TPU test below. A uint32 bank (the GLM-5.3 aux owner) scores the same.
    """
    if jax.default_backend() == "tpu":
        pytest.skip("covered by the TPU test")
    info = tpu_info.get_tpu_info_for_chip(tpu_info.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    case = _build_case(7, SEQ_LENS, QUERY_POSITIONS)
    got = fp8_paged_mqa_logits(
        case["q8"],
        jax.lax.bitcast_convert_type(case["bank"], bank_dtype),
        case["weights"],
        case["lengths"],
        case["block_table"],
        query_start_loc=case["query_start_loc"],
        max_model_len=case["width"],
        q_scale=case["ones"],
        query_size=query_size,
        cache_layout=case["layout"],
        fp32_head_reduce=True,
        interpret=True,
    )
    got = np.asarray(got)
    ref = np.asarray(_scores(case))
    finite = np.isfinite(ref)
    np.testing.assert_array_equal(np.isfinite(got), finite)
    np.testing.assert_allclose(got[finite], ref[finite], rtol=1e-5, atol=1e-6)
    ids = selection.select_pools(jnp.asarray(got), case["lengths"])
    ref_ids = selection.select_pools(jnp.asarray(ref), case["lengths"])
    assert _top_sets(ids) == _top_sets(ref_ids)


@pytest.mark.tpu_test
@pytest.mark.parametrize("fp32_head_reduce", [True, False])
def test_tpu_dense_logits_kernel_matches_reference(fp32_head_reduce):
    if jax.default_backend() != "tpu":
        pytest.skip("needs a TPU")
    case = _build_case(5, [16384, 9000], [[16383, 16000, 9001], [8999, 4000]])
    got = fp8_paged_mqa_logits(
        case["q8"],
        case["bank"],
        case["weights"],
        case["lengths"],
        case["block_table"],
        query_start_loc=case["query_start_loc"],
        max_model_len=case["width"],
        q_scale=case["ones"],
        query_size=1,
        cache_layout=case["layout"],
        fp32_head_reduce=fp32_head_reduce,
    )
    ref = np.asarray(_scores(case, fp32_head_reduce))
    got = np.asarray(got)
    finite = np.isfinite(ref)
    np.testing.assert_array_equal(np.isfinite(got), finite)
    error = np.abs(got[finite] - ref[finite])
    term_scale = _numpy_term_scale(case)[finite]
    if fp32_head_reduce:
        # bf16 MXU operands: exact products, FP32 accumulation and head sum.
        np.testing.assert_allclose(got[finite], ref[finite], rtol=1e-4, atol=1e-4)
        exact = _numpy_scores(case)[finite]
        np.testing.assert_allclose(got[finite], exact, rtol=1e-4, atol=1e-4)
        assert np.all(error <= 1e-5 * term_scale + 1e-6)
    else:
        # Native FP8 q.k on TPU v7x MXU plus packed-bf16 relu/head-sum rounding
        # stays within ~1e-2 of `sum_h |relu(q.k) * w| * k_scale` (<= 2^-6).
        assert np.all(error <= 2.0**-6 * term_scale + 1e-6)


@pytest.mark.tpu_test
@pytest.mark.parametrize("width", [4096, 32768])
def test_tpu_select_pools_matches_reference(width):
    if jax.default_backend() != "tpu":
        pytest.skip("needs a TPU")
    rng = np.random.default_rng(6)
    scores = jnp.asarray(rng.standard_normal((16, width)), jnp.float32)
    lengths = jnp.asarray(rng.integers(0, width + 1, 16), jnp.int32)
    got = selection.select_pools(scores, lengths)
    ref = selection.select_pools(scores, lengths, use_sparsecore=False)
    assert _top_sets(got) == _top_sets(ref)
