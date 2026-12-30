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
"""Model-agnostic tests for packed FP8 Index-K cache, MQA scorer, and top-k."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax._src import tpu_info
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.deepseek_v4.sparsecore_topk import supports_topk_width
from vllm_torchtpu.kernels.index_selection import streaming_topk
from vllm_torchtpu.kernels.index_selection.fp8.cache import (
    PackedFP8Layout,
    quantize_index_rows,
    write_fp8_records,
)
from vllm_torchtpu.kernels.index_selection.fp8.dense_logits import (
    fp8_paged_mqa_logits,
)

H = 32
D = 128
PAGE = 128


def _quantize_ue8m0(x: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    xf = x.astype(jnp.float32)
    amax = jnp.max(jnp.abs(xf), axis=-1, keepdims=True)
    raw = jnp.maximum(amax / 448.0, jnp.float32(2.0**-126))
    exp = jnp.ceil(jnp.log2(raw))
    scale = jnp.exp2(exp)
    q = jnp.clip(xf / scale, -448.0, 448.0).astype(jnp.float8_e4m3fn)
    return q, scale.squeeze(-1)


def _build_fixture(
    seed: int = 0,
    seq_lens=(300, 180),
    query_pos=((299, 200, 15), (179, 64)),
    block_table=((2, 5, 1), (6, 3, 4)),
):
    """Queries at `query_pos` see `pos + 1` keys; a position of -1 sees none."""
    rng = np.random.default_rng(seed)
    block_table = np.array(block_table, dtype=np.int32)
    pages = block_table.shape[1]
    layout = PackedFP8Layout(
        pages=int(block_table.max()) + 1, page_size=PAGE, page_stride=40
    )
    bank = jnp.zeros((layout.pages * layout.page_stride, 128), jnp.int32)
    key_vals, key_scales = [], []
    for r, n in enumerate(seq_lens):
        raw_k = jnp.asarray(rng.standard_normal((n, D)), jnp.float32).astype(
            jnp.bfloat16
        )
        kv, ks, _ = quantize_index_rows(raw_k)
        idx = np.arange(n)
        records = block_table[r, idx // PAGE] * PAGE + idx % PAGE
        (bank,) = write_fp8_records(
            (bank,), jnp.asarray(records, jnp.int32), raw_k, layout
        )
        key_vals.append(np.asarray(kv.astype(jnp.float32), np.float64))
        key_scales.append(np.asarray(ks, np.float64))

    rows_req = np.concatenate([np.full(len(p), r) for r, p in enumerate(query_pos)])
    positions = np.concatenate(query_pos).astype(np.int32)
    tokens = len(positions)
    raw_q = jnp.asarray(rng.standard_normal((tokens, H, D)), jnp.float32).astype(
        jnp.bfloat16
    )
    q8, q_scale = _quantize_ue8m0(raw_q)
    weights = jnp.asarray(rng.standard_normal((tokens, H)), jnp.float32) * q_scale
    lengths = jnp.asarray(positions + 1, jnp.int32)
    starts = jnp.asarray(
        np.concatenate([[0], np.cumsum([len(p) for p in query_pos])]), jnp.int32
    )
    width = pages * PAGE

    ref = np.full((tokens, width), -np.inf, dtype=np.float64)
    term_scale = np.zeros((tokens, width), dtype=np.float64)
    for t in range(tokens):
        r = rows_req[t]
        n = int(lengths[t])
        terms = (
            np.maximum(
                np.asarray(q8[t].astype(jnp.float32), np.float64) @ key_vals[r][:n].T,
                0.0,
            )
            * np.asarray(weights[t], np.float64)[:, None]
        )
        ref[t, :n] = terms.sum(0) * key_scales[r][:n]
        # Natural scale of the head sum's rounding error (the sum cancels).
        term_scale[t, :n] = np.abs(terms).sum(0) * key_scales[r][:n]

    return dict(
        bank=bank,
        layout=layout,
        block_table=jnp.asarray(block_table),
        q8=q8,
        weights=weights,
        ones=jnp.ones((tokens, H), jnp.float32),
        lengths=lengths,
        query_start_loc=starts,
        width=width,
        ref=ref,
        term_scale=term_scale,
    )


def test_supports_topk_width():
    assert supports_topk_width(512)
    assert supports_topk_width(2048)
    assert supports_topk_width(4096) and supports_topk_width(16)
    assert not supports_topk_width(0)
    assert not supports_topk_width(520)
    assert not supports_topk_width(4112)


def test_fp8_paged_mqa_logits_fp32_head_reduce_interpret(monkeypatch):
    if jax.default_backend() == "tpu":
        pytest.skip("covered by TPU test")
    info = tpu_info.get_tpu_info_for_chip(tpu_info.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    case = _build_fixture(7)
    got = np.asarray(
        fp8_paged_mqa_logits(
            case["q8"],
            case["bank"],
            case["weights"],
            case["lengths"],
            case["block_table"],
            query_start_loc=case["query_start_loc"],
            max_model_len=case["width"],
            q_scale=case["ones"],
            query_size=2,
            cache_layout=case["layout"],
            fp32_head_reduce=True,
            interpret=True,
        )
    )
    finite = np.isfinite(case["ref"])
    np.testing.assert_array_equal(np.isfinite(got), finite)
    np.testing.assert_allclose(got[finite], case["ref"][finite], rtol=1e-4, atol=1e-5)


def test_fp8_paged_mqa_logits_multi_tile_interpret(monkeypatch):
    """A width of several key tiles: rows ending in each tile, a row that sees
    no keys and a partial last tile; only live tiles are published."""
    if jax.default_backend() == "tpu":
        pytest.skip("covered by TPU test")
    info = tpu_info.get_tpu_info_for_chip(tpu_info.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    pages = 72  # 9216 keys: three 4096-key tiles, the last one partial
    table = np.random.default_rng(3).permutation(2 * pages).reshape(2, pages) + 1
    case = _build_fixture(
        11,
        seq_lens=(pages * PAGE, 3000),
        query_pos=((pages * PAGE - 1, 6000, 4100, 100, -1), (2999, 0)),
        block_table=table,
    )
    for query_size in (1, 4):
        got = np.asarray(
            fp8_paged_mqa_logits(
                case["q8"],
                case["bank"],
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
        )
        finite = np.isfinite(case["ref"])
        np.testing.assert_array_equal(np.isneginf(got), ~finite)
        np.testing.assert_allclose(
            got[finite], case["ref"][finite], rtol=1e-4, atol=1e-5
        )
    # Candidate blocks keep the padding path: every tile is published.
    block = 64
    got, blocks = fp8_paged_mqa_logits(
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
        candidate_block_size=block,
        fp32_head_reduce=True,
        interpret=True,
    )
    got, blocks = np.asarray(got), np.asarray(blocks)
    np.testing.assert_array_equal(np.isneginf(got), ~finite)
    np.testing.assert_allclose(got[finite], case["ref"][finite], rtol=1e-4, atol=1e-5)
    want = got.reshape(got.shape[0], -1, block).max(-1)
    newest = (np.asarray(case["lengths"]) - 1) // block
    for t, j in enumerate(newest):
        if j >= 0:
            want[t, j] = np.inf
    np.testing.assert_array_equal(blocks, want)


def _numpy_topk_ids(scores: np.ndarray, lengths: np.ndarray, k: int) -> np.ndarray:
    """Ascending ids of each row's k largest valid scores, padded with -1."""
    out = np.full((scores.shape[0], k), -1, np.int32)
    for r, n in enumerate(lengths):
        n = int(min(max(n, 0), scores.shape[1]))
        top = np.sort(np.argsort(-scores[r, :n], kind="stable")[: min(n, k)])
        out[r, : len(top)] = top
    return out


def test_streaming_topk_rejects_invalid_arguments():
    scores = jnp.zeros((4, 256), jnp.float32)
    with pytest.raises(ValueError, match="rank-2 float32"):
        streaming_topk.streaming_topk(scores.astype(jnp.bfloat16), k=32)
    with pytest.raises(ValueError, match=r"k must be in \[1, N\]"):
        streaming_topk.streaming_topk(scores, k=0)
    with pytest.raises(ValueError, match=r"k must be in \[1, N\]"):
        streaming_topk.streaming_topk(scores, k=257)
    with pytest.raises(ValueError, match="one int32 entry per score row"):
        streaming_topk.streaming_topk(
            scores, valid_lengths=jnp.zeros((3,), jnp.int32), k=32
        )
    assert not streaming_topk.is_supported(256, 0)


@pytest.mark.tpu_test
# 4 blocks of 8192 take the compiled-in visit order, 16 blocks the table.
@pytest.mark.parametrize("width", [4096, 32768, 131072])
@pytest.mark.parametrize("k", [512, 2048])
def test_tpu_streaming_topk_matches_reference(width, k):
    if jax.default_backend() != "tpu":
        pytest.skip("needs a TPU")
    assert streaming_topk.is_supported(width, k)
    rng = np.random.default_rng(11)
    rows = 16
    # Distinct scores so the expected ids are unique; covers full, partial,
    # shorter-than-k and empty rows.
    scores = rng.permutation(rows * width).reshape(rows, width).astype(np.float32)
    lengths = rng.integers(0, width + 1, rows).astype(np.int32)
    lengths[:4] = [width, k - 1, 1, 0]
    got = np.asarray(
        streaming_topk.streaming_topk(
            jnp.asarray(scores), valid_lengths=jnp.asarray(lengths), k=k
        )
    )
    np.testing.assert_array_equal(got, _numpy_topk_ids(scores, lengths, k))
    # Must-fail control: dropping a winner from the reference is detected.
    wrong = _numpy_topk_ids(scores, lengths, k)
    wrong[0, 0] = -1
    assert not np.array_equal(got, wrong)


@pytest.mark.tpu_test
@pytest.mark.parametrize("unordered", [False, True])
def test_tpu_streaming_topk_row_edges(unordered):
    """Several rows per subcore, empty rows between them, lengths at chunk edges."""
    if jax.default_backend() != "tpu":
        pytest.skip("needs a TPU")
    width, k = 32768, 512
    edges = [0, 1, 15, 16, 17, 511, 512, 513, 4095, 4096, 4097, 8191, 8192]
    edges += [8193, 16384, 32767, 32768, 0, 2, 1355]
    lengths = np.array((edges * 4)[:72], np.int32)
    rng = np.random.default_rng(5)
    scores = rng.permutation(72 * width).reshape(72, width).astype(np.float32)
    got = np.asarray(
        streaming_topk.streaming_topk(
            jnp.asarray(scores),
            valid_lengths=jnp.asarray(lengths),
            k=k,
            unordered=unordered,
        )
    )
    want = _numpy_topk_ids(scores, lengths, k)
    if unordered:
        got, want = np.sort(got, axis=1), np.sort(want, axis=1)
    np.testing.assert_array_equal(got, want)


@pytest.mark.tpu_test
@pytest.mark.parametrize("fp32_head_reduce", [True, False])
def test_tpu_fp8_paged_mqa_logits_matches_reference(fp32_head_reduce):
    if jax.default_backend() != "tpu":
        pytest.skip("needs a TPU")
    case = _build_fixture(5)
    got = np.asarray(
        fp8_paged_mqa_logits(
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
    )
    finite = np.isfinite(case["ref"])
    np.testing.assert_array_equal(np.isfinite(got), finite)
    error = np.abs(got[finite] - case["ref"][finite])
    if fp32_head_reduce:
        np.testing.assert_allclose(
            got[finite], case["ref"][finite], rtol=1e-4, atol=1e-4
        )
    else:
        # Native FP8 q.k on the TPU v7x MXU plus bf16 relu/head-sum rounding
        # stays within 2^-6 of `sum_h |relu(q.k) * w| * k_scale`.
        bound = 2.0**-6 * case["term_scale"][finite] + 1e-6
        assert np.all(error <= bound)
        # Must-fail control: an all-zero output would exceed the bound.
        assert not np.all(np.abs(case["ref"][finite]) <= bound)
