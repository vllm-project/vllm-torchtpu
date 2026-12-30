# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Tests for GLM-5.2 DSV4.1 dense-v2 indexer adaptation (DCP1 prefill & DCP2 decode)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
    DCP_AXIS_NAME,
    KVLayout,
    cp_local_to_global,
    streamindex_topk,
    streamindex_topk_dcp,
    streaming_topk,
)
from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk.streamindex_topk import (
    _effective_row_lengths,
    select_with_glm52_prefill_window,
)
from vllm_torchtpu.kernels.deepseek_v41.index_selection import (
    block_topk,
    fused_score_topk,
    glm52_dense,
    gvr_sparsecore_topk,
)
from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8 import dense_logits_v2
from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.cache import (
    PackedFP8Layout,
)
from vllm_torchtpu.kernels.deepseek_v41.indexer import pipeline_score_topk

HEADS = 32
HEAD_DIM = 128
TOPK = 2048
PAGE_SIZE = 1024


def _require_v7_sparsecore():
    if jax.default_backend() != "tpu":
        pytest.skip("requires TPU backend")
    info = pltpu.get_tpu_info()
    if info.generation != 7 or info.sparse_core is None:
        pytest.skip("requires TPU v7 with SparseCore")


def _build_sal_cache(
    num_pages: int, *, seed: int = 42, dcp_size: int = 1
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    total_pages = dcp_size * num_pages
    cache = np.zeros((total_pages, 33, 4, PAGE_SIZE), dtype=np.uint8)
    # Build a small table of finite E4M3FN bytes so every page gets distinct keys
    # in <0.3s without artificial duplicate-page ties at 1M length.
    lut_f32 = rng.standard_normal((256,), dtype=np.float32) * 0.5
    lut_u8 = np.asarray(jnp.asarray(lut_f32, dtype=jnp.float8_e4m3fn).view(jnp.uint8))
    idx = rng.integers(0, 256, size=(total_pages, 32, 4, PAGE_SIZE), dtype=np.uint8)
    cache[:, :32] = lut_u8[idx]
    cache[:, 32, 0] = rng.integers(
        124, 131, size=(total_pages, PAGE_SIZE), dtype=np.uint8
    )
    return cache


def _decode_sal_pages(cache_np: np.ndarray, page_ids: np.ndarray):
    selected = cache_np[page_ids]
    k_u8 = selected[:, :32, :, :].reshape(-1, 128, PAGE_SIZE)
    k_u8 = np.transpose(k_u8, (0, 2, 1)).reshape(-1, HEAD_DIM)
    k_f32 = np.asarray(jnp.asarray(k_u8).view(jnp.float8_e4m3fn).astype(jnp.float32))
    s_u8 = selected[:, 32, 0, :].reshape(-1).astype(np.uint32)
    s_f32 = (s_u8 << 23).view(np.float32)
    return k_f32, s_f32


# ---------------------------------------------------------------------------
# CPU contract tests (always run)
# ---------------------------------------------------------------------------


def test_default_env_flag_enabled(monkeypatch):
    assert envs.TPU_GLM_DENSE_INDEXER_V2 is True
    assert envs.TPU_GLM_DENSE_INDEXER_FUSED is True
    assert envs.TPU_GLM_DENSE_INDEXER_SELECTOR == "auto"
    assert envs.TPU_GLM_DENSE_INDEXER_DECODE_SELECTOR == "auto"

    with monkeypatch.context() as mp:
        mp.setenv("TPU_GLM_DENSE_INDEXER_SELECTOR", "gvr")
        with pytest.raises(ValueError, match="TPU_GLM_DENSE_INDEXER_SELECTOR"):
            _ = envs.TPU_GLM_DENSE_INDEXER_SELECTOR
    with monkeypatch.context() as mp:
        mp.setenv("TPU_GLM_DENSE_INDEXER_DECODE_SELECTOR", "streaming_topk")
        with pytest.raises(ValueError, match="TPU_GLM_DENSE_INDEXER_DECODE_SELECTOR"):
            _ = envs.TPU_GLM_DENSE_INDEXER_DECODE_SELECTOR


def test_unknown_selector_raises_value_error(monkeypatch):
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    cache_kv = jnp.zeros((16, 33, 4, PAGE_SIZE), dtype=jnp.uint8)
    page_indices = jnp.zeros((8 * 64,), dtype=jnp.int32)
    seq_lens = jnp.full((8,), 8192, dtype=jnp.int32)
    q = jnp.zeros((48, HEADS, HEAD_DIM), dtype=jnp.float8_e4m3fn)
    w = jnp.ones((48, HEADS), dtype=jnp.float32)
    cq = jnp.array([0, 6, 12, 18, 24, 30, 36, 42, 48], dtype=jnp.int32)
    dist = jnp.array([0, 0, 8], dtype=jnp.int32)

    with pytest.raises(ValueError, match="Unknown selector"):
        glm52_dense.supports_glm52_dense_indexer(
            q,
            cache_kv,
            page_indices,
            seq_lens,
            k=TOPK,
            kv_layout=KVLayout.SEQ_ALONG_LANE,
            selector="gvr",
        )
    with pytest.raises(ValueError, match="Unknown selector"):
        glm52_dense.glm52_dense_indexer_local(
            q,
            w,
            cache_kv,
            seq_lens,
            page_indices.reshape(8, 64),
            cq,
            dist,
            k=TOPK,
            selector="gvr",
        )
    # streaming_topk does not support DCP (return_scores=True).
    assert not glm52_dense.supports_glm52_dense_indexer(
        q,
        cache_kv,
        page_indices,
        seq_lens,
        k=TOPK,
        kv_layout=KVLayout.SEQ_ALONG_LANE,
        dcp_size=2,
        selector="streaming_topk",
    )


def test_choose_selector_prefers_streaming_for_pipelined_prefill(monkeypatch):
    monkeypatch.setattr(gvr_sparsecore_topk, "is_supported", lambda *_a, **_kw: True)
    monkeypatch.setattr(streaming_topk, "is_supported", lambda *_a, **_kw: True)
    monkeypatch.setattr(block_topk, "is_supported", lambda *_a, **_kw: True)

    assert (
        glm52_dense._choose_selector(
            128, 1048576, 2048, return_scores=False, pipelined=True
        )
        == "streaming_topk"
    )
    # Unchunked decode (pipelined=False) and DCP stay on block_topk.
    assert (
        glm52_dense._choose_selector(
            48, 524288, 2048, return_scores=False, pipelined=False
        )
        == "block_topk"
    )
    assert (
        glm52_dense._choose_selector(
            48, 524288, 2048, return_scores=True, pipelined=False
        )
        == "block_topk"
    )
    assert (
        glm52_dense._choose_selector(
            128, 524288, 2048, return_scores=True, pipelined=True
        )
        == "block_topk"
    )
    # Falls back to gvr_sparsecore_topk if streaming_topk is unsupported.
    monkeypatch.setattr(streaming_topk, "is_supported", lambda *_a, **_kw: False)
    assert (
        glm52_dense._choose_selector(
            128, 1048576, 2048, return_scores=False, pipelined=True
        )
        == "gvr_sparsecore_topk"
    )


def test_fused_prefill_only_gates_glm52_dense_indexer_local(monkeypatch):
    """Verify use_fused routes prefill (>128, DCP1) to fused and decode to baseline."""
    k = 2048
    pages_per_seq = 128  # 131K width -> exercises 64K active-length dynamic bounding
    cache_kv = jnp.zeros((16, 33, 4, PAGE_SIZE), dtype=jnp.uint8)
    local_page_table = jnp.zeros((8, pages_per_seq), dtype=jnp.int32)
    distribution = jnp.array([0, 0, 1], dtype=jnp.int32)

    fused_widths: list[int] = []
    baseline_calls: list[int] = []

    from types import SimpleNamespace

    monkeypatch.setattr(fused_score_topk, "is_supported", lambda *_a, **_kw: True)
    monkeypatch.setattr(
        glm52_dense, "_choose_selector", lambda *_a, **_kw: "block_topk"
    )
    monkeypatch.setattr(
        glm52_dense.pltpu,
        "get_tpu_info",
        lambda: SimpleNamespace(num_sublanes=8, num_lanes=128),
    )

    def fake_fused(q_, *_args, width: int, **_kwargs):
        fused_widths.append(width)
        return jnp.full((q_.shape[0], k), width, dtype=jnp.int32)

    def fake_dense_logits(q_, *_args, max_model_len: int, query_count=None, **_kwargs):
        rows = q_.shape[0] if query_count is None else query_count
        baseline_calls.append(max_model_len)
        return (
            jnp.zeros((rows, max_model_len), dtype=jnp.float32),
            jnp.zeros((rows, max_model_len // 8), dtype=jnp.float32),
        )

    def fake_block_topk(scores_, *_args, return_scores=False, **_kwargs):
        ids = jnp.full((scores_.shape[0], k), 7, dtype=jnp.int32)
        if return_scores:
            return ids, jnp.zeros_like(ids)
        return ids

    monkeypatch.setattr(fused_score_topk, "fused_score_and_block_topk", fake_fused)
    monkeypatch.setattr(glm52_dense, "dense_logits_v2", fake_dense_logits)
    monkeypatch.setattr(block_topk, "block_topk", fake_block_topk)

    def make_inputs(tokens: int, seq_len: int):
        q = jnp.zeros((tokens, HEADS, HEAD_DIM), dtype=jnp.float8_e4m3fn)
        weights = jnp.ones((tokens, HEADS), dtype=jnp.float32)
        seq_lens = jnp.array([seq_len] + [0] * 7, dtype=jnp.int32)
        cu_q_lens = jnp.array([0, tokens] + [tokens] * 7, dtype=jnp.int32)
        return q, weights, seq_lens, cu_q_lens

    # 1. Prefill (T=1024) with use_fused=False stays on baseline path.
    q_pf, w_pf, sl_short, cq_pf = make_inputs(1024, 4096)
    out_default = glm52_dense.glm52_dense_indexer_local(
        q_pf, w_pf, cache_kv, sl_short, local_page_table, cq_pf, distribution, k=k
    )
    assert fused_widths == []
    assert baseline_calls != []
    assert int(out_default[0, 0]) == 7

    # 2. Prefill (T=1024) with use_fused=True dispatches directly at full width
    # with zero outer lax.cond width branching.
    baseline_calls.clear()
    out_fused_short = glm52_dense.glm52_dense_indexer_local(
        q_pf,
        w_pf,
        cache_kv,
        sl_short,
        local_page_table,
        cq_pf,
        distribution,
        k=k,
        use_fused=True,
    )
    assert baseline_calls == []
    assert fused_widths == [131072]
    assert int(out_fused_short[0, 0]) == 131072

    # Long active length (> 65536) takes the exact same direct full-width path.
    fused_widths.clear()
    sl_long = jnp.array([100000] + [0] * 7, dtype=jnp.int32)
    out_fused_full = glm52_dense.glm52_dense_indexer_local(
        q_pf,
        w_pf,
        cache_kv,
        sl_long,
        local_page_table,
        cq_pf,
        distribution,
        k=k,
        use_fused=True,
    )
    assert baseline_calls == []
    assert fused_widths == [131072]
    assert int(out_fused_full[0, 0]) == 131072

    # 3. Explicit selector="fused" works for prefill even when use_fused=False.
    fused_widths.clear()
    out_explicit = glm52_dense.glm52_dense_indexer_local(
        q_pf,
        w_pf,
        cache_kv,
        sl_short,
        local_page_table,
        cq_pf,
        distribution,
        k=k,
        selector="fused",
    )
    assert baseline_calls == []
    assert fused_widths == [131072]
    assert int(out_explicit[0, 0]) == 131072

    # 4. Decode buckets (T <= 128) and return_scores=True (DCP2) NEVER enter fused.
    for decode_tokens in (48, 64, 128):
        fused_widths.clear()
        baseline_calls.clear()
        q_d, w_d, sl_d, cq_d = make_inputs(decode_tokens, 4096)
        out_dec = glm52_dense.glm52_dense_indexer_local(
            q_d,
            w_d,
            cache_kv,
            sl_d,
            local_page_table,
            cq_d,
            distribution,
            k=k,
            use_fused=True,
        )
        assert fused_widths == []
        assert baseline_calls == [131072]
        assert int(out_dec[0, 0]) == 7

    fused_widths.clear()
    baseline_calls.clear()
    out_dcp = glm52_dense.glm52_dense_indexer_local(
        q_pf,
        w_pf,
        cache_kv,
        sl_short,
        local_page_table,
        cq_pf,
        distribution,
        k=k,
        return_scores=True,
        use_fused=True,
    )
    assert fused_widths == []
    assert baseline_calls != []
    assert isinstance(out_dcp, tuple)

    # Explicit selector="fused" on decode or return_scores=True raises ValueError.
    q_d, w_d, sl_d, cq_d = make_inputs(48, 4096)
    with pytest.raises(ValueError, match="prefill-only"):
        glm52_dense.glm52_dense_indexer_local(
            q_d,
            w_d,
            cache_kv,
            sl_d,
            local_page_table,
            cq_d,
            distribution,
            k=k,
            selector="fused",
        )


def test_supports_glm52_dense_indexer_gates_fused_and_decode(monkeypatch):
    """Flag-off supports_glm52_dense_indexer never admits fused-only or decode fused."""
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    monkeypatch.setattr(fused_score_topk, "is_supported", lambda *_a, **_kw: True)
    monkeypatch.setattr(glm52_dense, "_choose_selector", lambda *_a, **_kw: None)

    cache_kv = jnp.zeros((16, 33, 4, PAGE_SIZE), dtype=jnp.uint8)
    page_indices = jnp.zeros((8 * 128,), dtype=jnp.int32)
    seq_lens = jnp.zeros((8,), dtype=jnp.int32)
    q_prefill = jnp.zeros((1024, HEADS, HEAD_DIM), dtype=jnp.float8_e4m3fn)
    q_decode = jnp.zeros((48, HEADS, HEAD_DIM), dtype=jnp.float8_e4m3fn)

    # Default use_fused=False must return False when only fused would fit.
    assert not glm52_dense.supports_glm52_dense_indexer(
        q_prefill,
        cache_kv,
        page_indices,
        seq_lens,
        k=2048,
        kv_layout=KVLayout.SEQ_ALONG_LANE,
        dcp_size=1,
    )
    # use_fused=True rejects decode (T<=128), DCP>1, and explicit chunk_rows.
    assert not glm52_dense.supports_glm52_dense_indexer(
        q_decode,
        cache_kv,
        page_indices,
        seq_lens,
        k=2048,
        kv_layout=KVLayout.SEQ_ALONG_LANE,
        dcp_size=1,
        use_fused=True,
    )
    assert not glm52_dense.supports_glm52_dense_indexer(
        q_prefill,
        cache_kv,
        page_indices,
        seq_lens,
        k=2048,
        kv_layout=KVLayout.SEQ_ALONG_LANE,
        dcp_size=2,
        use_fused=True,
    )
    assert not glm52_dense.supports_glm52_dense_indexer(
        q_prefill,
        cache_kv,
        page_indices,
        seq_lens,
        k=2048,
        kv_layout=KVLayout.SEQ_ALONG_LANE,
        dcp_size=1,
        chunk_rows=128,
        use_fused=True,
    )
    # use_fused=True admits eligible unchunked DCP1 prefill.
    assert glm52_dense.supports_glm52_dense_indexer(
        q_prefill,
        cache_kv,
        page_indices,
        seq_lens,
        k=2048,
        kv_layout=KVLayout.SEQ_ALONG_LANE,
        dcp_size=1,
        use_fused=True,
    )


def test_resolve_query_size_and_fused_group_ids():
    assert glm52_dense._resolve_query_size(48, None) == 6
    assert glm52_dense._resolve_query_size(128, None) == 6
    assert glm52_dense._resolve_query_size(256, None) == 8
    assert glm52_dense._resolve_query_size(1024, None) == 8
    assert glm52_dense._resolve_query_size(1024, 6) == 6

    g0, g1 = glm52_dense._alloc_fused_group_ids(0, 2)
    h0, h1 = glm52_dense._alloc_fused_group_ids(1, 2)
    assert len({g0, g1, h0, h1}) == 4
    assert g1 == g0 + 1
    assert h1 == h0 + 1


@pytest.mark.parametrize(
    "rows,width,k,bsz,mblk,wrap,return_scores",
    [
        # Prefill 64K fast path (resident SC, unwrapped ring)
        (1024, 65536, 2048, 8, None, False, False),
        # Prefill 131K path (given maxima, unwrapped ring: 1024*131072 == 128M)
        (1024, 131072, 2048, 8, 8, False, False),
        # Prefill 1M path (folded 16->8 maxima, wrapped ring)
        (1024, 1048576, 2048, 16, 8, True, False),
        # Decode DCP2 64K path (resident SC, return_scores=True)
        (48, 65536, 2048, 8, None, False, True),
        # Decode DCP2 512K path (given maxima, return_scores=True)
        (48, 524288, 2048, 8, 8, False, True),
        # MTP5 draft T=8 DCP2 64K path
        (8, 65536, 2048, 8, None, False, True),
    ],
)
def test_fused_sc_plan_vmem_budget_glm54_shapes(
    rows, width, k, bsz, mblk, wrap, return_scores
):
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    sp = fused_score_topk._sc_plan(
        info,
        rows,
        width,
        k,
        bsz,
        mblk,
        0,
        0,
        wrap,
        return_scores=return_scores,
    )
    assert sp is not None
    sc = info.sparse_core
    assert sc is not None
    stride, ring, actual_wrap = fused_score_topk._ring_geometry(
        rows, width, sc.num_cores, sc.num_subcores
    )
    assert actual_wrap == wrap
    assert ring * width <= fused_score_topk.FUSED_SCORE_ELEMENTS
    plan = fused_score_topk._Plan(
        info=info,
        sc_cores=sc.num_cores,
        sc_subcores=sc.num_subcores,
        sc_lanes=sc.num_lanes,
        sc_vmem_bytes=sc.vmem_capacity_bytes,
        tile=8 if rows > 128 else 6,
        key_tile=min(width, 65536),
        plan=[],
        capacity=width,
        stride=stride,
        ring_rows=ring,
        wrap=wrap,
        given=mblk is not None,
        sel_block=bsz,
        max_block=mblk or bsz,
        sp=sp,
    )
    _, _, _, _, _, _, total_words = fused_score_topk._sc_scratch_layout(plan, k, 0)
    assert 4 * total_words <= sc.vmem_capacity_bytes


@pytest.mark.parametrize(
    ("pages", "lengths", "distribution", "expected_pages"),
    [
        (1024, [65536, 49152, 1048576], [0, 2, 2], 64),
        (1024, [49152, 65536, 1048576], [1, 1, 2], 64),
        (1024, [49152, 65537, 0], [0, 2, 2], 1024),
        (1024, [1048576, 49152, 0], [1, 1, 2], 1024),
        (1024, [49152, 49152, 0], [2, 2, 2], 1024),
        (32, [16000, 32000, 0], [0, 2, 2], 32),
    ],
)
def test_glm52_prefill_page_window(pages, lengths, distribution, expected_pages):
    num_seqs = len(lengths)
    # Distinct physical IDs expose slicing the flattened table across requests.
    table = (
        np.random.default_rng(42).permutation(num_seqs * pages).reshape(num_seqs, pages)
    )

    def probe(page_ids):
        view = page_ids.reshape(num_seqs, -1)
        return jnp.pad(view, ((0, 0), (0, pages - view.shape[1])), constant_values=-1)

    @jax.jit
    def run(page_ids, seq_lens, partitions):
        return select_with_glm52_prefill_window(probe, page_ids, seq_lens, partitions)

    actual = run(
        jnp.asarray(table.ravel()), jnp.array(lengths), jnp.array(distribution)
    )
    expected = table.copy()
    expected[:, expected_pages:] = -1
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("active", [0, 7, 8])
def test_decode_row_lengths_match_gather(active):
    # Empty requests, long and clipped rows, uneven query counts and idle slots.
    lengths = jnp.array([1, 2049, 0, 2047, 89984, 262144, 5, 1040000], jnp.int32)
    offsets = jnp.array([0, 1, 7, 7, 10, 16, 24, 29, 35], jnp.int32)
    distribution = jnp.array([0, 0, active], jnp.int32)
    for rank in (0, 1):
        expected = _effective_row_lengths(
            lengths, offsets, distribution, 48, 65536, 1, rank, 2, 4
        )
        actual = glm52_dense._decode_row_lengths(
            lengths, offsets, distribution, 48, 65536, rank, 2, 4
        )
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(actual[int(offsets[active]) :], 0)


def test_resolve_chunk_rows_glm52_buckets():
    # DCP2 decode (512K width): decode buckets stay unchunked; T=1024 chunks to 128.
    for t in (8, 16, 32, 48, 64, 128):
        assert glm52_dense._resolve_chunk_rows(t, 524288, None) == t
    assert glm52_dense._resolve_chunk_rows(512, 524288, None) == 128
    assert glm52_dense._resolve_chunk_rows(1024, 524288, None) == 128

    # DCP1 prefill (1M width): always chunks into >= 2 tiles for TC/SC overlap
    # while keeping each score tile <= 1 GiB.
    assert glm52_dense._resolve_chunk_rows(256, 1048576, None) == 128
    assert glm52_dense._resolve_chunk_rows(512, 1048576, None) == 128
    assert glm52_dense._resolve_chunk_rows(1024, 1048576, None) == 128
    # DCP1 short prefill window (64K width): also chunks into >= 2 tiles so
    # dense_logits_v2 and block_topk overlap on TC/SC.
    assert glm52_dense._resolve_chunk_rows(256, 65536, None) == 128
    assert glm52_dense._resolve_chunk_rows(512, 65536, None) == 128
    assert glm52_dense._resolve_chunk_rows(1024, 65536, None) == 128
    # Explicit 256-row tiles remain available.
    assert glm52_dense._resolve_chunk_rows(1024, 1048576, 256) == 256

    # Explicit chunk_rows is respected when it divides tokens.
    assert glm52_dense._resolve_chunk_rows(1024, 1048576, 128) == 128
    # Non-divisor explicit chunk_rows falls back to automatic sizing.
    assert glm52_dense._resolve_chunk_rows(48, 524288, 32) == 48


def test_supports_shape_contract_positive_and_negative():
    q = jnp.zeros((48, 32, 128), dtype=jnp.float8_e4m3fn)
    cache_sal = jnp.zeros((64, 33, 4, 1024), dtype=jnp.uint8)
    page_indices = jnp.zeros((8 * 512,), dtype=jnp.int32)
    seq_lens = jnp.zeros((8,), dtype=jnp.int32)

    # Valid GLM-5.2 DCP2 (512K) and DCP1 (1M) shapes are accepted.
    ok, width = glm52_dense._supports_glm52_dense_indexer_shapes(
        q,
        cache_sal,
        page_indices,
        seq_lens,
        k=2048,
        kv_layout=KVLayout.SEQ_ALONG_LANE,
        dcp_size=2,
    )
    assert ok and width == 512 * 1024

    ok1, width1 = glm52_dense._supports_glm52_dense_indexer_shapes(
        jnp.zeros((1024, 32, 128), dtype=jnp.float8_e4m3fn),
        cache_sal,
        jnp.zeros((8 * 1024,), dtype=jnp.int32),
        seq_lens,
        k=2048,
        kv_layout=KVLayout.SEQ_ALONG_LANE,
        dcp_size=1,
    )
    assert ok1 and width1 == 1024 * 1024

    # Wrong layout is rejected.
    assert not glm52_dense._supports_glm52_dense_indexer_shapes(
        q,
        cache_sal,
        page_indices,
        seq_lens,
        k=2048,
        kv_layout=KVLayout.HEAD_ALONG_SUBLANE,
        dcp_size=2,
    )[0]
    # Score width <= k is rejected.
    assert not glm52_dense._supports_glm52_dense_indexer_shapes(
        q,
        cache_sal,
        jnp.zeros((8 * 2,), dtype=jnp.int32),
        seq_lens,
        k=2048,
        kv_layout=KVLayout.SEQ_ALONG_LANE,
        dcp_size=2,
    )[0]
    # Wrong head count is rejected.
    assert not glm52_dense._supports_glm52_dense_indexer_shapes(
        jnp.zeros((48, 64, 128), dtype=jnp.float8_e4m3fn),
        cache_sal,
        page_indices,
        seq_lens,
        k=2048,
        kv_layout=KVLayout.SEQ_ALONG_LANE,
        dcp_size=2,
    )[0]
    # Page size < 1024 (not divisible by v7x 4*mxu_column_size) is rejected.
    assert not glm52_dense._supports_glm52_dense_indexer_shapes(
        q,
        jnp.zeros((64, 33, 4, 512), dtype=jnp.uint8),
        page_indices,
        seq_lens,
        k=2048,
        kv_layout=KVLayout.SEQ_ALONG_LANE,
        dcp_size=2,
    )[0]
    # Odd token count with dcp_size=2 is rejected.
    assert not glm52_dense._supports_glm52_dense_indexer_shapes(
        jnp.zeros((47, 32, 128), dtype=jnp.float8_e4m3fn),
        cache_sal,
        page_indices,
        seq_lens,
        k=2048,
        kv_layout=KVLayout.SEQ_ALONG_LANE,
        dcp_size=2,
    )[0]


@pytest.mark.parametrize("num_tiles", [1, 4, 17, 18])
def test_pipeline_score_topk_unrolled_and_loop_tails(num_tiles):
    """Exercise both unrolled (<=16) and rolled _pipeline_loop (odd/even >16)."""
    tile_rows = 4
    width = 8
    total = num_tiles * tile_rows
    base = jnp.arange(total * width, dtype=jnp.int32).reshape(total, width)

    def score(start, group=None):
        del group
        return jax.lax.dynamic_slice_in_dim(base, start, tile_rows, axis=0) * 3 + 1

    def select(tile, scores, group=None):
        del group
        return scores + tile * 1000

    init = jnp.full((total, width), -1, dtype=jnp.int32)
    actual = jax.jit(
        lambda: pipeline_score_topk(
            num_tiles,
            tile_rows,
            score,
            select,
            init,
            scheduling_group_slot=2,
        )
    )()
    tile_ids = jnp.repeat(jnp.arange(num_tiles, dtype=jnp.int32), tile_rows)[:, None]
    expected = base * 3 + 1 + tile_ids * 1000
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


def test_mla_attention_op_glm_dense_v2_dispatch_and_fallback(monkeypatch):
    """Verify VllmTPUSparseAttnIndexer dispatches to dense_v2 or falls back."""
    from types import SimpleNamespace

    from vllm_torchtpu.layers.adapter.custom_ops import mla_attention_op

    captured = {}

    class _FakeJaxOp:
        def __init__(self, name, fn, **_kw):
            captured[name] = fn

        def register_fake(self, _fn):
            pass

    monkeypatch.setattr(mla_attention_op.pallas, "jax_op", _FakeJaxOp)
    monkeypatch.setattr(mla_attention_op, "pcp_streaming_jax_op", _FakeJaxOp)
    monkeypatch.setattr(
        mla_attention_op,
        "_resolve_indexer_kv_cache_mode",
        lambda *_a, **_kw: ("sal", KVLayout.SEQ_ALONG_LANE),
    )
    monkeypatch.setattr(
        mla_attention_op, "indexer_k_append", lambda cache_kv, *_a, **_kw: cache_kv
    )
    monkeypatch.setattr(
        mla_attention_op, "_cp_scatter_indexer_k", lambda cache_kv, *_a, **_kw: cache_kv
    )
    monkeypatch.setattr(
        mla_attention_op, "get_or_create_dcp_mesh", lambda **_kw: object()
    )

    calls: list[str] = []

    def record(name):
        def select(*_args, **_kwargs):
            calls.append(name)
            return jnp.zeros((4, 8), jnp.int32)

        return select

    for name in (
        "glm52_dense_indexer",
        "glm52_dense_indexer_dcp",
        "streamindex_topk",
        "streamindex_topk_dcp",
    ):
        monkeypatch.setattr(mla_attention_op, name, record(name))

    dummy = SimpleNamespace(
        pcp_size=1,
        topk_tokens=8,
        kv_cache_mode="sal",
        k_cache=SimpleNamespace(prefix="model.layers.0.self_attn.indexer.k_cache"),
    )
    args = (
        jnp.zeros((4, 32, 128), dtype=jnp.uint8),
        jnp.zeros((4, 32), dtype=jnp.float32),
        jnp.zeros((4, 33, 4, 1024), dtype=jnp.uint8),
        jnp.zeros((4, 129), dtype=jnp.uint8),
        jnp.zeros((1,), dtype=jnp.int32),
        jnp.zeros((4,), dtype=jnp.int32),
        jnp.zeros((2,), dtype=jnp.int32),
        jnp.zeros((3,), dtype=jnp.int32),
    )

    def build(enabled):
        indexer = mla_attention_op.VllmTPUSparseAttnIndexer
        indexer._build_streamidx_op(dummy, glm52_prefill=enabled, glm_dense_v2=enabled)
        indexer._build_streamidx_dcp_op(
            dummy, dcp_size=2, interleave_size=4, glm_dense_v2=enabled
        )

    def check(supported, expected):
        calls.clear()
        monkeypatch.setattr(
            mla_attention_op,
            "supports_glm52_dense_indexer",
            lambda *_a, **_kw: supported,
        )
        captured["pallas::streamidx_topk_model_layers_0_self_attn_indexer_k_cache"](
            *args
        )
        captured["pallas::streamidx_topk_dcp_model_layers_0_self_attn_indexer_k_cache"](
            *args
        )
        assert calls == [expected, expected + "_dcp"]

    # Check shape fallback on the same compiled-op registration, then the
    # disabled path on supported shapes.
    build(True)
    check(True, "glm52_dense_indexer")
    check(False, "streamindex_topk")
    build(False)
    check(True, "streamindex_topk")

    # 4. Env flag resolution: default FUSED=1 enables fused prefill; FUSED=0
    #    opts out to auto (streaming_topk); explicit non-auto selector wins.
    assert mla_attention_op._resolve_glm_dense_prefill_flags(True) == (
        True,
        True,
        "auto",
    )
    with monkeypatch.context() as mp:
        mp.setenv("TPU_GLM_DENSE_INDEXER_FUSED", "0")
        assert mla_attention_op._resolve_glm_dense_prefill_flags(True) == (
            True,
            False,
            "auto",
        )
        mp.setenv("TPU_GLM_DENSE_INDEXER_SELECTOR", "fused")
        assert mla_attention_op._resolve_glm_dense_prefill_flags(True) == (
            True,
            True,
            "fused",
        )
    with monkeypatch.context() as mp:
        mp.setenv("TPU_GLM_DENSE_INDEXER_SELECTOR", "gvr_sparsecore_topk")
        assert mla_attention_op._resolve_glm_dense_prefill_flags(True) == (
            True,
            False,
            "gvr_sparsecore_topk",
        )

    # 5. Default glm_dense_fused=True routes ONLY eligible unchunked DCP1/PCP1
    #    prefill (>128 tokens) to selector="fused"; decode buckets (T<=128),
    #    PCP>1, unsupported fused shapes, chunk_tokens, and DCP2 never enter
    #    fused prefill.
    fused_selectors: list[str] = []
    monkeypatch.setattr(
        mla_attention_op,
        "glm52_dense_indexer",
        lambda *_a, selector="auto", **_kw: (
            fused_selectors.append(selector),
            jnp.zeros((_a[0].shape[0], 8), jnp.int32),
        )[1],
    )
    monkeypatch.setattr(
        mla_attention_op, "supports_glm52_dense_indexer", lambda *_a, **_kw: True
    )
    monkeypatch.setattr(mla_attention_op, "is_glm52_dense_indexer_target", lambda: True)
    v2, fused, sel = mla_attention_op._resolve_glm_dense_prefill_flags(True)
    mla_attention_op.VllmTPUSparseAttnIndexer._build_streamidx_op(
        dummy,
        glm52_prefill=True,
        glm_dense_v2=v2,
        glm_dense_fused=fused,
        glm_dense_selector=sel,
    )
    fn_fused = captured[
        "pallas::streamidx_topk_model_layers_0_self_attn_indexer_k_cache"
    ]
    # Decode bucket T=48 (<=128) stays on default selector="auto" (block_topk).
    decode_args = (
        jnp.zeros((48, 32, 128), dtype=jnp.uint8),
        jnp.zeros((48, 32), dtype=jnp.float32),
        *args[2:],
    )
    fn_fused(*decode_args)
    assert fused_selectors == ["auto"]
    # Prefill bucket T=1024 (>128) routes to selector="fused" by default.
    fused_selectors.clear()
    prefill_args = (
        jnp.zeros((1024, 32, 128), dtype=jnp.uint8),
        jnp.zeros((1024, 32), dtype=jnp.float32),
        *args[2:],
    )
    fn_fused(*prefill_args)
    assert fused_selectors == ["fused"]
    # Non-eligible fused shape gracefully falls back to selector="auto".
    fused_selectors.clear()
    monkeypatch.setattr(
        mla_attention_op,
        "supports_glm52_dense_indexer",
        lambda *_a, use_fused=False, **_kw: not use_fused,
    )
    fn_fused(*prefill_args)
    assert fused_selectors == ["auto"]
    monkeypatch.setattr(
        mla_attention_op, "supports_glm52_dense_indexer", lambda *_a, **_kw: True
    )
    # PCP > 1 skips fused prefill and falls back cleanly to selector="auto".
    fused_selectors.clear()
    pcp_dummy = SimpleNamespace(
        pcp_size=2,
        topk_tokens=8,
        kv_cache_mode="sal",
        k_cache=SimpleNamespace(prefix="model.layers.0.self_attn.indexer.k_cache"),
    )
    mla_attention_op.VllmTPUSparseAttnIndexer._build_streamidx_op(
        pcp_dummy,
        glm52_prefill=True,
        glm_dense_v2=True,
        glm_dense_fused=True,
        glm_dense_selector="auto",
    )
    captured["pallas::streamidx_topk_model_layers_0_self_attn_indexer_k_cache"](
        *prefill_args
    )
    assert fused_selectors == ["auto"]
    # Explicit TPU_GLM_DENSE_INDEXER_FUSED=0 opts out to selector="auto"
    # (streaming_topk for pipelined prefill).
    fused_selectors.clear()
    with monkeypatch.context() as mp:
        mp.setenv("TPU_GLM_DENSE_INDEXER_FUSED", "0")
        v2_off, fused_off, sel_off = mla_attention_op._resolve_glm_dense_prefill_flags(
            True
        )
        mla_attention_op.VllmTPUSparseAttnIndexer._build_streamidx_op(
            dummy,
            glm52_prefill=True,
            glm_dense_v2=v2_off,
            glm_dense_fused=fused_off,
            glm_dense_selector=sel_off,
        )
        captured["pallas::streamidx_topk_model_layers_0_self_attn_indexer_k_cache"](
            *prefill_args
        )
    assert fused_selectors == ["auto"]
    # Explicit TPU_GLM_DENSE_INDEXER_SELECTOR=gvr_sparsecore_topk routes prefill
    # to gvr_sparsecore_topk even while default FUSED=1.
    fused_selectors.clear()
    with monkeypatch.context() as mp:
        mp.setenv("TPU_GLM_DENSE_INDEXER_SELECTOR", "gvr_sparsecore_topk")
        v2_gvr, fused_gvr, sel_gvr = mla_attention_op._resolve_glm_dense_prefill_flags(
            True
        )
        mla_attention_op.VllmTPUSparseAttnIndexer._build_streamidx_op(
            dummy,
            glm52_prefill=True,
            glm_dense_v2=v2_gvr,
            glm_dense_fused=fused_gvr,
            glm_dense_selector=sel_gvr,
        )
        fn_gvr = captured[
            "pallas::streamidx_topk_model_layers_0_self_attn_indexer_k_cache"
        ]
        fn_gvr(*prefill_args)
        fn_gvr(*decode_args)
    assert fused_selectors == ["gvr_sparsecore_topk", "auto"]
    # Explicit chunk_tokens falls back cleanly to default selector="auto".
    fused_selectors.clear()
    with monkeypatch.context() as mp:
        mp.setattr(envs, "TPU_STREAMIDX_CHUNK_TOKENS", 128)
        mla_attention_op.VllmTPUSparseAttnIndexer._build_streamidx_op(
            dummy, glm52_prefill=True, glm_dense_v2=True, glm_dense_fused=True
        )
        captured["pallas::streamidx_topk_model_layers_0_self_attn_indexer_k_cache"](
            *prefill_args
        )
    assert fused_selectors == ["auto"]

    # Non-v7 target skips default fused prefill quietly without warning.
    fused_selectors.clear()
    warnings_logged: list[str] = []
    with monkeypatch.context() as mp:
        mp.setattr(mla_attention_op, "is_glm52_dense_indexer_target", lambda: False)
        mp.setattr(
            mla_attention_op,
            "logger",
            SimpleNamespace(
                warning_once=lambda msg, *a: warnings_logged.append(
                    msg % a if a else msg
                )
            ),
        )
        fn_fused(*prefill_args)
    assert fused_selectors == ["auto"]
    assert warnings_logged == []

    # 6. DCP > 1 decode defaults to selector="auto" (block_topk) even with
    #    default TPU_GLM_DENSE_INDEXER_FUSED=True, honors opt-in decode
    #    selectors (fused / gvr_sparsecore_topk), warns and falls back to
    #    "auto" when unsupported, and forwards a2a_merge_gvr.
    dcp_calls: list[tuple[str, bool]] = []
    monkeypatch.setattr(
        mla_attention_op,
        "glm52_dense_indexer_dcp",
        lambda *_a, selector="auto", a2a_merge_gvr=False, **_kw: (
            dcp_calls.append((selector, a2a_merge_gvr)),
            jnp.zeros((_a[0].shape[0], 8), jnp.int32),
        )[1],
    )
    mla_attention_op.VllmTPUSparseAttnIndexer._build_streamidx_dcp_op(
        dummy, dcp_size=2, interleave_size=4, glm_dense_v2=True
    )
    captured["pallas::streamidx_topk_dcp_model_layers_0_self_attn_indexer_k_cache"](
        *decode_args
    )
    assert dcp_calls == [("auto", False)]
    for opt_sel in ("fused", "gvr_sparsecore_topk"):
        dcp_calls.clear()
        with monkeypatch.context() as mp:
            mp.setenv("TPU_GLM_DENSE_INDEXER_DECODE_SELECTOR", opt_sel)
            mp.setenv("TPU_DCP_INDEXER_A2A_MERGE_GVR", "1")
            mla_attention_op.VllmTPUSparseAttnIndexer._build_streamidx_dcp_op(
                dummy, dcp_size=2, interleave_size=4, glm_dense_v2=True
            )
            captured[
                "pallas::streamidx_topk_dcp_model_layers_0_self_attn_indexer_k_cache"
            ](*decode_args)
        assert dcp_calls == [(opt_sel, True)]
    # Unsupported decode selector warns once and falls back to "auto".
    dcp_calls.clear()
    dcp_warnings: list[str] = []
    with monkeypatch.context() as mp:
        mp.setenv("TPU_GLM_DENSE_INDEXER_DECODE_SELECTOR", "fused")
        mp.setattr(
            mla_attention_op,
            "supports_glm52_dense_indexer",
            lambda *_a, selector="auto", **_kw: selector == "auto",
        )
        mp.setattr(
            mla_attention_op,
            "logger",
            SimpleNamespace(
                warning_once=lambda msg, *a: dcp_warnings.append(msg % a if a else msg)
            ),
        )
        mla_attention_op.VllmTPUSparseAttnIndexer._build_streamidx_dcp_op(
            dummy, dcp_size=2, interleave_size=4, glm_dense_v2=True
        )
        captured["pallas::streamidx_topk_dcp_model_layers_0_self_attn_indexer_k_cache"](
            *decode_args
        )
    assert dcp_calls == [("auto", False)]
    assert any("TPU_GLM_DENSE_INDEXER_DECODE_SELECTOR=fused" in w for w in dcp_warnings)


# ---------------------------------------------------------------------------
# TPU v7x functional & parity tests
# ---------------------------------------------------------------------------


@pytest.mark.tpu_test
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_glm_streaming_score_words_preserve_ties_and_valid_lengths():
    width, k = 65537, TOPK
    if not streaming_topk.is_supported(width, k):
        pytest.skip("requires a SparseCore with enough scratch memory")
    lengths = np.array([0, 1, k - 1, k, 49152, width], dtype=np.int32)
    rng = np.random.default_rng(41)
    scores = rng.integers(-8, 9, size=(len(lengths), width)).astype(np.float32)
    expected = np.full((len(lengths), k), -1, dtype=np.int32)
    for i, length in enumerate(lengths):
        scores[i, length:] = 100
        ids = np.argsort(-scores[i, :length], kind="stable")[:k]
        expected[i, : len(ids)] = np.sort(ids)
    actual = streaming_topk.streaming_topk(
        jnp.asarray(scores.view(np.int32)),
        valid_lengths=jnp.asarray(lengths),
        k=k,
        exclude_neg_inf=True,
        unordered=False,
    )
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.tpu_test
def test_block_topk_compact_scores_preserves_ties_and_padding():
    _require_v7_sparsecore()
    # Mix rows that fit the score arena with rows fetched from HBM.
    width, block = 131072, 8
    lengths = np.array(
        [0, TOPK - 1, TOPK + 1, 44989, 44992, 44992, width - 1, width], np.int32
    )
    scores = np.random.default_rng(407).standard_normal(
        (len(lengths), width), dtype=np.float32
    )
    scores[2] = -np.inf
    scores[4] = 1.0
    scores[5] = np.round(scores[5])
    scores[6] = -np.abs(scores[6])
    scores[np.arange(width) >= lengths[:, None]] = -np.inf
    maxima = scores.reshape(len(lengths), -1, block).max(axis=-1)

    def select(values, limits, peaks):
        return block_topk.block_topk(
            values,
            limits,
            k=TOPK,
            block_size=block,
            maxima=peaks,
            return_scores=True,
        )

    ids, score_bits = map(np.asarray, jax.jit(select)(scores, lengths, maxima))
    for i, row in enumerate(scores):
        live = np.flatnonzero(row > -np.inf)
        winners = np.sort(live[np.argsort(-row[live], kind="stable")[:TOPK]])
        n = winners.size
        np.testing.assert_array_equal(ids[i, :n], winners)
        np.testing.assert_array_equal(score_bits[i, :n], row[winners].view(np.int32))
        np.testing.assert_array_equal(ids[i, n:], -1)
        np.testing.assert_array_equal(
            score_bits[i, n:], np.float32(-np.inf).view(np.int32)
        )


@pytest.mark.tpu_test
def test_glm52_sal_raw_scores_and_block_topk_return_scores():
    _require_v7_sparsecore()
    num_pages = 64
    pages_per_seq = 48
    width = pages_per_seq * PAGE_SIZE
    cache_np = _build_sal_cache(num_pages, seed=77)
    cache = jnp.asarray(cache_np)

    rng = np.random.default_rng(78)
    T = 48
    seq_lens_list = [45056, 45059, 45061, 45064, 2048, 2050, 1025, 0]
    q = jnp.asarray(
        rng.standard_normal((T, HEADS, HEAD_DIM), dtype=np.float32) * 0.5,
        dtype=jnp.float8_e4m3fn,
    )
    w_np = rng.uniform(0.5, 1.5, size=(T, HEADS)).astype(np.float32)
    weights = jnp.asarray(w_np)
    seq_lens = jnp.asarray(seq_lens_list, dtype=jnp.int32)
    cu_q_lens = jnp.asarray([0, 6, 12, 18, 24, 30, 36, 42, 42], dtype=jnp.int32)
    pt_np = np.zeros((8, pages_per_seq), dtype=np.int32)
    for i in range(7):
        pt_np[i] = (np.arange(pages_per_seq) + i * 5 + 1) % num_pages
    page_table = jnp.asarray(pt_np)
    distribution = jnp.asarray([0, 0, 7], dtype=jnp.int32)
    layout = PackedFP8Layout(num_pages, page_size=PAGE_SIZE)

    row_lengths = _effective_row_lengths(seq_lens, cu_q_lens, distribution, T, width, 1)
    offsets = cu_q_lens.at[-1].set(T)

    def score(visible_only):
        return dense_logits_v2.fp8_paged_mqa_logits(
            q,
            cache,
            weights,
            row_lengths,
            page_table,
            query_start_loc=offsets,
            max_model_len=width,
            q_scale=jnp.ones_like(weights),
            query_size=6,
            cache_layout=layout,
            block_maxima=8,
            visible_only=visible_only,
            ue8m0_scale=True,
        )

    # Packed decode can prefetch the next tile while scoring the aligned
    # prefix. Compare each visible tail and partial block to the full writer.
    scores, maxima = jax.jit(lambda: score(False))()
    short, peaks = jax.jit(lambda: score(True))()
    for lhs, rhs, divisor in ((short, scores, 1), (peaks, maxima, 8)):
        valid = np.arange(lhs.shape[1]) * divisor < np.asarray(row_lengths)[:, None]
        np.testing.assert_array_equal(np.asarray(lhs)[valid], np.asarray(rhs)[valid])

    ids, score_bits = jax.jit(
        lambda: block_topk.block_topk(
            scores,
            row_lengths,
            k=TOPK,
            block_size=8,
            maxima=maxima,
            maxima_block=8,
            return_scores=True,
        )
    )()

    scores_np = np.asarray(scores)
    maxima_np = np.asarray(maxima)
    ids_np = np.asarray(ids)
    ret_scores_np = np.asarray(score_bits).view(np.float32)
    rl_np = np.asarray(row_lengths)
    q_f32 = np.asarray(q.astype(jnp.float32))

    # Trailing padding rows (42..47) must be all -1 and -inf.
    assert np.all(ids_np[42:] == -1)
    assert np.all(np.isneginf(ret_scores_np[42:]))

    for req_idx in (0, 5, 6):
        k_f32, sc_f32 = _decode_sal_pages(cache_np, pt_np[req_idx])
        for row in (req_idx * 6, req_idx * 6 + 5):
            L = int(rl_np[row])
            qk = np.einsum("hd,ld->hl", q_f32[row], k_f32[:L], optimize=True)
            ref = np.sum(np.maximum(qk, 0.0) * w_np[row, :, None], axis=0) * sc_f32[:L]
            assert np.all(np.isneginf(scores_np[row, L:]))
            n_blk = (L + 7) // 8
            pad_vis = np.pad(
                scores_np[row, :L], (0, n_blk * 8 - L), constant_values=-np.inf
            )
            np.testing.assert_array_equal(
                maxima_np[row, :n_blk], pad_vis.reshape(n_blk, 8).max(axis=1)
            )
            valid = ids_np[row][ids_np[row] >= 0]
            assert len(valid) == min(TOPK, L)
            np.testing.assert_array_equal(
                ret_scores_np[row, : len(valid)], scores_np[row, valid]
            )
            ref_top = np.argsort(-ref)[: min(TOPK, L)]
            recall = float(np.sum(ref[valid])) / max(float(np.sum(ref[ref_top])), 1e-6)
            assert recall >= 0.9999, f"row {row} recall {recall}"


@pytest.mark.tpu_test
@pytest.mark.multichip
def test_glm52_dcp2_decode_draft_mixed_idle_and_prefill_in_decode():
    _require_v7_sparsecore()
    devices = jax.devices()
    if len(devices) < 2:
        pytest.skip("requires >= 2 TPU devices for DCP2")
    dcp_size, interleave = 2, 4
    mesh = Mesh(np.array(devices[:dcp_size]), (DCP_AXIS_NAME,))
    repl = NamedSharding(mesh, P())

    num_local_pages = 544
    pages_per_seq = 512  # 512K/rank => 1M global
    cache_sharded = jax.device_put(
        jnp.asarray(_build_sal_cache(num_local_pages, seed=2026, dcp_size=dcp_size)),
        NamedSharding(mesh, P(DCP_AXIS_NAME)),
    )

    def make_case(seq_lens_list, q_lens_list, T, *, zeros=False, seed=11):
        rng = np.random.default_rng(seed)
        if zeros:
            q = jnp.zeros((T, HEADS, HEAD_DIM), dtype=jnp.float8_e4m3fn)
            w = jnp.zeros((T, HEADS), dtype=jnp.float32)
        else:
            q = jnp.asarray(
                rng.standard_normal((T, HEADS, HEAD_DIM), dtype=np.float32) * 0.5,
                dtype=jnp.float8_e4m3fn,
            )
            w = jnp.asarray(rng.uniform(0.5, 1.5, size=(T, HEADS)).astype(np.float32))
        n = len(seq_lens_list)
        sl = np.zeros((8,), dtype=np.int32)
        sl[:n] = seq_lens_list
        cq = np.zeros((9,), dtype=np.int32)
        for i, ql in enumerate(q_lens_list):
            cq[i + 1] = cq[i] + ql
        cq[n + 1 :] = cq[n]
        pt = np.zeros((8, pages_per_seq), dtype=np.int32)
        cur = 1
        for i, s in enumerate(seq_lens_list):
            lp = min(pages_per_seq, ((s + 1) // 2 + PAGE_SIZE - 1) // PAGE_SIZE)
            for j in range(lp):
                pt[i, j] = cur % num_local_pages
                cur += 1
        dec = sum(1 for ql in q_lens_list if ql == 1)
        dist = np.array([dec, dec, n], dtype=np.int32)
        return (
            jax.device_put(q, repl),
            jax.device_put(w, repl),
            cache_sharded,
            jax.device_put(jnp.asarray(sl), repl),
            jax.device_put(jnp.asarray(pt.reshape(-1)), repl),
            jax.device_put(jnp.asarray(cq), repl),
            jax.device_put(jnp.asarray(dist), repl),
        )

    def compare(
        args,
        T,
        active_rows,
        *,
        slot=0,
        min_ov=0.99,
        a2a_merge=False,
        chunk_rows=None,
    ):
        assert glm52_dense.supports_glm52_dense_indexer(
            args[0],
            args[2],
            args[4],
            args[3],
            k=TOPK,
            kv_layout=KVLayout.SEQ_ALONG_LANE,
            dcp_size=dcp_size,
            chunk_rows=chunk_rows,
        )
        ref_fn = jax.jit(
            lambda *a: streamindex_topk_dcp(
                *a,
                mesh=mesh,
                k=TOPK,
                compression_ratio=1,
                dcp_size=dcp_size,
                interleave_size=interleave,
                num_kv_pages_per_block=16,
                num_queries_per_block=32,
                kv_layout=KVLayout.SEQ_ALONG_LANE,
                a2a_merge=a2a_merge,
            )
        )
        cand_fn = jax.jit(
            lambda *a: glm52_dense.glm52_dense_indexer_dcp(
                *a,
                mesh=mesh,
                k=TOPK,
                dcp_size=dcp_size,
                interleave_size=interleave,
                chunk_rows=chunk_rows,
                a2a_merge=a2a_merge,
                scheduling_group_slot=slot,
            )
        )
        ref = np.asarray(ref_fn(*args)).reshape(dcp_size, T, TOPK)
        cand = np.asarray(cand_fn(*args)).reshape(dcp_size, T, TOPK)
        if active_rows < T:
            assert np.all(cand[:, active_rows:, :] == -1)
        for row in range(0, active_rows, max(1, active_rows // 16)):
            rg, cg = set(), set()
            for r in range(dcp_size):
                for x in ref[r, row]:
                    if x >= 0:
                        rg.add(int(cp_local_to_global(int(x), r, dcp_size, interleave)))
                for x in cand[r, row]:
                    if x >= 0:
                        cg.add(int(cp_local_to_global(int(x), r, dcp_size, interleave)))
            assert len(cg) == len(rg), f"row {row}: {len(cg)} != {len(rg)}"
            if rg:
                assert len(rg & cg) / len(rg) >= min_ov

    # 1. D1: 90K uniform MTP5 verify (T=48)
    compare(make_case([90000] * 8, [6] * 8, 48), 48, 48)
    # 2. D2: 1x1M + 7x90K mixed (T=48)
    compare(make_case([1040000] + [90000] * 7, [6] * 8, 48), 48, 48)
    # 3. MTP draft (T=8, 8x1)
    compare(make_case([90000] * 8, [1] * 8, 8), 8, 8)
    # 4. Short seq < k (512 < 2048)
    compare(make_case([512, 1024], [6, 6], 48), 48, 12, min_ov=1.0)
    # 5. Idle DP step (distribution=[0, 0, 0])
    compare(make_case([], [], 48), 48, 0)
    # 6. All-zero dummy warmup (T=48)
    compare(make_case([4096] * 8, [6] * 8, 48, zeros=True), 48, 48, min_ov=0.0)
    # 7. Prefill-in-Decode chunk (T=1024, explicit chunk_rows=128)
    compare(make_case([61440], [1024], 1024), 1024, 1024, slot=3, chunk_rows=128)
    # 8. All-to-all merge path (a2a_merge=True, T=64)
    compare(make_case([90000] * 8, [8] * 8, 64), 64, 64, slot=4, a2a_merge=True)


@pytest.mark.tpu_test
def test_glm52_dcp1_prefill_and_multilayer_scheduling_slots():
    """Verify DCP1 1M prefill (T=256/512/1024) and multi-layer slot isolation."""
    _require_v7_sparsecore()
    num_pages = 1088
    pages_per_seq = 1024  # 1M static width
    cache = jnp.asarray(_build_sal_cache(num_pages, seed=303))
    rng = np.random.default_rng(304)

    for T, seq_len in ((256, 61440), (512, 61440), (1024, 61440), (1024, 524288)):
        q = jnp.asarray(
            rng.standard_normal((T, HEADS, HEAD_DIM), dtype=np.float32) * 0.5,
            dtype=jnp.float8_e4m3fn,
        )
        w = jnp.asarray(rng.uniform(0.5, 1.5, size=(T, HEADS)).astype(np.float32))
        sl = jnp.asarray([seq_len] + [0] * 7, dtype=jnp.int32)
        cq = jnp.asarray([0, T] + [T] * 7, dtype=jnp.int32)
        pt = np.zeros((8, pages_per_seq), dtype=np.int32)
        n_pages = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE
        pt[0, :n_pages] = (np.arange(n_pages) + 1) % num_pages
        pi = jnp.asarray(pt.reshape(-1))
        dist = jnp.asarray([0, 0, 1], dtype=jnp.int32)

        assert glm52_dense.supports_glm52_dense_indexer(
            q, cache, pi, sl, k=TOPK, kv_layout=KVLayout.SEQ_ALONG_LANE, dcp_size=1
        )
        ref_fn = jax.jit(
            lambda q_, w_, sl_, pi_, cq_, dist_: streamindex_topk(
                q_,
                w_,
                cache,
                sl_,
                pi_,
                cq_,
                dist_,
                k=TOPK,
                compression_ratio=1,
                num_kv_pages_per_block=(2, 2, 2),
                num_queries_per_block=(1, 128, 128),
                kv_layout=KVLayout.SEQ_ALONG_LANE,
                enable_early_exit=False,
                stream_long_glm_prefill=True,
            )
        )
        ref = np.asarray(ref_fn(q, w, sl, pi, cq, dist))
        # Compile TWO layers in one jitted program with distinct scheduling_group_slot
        # to guarantee libtpu does not reject cross-layer scheduling groups.
        cand_fn = jax.jit(
            lambda q_, w_, sl_, pi_, cq_, dist_: (
                glm52_dense.glm52_dense_indexer(
                    q_, w_, cache, sl_, pi_, cq_, dist_, k=TOPK, scheduling_group_slot=0
                ),
                glm52_dense.glm52_dense_indexer(
                    q_, w_, cache, sl_, pi_, cq_, dist_, k=TOPK, scheduling_group_slot=1
                ),
            )
        )
        cand0, cand1 = cand_fn(q, w, sl, pi, cq, dist)
        cand0_np, cand1_np = np.asarray(cand0), np.asarray(cand1)
        np.testing.assert_array_equal(cand0_np, cand1_np)
        for row in range(0, T, max(1, T // 8)):
            rs = set(int(x) for x in ref[row] if x >= 0)
            cs = set(int(x) for x in cand0_np[row] if x >= 0)
            assert len(cs) == len(rs), f"T={T} row {row}: {len(cs)} != {len(rs)}"
            assert len(rs & cs) / len(rs) >= 0.99


@pytest.mark.tpu_test
def test_fused_score_topk_sal_return_scores_and_causal_parity():
    """Verify fused_score_and_block_topk on 4D SAL uint8 + UE8M0 + return_scores."""
    _require_v7_sparsecore()
    num_pages = 80
    pages_per_seq = 64  # 64K local width (resident SC fast path)
    width = pages_per_seq * PAGE_SIZE
    cache = jnp.asarray(_build_sal_cache(num_pages, seed=91))
    rng = np.random.default_rng(92)
    T = 48
    seq_lens_list = [45056, 45059, 45061, 45064, 2048, 2050, 1025, 0]
    q = jnp.asarray(
        rng.standard_normal((T, HEADS, HEAD_DIM), dtype=np.float32) * 0.5,
        dtype=jnp.float8_e4m3fn,
    )
    weights = jnp.asarray(rng.uniform(0.5, 1.5, size=(T, HEADS)).astype(np.float32))
    seq_lens = jnp.asarray(seq_lens_list, dtype=jnp.int32)
    cu_q_lens = jnp.asarray([0, 6, 12, 18, 24, 30, 36, 42, 42], dtype=jnp.int32)
    pt_np = np.zeros((8, pages_per_seq), dtype=np.int32)
    for i in range(7):
        pt_np[i] = (np.arange(pages_per_seq) + i * 7 + 1) % num_pages
    page_table = jnp.asarray(pt_np)
    distribution = jnp.asarray([0, 0, 7], dtype=jnp.int32)
    layout = PackedFP8Layout(num_pages, page_size=PAGE_SIZE)

    row_lengths = _effective_row_lengths(seq_lens, cu_q_lens, distribution, T, width, 1)
    offsets = cu_q_lens.at[-1].set(T)

    ref_scores, ref_maxima = jax.jit(
        lambda: dense_logits_v2.fp8_paged_mqa_logits(
            q,
            cache,
            weights,
            row_lengths,
            page_table,
            query_start_loc=offsets,
            max_model_len=width,
            q_scale=jnp.ones_like(weights),
            query_size=6,
            cache_layout=layout,
            block_maxima=8,
            visible_only=True,
            ue8m0_scale=True,
        )
    )()
    ref_ids, ref_bits = jax.jit(
        lambda: block_topk.block_topk(
            ref_scores,
            row_lengths,
            k=TOPK,
            block_size=8,
            maxima=ref_maxima,
            maxima_block=8,
            return_scores=True,
        )
    )()
    fused_ids, fused_bits = jax.jit(
        lambda: fused_score_topk.fused_score_and_block_topk(
            q,
            cache,
            page_table,
            weights,
            row_lengths,
            offsets,
            layout=layout,
            topk=TOPK,
            width=width,
            query_size=6,
            maxima_block=8,
            ue8m0_scale=True,
            return_scores=True,
            scheduling_group_id=9001,
        )
    )()
    np.testing.assert_array_equal(np.asarray(fused_ids), np.asarray(ref_ids))
    np.testing.assert_array_equal(np.asarray(fused_bits), np.asarray(ref_bits))
    # Trailing padding rows must be -1 / -inf.
    assert np.all(np.asarray(fused_ids)[42:] == -1)
    assert np.all(np.isneginf(np.asarray(fused_bits)[42:].view(np.float32)))


@pytest.mark.tpu_test
def test_scorer_init_copies_use_separate_semaphores(monkeypatch):
    """Copies in flight together at scorer start must not share a DMA semaphore.

    DMA semaphores count bytes, so a wait on a shared one can return on the bytes
    of another copy. Checks the tracing rule directly with jax.eval_shape.
    """
    _require_v7_sparsecore()
    make_copy = fused_score_topk._dma
    scorer = fused_score_topk._FusedDenseKernel
    run_scorer = scorer.run
    in_flight, waited, init_semaphores = [], [False], []

    class RecordedCopy:
        def __init__(self, src, dst, sem, **kwargs):
            self.copy, self.sem = make_copy(src, dst, sem, **kwargs), sem

        def start(self):
            if waited[0]:
                in_flight.clear()
            waited[0] = False
            in_flight.append(self.sem)
            self.copy.start()

        def wait(self):
            waited[0] = True
            self.copy.wait()

    def recorded_run(self):
        init_semaphores.extend(in_flight)
        run_scorer(self)

    monkeypatch.setattr(fused_score_topk, "_dma", RecordedCopy)
    monkeypatch.setattr(scorer, "run", recorded_run)

    for rows, queries, width in ((1024, 8, 65536), (48, 6, 65536)):
        in_flight.clear()
        init_semaphores.clear()
        waited[0] = False
        requests = 8
        layout = PackedFP8Layout(64, page_size=PAGE_SIZE)

        def select(
            q,
            cache,
            table,
            weights,
            lengths,
            offsets,
            *,
            _layout=layout,
            _width=width,
            _queries=queries,
        ):
            return fused_score_topk.fused_score_and_block_topk(
                q,
                cache,
                table,
                weights,
                lengths,
                offsets,
                layout=_layout,
                topk=TOPK,
                width=_width,
                query_size=_queries,
                maxima_block=8,
                ue8m0_scale=True,
                scheduling_group_id=9002,
            )

        jax.eval_shape(
            select,
            jax.ShapeDtypeStruct((rows, HEADS, HEAD_DIM), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((layout.pages, 33, 4, PAGE_SIZE), jnp.uint8),
            jax.ShapeDtypeStruct((requests, width // PAGE_SIZE), jnp.int32),
            jax.ShapeDtypeStruct((rows, HEADS), jnp.float32),
            jax.ShapeDtypeStruct((rows,), jnp.int32),
            jax.ShapeDtypeStruct((requests + 1,), jnp.int32),
        )
        assert len(init_semaphores) == 4
        for i, sem in enumerate(init_semaphores):
            assert all(sem is not other for other in init_semaphores[:i])


@pytest.mark.tpu_test
def test_glm52_fused_prefill_lossless_parity_61k_and_1m():
    """Verify fused prefill matches baseline bit-exactly across 64K, 131K, and 1M.

    Tests non-unit-peak random FP8 weights across:
    - 61K active context with 131K and 1M static tables (64K resident fast path),
    - >64K active context (100K) on 131K (given maxima) and 1M (wrapped ring),
    - short rows (<= k) exercising skip_short_rows=True.
    """
    _require_v7_sparsecore()
    T = 1024
    num_pages = 1088
    cache = jnp.asarray(_build_sal_cache(num_pages, seed=409))
    rng = np.random.default_rng(410)
    q = jnp.asarray(
        rng.standard_normal((T, HEADS, HEAD_DIM), dtype=np.float32) * 0.5,
        dtype=jnp.float8_e4m3fn,
    )
    # Deliberately non-unit-peak weights (peak varies per row across [0.3, 4.7]).
    w_np = rng.uniform(0.1, 4.7, size=(T, HEADS)).astype(np.float32)
    w = jnp.asarray(w_np)
    layout = PackedFP8Layout(num_pages, page_size=PAGE_SIZE)

    def make_pi(pages_per_seq: int, active_pages: int):
        pt = np.zeros((8, pages_per_seq), dtype=np.int32)
        pt[0, :active_pages] = (np.arange(active_pages) + 1) % num_pages
        return jnp.asarray(pt.reshape(-1))

    # 1. 61K active ctx on 131K and 1M static tables vs baseline (zero lax.cond).
    ctx_61k = 61440
    sl_61k = jnp.asarray([ctx_61k] + [0] * 7, dtype=jnp.int32)
    cq = jnp.asarray([0, T] + [T] * 7, dtype=jnp.int32)
    dist = jnp.asarray([0, 0, 1], dtype=jnp.int32)
    pi_131k = make_pi(128, (ctx_61k + PAGE_SIZE - 1) // PAGE_SIZE)
    pi_1m = make_pi(1024, (ctx_61k + PAGE_SIZE - 1) // PAGE_SIZE)

    base_131k = np.asarray(
        jax.jit(
            lambda: glm52_dense.glm52_dense_indexer(
                q, w, cache, sl_61k, pi_131k, cq, dist, k=TOPK, scheduling_group_slot=2
            )
        )()
    )
    fused_131k = np.asarray(
        jax.jit(
            lambda: glm52_dense.glm52_dense_indexer(
                q,
                w,
                cache,
                sl_61k,
                pi_131k,
                cq,
                dist,
                k=TOPK,
                use_fused=True,
                scheduling_group_slot=3,
            )
        )()
    )
    fused_1m = np.asarray(
        jax.jit(
            lambda: glm52_dense.glm52_dense_indexer(
                q,
                w,
                cache,
                sl_61k,
                pi_1m,
                cq,
                dist,
                k=TOPK,
                use_fused=True,
                scheduling_group_slot=4,
            )
        )()
    )
    np.testing.assert_array_equal(fused_1m, fused_131k)
    np.testing.assert_array_equal(
        np.sort(fused_131k, axis=-1), np.sort(base_131k, axis=-1)
    )

    # 2. >64K active ctx (100K) exercises 131K given-maxima AND 1M folded wrapped ring.
    ctx_100k = 100352
    sl_100k = jnp.asarray([ctx_100k] + [0] * 7, dtype=jnp.int32)
    pi_131k_long = make_pi(128, (ctx_100k + PAGE_SIZE - 1) // PAGE_SIZE)
    pi_1m_long = make_pi(1024, (ctx_100k + PAGE_SIZE - 1) // PAGE_SIZE)

    base_100k = np.asarray(
        jax.jit(
            lambda: glm52_dense.glm52_dense_indexer(
                q,
                w,
                cache,
                sl_100k,
                pi_131k_long,
                cq,
                dist,
                k=TOPK,
                scheduling_group_slot=5,
            )
        )()
    )
    fused_131k_long = np.asarray(
        jax.jit(
            lambda: glm52_dense.glm52_dense_indexer(
                q,
                w,
                cache,
                sl_100k,
                pi_131k_long,
                cq,
                dist,
                k=TOPK,
                use_fused=True,
                scheduling_group_slot=6,
            )
        )()
    )
    fused_1m_long = np.asarray(
        jax.jit(
            lambda: glm52_dense.glm52_dense_indexer(
                q,
                w,
                cache,
                sl_100k,
                pi_1m_long,
                cq,
                dist,
                k=TOPK,
                use_fused=True,
                scheduling_group_slot=7,
            )
        )()
    )
    np.testing.assert_array_equal(fused_1m_long, fused_131k_long)
    # Compare fused_131k_long bit-exactly against untouched baseline dense_logits_v2
    # scores + deterministic lowest-ID tie-breaking (base_100k uses
    # streaming_topk(unordered=True), which can pick a different ID on exact
    # 0.0-gap ties).
    rl_100k = _effective_row_lengths(sl_100k, cq, dist, T, 131072, 1)
    pt_131k_2d = pi_131k_long.reshape(8, 128)
    ref_scores_100k = np.asarray(
        jax.jit(
            lambda: dense_logits_v2.fp8_paged_mqa_logits(
                q,
                cache,
                w,
                rl_100k,
                pt_131k_2d,
                query_start_loc=cq.at[-1].set(T),
                max_model_len=131072,
                q_scale=jnp.ones_like(w),
                query_size=8,
                cache_layout=layout,
                visible_only=True,
                ue8m0_scale=True,
                mxu_heads=True,
            )
        )()
    )
    rl_100k_np = np.asarray(rl_100k)
    for r in range(T):
        L = int(rl_100k_np[r])
        s = ref_scores_100k[r, :L]
        expected = np.sort(np.argsort(-s, kind="stable")[:TOPK]).astype(np.int32)
        np.testing.assert_array_equal(fused_131k_long[r], expected)
        # Any difference vs streaming_topk(unordered=True) must be an exact score tie.
        sb = set(int(x) for x in base_100k[r] if x >= 0)
        sf = set(int(x) for x in fused_131k_long[r] if x >= 0)
        if sb != sf:
            for ib, if_ in zip(sorted(sb - sf), sorted(sf - sb), strict=True):
                assert s[ib] == s[if_]

    # 3. Short rows (length <= k, including 0 and < 2048) exercise _emit_short.
    sl_short = jnp.asarray([512, 2048, 0, 0, 0, 0, 0, 0], dtype=jnp.int32)
    cq_short = jnp.asarray(
        [0, 512, 1024, 1024, 1024, 1024, 1024, 1024, 1024], dtype=jnp.int32
    )
    dist_short = jnp.asarray([0, 0, 2], dtype=jnp.int32)
    fused_short = np.asarray(
        jax.jit(
            lambda: glm52_dense.glm52_dense_indexer(
                q,
                w,
                cache,
                sl_short,
                pi_131k,
                cq_short,
                dist_short,
                k=TOPK,
                use_fused=True,
                scheduling_group_slot=8,
            )
        )()
    )
    # Row 0 of req 0 has causal length 1; row 511 has length 512.
    np.testing.assert_array_equal(fused_short[0, :1], [0])
    np.testing.assert_array_equal(fused_short[0, 1:], -1)
    np.testing.assert_array_equal(
        fused_short[511, :512], np.arange(512, dtype=np.int32)
    )
    np.testing.assert_array_equal(fused_short[511, 512:], -1)
    # Row 1023 (last row of req 1) has length 2048 == k.
    np.testing.assert_array_equal(fused_short[1023], np.arange(TOPK, dtype=np.int32))


@pytest.mark.tpu_test
def test_fused_prefill_tie_breaking_cutoff_and_order():
    """Verify lowest-ID tie-breaking cutoff rule separately from output order.

    Exercises cross-page ties (repeated pages) and all-one weights across all
    three fused SparseCore modes: 64K resident, 131K given-maxima, and 1M
    folded wrapped ring.
    """
    _require_v7_sparsecore()
    T = 1024
    num_pages = 16
    cache = jnp.asarray(_build_sal_cache(num_pages, seed=511))
    rng = np.random.default_rng(512)
    q = jnp.asarray(
        rng.standard_normal((T, HEADS, HEAD_DIM), dtype=np.float32) * 0.5,
        dtype=jnp.float8_e4m3fn,
    )
    # All-one weights maximize exact cross-page score ties when pages repeat.
    w = jnp.ones((T, HEADS), dtype=jnp.float32)
    layout = PackedFP8Layout(num_pages, page_size=PAGE_SIZE)

    for width, ctx_len, gid in (
        (65536, 16384, 9101),
        (131072, 73728, 9102),
        (1048576, 73728, 9103),
    ):
        pages_per_seq = width // PAGE_SIZE
        n_pages = (ctx_len + PAGE_SIZE - 1) // PAGE_SIZE
        pt_np = np.zeros((8, pages_per_seq), dtype=np.int32)
        # Repeat just 4 physical pages across the entire context so every score
        # ties many times across distinct pages.
        pt_np[0, :n_pages] = np.arange(n_pages, dtype=np.int32) % 4
        pt = jnp.asarray(pt_np)
        sl = jnp.asarray([ctx_len] + [0] * 7, dtype=jnp.int32)
        cq = jnp.asarray([0, T] + [T] * 7, dtype=jnp.int32)
        dist = jnp.asarray([0, 0, 1], dtype=jnp.int32)
        row_lengths = _effective_row_lengths(sl, cq, dist, T, width, 1)
        offsets = cq.at[-1].set(T)

        fused_ids = np.asarray(
            jax.jit(
                lambda pt_=pt, rl_=row_lengths, off_=offsets, w_=width, g_=gid: (
                    fused_score_topk.fused_score_and_block_topk(
                        q,
                        cache,
                        pt_,
                        w,
                        rl_,
                        off_,
                        layout=layout,
                        topk=TOPK,
                        width=w_,
                        query_size=8,
                        maxima_block=8,
                        skip_short_rows=True,
                        ue8m0_scale=True,
                        scheduling_group_id=g_,
                    )
                )
            )()
        )
        # Reference exact scores over the active prefix from untouched baseline scorer.
        ref_width = ((ctx_len + 1023) // 1024) * 1024
        ref_pt = pt[:, : ref_width // PAGE_SIZE]
        ref_scores = np.asarray(
            jax.jit(
                lambda rl_=row_lengths, rpt_=ref_pt, off_=offsets, rw_=ref_width: (
                    dense_logits_v2.fp8_paged_mqa_logits(
                        q,
                        cache,
                        w,
                        rl_,
                        rpt_,
                        query_start_loc=off_,
                        max_model_len=rw_,
                        q_scale=jnp.ones_like(w),
                        query_size=8,
                        cache_layout=layout,
                        visible_only=True,
                        ue8m0_scale=True,
                        mxu_heads=True,
                    )
                )
            )()
        )
        rl_np = np.asarray(row_lengths)
        for row in (0, 7, 127, 512, 1023):
            L = int(rl_np[row])
            s = ref_scores[row, :L]
            # Exact lowest-ID tie-breaking cutoff rule via stable argsort.
            expected_set = set(np.argsort(-s, kind="stable")[: min(TOPK, L)].tolist())
            got = fused_ids[row]
            valid = got[got >= 0]
            # 1. Check cutoff membership rule independently of output ordering.
            assert set(valid.tolist()) == expected_set, (
                f"width={width} row={row}: tie-breaking cutoff mismatch"
            )
            # 2. Check output ordering & -1 padding separately.
            assert np.all(valid[:-1] < valid[1:])
            assert np.all(got[len(valid) :] == -1)


@pytest.mark.tpu_test
def test_fused_prefill_invalid_page_holes_and_nan_keys():
    """Verify -1 page holes (spanning 8-page scan chunks) and FP8 NaN cache slots."""
    _require_v7_sparsecore()
    T = 1024
    num_pages = 32
    width = 65536
    pages_per_seq = width // PAGE_SIZE
    cache_np = _build_sal_cache(num_pages, seed=601)
    # Fill unused page 0 with FP8 NaN bytes (0x7F) and invalid scale (0xFF).
    cache_np[0, :32] = 0x7F
    cache_np[0, 32, 0] = 0xFF
    cache = jnp.asarray(cache_np)

    rng = np.random.default_rng(602)
    q = jnp.asarray(
        rng.standard_normal((T, HEADS, HEAD_DIM), dtype=np.float32) * 0.5,
        dtype=jnp.float8_e4m3fn,
    )
    w = jnp.asarray(rng.uniform(0.2, 2.5, size=(T, HEADS)).astype(np.float32))
    ctx_len = 24576  # 24 pages
    pt_np = np.full((8, pages_per_seq), -1, dtype=np.int32)
    pt_np[0, :24] = (np.arange(24, dtype=np.int32) % (num_pages - 1)) + 1
    # Inject -1 holes across _INVALID_SCAN_CHUNK=8 boundaries (pages 7..9, 15..16).
    pt_np[0, [7, 8, 9, 15, 16]] = -1
    pt = jnp.asarray(pt_np)
    sl = jnp.asarray([ctx_len] + [0] * 7, dtype=jnp.int32)
    cq = jnp.asarray([0, T] + [T] * 7, dtype=jnp.int32)
    dist = jnp.asarray([0, 0, 1], dtype=jnp.int32)
    layout = PackedFP8Layout(num_pages, page_size=PAGE_SIZE)
    row_lengths = _effective_row_lengths(sl, cq, dist, T, width, 1)
    offsets = cq.at[-1].set(T)

    fused_ids = np.asarray(
        jax.jit(
            lambda: fused_score_topk.fused_score_and_block_topk(
                q,
                cache,
                pt,
                w,
                row_lengths,
                offsets,
                layout=layout,
                topk=TOPK,
                width=width,
                query_size=8,
                maxima_block=8,
                ue8m0_scale=True,
                scheduling_group_id=9201,
            )
        )()
    )
    ref_scores = np.asarray(
        jax.jit(
            lambda: dense_logits_v2.fp8_paged_mqa_logits(
                q,
                cache,
                w,
                row_lengths,
                pt,
                query_start_loc=offsets,
                max_model_len=width,
                q_scale=jnp.ones_like(w),
                query_size=8,
                cache_layout=layout,
                visible_only=True,
                ue8m0_scale=True,
                mxu_heads=True,
            )
        )()
    )
    rl_np = np.asarray(row_lengths)
    hole_pages = {7, 8, 9, 15, 16}
    for row in (0, 15, 512, 1023):
        L = int(rl_np[row])
        s = ref_scores[row, :L]
        assert not np.any(np.isnan(s))
        live = np.flatnonzero(s > -np.inf)
        expected = np.sort(live[np.argsort(-s[live], kind="stable")[:TOPK]])
        got = fused_ids[row]
        valid = got[got >= 0]
        # No ID from any -1 hole page may be selected.
        assert not any((int(idx) // PAGE_SIZE) in hole_pages for idx in valid)
        np.testing.assert_array_equal(valid, expected)
        np.testing.assert_array_equal(got[len(valid) :], -1)


@pytest.mark.tpu_test
def test_prefill_and_decode_zero_lax_cond_hlo():
    """Verify stablehlo.case == 0 on 1M prefill (FUSED=0/1 & GVR-V2) and decode,
    plus _scheduling_group_id annotations on prefill TC/SC ops."""
    _require_v7_sparsecore()
    num_pages = 16
    cache = jnp.zeros((num_pages, 33, 4, PAGE_SIZE), dtype=jnp.uint8)
    sl = jnp.asarray([61440] + [0] * 7, dtype=jnp.int32)
    dist = jnp.asarray([0, 0, 1], dtype=jnp.int32)

    # 1M prefill (T=1024, score_width=1M):
    # - FUSED=0 default fallback (streaming_topk),
    # - explicit gvr_sparsecore_topk,
    # - FUSED=1 default fused TC+SC MPMD.
    T = 1024
    q_pf = jnp.zeros((T, HEADS, HEAD_DIM), dtype=jnp.float8_e4m3fn)
    w_pf = jnp.ones((T, HEADS), dtype=jnp.float32)
    pi_1m = jnp.zeros((8 * 1024,), dtype=jnp.int32)
    cq_pf = jnp.asarray([0, T] + [T] * 7, dtype=jnp.int32)

    hlo_stream = (
        jax.jit(
            lambda q_, w_, c_, s_, p_, cq_, d_: glm52_dense.glm52_dense_indexer(
                q_,
                w_,
                c_,
                s_,
                p_,
                cq_,
                d_,
                k=TOPK,
                use_fused=False,
                selector="auto",
                scheduling_group_slot=10,
            )
        )
        .lower(q_pf, w_pf, cache, sl, pi_1m, cq_pf, dist)
        .as_text("stablehlo")
    )
    assert "stablehlo.case" not in hlo_stream
    assert "stablehlo.while" not in hlo_stream
    assert "_scheduling_group_id" in hlo_stream
    assert "fp8_paged_mqa_logits_dense_v2" in hlo_stream
    assert "streaming_topk" in hlo_stream

    hlo_gvr = (
        jax.jit(
            lambda q_, w_, c_, s_, p_, cq_, d_: glm52_dense.glm52_dense_indexer(
                q_,
                w_,
                c_,
                s_,
                p_,
                cq_,
                d_,
                k=TOPK,
                selector="gvr_sparsecore_topk",
                scheduling_group_slot=11,
            )
        )
        .lower(q_pf, w_pf, cache, sl, pi_1m, cq_pf, dist)
        .as_text("stablehlo")
    )
    assert "stablehlo.case" not in hlo_gvr
    assert "stablehlo.while" not in hlo_gvr
    assert "_scheduling_group_id" in hlo_gvr
    assert "fp8_paged_mqa_logits_dense_v2" in hlo_gvr
    assert "sparsecore_topk" in hlo_gvr

    hlo_fused = (
        jax.jit(
            lambda q_, w_, c_, s_, p_, cq_, d_: glm52_dense.glm52_dense_indexer(
                q_,
                w_,
                c_,
                s_,
                p_,
                cq_,
                d_,
                k=TOPK,
                use_fused=True,
                scheduling_group_slot=12,
            )
        )
        .lower(q_pf, w_pf, cache, sl, pi_1m, cq_pf, dist)
        .as_text("stablehlo")
    )
    assert "stablehlo.case" not in hlo_fused
    assert "_scheduling_group_id" in hlo_fused
    assert "gvr_topk_fused" in hlo_fused
    assert "block_topk_fused" not in hlo_fused

    # Decode bucket (T=48, score_width=512K): zero lax.cond and stays on
    # block_topk (never traces fused even with use_fused=True).
    Td = 48
    q_dec = jnp.zeros((Td, HEADS, HEAD_DIM), dtype=jnp.float8_e4m3fn)
    w_dec = jnp.ones((Td, HEADS), dtype=jnp.float32)
    pi_512k = jnp.zeros((8 * 512,), dtype=jnp.int32)
    cq_dec = jnp.asarray([0, Td] + [Td] * 7, dtype=jnp.int32)
    hlo_dec = (
        jax.jit(
            lambda q_, w_, c_, s_, p_, cq_, d_: glm52_dense.glm52_dense_indexer(
                q_,
                w_,
                c_,
                s_,
                p_,
                cq_,
                d_,
                k=TOPK,
                use_fused=True,
                scheduling_group_slot=13,
            )
        )
        .lower(q_dec, w_dec, cache, sl, pi_512k, cq_dec, dist)
        .as_text("stablehlo")
    )
    assert "stablehlo.case" not in hlo_dec
    assert "block_topk_fused" not in hlo_dec
    assert "gvr_topk_fused" not in hlo_dec
    assert "block_topk" in hlo_dec


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    ("score_width", "ctx_len", "slot"),
    [
        (65536, 4096, 21),
        (1048576, 61440, 22),
        (1048576, 131072, 23),
        (1048576, 262144, 24),
        (1048576, 1048576, 25),
    ],
)
def test_gvr_sparsecore_prefill_parity_4k_to_1m(score_width, ctx_len, slot):
    """Verify bit-exact parity of GVR-V2 flat MPMD prefill vs dense_logits_v2
    + FP32 stable reference across 4K..1M active lengths and non-unit weights."""
    _require_v7_sparsecore()
    T = 1024
    num_pages = 32
    cache = jnp.asarray(_build_sal_cache(num_pages, seed=700 + slot))
    rng = np.random.default_rng(800 + slot)
    q = jnp.asarray(
        rng.standard_normal((T, HEADS, HEAD_DIM), dtype=np.float32) * 0.5,
        dtype=jnp.float8_e4m3fn,
    )
    # Non-unit-peak weights with dynamic spread across heads.
    w = jnp.asarray(rng.uniform(0.1, 4.0, size=(T, HEADS)).astype(np.float32))
    pages_per_seq = score_width // PAGE_SIZE
    pt_np = np.zeros((8, pages_per_seq), dtype=np.int32)
    pt_np[0] = rng.integers(0, num_pages, size=(pages_per_seq,), dtype=np.int32)
    pi = jnp.asarray(pt_np.ravel())
    sl = jnp.asarray([ctx_len] + [0] * 7, dtype=jnp.int32)
    cq = jnp.asarray([0, T] + [T] * 7, dtype=jnp.int32)
    dist = jnp.asarray([0, 0, 1], dtype=jnp.int32)

    got = np.asarray(
        jax.jit(
            lambda: glm52_dense.glm52_dense_indexer(
                q,
                w,
                cache,
                sl,
                pi,
                cq,
                dist,
                k=TOPK,
                selector="gvr_sparsecore_topk",
                scheduling_group_slot=slot,
            )
        )()
    )

    # Compute exact reference scores on active prefix via dense_logits_v2.
    layout = PackedFP8Layout(num_pages, page_size=PAGE_SIZE)
    row_lengths = _effective_row_lengths(sl, cq, dist, T, score_width, 1)
    offsets = cq.at[-1].set(T)
    ref_width = ((ctx_len + 1023) // 1024) * 1024
    ref_pt = jnp.asarray(pt_np[:, : ref_width // PAGE_SIZE])
    # Score 128-row slices so 1M reference stays bounded in HBM.
    rl_np = np.asarray(row_lengths)
    for start in (0, 512, 896):
        ref_scores = np.asarray(
            jax.jit(
                lambda st=start: dense_logits_v2.fp8_paged_mqa_logits(
                    q,
                    cache,
                    w,
                    row_lengths,
                    ref_pt,
                    query_start_loc=offsets,
                    max_model_len=ref_width,
                    q_scale=jnp.ones_like(w),
                    query_size=8,
                    cache_layout=layout,
                    query_start=jnp.int32(st),
                    query_count=128,
                    visible_only=True,
                    ue8m0_scale=True,
                    mxu_heads=True,
                )
            )()
        )
        for local_r in (0, 15, 63, 127):
            r = start + local_r
            L = int(rl_np[r])
            s = ref_scores[local_r, :L]
            expected = np.sort(np.argsort(-s, kind="stable")[: min(TOPK, L)]).astype(
                np.int32
            )
            np.testing.assert_array_equal(got[r, : len(expected)], expected)
            np.testing.assert_array_equal(got[r, len(expected) :], -1)


def test_glm52_dcp2_decode_selector_dispatch_cpu(monkeypatch):
    """CPU dispatch test for DCP2 decode gvr_sparsecore_topk and fused selectors."""
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    monkeypatch.setattr(gvr_sparsecore_topk, "is_supported", lambda *_a, **_kw: True)
    monkeypatch.setattr(fused_score_topk, "is_supported", lambda *_a, **_kw: True)

    calls: dict[str, list[dict]] = {"scorer": [], "gvr": [], "fused": []}

    def fake_scorer(q, cache_kv, weights, row_lengths, page_table, **kwargs):
        calls["scorer"].append(kwargs)
        return jnp.zeros((kwargs["query_count"], kwargs["max_model_len"]), jnp.float32)

    def fake_gvr(scores, *, k, valid_lengths, exclude_neg_inf, return_values, **_kw):
        calls["gvr"].append(
            dict(
                shape=scores.shape,
                k=k,
                exclude_neg_inf=exclude_neg_inf,
                return_values=return_values,
            )
        )
        vals = jnp.full((scores.shape[0], k), -jnp.inf, dtype=jnp.float32)
        vals = vals.at[:, 0].set(1.5)
        idxs = jnp.full((scores.shape[0], k), -1, dtype=jnp.int32).at[:, 0].set(3)
        return (vals, idxs) if return_values else idxs

    def fake_fused(q, *_args, **kwargs):
        calls["fused"].append(kwargs)
        t, k = q.shape[0], kwargs["topk"]
        idxs = jnp.full((t, k), 5, dtype=jnp.int32)
        sc = jnp.zeros((t, k), dtype=jnp.int32)
        return (idxs, sc) if kwargs["return_scores"] else idxs

    monkeypatch.setattr(glm52_dense, "dense_logits_v2", fake_scorer)
    monkeypatch.setattr(gvr_sparsecore_topk, "sparsecore_topk", fake_gvr)
    monkeypatch.setattr(fused_score_topk, "fused_score_and_block_topk", fake_fused)

    T = 48
    cache_kv = jnp.zeros((16, 33, 4, PAGE_SIZE), dtype=jnp.uint8)
    local_page_table = jnp.zeros((8, 64), dtype=jnp.int32)
    q = jnp.zeros((T, HEADS, HEAD_DIM), dtype=jnp.float8_e4m3fn)
    w = jnp.ones((T, HEADS), dtype=jnp.float32)
    sl = jnp.array([8192] * 8, dtype=jnp.int32)
    cq = jnp.array([0, 6, 12, 18, 24, 30, 36, 42, 48], dtype=jnp.int32)
    dist = jnp.array([0, 0, 8], dtype=jnp.int32)

    assert glm52_dense.supports_glm52_dense_indexer(
        q,
        cache_kv,
        local_page_table.ravel(),
        sl,
        k=TOPK,
        kv_layout=KVLayout.SEQ_ALONG_LANE,
        dcp_size=2,
        selector="gvr_sparsecore_topk",
    )
    assert glm52_dense.supports_glm52_dense_indexer(
        q,
        cache_kv,
        local_page_table.ravel(),
        sl,
        k=TOPK,
        kv_layout=KVLayout.SEQ_ALONG_LANE,
        dcp_size=2,
        selector="fused",
    )

    out_gvr = glm52_dense.glm52_dense_indexer_local(
        q,
        w,
        cache_kv,
        sl,
        local_page_table,
        cq,
        dist,
        k=TOPK,
        cp_size=2,
        interleave_size=4,
        selector="gvr_sparsecore_topk",
        return_scores=True,
    )
    assert isinstance(out_gvr, tuple)
    gvr_ids, gvr_scores = out_gvr
    assert gvr_ids.dtype == jnp.int32 and gvr_scores.dtype == jnp.int32
    assert int(gvr_ids[0, 0]) == 3
    assert int(gvr_scores[0, 0]) == int(np.float32(1.5).view(np.int32))
    assert int(gvr_scores[0, 1]) == int(np.float32(-np.inf).view(np.int32))
    assert calls["scorer"][-1]["block_maxima"] == 0
    assert calls["gvr"][-1]["return_values"] is True
    assert calls["gvr"][-1]["exclude_neg_inf"] is True

    out_fused = glm52_dense.glm52_dense_indexer_local(
        q,
        w,
        cache_kv,
        sl,
        local_page_table,
        cq,
        dist,
        k=TOPK,
        cp_size=2,
        interleave_size=4,
        selector="fused",
        return_scores=True,
    )
    assert isinstance(out_fused, tuple)
    assert calls["fused"][-1]["return_scores"] is True
    assert calls["fused"][-1]["skip_short_rows"] is False
    assert calls["fused"][-1]["query_size"] == 6


def test_glm52_dcp_a2a_merge_gvr_dispatch_and_fallback_cpu(monkeypatch):
    """Verify a2a_merge_gvr uses gvr_sparsecore_topk when supported and warns+falls
    back to sparsecore_topk when unsupported."""
    merge_calls: list[str] = []
    warnings_logged: list[str] = []

    def fake_shard_map(fn, **_kw):
        return fn

    monkeypatch.setattr(glm52_dense.jax, "shard_map", fake_shard_map)
    monkeypatch.setattr(
        glm52_dense.streamidx_metadata,
        "cp_rank_as_data",
        lambda *_a, **_kw: jnp.int32(0),
    )
    monkeypatch.setattr(
        glm52_dense,
        "glm52_dense_indexer_local",
        lambda q, *_a, k=TOPK, **_kw: (
            jnp.zeros((q.shape[0], k), jnp.int32),
            jnp.zeros((q.shape[0], k), jnp.int32),
        ),
    )
    monkeypatch.setattr(
        glm52_dense.lax,
        "all_to_all",
        lambda x, *_a, **_kw: jnp.zeros((x.shape[0] // 2, x.shape[1] * 2), x.dtype),
    )
    monkeypatch.setattr(
        glm52_dense.lax,
        "all_gather",
        lambda x, *_a, **_kw: jnp.zeros((x.shape[0] * 2, x.shape[1]), x.dtype),
    )
    monkeypatch.setattr(
        glm52_dense.dcp_sc_compact,
        "pack_owned_winners",
        lambda slots, *_a, **_kw: slots,
    )
    monkeypatch.setattr(
        gvr_sparsecore_topk,
        "sparsecore_topk",
        lambda scores, *, k, **_kw: (
            merge_calls.append("gvr"),
            jnp.zeros((scores.shape[0], k), jnp.int32),
        )[1],
    )
    monkeypatch.setattr(
        glm52_dense,
        "sparsecore_topk",
        lambda scores, k, **_kw: (
            merge_calls.append("legacy"),
            jnp.zeros((scores.shape[0], k), jnp.int32),
        )[1],
    )
    from types import SimpleNamespace

    monkeypatch.setattr(
        glm52_dense,
        "logger",
        SimpleNamespace(
            warning_once=lambda msg, *a: warnings_logged.append(msg % a if a else msg)
        ),
    )

    mesh = SimpleNamespace(axis_names=(DCP_AXIS_NAME,))
    q = jnp.zeros((48, HEADS, HEAD_DIM), dtype=jnp.float8_e4m3fn)
    w = jnp.ones((48, HEADS), dtype=jnp.float32)
    cache_kv = jnp.zeros((16, 33, 4, PAGE_SIZE), dtype=jnp.uint8)
    sl = jnp.full((8,), 8192, dtype=jnp.int32)
    pi = jnp.zeros((8 * 64,), dtype=jnp.int32)
    cq = jnp.array([0, 6, 12, 18, 24, 30, 36, 42, 48], dtype=jnp.int32)
    dist = jnp.array([0, 0, 8], dtype=jnp.int32)

    # Supported -> calls gvr_sparsecore_topk with no warning.
    monkeypatch.setattr(gvr_sparsecore_topk, "is_supported", lambda *_a, **_kw: True)
    glm52_dense.glm52_dense_indexer_dcp(
        q,
        w,
        cache_kv,
        sl,
        pi,
        cq,
        dist,
        mesh=mesh,  # type: ignore[arg-type]
        k=TOPK,
        dcp_size=2,
        a2a_merge=True,
        a2a_merge_gvr=True,
    )
    assert merge_calls == ["gvr"]
    assert warnings_logged == []

    # Unsupported -> logs warning_once and falls back to sparsecore_topk.
    merge_calls.clear()
    monkeypatch.setattr(gvr_sparsecore_topk, "is_supported", lambda *_a, **_kw: False)
    glm52_dense.glm52_dense_indexer_dcp(
        q,
        w,
        cache_kv,
        sl,
        pi,
        cq,
        dist,
        mesh=mesh,  # type: ignore[arg-type]
        k=TOPK,
        dcp_size=2,
        a2a_merge=True,
        a2a_merge_gvr=True,
    )
    assert merge_calls == ["legacy"]
    assert any("TPU_DCP_INDEXER_A2A_MERGE_GVR=1" in w for w in warnings_logged)


@pytest.mark.tpu_test
@pytest.mark.parametrize("tokens", [48, 160])
@pytest.mark.parametrize(
    ("selector", "a2a_merge", "a2a_merge_gvr"),
    [
        ("block_topk", False, False),
        ("gvr_sparsecore_topk", False, False),
        ("fused", False, False),
        ("gvr_sparsecore_topk", True, False),
        ("gvr_sparsecore_topk", True, True),
    ],
)
def test_glm52_dcp2_decode_zero_lax_cond_hlo(
    tokens, selector, a2a_merge, a2a_merge_gvr
):
    """Every DCP=2 decode indexer arm must compile with zero stablehlo.case."""
    _require_v7_sparsecore()
    devs = jax.local_devices()
    if len(devs) < 2:
        pytest.skip("requires >= 2 TPU devices for DCP=2")
    mesh = Mesh(np.array(devs[:2]), (DCP_AXIS_NAME,))
    score_width = 524288  # 1M / 2 per DCP rank
    pages_per_seq = score_width // PAGE_SIZE
    num_local_pages = 8
    cache = jax.device_put(
        jnp.zeros((2 * num_local_pages, 33, 4, PAGE_SIZE), dtype=jnp.uint8),
        NamedSharding(mesh, P(DCP_AXIS_NAME)),
    )
    rep = NamedSharding(mesh, P())
    q = jax.device_put(
        jnp.zeros((tokens, HEADS, HEAD_DIM), dtype=jnp.float8_e4m3fn), rep
    )
    w = jax.device_put(jnp.ones((tokens, HEADS), dtype=jnp.float32), rep)
    pi = jax.device_put(jnp.zeros((8 * pages_per_seq,), dtype=jnp.int32), rep)
    sl = jax.device_put(jnp.full((8,), 90000, dtype=jnp.int32), rep)
    cq = jax.device_put(jnp.asarray([0, tokens] + [tokens] * 7, dtype=jnp.int32), rep)
    dist = jax.device_put(jnp.asarray([0, 0, 1], dtype=jnp.int32), rep)

    hlo = (
        jax.jit(
            lambda q_, w_, c_, s_, p_, cq_, d_: glm52_dense.glm52_dense_indexer_dcp(
                q_,
                w_,
                c_,
                s_,
                p_,
                cq_,
                d_,
                mesh=mesh,
                k=TOPK,
                dcp_size=2,
                interleave_size=4,
                selector=selector,
                a2a_merge=a2a_merge,
                a2a_merge_gvr=a2a_merge_gvr,
                scheduling_group_slot=31,
            )
        )
        .lower(q, w, cache, sl, pi, cq, dist)
        .as_text("stablehlo")
    )
    assert "stablehlo.case" not in hlo
    if a2a_merge and a2a_merge_gvr:
        assert "sc_topk_direct_" not in hlo
        assert "sparsecore_topk" in hlo
    elif a2a_merge:
        assert "sc_topk_direct_" in hlo


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    ("tokens", "score_width", "seq_lens_list"),
    [
        (16, 65536, [0, 512, 2047, 4096, 90000, 0, 0, 0]),
        (32, 131072, [0, 1024, 4096, 45000, 90000, 262144, 0, 0]),
        (48, 524288, [512, 2048, 45000, 90000, 262144, 524288, 1048576, 0]),
        (64, 524288, [0, 1024, 90000, 262144, 524288, 1048576, 3000, 90000]),
        (160, 524288, [512, 90000, 262144, 524288, 1048576, 0, 4096, 90000]),
    ],
)
def test_glm52_dcp2_decode_exact_parity_all_arms(tokens, score_width, seq_lens_list):
    """Verify exact DCP=2 parity across Arm D0/D1/D2/D3 on mixed decode lengths."""
    _require_v7_sparsecore()
    devs = jax.local_devices()
    if len(devs) < 2:
        pytest.skip("requires >= 2 TPU devices for DCP=2")
    mesh = Mesh(np.array(devs[:2]), (DCP_AXIS_NAME,))
    num_local_pages = 16
    pages_per_seq = score_width // PAGE_SIZE
    cache_np = _build_sal_cache(num_local_pages, seed=900 + tokens, dcp_size=2)
    cache = jax.device_put(jnp.asarray(cache_np), NamedSharding(mesh, P(DCP_AXIS_NAME)))
    rep = NamedSharding(mesh, P())
    rng = np.random.default_rng(1000 + tokens)
    q = jax.device_put(
        jnp.asarray(
            rng.standard_normal((tokens, HEADS, HEAD_DIM), dtype=np.float32) * 0.5,
            dtype=jnp.float8_e4m3fn,
        ),
        rep,
    )
    w = jax.device_put(
        jnp.asarray(rng.uniform(0.1, 4.0, size=(tokens, HEADS)).astype(np.float32)),
        rep,
    )
    pt_np = rng.integers(0, num_local_pages, size=(8, pages_per_seq), dtype=np.int32)
    pi = jax.device_put(jnp.asarray(pt_np.ravel()), rep)
    sl = jax.device_put(jnp.asarray(seq_lens_list, dtype=jnp.int32), rep)
    active_reqs = sum(1 for x in seq_lens_list if x > 0)
    # Place non-zero seqs first so cu_q_lens covers active rows + padding tail.
    reordered_sl = [x for x in seq_lens_list if x > 0] + [0] * (8 - active_reqs)
    sl = jax.device_put(jnp.asarray(reordered_sl, dtype=jnp.int32), rep)
    q_per_req = max(1, (tokens - 2) // max(active_reqs, 1))
    cq_list = [0]
    for i in range(8):
        if i < active_reqs:
            cq_list.append(min(tokens - 2, cq_list[-1] + q_per_req))
        else:
            cq_list.append(cq_list[-1])
    cq = jax.device_put(jnp.asarray(cq_list, dtype=jnp.int32), rep)
    dist = jax.device_put(jnp.asarray([0, 0, active_reqs], dtype=jnp.int32), rep)

    def run_arm(selector, a2a_merge, a2a_merge_gvr, slot):
        out = jax.jit(
            lambda: glm52_dense.glm52_dense_indexer_dcp(
                q,
                w,
                cache,
                sl,
                pi,
                cq,
                dist,
                mesh=mesh,
                k=TOPK,
                dcp_size=2,
                interleave_size=4,
                selector=selector,
                a2a_merge=a2a_merge,
                a2a_merge_gvr=a2a_merge_gvr,
                scheduling_group_slot=slot,
            )
        )()
        out.block_until_ready()
        shards = [np.asarray(s.data) for s in out.addressable_shards]
        return shards

    ref_r0, ref_r1 = run_arm("block_topk", False, False, 40)

    def assert_dcp_parity(r0, r1, label):
        for r in range(tokens):
            ref_valid0 = np.sort(ref_r0[r][ref_r0[r] >= 0])
            ref_valid1 = np.sort(ref_r1[r][ref_r1[r] >= 0])
            got_valid0 = np.sort(r0[r][r0[r] >= 0])
            got_valid1 = np.sort(r1[r][r1[r] >= 0])
            # Total winners across DCP ranks must equal min(TOPK, global_len)
            assert len(got_valid0) + len(got_valid1) == len(ref_valid0) + len(
                ref_valid1
            ), f"{label} row {r}: count mismatch"
            # Prefix-packed invariant: all valid entries precede -1s.
            assert np.all(r0[r, : len(got_valid0)] >= 0)
            assert np.all(r0[r, len(got_valid0) :] == -1)
            assert np.all(r1[r, : len(got_valid1)] >= 0)
            assert np.all(r1[r, len(got_valid1) :] == -1)
            # No duplicates on either rank.
            assert len(np.unique(got_valid0)) == len(got_valid0)
            assert len(np.unique(got_valid1)) == len(got_valid1)
            # Exact index-set parity per rank (all arms share deterministic
            # lowest-ID tie-breaking over identical dense_logits_v2 scores).
            np.testing.assert_array_equal(
                got_valid0, ref_valid0, err_msg=f"{label} rank0 row {r}"
            )
            np.testing.assert_array_equal(
                got_valid1, ref_valid1, err_msg=f"{label} rank1 row {r}"
            )

    for label, sel, a2a, gvr_m, slot in [
        ("D1_gvr", "gvr_sparsecore_topk", False, False, 41),
        ("D2_fused", "fused", False, False, 42),
        ("D3a_gvr_a2a_legacy", "gvr_sparsecore_topk", True, False, 43),
        ("D3b_gvr_a2a_gvr", "gvr_sparsecore_topk", True, True, 44),
    ]:
        r0, r1 = run_arm(sel, a2a, gvr_m, slot)
        assert_dcp_parity(r0, r1, label)


# ---------------------------------------------------------------------------
# Fused GVR-V2 SparseCore ring consumer tests (CPU + TPU)
# ---------------------------------------------------------------------------


def test_strict_ordered_bits_preserves_signed_zero_and_roundtrip():
    """Verify fused GVR-V2 ordered bits preserve -0.0 < +0.0 and raw score bits."""
    specials = np.array(
        [
            -np.nan,
            np.nan,
            np.uint32(0x7FC01234).view(np.float32),
            -np.inf,
            -3.4e38,
            -1.0,
            np.uint32(0x80000001).view(np.float32),  # -min_subnormal
            np.float32(-0.0),
            np.float32(0.0),
            np.uint32(0x00000001).view(np.float32),  # +min_subnormal
            1.0,
            3.4e38,
            np.inf,
        ],
        dtype=np.float32,
    )
    bits = np.asarray(fused_score_topk._strict_ordered_bits(jnp.asarray(specials)))
    # NaNs map to 0 (< -inf), and every remaining value is strictly increasing
    # including -0.0 (0x7FFFFFFF) < +0.0 (0x80000000).
    assert bits[0] == bits[1] == bits[2] == np.uint32(0)
    assert bits[3] == np.uint32(0x007FFFFF)
    assert bits[7] == np.uint32(0x7FFFFFFF)
    assert bits[8] == np.uint32(0x80000000)
    assert np.all(np.diff(bits[2:].astype(np.int64)) > 0)

    # Lossless raw int32 roundtrip on all non-NaN values (including -0.0 vs +0.0).
    non_nan = specials[3:]
    raw_i32 = np.asarray(
        fused_score_topk._ordered_u32_to_raw_i32(jnp.asarray(bits[3:]))
    )
    np.testing.assert_array_equal(raw_i32, non_nan.view(np.int32))


@pytest.mark.parametrize(
    "rows,width,k,wrap,return_scores",
    [
        (1024, 65536, 2048, False, False),
        (1024, 131072, 2048, False, False),
        (1024, 262144, 2048, True, False),
        (1024, 524288, 2048, True, False),
        (1024, 1048576, 2048, True, False),
        (1024, 1048576, 4096, True, False),
        (48, 65536, 2048, False, True),
        (48, 524288, 2048, False, True),
        (160, 524288, 2048, False, True),
        (160, 1048576, 2048, True, True),
    ],
)
def test_fused_gvr_sc_plan_vmem_budget_and_zero_maxima(
    monkeypatch, rows, width, k, wrap, return_scores
):
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    sc = info.sparse_core
    assert sc is not None
    gp = fused_score_topk._gvr_sc_plan(
        info, rows, width, k, wrap, return_scores=return_scores
    )
    assert gp is not None
    assert gp.explicit_vmem_bytes <= (sc.vmem_capacity_bytes * 3) // 4

    layout = PackedFP8Layout(max(16, width // PAGE_SIZE), page_size=PAGE_SIZE)
    q_size = 8 if rows > 128 else 6
    plan = fused_score_topk._selection_and_ring_plan(
        rows,
        width,
        k,
        0,
        0,
        q_size,
        layout,
        return_scores=return_scores,
        sc_consumer="gvr",
    )
    assert plan is not None
    assert plan.gvr_sp is not None
    assert plan.sp is None
    assert plan.given is False
    assert plan.max_block == 0
    assert plan.wrap == wrap

    # publish > 0 preserves block_topk_fused (when k fits legacy VMEM) and
    # rejects sc_consumer="gvr".
    if k <= 2048:
        plan_pub = fused_score_topk._selection_and_ring_plan(
            rows,
            width,
            k,
            8,
            256,
            q_size,
            layout,
            return_scores=False,
            sc_consumer="auto",
        )
        assert plan_pub is not None
        assert plan_pub.sp is not None
        assert plan_pub.gvr_sp is None
    assert (
        fused_score_topk._selection_and_ring_plan(
            rows,
            width,
            k,
            0,
            256,
            q_size,
            layout,
            return_scores=False,
            sc_consumer="gvr",
        )
        is None
    )


def test_fused_sc_consumer_validation():
    layout = PackedFP8Layout(64, page_size=PAGE_SIZE)
    with pytest.raises(ValueError, match="Unknown sc_consumer"):
        fused_score_topk.is_supported(
            1024, 65536, 2048, 0, 0, 8, layout, sc_consumer="invalid"
        )


def _strict_cpu_ordered_u32(values_f32: np.ndarray) -> np.ndarray:
    """Reference strict uint32 key (-0.0 = 0x7FFFFFFF < +0.0 = 0x80000000, NaN = 0)."""
    bits = values_f32.view(np.uint32)
    sign = (bits.view(np.int32) >> 31).view(np.uint32)
    ordered = bits ^ (sign | np.uint32(0x80000000))
    is_nan = (ordered > np.uint32(0xFF800000)) | (ordered < np.uint32(0x007FFFFF))
    return np.where(is_nan, np.uint32(0), ordered)


def _strict_topk_row_ref(
    row_scores: np.ndarray, valid_len: int, k: int
) -> tuple[np.ndarray, np.ndarray]:
    """Exact CPU reference matching fused_score_topk's strict bit-order contract."""
    length = min(max(int(valid_len), 0), row_scores.shape[0])
    out_ids = np.full((k,), -1, dtype=np.int32)
    out_bits = np.full((k,), np.float32(-np.inf).view(np.int32), dtype=np.int32)
    if length == 0:
        return out_ids, out_bits
    prefix = row_scores[:length]
    keys = _strict_cpu_ordered_u32(prefix)
    eligible = np.flatnonzero(keys >= np.uint32(0x00800000)).astype(np.int32)
    if eligible.size == 0:
        return out_ids, out_bits
    elig_keys = keys[eligible]
    rank_order = np.lexsort((eligible, ~elig_keys))[:k]
    winners = np.sort(eligible[rank_order]).astype(np.int32)
    n = winners.size
    out_ids[:n] = winners
    out_bits[:n] = prefix[winners].view(np.int32)
    return out_ids, out_bits


def _make_repetitive_haystack_row(width: int, seed: int = 77) -> np.ndarray:
    """Synthetic 1M repetitive-haystack ReLU-sparse score row with sinks & needle."""
    rng = np.random.default_rng(seed)
    # Periodic repetitive log pattern with heavy zero/tie pools + near-ties.
    pattern = np.zeros(128, dtype=np.float32)
    pattern[::8] = np.float32(0.0)
    pattern[1::8] = np.float32(-0.0)
    pattern[2::16] = np.float32(1.25)
    pattern[5::32] = np.float32(2.5)
    reps = (width + 127) // 128
    row = np.tile(pattern, reps)[:width].copy()
    # Add small ReLU-sparse positive jitter on 2% of haystack positions.
    pos_idx = rng.choice(width, size=max(1, width // 50), replace=False)
    row[pos_idx] = rng.uniform(0.0, 3.0, size=pos_idx.size).astype(np.float32)
    # Attention sinks (first 64 tokens).
    row[: min(64, width)] = rng.uniform(12.0, 18.0, size=min(64, width)).astype(
        np.float32
    )
    # Localized needle burst (512 tokens inside haystack).
    needle_start = min(width // 3 + 317, max(0, width - 512))
    row[needle_start : needle_start + 512] = rng.uniform(8.0, 14.0, size=512).astype(
        np.float32
    )
    # High-scoring recent local window (last 6144 tokens).
    local = min(6144, width)
    row[width - local :] = rng.uniform(4.0, 9.0, size=local).astype(np.float32)
    return row


@pytest.mark.tpu_test
def test_fused_gvr_sc_consumer_adversarial_and_signed_zero_parity():
    """Verify _GvrScKernel directly on all 34 adversarial distributions,
    signed-zero (-0.0 < +0.0) boundary ties, and 1M repetitive haystack."""
    _require_v7_sparsecore()
    from tests.kernels.test_gvr_sparsecore_topk import _make_distribution

    info = pltpu.get_tpu_info()
    sc = info.sparse_core
    assert sc is not None
    layout = PackedFP8Layout(1024, page_size=PAGE_SIZE)

    distributions = [
        "normal",
        "ascending",
        "descending",
        "all_equal",
        "all_equal_nonpow2",
        "heavy_ties",
        "heavy_pos_inf",
        "zero_with_subnormals",
        "shifted_relu",
        "relu_sparse",
        "sink_plus_local",
        "needle_in_haystack",
        "narrow_bf16_collision",
        "signed_zero",
        "with_neg_inf",
        "with_pos_inf",
        "with_nans",
        "all_neg_inf",
        "all_nan",
        "heavy_tail_pareto",
        "prefix_sink_512",
        "local_burst_25k",
        "midpoint_hidden_peak",
        "midpoint_only_winners",
        "odd_period_127",
        "gvr_guard_plateau",
        "relu_sparse_995",
        "tie_30pct",
        "zero_prefix",
        "few_above",
        "span_overflow",
        "dual_extreme",
        "neg_outlier",
        "neginf_kth_tie",
    ]
    # Build a 40-row batch combining all 34 distributions + signed-zero boundary
    # ties + repetitive haystack + short/empty rows at width=131072, k=2048.
    width = 131072
    k = TOPK
    rows_list = [
        _make_distribution(d, 1, width, seed=100 + i, k=k)[0]
        for i, d in enumerate(distributions)
    ]

    # Row 34: explicit -0.0 vs +0.0 boundary tie (1500 +0.0s, rest -0.0s -> all
    # 1500 +0.0s MUST win over lower-ID -0.0s!).
    sz_row = np.full((width,), np.float32(-0.0), dtype=np.float32)
    pos_zero_idx = np.linspace(1000, width - 1000, 1500, dtype=np.int32)
    sz_row[pos_zero_idx] = np.float32(0.0)
    rows_list.append(sz_row)

    # Row 35: exact k + 500 +0.0s interleaved with -0.0s (no -0.0 may win).
    sz_row2 = np.full((width,), np.float32(-0.0), dtype=np.float32)
    sz_row2[1::47] = np.float32(0.0)
    rows_list.append(sz_row2)

    # Row 36: repetitive haystack with sinks + needle + local window.
    rows_list.append(_make_repetitive_haystack_row(width, seed=88))
    # Rows 37..39: short (< k), medium (<= 16384), and empty (0) lengths.
    rows_list.append(_make_distribution("normal", 1, width, seed=201, k=k)[0])
    rows_list.append(_make_distribution("signed_zero", 1, width, seed=202, k=k)[0])
    rows_list.append(_make_distribution("normal", 1, width, seed=203, k=k)[0])

    scores_np = np.stack(rows_list, axis=0)
    rows = scores_np.shape[0]
    lengths_np = np.full((rows,), width, dtype=np.int32)
    lengths_np[37] = 777  # < k
    lengths_np[38] = 12345  # <= 16384 resident path
    lengths_np[39] = 0  # empty row

    for return_scores in (False, True):
        plan = fused_score_topk._selection_and_ring_plan(
            rows,
            width,
            k,
            0,
            0,
            6,
            layout,
            return_scores=return_scores,
            sc_consumer="gvr",
        )
        assert plan is not None and plan.gvr_sp is not None
        sc_call = fused_score_topk._build_gvr_sc_kernel(
            plan, rows, k, skip_short=False, return_scores=return_scores
        )
        ready = jnp.full((plan.info.num_lanes,), rows, dtype=jnp.int32)
        lens_pad = fused_score_topk._pad_1d(
            jnp.asarray(lengths_np), plan.info.num_lanes
        )
        out = jax.jit(lambda s, lens, r, fn=sc_call: fn(s, lens, r))(
            jnp.asarray(scores_np), lens_pad, ready
        )
        got_ids = np.asarray(out[0])
        got_bits = np.asarray(out[1]) if return_scores else None
        for r in range(rows):
            ref_ids, ref_bits = _strict_topk_row_ref(
                scores_np[r], int(lengths_np[r]), k
            )
            label = distributions[r] if r < len(distributions) else f"extra_{r}"
            np.testing.assert_array_equal(
                got_ids[r],
                ref_ids,
                err_msg=f"GVR SC mismatch on {label} (return_scores={return_scores})",
            )
            if got_bits is not None:
                np.testing.assert_array_equal(
                    got_bits[r],
                    ref_bits,
                    err_msg=f"GVR SC score bits mismatch on {label}",
                )

    # Also test 1M repetitive haystack + wrapped ring (rows=160 > ring_rows=128).
    width_1m = 1048576
    rows_1m = 32
    scores_1m = np.stack(
        [
            _make_repetitive_haystack_row(width_1m, seed=300 + r)
            if r % 2 == 0
            else _make_distribution("relu_sparse_995", 1, width_1m, seed=400 + r, k=k)[
                0
            ]
            for r in range(rows_1m)
        ],
        axis=0,
    )
    lengths_1m = np.full((rows_1m,), width_1m, dtype=np.int32)
    lengths_1m[0] = 1048544  # 1M needle exact length
    lengths_1m[1] = 61440  # 60K active inside 1M static table
    plan_1m = fused_score_topk._selection_and_ring_plan(
        rows_1m, width_1m, k, 0, 0, 6, layout, return_scores=False, sc_consumer="gvr"
    )
    assert plan_1m is not None and plan_1m.gvr_sp is not None
    sc_call_1m = fused_score_topk._build_gvr_sc_kernel(
        plan_1m, rows_1m, k, skip_short=False, return_scores=False
    )
    ready_1m = jnp.full((plan_1m.info.num_lanes,), rows_1m, dtype=jnp.int32)
    lens_1m = fused_score_topk._pad_1d(jnp.asarray(lengths_1m), plan_1m.info.num_lanes)
    (got_1m,) = jax.jit(lambda s, lens, r: sc_call_1m(s, lens, r))(
        jnp.asarray(scores_1m), lens_1m, ready_1m
    )
    got_1m_np = np.asarray(got_1m)
    for r in (0, 1, 2, 3, 15, 31):
        ref_ids, _ = _strict_topk_row_ref(scores_1m[r], int(lengths_1m[r]), k)
        np.testing.assert_array_equal(
            got_1m_np[r], ref_ids, err_msg=f"1M GVR SC mismatch row {r}"
        )


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    ("width", "ctx_len", "tokens", "query_size", "return_scores"),
    [
        (65536, 61440, 1024, 8, False),
        (131072, 100352, 1024, 8, False),
        (1048576, 262144, 1024, 8, False),
        (524288, 90112, 48, 6, True),
    ],
)
def test_fused_gvr_vs_block_consumer_exact_parity(
    width, ctx_len, tokens, query_size, return_scores
):
    """End-to-end TC+SC bit-exact parity between fused GVR-V2 (maxima_block=0)
    and legacy block_topk_fused (maxima_block=8), including wrapped 1M ring."""
    _require_v7_sparsecore()
    num_pages = 32
    pages_per_seq = width // PAGE_SIZE
    cache = jnp.asarray(_build_sal_cache(num_pages, seed=701))
    rng = np.random.default_rng(702)
    q = jnp.asarray(
        rng.standard_normal((tokens, HEADS, HEAD_DIM), dtype=np.float32) * 0.5,
        dtype=jnp.float8_e4m3fn,
    )
    w = jnp.asarray(rng.uniform(0.1, 3.5, size=(tokens, HEADS)).astype(np.float32))
    pt_np = np.zeros((8, pages_per_seq), dtype=np.int32)
    n_active = (ctx_len + PAGE_SIZE - 1) // PAGE_SIZE
    pt_np[0, :n_active] = np.arange(n_active, dtype=np.int32) % num_pages
    pt = jnp.asarray(pt_np)
    sl = jnp.asarray([ctx_len] + [0] * 7, dtype=jnp.int32)
    cq = jnp.asarray([0, tokens] + [tokens] * 7, dtype=jnp.int32)
    dist = jnp.asarray([0, 0, 1], dtype=jnp.int32)
    layout = PackedFP8Layout(num_pages, page_size=PAGE_SIZE)
    rl = _effective_row_lengths(sl, cq, dist, tokens, width, 1)
    off = cq.at[-1].set(tokens)

    gvr_out = jax.jit(
        lambda: fused_score_topk.fused_score_and_block_topk(
            q,
            cache,
            pt,
            w,
            rl,
            off,
            layout=layout,
            topk=TOPK,
            width=width,
            query_size=query_size,
            maxima_block=0,
            skip_short_rows=not return_scores,
            ue8m0_scale=True,
            return_scores=return_scores,
            sc_consumer="gvr",
            scheduling_group_id=9501,
        )
    )()
    blk_out = jax.jit(
        lambda: fused_score_topk.fused_score_and_block_topk(
            q,
            cache,
            pt,
            w,
            rl,
            off,
            layout=layout,
            topk=TOPK,
            width=width,
            query_size=query_size,
            maxima_block=8,
            skip_short_rows=not return_scores,
            ue8m0_scale=True,
            return_scores=return_scores,
            sc_consumer="block",
            scheduling_group_id=9502,
        )
    )()
    if return_scores:
        np.testing.assert_array_equal(np.asarray(gvr_out[0]), np.asarray(blk_out[0]))
        np.testing.assert_array_equal(np.asarray(gvr_out[1]), np.asarray(blk_out[1]))
    else:
        np.testing.assert_array_equal(np.asarray(gvr_out), np.asarray(blk_out))
