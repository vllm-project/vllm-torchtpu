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
)
from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk.streamindex_topk import (
    _effective_row_lengths,
)
from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk.streaming_topk_config import (
    STREAMING_TOPK_CONFIG,
)
from vllm_torchtpu.kernels.deepseek_v41.index_selection import (
    block_topk,
    fused_score_topk,
    glm52_dense,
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


def test_default_env_flag_enabled():
    assert envs.TPU_GLM_DENSE_INDEXER_V2 is True
    assert envs.TPU_GLM_DENSE_INDEXER_FUSED is False


def test_fused_env_flag_gates_glm52_dense_indexer_local(monkeypatch):
    """Verify TPU_GLM_DENSE_INDEXER_FUSED defaults OFF and activates fused when 1."""
    tokens = 48
    k = 2048
    pages_per_seq = 128  # 131K width -> exercises 64K active-length dynamic bounding
    q = jnp.zeros((tokens, HEADS, HEAD_DIM), dtype=jnp.float8_e4m3fn)
    weights = jnp.ones((tokens, HEADS), dtype=jnp.float32)
    cache_kv = jnp.zeros((16, 33, 4, PAGE_SIZE), dtype=jnp.uint8)
    seq_lens = jnp.array([4096] + [0] * 7, dtype=jnp.int32)
    local_page_table = jnp.zeros((8, pages_per_seq), dtype=jnp.int32)
    cu_q_lens = jnp.array([0, tokens] + [tokens] * 7, dtype=jnp.int32)
    distribution = jnp.array([0, 0, 1], dtype=jnp.int32)

    fused_widths: list[int] = []
    baseline_calls: list[int] = []

    monkeypatch.setattr(fused_score_topk, "is_supported", lambda *_a, **_kw: True)
    monkeypatch.setattr(
        glm52_dense, "_choose_selector", lambda *_a, **_kw: "block_topk"
    )

    def fake_fused(*_args, width: int, **_kwargs):
        fused_widths.append(width)
        return jnp.full((tokens, k), width, dtype=jnp.int32)

    def fake_dense_logits(*_args, max_model_len: int, **_kwargs):
        baseline_calls.append(max_model_len)
        return (
            jnp.zeros((tokens, max_model_len), dtype=jnp.float32),
            jnp.zeros((tokens, max_model_len // 8), dtype=jnp.float32),
        )

    def fake_block_topk(*_args, **_kwargs):
        return jnp.full((tokens, k), 7, dtype=jnp.int32)

    monkeypatch.setattr(fused_score_topk, "fused_score_and_block_topk", fake_fused)
    monkeypatch.setattr(glm52_dense, "dense_logits_v2", fake_dense_logits)
    monkeypatch.setattr(block_topk, "block_topk", fake_block_topk)

    # 1. Default OFF: preserves baseline dense_logits_v2 + block_topk path.
    monkeypatch.setattr(envs, "TPU_GLM_DENSE_INDEXER_FUSED", False)
    out_default = glm52_dense.glm52_dense_indexer_local(
        q, weights, cache_kv, seq_lens, local_page_table, cu_q_lens, distribution, k=k
    )
    assert fused_widths == []
    assert baseline_calls == [131072]
    assert int(out_default[0, 0]) == 7

    # 2. Opt-in ON: activates fused_score_and_block_topk with 64K dynamic bounding.
    baseline_calls.clear()
    monkeypatch.setattr(envs, "TPU_GLM_DENSE_INDEXER_FUSED", True)
    out_fused_short = glm52_dense.glm52_dense_indexer_local(
        q, weights, cache_kv, seq_lens, local_page_table, cu_q_lens, distribution, k=k
    )
    assert baseline_calls == []
    assert fused_widths == [65536, 131072]
    assert int(out_fused_short[0, 0]) == 65536

    # Long active length (> 65536) takes the full-width branch.
    fused_widths.clear()
    long_seq_lens = jnp.array([100000] + [0] * 7, dtype=jnp.int32)
    out_fused_full = glm52_dense.glm52_dense_indexer_local(
        q,
        weights,
        cache_kv,
        long_seq_lens,
        local_page_table,
        cu_q_lens,
        distribution,
        k=k,
    )
    assert baseline_calls == []
    assert fused_widths == [65536, 131072]
    assert int(out_fused_full[0, 0]) == 131072

    # 3. Explicit selector="fused" works even when env flag is False.
    fused_widths.clear()
    monkeypatch.setattr(envs, "TPU_GLM_DENSE_INDEXER_FUSED", False)
    out_explicit = glm52_dense.glm52_dense_indexer_local(
        q,
        weights,
        cache_kv,
        seq_lens,
        local_page_table,
        cu_q_lens,
        distribution,
        k=k,
        selector="fused",
    )
    assert baseline_calls == []
    assert fused_widths == [65536, 131072]
    assert int(out_explicit[0, 0]) == 65536


def test_streaming_topk_config_covers_glm_prefill_widths():
    for width in (65536, 131072, 262144, 524288, 1048576):
        cfg = STREAMING_TOPK_CONFIG[(7, width, 2048)]
        assert cfg.loop_unroll == 4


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

    captured: dict[str, object] = {}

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
    monkeypatch.setattr(
        mla_attention_op,
        "glm52_dense_indexer",
        lambda *_a, **_kw: (
            calls.append("dense_v2_dcp1"),
            jnp.zeros((4, 8), jnp.int32),
        )[1],
    )
    monkeypatch.setattr(
        mla_attention_op,
        "glm52_dense_indexer_dcp",
        lambda *_a, **_kw: (
            calls.append("dense_v2_dcp2"),
            jnp.zeros((4, 8), jnp.int32),
        )[1],
    )
    monkeypatch.setattr(
        mla_attention_op,
        "streamindex_topk",
        lambda *_a, **_kw: (
            calls.append("fallback_dcp1"),
            jnp.zeros((4, 8), jnp.int32),
        )[1],
    )
    monkeypatch.setattr(
        mla_attention_op,
        "streamindex_topk_dcp",
        lambda *_a, **_kw: (
            calls.append("fallback_dcp2"),
            jnp.zeros((4, 8), jnp.int32),
        )[1],
    )

    dummy = SimpleNamespace(
        topk_tokens=8,
        kv_cache_mode="sal",
        pcp_size=1,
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

    # 1. glm_dense_v2=True + supported -> hits dense_v2 for both DCP1 and DCP2.
    monkeypatch.setattr(
        mla_attention_op, "supports_glm52_dense_indexer", lambda *_a, **_kw: True
    )
    mla_attention_op.VllmTPUSparseAttnIndexer._build_streamidx_op(
        dummy, glm52_prefill=True, glm_dense_v2=True
    )
    mla_attention_op.VllmTPUSparseAttnIndexer._build_streamidx_dcp_op(
        dummy, dcp_size=2, interleave_size=4, glm_dense_v2=True
    )
    fn_dcp1 = captured[
        "pallas::streamidx_topk_model_layers_0_self_attn_indexer_k_cache"
    ]
    fn_dcp2 = captured[
        "pallas::streamidx_topk_dcp_model_layers_0_self_attn_indexer_k_cache"
    ]
    fn_dcp1(*args)
    fn_dcp2(*args)
    assert calls == ["dense_v2_dcp1", "dense_v2_dcp2"]

    # 2. Unsupported shape -> falls back cleanly to streamindex_topk*.
    calls.clear()
    monkeypatch.setattr(
        mla_attention_op, "supports_glm52_dense_indexer", lambda *_a, **_kw: False
    )
    fn_dcp1(*args)
    fn_dcp2(*args)
    assert calls == ["fallback_dcp1", "fallback_dcp2"]

    # 3. glm_dense_v2=False (non-GLM or env=0) -> bypasses dense_v2 even if supported.
    calls.clear()
    monkeypatch.setattr(
        mla_attention_op, "supports_glm52_dense_indexer", lambda *_a, **_kw: True
    )
    mla_attention_op.VllmTPUSparseAttnIndexer._build_streamidx_op(
        dummy, glm52_prefill=False, glm_dense_v2=False
    )
    mla_attention_op.VllmTPUSparseAttnIndexer._build_streamidx_dcp_op(
        dummy, dcp_size=2, interleave_size=4, glm_dense_v2=False
    )
    captured["pallas::streamidx_topk_model_layers_0_self_attn_indexer_k_cache"](*args)
    captured["pallas::streamidx_topk_dcp_model_layers_0_self_attn_indexer_k_cache"](
        *args
    )
    assert calls == ["fallback_dcp1", "fallback_dcp2"]


# ---------------------------------------------------------------------------
# TPU v7x functional & parity tests
# ---------------------------------------------------------------------------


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
                local_window=49152,
                glm_dcp_block_selector=True,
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
def test_glm52_dcp1_active_length_1m_scaling_and_parity(monkeypatch):
    """Active-length dynamic bounding keeps 61K parity & speed at 1M max_model_len."""
    import time

    _require_v7_sparsecore()
    monkeypatch.setattr(envs, "TPU_GLM_DENSE_INDEXER_FUSED", True)
    T = 1024
    ctx_len = 61440
    num_pages = 1088
    cache = jnp.asarray(_build_sal_cache(num_pages, seed=409))
    rng = np.random.default_rng(410)
    q = jnp.asarray(
        rng.standard_normal((T, HEADS, HEAD_DIM), dtype=np.float32) * 0.5,
        dtype=jnp.float8_e4m3fn,
    )
    w = jnp.asarray(rng.uniform(0.5, 1.5, size=(T, HEADS)).astype(np.float32))
    sl = jnp.asarray([ctx_len] + [0] * 7, dtype=jnp.int32)
    cq = jnp.asarray([0, T] + [T] * 7, dtype=jnp.int32)
    dist = jnp.asarray([0, 0, 1], dtype=jnp.int32)
    n_pages = (ctx_len + PAGE_SIZE - 1) // PAGE_SIZE

    def make_pi(pages_per_seq):
        pt = np.zeros((8, pages_per_seq), dtype=np.int32)
        pt[0, :n_pages] = (np.arange(n_pages) + 1) % num_pages
        return jnp.asarray(pt.reshape(-1))

    pi_131k = make_pi(128)
    pi_1m = make_pi(1024)

    fn_131k = jax.jit(
        lambda q_, w_, sl_, pi_, cq_, d_: glm52_dense.glm52_dense_indexer(
            q_, w_, cache, sl_, pi_, cq_, d_, k=TOPK, scheduling_group_slot=2
        )
    )
    fn_1m = jax.jit(
        lambda q_, w_, sl_, pi_, cq_, d_: glm52_dense.glm52_dense_indexer(
            q_, w_, cache, sl_, pi_, cq_, d_, k=TOPK, scheduling_group_slot=3
        )
    )

    out_131k = np.asarray(fn_131k(q, w, sl, pi_131k, cq, dist).block_until_ready())
    out_1m = np.asarray(fn_1m(q, w, sl, pi_1m, cq, dist).block_until_ready())
    # Exact bit-for-bit parity between 131K and 1M max_model_len on 61K active ctx.
    np.testing.assert_array_equal(out_1m, out_131k)

    # Active-length scaling check: 1M max_model_len must NOT blow up 8x at 61K ctx.
    iters = 20
    t0 = time.perf_counter()
    for _ in range(iters):
        fn_131k(q, w, sl, pi_131k, cq, dist).block_until_ready()
    t_131k = (time.perf_counter() - t0) / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        fn_1m(q, w, sl, pi_1m, cq, dist).block_until_ready()
    t_1m = (time.perf_counter() - t0) / iters
    assert t_1m < t_131k * 1.5, (
        f"1M active-length regression: t_1m={t_1m * 1e3:.3f}ms vs "
        f"t_131k={t_131k * 1e3:.3f}ms"
    )
