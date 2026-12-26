# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed FP8 decode selection: ragged groups, padding rows, short batches."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.cache import (
    PAGE_ROWS,
    PackedFP8Layout,
    quantize_index_rows,
)
from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.candidates import (
    prepare_candidate_keys,
)
from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.dense_logits_v2 import (
    fp8_paged_mqa_logits,
)
from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.tuned import (
    PACKED_FP8_MQA_CONFIG,
    paged_mqa_key_tile,
)
from vllm_torchtpu.models.vllm.deepseek_v41.v2.index_candidates import (
    select_from_prepared_candidates,
    select_indices_and_blocks,
)

TOKENS, WIDTH, TOPK, PAGE = 288, 16384, 512, 256


def _pack(keys, layout):
    """Feature-major pages: field f of record r at row-word f * page_size + r."""
    values, scales, _ = quantize_index_rows(keys)
    bits = np.asarray(jax.lax.bitcast_convert_type(values, jnp.uint8))
    bits = bits.astype(np.uint32).reshape(-1, 32, 4)
    words = bits[..., 0] | bits[..., 1] << 8 | bits[..., 2] << 16 | bits[..., 3] << 24
    fields = np.concatenate(
        (words.view(np.int32), np.asarray(scales).view(np.int32)[:, None]), axis=1
    )
    size = layout.page_size
    records = np.arange(len(keys))
    words_at = (records // size * layout.page_stride * 128)[:, None]
    words_at = words_at + np.arange(PAGE_ROWS)[None, :] * size
    words_at = words_at + (records % size)[:, None]
    pool = np.zeros(layout.pages * layout.page_stride * 128, np.int32)
    pool[words_at] = fields
    return jnp.asarray(pool.reshape(-1, 128))


def _select(rng, counts, padding, short):
    """Request-major rows, then `padding` rows of request -1; returns inputs too."""
    requests = np.concatenate(
        (np.repeat(np.arange(len(counts)), counts), [-1] * padding)
    )
    low, high = (0, TOPK) if short else (TOPK + 1, WIDTH)
    lengths = np.where(requests >= 0, rng.integers(low, high + 1, TOKENS), 0)
    lengths = jnp.asarray(lengths, jnp.int32)
    layout = PackedFP8Layout(512, page_size=PAGE)
    keys = jax.random.normal(
        jax.random.key(3), (layout.pages * PAGE, 128), jnp.bfloat16
    )
    pool = _pack(keys, layout)
    table = rng.integers(0, layout.pages, (len(counts), WIDTH // PAGE)).astype(np.int32)
    q = jnp.asarray(rng.normal(size=(TOKENS, 32, 128)), jnp.float8_e4m3fn)
    weights = jnp.asarray(rng.uniform(0.01, 0.1, (TOKENS, 32)), jnp.float32)
    # As query_start_loc: trailing padding rows are uncounted.
    offsets = jnp.asarray(np.concatenate(([0], np.cumsum(counts))), jnp.int32)
    layout_args = (layout.pages, layout.page_stride, layout.page_offset, PAGE)
    select = jax.jit(
        lambda q, w, n: select_indices_and_blocks(
            q,
            (pool,),
            jnp.asarray(table),
            w,
            n,
            jnp.empty((TOKENS, 0), jnp.int32),
            jnp.asarray(requests),
            n.max().reshape(1),
            offsets,
            layout_args,
            TOPK,
            8,
            False,
            False,
            True,
            WIDTH,
        )[0]
    )
    selected = np.asarray(select(q, weights, lengths))
    return selected, (q, pool, weights, lengths, jnp.asarray(table), offsets, layout)


@pytest.mark.parametrize("short", [False, True], ids=["long", "short_batch"])
def test_ragged_requests_select_top_scores(short):
    """Requests that are not whole six-query groups, then padding rows."""
    if jax.default_backend() != "tpu" or pltpu.get_tpu_info().generation != 7:
        pytest.skip("Packed FP8 selection requires TPU v7")
    rng, padding = np.random.default_rng(11), 6
    counts = rng.integers(1, 10, 64)
    counts = counts[np.cumsum(counts) <= TOKENS - padding]
    counts[-1] += TOKENS - padding - counts.sum()
    selected, (q, pool, weights, lengths, table, offsets, layout) = _select(
        rng, counts, padding, short
    )
    real, lengths = int(counts.sum()), np.asarray(lengths)
    assert (selected[real:] == -1).all()
    if short:
        # Every visible key, as in the reference short-context bypass.
        for row in range(real):
            ids = np.sort(selected[row][selected[row] >= 0])
            np.testing.assert_array_equal(ids, np.arange(lengths[row]))
        return
    scores = np.asarray(
        fp8_paged_mqa_logits(
            q[:real],
            pool,
            weights[:real],
            jnp.asarray(lengths[:real]),
            table,
            query_start_loc=offsets,
            max_model_len=WIDTH,
            q_scale=jnp.ones_like(weights[:real]),
            query_size=6,
            cache_layout=layout,
        )
    )
    for row in range(real):
        ids = selected[row][selected[row] >= 0]
        assert np.unique(ids).size == ids.size == TOPK
        assert (ids < lengths[row]).all()
        # Split groups may round differently from the reference tiling.
        kth = np.sort(scores[row, : lengths[row]])[-TOPK]
        tolerance = 2e-2 * np.abs(scores[row, : lengths[row]]).max()
        assert scores[row, ids].min() >= kth - tolerance


@pytest.mark.parametrize(
    "requests,width,publish",
    [
        (48, 1 << 20, True),
        (32, 1 << 20, True),
        (48, 1 << 19, False),
        (64, 1 << 19, True),
        (48, 98816, True),
    ],
)
def test_decode_pipeline_with_serial_padding(requests, width, publish):
    """K5 decode tiles use block top-k for compressed and publishing layers."""
    if jax.default_backend() != "tpu" or pltpu.get_tpu_info().generation != 7:
        pytest.skip("C48 folded block selection requires TPU v7")
    queries, count, block = 6, 2048 if publish else 0, 8
    rows = requests * queries
    layout = PackedFP8Layout(1, page_size=PAGE)
    layout_args = (layout.pages, layout.page_stride, layout.page_offset, PAGE)
    pool = _pack(jnp.ones((PAGE, 128), jnp.bfloat16), layout)
    table = jnp.zeros((requests, width // PAGE), jnp.int32)
    q = jnp.ones((rows, 32, 128), jnp.float8_e4m3fn)
    weights = jnp.ones((rows, 32), jnp.float32)
    # Put the longest request in the last wave. The row-specific checks below
    # also exercise restoration of token IDs and published block IDs.
    lengths = jnp.tile(jnp.array([0, 1, 511, 512, 98304, 98305], jnp.int32), requests)
    lengths = lengths.at[-1].set(width - 1)
    request_ids = jnp.repeat(jnp.arange(requests, dtype=jnp.int32), queries)
    offsets = jnp.arange(requests + 1, dtype=jnp.int32) * queries
    candidate_ids = jnp.full((rows, count), -1, jnp.int32)
    select = jax.jit(
        partial(
            select_indices_and_blocks,
            layout_args=layout_args,
            topk=TOPK,
            block_size=block,
            candidate_write=publish,
            sparse_logits=False,
            unordered=True,
            score_width=width,
        )
    )
    args = (
        q,
        (pool,),
        table,
        weights,
        lengths,
        candidate_ids,
        request_ids,
        lengths.max().reshape(1),
        offsets,
    )
    lowered = select.lower(*args)
    assert 'kernel_name = "block_topk"' in lowered.as_text()
    selected, published = map(np.asarray, lowered.compile()(*args))
    for length, selected_row, published_row in zip(
        lengths.tolist(), selected, published
    ):
        valid = selected_row[selected_row >= 0]
        assert valid.size == np.unique(valid).size == min(TOPK, length)
        assert np.all(valid < length)
        if not publish:
            assert published_row.size == 0
            continue
        blocks = -(-length // block)
        winners = np.arange(min(count, blocks))
        if blocks > count:
            winners[-1] = blocks - 1
        np.testing.assert_array_equal(published_row[: winners.size], winners)
        assert np.all(published_row[winners.size :] == -1)


@pytest.mark.parametrize("width", [49416, 98832, 98816, 98304, 524288, 1048576])
@pytest.mark.parametrize("page_size", [128, 256])
def test_paged_mqa_key_tile_aligns_v7_fragment_groups(width, page_size):
    """TPU v7 key tiles stay 1024-aligned for dense_logits_v2 4-fragment groups."""
    if jax.default_backend() != "tpu" or pltpu.get_tpu_info().generation != 7:
        pytest.skip("Packed 4-fragment alignment check requires TPU v7")
    tile = paged_mqa_key_tile(width, page_size, PACKED_FP8_MQA_CONFIG.key_tile)
    assert tile % (4 * pltpu.get_tpu_info().mxu_column_size) == 0
    assert tile % page_size == 0


@pytest.mark.parametrize("width", [49416, 524288])
def test_short_context_prefill_bypass_and_candidate_skip(width):
    """Short prefill batches (T >= 512, batch_max <= topk) skip scoring and gather."""
    if jax.default_backend() != "tpu" or pltpu.get_tpu_info().generation != 7:
        pytest.skip("Packed FP8 selection requires TPU v7")
    tokens, page_size, count, block = 512, 256, 2048, 8
    layout = PackedFP8Layout(8, page_size=page_size)
    layout_args = (layout.pages, layout.page_stride, layout.page_offset, page_size)
    pool = _pack(jnp.ones((layout.pages * page_size, 128), jnp.bfloat16), layout)
    table = jnp.zeros((8, -(-width // page_size)), jnp.int32)
    q = jnp.ones((tokens, 32, 128), jnp.float8_e4m3fn)
    weights = jnp.ones((tokens, 32), jnp.float32)
    # 7 active requests (448 rows, 64 rows each) + 64 trailing padding rows (-1)
    requests = jnp.concatenate(
        (jnp.repeat(jnp.arange(7, dtype=jnp.int32), 64), jnp.full((64,), -1, jnp.int32))
    )
    row_lens = np.tile(np.arange(1, 65, dtype=np.int32), 7)
    lengths = jnp.asarray(np.concatenate((row_lens, np.zeros(64, dtype=np.int32))))
    offsets = jnp.array([0, 64, 128, 192, 256, 320, 384, 448, 448], dtype=jnp.int32)
    empty_cands = jnp.empty((tokens, 0), jnp.int32)

    select_fn = jax.jit(
        lambda: select_indices_and_blocks(
            q,
            (pool,),
            table,
            weights,
            lengths,
            empty_cands,
            requests,
            lengths.max().reshape(1),
            offsets,
            layout_args,
            TOPK,
            block,
            False,
            False,
            True,
            width,
        )[0]
    )
    lowered_text = select_fn.lower().as_text()
    # Flat dispatch: 1 stablehlo.case on both 98K (cond) and 1M (3-way switch).
    assert lowered_text.count("stablehlo.case") == 1
    selected_np = np.asarray(select_fn())
    assert (selected_np[448:] == -1).all()
    for row in (0, 1, 63, 64, 447):
        length = int(row_lens[row])
        np.testing.assert_array_equal(selected_np[row, :length], np.arange(length))
        assert (selected_np[row, length:] == -1).all()

    # Candidate gather skip sets SparseCore live/active_steps to 0 while
    # preserving valid_queries for select_from_prepared_candidates.
    pub_cands = jnp.full((tokens, count), -1, jnp.int32)
    gathered = jax.jit(
        lambda: prepare_candidate_keys(
            (pool,),
            table,
            pub_cands,
            requests,
            layout_args,
            block,
            width,
            skip=jnp.bool_(True),
        )
    )()
    sel_prep = np.asarray(
        jax.jit(
            lambda: select_from_prepared_candidates(
                q, weights, lengths, gathered, TOPK, block, True, width
            )
        )()
    )
    np.testing.assert_array_equal(sel_prep, selected_np)


def test_publish_prefill_uses_block_topk_without_conditional_barrier():
    """Publishing layers (L20) use block_topk on prefill without kConditional."""
    if jax.default_backend() != "tpu" or pltpu.get_tpu_info().generation != 7:
        pytest.skip("Packed FP8 selection requires TPU v7")
    tokens, width, page_size, count, block = 512, 524288, 256, 2048, 8
    num_pages = 32
    layout = PackedFP8Layout(num_pages, page_size=page_size)
    layout_args = (layout.pages, layout.page_stride, layout.page_offset, page_size)
    keys = jax.random.normal(
        jax.random.key(11), (num_pages * page_size, 128), jnp.bfloat16
    )
    pool = _pack(keys, layout)
    # Req 0 (256 rows): short prefill (<= TOPK); Req 1 (192 rows): long (2048);
    # trailing 64 rows: padding (-1).
    table = jnp.zeros((2, -(-width // page_size)), jnp.int32)
    table = table.at[1, :16].set(jnp.arange(16, dtype=jnp.int32))
    q = jnp.ones((tokens, 32, 128), jnp.float8_e4m3fn)
    weights = jnp.ones((tokens, 32), jnp.float32)
    requests = jnp.concatenate(
        (
            jnp.zeros((256,), jnp.int32),
            jnp.ones((192,), jnp.int32),
            jnp.full((64,), -1, jnp.int32),
        )
    )
    lengths = jnp.concatenate(
        (
            jnp.arange(1, 257, dtype=jnp.int32),
            jnp.full((192,), 2048, dtype=jnp.int32),
            jnp.zeros((64,), jnp.int32),
        )
    )
    offsets = jnp.array([0, 256, 448], dtype=jnp.int32)
    cands = jnp.full((tokens, count), -1, jnp.int32)

    fn = jax.jit(
        lambda: select_indices_and_blocks(
            q,
            (pool,),
            table,
            weights,
            lengths,
            cands,
            requests,
            lengths.max().reshape(1),
            offsets,
            layout_args,
            TOPK,
            block,
            True,
            False,
            True,
            width,
        )
    )
    lowered_text = fn.lower().as_text()
    assert 'kernel_name = "block_topk"' in lowered_text
    assert lowered_text.count("stablehlo.case") == 0
    selected, published = map(np.asarray, fn())
    # Verify short rows (exact ascending), long rows (valid unique top-k), padding (-1).
    for row in (0, 7, 255):
        length = row + 1
        np.testing.assert_array_equal(selected[row, :length], np.arange(length))
        assert (selected[row, length:] == -1).all()
        nblk = (length + block - 1) // block
        np.testing.assert_array_equal(published[row, :nblk], np.arange(nblk))
        assert (published[row, nblk:] == -1).all()
    for row in (256, 447):
        valid = selected[row][selected[row] >= 0]
        assert valid.size == np.unique(valid).size == TOPK
        assert (valid < 2048).all()
        pvalid = published[row][published[row] >= 0]
        assert pvalid.size == 256 and pvalid[-1] == 255
    assert (selected[448:] == -1).all()
    assert (published[448:] == -1).all()


@pytest.mark.parametrize(
    "tokens,score_width,max_len",
    [
        (2048, 49416, 4096),
        (2048, 524288, 4096),
        (192, 49416, 8192),
        (192, 524288, 8192),
    ],
)
def test_prefill_and_decode_dispatch_and_reference_parity(tokens, score_width, max_len):
    """Decode emits 0 kConditional barriers; prefill uses 1 flat dispatch."""
    if jax.default_backend() != "tpu" or pltpu.get_tpu_info().generation != 7:
        pytest.skip("TPU v7 selection check requires TPU v7")
    rng = np.random.default_rng(23)
    page_size = 128
    num_pages = 128
    layout = PackedFP8Layout(num_pages, page_size=page_size)
    layout_args = (layout.pages, layout.page_stride, layout.page_offset, page_size)
    keys = jax.random.normal(
        jax.random.key(5), (num_pages * page_size, 128), jnp.bfloat16
    )
    pool = _pack(keys, layout)
    if tokens == 2048:
        num_reqs = 1
        requests = jnp.zeros((tokens,), jnp.int32)
        lengths = jnp.arange(max_len - tokens + 1, max_len + 1, dtype=jnp.int32)
        offsets = jnp.array([0, tokens], dtype=jnp.int32)
    else:
        num_reqs = tokens // 6
        requests = jnp.repeat(jnp.arange(num_reqs, dtype=jnp.int32), 6)
        bases = rng.integers(TOPK + 1, max_len - 6, size=num_reqs)
        lengths = jnp.asarray(
            np.concatenate([b + np.arange(6, dtype=np.int32) for b in bases])
        )
        offsets = jnp.arange(num_reqs + 1, dtype=jnp.int32) * 6
    pages_per_req = -(-score_width // page_size)
    table = jnp.asarray(
        rng.integers(0, num_pages, (num_reqs, pages_per_req), dtype=np.int32)
    )
    q = jnp.asarray(rng.normal(size=(tokens, 32, 128)), jnp.float8_e4m3fn)
    weights = jnp.asarray(rng.uniform(0.01, 0.1, (tokens, 32)), jnp.float32)

    select_fn = jax.jit(
        lambda: select_indices_and_blocks(
            q,
            (pool,),
            table,
            weights,
            lengths,
            jnp.empty((tokens, 0), jnp.int32),
            requests,
            lengths.max().reshape(1),
            offsets,
            layout_args,
            TOPK,
            8,
            False,
            False,
            True,
            score_width,
        )[0]
    )
    lowered_text = select_fn.lower().as_text()
    assert "fp8_paged_mqa_logits_dense_v2" in lowered_text
    if tokens == 192:
        assert lowered_text.count("stablehlo.case") == 0
    else:
        assert lowered_text.count("stablehlo.case") == 1
    assert 'kernel_name = "block_topk"' in lowered_text
    assert 'kernel_name = "streaming_topk"' not in lowered_text
    selected = np.asarray(select_fn())

    ref_width = max_len
    ref_table = table[:, : -(-ref_width // page_size)]
    scores = np.asarray(
        fp8_paged_mqa_logits(
            q,
            pool,
            weights,
            lengths,
            ref_table,
            query_start_loc=offsets,
            max_model_len=ref_width,
            q_scale=jnp.ones_like(weights),
            query_size=6,
            cache_layout=layout,
        )
    )
    # Sample rows across the batch to verify exact top-k quality.
    sample_rows = np.linspace(0, tokens - 1, min(tokens, 32), dtype=int)
    lengths_np = np.asarray(lengths)
    for row in sample_rows:
        ids = selected[row][selected[row] >= 0]
        assert np.unique(ids).size == ids.size == TOPK
        assert (ids < lengths_np[row]).all()
        kth = np.sort(scores[row, : lengths_np[row]])[-TOPK]
        tolerance = 2e-2 * np.abs(scores[row, : lengths_np[row]]).max()
        assert scores[row, ids].min() >= kth - tolerance


@pytest.mark.parametrize("tokens,actual_len", [(192, (1 << 20) - 1), (512, 800_000)])
def test_wide_dense_non_publishing_block_topk(tokens, actual_len):
    """1M non-publishing decode & prefill-chunked paths route through block_topk."""
    if jax.default_backend() != "tpu" or pltpu.get_tpu_info().generation != 7:
        pytest.skip("Wide v7 block_topk route check requires TPU v7")
    score_width, k, page_size = 1 << 20, 2048, 256
    layout = PackedFP8Layout(2, page_size=page_size)
    layout_args = (layout.pages, layout.page_stride, layout.page_offset, page_size)
    # Page 0: zeros (score 0); Page 1: ones (strictly positive score).
    keys = jnp.concatenate(
        (
            jnp.zeros((page_size, 128), jnp.bfloat16),
            jnp.ones((page_size, 128), jnp.bfloat16),
        )
    )
    pool = _pack(keys, layout)
    is_decode = tokens == 192
    num_reqs = tokens // 6 if is_decode else 1
    requests = (
        jnp.repeat(jnp.arange(num_reqs, dtype=jnp.int32), 6)
        if is_decode
        else jnp.zeros((tokens,), jnp.int32)
    )
    offsets = (
        jnp.arange(num_reqs + 1, dtype=jnp.int32) * 6
        if is_decode
        else jnp.array([0, tokens], dtype=jnp.int32)
    )
    lengths = (
        jnp.full((tokens,), actual_len, dtype=jnp.int32)
        if is_decode
        else jnp.arange(actual_len - tokens + 1, actual_len + 1, dtype=jnp.int32)
    )
    # Plant exactly k / page_size = 8 positive pages past 65,536 (wide branch).
    last_pg = int(lengths.min()) // page_size - 1
    hot = np.array(
        [1, 17, 260, 300, last_pg - 3, last_pg - 2, last_pg - 1, last_pg], np.int32
    )
    table = np.zeros((num_reqs, score_width // page_size), dtype=np.int32)
    table[:, hot] = 1
    q = jnp.ones((tokens, 32, 128), jnp.float8_e4m3fn)
    weights = jnp.ones((tokens, 32), jnp.float32)

    fn = jax.jit(
        lambda: select_indices_and_blocks(
            q,
            (pool,),
            jnp.asarray(table),
            weights,
            lengths,
            jnp.empty((tokens, 0), jnp.int32),
            requests,
            lengths.max().reshape(1),
            offsets,
            layout_args,
            k,
            8,
            False,
            False,
            True,
            score_width,
        )[0]
    )
    lowered_text = fn.lower().as_text()
    assert 'kernel_name = "block_topk"' in lowered_text
    assert 'kernel_name = "streaming_topk"' not in lowered_text
    selected = np.asarray(fn())
    expected = (
        hot[:, None] * page_size + np.arange(page_size, dtype=np.int32)
    ).reshape(-1)
    for row in (0, tokens // 2, tokens - 1):
        np.testing.assert_array_equal(np.sort(selected[row]), expected)


@pytest.mark.cpu_test
def test_color_input_hbm_emits_tpu_coloring_hint():
    """HBM coloring hint lowers cleanly to a TPU7x xla_coloring_hint custom call."""
    from jax import export
    from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

    from vllm_torchtpu.models.vllm.deepseek_v41.v2.sparse_mqa_indexer import (
        _color_input_hbm,
    )

    mesh = AbstractMesh(
        (1,),
        ("x",),
        axis_types=(jax.sharding.AxisType.Auto,),
        abstract_device=AbstractDevice("TPU7x", 2, "tpu"),
    )
    with use_abstract_mesh(mesh):
        exported = export.export(
            jax.jit(
                lambda x, w: jnp.matmul(
                    x, _color_input_hbm(w).T, preferred_element_type=jnp.float32
                )
            ),
            platforms=("tpu",),
        )(
            jax.ShapeDtypeStruct((2048, 5120), jnp.bfloat16),
            jax.ShapeDtypeStruct((32, 5120), jnp.bfloat16),
        )
    mlir = exported.mlir_module()
    assert 'xla_coloring_hint = "true"' in mlir
    assert "tpu_custom_call" in mlir
    assert "stablehlo.dot_general" in mlir


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "rows,h_space,w_space,expected",
    [
        (2048, -1, -1, []),
        (2048, 0, -1, ["x_hbm"]),
        (2048, 1, -1, ["x_vmem"]),
        (2048, -1, 0, ["w_hbm"]),
        (2048, -1, 1, ["w_vmem"]),
        (2048, 0, 1, ["x_hbm", "w_vmem"]),
        (128, 0, 1, []),
        (288, 0, 1, []),
    ],
)
def test_pin_router_inputs_hints_each_input_only_for_prefill(
    monkeypatch, rows, h_space, w_space, expected
):
    """Each input gets the hint its own space asks for; decode gets none."""
    from jax import export
    from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

    from vllm_torchtpu.models.vllm.deepseek_v41.v2 import sparse_mqa_indexer as smi

    hinted = []
    for space in ("hbm", "vmem"):
        real = getattr(smi, f"_color_input_{space}")

        def spy(a, real=real, space=space):
            hinted.append(("w_" if a.shape[0] == 384 else "x_") + space)
            return real(a)

        monkeypatch.setattr(smi, f"_color_input_{space}", spy)

    mesh = AbstractMesh(
        (1,),
        ("x",),
        axis_types=(jax.sharding.AxisType.Auto,),
        abstract_device=AbstractDevice("TPU7x", 2, "tpu"),
    )
    with use_abstract_mesh(mesh):
        exported = export.export(
            jax.jit(lambda x, w: smi._pin_router_inputs(x, w, h_space, w_space, 2048)),
            platforms=("tpu",),
        )(
            jax.ShapeDtypeStruct((rows, 5120), jnp.bfloat16),
            jax.ShapeDtypeStruct((384, 5120), jnp.bfloat16),
        )
    assert hinted == expected
    mlir = exported.mlir_module()
    assert mlir.count('xla_coloring_hint = "true"') == len(expected)


@pytest.mark.skipif("jax.default_backend() != 'tpu'", reason="TPU coloring hint")
@pytest.mark.parametrize("h_space,w_space", [(0, 1), (1, 0), (1, 1), (-1, -1)])
def test_pin_router_inputs_is_bit_identical_on_tpu(h_space, w_space):
    """_pin_router_inputs preserves bits when consumed by downstream ops on TPU."""
    from vllm_torchtpu.models.vllm.deepseek_v41.v2.sparse_mqa_indexer import (
        _pin_router_inputs,
    )

    rng = np.random.default_rng(11)
    # Positive finite bf16 values so adding a runtime-traced +0.0 preserves
    # every bit while giving XLA a real downstream consumer to strip the
    # xla_coloring_hint custom call (hints are consumer-side, not root outputs).
    x = jnp.abs(jnp.asarray(rng.normal(size=(2048, 512)), jnp.bfloat16))
    w = jnp.abs(jnp.asarray(rng.normal(size=(384, 512)), jnp.bfloat16))
    zero = jnp.zeros((1, 1), jnp.bfloat16)

    def run(a, b, z):
        a_pin, b_pin = _pin_router_inputs(a, b, h_space, w_space, 2048)
        return (
            a_pin + z,
            b_pin + z,
            jnp.matmul(a_pin, b_pin.T, preferred_element_type=jnp.float32),
        )

    x_out, w_out, logits_out = jax.jit(run)(x, w, zero)
    logits_ref = jax.jit(
        lambda a, b: jnp.matmul(a, b.T, preferred_element_type=jnp.float32)
    )(x, w)
    np.testing.assert_array_equal(
        np.asarray(x_out).view(np.uint16), np.asarray(x).view(np.uint16)
    )
    np.testing.assert_array_equal(
        np.asarray(w_out).view(np.uint16), np.asarray(w).view(np.uint16)
    )
    np.testing.assert_allclose(
        np.asarray(logits_out), np.asarray(logits_ref), rtol=1e-2, atol=1e-2
    )
