# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the self-contained DeepSeek-V4.1 fused persistent TC+SC indexer."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.deepseek_v41.index_selection import fused_score_topk
from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.cache import (
    PAGE_ROWS,
    PackedFP8Layout,
    quantize_index_rows,
)
from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.dense_logits_v2 import (
    fp8_paged_mqa_logits,
)


def _require_tpu_v7():
    if jax.default_backend() != "tpu" or pltpu.get_tpu_info().generation != 7:
        pytest.skip("Fused TC+SC indexer requires TPU v7")


def _pack(keys, layout):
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


def _block_maxima(scores, block):
    blocks = scores.reshape(scores.shape[0], -1, block)
    maxima = blocks.max(-1)
    positive_zero = ((blocks == 0) & ~np.signbit(blocks)).any(-1)
    maxima[(maxima == 0) & positive_zero] = np.float32(0.0)
    return maxima


def _expected_topk(values, count):
    ids = np.flatnonzero(values > -np.inf)
    ranked = np.lexsort((ids, np.signbit(values[ids]), -values[ids]))
    result = np.full(count, -1, np.int32)
    winners = ids[ranked[:count]]
    result[: len(winners)] = np.sort(winners)
    return result


def test_ring_geometry_bounds_hbm_footprint():
    """Ring geometry stays unwrapped when <=512 MiB and caps to 3 waves on 1M."""
    # 288 rows * 16384 <= 128M elements -> no wrap.
    assert fused_score_topk._ring_geometry(288, 16384, 2, 16) == (32, 288, False)
    # 288 rows * 100352 <= 128M elements -> no wrap.
    assert fused_score_topk._ring_geometry(288, 100352, 2, 16) == (32, 288, False)
    # 288 rows * 1053696 > 128M elements -> wrap capped at 96 rows (3 waves * 32).
    assert fused_score_topk._ring_geometry(288, 1053696, 2, 16) == (32, 96, True)
    # 288 rows * 526336 > 128M elements -> wrap at 224 rows (7 waves * 32).
    assert fused_score_topk._ring_geometry(288, 526336, 2, 16) == (32, 224, True)
    # 2048 rows * 524288 > 128M elements -> wrap capped at 256 rows (8 waves * 32).
    assert fused_score_topk._ring_geometry(2048, 524288, 2, 16) == (32, 256, True)
    # 2048 rows * 131072 > 128M elements -> wrap capped at 256 rows (8 waves * 32).
    assert fused_score_topk._ring_geometry(2048, 131072, 2, 16) == (32, 256, True)
    # Excessively wide rows that cannot fit 2 waves return unsupported (0, 0, False).
    assert fused_score_topk._ring_geometry(288, 1 << 22, 2, 16) == (0, 0, False)


def test_default_blocks_reserves_extra_block():
    assert fused_score_topk._default_blocks(512, 16) == 528
    assert fused_score_topk._default_blocks(2048, 16) == 2064


@pytest.mark.parametrize(
    "requests,queries,width,topk,publish",
    [
        (16, 6, 16384, 512, 2048),
        (16, 6, 98816, 512, 2048),
        (16, 6, 524288, 512, 2048),
        (24, 6, 1048576, 512, 2048),
        (16, 6, 1048576, 2048, 2048),
        (16, 6, 524288, 512, 0),
    ],
)
def test_fused_score_and_block_topk_matches_reference(
    requests, queries, width, topk, publish
):
    """Fused persistent TC+SC matches pure dense_logits_v2 + exact reference top-k."""
    _require_tpu_v7()
    rng = np.random.default_rng(17)
    rows = requests * queries
    page_size = 256
    pool_pages = 32
    layout = PackedFP8Layout(pool_pages, page_size=page_size)
    keys = jnp.asarray(
        rng.normal(scale=0.5, size=(pool_pages * page_size, 128)).astype(np.float32),
        jnp.bfloat16,
    )
    pool = _pack(keys, layout)
    pages_per_req = (width + page_size - 1) // page_size
    table = rng.integers(0, pool_pages, size=(requests, pages_per_req), dtype=np.int32)
    # Include an invalid page hole on request 1 to test sanitization & -inf masking.
    table[1, 3] = -1
    q = jnp.asarray(
        rng.normal(scale=0.5, size=(rows, 32, 128)).astype(np.float32),
        jnp.float8_e4m3fn,
    )
    weights = jnp.asarray(rng.uniform(0.01, 0.1, (rows, 32)).astype(np.float32))
    # Mix short rows (0, 1, topk), medium, and long rows up to full width.
    lengths = rng.integers(topk + 1, min(width, 131072) + 1, size=(rows,)).astype(
        np.int32
    )
    lengths[:5] = [0, 1, topk - 1, topk, topk + 1]
    lengths[-1] = min(width, 131072)
    offsets = jnp.asarray(np.arange(requests + 1, dtype=np.int32) * queries)

    res = fused_score_topk.fused_score_and_block_topk(
        q,
        (pool,),
        jnp.asarray(table),
        weights,
        jnp.asarray(lengths),
        offsets,
        layout=layout,
        topk=topk,
        width=width,
        query_size=queries,
        maxima_block=8,
        publish=publish,
        skip_short_rows=True,
    )
    selected, published = map(np.asarray, res) if publish else (np.asarray(res), None)

    # Compare against pure fp8_paged_mqa_logits on a subset of rows (holes & shorts).
    max_len = int(lengths.max())
    ref_scores = np.asarray(
        fp8_paged_mqa_logits(
            q,
            pool,
            weights,
            jnp.asarray(lengths),
            jnp.asarray(table),
            query_start_loc=offsets,
            max_model_len=max_len,
            query_size=queries,
            cache_layout=layout,
            visible_only=False,
        )
    )
    check_rows = sorted(set([0, 1, 2, 3, 4, queries, queries + 1, rows // 2, rows - 1]))
    for r in check_rows:
        length = int(lengths[r])
        if length <= topk:
            exp_sel = np.full(topk, -1, np.int32)
            exp_sel[:length] = np.arange(length, dtype=np.int32)
            np.testing.assert_array_equal(selected[r], exp_sel)
            if published is not None:
                nblk = (length + 7) // 8
                exp_pub = np.full(publish, -1, np.int32)
                exp_pub[:nblk] = np.arange(nblk, dtype=np.int32)
                np.testing.assert_array_equal(published[r], exp_pub)
        else:
            np.testing.assert_array_equal(
                selected[r], _expected_topk(ref_scores[r, :length], topk)
            )
            if published is not None:
                nblk = (length + 7) // 8
                padded_len = nblk * 8
                row_pad = np.pad(
                    ref_scores[r, :length],
                    (0, padded_len - length),
                    constant_values=-np.inf,
                )
                bm = _block_maxima(row_pad[None, :], 8)[0]
                bm[-1] = np.inf
                np.testing.assert_array_equal(published[r], _expected_topk(bm, publish))


def test_fused_small_publish_and_trailing_padding_offsets():
    """Verify skip_short consistency for small publish and padded trailing offsets."""
    _require_tpu_v7()
    rng = np.random.default_rng(29)
    requests, queries, width, topk, publish = 8, 6, 32768, 2048, 128
    rows = requests * queries
    page_size, pool_pages = 256, 32
    layout = PackedFP8Layout(pool_pages, page_size=page_size)
    keys = jnp.asarray(
        rng.normal(scale=0.5, size=(pool_pages * page_size, 128)).astype(np.float32),
        jnp.bfloat16,
    )
    pool = _pack(keys, layout)
    table = rng.integers(
        0, pool_pages, size=(requests, width // page_size), dtype=np.int32
    )
    q = jnp.asarray(
        rng.normal(scale=0.5, size=(rows, 32, 128)).astype(np.float32),
        jnp.float8_e4m3fn,
    )
    weights = jnp.asarray(rng.uniform(0.01, 0.1, (rows, 32)).astype(np.float32))
    lengths = np.full((rows,), 4096, dtype=np.int32)
    # Short row with > publish blocks (2000 tokens -> 250 blocks > 128 published).
    lengths[0] = 2000
    # Trailing padded rows whose query_start_loc[-1] < rows.
    lengths[-2:] = 0
    offsets = np.arange(requests + 1, dtype=np.int32) * queries
    offsets[-1] = rows - 2

    sel, pub = fused_score_topk.fused_score_and_block_topk(
        q,
        (pool,),
        jnp.asarray(table),
        weights,
        jnp.asarray(lengths),
        jnp.asarray(offsets),
        layout=layout,
        topk=topk,
        width=width,
        query_size=queries,
        maxima_block=8,
        publish=publish,
        skip_short_rows=True,
    )
    sel, pub = np.asarray(sel), np.asarray(pub)
    ref_offsets = jnp.asarray(np.append(offsets[:-1], rows))
    ref_scores = np.asarray(
        fp8_paged_mqa_logits(
            q,
            pool,
            weights,
            jnp.asarray(lengths),
            jnp.asarray(table),
            query_start_loc=ref_offsets,
            max_model_len=4096,
            query_size=queries,
            cache_layout=layout,
            visible_only=False,
        )
    )
    # Row 0 has 2000 tokens <= topk but 250 blocks > 128 publish: must rank top-128.
    exp_sel0 = np.full(topk, -1, np.int32)
    exp_sel0[:2000] = np.arange(2000, dtype=np.int32)
    np.testing.assert_array_equal(sel[0], exp_sel0)
    bm0 = _block_maxima(ref_scores[0:1, :2000], 8)[0]
    bm0[-1] = np.inf
    np.testing.assert_array_equal(pub[0], _expected_topk(bm0, publish))
    # Trailing padded rows must emit all -1 without hanging.
    np.testing.assert_array_equal(sel[-1], np.full(topk, -1, np.int32))
    np.testing.assert_array_equal(pub[-1], np.full(publish, -1, np.int32))


def test_fused_lax_scan_resets_handshake_buffers():
    """Verify fused_score_and_block_topk inside lax.scan re-zeros ready/ack per step."""
    _require_tpu_v7()
    rng = np.random.default_rng(31)
    requests, queries, width, topk = 24, 6, 1048576, 512
    rows = requests * queries
    page_size, pool_pages = 256, 32
    layout = PackedFP8Layout(pool_pages, page_size=page_size)
    keys = jnp.asarray(
        rng.normal(scale=0.5, size=(pool_pages * page_size, 128)).astype(np.float32),
        jnp.bfloat16,
    )
    pool = _pack(keys, layout)
    table = jnp.asarray(
        rng.integers(0, pool_pages, size=(requests, width // page_size), dtype=np.int32)
    )
    qs = jnp.asarray(
        rng.normal(scale=0.5, size=(3, rows, 32, 128)).astype(np.float32),
        jnp.float8_e4m3fn,
    )
    weights = jnp.asarray(rng.uniform(0.01, 0.1, (rows, 32)).astype(np.float32))
    lengths = jnp.asarray(rng.integers(2048, 65536, size=(rows,), dtype=np.int32))
    offsets = jnp.asarray(np.arange(requests + 1, dtype=np.int32) * queries)

    @jax.jit
    def run_scan(qs_in):
        def body(_, q_i):
            sel, pub = fused_score_topk.fused_score_and_block_topk(
                q_i,
                (pool,),
                table,
                weights,
                lengths,
                offsets,
                layout=layout,
                topk=topk,
                width=width,
                query_size=queries,
                maxima_block=8,
                publish=2048,
            )
            return None, (sel, pub)

        _, outs = jax.lax.scan(body, None, qs_in)
        return outs

    scan_sel, scan_pub = map(np.asarray, run_scan(qs))
    for layer in range(3):
        ref_sel, ref_pub = fused_score_topk.fused_score_and_block_topk(
            qs[layer],
            (pool,),
            table,
            weights,
            lengths,
            offsets,
            layout=layout,
            topk=topk,
            width=width,
            query_size=queries,
            maxima_block=8,
            publish=2048,
        )
        np.testing.assert_array_equal(scan_sel[layer], np.asarray(ref_sel))
        np.testing.assert_array_equal(scan_pub[layer], np.asarray(ref_pub))


def test_fused_prefill_direct_q8_matches_reference():
    """Prefill (query_size=8 direct tile, multi-tile requests, causal lengths)."""
    _require_tpu_v7()
    rng = np.random.default_rng(43)
    requests, rows, width, topk, publish = 2, 512, 98816, 512, 2048
    page_size, pool_pages = 256, 32
    layout = PackedFP8Layout(pool_pages, page_size=page_size)
    keys = jnp.asarray(
        rng.normal(scale=0.5, size=(pool_pages * page_size, 128)).astype(np.float32),
        jnp.bfloat16,
    )
    pool = _pack(keys, layout)
    table = rng.integers(
        0,
        pool_pages,
        size=(requests, (width + page_size - 1) // page_size),
        dtype=np.int32,
    )
    table[1, 5] = -1
    q = jnp.asarray(
        rng.normal(scale=0.5, size=(rows, 32, 128)).astype(np.float32),
        jnp.float8_e4m3fn,
    )
    weights = jnp.asarray(rng.uniform(0.01, 0.1, (rows, 32)).astype(np.float32))
    # Req 0: fresh causal prefill (1..256); Req 1: extend prefill (32K..32K+256).
    lengths = np.concatenate(
        (
            np.arange(1, 257, dtype=np.int32),
            np.arange(32768, 32768 + 256, dtype=np.int32),
        )
    )
    offsets = jnp.array([0, 256, 512], dtype=jnp.int32)

    sel, pub = map(
        np.asarray,
        fused_score_topk.fused_score_and_block_topk(
            q,
            (pool,),
            jnp.asarray(table),
            weights,
            jnp.asarray(lengths),
            offsets,
            layout=layout,
            topk=topk,
            width=width,
            query_size=8,
            maxima_block=8,
            publish=publish,
            skip_short_rows=True,
        ),
    )
    max_len = int(lengths.max())
    ref_scores = np.asarray(
        fp8_paged_mqa_logits(
            q,
            pool,
            weights,
            jnp.asarray(lengths),
            jnp.asarray(table),
            query_start_loc=offsets,
            max_model_len=max_len,
            query_size=8,
            cache_layout=layout,
            visible_only=False,
        )
    )
    for r in (0, 7, 255, 256, 263, 384, 511):
        length = int(lengths[r])
        if length <= topk:
            exp_sel = np.full(topk, -1, np.int32)
            exp_sel[:length] = np.arange(length, dtype=np.int32)
            np.testing.assert_array_equal(sel[r], exp_sel)
            nblk = (length + 7) // 8
            exp_pub = np.full(publish, -1, np.int32)
            exp_pub[:nblk] = np.arange(nblk, dtype=np.int32)
            np.testing.assert_array_equal(pub[r], exp_pub)
        else:
            np.testing.assert_array_equal(
                sel[r], _expected_topk(ref_scores[r, :length], topk)
            )
            nblk = (length + 7) // 8
            row_pad = np.pad(
                ref_scores[r, :length],
                (0, nblk * 8 - length),
                constant_values=-np.inf,
            )
            bm = _block_maxima(row_pad[None, :], 8)[0]
            bm[-1] = np.inf
            np.testing.assert_array_equal(pub[r], _expected_topk(bm, publish))


def test_scorer_init_copies_use_separate_semaphores(monkeypatch):
    """Copies in flight together at scorer start must not share a DMA semaphore.

    DMA semaphores count bytes, so a wait on a shared one can return on the bytes
    of another copy. The wrong top-k this caused is too rare to test for directly.
    """
    _require_tpu_v7()
    make_copy = fused_score_topk._dma
    scorer = fused_score_topk._FusedDenseKernel
    run_scorer = scorer.run
    in_flight, waited, init_semaphores = [], [False], []

    class RecordedCopy:
        def __init__(self, src, dst, sem):
            self.copy, self.sem = make_copy(src, dst, sem), sem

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
    requests, queries, width = 16, 6, 16384
    rows, layout = requests * queries, PackedFP8Layout(32, page_size=256)

    def select(q, pool, table, weights, lengths, offsets):
        return fused_score_topk.fused_score_and_block_topk(
            q,
            (pool,),
            table,
            weights,
            lengths,
            offsets,
            layout=layout,
            topk=512,
            width=width,
            query_size=queries,
            maxima_block=8,
            publish=2048,
        )

    # Tracing the kernels is enough; nothing runs on the device.
    jax.eval_shape(
        select,
        jax.ShapeDtypeStruct((rows, 32, 128), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((layout.pages * layout.page_stride, 128), jnp.int32),
        jax.ShapeDtypeStruct((requests, width // 256), jnp.int32),
        jax.ShapeDtypeStruct((rows, 32), jnp.float32),
        jax.ShapeDtypeStruct((rows,), jnp.int32),
        jax.ShapeDtypeStruct((requests + 1,), jnp.int32),
    )
    assert init_semaphores
    # The same semaphore object used by two of these copies is the bug.
    for i, sem in enumerate(init_semaphores):
        assert all(sem is not other for other in init_semaphores[:i])
