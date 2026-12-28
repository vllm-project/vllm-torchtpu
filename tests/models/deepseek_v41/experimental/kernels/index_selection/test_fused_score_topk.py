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
"""Tests for the self-contained DeepSeek-V4.1 fused persistent TC+SC indexer."""

import re
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.deepseek_v41.experimental.kernels.index_selection import (
    fused_score_topk,
)
from vllm_torchtpu.models.deepseek_v41.experimental.kernels.index_selection.fp8 import (
    dense_logits_v2,
)
from vllm_torchtpu.models.deepseek_v41.experimental.kernels.index_selection.fp8.cache import (  # noqa: E501
    PackedFP8Layout,
)

from .fp8_test_utils import pack_fp8_keys

fp8_paged_mqa_logits = dense_logits_v2.fp8_paged_mqa_logits


def _require_tpu_v7():
    if jax.default_backend() != "tpu" or pltpu.get_tpu_info().generation != 7:
        pytest.skip("Fused TC+SC indexer requires TPU v7")


def _pack(keys, layout):
    return jnp.asarray(pack_fp8_keys(keys, layout)[0])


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
    """Ring geometry stays unwrapped when <=512 MiB and caps wrapped waves at 8."""
    # 288 rows * 16384 <= 128M elements -> no wrap.
    assert fused_score_topk._ring_geometry(288, 16384, 2, 16) == (32, 288, False)
    # 288 rows * 100352 <= 128M elements -> no wrap.
    assert fused_score_topk._ring_geometry(288, 100352, 2, 16) == (32, 288, False)
    # 288 rows * 1053696 > 128M elements -> 512 MiB bound yields 96 rows (3 waves * 32).
    assert fused_score_topk._ring_geometry(288, 1053696, 2, 16) == (32, 96, True)
    # 288 rows * 526336 > 128M elements -> 512 MiB bound (255 rows) floors to 224.
    assert fused_score_topk._ring_geometry(288, 526336, 2, 16) == (32, 224, True)
    # 2048 rows * 524288 > 128M elements -> wrap capped at 256 rows (8 waves * 32).
    assert fused_score_topk._ring_geometry(2048, 524288, 2, 16) == (32, 256, True)
    # 2048 rows * 131072 > 128M elements -> wrap capped at 256 rows (8 waves * 32).
    assert fused_score_topk._ring_geometry(2048, 131072, 2, 16) == (32, 256, True)
    # Excessively wide rows that cannot fit 2 waves return unsupported (0, 0, False).
    assert fused_score_topk._ring_geometry(288, 1 << 22, 2, 16) == (0, 0, False)
    # Including maxima_ring columns keeps combined ring scratch <= 512 MiB:
    # 256 * (524288 + 65536) > 128M -> wraps to 224 rows (<= 512 MiB combined).
    assert fused_score_topk._ring_geometry(256, 524288, 2, 16, 65536) == (
        32,
        224,
        True,
    )
    # 144 * (1048576 + 131072) > 128M -> wraps to 96 rows (432 MiB combined).
    assert fused_score_topk._ring_geometry(144, 1048576, 2, 16, 131072) == (
        32,
        96,
        True,
    )


def test_selection_and_ring_plan_bounds_combined_ring_hbm_and_matches_dense_plan(
    monkeypatch,
):
    """Combined scores_ring + maxima_ring stays <= 512 MiB and shares dense plan."""
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    layout = PackedFP8Layout(32, page_size=256)

    for tokens, width, maxima_block, publish, qsize in (
        (256, 524288, 8, 2048, 6),
        (144, 1048576, 8, 2048, 6),
        (288, 526336, 8, 2048, 6),
        (288, 1053696, 8, 2048, 6),
        (256, 524288, 4, 2048, 8),
    ):
        plan = fused_score_topk._selection_and_ring_plan(
            tokens, width, 512, maxima_block, publish, qsize, layout
        )
        assert plan is not None and plan.given
        mcols = fused_score_topk._maxima_ring_cols(
            plan.capacity, maxima_block, plan.sel_block, plan.sp.bw
        )
        assert (
            plan.ring_rows * (plan.capacity + mcols)
            <= fused_score_topk.FUSED_SCORE_ELEMENTS
        )
        tile, kt, dense_plan = dense_logits_v2._dense_tile_plan(
            info, qsize, width, layout.page_size, 32, 128
        )
        assert (plan.tile, plan.key_tile, plan.plan) == (tile, kt, dense_plan)

    # 256 rows @ 512K fits scores alone unwrapped, but adding maxima_ring forces wrap.
    plan_512k = fused_score_topk._selection_and_ring_plan(
        256, 524288, 512, 8, 2048, 6, layout
    )
    assert plan_512k is not None and plan_512k.wrap and plan_512k.ring_rows == 224
    assert plan_512k.sp == fused_score_topk._sc_plan(
        info, 256, plan_512k.capacity, 512, plan_512k.sel_block, 8, 2048, 2048, True
    )
    # 144 rows @ 1M wraps to 96 rows (432 MiB combined instead of 576 MiB).
    plan_1m = fused_score_topk._selection_and_ring_plan(
        144, 1048576, 512, 8, 2048, 6, layout
    )
    assert plan_1m is not None and plan_1m.wrap and plan_1m.ring_rows == 96


def test_fused_scheduling_group_slot(monkeypatch):
    """Passing scheduling_group_slot takes the id from slot_scheduling_group_ids."""
    from vllm_torchtpu.kernels import scheduling_groups

    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    monkeypatch.setattr(pltpu, "with_memory_space_constraint", lambda x, _: x)

    captured: list[str] = []

    class _CaptureMeta:
        def __init__(self, _scheduling_group_id):
            captured.append(_scheduling_group_id)

        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(fused_score_topk, "set_xla_metadata", _CaptureMeta)
    monkeypatch.setattr(
        fused_score_topk,
        "_build_tc_kernel",
        lambda *a, **kw: (lambda *args: (jnp.zeros((1,), jnp.int32),)),
    )
    monkeypatch.setattr(
        fused_score_topk,
        "_build_sc_kernel",
        lambda *a, **kw: (lambda *args: (jnp.zeros((48, 512), jnp.int32),)),
    )

    layout = PackedFP8Layout(64, page_size=256)
    pool = jnp.zeros((layout.pages * layout.page_stride, 128), jnp.int32)
    table = jnp.zeros((8, 64), jnp.int32)
    q = jnp.zeros((48, 32, 128), jnp.float8_e4m3fn)
    weights = jnp.ones((48, 32), jnp.float32)
    lengths = jnp.full((48,), 1024, jnp.int32)
    offsets = jnp.arange(9, dtype=jnp.int32) * 6

    fused_score_topk.fused_score_and_block_topk(
        q,
        pool,
        table,
        weights,
        lengths,
        offsets,
        layout=layout,
        topk=512,
        width=16384,
        query_size=6,
        scheduling_group_slot=3,
    )
    assert captured == [str(scheduling_groups.slot_scheduling_group_ids(3, 1))]


def test_default_blocks_reserves_extra_block():
    assert fused_score_topk._default_blocks(512, 16) == 528
    assert fused_score_topk._default_blocks(2048, 16) == 2064


@pytest.mark.parametrize(
    "rows,width,k,bsz,mblk,pub_fine,publish,wrap",
    [
        # Resident path: includes ctrl (align), saved_hist (2048), and fetched (lanes).
        (96, 16384, 512, 8, None, 0, 2048, False),
        # Non-resident given-maxima + wrap: includes 2*align ctrl and saved_hist.
        (288, 524288, 512, 8, 8, 2048, 2048, True),
        # Folded 1M path: 16->8 fine selection with publication and wrap.
        (144, 1048576, 512, 16, 8, 2048, 2048, True),
    ],
)
def test_sc_plan_vmem_budget_matches_allocated_scratch(
    rows, width, k, bsz, mblk, pub_fine, publish, wrap
):
    """_sc_plan accepts at exact VMEM fit, rejects below, and bounds kernel scratch."""
    base_info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    plan = fused_score_topk._sc_plan(
        base_info, rows, width, k, bsz, mblk, pub_fine, publish, wrap
    )
    assert plan is not None
    chunk = fused_score_topk._chunk_size(width)
    # Single-buffer minimum VMEM footprint accounted for by _sc_plan.
    swords_1 = (
        width + base_info.sparse_core.num_lanes
        if plan.resident
        else (2 * chunk + plan.fetched_words)
    )
    min_bytes = 4 * (plan.fixed_words + plan.bw + swords_1)

    def make_info(vmem_bytes):
        sc = SimpleNamespace(
            num_cores=base_info.sparse_core.num_cores,
            num_subcores=base_info.sparse_core.num_subcores,
            num_lanes=base_info.sparse_core.num_lanes,
            vmem_capacity_bytes=vmem_bytes,
        )
        return SimpleNamespace(num_lanes=base_info.num_lanes, sparse_core=sc)

    def make_full_plan(info_obj, sp):
        sc = info_obj.sparse_core
        stride = sc.num_cores * sc.num_subcores
        return fused_score_topk._Plan(
            info=info_obj,
            sc_cores=sc.num_cores,
            sc_subcores=sc.num_subcores,
            sc_lanes=sc.num_lanes,
            sc_vmem_bytes=sc.vmem_capacity_bytes,
            tile=6,
            key_tile=min(width, 65536),
            plan=[],
            capacity=width,
            stride=stride,
            ring_rows=min(rows, 2 * stride) if wrap else rows,
            wrap=wrap,
            given=mblk is not None,
            sel_block=bsz,
            max_block=mblk or bsz,
            sp=sp,
        )

    # Verify the actual scratch layout allocated by _build_sc_kernel fits VMEM.
    _, _, _, _, _, _, full_words = fused_score_topk._sc_scratch_layout(
        make_full_plan(base_info, plan), k, publish
    )
    assert 4 * full_words <= base_info.sparse_core.vmem_capacity_bytes

    tight_info = make_info(min_bytes)
    exact = fused_score_topk._sc_plan(
        tight_info, rows, width, k, bsz, mblk, pub_fine, publish, wrap
    )
    assert exact is not None
    assert exact.buffers == 1
    assert exact.resident == plan.resident
    _, _, _, _, _, _, exact_words = fused_score_topk._sc_scratch_layout(
        make_full_plan(tight_info, exact), k, publish
    )
    assert 4 * exact_words <= min_bytes

    too_small = fused_score_topk._sc_plan(
        make_info(min_bytes - 4), rows, width, k, bsz, mblk, pub_fine, publish, wrap
    )
    assert too_small is None
    # Negative publish/pub_fine must be rejected even when lane-aligned.
    assert (
        fused_score_topk._sc_plan(base_info, rows, width, k, bsz, mblk, 0, -16, wrap)
        is None
    )
    assert (
        fused_score_topk._sc_plan(
            base_info, rows, width, k, bsz, mblk, -16, publish, wrap
        )
        is None
    )


def test_fused_is_supported_and_input_validation(monkeypatch):
    """Non-v7 / CPU targets are unsupported and malformed inputs raise ValueError."""
    layout = PackedFP8Layout(32, page_size=256)
    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")
    assert not fused_score_topk.is_supported(48, 16384, 512, 8, 2048, 6, layout)

    v6e = SimpleNamespace(
        generation=6,
        mxu_column_size=256,
        num_sublanes=8,
        num_lanes=128,
        sparse_core=None,
    )
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: v6e)
    assert not fused_score_topk.is_supported(48, 16384, 512, 8, 2048, 6, layout)

    pool = jnp.zeros((layout.pages * layout.page_stride, 128), jnp.int32)
    table = jnp.zeros((8, 64), jnp.int32)
    q = jnp.zeros((48, 32, 128), jnp.float8_e4m3fn)
    weights = jnp.ones((48, 32), jnp.float32)
    lengths = jnp.full((48,), 1024, jnp.int32)
    offsets = jnp.arange(9, dtype=jnp.int32) * 6

    with pytest.raises(ValueError, match="Expected q shape"):
        fused_score_topk.fused_score_and_block_topk(
            jnp.zeros((48, 16, 128), jnp.float8_e4m3fn),
            pool,
            table,
            weights,
            lengths,
            offsets,
            layout=layout,
            topk=512,
            width=16384,
            query_size=6,
        )
    with pytest.raises(ValueError, match="Expected FP8 E4M3 queries"):
        fused_score_topk.fused_score_and_block_topk(
            jnp.zeros((48, 32, 128), jnp.bfloat16),
            pool,
            table,
            weights,
            lengths,
            offsets,
            layout=layout,
            topk=512,
            width=16384,
            query_size=6,
        )
    with pytest.raises(ValueError, match="Expected weights shape"):
        fused_score_topk.fused_score_and_block_topk(
            q,
            pool,
            table,
            jnp.ones((48, 16), jnp.float32),
            lengths,
            offsets,
            layout=layout,
            topk=512,
            width=16384,
            query_size=6,
        )
    with pytest.raises(ValueError, match="Expected lengths shape"):
        fused_score_topk.fused_score_and_block_topk(
            q,
            pool,
            table,
            weights,
            jnp.ones((47,), jnp.int32),
            offsets,
            layout=layout,
            topk=512,
            width=16384,
            query_size=6,
        )
    with pytest.raises(ValueError, match="Expected query_start_loc shape"):
        fused_score_topk.fused_score_and_block_topk(
            q,
            pool,
            table,
            weights,
            lengths,
            jnp.arange(8, dtype=jnp.int32) * 6,
            layout=layout,
            topk=512,
            width=16384,
            query_size=6,
        )
    with pytest.raises(ValueError, match="Unsupported fused_score_and_block_topk"):
        fused_score_topk.fused_score_and_block_topk(
            q,
            pool,
            table,
            weights,
            lengths,
            offsets,
            layout=layout,
            topk=512,
            width=16384,
            query_size=6,
        )


def _assert_rows_match_reference(
    selected,
    published,
    ref_scores,
    lengths,
    check_rows,
    topk,
    publish,
    maxima_block: int = 8,
):
    for r in check_rows:
        length = int(lengths[r])
        if length <= topk:
            exp_sel = np.full(topk, -1, np.int32)
            exp_sel[:length] = np.arange(length, dtype=np.int32)
            np.testing.assert_array_equal(selected[r], exp_sel)
            if published is not None:
                nblk = (length + maxima_block - 1) // maxima_block
                exp_pub = np.full(publish, -1, np.int32)
                exp_pub[:nblk] = np.arange(nblk, dtype=np.int32)
                np.testing.assert_array_equal(published[r], exp_pub)
        else:
            np.testing.assert_array_equal(
                selected[r], _expected_topk(ref_scores[r, :length], topk)
            )
            if published is not None:
                nblk = (length + maxima_block - 1) // maxima_block
                padded_len = nblk * maxima_block
                row_pad = np.pad(
                    ref_scores[r, :length],
                    (0, padded_len - length),
                    constant_values=-np.inf,
                )
                bm = _block_maxima(row_pad[None, :], maxima_block)[0]
                bm[-1] = np.inf
                np.testing.assert_array_equal(published[r], _expected_topk(bm, publish))


@pytest.mark.parametrize(
    "requests,queries,width,topk,maxima_block,publish,num_banks,skip_short",
    [
        (16, 6, 16384, 512, 8, 2048, 2, True),
        (16, 6, 98816, 512, 8, 2048, 1, True),
        (16, 6, 524288, 512, 8, 2048, 2, True),
        # maxima_block=16 exercises _store_maxima (pltpu.roll + masked store)
        # and the non-block8 branches of _recompute_maxima_group / _on_mask_tail_group.
        (16, 6, 524288, 512, 16, 2048, 1, True),
        (24, 6, 1048576, 512, 8, 2048, 1, True),
        (16, 6, 1048576, 2048, 8, 2048, 1, True),
        (16, 6, 524288, 512, 8, 0, 1, False),
    ],
)
@pytest.mark.tpu_test
def test_fused_score_and_block_topk_matches_reference(
    requests, queries, width, topk, maxima_block, publish, num_banks, skip_short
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
    split = int(pool_pages * 0.6) * layout.page_stride
    kv_cache = (pool[:split], pool[split:]) if num_banks == 2 else (pool,)
    pages_per_req = (width + page_size - 1) // page_size
    table = rng.integers(0, pool_pages, size=(requests, pages_per_req), dtype=np.int32)
    # Include an invalid page hole on request 1 to test sanitization & -inf masking.
    table[1, 3] = -1
    q = jnp.asarray(
        rng.normal(scale=0.5, size=(rows, 32, 128)).astype(np.float32),
        jnp.float8_e4m3fn,
    )
    weights = jnp.asarray(rng.uniform(0.01, 0.1, (rows, 32)).astype(np.float32))
    # Mix short rows (0, 1, topk), non-block-aligned tail lengths, and long rows.
    lengths = rng.integers(topk + 1, min(width, 131072) + 1, size=(rows,)).astype(
        np.int32
    )
    lengths[:5] = [0, 1, topk - 1, topk, topk + 1]
    lengths[queries] = 65541 if width >= 65541 else width - 5
    lengths[-1] = min(width, 131072) - 5
    offsets = jnp.asarray(np.arange(requests + 1, dtype=np.int32) * queries)

    res = fused_score_topk.fused_score_and_block_topk(
        q,
        kv_cache,
        jnp.asarray(table),
        weights,
        jnp.asarray(lengths),
        offsets,
        layout=layout,
        topk=topk,
        width=width,
        query_size=queries,
        maxima_block=maxima_block,
        publish=publish,
        skip_short_rows=skip_short,
    )
    selected, published = map(np.asarray, res) if publish else (np.asarray(res), None)

    # Compare against single-bank fp8_paged_mqa_logits so two-bank selection is
    # cross-checked against the unsplit pool.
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
    _assert_rows_match_reference(
        selected,
        published,
        ref_scores,
        lengths,
        check_rows,
        topk,
        publish,
        maxima_block=maxima_block,
    )


@pytest.mark.tpu_test
def test_fused_folded_1m_select_fine_multi_slice():
    """1M folded mode with lengths > 524288 exercises select_fine c >= 1 slices."""
    _require_tpu_v7()
    rng = np.random.default_rng(71)
    requests, queries, width, topk, publish = 24, 6, 1048576, 512, 2048
    rows = requests * queries
    page_size, bg_pages, hot_pages = 256, 32, 2
    pool_pages = bg_pages + hot_pages
    layout = PackedFP8Layout(pool_pages, page_size=page_size)
    plan = fused_score_topk._selection_and_ring_plan(
        rows, width, topk, 8, publish, queries, layout
    )
    assert plan is not None and plan.sel_block == 16 and plan.sp.bw == 65536

    # Plant higher-magnitude keys in pages 32..33 so both c=0 (<524288) and
    # c=1 (>=524288) slices contribute winning fine blocks and top-k tokens.
    bg_keys = rng.normal(scale=0.1, size=(bg_pages * page_size, 128)).astype(np.float32)
    hot_keys = rng.normal(scale=1.2, size=(hot_pages * page_size, 128)).astype(
        np.float32
    )
    keys = jnp.asarray(np.concatenate((bg_keys, hot_keys), axis=0), jnp.bfloat16)
    pool = _pack(keys, layout)
    pages_per_req = width // page_size
    table = rng.integers(0, bg_pages, size=(requests, pages_per_req), dtype=np.int32)
    hot_lo = (1200,)
    hot_hi = (2048, 3500)
    for req in (0, requests - 1):
        for idx, p_i in enumerate(hot_lo + hot_hi):
            table[req, p_i] = bg_pages + (idx % hot_pages)
    table[0, 2050] = -1

    q = jnp.asarray(
        rng.normal(scale=0.5, size=(rows, 32, 128)).astype(np.float32),
        jnp.float8_e4m3fn,
    )
    weights = jnp.asarray(rng.uniform(0.05, 0.2, (rows, 32)).astype(np.float32))
    lengths = rng.integers(topk + 1, 65536, size=(rows,), dtype=np.int32)
    # Row 0: live=65538 > bw=65536 (partial c=1 slice); Row 1: full 1M (2 slices);
    # Row 2: exact 1-slice boundary (524288); Row 3: short; Last row: non-8-aligned 1M.
    lengths[0] = 524297
    lengths[1] = 1048576
    lengths[2] = 524288
    lengths[3] = 512
    lengths[-1] = 1048573
    offsets = jnp.asarray(np.arange(requests + 1, dtype=np.int32) * queries)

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
            query_size=queries,
            maxima_block=8,
            publish=publish,
            skip_short_rows=True,
        ),
    )

    # Cross-check requests 0 and requests-1 against exact fp8_paged_mqa_logits.
    sub_reqs = [0, requests - 1]
    sub_rows = np.concatenate(
        [np.arange(r * queries, (r + 1) * queries) for r in sub_reqs]
    )
    sub_offsets = jnp.asarray(np.arange(len(sub_reqs) + 1, dtype=np.int32) * queries)
    ref_scores = np.asarray(
        fp8_paged_mqa_logits(
            q[sub_rows],
            pool,
            weights[sub_rows],
            jnp.asarray(lengths[sub_rows]),
            jnp.asarray(table[sub_reqs]),
            query_start_loc=sub_offsets,
            max_model_len=width,
            query_size=queries,
            cache_layout=layout,
            visible_only=False,
        )
    )
    _assert_rows_match_reference(
        sel[sub_rows],
        pub[sub_rows],
        ref_scores,
        lengths[sub_rows],
        [0, 1, 2, 3, len(sub_rows) - 1],
        topk,
        publish,
    )
    # Confirm winning fine blocks and tokens span both c=0 (<bw) and c=1 (>=bw).
    for row in (0, 1, rows - 1):
        assert (pub[row] < plan.sp.bw).any() and (pub[row] >= plan.sp.bw).any()
        assert (sel[row] < 524288).any() and (sel[row] >= 524288).any()


@pytest.mark.tpu_test
def test_fused_wrapped_ring_straddle_and_two_banks():
    """Ragged query group straddling ring_rows=96 exercises cp_wrap and two banks."""
    _require_tpu_v7()
    rng = np.random.default_rng(53)
    width, topk, publish = 1048576, 512, 2048
    # Request 0 has 4 queries so request 16 starts at row 94 with count 6,
    # straddling ring_rows=96 (rows 94..95 -> ring 94..95, rows 96..99 -> ring 0..3).
    counts = np.array([4] + [6] * 22 + [4], dtype=np.int32)
    requests, rows = len(counts), int(counts.sum())
    assert rows == 140
    page_size, pool_pages = 256, 32
    layout = PackedFP8Layout(pool_pages, page_size=page_size)
    keys = jnp.asarray(
        rng.normal(scale=0.5, size=(pool_pages * page_size, 128)).astype(np.float32),
        jnp.bfloat16,
    )
    pool = _pack(keys, layout)
    split = int(pool_pages * 0.5) * layout.page_stride
    table = rng.integers(
        0, pool_pages, size=(requests, width // page_size), dtype=np.int32
    )
    table[16, 2] = -1
    q = jnp.asarray(
        rng.normal(scale=0.5, size=(rows, 32, 128)).astype(np.float32),
        jnp.float8_e4m3fn,
    )
    weights = jnp.asarray(rng.uniform(0.01, 0.1, (rows, 32)).astype(np.float32))
    lengths = rng.integers(topk + 1, 65536, size=(rows,), dtype=np.int32)
    lengths[0] = 0
    lengths[95] = 300  # short row inside the straddling tile with skip_short=False
    offsets = jnp.asarray(np.concatenate(([0], np.cumsum(counts))), jnp.int32)

    sel, pub = map(
        np.asarray,
        fused_score_topk.fused_score_and_block_topk(
            q,
            (pool[:split], pool[split:]),
            jnp.asarray(table),
            weights,
            jnp.asarray(lengths),
            offsets,
            layout=layout,
            topk=topk,
            width=width,
            query_size=6,
            maxima_block=8,
            publish=publish,
            skip_short_rows=False,
        ),
    )
    ref_scores = np.asarray(
        fp8_paged_mqa_logits(
            q,
            pool,
            weights,
            jnp.asarray(lengths),
            jnp.asarray(table),
            query_start_loc=offsets,
            max_model_len=int(lengths.max()),
            query_size=6,
            cache_layout=layout,
            visible_only=False,
        )
    )
    check_rows = [0, 3, 93, 94, 95, 96, 97, 98, 99, 100, rows - 1]
    _assert_rows_match_reference(
        sel, pub, ref_scores, lengths, check_rows, topk, publish
    )


@pytest.mark.tpu_test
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


@pytest.mark.tpu_test
def test_fused_lax_scan_and_back_to_back_reset_handshakes():
    """Verify lax.scan and back-to-back calls re-zero ready/ack without CSE."""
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

    def call_one(q_i):
        return fused_score_topk.fused_score_and_block_topk(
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

    @jax.jit
    def run_scan(qs_in):
        _, outs = jax.lax.scan(lambda _, q_i: (None, call_one(q_i)), None, qs_in)
        return outs

    @jax.jit
    def run_back_to_back(q0, q1):
        return call_one(q0), call_one(q1)

    scan_sel, scan_pub = map(np.asarray, run_scan(qs))
    (b0_sel, b0_pub), (b1_sel, b1_pub) = run_back_to_back(qs[0], qs[1])
    for layer in range(3):
        ref_sel, ref_pub = call_one(qs[layer])
        np.testing.assert_array_equal(scan_sel[layer], np.asarray(ref_sel))
        np.testing.assert_array_equal(scan_pub[layer], np.asarray(ref_pub))
        if layer == 0:
            np.testing.assert_array_equal(np.asarray(b0_sel), np.asarray(ref_sel))
            np.testing.assert_array_equal(np.asarray(b0_pub), np.asarray(ref_pub))
        elif layer == 1:
            np.testing.assert_array_equal(np.asarray(b1_sel), np.asarray(ref_sel))
            np.testing.assert_array_equal(np.asarray(b1_pub), np.asarray(ref_pub))


@pytest.mark.tpu_test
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
    # Req 0: short rows plus a causal ramp crossing topk=512 inside a q=8 tile;
    # Req 1: extend prefill (32K..32K+256).
    lengths = np.concatenate(
        (
            np.arange(1, 9, dtype=np.int32),
            np.arange(384, 384 + 248, dtype=np.int32),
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
    # Cover pure short tile (0, 7), topk-crossing tile (135..137: lengths 511..513),
    # req 0 tail (255), and extend req 1 (256, 263, 384, 511).
    check_rows = (0, 7, 135, 136, 137, 255, 256, 263, 384, 511)
    _assert_rows_match_reference(
        sel, pub, ref_scores, lengths, check_rows, topk, publish
    )


@pytest.mark.tpu_test
def test_fused_spmd_export_purity_and_dummy_tie():
    """Exported 1-device StableHLO keeps pure TC+SC live even if only pub is used."""
    _require_tpu_v7()
    layout = PackedFP8Layout(32, page_size=256)
    rows, requests, width = 48, 8, 16384
    args = (
        jax.ShapeDtypeStruct((rows, 32, 128), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((layout.pages * layout.page_stride, 128), jnp.int32),
        jax.ShapeDtypeStruct((requests, width // 256), jnp.int32),
        jax.ShapeDtypeStruct((rows, 32), jnp.float32),
        jax.ShapeDtypeStruct((rows,), jnp.int32),
        jax.ShapeDtypeStruct((requests + 1,), jnp.int32),
    )

    def only_published(q, pool, table, weights, lengths, offsets):
        _, pub = fused_score_topk.fused_score_and_block_topk(
            q,
            (pool,),
            table,
            weights,
            lengths,
            offsets,
            layout=layout,
            topk=512,
            width=width,
            query_size=6,
            maxima_block=8,
            publish=2048,
            skip_short_rows=True,
        )
        return pub

    def back_to_back_published(q0, q1, pool, table, weights, lengths, offsets):
        return (
            only_published(q0, pool, table, weights, lengths, offsets),
            only_published(q1, pool, table, weights, lengths, offsets),
        )

    b2b_args = (args[0], *args)
    exported = jax.export.export(jax.jit(back_to_back_published))(*b2b_args)
    mlir = exported.mlir_module()
    assert "fp8_paged_mqa_logits_dense_v2_fused" in mlir
    assert "block_topk" in mlir
    assert "has_side_effect = true" not in mlir

    # Inline exported 1-device StableHLO into a multi-device shard_map SPMD compile.
    devices = jax.devices("tpu")
    mesh = jax.sharding.Mesh(np.array(devices), ("dp",))
    p = jax.sharding.PartitionSpec("dp")

    def spmd_step(q0, q1, pool, table, weights, lengths, offsets):
        return jax.shard_map(
            exported.call,
            mesh=mesh,
            in_specs=(p, p, p, p, p, p, p),
            out_specs=(p, p),
            check_vma=False,
        )(q0, q1, pool, table, weights, lengths, offsets)

    n = len(devices)
    sharded_args = tuple(
        jax.ShapeDtypeStruct((n * s.shape[0], *s.shape[1:]), s.dtype) for s in b2b_args
    )
    compiled_hlo = jax.jit(spmd_step).lower(*sharded_args).compile().as_text()
    assert "fp8_paged_mqa_logits_dense_v2_fused" in compiled_hlo
    assert "block_topk" in compiled_hlo
    # Back-to-back calls must keep two distinct while loops and two distinct
    # ready_h zero broadcasts so XLA never CSE-shares handshake buffers.
    assert len(re.findall(r"\bwhile\(", compiled_hlo)) == 2
    assert len(re.findall(r"s32\[128\]\{[^}]+\} broadcast\(", compiled_hlo)) == 2


@pytest.mark.parametrize("short_batch", [True, False], ids=["short_batch", "long"])
@pytest.mark.tpu_test
def test_fused_multi_wave_no_publish_skip_short_push_stream(short_batch):
    """Multi-wave publish=0 skip_short_rows=True must wait on VMEM->HBM push streams.

    At 288 rows (9 waves of 32 subcores, width=16384), `short_batch=True` runs
    consecutive short waves across all 9 waves, while `short_batch=False` runs
    long rows in waves 0..7 followed by 26 long rows and 6 trailing `length=0`
    padding rows in wave 8 (where subcores 26..31 transition from long to short).
    """
    _require_tpu_v7()
    rng = np.random.default_rng(11)
    rows, padding, width, topk, page_size = 288, 6, 16384, 512, 256
    counts = rng.integers(1, 10, 64)
    counts = counts[np.cumsum(counts) <= rows - padding]
    counts[-1] += rows - padding - counts.sum()
    real = int(counts.sum())
    requests = np.concatenate(
        (np.repeat(np.arange(len(counts)), counts), [-1] * padding)
    )
    low, high = (0, topk) if short_batch else (topk + 1, width)
    lengths = np.where(requests >= 0, rng.integers(low, high + 1, rows), 0).astype(
        np.int32
    )
    layout = PackedFP8Layout(512, page_size=page_size)
    keys = jax.random.normal(
        jax.random.key(3), (layout.pages * page_size, 128), jnp.bfloat16
    )
    pool = _pack(keys, layout)
    table = rng.integers(
        0, layout.pages, size=(len(counts), width // page_size), dtype=np.int32
    )
    q = jnp.asarray(rng.normal(size=(rows, 32, 128)), jnp.float8_e4m3fn)
    weights = jnp.asarray(rng.uniform(0.01, 0.1, (rows, 32)), jnp.float32)
    offsets = jnp.asarray(np.concatenate(([0], np.cumsum(counts))), jnp.int32)

    selected = np.asarray(
        jax.jit(
            lambda: fused_score_topk.fused_score_and_block_topk(
                q,
                (pool,),
                jnp.asarray(table),
                weights,
                jnp.asarray(lengths),
                offsets,
                layout=layout,
                topk=topk,
                width=width,
                query_size=6,
                maxima_block=8,
                publish=0,
                skip_short_rows=True,
            )
        )()
    )

    assert (selected[real:] == -1).all()
    if short_batch:
        for r in range(real):
            exp = np.full(topk, -1, np.int32)
            exp[: lengths[r]] = np.arange(lengths[r], dtype=np.int32)
            np.testing.assert_array_equal(selected[r], exp)
        return

    ref_scores = np.asarray(
        fp8_paged_mqa_logits(
            q[:real],
            pool,
            weights[:real],
            jnp.asarray(lengths[:real]),
            jnp.asarray(table),
            query_start_loc=offsets,
            max_model_len=width,
            query_size=6,
            cache_layout=layout,
            visible_only=False,
        )
    )
    _assert_rows_match_reference(
        selected, None, ref_scores, lengths, range(real), topk, 0
    )
