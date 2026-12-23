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
"""CPU unit tests for incremental block-table staging."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from model_features_test_utils import turn_on

from vllm_torchtpu import model_features
from vllm_torchtpu.layers.core import attention_metadata as am
from vllm_torchtpu.runner import block_table_staging as bts
from vllm_torchtpu.runner.vllm_v1.worker.block_table import (
    BlockTable,
    SlotMappingMode,
)


def _enable_stage_inc(monkeypatch: pytest.MonkeyPatch, check_count: int = 0) -> None:
    turn_on(
        monkeypatch,
        block_table_stage_inc=True,
        block_table_stage_inc_check=check_count,
    )
    monkeypatch.setattr(bts, "PIN_MEMORY", False)
    monkeypatch.setattr(am, "PIN_MEMORY", False)


def _make_bt(max_num_reqs: int = 8, max_num_blocks_per_req: int = 6) -> BlockTable:
    return BlockTable(
        block_size=16,
        max_num_reqs=max_num_reqs,
        max_num_blocks_per_req=max_num_blocks_per_req,
        max_num_batched_tokens=64,
        pin_memory=False,
        device=torch.device("cpu"),
        cp_kv_cache_interleave_size=1,
        slot_mapping_mode=SlotMappingMode.NONE,
    )


def _make_runner() -> SimpleNamespace:
    return SimpleNamespace(
        device=torch.device("cpu"),
        pcp_manager=None,
        _profiler_rank=0,
        _unfenced_h2d_sources=[],
        _free_h2d_sources={},
        _registered_h2d_sources=set(),
    )


def _make_ctx(num_reqs: int = 2, start_index: int = 0) -> Any:
    return SimpleNamespace(
        position_ids_override=None,
        start_index=start_index,
        num_reqs=num_reqs,
        use_max_model_len=False,
        mamba_state_indices=None,
        staged_block_tables={},
        staged_mamba_indices={},
    )


def _drain_fence(runner: SimpleNamespace) -> None:
    for _, cb in runner._unfenced_h2d_sources:
        cb()
    runner._unfenced_h2d_sources.clear()


@pytest.mark.parametrize("start_index", [0, 2])
def test_incremental_pack_is_byte_identical_across_mutations(
    monkeypatch: pytest.MonkeyPatch, start_index: int
):
    _enable_stage_inc(monkeypatch)
    bt0, bt1 = _make_bt(), _make_bt()
    entries = [(0, bt0, 6), (1, bt1, 4)]
    r_incr = _make_runner()
    r_stock = _make_runner()

    def _assert_equal(num_reqs: int, npad: int = 8):
        ctx = _make_ctx(num_reqs=num_reqs, start_index=start_index)
        got = bts.pack_and_upload_inc(r_incr, ctx, entries, npad)
        want = am._pack_and_upload(r_stock, ctx, entries, npad)
        assert torch.equal(got, want)
        _drain_fence(r_incr)
        _drain_fence(r_stock)

    stats0 = dict(bts._STAGE_INC_STATS)
    # Seed rows both below and above start_index to verify index shifting.
    for r in range(start_index):
        bt0.add_row([100 + r], r)
        bt1.add_row([200 + r], r)
    bt0.add_row([1, 2, 3], start_index)
    bt0.add_row([4, 5], start_index + 1)
    bt1.add_row([10, 11], start_index)
    bt1.add_row([12], start_index + 1)
    # First pack fills buffer 0; draining fence lets step 2 go incremental.
    _assert_equal(num_reqs=2)
    assert bts._STAGE_INC_STATS["full"] == stats0["full"] + 1

    # Single-row append -> incremental pack (no extra full pack).
    bt0.append_row([9], start_index + 1)
    if start_index > 0:
        bt0.append_row([999], 0)
    _assert_equal(num_reqs=2)
    assert bts._STAGE_INC_STATS["full"] == stats0["full"] + 1
    assert bts._STAGE_INC_STATS["inc"] == stats0["inc"] + 1

    # Grow num_reqs, swap, move, clear_row, shrink num_reqs: all incremental.
    bt0.add_row([20, 21], start_index + 2)
    bt1.add_row([30, 31], start_index + 2)
    _assert_equal(num_reqs=3)
    bt0.swap_row(start_index, start_index + 2)
    bt1.move_row(start_index + 1, start_index)
    _assert_equal(num_reqs=3)
    bt0.clear_row(start_index + 2)
    _assert_equal(num_reqs=3)
    _assert_equal(num_reqs=2)
    assert bts._STAGE_INC_STATS["full"] == stats0["full"] + 1

    # Subset walk ([bt0]) propagates dirty marks without breaking [bt0, bt1].
    bt0.append_row([77], start_index)
    ctx_sub = _make_ctx(num_reqs=2, start_index=start_index)
    got_sub = bts.pack_and_upload_inc(r_incr, ctx_sub, [(0, bt0, 6)], 8)
    want_sub = am._pack_and_upload(r_stock, ctx_sub, [(0, bt0, 6)], 8)
    assert torch.equal(got_sub, want_sub)
    _drain_fence(r_incr)
    _drain_fence(r_stock)
    _assert_equal(num_reqs=2)

    # clear() forces full repack on next walk.
    full_before_clear = bts._STAGE_INC_STATS["full"]
    bt0.clear()
    bt1.clear()
    _assert_equal(num_reqs=2)
    assert bts._STAGE_INC_STATS["full"] == full_before_clear + 1


def test_block_table_stage_inc_full_incremental_reuse_and_check(
    monkeypatch: pytest.MonkeyPatch,
):
    _enable_stage_inc(monkeypatch, check_count=5)
    uploads: list[torch.Tensor] = []

    def fake_upload(runner, flat: torch.Tensor, *, on_release=None):
        copy = flat.clone()
        uploads.append(copy)
        if on_release is not None:
            on_release()
        return copy

    monkeypatch.setattr(bts, "stage_h2d_upload", fake_upload)

    bt = _make_bt(max_num_reqs=4, max_num_blocks_per_req=4)
    bt.add_row([1, 2], 0)
    bt.add_row([3], 1)

    runner = _make_runner()
    ctx = SimpleNamespace(
        position_ids_override=None,
        start_index=0,
        num_reqs=2,
    )
    entries = [(0, bt, 4)]

    # 1. First pack: full pack + upload.
    out1 = bts.pack_and_upload_inc(runner, ctx, entries, num_reqs_padded=4)
    assert len(uploads) == 1
    assert out1[:8].tolist() == [1, 2, 0, 0, 3, 0, 0, 0]

    # 2. No mutations: incremental pack reuses previous device tensor with 0 uploads.
    out2 = bts.pack_and_upload_inc(runner, ctx, entries, num_reqs_padded=4)
    assert len(uploads) == 1
    assert out2 is out1

    # 3. Mutate row 1 via append_row: incremental pack updates only dirty row.
    bt.append_row([4, 5], 1)
    out3 = bts.pack_and_upload_inc(runner, ctx, entries, num_reqs_padded=4)
    assert len(uploads) == 2
    assert out3[:8].tolist() == [1, 2, 0, 0, 3, 4, 5, 0]

    # 4. clear() forces full pack fallback.
    bt.clear()
    out4 = bts.pack_and_upload_inc(runner, ctx, entries, num_reqs_padded=4)
    assert len(uploads) == 3
    assert out4[:8].tolist() == [0] * 8

    # 5. Bypassing BlockTable methods triggers block_table_stage_inc_check failure.
    bt.get_cpu_tensor()[0, 0] = 99
    with pytest.raises(RuntimeError, match="BT-INC"):
        bts.pack_and_upload_inc(runner, ctx, entries, num_reqs_padded=4)


def test_block_table_stage_inc_reuses_older_warm_buffer_and_subset_in_flight(
    monkeypatch: pytest.MonkeyPatch,
):
    """When `last` (buffer B) stays in flight and older warm buffer A is free,
    buffer A must receive all dirty rows accumulated across intervening steps."""
    _enable_stage_inc(monkeypatch, check_count=10)
    bt0, bt1 = (
        _make_bt(max_num_reqs=4, max_num_blocks_per_req=4),
        _make_bt(max_num_reqs=4, max_num_blocks_per_req=4),
    )
    bt0.add_row([1, 2], 0)
    bt0.add_row([3], 1)
    bt1.add_row([10], 0)
    bt1.add_row([20], 1)
    entries = [(0, bt0, 4), (1, bt1, 4)]

    r_incr = _make_runner()
    r_stock = _make_runner()
    ctx = _make_ctx(num_reqs=2, start_index=0)

    # Step 1: full pack into buffer A (stays in flight).
    out1 = bts.pack_and_upload_inc(r_incr, ctx, entries, num_reqs_padded=4)
    assert torch.equal(out1, am._pack_and_upload(r_stock, ctx, entries, 4))
    _drain_fence(r_stock)
    buf_a, release_a = r_incr._unfenced_h2d_sources[0]

    # Step 2: mutate row 0 while buffer A is in flight -> allocates buffer B (last).
    bt0.append_row([9], 0)
    out2 = bts.pack_and_upload_inc(r_incr, ctx, entries, num_reqs_padded=4)
    assert torch.equal(out2, am._pack_and_upload(r_stock, ctx, entries, 4))
    _drain_fence(r_stock)
    buf_b, release_b = r_incr._unfenced_h2d_sources[1]
    assert buf_b.data_ptr() != buf_a.data_ptr()

    # Step 3: release only buffer A (buffer B remains in flight), mutate row 1.
    # Buffer A must be picked and updated with both step 2's and step 3's dirty rows.
    release_a()
    r_incr._unfenced_h2d_sources.pop(0)
    full_before = bts._STAGE_INC_STATS["full"]
    bt1.append_row([21], 1)
    out3 = bts.pack_and_upload_inc(r_incr, ctx, entries, num_reqs_padded=4)
    assert torch.equal(out3, am._pack_and_upload(r_stock, ctx, entries, 4))
    _drain_fence(r_stock)
    buf_reused_a, release_a2 = r_incr._unfenced_h2d_sources[-1]
    assert buf_reused_a.data_ptr() == buf_a.data_ptr()
    assert bts._STAGE_INC_STATS["full"] == full_before

    # Step 4: subset walk on [bt0] while buffer A is in flight, then full walk
    # after releasing buffer B -> buffer B must still see bt0's mutation.
    bt0.append_row([88], 1)
    out_sub = bts.pack_and_upload_inc(r_incr, ctx, [(0, bt0, 4)], num_reqs_padded=4)
    assert torch.equal(out_sub, am._pack_and_upload(r_stock, ctx, [(0, bt0, 4)], 4))
    _drain_fence(r_stock)

    release_b()
    out4 = bts.pack_and_upload_inc(r_incr, ctx, entries, num_reqs_padded=4)
    assert torch.equal(out4, am._pack_and_upload(r_stock, ctx, entries, 4))
    _drain_fence(r_stock)
    release_a2()


def test_block_table_stage_inc_pool_exhausted_falls_back(
    monkeypatch: pytest.MonkeyPatch,
):
    """When all _INC_MAX_BUFS pool buffers are in flight, falls back to full pack
    and preserves drained dirty rows for subsequent incremental steps."""
    _enable_stage_inc(monkeypatch, check_count=10)
    bt = _make_bt(max_num_reqs=4, max_num_blocks_per_req=8)
    entries = [(0, bt, 8)]
    r_incr = _make_runner()
    r_stock = _make_runner()
    ctx = _make_ctx(num_reqs=2, start_index=0)

    # Occupy all _INC_MAX_BUFS pool buffers without draining the fence.
    for step in range(bts._INC_MAX_BUFS):
        bt.append_row([step + 1], 0)
        got = bts.pack_and_upload_inc(r_incr, ctx, entries, num_reqs_padded=4)
        want = am._pack_and_upload(r_stock, ctx, entries, num_reqs_padded=4)
        assert torch.equal(got, want)
        _drain_fence(r_stock)

    pool_full_before = bts._STAGE_INC_STATS["pool_full"]
    bt.append_row([99], 1)
    got_fb = bts.pack_and_upload_inc(r_incr, ctx, entries, num_reqs_padded=4)
    want_fb = am._pack_and_upload(r_stock, ctx, entries, num_reqs_padded=4)
    assert torch.equal(got_fb, want_fb)
    assert bts._STAGE_INC_STATS["pool_full"] == pool_full_before + 1
    _drain_fence(r_stock)

    # Release one in-flight pool buffer after the fallback and run another step:
    # the released buffer must still see the dirty row ([99] on row 1) drained
    # during the fallback call.
    _, release_first = r_incr._unfenced_h2d_sources.pop(0)
    release_first()
    full_before = bts._STAGE_INC_STATS["full"]
    got_after = bts.pack_and_upload_inc(r_incr, ctx, entries, num_reqs_padded=4)
    want_after = am._pack_and_upload(r_stock, ctx, entries, num_reqs_padded=4)
    assert torch.equal(got_after, want_after)
    assert bts._STAGE_INC_STATS["full"] == full_before
    _drain_fence(r_incr)
    _drain_fence(r_stock)


def test_block_table_stage_inc_alternating_start_index_keeps_warm_buffers(
    monkeypatch: pytest.MonkeyPatch,
):
    """Alternating two `start_index` values with fence waits between chunks
    allocates one warm buffer per geometry instead of repacking one buffer."""
    _enable_stage_inc(monkeypatch, check_count=20)
    bt = _make_bt(max_num_reqs=8, max_num_blocks_per_req=4)
    for r in range(6):
        bt.add_row([10 + r, 20 + r], r)
    entries = [(0, bt, 4)]

    r_incr = _make_runner()
    r_stock = _make_runner()
    ctx0 = _make_ctx(num_reqs=2, start_index=0)
    ctx4 = _make_ctx(num_reqs=2, start_index=4)

    full0 = bts._STAGE_INC_STATS["full"]
    # Warm buffer 0 (start_index=0) and buffer 1 (start_index=4).
    for ctx in (ctx0, ctx4):
        got = bts.pack_and_upload_inc(r_incr, ctx, entries, num_reqs_padded=4)
        want = am._pack_and_upload(r_stock, ctx, entries, num_reqs_padded=4)
        assert torch.equal(got, want)
        _drain_fence(r_incr)
        _drain_fence(r_stock)

    assert len(r_incr._bt_inc_pool["bufs"]) == 2
    assert bts._STAGE_INC_STATS["full"] == full0 + 2

    # Subsequent alternating chunks with mutations must stay incremental (0 full).
    for step in range(3):
        bt.append_row([100 + step], 0)
        bt.append_row([200 + step], 5)
        for ctx in (ctx0, ctx4):
            got = bts.pack_and_upload_inc(r_incr, ctx, entries, num_reqs_padded=4)
            want = am._pack_and_upload(r_stock, ctx, entries, num_reqs_padded=4)
            assert torch.equal(got, want)
            _drain_fence(r_incr)
            _drain_fence(r_stock)

    assert len(r_incr._bt_inc_pool["bufs"]) == 2
    assert bts._STAGE_INC_STATS["full"] == full0 + 2


def test_block_table_stage_inc_clears_stale_dev_on_visible_dirty_and_clear(
    monkeypatch: pytest.MonkeyPatch,
):
    """`_drain_dirty_into_bufs` drops stale `buf['dev']` on `dirty_all` or any
    dirty row in `[start, start + buf['n'])`, and keeps it for out-of-range rows."""
    _enable_stage_inc(monkeypatch)
    bt = _make_bt(max_num_reqs=8, max_num_blocks_per_req=4)
    bt.add_row([1, 2], 2)
    bt.add_row([3, 4], 3)
    entries = [(0, bt, 4)]

    runner = _make_runner()
    ctx = _make_ctx(num_reqs=2, start_index=2)
    bts.pack_and_upload_inc(runner, ctx, entries, num_reqs_padded=4)
    _drain_fence(runner)

    buf = runner._bt_inc_pool["bufs"][0]
    assert "old" not in buf
    assert buf["dev"] is not None

    # Out-of-range row mutation (row 0 < start=2) keeps `buf["dev"]` reusable.
    bt.add_row([50], 0)
    bts._drain_dirty_into_bufs(entries, runner._bt_inc_pool["bufs"])
    assert buf["dev"] is not None

    # Visible row mutation (row 3 in [2, 4)) drops `buf["dev"]`.
    bt.append_row([9], 3)
    bts._drain_dirty_into_bufs(entries, runner._bt_inc_pool["bufs"])
    assert buf["dev"] is None

    # Re-upload, then `clear()` (`dirty_all=True`) also drops `buf["dev"]`.
    bts.pack_and_upload_inc(runner, ctx, entries, num_reqs_padded=4)
    _drain_fence(runner)
    assert buf["dev"] is not None
    bt.clear()
    bts._drain_dirty_into_bufs(entries, runner._bt_inc_pool["bufs"])
    assert buf["dev"] is None
    assert buf["pending"] is None


def test_drain_dirty_rows_returns_dirty_all_when_tracking_disabled(
    monkeypatch: pytest.MonkeyPatch,
):
    """If a BlockTable was created with dirty tracking off, `drain_dirty_rows`
    returns `dirty_all=True` so incremental packing falls back to full pack
    rather than staging stale rows."""
    model_features.reset()
    bt = _make_bt(max_num_reqs=4, max_num_blocks_per_req=4)
    assert bt._track_dirty_rows is False
    bt.add_row([1, 2], 0)
    assert bt.drain_dirty_rows() == (None, True)

    # Even if incremental staging is invoked on this untracked table, every
    # step sees `dirty_all=True` and matches the full pack byte for byte.
    monkeypatch.setattr(bts, "PIN_MEMORY", False)
    monkeypatch.setattr(am, "PIN_MEMORY", False)
    r_incr = _make_runner()
    r_stock = _make_runner()
    ctx = _make_ctx(num_reqs=2, start_index=0)
    entries = [(0, bt, 4)]

    got1 = bts.pack_and_upload_inc(r_incr, ctx, entries, num_reqs_padded=4)
    want1 = am._pack_and_upload(r_stock, ctx, entries, num_reqs_padded=4)
    assert torch.equal(got1, want1)
    _drain_fence(r_incr)
    _drain_fence(r_stock)

    bt.append_row([7, 8], 0)
    full_before = bts._STAGE_INC_STATS["full"]
    got2 = bts.pack_and_upload_inc(r_incr, ctx, entries, num_reqs_padded=4)
    want2 = am._pack_and_upload(r_stock, ctx, entries, num_reqs_padded=4)
    assert torch.equal(got2, want2)
    assert bts._STAGE_INC_STATS["full"] == full_before + 1
    _drain_fence(r_incr)
    _drain_fence(r_stock)


def test_block_table_stage_inc_stage_uploads_and_fenced_h2d(
    monkeypatch: pytest.MonkeyPatch,
):
    """stage_block_table_uploads routes to the passed incremental packer and
    tracks in-flight state via stage_h2d_upload's on_release callback."""
    _enable_stage_inc(monkeypatch, check_count=5)

    bt = _make_bt(max_num_reqs=4, max_num_blocks_per_req=4)
    bt.add_row([10, 11], 0)
    bt.add_row([20], 1)

    builder = SimpleNamespace(
        kv_cache_group_id=0,
        is_mamba_group=False,
        _block_table_geometry=lambda _ctx: (bt, 4),
    )
    runner = _make_runner()
    runner._unified_kv_layout = False
    runner.attn_groups = [[SimpleNamespace(metadata_builders=[builder])]]
    runner.input_batch = object()

    stats_before = dict(bts._STAGE_INC_STATS)

    def _make_local_ctx():
        return SimpleNamespace(
            position_ids_override=None,
            start_index=0,
            num_reqs=2,
            use_max_model_len=False,
            mamba_state_indices=None,
            staged_block_tables={},
            staged_mamba_indices={},
        )

    # 1. Initial call: full pack uploads directly from pool buffer 0 (in flight).
    ctx1 = _make_local_ctx()
    am.stage_block_table_uploads(
        runner, cast(Any, ctx1), num_reqs_padded=4, packer=bts.pack_and_upload_inc
    )
    assert len(runner._unfenced_h2d_sources) == 1
    host_buf_1, release_1 = runner._unfenced_h2d_sources[0]
    assert ctx1.staged_block_tables[0][:8].tolist() == [10, 11, 0, 0, 20, 0, 0, 0]
    assert bts._STAGE_INC_STATS["full"] == stats_before["full"] + 1

    # 2. Unchanged step: reuses previous staged device tensor with no new H2D
    #    even while buffer 0 is still in flight.
    ctx2 = _make_local_ctx()
    am.stage_block_table_uploads(
        runner, cast(Any, ctx2), num_reqs_padded=4, packer=bts.pack_and_upload_inc
    )
    assert len(runner._unfenced_h2d_sources) == 1
    assert ctx2.staged_block_tables[0][:8].tolist() == [10, 11, 0, 0, 20, 0, 0, 0]
    assert bts._STAGE_INC_STATS["inc"] == stats_before["inc"] + 1

    # 3. Mutate row 1 while buffer 0 is still in flight: picks a second pool
    #    buffer without mutating host_buf_1.
    bt.append_row([21, 22], 1)
    ctx3 = _make_local_ctx()
    am.stage_block_table_uploads(
        runner, cast(Any, ctx3), num_reqs_padded=4, packer=bts.pack_and_upload_inc
    )
    assert len(runner._unfenced_h2d_sources) == 2
    host_buf_2, release_2 = runner._unfenced_h2d_sources[1]
    assert host_buf_2.data_ptr() != host_buf_1.data_ptr()
    assert host_buf_1[:8].tolist() == [10, 11, 0, 0, 20, 0, 0, 0]
    assert ctx3.staged_block_tables[0][:8].tolist() == [10, 11, 0, 0, 20, 21, 22, 0]
    assert bts._STAGE_INC_STATS["full"] == stats_before["full"] + 2

    # 4. After the staging fence releases both buffers, the next mutation reuses
    #    buffer 2 incrementally in place with zero extra full-buffer copy.
    release_1()
    release_2()
    bt.append_row([12], 0)
    ctx4 = _make_local_ctx()
    am.stage_block_table_uploads(
        runner, cast(Any, ctx4), num_reqs_padded=4, packer=bts.pack_and_upload_inc
    )
    assert len(runner._unfenced_h2d_sources) == 3
    host_buf_3, _ = runner._unfenced_h2d_sources[2]
    assert host_buf_3.data_ptr() == host_buf_2.data_ptr()
    assert ctx4.staged_block_tables[0][:8].tolist() == [10, 11, 12, 0, 20, 21, 22, 0]
    assert bts._STAGE_INC_STATS["inc"] == stats_before["inc"] + 2


def test_block_table_stage_inc_fallbacks_and_padded_growth(
    monkeypatch: pytest.MonkeyPatch,
):
    """PCP/dummy fallbacks return zeroed buffers without dropping dirty rows,
    and growing `num_reqs_padded` allocates a second warm buffer while below
    `_INC_MAX_BUFS`."""
    _enable_stage_inc(monkeypatch, check_count=5)
    bt = _make_bt(max_num_reqs=8, max_num_blocks_per_req=4)
    bt.add_row([1, 2], 0)
    bt.add_row([3], 1)
    entries = [(0, bt, 4)]

    r_incr = _make_runner()
    r_stock = _make_runner()
    ctx = _make_ctx(num_reqs=2, start_index=0)

    # Warm the runner at num_reqs_padded=4.
    got1 = bts.pack_and_upload_inc(r_incr, ctx, entries, num_reqs_padded=4)
    want1 = am._pack_and_upload(r_stock, ctx, entries, num_reqs_padded=4)
    assert torch.equal(got1, want1)
    _drain_fence(r_incr)
    _drain_fence(r_stock)

    # Queue a dirty row before exercising both fallback paths.
    bt.append_row([9], 0)

    # 1. Dummy-run fallback (`position_ids_override` set) returns zeroed buffer.
    ctx_dummy = _make_ctx(num_reqs=2, start_index=0)
    ctx_dummy.position_ids_override = torch.zeros(2, dtype=torch.int32)
    got_dummy = bts.pack_and_upload_inc(r_incr, ctx_dummy, entries, num_reqs_padded=4)
    want_dummy = am._pack_and_upload(r_stock, ctx_dummy, entries, num_reqs_padded=4)
    assert torch.equal(got_dummy, want_dummy)
    assert torch.count_nonzero(got_dummy) == 0
    _drain_fence(r_incr)
    _drain_fence(r_stock)

    # 2. Head-tail PCP fallback (`uses_pcp_metadata=True`) returns zeroed buffer.
    r_incr.pcp_manager = SimpleNamespace(uses_pcp_metadata=True)
    r_stock.pcp_manager = SimpleNamespace(uses_pcp_metadata=True)
    got_pcp = bts.pack_and_upload_inc(r_incr, ctx, entries, num_reqs_padded=4)
    want_pcp = am._pack_and_upload(r_stock, ctx, entries, num_reqs_padded=4)
    assert torch.equal(got_pcp, want_pcp)
    assert torch.count_nonzero(got_pcp) == 0
    _drain_fence(r_incr)
    _drain_fence(r_stock)
    r_incr.pcp_manager = None
    r_stock.pcp_manager = None

    # Next real step must still see the pending dirty row from before fallbacks.
    got_real = bts.pack_and_upload_inc(r_incr, ctx, entries, num_reqs_padded=4)
    want_real = am._pack_and_upload(r_stock, ctx, entries, num_reqs_padded=4)
    assert torch.equal(got_real, want_real)
    assert got_real[:8].tolist() == [1, 2, 9, 0, 3, 0, 0, 0]
    _drain_fence(r_incr)
    _drain_fence(r_stock)

    # 3. Growing `num_reqs_padded` from 4 to 8 allocates a second warm buffer
    #    (preserving the num_reqs_padded=4 buffer).
    old_t = r_incr._bt_inc_pool["bufs"][0]["t"]
    assert old_t.numel() == 16
    bt.add_row([7, 8], 5)
    ctx_grow = _make_ctx(num_reqs=6, start_index=0)
    got_grow = bts.pack_and_upload_inc(r_incr, ctx_grow, entries, num_reqs_padded=8)
    want_grow = am._pack_and_upload(r_stock, ctx_grow, entries, num_reqs_padded=8)
    assert torch.equal(got_grow, want_grow)
    assert got_grow.numel() == 32
    assert len(r_incr._bt_inc_pool["bufs"]) == 2
    assert r_incr._bt_inc_pool["bufs"][1]["t"].numel() == 32
    _drain_fence(r_incr)
    _drain_fence(r_stock)


def test_block_table_stage_inc_eviction_reallocation_and_last_fallback(
    monkeypatch: pytest.MonkeyPatch,
):
    """When all `_INC_MAX_BUFS` slots are occupied, packing a new larger
    geometry evicts an idle non-`last` buffer and reallocates its tensor, and
    evicts `last` when every other buffer stays in flight."""
    _enable_stage_inc(monkeypatch, check_count=20)
    bt = _make_bt(max_num_reqs=10, max_num_blocks_per_req=4)
    for r in range(8):
        bt.add_row([10 + r, 20 + r], r)
    entries = [(0, bt, 4)]

    # 1. Fill all `_INC_MAX_BUFS` slots with 4 distinct smaller geometries
    #    (num_reqs_padded=4 -> 16 elements), then pack a 5th larger geometry
    #    (num_reqs_padded=8 -> 32 elements) while all buffers are idle.
    r_incr = _make_runner()
    r_stock = _make_runner()
    for start_idx in range(bts._INC_MAX_BUFS):
        ctx = _make_ctx(num_reqs=2, start_index=start_idx)
        got = bts.pack_and_upload_inc(r_incr, ctx, entries, num_reqs_padded=4)
        want = am._pack_and_upload(r_stock, ctx, entries, num_reqs_padded=4)
        assert torch.equal(got, want)
        _drain_fence(r_incr)
        _drain_fence(r_stock)

    bufs = r_incr._bt_inc_pool["bufs"]
    assert len(bufs) == bts._INC_MAX_BUFS
    old_t0 = bufs[0]["t"]
    assert old_t0.numel() == 16
    assert r_incr._bt_inc_pool["last"] is bufs[-1]

    ctx_large = _make_ctx(num_reqs=6, start_index=0)
    got_large = bts.pack_and_upload_inc(r_incr, ctx_large, entries, num_reqs_padded=8)
    want_large = am._pack_and_upload(r_stock, ctx_large, entries, num_reqs_padded=8)
    assert torch.equal(got_large, want_large)
    assert len(bufs) == bts._INC_MAX_BUFS
    assert bufs[0]["t"] is not old_t0
    assert bufs[0]["t"].numel() == 32
    assert r_incr._bt_inc_pool["last"] is bufs[0]
    _drain_fence(r_incr)
    _drain_fence(r_stock)

    # With `last` now at `bufs[0]` and all buffers idle, packing another
    # distinct geometry must skip `last` (`bufs[0]`) and evict `bufs[1]`.
    buf0_geom = bufs[0]["geom"]
    ctx_sixth = _make_ctx(num_reqs=2, start_index=4)
    got_sixth = bts.pack_and_upload_inc(r_incr, ctx_sixth, entries, num_reqs_padded=4)
    want_sixth = am._pack_and_upload(r_stock, ctx_sixth, entries, num_reqs_padded=4)
    assert torch.equal(got_sixth, want_sixth)
    assert len(bufs) == bts._INC_MAX_BUFS
    assert r_incr._bt_inc_pool["last"] is bufs[1]
    assert bufs[0]["geom"] == buf0_geom
    _drain_fence(r_incr)
    _drain_fence(r_stock)

    # 2. Keep buffers 0.._INC_MAX_BUFS-2 in flight and release only `last`:
    #    packing a new geometry must evict `last` instead of falling back.
    r2 = _make_runner()
    r2_stock = _make_runner()
    for start_idx in range(bts._INC_MAX_BUFS):
        ctx = _make_ctx(num_reqs=2, start_index=start_idx)
        got = bts.pack_and_upload_inc(r2, ctx, entries, num_reqs_padded=4)
        want = am._pack_and_upload(r2_stock, ctx, entries, num_reqs_padded=4)
        assert torch.equal(got, want)
        _drain_fence(r2_stock)

    bufs2 = r2._bt_inc_pool["bufs"]
    last_buf = bufs2[-1]
    assert r2._bt_inc_pool["last"] is last_buf
    _, release_last = r2._unfenced_h2d_sources.pop(-1)
    release_last()

    pool_full_before = bts._STAGE_INC_STATS["pool_full"]
    ctx_fifth = _make_ctx(num_reqs=2, start_index=4)
    got_fifth = bts.pack_and_upload_inc(r2, ctx_fifth, entries, num_reqs_padded=4)
    want_fifth = am._pack_and_upload(r2_stock, ctx_fifth, entries, num_reqs_padded=4)
    assert torch.equal(got_fifth, want_fifth)
    assert bts._STAGE_INC_STATS["pool_full"] == pool_full_before
    assert len(bufs2) == bts._INC_MAX_BUFS
    assert r2._bt_inc_pool["last"] is last_buf
    _drain_fence(r2)
    _drain_fence(r2_stock)


def test_stage_inc_shared_features_default_off_and_graph_neutral(
    monkeypatch: pytest.MonkeyPatch,
):
    defaults = model_features.SharedFeatures()
    assert defaults.block_table_stage_inc is False
    assert defaults.block_table_stage_inc_check == 0

    neutral = model_features.graph_neutral_fields()
    assert "block_table_stage_inc" in neutral
    assert "block_table_stage_inc_check" in neutral

    turn_on(
        monkeypatch,
        block_table_stage_inc=True,
        block_table_stage_inc_check=3,
    )
    assert model_features.current().block_table_stage_inc is True
    assert model_features.current().block_table_stage_inc_check == 3
    assert model_features.compile_key_features() == {}
