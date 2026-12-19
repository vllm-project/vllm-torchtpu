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

from vllm_torchtpu import envs
from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.layers.core import attention_metadata as am
from vllm_torchtpu.runner.vllm_v1.worker import block_table as block_table_mod
from vllm_torchtpu.runner.vllm_v1.worker.block_table import (
    BlockTable,
    SlotMappingMode,
)


def _enable_stage_inc(monkeypatch: pytest.MonkeyPatch, check_count: int = 0) -> None:
    monkeypatch.setattr(am, "_STAGE_INC", True)
    monkeypatch.setattr(am, "_STAGE_INC_CHECK", [check_count])
    monkeypatch.setattr(am, "PIN_MEMORY", False)
    monkeypatch.setattr(block_table_mod, "_TRACK_DIRTY_ROWS", True)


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
        got = am._pack_and_upload_inc(r_incr, ctx, entries, npad)
        want = am._pack_and_upload(r_stock, ctx, entries, npad)
        assert torch.equal(got, want)
        _drain_fence(r_incr)
        _drain_fence(r_stock)

    stats0 = dict(am._STAGE_INC_STATS)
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
    assert am._STAGE_INC_STATS["full"] == stats0["full"] + 1

    # Single-row append -> incremental pack (no extra full pack).
    bt0.append_row([9], start_index + 1)
    if start_index > 0:
        bt0.append_row([999], 0)
    _assert_equal(num_reqs=2)
    assert am._STAGE_INC_STATS["full"] == stats0["full"] + 1
    assert am._STAGE_INC_STATS["inc"] == stats0["inc"] + 1

    # Grow num_reqs, swap, move, clear_row, shrink num_reqs: all incremental.
    bt0.add_row([20, 21], start_index + 2)
    bt1.add_row([30, 31], start_index + 2)
    _assert_equal(num_reqs=3)
    bt0.swap_row(start_index, start_index + 2)
    bt1.move_row(start_index + 1, start_index)
    _assert_equal(num_reqs=3)
    bt0.clear_row(start_index + 2)
    _assert_equal(num_reqs=2)
    assert am._STAGE_INC_STATS["full"] == stats0["full"] + 1

    # Subset walk ([bt0]) propagates dirty marks without breaking [bt0, bt1].
    bt0.append_row([77], start_index)
    ctx_sub = _make_ctx(num_reqs=2, start_index=start_index)
    got_sub = am._pack_and_upload_inc(r_incr, ctx_sub, [(0, bt0, 6)], 8)
    want_sub = am._pack_and_upload(r_stock, ctx_sub, [(0, bt0, 6)], 8)
    assert torch.equal(got_sub, want_sub)
    _drain_fence(r_incr)
    _drain_fence(r_stock)
    _assert_equal(num_reqs=2)

    # clear() forces full repack on next walk.
    full_before_clear = am._STAGE_INC_STATS["full"]
    bt0.clear()
    bt1.clear()
    _assert_equal(num_reqs=2)
    assert am._STAGE_INC_STATS["full"] == full_before_clear + 1


def test_block_table_stage_inc_full_incremental_reuse_and_check(
    monkeypatch: pytest.MonkeyPatch,
):
    _enable_stage_inc(monkeypatch, check_count=5)
    uploads: list[torch.Tensor] = []

    def fake_upload(runner, flat: torch.Tensor):
        copy = flat.clone()
        uploads.append(copy)
        return copy

    monkeypatch.setattr(am, "stage_h2d_upload", fake_upload)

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
    out1 = am._pack_and_upload_inc(runner, ctx, entries, num_reqs_padded=4)
    assert len(uploads) == 1
    assert out1[:8].tolist() == [1, 2, 0, 0, 3, 0, 0, 0]

    # 2. No mutations: incremental pack reuses previous device tensor with 0 uploads.
    out2 = am._pack_and_upload_inc(runner, ctx, entries, num_reqs_padded=4)
    assert len(uploads) == 1
    assert out2 is out1

    # 3. Mutate row 1 via append_row: incremental pack updates only dirty row.
    bt.append_row([4, 5], 1)
    out3 = am._pack_and_upload_inc(runner, ctx, entries, num_reqs_padded=4)
    assert len(uploads) == 2
    assert out3[:8].tolist() == [1, 2, 0, 0, 3, 4, 5, 0]

    # 4. clear() forces full pack fallback.
    bt.clear()
    out4 = am._pack_and_upload_inc(runner, ctx, entries, num_reqs_padded=4)
    assert len(uploads) == 3
    assert out4[:8].tolist() == [0] * 8

    # 5. Bypassing BlockTable methods triggers _STAGE_INC_CHECK failure.
    bt.get_cpu_tensor()[0, 0] = 99
    with pytest.raises(RuntimeError, match="BT-INC"):
        am._pack_and_upload_inc(runner, ctx, entries, num_reqs_padded=4)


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
    out1 = am._pack_and_upload_inc(r_incr, ctx, entries, num_reqs_padded=4)
    assert torch.equal(out1, am._pack_and_upload(r_stock, ctx, entries, 4))
    _drain_fence(r_stock)
    buf_a, release_a = r_incr._unfenced_h2d_sources[0]

    # Step 2: mutate row 0 while buffer A is in flight -> allocates buffer B (last).
    bt0.append_row([9], 0)
    out2 = am._pack_and_upload_inc(r_incr, ctx, entries, num_reqs_padded=4)
    assert torch.equal(out2, am._pack_and_upload(r_stock, ctx, entries, 4))
    _drain_fence(r_stock)
    buf_b, release_b = r_incr._unfenced_h2d_sources[1]
    assert buf_b.data_ptr() != buf_a.data_ptr()

    # Step 3: release only buffer A (buffer B remains in flight), mutate row 1.
    # Buffer A must be picked and updated with both step 2's and step 3's dirty rows.
    release_a()
    r_incr._unfenced_h2d_sources.pop(0)
    full_before = am._STAGE_INC_STATS["full"]
    bt1.append_row([21], 1)
    out3 = am._pack_and_upload_inc(r_incr, ctx, entries, num_reqs_padded=4)
    assert torch.equal(out3, am._pack_and_upload(r_stock, ctx, entries, 4))
    _drain_fence(r_stock)
    buf_reused_a, release_a2 = r_incr._unfenced_h2d_sources[-1]
    assert buf_reused_a.data_ptr() == buf_a.data_ptr()
    assert am._STAGE_INC_STATS["full"] == full_before

    # Step 4: subset walk on [bt0] while buffer A is in flight, then full walk
    # after releasing buffer B -> buffer B must still see bt0's mutation.
    bt0.append_row([88], 1)
    out_sub = am._pack_and_upload_inc(r_incr, ctx, [(0, bt0, 4)], num_reqs_padded=4)
    assert torch.equal(out_sub, am._pack_and_upload(r_stock, ctx, [(0, bt0, 4)], 4))
    _drain_fence(r_stock)

    release_b()
    out4 = am._pack_and_upload_inc(r_incr, ctx, entries, num_reqs_padded=4)
    assert torch.equal(out4, am._pack_and_upload(r_stock, ctx, entries, 4))
    _drain_fence(r_stock)
    release_a2()


def test_block_table_stage_inc_pool_exhausted_falls_back(
    monkeypatch: pytest.MonkeyPatch,
):
    """When all _INC_MAX_BUFS pool buffers are in flight, falls back to full pack."""
    _enable_stage_inc(monkeypatch)
    bt = _make_bt(max_num_reqs=4, max_num_blocks_per_req=8)
    entries = [(0, bt, 8)]
    r_incr = _make_runner()
    r_stock = _make_runner()
    ctx = _make_ctx(num_reqs=2, start_index=0)

    # Occupy all _INC_MAX_BUFS pool buffers without draining the fence.
    for step in range(am._INC_MAX_BUFS):
        bt.append_row([step + 1], 0)
        got = am._pack_and_upload_inc(r_incr, ctx, entries, num_reqs_padded=4)
        want = am._pack_and_upload(r_stock, ctx, entries, num_reqs_padded=4)
        assert torch.equal(got, want)
        _drain_fence(r_stock)

    pool_full_before = am._STAGE_INC_STATS["pool_full"]
    bt.append_row([99], 1)
    got_fb = am._pack_and_upload_inc(r_incr, ctx, entries, num_reqs_padded=4)
    want_fb = am._pack_and_upload(r_stock, ctx, entries, num_reqs_padded=4)
    assert torch.equal(got_fb, want_fb)
    assert am._STAGE_INC_STATS["pool_full"] == pool_full_before + 1


def test_block_table_stage_inc_stage_uploads_and_fenced_h2d(
    monkeypatch: pytest.MonkeyPatch,
):
    """stage_block_table_uploads routes to _pack_and_upload_inc under _STAGE_INC
    and keeps per-walk H2D host sources distinct from the persistent CPU mirror."""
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

    stats_before = dict(am._STAGE_INC_STATS)

    def _make_ctx():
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
    ctx1 = _make_ctx()
    am.stage_block_table_uploads(runner, cast(Any, ctx1), num_reqs_padded=4)
    assert len(runner._unfenced_h2d_sources) == 1
    host_buf_1, release_1 = runner._unfenced_h2d_sources[0]
    assert ctx1.staged_block_tables[0][:8].tolist() == [10, 11, 0, 0, 20, 0, 0, 0]
    assert am._STAGE_INC_STATS["full"] == stats_before["full"] + 1

    # 2. Unchanged step: reuses previous staged device tensor with no new H2D
    #    even while buffer 0 is still in flight.
    ctx2 = _make_ctx()
    am.stage_block_table_uploads(runner, cast(Any, ctx2), num_reqs_padded=4)
    assert len(runner._unfenced_h2d_sources) == 1
    assert ctx2.staged_block_tables[0][:8].tolist() == [10, 11, 0, 0, 20, 0, 0, 0]
    assert am._STAGE_INC_STATS["inc"] == stats_before["inc"] + 1

    # 3. Mutate row 1 while buffer 0 is still in flight: picks a second pool
    #    buffer without mutating host_buf_1.
    bt.append_row([21, 22], 1)
    ctx3 = _make_ctx()
    am.stage_block_table_uploads(runner, cast(Any, ctx3), num_reqs_padded=4)
    assert len(runner._unfenced_h2d_sources) == 2
    host_buf_2, release_2 = runner._unfenced_h2d_sources[1]
    assert host_buf_2.data_ptr() != host_buf_1.data_ptr()
    assert host_buf_1[:8].tolist() == [10, 11, 0, 0, 20, 0, 0, 0]
    assert ctx3.staged_block_tables[0][:8].tolist() == [10, 11, 0, 0, 20, 21, 22, 0]
    assert am._STAGE_INC_STATS["full"] == stats_before["full"] + 2

    # 4. After the staging fence releases both buffers, the next mutation reuses
    #    buffer 2 incrementally in place with zero extra full-buffer copy.
    release_1()
    release_2()
    bt.append_row([12], 0)
    ctx4 = _make_ctx()
    am.stage_block_table_uploads(runner, cast(Any, ctx4), num_reqs_padded=4)
    assert len(runner._unfenced_h2d_sources) == 3
    host_buf_3, _ = runner._unfenced_h2d_sources[2]
    assert host_buf_3.data_ptr() == host_buf_2.data_ptr()
    assert ctx4.staged_block_tables[0][:8].tolist() == [10, 11, 12, 0, 20, 21, 22, 0]
    assert am._STAGE_INC_STATS["inc"] == stats_before["inc"] + 2


def test_block_table_stage_inc_fallbacks_and_padded_growth(
    monkeypatch: pytest.MonkeyPatch,
):
    """PCP/dummy fallbacks return zeroed buffers without dropping dirty rows,
    and growing `num_reqs_padded` reallocates the warm pool buffer."""
    _enable_stage_inc(monkeypatch, check_count=5)
    bt = _make_bt(max_num_reqs=8, max_num_blocks_per_req=4)
    bt.add_row([1, 2], 0)
    bt.add_row([3], 1)
    entries = [(0, bt, 4)]

    r_incr = _make_runner()
    r_stock = _make_runner()
    ctx = _make_ctx(num_reqs=2, start_index=0)

    # Warm the runner at num_reqs_padded=4.
    got1 = am._pack_and_upload_inc(r_incr, ctx, entries, num_reqs_padded=4)
    want1 = am._pack_and_upload(r_stock, ctx, entries, num_reqs_padded=4)
    assert torch.equal(got1, want1)
    _drain_fence(r_incr)
    _drain_fence(r_stock)

    # Queue a dirty row before exercising both fallback paths.
    bt.append_row([9], 0)

    # 1. Dummy-run fallback (`position_ids_override` set) returns zeroed buffer.
    ctx_dummy = _make_ctx(num_reqs=2, start_index=0)
    ctx_dummy.position_ids_override = torch.zeros(2, dtype=torch.int32)
    got_dummy = am._pack_and_upload_inc(r_incr, ctx_dummy, entries, num_reqs_padded=4)
    want_dummy = am._pack_and_upload(r_stock, ctx_dummy, entries, num_reqs_padded=4)
    assert torch.equal(got_dummy, want_dummy)
    assert torch.count_nonzero(got_dummy) == 0
    _drain_fence(r_incr)
    _drain_fence(r_stock)

    # 2. Head-tail PCP fallback (`uses_pcp_metadata=True`) returns zeroed buffer.
    r_incr.pcp_manager = SimpleNamespace(uses_pcp_metadata=True)
    r_stock.pcp_manager = SimpleNamespace(uses_pcp_metadata=True)
    got_pcp = am._pack_and_upload_inc(r_incr, ctx, entries, num_reqs_padded=4)
    want_pcp = am._pack_and_upload(r_stock, ctx, entries, num_reqs_padded=4)
    assert torch.equal(got_pcp, want_pcp)
    assert torch.count_nonzero(got_pcp) == 0
    _drain_fence(r_incr)
    _drain_fence(r_stock)
    r_incr.pcp_manager = None
    r_stock.pcp_manager = None

    # Next real step must still see the pending dirty row from before fallbacks.
    got_real = am._pack_and_upload_inc(r_incr, ctx, entries, num_reqs_padded=4)
    want_real = am._pack_and_upload(r_stock, ctx, entries, num_reqs_padded=4)
    assert torch.equal(got_real, want_real)
    assert got_real[:8].tolist() == [1, 2, 9, 0, 3, 0, 0, 0]
    _drain_fence(r_incr)
    _drain_fence(r_stock)

    # 3. Growing `num_reqs_padded` from 4 to 8 reallocates the warm buffer.
    old_t = r_incr._bt_inc_pool["bufs"][0]["t"]
    assert old_t.numel() == 16
    bt.add_row([7, 8], 5)
    ctx_grow = _make_ctx(num_reqs=6, start_index=0)
    got_grow = am._pack_and_upload_inc(r_incr, ctx_grow, entries, num_reqs_padded=8)
    want_grow = am._pack_and_upload(r_stock, ctx_grow, entries, num_reqs_padded=8)
    assert torch.equal(got_grow, want_grow)
    assert got_grow.numel() == 32
    new_t = r_incr._bt_inc_pool["bufs"][0]["t"]
    assert new_t is not old_t
    assert new_t.numel() == 32
    _drain_fence(r_incr)
    _drain_fence(r_stock)


def test_stage_inc_flags_default_off_and_compile_ignored(
    monkeypatch: pytest.MonkeyPatch,
):
    for name in (
        "VLLM_TPU_BLOCK_TABLE_STAGE_INC",
        "VLLM_TPU_BLOCK_TABLE_STAGE_INC_CHECK",
    ):
        monkeypatch.delenv(name, raising=False)
        assert name in envs.environment_variables
        assert name in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    assert envs.VLLM_TPU_BLOCK_TABLE_STAGE_INC is False
    assert envs.VLLM_TPU_BLOCK_TABLE_STAGE_INC_CHECK == 0
