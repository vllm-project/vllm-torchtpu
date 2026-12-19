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
"""CPU unit tests for high-concurrency runner optimizations."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.layers.core import attention_metadata as am
from vllm_torchtpu.runner.vllm_v1.worker.block_table import (
    BlockTable,
    SlotMappingMode,
)


class TestPamIncr:
    def test_pam_incr_and_stage_inc_aliases_work_together(self, monkeypatch):
        saved = am._STAGE_INC
        try:
            monkeypatch.setenv("VLLM_TPU_PAM_INCR", "0")
            monkeypatch.setenv("VLLM_TPU_BLOCK_TABLE_STAGE_INC", "0")
            assert am.sync_stage_inc_flag() is False
            assert am.stage_inc_enabled() is False

            monkeypatch.setenv("VLLM_TPU_PAM_INCR", "1")
            assert am.sync_stage_inc_flag() is True
            assert am.stage_inc_enabled() is True

            # Setting both flags activates the unified path without conflict.
            monkeypatch.setenv("VLLM_TPU_BLOCK_TABLE_STAGE_INC", "1")
            assert am.sync_stage_inc_flag() is True
            assert am.stage_inc_enabled() is True
        finally:
            am._STAGE_INC = saved

    def test_incremental_pack_is_byte_identical_across_mutations(self, monkeypatch):
        monkeypatch.setattr(am, "_STAGE_INC", True)
        monkeypatch.setattr(am, "PIN_MEMORY", False)

        def _make_bt():
            return BlockTable(
                block_size=16,
                max_num_reqs=8,
                max_num_blocks_per_req=6,
                max_num_batched_tokens=64,
                pin_memory=False,
                device=torch.device("cpu"),
                cp_kv_cache_interleave_size=1,
                slot_mapping_mode=SlotMappingMode.NONE,
            )

        bt0, bt1 = _make_bt(), _make_bt()
        entries = [(0, bt0, 6), (1, bt1, 4)]

        def _make_runner():
            return SimpleNamespace(
                device=torch.device("cpu"),
                pcp_manager=None,
                _profiler_rank=0,
                _unfenced_h2d_sources=[],
                _free_h2d_sources={},
                _registered_h2d_sources=set(),
            )

        r_incr = _make_runner()
        r_stock = _make_runner()

        def _drain_fence(runner):
            for _, cb in runner._unfenced_h2d_sources:
                cb()
            runner._unfenced_h2d_sources.clear()

        def _assert_equal(num_reqs: int, start_index: int = 0, npad: int = 8):
            ctx = SimpleNamespace(
                num_reqs=num_reqs,
                start_index=start_index,
                position_ids_override=None,
            )
            got = am._pack_and_upload_inc(r_incr, ctx, entries, npad)
            want = am._pack_and_upload(r_stock, ctx, entries, npad)
            assert torch.equal(got, want)
            _drain_fence(r_incr)
            _drain_fence(r_stock)

        stats0 = dict(am._STAGE_INC_STATS)
        bt0.add_row([1, 2, 3], 0)
        bt0.add_row([4, 5], 1)
        bt1.add_row([10, 11], 0)
        bt1.add_row([12], 1)
        # First pack fills buffer 0; draining fence lets step 2 go incremental.
        _assert_equal(num_reqs=2)
        assert am._STAGE_INC_STATS["full"] == stats0["full"] + 1

        # Single-row append -> incremental pack (no extra full pack).
        bt0.append_row([9], 1)
        _assert_equal(num_reqs=2)
        assert am._STAGE_INC_STATS["full"] == stats0["full"] + 1
        assert am._STAGE_INC_STATS["inc"] == stats0["inc"] + 1

        # Grow num_reqs, swap, move, clear_row, shrink num_reqs: all incremental!
        bt0.add_row([20, 21], 2)
        bt1.add_row([30, 31], 2)
        _assert_equal(num_reqs=3)
        bt0.swap_row(0, 2)
        bt1.move_row(1, 0)
        _assert_equal(num_reqs=3)
        bt0.clear_row(2)
        _assert_equal(num_reqs=2)
        assert am._STAGE_INC_STATS["full"] == stats0["full"] + 1

        # Subset walk ([bt0]) propagates dirty marks without breaking [bt0, bt1].
        bt0.append_row([77], 0)
        ctx_sub = SimpleNamespace(num_reqs=2, start_index=0, position_ids_override=None)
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

    def test_pam_incr_updates_upload_reuse_cache_when_extra_args_passed(
        self, monkeypatch
    ):
        monkeypatch.setattr(am, "_STAGE_INC", True)
        monkeypatch.setattr(am, "PIN_MEMORY", False)
        bt = BlockTable(
            block_size=16,
            max_num_reqs=8,
            max_num_blocks_per_req=6,
            max_num_batched_tokens=64,
            pin_memory=False,
            device=torch.device("cpu"),
            cp_kv_cache_interleave_size=1,
            slot_mapping_mode=SlotMappingMode.NONE,
        )
        entries = [(0, bt, 6)]
        table_geom = [(0, 8, 6)]
        runner = SimpleNamespace(
            device=torch.device("cpu"),
            pcp_manager=None,
            _profiler_rank=0,
            _unfenced_h2d_sources=[],
            _free_h2d_sources={},
            _registered_h2d_sources=set(),
        )
        ctx = SimpleNamespace(num_reqs=2, start_index=0, position_ids_override=None)

        bt.add_row([1, 2], 0)
        bt.add_row([3, 4], 1)
        k1 = ("k1",)
        d1 = am._pack_and_upload_inc(
            runner, ctx, entries, 8, table_geom, k1, upload_reuse=True
        )
        assert runner._block_table_stage_prev[0] == table_geom
        assert runner._block_table_stage_prev[2] is d1
        assert runner._block_table_stage_prev[3] == k1
        for _, cb in runner._unfenced_h2d_sources:
            cb()
        runner._unfenced_h2d_sources.clear()

        bt.append_row([5], 0)
        k2 = ("k2",)
        d2 = am._pack_and_upload_inc(
            runner, ctx, entries, 8, table_geom, k2, upload_reuse=True
        )
        assert runner._block_table_stage_prev[2] is d2
        assert runner._block_table_stage_prev[3] == k2
        want = am._pack_and_upload(
            SimpleNamespace(
                device=torch.device("cpu"),
                pcp_manager=None,
                _unfenced_h2d_sources=[],
                _free_h2d_sources={},
                _registered_h2d_sources=set(),
            ),
            ctx,
            entries,
            8,
        )
        assert torch.equal(d2, want)


def test_block_table_stage_inc_full_incremental_reuse_and_check(monkeypatch):
    monkeypatch.setattr(am, "_STAGE_INC", True)
    monkeypatch.setattr(am, "_STAGE_INC_CHECK", [5])
    uploads: list[torch.Tensor] = []

    def fake_upload(runner, flat: torch.Tensor):
        copy = flat.clone()
        uploads.append(copy)
        return copy

    monkeypatch.setattr(am, "_inc_upload", fake_upload)

    bt = BlockTable(
        block_size=16,
        max_num_reqs=4,
        max_num_blocks_per_req=4,
        max_num_batched_tokens=64,
        pin_memory=False,
        device=torch.device("cpu"),
        cp_kv_cache_interleave_size=1,
    )
    bt.add_row([1, 2], 0)
    bt.add_row([3], 1)

    runner = SimpleNamespace(
        device=torch.device("cpu"),
        pcp_manager=None,
    )
    ctx = SimpleNamespace(
        position_ids_override=None,
        start_index=0,
        num_reqs=2,
    )
    entries = [(0, bt, 4)]

    # 1. First pack: full pack + upload; seeds _block_table_stage_prev on reuse.
    out1 = am._pack_and_upload_inc(
        runner, ctx, entries, num_reqs_padded=4, stage_key="k1", upload_reuse=True
    )
    assert len(uploads) == 1
    assert out1[:8].tolist() == [1, 2, 0, 0, 3, 0, 0, 0]
    assert runner._block_table_stage_prev[2] is out1
    assert runner._block_table_stage_prev[3] == "k1"

    # 2. No mutations: incremental pack reuses previous device tensor with 0 uploads.
    out2 = am._pack_and_upload_inc(
        runner, ctx, entries, num_reqs_padded=4, stage_key="k2", upload_reuse=True
    )
    assert len(uploads) == 1
    assert out2 is out1
    assert runner._block_table_stage_prev[3] == "k2"

    # 3. Mutate row 1 via append_row: incremental pack updates only dirty row
    #    and refreshes _block_table_stage_prev with None host snapshot.
    bt.append_row([4, 5], 1)
    out3 = am._pack_and_upload_inc(
        runner, ctx, entries, num_reqs_padded=4, stage_key="k3", upload_reuse=True
    )
    assert len(uploads) == 2
    assert out3[:8].tolist() == [1, 2, 0, 0, 3, 4, 5, 0]
    assert runner._block_table_stage_prev[1] is None
    assert runner._block_table_stage_prev[2] is out3
    assert runner._block_table_stage_prev[3] == "k3"

    # 4. clear() forces full pack fallback.
    bt.clear()
    out4 = am._pack_and_upload_inc(
        runner, ctx, entries, num_reqs_padded=4, stage_key="k4", upload_reuse=True
    )
    assert len(uploads) == 3
    assert out4[:8].tolist() == [0] * 8
    assert runner._block_table_stage_prev[3] == "k4"

    # 5. Bypassing BlockTable methods triggers _STAGE_INC_CHECK failure.
    bt.get_cpu_tensor()[0, 0] = 99
    with pytest.raises(RuntimeError, match="BT-INC"):
        am._pack_and_upload_inc(runner, ctx, entries, num_reqs_padded=4)


def test_block_table_stage_inc_stage_uploads_and_fenced_h2d(monkeypatch):
    """stage_block_table_uploads routes to _pack_and_upload_inc under _STAGE_INC
    and keeps per-walk H2D host sources distinct from the persistent CPU mirror."""
    monkeypatch.setattr(am, "_STAGE_INC", True)
    monkeypatch.setattr(am, "_STAGE_INC_CHECK", [5])
    monkeypatch.setattr(am, "PIN_MEMORY", False)

    bt = BlockTable(
        block_size=16,
        max_num_reqs=4,
        max_num_blocks_per_req=4,
        max_num_batched_tokens=64,
        pin_memory=False,
        device=torch.device("cpu"),
        cp_kv_cache_interleave_size=1,
    )
    bt.add_row([10, 11], 0)
    bt.add_row([20], 1)

    builder = SimpleNamespace(
        kv_cache_group_id=0,
        is_mamba_group=False,
        _block_table_geometry=lambda _ctx: (bt, 4),
    )
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        pcp_manager=None,
        _unified_kv_layout=False,
        attn_groups=[[SimpleNamespace(metadata_builders=[builder])]],
        input_batch=object(),
        _unfenced_h2d_sources=[],
        _registered_h2d_sources=set(),
        _free_h2d_sources={},
    )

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


def test_stage_inc_flags_default_off_and_compile_ignored(monkeypatch):
    for name in (
        "VLLM_TPU_BLOCK_TABLE_STAGE_INC",
        "VLLM_TPU_BLOCK_TABLE_STAGE_INC_CHECK",
        "VLLM_TPU_PAM_INCR",
    ):
        monkeypatch.delenv(name, raising=False)
        assert name in envs.environment_variables
        assert name in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    assert envs.VLLM_TPU_BLOCK_TABLE_STAGE_INC is False
    assert envs.VLLM_TPU_BLOCK_TABLE_STAGE_INC_CHECK == 0
    assert envs.VLLM_TPU_PAM_INCR is False
