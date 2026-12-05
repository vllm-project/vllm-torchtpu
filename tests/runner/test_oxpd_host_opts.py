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
"""CPU unit tests for the 4 ported oxpd host-cycle switches."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.core import kv_twin_groups, l6_ab
from vllm_torchtpu.layers.core import attention_metadata as am
from vllm_torchtpu.runner import l6_fskip, sampling_copy_full
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.vllm_v1.worker.block_table import BlockTable


def test_all_four_flags_default_off_and_compile_ignored(monkeypatch):
    for var in (
        "VLLM_TPU_BLOCK_TABLE_STAGE_INC",
        "VLLM_TPU_BLOCK_TABLE_STAGE_INC_CHECK",
        "VLLM_TPU_KV_TWIN_GROUPS",
        "VLLM_TPU_SAMPLING_COPY_FULL",
        "VLLM_TPU_L6_FENCE_SKIP",
    ):
        monkeypatch.delenv(var, raising=False)
        assert var in tpu_compiler._TPU_COMPILE_ENV_IGNORED

    assert envs.VLLM_TPU_BLOCK_TABLE_STAGE_INC is False
    assert envs.VLLM_TPU_BLOCK_TABLE_STAGE_INC_CHECK == 0
    assert envs.VLLM_TPU_KV_TWIN_GROUPS is False
    assert envs.VLLM_TPU_SAMPLING_COPY_FULL is False
    assert envs.VLLM_TPU_L6_FENCE_SKIP == ""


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


def test_block_table_stage_inc_qwen4_exp_metadata_and_fenced_h2d(monkeypatch):
    qm = pytest.importorskip(
        "vllm_torchtpu.models.qwen4_exp.experimental.runner.metadata"
    )

    monkeypatch.setattr(am, "_STAGE_INC", True)
    monkeypatch.setattr(am, "_STAGE_INC_CHECK", [5])
    monkeypatch.setattr(am, "PIN_MEMORY", False)
    monkeypatch.setattr(
        qm.envs, "VLLM_TPU_BLOCK_TABLE_UPLOAD_REUSE", True, raising=False
    )
    monkeypatch.setattr(
        qm.envs, "VLLM_TPU_BLOCK_TABLE_PACK_DELTA", False, raising=False
    )
    monkeypatch.setattr(qm.envs, "VLLM_TPU_STAGE_ENTRIES_CACHE", False, raising=False)
    monkeypatch.setattr(qm.envs, "VLLM_TPU_STEADY_METADATA_REUSE", False, raising=False)
    qm._install_block_table_version()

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

    walk_calls: list[tuple[torch.Tensor, object]] = []

    def fake_walk(
        _runner,
        _ctx,
        _entries,
        _entry_builders,
        _num_reqs_padded,
        _table_geom,
        staged_dev,
        reused_key=None,
        _stage_key=None,
    ):
        walk_calls.append((staged_dev, reused_key))

    monkeypatch.setattr(qm, "_issue_walk_products", fake_walk)

    stats_before = dict(am._STAGE_INC_STATS)
    ctx = SimpleNamespace(
        position_ids_override=None,
        start_index=0,
        num_reqs=2,
        use_max_model_len=False,
        mamba_ckpt_window=1,
    )

    # 1. Initial call: full pack via per-walk H2D source (distinct from CPU mirror).
    qm.stage_block_table_uploads(runner, cast(Any, ctx), num_reqs_padded=4)
    assert len(runner._unfenced_h2d_sources) == 1
    host_buf_1 = runner._unfenced_h2d_sources[0][0]
    assert host_buf_1.data_ptr() != runner._block_table_stage_cpu.data_ptr()
    assert walk_calls[-1][0][:8].tolist() == [10, 11, 0, 0, 20, 0, 0, 0]
    assert walk_calls[-1][1] is None
    assert am._STAGE_INC_STATS["full"] == stats_before["full"] + 1

    # 2. Unchanged step: hits UPLOAD_REUSE fast path (no new H2D, reused_key set).
    qm.stage_block_table_uploads(runner, cast(Any, ctx), num_reqs_padded=4)
    assert len(runner._unfenced_h2d_sources) == 1
    assert walk_calls[-1][0] is walk_calls[-2][0]
    assert walk_calls[-1][1] is not None

    # 3. Mutate row 1: hits incremental pack without touching host_buf_1.
    bt.append_row([21, 22], 1)
    qm.stage_block_table_uploads(runner, cast(Any, ctx), num_reqs_padded=4)
    assert len(runner._unfenced_h2d_sources) == 2
    assert host_buf_1[:8].tolist() == [10, 11, 0, 0, 20, 0, 0, 0]
    assert walk_calls[-1][0][:8].tolist() == [10, 11, 0, 0, 20, 21, 22, 0]
    assert walk_calls[-1][1] is None
    assert am._STAGE_INC_STATS["inc"] == stats_before["inc"] + 1

    # 4. Next unchanged step: UPLOAD_REUSE stays active after incremental pack.
    qm.stage_block_table_uploads(runner, cast(Any, ctx), num_reqs_padded=4)
    assert len(runner._unfenced_h2d_sources) == 2
    assert walk_calls[-1][0] is walk_calls[-2][0]
    assert walk_calls[-1][1] is not None


def test_kv_twin_groups_off_and_on(monkeypatch):
    monkeypatch.delenv("VLLM_TPU_KV_TWIN_GROUPS", raising=False)
    assert kv_twin_groups.patch_kv_cache_manager_for_twins() is None

    @dataclass
    class FakeSpec:
        block_size: int = 16
        head_size: int = 64  # layout field, ignored by _class_key

    class FakePool:
        def __init__(self):
            self.next_id = 1

        def get_new_blocks(self, n: int):
            ids = list(range(self.next_id, self.next_id + n))
            self.next_id += n
            return ids

    call_log: dict[int, list[str]] = {i: [] for i in range(4)}

    class FakeManager:
        def __init__(self, gid: int, pool: FakePool, block_size: int = 16):
            self.kv_cache_group_id = gid
            self.kv_cache_spec = FakeSpec(block_size=block_size, head_size=64 + gid)
            self.block_pool = pool
            self.req_to_blocks: dict[str, list[int]] = {}

        def remove_skipped_blocks(self, request_id, num_computed_tokens):
            call_log[self.kv_cache_group_id].append("remove_skipped_blocks")

        def get_num_blocks_to_allocate(
            self, request_id, num_tokens, new_computed_blocks
        ):
            call_log[self.kv_cache_group_id].append("get_num_blocks_to_allocate")
            have = len(self.req_to_blocks.get(request_id, ()))
            need = (num_tokens + self.kv_cache_spec.block_size - 1) // (
                self.kv_cache_spec.block_size
            )
            return max(0, need - have)

        def allocate_new_blocks(self, request_id, num_tokens):
            call_log[self.kv_cache_group_id].append("allocate_new_blocks")
            have = len(self.req_to_blocks.get(request_id, ()))
            need = (num_tokens + self.kv_cache_spec.block_size - 1) // (
                self.kv_cache_spec.block_size
            )
            if need <= have:
                return []
            blks = self.block_pool.get_new_blocks(need - have)
            self.req_to_blocks.setdefault(request_id, []).extend(blks)
            return blks

        def cache_blocks(self, request, num_computed_tokens):
            call_log[self.kv_cache_group_id].append("cache_blocks")

    class FakeCoordinator:
        def __init__(self, managers):
            self.single_type_managers = managers

        def remove_skipped_blocks(self, request_id, num_computed_tokens):
            for m in self.single_type_managers:
                m.remove_skipped_blocks(request_id, num_computed_tokens)

        def get_num_blocks_to_allocate(
            self, request_id, num_tokens, new_computed_blocks
        ):
            return sum(
                m.get_num_blocks_to_allocate(
                    request_id, num_tokens, new_computed_blocks
                )
                for m in self.single_type_managers
            )

        def allocate_new_blocks(self, request_id, num_tokens):
            return tuple(
                m.allocate_new_blocks(request_id, num_tokens)
                for m in self.single_type_managers
            )

        def cache_blocks(self, request, num_computed_tokens):
            for m in self.single_type_managers:
                m.cache_blocks(request, num_computed_tokens)

    pool = FakePool()
    managers = [FakeManager(i, pool) for i in range(4)]
    coord = FakeCoordinator(managers)
    tc = kv_twin_groups.install(coord)
    assert len(tc.classes) == 1

    # Need 1 block per group -> total 4; twins skipped for pure read query!
    assert coord.get_num_blocks_to_allocate("r1", 10, ([], [], [], [])) == 4
    assert len(call_log[0]) == 1
    assert all(len(call_log[i]) == 0 for i in range(1, 4))

    # Allocate 1 block -> rep mutates pool, so all 3 twins must also run.
    allocated = coord.allocate_new_blocks("r1", 10)
    assert all(len(g) == 1 for g in allocated)
    assert all(len(m.req_to_blocks["r1"]) == 1 for m in managers)

    # Next decode token still fits in block 0 -> rep does nothing, twins skipped.
    prev_skipped = tc.skipped
    allocated2 = coord.allocate_new_blocks("r1", 11)
    assert allocated2 == ([], [], [], [])
    assert tc.skipped == prev_skipped + 3


def test_sampling_copy_full_1d_and_2d_fallback(monkeypatch):
    monkeypatch.delenv("VLLM_TPU_SAMPLING_COPY_FULL", raising=False)
    assert sampling_copy_full.install() is False

    orig_calls = []

    def orig_copy_slice(src: torch.Tensor, dst: torch.Tensor, length: int):
        orig_calls.append((src.shape, dst.shape, length))
        dst[:length].copy_(src[:length])
        return dst[:length]

    wrapped = sampling_copy_full.make_copy_slice(orig_copy_slice, full=True)

    # 1-D same shape/dtype: copies full buffer, returns [:length] view.
    src_1d = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
    dst_1d = torch.zeros(4, dtype=torch.float32)
    l6_fskip.S.n = 0
    out = wrapped(src_1d, dst_1d, 2)
    assert out.tolist() == [1.0, 2.0]
    assert dst_1d.tolist() == [1.0, 2.0, 3.0, 4.0]
    assert orig_calls == []
    assert l6_fskip.S.n == 1

    # 2-D buffer: falls back to original slice copy.
    src_2d = torch.ones((4, 3), dtype=torch.float32)
    dst_2d = torch.zeros((4, 3), dtype=torch.float32)
    out_2d = wrapped(src_2d, dst_2d, 2)
    assert out_2d.shape == (2, 3)
    assert len(orig_calls) == 1
    assert l6_fskip.S.n == 2


def test_l6_fence_skip_off_and_on(monkeypatch):
    # Default OFF: never skips, still resets S.n.
    monkeypatch.delenv("VLLM_TPU_L6_FENCE_SKIP", raising=False)
    l6_ab._resolve()
    l6_ab.begin_step()
    l6_fskip.S.n = 0
    assert l6_fskip.skip() is False
    l6_fskip.S.n = 3
    assert l6_fskip.skip() is False
    assert l6_fskip.S.n == 0

    # Enabled ON (an L6 lever, read per step): skips iff the chunk was carried
    # and S.n == 0; both counters reset at every record site.
    monkeypatch.setenv("VLLM_TPU_L6_FENCE_SKIP", "1")
    l6_ab._resolve()
    l6_ab.begin_step()
    l6_fskip.S.n = 0
    assert l6_fskip.skip() is False  # not carried
    l6_fskip.S.carried = True
    l6_fskip.S.n = 0
    assert l6_fskip.skip() is True
    assert l6_fskip.S.carried is False
    l6_fskip.S.carried = True
    l6_fskip.S.n = 1
    assert l6_fskip.skip() is False
    assert l6_fskip.S.n == 0
    assert l6_fskip.S.carried is False

    # Runner _record_input_staging_fence integration.
    recorded = []

    class FakeEvent:
        def record(self):
            recorded.append(self)

    fake_tpu = SimpleNamespace(Event=FakeEvent)
    monkeypatch.setattr(torch, "tpu", fake_tpu, raising=False)

    runner = SimpleNamespace(
        _unfenced_h2d_sources=[],
        _fenced_h2d_sources=[],
        _input_staging_fence=None,
    )
    l6_fskip.S.n = 0
    l6_fskip.S.carried = True
    TPUModelRunner._record_input_staging_fence(runner)
    assert recorded == []
    assert runner._input_staging_fence is None

    # With an unfenced source, fence must be recorded.
    cb = Mock()
    runner._unfenced_h2d_sources.append((torch.zeros(1), cb))
    l6_fskip.S.n = 0
    l6_fskip.S.carried = True
    TPUModelRunner._record_input_staging_fence(runner)
    assert len(recorded) == 1
    assert runner._input_staging_fence is recorded[0]
    assert runner._unfenced_h2d_sources == []
    assert len(runner._fenced_h2d_sources) == 1
    assert l6_ab._state["counts"] == {
        "fskip.skip": 2,
        "fskip.rec_up": 2,
        "fskip.rec_nocarry": 1,
    }
    monkeypatch.delenv("VLLM_TPU_L6_FENCE_SKIP")
    l6_ab._resolve()
