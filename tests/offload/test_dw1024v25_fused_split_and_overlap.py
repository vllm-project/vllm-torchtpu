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
"""CPU tests for dw1024v25:
1. Fused Pallas unpack planning and segment mapping for row_split >= 1
   (TargetLanding zero-copy split buffer without full-buffer XLA relayout).
2. Fused draft+target landing sync (1 all_gather_object instead of 2) and
   elimination of redundant per-chunk landing syncs in _pump_stage3_owned_chunks.
3. overlap_stage3_load_drain support for request-owned split queues
   (_stage3_packed is None), with forward/no-forward and knob-off controls.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc
from vllm_torchtpu.distributed.kv_transfer.raiden import owned_packed
from vllm_torchtpu.kernels import staging_unpack as su
from vllm_torchtpu.offload import raiden_staging as rs


def _mm3_target_layout(num_blocks: int = 6737, row_split: int = 4) -> rs.StagingLayout:
    geoms = []
    for _ in range(60):
        geoms += [
            ((num_blocks, 16, 4, 1024), "uint8"),
            ((num_blocks, 17, 4, 128), "uint8"),
            ((num_blocks, 8, 128), "float32"),
        ]
    pools = tuple(
        rs.PoolGeometry(shape=s, dtype=d, itemsize=(4 if d == "float32" else 1))
        for s, d in geoms
    )
    rows = num_blocks // row_split
    return rs.StagingLayout(
        num_blocks=num_blocks,
        rows=rows,
        pools=pools,
        dma=False,
        row_split=row_split,
        staging_blocks=num_blocks,
    )


@pytest.mark.parametrize("row_split", [1, 4, 7, 14])
def test_plan_fused_unpack_accepts_mm3_row_split_and_exact_segments(row_split):
    layout = _mm3_target_layout(num_blocks=6737, row_split=row_split)
    assert layout.row_bytes == 4702208
    plan = su.plan_fused_unpack(layout)
    assert plan is not None
    assert len(plan) == 180

    # Verify exact byte-for-byte segment coverage on a synthetic split buffer.
    block_words = (layout.row_bytes // row_split) // su.WORD_ROW_BYTES
    total_words = layout.row_bytes // su.WORD_ROW_BYTES
    assert block_words * row_split == total_words

    # Create a logical row filled with unique 32-bit word-row ids and reshape to
    # physical split blocks `(row_split, block_words)`.
    logical = np.arange(total_words, dtype=np.int32)
    physical = logical.reshape(row_split, block_words)

    for p, off, pbytes in zip(plan, layout.offsets, layout.page_bytes):
        assert p.word * su.WORD_ROW_BYTES == off
        assert p.words * su.WORD_ROW_BYTES == pbytes
        reconstructed = np.full(p.words, -1, dtype=np.int32)
        rem = p.words
        w = p.word
        dst_off = 0
        segs = 0
        while rem > 0:
            seg = w // block_words
            sub = w % block_words
            take = min(rem, block_words - sub)
            reconstructed[dst_off : dst_off + take] = physical[seg, sub : sub + take]
            w += take
            dst_off += take
            rem -= take
            segs += 1
        assert segs in (1, 2)
        assert np.array_equal(reconstructed, logical[p.word : p.word + p.words])


def test_plan_fused_unpack_rejects_unaligned_row_split():
    # row_bytes = 4702208 = 9184 * 512; 3 does not divide 9184.
    base = _mm3_target_layout(num_blocks=64, row_split=1)
    bad = SimpleNamespace(
        num_blocks=base.num_blocks,
        pools=base.pools,
        offsets=base.offsets,
        row_bytes=base.row_bytes,
        dma=False,
        row_split=3,
    )
    assert su.plan_fused_unpack(bad) is None
    bad_zero = SimpleNamespace(**{**bad.__dict__, "row_split": 0})
    assert su.plan_fused_unpack(bad_zero) is None


def test_fused_unpack_env_toggle_and_row_split_enabled(monkeypatch):
    monkeypatch.setattr(rs, "_STAGING_FUSED_UNPACK", False)
    monkeypatch.delenv("TPU_RAIDEN_STAGING_FUSED_UNPACK", raising=False)
    layout = _mm3_target_layout(num_blocks=64, row_split=4)
    # Negative control: off by default.
    assert rs.staging_fused_unpack() is False
    assert rs._fused_unpack_fn(layout) is None

    # Positive: env var enables fused unpack even for row_split > 1.
    monkeypatch.setenv("TPU_RAIDEN_STAGING_FUSED_UNPACK", "1")
    assert rs.staging_fused_unpack() is True
    fn = rs._fused_unpack_fn(layout)
    assert fn is not None


def test_stage3_sync_landings_fuses_both_into_single_all_gather(monkeypatch):
    calls = []
    retired_flags = {"d1_r0": True, "d2_r0": False, "t1_r0": True, "t2_r0": True}
    monkeypatch.setattr(tc, "event_is_retired", lambda ev: retired_flags[ev])

    # Rank 1 reports d1 and t1 ready, but NOT t2 (negative control: t2 must stay held).
    def fake_all_gather(out, obj, group=None):
        calls.append(obj)
        out[0] = obj
        out[1] = (["d1"], ["t1"])

    monkeypatch.setattr(torch.distributed, "all_gather_object", fake_all_gather)

    w = object.__new__(tc.TPURaidenConnectorWorker)
    w._stage3_draft_landing = {"layer0": object()}
    w._stage3_draft_landing_free = [0, 1]
    w._stage3_draft_landing_retired = {"d1": [2, 3], "d2": [4, 5]}
    w._stage3_draft_landing_fences = {"d1": "d1_r0", "d2": "d2_r0"}

    tl = owned_packed.TargetLanding(10)
    r_t1 = tl.take("t1", [0, 1], draft_part="d1", owner=True)
    r_t2 = tl.take("t2", [2, 3], draft_part="d2", owner=True)
    assert len(r_t1) == 2 and len(r_t2) == 2
    tl.finish("t1", None, fence=lambda: "t1_r0")
    tl.finish("t2", None, fence=lambda: "t2_r0")
    w._stage3_target_landing = tl

    tp_group = SimpleNamespace(world_size=2, cpu_group="cpu-g")
    w._stage3_sync_landings(tp_group)

    # Exactly ONE collective for BOTH landings!
    assert len(calls) == 1
    assert calls[0] == (["d1"], ["t1", "t2"])
    # Draft d1 freed (prepended FIFO); d2 still waiting on local fence.
    assert w._stage3_draft_landing_free == [2, 3, 0, 1]
    assert "d2" in w._stage3_draft_landing_retired
    # Target t1 freed (common to both ranks); t2 stays held because rank 1 didn't retire it!
    assert tl.num_free() == 8


def test_pump_stage3_owned_chunks_skips_redundant_per_chunk_landing_sync():
    w = object.__new__(tc.TPURaidenConnectorWorker)
    w._stage3_pull_park_exempt = False
    w._stage3_draft_landing = {"layer0": object()}
    w._stage3_target_landing = owned_packed.TargetLanding(512)
    w._stage3_parked_status_probe = False
    w.tp_rank = 0
    w._stage3_chunk_inflight = {}
    w._stage3_chunked = {}

    sync_calls = 0

    def _sync(tp_group):
        nonlocal sync_calls
        sync_calls += 1

    w._stage3_sync_landings = _sync
    w._plan_stage3_owned_chunks = lambda now=0.0: (["c0", "c1", "c2"], [])
    w._stage3_fetch_watchdog_expired = lambda: []
    submit_sync_flags = []

    def _submit(cid, meta, *, tp_group, synchronous, dst_controller_address, sync_landings=True):
        submit_sync_flags.append((cid, sync_landings))

    w._submit_one_stage3_load = _submit

    fake_tp = SimpleNamespace(
        world_size=2,
        broadcast_object=lambda obj, src=0: obj,
    )
    meta = SimpleNamespace(src_controller_address="10.0.0.1:28000")
    w._stage3_owned_chunk_queue = [
        tc._Stage3QueuedChunk(f"c{i}", "parent", meta, "10.0.0.2:28000", fake_tp)
        for i in range(3)
    ]

    w._pump_stage3_owned_chunks()
    assert sync_calls == 1
    assert submit_sync_flags == [("c0", False), ("c1", False), ("c2", False)]


def test_overlap_stage3_load_drain_for_owned_chunk_queue(monkeypatch):
    def _make_worker():
        w = object.__new__(tc.TPURaidenConnectorWorker)
        w.is_producer = False
        w._stage3_packed = None
        w._stage3_tp_submits = {"c0"}
        w._stage3_owned_chunk_queue = [SimpleNamespace(chunk_id="c1")]
        w._stage3_pull_park_exempt = True
        w._stage3_pending_submits = {}
        w._stage3_owned_pumped_this_step = False
        w._stage3_load_drained_this_step = False
        events = []
        w._drain_stage3_submit_outcomes = lambda: events.append("drain_submits")
        w._pump_stage3_owned_chunks = lambda: events.append("pump_owned")
        w._settle_stage3_chunked_loads = lambda: events.append("settle")
        return w, events

    # 1. Negative control: knob OFF -> overlap hook is a no-op.
    monkeypatch.delenv("TPU_RAIDEN_STAGE3_OVERLAP_LOAD_DRAIN", raising=False)
    w_off, ev_off = _make_worker()
    w_off.overlap_stage3_load_drain(set())
    assert ev_off == []
    assert w_off._stage3_owned_pumped_this_step is False

    # 2. Positive: knob ON -> overlap drains submits + pumps owned chunks during forward.
    monkeypatch.setenv("TPU_RAIDEN_STAGE3_OVERLAP_LOAD_DRAIN", "1")
    w_on, ev_on = _make_worker()
    w_on.overlap_stage3_load_drain(set())
    assert ev_on == ["drain_submits", "pump_owned"]
    assert w_on._stage3_owned_pumped_this_step is True
