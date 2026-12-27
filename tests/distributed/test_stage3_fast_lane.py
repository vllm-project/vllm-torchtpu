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
"""Unit tests for starvation-free P1 Stage-3 Short-Tail Fast-Lane HoL mitigation."""

from collections import deque
from types import SimpleNamespace

from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc
from vllm_torchtpu.distributed.kv_transfer.raiden.packed_staging import (
    PackedStage3StagingController,
)
from vllm_torchtpu.offload.raiden_staging import StagingRows

_MIB = 1 << 20


def _fake_worker(inflight_mib: int, inflight_used: list[tuple[str, int]], block_mib: int = 10):
    w = tc.TPURaidenConnectorWorker.__new__(tc.TPURaidenConnectorWorker)
    w._stage3_pull_inflight_bytes = inflight_mib * _MIB
    w._stage3_pull_park_exempt = False
    w._stage3_pending_submits = {}
    w._stage3_reattempts = set()
    w._stage3_chunk_inflight = {
        rid: ("prefill:14579", mb * _MIB) for rid, mb in inflight_used
    }
    w._stage3_chunk_block_bytes = block_mib * _MIB
    w._stage3_load_chunk_parent = {}
    w._stage3_submitted_load_metas = {}
    w._load_block_ids = {}
    return w


def _add_chunk(w, rid: str, num_blocks: int, addr: str = "prefill:14579"):
    w._stage3_load_chunk_parent[rid] = rid.split(".")[0]
    w._stage3_submitted_load_metas[rid] = SimpleNamespace(
        src_controller_address=addr
    )
    w._load_block_ids[rid] = list(range(num_blocks))


def test_chunk_admitter_negative_control_default_fifo_blocks_short_tails(monkeypatch):
    """Negative control: with fast-lane disabled (default 0), a blocked big head
    continues to hold back all short-tail chunks behind it."""
    monkeypatch.delenv("TPU_RAIDEN_STAGE3_SHORT_TAIL_FAST_LANE_MIB", raising=False)
    w = _fake_worker(inflight_mib=192, inflight_used=[("inflight0", 100)], block_mib=10)
    _add_chunk(w, "big.c0", 12)   # 120 MiB -> doesn't fit in remaining 92 MiB
    _add_chunk(w, "small1.c0", 2) # 20 MiB -> would fit, but blocked under FIFO
    _add_chunk(w, "small2.c0", 2)

    admit = w._stage3_chunk_admitter()
    assert admit("big.c0") is False
    assert admit("small1.c0") is False
    assert admit("small2.c0") is False


def test_chunk_admitter_fast_lane_admits_short_tails_with_anti_starvation(monkeypatch):
    """Positive + anti-starvation test: short-tail chunks bypass a blocked large
    head up to max_bypass times, then freeze so the head cannot starve."""
    monkeypatch.setenv("TPU_RAIDEN_STAGE3_SHORT_TAIL_FAST_LANE_MIB", "32")
    monkeypatch.setenv("TPU_RAIDEN_STAGE3_FAST_LANE_MAX_BYPASS", "2")
    w = _fake_worker(inflight_mib=192, inflight_used=[("inflight0", 100)], block_mib=10)
    _add_chunk(w, "big.c0", 12)    # 120 MiB > remaining 92 MiB
    _add_chunk(w, "med.c0", 4)     # 40 MiB > 32 MiB fast lane -> must NOT bypass
    _add_chunk(w, "small1.c0", 2)  # 20 MiB <= 32 MiB -> bypass #1
    _add_chunk(w, "small2.c0", 2)  # 20 MiB <= 32 MiB -> bypass #2
    _add_chunk(w, "small3.c0", 2)  # 20 MiB -> blocked by anti-starvation cap=2

    admit = w._stage3_chunk_admitter()
    assert admit("big.c0") is False
    assert admit("med.c0") is False
    assert admit("small1.c0") is True
    assert admit("small2.c0") is True
    assert admit("small3.c0") is False
    assert w._stage3_head_bypass_counts["big.c0"] == 2

    # Next drain pass: even with headroom, small3 STILL cannot starve big.c0.
    admit2 = w._stage3_chunk_admitter()
    assert admit2("big.c0") is False
    assert admit2("small3.c0") is False

    # Once inflight drains, big.c0 is immediately admitted & counter cleaned up.
    w._stage3_chunk_inflight.clear()
    admit3 = w._stage3_chunk_admitter()
    assert admit3("big.c0") is True
    assert "big.c0" not in w._stage3_head_bypass_counts


def test_packed_staging_drain_row_fast_lane_and_no_byte_budget_leak():
    """Staging-row fast-lane bypasses a row-blocked large head without calling
    admit() on the row-blocked head (zero byte-budget pollution) and enforces
    anti-starvation."""
    ctrl = PackedStage3StagingController.__new__(PackedStage3StagingController)
    ctrl.rows = StagingRows(32)
    # Take 20 rows -> 12 free rows remain.
    ctrl.rows.take(20)
    ctrl.quarantined = {}
    ctrl.recv_rows = {}
    ctrl.unpacked_reqs = set()
    ctrl.local_retired = {}
    ctrl.sync_consumer_retirements = lambda **kw: None
    ctrl.pending_loads = deque([
        ("big", SimpleNamespace(source_req_id="big", uuid=1), False),
        ("s1", SimpleNamespace(source_req_id="s1", uuid=2), False),
        ("s2", SimpleNamespace(source_req_id="s2", uuid=3), False),
        ("s3", SimpleNamespace(source_req_id="s3", uuid=4), False),
    ])
    load_blocks = {
        "big": list(range(24)), # needs 24 rows > 12 free
        "s1": list(range(4)),   # 4 rows <= 4 fast_lane_max_rows
        "s2": list(range(4)),   # 4 rows -> bypass #2
        "s3": list(range(4)),   # 4 rows -> stopped by max_bypass=2
    }

    # Negative control: fast_lane_max_rows=0 stops immediately at big.
    admitted_calls: list[str] = []
    dispatched: list[str] = []
    out_legacy = ctrl.drain_pending_loads(
        tp_group=None,
        tp_rank=0,
        aborted_req_ids=set(),
        load_block_ids=load_blocks,
        reclaim_delay_s=60.0,
        on_drop=lambda *a: None,
        on_dispatch=lambda rid, *a: dispatched.append(rid),
        admit=lambda rid: (admitted_calls.append(rid), True)[1],
        fast_lane_max_rows=0,
    )
    assert out_legacy == set()
    assert dispatched == []
    # big was row-blocked before admit() was even called -> zero byte pollution!
    assert admitted_calls == []

    # Positive control: fast_lane_max_rows=4, max_bypass=2 dispatches s1 & s2 only!
    out_fast = ctrl.drain_pending_loads(
        tp_group=None,
        tp_rank=0,
        aborted_req_ids=set(),
        load_block_ids=load_blocks,
        reclaim_delay_s=60.0,
        on_drop=lambda *a: None,
        on_dispatch=lambda rid, *a: dispatched.append(rid),
        admit=lambda rid: (admitted_calls.append(rid), True)[1],
        fast_lane_max_rows=4,
        fast_lane_max_bypass=2,
    )
    assert out_fast == {"s1", "s2"}
    assert dispatched == ["s1", "s2"]
    assert admitted_calls == ["s1", "s2"]
    assert [e[0] for e in ctrl.pending_loads] == ["big", "s3"]
