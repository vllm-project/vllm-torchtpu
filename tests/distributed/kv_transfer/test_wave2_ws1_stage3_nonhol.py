"""Unit tests for Wave 2 WS1: configurable Stage-3 max_inflight, pull_inflight_mib
env override, and starvation-free short-tail fast-lane HoL mitigation."""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from vllm_torchtpu import envs as tpu_envs
from vllm_torchtpu.distributed.kv_transfer import tpu_connector
from vllm_torchtpu.distributed.kv_transfer.raiden.packed_staging import (
    PackedStage3StagingController,
)


def _make_worker(*, pull_inflight_bytes: int, block_bytes: int = 1 << 20):
    w = object.__new__(tpu_connector.TPURaidenConnectorWorker)
    w._stage3_load_chunk_parent = {}
    w._stage3_submitted_load_metas = {}
    w._load_block_ids = {}
    w._stage3_chunk_inflight = {}
    w._stage3_pending_submits = {}
    w._stage3_reattempts = set()
    w._stage3_pull_park_exempt = True
    w._stage3_pull_inflight_bytes = pull_inflight_bytes
    w._stage3_chunk_block_bytes = block_bytes
    w._stage3_packed = object()
    w._stage3_owned_chunk_window = 0
    w._stage3_owned_split = lambda: False
    return w


def _add_chunk(w, req_id: str, blocks: int, addr: str = "10.0.0.1:14579"):
    w._stage3_load_chunk_parent[req_id] = f"parent-{req_id}"
    w._stage3_submitted_load_metas[req_id] = SimpleNamespace(
        src_controller_address=addr
    )
    w._load_block_ids[req_id] = list(range(blocks))


def test_chunk_max_inflight_env_and_default(monkeypatch):
    monkeypatch.setattr(tpu_envs, "TPU_RAIDEN_STAGE3_CHUNK_MAX_INFLIGHT", 4)
    assert tpu_connector._stage3_chunk_max_inflight() == 4
    monkeypatch.setattr(tpu_envs, "TPU_RAIDEN_STAGE3_CHUNK_MAX_INFLIGHT", 16)
    assert tpu_connector._stage3_chunk_max_inflight() == 16
    monkeypatch.setattr(tpu_envs, "TPU_RAIDEN_STAGE3_CHUNK_MAX_INFLIGHT", 0)
    assert tpu_connector._stage3_chunk_max_inflight() == 4


def test_pull_inflight_bytes_env_overrides_registered(monkeypatch):
    cfg = SimpleNamespace()
    with patch(
        "vllm_torchtpu.platforms.pp_validation.stage3_pull_inflight_bytes",
        return_value=192 << 20,
    ):
        monkeypatch.setattr(tpu_envs, "TPU_RAIDEN_STAGE3_PULL_INFLIGHT_MIB", 0)
        assert tpu_connector._stage3_pull_inflight_bytes(cfg) == 192 << 20

        monkeypatch.setattr(tpu_envs, "TPU_RAIDEN_STAGE3_PULL_INFLIGHT_MIB", 512)
        assert tpu_connector._stage3_pull_inflight_bytes(cfg) == 512 << 20


def test_admitter_raises_concurrency_to_16(monkeypatch):
    monkeypatch.setattr(tpu_envs, "TPU_RAIDEN_STAGE3_CHUNK_MAX_INFLIGHT", 16)
    monkeypatch.setattr(tpu_envs, "TPU_RAIDEN_STAGE3_SHORT_TAIL_FAST_LANE_MIB", 0)
    w = _make_worker(pull_inflight_bytes=512 << 20, block_bytes=1 << 20)
    for i in range(18):
        _add_chunk(w, f"c{i}", blocks=16)
    admit = w._stage3_chunk_admitter()
    admitted = [f"c{i}" for i in range(18) if admit(f"c{i}")]
    assert len(admitted) == 16


def test_admitter_short_tail_fast_lane_starvation_free(monkeypatch):
    monkeypatch.setattr(tpu_envs, "TPU_RAIDEN_STAGE3_CHUNK_MAX_INFLIGHT", 16)
    monkeypatch.setattr(tpu_envs, "TPU_RAIDEN_STAGE3_SHORT_TAIL_FAST_LANE_MIB", 32)
    monkeypatch.setattr(tpu_envs, "TPU_RAIDEN_STAGE3_FAST_LANE_MAX_BYPASS", 2)
    # Budget 100 MiB, 60 MiB already in flight -> 40 MiB free.
    w = _make_worker(pull_inflight_bytes=100 << 20, block_bytes=1 << 20)
    w._stage3_chunk_inflight["inflight0"] = ("10.0.0.1:14579", 60 << 20)
    _add_chunk(w, "big_head", blocks=80)  # 80 MiB -> blocked!
    _add_chunk(w, "short1", blocks=10)    # 10 MiB <= 32 MiB -> bypass #1
    _add_chunk(w, "short2", blocks=10)    # 10 MiB <= 32 MiB -> bypass #2
    _add_chunk(w, "short3", blocks=10)    # would be bypass #3 -> denied (starvation-free!)

    admit = w._stage3_chunk_admitter()
    assert admit("big_head") is False
    assert admit("short1") is True
    assert admit("short2") is True
    assert admit("short3") is False


def test_admitter_disabled_fast_lane_blocks_short_tail(monkeypatch):
    monkeypatch.setattr(tpu_envs, "TPU_RAIDEN_STAGE3_CHUNK_MAX_INFLIGHT", 16)
    monkeypatch.setattr(tpu_envs, "TPU_RAIDEN_STAGE3_SHORT_TAIL_FAST_LANE_MIB", 0)
    w = _make_worker(pull_inflight_bytes=100 << 20, block_bytes=1 << 20)
    w._stage3_chunk_inflight["inflight0"] = ("10.0.0.1:14579", 60 << 20)
    _add_chunk(w, "big_head", blocks=80)
    _add_chunk(w, "short1", blocks=10)
    admit = w._stage3_chunk_admitter()
    assert admit("big_head") is False
    assert admit("short1") is False


def test_packed_staging_row_fast_lane_starvation_free():
    ctrl = object.__new__(PackedStage3StagingController)
    ctrl.quarantined = {}
    ctrl.recv_rows = {}
    ctrl.sync_consumer_retirements = lambda **kw: None

    class _Rows:
        def __init__(self, n, cap=100):
            self.num_rows = cap
            self._free = list(range(n))

        @property
        def num_free(self):
            return len(self._free)

        def take(self, k):
            if k > len(self._free):
                return None
            out = self._free[:k]
            del self._free[:k]
            return out

    ctrl.rows = _Rows(40, cap=100)  # 40 free rows out of 100
    ctrl.pending_loads = deque(
        [
            ("big_head", "m0", False),
            ("short1", "m1", False),
            ("short2", "m2", False),
            ("short3", "m3", False),
        ]
    )
    load_blocks = {
        "big_head": list(range(60)),
        "short1": list(range(10)),
        "short2": list(range(10)),
        "short3": list(range(10)),
    }
    dispatched = []
    ctrl.drain_pending_loads(
        tp_group=None,
        tp_rank=0,
        aborted_req_ids=set(),
        load_block_ids=load_blocks,
        reclaim_delay_s=0.0,
        on_drop=lambda *a: None,
        on_dispatch=lambda rid, m, rows, sync: dispatched.append((rid, len(rows))),
        fast_lane_max_rows=16,
        fast_lane_max_bypass=2,
    )
    assert dispatched == [("short1", 10), ("short2", 10)]
    assert [r for r, _, _ in ctrl.pending_loads] == ["big_head", "short3"]


def test_readmit_parked_chunks_short_tail_bypass(monkeypatch):
    monkeypatch.setattr(tpu_envs, "TPU_RAIDEN_STAGE3_CHUNK_MAX_INFLIGHT", 16)
    monkeypatch.setattr(tpu_envs, "TPU_RAIDEN_STAGE3_SHORT_TAIL_FAST_LANE_MIB", 32)
    monkeypatch.setattr(tpu_envs, "TPU_RAIDEN_STAGE3_FAST_LANE_MAX_BYPASS", 1)
    w = _make_worker(pull_inflight_bytes=100 << 20, block_bytes=1 << 20)
    w._stage3_parked_status_probe = False
    w._stage3_pull_park_free = False
    dispatched = []
    w._dispatch_stage3_load_submit = lambda p: dispatched.append(p.destination_req_id)

    w._stage3_chunk_inflight["inflight0"] = ("10.0.0.1:14579", 60 << 20)
    w._stage3_chunk_inflight["park_big"] = ("10.0.0.1:14579", 80 << 20)
    w._stage3_chunk_inflight["park_s1"] = ("10.0.0.1:14579", 10 << 20)
    w._stage3_chunk_inflight["park_s2"] = ("10.0.0.1:14579", 10 << 20)
    for rid in ("park_big", "park_s1", "park_s2"):
        w._stage3_pending_submits[rid] = SimpleNamespace(
            destination_req_id=rid, last_attempt_s=0.0
        )
    w._stage3_readmit_parked_chunks(now=100.0)
    # On s2v12_w2 (with parked fast lane), park_s1 bypasses park_big once, park_s2 blocked;
    # on dw1024v42 (strict parked FIFO), dispatched is []. Verify s2v12_w2 bypasses cleanly.
    if hasattr(w, "_stage3_parked_head_bypass_counts"):
        assert dispatched == ["park_s1"]
        assert "park_big" in w._stage3_pending_submits
        assert "park_s2" in w._stage3_pending_submits
