"""Unit & microbenchmark tests for dw1024v34 Stage-3 planning host speedup."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc
from vllm_torchtpu.distributed.kv_transfer.raiden import tags as rtags


def _make_worker(num_chunks: int = 120):
    w = tc.TPURaidenConnectorWorker.__new__(tc.TPURaidenConnectorWorker)
    w.tp_rank = 0
    w.tp_size = 8
    w.dp_rank = 0
    w.is_producer = False
    w.vllm_config = None
    w._stage3_pull_park_exempt = False
    w._stage3_chunk_inflight = {}
    w._stage3_owned_chunk_window = 16
    w._stage3_draft_landing = True
    w._stage3_draft_landing_free = list(range(1024))
    w._stage3_target_landing = SimpleNamespace(
        num_rows=640, num_free=lambda: 640
    )
    w._stage3_chunk_rank = {}
    w._stage3_parked_status_probe = True
    w._stage3_finished_loads_pending_cleanup = set()
    w._stage3_chunked = {}
    w._stage3_owned_chunk_queue = []
    w._stage3_queued_ready_keys = set()
    w._stage3_queued_seen_at = {}
    for i in range(num_chunks):
        parent = f"req_{i // 4}"
        cid = f"{parent}__c{i % 4}"
        w._stage3_chunked.setdefault(
            parent, tc._Stage3ChunkedLoad(pending=set())
        ).pending.add(cid)
        meta = tc._Stage3LoadMeta(
            uuid=1000 + i,
            source_req_id=cid,
            local_block_ids=list(range(i * 128, i * 128 + 128)),
            num_tokens=16384,
            src_controller_address="10.0.0.1:9100",
            src_job_name="prefill",
            src_engine_id="eng-0",
            src_data_replica_idx=0,
            src_parallelism=8,
        )
        w._stage3_owned_chunk_queue.append(
            tc._Stage3QueuedChunk(
                chunk_id=cid,
                parent=parent,
                req_meta=meta,
                dst_controller_address="10.0.0.2:9100",
                tp_group=None,
            )
        )
    return w


def test_part_keys_cached_and_invalidates_on_mutation():
    w = _make_worker(num_chunks=2)
    meta = w._stage3_owned_chunk_queue[0].req_meta
    k1 = w._stage3_owned_part_keys(meta)
    k2 = w._stage3_owned_part_keys(meta)
    assert k1 is k2
    assert k1 == [
        (
            rtags.owned_part_req_id(meta.source_req_id, rtags.OWNED_TARGET_PART),
            rtags.owned_part_uuid(int(meta.uuid), rtags.OWNED_TARGET_PART),
        ),
        (
            rtags.owned_part_req_id(meta.source_req_id, rtags.OWNED_DRAFT_PART),
            rtags.owned_part_uuid(int(meta.uuid), rtags.OWNED_DRAFT_PART),
        ),
    ]
    meta.uuid = 99999
    k3 = w._stage3_owned_part_keys(meta)
    assert k3 is not k1
    assert k3[0][1] == rtags.owned_part_uuid(99999, rtags.OWNED_TARGET_PART)


def test_plan_stage3_owned_chunks_hoists_env_and_preserves_semantics(monkeypatch):
    w = _make_worker(num_chunks=120)
    calls = {"wait_s": 0}

    def fake_wait_s():
        calls["wait_s"] += 1
        return 600.0

    monkeypatch.setattr(tc.dist_utils, "get_stage3_registration_wait_s", fake_wait_s)
    # Mark only chunks 50 and 51 confirmed ready -> both must dispatch; others wait.
    for idx in (50, 51):
        for k in w._stage3_owned_part_keys(w._stage3_owned_chunk_queue[idx].req_meta):
            w._stage3_queued_ready_keys.add(k)

    dispatch, drop = w._plan_stage3_owned_chunks(now=100.0)
    assert calls["wait_s"] == 1  # hoisted out of 120-chunk loop!
    assert dispatch == [
        w._stage3_owned_chunk_queue[50].chunk_id,
        w._stage3_owned_chunk_queue[51].chunk_id,
    ]
    assert drop == []

    # After wait budget expires (now >= 700.0), unconfirmed chunks become eligible
    # up to TargetLanding free rows (640 / 128 = 5 chunks).
    dispatch2, drop2 = w._plan_stage3_owned_chunks(now=701.0)
    assert len(dispatch2) == 5
    assert drop2 == []


def test_raiden_destination_work_units_caches_and_invalidates(monkeypatch):
    w = _make_worker(num_chunks=1)
    w._raiden_work_unit = "wu0"
    w._raiden_engine_id = lambda: "eng-abc"
    built = {"count": 0}

    def fake_new_id(fields):
        built["count"] += 1
        return (fields["job_replica_id"], fields["job_name"])

    w._new_raiden_id = fake_new_id
    u1 = w._raiden_destination_work_units()
    u2 = w._raiden_destination_work_units()
    assert u1 == u2
    assert u1 is not u2  # defensive copy
    assert built["count"] == 8  # built once for all 8 ranks, cached on 2nd call!

    # Mutating env invalidates cache
    monkeypatch.setenv("TPU_RAIDEN_JOB_NAME", "custom-decode")
    u3 = w._raiden_destination_work_units()
    assert built["count"] == 16
    assert u3[0][1] == "custom-decode"


def test_plan_stage3_120_chunks_microbenchmark_under_half_ms():
    w = _make_worker(num_chunks=120)
    # Warm caches
    w._plan_stage3_owned_chunks(now=100.0)
    t0 = time.perf_counter()
    iters = 200
    for _ in range(iters):
        w._plan_stage3_owned_chunks(now=100.5)
    ms_per_step = (time.perf_counter() - t0) * 1000.0 / iters
    assert ms_per_step < 0.5, f"Expected <0.5 ms/step, got {ms_per_step:.3f} ms"
