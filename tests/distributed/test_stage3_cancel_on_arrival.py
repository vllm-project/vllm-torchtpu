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
"""stage3_cancel_on_arrival: a decode cancels the producer's chunks inside
a waiting request's local prefix hit when the request arrives (not when it
is scheduled), and the producer's status probe drops those still-unpacked
head chunks (no pack, source pages freed)."""

import math
import threading
from types import SimpleNamespace

from vllm.v1.request import RequestStatus

from tests.distributed.raiden_test_utils import minimax_m3_vllm_config
from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc
from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
    TPUConnectorMetadata,
)

from .test_raiden_stage3_chunked_pull import SRC, _configure_env, _Consumer, _meta
from .test_stage3_pull_chunks import _registered, _send, _settle, _skip_head_stage

MIB = 1 << 20
CHUNK = 2048  # two 1024-token destination blocks (128-token pages x DCP 8)


def test_knob():
    def cfg(extra):
        return SimpleNamespace(
            kv_transfer_config=SimpleNamespace(
                kv_connector=tc._RAIDEN_CONNECTOR_NAME,
                kv_connector_extra_config=extra,
            )
        )

    assert tc._stage3_cancel_on_arrival(cfg({"stage3_cancel_on_arrival": True}))
    assert not tc._stage3_cancel_on_arrival(cfg({"stage3_cancel_on_arrival": 1}))
    assert not tc._stage3_cancel_on_arrival(cfg({}))


# -- decode scheduler ---------------------------------------------------------


def _decode_sched(monkeypatch, *, knob=True):
    _configure_env(monkeypatch)
    monkeypatch.setattr(tc, "_stage3_pull_inflight_bytes", lambda _c: 32 * MIB)
    cfg = minimax_m3_vllm_config(is_producer=False, dcp_size=8, packed_staging_rows=64)
    if knob:
        cfg.kv_transfer_config.kv_connector_extra_config[
            "stage3_cancel_on_arrival"
        ] = True
    return tc.TPURaidenConnectorScheduler(cfg)


def _params(num_tokens=9000, uuid=500):
    return {
        "req_id": "src-1",
        "uuid": uuid,
        "num_tokens": num_tokens,
        "src_controller_address": SRC,
        "src_job_name": "prefill",
        "src_engine_id": "prefill-engine",
        "src_data_replica_idx": 0,
        "src_parallelism": 8,
        "dst_tp_size": 8,
        "dst_dcp_size": 8,
        "dst_interleave_size": 128,
        "stage3_chunk_tokens": CHUNK,
        "stage3_chunk_count": -(-num_tokens // CHUNK),
    }


def _request(req_id="dst-1", **kwargs):
    return SimpleNamespace(
        request_id=req_id,
        status=RequestStatus.WAITING,
        num_computed_tokens=0,
        num_prompt_tokens=9001,
        kv_transfer_params=_params(**kwargs),
    )


class _Sched:
    """The vLLM scheduler surface the probe reads."""

    def __init__(self, hits):
        self.waiting = []
        self.kv_cache_manager = SimpleNamespace()
        self.hits = hits
        self.lookups = []

    def _get_local_prefix_cache_hit(self, request):
        self.lookups.append(request.request_id)
        return None, self.hits[request.request_id], 0, False


def test_decode_cancels_head_chunks_on_arrival_once(monkeypatch):
    sched = _decode_sched(monkeypatch)
    vsched = _Sched({"dst-1": 5 * 1024, "dst-2": 1024})
    sched.attach_arrival_scheduler(vsched)
    vsched.waiting = [_request("dst-1"), _request("dst-2", uuid=900)]
    meta = sched.build_connector_meta(None)
    # 5120-token hit: chunks 0, 1 (tokens < 4096) are wholly inside it.
    assert list(meta.stage3_arrival_cancels) == ["dst-1"]
    cancel = meta.stage3_arrival_cancels["dst-1"]
    assert cancel.release_only and cancel.release_chunks == 2
    assert cancel.source_req_id == "src-1" and cancel.uuid == 500
    assert cancel.chunk_tokens == CHUNK and cancel.src_controller_address == SRC
    assert not meta.reqs_to_load
    assert sched._stage3_arrival_cut == {"dst-1": 2 * CHUNK}
    # Probed once: a later pass sends nothing again.
    meta = sched.build_connector_meta(None)
    assert not meta.stage3_arrival_cancels
    assert vsched.lookups == ["dst-1", "dst-2"]


def test_decode_full_hit_cancels_every_chunk(monkeypatch):
    sched = _decode_sched(monkeypatch)
    vsched = _Sched({"dst-1": 9 * 1024})
    sched.attach_arrival_scheduler(vsched)
    vsched.waiting = [_request("dst-1", num_tokens=8192)]
    meta = sched.build_connector_meta(None)
    assert meta.stage3_arrival_cancels["dst-1"].release_chunks == 4
    assert sched._stage3_arrival_cut == {"dst-1": 8192}


def test_decode_skips_unchunked_processed_and_non_waiting(monkeypatch):
    sched = _decode_sched(monkeypatch)
    vsched = _Sched({"a": 8192, "b": 8192, "c": 8192})
    sched.attach_arrival_scheduler(vsched)
    a, b, c = _request("a"), _request("b"), _request("c")
    del a.kv_transfer_params["stage3_chunk_tokens"]
    b.kv_transfer_params["_remote_kv_processed"] = True
    c.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    vsched.waiting = [a, b, c]
    assert not sched.build_connector_meta(None).stage3_arrival_cancels
    assert vsched.lookups == []


def test_decode_knob_off_attaches_nothing(monkeypatch):
    sched = _decode_sched(monkeypatch, knob=False)
    vsched = _Sched({"dst-1": 8192})
    sched.attach_arrival_scheduler(vsched)
    vsched.waiting = [_request("dst-1")]
    assert sched._arrival_scheduler is None
    assert not sched.build_connector_meta(None).stage3_arrival_cancels


def test_attach_reaches_the_raiden_child_of_a_multi_connector(monkeypatch):
    sched = _decode_sched(monkeypatch)
    vsched = _Sched({})
    vsched.connector = SimpleNamespace(
        _connectors=[SimpleNamespace(connector_scheduler=sched)]
    )
    tc.attach_stage3_chunk_free(vsched)
    assert sched._arrival_scheduler is vsched


def test_decode_schedule_time_pull_after_arrival_cancel(monkeypatch):
    """Hit still >= the cancelled extent: the normal suffix pull."""
    sched = _decode_sched(monkeypatch)
    vsched = _Sched({"dst-1": 5 * 1024})
    sched.attach_arrival_scheduler(vsched)
    req = _request("dst-1")
    vsched.waiting = [req]
    sched.build_connector_meta(None)
    assert sched.get_num_new_matched_tokens(req, 5 * 1024) == (9000 - 5120, True)
    assert sched.get_num_new_matched_tokens(req, 4096) == (9000 - 4096, True)


def test_decode_evicted_hit_falls_back_to_local_compute(monkeypatch):
    """The hit shrank below the chunks cancelled on arrival: they cannot be
    pulled any more, so nothing is pulled (the request computes its suffix
    and the zero-load path releases the producer's other chunks)."""
    sched = _decode_sched(monkeypatch)
    vsched = _Sched({"dst-1": 5 * 1024})
    sched.attach_arrival_scheduler(vsched)
    req = _request("dst-1")
    vsched.waiting = [req]
    sched.build_connector_meta(None)
    assert sched.get_num_new_matched_tokens(req, 3 * 1024) == (0, False)
    assert sched._arrival_stats["fallbacks"] == 1
    # The request finishing clears its arrival state.
    req.status = RequestStatus.FINISHED_ABORTED
    sched.request_finished(req, [])
    assert "dst-1" not in sched._stage3_arrival_cut
    assert "dst-1" not in sched._stage3_arrival_seen


# -- decode worker ------------------------------------------------------------


def test_worker_sends_the_arrival_cancel_keys(monkeypatch):
    c = _Consumer(monkeypatch)
    meta = TPUConnectorMetadata()
    meta.stage3_arrival_cancels["dst-1"] = tc._Stage3LoadMeta(
        uuid=500,
        source_req_id="src-1",
        local_block_ids=[],
        num_tokens=9000,
        src_controller_address=SRC,
        src_job_name="prefill",
        src_engine_id="prefill-engine",
        src_data_replica_idx=0,
        src_parallelism=8,
        release_only=True,
        chunk_tokens=CHUNK,
        release_chunks=2,
    )
    c.worker.process_send_load(meta)
    assert c.released == [("dst-1", [("src-1.c0", 500), ("src-1.c1", 501)])]
    assert not c.issued


# -- producer -----------------------------------------------------------------


def _arrival_stage(monkeypatch, *, knob=True):
    last, gated, terminals, packed, events = _skip_head_stage(monkeypatch)
    if knob:
        orig = tc.raiden_connector_extra_config
        monkeypatch.setattr(
            tc,
            "raiden_connector_extra_config",
            lambda c: {**(orig(c) or {}), "stage3_cancel_on_arrival": True},
        )
    monkeypatch.setattr(tc.dist_utils, "get_stage3_status_probe_s", lambda: 1e-9)
    queried = []

    def status(keys):
        queried.append([k for k, _ in keys])
        return [
            tc._STAGE3_REGISTRY_STATUS_CANCELLED if k in gated.cancelled_keys else 2
            for k, _ in keys
        ]

    gated.cancelled_keys = set()
    gated.get_request_block_status = status
    return last, gated, terminals, packed, events, queried


def _head_queries(queried, registered=("r0.c4", "r0.c3")):
    """The unpacked-chunk probe's queries (not the registration probe's)."""
    return [keys for keys in queried if not set(keys) <= set(registered)]


def _probe(last, rounds=6):
    """Probe rounds: chunk 0, then one binary-search step per round."""
    for _ in range(rounds):
        last.get_finished(set())
        _settle(last)
        job = last.__dict__.get("_stage3_head_probe_job")
        if job is not None:
            job[0].result(timeout=10)


def test_producer_drops_a_partly_cancelled_unpacked_head(monkeypatch):
    """5 chunks, W=2, tail first: c4, c3 packed. The decode cancelled c0, c1
    on arrival: they are dropped unpacked at once; only c2 is packed later."""
    last, gated, terminals, packed, events, queried = _arrival_stage(monkeypatch)
    free_before = packed.rows.num_free
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(5120)}))
    _settle(last)
    assert _registered(gated) == ["r0.c4", "r0.c3"]
    gated.cancelled_keys = {"r0.c0", "r0.c1"}
    _probe(last)
    # Chunk 0, then the binary search over the unpacked positions 2..4.
    assert _head_queries(queried) == [["r0.c0"], ["r0.c1"], ["r0.c2"]]
    assert [(e["source"], e["cancelled_chunk"], e["dropped"]) for e in events] == [
        ("arrival", 1, 2)
    ]
    record = last._stage3_chunked_sends["r0"]
    assert {3, 4} <= record.terminal
    assert {"r0.c0", "r0.c1"} <= set(last._stage3_terminal_sends)
    assert packed.pending_sends  # c2 still to pack
    # c4, c3 pulled: the window packs c2 only, and the send leaves the queue.
    terminals["done"] = ["r0.c4", "r0.c3"]
    last.get_finished(set())
    _settle(last)
    last.get_finished(set())
    _settle(last)
    assert _registered(gated) == ["r0.c4", "r0.c3", "r0.c2"]
    assert not packed.pending_sends and not packed.pending_chunk_next
    terminals["done"] = ["r0.c2"]
    done, _ = last.get_finished(set())
    assert done == {"r0"}
    assert packed.rows.num_free == free_before
    assert not last._stage3_chunked_sends


def test_producer_drops_every_unpacked_chunk_when_all_cancelled(monkeypatch):
    last, gated, terminals, packed, events, _ = _arrival_stage(monkeypatch)
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(5120)}))
    _settle(last)
    gated.cancelled_keys = {"r0.c0", "r0.c1", "r0.c2"}
    _probe(last)
    assert [(e["source"], e["dropped"]) for e in events] == [("arrival", 3)]
    assert not packed.pending_sends
    terminals["done"] = ["r0.c4", "r0.c3"]
    done, _ = last.get_finished(set())
    assert done == {"r0"}
    assert _registered(gated) == ["r0.c4", "r0.c3"]


def test_producer_nothing_cancelled_is_unchanged(monkeypatch):
    last, gated, terminals, packed, events, queried = _arrival_stage(monkeypatch)
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(5120)}))
    _settle(last)
    _probe(last)
    assert events == [] and packed.pending_sends
    # Only chunk 0 is ever queried while it is not cancelled.
    head = _head_queries(queried)
    assert head and all(keys == ["r0.c0"] for keys in head)


def test_producer_knob_off_never_queries_unpacked_chunks(monkeypatch):
    last, gated, terminals, packed, events, queried = _arrival_stage(
        monkeypatch, knob=False
    )
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(5120)}))
    _settle(last)
    gated.cancelled_keys = {"r0.c0", "r0.c1"}
    _probe(last)
    assert events == []
    assert not any("r0.c0" in keys for keys in queried)


# -- fix v2: bounded producer probe, release lane -----------------------------


class _ProbeWorker:
    """A producer with N partly packed chunked sends (tail first) and the
    registry status probe faked: records the keys queried and the cuts."""

    def __init__(self, monkeypatch, *, sends=20, chunks=150, next_k=2, tail_first=True):
        monkeypatch.setattr(tc, "_stage3_chunk_tail_first", lambda _c: tail_first)
        monkeypatch.setattr(tc, "_stage3_skip_head_drop", lambda _c: True)
        monkeypatch.setattr(tc, "_stage3_cancel_on_arrival", lambda _c: True)
        monkeypatch.setattr(tc, "_stage3_status_probe_s", lambda _c: 1e-9)
        w = object.__new__(tc.TPURaidenConnectorWorker)
        w.vllm_config = SimpleNamespace(cache_config=SimpleNamespace(block_size=128))
        w._stage3_pull_chunk_tokens = CHUNK
        w._stage3_chunk_staging = 2
        w._stage3_async_cleanup = False
        w._stage3_chunked_sends = {}
        self.ctl = SimpleNamespace(pending_send_ids=[], pending_chunk_next={})
        for i in range(sends):
            base = f"b{i}"
            uuid = 1000 * (i + 1)
            w._stage3_chunked_sends[base] = tc._Stage3ChunkedSend(
                uuid=uuid,
                local_block_ids=(),
                num_tokens=chunks * CHUNK,
                chunk_ids=tuple(
                    w._stage3_chunk_geometry(base, uuid, chunks * CHUNK, k)[0]
                    for k in range(chunks)
                ),
            )
            self.ctl.pending_send_ids.append(base)
            self.ctl.pending_chunk_next[base] = next_k
        monkeypatch.setattr(w, "_stage3_packed_ctls", lambda: [self.ctl])
        self.cuts = []
        monkeypatch.setattr(
            w,
            "_stage3_cut_unpacked_head",
            lambda base, uuid, k: self.cuts.append((base, uuid, k)),
        )
        self.queried = []
        self.cancelled = set()

        def status(keys):
            self.queried.append(list(keys))
            return [
                tc._STAGE3_REGISTRY_STATUS_CANCELLED if k in self.cancelled else 2
                for k in keys
            ]

        self.facade = SimpleNamespace(get_request_block_status=status)
        self.worker = w
        self.now = 0.0

    def round(self):
        self.now += 1.0
        self.worker._probe_stage3_unpacked_heads(self.facade, self.now)
        job = self.worker.__dict__.get("_stage3_head_probe_job")
        if job is not None:
            job[0].result(timeout=10)


def test_head_probe_keys_bounded(monkeypatch):
    n = 150
    p = _ProbeWorker(monkeypatch, sends=20, chunks=n, next_k=2)
    p.round()
    # One key per send, chunk 0's (staging position n-1, tail first).
    assert len(p.queried) == 1 and len(p.queried[0]) == 20
    assert {key for key, _ in p.queried[0]} == {f"b{i}.c0" for i in range(20)}
    # The decode cancelled chunks 0..39 of send 3: positions n-40.. .
    p.cancelled = {(f"b3.c{c}", 4000 + c) for c in range(40)}
    rounds = 0
    while not p.cuts and rounds < 20:
        p.round()
        rounds += 1
        assert len(p.queried[-1]) <= tc._STAGE3_HEAD_PROBE_MAX_KEYS
        assert sum(1 for key, _ in p.queried[-1] if key.startswith("b3.")) <= 1
    assert p.cuts == [("b3", 4000, n - 40)]
    assert rounds <= math.ceil(math.log2(n)) + 1
    # A converged search leaves the probe; nothing else was touched.
    assert not p.worker._stage3_head_search


def test_head_probe_caps_and_rotates(monkeypatch):
    p = _ProbeWorker(monkeypatch, sends=100, chunks=8, next_k=1)
    p.round()
    p.round()
    assert [len(q) for q in p.queried] == [64, 64]
    seen = {key for q in p.queried for key, _ in q}
    assert seen == {f"b{i}.c0" for i in range(100)}


def test_probe_keys_use_record_chunk_ids(monkeypatch):
    for tail_first in (True, False):
        p = _ProbeWorker(
            monkeypatch, sends=1, chunks=7, next_k=0, tail_first=tail_first
        )
        w = p.worker
        record = w._stage3_chunked_sends["b0"]
        for k in range(7):
            geometry = w._stage3_chunk_geometry("b0", record.uuid, 7 * CHUNK, k)
            assert w._stage3_head_probe_key("b0", record, k) == geometry[:2]
            chunk = 6 - k if tail_first else k
            assert geometry[:2] == (f"b0.c{chunk}", record.uuid + chunk)


def test_head_probe_not_on_register_executor(monkeypatch):
    p = _ProbeWorker(monkeypatch, sends=2, chunks=4)
    w = p.worker
    w._stage3_async_cleanup = True
    w._stage3_register_pool = None
    w._stage3_register_workers = 1
    gate = threading.Event()
    started = threading.Event()

    def blocked(keys):
        started.set()
        assert gate.wait(10)
        return [2] * len(keys)

    p.facade.get_request_block_status = blocked
    w._probe_stage3_unpacked_heads(p.facade, 1.0)
    assert started.wait(10)
    future, _ = w._stage3_head_probe_job
    assert not future.done()
    # A registration job completes while the probe is still blocked.
    registered = w._stage3_register_executor().submit(lambda: "registered")
    assert registered.result(timeout=10) == "registered"
    assert not future.done()
    gate.set()
    assert future.result(timeout=10) == [2, 2]
    w._stage3_head_probe_pool.shutdown(wait=True)
    w._stage3_register_pool.shutdown(wait=True)


def _lane_consumer(monkeypatch, **knobs):
    """A consumer with the real release path; tasks stay on their queues."""
    c = _Consumer(monkeypatch, budget=1 << 40)
    w = c.worker
    w.vllm_config.kv_transfer_config.kv_connector_extra_config.update(knobs)
    monkeypatch.setattr(
        w,
        "_stage3_release_producer_registration",
        tc.TPURaidenConnectorWorker._stage3_release_producer_registration.__get__(w),
    )
    monkeypatch.setattr(w, "_ensure_stage3_release_worker", lambda: None)
    monkeypatch.setattr(w, "_ensure_stage3_submit_workers", lambda: None)
    cancels = []
    c.facade.cancel_request_blocks_if_unclaimed = lambda *, req_id, uuid: (
        cancels.append((req_id, uuid)) or True
    )
    return c, cancels


def _drain(q):
    while not q.empty():
        q.get()()


def test_arrival_release_not_on_submit_queue(monkeypatch):
    c, cancels = _lane_consumer(monkeypatch, stage3_cancel_on_arrival=True)
    w = c.worker
    meta = TPUConnectorMetadata()
    meta.stage3_arrival_cancels["reqA"] = tc._Stage3LoadMeta(
        uuid=201,
        source_req_id="srcA",
        local_block_ids=[],
        num_tokens=5000,
        src_controller_address=SRC,
        src_job_name="prefill",
        src_engine_id="prefill-engine",
        src_data_replica_idx=0,
        src_parallelism=8,
        release_only=True,
        chunk_tokens=2048,
        release_chunks=1,
    )
    meta.reqs_to_load["reqA"] = _meta(
        "srcA", 201, 5000, chunk_tokens=2048, skip_tokens=3072
    )
    w.process_send_load(meta)
    # Claims went out; no cancel queued on the submit worker's queue.
    assert [x["req_id"] for x in c.calls] == ["srcA.c1", "srcA.c2"]
    assert w._stage3_submit_queue.empty()
    _drain(w._stage3_release_queue)
    # c0 cancelled once, on arrival; the pull start skips it.
    assert cancels == [("srcA.c0", 201)]
    assert not w._stage3_arrival_released


# -- fix (c): stage3_ttl_rearm_on_pull ------------------------------------------


def test_ttl_rearm_knob():
    cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector=tc._RAIDEN_CONNECTOR_NAME,
            kv_connector_extra_config={"stage3_ttl_rearm_on_pull": True},
        )
    )
    assert tc._stage3_ttl_rearm_on_pull(cfg)
    cfg.kv_transfer_config.kv_connector_extra_config = {}
    assert not tc._stage3_ttl_rearm_on_pull(cfg)
    assert tc._stage3_pull_touch_key("src-1", 500) == ("src-1.pull", 500)


def test_note_pull_pending_once_per_request(monkeypatch):
    sched = _decode_sched(monkeypatch, knob=False)
    assert not sched._stage3_ttl_rearm_on_pull
    sched.note_pull_pending(_request("dst-1"))
    assert not sched.build_connector_meta(None).stage3_pull_touches

    _configure_env(monkeypatch)
    cfg = minimax_m3_vllm_config(is_producer=False, dcp_size=8, packed_staging_rows=64)
    cfg.kv_transfer_config.kv_connector_extra_config["stage3_ttl_rearm_on_pull"] = True
    sched = tc.TPURaidenConnectorScheduler(cfg)
    req = _request("dst-1")
    plain = _request("dst-2")
    del plain.kv_transfer_params["stage3_chunk_tokens"]
    # Reached through a multi connector and the Raiden connector wrapper.
    raiden = SimpleNamespace(connector_scheduler=sched)
    raiden.note_pull_pending = tc.TPUConnector.note_pull_pending.__get__(raiden)
    from vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector import (
        TPUMultiConnector,
    )

    multi = SimpleNamespace(_connectors=[SimpleNamespace(), raiden])
    TPUMultiConnector.note_pull_pending(multi, req)
    TPUMultiConnector.note_pull_pending(multi, req)
    sched.note_pull_pending(plain)
    touches = sched.build_connector_meta(None).stage3_pull_touches
    assert list(touches) == ["dst-1"]
    assert touches["dst-1"].source_req_id == "src-1"
    assert touches["dst-1"].uuid == 500 and touches["dst-1"].chunk_tokens == CHUNK
    sched.note_pull_pending(req)
    assert not sched.build_connector_meta(None).stage3_pull_touches
    req.status = RequestStatus.FINISHED_ABORTED
    sched.request_finished(req, [])
    assert "dst-1" not in sched._stage3_pull_noted


def test_worker_sends_pull_touch_once_on_release_lane(monkeypatch):
    c, cancels = _lane_consumer(monkeypatch, stage3_ttl_rearm_on_pull=True)
    w = c.worker
    meta = TPUConnectorMetadata()
    held = _meta("srcA", 201, 5000, chunk_tokens=2048)
    meta.stage3_pull_touches["reqA"] = held
    w.process_send_load(meta)
    # The held pull's marker; then its pull start sends no second one.
    w.process_send_load(TPUConnectorMetadata(reqs_to_load={"reqA": held}))
    w.process_send_load(
        TPUConnectorMetadata(
            reqs_to_load={"reqB": _meta("srcB", 301, 5000, 200, chunk_tokens=2048)}
        )
    )
    assert w._stage3_submit_queue.empty()
    _drain(w._stage3_release_queue)
    assert cancels == [("srcA.pull", 201), ("srcB.pull", 301)]
    assert "reqA" not in w._done_recving


def _rearm_stage(monkeypatch):
    last, gated, terminals, packed, events = _skip_head_stage(monkeypatch)
    orig = tc.raiden_connector_extra_config
    monkeypatch.setattr(
        tc,
        "raiden_connector_extra_config",
        lambda c: {**(orig(c) or {}), "stage3_ttl_rearm_on_pull": True},
    )
    gated.markers = set()
    gated.status_calls = []

    def status(keys):
        gated.status_calls.append(list(keys))
        return [
            tc._STAGE3_REGISTRY_STATUS_CANCELLED if k in gated.markers else 2
            for k, _ in keys
        ]

    gated.get_request_block_status = status
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(5120)}))
    _settle(last)
    assert _registered(gated) == ["r0.c4", "r0.c3"]
    return last, gated


def _expire(last, req_id="r0.c4"):
    reg = last._stage3_registered_sends[req_id]
    last._stage3_registered_sends[req_id] = tc.dataclasses.replace(
        reg, expiration_time=1.0
    )


def test_ttl_rearm_on_pull_marker(monkeypatch):
    last, gated = _rearm_stage(monkeypatch)
    gated.markers = {"r0.pull"}
    record = last._stage3_chunked_sends["r0"]
    for n in range(1, tc._STAGE3_TTL_REARM_MAX + 1):
        _expire(last)
        last.get_finished(set())
        assert not gated.cancelled
        assert last._stage3_registered_sends["r0.c4"].expiration_time > 1e9
        assert record.ttl_rearms == n and record.pull_seen
    # The marker is read once; then the cap: the TTL cancels as before.
    markers = [k for keys in gated.status_calls for k in keys if k[0] == "r0.pull"]
    assert markers == [("r0.pull", 11)]
    _expire(last)
    last.get_finished(set())
    assert ("r0.c4", 11 + 4) in gated.cancelled


def test_ttl_no_marker_expires_as_before(monkeypatch):
    last, gated = _rearm_stage(monkeypatch)
    _expire(last)
    last.get_finished(set())
    assert ("r0.c4", 11 + 4) in gated.cancelled
    # The marker was queried (not seen): no re-arm.
    assert [k for keys in gated.status_calls for k in keys if k[0] == "r0.pull"]
