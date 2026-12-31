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
"""Unit tests for periodic queued DRAM MRU refresh and UDP remote touch."""

from __future__ import annotations

import socket
import struct
import threading
import time
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from vllm.v1.core.sched.request_queue import FCFSRequestQueue, SchedulingPolicy
from vllm.v1.request import RequestStatus

from tests.offload.test_raiden_store_offload import (
    FakeBlockStatus,
    FakeKVCacheStore,
    _build_spec,
    _Entry,
    _group_key,
    make_manager,
    sub_hashes,
)
from vllm_torchtpu.core.arrival_touch import QueuedPrefixToucher
from vllm_torchtpu.core.prefill_spacing_scheduler import PrefillSpacingScheduler
from vllm_torchtpu.core.prefix_aware_scheduler import PrefixAwareScheduler
from vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector import (
    TPUMultiConnector,
)
from vllm_torchtpu.offload.raiden_connector import (
    TPURaidenOffloadingConnector,
    TPURaidenOffloadingScheduler,
)
from vllm_torchtpu.offload.raiden_store import RaidenOffloadingManager
from vllm_torchtpu.offload.remote_touch import (
    _HEADER_FMT,
    _MAGIC,
    _OP_HELLO,
    _OP_TOUCH,
    _VERSION,
    RemoteTouchTransport,
    decode_packet,
    encode_hello,
    encode_touch_packets,
    parse_host_port,
    parse_peer_list,
)

NS = b"\x11\x22\x33\x44\x55\x66\x77\x88" * 2
NS_OTHER = b"\x99\xaa\xbb\xcc\xdd\xee\xff\x00" * 2


def _wait_until(pred, timeout_s: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.01)
    return False


def _free_udp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_parse_host_port_and_strict_peer_list():
    assert parse_host_port("10.0.0.1:28507") == ("10.0.0.1", 28507)
    assert parse_host_port("[::1]:28507") == ("::1", 28507)
    assert parse_host_port("prefill-0-0.job:28500") == ("prefill-0-0.job", 28500)
    assert parse_host_port("") is None
    assert parse_host_port("bad:0") is None
    assert parse_host_port("bad:70000") is None
    assert parse_host_port("no-port") is None

    assert parse_peer_list("") == []
    assert parse_peer_list("a:100, [::1]:200") == [("a", 100), ("::1", 200)]
    with pytest.raises(ValueError, match="Malformed remote-touch peer"):
        parse_peer_list("a:100, invalid")
    with pytest.raises(ValueError, match="empty entry"):
        parse_peer_list("a:100, , b:200")


def test_encode_decode_multi_packet_reverse_order_and_validation():
    keys = [_group_key(i, 0) for i in range(48)]
    pkts = encode_touch_packets(
        keys, instance_id=42, key_namespace=NS, max_packet_bytes=600
    )
    assert len(pkts) >= 2
    assert all(len(p) <= 600 for p in pkts)

    decoded_batches = [decode_packet(p, NS) for p in pkts]
    assert all(d is not None for d in decoded_batches)
    assert decoded_batches[-1][2][0] == keys[0]
    assert decoded_batches[0][2][-1] == keys[-1]
    recovered: list[bytes] = []
    for _, _, batch in reversed(decoded_batches):
        recovered.extend(batch)
    assert recovered == keys

    assert decode_packet(pkts[0], NS_OTHER) is None
    assert decode_packet(b"BAD!" + pkts[0][4:], NS) is None
    assert decode_packet(pkts[0][:-1], NS) is None
    assert decode_packet(pkts[0] + b"\x00", NS) is None
    bad_count = struct.pack(_HEADER_FMT, _MAGIC, _VERSION, _OP_TOUCH, 65, 1, NS)
    assert decode_packet(bad_count, NS) is None
    hello = encode_hello(7, NS)
    assert decode_packet(hello, NS) == (_OP_HELLO, 7, [])
    assert decode_packet(hello + b"\x01", NS) is None


def test_remote_touch_loopback_hello_discovery_and_mru_drain():
    prefill_rt = RemoteTouchTransport(
        port=0,
        key_namespace=NS,
        bind_host="127.0.0.1",
        registry_host="127.0.0.1",
        store_server_ip="127.0.0.1",
    )
    decode_rt = RemoteTouchTransport(
        port=0,
        key_namespace=NS,
        bind_host="127.0.0.1",
        registry_host="127.0.0.1",
        hello_port=prefill_rt.bound_port,
        store_server_ip="127.0.0.2",
        hello_interval_s=0.1,
    )
    try:
        assert _wait_until(lambda: prefill_rt.snapshot_stats()["hello_recv"] >= 1)
        keys = [b"k" * 32 + i.to_bytes(4, "big") for i in range(48)]
        assert prefill_rt.send_keys(keys) == 48
        assert _wait_until(lambda: decode_rt.snapshot_stats()["recv_keys"] >= 48)
        batches = decode_rt.drain_inbox(max_batches=8)
        assert len(batches) == 2
        assert batches[-1][0] == keys[0]
        assert batches[0][-1] == keys[-1]

        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as raw:
            raw.sendto(b"garbage", ("127.0.0.1", decode_rt.bound_port))
            raw.sendto(
                encode_touch_packets([keys[0]], instance_id=9, key_namespace=NS_OTHER)[
                    0
                ],
                ("127.0.0.1", decode_rt.bound_port),
            )
        assert _wait_until(lambda: decode_rt.snapshot_stats()["invalid_packets"] >= 2)
        assert decode_rt.drain_inbox(max_batches=4) == []
    finally:
        decode_rt.close()
        prefill_rt.close()


def test_remote_touch_dns_isolated_from_scheduler_and_recv_threads():
    rx_port = _free_udp_port()
    rx = RemoteTouchTransport(
        port=rx_port,
        key_namespace=NS,
        bind_host="127.0.0.1",
    )
    # Static hostname resolves on background thread; send_keys never runs DNS.
    tx = RemoteTouchTransport(
        port=0,
        key_namespace=NS,
        bind_host="127.0.0.1",
        static_peers=[("localhost", rx_port)],
        hello_interval_s=0.1,
    )
    try:
        assert _wait_until(lambda: tx.snapshot_stats()["active_peers"] == 1)

        # sendto() resolves names in C, so only the address itself proves this.
        assert tx._active_peers() == [("127.0.0.1", rx_port)]
        assert tx.send_keys([_group_key(0, 0)]) == 1
        assert _wait_until(lambda: rx.snapshot_stats()["recv_batches"] == 1)
    finally:
        tx.close()
        rx.close()


def test_remote_touch_unresolvable_peer_warns_once_and_spares_others():
    # "a..b" raises UnicodeError, not OSError, inside getaddrinfo.
    with patch("vllm_torchtpu.offload.remote_touch.logger.warning") as warn:
        tx = RemoteTouchTransport(
            port=0,
            key_namespace=NS,
            bind_host="127.0.0.1",
            static_peers=[("a..b", 28507), ("localhost", 28508)],
            hello_interval_s=0.1,
        )
        try:
            assert _wait_until(lambda: tx._active_peers() == [("127.0.0.1", 28508)])
            time.sleep(0.3)  # several more resolution rounds
            assert tx._beacon_thread is not None and tx._beacon_thread.is_alive()
            assert warn.call_count == 1
        finally:
            tx.close()


def test_remote_touch_recv_not_blocked_by_stalled_hello_dns(monkeypatch):
    dns_entered = threading.Event()
    dns_release = threading.Event()
    orig_getaddrinfo = socket.getaddrinfo

    def _stalled_dns(host, port, *args, **kwargs):
        if host == "unreachable.invalid":
            dns_entered.set()
            dns_release.wait(timeout=3.0)
            raise socket.gaierror("simulated dns timeout")
        return orig_getaddrinfo(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", _stalled_dns)
    rx = RemoteTouchTransport(
        port=0,
        key_namespace=NS,
        bind_host="127.0.0.1",
        registry_host="unreachable.invalid",
        hello_port=28507,
        store_server_ip="127.0.0.2",
        hello_interval_s=0.1,
    )
    tx = RemoteTouchTransport(
        port=0,
        key_namespace=NS,
        bind_host="127.0.0.1",
        static_peers=[("127.0.0.1", rx.bound_port)],
    )
    try:
        assert dns_entered.wait(timeout=2.0)
        assert tx.send_keys([_group_key(1, 0)]) == 1
        # Receive thread must process TOUCH even while beacon DNS is stalled.
        assert _wait_until(lambda: rx.snapshot_stats()["recv_batches"] == 1)
    finally:
        dns_release.set()
        tx.close()
        rx.close()


def test_remote_touch_port_collision_ttl_expiry_and_error_logging(caplog):
    port = _free_udp_port()
    first = RemoteTouchTransport(
        port=port,
        key_namespace=NS,
        bind_host="127.0.0.1",
        peer_ttl_s=1.0,
    )
    try:
        # Without SO_REUSEADDR, a second bind on the same port must fail fast.
        with pytest.raises(OSError):
            RemoteTouchTransport(port=port, key_namespace=NS, bind_host="127.0.0.1")

        # Expired discovered peer is dropped by _active_peers().
        with first._lock:
            first._discovered_peers[("127.0.0.1", port + 1)] = time.monotonic() - 5.0
        assert first.send_keys([_group_key(0, 0)]) == 0
        assert first.snapshot_stats()["active_peers"] == 0

        # Total send failure still emits the periodic remote-touch stats line.
        with first._lock:
            first._stats["send_errors"] = 3
        first._last_log = time.monotonic() - 120.0
        with caplog.at_level("INFO"):
            first._maybe_log_stats()
        assert "send_err=3" in caplog.text
        assert "refreshed_keys=0" in caplog.text
    finally:
        first.close()


def test_remote_touch_inbox_overflow_bounded():
    port = _free_udp_port()
    rx = RemoteTouchTransport(
        port=port,
        key_namespace=NS,
        bind_host="127.0.0.1",
        inbox_maxlen=2,
    )
    tx = RemoteTouchTransport(
        port=0,
        key_namespace=NS,
        bind_host="127.0.0.1",
        static_peers=[("127.0.0.1", port)],
    )
    try:
        for i in range(6):
            assert tx.send_keys([_group_key(i, 0)]) == 1
        assert _wait_until(lambda: rx.snapshot_stats()["recv_batches"] >= 6)
        snap = rx.snapshot_stats()
        assert snap["inbox_depth"] == 2
        assert snap["dropped_overflow"] >= 4
        assert len(rx.drain_inbox(max_batches=4)) == 2
    finally:
        tx.close()
        rx.close()


def test_manager_global_discovery_poll_drain_and_shutdown(monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store_p = FakeKVCacheStore()
    store_d = FakeKVCacheStore()
    p_port = _free_udp_port()
    d_port = _free_udp_port()

    # Disabled when neither global registry nor static peers are set.
    m_off = make_manager(
        FakeKVCacheStore(),
        device_block_size_factor=1,
        key_namespace=NS,
        remote_touch_port=_free_udp_port(),
    )
    assert not m_off.remote_touch_enabled
    # The registry alone (auto-discovery, no static peers) must enable it.
    m_auto = make_manager(
        FakeKVCacheStore(),
        device_block_size_factor=1,
        key_namespace=NS,
        global_registry_address="127.0.0.1:28500",
        store_server_ip="127.0.0.1",
        remote_touch_port=_free_udp_port(),
    )
    assert m_auto.remote_touch_enabled
    m_auto.shutdown()

    m_prefill = make_manager(
        store_p,
        device_block_size_factor=1,
        key_namespace=NS,
        global_registry_address="127.0.0.1:28500",
        store_server_ip="127.0.0.1",
        remote_touch_port=p_port,
        remote_touch_peers=[("127.0.0.1", d_port)],
    )
    m_decode = make_manager(
        store_d,
        device_block_size_factor=1,
        key_namespace=NS,
        global_registry_address="127.0.0.1:28500",
        store_server_ip="127.0.0.2",
        remote_touch_port=d_port,
        remote_touch_peers=[("127.0.0.1", p_port)],
    )
    try:
        keys = [_group_key(i, 0) for i in range(4)]
        for k in keys:
            for h in [NS + sh for sh in sub_hashes(k, 1)]:
                store_d.entries[h] = _Entry(status=FakeBlockStatus.HOST)
        store_d.calls.clear()

        assert m_prefill.remote_touch_enabled
        assert m_prefill._remote_touch._registry_host == "127.0.0.1"
        assert m_prefill.send_remote_touch(keys) == 4
        assert _wait_until(
            lambda: m_decode._remote_touch.snapshot_stats()["recv_batches"] >= 1
        )
        m_decode.poll_finished_jobs()
        releases = [c.args[0] for c in store_d.calls if c.name == "release"]
        expected = [NS + sh for k in keys for sh in sub_hashes(k, 1)][::-1]
        assert releases == [expected]
        assert all(e.pin_count == 0 for e in store_d.entries.values())
        assert m_decode._remote_touch.snapshot_stats()["refreshed_keys"] == 4
    finally:
        m_decode.shutdown()
        m_prefill.shutdown()

    # Shutdown released UDP sockets so the port can be immediately rebound.
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(("127.0.0.1", p_port))


def test_spec_get_manager_forwards_remote_touch_env_and_guards_dp(monkeypatch):
    from vllm_torchtpu.offload import raiden_store as rs

    monkeypatch.setenv("VLLM_TPU_OFFLOAD_REMOTE_TOUCH_PORT", "28507")
    monkeypatch.setenv("VLLM_TPU_OFFLOAD_REMOTE_TOUCH_PEERS", "127.0.0.1:28508")
    spec = _build_spec({}, dp_rank=3, dp_rank_local=1)
    spec.vllm_config.parallel_config.data_parallel_size = 4
    captured: dict[str, object] = {}

    def _fake_mgr(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(**kwargs)

    with patch.object(rs, "RaidenOffloadingManager", side_effect=_fake_mgr):
        spec.get_manager()
    assert captured["remote_touch_port"] == 28508
    assert captured["remote_touch_peers"] == [("127.0.0.1", 28508)]

    # DP > 1 without explicit peers must fail fast rather than silently miss.
    monkeypatch.setenv("VLLM_TPU_OFFLOAD_REMOTE_TOUCH_PEERS", "")
    # vLLM keeps size and rank for MoE, but resets them to 1 and 0 for dense DP.
    for dp_size, dp_rank in ((2, 1), (1, 0)):
        spec2 = _build_spec({}, dp_rank=dp_rank, dp_rank_local=1, dp_index=1)
        spec2.vllm_config.parallel_config.data_parallel_size = dp_size
        with (
            patch.object(rs, "RaidenOffloadingManager", side_effect=_fake_mgr),
            pytest.raises(ValueError, match="supports DP=1 only"),
        ):
            spec2.get_manager()


@pytest.mark.parametrize(
    ("chunk_min", "chunk_max", "local_chunks", "exp_local_idx", "exp_remote_idx"),
    [
        (48, None, 50, list(range(50, 60)), list(range(0, 48))),
        (0, 48, 10, list(range(10, 48)), list(range(48, 60))),
        (16, 48, 8, list(range(16, 48)), list(range(0, 16)) + list(range(48, 60))),
        (300, None, 302, list(range(302, 310)), list(range(300))),
    ],
)
def test_connector_touch_queued_prefix_splits_all_chunk_ranges(
    chunk_min, chunk_max, local_chunks, exp_local_idx, exp_remote_idx
):
    sched = TPURaidenOffloadingScheduler.__new__(TPURaidenOffloadingScheduler)
    sched.config = SimpleNamespace(
        kv_group_configs=[
            SimpleNamespace(
                group_idx=0,
                is_eagle_group=False,
                tokens_per_chunk=1024,
                hashes_per_chunk=8,
                sliding_window_size_in_chunks=None,
            )
        ]
    )
    sched._store_chunk_min = chunk_min
    sched._store_chunk_max = chunk_max
    real_mgr = RaidenOffloadingManager.__new__(RaidenOffloadingManager)
    local_seen: list[list[bytes]] = []
    remote_seen: list[list[bytes]] = []
    real_mgr.touch_local_resident = lambda ks: local_seen.append(list(ks)) or len(ks)
    real_mgr.send_remote_touch = lambda ks: remote_seen.append(list(ks)) or len(ks)
    real_mgr._remote_touch = object()
    sched._raiden_manager = real_mgr

    req = SimpleNamespace(
        skip_reading_prefix_cache=False,
        block_hashes=[f"h{i}".encode() for i in range(max(60, chunk_min + 10) * 8)],
    )
    _, all_keys = sched._prefix_offload_keys(req, 0)
    local_n, remote_n = sched.touch_queued_prefix(req, local_chunks * 1024)
    assert local_n == len(exp_local_idx)
    assert remote_n == len(exp_remote_idx)
    assert local_seen[0] == [all_keys[i] for i in exp_local_idx]
    assert remote_seen[0] == [all_keys[i] for i in exp_remote_idx]

    # Connector facade forwards to connector_scheduler (and no-ops when None).
    conn = TPURaidenOffloadingConnector.__new__(TPURaidenOffloadingConnector)
    conn.connector_scheduler = None
    assert conn.touch_queued_prefix(req, 0) == (0, 0)
    conn.connector_scheduler = sched
    assert conn.touch_queued_prefix(req, local_chunks * 1024) == (local_n, remote_n)

    # MultiConnector forwarding honors QueuedPrefixToucher protocol.
    assert isinstance(conn, QueuedPrefixToucher)
    mc = TPUMultiConnector.__new__(TPUMultiConnector)
    mc._connectors = [conn]
    mc._child_cache = None
    assert mc.touch_queued_prefix(req, local_chunks * 1024) == (local_n, remote_n)


def _make_waiting_req(req_id: str, computed: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        request_id=req_id,
        status=RequestStatus.WAITING,
        num_computed_tokens=computed,
        skip_reading_prefix_cache=False,
        block_hashes=[b"a", b"b"],
    )


def test_scheduler_deep_queue_fairness_fallback_pruning_and_containment(monkeypatch):
    class _TouchConn:
        def __init__(self) -> None:
            self.calls: list[tuple[str, int]] = []

        def touch_queued_prefix(
            self, request, num_local_tokens: int
        ) -> tuple[int, int]:
            self.calls.append((request.request_id, num_local_tokens))
            return 1, 48

    now_box = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: now_box[0])

    s = PrefixAwareScheduler.__new__(PrefixAwareScheduler)
    conn = _TouchConn()
    s.connector = conn
    s._queued_mru_interval_s = 5.0
    s._queued_mru_max_per_step = 4
    s._queued_mru_last_ts = {}
    s._queued_mru_toucher_src = None
    s._queued_mru_toucher = None
    s._queued_mru_last_log = now_box[0]
    # Leave r0 out of _paw_step_local_hit to verify _local_hit fallback.
    s._paw_step_local_hit = {"r1": 2048}
    local_hit_calls: list[str] = []
    s._local_hit = lambda r: local_hit_calls.append(r.request_id) or 512

    q = FCFSRequestQueue()
    for i in range(128):
        q.add_request(_make_waiting_req(f"r{i}"))
    q.add_request(_make_waiting_req("r_comp", computed=128))
    loading = _make_waiting_req("r_loading")
    loading.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    q.add_request(loading)

    # Deep queue (128 reqs, 0.25s/step, 5s interval): every request must be
    # refreshed within 32 steps (128 / 4), with zero tail starvation!
    for _ in range(96):
        s._refresh_queued_prefix_mru([q])
        now_box[0] += 0.25
    touched_ids = {rid for rid, _ in conn.calls}
    assert touched_ids == {f"r{i}" for i in range(128)}
    # Three full rounds: the tail keeps getting refreshed, not just once.
    assert Counter(rid for rid, _ in conn.calls) == {f"r{i}": 3 for i in range(128)}
    assert "r_comp" not in touched_ids
    assert ("r0", 512) in conn.calls
    assert ("r1", 2048) in conn.calls
    assert "r0" in local_hit_calls

    # Pruning drops finished IDs only; every queued one keeps its timestamp.
    for i in range(1200):
        s._queued_mru_last_ts[f"stale_{i}"] = 1.0
    s._refresh_queued_prefix_mru([q])
    assert set(s._queued_mru_last_ts) == {f"r{i}" for i in range(128)}

    # Exception in _local_hit is contained and disables queued MRU refresh.
    def _boom(_r):
        raise RuntimeError("scoring broken")

    s._paw_step_local_hit = {}
    s._local_hit = _boom
    now_box[0] += 100.0
    s._refresh_queued_prefix_mru([q])
    assert s._queued_mru_interval_s == 0.0


def test_both_schedulers_promote_all_waiting_and_init_reads_env(monkeypatch):
    monkeypatch.setenv("VLLM_TPU_QUEUED_MRU_REFRESH_INTERVAL_S", "60")
    monkeypatch.setenv("VLLM_TPU_QUEUED_MRU_MAX_REQS_PER_STEP", "6")

    class _TouchConn:
        def __init__(self) -> None:
            self.called: list[str] = []

        def touch_queued_prefix(
            self, request, num_local_tokens: int
        ) -> tuple[int, int]:
            self.called.append(request.request_id)
            return 1, 1

    # PrefixAwareScheduler real _promote_all_waiting() hook.
    p_conn = _TouchConn()
    ps = PrefixAwareScheduler.__new__(PrefixAwareScheduler)
    ps.policy = SchedulingPolicy.FCFS
    ps._paw_step = 0
    ps._paw_external_cache = {}
    ps._paw_external_remote_cache = {}
    ps._queued_mru_interval_s = 60.0
    ps._queued_mru_max_per_step = 4
    ps._queued_mru_last_ts = {}
    ps._queued_mru_toucher_src = None
    ps._queued_mru_toucher = None
    ps._queued_mru_last_log = time.monotonic()
    ps._paw_step_local_hit = {"p0": 0}
    ps._refresh_inflight_loads = lambda: None
    ps._promote_warmest = lambda q, live_ids: live_ids.add("p0")
    q_p = FCFSRequestQueue()
    q_p.add_request(_make_waiting_req("p0"))
    ps._waiting_queues = lambda: [q_p]
    ps.connector = p_conn
    ps._promote_all_waiting()
    assert p_conn.called == ["p0"]

    # PrefillSpacingScheduler real _promote_all_waiting() hook.
    s_conn = _TouchConn()
    ss = PrefillSpacingScheduler.__new__(PrefillSpacingScheduler)
    ss.policy = SchedulingPolicy.FCFS
    ss.current_step = 1
    ss._sorted_at_step = 0
    ss.srpt = False
    ss._paw_step = 0
    ss._paw_external_cache = {}
    ss._paw_external_remote_cache = {}
    ss._queued_mru_interval_s = 60.0
    ss._queued_mru_max_per_step = 4
    ss._queued_mru_last_ts = {}
    ss._queued_mru_toucher_src = None
    ss._queued_mru_toucher = None
    ss._queued_mru_last_log = time.monotonic()
    ss._paw_step_local_hit = {"s0": 0}
    ss._refresh_inflight_loads = lambda: None
    ss._has_inflight_load_cap = lambda: False
    ss._sort_queue_window = lambda q, live, budget: live.add("s0") or []
    q_s = FCFSRequestQueue()
    q_s.add_request(_make_waiting_req("s0"))
    ss._waiting_queues = lambda: [q_s]
    ss.connector = s_conn
    ss._promote_all_waiting()
    assert s_conn.called == ["s0"]

    # Verify _PrefixAwareMixin.__init__ reads env knobs.
    from vllm_torchtpu.core import prefix_aware_scheduler as pas_mod

    class _DummyBase:
        def __init__(self, *args, **kwargs) -> None:
            self.vllm_config = SimpleNamespace(additional_config={})
            self.connector = p_conn

    class _TestSched(pas_mod._PrefixAwareMixin, _DummyBase):
        pass

    inst = _TestSched()
    assert inst._queued_mru_interval_s == 60.0
    assert inst._queued_mru_max_per_step == 6
    assert inst._queued_mru_toucher is p_conn


def test_queued_mru_local_false_skips_local_touch_keeps_remote_and_compile_cache(
    monkeypatch,
):
    from vllm_torchtpu import envs
    from vllm_torchtpu.compilation import tpu_compiler

    monkeypatch.delenv("VLLM_TPU_QUEUED_MRU_LOCAL", raising=False)
    assert envs.VLLM_TPU_QUEUED_MRU_LOCAL is True
    assert "VLLM_TPU_QUEUED_MRU_LOCAL" in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    assert "VLLM_TPU_QUEUED_MRU_LOCAL" not in tpu_compiler._tpu_compile_env_factors()

    monkeypatch.setenv("VLLM_TPU_QUEUED_MRU_LOCAL", "0")
    assert envs.VLLM_TPU_QUEUED_MRU_LOCAL is False

    sched = TPURaidenOffloadingScheduler.__new__(TPURaidenOffloadingScheduler)
    sched.config = SimpleNamespace(
        kv_group_configs=[
            SimpleNamespace(
                group_idx=0,
                is_eagle_group=False,
                tokens_per_chunk=1024,
                hashes_per_chunk=8,
                sliding_window_size_in_chunks=None,
            )
        ]
    )
    sched._store_chunk_min = 48
    sched._store_chunk_max = None
    sched._queued_mru_local = False

    real_mgr = RaidenOffloadingManager.__new__(RaidenOffloadingManager)
    local_calls: list[list[bytes]] = []
    remote_calls: list[list[bytes]] = []
    real_mgr.touch_local_resident = lambda ks: local_calls.append(list(ks)) or len(ks)
    real_mgr.send_remote_touch = lambda ks: remote_calls.append(list(ks)) or len(ks)
    real_mgr._remote_touch = object()
    sched._raiden_manager = real_mgr

    req = SimpleNamespace(
        skip_reading_prefix_cache=False,
        block_hashes=[f"h{i}".encode() for i in range(60 * 8)],
    )
    _, all_keys = sched._prefix_offload_keys(req, 0)
    local_n, remote_n = sched.touch_queued_prefix(req, 50 * 1024)
    assert local_n == 0
    assert local_calls == []
    assert remote_n == 48
    assert remote_calls == [all_keys[:48]]

    # When both local touch and remote touch are disabled, skip key building.
    real_mgr._remote_touch = None
    sched._prefix_offload_keys = lambda *_a, **_k: (_ for _ in ()).throw(
        AssertionError("should short-circuit without building keys")
    )
    assert sched.touch_queued_prefix(req, 0) == (0, 0)

    # Verify TPURaidenOffloadingScheduler.__init__ wires VLLM_TPU_QUEUED_MRU_LOCAL.
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
        OffloadingConnectorScheduler,
    )

    def _stub_super_init(self, spec, vllm_config, kv_cache_config):
        self.manager = real_mgr

    with patch.object(OffloadingConnectorScheduler, "__init__", _stub_super_init):
        spec = SimpleNamespace(extra_config={})
        inst_off = TPURaidenOffloadingScheduler(
            spec, SimpleNamespace(), SimpleNamespace()
        )
        assert inst_off._queued_mru_local is False
        monkeypatch.setenv("VLLM_TPU_QUEUED_MRU_LOCAL", "1")
        inst_on = TPURaidenOffloadingScheduler(
            spec, SimpleNamespace(), SimpleNamespace()
        )
        assert inst_on._queued_mru_local is True


def test_remote_touch_multi_prefill_2p2d_discovery_and_immediate_push():
    """In 2P2D+, Prefill-1 discovers all Decode peers via target-bound Hub
    PEER_LIST replies, Decode never targets Prefill, late-joining Decode-2
    pushes immediately even when an expired peer must be pruned during fanout,
    stray foreign HELLOs cannot pollute active spoke Prefill-1, and misaddressed
    PEER_LISTs are rejected."""
    from vllm_torchtpu.offload.remote_touch import (
        _OP_HEARTBEAT,
        _OP_PEER_LIST,
        ROLE_DECODE,
        ROLE_PREFILL,
        ROLE_UNKNOWN,
        _decode_control_packet,
        _is_touch_target,
        encode_heartbeat,
        encode_peer_list,
        infer_touch_role,
    )

    assert infer_touch_role(48, None) == ROLE_PREFILL
    assert infer_touch_role(0, 48) == ROLE_DECODE
    assert infer_touch_role(0, None) == ROLE_UNKNOWN
    assert infer_touch_role(16, 48) == ROLE_UNKNOWN
    assert _is_touch_target(ROLE_DECODE, ROLE_PREFILL) is False
    assert _is_touch_target(ROLE_PREFILL, ROLE_PREFILL) is False
    assert _is_touch_target(ROLE_PREFILL, ROLE_DECODE) is True
    assert _is_touch_target(ROLE_PREFILL, ROLE_UNKNOWN) is True

    # Wire validation for HEARTBEAT and target-bound PEER_LIST packets.
    hb = encode_heartbeat(11, NS, role=ROLE_DECODE)
    assert _decode_control_packet(hb, NS) == (_OP_HEARTBEAT, 11, (ROLE_DECODE,))
    assert _decode_control_packet(hb[:-1], NS) is None
    assert _decode_control_packet(hb, NS_OTHER) is None

    pl = encode_peer_list(
        [("127.0.0.1", 28507, ROLE_DECODE), ("::1", 28508, ROLE_PREFILL)],
        instance_id=12,
        target_instance_id=77,
        key_namespace=NS,
    )
    decoded_pl = _decode_control_packet(pl, NS)
    assert decoded_pl is not None
    assert decoded_pl[0] == _OP_PEER_LIST and decoded_pl[1] == 12
    target_id, decoded_peers = decoded_pl[2]  # type: ignore[misc]
    assert target_id == 77 and len(decoded_peers) == 2
    assert _decode_control_packet(pl[:-1], NS) is None
    assert _decode_control_packet(pl + b"\x00", NS) is None

    p0 = RemoteTouchTransport(
        port=0,
        key_namespace=NS,
        bind_host="127.0.0.1",
        registry_host="127.0.0.1",
        store_server_ip="127.0.0.1",
        role=ROLE_PREFILL,
    )
    # Long hello_interval_s on p1 proves late Decode-2 discovery relies on the
    # Hub's immediate fanout push rather than waiting for p1's next beacon.
    p1 = RemoteTouchTransport(
        port=0,
        key_namespace=NS,
        bind_host="127.0.0.1",
        registry_host="127.0.0.1",
        hello_port=p0.bound_port,
        store_server_ip="127.0.0.2",
        role=ROLE_PREFILL,
        hello_interval_s=60.0,
    )
    d0 = RemoteTouchTransport(
        port=0,
        key_namespace=NS,
        bind_host="127.0.0.1",
        registry_host="127.0.0.1",
        hello_port=p0.bound_port,
        store_server_ip="127.0.0.3",
        role=ROLE_DECODE,
        hello_interval_s=0.1,
        peer_ttl_s=1.0,
    )
    # Unpartitioned Decode (ROLE_UNKNOWN) must remain touchable by Prefill.
    d1_legacy = RemoteTouchTransport(
        port=0,
        key_namespace=NS,
        bind_host="127.0.0.1",
        registry_host="127.0.0.1",
        hello_port=p0.bound_port,
        store_server_ip="127.0.0.4",
        role=ROLE_UNKNOWN,
        hello_interval_s=0.1,
        peer_ttl_s=1.0,
    )
    d2: RemoteTouchTransport | None = None
    try:
        expected_decodes = {
            ("127.0.0.1", d0.bound_port),
            ("127.0.0.1", d1_legacy.bound_port),
        }
        assert _wait_until(lambda: set(p0._active_peers()) == expected_decodes)
        assert _wait_until(lambda: set(p1._active_peers()) == expected_decodes)
        assert ("127.0.0.1", p1.bound_port) not in p0._active_peers()
        assert ("127.0.0.1", p0.bound_port) not in p1._active_peers()
        # Decode never targets Prefill (default-path parity).
        assert d0._active_peers() == []
        assert d0.send_keys([_group_key(99, 0)]) == 0

        # Prefill-1 sends TOUCH hints and BOTH Decode peers receive them.
        k_from_p1 = [_group_key(i, 0) for i in range(4)]
        assert p1.send_keys(k_from_p1) == 4
        assert _wait_until(lambda: d0.snapshot_stats()["recv_keys"] == 4)
        assert _wait_until(lambda: d1_legacy.snapshot_stats()["recv_keys"] == 4)
        assert d0.drain_inbox(4) == [k_from_p1]
        assert d1_legacy.drain_inbox(4) == [k_from_p1]

        # Prefill-0 sends TOUCH hints: Decode peers receive them, Prefill-1 gets 0.
        k_from_p0 = [_group_key(10 + i, 0) for i in range(3)]
        assert p0.send_keys(k_from_p0) == 3
        assert _wait_until(lambda: d0.snapshot_stats()["recv_keys"] == 7)
        assert _wait_until(lambda: d1_legacy.snapshot_stats()["recv_keys"] == 7)
        time.sleep(0.05)
        assert p1.snapshot_stats()["recv_keys"] == 0

        # Stray foreign HELLO and misaddressed PEER_LIST cannot pollute active
        # spoke Prefill-1 or flip it into hub mode.
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as raw:
            raw.sendto(encode_hello(1234, NS), ("127.0.0.1", p1.bound_port))
            forged = encode_peer_list(
                [("10.9.9.9", 53, ROLE_DECODE)],
                instance_id=9999,
                target_instance_id=p1._instance_id ^ 1,
                key_namespace=NS,
            )
            raw.sendto(forged, ("127.0.0.1", p1.bound_port))
        assert _wait_until(lambda: p1.snapshot_stats()["invalid_packets"] >= 1)
        assert not p1._is_hub
        assert set(p1._active_peers()) == expected_decodes
        assert ("10.9.9.9", 53) not in p1._active_peers()

        # Seed an expired peer on Hub right before Decode-2 joins: Hub must
        # prune before fanout without crashing its receive thread!
        with p0._lock:
            p0._discovered_peers[("127.0.0.99", 29999)] = time.monotonic() - 1e4
            p0._peer_roles[("127.0.0.99", 29999)] = ROLE_DECODE
            p0._peer_ids[("127.0.0.99", 29999)] = 555

        p1_hellos_before = p1.snapshot_stats()["hello_sent"]
        d2 = RemoteTouchTransport(
            port=0,
            key_namespace=NS,
            bind_host="127.0.0.1",
            registry_host="127.0.0.1",
            hello_port=p0.bound_port,
            store_server_ip="127.0.0.5",
            role=ROLE_DECODE,
            hello_interval_s=0.1,
        )
        d2_addr = ("127.0.0.1", d2.bound_port)
        all_three = expected_decodes | {d2_addr}
        assert _wait_until(lambda: set(p1._active_peers()) == all_three, 1.5)
        assert p0._recv_thread.is_alive()
        assert p1.snapshot_stats()["hello_sent"] == p1_hellos_before

        # Once the Hub ages out closed Decode-2, p1's next beacon drops it.
        d2.close()
        d2 = None

        def _aged_out_everywhere() -> bool:
            with p0._lock:
                if d2_addr in p0._discovered_peers:
                    p0._discovered_peers[d2_addr] = time.monotonic() - 1e4
            p1._recv_sock.sendto(
                p1._build_beacon_packet(), ("127.0.0.1", p0.bound_port)
            )
            return set(p1._active_peers()) == expected_decodes

        assert _wait_until(_aged_out_everywhere, 2.0)
    finally:
        if d2 is not None:
            d2.close()
        d1_legacy.close()
        d0.close()
        p1.close()
        p0.close()


def test_remote_touch_hostname_and_vip_hub_self_detection():
    """Both DNS-hostname resolution and Service-VIP self-echo detect hub mode
    with zero foreign peers present."""
    from vllm_torchtpu.offload.remote_touch import ROLE_PREFILL

    # Bound off its advertised IP: no self-echo, only the resolved name matches.
    p_dns = _free_udp_port()
    hub_dns = RemoteTouchTransport(
        port=p_dns,
        key_namespace=NS,
        bind_host="127.0.0.2",
        registry_host="localhost",
        hello_port=p_dns,
        store_server_ip="127.0.0.1",
        role=ROLE_PREFILL,
        hello_interval_s=0.1,
    )
    p_vip = _free_udp_port()
    hub_vip = RemoteTouchTransport(
        port=p_vip,
        key_namespace=NS,
        bind_host="0.0.0.0",
        registry_host="127.0.0.9",
        hello_port=p_vip,
        store_server_ip="127.0.0.1",
        role=ROLE_PREFILL,
        hello_interval_s=0.1,
    )
    try:
        assert _wait_until(lambda: hub_dns._is_hub)
        assert _wait_until(lambda: hub_vip._is_hub)
    finally:
        hub_vip.close()
        hub_dns.close()


@pytest.mark.parametrize("hub_role", ["prefill", "decode"])
def test_remote_touch_every_prefill_reaches_every_decode_from_any_hub(hub_role):
    """Whichever role hosts the registry address, and even behind a non-hairpin
    VIP that never echoes back to its owner, every Prefill targets every Decode."""
    from vllm_torchtpu.offload.remote_touch import ROLE_DECODE, ROLE_PREFILL

    port = _free_udp_port()

    def _peer(role: int, ip: str, **kwargs) -> RemoteTouchTransport:
        return RemoteTouchTransport(
            key_namespace=NS,
            bind_host="127.0.0.1",
            hello_port=port,
            store_server_ip=ip,
            role=role,
            hello_interval_s=0.1,
            **kwargs,
        )

    # 127.0.0.9 does not loop back to 127.0.0.1: owner never sees self-echo.
    owner_role = ROLE_PREFILL if hub_role == "prefill" else ROLE_DECODE
    owner = _peer(owner_role, "127.0.0.1", port=port, registry_host="127.0.0.9")
    others = [
        _peer(role, f"127.0.0.{i + 2}", port=0, registry_host="127.0.0.1")
        for i, role in enumerate((ROLE_PREFILL, ROLE_DECODE))
    ]
    peers = [owner, *others]
    try:
        decodes = {("127.0.0.1", p.bound_port) for p in peers if p._role == ROLE_DECODE}
        for p in peers:
            want = decodes if p._role == ROLE_PREFILL else set()
            assert _wait_until(lambda p=p, want=want: set(p._active_peers()) == want)
        assert not owner._is_hub
    finally:
        for p in peers:
            p.close()


def test_remote_touch_static_peers_override_and_initial_role():
    """Explicit static peers disable auto-discovery, filter self, and never let
    Decode send hints; TPURaidenStoreOffloadingSpec sets initial role at init."""
    from vllm_torchtpu.offload.remote_touch import ROLE_DECODE, ROLE_PREFILL

    p_port = _free_udp_port()
    d_port = _free_udp_port()
    static_p = RemoteTouchTransport(
        port=p_port,
        key_namespace=NS,
        bind_host="127.0.0.1",
        registry_host="127.0.0.1",
        hello_port=p_port,
        store_server_ip="127.0.0.1",
        static_peers=[("127.0.0.1", p_port), ("127.0.0.1", d_port)],
        role=ROLE_PREFILL,
    )
    static_d = RemoteTouchTransport(
        port=d_port,
        key_namespace=NS,
        bind_host="127.0.0.1",
        registry_host="127.0.0.1",
        hello_port=p_port,
        store_server_ip="127.0.0.2",
        static_peers=[("127.0.0.1", p_port)],
        role=ROLE_DECODE,
    )
    try:
        assert not static_p._is_hub
        assert not static_p._send_hello
        assert static_p._active_peers() == [("127.0.0.1", d_port)]
        assert static_d._active_peers() == []
        # Inbound discovery HELLO is ignored in static-override mode.
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as raw:
            raw.sendto(encode_hello(777, NS), ("127.0.0.1", p_port))
        time.sleep(0.05)
        assert static_p._active_peers() == [("127.0.0.1", d_port)]
        assert static_p.snapshot_stats()["hello_recv"] == 0
    finally:
        static_d.close()
        static_p.close()

    # The spec derives the role and the manager's transport starts with it.
    captured: dict[str, int] = {}

    def _fake_mgr(**kwargs):
        captured["role"] = kwargs["remote_touch_role"]
        return SimpleNamespace()

    for chunk_range, expected_role in (
        ([48, None], ROLE_PREFILL),
        ([0, 48], ROLE_DECODE),
    ):
        captured.clear()
        spec = _build_spec({"store_chunk_index_range": chunk_range})
        with patch(
            "vllm_torchtpu.offload.raiden_store.RaidenOffloadingManager",
            side_effect=_fake_mgr,
        ):
            spec.get_manager()
        assert captured["role"] == expected_role
        mgr = make_manager(
            FakeKVCacheStore(),
            device_block_size_factor=1,
            key_namespace=NS,
            remote_touch_port=_free_udp_port(),
            remote_touch_peers=[("127.0.0.1", d_port)],
            remote_touch_role=captured["role"],
        )
        try:
            assert mgr._remote_touch._role == expected_role
        finally:
            mgr.shutdown()
