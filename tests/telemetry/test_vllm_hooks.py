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
"""Unit tests for 3P agentic telemetry hooks, IPC, DP tagging, and drop recovery."""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import re
import sys
import threading
import time
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
from prometheus_client import REGISTRY, CollectorRegistry

from vllm_torchtpu.telemetry import ipc
from vllm_torchtpu.telemetry import vllm_hooks as hooks_mod
from vllm_torchtpu.telemetry.token_breakdown import SPAN_ATTRIBUTE_KEYS
from vllm_torchtpu.telemetry.vllm_hooks import (
    AGENT_TRACE_HEADERS,
    AgenticTelemetryService,
    extract_agent_headers,
    extract_kv_transfer_attributes,
    install_agentic_telemetry_patches,
    patch_engine_core_client,
    patch_output_processor,
    patch_trace_headers,
    register_agentic_drop_collector,
    reset_telemetry_service,
    resolve_effective_block_size,
    sync_block_size_from_config,
)


@pytest.fixture(autouse=True)
def _isolate_telemetry_globals(monkeypatch, tmp_path):
    """Isolate module-level block-size, token, and shm state across tests."""
    monkeypatch.setattr(hooks_mod, "_DETECTED_VLLM_BLOCK_SIZE", None)
    monkeypatch.setattr(hooks_mod, "_DETECTED_MAX_MODEL_LEN", 0)
    monkeypatch.setattr(hooks_mod, "_DETECTED_DP_RANK", None)
    monkeypatch.setattr(hooks_mod, "_CREATED_BLOCK_SIZE_SYNC_PATH", None)
    monkeypatch.setattr(ipc, "shm_dir", lambda: str(tmp_path))
    ipc.reset_server_token_for_tests("test-server-tok")
    monkeypatch.delenv("VLLM_TPU_AGENTIC_BLOCK_SIZE", raising=False)
    monkeypatch.delenv("VLLM_TPU_AGENTIC_MAX_QUEUED_TOKENS", raising=False)
    monkeypatch.delenv("VLLM_TPU_REPLICA_ID", raising=False)
    monkeypatch.delenv("VLLM_TPU_AGENTIC_SPAN_LOG", raising=False)
    yield
    svc = hooks_mod._SERVICE
    if svc is not None:
        svc.shutdown_async()
    hooks_mod._SERVICE = None
    hooks_mod._cleanup_published_block_size_file()
    ipc.reset_server_token_for_tests(None)


def _make_req_state(
    req_id: str,
    prompt_token_ids: list[int],
    *,
    num_cached_tokens: int = 0,
    trace_headers: dict[str, str] | None = None,
    output_token_ids: list[int] | None = None,
    is_prefilling: bool = True,
    streaming_input: bool = False,
    lora_name: str | None = None,
    cache_salt: str | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        request_id=req_id,
        external_req_id=f"ext-{req_id}",
        prompt_token_ids=prompt_token_ids,
        num_cached_tokens=num_cached_tokens,
        trace_headers=trace_headers,
        detokenizer=SimpleNamespace(output_token_ids=list(output_token_ids or [])),
        is_prefilling=is_prefilling,
        streaming_input=streaming_input,
        lora_name=lora_name,
        _agentic_cache_salt=cache_salt,
        stats=None,
    )


def _make_output(
    req_id: str,
    *,
    num_cached_tokens: int = 0,
    num_external_cached_tokens: int = 0,
    new_token_ids: list[int] | None = None,
    finish_reason: str | None = "stop",
    trace_headers: dict[str, str] | None = None,
    kv_transfer_params: dict[str, object] | None = None,
    dp_rank: int | None = None,
) -> SimpleNamespace:
    out = SimpleNamespace(
        request_id=req_id,
        num_cached_tokens=num_cached_tokens,
        num_external_computed_tokens=num_external_cached_tokens,
        prefill_stats=SimpleNamespace(
            num_cached_tokens=num_cached_tokens,
            num_external_cached_tokens=num_external_cached_tokens,
        ),
        new_token_ids=list(new_token_ids or []),
        finish_reason=finish_reason,
        trace_headers=trace_headers,
        kv_transfer_params=kv_transfer_params,
        error=None,
    )
    if dp_rank is not None:
        out.dp_rank = dp_rank
    return out


def test_session_ids_are_keyed_hashed_and_never_emitted_raw(tmp_path):
    """Raw customer session IDs must never appear in OTel spans or JSONL logs."""
    log_path = tmp_path / "spans.jsonl"
    raw_sid = "customer-acme-secret-session-42"
    raw_parent = "customer-acme-parent-root-7"

    svc_a = AgenticTelemetryService(
        block_size=4, replica_id="rep-a", span_log_path=str(log_path)
    )
    svc_b = AgenticTelemetryService(block_size=4, replica_id="rep-b")

    hdrs = {
        "x-agent-session-id": raw_sid,
        "x-agent-parent-session-id": raw_parent,
        "x-agent-turn-id": "1",
    }
    req = _make_req_state("r1", list(range(8)), trace_headers=hdrs)
    out = _make_output("r1", new_token_ids=[100, 101], trace_headers=hdrs)

    attrs = svc_a.build_span_attributes(req, out)

    assert attrs["gen_ai.session.id"] == svc_a.hash_session_id(raw_sid)
    assert attrs["gen_ai.session.parent_id"] == svc_a.hash_session_id(raw_parent)
    assert re.fullmatch(r"[0-9a-f]{24}", attrs["gen_ai.session.id"])
    assert re.fullmatch(r"[0-9a-f]{24}", attrs["gen_ai.session.parent_id"])
    assert attrs["gen_ai.session.id"] != svc_b.hash_session_id(raw_sid)
    assert attrs["gen_ai.session.turn_id"] == 1
    assert attrs["vllm.server.dp_rank"] == 0
    assert attrs["vllm.usage.session_attribution_available"] is True

    serialized_attrs = json.dumps(attrs)
    assert raw_sid not in serialized_attrs
    assert raw_parent not in serialized_attrs

    log_text = log_path.read_text(encoding="utf-8")
    assert raw_sid not in log_text
    assert raw_parent not in log_text
    parsed_log = json.loads(log_text.strip())
    assert parsed_log["gen_ai.session.id"] == attrs["gen_ai.session.id"]
    assert parsed_log["vllm.server.dp_rank"] == 0


def test_no_session_request_emits_only_per_request_counts():
    """Requests without session handles must not fabricate session categories."""
    svc = AgenticTelemetryService(block_size=4, replica_id="rep-0")
    req = _make_req_state("r-nosess", list(range(12)), trace_headers={})
    out = _make_output("r-nosess", num_cached_tokens=4, trace_headers={})

    attrs = svc.build_span_attributes(req, out)

    assert attrs["vllm.usage.session_attribution_available"] is False
    assert attrs[SPAN_ATTRIBUTE_KEYS["cache_hit"]] == 4
    assert attrs["vllm.usage.uncached_input_tokens"] == 8
    assert "gen_ai.session.id" not in attrs
    assert "gen_ai.session.parent_id" not in attrs
    assert SPAN_ATTRIBUTE_KEYS["new_input"] not in attrs
    assert SPAN_ATTRIBUTE_KEYS["routing_loss"] not in attrs
    assert SPAN_ATTRIBUTE_KEYS["affinity_honored_eviction"] not in attrs
    assert attrs["vllm.server.dp_rank"] == 0


def test_missing_block_size_never_guesses_16():
    """Without an explicit or published block size, stay unavailable instead of 16."""
    svc = AgenticTelemetryService(replica_id="rep-noblock")
    assert svc.session_tracker is None

    hdrs = {"x-agent-session-id": "s-unknown", "x-agent-turn-id": "1"}
    req = _make_req_state("r1", list(range(32)), trace_headers=hdrs)
    out = _make_output("r1", num_cached_tokens=16, trace_headers=hdrs)
    attrs = svc.build_span_attributes(req, out)

    assert svc.session_tracker is None
    assert attrs["vllm.usage.session_attribution_available"] is False
    assert attrs[SPAN_ATTRIBUTE_KEYS["cache_hit"]] == 16
    assert attrs["vllm.usage.uncached_input_tokens"] == 16
    assert SPAN_ATTRIBUTE_KEYS["new_input"] not in attrs


def test_block_size_ipc_pid1_foreign_newer_isolation_and_genuine_retry(
    monkeypatch, tmp_path
):
    """Covers PID-1 reader, newer foreign-token isolation, dead pruning, and retry."""
    replica_id = "shared-host"
    my_token = "tok-server-a"
    foreign_token = "tok-server-b"
    ipc.reset_server_token_for_tests(my_token)

    # Start API server service BEFORE engine publishes block size.
    svc = AgenticTelemetryService(replica_id=replica_id, server_token=my_token)
    assert svc.session_tracker is None
    assert svc._block_size_checked is False

    # First check runs on request 1 and finds no file yet -> marks checked=True.
    hdrs1 = {"x-agent-session-id": "s-retry", "x-agent-turn-id": "1"}
    b1 = svc.on_prefill_output(
        _make_req_state("r1", list(range(256)), trace_headers=hdrs1),
        _make_output("r1", trace_headers=hdrs1),
    )
    assert b1.session_attribution_available is False
    assert svc._block_size_checked is True
    assert svc.session_tracker is None

    # Foreign server (sharing host/launcher) publishes block_size=64 with a MUCH
    # newer timestamp than our own engine's 256 file.
    foreign_prefix = os.path.join(
        str(tmp_path), ipc.scoped_prefix("block_size", replica_id, foreign_token)
    )
    foreign_path = f"{foreign_prefix}_{os.getpid()}.json"
    ipc.atomic_write_json(
        foreign_path,
        {
            "block_size": 64,
            "pid": os.getpid(),
            "replica_id": replica_id,
            "server_token": foreign_token,
            "started_at": time.monotonic() + 10_000.0,
        },
    )

    # Dead-PID stale file for our own server token should be unlinked & ignored.
    own_prefix = os.path.join(
        str(tmp_path), ipc.scoped_prefix("block_size", replica_id, my_token)
    )
    dead_path = f"{own_prefix}_99999999.json"
    ipc.atomic_write_json(
        dead_path,
        {
            "block_size": 32,
            "pid": 99_999_999,
            "replica_id": replica_id,
            "server_token": my_token,
            "started_at": time.monotonic() + 5_000.0,
        },
    )

    # Our own engine publishes finalized block_size=256.
    hooks_mod._publish_block_size_sync(
        256, replica_id=replica_id, server_token=my_token
    )

    # Simulate container API server as PID 1 (ppid 0) and advance past retry window.
    monkeypatch.setattr(os, "getpid", lambda: 1)
    monkeypatch.setattr(os, "getppid", lambda: 0)
    svc._last_block_size_check_ts -= hooks_mod._BLOCK_SIZE_RETRY_INTERVAL_S + 0.5

    # Second request exercises the retry path since _block_size_checked is True.
    hdrs2 = {"x-agent-session-id": "s-retry", "x-agent-turn-id": "1"}
    b2 = svc.on_prefill_output(
        _make_req_state("r2", list(range(512)), trace_headers=hdrs2),
        _make_output("r2", num_cached_tokens=256, trace_headers=hdrs2),
    )

    assert svc.session_tracker is not None
    assert svc.session_tracker.block_size == 256
    assert b2.session_attribution_available is True
    assert b2.cache_hit == 256
    assert b2.new_input == 256
    assert not os.path.exists(dead_path)
    assert os.path.exists(foreign_path)


def test_resolve_effective_block_size_max_pcp_dcp():
    """Shared helper applies max(pcp, dcp) and rejects concurrent PCP + DCP."""
    cfg_pcp = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=64),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=4, decode_context_parallel_size=1
        ),
    )
    cfg_dcp = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=64),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1, decode_context_parallel_size=8
        ),
    )
    cfg_both = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=64),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=2, decode_context_parallel_size=2
        ),
    )

    assert resolve_effective_block_size(cfg_pcp) == 256
    assert resolve_effective_block_size(cfg_dcp) == 512
    with pytest.raises(ValueError, match="Concurrent PCP and DCP"):
        resolve_effective_block_size(cfg_both)


def test_agentic_env_vars_in_tpu_compile_env_ignored():
    """All host-only agentic env vars must be ignored by XLA compile cache keys."""
    src_path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "src",
        "vllm_torchtpu",
        "compilation",
        "tpu_compiler.py",
    )
    with open(src_path, encoding="utf-8") as f:
        text = f.read()
    start = text.index("_TPU_COMPILE_ENV_IGNORED = {")
    end = text.index("}", start) + 1
    block = text[start:end]
    for var in (
        "VLLM_TPU_AGENTIC_TELEMETRY",
        "VLLM_TPU_REPLICA_ID",
        "VLLM_TPU_AGENTIC_SERVER_TOKEN",
        "VLLM_TPU_AGENTIC_SPAN_LOG",
        "VLLM_TPU_AGENTIC_BLOCK_SIZE",
        "VLLM_TPU_AGENTIC_MAX_QUEUED_TOKENS",
    ):
        assert f'"{var}"' in block


def test_dropped_finish_does_not_degrade_own_queued_prefill_and_preserves_eviction():
    """Dropped Turn 2 finish leaves Turn 2 clean and degrades only Turn 3."""
    svc = AgenticTelemetryService(
        block_size=4,
        replica_id="rep-drop",
        async_worker=True,
        async_queue_maxsize=2,
    )
    try:
        # Turn 1 completes cleanly (prompt 8 + reply 4 = 12 tokens).
        h1 = {"x-agent-session-id": "s-drop", "x-agent-turn-id": "1"}
        r1 = _make_req_state(
            "r1", list(range(8)), output_token_ids=[8, 9, 10, 11], trace_headers=h1
        )
        o1 = _make_output("r1", new_token_ids=[8, 9, 10, 11], trace_headers=h1)
        assert svc.enqueue_prefill_output(r1, o1) is True
        assert svc.enqueue_request_finished(r1, o1) is True
        assert svc.flush_async(timeout=5.0) is True

        # Hold worker on a gate and fill queue slots with Turn 2 prefill + blocker.
        started = threading.Event()
        release = threading.Event()

        def _gate() -> None:
            started.set()
            release.wait(timeout=5.0)

        assert svc._enqueue_async(_gate) is True
        assert started.wait(timeout=5.0) is True

        h2 = {"x-agent-session-id": "s-drop", "x-agent-turn-id": "2"}
        r2 = _make_req_state(
            "r2", list(range(16)), output_token_ids=[16, 17, 18, 19], trace_headers=h2
        )
        o2 = _make_output(
            "r2", num_cached_tokens=12, new_token_ids=[16, 17, 18, 19], trace_headers=h2
        )
        # Queue has capacity 2: item 1 = Turn 2 prefill, item 2 = dummy filler.
        assert svc.enqueue_prefill_output(r2, o2) is True
        assert svc._enqueue_async(lambda: None) is True

        # Queue is full: Turn 2 finish drops while Turn 2 prefill is still queued.
        assert svc.enqueue_request_finished(r2, o2) is False
        assert svc.dropped_async_events == 1

        # Release worker so Turn 2's queued prefill executes.
        release.set()
        assert svc.flush_async(timeout=5.0) is True

        # Turn 2's own prefill must NOT have been degraded by its own dropped finish.
        t2_inflight = svc._inflight.peek("r2")
        assert t2_inflight is not None and t2_inflight.breakdown is not None
        assert t2_inflight.breakdown.attribution_degraded is False
        assert t2_inflight.breakdown.cache_hit == 12
        assert t2_inflight.breakdown.new_input == 4

        # Turn 3 arrives with 4 tokens cached (sealed block [4..8) of Turn 1 evicted;
        # trailing unsealed block [8..12) was never cached in HBM).
        h3 = {"x-agent-session-id": "s-drop", "x-agent-turn-id": "3"}
        r3 = _make_req_state(
            "r3", list(range(20)), output_token_ids=[20, 21, 22, 23], trace_headers=h3
        )
        o3 = _make_output(
            "r3", num_cached_tokens=4, new_token_ids=[20, 21, 22, 23], trace_headers=h3
        )
        attrs3 = svc.build_span_attributes(r3, o3)
        assert attrs3["vllm.usage.attribution_degraded"] is True
        assert attrs3[SPAN_ATTRIBUTE_KEYS["routing_loss"]] == 0
        # Sealed Turn 1 block [4..8) stays affinity_honored_eviction, NOT routing_loss.
        assert attrs3[SPAN_ATTRIBUTE_KEYS["cache_hit"]] == 4
        assert attrs3[SPAN_ATTRIBUTE_KEYS["affinity_honored_eviction"]] == 4
        assert attrs3[SPAN_ATTRIBUTE_KEYS["new_input"]] == 12

        # Turn 4 returns to non-degraded attribution.
        h4 = {"x-agent-session-id": "s-drop", "x-agent-turn-id": "4"}
        r4 = _make_req_state("r4", list(range(28)), trace_headers=h4)
        o4 = _make_output("r4", num_cached_tokens=24, trace_headers=h4)
        attrs4 = svc.build_span_attributes(r4, o4)
        assert "vllm.usage.attribution_degraded" not in attrs4
        assert attrs4[SPAN_ATTRIBUTE_KEYS["cache_hit"]] == 24
        assert attrs4[SPAN_ATTRIBUTE_KEYS["new_input"]] == 4
    finally:
        svc.shutdown_async()


def test_dropped_finish_without_turn_id_still_protects_own_queued_prefill():
    """Even when turn_id is absent, current_req_id prevents degrading own prefill."""
    svc = AgenticTelemetryService(
        block_size=4,
        replica_id="rep-drop-notid",
        async_worker=True,
        async_queue_maxsize=2,
    )
    try:
        h = {"x-agent-session-id": "s-notid"}
        r1 = _make_req_state("r1", list(range(8)), trace_headers=h)
        o1 = _make_output("r1", trace_headers=h)
        svc.on_request_finished(r1, o1)

        started = threading.Event()
        release = threading.Event()

        def _gate() -> None:
            started.set()
            release.wait(timeout=5.0)

        assert svc._enqueue_async(_gate) is True
        assert started.wait(timeout=5.0) is True

        r2 = _make_req_state("r2", list(range(12)), trace_headers=h)
        o2 = _make_output("r2", num_cached_tokens=8, trace_headers=h)
        assert svc.enqueue_prefill_output(r2, o2) is True
        assert svc._enqueue_async(lambda: None) is True
        assert svc.enqueue_request_finished(r2, o2) is False

        release.set()
        assert svc.flush_async(timeout=5.0) is True
        t2_inflight = svc._inflight.peek("r2")
        assert t2_inflight is not None and t2_inflight.breakdown is not None
        assert t2_inflight.breakdown.attribution_degraded is False

        r3 = _make_req_state("r3", list(range(16)), trace_headers=h)
        o3 = _make_output("r3", num_cached_tokens=4, trace_headers=h)
        attrs3 = svc.build_span_attributes(r3, o3)
        assert attrs3["vllm.usage.attribution_degraded"] is True
        assert attrs3[SPAN_ATTRIBUTE_KEYS["affinity_honored_eviction"]] == 4
    finally:
        svc.shutdown_async()


def test_sync_block_size_ordering_runs_after_earlier_queued_tasks(monkeypatch):
    """Blocked-worker test: queued turns finish at bs=4 before switching to bs=8."""
    monkeypatch.setenv("VLLM_TPU_AGENTIC_TELEMETRY", "1")
    svc = AgenticTelemetryService(block_size=4, replica_id="rep-ord", async_worker=True)
    reset_telemetry_service(svc)
    try:
        started = threading.Event()
        release = threading.Event()

        def _gate() -> None:
            started.set()
            release.wait(timeout=5.0)

        assert svc._enqueue_async(_gate) is True
        assert started.wait(timeout=5.0) is True

        # Queue Turn 1 ([0..7]) and Turn 2 (block 0 matches, block 1 mutates at 4).
        # At bs=4: mutation_offset_token_idx=4, eviction=4, mutation=4.
        # At bs=8 (if mutated directly from caller thread): block 0 diverges at 0.
        h1 = {"x-agent-session-id": "s-ord", "x-agent-turn-id": "1"}
        r1 = _make_req_state("r1", [0, 1, 2, 3, 4, 5, 6, 7], trace_headers=h1)
        o1 = _make_output("r1", trace_headers=h1)
        assert svc.enqueue_prefill_output(r1, o1) is True
        assert svc.enqueue_request_finished(r1, o1) is True

        h2 = {"x-agent-session-id": "s-ord", "x-agent-turn-id": "2"}
        r2 = _make_req_state("r2", [0, 1, 2, 3, 999, 5, 6, 7], trace_headers=h2)
        o2 = _make_output("r2", num_cached_tokens=0, trace_headers=h2)
        t2_attrs: dict[str, object] = {}

        assert (
            svc._enqueue_async(
                lambda: t2_attrs.update(svc.build_span_attributes(r2, o2))
            )
            is True
        )

        # Call sync_block_size_from_config(bs=8) WHILE worker is blocked on gate!
        cfg_bs8 = SimpleNamespace(
            cache_config=SimpleNamespace(block_size=8),
            parallel_config=SimpleNamespace(
                prefill_context_parallel_size=1, decode_context_parallel_size=1
            ),
            model_config=SimpleNamespace(max_model_len=4096),
        )
        sync_block_size_from_config(cfg_bs8)

        release.set()
        assert svc.flush_async(timeout=5.0) is True

        # Turn 2 MUST have executed at block_size=4, NOT 8!
        assert t2_attrs["gen_ai.usage.mutation_offset_token_idx"] == 4
        assert t2_attrs[SPAN_ATTRIBUTE_KEYS["affinity_honored_eviction"]] == 4
        assert t2_attrs[SPAN_ATTRIBUTE_KEYS["prefix_mutation_loss"]] == 4
        # And afterward the queued block-size switch to 8 took effect.
        assert svc.session_tracker is not None
        assert svc.session_tracker.block_size == 8
    finally:
        svc.shutdown_async()


def test_streaming_prompt_snapshot_survives_in_place_mutation_and_clear():
    """In-place mutation or clearing of streaming_prompt must not corrupt worker."""
    svc = AgenticTelemetryService(
        block_size=4, replica_id="rep-stream", async_worker=True
    )
    try:
        started = threading.Event()
        release = threading.Event()

        def _gate() -> None:
            started.set()
            release.wait(timeout=5.0)

        assert svc._enqueue_async(_gate) is True
        assert started.wait(timeout=5.0) is True

        streaming_prompt = [10, 11, 12, 13, 14, 15, 16, 17]
        h1 = {"x-agent-session-id": "s-stream", "x-agent-turn-id": "1"}
        r1 = _make_req_state(
            "r1", streaming_prompt, streaming_input=True, trace_headers=h1
        )
        o1 = _make_output("r1", trace_headers=h1)
        assert svc.enqueue_prefill_output(r1, o1) is True
        assert svc.enqueue_request_finished(r1, o1) is True

        # Mutate existing elements in place AND clear the buffer before worker runs!
        streaming_prompt[0] = 999999
        streaming_prompt[4] = 888888
        streaming_prompt.clear()

        release.set()
        assert svc.flush_async(timeout=5.0) is True

        # Turn 2 repeats the ORIGINAL [10..17] + 4 new tokens -> zero mutation loss!
        h2 = {"x-agent-session-id": "s-stream", "x-agent-turn-id": "2"}
        r2 = _make_req_state(
            "r2", [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21], trace_headers=h2
        )
        o2 = _make_output("r2", num_cached_tokens=8, trace_headers=h2)
        attrs2 = svc.build_span_attributes(r2, o2)
        assert attrs2[SPAN_ATTRIBUTE_KEYS["cache_hit"]] == 8
        assert attrs2[SPAN_ATTRIBUTE_KEYS["prefix_mutation_loss"]] == 0
        assert attrs2[SPAN_ATTRIBUTE_KEYS["new_input"]] == 4
    finally:
        svc.shutdown_async()


def test_internal_dp_rank_capture_and_cross_dp_routing_loss():
    """EngineCoreClient patch stamps vllm.server.dp_rank and isolates DP KV caches."""
    svc = AgenticTelemetryService(block_size=4, replica_id="rep-dp")

    class _FakeAsyncMPClient:
        def __init__(self, packets):
            self._packets = list(packets)

        async def get_output_async(self):
            return self._packets.pop(0)

    class _FakeSyncMPClient:
        def __init__(self, packet):
            self._packet = packet

        def get_output(self):
            return self._packet

    core_mod = SimpleNamespace(
        AsyncMPClient=_FakeAsyncMPClient,
        SyncMPClient=_FakeSyncMPClient,
    )
    patch_engine_core_client(core_client_mod=core_mod, service=svc)

    h1 = {"x-agent-session-id": "s-dp", "x-agent-turn-id": "1"}
    h2 = {"x-agent-session-id": "s-dp", "x-agent-turn-id": "2"}
    h3 = {"x-agent-session-id": "s-dp", "x-agent-turn-id": "3"}
    h4 = {"x-agent-session-id": "s-dp", "x-agent-turn-id": "4"}

    o1 = _make_output("r1", new_token_ids=[8, 9, 10, 11], trace_headers=h1)
    o2 = _make_output("r2", num_cached_tokens=0, trace_headers=h2)
    o3 = _make_output("r3", num_cached_tokens=0, trace_headers=h3)
    o4 = _make_output("r4", num_cached_tokens=12, trace_headers=h4)

    async_client = _FakeAsyncMPClient(
        [
            SimpleNamespace(engine_index=0, outputs=[o1]),
            SimpleNamespace(engine_index=1, outputs=[o2]),
            SimpleNamespace(engine_index=0, outputs=[o3]),
        ]
    )
    sync_client = _FakeSyncMPClient(SimpleNamespace(engine_index=0, outputs=[o4]))

    # Turn 1 on DP rank 0.
    asyncio.run(async_client.get_output_async())
    r1 = _make_req_state(
        "r1", list(range(8)), output_token_ids=[8, 9, 10, 11], trace_headers=h1
    )
    a1 = svc.build_span_attributes(r1, o1)
    assert a1["vllm.server.dp_rank"] == 0
    assert a1[SPAN_ATTRIBUTE_KEYS["new_input"]] == 8

    # Turn 2 hops to DP rank 1 -> separate HBM KV cache -> routing_loss, NOT eviction!
    asyncio.run(async_client.get_output_async())
    r2 = _make_req_state("r2", list(range(16)), trace_headers=h2)
    a2 = svc.build_span_attributes(r2, o2)
    assert a2["vllm.server.dp_rank"] == 1
    assert a2["gen_ai.session.id"] == a1["gen_ai.session.id"]
    assert a2[SPAN_ATTRIBUTE_KEYS["routing_loss"]] == 16
    assert a2[SPAN_ATTRIBUTE_KEYS["affinity_honored_eviction"]] == 0

    # Turn 3 returns to DP rank 0 (revisit hop: prior.turn_id=1, turn_id=3 > 2).
    asyncio.run(async_client.get_output_async())
    r3 = _make_req_state("r3", list(range(12)), trace_headers=h3)
    a3 = svc.build_span_attributes(r3, o3)
    assert a3["vllm.server.dp_rank"] == 0
    assert a3[SPAN_ATTRIBUTE_KEYS["routing_loss"]] == 12

    # Turn 4 stays on DP rank 0 -> full cache hit on Turn 3's 12 tokens + 4 new!
    sync_client.get_output()
    r4 = _make_req_state("r4", list(range(16)), trace_headers=h4)
    a4 = svc.build_span_attributes(r4, o4)
    assert a4["vllm.server.dp_rank"] == 0
    assert a4[SPAN_ATTRIBUTE_KEYS["cache_hit"]] == 12
    assert a4[SPAN_ATTRIBUTE_KEYS["new_input"]] == 4


def test_output_processor_cache_key_isolation_and_signature_caching(monkeypatch):
    """Patches trace headers, forwards cache_salt/lora_name, and caches signature()."""
    svc = AgenticTelemetryService(block_size=4, replica_id="rep-op", async_worker=True)
    emitted: list[dict[str, object]] = []
    sig_calls = 0
    real_sig = inspect.signature

    def _counting_sig(obj, *args, **kwargs):
        nonlocal sig_calls
        sig_calls += 1
        return real_sig(obj, *args, **kwargs)

    monkeypatch.setattr(inspect, "signature", _counting_sig)

    def _fake_instrument(
        span_name, start_time, end_time=None, attributes=None, context=None, kind=None
    ):
        emitted.append(
            {
                "span_name": span_name,
                "start_time": start_time,
                "end_time": end_time,
                "attributes": dict(attributes or {}),
            }
        )

    class _FakeOutputProcessor:
        def __init__(self):
            self.request_states = {}
            self.tracing_enabled = True

        def add_request(self, request, prompt=None, parent_req=None, request_index=0):
            self.request_states[request.request_id] = _make_req_state(
                request.request_id,
                list(request.prompt_token_ids),
                lora_name=getattr(request, "lora_name", None),
            )

        def abort_requests(self, request_ids):
            for rid in request_ids:
                self.request_states.pop(rid, None)
            return list(request_ids)

        def process_outputs(self, engine_core_outputs):
            for out in engine_core_outputs:
                st = self.request_states.get(out.request_id)
                if st is None:
                    continue
                st.is_prefilling = False
                if out.finish_reason is not None:
                    self.request_states.pop(out.request_id, None)
                    self.do_tracing(out, st, None)
            return SimpleNamespace(request_outputs=[], reqs_to_abort=[])

        def do_tracing(self, engine_core_output, req_state, iteration_stats):
            op_mod.instrument_manual(
                span_name="llm_request",
                start_time=12345,
                attributes={"base": 1},
            )

    tracing_mod = SimpleNamespace(
        TRACE_HEADERS=["traceparent", "tracestate"],
        contains_trace_headers=lambda hdrs: any(
            h in hdrs for h in tracing_mod.TRACE_HEADERS
        ),
        extract_trace_headers=lambda hdrs: {
            h: hdrs[h] for h in tracing_mod.TRACE_HEADERS if h in hdrs
        },
    )
    op_mod = SimpleNamespace(
        OutputProcessor=_FakeOutputProcessor,
        instrument_manual=_fake_instrument,
    )

    patch_trace_headers(tracing_mod, refresh_consumers=False)
    for hdr in AGENT_TRACE_HEADERS:
        assert hdr in tracing_mod.TRACE_HEADERS
    patch_output_processor(
        output_processor_cls=_FakeOutputProcessor,
        output_processor_mod=op_mod,
        service=svc,
    )

    try:
        op = _FakeOutputProcessor()
        for idx, salt in ((1, "tenant-a"), (2, "tenant-b")):
            raw_hdrs = {
                "X-Agent-Session-Id": "sess-salt",
                "X-Agent-Turn-Id": str(idx),
            }
            assert tracing_mod.contains_trace_headers(raw_hdrs) is True
            tracing_mod.extract_trace_headers(raw_hdrs)
            req = SimpleNamespace(
                request_id=f"r{idx}",
                prompt_token_ids=list(range(8)),
                trace_headers=None,
                cache_salt=salt,
                lora_name=None,
                data_parallel_rank=0,
            )
            op.add_request(req)
            op.process_outputs(
                [_make_output(f"r{idx}", num_cached_tokens=0, finish_reason="stop")]
            )

        assert svc.flush_async(timeout=5.0) is True
        assert len(emitted) == 2
        assert sig_calls == 1
        t2_attrs = emitted[1]["attributes"]
        assert isinstance(t2_attrs, dict)
        # Switching cache_salt invalidates prior prefix at offset 0.
        assert t2_attrs[SPAN_ATTRIBUTE_KEYS["prefix_mutation_loss"]] == 8
        assert t2_attrs["gen_ai.usage.mutation_offset_token_idx"] == 0
        assert "sess-salt" not in json.dumps(t2_attrs)
    finally:
        svc.shutdown_async()


def test_drop_metrics_collector_isolated_registry_leaves_global_untouched():
    """Isolated registry exports drop counts without polluting global REGISTRY."""
    before_global = {m.name for m in REGISTRY.collect()}
    svc = AgenticTelemetryService(
        block_size=4,
        replica_id="rep-metrics",
        async_worker=True,
        async_queue_maxsize=1,
        async_max_queued_tokens=10,
    )
    try:
        svc._record_async_drop(reason="queue_full", tracker_session_id="s1")
        svc._record_async_drop(reason="token_budget", tracker_session_id="s1")
        svc._record_async_drop(reason="token_budget", deferrable=True)

        reg = CollectorRegistry()
        register_agentic_drop_collector(registry=reg, service=svc)

        samples = {}
        for fam in reg.collect():
            for sample in fam.samples:
                if sample.name == "vllm:agentic_telemetry_dropped_events_total":
                    samples[(sample.labels["replica_id"], sample.labels["reason"])] = (
                        sample.value
                    )

        assert samples[("rep-metrics", "queue_full")] == 1.0
        assert samples[("rep-metrics", "token_budget")] == 1.0
        assert samples[("rep-metrics", "prefill_deferred")] == 1.0

        after_global = {m.name for m in REGISTRY.collect()}
        assert after_global == before_global
    finally:
        svc.shutdown_async()


def test_extract_agent_headers_and_kv_transfer_attributes():
    sid, parent, turn = extract_agent_headers(
        {
            "X-Agent-Session-Id": "s1",
            "X-Agent-Parent-Session-Id": "p0",
            "X-Agent-Turn-Index": "3",
        }
    )
    assert (sid, parent, turn) == ("s1", "p0", 3)

    kv = extract_kv_transfer_attributes(
        kv_transfer_params={
            "dram_tokens": 256,
            "p2p_tokens": 64,
            "ssd_tokens": 0,
            "dram_bytes": 1_048_576,
            "dram_ms": 12.3456,
        },
        num_external_computed_tokens=384,
    )
    assert kv == {
        "vllm.kv_cache.external_computed_tokens": 384,
        "vllm.kv_cache.dram_tokens": 256,
        "vllm.kv_cache.p2p_tokens": 64,
    }


def test_real_tpu_platform_update_block_size_for_backend_publishes_final_size(
    monkeypatch,
):
    """Real TpuPlatform.update_block_size_for_backend call publishes finalized size."""
    pytest.importorskip("torch_tpu")
    from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

    monkeypatch.setenv("VLLM_TPU_AGENTIC_TELEMETRY", "1")
    ipc.reset_server_token_for_tests("real-platform-tok")

    class _FakeBackend:
        @staticmethod
        def get_page_size(_cfg):
            return 64

        @staticmethod
        def get_preferred_block_size(default):
            return default

        @staticmethod
        def get_min_page_size(_cfg):
            return 128

    # User passed --block-size 32, but min_page_size raises it to 128; PCP=2 -> 256.
    cfg = SimpleNamespace(
        cache_config=SimpleNamespace(
            block_size=32,
            user_specified_block_size=True,
        ),
        model_config=SimpleNamespace(
            is_hybrid=False,
            max_model_len=8192,
            hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"]),
        ),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=2,
            decode_context_parallel_size=1,
            data_parallel_index=1,
            data_parallel_rank=0,
        ),
        kv_transfer_config=None,
        additional_config={},
    )

    with (
        patch.object(TpuPlatform, "_find_non_ssm_backend", return_value=_FakeBackend),
        patch(
            "vllm_torchtpu.platforms.tpu_platform.unified_kv_layout_enabled",
            return_value=False,
        ),
        patch("vllm.config.vllm.set_current_vllm_config"),
    ):
        TpuPlatform.update_block_size_for_backend(cfg)

    assert cfg.cache_config.block_size == 128
    assert hooks_mod._read_published_block_size(server_token="real-platform-tok") == 256
    assert hooks_mod._DETECTED_DP_RANK == 1

    # Also exercise the backend_cls is None early-return path.
    cfg_none = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=64, user_specified_block_size=True),
        model_config=SimpleNamespace(max_model_len=4096),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            data_parallel_index=0,
            data_parallel_rank=0,
        ),
    )
    with patch.object(TpuPlatform, "_find_non_ssm_backend", return_value=None):
        TpuPlatform.update_block_size_for_backend(cfg_none)

    assert hooks_mod._read_published_block_size(server_token="real-platform-tok") == 64


def test_published_max_model_len_auto_sizes_api_server_queue_budget():
    """Engine-published max_model_len reaches API server and scales queue budget."""
    hooks_mod._publish_block_size_sync(
        128,
        replica_id="rep-mml",
        server_token="test-server-tok",
        max_model_len=1_000_000,
    )
    svc = AgenticTelemetryService(replica_id="rep-mml", server_token="test-server-tok")
    assert svc.session_tracker is not None
    assert svc.session_tracker.block_size == 128
    assert hooks_mod._DETECTED_MAX_MODEL_LEN == 1_000_000
    assert svc._async_max_queued_tokens == 32_000_000


def test_record_outputs_dp_rank_skips_lock_on_single_dp_rank0():
    """Single-DP rank-0 and repeated DP>1 decode steps skip locking."""
    svc = AgenticTelemetryService(block_size=4, replica_id="rep-nolock")
    lock_acquisitions = 0

    class _CountingLock:
        def __enter__(self):
            nonlocal lock_acquisitions
            lock_acquisitions += 1
            return self

        def __exit__(self, *_args):
            return False

    svc._dp_rank_lock = _CountingLock()  # type: ignore[assignment]
    svc.record_outputs_dp_rank(
        SimpleNamespace(engine_index=0, outputs=[SimpleNamespace(request_id="r0")])
    )
    assert svc.lookup_request_dp_rank("r0") is None
    assert svc._seen_nonzero_dp_rank is False
    # Only the lookup above acquired the lock; record_outputs_dp_rank did not.
    assert lock_acquisitions == 1

    # Once a non-zero engine_index arrives, DP tracking activates for first outputs.
    lock_acquisitions = 0
    svc.record_outputs_dp_rank(
        SimpleNamespace(
            engine_index=1,
            outputs=[SimpleNamespace(request_id="r1", finish_reason=None)],
        )
    )
    assert lock_acquisitions == 1

    # Repeated decode step for the same request skips the lock completely.
    svc.record_outputs_dp_rank(
        SimpleNamespace(
            engine_index=1,
            outputs=[SimpleNamespace(request_id="r1", finish_reason=None)],
        )
    )
    assert lock_acquisitions == 1

    # Finish step (or new request on rank 0) records cleanly.
    svc.record_outputs_dp_rank(
        SimpleNamespace(
            engine_index=0,
            outputs=[SimpleNamespace(request_id="r2", finish_reason=None)],
        )
    )
    assert lock_acquisitions == 2
    assert svc.lookup_request_dp_rank("r1") == 1
    assert svc.lookup_request_dp_rank("r2") == 0


def test_block_size_env_override_still_learns_published_max_model_len(monkeypatch):
    """Setting VLLM_TPU_AGENTIC_BLOCK_SIZE must not block max_model_len auto-sizing."""
    monkeypatch.setenv("VLLM_TPU_AGENTIC_BLOCK_SIZE", "64")

    # Case 1: IPC file published before service init.
    hooks_mod._publish_block_size_sync(
        128,
        replica_id="rep-env-bs",
        server_token="test-server-tok",
        max_model_len=1_000_000,
    )
    svc = AgenticTelemetryService(
        replica_id="rep-env-bs", server_token="test-server-tok"
    )
    assert svc.session_tracker is not None
    assert svc.session_tracker.block_size == 64
    assert hooks_mod._DETECTED_MAX_MODEL_LEN == 1_000_000
    assert svc._async_max_queued_tokens == 32_000_000

    # Case 2: Service initialized before IPC file is written; first prefill refreshes.
    hooks_mod._cleanup_published_block_size_file()
    monkeypatch.setattr(hooks_mod, "_DETECTED_MAX_MODEL_LEN", 0)
    svc_late = AgenticTelemetryService(
        replica_id="rep-env-bs-late", server_token="test-server-tok"
    )
    assert svc_late._async_max_queued_tokens == hooks_mod._ASYNC_MAX_QUEUED_TOKENS
    hooks_mod._publish_block_size_sync(
        128,
        replica_id="rep-env-bs-late",
        server_token="test-server-tok",
        max_model_len=1_200_000,
    )
    req = _make_req_state(
        "r-late", list(range(64)), trace_headers={"X-Agent-Session-Id": "s"}
    )
    svc_late.on_prefill_output(req, _make_output("r-late", finish_reason=None))
    assert hooks_mod._DETECTED_MAX_MODEL_LEN == 1_200_000
    assert svc_late._async_max_queued_tokens == 38_400_000


def test_queue_budget_override_cap_and_live_sync_update(monkeypatch):
    """Verify VLLM_TPU_AGENTIC_MAX_QUEUED_TOKENS override, 128M cap, and live sync."""
    monkeypatch.setenv("VLLM_TPU_AGENTIC_TELEMETRY", "1")

    # 1) Explicit env override wins over max_model_len.
    monkeypatch.setenv("VLLM_TPU_AGENTIC_MAX_QUEUED_TOKENS", "123456")
    monkeypatch.setattr(hooks_mod, "_DETECTED_MAX_MODEL_LEN", 1_000_000)
    svc_override = AgenticTelemetryService(block_size=16, replica_id="rep-q")
    assert svc_override._async_max_queued_tokens == 123456
    monkeypatch.delenv("VLLM_TPU_AGENTIC_MAX_QUEUED_TOKENS")

    # 2) Auto-sizing clamps at _ASYNC_AUTO_MAX_QUEUED_TOKENS_CAP (128M).
    monkeypatch.setattr(hooks_mod, "_DETECTED_MAX_MODEL_LEN", 10_000_000)
    svc_cap = AgenticTelemetryService(block_size=16, replica_id="rep-q")
    assert (
        svc_cap._async_max_queued_tokens == hooks_mod._ASYNC_AUTO_MAX_QUEUED_TOKENS_CAP
    )

    # 3) sync_block_size_from_config updates an already-constructed global service.
    monkeypatch.setattr(hooks_mod, "_DETECTED_MAX_MODEL_LEN", 0)
    live_svc = AgenticTelemetryService(block_size=16, replica_id="rep-q-live")
    reset_telemetry_service(live_svc)
    assert live_svc._async_max_queued_tokens == hooks_mod._ASYNC_MAX_QUEUED_TOKENS
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=1_000_000),
        cache_config=SimpleNamespace(block_size=32),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            data_parallel_index=0,
            data_parallel_rank=0,
        ),
    )
    sync_block_size_from_config(cfg)
    assert live_svc._async_max_queued_tokens == 32_000_000


def test_no_turn_id_finish_drop_does_not_degrade_own_prefill_on_interleaving():
    """When turn_id is unset and another request's queued task runs before R's
    prefill, R's dropped finish must NOT degrade R's own prefill, and MUST
    degrade the next turn for the same session."""
    svc = AgenticTelemetryService(
        block_size=4,
        replica_id="rep-noturn",
        async_worker=True,
        async_queue_maxsize=8,
        async_max_queued_tokens=20,
    )
    try:
        # Turn 1 completes normally (no turn_id header).
        p1 = list(range(8))
        o1 = list(range(8, 12))
        hdrs_s = {"X-Agent-Session-Id": "sess-noturn"}
        r1 = _make_req_state("r1", p1, output_token_ids=o1, trace_headers=hdrs_s)
        svc.enqueue_prefill_output(
            r1, _make_output("r1", num_cached_tokens=0, finish_reason=None)
        )
        svc.enqueue_request_finished(
            r1, _make_output("r1", new_token_ids=o1, finish_reason="stop")
        )
        assert svc.flush_async(timeout=5.0) is True

        # Pause worker thread so we can interleave another request + Turn 2's
        # prefill and then force Turn 2's finish to drop BEFORE either runs.
        gate = threading.Event()
        started = threading.Event()

        def _hold() -> None:
            started.set()
            gate.wait(timeout=5.0)

        assert svc._enqueue_async(_hold) is True
        assert started.wait(timeout=5.0) is True

        # Interleaved request from another session queued before Turn 2.
        r_other = _make_req_state(
            "r-other",
            list(range(100, 108)),
            trace_headers={"X-Agent-Session-Id": "other"},
        )
        assert svc.enqueue_prefill_output(
            r_other, _make_output("r-other", num_cached_tokens=0, finish_reason=None)
        )

        # Turn 2 prefill queued (8 + 8 = 16 <= 20 budget).
        p2 = p1 + o1 + list(range(200, 204))
        r2 = _make_req_state("r2", p2[:8], trace_headers=hdrs_s)
        r2.prompt_token_ids = p2
        # Enqueue prefill directly so it gets a lower sequence number than the drop.
        assert svc._enqueue_async(
            lambda: svc.on_prefill_output(
                _make_req_state("r2", p2, trace_headers=hdrs_s),
                _make_output("r2", num_cached_tokens=12, finish_reason=None),
            ),
            token_cost=4,
            request_id="r2",
            drop_request_id="r2",
            deferrable=True,
        )

        # Force Turn 2's finish to drop via token_budget (no turn_id).
        svc._record_async_drop(
            reason="token_budget",
            tracker_session_id="sess-noturn",
            turn_id=None,
            request_id="r2",
        )

        gate.set()
        assert svc.flush_async(timeout=5.0) is True

        # Turn 2 prefill must not degrade despite r-other running before it.
        r2_state = svc._inflight.peek("r2")
        assert r2_state is not None and r2_state.breakdown is not None
        assert r2_state.breakdown.attribution_degraded is False

        # Next turn (Turn 3) for the same session MUST be degraded.
        p3 = p2 + list(range(300, 308))
        r3 = _make_req_state("r3", p3, trace_headers=hdrs_s)
        svc.enqueue_prefill_output(
            r3, _make_output("r3", num_cached_tokens=4, finish_reason=None)
        )
        assert svc.flush_async(timeout=5.0) is True
        r3_state = svc._inflight.peek("r3")
        assert r3_state is not None and r3_state.breakdown is not None
        assert r3_state.breakdown.attribution_degraded is True
        assert r3_state.breakdown.affinity_honored_eviction == 4
    finally:
        svc.shutdown_async()


def test_install_agentic_telemetry_patches_rebinds_consumers_and_inproc_client(
    monkeypatch,
):
    """install_agentic_telemetry_patches() wires trace consumers, OutputProcessor,
    and InprocClient/MPClient when enabled."""
    monkeypatch.setenv("VLLM_TPU_AGENTIC_TELEMETRY", "1")
    monkeypatch.setattr(hooks_mod, "_PATCHES_LOGGED", False)
    ipc.reset_server_token_for_tests(None)

    svc = AgenticTelemetryService(block_size=4, replica_id="rep-install")
    reset_telemetry_service(svc)

    fake_tracing_utils = ModuleType("vllm.tracing.utils")
    fake_tracing_utils.TRACE_HEADERS = ["traceparent"]  # type: ignore[attr-defined]

    def _orig_contains(hdrs):
        return any(h in hdrs for h in fake_tracing_utils.TRACE_HEADERS)

    def _orig_extract(hdrs):
        return {h: hdrs[h] for h in fake_tracing_utils.TRACE_HEADERS if h in hdrs}

    fake_tracing_utils.contains_trace_headers = _orig_contains  # type: ignore[attr-defined]
    fake_tracing_utils.extract_trace_headers = _orig_extract  # type: ignore[attr-defined]

    consumer_name = hooks_mod._TRACING_CONSUMER_MODULES[0]
    fake_consumer = ModuleType(consumer_name)
    fake_consumer.contains_trace_headers = _orig_contains  # type: ignore[attr-defined]
    fake_consumer.extract_trace_headers = _orig_extract  # type: ignore[attr-defined]

    class _StubOutputProcessor:
        def add_request(self, request, *args, **kwargs):
            return None

        def abort_requests(self, request_ids, *args, **kwargs):
            return list(request_ids)

        def process_outputs(self, outputs, *args, **kwargs):
            return outputs

        def do_tracing(self, engine_core_output, req_state, iteration_stats):
            return None

    fake_op_mod = ModuleType("vllm.v1.engine.output_processor")
    fake_op_mod.OutputProcessor = _StubOutputProcessor  # type: ignore[attr-defined]
    fake_op_mod.instrument_manual = lambda **_kwargs: None  # type: ignore[attr-defined]

    class _StubInprocClient:
        def get_output(self):
            return SimpleNamespace(
                engine_index=2,
                outputs=[SimpleNamespace(request_id="r-inproc", finish_reason=None)],
            )

    fake_core_client = ModuleType("vllm.v1.engine.core_client")
    fake_core_client.InprocClient = _StubInprocClient  # type: ignore[attr-defined]

    drop_collector_calls: list[int] = []
    monkeypatch.setattr(
        hooks_mod,
        "register_agentic_drop_collector",
        lambda *_a, **_kw: drop_collector_calls.append(1),
    )

    # Inject stub modules into sys.modules safely via monkeypatch.
    for name, mod in (
        ("vllm.tracing.utils", fake_tracing_utils),
        (consumer_name, fake_consumer),
        ("vllm.v1.engine.output_processor", fake_op_mod),
        ("vllm.v1.engine.core_client", fake_core_client),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    # Ensure parent packages exist for attribute import resolution.
    for pkg in ("vllm", "vllm.tracing", "vllm.v1", "vllm.v1.engine"):
        if pkg not in sys.modules:
            m = ModuleType(pkg)
            m.__path__ = []  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, pkg, m)
    monkeypatch.setattr(
        sys.modules["vllm.tracing"], "utils", fake_tracing_utils, raising=False
    )
    monkeypatch.setattr(
        sys.modules["vllm.v1.engine"], "output_processor", fake_op_mod, raising=False
    )
    monkeypatch.setattr(
        sys.modules["vllm.v1.engine"], "core_client", fake_core_client, raising=False
    )

    install_agentic_telemetry_patches()

    assert len(drop_collector_calls) == 1
    assert os.environ.get(ipc.SERVER_TOKEN_ENV)
    # Consumer module functions were rebound via refresh_consumers=True.
    assert fake_consumer.contains_trace_headers is not _orig_contains
    assert fake_consumer.extract_trace_headers is not _orig_extract
    assert fake_consumer.contains_trace_headers({"X-Agent-Session-Id": "s"}) is True
    assert _StubOutputProcessor.__dict__.get("_tpu_agentic_output_patch") is True
    assert _StubInprocClient.__dict__.get("_tpu_agentic_dp_patch") is True
    # InprocClient.get_output records dp_rank=2 on the active service.
    _StubInprocClient().get_output()
    assert svc.lookup_request_dp_rank("r-inproc") == 2


@pytest.mark.parametrize("async_worker", [False, True])
def test_output_processor_abort_error_and_tracing_disabled_finish_paths(
    tmp_path, async_worker
):
    """Covers abort_requests, error-bearing outputs, and tracing_enabled=False."""
    log_path = tmp_path / f"no_trace_{async_worker}.jsonl"
    svc = AgenticTelemetryService(
        block_size=4,
        replica_id="rep-paths",
        span_log_path=str(log_path),
        async_worker=async_worker,
    )

    class _NoTraceProcessor:
        def __init__(self):
            self.request_states: dict[str, SimpleNamespace] = {}
            self.tracing_enabled = False

        def add_request(self, request):
            self.request_states[request.request_id] = request

        def abort_requests(self, request_ids):
            aborted = []
            for rid in request_ids:
                if rid in self.request_states:
                    del self.request_states[rid]
                    aborted.append(rid)
            return aborted

        def process_outputs(self, outputs):
            for out in outputs:
                if (
                    getattr(out, "finish_reason", None) is not None
                    or getattr(out, "error", None) is not None
                ):
                    self.request_states.pop(out.request_id, None)
            return outputs

        def do_tracing(self, engine_core_output, req_state, iteration_stats):
            raise AssertionError("do_tracing must not run when tracing_enabled=False")

    fake_mod = SimpleNamespace(
        OutputProcessor=_NoTraceProcessor,
        instrument_manual=lambda **_kw: None,
    )
    patch_output_processor(
        output_processor_cls=_NoTraceProcessor,
        output_processor_mod=fake_mod,
        service=svc,
    )

    try:
        op = _NoTraceProcessor()
        # 1) Normal finish with tracing_enabled=False records session & writes span log.
        r1 = _make_req_state(
            "r-ok",
            list(range(8)),
            output_token_ids=[10, 11, 12, 13],
            trace_headers={"X-Agent-Session-Id": "s-notrace", "X-Agent-Turn-Id": "1"},
        )
        op.add_request(r1)
        op.process_outputs(
            [
                _make_output(
                    "r-ok",
                    num_cached_tokens=0,
                    new_token_ids=[10, 11, 12, 13],
                    finish_reason="stop",
                )
            ]
        )

        # 2) Aborted request clears inflight state via abort_requests wrapper.
        r_abort = _make_req_state(
            "r-abort",
            list(range(8)),
            trace_headers={"X-Agent-Session-Id": "s-abort", "X-Agent-Turn-Id": "1"},
        )
        op.add_request(r_abort)
        op.process_outputs(
            [_make_output("r-abort", num_cached_tokens=0, finish_reason=None)]
        )
        if async_worker:
            assert svc.flush_async(timeout=5.0) is True
        assert svc._inflight.peek("r-abort") is not None
        assert op.abort_requests(["r-abort"]) == ["r-abort"]

        # 3) Error-bearing EngineCoreOutput clears inflight state via errored_req_ids.
        r_err = _make_req_state(
            "r-err",
            list(range(8)),
            trace_headers={"X-Agent-Session-Id": "s-err", "X-Agent-Turn-Id": "1"},
        )
        op.add_request(r_err)
        op.process_outputs(
            [_make_output("r-err", num_cached_tokens=0, finish_reason=None)]
        )
        if async_worker:
            assert svc.flush_async(timeout=5.0) is True
        assert svc._inflight.peek("r-err") is not None
        err_out = _make_output("r-err", finish_reason=None)
        err_out.error = "engine error"
        op.process_outputs([err_out])

        if async_worker:
            assert svc.flush_async(timeout=5.0) is True

        assert svc._inflight.peek("r-abort") is None
        assert svc._inflight.peek("r-err") is None
        assert svc.session_tracker is not None
        assert svc.session_tracker._sessions.peek("s-notrace") is not None
        lines = [json.loads(line) for line in log_path.read_text().splitlines() if line]
        assert len(lines) == 1
        assert lines[0]["gen_ai.usage.prompt_tokens"] == 8

        # 4) tracing_enabled=False without span_log_path uses on_request_finished.
        svc.span_log_path = ""
        r2 = _make_req_state(
            "r-ok-nolog",
            list(range(8)),
            output_token_ids=[20, 21, 22, 23],
            trace_headers={"X-Agent-Session-Id": "s-nolog", "X-Agent-Turn-Id": "1"},
        )
        op.add_request(r2)
        op.process_outputs(
            [
                _make_output(
                    "r-ok-nolog",
                    num_cached_tokens=0,
                    new_token_ids=[20, 21, 22, 23],
                    finish_reason="stop",
                )
            ]
        )
        if async_worker:
            assert svc.flush_async(timeout=5.0) is True
        assert svc.session_tracker._sessions.peek("s-nolog") is not None
    finally:
        svc.shutdown_async()
