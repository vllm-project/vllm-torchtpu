# SPDX-FileCopyrightText: Copyright contributors to the tpu-inference project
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
"""Unit tests for flag-gated vLLM span and header lifecycle hooks."""

import importlib.util
import json
import logging
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from vllm_torchtpu import envs
from vllm_torchtpu.telemetry import CATEGORIES, SPAN_ATTRIBUTE_KEYS
from vllm_torchtpu.telemetry.vllm_hooks import (
    AGENT_TRACE_HEADERS,
    AgenticTelemetryService,
    extract_agent_headers,
    install_agentic_telemetry_patches,
    patch_output_processor,
    patch_trace_headers,
    reset_telemetry_service,
    sync_block_size_from_config,
)


@pytest.fixture(autouse=True)
def _ensure_vllm_logger_for_standalone_cpu(monkeypatch) -> None:
    """Provide a `vllm.logger` stand-in only when `vllm` is absent on CPU hosts."""
    if importlib.util.find_spec("vllm") is not None:
        return

    class _StandInLogger(logging.Logger):
        def __init__(self, name: str) -> None:
            super().__init__(name)
            self._seen_once: set[str] = set()

        def warning_once(self, msg: str, *args: Any, **kwargs: Any) -> None:
            if msg not in self._seen_once:
                self._seen_once.add(msg)
                self.warning(msg, *args, **kwargs)

    vllm_pkg = ModuleType("vllm")
    vllm_logger_mod: Any = ModuleType("vllm.logger")
    vllm_logger_mod.init_logger = lambda name: _StandInLogger(name)
    monkeypatch.setitem(sys.modules, "vllm", vllm_pkg)
    monkeypatch.setitem(sys.modules, "vllm.logger", vllm_logger_mod)


def test_env_flag_defaults_off(monkeypatch) -> None:
    """Telemetry environment variables default to off/empty."""
    monkeypatch.delenv("VLLM_TPU_AGENTIC_TELEMETRY", raising=False)
    assert envs.environment_variables["VLLM_TPU_AGENTIC_TELEMETRY"]() is False

    monkeypatch.setenv("VLLM_TPU_AGENTIC_TELEMETRY", "1")
    assert envs.environment_variables["VLLM_TPU_AGENTIC_TELEMETRY"]() is True


def test_flag_off_is_strict_noop(monkeypatch) -> None:
    """When telemetry flag is False, `install_agentic_telemetry_patches` is a no-op."""
    monkeypatch.setattr(envs, "VLLM_TPU_AGENTIC_TELEMETRY", False)
    called: list[str] = []
    monkeypatch.setattr(
        "vllm_torchtpu.telemetry.vllm_hooks.patch_trace_headers",
        lambda *a, **kw: called.append("headers"),
    )
    install_agentic_telemetry_patches()
    assert called == []


def test_extract_agent_headers_and_trace_header_patch() -> None:
    """Agent headers delegate to upstream helpers and extract case-insensitively."""
    calls: list[str] = []
    trace_headers = ["traceparent", "tracestate"]
    fake_tracing_mod = SimpleNamespace(
        TRACE_HEADERS=trace_headers,
        contains_trace_headers=lambda h: (
            calls.append("contains"),
            any(k in h for k in trace_headers),
        )[1],
        extract_trace_headers=lambda h: (
            calls.append("extract"),
            {k: h[k] for k in trace_headers if k in h},
        )[1],
    )
    patch_trace_headers(fake_tracing_mod)
    patch_trace_headers(fake_tracing_mod)
    for hdr in AGENT_TRACE_HEADERS:
        assert fake_tracing_mod.TRACE_HEADERS.count(hdr) == 1

    raw = {
        "X-Agent-Session-Id": "sess-42",
        "X-Agent-Parent-Session-Id": "sess-root",
        "X-Agent-Turn-Id": "3",
    }
    assert fake_tracing_mod.contains_trace_headers(raw) is True
    extracted = fake_tracing_mod.extract_trace_headers(raw)
    assert calls == ["contains", "extract"]
    assert extract_agent_headers(extracted) == ("sess-42", "sess-root", 3)

    assert extract_agent_headers({"x-agent-turn-id": "not-an-int"}) == (
        None,
        None,
        None,
    )
    assert extract_agent_headers(None) == (None, None, None)


def test_output_processor_hooks_enrich_spans_and_counters() -> None:
    """Wrapped `OutputProcessor` classifies prefill and enriches `llm_request`."""
    captured_spans: list[dict[str, Any]] = []

    class FakeOutputProcessor:
        def __init__(self, tracing_enabled: bool = True) -> None:
            self.request_states: dict[str, Any] = {}
            self.tracing_enabled = tracing_enabled

        def process_outputs(
            self,
            engine_core_outputs: list[Any],
            engine_core_timestamp: float | None = None,
            iteration_stats: Any = None,
        ) -> list[str]:
            for out in engine_core_outputs:
                st = self.request_states.get(out.request_id)
                if st is None:
                    continue
                if out.prefill_stats is not None:
                    st.num_cached_tokens = out.prefill_stats.num_cached_tokens
                st.is_prefilling = False
                if out.finish_reason is not None and self.tracing_enabled:
                    self.do_tracing(out, st, iteration_stats)
            return [o.request_id for o in engine_core_outputs]

        def do_tracing(
            self, engine_core_output: Any, req_state: Any, iteration_stats: Any
        ) -> None:
            fake_mod.instrument_manual(
                span_name="llm_request",
                start_time=1000,
                attributes={"gen_ai.request.id": req_state.request_id},
                context=None,
                kind="SERVER",
            )

    def fake_instrument_manual(
        span_name: str,
        start_time: int,
        attributes: dict[str, Any] | None = None,
        context: Any = None,
        kind: Any = None,
    ) -> None:
        captured_spans.append(
            {"span_name": span_name, "attributes": dict(attributes or {})}
        )

    fake_mod = SimpleNamespace(
        OutputProcessor=FakeOutputProcessor,
        instrument_manual=fake_instrument_manual,
    )

    svc = AgenticTelemetryService(block_size=4, replica_id="tpu-v6e-0")
    patch_output_processor(FakeOutputProcessor, fake_mod, service=svc)
    patch_output_processor(FakeOutputProcessor, fake_mod, service=svc)

    proc = FakeOutputProcessor(tracing_enabled=True)
    req_state = SimpleNamespace(
        request_id="req-1",
        prompt_token_ids=[10, 11, 12, 13, 14, 15, 16, 17],
        num_cached_tokens=0,
        is_prefilling=True,
        detokenizer=SimpleNamespace(output_token_ids=[90, 91]),
    )
    proc.request_states["req-1"] = req_state
    out = SimpleNamespace(
        request_id="req-1",
        prefill_stats=SimpleNamespace(
            num_cached_tokens=4,
            num_external_cached_tokens=4,
        ),
        new_token_ids=[90, 91],
        finish_reason="stop",
        trace_headers={"x-agent-session-id": "sess-1", "x-agent-turn-id": "1"},
        kv_transfer_params={"dram_tokens": 4, "tpu_shape_padding_tokens": 8},
    )

    proc.process_outputs([out])

    assert len(captured_spans) == 1
    attrs = captured_spans[0]["attributes"]
    assert attrs["gen_ai.request.id"] == "req-1"
    assert attrs["gen_ai.session.id"] == "sess-1"
    assert attrs["gen_ai.session.turn_id"] == 1
    assert attrs["gen_ai.server.replica_id"] == "tpu-v6e-0"
    assert attrs["vllm.usage.input_tokens.cache_hit"] == 4
    assert attrs["vllm.usage.input_tokens.new_input"] == 4
    assert attrs["vllm.kv_cache.dram_tokens"] == 4
    assert attrs["vllm.tpu.shape_padding_tokens"] == 8
    assert svc.category_totals["cache_hit"] == 4
    assert svc.category_totals["new_input"] == 4
    for key in attrs:
        assert key in SPAN_ATTRIBUTE_KEYS or key.startswith("gen_ai.")
    assert sum(attrs[f"vllm.usage.input_tokens.{c}"] for c in CATEGORIES) == 8


def test_vllm_v1_prefill_stats_weight_version_and_contextvar_headers(tmp_path) -> None:
    """Handles vLLM V1 `prefill_stats`, `n > 1` children, and ContextVar isolation."""
    trace_headers = ["traceparent", "tracestate"]
    fake_tracing_mod = SimpleNamespace(
        TRACE_HEADERS=trace_headers,
        contains_trace_headers=lambda h: any(k in h for k in trace_headers),
        extract_trace_headers=lambda h: {k: h[k] for k in trace_headers if k in h},
    )
    patch_trace_headers(fake_tracing_mod)

    raw_http_headers = {"X-Agent-Session-Id": "sess-v1", "X-Agent-Turn-Id": "1"}
    assert fake_tracing_mod.contains_trace_headers(raw_http_headers) is True
    extracted = fake_tracing_mod.extract_trace_headers(raw_http_headers)
    assert extracted["x-agent-session-id"] == "sess-v1"

    class FakeV1OutputProcessor:
        def __init__(self) -> None:
            self.request_states: dict[str, Any] = {}
            self.tracing_enabled = False

        def add_request(
            self,
            request: Any,
            prompt: str | None = None,
            parent_req: Any = None,
            request_index: int = 0,
        ) -> None:
            self.request_states[request.request_id] = SimpleNamespace(
                request_id=request.request_id,
                prompt_token_ids=request.prompt_token_ids,
                num_cached_tokens=0,
                is_prefilling=True,
                detokenizer=SimpleNamespace(output_token_ids=[]),
            )

        def process_outputs(
            self,
            engine_core_outputs: list[Any],
            engine_core_timestamp: float | None = None,
            iteration_stats: Any = None,
            weight_version: str | None = None,
        ) -> list[str]:
            for out in engine_core_outputs:
                st = self.request_states.get(out.request_id)
                if st is None:
                    continue
                if st.is_prefilling and out.prefill_stats is not None:
                    st.num_cached_tokens = out.prefill_stats.num_cached_tokens
                    st.is_prefilling = False
                if out.finish_reason is not None:
                    self.request_states.pop(out.request_id, None)
            return [o.request_id for o in engine_core_outputs]

        def do_tracing(
            self, engine_core_output: Any, req_state: Any, iteration_stats: Any
        ) -> None:
            pass

    span_log = tmp_path / "spans.jsonl"
    svc = AgenticTelemetryService(
        block_size=4,
        replica_id="tpu-v6e-live",
        span_log_path=str(span_log),
    )
    fake_mod = SimpleNamespace(
        OutputProcessor=FakeV1OutputProcessor,
        instrument_manual=lambda **kw: None,
    )
    patch_output_processor(FakeV1OutputProcessor, fake_mod, service=svc)

    proc = FakeV1OutputProcessor()
    req = SimpleNamespace(
        request_id="req-v1",
        prompt_token_ids=[1, 2, 3, 4, 5, 6, 7, 8],
        trace_headers=None,
    )
    proc.add_request(req)
    assert req.trace_headers == extracted

    # Empty detok.output_token_ids falls back cleanly to out.new_token_ids.
    out = SimpleNamespace(
        request_id="req-v1",
        prefill_stats=SimpleNamespace(
            num_cached_tokens=4,
            num_external_cached_tokens=4,
        ),
        new_token_ids=[99],
        finish_reason="stop",
        trace_headers=None,
    )
    proc.process_outputs([out], weight_version="v1")

    lines = span_log.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    logged = json.loads(lines[0])
    assert logged["gen_ai.session.id"] == "sess-v1"
    assert logged["gen_ai.session.turn_id"] == 1
    assert logged["gen_ai.usage.completion_tokens"] == 1
    assert logged["vllm.usage.input_tokens.cache_hit"] == 4
    assert logged["vllm.usage.input_tokens.new_input"] == 4
    assert logged["vllm.kv_cache.dram_tokens"] == 4
    assert "vllm.tpu.shape_padding_tokens" not in logged

    # Parallel sampling (n=2) propagates ContextVar headers to both child requests,
    # then clears before a subsequent stateless request.
    fake_tracing_mod.extract_trace_headers({"x-agent-session-id": "sess-n2"})
    parent = SimpleNamespace(n=2)
    c0 = SimpleNamespace(request_id="c0", prompt_token_ids=[1, 2], trace_headers=None)
    c1 = SimpleNamespace(request_id="c1", prompt_token_ids=[1, 2], trace_headers=None)
    proc.add_request(c0, None, parent, 0)
    proc.add_request(c1, None, parent, 1)
    assert c0.trace_headers == {"x-agent-session-id": "sess-n2"}
    assert c1.trace_headers == {"x-agent-session-id": "sess-n2"}

    req_stateless = SimpleNamespace(
        request_id="req-v1-stateless",
        prompt_token_ids=[10, 11, 12, 13],
        trace_headers=None,
    )
    proc.add_request(req_stateless)
    assert req_stateless.trace_headers is None


def test_sync_block_size_from_config_direct_hook(monkeypatch) -> None:
    """`TpuPlatform` calls `sync_block_size_from_config` directly without patching."""
    import ast
    from pathlib import Path

    import vllm_torchtpu.telemetry.vllm_hooks as hooks_mod

    monkeypatch.setattr(envs, "VLLM_TPU_AGENTIC_BLOCK_SIZE", 0)
    monkeypatch.setattr(hooks_mod, "_DETECTED_VLLM_BLOCK_SIZE", None)

    stub_cfg = SimpleNamespace(cache_config=SimpleNamespace(block_size=64))

    # 1. Strict no-op when `VLLM_TPU_AGENTIC_TELEMETRY` is disabled.
    monkeypatch.setattr(envs, "VLLM_TPU_AGENTIC_TELEMETRY", False)
    svc_before = reset_telemetry_service(AgenticTelemetryService(replica_id="rep-bs"))
    assert svc_before.session_tracker.block_size == 16
    sync_block_size_from_config(stub_cfg)
    assert svc_before.session_tracker.block_size == 16
    assert hooks_mod._DETECTED_VLLM_BLOCK_SIZE is None

    # 2. Updates both active and subsequently created services when enabled.
    monkeypatch.setattr(envs, "VLLM_TPU_AGENTIC_TELEMETRY", True)
    sync_block_size_from_config(stub_cfg)
    assert svc_before.session_tracker.block_size == 64

    svc_after = AgenticTelemetryService(replica_id="rep-bs")
    assert svc_after.session_tracker.block_size == 64

    # 3. Verify `TpuPlatform.update_block_size_for_backend` invokes it directly.
    platform_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "vllm_torchtpu"
        / "platforms"
        / "tpu_platform.py"
    )
    tree = ast.parse(platform_path.read_text(encoding="utf-8"))
    direct_calls = [
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]
    assert "sync_block_size_from_config" in direct_calls
    reset_telemetry_service(None)


def test_compile_env_ignored_and_fail_open_safety(monkeypatch) -> None:
    """Telemetry env vars stay out of compile keys and hooks fail open cleanly."""
    import ast
    from pathlib import Path

    import vllm_torchtpu.telemetry.vllm_hooks as hooks_mod

    try:
        from vllm_torchtpu.compilation.tpu_compiler import (
            _TPU_COMPILE_ENV_IGNORED as ignored_vars,
        )
    except ModuleNotFoundError:
        compiler_path = (
            Path(__file__).resolve().parents[2]
            / "src"
            / "vllm_torchtpu"
            / "compilation"
            / "tpu_compiler.py"
        )
        tree = ast.parse(compiler_path.read_text(encoding="utf-8"))
        ignored_vars = set()
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if (
                        isinstance(target, ast.Name)
                        and target.id == "_TPU_COMPILE_ENV_IGNORED"
                        and isinstance(node.value, ast.Set)
                    ):
                        ignored_vars = {
                            elt.value
                            for elt in node.value.elts
                            if isinstance(elt, ast.Constant)
                            and isinstance(elt.value, str)
                        }
    assert {
        "VLLM_TPU_AGENTIC_TELEMETRY",
        "VLLM_TPU_AGENTIC_SPAN_LOG",
        "VLLM_TPU_REPLICA_ID",
        "VLLM_TPU_AGENTIC_BLOCK_SIZE",
    }.issubset(ignored_vars)

    # Refresh updates isolated consumer module bindings without touching real modules.
    fake_target_name = "_fake_vllm_serving_consumer"
    monkeypatch.setattr(hooks_mod, "_TRACING_CONSUMER_MODULES", (fake_target_name,))
    trace_headers = ["traceparent"]
    fake_tracing_mod = SimpleNamespace(
        TRACE_HEADERS=trace_headers,
        contains_trace_headers=lambda h: any(k in h for k in trace_headers),
        extract_trace_headers=lambda h: {k: h[k] for k in trace_headers if k in h},
    )
    patch_trace_headers(fake_tracing_mod, refresh_consumers=True)
    late_consumer = SimpleNamespace(
        contains_trace_headers=lambda h: False,
        extract_trace_headers=lambda h: {},
    )
    monkeypatch.setitem(sys.modules, fake_target_name, late_consumer)
    patch_trace_headers(fake_tracing_mod, refresh_consumers=True)
    assert (
        late_consumer.contains_trace_headers({"X-Agent-Session-Id": "late-sess"})
        is True
    )

    class FakeFailOpenProcessor:
        def __init__(self) -> None:
            self.request_states: dict[str, Any] = {
                "req-ok": SimpleNamespace(
                    request_id="req-ok",
                    prompt_token_ids=[1, 2, 3, 4],
                    is_prefilling=True,
                ),
                "req-abort": SimpleNamespace(
                    request_id="req-abort",
                    prompt_token_ids=[5, 6, 7, 8],
                    is_prefilling=True,
                ),
            }
            self.tracing_enabled = False

        def abort_requests(
            self, request_ids: list[str], internal: bool = False
        ) -> list[str]:
            for rid in request_ids:
                self.request_states.pop(rid, None)
            return list(request_ids)

        def process_outputs(self, engine_core_outputs: list[Any]) -> list[str]:
            return [o.request_id for o in engine_core_outputs]

        def do_tracing(self, *args: Any) -> None:
            pass

    svc = AgenticTelemetryService(block_size=4, replica_id="tpu-fail-open")
    fake_mod = SimpleNamespace(
        OutputProcessor=FakeFailOpenProcessor,
        instrument_manual=lambda **kw: None,
    )
    patch_output_processor(FakeFailOpenProcessor, fake_mod, service=svc)
    proc = FakeFailOpenProcessor()

    svc.on_prefill_output(
        proc.request_states["req-abort"],
        SimpleNamespace(
            request_id="req-abort",
            prefill_stats=SimpleNamespace(
                num_cached_tokens=0, num_external_cached_tokens=0
            ),
        ),
    )
    assert svc._inflight.peek("req-abort") is not None
    assert proc.abort_requests(["req-abort"]) == ["req-abort"]
    assert svc._inflight.peek("req-abort") is None

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("simulated telemetry failure")

    monkeypatch.setattr(svc, "on_prefill_output", _boom)
    out = SimpleNamespace(request_id="req-ok", finish_reason="stop")
    assert proc.process_outputs([out]) == ["req-ok"]


def test_async_worker_nonblocking_enrichment_and_queue_full_fallback(
    monkeypatch,
) -> None:
    """Async OutputProcessor hooks never block streaming and preserve base spans."""
    import threading

    recorded_spans: list[dict[str, Any]] = []
    gate = threading.Event()
    started = threading.Event()

    def fake_instrument_manual(
        span_name: str,
        start_time: int,
        end_time: int | None = None,
        attributes: dict[str, Any] | None = None,
        context: Any = None,
        kind: Any = None,
    ) -> None:
        recorded_spans.append(
            {
                "span_name": span_name,
                "start_time": start_time,
                "end_time": end_time,
                "attributes": dict(attributes or {}),
            }
        )

    fake_mod = SimpleNamespace(instrument_manual=fake_instrument_manual)

    class FakeAsyncProcessor:
        def __init__(self) -> None:
            self.tracing_enabled = True
            self.request_states: dict[str, Any] = {}

        def process_outputs(
            self, engine_core_outputs: list[Any], iteration_stats: Any = None
        ) -> list[str]:
            for out in engine_core_outputs:
                st = self.request_states[out.request_id]
                if out.prefill_stats is not None:
                    st.num_cached_tokens = out.prefill_stats.num_cached_tokens
                st.is_prefilling = False
                if out.finish_reason is not None and self.tracing_enabled:
                    self.do_tracing(out, st, iteration_stats)
            return [o.request_id for o in engine_core_outputs]

        def do_tracing(
            self, engine_core_output: Any, req_state: Any, iteration_stats: Any
        ) -> None:
            fake_mod.instrument_manual(
                span_name="llm_request",
                start_time=12345,
                attributes={"gen_ai.request.id": req_state.request_id},
            )

    svc = AgenticTelemetryService(
        block_size=4, replica_id="tpu-async-0", async_worker=True, async_queue_maxsize=4
    )
    orig_classify = svc.session_tracker.classify_prefill

    def _gated_classify(*args: Any, **kwargs: Any) -> Any:
        started.set()
        gate.wait(timeout=2.0)
        return orig_classify(*args, **kwargs)

    monkeypatch.setattr(svc.session_tracker, "classify_prefill", _gated_classify)
    patch_output_processor(FakeAsyncProcessor, fake_mod, service=svc)
    proc = FakeAsyncProcessor()
    proc.request_states["req-a1"] = SimpleNamespace(
        request_id="req-a1",
        prompt_token_ids=[1, 2, 3, 4, 5, 6, 7, 8],
        num_cached_tokens=0,
        is_prefilling=True,
        detokenizer=SimpleNamespace(output_token_ids=[9, 10]),
    )
    out = SimpleNamespace(
        request_id="req-a1",
        prefill_stats=SimpleNamespace(
            num_cached_tokens=4, num_external_cached_tokens=0
        ),
        new_token_ids=[9, 10],
        finish_reason="stop",
        trace_headers={"x-agent-session-id": "sess-async", "x-agent-turn-id": "1"},
        kv_transfer_params=None,
    )

    # Returns immediately while the background worker is still blocked on `gate`.
    assert proc.process_outputs([out]) == ["req-a1"]
    assert started.wait(timeout=1.0)
    assert recorded_spans == []

    gate.set()
    assert svc.flush_async(timeout=2.0)
    assert len(recorded_spans) == 1
    span = recorded_spans[0]
    assert span["end_time"] is not None
    assert span["attributes"]["vllm.usage.input_tokens.cache_hit"] == 4
    assert span["attributes"]["vllm.usage.input_tokens.new_input"] == 4
    assert span["attributes"]["gen_ai.session.id"] == "sess-async"
    svc.shutdown_async()

    # Queue-full fallback must still emit vLLM's base span without blocking.
    recorded_spans.clear()
    svc_full = AgenticTelemetryService(
        block_size=4, replica_id="tpu-full-0", async_worker=True, async_queue_maxsize=1
    )
    monkeypatch.setattr(svc_full, "_enqueue_async", lambda _task, **_kw: False)

    class FakeFullProcessor:
        def __init__(self) -> None:
            self.tracing_enabled = True
            self.request_states: dict[str, Any] = {}

        def process_outputs(
            self, engine_core_outputs: list[Any], iteration_stats: Any = None
        ) -> list[str]:
            for o in engine_core_outputs:
                st = self.request_states[o.request_id]
                st.is_prefilling = False
                if o.finish_reason is not None and self.tracing_enabled:
                    self.do_tracing(o, st, iteration_stats)
            return [o.request_id for o in engine_core_outputs]

        def do_tracing(
            self, engine_core_output: Any, req_state: Any, iteration_stats: Any
        ) -> None:
            fake_mod.instrument_manual(
                span_name="llm_request",
                start_time=12345,
                attributes={"gen_ai.request.id": req_state.request_id},
            )

    patch_output_processor(FakeFullProcessor, fake_mod, service=svc_full)
    proc_full = FakeFullProcessor()
    proc_full.request_states["req-full"] = SimpleNamespace(
        request_id="req-full",
        prompt_token_ids=[1, 2, 3, 4],
        num_cached_tokens=0,
        is_prefilling=True,
        detokenizer=SimpleNamespace(output_token_ids=[5]),
    )
    out_full = SimpleNamespace(
        request_id="req-full",
        prefill_stats=SimpleNamespace(
            num_cached_tokens=0, num_external_cached_tokens=0
        ),
        new_token_ids=[5],
        finish_reason="stop",
        trace_headers=None,
        kv_transfer_params=None,
    )
    assert proc_full.process_outputs([out_full]) == ["req-full"]
    assert len(recorded_spans) == 1
    assert recorded_spans[0]["attributes"] == {"gen_ai.request.id": "req-full"}
    svc_full.shutdown_async()


def test_async_worker_signature_cache_streaming_snapshot_and_thread_safe_config(
    monkeypatch,
) -> None:
    """Cache `inspect.signature`, isolate streaming prompts, and serialize config."""
    import inspect
    import threading

    import vllm_torchtpu.telemetry.vllm_hooks as hooks_mod

    recorded_spans: list[dict[str, Any]] = []
    sig_calls = 0
    orig_signature = inspect.signature

    def _counting_signature(obj: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal sig_calls
        sig_calls += 1
        return orig_signature(obj, *args, **kwargs)

    monkeypatch.setattr(hooks_mod.inspect, "signature", _counting_signature)
    monkeypatch.setattr(envs, "VLLM_TPU_AGENTIC_TELEMETRY", True)
    monkeypatch.setattr(envs, "VLLM_TPU_AGENTIC_BLOCK_SIZE", 0)

    def fake_instrument_manual(
        span_name: str,
        start_time: int,
        end_time: int | None = None,
        attributes: dict[str, Any] | None = None,
        context: Any = None,
        kind: Any = None,
    ) -> None:
        recorded_spans.append({"attributes": dict(attributes or {})})

    fake_mod = SimpleNamespace(instrument_manual=fake_instrument_manual)

    class _FakeTok:
        def get_vocab(self) -> dict[str, int]:
            return {"<|im_start|>": 100, "<|im_end|>": 101}

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [102] if text == "assistant" else []

    class FakeProc:
        def __init__(self) -> None:
            self.tracing_enabled = True
            self.tokenizer = _FakeTok()
            self.request_states: dict[str, Any] = {}

        def process_outputs(
            self, outs: list[Any], iteration_stats: Any = None
        ) -> list[str]:
            for out in outs:
                st = self.request_states[out.request_id]
                st.is_prefilling = False
                if out.finish_reason is not None and self.tracing_enabled:
                    self.do_tracing(out, st, iteration_stats)
            return [o.request_id for o in outs]

        def do_tracing(
            self, engine_core_output: Any, req_state: Any, iteration_stats: Any
        ) -> None:
            fake_mod.instrument_manual(
                span_name="llm_request",
                start_time=1,
                attributes={"gen_ai.request.id": req_state.request_id},
            )

    svc = reset_telemetry_service(
        AgenticTelemetryService(
            block_size=4, replica_id="tpu-safe-0", async_worker=True
        )
    )
    gate = threading.Event()
    orig_cfg = svc.session_tracker.configure_from_tokenizer
    cfg_threads: list[int] = []

    def _recording_cfg(tok: Any) -> None:
        cfg_threads.append(threading.get_ident())
        gate.wait(timeout=2.0)
        orig_cfg(tok)

    monkeypatch.setattr(svc.session_tracker, "configure_from_tokenizer", _recording_cfg)
    patch_output_processor(FakeProc, fake_mod, service=svc)
    proc = FakeProc()

    # Streaming input prompt mutated immediately after process_outputs returns.
    streaming_prompt = [1, 2, 3, 4, 5, 6, 7, 8]
    for idx in (1, 2):
        rid = f"req-s{idx}"
        proc.request_states[rid] = SimpleNamespace(
            request_id=rid,
            prompt_token_ids=streaming_prompt,
            streaming_input=True,
            num_cached_tokens=0,
            is_prefilling=True,
            detokenizer=SimpleNamespace(output_token_ids=[9, 10]),
        )
        out = SimpleNamespace(
            request_id=rid,
            prefill_stats=SimpleNamespace(
                num_cached_tokens=0, num_external_cached_tokens=0
            ),
            new_token_ids=[9, 10],
            finish_reason="stop",
            trace_headers={
                "x-agent-session-id": f"sess-s{idx}",
                "x-agent-turn-id": "1",
            },
            kv_transfer_params=None,
        )
        proc.process_outputs([out])

    streaming_prompt.extend([99, 100, 101, 102])
    sync_block_size_from_config(
        SimpleNamespace(cache_config=SimpleNamespace(block_size=8))
    )
    gate.set()
    assert svc.flush_async(timeout=2.0)

    assert sig_calls == 1
    assert cfg_threads and all(tid != threading.get_ident() for tid in cfg_threads)
    assert svc.session_tracker.block_size == 8
    assert len(recorded_spans) == 2
    assert recorded_spans[0]["attributes"]["vllm.usage.input_tokens.new_input"] == 8
    reset_telemetry_service(None)


def test_cross_process_block_size_auto_detection_via_ipc(monkeypatch, tmp_path) -> None:
    """Executor-published TPU block size is auto-detected on the API server."""
    import os

    import vllm_torchtpu.telemetry.vllm_hooks as hooks_mod

    monkeypatch.setattr(envs, "VLLM_TPU_AGENTIC_TELEMETRY", True)
    monkeypatch.setattr(envs, "VLLM_TPU_AGENTIC_BLOCK_SIZE", 0)
    monkeypatch.setattr(hooks_mod, "_BLOCK_SIZE_SYNC_PATH", str(tmp_path / ".bs_ipc"))
    monkeypatch.setattr(hooks_mod, "_DETECTED_VLLM_BLOCK_SIZE", None)

    # Seed stale dead-PID and foreign live-server files; both must be ignored.
    prefix = f"{tmp_path / '.bs_ipc'}_rep-mp-bs"
    dead_path = f"{prefix}_99999999"
    with open(dead_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "block_size": 32,
                "pid": 99999999,
                "proc_start": 12345,
                "ancestors": [99999999],
                "started_at": 100.0,
            },
            f,
        )
    foreign_path = f"{prefix}_1"
    init_stat = hooks_mod._proc_stat_fields(1)
    with open(foreign_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "block_size": 512,
                "pid": 1,
                "proc_start": init_stat[3] if init_stat is not None else 0,
                "ancestors": [1],
                "started_at": 200.0,
            },
            f,
        )

    # API server runs check_and_update_config with user --block-size 128 (tentative).
    monkeypatch.setattr(envs, "VLLM_TPU_REPLICA_ID", "rep-mp-bs")
    reset_telemetry_service(None)
    cfg_user = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=128, user_specified_block_size=True),
        model_config=SimpleNamespace(max_model_len=310_000),
    )
    sync_block_size_from_config(cfg_user, tentative=True)

    # API server creates service before executor finishes min_page_size bump.
    api_svc = AgenticTelemetryService(replica_id="rep-mp-bs", async_worker=True)
    assert api_svc.session_tracker.block_size == 128
    assert api_svc._explicit_block_size is False
    assert api_svc._async_max_queued_tokens >= 16_000_000
    assert not os.path.exists(dead_path)
    assert os.path.exists(foreign_path)

    # Executor raises block_size to 1024 (e.g. get_tpu_min_page_size at 310k ctx)
    # and publishes final value via /dev/shm.
    exec_cfg = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=512),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1, prefill_context_parallel_size=2
        ),
    )
    sync_block_size_from_config(exec_cfg)

    # Simulate separate API server process (no in-process _DETECTED_VLLM_BLOCK_SIZE);
    # executor-published 1024 MUST beat tentative user --block-size 128.
    monkeypatch.setattr(hooks_mod, "_DETECTED_VLLM_BLOCK_SIZE", None)
    req = SimpleNamespace(
        request_id="req-bs-1",
        prompt_token_ids=list(range(16)),
        num_cached_tokens=0,
        trace_headers={"x-agent-session-id": "sess-bs", "x-agent-turn-id": "1"},
    )
    out = SimpleNamespace(
        request_id="req-bs-1",
        prefill_stats=SimpleNamespace(
            num_cached_tokens=0, num_external_cached_tokens=0
        ),
    )
    api_svc.on_prefill_output(req, out)
    assert api_svc.session_tracker.block_size == 1024
    assert api_svc._explicit_block_size is True
    os.unlink(foreign_path)
    api_svc.shutdown_async()
    reset_telemetry_service(None)


def test_async_token_budget_cap_and_dropped_finish_avoids_routing_loss(
    monkeypatch,
) -> None:
    """Per-request budget separates deferrals from drops and marks degraded spans."""
    import threading

    import vllm_torchtpu.telemetry.vllm_hooks as hooks_mod

    recorded_drops: list[tuple[str, str]] = []
    monkeypatch.setattr(
        hooks_mod,
        "_inc_dropped_events_metric",
        lambda rep, reason: recorded_drops.append((rep, reason)),
    )

    svc = AgenticTelemetryService(
        block_size=4,
        replica_id="tpu-budget-0",
        async_worker=True,
        async_queue_maxsize=64,
        async_max_queued_tokens=16,
    )

    # Turn 1 completes cleanly and populates Tier 1 at turn_id=1.
    p1 = [1, 2, 3, 4, 5, 6, 7, 8]
    req1 = SimpleNamespace(
        request_id="r-b1",
        prompt_token_ids=p1,
        num_cached_tokens=0,
        detokenizer=SimpleNamespace(output_token_ids=[9, 10, 11, 12]),
        trace_headers={"x-agent-session-id": "sess-drop", "x-agent-turn-id": "1"},
    )
    out1 = SimpleNamespace(
        request_id="r-b1",
        prefill_stats=SimpleNamespace(
            num_cached_tokens=0, num_external_cached_tokens=0
        ),
        new_token_ids=[9, 10, 11, 12],
        trace_headers={"x-agent-session-id": "sess-drop", "x-agent-turn-id": "1"},
    )
    assert svc.enqueue_prefill_output(req1, out1)
    assert svc.enqueue_request_finished(req1, out1)
    assert svc.flush_async(timeout=2.0)
    assert svc._queued_tokens == 0
    assert svc._queued_req_refs == {}

    # Hold worker busy with a 12-token task for "r-busy".
    gate = threading.Event()
    started = threading.Event()

    def _blocker() -> None:
        started.set()
        gate.wait(timeout=2.0)

    assert svc._enqueue_async(_blocker, token_cost=12, request_id="r-busy")
    assert started.wait(timeout=1.0)
    # Re-enqueueing same request_id shares prompt RAM and adds 0 to token budget!
    assert svc._enqueue_async(lambda: None, token_cost=12, request_id="r-busy")
    assert svc._queued_tokens == 12

    p2 = p1 + [9, 10, 11, 12, 13, 14, 15, 16]
    req2 = SimpleNamespace(
        request_id="r-b2",
        prompt_token_ids=p2,
        num_cached_tokens=8,
        detokenizer=SimpleNamespace(output_token_ids=[17, 18, 19, 20]),
        trace_headers={"x-agent-session-id": "sess-drop", "x-agent-turn-id": "2"},
    )
    out2 = SimpleNamespace(
        request_id="r-b2",
        prefill_stats=SimpleNamespace(
            num_cached_tokens=8, num_external_cached_tokens=0
        ),
        new_token_ids=[17, 18, 19, 20],
        trace_headers={"x-agent-session-id": "sess-drop", "x-agent-turn-id": "2"},
    )
    # Prefill over-budget is counted as a deferral (not a real drop).
    assert svc.enqueue_prefill_output(req2, out2) is False
    assert svc.deferred_async_events == 1
    assert svc.dropped_async_events == 0
    assert recorded_drops == [("tpu-budget-0", "prefill_deferred")]

    # Finish over-budget is a real drop and marks session for degraded attribution.
    assert svc.enqueue_request_finished(req2, out2) is False
    assert svc.dropped_async_events == 1
    assert recorded_drops == [
        ("tpu-budget-0", "prefill_deferred"),
        ("tpu-budget-0", "token_budget"),
    ]

    gate.set()
    assert svc.flush_async(timeout=2.0)
    assert svc._queued_tokens == 0
    assert svc._queued_req_refs == {}

    # Turn 3 emits vllm.usage.attribution_degraded=True instead of false routing_loss.
    p3 = p2 + [17, 18, 19, 20, 21, 22, 23, 24]
    req3 = SimpleNamespace(
        request_id="r-b3",
        prompt_token_ids=p3,
        num_cached_tokens=12,
        detokenizer=SimpleNamespace(output_token_ids=[25, 26]),
        trace_headers={"x-agent-session-id": "sess-drop", "x-agent-turn-id": "3"},
    )
    out3 = SimpleNamespace(
        request_id="r-b3",
        prefill_stats=SimpleNamespace(
            num_cached_tokens=12, num_external_cached_tokens=0
        ),
        new_token_ids=[25, 26],
        trace_headers={"x-agent-session-id": "sess-drop", "x-agent-turn-id": "3"},
    )
    attrs3 = svc.build_span_attributes(req3, out3)
    assert attrs3["vllm.usage.input_tokens.routing_loss"] == 0
    assert attrs3["vllm.usage.input_tokens.cache_hit"] == 12
    assert attrs3["vllm.usage.input_tokens.new_input"] == len(p3) - 12
    assert attrs3["vllm.usage.attribution_degraded"] is True
    svc.shutdown_async()


def test_block_pool_eviction_hook_records_timestamps(monkeypatch, tmp_path) -> None:
    """Wrapped `BlockPool._maybe_evict_cached_block` records evicted block hashes."""
    import vllm_torchtpu.telemetry.vllm_hooks as hooks_mod
    from vllm_torchtpu.telemetry.vllm_hooks import patch_block_pool

    monkeypatch.setattr(hooks_mod, "_EVICTION_SYNC_PATH", str(tmp_path / ".ev_single"))

    class FakeBlockPool:
        def _maybe_evict_cached_block(self, block: Any) -> bool:
            if block.block_hash is None:
                return False
            block.block_hash = None
            return True

    svc = AgenticTelemetryService(block_size=4, replica_id="tpu-node-0")
    patch_block_pool(FakeBlockPool, service=svc)
    patch_block_pool(FakeBlockPool, service=svc)

    pool = FakeBlockPool()
    blk_cached = SimpleNamespace(block_hash=123456)
    blk_empty = SimpleNamespace(block_hash=None)

    assert pool._maybe_evict_cached_block(blk_empty) is False
    assert len(svc.eviction_tracker) == 0

    assert pool._maybe_evict_cached_block(blk_cached) is True
    assert len(svc.eviction_tracker) == 1
    age_ms = svc.eviction_tracker.time_since_eviction_ms([123456])
    assert age_ms is not None and age_ms >= 0.0


def test_batch_eviction_allocate_slots_and_evict_blocks(monkeypatch, tmp_path) -> None:
    """Verify `O(new_blocks)` caching, `allocate_slots`, and `evict_blocks`."""
    import vllm_torchtpu.telemetry.vllm_hooks as hooks_mod
    from vllm_torchtpu.telemetry import patch_block_pool

    monkeypatch.setattr(envs, "VLLM_TPU_AGENTIC_TELEMETRY", True)
    monkeypatch.setattr(hooks_mod, "_EVICTION_SYNC_PATH", str(tmp_path / ".evict_b"))
    svc = AgenticTelemetryService(block_size=4, replica_id="test-rep-batch", dp_rank=0)

    class _SlottedBlock:
        __slots__ = ("block_id", "block_hash", "is_null")

        def __init__(self, block_id: int, block_hash: int) -> None:
            self.block_id = block_id
            self.block_hash: int | None = block_hash
            self.is_null = False

    class FakeBatchBlockPool:
        def __init__(self) -> None:
            self.blocks = [
                _SlottedBlock(0, 111),
                _SlottedBlock(1, 222),
                _SlottedBlock(2, 333),
            ]

        def cache_full_blocks(
            self,
            request: Any,
            blocks: list[Any],
            num_cached_blocks: int,
            num_full_blocks: int,
            block_size: int,
            *args: Any,
            **kwargs: Any,
        ) -> None:
            pass

        def _maybe_evict_cached_block(self, block: Any) -> bool:
            if block.block_hash is None:
                return False
            block.block_hash = None
            return True

        def get_new_blocks(self, num_blocks: int) -> list[Any]:
            for b in self.blocks[:num_blocks]:
                self._maybe_evict_cached_block(b)
            return self.blocks[:num_blocks]

        def evict_blocks(self, block_ids: set[int]) -> None:
            for bid in block_ids:
                self._maybe_evict_cached_block(self.blocks[bid])

    class FakeKVCacheManager:
        def __init__(self, block_pool: Any) -> None:
            self.block_pool = block_pool

        def allocate_slots(
            self,
            request: Any,
            num_new_tokens: int,
            num_new_computed_tokens: int = 0,
            new_computed_blocks: Any = None,
        ) -> Any:
            return self.block_pool.get_new_blocks(1)

    patch_block_pool(
        FakeBatchBlockPool, service=svc, kv_cache_manager_cls=FakeKVCacheManager
    )
    pool = FakeBatchBlockPool()
    mgr = FakeKVCacheManager(pool)

    # Tag block 1 for sess-own and block 2 for sess-other (block 0 masked out).
    req_own = SimpleNamespace(
        trace_headers={"x-agent-session-id": "sess-own"},
        all_token_ids=[1, 2, 3, 4, 5, 6, 7, 8],
    )
    pool.cache_full_blocks(req_own, pool.blocks, 0, 2, 4, 0, block_mask=[False, True])
    assert 0 not in pool._agentic_block_session
    assert pool._agentic_block_session[1] == "sess-own"

    # Self-eviction during sess-own's own allocate_slots records session_id=None,
    # while tagging matched prefix-hit block 2 onto sess-own.
    pool._agentic_block_session[0] = "sess-own"
    hit_blocks = SimpleNamespace(blocks=([pool.blocks[2]],))
    mgr.allocate_slots(req_own, 4, 4, hit_blocks)
    assert svc.eviction_tracker.session_evicted_at_ms("sess-own") is None
    assert pool._agentic_block_session[2] == "sess-own"

    # Explicit evict_blocks flushes once and attributes block 2 eviction to sess-own.
    flush_calls: list[int] = []
    orig_flush = svc.flush_eviction_sync
    monkeypatch.setattr(
        svc,
        "flush_eviction_sync",
        lambda: (flush_calls.append(1), orig_flush()),
    )
    pool.evict_blocks({1, 2})
    assert len(flush_calls) == 1
    assert svc.eviction_tracker.session_evicted_at_ms("sess-own") is not None


def test_delta_eviction_sync_compaction_and_multi_dp(monkeypatch, tmp_path) -> None:
    """Multi-DP delta sync merges per-DP files, compacts, and omits lru_horizon_ms."""
    import vllm_torchtpu.telemetry.vllm_hooks as hooks_mod

    monkeypatch.setattr(envs, "VLLM_TPU_AGENTIC_TELEMETRY", True)
    sync_base = str(tmp_path / ".evict_delta")
    monkeypatch.setattr(hooks_mod, "_EVICTION_SYNC_PATH", sync_base)

    engine_dp0 = AgenticTelemetryService(
        block_size=4, replica_id="rep-delta", dp_rank=0
    )
    engine_dp1 = AgenticTelemetryService(
        block_size=4, replica_id="rep-delta", dp_rank=1
    )
    from pathlib import Path

    api_svc = AgenticTelemetryService(block_size=4, replica_id="rep-delta")
    sync_file_dp0 = Path(engine_dp0._eviction_sync_path())
    sync_file_dp1 = Path(engine_dp1._eviction_sync_path())

    engine_dp0.on_block_evicted("blk-a1", now=10.0, session_id="sess-A")
    engine_dp1.on_block_evicted("blk-d1", now=15.0, session_id="sess-DP1")
    assert sync_file_dp0.exists() and sync_file_dp1.exists()

    api_svc._maybe_sync_eviction_state()
    assert api_svc.eviction_tracker.session_evicted_at_ms("sess-A") is not None
    assert api_svc.eviction_tracker.session_evicted_at_ms("sess-DP1") is not None
    assert api_svc.eviction_tracker.session_evicted_at_ms("sess-B") is None

    engine_dp0.on_block_evicted("blk-b1", now=20.0, session_id="sess-B")
    lines_2 = sync_file_dp0.read_text(encoding="utf-8").splitlines()
    assert len(lines_2) == 2
    assert list(json.loads(lines_2[1])["sessions"].keys()) == ["sess-B"]

    api_svc._maybe_sync_eviction_state()
    assert api_svc.eviction_tracker.session_evicted_at_ms("sess-B") is not None

    steady_cursor = api_svc._eviction_sync_cursors[str(sync_file_dp0)]
    api_svc._maybe_sync_eviction_state()
    assert api_svc._eviction_sync_cursors[str(sync_file_dp0)] == steady_cursor

    monkeypatch.setattr(hooks_mod, "_MAX_EVICTION_SYNC_BYTES", 64)
    engine_dp0.on_block_evicted("blk-c1", now=30.0, session_id="sess-C")
    lines_3 = sync_file_dp0.read_text(encoding="utf-8").splitlines()
    assert len(lines_3) == 1
    compacted_keys = set(json.loads(lines_3[0])["sessions"].keys())
    assert compacted_keys == {"sess-A", "sess-B", "sess-C"}

    api_svc._maybe_sync_eviction_state()
    assert api_svc.eviction_tracker.session_evicted_at_ms("sess-C") is not None

    req_t1 = SimpleNamespace(
        request_id="req-a-1",
        prompt_token_ids=[1, 2, 3, 4, 5, 6, 7, 8],
        num_cached_tokens=0,
        is_prefilling=True,
        detokenizer=SimpleNamespace(output_token_ids=[9, 10, 11, 12]),
    )
    out_t1 = SimpleNamespace(
        request_id="req-a-1",
        prefill_stats=SimpleNamespace(
            num_cached_tokens=0, num_external_cached_tokens=0
        ),
        new_token_ids=[9, 10, 11, 12],
        finish_reason="stop",
        trace_headers={"x-agent-session-id": "sess-A", "x-agent-turn-id": "1"},
    )
    api_svc.on_prefill_output(req_t1, out_t1)
    api_svc.build_span_attributes(req_t1, out_t1, now=8.0)

    req_t2 = SimpleNamespace(
        request_id="req-a-2",
        prompt_token_ids=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        num_cached_tokens=4,
        is_prefilling=True,
        detokenizer=SimpleNamespace(output_token_ids=[17, 18]),
    )
    out_t2 = SimpleNamespace(
        request_id="req-a-2",
        prefill_stats=SimpleNamespace(
            num_cached_tokens=4, num_external_cached_tokens=0
        ),
        new_token_ids=[17, 18],
        finish_reason="stop",
        trace_headers={"x-agent-session-id": "sess-A", "x-agent-turn-id": "2"},
    )
    api_svc.on_prefill_output(req_t2, out_t2)
    attrs_t2 = api_svc.build_span_attributes(req_t2, out_t2, now=12.5)
    assert attrs_t2["vllm.usage.input_tokens.affinity_honored_eviction"] == 8
    assert attrs_t2["vllm.kv_cache.time_since_eviction_ms"] == 2500.0
    assert "vllm.kv_cache.session_evicted_at_ms" in attrs_t2
    assert "vllm.kv_cache.lru_horizon_ms" not in attrs_t2


def test_session_evicted_at_ms_clears_after_warm_turn_and_dram_recall(
    monkeypatch, tmp_path
) -> None:
    """`session_evicted_at_ms` clears once re-warmed and fires on DRAM recall."""
    import vllm_torchtpu.telemetry.vllm_hooks as hooks_mod

    monkeypatch.setattr(envs, "VLLM_TPU_AGENTIC_TELEMETRY", True)
    sync_base = str(tmp_path / ".evict_clear")
    monkeypatch.setattr(hooks_mod, "_EVICTION_SYNC_PATH", sync_base)

    engine_svc = AgenticTelemetryService(
        block_size=4, replica_id="rep-clr-0", dp_rank=0
    )
    api_svc = AgenticTelemetryService(block_size=4, replica_id="rep-clr-0")

    def run_turn(
        req_id: str,
        prompt: list[int],
        out_toks: list[int],
        cached: int,
        turn_id: int,
        now: float,
        ext_cached: int = 0,
    ) -> dict[str, Any]:
        req = SimpleNamespace(
            request_id=req_id,
            prompt_token_ids=prompt,
            num_cached_tokens=cached,
            is_prefilling=True,
            detokenizer=SimpleNamespace(output_token_ids=out_toks),
        )
        out = SimpleNamespace(
            request_id=req_id,
            prefill_stats=SimpleNamespace(
                num_cached_tokens=cached,
                num_external_cached_tokens=ext_cached,
            ),
            kv_transfer_params={"dram_tokens": ext_cached} if ext_cached else None,
            new_token_ids=out_toks,
            finish_reason="stop",
            trace_headers={
                "x-agent-session-id": "sess-W",
                "x-agent-turn-id": str(turn_id),
            },
        )
        api_svc.on_prefill_output(req, out)
        return api_svc.build_span_attributes(req, out, now=now)

    p1 = [1, 2, 3, 4, 5, 6, 7, 8]
    o1 = [9, 10, 11, 12]
    attrs_1 = run_turn("r1", p1, o1, cached=0, turn_id=1, now=5.0)
    assert "vllm.kv_cache.session_evicted_at_ms" not in attrs_1

    engine_svc.eviction_tracker.record_eviction(
        "blk-w1", now=10.0, wall_time_ms=1700000010000, session_id="sess-W"
    )
    engine_svc._eviction_sync_dirty = True
    engine_svc.flush_eviction_sync()

    p2 = p1 + o1 + [13, 14, 15, 16]
    o2 = [17, 18, 19, 20]
    attrs_2 = run_turn("r2", p2, o2, cached=4, turn_id=2, now=12.0)
    assert attrs_2["vllm.usage.input_tokens.affinity_honored_eviction"] == 8
    assert attrs_2["vllm.kv_cache.session_evicted_at_ms"] == 1700000010000
    assert attrs_2["vllm.kv_cache.time_since_eviction_ms"] == 2000.0
    assert api_svc.eviction_tracker.session_evicted_at_ms("sess-W") is None

    monkeypatch.setattr(hooks_mod, "_MAX_EVICTION_SYNC_BYTES", 16)
    engine_svc.on_block_evicted("blk-other", now=15.0, session_id="sess-other")

    p3 = p2 + o2 + [21, 22, 23, 24]
    o3 = [25, 26, 27, 28]
    attrs_3 = run_turn("r3", p3, o3, cached=20, turn_id=3, now=18.0)
    assert attrs_3["vllm.usage.input_tokens.affinity_honored_eviction"] == 0
    assert "vllm.kv_cache.session_evicted_at_ms" not in attrs_3
    assert "vllm.kv_cache.time_since_eviction_ms" not in attrs_3

    engine_svc.eviction_tracker.record_eviction(
        "blk-w2", now=25.0, wall_time_ms=1700000025000, session_id="sess-W"
    )
    engine_svc._eviction_sync_dirty = True
    engine_svc.flush_eviction_sync()

    p4 = p3 + o3 + [29, 30, 31, 32]
    o4 = [33, 34, 35, 36]
    attrs_4 = run_turn("r4", p4, o4, cached=28, turn_id=4, now=26.5, ext_cached=20)
    assert attrs_4["vllm.usage.input_tokens.affinity_honored_eviction"] == 0
    assert attrs_4["vllm.kv_cache.dram_tokens"] == 20
    assert attrs_4["vllm.kv_cache.session_evicted_at_ms"] == 1700000025000
    assert attrs_4["vllm.kv_cache.time_since_eviction_ms"] == 1500.0
    assert api_svc.eviction_tracker.session_evicted_at_ms("sess-W") is None


def test_slotted_prefix_fast_tag_and_async_eviction_sync(monkeypatch, tmp_path) -> None:
    """Long prefix hits re-tag only shared leading blocks and async evicts coalesce."""
    import vllm_torchtpu.telemetry.vllm_hooks as hooks_mod
    from vllm_torchtpu.telemetry.vllm_hooks import (
        _tag_computed_blocks_for_session,
        patch_block_pool,
    )

    monkeypatch.setattr(envs, "VLLM_TPU_AGENTIC_TELEMETRY", True)
    monkeypatch.setattr(hooks_mod, "_EVICTION_SYNC_PATH", str(tmp_path / ".ev_async"))

    class _SlottedBlock:
        __slots__ = ("block_id", "block_hash", "is_null")

        def __init__(self, block_id: int, block_hash: int) -> None:
            self.block_id = block_id
            self.block_hash: int | None = block_hash
            self.is_null = False

    class FakeAsyncPool:
        def __init__(self, blocks: list[_SlottedBlock]) -> None:
            self.blocks = blocks

        def _maybe_evict_cached_block(self, block: Any) -> bool:
            if block.block_hash is None:
                return False
            block.block_hash = None
            return True

        def get_new_blocks(self, num_blocks: int) -> list[_SlottedBlock]:
            for b in self.blocks[:num_blocks]:
                self._maybe_evict_cached_block(b)
            return self.blocks[:num_blocks]

    blocks = [_SlottedBlock(i, 1000 + i) for i in range(64)]
    pool = FakeAsyncPool(blocks)
    # Initial tag assigns all 64 blocks to sess-A.
    _tag_computed_blocks_for_session(pool, SimpleNamespace(blocks=(blocks,)), "sess-A")
    assert all(pool._agentic_block_session[i] == "sess-A" for i in range(64))

    # Simulate another session overwriting shared system-prompt prefix [0..4].
    for i in range(5):
        pool._agentic_block_session[i] = "sess-other"
    _tag_computed_blocks_for_session(pool, SimpleNamespace(blocks=(blocks,)), "sess-A")
    assert all(pool._agentic_block_session[i] == "sess-A" for i in range(64))

    # Async batch eviction coalesces all 64 evicted blocks off-thread and syncs to API.
    engine_svc = AgenticTelemetryService(
        block_size=4, replica_id="rep-async-ev", dp_rank=0, async_worker=True
    )
    api_svc = AgenticTelemetryService(
        block_size=4, replica_id="rep-async-ev", async_worker=True
    )
    patch_block_pool(FakeAsyncPool, service=engine_svc)
    pool.get_new_blocks(64)
    assert engine_svc.flush_async(timeout=2.0)
    assert engine_svc.eviction_tracker.session_evicted_at_ms("sess-A") is not None

    glob_calls = 0
    orig_glob = hooks_mod.glob.glob

    def _counting_glob(pattern: str) -> list[str]:
        nonlocal glob_calls
        glob_calls += 1
        return orig_glob(pattern)

    monkeypatch.setattr(hooks_mod.glob, "glob", _counting_glob)
    api_svc._maybe_sync_eviction_state()
    api_svc._maybe_sync_eviction_state()
    assert glob_calls == 1
    assert api_svc.eviction_tracker.session_evicted_at_ms("sess-A") is not None
    engine_svc.shutdown_async()
    api_svc.shutdown_async()


def test_eviction_sync_prunes_dead_pids_isolates_foreign_and_discovers_immediately(
    monkeypatch, tmp_path
) -> None:
    """Dead PIDs are pruned, foreign servers ignored, and first eviction discovered."""
    import os

    import vllm_torchtpu.telemetry.vllm_hooks as hooks_mod

    monkeypatch.setattr(envs, "VLLM_TPU_AGENTIC_TELEMETRY", True)
    monkeypatch.setattr(hooks_mod, "_EVICTION_SYNC_PATH", str(tmp_path / ".ev_iso"))

    api_svc = AgenticTelemetryService(
        block_size=4, replica_id="rep-iso", async_worker=True
    )
    prefix = api_svc._eviction_sync_prefix()

    # 1. Dead PID file is unlinked and ignored.
    dead_path = f"{prefix}_dp0_99999999"
    with open(dead_path, "w", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "sessions": {"sess-dead": [10.0, 1700000010000]},
                    "last": [10.0, 1700000010000],
                    "pid": 99999999,
                    "proc_start": 12345,
                    "ancestors": [99999999],
                }
            )
            + "\n"
        )

    # 2. Foreign live server (PID 1) is ignored without deleting its file.
    foreign_path = f"{prefix}_dp0_1"
    init_stat = hooks_mod._proc_stat_fields(1)
    foreign_start = init_stat[3] if init_stat is not None else 0
    with open(foreign_path, "w", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "sessions": {"sess-foreign": [11.0, 1700000011000]},
                    "last": [11.0, 1700000011000],
                    "pid": 1,
                    "proc_start": foreign_start,
                    "ancestors": [1],
                }
            )
            + "\n"
        )

    api_svc._maybe_sync_eviction_state(force_discover=True)
    assert not os.path.exists(dead_path)
    assert os.path.exists(foreign_path)
    assert api_svc.eviction_tracker.session_evicted_at_ms("sess-dead") is None
    assert api_svc.eviction_tracker.session_evicted_at_ms("sess-foreign") is None
    os.unlink(foreign_path)

    # 3. Prime empty glob cache, then write an eviction file and verify Turn 2
    # immediately discovers it via force_discover without waiting for glob TTL.
    api_svc._maybe_sync_eviction_state()
    p1 = [1, 2, 3, 4, 5, 6, 7, 8]
    req1 = SimpleNamespace(
        request_id="iso-1",
        prompt_token_ids=p1,
        num_cached_tokens=0,
        is_prefilling=True,
        detokenizer=SimpleNamespace(output_token_ids=[9, 10, 11, 12]),
    )
    out1 = SimpleNamespace(
        request_id="iso-1",
        prefill_stats=SimpleNamespace(
            num_cached_tokens=0, num_external_cached_tokens=0
        ),
        new_token_ids=[9, 10, 11, 12],
        finish_reason="stop",
        trace_headers={"x-agent-session-id": "sess-fast", "x-agent-turn-id": "1"},
    )
    api_svc.on_prefill_output(req1, out1)
    api_svc.on_request_finished(req1, out1)

    engine_svc = AgenticTelemetryService(block_size=4, replica_id="rep-iso", dp_rank=0)
    engine_svc.eviction_tracker.record_eviction(
        "blk-f1", now=10.0, wall_time_ms=1700000010000, session_id="sess-fast"
    )
    engine_svc._eviction_sync_dirty = True
    engine_svc.flush_eviction_sync()

    p2 = p1 + [9, 10, 11, 12, 13, 14, 15, 16]
    req2 = SimpleNamespace(
        request_id="iso-2",
        prompt_token_ids=p2,
        num_cached_tokens=4,
        is_prefilling=True,
        detokenizer=SimpleNamespace(output_token_ids=[17, 18]),
    )
    out2 = SimpleNamespace(
        request_id="iso-2",
        prefill_stats=SimpleNamespace(
            num_cached_tokens=4, num_external_cached_tokens=0
        ),
        new_token_ids=[17, 18],
        finish_reason="stop",
        trace_headers={"x-agent-session-id": "sess-fast", "x-agent-turn-id": "2"},
    )
    api_svc.on_prefill_output(req2, out2, prefill_now=11.0)
    attrs = api_svc.build_span_attributes(req2, out2)
    assert attrs["vllm.kv_cache.session_evicted_at_ms"] == 1700000010000
    assert attrs["vllm.kv_cache.time_since_eviction_ms"] == 1000.0

    # 4. Partial-block remainder (< block_size) on a non-evicted session must NOT
    # trigger force_discover glob while the 2s glob cache is warm.
    glob_calls = 0
    orig_glob = hooks_mod.glob.glob

    def _counting_glob(pattern: str) -> list[str]:
        nonlocal glob_calls
        glob_calls += 1
        return orig_glob(pattern)

    monkeypatch.setattr(hooks_mod.glob, "glob", _counting_glob)
    p3 = p2 + [17, 18, 19, 20]
    req3 = SimpleNamespace(
        request_id="iso-3",
        prompt_token_ids=p3,
        num_cached_tokens=16,  # prior len=18 -> 2-token partial-block remainder < 4
        is_prefilling=True,
        detokenizer=SimpleNamespace(output_token_ids=[21, 22]),
    )
    out3 = SimpleNamespace(
        request_id="iso-3",
        prefill_stats=SimpleNamespace(
            num_cached_tokens=16, num_external_cached_tokens=0
        ),
        new_token_ids=[21, 22],
        finish_reason="stop",
        trace_headers={"x-agent-session-id": "sess-fast", "x-agent-turn-id": "3"},
    )
    bd3 = api_svc.on_prefill_output(req3, out3, prefill_now=12.0)
    assert bd3.affinity_honored_eviction == 2
    assert glob_calls == 0
    api_svc.shutdown_async()
