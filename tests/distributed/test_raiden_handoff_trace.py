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
"""The tracing contract uses exported SDK spans and a serializable W3C parent."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator


def test_concurrent_handoffs_keep_their_request_context(monkeypatch):
    from vllm_torchtpu.distributed.kv_transfer.raiden_trace import HandoffTrace

    monkeypatch.setenv("TPU_KV_RESHARD_TRANSPORT", "RAIDEN")
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("test")
    monkeypatch.setattr(trace, "get_tracer", lambda name: tracer)
    admitted = time.time_ns()

    started = threading.Barrier(2)

    def reject():
        raise RuntimeError("unregistered")

    def handoff(index, carrier):
        uuid = (1 << 64) + index
        span = HandoffTrace(admitted, carrier, f"dst{index}", f"src{index}", uuid, 0)
        started.wait(timeout=10)
        with pytest.raises(RuntimeError, match="unregistered"):
            span.submit(reject, {})
        span.submit(lambda: True, {})
        span.finish("received")

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = []
        parents = []
        for index in range(2):
            with tracer.start_as_current_span("client") as parent:
                headers = {}
                TraceContextTextMapPropagator().inject(headers)
                parents.append(parent.get_span_context())
                futures.append(executor.submit(handoff, index, headers))
        for future in futures:
            future.result()
    spans = exporter.get_finished_spans()
    for index, parent in enumerate(parents):
        children = [s for s in spans if s.context.trace_id == parent.trace_id]
        (transfer,) = [s for s in children if s.name == "raiden.stage3.handoff"]
        assert transfer.parent.span_id == parent.span_id
        assert transfer.start_time == admitted
        assert transfer.attributes["gen_ai.request.id"] == f"dst{index}"
        assert transfer.attributes["raiden.source_request_id"] == f"src{index}"
        assert transfer.attributes["raiden.transfer_uuid"] == str((1 << 64) + index)
        assert transfer.attributes["raiden.transport"] == "raiden"
        assert transfer.attributes["raiden.outcome"] == "received"
        attempts = [s for s in children if s.name == "raiden.stage3.submit"]
        assert [s.attributes["raiden.attempt"] for s in attempts] == [1, 2]
        assert all(s.parent.span_id == transfer.context.span_id for s in attempts)
        assert attempts[0].status.status_code == trace.StatusCode.ERROR
        assert (
            admitted
            <= attempts[0].start_time
            <= attempts[1].end_time
            <= transfer.end_time
        )
