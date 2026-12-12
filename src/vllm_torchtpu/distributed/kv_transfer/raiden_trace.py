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
"""OpenTelemetry spans for one receiving worker's Stage-3 handoff."""

from collections.abc import Callable
from typing import Any

from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
from vllm.tracing import SpanAttributes, init_tracer

from vllm_torchtpu import envs as tpu_envs


def ensure_worker_tracer(endpoint: str, tp_rank: int) -> None:
    # Ray actors bypass vLLM's multiprocessing worker tracer initialization.
    if isinstance(trace.get_tracer_provider(), trace.ProxyTracerProvider):
        init_tracer(
            "vllm.worker",
            endpoint,
            {"vllm.process_kind": "worker", "vllm.process_name": f"Worker_{tp_rank}"},
        )


class HandoffTrace:
    def __init__(
        self,
        admitted_ns: int,
        headers: dict[str, str] | None,
        destination_req_id: str,
        source_req_id: str,
        uuid: int,
        tp_rank: int,
    ) -> None:
        self.tracer = trace.get_tracer(__name__)
        # The worker's ambient span may belong to a different request.
        parent = TraceContextTextMapPropagator().extract(
            headers or {}, context=Context()
        )
        self.span = self.tracer.start_span(
            "raiden.stage3.handoff",
            context=parent,
            start_time=admitted_ns,
            attributes={
                SpanAttributes.GEN_AI_REQUEST_ID: destination_req_id,
                "raiden.source_request_id": source_req_id,
                "raiden.transfer_uuid": str(uuid),
                "raiden.tp_rank": tp_rank,
                "raiden.transport": tpu_envs.TPU_KV_RESHARD_TRANSPORT.lower(),
            },
        )
        self.context = trace.set_span_in_context(self.span, Context())
        self.attempts = 0

    def submit(self, rpc: Callable[..., bool], kwargs: dict[str, Any]) -> bool:
        self.attempts += 1
        with self.tracer.start_as_current_span(
            "raiden.stage3.submit",
            context=self.context,
            attributes={"raiden.attempt": self.attempts},
        ) as span:
            accepted = rpc(**kwargs)
            if accepted is not True:
                span.set_status(trace.StatusCode.ERROR, "controller rejected transfer")
            return accepted

    def finish(self, outcome: str) -> None:
        self.span.set_attribute("raiden.outcome", outcome)
        self.span.set_attribute("raiden.attempt_count", self.attempts)
        if outcome != "received":
            self.span.set_status(trace.StatusCode.ERROR, outcome)
        self.span.end()
