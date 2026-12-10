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
"""Opt-in host-side telemetry for multi-turn agentic serving on TPU."""

from vllm_torchtpu.telemetry.lru import BoundedLRU
from vllm_torchtpu.telemetry.padding_metrics import (
    TpuPaddingCounterTracker,
    TpuPaddingService,
    finish_tpu_padding_warmup,
    get_padding_service,
    install_tpu_padding_metrics,
    record_tpu_round_padding,
    register_tpu_padding_collector,
    reset_padding_service,
)
from vllm_torchtpu.telemetry.recall_wait import (
    RECALL_BLOCKED_HISTOGRAM_NAME,
    RECALL_LOAD_HISTOGRAM_NAME,
    RECALL_TELEMETRY_PARAM_KEY,
    RECALL_WAIT_BUCKETS_SECONDS,
    RequestRecallWaitTracker,
    attach_recall_telemetry,
    pop_recall_telemetry_from_output,
    recall_payload_to_span_attributes,
)
from vllm_torchtpu.telemetry.token_breakdown import (
    CATEGORIES,
    SPAN_ATTRIBUTE_KEYS,
    SessionTurnTracker,
    TokenBreakdown,
    compute_chained_block_hashes,
)
from vllm_torchtpu.telemetry.vllm_hooks import (
    AGENT_TRACE_HEADERS,
    AgenticTelemetryService,
    extract_agent_headers,
    extract_kv_transfer_attributes,
    get_telemetry_service,
    install_agentic_telemetry_patches,
    patch_engine_core_client,
    patch_output_processor,
    patch_recall_telemetry_strip,
    patch_trace_headers,
    register_agentic_drop_collector,
    reset_telemetry_service,
    resolve_effective_block_size,
    sync_block_size_from_config,
)

__all__ = [
    "AGENT_TRACE_HEADERS",
    "CATEGORIES",
    "RECALL_BLOCKED_HISTOGRAM_NAME",
    "RECALL_LOAD_HISTOGRAM_NAME",
    "RECALL_TELEMETRY_PARAM_KEY",
    "RECALL_WAIT_BUCKETS_SECONDS",
    "SPAN_ATTRIBUTE_KEYS",
    "AgenticTelemetryService",
    "BoundedLRU",
    "RequestRecallWaitTracker",
    "SessionTurnTracker",
    "TokenBreakdown",
    "TpuPaddingCounterTracker",
    "TpuPaddingService",
    "attach_recall_telemetry",
    "compute_chained_block_hashes",
    "extract_agent_headers",
    "extract_kv_transfer_attributes",
    "finish_tpu_padding_warmup",
    "get_padding_service",
    "get_telemetry_service",
    "install_agentic_telemetry_patches",
    "install_tpu_padding_metrics",
    "patch_engine_core_client",
    "patch_output_processor",
    "patch_recall_telemetry_strip",
    "patch_trace_headers",
    "pop_recall_telemetry_from_output",
    "recall_payload_to_span_attributes",
    "record_tpu_round_padding",
    "register_agentic_drop_collector",
    "register_tpu_padding_collector",
    "reset_padding_service",
    "reset_telemetry_service",
    "resolve_effective_block_size",
    "sync_block_size_from_config",
]
