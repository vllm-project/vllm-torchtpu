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
from vllm_torchtpu.telemetry.token_breakdown import (
    CATEGORIES,
    SPAN_ATTRIBUTE_KEYS,
    SessionTurnTracker,
    TokenBreakdown,
    compute_chained_block_hashes,
)

__all__ = [
    "CATEGORIES",
    "SPAN_ATTRIBUTE_KEYS",
    "BoundedLRU",
    "SessionTurnTracker",
    "TokenBreakdown",
    "TpuPaddingCounterTracker",
    "TpuPaddingService",
    "compute_chained_block_hashes",
    "finish_tpu_padding_warmup",
    "get_padding_service",
    "install_tpu_padding_metrics",
    "record_tpu_round_padding",
    "register_tpu_padding_collector",
    "reset_padding_service",
]
