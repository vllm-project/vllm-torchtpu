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
"""Shared metrics and lifecycle helpers for speculative-decoding LLM tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tpu_release import wait_for_tpu_release
from vllm.distributed import cleanup_dist_env_and_memory
from vllm.v1.metrics.reader import Counter

if TYPE_CHECKING:
    from vllm import LLM

# Spec-decode counter names. `llm.get_metrics()` reports the bare names;
# the HTTP /metrics endpoint reports the Prometheus form with a `_total`
# suffix. Same counters, so both transports derive their names from here.
SPEC_DRAFT_METRIC = "vllm:spec_decode_num_draft_tokens"
SPEC_ACCEPTED_METRIC = "vllm:spec_decode_num_accepted_tokens"
# Request-steps that verified at least one draft.
SPEC_NUM_DRAFTS_METRIC = "vllm:spec_decode_num_drafts"


def sum_metric_counter(llm: LLM, name: str) -> float:
    """Return the total value across all ``Counter`` metrics named ``name``."""
    total = 0.0
    for metric in llm.get_metrics():
        if metric.name == name:
            assert isinstance(metric, Counter)
            total += metric.value
    return total


def read_spec_counters(llm: LLM) -> tuple[float, float]:
    """Return ``(num_draft_tokens, num_accepted_tokens)`` from ``llm`` metrics."""
    num_draft_tokens = num_accepted_tokens = 0.0
    for metric in llm.get_metrics():
        if metric.name == SPEC_DRAFT_METRIC:
            assert isinstance(metric, Counter)
            num_draft_tokens += metric.value
        elif metric.name == SPEC_ACCEPTED_METRIC:
            assert isinstance(metric, Counter)
            num_accepted_tokens += metric.value
    return num_draft_tokens, num_accepted_tokens


def shutdown_llm(llm: LLM) -> None:
    """Shut down an in-process ``LLM``, clear dist memory, and wait for TPU."""
    llm.llm_engine.engine_core.shutdown()
    cleanup_dist_env_and_memory()
    wait_for_tpu_release()
