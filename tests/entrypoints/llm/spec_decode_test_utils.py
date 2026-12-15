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

import contextlib
import os
from collections.abc import Iterator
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

_TPU_LAUNCH_ENV_KEYS = (
    "TORCH_TPU_TOPOLOGY",
    "TORCH_TPU_SLICEBUILDER_ADDRESSES",
    "TORCH_TPU_XPROF_SESSION_ID",
    "MASTER_ADDR",
    "MASTER_PORT",
    "WORLD_SIZE",
)


@contextlib.contextmanager
def isolated_tpu_launch_env() -> Iterator[None]:
    """Clear TPU launch env vars before an engine run and restore them after.

    ``TpuPlatform`` writes ``TORCH_TPU_TOPOLOGY`` and
    ``TORCH_TPU_SLICEBUILDER_ADDRESSES`` for the engine's world size and keeps
    an existing ``TORCH_TPU_TOPOLOGY`` (for multi-host DP children), so a test
    at one TP size breaks a later test at another TP size in the same process.
    """
    saved = {k: os.environ.get(k) for k in _TPU_LAUNCH_ENV_KEYS}
    try:
        for k in _TPU_LAUNCH_ENV_KEYS:
            os.environ.pop(k, None)
        yield
    finally:
        for k, val in saved.items():
            if val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = val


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


def assert_acceptance_rate(
    num_draft_tokens: float,
    num_accepted_tokens: float,
    min_acceptance_rate: float,
    method: str,
) -> float:
    """Report the acceptance rate and hold it above the collapse floor.

    Shared by the in-process and served tests; each reads the counters
    from its own transport and hands the totals here.
    """
    acceptance_rate = 0.0
    if num_draft_tokens > 0:
        acceptance_rate = num_accepted_tokens / num_draft_tokens
        print(f"Acceptance rate: {acceptance_rate:.2%}")
        print("num_accepted_tokens:" + str(num_accepted_tokens))
        print("num_draft_tokens:" + str(num_draft_tokens))

    assert num_draft_tokens > 0, "Draft tokens should be greater than 0."
    assert acceptance_rate >= min_acceptance_rate, (
        f"Expected at least {min_acceptance_rate:.2%} acceptance rate for "
        f"{method}, got {acceptance_rate:.2%}"
    )
    return acceptance_rate


def shutdown_llm(llm: LLM) -> None:
    """Shut down an in-process ``LLM``, clear dist memory, and wait for TPU."""
    llm.llm_engine.engine_core.shutdown()
    cleanup_dist_env_and_memory()
    wait_for_tpu_release()
