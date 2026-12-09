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
"""``VLLM_TPU_GDN_DECODE_BATCHED_ONLY``: pooled GDN calls run only the BATCHED
kernel (no PER_SEQ call, and no copy of BATCHED's output for PER_SEQ's aliased
input). That is correct only on steps without a prefill or mixed request, so
``Qwen38Runner`` raises on such a serving step (``check_step``). For a decode
engine whose requests arrive with their prompt computed (PD consumer).

Unset, "" or "0" off (default); "1" on; anything else raises. Not registered in
envs.py: ``tpu_compiler`` keys it only when it is on, so the default leaves
every compile key unchanged, and off, the pooled GDN call is the same as
without the knob.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol

from . import envs

ENV = "VLLM_TPU_GDN_DECODE_BATCHED_ONLY"


class _InputBatchLike(Protocol):
    num_reqs: int
    req_ids: Sequence[str]


class _SchedulerOutputLike(Protocol):
    num_scheduled_tokens: Mapping[str, int]


def enabled() -> bool:
    return envs.env_strict_bool(ENV)()


def check_step(
    input_batch: _InputBatchLike,
    scheduler_output: _SchedulerOutputLike,
    num_windowed_reqs: int,
) -> None:
    """Rejects a step the BATCHED kernel alone cannot compute.

    ``input_batch`` is ordered [decode][verify][prefill/mixed] and its first
    ``num_windowed_reqs`` requests are decode or verify windows."""
    num_reqs = input_batch.num_reqs
    if num_windowed_reqs >= num_reqs:
        return
    req_id = input_batch.req_ids[num_windowed_reqs]
    raise RuntimeError(
        f"{ENV}: a step with {num_reqs - num_windowed_reqs} prefill/mixed "
        f"request(s) of {num_reqs} (first {req_id!r}: "
        f"{scheduler_output.num_scheduled_tokens[req_id]} tokens without draft "
        "tokens); the GDN layers run only the BATCHED kernel and would skip "
        "their rows"
    )
