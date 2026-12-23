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
"""Strip all-`-1` draft-placeholder rows padded onto a final prompt token on
prefill-only MTP producers."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput

    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

logger = init_logger(__name__)

# Per-process count of trimmed requests/rows; host Python only.
_PREFILL_ONLY_STRIP = {"requests": 0, "rows": 0}


def _prefill_only_strip_log_due(requests: int) -> bool:
    """Log the running strip count at powers of two up to 1024, then every 1024."""
    return requests > 0 and (requests & (requests - 1) == 0 or requests % 1024 == 0)


def strip_prefill_only_padding(
    runner: TPUModelRunner, scheduler_output: SchedulerOutput
) -> SchedulerOutput:
    """Drop all-`-1` draft-placeholder rows crossing a prompt boundary,
    returning a shallow copy so the caller's SchedulerOutput is not mutated."""
    spec = scheduler_output.scheduled_spec_decode_tokens
    if not spec:
        return scheduler_output
    info: dict[str, tuple[int, int | None]] = {}
    for nrd in scheduler_output.scheduled_new_reqs:
        prompt_ids = nrd.prompt_token_ids
        info[nrd.req_id] = (
            int(nrd.num_computed_tokens),
            len(prompt_ids) if prompt_ids is not None else None,
        )
    cached = scheduler_output.scheduled_cached_reqs
    for req_id, computed in zip(cached.req_ids, cached.num_computed_tokens):
        idx = runner.input_batch.req_id_to_index.get(req_id)
        if idx is not None:
            prompt: int | None = int(runner.input_batch.num_prompt_tokens[idx])
        else:
            req_state = runner.requests.get(req_id)
            prompt = (
                int(req_state.num_prompt_tokens) if req_state is not None else None
            )
        info[req_id] = (int(computed), prompt)
    num_scheduled: dict[str, int] | None = None
    new_spec: dict[str, list[int]] | None = None
    total = scheduler_output.total_num_scheduled_tokens
    for req_id, drafts in spec.items():
        if not drafts or any(int(t) != -1 for t in drafts):
            continue
        n = scheduler_output.num_scheduled_tokens.get(req_id)
        computed, prompt = info.get(req_id, (None, None))
        if n is None or computed is None or prompt is None or n <= len(drafts):
            continue
        if computed + n > prompt and computed + n - len(drafts) <= prompt:
            if num_scheduled is None:
                num_scheduled = dict(scheduler_output.num_scheduled_tokens)
                new_spec = dict(spec)
            assert new_spec is not None
            num_scheduled[req_id] = n - len(drafts)
            total -= len(drafts)
            del new_spec[req_id]
            logger.warning_once(
                "Prefill-only MTP: dropped draft-placeholder rows padded "
                "onto a final prompt token."
            )
            _PREFILL_ONLY_STRIP["requests"] += 1
            _PREFILL_ONLY_STRIP["rows"] += len(drafts)
            if _prefill_only_strip_log_due(_PREFILL_ONLY_STRIP["requests"]):
                logger.info(
                    "Prefill-only MTP padding strip: %d request(s), %d "
                    "draft-placeholder row(s) trimmed in this process so far",
                    _PREFILL_ONLY_STRIP["requests"],
                    _PREFILL_ONLY_STRIP["rows"],
                )
    if num_scheduled is None:
        return scheduler_output
    assert new_spec is not None
    return dataclasses.replace(
        scheduler_output,
        num_scheduled_tokens=num_scheduled,
        total_num_scheduled_tokens=total,
        scheduled_spec_decode_tokens=new_spec,
    )
