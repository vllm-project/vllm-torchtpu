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
prefill-only MTP producers.

vLLM's ``pad_spec_decode`` rule pads a waiting request that has one prompt
token left with ``-1`` draft placeholders so it matches a decode verify step.

``core/prefill_only_mtp.py`` (``patch_prompt_end_cut``) and
``TpuPipelineChunkScheduler`` already cut waiting prefill chunks at the prompt
end for standard in-repo schedulers. This runner-side strip intentionally stays
alongside those scheduler cuts as a defense-in-depth safety net for out-of-repo
or custom schedulers (including subclasses that override
``_mamba_block_aligned_split``) and allows ``patch_prompt_end_cut`` to be
removed in a follow-up PR.

TODO(https://github.com/vllm-project/vllm/pull/72572): delete this module and
its ``execute_model`` call when the vLLM pin exposes
``SchedulerConfig.spec_decode_padding`` and the platform turns it off.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.spec_decode.adaptive_verification import trim_scheduled_drafts

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput

logger = init_logger(__name__)

# Per-process count of trimmed requests/rows; host Python only.
_PREFILL_ONLY_STRIP = {"requests": 0, "rows": 0}


def _prefill_only_strip_log_due(requests: int) -> bool:
    """Log the running strip count at powers of two up to 1024, then every 1024."""
    return requests > 0 and (requests & (requests - 1) == 0 or requests % 1024 == 0)


def strip_prefill_only_padding(
    scheduler_output: SchedulerOutput,
) -> SchedulerOutput:
    """Drop all-`-1` draft-placeholder rows crossing a prompt boundary,
    returning a shallow copy so the caller's SchedulerOutput is not mutated."""
    spec = scheduler_output.scheduled_spec_decode_tokens
    if not spec:
        return scheduler_output
    new_req_bounds: dict[str, tuple[int, int]] = {
        nrd.req_id: (int(nrd.num_computed_tokens), int(nrd.prompt_len))
        for nrd in scheduler_output.scheduled_new_reqs
    }
    stripped: list[str] = []
    for req_id, drafts in spec.items():
        if not drafts or any(int(t) != -1 for t in drafts):
            continue
        n = scheduler_output.num_scheduled_tokens.get(req_id)
        bounds = new_req_bounds.get(req_id)
        if n is None or bounds is None or n <= len(drafts):
            continue
        computed, prompt = bounds
        if computed + n > prompt and computed + n - len(drafts) <= prompt:
            stripped.append(req_id)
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
    if not stripped:
        return scheduler_output
    return trim_scheduled_drafts(scheduler_output, dict.fromkeys(stripped, 0))
