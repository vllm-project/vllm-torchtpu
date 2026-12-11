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
"""Prefill-only MTP: the step without the draft-placeholder rows vLLM pads
onto a request's final prompt token.

The rows come from the ``pad_spec_decode`` rule in ``Scheduler.schedule()``
(vLLM 0.34). With speculative decoding on, a waiting request that has one
token left to compute, as after a full prefix-cache hit, is scheduled as
``1 + num_spec_tokens`` rows, with a -1 draft placeholder in each extra
row. The rule also needs a step that schedules no running prefill chunk
and room for the rows and the sampled token within ``max_model_len``. vLLM
sends such a request in ``scheduled_new_reqs``, a resumed one too. It never
pads a running request this way: it schedules a running request's last
prompt token alone.

On the prefill-only MTP path the padded step crosses the end of the prompt,
and the runner's guard refuses such a step (a serving crash: computed
126208, scheduled 2, prompt 126209). ``TPUModelRunner.execute_model``
strips the placeholder rows before it reads the step, and vLLM's scheduler
counts them as rejected drafts.

TODO(https://github.com/vllm-project/vllm/pull/72572): remove this module
and its call in ``execute_model`` once the vLLM pin has
``SchedulerConfig.spec_decode_padding`` and the platform's config check
sets it to False for prefill-only MTP engines; vLLM then schedules that
last token without placeholder rows.
"""

from typing import TYPE_CHECKING

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.spec_decode.adaptive_verification import trim_scheduled_drafts

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput

logger = init_logger(__name__)


def _strip_prefill_only_padding(
    scheduler_output: "SchedulerOutput",
) -> "SchedulerOutput":
    """The step without the draft-placeholder rows vLLM padded onto a final
    prompt token (prefill-only MTP).

    Drops them only for a new request whose drafts are all -1 placeholders
    and whose step crosses the end of the prompt only because of them. A
    cached request is left as it is, since vLLM pads only a waiting request;
    the runner's guard refuses a cached step that crosses the prompt. Returns
    a copy when it drops any (``trim_scheduled_drafts``): under a uniprocess
    executor the scheduler holds the same object, and it rolls the
    placeholders back as rejected drafts only if it still sees them.
    """
    spec = scheduler_output.scheduled_spec_decode_tokens
    if not spec:
        return scheduler_output
    num_scheduled_tokens = scheduler_output.num_scheduled_tokens
    stripped: list[str] = []
    for nrd in scheduler_output.scheduled_new_reqs:
        drafts = spec.get(nrd.req_id)
        if not drafts or any(int(t) != -1 for t in drafts):
            continue
        computed = nrd.num_computed_tokens
        end = computed + num_scheduled_tokens[nrd.req_id]
        # prompt_len also counts a prompt_embeds request's prompt.
        prompt = nrd.prompt_len
        if end > prompt and end - len(drafts) <= prompt:
            stripped.append(nrd.req_id)
            logger.debug(
                "Prefill-only MTP: dropped %d draft-placeholder row(s) padded "
                "onto the final prompt token of request %s "
                "(num_computed_tokens=%d, num_prompt_tokens=%d).",
                len(drafts),
                nrd.req_id,
                computed,
                prompt,
            )
    if not stripped:
        return scheduler_output
    logger.warning_once(
        "Prefill-only MTP: dropping the draft-placeholder rows vLLM pads onto a "
        "request's final prompt token; the scheduler counts them as rejected "
        "drafts. Per-request details are logged at DEBUG."
    )
    return trim_scheduled_drafts(scheduler_output, dict.fromkeys(stripped, 0))
