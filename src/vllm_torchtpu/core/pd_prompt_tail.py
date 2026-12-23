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
"""Scheduler-side half of ``additional_config.pd_prompt_tail``: trim eligible
``NewRequestData`` prompts to a ``PromptTail`` on ``kv_consumer`` engines.
See ``docs/user_guide/disaggregated_serving.md`` for design rationale and rules.
"""

from __future__ import annotations

from functools import wraps
from typing import Any

from vllm.v1.core.sched.scheduler import Scheduler

from vllm_torchtpu.additional_config_flags import pd_prompt_tail_window
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner.prompt_tail import (
    PromptTail,
    early_prompt_readers,
)

logger = init_logger(__name__)


def eligible(nrd: Any) -> bool:
    """Whether workers can serve this ``NewRequestData`` from the prompt tail."""
    if nrd.prompt_token_ids is None or nrd.sampling_params is None:
        return False
    return not early_prompt_readers(nrd)


def tail_new_request_data(nrd: Any, window: int) -> Any:
    """Replace an eligible ``NewRequestData``'s prompt with its ``PromptTail``."""
    if window <= 0 or not eligible(nrd):
        return nrd
    prompt = nrd.prompt_token_ids
    start = min(int(nrd.num_computed_tokens) - window, len(prompt))
    if start <= 0:
        return nrd
    tail = PromptTail(len(prompt), start, prompt[start:])
    nrd.prompt_token_ids = tail
    # Fresh admission: prefill_token_ids has the same length as prompt_token_ids;
    # sharing the same PromptTail object avoids pickling the full prompt list.
    nrd.prefill_token_ids = tail
    return nrd


def _refusal(vllm_config: Any) -> str | None:
    if vllm_config is None:
        return "no vllm_config"
    kv = vllm_config.kv_transfer_config
    if kv is None or kv.kv_role != "kv_consumer":
        return "not a kv_consumer engine"
    if kv.kv_load_failure_policy == "recompute":
        return "kv_load_failure_policy is recompute"
    mc = vllm_config.model_config
    if mc is not None and mc.logits_processors:
        return "custom logits processors are configured"
    spec = vllm_config.speculative_config
    if spec is not None and spec.method == "ngram":
        return "the ngram speculator reads the prompt"
    return None


# TODO(https://github.com/vllm-project/vllm/pull/77256): Remove this patch
# once the pinned vLLM supports prompt-tail trimming in
# NewRequestData.from_request and RequestState.add_request.
def patch_scheduler_init() -> None:
    """Wrap ``Scheduler.__init__`` to trim eligible ``NewRequestData`` prompts
    on ``kv_consumer`` engines when ``additional_config.pd_prompt_tail`` is set.
    """
    if Scheduler.__dict__.get("_tpu_prompt_tail_patch", False):
        return
    original_init = Scheduler.__init__

    @wraps(original_init)
    def init(self: Scheduler, vllm_config: Any, *args: Any, **kwargs: Any) -> None:
        window = pd_prompt_tail_window(vllm_config)
        original_init(self, vllm_config, *args, **kwargs)
        if window <= 0:
            return
        why = _refusal(vllm_config)
        if why is not None:
            logger.info("PD prompt tail: off (%s)", why)
            return
        original_schedule = self.schedule

        @wraps(original_schedule)
        def schedule(*s_args: Any, **s_kwargs: Any) -> Any:
            output = original_schedule(*s_args, **s_kwargs)
            for nrd in output.scheduled_new_reqs:
                tail_new_request_data(nrd, window)
            return output

        # pyrefly: ignore[bad-assignment]
        self.schedule = schedule
        logger.info(
            "PD prompt tail: on (pd_prompt_tail=%d, kv_consumer): "
            "eligible new requests ship prompt tokens from "
            "num_computed_tokens - %d",
            window,
            window,
        )

    # pyrefly: ignore[bad-assignment]
    Scheduler.__init__ = init
    # pyrefly: ignore[missing-attribute]
    Scheduler._tpu_prompt_tail_patch = True
