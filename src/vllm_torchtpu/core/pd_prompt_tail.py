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
"""Engine-core half of ``VLLM_TPU_PD_PROMPT_TAIL``: ship only the prompt tail
to disaggregated PD decode workers.

On a ``kv_consumer`` engine a newly admitted request's prompt KV arrives by
transfer, so workers never compute prompt positions below
``num_computed_tokens``. Yet ``NewRequestData`` carries the full
``prompt_token_ids`` (and ``prefill_token_ids``), which the engine core pickles
and broadcasts to every worker on admission.

With ``VLLM_TPU_PD_PROMPT_TAIL=W`` (``W >= MIN_WINDOW``) on a ``kv_consumer``
engine, ``NewRequestData.from_request`` replaces ``prompt_token_ids`` (and
``prefill_token_ids`` when equal to the prompt) with
``PromptTail(length, start, prompt[start:])`` where
``start = num_computed_tokens - W``. ``len(PromptTail)`` returns the full
prompt length and any access below ``start`` raises ``PromptTailError``, so
unexpected early readers fail loudly instead of silently reading wrong tokens.

Requests that may read earlier prompt positions (prompt embeddings,
``prompt_is_token_ids``, multimodal features, resumed output tokens,
``replay_start``, penalties, prompt logprobs, per-request logits processors,
or ``thinking_token_budget``)
or engines with custom logits processors or ngram drafting keep the full list.
"""

from __future__ import annotations

from typing import Any

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_LOG_EVERY = 100
# Workers refuse a tail starting closer than MIN_TOKENS_BELOW_COMPUTED to
# num_computed_tokens (runner/prompt_tail.py); enforce the same floor here.
MIN_WINDOW = 16


class _Stats:
    trimmed = 0
    tokens = 0


def eligible(nrd: Any) -> bool:
    """Whether workers can serve this ``NewRequestData`` from the prompt tail."""
    if nrd.prompt_token_ids is None:
        return False
    prefill = getattr(nrd, "prefill_token_ids", None)
    if prefill is not None and len(prefill) != len(nrd.prompt_token_ids):
        # Resumed request carrying generated output tokens after the prompt.
        return False
    if getattr(nrd, "replay_start", 0):
        return False
    if getattr(nrd, "prompt_embeds", None) is not None:
        return False
    if getattr(nrd, "prompt_is_token_ids", None) is not None:
        return False
    if getattr(nrd, "mm_features", None):
        return False
    sp = getattr(nrd, "sampling_params", None)
    if sp is None:
        return False
    return not (
        getattr(sp, "presence_penalty", 0.0) != 0.0
        or getattr(sp, "frequency_penalty", 0.0) != 0.0
        or getattr(sp, "repetition_penalty", 1.0) != 1.0
        or getattr(sp, "prompt_logprobs", None) is not None
        or getattr(sp, "logits_processors", None)
        or getattr(sp, "thinking_token_budget", None) is not None
    )
