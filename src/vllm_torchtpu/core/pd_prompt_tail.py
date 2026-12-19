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

With ``VLLM_TPU_PD_PROMPT_TAIL=W`` (``W >= MIN_TOKENS_BELOW_COMPUTED``) on a
``kv_consumer`` engine, ``NewRequestData.from_request`` replaces
``prompt_token_ids`` (and ``prefill_token_ids`` when equal to the prompt) with
``PromptTail(length, start, prompt[start:])`` where
``start = num_computed_tokens - W``. ``len(PromptTail)`` returns the full
prompt length and any access below ``start`` raises ``PromptTailError``, so
unexpected early readers fail loudly instead of silently reading wrong tokens.

Requests that may read earlier prompt positions (prompt embeddings,
``prompt_is_token_ids``, multimodal features, resumed output tokens,
``replay_start``, penalties, prompt logprobs, or ``thinking_token_budget``)
or engines with custom logits processors or ngram drafting keep the full list.
"""

from __future__ import annotations

from typing import Any

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner.prompt_tail import (
    MIN_TOKENS_BELOW_COMPUTED,
    PromptTail,
    early_prompt_readers,
)

logger = init_logger(__name__)

_LOG_EVERY = 100


class _Stats:
    trimmed = 0
    tokens = 0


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
    tail = PromptTail(len(prompt), start, list(prompt[start:]))
    nrd.prompt_token_ids = tail
    # Fresh admission: prefill_token_ids equals prompt_token_ids; sharing
    # the same PromptTail object avoids pickling the full prompt list there.
    nrd.prefill_token_ids = tail
    _Stats.trimmed += 1
    _Stats.tokens += start
    if _Stats.trimmed % _LOG_EVERY == 0:
        logger.info(
            "PD prompt tail: trimmed %d requests, %d prompt tokens not shipped",
            _Stats.trimmed,
            _Stats.tokens,
        )
    return nrd


def _refusal(vllm_config: Any) -> str | None:
    if vllm_config is None:
        return "no vllm_config"
    kv = vllm_config.kv_transfer_config
    if kv is None or kv.kv_role != "kv_consumer":
        return "not a kv_consumer engine"
    mc = vllm_config.model_config
    if mc is not None and mc.logits_processors:
        return "custom logits processors are configured"
    spec = vllm_config.speculative_config
    if spec is not None and spec.method == "ngram":
        return "the ngram speculator reads the prompt"
    return None


def patch_new_request_data_for_prompt_tail(vllm_config: Any) -> bool:
    """Wrap ``NewRequestData.from_request`` on an eligible KV-consumer engine core.

    Called from the engine-core entry point; idempotent. Returns whether the
    wrapper is installed.
    """
    window = envs.VLLM_TPU_PD_PROMPT_TAIL
    if window <= 0:
        return False
    if window < MIN_TOKENS_BELOW_COMPUTED:
        raise ValueError(
            f"VLLM_TPU_PD_PROMPT_TAIL must be 0 or >= {MIN_TOKENS_BELOW_COMPUTED}, "
            f"got {window}."
        )
    why = _refusal(vllm_config)
    if why is not None:
        logger.info("PD prompt tail: off (%s)", why)
        return False
    from vllm.v1.core.sched import output as sched_output

    cls = sched_output.NewRequestData
    if getattr(cls, "_tpu_prompt_tail_patch", False):
        return True
    orig = cls.from_request.__func__

    def from_request(klass, *args: Any, **kwargs: Any) -> Any:
        return tail_new_request_data(orig(klass, *args, **kwargs), window)

    cls.from_request = classmethod(from_request)
    cls._tpu_prompt_tail_patch = True
    logger.info(
        "PD prompt tail: on (VLLM_TPU_PD_PROMPT_TAIL=%d, kv_consumer): "
        "eligible new requests ship prompt tokens from "
        "num_computed_tokens - %d",
        window,
        window,
    )
    return True
