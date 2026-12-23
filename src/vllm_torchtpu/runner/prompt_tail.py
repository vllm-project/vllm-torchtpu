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
"""Worker-side ``PromptTail`` container and admissibility checks for
``additional_config.pd_prompt_tail``.

``len(PromptTail)`` equals the full prompt length so length readers stay
unchanged. Indexing or slicing at or above ``start`` returns the shipped tail
tokens; indexing below ``start``, iterating, or converting to numpy raises
``PromptTailError`` so unexpected early readers fail loudly instead of silently
reading zeros.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from vllm_torchtpu.additional_config_flags import (
    MIN_PD_PROMPT_TAIL_WINDOW as MIN_TOKENS_BELOW_COMPUTED,
)
from vllm_torchtpu.additional_config_flags import (
    pd_prompt_tail_window,
)

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput

    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


class PromptTailError(RuntimeError):
    pass


class PromptTail:
    """Prompt tokens at positions ``[start, length)`` of a length-``length`` prompt."""

    __slots__ = ("length", "start", "tail")

    def __init__(self, length: int, start: int, tail: Any) -> None:
        tail = list(tail)
        if not 0 <= start <= length or len(tail) != length - start:
            raise ValueError(
                f"PromptTail(length={length}, start={start}) with "
                f"{len(tail)} tail tokens"
            )
        self.length = int(length)
        self.start = int(start)
        self.tail = tail

    def __len__(self) -> int:
        return self.length

    def _early(self, what: str) -> PromptTailError:
        return PromptTailError(
            f"{what} reads prompt positions below {self.start}, which were not "
            f"shipped to this worker (additional_config.pd_prompt_tail; prompt "
            f"length {self.length}). Turn the option off for this workload."
        )

    def __getitem__(self, idx: int | slice) -> Any:
        if isinstance(idx, slice):
            lo, hi, step = idx.indices(self.length)
            if step != 1:
                raise self._early(f"slice {idx}")
            if lo >= hi:
                return []
            if lo < self.start:
                raise self._early(f"slice [{lo}:{hi}]")
            return self.tail[lo - self.start : hi - self.start]
        i = int(idx)
        if i < 0:
            i += self.length
        if not 0 <= i < self.length:
            raise IndexError(idx)
        if i < self.start:
            raise self._early(f"index {i}")
        return self.tail[i - self.start]

    def __iter__(self):
        raise self._early("iteration")

    def __array__(self, *args: Any, **kwargs: Any):
        raise self._early("numpy conversion")

    def __reduce__(self):
        return (PromptTail, (self.length, self.start, self.tail))

    def __repr__(self) -> str:
        return (
            f"PromptTail(length={self.length}, start={self.start}, "
            f"tail_len={len(self.tail)})"
        )

    def zeros(self) -> np.ndarray:
        """Full-length zero-strided int32 view (O(1) memory) used as a fast
        stand-in during ``InputBatch.add_request`` before writing ``tail``."""
        return np.broadcast_to(np.int32(0), (self.length,))


def early_prompt_readers(nrd: Any) -> list[str]:
    """Return reasons a ``NewRequestData`` may read prompt positions below its tail."""
    reasons: list[str] = []
    if (
        nrd.prefill_token_ids is not None
        and nrd.prompt_token_ids is not None
        and len(nrd.prefill_token_ids) != len(nrd.prompt_token_ids)
    ):
        # Resumed request carrying generated output tokens after the prompt.
        reasons.append("resumed prefill_token_ids")
    if nrd.replay_start:
        reasons.append("replay_start")
    if nrd.prompt_embeds is not None:
        reasons.append("prompt_embeds")
    if nrd.prompt_is_token_ids is not None:
        reasons.append("prompt_is_token_ids")
    if nrd.mm_features:
        reasons.append("multimodal features")
    sp = nrd.sampling_params
    if sp is not None:
        if sp.frequency_penalty != 0.0:
            reasons.append("frequency_penalty")
        if sp.presence_penalty != 0.0:
            reasons.append("presence_penalty")
        if sp.repetition_penalty != 1.0:
            reasons.append("repetition_penalty")
        if sp.prompt_logprobs is not None:
            reasons.append("prompt_logprobs")
        if sp.thinking_token_budget is not None:
            reasons.append("thinking_token_budget")
    return reasons


def check_admissible(
    new_req: Any,
    num_computed_tokens: int,
    spec_method: str | None,
    *,
    min_margin: int = MIN_TOKENS_BELOW_COMPUTED,
) -> None:
    """Validate worker-side that a request carrying a ``PromptTail`` will not
    read prompt positions below ``tail.start``."""
    tail = new_req.prompt_token_ids
    problems: list[str] = []
    if num_computed_tokens - tail.start < min_margin:
        problems.append(
            f"tail starts at {tail.start}, within {min_margin} of "
            f"num_computed_tokens {num_computed_tokens}"
        )
    if spec_method == "ngram":
        problems.append("the ngram drafter reads the full token history")
    problems.extend(early_prompt_readers(new_req))
    if problems:
        raise PromptTailError(
            f"request {new_req.req_id} arrived with a "
            f"{tail!r} but reads early prompt positions: {', '.join(problems)}"
        )


# TODO(https://github.com/vllm-project/vllm/pull/77256): Remove this wrapper
# once the pinned vLLM supports prompt_token_ids_offset in
# InputBatch.add_request / RequestState.add_request.
def _install_prompt_tail_add_request(batch: Any) -> None:
    """Wrap ``InputBatch.add_request`` to stage ``PromptTail`` via a
    zero-strided full-length view (writing zeros across ``[0, length)``) and
    then overwrite ``[start, length)`` with ``tail``."""
    if getattr(batch, "_tpu_prompt_tail_wrapped", False):
        return
    orig = batch.add_request

    def tail_add_request(request: Any, *args: Any, **kwargs: Any) -> int:
        tail = request.prompt_token_ids
        if not isinstance(tail, PromptTail):
            return orig(request, *args, **kwargs)
        request.prompt_token_ids = tail.zeros()
        try:
            index = orig(request, *args, **kwargs)
        finally:
            request.prompt_token_ids = tail
        batch.token_ids_cpu[index, tail.start : tail.length] = tail.tail
        if request.sampling_params:
            added = batch.batch_update_builder.added
            assert added and added[-1][0] == index, (
                f"Expected batch_update_builder.added[-1] to match row {index}"
            )
            row, params, _prompt, output = added[-1]
            added[-1] = (row, params, tail, output)
        return index

    # pyrefly: ignore[bad-assignment]
    batch.add_request = tail_add_request
    # pyrefly: ignore[missing-attribute]
    batch._tpu_prompt_tail_wrapped = True


def _required_margin(runner: Any) -> int:
    lookback = getattr(runner, "_token_lookback", None)
    lookback_span = (
        int(lookback.depth) + int(lookback.extra_spec_cols)
        if lookback is not None
        else 0
    )
    return max(MIN_TOKENS_BELOW_COMPUTED, lookback_span)


def prepare_prompt_tails(
    runner: TPUModelRunner, scheduler_output: SchedulerOutput
) -> None:
    """Accept prompts shipped as ``PromptTail`` (``additional_config.pd_prompt_tail``)
    and validate no admitted or cached request reads below its tail."""
    tail_on = pd_prompt_tail_window(getattr(runner, "vllm_config", None)) > 0
    min_margin = _required_margin(runner)
    for new_req in scheduler_output.scheduled_new_reqs:
        if isinstance(new_req.prompt_token_ids, PromptTail):
            if not tail_on:
                raise PromptTailError(
                    f"request {new_req.req_id} arrived with a "
                    f"{new_req.prompt_token_ids!r} but this worker's "
                    "additional_config.pd_prompt_tail is 0"
                )
            spec_method = (
                runner.speculative_config.method if runner.speculative_config else None
            )
            check_admissible(
                new_req,
                new_req.num_computed_tokens,
                spec_method,
                min_margin=min_margin,
            )
            runner._pd_prompt_tail_accepted = (
                getattr(runner, "_pd_prompt_tail_accepted", 0) + 1
            )
    if not tail_on:
        return
    cached = scheduler_output.scheduled_cached_reqs
    for i, req_id in enumerate(cached.req_ids):
        state = runner.requests.get(req_id)
        if state is None or not isinstance(state.prompt_token_ids, PromptTail):
            continue
        tail = state.prompt_token_ids
        if cached.num_computed_tokens[i] - tail.start < min_margin:
            raise PromptTailError(
                f"cached request {req_id} has num_computed_tokens "
                f"{cached.num_computed_tokens[i]}, within {min_margin} of "
                f"{tail!r}"
            )
    _install_prompt_tail_add_request(runner.input_batch)
