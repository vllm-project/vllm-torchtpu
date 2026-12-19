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
``VLLM_TPU_PD_PROMPT_TAIL``.

``len(PromptTail)`` equals the full prompt length so length readers stay
unchanged. Indexing or slicing at or above ``start`` returns the shipped tail
tokens; indexing below ``start``, iterating, or converting to numpy raises
``PromptTailError`` so unexpected early readers fail loudly instead of silently
reading zeros.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# Minimum tail margin below num_computed_tokens required by decode workers.
MIN_TOKENS_BELOW_COMPUTED = 16


class PromptTailError(RuntimeError):
    pass


class WorkerTailStats:
    """Worker-side engagement counters for accepted ``PromptTail`` admissions."""

    LOG_EVERY = 100
    accepted = 0
    tokens_not_received = 0

    @classmethod
    def record(cls, tail: PromptTail) -> bool:
        cls.accepted += 1
        cls.tokens_not_received += tail.start
        return cls.accepted == 1 or cls.accepted % cls.LOG_EVERY == 0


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
            f"shipped to this worker (VLLM_TPU_PD_PROMPT_TAIL; prompt length "
            f"{self.length}). Turn the flag off for this workload."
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


def check_admissible(
    new_req: Any, num_computed_tokens: int, spec_method: str | None
) -> None:
    """Validate worker-side that a request carrying a ``PromptTail`` will not
    read prompt positions below ``tail.start``."""
    tail = new_req.prompt_token_ids
    problems = []
    if num_computed_tokens - tail.start < MIN_TOKENS_BELOW_COMPUTED:
        problems.append(
            f"tail starts at {tail.start}, within {MIN_TOKENS_BELOW_COMPUTED} of "
            f"num_computed_tokens {num_computed_tokens}"
        )
    if getattr(new_req, "prompt_embeds", None) is not None:
        problems.append("prompt_embeds")
    if getattr(new_req, "prompt_is_token_ids", None) is not None:
        problems.append("prompt_is_token_ids")
    if getattr(new_req, "mm_features", None):
        problems.append("multimodal features")
    if spec_method == "ngram":
        problems.append("the ngram drafter reads the full token history")
    sp = getattr(new_req, "sampling_params", None)
    if sp is not None:
        if getattr(sp, "frequency_penalty", 0.0) != 0.0:
            problems.append("frequency_penalty")
        if getattr(sp, "presence_penalty", 0.0) != 0.0:
            problems.append("presence_penalty")
        if getattr(sp, "repetition_penalty", 1.0) != 1.0:
            problems.append("repetition_penalty")
        if getattr(sp, "prompt_logprobs", None) is not None:
            problems.append("prompt_logprobs")
        if getattr(sp, "logits_processors", None):
            problems.append("logits_processors")
        if getattr(sp, "thinking_token_budget", None) is not None:
            problems.append("thinking_token_budget")
    if problems:
        raise PromptTailError(
            f"request {getattr(new_req, 'req_id', '?')} arrived with a "
            f"{tail!r} but reads early prompt positions: {', '.join(problems)}"
        )
