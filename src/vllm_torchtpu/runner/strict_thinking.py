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
"""Strict thinking for the TPU sampler.

While a request reasons (its prompt ends with the reasoning-start token and
no reasoning-end token has been sampled yet), the end token is the only
special token it may sample, and not as its first output token, so the
reasoning block is never empty. Upstream vLLM implements this for Ergo as a
Model Runner V2 logits processor; the TPU runner applies no logits processors,
so the rows to mask go through the ``min_tokens`` stop-token mask
(``runner/min_tokens.py``) instead.

Under async scheduling the previous step's token can still be a placeholder
when the mask is built. A request whose unsettled token closed the block is
then masked for one more step: its first content token cannot be a special
token. Rows are never left unmasked while the block is open.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from vllm_torchtpu.runner.min_tokens import MinTokensState


@dataclass
class _Reasoning:
    # Uses structured output: a row the grammar and this mask empty together
    # gets its logits back (`min_tokens.restore_all_masked_rows`).
    structured: bool
    # Output tokens already checked for the end token.
    scanned: int = 0


@dataclass
class StrictThinkingTracker:
    """The requests whose reasoning block may still be open, by request id."""

    start_id: int
    end_id: int
    # Special ids masked while reasoning, sorted; excludes the end id.
    excluded_ids: tuple[int, ...]
    requests: dict[str, _Reasoning] = field(default_factory=dict)

    @classmethod
    def from_tokenizer(cls, tokenizer, start: str, end: str) -> StrictThinkingTracker:
        start_id, end_id = (tokenizer.convert_tokens_to_ids(t) for t in (start, end))
        special = set(tokenizer.all_special_ids)
        added = getattr(tokenizer, "added_tokens_decoder", None) or {}
        special |= {i for i, token in added.items() if token.special}
        unk = getattr(tokenizer, "unk_token_id", None)
        if not {start_id, end_id} <= special or unk in (start_id, end_id):
            raise ValueError(
                f"strict thinking: {start!r} and {end!r} must be special tokens"
            )
        return cls(start_id, end_id, tuple(sorted(special - {end_id})))

    def __bool__(self) -> bool:
        return bool(self.requests)

    def add(
        self,
        req_id: str,
        prompt_token_ids: Sequence[int] | None,
        structured: bool = False,
    ) -> None:
        self.requests.pop(req_id, None)
        if prompt_token_ids and prompt_token_ids[-1] == self.start_id:
            self.requests[req_id] = _Reasoning(structured)

    def discard(self, req_ids: Iterable[str]) -> None:
        for req_id in req_ids:
            self.requests.pop(req_id, None)

    def any_in(self, req_id_to_index: Mapping[str, int]) -> bool:
        return any(req_id in req_id_to_index for req_id in self.requests)

    def batch_state(
        self,
        req_id_to_index: Mapping[str, int],
        output_token_ids: Callable[[str], Sequence[int] | None],
        num_unsettled: Mapping[str, int],
    ) -> MinTokensState:
        """The batch rows that still reason, in ``min_tokens`` form: each masks
        ``excluded_ids`` this step, plus the end id while its output is
        empty. ``output_token_ids`` gives a request's outputs, None for a
        request the runner dropped, which stays tracked until it finishes or
        resumes; the last ``num_unsettled[req_id]`` of them are async
        placeholders, checked once settled."""
        state: MinTokensState = {}
        for req_id, reasoning in list(self.requests.items()):
            index = req_id_to_index.get(req_id)
            outputs = output_token_ids(req_id)
            if index is None or outputs is None:
                continue
            settled = len(outputs) - num_unsettled.get(req_id, 0)
            if self.end_id in outputs[reasoning.scanned : settled]:
                del self.requests[req_id]
                continue
            reasoning.scanned = max(reasoning.scanned, settled)
            stop_ids = (
                self.excluded_ids
                if outputs
                else tuple(sorted((*self.excluded_ids, self.end_id)))
            )
            num_output = len(outputs)
            state[index] = (num_output + 1, num_output, stop_ids, reasoning.structured)
        return state


def merge_states(base: MinTokensState, extra: MinTokensState) -> MinTokensState:
    """Rows of both ``min_tokens`` states, for one plain step. A row in both
    masks the union of their ids while either masks it."""
    merged = dict(base)
    for index, (min_toks, num_output, stop_ids, structured) in extra.items():
        if index in merged:
            base_min, base_output, base_ids, base_structured = merged[index]
            assert base_output == num_output
            merged[index] = (
                max(base_min, min_toks),
                num_output,
                tuple(sorted({*base_ids, *stop_ids})),
                base_structured or structured,
            )
        else:
            merged[index] = (min_toks, num_output, stop_ids, structured)
    return merged
