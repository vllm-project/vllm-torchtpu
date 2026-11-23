# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""A new request's prompt tokens as one int32 buffer on their way to the workers.

vLLM sends a newly scheduled request's prompt to the workers as a Python
list: the engine pickles it token by token, every worker unpickles it token
by token and copies it element by element into its token rows, all between
the scheduler's decision and the step that admits the request. That time
grows with the prompt, and a megakernel step waits for it.

On the megakernel backend the prompt is converted once to an int32 array
where vLLM preprocesses the request (its input thread), and the scheduler's
output carries it as :class:`PromptTokens`: a sequence that reads as the list
and pickles and copies as one buffer.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import Any, overload

import numpy as np

from vllm_torchtpu.megakernel import backend

_ARRAY = "_tpu_prompt_token_array"
# Tokens converted per NumPy call: the input thread yields the interpreter
# to the engine's step loop between calls.
_CHUNK = 1 << 14


class PromptTokens(Sequence[int]):
    """Prompt token ids over an int32 array, read as a list of ints."""

    __slots__ = ("_ids",)

    def __init__(self, ids: np.ndarray) -> None:
        self._ids = ids

    def __reduce__(self):
        return PromptTokens, (self._ids,)

    def __array__(self, dtype=None, copy=None):
        return self._ids if dtype is None else self._ids.astype(dtype, copy=False)

    def __len__(self) -> int:
        return len(self._ids)

    @overload
    def __getitem__(self, index: int) -> int: ...
    @overload
    def __getitem__(self, index: slice) -> list[int]: ...
    def __getitem__(self, index):
        if isinstance(index, slice):
            return self._ids[index].tolist()
        return int(self._ids[index])

    def __iter__(self):
        return iter(self._ids.tolist())

    def __eq__(self, other: object) -> bool:
        if isinstance(other, PromptTokens):
            return np.array_equal(self._ids, other._ids)
        if isinstance(other, list | tuple):
            return self._ids.tolist() == list(other)
        return NotImplemented

    __hash__ = None  # type: ignore[assignment]

    def __add__(self, other) -> list[int]:
        return self._ids.tolist() + list(other)

    def __radd__(self, other) -> list[int]:
        return list(other) + self._ids.tolist()

    def __repr__(self) -> str:
        return f"PromptTokens({len(self._ids)} tokens)"


def _array(ids: Sequence[int]) -> np.ndarray:
    array = np.empty(len(ids), dtype=np.int32)
    for start in range(0, len(ids), _CHUNK):
        array[start : start + _CHUNK] = ids[start : start + _CHUNK]
    return array


def attach(request: Any) -> None:
    """Convert ``request``'s prompt to the array :func:`tokens_of` sends."""
    ids = request.prompt_token_ids
    if ids is not None:
        setattr(request, _ARRAY, _array(ids))


def tokens_of(request: Any) -> PromptTokens | None:
    """``request``'s prompt as :class:`PromptTokens`. vLLM and the KV
    connectors drop and append prompt tokens in place, so the attached array
    serves while it holds the list up to its last token; otherwise the list
    is converted again."""
    ids = request.prompt_token_ids
    if ids is None:
        return None
    array = getattr(request, _ARRAY, None)
    count = len(ids)
    if (
        array is None
        or len(array) < count
        or (count and array[count - 1] != ids[count - 1])
    ):
        array = _array(ids)
        setattr(request, _ARRAY, array)
    return PromptTokens(array if len(array) == count else array[:count])


def install() -> None:
    """Engine patch: on the megakernel backend a newly scheduled request's
    prompt reaches the workers as :class:`PromptTokens`."""
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine.core import EngineCore

    schedule = Scheduler.schedule
    if getattr(schedule, "_tpu_prompt_tokens_patch", False):
        return
    preprocess = EngineCore.preprocess_add_request

    @functools.wraps(preprocess)
    def _preprocess(self, *args, **kwargs):
        result = preprocess(self, *args, **kwargs)
        if backend.role(self.vllm_config) is not None:
            attach(result[0])
        return result

    @functools.wraps(schedule)
    def _schedule(self, *args, **kwargs):
        output = schedule(self, *args, **kwargs)
        if output.scheduled_new_reqs and backend.role(self.vllm_config) is not None:
            for new in output.scheduled_new_reqs:
                request = self.requests.get(new.req_id)
                if request is not None and new.prompt_token_ids is not None:
                    new.prompt_token_ids = tokens_of(request)
        return output

    _schedule._tpu_prompt_tokens_patch = True  # type: ignore[attr-defined]
    EngineCore.preprocess_add_request = _preprocess
    Scheduler.schedule = _schedule
