# SPDX-License-Identifier: Apache-2.0
"""Ship new requests' prompt token ids to the workers as one int32 array.

The scheduler output reaches every worker through the shared-memory RPC queue,
which pickles it. A prompt as a ``list[int]`` costs one Python object per
token at each end, and the worker then copies the list into its input batch
one element at a time. For a 150k-token prompt that is ~2.4 ms of pickling in
the engine core, ~4.8 ms of unpickling and ~4.2 ms of list-to-array copy in
the worker (Python 3.12, measured on CPU), all on the step that admits the
request, while every DP rank waits for that worker in lockstep. An int32
array pickles as its bytes and copies into the input batch as one memcpy.
"""

import dataclasses
import pickle
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput


class PromptTokenIds(Sequence[int]):
    """A read-only sequence of token ids backed by one int32 array.

    Reads like the ``list[int]`` it replaces (``len``, indexing, slicing,
    iteration, equality with a list), and numpy reads it through
    ``__array__``, so ``token_ids_cpu[row, :n] = ids`` is a single copy.
    """

    __slots__ = ("_ids",)

    def __init__(self, ids: np.ndarray):
        if ids.dtype != np.int32 or ids.ndim != 1:
            raise ValueError(f"expected a 1-D int32 array, got {ids.dtype}{ids.shape}")
        ids.flags.writeable = False
        self._ids = ids

    @classmethod
    def from_list(cls, token_ids: Sequence[int]) -> "PromptTokenIds":
        return cls(np.fromiter(token_ids, dtype=np.int32, count=len(token_ids)))

    def __len__(self) -> int:
        return int(self._ids.shape[0])

    def __getitem__(self, index):  # type: ignore[override]
        if isinstance(index, slice):
            return self._ids[index].tolist()
        return int(self._ids[index])

    def __iter__(self) -> Iterator[int]:
        return iter(self._ids.tolist())

    def __eq__(self, other: object) -> bool:
        if isinstance(other, PromptTokenIds):
            return np.array_equal(self._ids, other._ids)
        if isinstance(other, (list, tuple)):
            return len(other) == len(self) and self._ids.tolist() == list(other)
        return NotImplemented

    __hash__ = None  # type: ignore[assignment]  # mutable-sequence semantics, like list

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
        same = dtype is None or np.dtype(dtype) == self._ids.dtype
        if copy is False and not same:
            raise ValueError(f"cannot view int32 token ids as {np.dtype(dtype)}")
        out = self._ids if same else self._ids.astype(dtype)
        return out.copy() if copy and out is self._ids else out

    def __repr__(self) -> str:
        return f"PromptTokenIds(len={len(self)})"

    def __reduce_ex__(self, protocol):
        if protocol >= 5:  # in-band or out-of-band without an extra copy
            return (_rebuild, (pickle.PickleBuffer(self._ids),))
        return (_rebuild, (self._ids.tobytes(),))


def _rebuild(raw) -> PromptTokenIds:
    ids = np.frombuffer(raw, dtype=np.int32)
    # An out-of-band buffer may be a shared-memory ring chunk the writer reuses.
    return PromptTokenIds(ids if isinstance(raw, bytes) else ids.copy())


def compact_new_request_prompts(
    scheduler_output: "SchedulerOutput",
) -> "SchedulerOutput":
    """The scheduler output with new requests' prompts as ``PromptTokenIds``.

    Returns a shallow copy and leaves the engine's own output untouched: the
    engine core keeps it for ``update_from_output``.
    """
    new_reqs = scheduler_output.scheduled_new_reqs
    if not any(isinstance(r.prompt_token_ids, list) for r in new_reqs):
        return scheduler_output
    return dataclasses.replace(
        scheduler_output,
        scheduled_new_reqs=[
            dataclasses.replace(
                r, prompt_token_ids=PromptTokenIds.from_list(r.prompt_token_ids)
            )
            if isinstance(r.prompt_token_ids, list)
            else r
            for r in new_reqs
        ],
    )
