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
"""``min_tokens`` for the TPU sampler.

Since vLLM 0.29 (#54218) the scheduler no longer holds back a stop below
``min_tokens``; ``MinTokensLogitsProcessor`` masks the request's stop tokens
in the sampler instead. The TPU runner samples on its own and never runs
logits processors, so it sets the stop-token logits to -inf itself, on device,
before a token is picked.

The runner keeps its own record by request id (``MinTokensTracker``) rather
than reading that processor's state, which is keyed by batch index and goes
stale within a step: the TPU runner reorders the batch after the state is
refreshed, and under async scheduling with drafts the output lists still hold
the previous step's optimistic placeholders when the state is refreshed. Batch
indices are looked up when the mask is built, after the reorder, and output
counts are taken once those placeholders are settled.

A row is masked while ``num_output_tokens + ahead < min_tokens``, where
``ahead`` is the row's position past the request's current output: 0 for a
plain step, ``j`` for draft position ``j`` of a verify chunk, and the draft
length for its bonus row. Masking by position never lets a stop through
before ``min_tokens``. vLLM's GPU sampler masks the bonus row whenever the
request is below ``min_tokens``, whatever its position, so there it can hold
back a stop the request is already allowed to emit, and return extra tokens.
As in vLLM, a structured-output row whose logits are all -inf after masking
gets its stop tokens back.

Stop-token ids go to the device as ``[rows, STOP_IDS_WIDTH]`` tables, the only
width compiled: a request with more stop ids is masked in several passes of
that width. A masked row repeats its first id to fill the table (so every slot
it writes is a stop), an unmasked row is all -1.
"""

from __future__ import annotations

import functools
import operator
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm_torchtpu.compilation.decorators import tpu_compile
from vllm_torchtpu.compilation.helper_cache import helper_compile
from vllm_torchtpu.layers.core.attention_metadata import stage_h2d_upload

if TYPE_CHECKING:
    from vllm import SamplingParams

STOP_IDS_WIDTH = 8


@dataclass(frozen=True)
class MinTokensRequest:
    min_tokens: int
    stop_ids: tuple[int, ...]  # sorted
    structured: bool


# persistent-batch index -> (min_tokens, number of output tokens, stop token
# ids, uses structured output), for the requests still below min_tokens.
MinTokensState = dict[int, tuple[int, int, tuple[int, ...], bool]]


class MinTokensTracker:
    """The requests that asked for min_tokens and may still be below it, by
    request id."""

    def __init__(self) -> None:
        self.requests: dict[str, MinTokensRequest] = {}

    def __bool__(self) -> bool:
        return bool(self.requests)

    def add(self, req_id: str, params: SamplingParams | None) -> None:
        # A streaming-input continuation reuses its request id with new params.
        self.requests.pop(req_id, None)
        if params is None or not params.min_tokens or not params.all_stop_token_ids:
            return
        self.requests[req_id] = MinTokensRequest(
            params.min_tokens,
            tuple(sorted(params.all_stop_token_ids)),
            params.structured_outputs is not None,
        )

    def discard(self, req_ids: Iterable[str]) -> None:
        for req_id in req_ids:
            self.requests.pop(req_id, None)

    def any_in(self, req_id_to_index: Mapping[str, int]) -> bool:
        """Whether a tracked request is in the batch. Requests that reached
        min_tokens since the last ``batch_state`` still count."""
        return any(req_id in req_id_to_index for req_id in self.requests)

    def batch_state(
        self,
        req_id_to_index: Mapping[str, int],
        num_output_tokens: Callable[[str], int | None],
    ) -> MinTokensState:
        """The batch rows still below min_tokens. ``num_output_tokens`` must
        count settled tokens for the requests in the batch (None for a request
        that is gone); in-batch requests at or past min_tokens are dropped.
        Requests still in the runner but outside the batch are kept as they
        are: they can still hold unsettled placeholders. A preempted request
        leaves the runner's requests, so ``num_output_tokens`` returns None and
        this drops it; when it resumes, ``add`` registers it again and its
        rebuilt output counts toward min_tokens."""
        state: MinTokensState = {}
        for req_id, req in list(self.requests.items()):
            num_output = num_output_tokens(req_id)
            index = req_id_to_index.get(req_id)
            if num_output is None or (
                index is not None and num_output >= req.min_tokens
            ):
                del self.requests[req_id]
            elif index is not None:
                state[index] = (
                    req.min_tokens,
                    num_output,
                    req.stop_ids,
                    req.structured,
                )
        return state


# batch index -> (first logits row, ahead of that row, number of rows), for the
# batch indices in a MinTokensState only: a request's rows in one logits tensor
# are consecutive and one position apart.
StateRows = dict[int, tuple[int, int, int]]


def build_stop_table(
    state: MinTokensState,
    rows: StateRows,
    num_rows: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Host-side mask inputs for one logits tensor of ``num_rows`` rows, from
    the rows of the tracked requests (``plain_rows`` / ``verify_rows`` /
    ``verify_logits_rows``). Returns ``(stop_ids [num_rows, k *
    STOP_IDS_WIDTH] int32, restore [num_rows] bool)``, or None when no row
    needs masking.
    """
    # (stop ids, structured) -> ([first rows], [row counts]); requests usually
    # share their stop ids, so each group is written with one indexed store.
    groups: dict[tuple[tuple[int, ...], bool], tuple[list[int], list[int]]] = {}
    for batch_index, (first, ahead, count) in rows.items():
        min_toks, num_output, stop_ids, structured = state[batch_index]
        # Rows first .. first + n - 1 are still below min_tokens.
        n = min(count, min_toks - num_output - ahead)
        if n > 0:
            starts, lengths = groups.setdefault((stop_ids, structured), ([], []))
            starts.append(first)
            lengths.append(n)
    if not groups:
        return None
    longest = max(len(ids) for ids, _ in groups)
    width = -(-longest // STOP_IDS_WIDTH) * STOP_IDS_WIDTH
    stop_ids = np.full((num_rows, width), -1, dtype=np.int32)
    restore = np.zeros((num_rows,), dtype=np.bool_)
    for (ids, structured), (starts, lengths) in groups.items():
        lens = np.asarray(lengths)
        # The rows of every run: arange over the total, shifted per run.
        shift = np.repeat(np.asarray(starts) - (np.cumsum(lens) - lens), lens)
        index = np.arange(int(lens.sum())) + shift
        padded = np.full((width,), ids[0], dtype=np.int32)
        padded[: len(ids)] = ids
        stop_ids[index] = padded
        restore[index] = structured
    return stop_ids, restore


def _in_chunk(state: MinTokensState, start: int, end: int) -> list[int]:
    return [i for i in state if start <= i < end]


def plain_rows(state: MinTokensState, start: int, end: int) -> StateRows:
    """Rows of a chunk with one logits row per request."""
    return {i: (i - start, 0, 1) for i in _in_chunk(state, start, end)}


def verify_rows(
    state: MinTokensState, start: int, draft_lengths: Sequence[int]
) -> tuple[StateRows, StateRows]:
    """(target rows, bonus rows) of a verify chunk: request ``start + k`` owns
    ``draft_lengths[k]`` consecutive target rows and bonus row ``k``."""
    offsets = np.cumsum([0, *draft_lengths])
    target: StateRows = {}
    bonus: StateRows = {}
    for i in _in_chunk(state, start, start + len(draft_lengths)):
        k = i - start
        n = int(draft_lengths[k])
        target[i] = (int(offsets[k]), 0, n)
        bonus[i] = (k, n, 1)
    return target, bonus


def verify_logits_rows(
    state: MinTokensState, start: int, draft_lengths: Sequence[int]
) -> StateRows:
    """Rows of a verify chunk's logits, before the target / bonus gathers:
    request ``start + k`` owns ``draft_lengths[k] + 1`` consecutive rows, its
    draft positions then its bonus."""
    offsets = np.cumsum([0, *(int(n) + 1 for n in draft_lengths)])
    return {
        i: (int(offsets[i - start]), 0, int(draft_lengths[i - start]) + 1)
        for i in _in_chunk(state, start, start + len(draft_lengths))
    }


def extract_shared_stop_set(
    stop_ids: np.ndarray,
    restore: np.ndarray,
    vocab_size: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return ``(active_rows [rows] bool, shared_stop_ids [STOP_IDS_WIDTH]
    int32)`` when every masked row shares one valid width-8 stop-id set with no
    structured-output restore; otherwise return None to use ``apply_stop_table``.
    """
    if (
        stop_ids.ndim != 2
        or stop_ids.shape[1] != STOP_IDS_WIDTH
        or stop_ids.dtype != np.int32
        or restore.ndim != 1
        or restore.shape[0] != stop_ids.shape[0]
        or restore.any()
    ):
        return None
    inactive = (stop_ids == -1).all(axis=1)
    active = ~inactive
    if not active.any():
        return None
    active_rows = stop_ids[active]
    if (active_rows < 0).any() or (active_rows >= vocab_size).any():
        return None
    shared = active_rows[0]
    if not (active_rows == shared).all():
        return None
    return (
        np.ascontiguousarray(active, dtype=np.bool_),
        np.ascontiguousarray(shared, dtype=np.int32),
    )


def apply_stop_table(
    runner: Any, logits: torch.Tensor, stop_ids: np.ndarray, restore: np.ndarray
) -> torch.Tensor:
    """Masks ``logits`` with a ``build_stop_table`` result; the tables reach
    ``runner``'s device through ``stage_h2d_upload``."""
    masked = logits
    for start in range(0, stop_ids.shape[1], STOP_IDS_WIDTH):
        chunk = np.ascontiguousarray(stop_ids[:, start : start + STOP_IDS_WIDTH])
        masked = mask_stop_tokens(
            masked, stage_h2d_upload(runner, torch.from_numpy(chunk))
        )
    if restore.any():
        masked = restore_all_masked_rows(
            logits, masked, stage_h2d_upload(runner, torch.from_numpy(restore))
        )
    return masked


def prepare_verify_stop_mask(
    runner: Any,
    logits: torch.Tensor,
    rows: StateRows,
    min_toks: MinTokensState,
    *,
    use_shared_where: bool,
) -> tuple[torch.Tensor, tuple[np.ndarray, np.ndarray] | None]:
    """Prepare ``min_tokens`` masking before greedy/random spec verification.

    When ``use_shared_where`` is true and ``extract_shared_stop_set`` succeeds,
    defers masking to ``verify_shared_stop_argmax_masked`` without scattering into
    ``logits``. Otherwise applies ``apply_stop_table`` upfront and returns
    ``(masked_logits, None)``.
    """
    if not rows:
        return logits, None
    table = build_stop_table(min_toks, rows, logits.shape[0])
    if table is None:
        return logits, None
    if use_shared_where:
        shared = extract_shared_stop_set(*table, logits.shape[-1])
        if shared is not None:
            return logits, shared
    return apply_stop_table(runner, logits, *table), None


def verify_shared_stop_argmax_masked(
    runner: Any,
    logits: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
    shared_stop_mask: tuple[np.ndarray, np.ndarray],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stage host shared-stop mask arrays and run the fused masked argmax helper."""
    active_np, shared_ids_np = shared_stop_mask
    active_dev = stage_h2d_upload(runner, torch.from_numpy(active_np))
    shared_ids_dev = stage_h2d_upload(runner, torch.from_numpy(shared_ids_np))
    return spec_bonus_and_target_argmax_masked(
        logits,
        bonus_logits_indices,
        target_logits_indices,
        active_dev,
        shared_ids_dev,
    )


def warmup_shared_stop_argmax_masked(
    runner: Any,
    dummy_logits: torch.Tensor,
    draft_token_ids: torch.Tensor,
    draft_lengths: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    warm_accept_u: torch.Tensor,
) -> torch.Tensor:
    """Precompile the shared-stop masked argmax verify prelude and sampler."""
    warm_active = torch.zeros(dummy_logits.shape[0], dtype=torch.bool).to(runner.device)
    warm_stop_ids = torch.zeros(STOP_IDS_WIDTH, dtype=torch.int32).to(runner.device)
    bonus_token_ids_m, target_argmax_m = spec_bonus_and_target_argmax_masked(
        dummy_logits,
        bonus_logits_indices,
        target_logits_indices,
        warm_active,
        warm_stop_ids,
    )
    return runner.rejection_sampler(
        draft_token_ids=draft_token_ids,
        num_draft_tokens=draft_lengths,
        target_logits=None,
        bonus_token_ids=bonus_token_ids_m,
        segment_ids=segment_ids,
        group_indices=group_indices,
        max_draft_tokens=max_draft_tokens,
        accept_u=(warm_accept_u if runner.rejection_sampler.synthetic_mode else None),
        target_argmax=target_argmax_m,
    )


@helper_compile("spec_bonus_and_target_argmax_masked")
def spec_bonus_and_target_argmax_masked(
    logits: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
    active_rows: torch.Tensor,
    shared_stop_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused shared-stop-set ``min_tokens`` mask + argmax + 1D row gathers.

    Builds a 1D ``[vocab]`` boolean mask from ``STOP_IDS_WIDTH`` scalar
    comparisons instead of scattering into a flattened ``[rows * vocab]`` copy.
    """
    vocab_ids = torch.arange(
        logits.shape[-1], dtype=shared_stop_ids.dtype, device=logits.device
    )
    stop_vocab = functools.reduce(
        operator.or_,
        (vocab_ids == shared_stop_ids[i] for i in range(STOP_IDS_WIDTH)),
    )
    neg_inf = torch.tensor(float("-inf"), dtype=logits.dtype, device=logits.device)
    masked = torch.where(active_rows[:, None] & stop_vocab[None, :], neg_inf, logits)
    row_tokens = torch.argmax(masked, dim=-1)
    bonus_token_ids = torch.index_select(row_tokens, 0, bonus_logits_indices)
    target_argmax = torch.index_select(row_tokens, 0, target_logits_indices)
    return bonus_token_ids, target_argmax


@tpu_compile
def mask_stop_tokens(logits: torch.Tensor, stop_ids: torch.Tensor) -> torch.Tensor:
    return _mask_stop_tokens(logits, stop_ids)


def _mask_stop_tokens(logits: torch.Tensor, stop_ids: torch.Tensor) -> torch.Tensor:
    """Sets ``logits[r, stop_ids[r]]`` to -inf. A row of -1 writes its own
    column-0 logit back to column 0; a masked row has no -1 slot, so the
    scatter never writes two different values to one place."""
    index = stop_ids.clamp(min=0).long()
    values = torch.where(
        stop_ids >= 0,
        torch.full(
            index.shape, float("-inf"), dtype=logits.dtype, device=logits.device
        ),
        logits.gather(1, index),
    )
    return logits.scatter(1, index, values)


@tpu_compile
def restore_all_masked_rows(
    logits: torch.Tensor, masked: torch.Tensor, restore: torch.Tensor
) -> torch.Tensor:
    return _restore_all_masked_rows(logits, masked, restore)


def _restore_all_masked_rows(
    logits: torch.Tensor, masked: torch.Tensor, restore: torch.Tensor
) -> torch.Tensor:
    """Rows with ``restore`` that are all -inf after masking go back to
    ``logits``; masking changed only their stop-token logits."""
    restore_row = restore & torch.isneginf(masked).all(dim=-1)
    return torch.where(restore_row[:, None], logits, masked)
