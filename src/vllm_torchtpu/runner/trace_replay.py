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
"""Trace replay (``SamplingParams.trace_decode_token_ids``) for ``TPUModelRunner``.

With ``enable_trace_replay`` a request may carry a predetermined output
sequence. vLLM's frontend caps ``max_tokens`` at its length and turns off EOS
and stop strings; the runner then forces each sampled token to the trace token
by masking every other entry of the request's logits row (a
``chunk_processors.PlainChunkProcessor``). The trace token is forced whatever
an earlier mask left in its logit, as vLLM's Model Runner V2 overwrites the
sampled token (``vllm/v1/worker/gpu/sample/trace_replay.py``). In ``raw_*``
modes, logprobs still come from the unmasked logits that
``_sample_plain_chunk`` takes before its processors, so each step returns the
raw logprob of the forced token. In ``processed_*`` modes, trace forcing is
deferred from ``apply`` to ``override_top_tokens`` after sampling, so each step
returns the post-sampling processed logprob of the forced token.

The replay position is host state: a request samples output token
``num_computed_tokens + num_scheduled_tokens - num_prompt_tokens`` in a step.
Each chunk's forced IDs are built on the host and uploaded, so no step reads
the device. Speculative verify chunks are not supported:
``_validate_tpu_runner_features`` rejects ``enable_trace_replay`` with a
speculative config.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm_torchtpu.compilation.decorators import tpu_compile
from vllm_torchtpu.utils import synchronize_tensors

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput

    from vllm_torchtpu.runner.vllm_v1.worker.gpu_input_batch import CachedRequestState

NO_FORCED_TOKEN = -1


def chunk_forced_ids(
    req_ids: Sequence[str | None],
    output_positions: Sequence[int],
    traces: Mapping[str, np.ndarray],
    width: int,
) -> np.ndarray | None:
    """The forced token of each row of a chunk, padded to ``width``.

    ``output_positions[i]`` is the output index row ``i`` samples this step,
    or negative for a row that samples nothing (padding, partial prefill).
    Rows without a trace, or past its end, get ``NO_FORCED_TOKEN``. Returns
    None when no row is forced.
    """
    if len(req_ids) > width:
        raise ValueError(f"{len(req_ids)} chunk rows exceed the width {width}.")
    forced = np.full(width, NO_FORCED_TOKEN, dtype=np.int32)
    any_forced = False
    for row, (req_id, pos) in enumerate(zip(req_ids, output_positions, strict=True)):
        trace = None if req_id is None else traces.get(req_id)
        if trace is not None and 0 <= pos < trace.shape[0]:
            forced[row] = trace[pos]
            any_forced = True
    return forced if any_forced else None


@tpu_compile
def force_trace_rows(logits: torch.Tensor, forced_ids: torch.Tensor) -> torch.Tensor:
    """Mask each row with ``forced_ids >= 0`` to one-hot ``0.0`` at that ID.

    Only the first ``logits.shape[0]`` entries of ``forced_ids`` are used. A
    forced row is rewritten even if its forced logit is already ``-inf``
    (masked by the grammar, ``min_tokens`` or an earlier processor): the trace
    always wins, as it does in ``override_top_tokens``.
    """
    forced_ids = forced_ids[: logits.shape[0]]
    is_forced = (forced_ids >= 0).unsqueeze(-1)
    safe_ids = forced_ids.clamp(min=0, max=logits.shape[-1] - 1).to(torch.int64)
    safe_ids = safe_ids.unsqueeze(-1)
    kept = logits.gather(-1, safe_ids)
    masked = torch.where(is_forced, float("-inf"), logits)
    forced_val = torch.where(is_forced, torch.zeros_like(kept), kept)
    return masked.scatter(-1, safe_ids, forced_val)


@tpu_compile
def override_top_tokens(
    token_ids: torch.Tensor, forced_ids: torch.Tensor
) -> torch.Tensor:
    """Replace ``[rows, 1]`` greedy token IDs where ``forced_ids >= 0``."""
    forced = forced_ids[: token_ids.shape[0]].unsqueeze(-1)
    return torch.where(forced >= 0, forced.to(token_ids.dtype), token_ids)


class TraceReplayTracker:
    """Request-ID-keyed traces and the per-chunk forcing handles."""

    def __init__(
        self,
        max_num_reqs: int,
        device: torch.device,
        upload: Callable[[str, torch.Tensor], torch.Tensor],
    ) -> None:
        """``upload(key, host)`` copies a chunk's forced IDs to the device."""
        self._max_num_reqs = max_num_reqs
        self._device = device
        self._upload = upload
        self._traces: dict[str, np.ndarray] = {}

    def __bool__(self) -> bool:
        return bool(self._traces)

    def active_in(self, req_ids: Iterable[str]) -> bool:
        return bool(self._traces) and any(r in self._traces for r in req_ids)

    def update_states(self, scheduler_output: SchedulerOutput) -> None:
        """Drops finished requests and registers new ones. A trace outlives
        preemption: the replay position is recomputed from the request's
        token counts when it resumes. A request re-sent without a trace drops
        the one its ID had."""
        for req_id in scheduler_output.finished_req_ids:
            self._traces.pop(req_id, None)
        for new_req in scheduler_output.scheduled_new_reqs:
            params = new_req.sampling_params
            trace = None if params is None else params.trace_decode_token_ids
            if trace:
                self._traces[new_req.req_id] = np.asarray(trace, dtype=np.int32)
            else:
                self._traces.pop(new_req.req_id, None)

    def plain_chunk(
        self,
        batch_req_ids: Sequence[str | None],
        start_idx: int,
        end_idx: int,
        requests: Mapping[str, CachedRequestState],
        num_scheduled_tokens: Mapping[str, int],
        discard_req_ids: AbstractSet[str],
    ) -> TraceReplayPlainChunk | None:
        if not self._traces:
            return None
        rows = list(batch_req_ids[start_idx:end_idx])
        positions = []
        for req_id in rows:
            if (
                req_id is None
                or req_id in discard_req_ids
                or req_id not in self._traces
            ):
                positions.append(-1)
                continue
            state = requests[req_id]
            positions.append(
                state.num_computed_tokens
                + num_scheduled_tokens[req_id]
                - state.num_prompt_tokens
            )
        forced = chunk_forced_ids(rows, positions, self._traces, self._max_num_reqs)
        if forced is None:
            return None
        return TraceReplayPlainChunk(
            self._upload(
                f"trace_replay_forced_ids_{start_idx}", torch.from_numpy(forced)
            )
        )

    def precompile(
        self,
        num_reqs_paddings: Sequence[int],
        dummy_logits_fn: Callable[[int], torch.Tensor],
        precompile_top_tokens: bool,
    ) -> None:
        forced = torch.zeros(self._max_num_reqs, dtype=torch.int32).to(self._device)
        for num_reqs in num_reqs_paddings:
            masked = force_trace_rows(dummy_logits_fn(num_reqs), forced)
            to_sync = [masked]
            if precompile_top_tokens:
                tokens = torch.zeros((num_reqs, 1), dtype=torch.int64).to(self._device)
                to_sync.append(override_top_tokens(tokens, forced))
            synchronize_tensors(to_sync)


@dataclass(frozen=True)
class TraceReplayPlainChunk:
    """``PlainChunkProcessor`` handle for one non-verify batch chunk."""

    forced_ids: torch.Tensor

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        return force_trace_rows(logits, self.forced_ids)

    def override_top_tokens(self, token_ids: torch.Tensor) -> torch.Tensor:
        return override_top_tokens(token_ids, self.forced_ids)

    def on_sampled(self, token_ids: torch.Tensor) -> None:
        del token_ids
