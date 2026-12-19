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
"""The current step's batch, as the TPU step code reads it.

The TPU step code (``TPUModelRunner._prepare_inputs``, ``sample_tokens`` and
their helpers) was written against Model Runner V1's ``InputBatch``: a dense
batch whose row ``i`` is the request at batch position ``i``, plus one
``CachedRequestState`` per request. Model Runner V2 has neither. It keeps
requests in fixed rows (``TPURequestState``) and decides the batch order every
step.

``BatchView`` and ``RequestRecord`` let that step code run on V2 state without
changes. ``BatchView`` exposes the ``InputBatch`` fields the step code reads,
each one resolved through the index mapping of the current step. It owns no
per-request data. Fields move off this view as the step code is ported to V2's
own per-step ``InputBatch``.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from vllm import SamplingParams
from vllm.v1.outputs import LogprobsTensors
from vllm.v1.worker.gpu.sample.states import NO_LOGPROBS

from vllm_torchtpu.runner.v2.block_tables import TPUBlockTables
from vllm_torchtpu.runner.v2.request_state import TPURequestState
from vllm_torchtpu.runner.v2.row_view import BatchRows, RowView
from vllm_torchtpu.runner.v2.sampling_state import TPUSamplingState


@dataclass
class RequestRecord:
    """What the TPU step code keeps per request beside the V2 request state.

    ``output_token_ids`` is the step code's own copy of the generated tokens.
    Under async scheduling it holds placeholders for tokens that are sampled
    but not yet copied to the host.
    """

    req_id: str
    prompt_token_ids: list[int] | None
    sampling_params: SamplingParams | None
    num_prompt_tokens: int
    num_computed_tokens: int
    output_token_ids: list[int] = field(default_factory=list)
    # Read by the speculative-decoding step code; always 0 here.
    prev_num_draft_len: int = 0
    # Prompt logprobs gathered so far, while the prompt spans several steps.
    in_progress_prompt_logprobs_cpu: LogprobsTensors | None = None

    @property
    def num_tokens(self) -> int:
        return self.num_prompt_tokens + len(self.output_token_ids)


class BatchView:
    """V1 ``InputBatch`` fields over V2 fixed-row state, for one step.

    ``bind`` sets the requests of the step and their order. Every array field
    is then indexed by batch position: ``view.num_computed_tokens_cpu[i]`` is
    the value for ``view.req_ids[i]``.
    """

    def __init__(
        self,
        req_states: TPURequestState,
        sampling: TPUSamplingState,
        block_tables: TPUBlockTables,
        batch_rows: BatchRows,
        requests: dict[str, RequestRecord],
    ) -> None:
        self._sampling = sampling
        self._batch_rows = batch_rows
        self._requests = requests

        self.req_ids: list[str] = []
        self.req_id_to_index: dict[str, int] = {}
        self.block_table = block_tables
        # No per-request generators: TPU rejects per-request seeds.
        self.generators: dict[int, torch.Generator] = {}

        self.num_computed_tokens_cpu = RowView(
            req_states.num_computed_tokens_np, batch_rows
        )
        self.num_prompt_tokens = RowView(req_states.prompt_len.np, batch_rows)
        self.num_tokens_no_spec = RowView(req_states.total_len_np, batch_rows)
        self.token_ids_cpu = RowView(req_states.all_token_ids_np, batch_rows)
        # `gpu` is V2's name for the tensor; here it is host memory.
        self._token_ids_flat = req_states.all_token_ids.gpu.flatten()
        self._max_model_len = req_states.all_token_ids_np.shape[1]
        self.repetition_penalties_cpu = RowView(sampling.repetition_penalty, batch_rows)
        # Values derived from the batch order, kept until it changes.
        self._step_values: dict[str, Any] = {}

    def bind(self, req_ids: list[str], rows: np.ndarray) -> None:
        """Set the step's requests: ``req_ids[i]`` lives in row ``rows[i]``."""
        self.req_ids = req_ids
        self.req_id_to_index = {req_id: i for i, req_id in enumerate(req_ids)}
        self._batch_rows.bind(rows)
        self._step_values.clear()

    def swap_states(self, i1: int, i2: int) -> None:
        """Swap two batch positions. No per-request data moves."""
        req_ids = self.req_ids
        req_ids[i1], req_ids[i2] = req_ids[i2], req_ids[i1]
        self.req_id_to_index[req_ids[i1]] = i1
        self.req_id_to_index[req_ids[i2]] = i2
        self._batch_rows.swap(i1, i2)
        self._step_values.clear()

    def gather_token_ids(
        self, req_indices: np.ndarray, positions_np: np.ndarray, out: torch.Tensor
    ) -> None:
        """Copy each scheduled token's id into ``out``.

        Token ``k`` is at position ``positions_np[k]`` of the request at batch
        position ``req_indices[k]``.
        """
        token_indices = positions_np + self.rows[req_indices] * self._max_model_len
        torch.index_select(
            self._token_ids_flat, 0, torch.from_numpy(token_indices), out=out
        )

    @property
    def num_reqs(self) -> int:
        return len(self.req_ids)

    @property
    def rows(self) -> np.ndarray:
        """The request row of each batch position."""
        return self._batch_rows.rows

    def _step_value(self, name: str, compute: Callable[[], Any]) -> Any:
        """``compute()``, evaluated once per batch order.

        The step code reads most fields below several times per step.
        """
        values = self._step_values
        if name not in values:
            values[name] = compute()
        return values[name]

    # Sampling parameters, in batch order.

    @property
    def temperature_cpu_tensor(self) -> torch.Tensor:
        states = self._sampling.sampling_states
        return self._step_value(
            "temperature", lambda: torch.from_numpy(states.temperature.np[self.rows])
        )

    @property
    def top_p_cpu_tensor(self) -> torch.Tensor:
        states = self._sampling.sampling_states
        return self._step_value(
            "top_p", lambda: torch.from_numpy(states.top_p.np[self.rows])
        )

    @property
    def top_k_cpu_tensor(self) -> torch.Tensor:
        states = self._sampling.sampling_states
        return self._step_value(
            "top_k", lambda: torch.from_numpy(states.top_k.np[self.rows])
        )

    @property
    def all_greedy(self) -> bool:
        return self._step_value(
            "all_greedy", lambda: not self.temperature_cpu_tensor.any().item()
        )

    @property
    def no_top_p(self) -> bool:
        return self._step_value(
            "no_top_p", lambda: bool((self.top_p_cpu_tensor >= 1).all())
        )

    @property
    def no_top_k(self) -> bool:
        vocab_size = self._sampling.sampling_states.vocab_size
        return self._step_value(
            "no_top_k", lambda: bool((self.top_k_cpu_tensor == vocab_size).all())
        )

    def _compute_num_logprobs(self) -> dict[str, int]:
        counts = self._sampling.sampling_states.num_logprobs[self.rows]
        return {
            self.req_ids[i]: int(counts[i])
            for i in np.flatnonzero(counts != NO_LOGPROBS)
        }

    @property
    def num_logprobs(self) -> dict[str, int]:
        """Request id -> number of logprobs, for requests that ask for them."""
        return self._step_value("num_logprobs", self._compute_num_logprobs)

    @property
    def max_num_logprobs(self) -> int | None:
        num_logprobs = self.num_logprobs
        return max(num_logprobs.values()) if num_logprobs else None

    def _compute_logprob_token_ids(self) -> dict[str, list[int]]:
        by_row = self._sampling.logprob_token_ids
        if not by_row:
            return {}
        return {
            req_id: by_row[row]
            for req_id, row in zip(self.req_ids, self.rows.tolist())
            if row in by_row
        }

    @property
    def logprob_token_ids(self) -> dict[str, list[int]]:
        """Request id -> token ids to return logprobs for."""
        return self._step_value("logprob_token_ids", self._compute_logprob_token_ids)

    def _compute_repetition_penalties_reqs(self) -> set[str]:
        penalized = self._sampling.repetition_penalty[self.rows] != 1.0
        return {self.req_ids[i] for i in np.flatnonzero(penalized)}

    @property
    def repetition_penalties_reqs(self) -> set[str]:
        """Ids of the requests with a repetition penalty other than 1."""
        return self._step_value(
            "repetition_penalties_reqs", self._compute_repetition_penalties_reqs
        )

    @property
    def req_output_token_ids(self) -> list[list[int]]:
        return [self._requests[req_id].output_token_ids for req_id in self.req_ids]
