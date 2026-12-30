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
"""Shared buffer store and protocol for probabilistic draft distributions q."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np
import torch

from vllm_torchtpu.compilation.decorators import tpu_compile
from vllm_torchtpu.layers.adapter.custom_ops.draft_probs_update_op import (
    write_draft_probs_rows,
)
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import SparseDraftProbs
from vllm_torchtpu.layers.core.attention_metadata import stage_h2d_upload
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.spec_decode.utils import DraftChunkInputs

logger = init_logger(__name__)


@tpu_compile
def _gather_draft_probs(
    buffer: torch.Tensor,
    request_rows: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
) -> torch.Tensor:
    # Each draft token's q: its request's buffer row, at its step. The
    # buffer and the table have fixed shapes, so this compiles once per
    # verify length.
    return buffer[request_rows[segment_ids], group_indices]


class DraftProbsStore:
    """Fixed-row buffer store carrying one step's draft distributions q from
    `propose` to the next verify.

    Each entry in `specs` is `(row_shape, dtype)` for one buffer of shape
    `[runner.max_num_reqs + max_rows, num_steps, *row_shape]` (one row per
    request in a step, plus `max_rows` for the last chunk's padding rows).
    Single-buffer proposers (dense `[vocab]`) and multi-buffer proposers
    (e.g. sparse `(candidate_ids, q)`) share the same row table and gather
    path.
    """

    def __init__(
        self,
        runner,
        num_steps: int,
        max_rows: int,
        specs: tuple[tuple[tuple[int, ...], torch.dtype], ...],
    ) -> None:
        self.runner = runner
        self.num_steps = num_steps
        self.max_rows = max_rows
        self.specs = specs
        self._buffers: tuple[torch.Tensor, ...] | None = None
        # The latest propose's q, by request id, for the next verify; a
        # request without a row verifies one-hot, which stays exact.
        self.request_rows: dict[str, int] = {}
        # The buffer row the next chunk's q starts at: the requests the
        # step's earlier chunks drafted.
        self.next_row = 0

    @property
    def buffer_rows(self) -> int:
        return self.runner.max_num_reqs + self.max_rows

    def buffers(self) -> tuple[torch.Tensor, ...]:
        """The backing buffers `[max_num_reqs + max_rows, num_steps, *shape]`.

        Zeroed, so the rows a verify reads as padding hold finite values.
        """
        if self._buffers is None:
            num_rows = self.buffer_rows
            self._buffers = tuple(
                torch.zeros(
                    (num_rows, self.num_steps, *row_shape),
                    dtype=dtype,
                    device=self.runner.device,
                )
                for row_shape, dtype in self.specs
            )
        return self._buffers

    def reset(self) -> None:
        """Clear the previous step's row mapping before drafting a new one."""
        self.request_rows = {}
        self.next_row = 0

    def write(self, start: int, tensors: tuple[torch.Tensor, ...]) -> None:
        """Write one chunk's payload tensors to the buffers from row `start`."""
        buffers = self.buffers()
        if len(tensors) != len(buffers):
            raise ValueError(
                f"Expected {len(buffers)} draft-probs tensors, got {len(tensors)}."
            )
        start_host = torch.tensor([start], dtype=torch.int32)
        start_dev = stage_h2d_upload(self.runner, start_host)
        for buffer, tensor in zip(buffers, tensors):
            write_draft_probs_rows(buffer, tensor, start_dev)

    def record(
        self,
        chunk: DraftChunkInputs,
        req_ids: Sequence[str],
        tensors: tuple[torch.Tensor, ...],
        *,
        label: str,
    ) -> None:
        """Write one chunk's payload and record its requests' buffer rows."""
        buffers = self.buffers()
        if len(tensors) != len(buffers):
            raise ValueError(
                f"Expected {len(buffers)} draft-probs tensors, got {len(tensors)}."
            )
        start = self.next_row
        self.next_row += chunk.num_reqs
        if start + tensors[0].shape[0] > buffers[0].shape[0]:
            # Only if a step's chunks hold more than max_num_reqs requests
            # (prefill context parallelism can split one): these requests
            # keep no q and verify one-hot.
            logger.warning_once(
                "%s probabilistic drafting holds q for %d requests a "
                "step; a step drafted more, and those verify as one-hot.",
                label,
                self.runner.max_num_reqs,
            )
            return
        self.write(start, tensors)
        for r in range(chunk.num_reqs):
            self.request_rows[req_ids[chunk.start_index + r]] = start + r

    def gather(
        self,
        req_ids: Sequence[str],
        draft_lengths_cpu: np.ndarray,
        segment_ids: torch.Tensor,
        group_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, ...] | None:
        """Gather each buffer's rows for one verify chunk in draft-token order.

        Returns None, so the sampler verifies one-hot, unless every request
        with drafts has a buffer row and draft length <= num_steps.
        """
        if not self.request_rows or not draft_lengths_cpu.any():
            return None
        request_rows = self._empty_request_rows()
        for i, (req_id, n) in enumerate(zip(req_ids, draft_lengths_cpu)):
            if n == 0:
                continue
            row = self.request_rows.get(req_id)
            if row is None or n > self.num_steps:
                return None
            request_rows[i] = row
        return self._gather_by_request(request_rows, segment_ids, group_indices)

    def warmup(
        self, segment_ids: torch.Tensor, group_indices: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        """Gather row 0 from each buffer for rejection-sampler warmup.

        Compiles the gather at the verify chunk's length.
        """
        return self._gather_by_request(
            self._empty_request_rows(), segment_ids, group_indices
        )

    def _empty_request_rows(self) -> np.ndarray:
        # Indexed by segment id. A verify chunk's padding draft slots take
        # its request count as their segment id, at most max_num_reqs; their
        # entry stays 0, so they read finite values from buffer row 0.
        return np.zeros(self.runner.max_num_reqs + 1, dtype=np.int32)

    def _gather_by_request(
        self,
        request_rows: np.ndarray,
        segment_ids: torch.Tensor,
        group_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        request_rows_dev = stage_h2d_upload(self.runner, torch.from_numpy(request_rows))
        return tuple(
            _gather_draft_probs(buffer, request_rows_dev, segment_ids, group_indices)
            for buffer in self.buffers()
        )


@runtime_checkable
class SamplingDrafter(Protocol):
    """A proposer that can sample drafts probabilistically and carry q."""

    probabilistic: bool

    def gather_draft_probs(
        self,
        req_ids: list[str],
        draft_lengths_cpu: np.ndarray,
        segment_ids: torch.Tensor,
        group_indices: torch.Tensor,
    ) -> torch.Tensor | SparseDraftProbs | None: ...

    def warmup_draft_probs(
        self, segment_ids: torch.Tensor, group_indices: torch.Tensor
    ) -> torch.Tensor | SparseDraftProbs: ...

    def probabilistic_hbm_reserve_bytes(self) -> int: ...


def sampling_drafter(drafter: object) -> SamplingDrafter | None:
    """`drafter` when it samples its drafts, so the verify takes q, the
    distribution each draft was sampled from; else None (greedy drafting,
    verified as one-hot)."""
    if isinstance(drafter, SamplingDrafter) and drafter.probabilistic:
        return drafter
    return None
