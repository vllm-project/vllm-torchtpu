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
"""The served reference's async-output host switches, on the model's runner.

`QwenAsyncTPUCopyState` and `QwenAsyncTPUModelRunnerOutput` are the shared
classes with the reference's changes (Qwen38Runner.sample_tokens builds
them):

- VLLM_TPU_PINNED_TOKEN_COPY: the sampled tokens are copied into a ring of
  preallocated pinned buffers instead of a fresh pageable tensor each step;
- VLLM_TPU_HOST_TOKEN_LISTS: per-request token lists in plain Python
  (`valid_token_lists`) instead of four torch CPU ops.
"""

from dataclasses import dataclass
from typing import Any

import torch
from vllm.v1.outputs import ModelRunnerOutput

from vllm_torchtpu.core import l6_ab as _l6_ab
from vllm_torchtpu.models.qwen4_exp.experimental import envs
from vllm_torchtpu.runner.tpu_runner_async_output import (
    INVALID_TOKEN_ID,
    AsyncTPUCopyState,
    AsyncTPUModelRunnerOutput,
    LogprobsChunk,
    logprobs_lists,
)


def valid_token_lists(tokens_cpu: torch.Tensor) -> list[list[int]]:
    """Per row of a 2-D CPU token tensor, its entries other than
    INVALID_TOKEN_ID, in order, as Python ints.

    The same lists as ``[seq.tolist() for seq in
    tokens_cpu[tokens_cpu != INVALID_TOKEN_ID].split(gen_lens)]``, built in
    plain Python: for the few rows of a decode step this is ~2.5 us where
    the four torch CPU ops take ~33 us (VLLM_TPU_HOST_TOKEN_LISTS).
    """
    return [
        [token for token in row if token != INVALID_TOKEN_ID]
        for row in tokens_cpu.tolist()
    ]


# VLLM_TPU_PINNED_TOKEN_COPY: per (shape, dtype) a ring of preallocated pinned
# host buffers the sampled tokens are copied into, instead of a fresh pageable
# tensor whose pages the driver would have to pin and map on every step. A
# buffer is reused after _PINNED_RING steps; `sampled_token_ids_cpu` copies out
# of it at wait time, well within that window.
_PINNED_RING = 8
_pinned: dict[tuple, list] = {}


def _pinned_buffer(like: torch.Tensor) -> torch.Tensor:
    key = (tuple(like.shape), like.dtype)
    entry = _pinned.get(key)
    if entry is None:
        entry = _pinned[key] = [[], 0]
    buffers, turn = entry
    if len(buffers) < _PINNED_RING:
        buffers.append(torch.empty(like.shape, dtype=like.dtype, pin_memory=True))
        out = buffers[-1]
    else:
        out = buffers[turn % _PINNED_RING]
    entry[1] = turn + 1
    return out


@dataclass
class QwenAsyncTPUCopyState(AsyncTPUCopyState):
    # The chunks live in reused pinned buffers (VLLM_TPU_PINNED_TOKEN_COPY).
    pinned: bool = False

    @classmethod
    def from_device_chunks(
        cls,
        chunks_tpu: list[torch.Tensor],
        chunk_real_lens: list[int],
        logprobs: list[LogprobsChunk] | None = None,
        w0_report: Any = None,
    ) -> "QwenAsyncTPUCopyState":
        """`AsyncTPUCopyState.from_device_chunks`, copying into the pinned
        ring with VLLM_TPU_PINNED_TOKEN_COPY."""
        assert len(chunks_tpu) == len(chunk_real_lens) and len(chunks_tpu) > 0
        if w0_report is not None:
            # Issued before the ready event below, which then covers it.
            w0_report.start_copy()
        pinned = bool(envs.VLLM_TPU_PINNED_TOKEN_COPY)
        if pinned:
            chunks_cpu = [
                _pinned_buffer(t).copy_(t, non_blocking=True) for t in chunks_tpu
            ]
        else:
            chunks_cpu = [t.to("cpu", non_blocking=True) for t in chunks_tpu]
        logprobs_tpu = None
        if logprobs:
            # get_output takes request i's logprobs rows from the chunk that
            # sampled it: one logprobs chunk per token chunk, with one row
            # start per real request.
            num_rows = [len(c.row_starts) for c in logprobs]
            assert num_rows == chunk_real_lens, (num_rows, chunk_real_lens)
            logprobs_tpu = [c.tensors for c in logprobs]
            logprobs = [
                LogprobsChunk(c.tensors.to_cpu_nonblocking(), c.row_starts)
                for c in logprobs
            ]
        copy_ready_event = torch.tpu.Event()
        copy_ready_event.record()
        return cls(
            chunks_cpu=chunks_cpu,
            chunk_real_lens=chunk_real_lens,
            copy_ready_event=copy_ready_event,
            chunks_tpu=chunks_tpu,
            logprobs=logprobs or None,
            _logprobs_tpu=logprobs_tpu,
            pinned=pinned,
            w0_report=w0_report,
            l6_lists=_l6_ab.ACTIVE and _l6_ab.on("toklists"),
        )

    @property
    def sampled_token_ids_cpu(self) -> torch.Tensor:
        if self._sampled_token_ids_cpu is None:
            trimmed = [t[:n] for t, n in zip(self.chunks_cpu, self.chunk_real_lens)]
            if len(trimmed) == 1:
                # Pinned buffers are reused: copy the tokens out of the ring.
                self._sampled_token_ids_cpu = (
                    trimmed[0].clone() if self.pinned else trimmed[0]
                )
            else:
                self._sampled_token_ids_cpu = torch.cat(trimmed, dim=0)
        return self._sampled_token_ids_cpu


class QwenAsyncTPUModelRunnerOutput(AsyncTPUModelRunnerOutput):
    def _get_sampled_output(self) -> ModelRunnerOutput:
        if (
            self.copy_state is None
            or getattr(self.copy_state, "l6_lists", False)
            or not envs.VLLM_TPU_HOST_TOKEN_LISTS
        ):
            return super()._get_sampled_output()

        self.copy_state.wait()
        if self.copy_state.w0_report is not None:
            # pyrefly: ignore[missing-attribute]
            self._model_runner_output.w0 = self.copy_state.w0_report.finish()
        selected_token_ids = self.copy_state.sampled_token_ids_cpu
        if selected_token_ids.numel() == 0:
            self._model_runner_output.sampled_token_ids = []
            return self._model_runner_output
        if selected_token_ids.dim() == 1:
            selected_token_ids = selected_token_ids.unsqueeze(-1)

        max_gen_len = selected_token_ids.shape[-1]
        gen_lens = None
        if max_gen_len == 1:
            valid_sampled_token_ids = selected_token_ids.tolist()
        else:
            valid_sampled_token_ids = valid_token_lists(selected_token_ids)
            gen_lens = [len(seq) for seq in valid_sampled_token_ids]
        if self.copy_state.logprobs:
            self._model_runner_output.logprobs = logprobs_lists(
                self.copy_state.logprobs, gen_lens
            )
        for i in self.discard_sampled_tokens_req_indices:
            valid_sampled_token_ids[i].clear()

        self._model_runner_output.sampled_token_ids = valid_sampled_token_ids
        return self._model_runner_output
