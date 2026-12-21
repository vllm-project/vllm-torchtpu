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
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import PIN_MEMORY

from vllm_torchtpu.compilation.decorators import tpu_compile
from vllm_torchtpu.layers.adapter.sample.token_bitmask import unpack_token_bitmask
from vllm_torchtpu.layers.core.attention_metadata import (
    stage_h2d_upload,
    zeros_h2d_source,
)
from vllm_torchtpu.tracing.annotation import TraceAnnotation

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import GrammarOutput

    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


class StructuredDecodingManager:
    def __init__(self, runner: TPUModelRunner):
        self.runner = runner
        self.vocab_size = runner.vocab_size
        num_words = cdiv(self.vocab_size, 32)
        self.grammar_bitmask_cpu = torch.zeros(
            (runner.max_num_reqs, num_words),
            dtype=torch.int32,
            device="cpu",
            pin_memory=PIN_MEMORY,
        )
        self.require_structured_out_cpu = torch.zeros(
            (runner.max_num_reqs, 1),
            dtype=torch.bool,
            device="cpu",
            pin_memory=PIN_MEMORY,
        )
        self.device = runner.device
        # Pre-allocate directly on device to avoid repeated host-to-device transfers
        # every step
        self.structured_decode_arange = torch.arange(
            0, 32, dtype=torch.int32, device=self.device
        )
        self.device_all_true_require = torch.ones(
            (runner.max_num_reqs, 1), dtype=torch.bool, device=self.device
        )
        self.device_all_false_require = torch.zeros(
            (runner.max_num_reqs, 1), dtype=torch.bool, device=self.device
        )
        self.device_dummy_bitmask = torch.zeros(
            (runner.max_num_reqs, num_words), dtype=torch.int32, device=self.device
        )
        self.max_num_spec_tokens = (
            runner.speculative_config.num_speculative_tokens
            if runner.speculative_config is not None
            else 0
        )
        # Only needed with speculative decoding:
        # one row per draft position of the chunk's target_logits, which is
        # padded to a num-tokens bucket (up to max_num_reqs * (1 + K) rows).
        # Prefill-only MTP skips _precompile_rejection_sampler(), so we
        # skip it here as well.
        if runner.speculative_config is not None and not runner._mtp_prefill_only:
            from vllm_torchtpu.runner.tpu_runner import _get_padded_token_len

            num_spec_tokens = runner.speculative_config.num_speculative_tokens
            needed = runner.max_num_reqs * (1 + num_spec_tokens)
            paddings = runner.num_tokens_paddings
            # Use min here is because needed can exceed max_num_batched_tokens
            # (which is the largest bucket), and target_logits rows never exceed
            # the largest bucket.
            max_target_rows = _get_padded_token_len(paddings, min(needed, paddings[-1]))
            self.target_grammar_bitmask_cpu = torch.zeros(
                (max_target_rows, num_words),
                dtype=torch.int32,
                device="cpu",
                pin_memory=PIN_MEMORY,
            )
            self.require_structured_out_target_cpu = torch.zeros(
                (max_target_rows, 1),
                dtype=torch.bool,
                device="cpu",
                pin_memory=PIN_MEMORY,
            )

    def _mask_stride(self, bitmask: np.ndarray, req_ids: Sequence[str]) -> int:
        """Rows per structured request in the scheduler's grammar bitmask."""
        mask_stride = 1 + self.max_num_spec_tokens
        assert bitmask.shape[0] == len(req_ids) * mask_stride, (
            f"grammar bitmask has {bitmask.shape[0]} rows for {len(req_ids)} "
            f"requests, expected {mask_stride} per request"
        )
        return mask_stride

    def _alloc_mask_buffers(
        self, num_rows: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return zeroed, recycled 1D staging buffers and their 2D CPU views.

        Sampling runs per chunk after the step's input-staging fence is
        recorded, so each upload takes its own buffer instead of rewriting the
        shared `*_cpu` tensors (kept for startup precompile and bucket sizing).
        """
        num_words = self.grammar_bitmask_cpu.shape[1]
        require_buf = zeros_h2d_source(self.runner, num_rows, dtype=torch.bool)
        bitmask_buf = zeros_h2d_source(
            self.runner, num_rows * num_words, dtype=torch.int32
        )
        return (
            require_buf,
            require_buf.view(num_rows, 1),
            bitmask_buf,
            bitmask_buf.view(num_rows, num_words),
        )

    def _upload_mask_buffers(
        self, require_buf: torch.Tensor, bitmask_buf: torch.Tensor, num_rows: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Upload 1D staged mask buffers as 2D tensors to `self.runner.device`."""
        num_words = self.grammar_bitmask_cpu.shape[1]
        return (
            stage_h2d_upload(self.runner, require_buf, shape=(num_rows, 1)),
            stage_h2d_upload(self.runner, bitmask_buf, shape=(num_rows, num_words)),
        )

    def prepare_structured_decoding_input(
        self,
        logits: torch.Tensor,
        grammar_output: GrammarOutput,
        cur_start_idx: int,
        cur_end_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Builds the device inputs for `structured_decode` for one chunk.

        Bitmask rows follow the order of `structured_output_request_ids`
        (the scheduler order), with `mask_stride = 1 + max_num_spec_tokens`
        rows allocated per request when speculative decoding is enabled.
        Each chunk covers requests [cur_start_idx, cur_end_idx) of the input
        batch, so global batch indices are shifted to chunk-local rows and
        requests outside the chunk are skipped. Non-empty chunks reach
        `self.runner.device` through `stage_h2d_upload`.
        """
        padded_num_reqs = logits.shape[0]
        req_id_to_index = self.runner.input_batch.req_id_to_index

        bitmask = grammar_output.grammar_bitmask
        req_ids = grammar_output.structured_output_request_ids
        mask_stride = self._mask_stride(bitmask, req_ids)
        local_indices = []
        mask_rows = []
        for grammar_idx, req_id in enumerate(req_ids):
            batch_index = req_id_to_index.get(req_id)
            if batch_index is not None and cur_start_idx <= batch_index < cur_end_idx:
                local_indices.append(batch_index - cur_start_idx)
                mask_rows.append(grammar_idx * mask_stride)

        # Fast path 1: No structured requests in this chunk.
        # Bypass both requirement and bitmask host transfers completely by
        # returning pre-allocated device-resident zero tensors.
        if not local_indices:
            return (
                self.device_all_false_require[:padded_num_reqs],
                self.device_dummy_bitmask[:padded_num_reqs],
                self.structured_decode_arange,
            )

        num_local = len(local_indices)

        # Standard path: handles all structured batches (all-structured,
        # mixed, or permuted).
        require_buf, require_cpu, bitmask_buf, bitmask_cpu = self._alloc_mask_buffers(
            padded_num_reqs
        )

        if num_local == 1:
            bitmask_cpu[local_indices[0]].copy_(torch.from_numpy(bitmask[mask_rows[0]]))
        else:
            bitmask_cpu[local_indices] = torch.from_numpy(bitmask[mask_rows])
        require_cpu[local_indices] = True

        require_dev, bitmask_dev = self._upload_mask_buffers(
            require_buf, bitmask_buf, padded_num_reqs
        )
        return (
            require_dev,
            bitmask_dev,
            self.structured_decode_arange,
        )

    def prepare_spec_structured_decoding_input(
        self,
        target_logits: torch.Tensor | None,
        bonus_logits: torch.Tensor,
        grammar_output: GrammarOutput,
        scheduled_spec_decode_tokens: Mapping[str, Sequence[int]],
        draft_lengths_cpu: np.ndarray | None,
        cur_start_idx: int,
        cur_end_idx: int,
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Builds the `structured_decode` inputs for one spec decoding chunk.

        On spec decoding path, the scheduler allocates a fixed block of
        `mask_stride = 1 + max_num_spec_tokens` rows per structured request,
        where the first `s_r` rows cover the `s_r` drafts scheduled for this
        step and row `s_r` covers the bonus token.

        Returns `(require_target, target_bitmask, require_bonus,
        bonus_bitmask, arange)` uploaded to `self.runner.device` through
        `stage_h2d_upload`; the first two are None when `target_logits` is
        None.
        """
        req_id_to_index = self.runner.input_batch.req_id_to_index
        bitmask = grammar_output.grammar_bitmask
        req_ids = grammar_output.structured_output_request_ids
        mask_stride = self._mask_stride(bitmask, req_ids)

        padded_target_rows = 0
        target_row_starts = None
        require_target_buf = None
        require_target_cpu = None
        target_bitmask_buf = None
        target_bitmask_cpu = None
        if target_logits is not None:
            assert draft_lengths_cpu is not None
            padded_target_rows = target_logits.shape[0]
            (
                require_target_buf,
                require_target_cpu,
                target_bitmask_buf,
                target_bitmask_cpu,
            ) = self._alloc_mask_buffers(padded_target_rows)
            # Chunk-local start row of each request's drafts in target_logits.
            target_row_starts = np.zeros(len(draft_lengths_cpu) + 1, dtype=np.int64)
            np.cumsum(draft_lengths_cpu, out=target_row_starts[1:])

        padded_bonus_rows = bonus_logits.shape[0]
        (
            require_bonus_buf,
            require_bonus_cpu,
            bonus_bitmask_buf,
            bonus_bitmask_cpu,
        ) = self._alloc_mask_buffers(padded_bonus_rows)

        for grammar_idx, req_id in enumerate(req_ids):
            mask_row = grammar_idx * mask_stride
            num_drafts = len(scheduled_spec_decode_tokens.get(req_id, ()))
            batch_index = req_id_to_index.get(req_id)
            if batch_index is None or not cur_start_idx <= batch_index < cur_end_idx:
                continue
            local_index = batch_index - cur_start_idx
            if num_drafts:
                assert target_row_starts is not None, (
                    f"chunk without target_logits scheduled drafts for request {req_id}"
                )
                assert draft_lengths_cpu is not None
                assert target_bitmask_cpu is not None
                assert require_target_cpu is not None
                if draft_lengths_cpu[local_index] != num_drafts:
                    raise ValueError(
                        f"Draft lengths mismatch for request {req_id}: "
                        f"scheduler scheduled {num_drafts} drafts, but runner recorded "
                        f"{draft_lengths_cpu[local_index]} drafts."
                    )
                row = int(target_row_starts[local_index])
                target_bitmask_cpu[row : row + num_drafts] = torch.from_numpy(
                    bitmask[mask_row : mask_row + num_drafts]
                )
                require_target_cpu[row : row + num_drafts] = True
            # Bonus row.
            bonus_bitmask_cpu[local_index] = torch.from_numpy(
                bitmask[mask_row + num_drafts]
            )
            require_bonus_cpu[local_index] = True

        if target_logits is not None:
            assert require_target_buf is not None
            assert target_bitmask_buf is not None
            require_target, target_bitmask = self._upload_mask_buffers(
                require_target_buf, target_bitmask_buf, padded_target_rows
            )
        else:
            require_target = None
            target_bitmask = None
        require_bonus, bonus_bitmask = self._upload_mask_buffers(
            require_bonus_buf, bonus_bitmask_buf, padded_bonus_rows
        )
        return (
            require_target,
            target_bitmask,
            require_bonus,
            bonus_bitmask,
            self.structured_decode_arange,
        )

    def mask_logits(
        self,
        logits: torch.Tensor,
        grammar_output: GrammarOutput,
        cur_start_idx: int,
        cur_end_idx: int,
    ) -> torch.Tensor:
        """Applies the grammar bitmask to one non-spec chunk's logits."""
        num_reqs = cur_end_idx - cur_start_idx
        padded_num_reqs = logits.shape[0]
        with TraceAnnotation(
            "SD:PrepareInput",
            num_reqs=num_reqs,
            padded_num_reqs=padded_num_reqs,
            cur_start_idx=cur_start_idx,
            cur_end_idx=cur_end_idx,
        ):
            require_sd, bitmask, arange = self.prepare_structured_decoding_input(
                logits, grammar_output, cur_start_idx, cur_end_idx
            )
        with TraceAnnotation(
            "SD:MaskLogits",
            num_reqs=num_reqs,
            padded_num_reqs=padded_num_reqs,
            cur_start_idx=cur_start_idx,
            cur_end_idx=cur_end_idx,
        ):
            return self.structured_decode(require_sd, bitmask, logits, arange)

    def mask_spec_logits(
        self,
        target_logits: torch.Tensor | None,
        bonus_logits: torch.Tensor,
        grammar_output: GrammarOutput,
        scheduled_spec_decode_tokens: Mapping[str, Sequence[int]],
        draft_lengths_cpu: np.ndarray | None,
        cur_start_idx: int,
        cur_end_idx: int,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Applies the grammar bitmask to both bonus and target(if not None).

        `target_logits` passes as None for non-draft chunks (when `md` is None),
        where only the bonus applies.
        """
        num_reqs = cur_end_idx - cur_start_idx
        num_target_rows = target_logits.shape[0] if target_logits is not None else 0
        num_bonus_rows = bonus_logits.shape[0]
        with TraceAnnotation(
            "SD:PrepareSpecInput",
            num_reqs=num_reqs,
            num_target_rows=num_target_rows,
            num_bonus_rows=num_bonus_rows,
            cur_start_idx=cur_start_idx,
            cur_end_idx=cur_end_idx,
        ):
            (require_target, target_bitmask, require_bonus, bonus_bitmask, arange) = (
                self.prepare_spec_structured_decoding_input(
                    target_logits,
                    bonus_logits,
                    grammar_output,
                    scheduled_spec_decode_tokens,
                    draft_lengths_cpu,
                    cur_start_idx,
                    cur_end_idx,
                )
            )
        with TraceAnnotation(
            "SD:MaskSpecLogits",
            num_reqs=num_reqs,
            num_target_rows=num_target_rows,
            num_bonus_rows=num_bonus_rows,
            cur_start_idx=cur_start_idx,
            cur_end_idx=cur_end_idx,
        ):
            if target_logits is not None:
                assert require_target is not None
                assert target_bitmask is not None
                target_logits = self.structured_decode(
                    require_target, target_bitmask, target_logits, arange
                )
            bonus_logits = self.structured_decode(
                require_bonus, bonus_bitmask, bonus_logits, arange
            )
            return target_logits, bonus_logits

    @tpu_compile
    def structured_decode(
        self,
        require_struct_decoding: torch.Tensor,
        grammar_bitmask: torch.Tensor,
        logits: torch.Tensor,
        arange: torch.Tensor,
    ) -> torch.Tensor:
        return self._structured_decode(
            require_struct_decoding, grammar_bitmask, logits, arange
        )

    def _structured_decode(
        self,
        require_struct_decoding: torch.Tensor,
        grammar_bitmask: torch.Tensor,
        logits: torch.Tensor,
        arange: torch.Tensor,
    ) -> torch.Tensor:
        return torch.where(
            require_struct_decoding,
            self.apply_grammar_bitmask(logits, grammar_bitmask, arange),
            logits,
        )

    def apply_grammar_bitmask(
        self, logits: torch.Tensor, grammar_bitmask: torch.Tensor, arange: torch.Tensor
    ) -> torch.Tensor:
        # Both input checks use torch._assert, not assert or raise: it survives
        # python -O, and under torch.compile(fullgraph=True) the caller still
        # gets a plain AssertionError with the message.
        torch._assert(
            logits.shape[0] == grammar_bitmask.shape[0],
            "grammar_bitmask must have one row per logits row: "
            f"logits.shape[0]={logits.shape[0]}, "
            f"grammar_bitmask.shape[0]={grammar_bitmask.shape[0]}",
        )
        target_dim = logits.shape[-1]
        torch._assert(
            target_dim >= self.vocab_size,
            "TPU logits vocab dimension must be at least "
            f"vocab_size ({self.vocab_size}) (padded to hardware alignment "
            f"boundary), but got logits.shape[-1]={target_dim}",
        )
        # Unpack the bitmask for the entire batch at once: a set bit allows
        # the token, so mask the tokens whose bit is clear.
        # grammar_bitmask: (B, N) where B=num_reqs, N=cdiv(vocab_size, 32)
        unpacked_bitmask = ~unpack_token_bitmask(
            grammar_bitmask, arange, self.vocab_size
        )
        if target_dim > self.vocab_size:
            unpacked_bitmask = torch.nn.functional.pad(
                unpacked_bitmask,
                (0, target_dim - self.vocab_size),
                value=True,
            )
        return torch.where(unpacked_bitmask, float("-inf"), logits)
