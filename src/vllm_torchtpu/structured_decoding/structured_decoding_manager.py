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
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import PIN_MEMORY

from vllm_torchtpu import envs
from vllm_torchtpu.layers.adapter.sample.token_bitmask import unpack_token_bitmask
from vllm_torchtpu.structured_decoding import sharded_greedy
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

        # Populated at model load by init_sharded_greedy when
        # TPU_SHARDED_STRUCTURED_GREEDY is active and the LM head is eligible.
        self._sharded_head_owner: torch.nn.Module | None = None
        self._sharded_word_start: int = 0
        self._sharded_w_local: int = 0
        self._sharded_bm_cpu: list[torch.Tensor] = []
        self._sharded_req_cpu: list[torch.Tensor] = []
        self._sharded_fences: list[Any] = [None, None]
        self._sharded_buf_idx: int = 0
        self._sharded_pow2_i32: torch.Tensor | None = None
        self._sharded_all_false_require: torch.Tensor | None = None
        self._sharded_dummy_bitmask: torch.Tensor | None = None

    def init_sharded_greedy(
        self, owner: torch.nn.Module, *, allow_drop_weight: bool = True
    ) -> None:
        """Initialize 1/TP double-buffered staging and device constants."""
        head = cast(Any, owner.lm_head)
        v_local = int(head.num_embeddings_per_partition)
        vocab_start = int(head.shard_indices.org_vocab_start_index)
        assert v_local % 32 == 0 and vocab_start % 32 == 0, (
            f"sharded greedy requires 32-aligned shard (V_local={v_local}, "
            f"vocab_start={vocab_start})"
        )
        w_local = v_local // 32
        max_rows = max(self.runner.num_reqs_paddings, default=self.runner.max_num_reqs)
        if hasattr(self, "target_grammar_bitmask_cpu"):
            max_rows = max(max_rows, int(self.target_grammar_bitmask_cpu.shape[0]))

        self._sharded_head_owner = owner
        self._sharded_word_start = vocab_start // 32
        self._sharded_w_local = w_local
        self._sharded_bm_cpu = [
            torch.zeros(
                (max_rows, w_local),
                dtype=torch.int32,
                device="cpu",
                pin_memory=PIN_MEMORY,
            )
            for _ in range(2)
        ]
        self._sharded_req_cpu = [
            torch.zeros(
                (max_rows, 1),
                dtype=torch.bool,
                device="cpu",
                pin_memory=PIN_MEMORY,
            )
            for _ in range(2)
        ]
        self._sharded_fences = [None, None]
        self._sharded_buf_idx = 0
        self._sharded_pow2_i32 = torch.tensor(
            sharded_greedy.POW2_I32_VALUES,
            dtype=torch.int32,
            device=self.device,
        )
        self._sharded_all_false_require = torch.zeros(
            (max_rows, 1), dtype=torch.bool, device=self.device
        )
        self._sharded_dummy_bitmask = torch.zeros(
            (max_rows, w_local), dtype=torch.int32, device=self.device
        )
        self._sharded_pallas_w8a16 = False
        if envs.TPU_SHARDED_STRUCTURED_GREEDY_PALLAS:
            self._sharded_pallas_w8a16 = sharded_greedy.maybe_prepare_pallas_w8a16(
                owner, allow_drop_weight=allow_drop_weight
            )

    def _acquire_sharded_staging(self) -> tuple[int, torch.Tensor, torch.Tensor]:
        slot = self._sharded_buf_idx
        fence = self._sharded_fences[slot]
        if fence is not None:
            fence.synchronize()
            self._sharded_fences[slot] = None
        return slot, self._sharded_req_cpu[slot], self._sharded_bm_cpu[slot]

    def _upload_sharded_staging(
        self,
        slot: int,
        req_buf: torch.Tensor,
        bm_buf: torch.Tensor,
        padded_rows: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        req_dev = req_buf[:padded_rows].to(device, non_blocking=True)
        bm_dev = bm_buf[:padded_rows].to(device, non_blocking=True)
        tpu_mod = getattr(torch, "tpu", None)
        if tpu_mod is not None and device.type == "tpu":
            ev = tpu_mod.Event()
            ev.record()
            self._sharded_fences[slot] = ev
        self._sharded_buf_idx ^= 1
        return req_dev, bm_dev

    def _sharded_zero_h2d_inputs(
        self, padded_rows: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self._sharded_all_false_require is not None
        assert self._sharded_dummy_bitmask is not None
        return (
            self._sharded_all_false_require[:padded_rows],
            self._sharded_dummy_bitmask[:padded_rows],
        )

    def prepare_sharded_plain_input(
        self,
        padded_rows: int,
        device: torch.device,
        grammar_output: GrammarOutput | None,
        cur_start_idx: int,
        cur_end_idx: int,
        scheduled_spec_decode_tokens: Mapping[str, Sequence[int]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Builds 1/TP sharded ``(require_sd, local_bitmask)`` for one plain chunk."""
        if grammar_output is None:
            return self._sharded_zero_h2d_inputs(padded_rows)

        req_id_to_index = self.runner.input_batch.req_id_to_index
        bitmask = grammar_output.grammar_bitmask
        req_ids = grammar_output.structured_output_request_ids
        mask_stride = self._mask_stride(bitmask, req_ids)

        local_indices: list[int] = []
        mask_rows: list[int] = []
        for grammar_idx, req_id in enumerate(req_ids):
            batch_index = req_id_to_index.get(req_id)
            if batch_index is None or not cur_start_idx <= batch_index < cur_end_idx:
                continue
            if scheduled_spec_decode_tokens is not None:
                num_drafts = len(scheduled_spec_decode_tokens.get(req_id, ()))
                assert num_drafts == 0, (
                    f"chunk without target_logits scheduled {num_drafts} drafts "
                    f"for request {req_id}"
                )
            local_indices.append(batch_index - cur_start_idx)
            mask_rows.append(grammar_idx * mask_stride)

        if not local_indices:
            return self._sharded_zero_h2d_inputs(padded_rows)

        word_start = self._sharded_word_start
        actual_we = min(word_start + self._sharded_w_local, bitmask.shape[1])
        copy_w = max(0, actual_we - word_start)

        slot, req_buf, bm_buf = self._acquire_sharded_staging()
        req_buf[:padded_rows].zero_()
        bm_buf[:padded_rows].zero_()
        if copy_w > 0:
            if len(local_indices) == 1:
                bm_buf[local_indices[0], :copy_w].copy_(
                    torch.from_numpy(bitmask[mask_rows[0], word_start:actual_we])
                )
            else:
                bm_buf[local_indices, :copy_w] = torch.from_numpy(
                    bitmask[mask_rows, word_start:actual_we]
                )
        req_buf[local_indices] = True
        return self._upload_sharded_staging(slot, req_buf, bm_buf, padded_rows, device)

    def prepare_sharded_spec_input(
        self,
        padded_rows: int,
        device: torch.device,
        grammar_output: GrammarOutput | None,
        scheduled_spec_decode_tokens: Mapping[str, Sequence[int]],
        draft_lengths_cpu: np.ndarray,
        cur_start_idx: int,
        cur_end_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Builds 1/TP sharded ``(require_sd, local_bitmask)`` in exact
        ``final_logits_indices`` row order for one spec-verify chunk."""
        if grammar_output is None:
            return self._sharded_zero_h2d_inputs(padded_rows)

        num_reqs = cur_end_idx - cur_start_idx
        row_starts = np.zeros(num_reqs + 1, dtype=np.int64)
        np.cumsum(draft_lengths_cpu[:num_reqs] + 1, out=row_starts[1:])

        req_id_to_index = self.runner.input_batch.req_id_to_index
        bitmask = grammar_output.grammar_bitmask
        req_ids = grammar_output.structured_output_request_ids
        mask_stride = self._mask_stride(bitmask, req_ids)

        spans: list[tuple[int, int, int]] = []
        for grammar_idx, req_id in enumerate(req_ids):
            batch_index = req_id_to_index.get(req_id)
            if batch_index is None or not cur_start_idx <= batch_index < cur_end_idx:
                continue
            local_index = batch_index - cur_start_idx
            num_drafts = len(scheduled_spec_decode_tokens.get(req_id, ()))
            if int(draft_lengths_cpu[local_index]) != num_drafts:
                raise ValueError(
                    f"Draft lengths mismatch for request {req_id}: "
                    f"scheduler scheduled {num_drafts} drafts, but runner recorded "
                    f"{draft_lengths_cpu[local_index]} drafts."
                )
            spans.append(
                (
                    int(row_starts[local_index]),
                    grammar_idx * mask_stride,
                    num_drafts + 1,
                )
            )

        if not spans:
            return self._sharded_zero_h2d_inputs(padded_rows)

        word_start = self._sharded_word_start
        actual_we = min(word_start + self._sharded_w_local, bitmask.shape[1])
        copy_w = max(0, actual_we - word_start)

        slot, req_buf, bm_buf = self._acquire_sharded_staging()
        req_buf[:padded_rows].zero_()
        bm_buf[:padded_rows].zero_()
        for dst_row, src_row, span in spans:
            if copy_w > 0:
                bm_buf[dst_row : dst_row + span, :copy_w].copy_(
                    torch.from_numpy(
                        bitmask[src_row : src_row + span, word_start:actual_we]
                    )
                )
            req_buf[dst_row : dst_row + span] = True
        return self._upload_sharded_staging(slot, req_buf, bm_buf, padded_rows, device)

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def sharded_structured_greedy_sample(
        self,
        hidden_states: torch.Tensor,
        require_struct_decoding: torch.Tensor,
        local_grammar_bitmask: torch.Tensor,
        pow2_i32: torch.Tensor,
    ) -> torch.Tensor:
        if self._sharded_head_owner is None:
            raise RuntimeError(
                "sharded structured greedy path requires an initialized head owner"
            )
        return sharded_greedy.sample_sharded_structured_greedy(
            self._sharded_head_owner,
            hidden_states,
            require_struct_decoding,
            local_grammar_bitmask,
            pow2_i32,
        )

    def sample_sharded_plain_greedy(
        self,
        hidden_states: torch.Tensor,
        grammar_output: GrammarOutput | None,
        cur_start_idx: int,
        cur_end_idx: int,
        scheduled_spec_decode_tokens: Mapping[str, Sequence[int]] | None = None,
    ) -> torch.Tensor:
        """Samples ``[padded_num_reqs, 1]`` int64 greedy tokens for a plain chunk."""
        assert self._sharded_pow2_i32 is not None
        padded_rows = int(hidden_states.shape[0])
        num_reqs = cur_end_idx - cur_start_idx
        with TraceAnnotation(
            "SD:ShardedPreparePlain",
            num_reqs=num_reqs,
            padded_rows=padded_rows,
        ):
            require_sd, local_bitmask = self.prepare_sharded_plain_input(
                padded_rows,
                hidden_states.device,
                grammar_output,
                cur_start_idx,
                cur_end_idx,
                scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
            )
        with TraceAnnotation(
            "SD:ShardedGreedyPlain",
            num_reqs=num_reqs,
            padded_rows=padded_rows,
        ):
            return self.sharded_structured_greedy_sample(
                hidden_states, require_sd, local_bitmask, self._sharded_pow2_i32
            )

    def sample_sharded_spec_greedy(
        self,
        hidden_states: torch.Tensor,
        grammar_output: GrammarOutput | None,
        scheduled_spec_decode_tokens: Mapping[str, Sequence[int]],
        draft_lengths_cpu: np.ndarray,
        cur_start_idx: int,
        cur_end_idx: int,
    ) -> torch.Tensor:
        """Samples ``[padded_logits_length, 1]`` int64 greedy tokens in
        ``final_logits_indices`` order for a spec-verify chunk."""
        assert self._sharded_pow2_i32 is not None
        padded_rows = int(hidden_states.shape[0])
        num_reqs = cur_end_idx - cur_start_idx
        with TraceAnnotation(
            "SD:ShardedPrepareSpec",
            num_reqs=num_reqs,
            padded_rows=padded_rows,
        ):
            require_sd, local_bitmask = self.prepare_sharded_spec_input(
                padded_rows,
                hidden_states.device,
                grammar_output,
                scheduled_spec_decode_tokens,
                draft_lengths_cpu,
                cur_start_idx,
                cur_end_idx,
            )
        with TraceAnnotation(
            "SD:ShardedGreedySpec",
            num_reqs=num_reqs,
            padded_rows=padded_rows,
        ):
            return self.sharded_structured_greedy_sample(
                hidden_states, require_sd, local_bitmask, self._sharded_pow2_i32
            )

    def _mask_stride(self, bitmask: np.ndarray, req_ids: Sequence[str]) -> int:
        """Rows per structured request in the scheduler's grammar bitmask."""
        mask_stride = 1 + self.max_num_spec_tokens
        assert bitmask.shape[0] == len(req_ids) * mask_stride, (
            f"grammar bitmask has {bitmask.shape[0]} rows for {len(req_ids)} "
            f"requests, expected {mask_stride} per request"
        )
        return mask_stride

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
        requests outside the chunk are skipped.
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
        self.grammar_bitmask_cpu[:padded_num_reqs].zero_()
        self.require_structured_out_cpu[:padded_num_reqs].zero_()

        if num_local == 1:
            self.grammar_bitmask_cpu[local_indices[0]].copy_(
                torch.from_numpy(bitmask[mask_rows[0]])
            )
        else:
            self.grammar_bitmask_cpu[local_indices] = torch.from_numpy(
                bitmask[mask_rows]
            )
        self.require_structured_out_cpu[local_indices] = True

        return (
            self.require_structured_out_cpu[:padded_num_reqs].to(logits.device),
            self.grammar_bitmask_cpu[:padded_num_reqs].to(logits.device),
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
        bonus_bitmask, arange)`; the first two are None when `target_logits`
        is None.
        """
        padded_bonus_rows = bonus_logits.shape[0]
        self.grammar_bitmask_cpu[:padded_bonus_rows].zero_()
        self.require_structured_out_cpu[:padded_bonus_rows].zero_()

        padded_target_rows = 0
        target_row_starts = None
        if target_logits is not None:
            assert draft_lengths_cpu is not None
            padded_target_rows = target_logits.shape[0]
            self.target_grammar_bitmask_cpu[:padded_target_rows].zero_()
            self.require_structured_out_target_cpu[:padded_target_rows].zero_()
            # Chunk-local start row of each request's drafts in target_logits.
            target_row_starts = np.zeros(len(draft_lengths_cpu) + 1, dtype=np.int64)
            np.cumsum(draft_lengths_cpu, out=target_row_starts[1:])

        req_id_to_index = self.runner.input_batch.req_id_to_index
        bitmask = grammar_output.grammar_bitmask
        req_ids = grammar_output.structured_output_request_ids
        mask_stride = self._mask_stride(bitmask, req_ids)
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
                if draft_lengths_cpu[local_index] != num_drafts:
                    raise ValueError(
                        f"Draft lengths mismatch for request {req_id}: "
                        f"scheduler scheduled {num_drafts} drafts, but runner recorded "
                        f"{draft_lengths_cpu[local_index]} drafts."
                    )
                row = int(target_row_starts[local_index])
                self.target_grammar_bitmask_cpu[row : row + num_drafts] = (
                    torch.from_numpy(bitmask[mask_row : mask_row + num_drafts])
                )
                self.require_structured_out_target_cpu[row : row + num_drafts] = True
            # Bonus row.
            self.grammar_bitmask_cpu[local_index] = torch.from_numpy(
                bitmask[mask_row + num_drafts]
            )
            self.require_structured_out_cpu[local_index] = True

        if target_logits is not None:
            require_target = self.require_structured_out_target_cpu[
                :padded_target_rows
            ].to(bonus_logits.device)
            target_bitmask = self.target_grammar_bitmask_cpu[:padded_target_rows].to(
                bonus_logits.device
            )
        else:
            require_target = None
            target_bitmask = None
        return (
            require_target,
            target_bitmask,
            self.require_structured_out_cpu[:padded_bonus_rows].to(bonus_logits.device),
            self.grammar_bitmask_cpu[:padded_bonus_rows].to(bonus_logits.device),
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

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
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
