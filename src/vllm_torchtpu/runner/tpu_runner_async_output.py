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
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from vllm.v1.outputs import (
    AsyncModelRunnerOutput,
    KVConnectorOutput,
    LogprobsLists,
    LogprobsTensors,
    ModelRunnerOutput,
)

from vllm_torchtpu.compilation.decorators import tpu_compile
from vllm_torchtpu.compilation.owned_args import static_shape_args_owned
from vllm_torchtpu.spec_decode.utils import fit_rows

if TYPE_CHECKING:
    from vllm_torchtpu.runner.routed_experts import PendingRoutedExperts

INVALID_TOKEN_ID = -1


@dataclass
class LogprobsChunk:
    """One chunk's logprobs, one row per logits row.

    A verify chunk's logits hold, per request, one row per draft token and
    then its bonus row, so request `i`'s verify slots are rows
    `row_starts[i]`, `row_starts[i] + 1`, ... in slot order, and its accepted
    tokens are a prefix of them. A chunk without drafts, which includes every
    chunk of a step without speculative decoding, has one row per request
    (`row_starts[i] == i`). Rows are computed for every slot, accepted or
    not, and filtered on the host once the accepted counts are known.
    """

    # Device tensors until the async copy is issued, CPU tensors after.
    tensors: LogprobsTensors
    # [num_reqs] first logprobs row of each real request in the chunk.
    row_starts: np.ndarray


def logprobs_lists(
    chunks: list[LogprobsChunk],
    gen_lens: list[int] | None,
    max_num_cols: int | None = None,
) -> LogprobsLists:
    """Keep each request's generated rows, in request order.

    `gen_lens[i]` is request `i`'s number of generated tokens this step,
    counted across all chunks before any discard, as vLLM's rejection
    sampler does. `gen_lens=None` means each request generated one token:
    request `i` keeps row `row_starts[i]`, so a chunk without drafts keeps
    the first `n` of its bucketed rows (`n` = its number of requests), in
    chunk order, and `cu_num_generated_tokens` stays None. When `max_num_cols`
    is set, slice each host row to `[:max_num_cols]` so padded `logprob_token_ids`
    columns are dropped before vLLM's output processor decodes them.
    """
    parts = []
    offset = 0
    for chunk in chunks:
        n = len(chunk.row_starts)
        if gen_lens is None:
            rows = chunk.row_starts
        else:
            take = [
                np.arange(start, start + g, dtype=np.int64)
                for start, g in zip(chunk.row_starts, gen_lens[offset : offset + n])
            ]
            rows = np.concatenate(take) if take else np.zeros(0, dtype=np.int64)
        index = torch.as_tensor(rows, dtype=torch.int64)
        token_ids = chunk.tensors.logprob_token_ids[index]
        lps = chunk.tensors.logprobs[index]
        if max_num_cols is not None:
            token_ids = token_ids[:, :max_num_cols]
            lps = lps[:, :max_num_cols]
        parts.append(
            LogprobsTensors(
                logprob_token_ids=token_ids,
                logprobs=lps,
                selected_token_ranks=chunk.tensors.selected_token_ranks[index],
            )
        )
        offset += n
    cu_num_generated_tokens = None
    if gen_lens is not None:
        assert offset == len(gen_lens), (offset, len(gen_lens))
        cu_num_generated_tokens = np.concatenate(([0], np.cumsum(gen_lens))).tolist()
    return LogprobsTensors.cat(parts).tolists(cu_num_generated_tokens)


@dataclass
class AsyncTPUCopyState:
    """Async D2H copy state for sampled tokens.

    Per-chunk device tensors are kept at their bucketed (padded) shapes so
    each D2H copy hits a precompiled program. Host-side trim and concat
    happen lazily on `wait()` and produce a single contiguous CPU tensor
    matching the real (unpadded) request count.
    """

    chunks_cpu: list[torch.Tensor]
    chunk_real_lens: list[int]
    copy_ready_event: Any
    chunks_tpu: list[torch.Tensor] | None = None
    completed: bool = False
    _sampled_token_ids_cpu: torch.Tensor | None = None
    _sampled_token_ids_list: list[list[int]] | None = None
    # Step with logprobs requested: per-chunk logprobs, copied with the
    # tokens and cut to each request's rows in `get_output` (the accepted
    # rows in a spec-decode step).
    logprobs: list[LogprobsChunk] | None = None
    # Optional host-side column cap (`1 + max(max_requested_ids, max_topk_cols)`)
    # for padded `logprob_token_ids` steps; captured at sample time before async
    # batch mutation.
    logprobs_max_cols: int | None = None
    # Device sources of `logprobs`, kept alive until the copy lands.
    _logprobs_tpu: list[LogprobsTensors] | None = None

    @classmethod
    def from_device_chunks(
        cls,
        chunks_tpu: list[torch.Tensor],
        chunk_real_lens: list[int],
        logprobs: list[LogprobsChunk] | None = None,
        logprobs_max_cols: int | None = None,
    ) -> "AsyncTPUCopyState":
        assert len(chunks_tpu) == len(chunk_real_lens) and len(chunks_tpu) > 0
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
            logprobs_max_cols=logprobs_max_cols if logprobs else None,
            _logprobs_tpu=logprobs_tpu,
        )

    def fence_pending_device_work(self) -> None:
        """Re-arms the ready event behind everything enqueued on the device
        since the copy was issued. A torch.tpu.Event covers all work
        enqueued before it is recorded, so wait() then also proves that
        later work (a drafter's KV writes) has executed."""
        event = torch.tpu.Event()
        event.record()
        self.copy_ready_event = event

    def wait(self) -> None:
        if self.completed:
            return
        self.copy_ready_event.synchronize()
        self.chunks_tpu = None
        self._logprobs_tpu = None
        self.completed = True

    @property
    def sampled_token_ids_cpu(self) -> torch.Tensor:
        """Return the unpadded concatenated CPU tensor.

        Performed lazily after `wait()`; trims each bucketed chunk to its real
        length on the host (no device recompile).
        """
        if self._sampled_token_ids_cpu is None:
            trimmed = [t[:n] for t, n in zip(self.chunks_cpu, self.chunk_real_lens)]
            if len(trimmed) == 1:
                self._sampled_token_ids_cpu = trimmed[0]
            else:
                self._sampled_token_ids_cpu = torch.cat(trimmed, dim=0)
        return self._sampled_token_ids_cpu

    @property
    def sampled_token_ids_list(self) -> list[list[int]]:
        """Return the unpadded CPU token rows as nested Python lists (cached)."""
        if self._sampled_token_ids_list is None:
            t = self.sampled_token_ids_cpu
            if t.dim() == 1:
                t = t.unsqueeze(-1)
            self._sampled_token_ids_list = t.tolist()
        return self._sampled_token_ids_list


@dataclass
class AsyncPreResults:
    req_ids: list[str]
    next_tokens_tpu: torch.Tensor
    request_seq_lens: list[tuple[int, Any, int, str]]
    discard_sampled_tokens_req_indices: list[int]
    req_id_to_index_copy: dict[str, int]
    copy_state: AsyncTPUCopyState | None = None
    # Spec decode only: per-request rejected-draft count from this step, kept
    # on-device so the next step can correct its optimistically-advanced
    # positions/seq_lens. None for non-spec.
    spec_decode_num_rejected_tokens: torch.Tensor | None = None
    # Per-request draft count VERIFIED this step, keyed by request_seq_lens
    # index. Sizes the (1 + num_draft) output placeholders and their rollback;
    # it does not count proposals for the next step. Bootstrap/non-spec: 0 or
    # absent entry (None for an entirely non-spec result).
    num_draft_per_req: dict[int, int] | None = None
    # The decode carry's number for these results (decode_carry.tag_results),
    # so a carry can tell which step's rejected counts it saw. None while the
    # carry is off.
    decode_carry_seq: int | None = None

    def wait_for_copy(self) -> torch.Tensor | None:
        if self.copy_state is None:
            return None
        self.copy_state.wait()
        return self.copy_state.sampled_token_ids_cpu


class AsyncTPUModelRunnerOutput(AsyncModelRunnerOutput):
    """Holds asynchronous model output specifically from a TPU runner."""

    def __init__(
        self,
        model_runner_output: ModelRunnerOutput,
        copy_state: AsyncTPUCopyState | None,
        discard_sampled_tokens_req_indices: list[int],
        routed_experts: "PendingRoutedExperts | None" = None,
    ):
        self._model_runner_output: ModelRunnerOutput = model_runner_output
        self.copy_state = copy_state
        self.discard_sampled_tokens_req_indices = discard_sampled_tokens_req_indices
        self.routed_experts = routed_experts

    def get_output(self) -> ModelRunnerOutput:
        output = self._get_sampled_output()
        if self.routed_experts is not None:
            output.aux_output_connector_output = self.routed_experts.process_output(
                output.sampled_token_ids
            )
        return output

    def _get_sampled_output(self) -> ModelRunnerOutput:
        if self.copy_state is None:
            self._model_runner_output.sampled_token_ids = []
            return self._model_runner_output

        self.copy_state.wait()
        selected_token_ids = self.copy_state.sampled_token_ids_cpu
        if selected_token_ids.numel() == 0:
            self._model_runner_output.sampled_token_ids = []
            return self._model_runner_output
        if selected_token_ids.dim() == 1:
            selected_token_ids = selected_token_ids.unsqueeze(-1)

        max_gen_len = selected_token_ids.shape[-1]
        raw_rows = self.copy_state.sampled_token_ids_list
        if max_gen_len == 1:
            valid_sampled_token_ids = [row[:] for row in raw_rows]
        else:
            invalid = INVALID_TOKEN_ID
            valid_sampled_token_ids = [
                [tok for tok in row if tok != invalid] for row in raw_rows
            ]
        if self.copy_state.logprobs:
            # Generated rows per request, counted before any discard.
            gen_lens = (
                None
                if max_gen_len == 1
                else [len(row) for row in valid_sampled_token_ids]
            )
            self._model_runner_output.logprobs = logprobs_lists(
                self.copy_state.logprobs,
                gen_lens,
                max_num_cols=self.copy_state.logprobs_max_cols,
            )
        for i in self.discard_sampled_tokens_req_indices:
            valid_sampled_token_ids[i].clear()

        self._model_runner_output.sampled_token_ids = valid_sampled_token_ids
        return self._model_runner_output

    def get_kv_connector_output(self) -> KVConnectorOutput | None:
        """Get the KV connector output for this async output."""
        return self._model_runner_output.kv_connector_output


def assemble_spec_next_tokens(
    next_tokens: torch.Tensor, drafts: torch.Tensor, num_reqs: int | None = None
) -> torch.Tensor:
    """Async substitution source for speculative decoding.

    Per request the next verify step consumes ``[bonus, draft_1, ..., draft_K]``:
    the bonus is this step's last verified token (the continuation), the drafts
    are this step's proposal. Returns them packed row-major and flattened to
    ``[num_reqs * (1 + K)]`` — the layout the substitution index builder
    addresses as ``req_idx * (1 + K) + j`` (bonus at ``j == 0``).

    Args:
        next_tokens: rejection-sampler output ``[>=num_reqs, K+1]`` (accepted
            prefix + bonus, padded with INVALID_TOKEN_ID); the bonus is the last
            non-padding column of each row.
        drafts: device proposer output ``[>=num_reqs, K]``.
        num_reqs: slice both inputs to this many rows, or None to keep the
            bucketed rows (the runner's choice: the padded tail is never
            addressed, and an exact slice would compile a program per count).
    """
    if num_reqs is not None:
        next_tokens = next_tokens[:num_reqs]
        drafts = drafts[:num_reqs]
    nt = next_tokens
    # Last non-padding column per row is the bonus.
    last_valid_col = (nt != INVALID_TOKEN_ID).sum(dim=1).clamp(min=1) - 1
    bonus = nt.gather(1, last_valid_col.unsqueeze(1))  # [num_reqs, 1]
    src = torch.cat([bonus.to(drafts.dtype), drafts], dim=1)  # [num_reqs, 1+K]
    return src.reshape(-1)  # [num_reqs * (1 + K)]


def subtract_num_rejected_tokens(
    seq_lens: torch.Tensor,
    positions: torch.Tensor,
    num_rejected: torch.Tensor,
    seq_lens_subtract_indices: torch.Tensor,
    positions_subtract_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Remove the previous async step's per-request rejected-token over-count.

    In async spec decode the host advances ``num_computed_tokens`` optimistically,
    assuming *every* speculative draft was accepted. The real acceptance is only known
    on-device, so this subtracts the actual per-request rejection count here —
    on-device, before the verify forward.

    Args:
        seq_lens: ``[num_reqs]`` optimistic sequence lengths.
        positions: ``[total_tokens]`` (or ``[3, total_tokens]`` mrope)
            optimistic positions.
        num_rejected: ``[num_placeholder_reqs]`` rejection count per source index.
        seq_lens_subtract_indices: ``[num_reqs]`` index into ``num_rejected`` for
            each seq_lens slot, ``-1`` to leave it unchanged.
        positions_subtract_indices: ``[total_tokens]`` index into ``num_rejected``
            for each position slot, ``-1`` to leave it unchanged.
    """
    zero = num_rejected.new_zeros(())
    seq_subtract = torch.where(
        seq_lens_subtract_indices >= 0,
        num_rejected[seq_lens_subtract_indices.clamp(min=0)],
        zero,
    )
    seq_lens = seq_lens - seq_subtract

    pos_subtract = torch.where(
        positions_subtract_indices >= 0,
        num_rejected[positions_subtract_indices.clamp(min=0)],
        zero,
    )
    if positions.ndim == 2:  # mrope (out of text-MVP scope; kept for parity)
        pos_subtract = pos_subtract.unsqueeze(0)
    positions = positions - pos_subtract
    return seq_lens, positions


def extract_draft_token_ids(
    input_ids: torch.Tensor,
    logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
) -> torch.Tensor:
    """Gather the draft tokens the target just verified, from the (post-async-
    substitution) device ``input_ids``.
    """
    return input_ids[logits_indices[target_logits_indices + 1]]


# The async-spec glue around the verify forward, compiled on TPU so each is one
# program keyed on its input shapes alone (as eager ops, torch-tpu fuses them
# with whatever the step dispatches around them). Both read the step's token
# axis, so the runner's `_precompile_async_spec_glue` warms every token bucket
# against every request-side shape they can see: the real spec-decode warmup
# pairs large token buckets with only one request count, and a mid-serving
# compile allocates HBM scratch. Other devices run the eager functions.
_subtract_num_rejected_tokens_tpu = tpu_compile(subtract_num_rejected_tokens)
_extract_draft_token_ids_tpu = tpu_compile(extract_draft_token_ids)


def compiled_subtract_num_rejected_tokens(
    seq_lens: torch.Tensor,
    positions: torch.Tensor,
    num_rejected: torch.Tensor,
    seq_lens_subtract_indices: torch.Tensor,
    positions_subtract_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`subtract_num_rejected_tokens`, as one compiled program on TPU."""
    fn = (
        _subtract_num_rejected_tokens_tpu
        if positions.device.type == "tpu"
        else subtract_num_rejected_tokens
    )
    return fn(
        seq_lens,
        positions,
        num_rejected,
        seq_lens_subtract_indices,
        positions_subtract_indices,
    )


def _subtract_rejected_packed(
    seq_lens_positions: torch.Tensor,
    num_seq: int,
    num_rejected: torch.Tensor,
    seq_lens_subtract_indices: torch.Tensor,
    positions_subtract_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`subtract_num_rejected_tokens` on seq_lens and (1-D) positions
    uploaded as one tensor, ``[seq_lens (num_seq), positions]``."""
    return subtract_num_rejected_tokens(
        seq_lens_positions[:num_seq],
        seq_lens_positions[num_seq:],
        num_rejected,
        seq_lens_subtract_indices,
        positions_subtract_indices,
    )


_subtract_rejected_packed_tpu = tpu_compile(_subtract_rejected_packed)


def compiled_subtract_rejected_packed(
    seq_lens_positions: torch.Tensor,
    num_seq: int,
    num_rejected: torch.Tensor,
    seq_lens_subtract_indices: torch.Tensor,
    positions_subtract_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`compiled_subtract_num_rejected_tokens` for 1-D positions packed
    behind seq_lens (one host-to-device transfer instead of two); same
    values, as one compiled program on TPU."""
    fn = (
        _subtract_rejected_packed_tpu
        if seq_lens_positions.device.type == "tpu"
        else _subtract_rejected_packed
    )
    return fn(
        seq_lens_positions,
        num_seq,
        num_rejected,
        seq_lens_subtract_indices,
        positions_subtract_indices,
    )


def compiled_extract_draft_token_ids(
    input_ids: torch.Tensor,
    logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
) -> torch.Tensor:
    """`extract_draft_token_ids`, as one compiled program on TPU."""
    fn = (
        _extract_draft_token_ids_tpu
        if input_ids.device.type == "tpu"
        else extract_draft_token_ids
    )
    return fn(input_ids, logits_indices, target_logits_indices)


# Earlier names of the two helpers above, for later PRs of this stack: #3481
# imports and calls both, and #3115's tests look up the first one by name.
# TODO: remove these once #3115 and #3481 use the names above.
_compiled_subtract_num_rejected_tokens = compiled_subtract_num_rejected_tokens
_compiled_extract_draft_token_ids = compiled_extract_draft_token_ids


# The decode carry's program (runner/decode_carry.py). It runs only on the
# carried steps of an engine whose `tpu_draft_path.decode_carry` holds; every
# other step, and every other engine, takes the unfused subtraction above and
# execute_model's substitution. Its body is #3481's original fused
# subtract-and-substitute program, whose seq_lens and positions are separate
# tensors, so M-RoPE's [3, N] positions take it too:
# `subtract_num_rejected_tokens` subtracts each request's count from all three
# rows.
def subtract_and_substitute_placeholder_token(
    seq_lens: torch.Tensor,
    positions: torch.Tensor,
    num_rejected: torch.Tensor,
    seq_lens_subtract_indices: torch.Tensor,
    positions_subtract_indices: torch.Tensor,
    input_ids: torch.Tensor,
    substitution_indices: torch.Tensor,
    next_tokens_tpu: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused rejected-draft subtraction and placeholder token substitution."""
    seq_lens, positions = subtract_num_rejected_tokens(
        seq_lens,
        positions,
        num_rejected,
        seq_lens_subtract_indices,
        positions_subtract_indices,
    )
    token_in_tpu_cur_input_indices = substitution_indices[0]
    token_in_tpu_pre_next_tokens_indices = substitution_indices[1]
    mask = token_in_tpu_pre_next_tokens_indices > -1
    safe_idx = torch.clamp_min(token_in_tpu_pre_next_tokens_indices, 0)
    new_token_values = next_tokens_tpu.reshape(-1)[safe_idx].to(input_ids.dtype)
    original_values = input_ids[token_in_tpu_cur_input_indices]
    update_values = torch.where(mask, new_token_values, original_values)
    input_ids = input_ids.scatter(0, token_in_tpu_cur_input_indices, update_values)
    return seq_lens, positions, input_ids


def subtract_and_substitute_draft_token_ids(
    seq_lens: torch.Tensor,
    positions: torch.Tensor,
    num_rejected: torch.Tensor,
    seq_lens_subtract_indices: torch.Tensor,
    positions_subtract_indices: torch.Tensor,
    input_ids: torch.Tensor,
    substitution_indices: torch.Tensor,
    next_tokens_tpu: torch.Tensor,
    logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused rejected-draft subtraction, placeholder token substitution, and
    draft token extraction in a single compiled TPU graph.
    """
    seq_lens, positions, input_ids = subtract_and_substitute_placeholder_token(
        seq_lens,
        positions,
        num_rejected,
        seq_lens_subtract_indices,
        positions_subtract_indices,
        input_ids,
        substitution_indices,
        next_tokens_tpu,
    )
    draft_token_ids = extract_draft_token_ids(
        input_ids, logits_indices, target_logits_indices
    )
    return seq_lens, positions, input_ids, draft_token_ids


def carry_subtract_and_substitute_draft_token_ids(
    seq_lens_prev: torch.Tensor,
    positions_prev: torch.Tensor,
    step_delta: int,
    num_rejected: torch.Tensor,
    seq_lens_subtract_indices: torch.Tensor,
    positions_subtract_indices: torch.Tensor,
    input_ids_prev: torch.Tensor,
    substitution_indices: torch.Tensor,
    next_tokens_tpu: torch.Tensor,
    logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Steady-state form of `subtract_and_substitute_draft_token_ids` that needs
    no host upload of seq_lens / positions / input_ids.

    Inputs are the previous step's corrected device tensors. In steady async
    spec decode (same requests, same 1+K tokens each, the host's optimistic
    counts advanced by exactly `step_delta` minus the previous step's rejected
    count, which the runner checks on the host before taking this path), the
    host's next optimistic values equal `prev + step_delta` on every slot the
    subtraction touches (index >= 0); the other slots (padding) keep their
    values, which the host also left unchanged. Every real input slot is
    substituted from `next_tokens_tpu`, so `input_ids_prev` only supplies the
    (zero) padding. The result is bit-identical to uploading the host values
    and calling `subtract_and_substitute_draft_token_ids`.
    """
    zero_s = seq_lens_prev.new_zeros(())
    seq_lens = seq_lens_prev + torch.where(
        seq_lens_subtract_indices >= 0, zero_s + step_delta, zero_s
    )
    zero_p = positions_prev.new_zeros(())
    pos_add = torch.where(positions_subtract_indices >= 0, zero_p + step_delta, zero_p)
    if positions_prev.ndim == 2:
        pos_add = pos_add.unsqueeze(0)
    positions = positions_prev + pos_add
    return subtract_and_substitute_draft_token_ids(
        seq_lens,
        positions,
        num_rejected,
        seq_lens_subtract_indices,
        positions_subtract_indices,
        input_ids_prev,
        substitution_indices,
        next_tokens_tpu,
        logits_indices,
        target_logits_indices,
    )


_carry_subtract_and_substitute_draft_token_ids_tpu = static_shape_args_owned(
    tpu_compile(carry_subtract_and_substitute_draft_token_ids)
)


def compiled_carry_subtract_and_substitute_draft_token_ids(
    *args: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """`carry_subtract_and_substitute_draft_token_ids`, as one compiled program
    on TPU (the carried positions are the second argument)."""
    fn = (
        _carry_subtract_and_substitute_draft_token_ids_tpu
        if args[1].device.type == "tpu"
        else carry_subtract_and_substitute_draft_token_ids
    )
    return fn(*args)


def compute_num_rejected(
    next_tokens: torch.Tensor, num_draft: torch.Tensor
) -> torch.Tensor:
    """Per-request rejected-draft count from the rejection output, on-device.

    Args:
        next_tokens: rejection output ``[>=num_reqs, K+1]`` padded with
            INVALID_TOKEN_ID.
        num_draft: ``[num_reqs]`` scheduled draft count per request.
    """
    num_reqs = num_draft.shape[0]
    num_valid = (next_tokens[:num_reqs] != INVALID_TOKEN_ID).sum(dim=1)
    return (num_draft - num_valid + 1).clamp(min=0).to(torch.int32)


@static_shape_args_owned
@tpu_compile
def _compiled_pad_non_spec_next_tokens(
    selected: torch.Tensor,
    k: int,
) -> torch.Tensor:
    col0 = selected.reshape(-1, 1).to(torch.int32)
    return torch.nn.functional.pad(col0, (0, k), value=INVALID_TOKEN_ID)


def _pad_to(t: torch.Tensor, length: int) -> torch.Tensor:
    """`t` zero-padded along dim 0 to `length` (never cut)."""
    if t.shape[0] < length:
        return torch.nn.functional.pad(t, (0, length - t.shape[0]))
    return t


def assemble_spec_source_and_rejected(
    next_tokens: torch.Tensor,
    drafts: torch.Tensor,
    draft_lengths: torch.Tensor,
    rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One chunk's async-spec source and rejected counts, parked as
    `TPUModelRunner._park_async_spec_source` parks them.

    `next_tokens` ``[B, K+1]`` holds the chunk's bucketed rows and
    `draft_lengths` their scheduled draft counts (cut or padded to ``B``);
    `drafts` ``[D, K]`` is the drafter's padded block, cut or padded to ``B``
    rows. Returns the ``[bonus, draft_1..K]`` source padded to
    ``rows * (1+K)`` and the counts padded to ``rows``, the values
    `assemble_spec_next_tokens` and `compute_num_rejected` give for the
    chunk's rows.
    """
    b, k = next_tokens.shape[0], drafts.shape[1]
    src = assemble_spec_next_tokens(next_tokens, fit_rows(drafts, b))
    num_rejected = compute_num_rejected(next_tokens, fit_rows(draft_lengths, b))
    return _pad_to(src, rows * (1 + k)), _pad_to(num_rejected, rows)


def assemble_two_chunks_spec_source_and_rejected(
    nt0: torch.Tensor,
    drafts0: torch.Tensor,
    dl0: torch.Tensor,
    nt1: torch.Tensor,
    drafts1: torch.Tensor,
    dl1: torch.Tensor,
    rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`assemble_spec_source_and_rejected` for a two-chunk step: chunk 0 at
    request rows ``[0, B0)`` and chunk 1 at ``[B0, B0 + B1)``, so neither chunk
    is cut to its real request count. Requires ``B0 + B1 <= rows``."""
    k = drafts0.shape[1]
    src = torch.cat(
        [
            assemble_spec_next_tokens(nt0, fit_rows(drafts0, nt0.shape[0])),
            assemble_spec_next_tokens(nt1, fit_rows(drafts1, nt1.shape[0])),
        ]
    )
    num_rejected = torch.cat(
        [
            compute_num_rejected(nt0, fit_rows(dl0, nt0.shape[0])),
            compute_num_rejected(nt1, fit_rows(dl1, nt1.shape[0])),
        ]
    )
    return _pad_to(src, rows * (1 + k)), _pad_to(num_rejected, rows)


def assemble_prefill_bootstrap_source(
    selected_tokens: torch.Tensor, drafts: torch.Tensor, rows: int
) -> torch.Tensor:
    """The prefill bootstrap's source: each row's sampled token
    (`selected_tokens` ``[B, 1]``) and the drafter's padded drafts (cut or
    padded to ``B`` rows), packed ``[token, draft_1..K]`` and padded to
    ``rows * (1+K)``."""
    b, k = selected_tokens.shape[0], drafts.shape[1]
    drafts_b = fit_rows(drafts, b)
    src = torch.cat([selected_tokens.reshape(b, 1).to(drafts_b.dtype), drafts_b], 1)
    return _pad_to(src.reshape(-1), rows * (1 + k))


# One compiled program each, so the async-spec assembly of a bucketed drafter's
# step is one launch at its bucketed shapes, whatever the real request count.
# The runner's `_precompile_async_spec_assembly` warms every shape serving
# reaches.
_compiled_assemble_spec_and_rejected = static_shape_args_owned(
    tpu_compile(assemble_spec_source_and_rejected)
)
_compiled_assemble_two_chunks_spec_and_rejected = static_shape_args_owned(
    tpu_compile(assemble_two_chunks_spec_source_and_rejected)
)
_compiled_assemble_prefill_bootstrap = static_shape_args_owned(
    tpu_compile(assemble_prefill_bootstrap_source)
)
