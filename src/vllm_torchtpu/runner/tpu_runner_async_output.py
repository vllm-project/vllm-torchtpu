# SPDX-License-Identifier: Apache-2.0
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from vllm.v1.outputs import (
    AsyncModelRunnerOutput,
    KVConnectorOutput,
    LogprobsLists,
    LogprobsTensors,
    ModelRunnerOutput,
)

from vllm_torchtpu.compilation.direct_call import tpu_compile
from vllm_torchtpu.layers.core import table_lookup

INVALID_TOKEN_ID = -1


@dataclass
class SpecLogprobsChunk:
    """One chunk's logprobs in a spec-decode step, one row per logits row.

    A verify chunk's logits hold, per request, one row per draft token and
    then its bonus row, so request `i`'s verify slots are rows
    `row_starts[i]`, `row_starts[i] + 1`, ... in slot order, and its accepted
    tokens are a prefix of them. A chunk without drafts has one row per
    request (`row_starts[i] == i`). Rows are computed for every slot, accepted
    or not, and filtered on the host once the accepted counts are known.
    """

    # Device tensors until the async copy is issued, CPU tensors after.
    tensors: LogprobsTensors
    # [num_reqs] first logprobs row of each real request in the chunk.
    row_starts: np.ndarray


def spec_logprobs_lists(
    chunks: list[SpecLogprobsChunk], gen_lens: list[int]
) -> LogprobsLists:
    """Keep each request's accepted rows, in request order.

    `gen_lens[i]` is request `i`'s number of generated tokens this step,
    counted across all chunks before any discard, as vLLM's rejection
    sampler does.
    """
    ids, lps, ranks = [], [], []
    offset = 0
    for chunk in chunks:
        n = len(chunk.row_starts)
        take = [
            np.arange(start, start + g, dtype=np.int64)
            for start, g in zip(chunk.row_starts, gen_lens[offset : offset + n])
        ]
        rows = np.concatenate(take) if take else np.zeros(0, dtype=np.int64)
        ids.append(chunk.tensors.logprob_token_ids.numpy()[rows])
        lps.append(chunk.tensors.logprobs.numpy()[rows])
        ranks.append(chunk.tensors.selected_token_ranks.numpy()[rows])
        offset += n
    assert offset == len(gen_lens), (offset, len(gen_lens))
    return LogprobsLists(
        logprob_token_ids=np.concatenate(ids),
        logprobs=np.concatenate(lps),
        sampled_token_ranks=np.concatenate(ranks),
        cu_num_generated_tokens=np.concatenate(([0], np.cumsum(gen_lens))).tolist(),
    )


def split_valid_token_ids(
    token_ids_cpu: torch.Tensor,
) -> tuple[list[list[int]], list[int]]:
    """Each row's tokens with the INVALID_TOKEN_ID padding dropped, and their counts.

    One numpy pass over the [num_reqs, 1 + K] host copy: the equivalent torch
    mask / sum / split / per-row tolist costs ~0.3 ms per step on the host.
    """
    rows = token_ids_cpu.numpy()
    valid = rows != INVALID_TOKEN_ID
    flat = rows[valid].tolist()
    gen_lens = valid.sum(axis=1).tolist()
    out, start = [], 0
    for n in gen_lens:
        out.append(flat[start : start + n])
        start += n
    return out, gen_lens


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
    # Spec-decode step with logprobs requested: per-chunk logprobs, copied
    # with the tokens and filtered to the accepted rows in `get_output`.
    spec_logprobs: list[SpecLogprobsChunk] | None = None
    # Device sources of `spec_logprobs`, kept alive until the copy lands.
    _spec_logprobs_tpu: list[LogprobsTensors] | None = None

    @classmethod
    def from_device_chunks(
        cls,
        chunks_tpu: list[torch.Tensor],
        chunk_real_lens: list[int],
        spec_logprobs: list[SpecLogprobsChunk] | None = None,
    ) -> "AsyncTPUCopyState":
        assert len(chunks_tpu) == len(chunk_real_lens) and len(chunks_tpu) > 0
        chunks_cpu = [t.to("cpu", non_blocking=True) for t in chunks_tpu]
        spec_logprobs_tpu = None
        if spec_logprobs:
            spec_logprobs_tpu = [c.tensors for c in spec_logprobs]
            spec_logprobs = [
                SpecLogprobsChunk(c.tensors.to_cpu_nonblocking(), c.row_starts)
                for c in spec_logprobs
            ]
        copy_ready_event = torch.tpu.Event()
        copy_ready_event.record()
        return cls(
            chunks_cpu=chunks_cpu,
            chunk_real_lens=chunk_real_lens,
            copy_ready_event=copy_ready_event,
            chunks_tpu=chunks_tpu,
            spec_logprobs=spec_logprobs or None,
            _spec_logprobs_tpu=spec_logprobs_tpu,
        )

    def wait(self) -> None:
        if self.completed:
            return
        self.copy_ready_event.synchronize()
        self.chunks_tpu = None
        self._spec_logprobs_tpu = None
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
        finished_recving_poll: Callable[[], set[str]] | None = None,
    ):
        self._model_runner_output: ModelRunnerOutput = model_runner_output
        self.copy_state = copy_state
        self.discard_sampled_tokens_req_indices = discard_sampled_tokens_req_indices
        # KV loads finished since the step was dispatched ride this output
        # (TPURaidenConnectorWorker.take_finished_recving).
        self._finished_recving_poll = finished_recving_poll

    def get_output(self) -> ModelRunnerOutput:
        output = self._materialize()
        if self._finished_recving_poll is not None:
            recving = self._finished_recving_poll()
            if recving:
                kv_output = output.kv_connector_output
                if kv_output is None:
                    output.kv_connector_output = KVConnectorOutput(
                        finished_recving=recving
                    )
                else:
                    kv_output.finished_recving = (
                        set(kv_output.finished_recving or ()) | recving
                    )
        return output

    def _materialize(self) -> ModelRunnerOutput:
        num_reqs = len(self._model_runner_output.req_ids)
        if self.copy_state is None:
            if (
                num_reqs > 0
                and len(self.discard_sampled_tokens_req_indices) == num_reqs
            ):
                self._model_runner_output.sampled_token_ids = [
                    [] for _ in range(num_reqs)
                ]
            else:
                self._model_runner_output.sampled_token_ids = []
            return self._model_runner_output

        if (
            not self.copy_state.spec_logprobs
            and num_reqs > 0
            and len(self.discard_sampled_tokens_req_indices) == num_reqs
        ):
            self._model_runner_output.sampled_token_ids = [[] for _ in range(num_reqs)]
            return self._model_runner_output

        self.copy_state.wait()
        selected_token_ids = self.copy_state.sampled_token_ids_cpu
        if selected_token_ids.numel() == 0:
            self._model_runner_output.sampled_token_ids = []
            return self._model_runner_output
        if selected_token_ids.dim() == 1:
            selected_token_ids = selected_token_ids.unsqueeze(-1)

        max_gen_len = selected_token_ids.shape[-1]
        if max_gen_len == 1:
            valid_sampled_token_ids = selected_token_ids.tolist()
            for i in self.discard_sampled_tokens_req_indices:
                valid_sampled_token_ids[i].clear()
        else:
            valid_sampled_token_ids, gen_lens = split_valid_token_ids(
                selected_token_ids
            )
            if self.copy_state.spec_logprobs:
                self._model_runner_output.logprobs = spec_logprobs_lists(
                    self.copy_state.spec_logprobs, gen_lens
                )
            for i in self.discard_sampled_tokens_req_indices:
                valid_sampled_token_ids[i].clear()

        self._model_runner_output.sampled_token_ids = valid_sampled_token_ids
        return self._model_runner_output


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


def _take_rejected(num_rejected: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """``num_rejected[indices]``, zero where ``indices`` is -1."""
    looked_up = table_lookup.take(num_rejected, indices.clamp(min=0))
    return torch.where(indices >= 0, looked_up, num_rejected.new_zeros(()))


def _subtract_num_rejected_tokens_lookup(
    seq_lens: torch.Tensor,
    positions: torch.Tensor,
    num_rejected: torch.Tensor,
    seq_lens_subtract_indices: torch.Tensor,
    positions_subtract_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    pos_subtract = _take_rejected(num_rejected, positions_subtract_indices)
    if positions.ndim == 2:
        pos_subtract = pos_subtract.unsqueeze(0)
    return (
        seq_lens - _take_rejected(num_rejected, seq_lens_subtract_indices),
        positions - pos_subtract,
    )


def _spec_chunk_next_inputs(
    next_tokens: torch.Tensor,
    drafts: torch.Tensor,
    num_draft: torch.Tensor,
    rows: int,
    num_reqs: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm_torchtpu.spec_decode.utils import fit_rows

    src = assemble_spec_next_tokens(next_tokens, fit_rows(drafts, rows), num_reqs)
    num_rejected = compute_num_rejected(next_tokens, fit_rows(num_draft, rows))
    return src, num_rejected


_subtract_num_rejected_tokens_lookup_compiled = tpu_compile(
    _subtract_num_rejected_tokens_lookup
)
_spec_chunk_next_inputs_compiled = tpu_compile(_spec_chunk_next_inputs)


def subtract_num_rejected_tokens_fused(
    seq_lens: torch.Tensor,
    positions: torch.Tensor,
    num_rejected: torch.Tensor,
    seq_lens_subtract_indices: torch.Tensor,
    positions_subtract_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`subtract_num_rejected_tokens`, bit-identical, as one program on TPU.

    Eagerly it is a program per op, and its gathers from the per-request table
    lower to scalar select chains (see layers/core/table_lookup.py).
    """
    fn = (
        _subtract_num_rejected_tokens_lookup_compiled
        if seq_lens.device.type == "tpu"
        else _subtract_num_rejected_tokens_lookup
    )
    return fn(
        seq_lens,
        positions,
        num_rejected,
        seq_lens_subtract_indices,
        positions_subtract_indices,
    )


def spec_chunk_next_inputs(
    next_tokens: torch.Tensor,
    drafts: torch.Tensor,
    num_draft: torch.Tensor,
    rows: int,
    num_reqs: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One chunk's substitution source and rejected counts, as one program on TPU.

    Equals ``assemble_spec_next_tokens(next_tokens, fit_rows(drafts, rows),
    num_reqs)`` and ``compute_num_rejected(next_tokens, fit_rows(num_draft,
    rows))``.
    """
    fn = (
        _spec_chunk_next_inputs_compiled
        if next_tokens.device.type == "tpu"
        else _spec_chunk_next_inputs
    )
    return fn(next_tokens, drafts, num_draft, rows, num_reqs)


def _extract_draft_token_ids(
    input_ids: torch.Tensor,
    logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
) -> torch.Tensor:
    return input_ids[logits_indices[target_logits_indices + 1]]


_extract_draft_token_ids_compiled = tpu_compile(_extract_draft_token_ids)


def extract_draft_token_ids(
    input_ids: torch.Tensor,
    logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
    compiled: bool = False,
) -> torch.Tensor:
    """Gather the draft tokens the target just verified, from the (post-async-
    substitution) device ``input_ids``.

    ``compiled`` runs the gathers as one program, for shapes the caller
    compiled at startup; otherwise they run as eager ops.
    """
    fn = (
        _extract_draft_token_ids_compiled
        if compiled and input_ids.device.type == "tpu"
        else _extract_draft_token_ids
    )
    return fn(input_ids, logits_indices, target_logits_indices)


def substitute_placeholder_tokens_(
    input_ids: torch.Tensor,
    dst_indices: torch.Tensor,
    src_indices: torch.Tensor,
    next_tokens: torch.Tensor,
) -> torch.Tensor:
    """Write ``next_tokens[src_indices[i]]`` into slot ``dst_indices[i]`` of
    ``input_ids`` in place, leaving the slots whose source is -1 unchanged.

    ``dst_indices`` is a permutation of ``input_ids``' slots (see
    ``TPUModelRunner._apply_async_token_substitution``), so the program is
    shape-only and does not recompile when the active count changes.
    """
    assert input_ids.shape[0] == dst_indices.shape[0] == src_indices.shape[0]
    mask = src_indices > -1
    # clamp_min(0) gives a safe in-range gather index for the -1 sentinel
    # slots; their gathered values are discarded by `mask` in `where`.
    safe_idx = torch.clamp_min(src_indices, 0)
    new_token_values = next_tokens[safe_idx].to(input_ids.dtype)
    original_values = input_ids[dst_indices]
    update_values = torch.where(mask, new_token_values, original_values)
    input_ids.scatter_(0, dst_indices, update_values)
    return input_ids


def spec_decode_step_layout(num_tokens: int, num_reqs: int) -> dict[str, slice]:
    """Where each field of a verify step's packed int32 upload sits.

    ``num_tokens`` is the step's token bucket, ``num_reqs`` its request bucket.
    """
    sizes = (
        ("input_ids", num_tokens),
        ("positions", num_tokens),
        ("seq_lens", num_reqs),
        ("seq_lens_subtract_indices", num_reqs),
        ("positions_subtract_indices", num_tokens),
        ("query_start_loc", num_reqs + 1),
        ("request_distribution", 3),
        ("substitution_dst", num_tokens),
        ("substitution_src", num_tokens),
    )
    layout, start = {}, 0
    for name, size in sizes:
        layout[name] = slice(start, start + size)
        start += size
    return layout


def _build_spec_decode_step_inputs(
    packed: torch.Tensor,
    next_tokens: torch.Tensor,
    num_rejected: torch.Tensor,
    num_tokens: int,
    num_reqs: int,
) -> tuple[torch.Tensor, ...]:
    field = {
        name: packed[where]
        for name, where in spec_decode_step_layout(num_tokens, num_reqs).items()
    }
    seq_lens, positions = _subtract_num_rejected_tokens_lookup(
        field["seq_lens"],
        field["positions"],
        num_rejected,
        field["seq_lens_subtract_indices"],
        field["positions_subtract_indices"],
    )
    input_ids = substitute_placeholder_tokens_(
        field["input_ids"].clone(),
        field["substitution_dst"],
        field["substitution_src"],
        next_tokens,
    )
    return (
        input_ids,
        positions,
        seq_lens,
        field["query_start_loc"].clone(),
        field["request_distribution"].clone(),
    )


_build_spec_decode_step_inputs_compiled = tpu_compile(_build_spec_decode_step_inputs)


def build_spec_decode_step_inputs(
    packed: torch.Tensor,
    next_tokens: torch.Tensor,
    num_rejected: torch.Tensor,
    num_tokens: int,
    num_reqs: int,
) -> tuple[torch.Tensor, ...]:
    """A verify step's device inputs from one packed upload, as one program.

    ``packed`` holds the int32 fields of ``spec_decode_step_layout``. Returns
    ``(input_ids, positions, seq_lens, query_start_loc, request_distribution)``:
    the step's token ids with the previous step's tokens substituted
    (``substitute_placeholder_tokens_``), positions and sequence lengths less
    the previous step's rejected drafts (``subtract_num_rejected_tokens_fused``)
    and the attention bounds. Each equals what those calls give on separately
    uploaded fields. Its shapes are the token bucket, the request bucket, the
    previous step's padded request count (``num_rejected``) and the bounded
    source length (``next_tokens``), which TPUModelRunner precompiles.
    """
    fn = (
        _build_spec_decode_step_inputs_compiled
        if packed.device.type == "tpu"
        else _build_spec_decode_step_inputs
    )
    return fn(packed, next_tokens, num_rejected, num_tokens, num_reqs)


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
