# SPDX-License-Identifier: Apache-2.0
import threading
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np
import torch
from vllm.v1.outputs import (
    AsyncModelRunnerOutput,
    LogprobsLists,
    LogprobsTensors,
    ModelRunnerOutput,
)

from vllm_torchtpu import envs
from vllm_torchtpu.runner import gc_at_waits
from vllm_torchtpu.runner import kvl_inwait

INVALID_TOKEN_ID = -1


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


# VLLM_TPU_PINNED_TOKEN_COPY: per (shape, dtype) a ring of preallocated pinned
# host buffers the sampled tokens are copied into, instead of a fresh pageable
# tensor whose pages the driver would have to pin and map on every step. A
# buffer is reused after _PINNED_RING steps; `sampled_token_ids_cpu` copies out
# of it at wait time, well within that window.
_early_flush_logged = False


def _log_early_flush() -> None:
    global _early_flush_logged
    _early_flush_logged = True
    from vllm_torchtpu.logger import init_logger

    init_logger(__name__).info(
        "VLLM_TPU_TOKEN_COPY_EARLY_FLUSH: sampled-token chunks are materialized "
        "before their D2H copy"
    )


_PINNED_RING = 8
_pinned: dict[tuple[tuple[int, ...], torch.dtype], list[Any]] = {}


def _pinned_buffer(like: torch.Tensor) -> torch.Tensor:
    key = (tuple(like.shape), like.dtype)
    entry = _pinned.get(key)
    if entry is None:
        entry = _pinned[key] = [[], 0]
    buffers = cast(list[torch.Tensor], entry[0])
    turn = cast(int, entry[1])
    if len(buffers) < _PINNED_RING:
        buffers.append(torch.empty(like.shape, dtype=like.dtype, pin_memory=True))
        out = buffers[-1]
    else:
        out = buffers[turn % _PINNED_RING]
    entry[1] = turn + 1
    return out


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
    # The chunks live in reused pinned buffers (VLLM_TPU_PINNED_TOKEN_COPY).
    pinned: bool = False
    # VLLM_TPU_SERIALIZE_COPY_WAIT: the worker's async-output thread
    # (get_output) and its main thread (the deferred previous-results wait)
    # can wait on the same state at once; the lock lets only one synchronize.
    _wait_lock: threading.Lock = field(
        default_factory=threading.Lock, repr=False, compare=False
    )

    @classmethod
    def from_device_chunks(
        cls,
        chunks_tpu: list[torch.Tensor],
        chunk_real_lens: list[int],
        spec_logprobs: list[SpecLogprobsChunk] | None = None,
    ) -> "AsyncTPUCopyState":
        assert len(chunks_tpu) == len(chunk_real_lens) and len(chunks_tpu) > 0
        if envs.VLLM_TPU_TOKEN_COPY_EARLY_FLUSH:
            # The chunks are deferred-graph tensors (views/slices of the
            # sampler output). A non-blocking copy of one only starts once a
            # later sync point runs its graph, which in a spec step is the
            # drafter's launch, so the copy lands behind the draft programs.
            # Enqueue the graph now (no host wait); the values are the same.
            from vllm_torchtpu.utils import synchronize_tensors

            synchronize_tensors(list(chunks_tpu), wait=False)
            if not _early_flush_logged:
                _log_early_flush()
        # Pinned ring reads race the device-to-host copy once TOKEN_PADDING_REUSE drops
        # the per-step host-to-device barrier (c32 GSM8K 0.14 with both on, 0.968 with
        # pinned off), so the pinned ring is only used without padding reuse.
        pinned = (
            envs.VLLM_TPU_PINNED_TOKEN_COPY
            and not envs.VLLM_TPU_TOKEN_PADDING_REUSE
        )
        if pinned:
            chunks_cpu = [
                _pinned_buffer(t).copy_(t, non_blocking=True) for t in chunks_tpu
            ]
        else:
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
            pinned=pinned,
            spec_logprobs=spec_logprobs or None,
            _spec_logprobs_tpu=spec_logprobs_tpu,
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
        if not envs.VLLM_TPU_SERIALIZE_COPY_WAIT:
            self._wait()
            return
        with self._wait_lock:
            if not self.completed:
                self._wait()

    def _wait(self) -> None:
        if kvl_inwait.ACTIVE:
            kvl_inwait.at_copy_wait(self.copy_ready_event)
        if gc_at_waits.ENABLED and gc_at_waits.event_pending(self.copy_ready_event):
            gc_at_waits.collect_due()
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
                # Pinned buffers are reused: copy the tokens out of the ring.
                self._sampled_token_ids_cpu = (
                    trimmed[0].clone() if self.pinned else trimmed[0]
                )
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
    # Input chunks of this step. `req_id_to_index_copy` positions count the
    # padded rows of earlier chunks; `num_draft_per_req` keys and the sampled
    # copy's rows agree with them only for a single chunk.
    num_chunks: int = 1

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
    ):
        self._model_runner_output: ModelRunnerOutput = model_runner_output
        self.copy_state = copy_state
        self.discard_sampled_tokens_req_indices = discard_sampled_tokens_req_indices

    def get_output(self) -> ModelRunnerOutput:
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
        if max_gen_len == 1:
            valid_sampled_token_ids = selected_token_ids.tolist()
            for i in self.discard_sampled_tokens_req_indices:
                valid_sampled_token_ids[i].clear()
        else:
            if envs.VLLM_TPU_HOST_TOKEN_LISTS:
                valid_sampled_token_ids = valid_token_lists(selected_token_ids)
                gen_lens = [len(seq) for seq in valid_sampled_token_ids]
            elif envs.VLLM_TPU_NONOUTPUT_RANK_LEAN_REPLY:
                arr = selected_token_ids.numpy()
                valid_mask = arr != INVALID_TOKEN_ID
                gen_lens = valid_mask.sum(axis=1).tolist()
                flat = arr[valid_mask].tolist()
                valid_sampled_token_ids = []
                off = 0
                for g in gen_lens:
                    end = off + g
                    valid_sampled_token_ids.append(flat[off:end])
                    off = end
            else:
                valid_mask = selected_token_ids != INVALID_TOKEN_ID
                gen_lens = valid_mask.sum(dim=1).tolist()
                valid_sampled_token_ids = [
                    seq.tolist()
                    for seq in selected_token_ids[valid_mask].split(gen_lens)
                ]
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


def extract_draft_token_ids(
    input_ids: torch.Tensor,
    logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
) -> torch.Tensor:
    """Gather the draft tokens the target just verified, from the (post-async-
    substitution) device ``input_ids``.
    """
    # index_select is ~2x cheaper on the host than advanced indexing (eager
    # TPU microbench j-14dfb410: 17-21 vs 39-49 us per call); same values.
    return input_ids.index_select(
        0, logits_indices.index_select(0, target_logits_indices + 1)
    )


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
