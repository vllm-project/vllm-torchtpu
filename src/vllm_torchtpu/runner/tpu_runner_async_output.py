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
import threading
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from vllm.v1.outputs import (
    AsyncModelRunnerOutput,
    LogprobsLists,
    LogprobsTensors,
    ModelRunnerOutput,
)

import vllm_torchtpu.envs as envs

INVALID_TOKEN_ID = -1


class SpecTokensPerStepStats:
    """Debug: emitted tokens per verify row (accepted drafts + 1), bucketed by
    the step's live row count and by the row's position in the batch, logged
    every ``every`` steps (additional-config ``spec_al_debug_every``; 0 = off).
    Acceptance must not depend on either; a trend is a correctness bug."""

    every = 0
    _BUCKETS = (8, 16, 32, 48, 64, 96, 128, 256, 1 << 30)

    _POS_BUCKETS = (16, 64, 256, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 1 << 30)

    def __init__(self) -> None:
        self.steps = 0
        self.by_rows: dict[int, list[float]] = {}
        self.by_pos: dict[int, list[float]] = {}
        # By the request's decoded tokens so far and by its context length.
        self.by_out: dict[int, list[float]] = {}
        self.by_ctx: dict[int, list[float]] = {}
        # By distance from the last live row (0 = next to the padding rows).
        self.by_tail: dict[int, list[float]] = {}

    @classmethod
    def _bucket(cls, n: int) -> int:
        return next(b for b in cls._BUCKETS if n <= b)

    @staticmethod
    def _add(d: dict[int, list[float]], key: int, n: int) -> None:
        e = d.setdefault(key, [0.0, 0])
        e[0] += n
        e[1] += 1

    def observe(
        self,
        gen_lens: list[int],
        discarded: list[int],
        out_pos=None,
        ctx_len=None,
    ) -> None:
        skip = set(discarded)
        live = [(i, n) for i, n in enumerate(gen_lens) if i not in skip and n > 0]
        if not live:
            return
        rb = self._bucket(len(live))
        pb = lambda x: next(b for b in self._POS_BUCKETS if x <= b)  # noqa: E731
        for pos, (i, n) in enumerate(live):
            self._add(self.by_rows, rb, n)
            self._add(self.by_pos, self._bucket(i + 1), n)
            self._add(self.by_tail, self._bucket(len(gen_lens) - i), n)
            if out_pos is not None and i < len(out_pos):
                self._add(self.by_out, pb(int(out_pos[i])), n)
            if ctx_len is not None and i < len(ctx_len):
                self._add(self.by_ctx, pb(int(ctx_len[i])), n)
        self.steps += 1
        if self.steps % self.every == 0:
            from vllm_torchtpu.logger import init_logger

            fmt = lambda d: " ".join(  # noqa: E731
                f"<={k}:{v[0] / v[1]:.3f}(n={v[1]})" for k, v in sorted(d.items())
            )
            # Cumulative since start: the last line covers the whole run, so a
            # truncated log tail still holds it.
            init_logger(__name__).warning(
                "SPEC_AL_DEBUG steps=%d tokens/row by live rows: %s | by row position: %s"
                " | by decoded tokens: %s | by context: %s"
                " | by rows from the batch end (1 = last batch row): %s",
                self.steps,
                fmt(self.by_rows),
                fmt(self.by_pos),
                fmt(self.by_out),
                fmt(self.by_ctx),
                fmt(self.by_tail),
            )


SPEC_AL_STATS = SpecTokensPerStepStats()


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


class TokenCopyHandoff:
    """Leaves the wait on a step's sampled-token copy to the runner thread.

    Under async scheduling vLLM's output thread calls `get_output` while the
    runner thread prepares and dispatches the next step, and the runner
    thread waits on the same copy during that next step
    (`_modify_prev_results`). So the output thread waits for that rather than
    on the TPU event, and waits on the event itself only once the runner
    thread has finished a later step without completing the copy, or has
    stayed idle for `idle_grace_s` (no next step is coming).
    """

    def __init__(self, idle_grace_s: float = 0.002):
        self._cond = threading.Condition()
        self._idle_grace_s = idle_grace_s
        self._begun = 0
        self._finished = 0
        self._runner_ident: int | None = None

    @property
    def step(self) -> int:
        return self._begun

    def begin_step(self) -> None:
        with self._cond:
            self._begun += 1
            self._runner_ident = threading.get_ident()
            self._cond.notify_all()

    def finish_step(self) -> None:
        with self._cond:
            self._finished = self._begun
            self._cond.notify_all()

    def copy_done(self) -> None:
        with self._cond:
            self._cond.notify_all()

    def wait(self, copy_state: "AsyncTPUCopyState", step: int) -> None:
        if threading.get_ident() != self._runner_ident:
            with self._cond:
                while not copy_state.completed and self._finished <= step:
                    if self._finished < self._begun:
                        # A later step is running; it completes the copy.
                        self._cond.wait()
                    elif (
                        not self._cond.wait(self._idle_grace_s)
                        and self._finished == self._begun
                    ):
                        break
        copy_state.wait()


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
    # Async scheduling: the runner step that issued the copy, and the handoff
    # that lets get_output() leave the wait to the runner thread.
    handoff: TokenCopyHandoff | None = None
    step: int = 0
    # TPU_HOST_ASYNC_PARSE_ONCE: (valid rows, gen lens) of the sampled ids,
    # parsed once after wait() and shared by get_output() and
    # _modify_prev_results().
    _parsed_valid_tokens: tuple[list[list[int]], list[int]] | None = None

    @classmethod
    def from_device_chunks(
        cls,
        chunks_tpu: list[torch.Tensor],
        chunk_real_lens: list[int],
        spec_logprobs: list[SpecLogprobsChunk] | None = None,
        handoff: TokenCopyHandoff | None = None,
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
            handoff=handoff,
            step=handoff.step if handoff is not None else 0,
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
        self._spec_logprobs_tpu = None
        self.completed = True
        if self.handoff is not None:
            self.handoff.copy_done()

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

    def parse_valid_token_ids(
        self, limit: int | None = None
    ) -> tuple[list[list[int]], list[int]]:
        """(valid token rows, gen lens) of `sampled_token_ids_cpu`, cached
        (TPU_HOST_ASYNC_PARSE_ONCE). The same lists as the torch path: a
        single tolist() and list comprehension instead of ne/sum/index/split/
        tolist run twice. Returns fresh row lists (callers clear discarded
        rows)."""
        parsed = self._parsed_valid_tokens
        if parsed is None:
            selected = self.sampled_token_ids_cpu
            if selected.numel() == 0:
                parsed = ([], [])
            else:
                if selected.dim() == 1:
                    selected = selected.unsqueeze(-1)
                raw_rows = selected.tolist()
                if selected.shape[-1] == 1:
                    rows = raw_rows
                    gen_lens = [1] * len(rows)
                else:
                    invalid = INVALID_TOKEN_ID
                    rows = [[t for t in row if t != invalid] for row in raw_rows]
                    gen_lens = [len(r) for r in rows]
                parsed = (rows, gen_lens)
            self._parsed_valid_tokens = parsed
        rows, gen_lens = parsed
        if limit is not None and limit < len(rows):
            rows, gen_lens = rows[:limit], gen_lens[:limit]
        return [list(r) for r in rows], list(gen_lens)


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
    ):
        self._model_runner_output: ModelRunnerOutput = model_runner_output
        self.copy_state = copy_state
        self.discard_sampled_tokens_req_indices = discard_sampled_tokens_req_indices

    def get_output(self) -> ModelRunnerOutput:
        if self.copy_state is None:
            self._model_runner_output.sampled_token_ids = []
            return self._model_runner_output

        if self.copy_state.handoff is not None:
            self.copy_state.handoff.wait(self.copy_state, self.copy_state.step)
        else:
            self.copy_state.wait()
        selected_token_ids = self.copy_state.sampled_token_ids_cpu
        if selected_token_ids.numel() == 0:
            self._model_runner_output.sampled_token_ids = []
            return self._model_runner_output
        if selected_token_ids.dim() == 1:
            selected_token_ids = selected_token_ids.unsqueeze(-1)

        max_gen_len = selected_token_ids.shape[-1]
        if envs.TPU_HOST_ASYNC_PARSE_ONCE:
            valid_sampled_token_ids, gen_lens = self.copy_state.parse_valid_token_ids()
            if max_gen_len > 1 and self.copy_state.spec_logprobs:
                self._model_runner_output.logprobs = spec_logprobs_lists(
                    self.copy_state.spec_logprobs, gen_lens
                )
            for i in self.discard_sampled_tokens_req_indices:
                valid_sampled_token_ids[i].clear()
            if max_gen_len > 1 and SpecTokensPerStepStats.every > 0:
                SPEC_AL_STATS.observe(
                    gen_lens,
                    self.discard_sampled_tokens_req_indices,
                    getattr(self, "al_debug_out_pos", None),
                    getattr(self, "al_debug_ctx_len", None),
                )
        elif max_gen_len == 1:
            valid_sampled_token_ids = selected_token_ids.tolist()
            for i in self.discard_sampled_tokens_req_indices:
                valid_sampled_token_ids[i].clear()
        else:
            valid_mask = selected_token_ids != INVALID_TOKEN_ID
            gen_lens = valid_mask.sum(dim=1).tolist()
            valid_sampled_token_ids = [
                seq.tolist() for seq in selected_token_ids[valid_mask].split(gen_lens)
            ]
            if self.copy_state.spec_logprobs:
                self._model_runner_output.logprobs = spec_logprobs_lists(
                    self.copy_state.spec_logprobs, gen_lens
                )
            for i in self.discard_sampled_tokens_req_indices:
                valid_sampled_token_ids[i].clear()
            if SpecTokensPerStepStats.every > 0:
                SPEC_AL_STATS.observe(
                    gen_lens,
                    self.discard_sampled_tokens_req_indices,
                    getattr(self, "al_debug_out_pos", None),
                    getattr(self, "al_debug_ctx_len", None),
                )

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


def _onehot_lookup(
    table: torch.Tensor, indices: torch.Tensor, zero: torch.Tensor | None = None
) -> torch.Tensor:
    """``table[indices]`` where ``indices >= 0``, else 0, as a masked sum over
    a ``[len(indices), len(table)]`` one-hot (TPU_SPEC_SUBTRACT_REJECTED_ONEHOT):
    the clamped gather lowers to an out-of-bounds-filling gather (24 us at
    160 positions), this to one small vector reduce. Same integers: at most
    one entry of each row is selected, the rest add 0."""
    if zero is None:
        zero = table.new_zeros(())
    sources = torch.arange(table.shape[0], dtype=indices.dtype, device=indices.device)
    hit = indices.unsqueeze(-1) == sources
    return torch.where(hit, table.unsqueeze(0), zero).sum(dim=-1, dtype=table.dtype)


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
    # Each lookup reads its inputs in the default path's order, so the
    # compiled program's input list is the same with either.
    onehot = envs.TPU_SPEC_SUBTRACT_REJECTED_ONEHOT
    if onehot:
        seq_subtract = _onehot_lookup(num_rejected, seq_lens_subtract_indices, zero)
    else:
        seq_subtract = torch.where(
            seq_lens_subtract_indices >= 0,
            num_rejected[seq_lens_subtract_indices.clamp(min=0)],
            zero,
        )
    seq_lens = seq_lens - seq_subtract

    if onehot:
        pos_subtract = _onehot_lookup(num_rejected, positions_subtract_indices, zero)
    else:
        pos_subtract = torch.where(
            positions_subtract_indices >= 0,
            num_rejected[positions_subtract_indices.clamp(min=0)],
            zero,
        )
    if positions.ndim == 2:  # mrope (out of text-MVP scope; kept for parity)
        pos_subtract = pos_subtract.unsqueeze(0)
    positions = positions - pos_subtract
    return seq_lens, positions


def _fit_rows(t: torch.Tensor, rows: int) -> torch.Tensor:
    """`t` with its leading dim sliced or zero-padded to ``rows``."""
    n = t.shape[0]
    if n == rows:
        return t
    if n > rows:
        return t[:rows]
    pad = [0] * (2 * (t.dim() - 1)) + [0, rows - n]
    return torch.nn.functional.pad(t, pad)


def _spec_substitution_glue_impl(
    next_tokens: torch.Tensor,
    drafts: torch.Tensor,
    num_draft: torch.Tensor,
    rows: int,
    num_reqs: int | None,
    src_len: int,
    rejected_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One chunk's async spec substitution source and rejected count, as the
    eager `fit_rows` + `assemble_spec_next_tokens` + `compute_num_rejected`
    sequence computes them, with the source zero-padded to ``src_len`` and the
    rejected count zero-padded to ``rejected_len`` (neither tail is read)."""
    src = assemble_spec_next_tokens(next_tokens, _fit_rows(drafts, rows), num_reqs)
    if src.shape[0] < src_len:
        src = torch.nn.functional.pad(src, (0, src_len - src.shape[0]))
    num_rejected = compute_num_rejected(next_tokens, _fit_rows(num_draft, rows))
    if num_rejected.shape[0] < rejected_len:
        num_rejected = torch.nn.functional.pad(
            num_rejected, (0, rejected_len - num_rejected.shape[0])
        )
    return src, num_rejected


spec_substitution_glue = torch.compile(backend="tpu", fullgraph=True, dynamic=False)(
    _spec_substitution_glue_impl
)
subtract_num_rejected_tokens_compiled = torch.compile(
    backend="tpu", fullgraph=True, dynamic=False
)(subtract_num_rejected_tokens)


def extract_draft_token_ids(
    input_ids: torch.Tensor,
    logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
) -> torch.Tensor:
    """Gather the draft tokens the target just verified, from the (post-async-
    substitution) device ``input_ids``.
    """
    return input_ids[logits_indices[target_logits_indices + 1]]


def draft_positions_from_padded_indices(
    padded_logits_indices: np.ndarray, padded_target_logits_indices: np.ndarray
) -> np.ndarray:
    """``padded_logits_indices[padded_target_logits_indices + 1]`` on the host.

    The same gather `extract_draft_token_ids` runs on the device, including
    its padded slots; out-of-range indices clamp as a device gather does.
    """
    return np.take(
        padded_logits_indices,
        padded_target_logits_indices.astype(np.int64) + 1,
        mode="clip",
    )


def plan_drafts_from_async_source(
    draft_positions: np.ndarray,
    host_input_ids: np.ndarray,
    cur_input_indices: np.ndarray,
    pre_next_tokens_indices: np.ndarray,
    source_len: int,
) -> np.ndarray | None:
    """Host half of `gather_drafts_from_async_source`.

    `extract_draft_token_ids` reads ``input_ids[draft_positions]`` after
    `_substitute_placeholder_token` wrote ``next_tokens[pre_next_tokens_indices]``
    into ``input_ids[cur_input_indices]``. So each draft slot holds either a
    substituted source token or the uploaded host token at its position. This
    returns, per draft slot, an index into ``cat(next_tokens, host_values)``
    where ``host_values = host_input_ids[draft_positions]``: the source row
    when the position was substituted, else ``source_len + slot``.

    Args:
        draft_positions: [L] rows of ``input_ids`` the draft slots read
            (`SpecDecodeMetadata.draft_positions_cpu`).
        host_input_ids: [N] host image of the uploaded ``input_ids``.
        cur_input_indices: real substituted rows (unpadded).
        pre_next_tokens_indices: their source rows; -1 keeps the row.
        source_len: length of the 1-D substitution source.

    Returns:
        [L] int32 gather index, or None when the substitution has repeated
        rows (the device scatter order is then unspecified).
    """
    n = host_input_ids.shape[0]
    cur = np.asarray(cur_input_indices, dtype=np.int64)
    if np.unique(cur).shape[0] != cur.shape[0]:
        return None
    row_src = np.full(n, -1, dtype=np.int64)
    row_src[cur] = pre_next_tokens_indices
    positions = np.clip(draft_positions, 0, n - 1)
    # A device gather clamps an out-of-range source row.
    src = np.minimum(row_src[positions], source_len - 1)
    slots = np.arange(positions.shape[0], dtype=np.int64)
    return np.where(src >= 0, src, source_len + slots).astype(np.int32)


def gather_drafts_from_async_source(
    next_tokens: torch.Tensor,
    host_values: torch.Tensor,
    gather_index: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Device half: the draft ids `extract_draft_token_ids` would return, from
    the 1-D substitution source and the host values, with no tensor shaped by
    the chunk's token count (see `plan_drafts_from_async_source`)."""
    return torch.cat((next_tokens.to(dtype), host_values.to(dtype)))[gather_index]


def _substitute_and_extract_drafts(
    next_tokens: torch.Tensor,
    input_ids: torch.Tensor,
    prefix_len: torch.Tensor,
    logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The prefix-identity case of the async token substitution (the first
    ``prefix_len`` rows of ``input_ids`` are the first rows of the parked
    source, the rest keep their values) followed by `extract_draft_token_ids`
    on the result. ``prefix_len`` is a 0-d device tensor, so one program
    serves every prefix length of a token bucket."""
    n = input_ids.shape[0]
    rows = torch.arange(n, dtype=prefix_len.dtype, device=input_ids.device)
    src = next_tokens.flatten()[:n].to(input_ids.dtype)
    ids = torch.where(rows < prefix_len, src, input_ids)
    return ids, extract_draft_token_ids(ids, logits_indices, target_logits_indices)


substitute_and_extract_drafts = torch.compile(
    backend="tpu", fullgraph=True, dynamic=False
)(_substitute_and_extract_drafts)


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


def _subtract_packed_impl(
    packed: torch.Tensor, num_rejected: torch.Tensor, num_tokens: int, num_reqs: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """TPU_HOST_PACK_PREP_UPLOAD: split ``packed`` = [input_ids (T) | positions
    (T) | seq_lens (R) | seq_lens subtract indices (R) | positions subtract
    indices (T)] and apply `subtract_num_rejected_tokens`. Returns
    (input_ids, seq_lens, positions)."""
    t, r = num_tokens, num_reqs
    input_ids = packed[:t].clone()
    positions = packed[t : 2 * t]
    seq_lens = packed[2 * t : 2 * t + r]
    seq_idx = packed[2 * t + r : 2 * t + 2 * r]
    pos_idx = packed[2 * t + 2 * r : 3 * t + 2 * r]
    seq_lens, positions = subtract_num_rejected_tokens(
        seq_lens, positions, num_rejected, seq_idx, pos_idx
    )
    return input_ids, seq_lens, positions


subtract_packed = torch.compile(backend="tpu", fullgraph=True, dynamic=False)(
    _subtract_packed_impl
)
