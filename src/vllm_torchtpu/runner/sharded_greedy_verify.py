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
"""Runner and shard-local masked-argmax helpers for ``TPU_SHARDED_GREEDY_VERIFY``.

Two-phase vocab-sharded greedy verification for speculative decoding:
1. During ``execute_model``, eligible all-greedy steps defer projection and
   wrap ``(hidden_states, logits_indices)`` in ``GreedyVocabShardInputs`` (in
   mixed prefill+verify, rows are pre-selected with ``select_sample_hidden_states``
   and ``logits_indices=None`` so decode stays a single fused launch).
2. During ``sample_tokens`` (after ``_min_tokens_batch_state()`` settles async
   placeholders), eligible chunks run ONE fused compiled graph
   (``sharded_greedy_verify_fused``): optional ``index_select`` + shard-local
   logits + broadcast ``torch.where`` masking for padding columns and shared
   width-8 ``min_tokens`` stop sets + one ``[rows, 2]`` ``(max_bits, global_idx)``
   TP all-gather + exact lowest-id-on-tie argmax + bonus/target gather + greedy
   rejection sampling. When no ``min_tokens`` stop set is active, cached device
   zero tensors are reused to skip per-step H2D uploads. Late-ineligible chunks
   fall back cleanly to the stock verify path via ``compute_selected_logits`` /
   ``compute_logits_from_hidden_states``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import numpy as np
import torch
from vllm.distributed import tensor_model_parallel_all_gather

from vllm_torchtpu import utils
from vllm_torchtpu.layers.adapter.sample.distributed_sampling import (
    _select_column,
)
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    _greedy_rejection_sample,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner import (
    distributed_sampling,
    min_tokens,
    token_id_logprobs,
)
from vllm_torchtpu.runner.model_adapters import hooks_own_verify, model_hooks
from vllm_torchtpu.utils import synchronize_tensors

if TYPE_CHECKING:
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )

    from vllm_torchtpu.runner.speculative_decoding_manager import SpecDecodeMetadata
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

logger = init_logger(__name__)


class GreedyVocabShardInputs(NamedTuple):
    """Verify chunk wrapper for deferred shard-local greedy verify inputs.

    In decode (``hidden_states.shape[0] == logits_indices.shape[0]``),
    ``logits_indices`` is passed through so ``sharded_greedy_verify_fused``
    runs ``index_select`` inside XLA (zero extra launch). In mixed
    prefill+verify, rows are pre-selected and ``logits_indices`` is ``None``.
    """

    hidden_states: torch.Tensor
    logits_indices: torch.Tensor | None


@dataclass(frozen=True)
class ShardedGreedyVerifyHead:
    """Resolved vocab-parallel LM head for ``TPU_SHARDED_GREEDY_VERIFY``."""

    owner: torch.nn.Module
    vocab_start: torch.Tensor
    vocab_size: int
    tp_size: int
    shard_width: int
    _zero_stop_cache: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]] = field(
        default_factory=dict, compare=False, hash=False, repr=False
    )

    @property
    def head(self) -> VocabParallelEmbedding:
        return cast("VocabParallelEmbedding", self.owner.lm_head)

    @property
    def processor(self) -> LogitsProcessor:
        return cast("LogitsProcessor", self.owner.logits_processor)


def resolve(runner: TPUModelRunner) -> ShardedGreedyVerifyHead | None:
    """Resolve the LM head for ``TPU_SHARDED_GREEDY_VERIFY``, or None with a
    single warning when ineligible."""
    parallel = runner.parallel_config
    owner = None
    reason = None
    if runner.speculative_config is None:
        reason = "no speculative decoding"
    elif hooks_own_verify(model_hooks(runner)):
        reason = "the model's hooks compute or sample its verify chunks"
    elif (
        utils.get_dp_size(parallel) != 1
        or parallel.pipeline_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.tensor_parallel_size <= 1
    ):
        reason = "requires DP=1, PP=1, PCP=1, and TP>1"
    else:
        owner, reason = distributed_sampling.vocab_shard_head_owner(
            runner.model, dp_lockstep=runner._dp_lockstep_enabled()
        )
    if owner is not None:
        head = cast("VocabParallelEmbedding", owner.lm_head)
        processor = cast("LogitsProcessor", owner.logits_processor)
        width = int(head.num_embeddings_per_partition)
        si = head.shard_indices
        vocab_size_i = int(head.org_vocab_size)
        tp_size_i = int(head.tp_size)
        if int(head.num_embeddings) != vocab_size_i or vocab_size_i != int(
            processor.org_vocab_size
        ):
            reason = "head and logits processor vocabularies do not match"
        elif vocab_size_i <= (tp_size_i - 1) * width:
            # Uniformly reject tiny heavily-padded vocabs before per-rank
            # clipped org_vocab_start_index comparisons (prevents rank divergence).
            reason = f"vocab {vocab_size_i} leaves empty trailing TP shard(s)"
        elif int(si.org_vocab_start_index) != int(head.tp_rank) * width:
            reason = f"vocab shard {si.org_vocab_start_index} not at rank x {width}"
    if reason is not None:
        logger.warning_once(
            "Ignoring TPU_SHARDED_GREEDY_VERIFY=1: %s. Falling back to "
            "full-logits verify.",
            reason,
        )
        return None
    assert owner is not None
    head = cast("VocabParallelEmbedding", owner.lm_head)
    vocab_start = cast(torch.Tensor, head.org_vocab_start_index).to(torch.int32)
    vocab_size = int(head.org_vocab_size)
    tp_size = int(head.tp_size)
    shard_width = int(head.num_embeddings_per_partition)
    logger.info(
        "Sharded greedy verify: on | vocab %d over %d shards (width %d)",
        vocab_size,
        tp_size,
        shard_width,
    )
    return ShardedGreedyVerifyHead(
        owner=owner,
        vocab_start=vocab_start,
        vocab_size=vocab_size,
        tp_size=tp_size,
        shard_width=shard_width,
    )


def step_eligible(
    runner: TPUModelRunner,
    *,
    reads_full_logits: bool,
    has_prompt_logprobs: bool,
) -> bool:
    """Host-only Phase-1 admission for ``TPU_SHARDED_GREEDY_VERIFY``.

    Allows ``min_tokens`` through to Phase 2 (after ``_min_tokens_batch_state``
    settles async placeholders); rejects non-greedy, logprobs, prompt logprobs,
    structured output, penalties, thinking budgets, and trace replay.
    """
    input_batch = runner.input_batch
    if (
        not input_batch.all_greedy
        or input_batch.max_num_logprobs is not None
        or token_id_logprobs.has_active(input_batch.logprob_token_ids)
        or has_prompt_logprobs
        or reads_full_logits
    ):
        return False
    return not distributed_sampling._has_structured_output(input_batch, runner.requests)


def local_logits(
    sgv_head: ShardedGreedyVerifyHead, hidden_states: torch.Tensor
) -> torch.Tensor:
    """Project ``hidden_states`` to this rank's ``[rows, vocab_shard]`` logits
    without the TP all-gather."""
    head = sgv_head.head
    bias = getattr(head, "bias", None)
    logits = sgv_head.processor(head, hidden_states, bias, skip_gather=True)
    assert logits is not None
    return logits


def masked_shard_argmax_tokens(
    local: torch.Tensor,
    vocab_start: torch.Tensor,
    active_rows: torch.Tensor,
    stop_ids: torch.Tensor,
    *,
    vocab_size: int,
    tp_size: int,
    shard_width: int,
) -> torch.Tensor:
    """Compute exact global ``[rows, 1]`` int64 argmax tokens from shard logits.

    Masks out-of-vocab padding columns and active shared ``min_tokens`` stop IDs
    using broadcast ``torch.where`` (no rank-local Python branch), all-gathers
    exactly one ``[rows, 2]`` ``(max_bits, global_idx)`` pair over TP, and
    breaks ties toward the lowest global token ID via ascending TP rank order.
    """
    rows = local.shape[0]
    device = local.device
    v_start = vocab_start.to(torch.int32)
    col_ids = torch.arange(shard_width, dtype=torch.int32, device=device) + v_start
    valid = col_ids < vocab_size
    is_stop = (col_ids.unsqueeze(1) == stop_ids.unsqueeze(0)).any(dim=1)
    masked = (~valid.unsqueeze(0)) | (active_rows.unsqueeze(1) & is_stop.unsqueeze(0))
    neg_inf = torch.tensor(float("-inf"), dtype=local.dtype, device=device)
    masked_logits = torch.where(masked, neg_inf, local)
    local_max, local_idx = torch.max(masked_logits, dim=-1)
    max_bits = local_max.to(torch.float32).contiguous().view(torch.int32)
    global_idx = local_idx.to(torch.int32) + v_start
    pair = torch.stack((max_bits, global_idx), dim=-1)
    gathered = tensor_model_parallel_all_gather(pair, dim=-1).reshape(rows, tp_size, 2)
    # Contiguous before float32 bitcast avoids strided-bitcast crashes.
    shard_max = gathered[:, :, 0].contiguous().view(torch.float32)
    shard_ids = gathered[:, :, 1].contiguous()
    best_rank = torch.argmax(shard_max, dim=-1, keepdim=True)
    return _select_column(shard_ids, best_rank)


def fused_verify(
    head: ShardedGreedyVerifyHead,
    hidden_states: torch.Tensor,
    logits_indices: torch.Tensor | None,
    vocab_start: torch.Tensor,
    active_rows: torch.Tensor,
    stop_ids: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
    draft_token_ids: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    accept_u: torch.Tensor | None,
    synthetic_conditional_rates: torch.Tensor | None,
    synthetic_mode: bool,
) -> torch.Tensor:
    """Single-graph fused vocab-sharded greedy speculative verification."""
    selected = (
        torch.index_select(hidden_states, 0, logits_indices)
        if logits_indices is not None
        else hidden_states
    )
    local = local_logits(head, selected)
    tokens = masked_shard_argmax_tokens(
        local,
        vocab_start,
        active_rows,
        stop_ids,
        vocab_size=head.vocab_size,
        tp_size=head.tp_size,
        shard_width=head.shard_width,
    )
    bonus_token_ids = torch.index_select(tokens, 0, bonus_logits_indices).view(-1)
    target_argmax = (
        torch.index_select(tokens, 0, target_logits_indices).view(-1).to(torch.int32)
    )
    return _greedy_rejection_sample(
        draft_token_ids,
        target_argmax,
        num_draft_tokens,
        bonus_token_ids,
        segment_ids,
        group_indices,
        max_draft_tokens,
        accept_u,
        synthetic_conditional_rates,
        synthetic_mode,
    )


def _zero_stop_tensors(
    sgv_head: ShardedGreedyVerifyHead, device: torch.device, num_rows: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cached read-only zero ``(active_rows, stop_ids)`` device tensors."""
    cache = sgv_head._zero_stop_cache
    key = (str(device), num_rows)
    if key in cache:
        return cache[key]
    active = torch.zeros((num_rows,), dtype=torch.bool).to(device)
    stop_ids = torch.zeros((min_tokens.STOP_IDS_WIDTH,), dtype=torch.int32).to(device)
    cache[key] = (active, stop_ids)
    return active, stop_ids


def _fallback_dense_logits(
    runner: TPUModelRunner,
    hidden_states: torch.Tensor,
    logits_indices: torch.Tensor | None,
) -> torch.Tensor:
    if logits_indices is not None:
        return runner.compute_selected_logits(hidden_states, logits_indices)
    return runner.compute_logits_from_hidden_states(hidden_states)


def sample_chunk_or_fallback(
    runner: TPUModelRunner,
    inputs: GreedyVocabShardInputs,
    md: SpecDecodeMetadata,
    *,
    cur_start_idx: int,
    cur_end_idx: int,
    all_greedy: bool,
    grammar_output: Any | None,
    processors: Any,
    min_toks: min_tokens.MinTokensState | None,
    sampling_generator: torch.Generator | None,
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    tuple[np.ndarray, np.ndarray] | None,
]:
    """Phase-2 handler for ``GreedyVocabShardInputs``.

    Returns ``(next_tokens, None, None)`` on the fused sharded-greedy fast
    path, or ``(None, dense_logits, precomputed_stop_table)`` when
    late-ineligible.
    """
    sgv_head = runner._sharded_greedy_verify_head
    assert sgv_head is not None
    hidden_states, logits_indices = inputs
    if not all_greedy or grammar_output is not None or processors:
        return None, _fallback_dense_logits(runner, hidden_states, logits_indices), None

    num_rows = (
        logits_indices.shape[0]
        if logits_indices is not None
        else hidden_states.shape[0]
    )
    min_toks = min_toks or {}
    active_np: np.ndarray | None = None
    shared_ids_np: np.ndarray | None = None
    if min_toks and any(cur_start_idx <= i < cur_end_idx for i in min_toks):
        draft_lengths = md.draft_lengths_cpu[: cur_end_idx - cur_start_idx]
        rows_map = min_tokens.verify_logits_rows(
            min_toks, cur_start_idx, draft_lengths.tolist()
        )
        if rows_map:
            table = min_tokens.build_stop_table(min_toks, rows_map, num_rows)
            if table is not None:
                stop_ids_tbl, restore_tbl = table
                if restore_tbl.any():
                    return (
                        None,
                        _fallback_dense_logits(runner, hidden_states, logits_indices),
                        table,
                    )
                if (stop_ids_tbl != -1).any():
                    shared = min_tokens.extract_shared_stop_set(
                        stop_ids_tbl, restore_tbl, sgv_head.vocab_size
                    )
                    if shared is None:
                        return (
                            None,
                            _fallback_dense_logits(
                                runner, hidden_states, logits_indices
                            ),
                            table,
                        )
                    active_np, shared_ids_np = shared

    if active_np is not None and shared_ids_np is not None:
        active_dev = min_tokens.stage_h2d_upload(
            runner, torch.from_numpy(np.ascontiguousarray(active_np, dtype=np.bool_))
        )
        stop_ids_dev = min_tokens.stage_h2d_upload(
            runner,
            torch.from_numpy(np.ascontiguousarray(shared_ids_np, dtype=np.int32)),
        )
    else:
        active_dev, stop_ids_dev = _zero_stop_tensors(
            sgv_head, hidden_states.device, num_rows
        )

    assert md.draft_token_ids is not None, "deferred draft_token_ids never filled"
    assert runner.rejection_sampler is not None
    assert runner.speculative_config is not None
    synthetic_mode = bool(runner.rejection_sampler.synthetic_mode)
    accept_u = None
    synthetic_rates = None
    if synthetic_mode:
        accept_u = torch.rand(
            md.draft_token_ids.shape,
            dtype=torch.float32,
            device=hidden_states.device,
            generator=sampling_generator,
        )
        synthetic_rates = runner.rejection_sampler.synthetic_conditional_rates

    next_tokens = runner.sharded_greedy_verify_fused(
        hidden_states,
        logits_indices,
        sgv_head.vocab_start,
        active_dev,
        stop_ids_dev,
        md.bonus_logits_indices,
        md.target_logits_indices,
        md.draft_token_ids,
        md.draft_lengths,
        md.segment_ids,
        md.group_indices,
        runner.speculative_config.num_speculative_tokens,
        accept_u,
        synthetic_rates,
        synthetic_mode,
    )
    return next_tokens, None, None


def _verify_warm_lengths(runner: TPUModelRunner) -> list[int]:
    return list(dict.fromkeys(length for length, _ in runner._spec_verify_warm_pairs()))


def _local_logits_warm_shapes(runner: TPUModelRunner) -> list[tuple[int, int]]:
    lengths = _verify_warm_lengths(runner)
    return [
        (num_tokens, length)
        for num_tokens in runner.num_tokens_paddings
        for length in lengths
        if length <= num_tokens
    ]


def precompile_local_logits(runner: TPUModelRunner) -> None:
    """Warm ``select_sample_hidden_states`` for mixed prefill+verify shapes
    and ``compute_logits_from_hidden_states`` at every verify length for late
    full-logits fallback."""
    assert runner._sharded_greedy_verify_head is not None
    hsize = runner.model_config.get_hidden_size()
    with runner._precompile_timed("select_sgv_hidden_states"):
        dummy_hidden = None
        for num_tokens, rows in _local_logits_warm_shapes(runner):
            if num_tokens == rows:
                continue
            if dummy_hidden is None or dummy_hidden.shape[0] != num_tokens:
                dummy_hidden = torch.zeros(
                    (num_tokens, hsize), dtype=runner._hidden_states_dtype
                ).to(runner.device)
            indices = torch.zeros(rows, dtype=torch.int32).to(runner.device)
            out = runner.select_sample_hidden_states(dummy_hidden, indices)
            synchronize_tensors(out)
        for rows in _verify_warm_lengths(runner):
            fallback_hidden = torch.zeros(
                (rows, hsize), dtype=runner._hidden_states_dtype
            ).to(runner.device)
            out = runner.compute_logits_from_hidden_states(fallback_hidden)
            synchronize_tensors(out)


def precompile_verify(runner: TPUModelRunner) -> None:
    """Warm ``sharded_greedy_verify_fused`` across ``_spec_verify_warm_pairs``
    for both decode (with ``logits_indices``) and pre-selected verify rows
    (``logits_indices=None``)."""
    sgv_head = runner._sharded_greedy_verify_head
    assert sgv_head is not None
    assert runner.rejection_sampler is not None
    assert runner.speculative_config is not None
    device = runner.device
    hsize = runner.model_config.get_hidden_size()
    max_draft_tokens = runner.speculative_config.num_speculative_tokens
    synthetic_mode = bool(runner.rejection_sampler.synthetic_mode)
    synthetic_rates = (
        runner.rejection_sampler.synthetic_conditional_rates if synthetic_mode else None
    )
    with runner._precompile_timed("sharded_greedy_verify_fused"):
        for num_tokens, num_reqs in runner._spec_verify_warm_pairs():
            hidden = torch.zeros(
                (num_tokens, hsize), dtype=runner._hidden_states_dtype
            ).to(device)
            logits_idx = torch.zeros((num_tokens,), dtype=torch.int32).to(device)
            bonus_idx = torch.zeros((num_reqs,), dtype=torch.int32).to(device)
            target_idx = torch.zeros((num_tokens,), dtype=torch.int32).to(device)
            draft_ids = torch.zeros((num_tokens,), dtype=torch.int32).to(device)
            draft_lens = torch.zeros((num_reqs,), dtype=torch.int32).to(device)
            seg_ids = torch.zeros((num_tokens,), dtype=torch.int64).to(device)
            group_idx = torch.zeros((num_tokens,), dtype=torch.int32).to(device)
            accept_u = (
                torch.zeros((num_tokens,), dtype=torch.float32).to(device)
                if synthetic_mode
                else None
            )
            active, stop_ids = _zero_stop_tensors(sgv_head, device, num_tokens)
            for idx_arg in (logits_idx, None):
                out = runner.sharded_greedy_verify_fused(
                    hidden,
                    idx_arg,
                    sgv_head.vocab_start,
                    active,
                    stop_ids,
                    bonus_idx,
                    target_idx,
                    draft_ids,
                    draft_lens,
                    seg_ids,
                    group_idx,
                    max_draft_tokens,
                    accept_u,
                    synthetic_rates,
                    synthetic_mode,
                )
                synchronize_tensors(out)
