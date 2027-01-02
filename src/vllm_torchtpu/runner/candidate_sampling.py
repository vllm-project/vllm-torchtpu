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
"""Runner side of candidate verify sampling: non-greedy spec-decode verify
steps sampled from per-vocab-shard top-k candidates, selected by
``tpu_vocab_parallel_sampling="all"`` with speculative decoding.

`resolve` arms the path at load, `step_width` picks the step's candidate width
(or the full logits) from host metadata, `chunk_logits` is what execute_model
keeps for a verify chunk in place of the full path's logits (`CandidateLogits`),
and `sample_verify_chunk` stands in for `TPUModelRunner._sample_spec_verify_chunk`
on such a chunk. The device program is `layers/core/candidate_sampling.py`.
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

import numpy as np
import torch

from vllm_torchtpu.layers.adapter.sample.candidate_sampling import (
    CandidateLogits,
    candidate_verify_decisions,
    gathered_verify_decisions,
    shard_width_supported,
)
from vllm_torchtpu.layers.adapter.sample.distributed_sampling import (
    CANDIDATES_PER_SHARD,
    MAX_DISTRIBUTED_TOPK,
)
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    candidate_rejection_output,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner import distributed_sampling, min_tokens
from vllm_torchtpu.runner.model_adapters import hooks_own_verify, model_hooks
from vllm_torchtpu.runner.speculative_decoding_manager import SpecDecodeMetadata
from vllm_torchtpu.runner.utils import VOCAB_PARALLEL_SAMPLING_KEY
from vllm_torchtpu.spec_decode.dspark import sampling_drafter
from vllm_torchtpu.utils import synchronize_tensors

if TYPE_CHECKING:
    from collections.abc import Mapping

    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )

    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
    from vllm_torchtpu.runner.vllm_v1.worker.gpu_input_batch import (
        CachedRequestState,
        InputBatch,
    )

logger = init_logger(__name__)

# The narrow programs take NARROW_CANDIDATES per shard, merged to as many, for
# steps whose sampled requests keep at most NARROW_MAX_TOPK tokens: 16
# candidates are left for ties at the cutoff (the in-program fallback covers
# more). Wider steps take CANDIDATES_PER_SHARD for top_k <= MAX_DISTRIBUTED_TOPK.
NARROW_CANDIDATES = 64
NARROW_MAX_TOPK = NARROW_CANDIDATES - 16
# (candidates per shard, the largest top_k they serve), narrowest first; warmup
# compiles every width.
CANDIDATE_WIDTHS = (
    (NARROW_CANDIDATES, NARROW_MAX_TOPK),
    (CANDIDATES_PER_SHARD, MAX_DISTRIBUTED_TOPK),
)
# Counted steps (`count_step`) between two log lines of the counts.
COUNT_LOG_STEPS = 200


@dataclass
class StepCounts:
    """Non-greedy spec steps since the head armed, warmup included."""

    # Steps whose verify chunks sampled from candidates, by candidates per
    # shard.
    candidates: dict[int, int] = field(
        default_factory=lambda: {width: 0 for width, _ in CANDIDATE_WIDTHS}
    )
    # Steps whose verify chunks ran on distributed spec verify.
    sharded_verify: int = 0
    # Steps whose verify chunks sampled the full logits (`step_width` or the
    # runner refused them).
    full_logits: int = 0
    # Device int32 []: candidate verify chunks the program sampled over the
    # full vocabulary instead; read on the host only at DEBUG.
    fallbacks: torch.Tensor | None = None


@dataclass(frozen=True)
class CandidateHead:
    """The LM head the candidates come from."""

    # The module holding `lm_head` and its `logits_processor`.
    owner: torch.nn.Module
    # [2] int32 [start, end) of this rank's vocab shard.
    bounds: torch.Tensor
    # The TP group is smaller than the world (EP-lockstep data parallelism): verify
    # chunks keep the full path's logits, all-gathered over the group, mask
    # min_tokens' stop tokens on them as the full path does, and each rank
    # takes every shard's candidates from them on its own. Otherwise each
    # rank keeps its logits shard and the program exchanges the candidates
    # on a mesh of the group.
    gathered_logits: bool = False
    counts: StepCounts = field(default_factory=StepCounts, compare=False)

    @property
    def head(self) -> VocabParallelEmbedding:
        return cast("VocabParallelEmbedding", self.owner.lm_head)


def verify_ineligible_reason(runner: TPUModelRunner) -> str | None:
    """Reason speculative verify on ``runner`` must stay on full logits, or None."""
    if sampling_drafter(runner.drafter) is not None:
        return "draft_sample_method=probabilistic"
    hooks = model_hooks(runner)
    if hooks_own_verify(hooks):
        return (
            f"the model's hooks ({type(hooks).__name__}) compute or sample "
            "its verify chunks"
        )
    return None


def resolve(runner: TPUModelRunner) -> CandidateHead | None:
    """The head when non-greedy verify steps can sample from its shards
    (`gathered_logits` under EP-lockstep data parallelism), else None with one
    ``warning_once`` naming the reason. Every TP rank decides the same way."""
    parallel = runner.parallel_config
    owner = None
    # Candidate verify treats each draft as one-hot. `resolve` runs before
    # `_load_async_drafter`, so a sampling drafter whose load falls back to
    # greedy drafting stays refused; `distributed_spec_verify.chunk_eligible`
    # reads the same helper at serve time after load.
    ineligible_reason = verify_ineligible_reason(runner)
    reason = ineligible_reason
    if reason is None and (
        parallel.world_size != parallel.tensor_parallel_size
        or parallel.decode_context_parallel_size > 1
    ):
        # world_size is PP x TP x PCP. Only the last pipeline stage holds the
        # head (the stages' spec warmups would differ), prefill context
        # parallelism may compute the logits from selected rows, past
        # `chunk_logits`, and decode context parallelism is untested.
        reason = "pipeline or context parallelism"
    elif reason is None:
        # No EP lockstep refusal: the mesh arms only without DP, and gathered
        # logits keep the full path's collectives.
        owner, reason = distributed_sampling.vocab_shard_head_owner(
            runner.model, dp_lockstep=False
        )
    if owner is not None:
        head = cast("VocabParallelEmbedding", owner.lm_head)
        processor = cast("LogitsProcessor", owner.logits_processor)
        width = head.num_embeddings_per_partition
        # Global sizes, so every rank refuses alike. vLLM clamps the shards
        # past the vocabulary to empty ones, which `verify_gathered`'s
        # tp_size blocks of `width` columns do not allow.
        if not isinstance(getattr(head, "org_vocab_end_index", None), torch.Tensor):
            reason = "lm_head shard bounds are not registered as buffers"
        elif head.org_vocab_size <= (head.tp_size - 1) * width:
            reason = (
                f"the last vocab shard is empty ({head.org_vocab_size} tokens "
                f"over {head.tp_size} shards of {width})"
            )
        elif processor.org_vocab_size != head.org_vocab_size:
            reason = "logits processor vocabulary differs from the LM head's"
        elif not all(shard_width_supported(width, kc) for kc, _ in CANDIDATE_WIDTHS):
            reason = f"vocab shard of {width} columns"
        elif runner.model_config.dtype != torch.bfloat16 or (
            processor.head_dtype not in (None, torch.bfloat16)
        ):
            # The candidate keys order bfloat16 values.
            reason = "logits are not bfloat16"
    if reason is not None:
        if runner._distributed_sampling_owner is not None and ineligible_reason is None:
            suffix = (
                f" (candidate path): {reason}. 1 <= top_k <= "
                f"{MAX_DISTRIBUTED_TOPK} verify chunks sample the full logits; "
                "other non-greedy verify modes use sharded spec verify."
            )
        else:
            suffix = f": {reason}. Verify steps sample the full logits."
        logger.warning_once(
            "Ignoring %s=%s for speculative verify%s",
            VOCAB_PARALLEL_SAMPLING_KEY,
            distributed_sampling.VocabParallelSamplingConfig.ALL.value,
            suffix,
        )
        return None
    assert owner is not None
    head = cast("VocabParallelEmbedding", owner.lm_head)
    gathered_logits = parallel.data_parallel_size > 1
    logger.info(
        "Candidate sampling: on | vocab %d over %d shards, candidates per shard "
        "by the step's largest top_k: %s, %s",
        head.org_vocab_size,
        head.tp_size,
        ", ".join(f"{kc} for top_k <= {cap}" for kc, cap in CANDIDATE_WIDTHS),
        "taken from the logits gathered over the TP group"
        if gathered_logits
        else "exchanged on a mesh of the TP group",
    )
    bounds = torch.stack(
        (
            cast(torch.Tensor, head.org_vocab_start_index),
            cast(torch.Tensor, head.org_vocab_end_index),
        )
    ).to(torch.int32)
    return CandidateHead(owner=owner, bounds=bounds, gathered_logits=gathered_logits)


def step_width(
    input_batch: InputBatch,
    requests: Mapping[str, CachedRequestState],
    *,
    has_distributed_verify: bool = False,
) -> int | None:
    """The candidates per shard the step's non-greedy verify chunks sample
    from: the narrowest of CANDIDATE_WIDTHS whose top_k cap holds every
    sampled (non-zero temperature) request's top_k, or None for the full
    logits (or distributed spec verify when armed). None also for a step with
    logprobs, ``logprobs=0`` included (a verify chunk's logprobs read its full
    logits), and for what `distributed_sampling.step_eligible` refuses (all
    greedy or grammar). The runner also keeps steps with penalties, a thinking
    budget or trace replay on the full logits, and steps with min_tokens unless
    the head is `gathered_logits`. Every TP rank holds the same batch and picks
    alike, as the mesh program's exchange needs; each DP engine picks for its
    own batch, which the gathered program, with no collective, allows."""
    if input_batch.max_num_logprobs is not None or not (
        distributed_sampling.step_eligible(input_batch, requests)
    ):
        return None
    n = input_batch.num_reqs
    sampled = input_batch.temperature_cpu_tensor[:n] != 0
    top_k = input_batch.top_k_cpu_tensor[:n][sampled]
    if bool((top_k >= 1).all()):
        max_top_k = int(top_k.max()) if top_k.numel() else 0
        for kc, cap in CANDIDATE_WIDTHS:
            if max_top_k <= cap:
                return kc
    fallback = (
        "skip candidate verify (served by sharded spec verify)"
        if has_distributed_verify
        else "sample the full vocabulary"
    )
    logger.info_once(
        "%s: verify steps with a sampled request without top_k or with top_k > %d %s",
        VOCAB_PARALLEL_SAMPLING_KEY,
        MAX_DISTRIBUTED_TOPK,
        fallback,
    )
    return None


def count_step(
    runner: TPUModelRunner,
    width: int | None,
    *,
    sharded_verify: bool = False,
) -> None:
    """Counts a step with verify chunks once `_candidate_head` is set: under
    its candidate ``width`` when they sample from candidates, ``sharded_verify``
    when distributed spec verify served them, else full logits unless the step
    is all greedy. Every COUNT_LOG_STEPS counted steps logs the counts, and at
    DEBUG the chunks that fell back (a device read)."""
    candidate_head = runner._candidate_head
    assert candidate_head is not None
    counts = candidate_head.counts
    if width is not None:
        counts.candidates[width] += 1
    elif sharded_verify:
        counts.sharded_verify += 1
    elif not runner.input_batch.all_greedy:
        counts.full_logits += 1
    else:
        return
    total = sum(counts.candidates.values()) + counts.sharded_verify + counts.full_logits
    if total % COUNT_LOG_STEPS:
        return
    line = " ".join(
        [f"candidates_k{kc}={n}" for kc, n in counts.candidates.items()]
        + [
            f"sharded_verify={counts.sharded_verify}",
            f"full_logits={counts.full_logits}",
        ]
    )
    if logger.isEnabledFor(logging.DEBUG):
        fallbacks = counts.fallbacks
        logger.debug(
            "Candidate sampling | non-greedy spec steps: %s, verify chunks that "
            "fell back: %d",
            line,
            0 if fallbacks is None else int(fallbacks.item()),
        )
        return
    logger.info("Candidate sampling | non-greedy spec steps: %s", line)


def chunk_logits(
    runner: TPUModelRunner,
    hidden_states: torch.Tensor,
    logits_indices: torch.Tensor,
    width: int,
) -> CandidateLogits:
    """The logits a verify chunk of a step `step_width` admits keeps, with
    its candidate ``width``: this rank's shard of the rows at
    `logits_indices`, or for a `gathered_logits` head the full path's logits,
    with its all-gather over the TP group (the collective an idle DP
    lockstep engine's `_dummy_run` pairs)."""
    candidate_head = runner._candidate_head
    assert candidate_head is not None
    if candidate_head.gathered_logits:
        logits = runner._logits_at_dp_vocab_rows(hidden_states, logits_indices)
    else:
        logits = runner.compute_selected_shard_logits(hidden_states, logits_indices)
    return CandidateLogits(logits, width)


def local_logits(
    candidate_head: CandidateHead, hidden_states: torch.Tensor
) -> torch.Tensor:
    """This rank's [rows, vocab shard] logits: `compute_logits`'s projection,
    soft cap and scale, without its gather."""
    processor = cast("LogitsProcessor", candidate_head.owner.logits_processor)
    head = candidate_head.head
    bias = getattr(head, "bias", None)
    logits = processor(head, hidden_states, bias, skip_gather=True)
    assert logits is not None
    return logits


def sample_verify_chunk(
    runner: TPUModelRunner,
    chunk: CandidateLogits,
    md: SpecDecodeMetadata,
    cur_start_idx: int,
    cur_end_idx: int,
    sampling_generator: torch.Generator | None,
    min_toks: min_tokens.MinTokensState | None,
) -> torch.Tensor:
    """`_sample_spec_verify_chunk` for a non-greedy chunk from `chunk_logits`:
    the same distributions, drawn over the chunk's ``width`` largest logits
    of every vocab shard, merged to as many (layers.core.candidate_sampling);
    a chunk the program sampled over the full vocabulary adds one to
    ``counts.fallbacks``. ``min_toks``: the step's rows still below
    min_tokens, none unless the head is `gathered_logits`."""
    candidate_head = runner._candidate_head
    assert candidate_head is not None
    assert runner.rejection_sampler is not None
    assert runner.speculative_config is not None
    assert md.draft_token_ids is not None, "deferred draft_token_ids never filled"
    head = candidate_head.head
    logits, width = chunk
    if min_toks:
        # The full path's mask of a verify chunk without grammar, before its
        # bonus and target gathers: the chunk logits are that path's.
        assert candidate_head.gathered_logits, "min_tokens on a rank's vocab shard"
        logits = runner._mask_min_tokens(
            logits,
            min_tokens.verify_logits_rows(
                min_toks,
                cur_start_idx,
                md.draft_lengths_cpu[: cur_end_idx - cur_start_idx].tolist(),
            ),
            min_toks,
        )
    num_bonus = md.bonus_logits_indices.shape[0]
    num_targets = md.target_logits_indices.shape[0]
    device = logits.device
    # Greedy padding rows never send the step to the full vocabulary.
    temps, top_k, top_p = runner._build_padded_sampling_params(
        cur_start_idx,
        cur_end_idx,
        logits,
        padded_num_reqs=num_bonus,
        pad_temperature=0.0,
    )
    # Padding slots hold segment id cur_end_idx - cur_start_idx, a greedy
    # padding row or, when requests fill the tables, one past them: clamp,
    # and keep those slots greedy.
    segment_ids = md.segment_ids.clamp(max=num_bonus - 1)
    slot_temps = temps[segment_ids].masked_fill(
        (md.segment_ids >= num_bonus)[:, None], 0.0
    )
    # Draw order and dtypes follow _sample_spec_verify_chunk: bonus, accept
    # and recovery uniforms, float32, one per merged candidate.
    bonus_u = torch.rand(
        (num_bonus, width),
        dtype=torch.float32,
        device=device,
        generator=sampling_generator,
    )
    accept_u = torch.rand(
        md.draft_token_ids.shape,
        dtype=torch.float32,
        device=device,
        generator=sampling_generator,
    )
    recover_u = torch.rand(
        (num_targets, width),
        dtype=torch.float32,
        device=device,
        generator=sampling_generator,
    )
    # Key for the full-vocabulary draws of a step whose candidates are not
    # exact.
    seed = (torch.rand(2, device=device, generator=sampling_generator) * (1 << 24)).to(
        torch.int32
    )
    synthetic = runner.rejection_sampler.synthetic_mode
    rates = accept_u
    if synthetic:
        conditional_rates = runner.rejection_sampler.synthetic_conditional_rates
        assert conditional_rates is not None
        rates = conditional_rates[md.group_indices.to(torch.int64)]
    sampling = (
        md.draft_token_ids,
        temps,
        top_k,
        top_p,
        slot_temps,
        top_k[segment_ids],
        top_p[segment_ids],
        bonus_u,
        accept_u,
        recover_u,
        rates,
        seed,
    )
    # The program takes the bonus and verified rows of the chunk's logits.
    if candidate_head.gathered_logits:
        bonus_token_ids, accepted, recovered, exact = gathered_verify_decisions(
            logits,
            md.bonus_logits_indices,
            md.target_logits_indices,
            *sampling,
            vocab_size=head.org_vocab_size,
            num_shards=head.tp_size,
            shard_width=head.num_embeddings_per_partition,
            kc=width,
            synthetic=synthetic,
        )
    else:
        bonus_token_ids, accepted, recovered, exact = candidate_verify_decisions(
            logits,
            md.bonus_logits_indices,
            md.target_logits_indices,
            candidate_head.bounds,
            *sampling,
            vocab_size=head.org_vocab_size,
            kc=width,
            synthetic=synthetic,
        )
    counts = candidate_head.counts
    if counts.fallbacks is None:
        counts.fallbacks = torch.zeros((), dtype=torch.int32).to(device)
    selected, counts.fallbacks = candidate_rejection_output(
        md.draft_token_ids,
        accepted,
        recovered,
        md.draft_lengths,
        bonus_token_ids,
        md.segment_ids,
        md.group_indices,
        exact,
        counts.fallbacks,
        runner.speculative_config.num_speculative_tokens,
    )
    return selected


def _local_logits_warm_shapes(runner: TPUModelRunner) -> list[tuple[int, int]]:
    """(num_tokens, rows) of `compute_selected_shard_logits`, which only verify
    chunks call, on `final_logits_indices`: every verify logits length
    (`_spec_verify_warm_pairs`, up to max_num_reqs x (K + 1) rows) under every
    token bucket that holds it."""
    lengths = dict.fromkeys(length for length, _ in runner._spec_verify_warm_pairs())
    return [
        (num_tokens, length)
        for num_tokens in runner.num_tokens_paddings
        for length in lengths
        if length <= num_tokens
    ]


def precompile_local_logits(runner: TPUModelRunner) -> None:
    """The local logits at `_local_logits_warm_shapes`; none for a
    `gathered_logits` head, whose chunks keep the full path's logits."""
    assert runner._candidate_head is not None
    if runner._candidate_head.gathered_logits:
        return
    hsize = runner.model_config.get_hidden_size()
    with runner._precompile_timed("compute_selected_shard_logits"):
        dummy_hidden = None
        for num_tokens, rows in _local_logits_warm_shapes(runner):
            if dummy_hidden is None or dummy_hidden.shape[0] != num_tokens:
                dummy_hidden = torch.zeros(
                    (num_tokens, hsize),
                    dtype=runner._hidden_states_dtype,
                ).to(runner.device)
            indices = torch.zeros(rows, dtype=torch.int32).to(runner.device)
            out = runner.compute_selected_shard_logits(dummy_hidden, indices)
            synchronize_tensors(out)


def precompile_verify(runner: TPUModelRunner) -> None:
    """The candidate verify at every width of CANDIDATE_WIDTHS and every shape
    of the rejection-sampler sweep (`_spec_verify_warm_pairs`), with the
    dtypes of get_spec_decode_metadata."""
    candidate_head = runner._candidate_head
    assert candidate_head is not None
    device = runner.device
    # `chunk_logits`' width: the vocabulary, or this rank's shard.
    head = candidate_head.head
    width = (
        head.org_vocab_size
        if candidate_head.gathered_logits
        else head.num_embeddings_per_partition
    )

    def zeros(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(shape, dtype=dtype).to(device)

    with runner._precompile_timed("candidate_verify"):
        for (num_tokens, num_reqs), (kc, _) in itertools.product(
            runner._spec_verify_warm_pairs(), CANDIDATE_WIDTHS
        ):
            target_logits_indices = zeros((num_tokens,), torch.int32)
            md = SpecDecodeMetadata(
                draft_token_ids=zeros((num_tokens,), torch.int32),
                draft_lengths=zeros((num_reqs,), torch.int32),
                draft_lengths_cpu=np.zeros(num_reqs, dtype=np.int32),
                target_logits_indices=target_logits_indices,
                bonus_logits_indices=zeros((num_reqs,), torch.int32),
                final_logits_indices=target_logits_indices,
                segment_ids=zeros((num_tokens,), torch.int64),
                group_indices=zeros((num_tokens,), torch.int32),
            )
            warm_logits = zeros((num_tokens, width), runner._hidden_states_dtype)
            out = sample_verify_chunk(
                runner,
                CandidateLogits(warm_logits, kc),
                md,
                0,
                0,
                runner._get_sampling_generator(),
                None,
            )
            synchronize_tensors(out)
            logger.info(
                "  -- padded_logits_length: %d, num_seqs: %d, candidates per shard: %d",
                num_tokens,
                num_reqs,
                kc,
            )
