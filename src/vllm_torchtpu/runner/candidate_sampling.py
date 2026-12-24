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
"""Runner side of ``TPU_CANDIDATE_SAMPLING``: non-greedy spec-decode verify
steps sampled from per-vocab-shard top-k candidates.

`resolve` arms the path at load, `step_eligible` decides it per step from host
metadata, `chunk_logits` is what execute_model keeps for a verify chunk in
place of the full path's logits (`CandidateLogits`), and `sample_verify_chunk`
stands in for `TPUModelRunner._sample_spec_verify_chunk` on such a chunk. The
device program is `layers/core/candidate_sampling.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import torch

from vllm_torchtpu.layers.adapter.sample.candidate_sampling import (
    MAX_TOP_K,
    CandidateLogits,
    candidate_verify_decisions,
    candidate_width,
    gathered_verify_decisions,
    shard_width_supported,
)
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    candidate_rejection_output,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner import distributed_sampling, min_tokens
from vllm_torchtpu.runner.model_adapters import hooks_own_verify, model_hooks
from vllm_torchtpu.runner.speculative_decoding_manager import SpecDecodeMetadata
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


@dataclass(frozen=True)
class CandidateHead:
    """The LM head the candidates come from."""

    # The module holding `lm_head` and its `logits_processor`.
    owner: torch.nn.Module
    # [2] int32 [start, end) of this rank's vocab shard.
    bounds: torch.Tensor
    # The TP group is smaller than the world (data parallelism): verify
    # chunks keep the full path's logits, all-gathered over the group, mask
    # min_tokens' stop tokens on them as the full path does, and each rank
    # takes every shard's candidates from them on its own. Otherwise each
    # rank keeps its logits shard and the program exchanges the candidates
    # on a mesh of the group.
    gathered_logits: bool = False

    @property
    def head(self) -> VocabParallelEmbedding:
        return cast("VocabParallelEmbedding", self.owner.lm_head)


def resolve(runner: TPUModelRunner) -> CandidateHead | None:
    """The head when non-greedy verify steps can sample from its shards, else
    None (one ``warning_once`` with the reason).

    Needs speculative decoding without draft_sample_method=probabilistic (the
    candidate verify takes each draft as one-hot), model hooks that leave the
    verify step to the runner, no pipeline or context parallelism, a head that
    `distributed_sampling` admits for shard-local sampling over the logits
    processor's vocabulary, contiguous equal vocab shards (the full-vocabulary
    fallback concatenates them) wide enough for the candidate selection, and
    bfloat16 logits (the candidate keys order bfloat16 values).

    A TP group that is the whole world runs the program on a mesh of it.
    Under data parallelism it is smaller than the world, which torch_tpu
    refuses as a program mesh: the head is then `gathered_logits`, whose
    verify chunks issue exactly the full path's collectives (the logits
    all-gather, which an idle DP lockstep engine's `_dummy_run` pairs), so
    the engines need not agree on the path each step.
    """
    parallel = runner.parallel_config
    owner = None
    reason = None
    if runner.speculative_config is None:
        reason = "no speculative decoding"
    elif sampling_drafter(runner.drafter) is not None:
        # Read before the drafter loads: a sampling drafter whose load falls
        # back to greedy drafting stays refused.
        reason = "draft_sample_method=probabilistic"
    elif hooks_own_verify(model_hooks(runner)):
        reason = "the model's hooks compute or sample its verify chunks"
    elif parallel.world_size != parallel.tensor_parallel_size:
        # Only the last pipeline stage holds the head (the stages' spec
        # warmups would differ), and context parallelism may compute the
        # logits from selected rows, past `chunk_logits`.
        reason = "pipeline or context parallelism"
    else:
        # No EP lockstep refusal: the mesh arms only without DP, and gathered
        # logits keep the full path's collectives.
        owner, reason = distributed_sampling.vocab_shard_head_owner(
            runner.model, dp_lockstep=False
        )
    if owner is not None:
        head = cast("VocabParallelEmbedding", owner.lm_head)
        processor = cast("LogitsProcessor", owner.logits_processor)
        si = head.shard_indices
        width = head.num_embeddings_per_partition
        if si.org_vocab_start_index != head.tp_rank * width:
            reason = f"vocab shard {si.org_vocab_start_index} not at rank x {width}"
        elif processor.org_vocab_size != head.org_vocab_size:
            reason = "logits processor vocabulary differs from the LM head's"
        elif not shard_width_supported(width):
            reason = f"vocab shard of {width} columns"
        elif runner.model_config.dtype != torch.bfloat16 or (
            processor.head_dtype not in (None, torch.bfloat16)
        ):
            reason = "logits are not bfloat16"
    if reason is not None:
        logger.warning_once(
            "Ignoring TPU_CANDIDATE_SAMPLING=1: %s. Verify steps sample the "
            "full logits.",
            reason,
        )
        return None
    assert owner is not None
    head = cast("VocabParallelEmbedding", owner.lm_head)
    gathered_logits = parallel.data_parallel_size > 1
    logger.info(
        "Candidate sampling: on | vocab %d over %d shards, %d candidates "
        "per row, top_k <= %d, %s",
        head.org_vocab_size,
        head.tp_size,
        candidate_width(head.tp_size),
        MAX_TOP_K,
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


def step_eligible(
    input_batch: InputBatch, requests: Mapping[str, CachedRequestState]
) -> bool:
    """Whether the step's non-greedy verify chunks may sample from candidates:
    what `distributed_sampling.step_eligible` checks (not all greedy, no
    logprobs or grammar, which read the full logits), and every request
    greedy or keeping at most MAX_TOP_K tokens. The runner also keeps steps
    with penalties, a thinking budget or trace replay on the full logits, and
    steps with min_tokens unless the head is `gathered_logits`."""
    if not distributed_sampling.step_eligible(
        input_batch, requests, feature="TPU_CANDIDATE_SAMPLING"
    ):
        return False
    n = input_batch.num_reqs
    temps = input_batch.temperature_cpu_tensor[:n]
    top_k = input_batch.top_k_cpu_tensor[:n]
    if not bool(((temps == 0) | ((top_k >= 1) & (top_k <= MAX_TOP_K))).all()):
        logger.info_once(
            "TPU_CANDIDATE_SAMPLING: steps with a sampled request without "
            "top_k or with top_k > %d sample the full vocabulary",
            MAX_TOP_K,
        )
        return False
    return True


def chunk_logits(
    runner: TPUModelRunner, hidden_states: torch.Tensor, logits_indices: torch.Tensor
) -> CandidateLogits:
    """The logits a verify chunk of an eligible step keeps: this rank's shard
    of the rows at `logits_indices`, or for a `gathered_logits` head the full
    path's logits, with its all-gather over the TP group (the collective an
    idle DP lockstep engine's `_dummy_run` pairs)."""
    candidate_head = runner._candidate_head
    assert candidate_head is not None
    if candidate_head.gathered_logits:
        return CandidateLogits(
            runner._logits_at_dp_vocab_rows(hidden_states, logits_indices)
        )
    return CandidateLogits(
        runner.compute_selected_shard_logits(hidden_states, logits_indices)
    )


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
    logits: torch.Tensor,
    md: SpecDecodeMetadata,
    cur_start_idx: int,
    cur_end_idx: int,
    sampling_generator: torch.Generator | None,
    min_toks: min_tokens.MinTokensState | None,
) -> torch.Tensor:
    """`_sample_spec_verify_chunk` for a non-greedy chunk from `chunk_logits`:
    the same distributions, drawn over per-shard top-k candidates
    (layers.core.candidate_sampling). ``min_toks``: the step's rows still
    below min_tokens, none unless the head is `gathered_logits`."""
    candidate_head = runner._candidate_head
    assert candidate_head is not None
    assert runner.rejection_sampler is not None
    assert runner.speculative_config is not None
    assert md.draft_token_ids is not None, "deferred draft_token_ids never filled"
    head = candidate_head.head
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
    # Padding rows take top_k = 1, so, like greedy rows, they never send the
    # step to the full vocabulary.
    temps, top_k, top_p = runner._build_padded_sampling_params(
        cur_start_idx,
        cur_end_idx,
        logits,
        padded_num_reqs=num_bonus,
        pad_top_k=1,
    )
    width = candidate_width(head.tp_size)
    # Draw order and dtypes follow _sample_spec_verify_chunk: bonus, accept
    # and recovery uniforms, float32.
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
        temps[md.segment_ids],
        top_k[md.segment_ids],
        top_p[md.segment_ids],
        bonus_u,
        accept_u,
        recover_u,
        rates,
        seed,
    )
    if candidate_head.gathered_logits:
        # The program takes the bonus and verified rows itself.
        bonus_token_ids, accepted, recovered, _ = gathered_verify_decisions(
            logits,
            md.bonus_logits_indices,
            md.target_logits_indices,
            *sampling,
            vocab_size=head.org_vocab_size,
            num_shards=head.tp_size,
            shard_width=head.num_embeddings_per_partition,
            synthetic=synthetic,
        )
    else:
        bonus_rows, target_rows = runner.spec_gather_bonus_and_target_logits(
            logits, md.bonus_logits_indices, md.target_logits_indices
        )
        bonus_token_ids, accepted, recovered, _ = candidate_verify_decisions(
            bonus_rows,
            target_rows,
            candidate_head.bounds,
            *sampling,
            vocab_size=head.org_vocab_size,
            synthetic=synthetic,
        )
    return candidate_rejection_output(
        accepted,
        recovered,
        md.draft_token_ids,
        md.draft_lengths,
        bonus_token_ids,
        md.segment_ids,
        md.group_indices,
        runner.speculative_config.num_speculative_tokens,
    )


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
    """The candidate verify at every shape of the rejection-sampler sweep
    (`_spec_verify_warm_pairs`), with the dtypes of get_spec_decode_metadata."""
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
        for num_tokens, num_reqs in runner._spec_verify_warm_pairs():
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
                runner, warm_logits, md, 0, 0, runner._get_sampling_generator(), None
            )
            synchronize_tensors(out)
            logger.info(
                "  -- padded_logits_length: %d, num_seqs: %d", num_tokens, num_reqs
            )
