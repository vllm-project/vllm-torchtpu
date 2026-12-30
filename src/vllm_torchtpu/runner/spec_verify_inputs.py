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
"""The runner's non-greedy spec-verify inputs, for a model's
`ModelHooks.sample_verify_chunk`.

A model that samples the non-greedy verify of a chunk itself (for example as
one fused program) must use the runner's per-request sampling parameters and
its random draws, in the order the runner's own branch of
`TPUModelRunner._sample_spec_verify_chunk` takes them, or its tokens differ
from the runner's for the same seed. `verify_inputs` builds them from the
hook's `VerifyChunk`; `warm_verify_inputs` builds zero inputs of the same
shapes and dtypes for the model's `ModelHooks.precompile`.

Nothing in the runner calls this module: with no model hook (every model on
main) the runner's verify is unchanged.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from vllm_torchtpu.runner import min_tokens as min_tokens_mask
from vllm_torchtpu.spec_decode.draft_probs_store import sampling_drafter

if TYPE_CHECKING:
    from vllm_torchtpu.layers.adapter.sample.rejection_sampler import SparseDraftProbs
    from vllm_torchtpu.runner.model_adapters import VerifyChunk
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


@dataclass(frozen=True, kw_only=True)
class SpecVerifyInputs:
    """One non-greedy verify chunk, as the runner's own branch sees it.

    `logits` are the chunk's full logits, with the min_tokens stop tokens
    masked. `temperatures`, `top_k`, `top_p` are per request ([num_reqs, 1],
    from `_build_padded_sampling_params`). `bonus_u` [num_reqs, vocab],
    `accept_u` (shaped like `draft_token_ids`) and `recover_u`
    [num_tokens, vocab] are the runner's draws, in its order.
    `draft_probs` is q, the distribution each draft token was sampled from,
    when the drafter sampled the chunk's drafts (`[num_tokens, vocab]`
    float32 for dense proposers such as DSpark, or `SparseDraftProbs` for
    sparse proposers such as DFlash2); the runner's branch passes it to the
    rejection sampler as `draft_probs`. None otherwise, which the sampler
    verifies as one-hot: under greedy drafting, and for a sampling
    drafter's chunk with a request that has no q row or draft length above
    `num_speculative_tokens` (`SamplingDrafter.gather_draft_probs`).
    `topk_candidates` and `apply_topk_topp` are the runner's per-step sampler
    choices; `any_top_k` is False when no running request sets top-k.

    Padding rows of `segment_ids` (past the real draft tokens) hold the real
    request count of the chunk, which can equal `temperatures.shape[0]` when
    the chunk fills its request bucket: clamp or mask them before indexing
    per-request tensors.
    """

    logits: torch.Tensor
    bonus_logits_indices: torch.Tensor
    target_logits_indices: torch.Tensor
    draft_token_ids: torch.Tensor
    num_draft_tokens: torch.Tensor
    segment_ids: torch.Tensor
    group_indices: torch.Tensor
    temperatures: torch.Tensor
    top_k: torch.Tensor
    top_p: torch.Tensor
    bonus_u: torch.Tensor
    accept_u: torch.Tensor
    recover_u: torch.Tensor
    draft_probs: torch.Tensor | SparseDraftProbs | None
    synthetic_conditional_rates: torch.Tensor | None
    synthetic_mode: bool
    max_draft_tokens: int
    topk_candidates: int
    apply_topk_topp: bool
    any_top_k: bool


def verify_inputs(
    runner: TPUModelRunner, chunk: VerifyChunk
) -> SpecVerifyInputs | None:
    """The chunk's `SpecVerifyInputs` when the runner would take its
    non-greedy, grammar-free, processor-free branch, else None (greedy,
    top-tokens, grammar or chunk-processor chunks keep the runner's verify).

    Takes the runner's random draws from ``chunk.sampling_generator`` (bonus,
    accept, recover), so call it only when the model then samples the chunk
    and returns its tokens from the hook.
    """
    if (
        chunk.all_greedy
        or chunk.top_tokens
        or chunk.grammar_output is not None
        or chunk.processors
    ):
        return None
    md = chunk.md
    assert md.draft_token_ids is not None, "deferred draft_token_ids never filled"
    assert runner.rejection_sampler is not None
    assert runner.speculative_config is not None
    start, end = chunk.cur_start_idx, chunk.cur_end_idx
    logits = chunk.logits
    min_toks = chunk.min_toks or {}
    if min_toks and any(start <= i < end for i in min_toks):
        # Without a grammar the runner masks the full logits.
        draft_lengths = md.draft_lengths_cpu[: end - start]
        logits = runner._mask_min_tokens(
            logits,
            min_tokens_mask.verify_logits_rows(min_toks, start, draft_lengths.tolist()),
            min_toks,
        )
    num_reqs = md.bonus_logits_indices.shape[0]
    num_tokens = md.target_logits_indices.shape[0]
    vocab = logits.shape[-1]
    temperatures, top_k, top_p = runner._build_padded_sampling_params(
        start, end, logits, padded_num_reqs=num_reqs
    )
    draw = functools.partial(
        torch.rand,
        dtype=torch.float32,
        device=logits.device,
        generator=chunk.sampling_generator,
    )
    bonus_u = draw((num_reqs, vocab))
    accept_u = draw(md.draft_token_ids.shape)
    recover_u = draw((num_tokens, vocab))
    return SpecVerifyInputs(
        logits=logits,
        bonus_logits_indices=md.bonus_logits_indices,
        target_logits_indices=md.target_logits_indices,
        draft_token_ids=md.draft_token_ids,
        num_draft_tokens=md.draft_lengths,
        segment_ids=md.segment_ids,
        group_indices=md.group_indices,
        temperatures=temperatures,
        top_k=top_k,
        top_p=top_p,
        bonus_u=bonus_u,
        accept_u=accept_u,
        recover_u=recover_u,
        draft_probs=runner._gather_spec_draft_probs(md, start, end),
        synthetic_conditional_rates=runner.rejection_sampler.synthetic_conditional_rates,
        synthetic_mode=runner.rejection_sampler.synthetic_mode,
        max_draft_tokens=runner.speculative_config.num_speculative_tokens,
        topk_candidates=runner._sampler_topk_candidates(start, end, None),
        apply_topk_topp=runner._sampler_applies_topk_topp(),
        any_top_k=not runner.input_batch.no_top_k,
    )


def warm_verify_inputs(
    runner: TPUModelRunner,
    num_tokens: int,
    num_reqs: int,
    *,
    with_draft_probs: bool = False,
) -> SpecVerifyInputs:
    """Zero `SpecVerifyInputs` at one (padded_logits_length, padded_num_reqs)
    pair of the runner's verify sweep (`_spec_verify_warm_pairs`), with the
    dtypes of `get_spec_decode_metadata` and `verify_inputs`, at
    ``topk_candidates=0``, ``apply_topk_topp=True`` and ``any_top_k=True``.
    `with_draft_probs` takes q from
    `sampling_drafter(runner.drafter).warmup_draft_probs(...)` (matching the
    runner's verify warmup, so sparse drafters warm a `SparseDraftProbs` and
    dense drafters warm `[num_tokens, vocab]` float32), falling back to a
    dense zero `[num_tokens, vocab]` tensor when no sampling drafter is
    attached; else `draft_probs` is None. A drafter
    that samples its drafts (`draft_probs_store.sampling_drafter`) verifies a chunk with
    or without q (see `SpecVerifyInputs`), so a model warms both for one, as
    the runner's own verify warmup does.
    """
    assert runner.rejection_sampler is not None
    assert runner.speculative_config is not None
    device = runner.device
    vocab = runner.vocab_size
    logits_dtype = runner._hidden_states_dtype

    def zeros(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(shape, dtype=dtype).to(device)

    segment_ids = zeros((num_tokens,), torch.int64)
    group_indices = zeros((num_tokens,), torch.int32)
    draft_probs: torch.Tensor | SparseDraftProbs | None = None
    if with_draft_probs:
        drafter = sampling_drafter(runner.drafter)
        draft_probs = (
            drafter.warmup_draft_probs(segment_ids, group_indices)
            if drafter is not None
            else zeros((num_tokens, vocab), torch.float32)
        )

    return SpecVerifyInputs(
        logits=zeros((num_tokens, vocab), logits_dtype),
        bonus_logits_indices=zeros((num_reqs,), torch.int32),
        target_logits_indices=zeros((num_tokens,), torch.int32),
        draft_token_ids=zeros((num_tokens,), torch.int32),
        num_draft_tokens=zeros((num_reqs,), torch.int32),
        segment_ids=segment_ids,
        group_indices=group_indices,
        temperatures=torch.ones((num_reqs, 1), dtype=logits_dtype).to(device),
        top_k=zeros((num_reqs, 1), torch.int32),
        top_p=torch.ones((num_reqs, 1), dtype=torch.float32).to(device),
        bonus_u=zeros((num_reqs, vocab), torch.float32),
        accept_u=zeros((num_tokens,), torch.float32),
        recover_u=zeros((num_tokens, vocab), torch.float32),
        draft_probs=draft_probs,
        synthetic_conditional_rates=runner.rejection_sampler.synthetic_conditional_rates,
        synthetic_mode=runner.rejection_sampler.synthetic_mode,
        max_draft_tokens=runner.speculative_config.num_speculative_tokens,
        topk_candidates=0,
        apply_topk_topp=True,
        any_top_k=True,
    )
