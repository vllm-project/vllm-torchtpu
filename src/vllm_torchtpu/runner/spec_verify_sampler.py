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
"""Optional model-supplied sampler for the non-greedy spec-decode verify.

A target model class may define the method ``spec_verify_sampler()``
(`SupportsSpecVerifySampler`) that returns an object with the
`SpecVerifySampler` methods, or None. The runner then hands that object the
non-greedy, grammar-free verify of each chunk (bonus sampling and rejection)
instead of running its own programs. The runner still builds the per-request
sampling parameters and takes the random draws, in the order its own path
takes them, so a sampler that computes the same math returns the same tokens.

With no such method (the default, every model on main) the runner's own verify
runs unchanged.

Rules a sampler must follow:

- Padding rows of `segment_ids` (past the real draft tokens) hold the real
  request count of the chunk, which can equal `temperatures.shape[0]` when
  the chunk fills its request bucket. A sampler must not index per-request
  tensors with them unguarded (clamp, or mask them out as the runner does).
- `any_top_k` is a per-step value. A sampler that selects a program on it
  must warm both values itself in `precompile`, which always gets
  `any_top_k=True`.
- The graphs `precompile` compiles must hold no collective: the runner calls
  it inside the rejection-sampler sweep, which each local rank starts at its
  own shape (`_rotate_precompile_sweep` in tpu_runner.py).
- The runner calls ``spec_verify_sampler()`` once, after the model loads,
  and keeps the result for the life of the runner.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import torch

from vllm_torchtpu.layers.adapter.sample.top_k_top_p import random_sampler_variants

if TYPE_CHECKING:
    from vllm_torchtpu.runner.speculative_decoding_manager import SpecDecodeMetadata
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


@dataclass(frozen=True, kw_only=True)
class SpecVerifyInputs:
    """One verify chunk, as the runner's own non-greedy path would see it.

    `temperatures`, `top_k`, `top_p` are per request ([num_reqs, 1], from
    `_build_padded_sampling_params`). `bonus_u` [num_reqs, vocab], `accept_u`
    (shaped like `draft_token_ids`) and `recover_u` [num_tokens, vocab] are
    the draws the runner's path takes, in its order. `topk_candidates` and
    `apply_topk_topp` are the runner's per-step sampler choices;
    `any_top_k` is False when no running request sets top-k.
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
    synthetic_conditional_rates: torch.Tensor | None
    synthetic_mode: bool
    max_draft_tokens: int
    topk_candidates: int
    apply_topk_topp: bool
    any_top_k: bool


@runtime_checkable
class SpecVerifySampler(Protocol):
    def sample(self, inputs: SpecVerifyInputs) -> torch.Tensor:
        """The chunk's [num_reqs, max_draft_tokens + 1] tokens, as the
        runner's rejection sampler returns them."""
        ...

    def precompile(
        self,
        inputs: SpecVerifyInputs,
        sampler_variants: Sequence[tuple[int, bool]],
    ) -> None:
        """Compile every program `sample` can pick for these input shapes.

        `sampler_variants` lists the runner's (topk_candidates,
        apply_topk_topp) choices; `inputs` holds zero-filled dummies.
        """
        ...


@runtime_checkable
class SupportsSpecVerifySampler(Protocol):
    """Capability of a target model class that supplies its own verify
    sampler."""

    def spec_verify_sampler(self) -> SpecVerifySampler | None:
        """The model's `SpecVerifySampler`, or None for the runner's
        verify."""
        ...


def model_spec_verify_sampler(model: Any) -> SpecVerifySampler | None:
    """`model.spec_verify_sampler()`, or None when the model does not declare
    the capability or returns None."""
    if not isinstance(model, SupportsSpecVerifySampler):
        return None
    sampler = model.spec_verify_sampler()
    if sampler is not None and not isinstance(sampler, SpecVerifySampler):
        raise TypeError(
            "spec_verify_sampler() must return an object with sample() and "
            f"precompile(), got {type(sampler).__name__}"
        )
    return sampler


def _runner_inputs(runner: TPUModelRunner, **fields: Any) -> SpecVerifyInputs:
    """`SpecVerifyInputs` with the runner-wide fields filled in."""
    assert runner.rejection_sampler is not None
    assert runner.speculative_config is not None
    return SpecVerifyInputs(
        synthetic_conditional_rates=runner.rejection_sampler.synthetic_conditional_rates,
        synthetic_mode=runner.rejection_sampler.synthetic_mode,
        max_draft_tokens=runner.speculative_config.num_speculative_tokens,
        **fields,
    )


def sample_spec_verify(
    runner: TPUModelRunner,
    logits: torch.Tensor,
    md: SpecDecodeMetadata,
    cur_start_idx: int,
    cur_end_idx: int,
    sampling_generator: torch.Generator | None,
) -> torch.Tensor:
    """The non-greedy, grammar-free branch of the runner's
    `_sample_spec_verify_chunk` through the model's `spec_verify_sampler`.
    Builds the same sampling params and takes the same random draws in the
    same order as that branch (bonus, accept, recover)."""
    sampler = runner._spec_verify_sampler
    assert sampler is not None
    assert md.draft_token_ids is not None
    num_reqs = md.bonus_logits_indices.shape[0]
    num_tokens = md.target_logits_indices.shape[0]
    vocab = logits.shape[-1]
    req_temperatures, req_top_k, req_top_p = runner._build_padded_sampling_params(
        cur_start_idx,
        cur_end_idx,
        logits,
        padded_num_reqs=num_reqs,
    )
    topk_candidates = runner._sampler_topk_candidates(cur_start_idx, cur_end_idx, None)
    draw = functools.partial(
        torch.rand,
        dtype=torch.float32,
        device=logits.device,
        generator=sampling_generator,
    )
    bonus_u = draw((num_reqs, vocab))
    accept_u = draw(md.draft_token_ids.shape)
    recover_u = draw((num_tokens, vocab))
    return sampler.sample(
        _runner_inputs(
            runner,
            logits=logits,
            bonus_logits_indices=md.bonus_logits_indices,
            target_logits_indices=md.target_logits_indices,
            draft_token_ids=md.draft_token_ids,
            num_draft_tokens=md.draft_lengths,
            segment_ids=md.segment_ids,
            group_indices=md.group_indices,
            temperatures=req_temperatures,
            top_k=req_top_k,
            top_p=req_top_p,
            bonus_u=bonus_u,
            accept_u=accept_u,
            recover_u=recover_u,
            topk_candidates=topk_candidates,
            apply_topk_topp=runner._sampler_applies_topk_topp(),
            any_top_k=not runner.input_batch.no_top_k,
        )
    )


def precompile_spec_verify(
    runner: TPUModelRunner,
    dummy_logits: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
    draft_token_ids: torch.Tensor,
    draft_lengths: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    warm_accept_u: torch.Tensor,
    warm_recover_u: torch.Tensor,
) -> None:
    """Every program the model's `spec_verify_sampler` can pick at this
    (num_tokens, num_reqs) bucket of the runner's rejection-sampler sweep."""
    sampler = runner._spec_verify_sampler
    assert sampler is not None
    num_reqs = bonus_logits_indices.shape[0]
    device = dummy_logits.device
    temps = torch.ones((num_reqs, 1), dtype=dummy_logits.dtype).to(device)
    top_k = torch.zeros((num_reqs, 1), dtype=torch.int32).to(device)
    top_p = torch.ones((num_reqs, 1), dtype=torch.float32).to(device)
    bonus_u = torch.zeros((num_reqs, runner.vocab_size), dtype=torch.float32).to(device)
    sampler.precompile(
        _runner_inputs(
            runner,
            logits=dummy_logits,
            bonus_logits_indices=bonus_logits_indices,
            target_logits_indices=target_logits_indices,
            draft_token_ids=draft_token_ids,
            num_draft_tokens=draft_lengths,
            segment_ids=segment_ids,
            group_indices=group_indices,
            temperatures=temps,
            top_k=top_k,
            top_p=top_p,
            bonus_u=bonus_u,
            accept_u=warm_accept_u,
            recover_u=warm_recover_u,
            topk_candidates=0,
            apply_topk_topp=True,
            any_top_k=True,
        ),
        list(random_sampler_variants(runner._topk_candidate_blocks())),
    )
