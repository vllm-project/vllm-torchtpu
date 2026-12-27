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
"""Unit tests for EP-sharded non-greedy sampling eligibility & DP lockstep."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from vllm import SamplingParams
from vllm.sampling_params import StructuredOutputsParams

from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    PLACEHOLDER_TOKEN_ID,
    RejectionSampler,
)
from vllm_torchtpu.runner import dp_vocab_sampling_helper as helper
from vllm_torchtpu.runner import min_tokens
from vllm_torchtpu.runner.model_adapters import ModelHooks
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


def _make_batch(
    *params: SamplingParams,
    max_num_logprobs: int | None = None,
    logprob_token_ids: dict[str, list[int]] | None = None,
):
    requests = {
        f"r{i}": SimpleNamespace(sampling_params=p) for i, p in enumerate(params)
    }
    input_batch = SimpleNamespace(
        all_greedy=all(p.temperature == 0 for p in params),
        max_num_logprobs=max_num_logprobs,
        logprob_token_ids={} if logprob_token_ids is None else logprob_token_ids,
        req_ids=[*requests, None],
        req_id_to_index={r: i for i, r in enumerate(requests)},
    )
    return input_batch, requests


def _make_runner_for_eligibility(
    *params: SamplingParams,
    has_owner: bool = True,
    max_num_logprobs: int | None = None,
    logprob_token_ids: dict[str, list[int]] | None = None,
    min_tokens_active: bool = False,
    rep_pen_active: bool = False,
    thinking_budget_req: str | None = None,
    custom_hook_cls: type[ModelHooks] | None = None,
) -> TPUModelRunner:
    runner = object.__new__(TPUModelRunner)
    runner._dp_vocab_sample_owner = object() if has_owner else None
    runner._greedy_head_owner = object()
    runner.input_batch, runner.requests = _make_batch(
        *params,
        max_num_logprobs=max_num_logprobs,
        logprob_token_ids=logprob_token_ids,
    )
    mt = min_tokens.MinTokensTracker()
    if min_tokens_active and runner.input_batch.req_id_to_index:
        first_req = next(iter(runner.input_batch.req_id_to_index))
        mt.add(first_req, SamplingParams(min_tokens=5, stop_token_ids=[1]))
    runner._min_tokens = mt
    runner._repetition_penalty = SimpleNamespace(active=lambda _b: rep_pen_active)
    runner._thinking_budget = (
        SimpleNamespace(requests={thinking_budget_req}) if thinking_budget_req else None
    )
    if custom_hook_cls is not None:
        runner.model_hooks = custom_hook_cls()
    return runner


class _CustomVerifyLogitsHook(ModelHooks):
    def verify_logits(self, runner, hidden_states, logits_indices):
        return super().verify_logits(runner, hidden_states, logits_indices)


class _CustomSampleVerifyHook(ModelHooks):
    def sample_verify_chunk(self, runner, chunk):
        return super().sample_verify_chunk(runner, chunk)


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        pytest.param({}, True, id="eligible_nongreedy"),
        pytest.param({"has_owner": False}, False, id="no_owner"),
        pytest.param({"max_num_logprobs": 1}, False, id="logprobs"),
        pytest.param(
            {"logprob_token_ids": {"r0": [42]}}, False, id="token_id_logprobs"
        ),
        pytest.param(
            {"logprob_token_ids": {"r0": []}}, True, id="empty_token_id_logprobs"
        ),
        pytest.param({"min_tokens_active": True}, False, id="min_tokens"),
        pytest.param({"rep_pen_active": True}, False, id="repetition_penalty"),
        pytest.param({"thinking_budget_req": "r0"}, False, id="thinking_budget"),
        pytest.param(
            {"thinking_budget_req": "other_req"},
            True,
            id="thinking_budget_unrelated_req",
        ),
        pytest.param(
            {"custom_hook_cls": _CustomVerifyLogitsHook},
            False,
            id="custom_verify_logits_hook",
        ),
        pytest.param(
            {"custom_hook_cls": _CustomSampleVerifyHook},
            False,
            id="custom_sample_verify_hook",
        ),
    ],
)
def test_local_dp_vocab_sample_eligible_truth_table(kwargs, expected):
    p0 = SamplingParams(temperature=1.0, top_p=0.95)
    p1 = SamplingParams(temperature=0.0)
    runner = _make_runner_for_eligibility(p0, p1, **kwargs)
    assert runner._local_dp_vocab_sample_eligible() is expected


def test_local_dp_vocab_sample_ineligible_with_structured_outputs():
    p0 = SamplingParams(temperature=1.0, top_p=0.95)
    grammar = SamplingParams(
        temperature=1.0,
        structured_outputs=StructuredOutputsParams(regex="[ab]+"),
    )
    runner = _make_runner_for_eligibility(p0, grammar)
    assert not runner._local_dp_vocab_sample_eligible()


@pytest.mark.parametrize(
    "rank_inputs, has_greedy_owner, has_dp_sample_owner, "
    "exp_top_tokens, exp_dp_vocab_sample",
    [
        # All greedy + greedy owner -> greedy top_tokens wins strictly over
        # dp_vocab_sample (zero greedy regression).
        pytest.param(
            [(16, 1, 0, 0), (16, 1, 0, 0)],
            True,
            True,
            True,
            False,
            id="all_greedy_prefers_top_tokens",
        ),
        # Mixed DP: rank 0 greedy (can use both), rank 1 non-greedy (cannot use
        # top_tokens, can use dp_vocab_sample) -> dp_vocab_sample wins.
        pytest.param(
            [(16, 1, 0, 0), (16, 1, 1, 0)],
            True,
            True,
            False,
            True,
            id="mixed_greedy_and_nongreedy_takes_dp_vocab_sample",
        ),
        # Partial DP idle: rank 0 non-greedy, rank 1 idle (passes default 0, 0)
        # -> dp_vocab_sample stays active across both ranks.
        pytest.param(
            [(16, 1, 1, 0), (0, 0, 0, 0)],
            True,
            True,
            False,
            True,
            id="partial_idle_dp_rank_keeps_dp_vocab_sample",
        ),
        # Any single DP rank with grammar/logprobs/min_tokens/rep_pen/thinking
        # sets local_cannot_use_dp_vocab_sample=1 -> all ranks safely fall back.
        pytest.param(
            [(16, 1, 1, 0), (16, 1, 1, 1)],
            True,
            True,
            False,
            False,
            id="single_ineligible_rank_degrades_all_ranks",
        ),
        # No dp_vocab_sample_owner -> always False even when all flags 0.
        pytest.param(
            [(16, 1, 1, 0), (0, 0, 0, 0)],
            True,
            False,
            False,
            False,
            id="disabled_without_owner",
        ),
        # All greedy with TPU_GREEDY_TOP_TOKENS off (no greedy owner) -> falls
        # through to dp_vocab_sample if owner exists.
        pytest.param(
            [(16, 1, 0, 0), (16, 1, 0, 0)],
            False,
            True,
            False,
            True,
            id="greedy_without_top_tokens_owner_uses_dp_vocab_sample",
        ),
    ],
)
def test_dp_coordinated_step_mixed_batch_truth_table(
    rank_inputs,
    has_greedy_owner,
    has_dp_sample_owner,
    exp_top_tokens,
    exp_dp_vocab_sample,
):
    """Verifies DP-wide MAX all-reduce coordination for slot 8 (top_tokens)
    and slot 9 (dp_vocab_sample) across busy, greedy, idle, and ineligible
    DP ranks."""
    dp_size = len(rank_inputs)
    runners = []
    for _ in range(dp_size):
        r = object.__new__(TPUModelRunner)
        r._dp_lockstep_enabled = lambda: True  # type: ignore[method-assign]
        r.num_tokens_paddings = [16, 32, 48]
        r._greedy_head_owner = object() if has_greedy_owner else None
        r._dp_vocab_sample_owner = object() if has_dp_sample_owner else None
        runners.append(r)

    # Simulate exact MAX all-reduce across DP ranks.
    captured: list[torch.Tensor] = []

    def fake_all_reduce(tensor, op=None, group=None):
        captured.append(tensor.clone())

    # First pass collects per-rank vectors; compute elementwise MAX.
    for dp_rank, (r, (toks, chunks, no_top, no_dp)) in enumerate(
        zip(runners, rank_inputs, strict=True)
    ):
        dp_group = SimpleNamespace(
            rank_in_group=dp_rank, world_size=dp_size, cpu_group="cpu"
        )
        with (
            patch(
                "vllm.distributed.parallel_state.get_dp_group", return_value=dp_group
            ),
            patch("torch.distributed.all_reduce", side_effect=fake_all_reduce),
        ):
            r._dp_coordinated_step(
                toks,
                chunks,
                local_cannot_use_top_tokens=no_top,
                local_cannot_use_dp_vocab_sample=no_dp,
            )

    reduced = torch.stack(captured).amax(dim=0)

    def apply_reduced(tensor, op=None, group=None):
        tensor.copy_(reduced)

    for dp_rank, (r, (toks, chunks, no_top, no_dp)) in enumerate(
        zip(runners, rank_inputs, strict=True)
    ):
        dp_group = SimpleNamespace(
            rank_in_group=dp_rank, world_size=dp_size, cpu_group="cpu"
        )
        with (
            patch(
                "vllm.distributed.parallel_state.get_dp_group", return_value=dp_group
            ),
            patch("torch.distributed.all_reduce", side_effect=apply_reduced),
        ):
            r._dp_coordinated_step(
                toks,
                chunks,
                local_cannot_use_top_tokens=no_top,
                local_cannot_use_dp_vocab_sample=no_dp,
            )
        assert r._dp_step_all_top_tokens is exp_top_tokens
        assert r._dp_step_all_dp_vocab_sample is exp_dp_vocab_sample


def test_row_sampling_param_builders_and_scatter_row_draft_ids():
    vocab = 1000
    input_batch = SimpleNamespace(
        temperature_cpu_tensor=torch.tensor([0.7, 0.0, 1.0], dtype=torch.float32),
        top_k_cpu_tensor=torch.tensor([vocab, 50, 0], dtype=torch.int32),
        top_p_cpu_tensor=torch.tensor([0.95, 1.0, 0.9], dtype=torch.float32),
        temperature_cpu=np.array([0.7, 0.0, 1.0], dtype=np.float32),
        top_k_cpu=np.array([vocab, 50, 0], dtype=np.int32),
        top_p_cpu=np.array([0.95, 1.0, 0.9], dtype=np.float32),
    )

    temps, top_k, top_p = helper.build_plain_row_sampling_params(
        input_batch, 0, 3, vocab, target_rows=5, device=torch.device("cpu")
    )
    assert temps.tolist() == pytest.approx([0.7, 0.0, 1.0, 0.0, 0.0])
    assert top_k.tolist() == [0, 50, 0, 0, 0]
    assert top_p.tolist() == pytest.approx([0.95, 1.0, 0.9, 1.0, 1.0])

    # Spec verify: req 0 has 2 drafts (3 rows), req 1 has 0 drafts (1 row),
    # req 2 has 1 draft (2 rows) -> 6 active rows + 2 neutral padded rows.
    draft_lengths = np.array([2, 0, 1, 0], dtype=np.int32)
    s_t, s_k, s_p = helper.build_spec_row_sampling_params(
        input_batch,
        0,
        3,
        draft_lengths,
        vocab,
        target_rows=8,
        device=torch.device("cpu"),
    )
    assert s_t.tolist() == pytest.approx([0.7, 0.7, 0.7, 0.0, 1.0, 1.0, 0.0, 0.0])
    assert s_k.tolist() == [0, 0, 0, 50, 0, 0, 0, 0]
    assert s_p.tolist() == pytest.approx([0.95, 0.95, 0.95, 1.0, 0.9, 0.9, 1.0, 1.0])

    # Scatter draft ids: rows [0, 1] are req 0 drafts, row 2 is req 0 bonus,
    # row 3 is req 1 bonus, row 4 is req 2 draft, row 5 is req 2 bonus,
    # slots past declared draft_lengths use sentinel segment_id=4.
    with torch.compiler.set_stance("force_eager"):
        row_drafts = helper.scatter_row_draft_ids(
            draft_token_ids=torch.tensor([11, 22, 33, 99, 88, 77], dtype=torch.int32),
            target_logits_indices=torch.tensor([0, 1, 4, 2, 3, 5], dtype=torch.int32),
            num_draft_tokens=torch.tensor([2, 0, 1, 0], dtype=torch.int32),
            segment_ids=torch.tensor([0, 0, 2, 4, 4, 4], dtype=torch.int64),
            group_indices=torch.tensor([0, 1, 0, 0, 0, 0], dtype=torch.int32),
        )
    assert row_drafts.tolist() == [
        11,
        22,
        PLACEHOLDER_TOKEN_ID,
        PLACEHOLDER_TOKEN_ID,
        33,
        PLACEHOLDER_TOKEN_ID,
    ]


def test_forward_precomputed_matches_rejection_semantics():
    """forward_precomputed handles mixed greedy/non-greedy, zero drafts,
    accepted drafts + bonus, and rejected drafts + recovered tokens."""
    sampler = RejectionSampler()
    # Req 0 (non-greedy): 2 drafts (rows 0, 1) + bonus (row 2). Slot 0 accepted,
    # slot 1 rejected -> recovers token 44.
    # Req 1 (greedy): 1 draft (row 3) + bonus (row 4). Matches greedy -> bonus 55.
    # Req 2 (non-greedy): 0 drafts + bonus (row 5) -> bonus 66.
    with torch.compiler.set_stance("force_eager"):
        out = sampler.forward_precomputed(
            sampled_tokens=torch.tensor([1, 2, 99, 3, 55, 66], dtype=torch.int32),
            draft_probs=torch.tensor([0.9, 0.1, 0.0, 0.2, 0.0, 0.0]),
            recovered_tokens=torch.tensor([7, 44, 0, 8, 0, 0], dtype=torch.int32),
            greedy_tokens=torch.tensor([10, 20, 99, 30, 55, 66], dtype=torch.int32),
            bonus_logits_indices=torch.tensor([2, 4, 5], dtype=torch.int32),
            target_logits_indices=torch.tensor([0, 1, 3, 0, 0, 0], dtype=torch.int32),
            draft_token_ids=torch.tensor([10, 21, 30, 0, 0, 0], dtype=torch.int32),
            num_draft_tokens=torch.tensor([2, 1, 0], dtype=torch.int32),
            segment_ids=torch.tensor([0, 0, 1, 3, 3, 3], dtype=torch.int64),
            group_indices=torch.tensor([0, 1, 0, 0, 0, 0], dtype=torch.int32),
            max_draft_tokens=2,
            temperatures=torch.tensor([[1.0], [0.0], [1.0]]),
            accept_u=torch.tensor([0.5, 0.5, 0.99, 0.5, 0.5, 0.5]),
        )
    assert out.tolist() == [
        [10, 44, PLACEHOLDER_TOKEN_ID],
        [30, 55, PLACEHOLDER_TOKEN_ID],
        [66, PLACEHOLDER_TOKEN_ID, PLACEHOLDER_TOKEN_ID],
    ]
