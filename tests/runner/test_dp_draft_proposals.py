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
"""DFlash/DSpark proposals on steps where every request is inside its prompt.

With the shared feature `draft_skip_partial_prefill_proposals` on, such a step
updates the draft context KV only; the DP ranks agree on it through the step
all-reduce of _dp_coordinated_step, simulated here as an element-wise MAX.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from vllm.distributed import parallel_state

from vllm_torchtpu import model_features
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.spec_decode.dflash import DFlashProposer


@pytest.fixture
def skip_on(monkeypatch):
    monkeypatch.setattr(
        model_features,
        "_current",
        model_features.SharedFeatures(draft_skip_partial_prefill_proposals=True),
    )


def _batch_runner(computed, scheduled, prompts, drafter=None):
    ids = [str(i) for i in range(len(computed))]
    runner = SimpleNamespace(
        drafter=drafter
        if drafter is not None
        else DFlashProposer.__new__(DFlashProposer),
        input_batch=SimpleNamespace(
            req_id_to_index={key: i for i, key in enumerate(ids)},
            num_computed_tokens_cpu=np.array(computed),
            num_prompt_tokens=np.array(prompts),
        ),
    )
    output = SimpleNamespace(
        num_scheduled_tokens=dict(zip(ids, scheduled, strict=True))
    )
    return runner, output


@pytest.mark.parametrize(
    "computed,scheduled,prompts,needed",
    [
        ([0], [2048], [4096], False),
        ([2048], [2048], [4096], True),
        ([4096], [6], [4096], True),
        ([0, 4096], [2048, 6], [4096, 4096], True),
        ([0, 1024], [2048, 2048], [4096, 4096], False),
    ],
)
def test_dflash_proposes_only_at_prompt_boundary_or_decode(
    skip_on, computed, scheduled, prompts, needed
):
    runner, output = _batch_runner(computed, scheduled, prompts)
    assert TPUModelRunner._needs_draft_proposals(runner, output) is needed


@pytest.mark.parametrize("feature_on", [False, True])
def test_other_drafters_and_feature_off_always_propose(monkeypatch, feature_on):
    monkeypatch.setattr(
        model_features,
        "_current",
        model_features.SharedFeatures(draft_skip_partial_prefill_proposals=feature_on),
    )
    dflash, output = _batch_runner([0], [2048], [4096])
    other, _ = _batch_runner([0], [2048], [4096], drafter=SimpleNamespace())
    assert TPUModelRunner._needs_draft_proposals(dflash, output) is not feature_on
    assert TPUModelRunner._needs_draft_proposals(other, output) is True


DP_SIZE = 4


def _dp_runner() -> TPUModelRunner:
    runner = object.__new__(TPUModelRunner)
    runner._dp_lockstep_enabled = lambda: True
    runner.num_tokens_paddings = [16, 32, 64]
    return runner


def _decisions(monkeypatch, needs: list[bool]) -> list[bool]:
    """Each rank's `_draft_proposals_needed` after one simulated DP step."""
    runners = [_dp_runner() for _ in needs]
    sent: list[torch.Tensor] = []
    for phase in ("send", "receive"):
        for rank, (runner, need) in enumerate(zip(runners, needs, strict=True)):
            group = SimpleNamespace(
                rank_in_group=rank, world_size=DP_SIZE, cpu_group=None
            )
            monkeypatch.setattr(parallel_state, "get_dp_group", lambda g=group: g)
            if phase == "send":
                reduce = lambda t, op=None, group=None: sent.append(t.clone())  # noqa: E731
            else:
                reduced = torch.stack(sent).amax(dim=0)
                reduce = lambda t, op=None, group=None, r=reduced: t.copy_(r)  # noqa: E731
            monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
            runner._dp_coordinated_step(16, 1, needs_draft_proposals=need)
    return [runner._draft_proposals_needed for runner in runners]


@pytest.mark.parametrize(
    ("needs", "expected"),
    [
        # An idle rank passes False; one rank that must propose makes all pair.
        ([False, False, False, False], False),
        ([False, True, False, False], True),
        ([True, True, True, True], True),
    ],
)
def test_dp_ranks_agree_on_draft_proposals(monkeypatch, needs, expected):
    assert _decisions(monkeypatch, needs) == [expected] * DP_SIZE


def test_non_lockstep_step_keeps_its_own_decision():
    runner = _dp_runner()
    runner._dp_lockstep_enabled = lambda: False
    assert runner._dp_coordinated_step(2048, 1, needs_draft_proposals=False) == (
        None,
        1,
    )
    assert runner._draft_proposals_needed is False


@pytest.mark.parametrize(
    ("feature_on", "needed", "paired"),
    [
        (True, False, ["context", "context"]),
        (True, True, ["draft"]),
        (False, False, ["draft"]),
    ],
)
def test_idle_rank_pairs_context_only_when_no_rank_proposes(
    monkeypatch, feature_on, needed, paired
):
    monkeypatch.setattr(
        model_features,
        "_current",
        model_features.SharedFeatures(draft_skip_partial_prefill_proposals=feature_on),
    )
    order = []
    drafter = DFlashProposer.__new__(DFlashProposer)
    drafter.run_dp_dummy_context = lambda chunks: order.extend(["context"] * chunks)
    drafter.run_dp_dummy_draft = lambda chunks: order.append("draft")
    runner = SimpleNamespace(
        _is_dspark_pd_producer=False,
        _execute_dp_mm_encoder=lambda: None,
        _run_dp_dummy_chunk=lambda bucket: order.append("target"),
        _is_async_drafter=True,
        drafter=drafter,
        _async_drafter=drafter,
        _draft_proposals_needed=needed,
        _dp_prompt_logprob_calls=lambda bucket, chunks: 0,
        _dp_prompt_logprob_dummies=lambda n, bucket: None,
        _pp_is_last=True,
    )
    TPUModelRunner._run_dp_idle_pairing(runner, 2048, 2)
    assert order == ["target", "target", *paired]


def test_idle_worker_never_asks_for_drafts():
    from vllm_torchtpu.worker.tpu_worker import TPUWorker

    runner = MagicMock()
    runner._dp_coordinated_step.return_value = (None, 0)
    runner.num_tokens_paddings = [16]
    TPUWorker.execute_dummy_batch(SimpleNamespace(model_runner=runner))
    runner._dp_coordinated_step.assert_called_once_with(
        0, 0, needs_draft_proposals=False
    )
