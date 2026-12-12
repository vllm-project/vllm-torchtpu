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
"""Runner paths behind default-off `SharedFeatures` fields (DeepSeek-V4.1)."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from runner_input_test_utils import _make_runner, _scheduler_output

from vllm_torchtpu import model_features
from vllm_torchtpu.runner import tpu_runner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


@pytest.fixture
def features(monkeypatch):
    """Turn on the named shared features for one test."""

    def turn_on(**values):
        monkeypatch.setattr(
            model_features, "_current", model_features.SharedFeatures(**values)
        )

    return turn_on


@pytest.mark.parametrize("propose_tokens", [False, True])
def test_idle_dflash_rank_pairs_context_before_optional_proposals(
    features, propose_tokens
):
    features(skip_prefill_draft_proposals=True)
    order = []
    drafter = tpu_runner.DFlashProposer.__new__(tpu_runner.DFlashProposer)
    drafter.draft_model = SimpleNamespace()
    drafter._dp_lockstep_sharded = lambda: True
    drafter._dp_dummy_kv_update = lambda: order.append("context")
    drafter._dp_dummy_forward = lambda: order.append("proposal")
    runner = SimpleNamespace(
        _execute_dp_mm_encoder=lambda: None,
        _run_dp_dummy_chunk=lambda bucket: order.append("target"),
        _pp_is_last=False,
        _is_async_drafter=True,
        _is_dspark_pd_producer=False,
        _async_drafter=drafter,
        drafter=drafter,
        _draft_proposals_needed=propose_tokens,
    )
    TPUModelRunner._run_dp_idle_pairing(runner, 2048, 2)
    assert order == ["target", "target", "context", "context"] + (
        ["proposal", "proposal"] if propose_tokens else []
    )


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
    features, computed, scheduled, prompts, needed
):
    ids = [str(i) for i in range(len(computed))]
    runner = SimpleNamespace(
        drafter=tpu_runner.DFlashProposer.__new__(tpu_runner.DFlashProposer),
        input_batch=SimpleNamespace(
            req_id_to_index={key: i for i, key in enumerate(ids)},
            num_computed_tokens_cpu=np.array(computed),
            num_prompt_tokens=np.array(prompts),
        ),
    )
    output = SimpleNamespace(
        num_scheduled_tokens=dict(zip(ids, scheduled, strict=True))
    )
    # Off (the default): every step proposes.
    assert TPUModelRunner._needs_draft_proposals(runner, output) is True
    features(skip_prefill_draft_proposals=True)
    assert TPUModelRunner._needs_draft_proposals(runner, output) is needed


@pytest.mark.parametrize("peer_needs_draft", [False, True])
def test_dp_draft_decision_includes_ready_peers_and_idle_ranks(
    features, peer_needs_draft
):
    features(skip_prefill_draft_proposals=True)
    runner = SimpleNamespace(
        _dp_lockstep_enabled=lambda: True, num_tokens_paddings=[128, 2048]
    )

    def reduce(tensor, **kwargs):
        assert tensor.tolist() == [0] * 8
        tensor.copy_(torch.tensor([2048, 2, 1, 0, 0, 0, 0, int(peer_needs_draft)]))

    with (
        patch("vllm.distributed.parallel_state.get_dp_group") as group,
        patch.object(torch.distributed, "all_reduce", side_effect=reduce) as collective,
    ):
        group.return_value.cpu_group = "cpu-group"
        group.return_value.rank_in_group = 0
        group.return_value.world_size = 2
        result = TPUModelRunner._dp_coordinated_step(
            runner, 0, 0, needs_draft_proposals=False
        )
    assert result == (2048, 2)
    assert runner._draft_proposals_needed is peer_needs_draft
    collective.assert_called_once()


def test_dp_step_vector_is_unchanged_with_the_feature_off():
    runner = SimpleNamespace(
        _dp_lockstep_enabled=lambda: True, num_tokens_paddings=[128, 2048]
    )

    def reduce(tensor, **kwargs):
        assert tensor.numel() == 7
        tensor.copy_(torch.tensor([128, 1, 1, 0, 0, 0, 0]))

    with (
        patch("vllm.distributed.parallel_state.get_dp_group") as group,
        patch.object(torch.distributed, "all_reduce", side_effect=reduce),
    ):
        group.return_value.rank_in_group = 0
        group.return_value.world_size = 2
        TPUModelRunner._dp_coordinated_step(runner, 0, 0, needs_draft_proposals=False)
    assert not runner._draft_proposals_needed


def test_non_lockstep_partial_prefill_skips_proposals():
    runner = SimpleNamespace(_dp_lockstep_enabled=lambda: False)
    assert TPUModelRunner._dp_coordinated_step(
        runner, 2048, 1, needs_draft_proposals=False
    ) == (None, 1)
    assert not runner._draft_proposals_needed


@pytest.mark.parametrize("num_computed", [0, 17])
@pytest.mark.parametrize("num_scheduled", [4, 32])
def test_single_request_prefill_fast_path_matches_general_path(
    features, num_computed, num_scheduled
):
    def prepare():
        runner = _make_runner(
            num_computed_tokens=[num_computed],
            prompt_tokens=[64],
            scheduled_tokens=[num_scheduled],
            token_paddings=[16, 64],
            pcp_size=1,
        )
        TPUModelRunner._prepare_inputs(
            runner, _scheduler_output([num_scheduled]), 0, num_decode_reqs=0
        )
        return runner

    general = prepare()
    features(single_request_prefill_fast_path=True)
    fast = prepare()
    torch.testing.assert_close(
        fast.input_ids[:num_scheduled], general.input_ids[:num_scheduled]
    )
    torch.testing.assert_close(
        fast.position_ids[:num_scheduled], general.position_ids[:num_scheduled]
    )


@pytest.mark.parametrize("uncapped", [False, True])
def test_uncapped_num_reqs_skips_the_smem_cap(features, uncapped):
    if uncapped:
        features(uncapped_num_reqs=True)
    runner = _make_runner(
        num_computed_tokens=[8191] * 64,
        prompt_tokens=[8192] * 64,
        scheduled_tokens=[1] * 64,
        token_paddings=[64, 256],
        pcp_size=1,
        max_num_reqs=64,
        block_size=384,
    )
    runner.max_model_len = 1048576
    runner.kv_cache_config = None
    runner.max_num_blocks_per_req = -(-runner.max_model_len // runner.block_size)
    TPUModelRunner._refresh_smem_request_caps(runner)
    assert (runner.num_reqs_max_model_len == 64) is uncapped


def test_lookback_ids_widen_on_a_replayed_admission():
    from vllm.v1.utils import CpuGpuBuffer

    from vllm_torchtpu.runner.bounded_replay import BoundedReplayTracker

    tokens = np.arange(100, 132, dtype=np.int32).reshape(2, 16)
    tracker = BoundedReplayTracker()
    # Request "b" resumes at its replay start 10, past its 6-token prompt.
    tracker.replay_starts["b"] = 10
    runner = SimpleNamespace(
        lookback_token_ids=CpuGpuBuffer(
            2, 3, dtype=torch.int32, device=torch.device("cpu"), pin_memory=False
        ),
        _bounded_replay=tracker,
        input_batch=SimpleNamespace(
            req_ids=["a", "b"],
            num_computed_tokens_cpu=np.array([4, 10]),
            num_prompt_tokens=np.array([3, 6]),
            num_tokens_no_spec=np.array([4, 12]),
            token_ids_cpu=tokens,
        ),
    )
    out = TPUModelRunner._prepare_lookback_token_ids(runner, 2)
    # "a": prompt ids only (position 3 is generated); "b": its committed ids.
    assert out.tolist() == [[-1, 102, 101], [125, 124, 123]]


def test_lookback_ids_reach_the_megakernel_and_the_stock_model():
    """The lookback history is a model kwarg: the megakernel sees it (and so
    declines the step) and the stock forward receives it."""
    history = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    stock_calls = []

    class _Decline:
        ctx = None

        def try_forward(self, runner, ctx):
            self.ctx = ctx
            return False, None

    drv = _Decline()
    runner = SimpleNamespace(
        _megakernel=drv,
        model=lambda **kw: stock_calls.append(kw) or torch.zeros(2, 2),
        lookback_token_ids=object(),
        input_batch=SimpleNamespace(num_reqs=2),
        _prepare_lookback_token_ids=lambda num_reqs: history[:num_reqs],
    )
    ids = torch.zeros((2,), dtype=torch.int32)
    TPUModelRunner.forward_model(runner, ids, ids)
    assert torch.equal(drv.ctx.model_kwargs["lookback_token_ids"], history)
    assert torch.equal(stock_calls[0]["lookback_token_ids"], history)
