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
"""Verify hook points (`ModelHooks.skip_verify_precompile`, `verify_logits`):
the defaults keep the stock rejection-sampler sweep; a model's predicate only
skips it."""

from types import SimpleNamespace as NS

import pytest
import torch

from vllm_torchtpu.runner import tpu_runner
from vllm_torchtpu.runner.model_adapters import ModelHooks
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


class _Skip(ModelHooks):
    def __init__(self, skip=False):
        self.calls = []
        self.skip = skip

    def skip_verify_precompile(self, runner):
        self.calls.append("skip_verify_precompile")
        return self.skip


def test_defaults():
    hooks = ModelHooks()
    assert hooks.skip_verify_precompile(object()) is False
    assert (
        hooks.verify_logits(
            object(),
            None,
            torch.zeros(1),
            torch.zeros(1),
            md=None,
            cur_start_idx=0,
            cur_end_idx=1,
        )
        is None
    )


def _runner(hooks, greedy_head_owner=None):
    stock = []
    runner = NS(
        model_hooks=hooks,
        _precompile_rejection_sampler=lambda: stock.append("sweep"),
        _precompile_top_token_verify_sweep=lambda: stock.append("top_tokens"),
        _greedy_head_owner=greedy_head_owner,
        _candidate_head=None,
    )
    return runner, stock


def test_skip_verify_precompile_only_skips_the_stock_sweep():
    runner, stock = _runner(_Skip(skip=True))
    TPUModelRunner._precompile_verify(runner)
    assert stock == []
    runner, stock = _runner(_Skip(skip=False))
    TPUModelRunner._precompile_verify(runner)
    assert stock == ["sweep"]
    assert runner.model_hooks.calls == ["skip_verify_precompile"]


@pytest.mark.parametrize("skip", [False, True])
def test_precompile_verify_runs_the_top_token_sweep_with_a_greedy_head(skip):
    """The top-tokens verify sweep runs whenever `_greedy_head_owner` is set,
    whatever the predicate returns, so `spec_bonus_and_target_tokens` is
    warmed before serving."""
    runner, stock = _runner(_Skip(skip=skip), greedy_head_owner=object())
    TPUModelRunner._precompile_verify(runner)
    assert stock == (["top_tokens"] if skip else ["sweep", "top_tokens"])


@pytest.mark.parametrize("skip", [False, True])
def test_precompile_verify_runs_the_candidate_sweep_with_a_candidate_head(
    monkeypatch, skip
):
    """The candidate verify program is warmed at the stock
    sweep's shapes once load_model armed a candidate head, whatever the
    predicate returns."""
    from vllm_torchtpu.runner import candidate_sampling

    runner, stock = _runner(_Skip(skip=skip))
    runner._candidate_head = object()
    monkeypatch.setattr(
        candidate_sampling,
        "precompile_verify",
        lambda r: stock.append("candidates") if r is runner else None,
    )
    TPUModelRunner._precompile_verify(runner)
    assert stock == (["candidates"] if skip else ["sweep", "candidates"])


def test_capture_model_warms_verify_through_the_hook(monkeypatch):
    """capture_model's async-drafter branch warms verify through
    `_precompile_verify` (the hook point), not the stock sweep directly."""
    from unittest.mock import MagicMock

    monkeypatch.setattr(
        tpu_runner, "maybe_create_mm_encoder_manager", lambda *_args: None
    )
    runner = MagicMock(spec=TPUModelRunner)
    runner.parallel_config = NS(pipeline_parallel_size=1)
    runner.enforce_eager = False
    runner.lora_config = None
    runner.vllm_config = runner.device = runner.model = None
    runner.model_adapter = None
    runner._mtp_prefill_only = False
    runner._is_async_drafter = True
    runner._adaptive_verification = None
    runner._distributed_sampling_owner = None
    runner.speculative_config = None
    runner._megakernel = None
    runner.num_tokens_paddings = [16, 32]
    TPUModelRunner.capture_model(runner)
    runner._precompile_verify.assert_called_once_with()
    runner._precompile_rejection_sampler.assert_not_called()


@pytest.mark.parametrize("has_owner", [False, True])
def test_capture_model_warms_distributed_spec_verify_for_async_drafter(
    monkeypatch, has_owner
):
    """capture_model's async-drafter branch delegates unconditionally to
    distributed spec verify precompile."""
    from unittest.mock import MagicMock

    from vllm_torchtpu.runner import distributed_spec_verify

    monkeypatch.setattr(
        tpu_runner, "maybe_create_mm_encoder_manager", lambda *_args: None
    )
    runner = MagicMock(spec=TPUModelRunner)
    runner.parallel_config = NS(pipeline_parallel_size=1)
    runner.enforce_eager = False
    runner.lora_config = None
    runner.vllm_config = runner.device = runner.model = None
    runner.model_adapter = None
    runner._mtp_prefill_only = False
    runner._is_async_drafter = True
    runner._adaptive_verification = None
    runner._distributed_sampling_owner = object() if has_owner else None
    runner.speculative_config = object()
    runner._megakernel = None
    runner.num_tokens_paddings = [16, 32]
    dist_warmed = []
    monkeypatch.setattr(distributed_spec_verify, "precompile", dist_warmed.append)
    TPUModelRunner.capture_model(runner)
    assert dist_warmed == [runner]


@pytest.mark.parametrize("armed", [False, True])
@pytest.mark.parametrize("has_owner", [False, True])
def test_capture_model_warms_candidate_verify_for_other_drafters(
    monkeypatch, armed, has_owner
):
    """A drafter outside the async path (ngram) warms candidate verify iff
    ``_candidate_head`` is set, delegates unconditionally to distributed spec
    verify precompile, and runs nothing else of the async verify warm-up."""
    from unittest.mock import MagicMock

    from vllm_torchtpu.runner import candidate_sampling, distributed_spec_verify

    monkeypatch.setattr(
        tpu_runner, "maybe_create_mm_encoder_manager", lambda *_args: None
    )
    runner = MagicMock(spec=TPUModelRunner)
    runner.parallel_config = NS(pipeline_parallel_size=1)
    runner.enforce_eager = False
    runner.lora_config = None
    runner.vllm_config = runner.device = runner.model = None
    runner.model_adapter = None
    runner._mtp_prefill_only = False
    runner._is_async_drafter = False
    runner.speculative_config = object()
    runner._candidate_head = object() if armed else None
    runner._distributed_sampling_owner = object() if has_owner else None
    runner._megakernel = None
    runner.num_tokens_paddings = [16, 32]
    warmed = []
    dist_warmed = []
    monkeypatch.setattr(candidate_sampling, "precompile_verify", warmed.append)
    monkeypatch.setattr(distributed_spec_verify, "precompile", dist_warmed.append)
    TPUModelRunner.capture_model(runner)
    assert warmed == ([runner] if armed else [])
    assert dist_warmed == [runner]
    runner._precompile_verify.assert_not_called()
