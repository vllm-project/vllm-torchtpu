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
"""Sampling hook points (`ModelHooks.sample_from_logits`,
`ModelHooks.precompile_verify`): the defaults keep the stock sampler and
rejection-sampler sweep; a model's hooks take them over."""

import contextlib
from types import SimpleNamespace as NS

import pytest
import torch

from vllm_torchtpu.runner import tpu_runner
from vllm_torchtpu.runner.model_adapters import ModelHooks
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


class _Sampler(ModelHooks):
    def __init__(self, owned=None, warmed=False):
        self.calls = []
        self.owned = owned
        self.warmed = warmed
        self.grad_enabled = []

    def sample_from_logits(self, runner, logits, *args, **kwargs):
        self.calls.append(("sample_from_logits", kwargs))
        return self.owned

    def precompile_verify(self, runner):
        self.calls.append("precompile_verify")
        self.grad_enabled.append(torch.is_grad_enabled())
        return self.warmed


def _args():
    logits = torch.zeros(2, 8)
    one = torch.ones(2, 1)
    return logits, one, torch.zeros(2, 8), one.int(), one


def test_defaults():
    hooks = ModelHooks()
    assert hooks.sample_from_logits(object(), *_args()) is None
    assert hooks.precompile_verify(object()) is False
    assert (
        hooks.verify_logits(
            object(), None, torch.zeros(1), torch.zeros(1), md=None, cur_end_idx=1
        )
        is None
    )


def _runner(hooks, greedy_head_owner=None):
    stock = []
    runner = NS(
        model_hooks=hooks,
        sample_from_logits=lambda *a, **k: stock.append(k) or "stock",
        _precompile_rejection_sampler=lambda: stock.append("sweep"),
        _precompile_top_token_verify_sweep=lambda: stock.append("top_tokens"),
        _greedy_head_owner=greedy_head_owner,
    )
    runner._precompile_timed = TPUModelRunner._precompile_timed.__get__(runner)
    runner._update_num_xla_graphs = lambda case: stock.append(case)
    return runner, stock


def test_sample_from_logits_falls_back_to_the_stock_sampler():
    runner, stock = _runner(_Sampler())
    out = TPUModelRunner._sample_from_logits_with_hooks(
        runner, *_args(), topk_candidates=4
    )
    assert out == "stock"
    assert stock[0]["topk_candidates"] == 4
    (call,) = runner.model_hooks.calls
    assert call[1]["precompile"] is False and call[1]["topk_candidates"] == 4


def test_sample_from_logits_hook_can_sample():
    owned = torch.zeros(2, 1, dtype=torch.long)
    runner, stock = _runner(_Sampler(owned=owned))
    assert TPUModelRunner._sample_from_logits_with_hooks(runner, *_args()) is owned
    assert stock == []


def test_precompile_sweep_flags_the_hook(monkeypatch):
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda *a, **k: None)
    hooks = _Sampler()
    runner, _ = _runner(hooks)
    runner.__dict__.update(
        _precompile_timed=lambda name: contextlib.nullcontext(),
        num_reqs_paddings=[2],
        _dummy_logits=lambda n: torch.zeros(n, 8),
        _hidden_states_dtype=torch.float32,
        device="cpu",
        _topk_candidate_blocks=lambda: 0,
    )
    runner.sample_from_logits_func = (
        TPUModelRunner._sample_from_logits_with_hooks.__get__(runner)
    )
    TPUModelRunner._precompile_sample_from_logits(runner)
    assert hooks.calls and all(call[1]["precompile"] for call in hooks.calls)
    assert runner._sample_from_logits_precompile is False
    TPUModelRunner._sample_from_logits_with_hooks(runner, *_args())
    assert hooks.calls[-1][1]["precompile"] is False


def test_precompile_verify_skips_the_stock_sweep():
    runner, stock = _runner(_Sampler(warmed=True))
    TPUModelRunner._precompile_verify(runner)
    assert stock == ["model verify hooks"]
    runner, stock = _runner(_Sampler(warmed=False))
    TPUModelRunner._precompile_verify(runner)
    assert stock == ["model verify hooks", "sweep"]
    assert runner.model_hooks.calls == ["precompile_verify"]


@pytest.mark.parametrize("warmed", [False, True])
def test_precompile_verify_runs_the_top_token_sweep_with_a_greedy_head(warmed):
    """The top-tokens verify sweep runs whenever `_greedy_head_owner` is set,
    whatever the hook returns."""
    runner, stock = _runner(_Sampler(warmed=warmed), greedy_head_owner=object())
    TPUModelRunner._precompile_verify(runner)
    assert stock[-1] == "top_tokens"
    assert ("sweep" in stock) is not warmed


def test_precompile_verify_hook_runs_without_grad():
    """Serving runs under no_grad and Dynamo guards on grad mode, so a
    program the hook warms with grad enabled is traced again at the first
    request."""
    hooks = _Sampler()
    runner, _ = _runner(hooks)
    assert torch.is_grad_enabled()
    TPUModelRunner._precompile_verify(runner)
    assert hooks.grad_enabled == [False]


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
    runner.num_tokens_paddings = [16, 32]
    TPUModelRunner.capture_model(runner)
    runner._precompile_verify.assert_called_once_with()
    runner._precompile_rejection_sampler.assert_not_called()
