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
"""W0 and DualW0 as the runner's `_megakernel`: the three calls the base runner
and worker make on it (HBM reserve, the after-warmup hook, the base forward's
ask with a StepContext) work and match the submitted runner, which made none
of them: no HBM reserve, nothing after warmup, and the stock model serves a
step W0 declined."""

from types import SimpleNamespace as NS

import pytest
import torch

from vllm_torchtpu.runner import tpu_runner, w0_step
from vllm_torchtpu.runner.model_adapters import ModelHooks
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


def _w0():
    w = object.__new__(w0_step.W0)
    w.pending = None
    return w


def _dual():
    d = object.__new__(w0_step.DualW0)
    d.big, d.small, d.cur = _w0(), _w0(), None
    return d


@pytest.fixture(params=["W0", "DualW0"])
def megakernel(request):
    return _w0() if request.param == "W0" else _dual()


def test_post_profile_hbm_reserves_reserves_nothing_for_w0(monkeypatch, megakernel):
    monkeypatch.setattr(
        tpu_runner.utils, "estimate_kv_connector_hbm_reserve", lambda cfg: 0
    )
    monkeypatch.setattr(
        tpu_runner.routed_experts, "hbm_reserve_bytes", lambda *a, **k: 0
    )
    runner = NS(
        vllm_config=None,
        lora_slot_write_hbm_bytes=lambda: 0,
        pp_handoff_hbm_reserve_bytes=lambda: 0,
        num_tokens_paddings=[16],
        max_num_reqs=4,
        num_reqs_max_model_len=4,
        drafter=None,
        _megakernel=megakernel,
    )
    runner.megakernel_hbm_reserve_bytes = (
        lambda: TPUModelRunner.megakernel_hbm_reserve_bytes(runner)
    )
    reserves = TPUModelRunner.post_profile_hbm_reserves(runner)
    assert reserves.megakernel == 0


def test_after_warmup_hook_is_a_no_op(megakernel):
    assert megakernel.on_warmup_done(NS()) is None


def test_base_forward_serves_the_stock_model_after_w0_declined(megakernel):
    calls = []

    def model(**kwargs):
        calls.append(kwargs)
        return torch.ones(2, 3)

    runner = NS(model_hooks=ModelHooks(), _megakernel=megakernel, model=model)
    ids, pos = torch.zeros(2, dtype=torch.long), torch.arange(2)
    out, aux = TPUModelRunner._forward_model_with_kwargs(
        runner, ids, pos, None, None, None
    )
    assert torch.equal(out, torch.ones(2, 3)) and aux is None
    assert len(calls) == 1 and calls[0]["input_ids"] is ids


def test_bind_and_warmup_binds_once(megakernel):
    bound = []
    megakernel._bind_and_warmup_once = bound.append
    runner = NS()
    megakernel.bind_and_warmup(runner)
    megakernel.bind_and_warmup(runner)
    assert bound == [runner]


def test_base_ask_declines_with_a_decision_pending(megakernel):
    decision = NS(kind="E", phase="serving", reason="test")
    w = megakernel
    if isinstance(megakernel, w0_step.DualW0):
        megakernel.cur = w = _w0()
    w.pending, w.mode = decision, "serve"
    ctx = NS(input_ids=torch.zeros(1), model_kwargs=None)
    assert megakernel.try_forward(NS(), ctx) == (False, None)
    # the model runner's own ask still finds its decision
    assert w.pending is decision
