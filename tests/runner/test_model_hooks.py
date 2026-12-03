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
"""Generic runner hook points (`ModelHooks`): no-op defaults leave the
runner's path unchanged; each registered hook runs at its call site."""

from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from vllm_torchtpu import model_features
from vllm_torchtpu.runner import model_adapters, tpu_runner
from vllm_torchtpu.runner.model_adapters import (
    NO_HOOKS,
    ModelHooks,
    model_hooks,
    register_model_adapter,
    run_model_setup,
)
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

ARCH = "ToyHooksForCausalLM"


@pytest.fixture(autouse=True)
def _clean_registry(monkeypatch):
    monkeypatch.setattr(model_adapters, "_FACTORIES", {})
    monkeypatch.setattr(model_adapters, "_SETUPS", {})


class _Recorder(ModelHooks):
    def __init__(self, runner=None, owned=None):
        self.calls = []
        self.owned = owned

    def on_load(self, runner):
        self.calls.append("on_load")

    def before_capture(self, runner):
        self.calls.append("before_capture")

    def after_warmup(self, runner):
        self.calls.append("after_warmup")

    def try_forward(self, runner, inputs):
        self.calls.append(("try_forward", inputs.input_ids))
        return self.owned

    def on_kv_cache_config(self, runner, kv_cache_config):
        self.calls.append(("on_kv_cache_config", kv_cache_config))

    def sample_verify_chunk(self, runner, chunk):
        self.calls.append(("sample_verify_chunk", chunk.cur_start_idx))
        return self.owned

    def precompile(self, runner):
        self.calls.append("precompile")


def test_defaults_are_no_ops():
    hooks = ModelHooks()
    runner = object()
    assert hooks.on_load(runner) is None
    assert hooks.before_capture(runner) is None
    assert hooks.after_warmup(runner) is None
    assert hooks.try_forward(runner, MagicMock()) is None
    assert hooks.on_kv_cache_config(runner, object()) is None
    assert hooks.sample_verify_chunk(runner, MagicMock()) is None
    assert hooks.verify_logits(runner, None, torch.zeros(1), torch.zeros(1)) is None
    assert hooks.precompile(runner) is None
    assert hooks.accepts_substitution() is False


def test_model_hooks_falls_back_for_partial_runners():
    assert model_hooks(NS()) is NO_HOOKS
    assert model_hooks(MagicMock()) is NO_HOOKS
    hooks = _Recorder()
    assert model_hooks(NS(model_hooks=hooks)) is hooks


def test_setup_runs_for_its_architecture_only():
    seen = []
    register_model_adapter([ARCH], lambda runner: None, setup=seen.append)
    config = NS(model_config=NS(architecture=ARCH))
    run_model_setup(config)
    run_model_setup(NS(model_config=NS(architecture="OtherForCausalLM")))
    run_model_setup(None)
    assert seen == [config]
    # A later registration without setup drops it.
    register_model_adapter([ARCH], lambda runner: None)
    run_model_setup(config)
    assert seen == [config]


def _select(factory, monkeypatch):
    """`load_model`'s selection, stopped right after it."""

    class _Stop(Exception):
        pass

    def stop(*args):
        raise _Stop

    runner = NS(
        model_config=NS(architecture=ARCH),
        _check_model_adapter_support=stop,
        kv_cache_manager=NS(),
        device_config=NS(),
        vllm_config=NS(),
        is_pooling_model=True,
    )
    if factory is not None:
        register_model_adapter([ARCH], factory)
    monkeypatch.setattr(tpu_runner.torch, "device", stop)
    with pytest.raises(_Stop):
        TPUModelRunner.load_model(runner)
    return runner


def test_selection_without_registration(monkeypatch):
    runner = _select(None, monkeypatch)
    assert runner.model_adapter is None
    assert type(runner.model_hooks) is ModelHooks


def test_bare_hooks_leave_the_runner_inputs_alone(monkeypatch):
    runner = _select(_Recorder, monkeypatch)
    assert runner.model_adapter is None
    assert isinstance(runner.model_hooks, _Recorder)


def _forward_runner(hooks):
    model = MagicMock(return_value=torch.ones(2, 3))
    runner = NS(model=model, model_hooks=hooks)
    runner._forward_model_with_kwargs = (
        TPUModelRunner._forward_model_with_kwargs.__get__(runner)
    )
    return runner


def test_try_forward_runs_first_and_can_take_the_forward():
    hidden = (torch.zeros(1), None)
    hooks = _Recorder(owned=hidden)
    runner = _forward_runner(hooks)
    ids = torch.arange(2)
    assert TPUModelRunner.forward_model(runner, ids, ids) is hidden
    runner.model.assert_not_called()
    declined = _forward_runner(_Recorder())
    out, aux = TPUModelRunner.forward_model(declined, ids, ids)
    assert torch.equal(out, torch.ones(2, 3)) and aux is None
    assert declined.model_hooks.calls == [("try_forward", ids)]


def test_sample_verify_chunk_can_own_the_chunk():
    owned = torch.zeros(2, 3)
    runner = NS(model_hooks=_Recorder(owned=owned))
    out = TPUModelRunner._sample_spec_verify_chunk(
        runner, torch.zeros(4, 8), NS(), None, NS(), 0, 2, False, None
    )
    assert out is owned
    assert runner.model_hooks.calls == [("sample_verify_chunk", 0)]


def test_capture_model_eager_still_brackets():
    hooks = _Recorder()
    runner = NS(
        model_hooks=hooks,
        _add_pipeline_chunk_buckets=lambda: hooks.calls.append("buckets"),
        parallel_config=NS(pipeline_parallel_size=1),
        enforce_eager=True,
    )
    TPUModelRunner.capture_model(runner)
    assert hooks.calls == ["buckets", "before_capture", "after_warmup"]


class _AcceptingAdapter:
    def accepts_substitution(self):
        return True


class _TpuSource:
    device = NS(type="tpu")

    def numel(self):
        return 64


def test_substitution_left_to_the_adapter(monkeypatch):
    monkeypatch.setattr(
        model_features,
        "_current",
        model_features.SharedFeatures(subst_fresh_ids=True, subst_extract_fused=True),
    )
    source = _TpuSource()
    runner = NS(
        _fast_token_substitution=True,
        _is_async_drafter=True,
        _pre_async_results=NS(next_tokens_tpu=source),
        _subst_extract_out=None,
        _pending_substitution=None,
        model_adapter=_AcceptingAdapter(),
        supports_mm_inputs=False,
        _pp_is_first=True,
        device=torch.device("cpu"),
    )
    runner._substitution_in_step_inputs = (
        TPUModelRunner._substitution_in_step_inputs.__get__(runner)
    )
    runner._sizing_input_ids_for = TPUModelRunner._sizing_input_ids_for.__get__(runner)
    n = 4
    li = torch.arange(n, dtype=torch.int32)
    input_ids = torch.zeros(n, dtype=torch.int32)
    idx = np.arange(n, dtype=np.int32)
    out = TPUModelRunner._substitute_fresh_ids(runner, input_ids, idx, idx, (li, li))
    # The step is only sized: a cached device tensor of the ids' length and
    # dtype, not an upload of the host ids.
    assert out is not input_ids
    assert out.shape == input_ids.shape and out.dtype == input_ids.dtype
    assert (
        TPUModelRunner._substitute_fresh_ids(runner, input_ids, idx, idx, (li, li))
        is out
    )
    assert runner._pending_substitution[0] is source
    assert runner._subst_extract_out is None
    # Without an accepting adapter the runner substitutes itself.
    runner.model_adapter = None
    assert not runner._substitution_in_step_inputs()
    monkeypatch.setattr(
        tpu_runner, "_subst_prefix_extract_compiled", lambda *a: ("ids", "drafts")
    )
    runner._pending_substitution = None
    out = TPUModelRunner._substitute_fresh_ids(runner, input_ids, idx, idx, (li, li))
    assert out == "ids"
    assert runner._pending_substitution is None


def test_sample_verify_chunk_gets_the_chunk_context_and_can_own_offsets():
    """sample_tokens' verify loop hands the hook the chunk's mamba slot
    groups, request count and drafter chunk; a (tokens, read_offsets) return
    replaces the runner's own read-offset update."""
    from runner_input_test_utils import _make_sample_runner
    from test_thinking_budget import (
        _reasoning_config,
        _request_state,
        _run_sample_tokens,
        _set_exec_state,
        _verify_md,
    )
    from vllm import SamplingParams

    reqs = {
        f"r{i}": _request_state(f"r{i}", [1, 2], SamplingParams(temperature=0.0))
        for i in range(2)
    }
    runner = _make_sample_runner(
        _reasoning_config(None, None, enabled=False),
        ["r0", "r1"],
        reqs,
        all_greedy=True,
        spec_k=2,
    )
    drafts = [[5, 6], [7, 8]]
    _set_exec_state(
        runner,
        [torch.zeros(8, 256)],
        {"r0": 3, "r1": 3},
        md_list=[_verify_md(drafts, pad_tokens=8)],
        spec_tokens={"r0": drafts[0], "r1": drafts[1]},
    )
    slots, draft_chunk = [torch.arange(4)], object()
    runner.execute_model_state.mamba_state_indices_list = [slots]
    runner.execute_model_state.draft_chunks = [draft_chunk]
    offsets = torch.tensor([1, 0, 0, 0])
    tokens = torch.tensor([[5, 6, 9], [7, 3, -1]])
    seen = []

    class _OwnsVerify(ModelHooks):
        def sample_verify_chunk(self, runner, chunk):
            seen.append((chunk.mamba_indices, chunk.num_reqs, chunk.draft_chunk))
            return tokens, offsets

    def no_runner_update(*_args):
        raise AssertionError("the model wrote the read offsets")

    runner.model_hooks = _OwnsVerify()
    runner._update_mamba_slot_read_offsets = no_runner_update
    out = _run_sample_tokens(runner)
    assert seen == [(slots, 2, draft_chunk)]
    assert out.sampled_token_ids == [[5, 6, 9], [7, 3]]
