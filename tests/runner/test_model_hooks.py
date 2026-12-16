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

import functools
from collections import defaultdict
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from model_features_test_utils import turn_on
from vllm.v1.kv_cache_interface import FullAttentionSpec

from vllm_torchtpu.runner import model_adapters, spec_step_glue, tpu_runner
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
    exc = RuntimeError()
    assert hooks.warmup_failure_is_fatal(runner, exc) is False
    assert hooks.warmup_failure_is_fatal(runner, exc, will_retry=True) is False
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


@pytest.mark.parametrize(
    ("architectures", "factory", "setup", "error"),
    [
        (ARCH, lambda runner: None, None, TypeError),  # a bare str
        ([], lambda runner: None, None, ValueError),
        ([""], lambda runner: None, None, ValueError),
        ([ARCH, 1], lambda runner: None, None, TypeError),
        ([ARCH], "not callable", None, TypeError),
        ([ARCH], lambda runner: None, "not callable", TypeError),
    ],
)
def test_register_rejects_malformed_registrations(architectures, factory, setup, error):
    with pytest.raises(error):
        register_model_adapter(architectures, factory, setup=setup)
    assert model_adapters._FACTORIES == {}
    assert model_adapters._SETUPS == {}


def test_register_accepts_any_collection_of_names():
    archs = (ARCH, "OtherForCausalLM")
    register_model_adapter(iter(archs), _Recorder, setup=lambda config: None)
    assert set(model_adapters._FACTORIES) == set(archs)
    assert set(model_adapters._SETUPS) == set(archs)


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


class _FatalWarmup(ModelHooks):
    """Fatal for one exception type only; records what it was asked."""

    def __init__(self, runner=None):
        self.seen = []

    def warmup_failure_is_fatal(self, runner, exc, *, will_retry=False):
        self.seen.append((type(exc), will_retry))
        return isinstance(exc, ValueError)


@pytest.mark.parametrize(("error", "fatal"), [(ValueError, True), (KeyError, False)])
def test_registered_warmup_failure_hook_runs_at_its_call_site(
    monkeypatch, error, fatal
):
    """An override registered through `register_model_adapter` and selected
    by `load_model` decides whether `_warmup_one_spec_request` re-raises."""
    hooks = _select(_FatalWarmup, monkeypatch).model_hooks
    assert isinstance(hooks, _FatalWarmup)
    cleaned = []

    def execute_model(so):
        raise error("warmup step failed")

    spec = FullAttentionSpec(
        block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )
    runner = NS(
        max_model_len=40960,
        speculative_config=NS(num_speculative_tokens=3),
        kv_cache_config=NS(num_blocks=4096, kv_cache_groups=[NS(kv_cache_spec=spec)]),
        vllm_config=NS(parallel_config=NS(decode_context_parallel_size=1)),
        execute_model=execute_model,
        sample_tokens=lambda _: None,
        take_draft_token_ids=lambda: None,
        _warmup_spec_decode_cleanup=lambda rids: cleaned.append(rids) or True,
        model_hooks=hooks,
        requests=defaultdict(lambda: NS(output_token_ids=[])),
    )
    if fatal:
        with pytest.raises(error):
            TPUModelRunner._warmup_one_spec_request(runner, 256, idx=0)
    else:
        assert not TPUModelRunner._warmup_one_spec_request(runner, 256, idx=0)
    assert hooks.seen == [(error, False)]
    assert len(cleaned) == 1  # torn down either way


def _forward_runner(hooks):
    model = MagicMock(return_value=torch.ones(2, 3))
    runner = NS(model=model, model_hooks=hooks, _megakernel=None)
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
        _megakernel=None,
    )
    TPUModelRunner.capture_model(runner)
    assert hooks.calls == ["buckets", "before_capture", "after_warmup"]


class _GradRecorder(_Recorder):
    def precompile(self, runner):
        self.calls.append(("precompile", torch.is_grad_enabled()))


@pytest.mark.parametrize("async_drafter", [False, True])
def test_capture_model_runs_precompile_under_no_grad(monkeypatch, async_drafter):
    """The `precompile` hook runs once per capture, inside `_precompile_timed`
    (no_grad, as serving): after the stock spec-decode precompiles with an
    async drafter, else after the stock passes."""
    import contextlib

    hooks = _GradRecorder()
    monkeypatch.setattr(tpu_runner, "maybe_create_mm_encoder_manager", lambda *a: None)

    def step(name):
        return lambda *a, **k: hooks.calls.append(name)

    runner = NS(
        model_hooks=hooks,
        _add_pipeline_chunk_buckets=step("buckets"),
        parallel_config=NS(pipeline_parallel_size=1),
        enforce_eager=False,
        _megakernel=None,
        lora_config=None,
        maybe_setup_dummy_loras=lambda cfg: contextlib.nullcontext(),
        _update_num_xla_graphs=lambda name: None,
        model_adapter=None,
        vllm_config=NS(),
        device=torch.device("cpu"),
        model=NS(),
        _mtp_prefill_only=False,
        _is_async_drafter=async_drafter,
        _async_drafter=NS(precompile=step("drafter")),
        _adaptive_verification=None,
        _warmup_spec_decode=step("warmup_spec_decode"),
    )
    for name in (
        "_precompile_backbone",
        "_precompile_sampling_subgraphs",
        "_precompile_pooler_subgraphs",
        "_precompile_mamba_rollback_helpers",
        "_precompile_spec_boundary_copies",
        "_precompile_sampling_copies",
        "_precompile_rejection_sampler",
        "_precompile_verify",
        "_precompile_spec_logprobs",
        "_precompile_async_spec_glue",
    ):
        setattr(runner, name, step(name))
    runner._precompile_timed = TPUModelRunner._precompile_timed.__get__(runner)
    with torch.enable_grad():
        TPUModelRunner.capture_model(runner)
    calls = hooks.calls
    assert calls[:2] == ["buckets", "before_capture"]
    assert calls[-1] == "after_warmup"
    assert calls.count(("precompile", False)) == 1
    assert ("precompile", True) not in calls
    at = calls.index(("precompile", False))
    if async_drafter:
        assert calls.index("_precompile_spec_logprobs") < at
        assert calls[at + 1] == "warmup_spec_decode"
    else:
        assert calls.index("_precompile_spec_boundary_copies") < at
        assert "drafter" not in calls


class _AcceptingAdapter:
    def accepts_substitution(self):
        return True


class _TpuSource:
    device = NS(type="tpu")

    def __init__(self, dtype=torch.int32):
        self.dtype = dtype

    def numel(self):
        return 64


def test_substitution_left_to_the_adapter_sizes_with_host_ids(monkeypatch):
    # upload_input_ids_when_read: the host ids reach the in-step branch, which
    # sizes the step with one cached device tensor instead of uploading them.
    turn_on(
        monkeypatch,
        subst_fresh_ids=True,
        subst_extract_fused=True,
        upload_input_ids_when_read=True,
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
        device=torch.device("meta"),
        _sizing_input_ids={},
    )
    runner._substitution_in_step_inputs = (
        TPUModelRunner._substitution_in_step_inputs.__get__(runner)
    )
    runner._sizing_input_ids_for = TPUModelRunner._sizing_input_ids_for.__get__(runner)
    n = 4
    li = torch.arange(n, dtype=torch.int32)
    host_ids = torch.arange(n, dtype=torch.int32)
    idx = np.arange(n, dtype=np.int32)
    out = spec_step_glue.substitute_fresh_ids(runner, host_ids, idx, idx, (li, li))
    assert out.device.type == "meta"
    assert out.shape == host_ids.shape and out.dtype == host_ids.dtype
    again = spec_step_glue.substitute_fresh_ids(runner, host_ids, idx, idx, (li, li))
    assert again is out
    assert runner._pending_substitution[0] is source


def test_substitution_left_to_the_adapter(monkeypatch):
    turn_on(monkeypatch, subst_fresh_ids=True, subst_extract_fused=True)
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
    )
    runner._substitution_in_step_inputs = (
        TPUModelRunner._substitution_in_step_inputs.__get__(runner)
    )
    n = 4
    li = torch.arange(n, dtype=torch.int32)
    input_ids = torch.zeros(n, dtype=torch.int32)
    idx = np.arange(n, dtype=np.int32)
    out = spec_step_glue.substitute_fresh_ids(runner, input_ids, idx, idx, (li, li))
    assert out is input_ids
    assert runner._pending_substitution[0] is source
    assert runner._subst_extract_out is None
    # Without an accepting adapter the runner substitutes itself.
    runner.model_adapter = None
    assert not runner._substitution_in_step_inputs()
    monkeypatch.setattr(
        spec_step_glue, "subst_prefix_extract_compiled", lambda *a: ("ids", "drafts")
    )
    runner._pending_substitution = None
    out = spec_step_glue.substitute_fresh_ids(runner, input_ids, idx, idx, (li, li))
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


class _VerifyLogitsRecorder(ModelHooks):
    """Records each `verify_logits` call; owns the second chunk's logits."""

    def __init__(self, owned):
        self.calls = []
        self.owned = owned

    def verify_logits(self, runner, scheduler_output, hidden_states, indices, **kw):
        # The base hook takes every keyword `execute_model` passes.
        assert (
            super().verify_logits(
                runner, scheduler_output, hidden_states, indices, **kw
            )
            is None
        )
        self.calls.append((scheduler_output, hidden_states.shape[0], indices, kw))
        return self.owned if len(self.calls) == 2 else None


def _verify_step(
    hooks,
    max_num_logprobs=None,
    cur_input_indices=None,
    setup=None,
    draft_plan=None,
    **overrides,
):
    """Two spec-verify chunks (r0, r1; 3 tokens each) through the real
    `execute_model`; returns the runner, the step's scheduler output and
    each chunk's spec-decode metadata. `draft_plan` is the draft sequence
    layout plan `_prepare_inputs` returns (an async drafter needs one)."""
    import contextlib
    from unittest.mock import patch

    from runner_output_test_utils import step_runner

    mds = [
        NS(
            draft_token_ids=torch.zeros(2),
            draft_lengths=None,
            final_logits_indices=torch.arange(3),
            target_logits_indices=torch.arange(2),
        )
        for _ in range(2)
    ]
    runner = step_runner(
        [[("r0", 3)], [("r1", 3)]],
        4,
        MagicMock(side_effect=[(torch.ones(4, 2) * i, None) for i in (1, 2)]),
        model_hooks=hooks,
        sequence_layout_planner=NS(
            maybe_select_logits_hidden_states=lambda *_args: None
        ),
        _finalize_hidden_states=lambda hs, _plan: hs,
        _logits_at_dp_vocab_rows=lambda hs, idx: ("stock", hs[idx]),
        **overrides,
    )
    runner.input_batch.max_num_logprobs = max_num_logprobs
    if setup is not None:
        setup(runner)
    stock_prepare = runner._prepare_inputs

    def prepare_inputs(so, start_index, *args):
        out = list(stock_prepare(so, start_index, *args))
        out[7] = mds[start_index]
        if cur_input_indices is not None:
            out[5] = out[6] = cur_input_indices
        if draft_plan is not None:
            out[9] = draft_plan
        return tuple(out)

    runner._prepare_inputs = prepare_inputs
    scheduler_output = NS(
        total_num_scheduled_tokens=6,
        scheduled_encoder_inputs={},
        num_scheduled_tokens={"r0": 3, "r1": 3},
        finished_req_ids=set(),
        has_structured_output_requests=False,
    )
    with (
        patch(
            "vllm_torchtpu.runner.tpu_runner.has_kv_transfer_group", return_value=False
        ),
        patch(
            "vllm_torchtpu.runner.tpu_runner.set_forward_context",
            side_effect=lambda *_a, **_kw: contextlib.nullcontext(),
        ),
        patch(
            "vllm_torchtpu.runner.tpu_runner.set_vllm_model_wrapper_context",
            side_effect=lambda *_a, **_kw: contextlib.nullcontext(),
        ),
    ):
        assert runner.execute_model(scheduler_output) is None
    return runner, scheduler_output, mds


def test_execute_model_asks_verify_logits_for_each_verify_chunk():
    owned = object()
    hooks = _VerifyLogitsRecorder(owned)
    runner, scheduler_output, mds = _verify_step(hooks)
    # Each chunk's spec-decode metadata and input-batch rows.
    assert [kw for _, _, _, kw in hooks.calls] == [
        dict(md=mds[0], cur_start_idx=0, cur_end_idx=1),
        dict(md=mds[1], cur_start_idx=1, cur_end_idx=2),
    ]
    assert [(so, n) for so, n, _, _ in hooks.calls] == [
        (scheduler_output, 4),
        (scheduler_output, 4),
    ]
    assert [idx.tolist() for _, _, idx, _ in hooks.calls] == [[2], [2]]
    first, second = runner.execute_model_state.logits_list
    assert first[0] == "stock"  # declined: the stock logits
    assert second is owned


def test_execute_model_skips_verify_logits_when_a_request_wants_logprobs():
    """`gather_logprobs` reads the chunk's logits, so a step with a logprobs
    request keeps the stock logits."""
    hooks = _VerifyLogitsRecorder(object())
    runner, _so, _mds = _verify_step(hooks, max_num_logprobs=1)
    assert hooks.calls == []
    assert all(lg[0] == "stock" for lg in runner.execute_model_state.logits_list)


@pytest.mark.parametrize(
    ("mm", "pp_first", "dtype"),
    [
        (True, True, torch.int32),
        (False, False, torch.int32),
        (False, True, torch.int64),
    ],
)
def test_substitution_stays_in_the_runner_outside_the_adapters_scope(
    monkeypatch, mm, pp_first, dtype
):
    """A multimodal model, a later pipeline stage, or an int64 source (the
    adapter warms its input program for int32 only) keeps the runner's own
    compiled substitution and parks nothing for the adapter."""
    turn_on(monkeypatch, subst_fresh_ids=True, subst_extract_fused=True)
    runner = NS(
        _fast_token_substitution=True,
        _is_async_drafter=True,
        _pre_async_results=NS(next_tokens_tpu=_TpuSource(dtype)),
        _subst_extract_out=None,
        _pending_substitution=None,
        model_adapter=_AcceptingAdapter(),
        supports_mm_inputs=mm,
        _pp_is_first=pp_first,
    )
    runner._substitution_in_step_inputs = (
        TPUModelRunner._substitution_in_step_inputs.__get__(runner)
    )
    compiled = []
    monkeypatch.setattr(
        spec_step_glue,
        "subst_prefix_extract_compiled",
        lambda *a: compiled.append(a) or ("ids", "drafts"),
    )
    n = 4
    li = torch.arange(n, dtype=torch.int32)
    input_ids = torch.zeros(n, dtype=torch.int32)
    idx = np.arange(n, dtype=np.int32)
    out = spec_step_glue.substitute_fresh_ids(runner, input_ids, idx, idx, (li, li))
    assert out == "ids"
    assert len(compiled) == 1
    assert runner._pending_substitution is None
    assert runner._subst_extract_out == "drafts"


@pytest.mark.parametrize("fast", [False, True])
def test_step_substitution_sources_need_fast_token_substitution(monkeypatch, fast):
    """Without fast token substitution `substitute_fresh_ids` never hands the
    substitution to the adapter, so there is no source for it to warm."""
    turn_on(monkeypatch, subst_fresh_ids=True, subst_extract_fused=True)
    runner = NS(
        _fast_token_substitution=fast,
        _is_async_drafter=True,
        model_adapter=_AcceptingAdapter(),
        supports_mm_inputs=False,
        _pp_is_first=True,
        max_num_reqs=8,
        speculative_config=NS(num_speculative_tokens=3),
    )
    runner._substitution_in_step_inputs = (
        TPUModelRunner._substitution_in_step_inputs.__get__(runner)
    )
    sources = TPUModelRunner._step_substitution_sources(runner)
    assert sources == ([(32, torch.int32)] if fast else [])


class _SubstitutingAdapter:
    """An adapter whose input program substitutes the step's ids and gathers
    the verified drafts (`accepts_substitution`)."""

    def __init__(self):
        self.snapshots = []
        self.token_store = torch.zeros(4, dtype=torch.int32)

    def accepts_substitution(self):
        return True

    def begin_step(self):
        return self.token_store

    def prepare_inputs(self, snapshot):
        self.snapshots.append(snapshot)
        row = snapshot.row_start
        return {
            "chunk": row,
            "substituted_input_ids": torch.full((4,), 10 + row, dtype=torch.int32),
            "verified_draft_token_ids": torch.full((2,), 20 + row),
        }


@pytest.mark.parametrize("seed_late", [False, True])
def test_execute_model_hands_the_substitution_to_the_adapter(monkeypatch, seed_late):
    """With the substitution left to the adapter, each chunk's snapshot
    carries the parked source and indices; its substituted ids feed the
    forward and its drafts become the chunk's verified drafts. With
    seed_copies_late the chunk's seed copies are staged once, after the
    adapter's input program."""
    turn_on(
        monkeypatch,
        subst_fresh_ids=True,
        subst_extract_fused=True,
        seed_copies_late=seed_late,
    )
    adapter = _SubstitutingAdapter()
    staged = []

    def stage_late(_runner, _so, start_index, _num_reqs):
        # Staged after this chunk's input program ran.
        staged.append((start_index, len(adapter.snapshots)))

    pending = []

    def substitute(runner, input_ids, cur, pre, extract_indices=None):
        """`substitute_fresh_ids` with an adapter that accepts it."""
        assert extract_indices is not None  # subst_extract_fused
        sub = (torch.arange(8), *extract_indices)
        pending.append(sub)
        runner._pending_substitution = sub
        return input_ids

    def setup(runner):
        runner._apply_async_token_substitution = functools.partial(substitute, runner)

    monkeypatch.setattr(spec_step_glue, "stage_seed_copies_late", stage_late)

    runner, _so, mds = _verify_step(
        ModelHooks(),
        cur_input_indices=np.arange(3, dtype=np.int32),
        model_adapter=adapter,
        scheduler_config=NS(async_scheduling=True),
        _unmap_disjoint_async_results=lambda: None,
        # Production parks a substitution only with an async drafter, which
        # also captures each chunk's draft inputs.
        _is_async_drafter=True,
        position_ids=torch.zeros(4, dtype=torch.int32),
        draft_plan=object(),
        setup=setup,
    )
    assert staged == ([(0, 1), (1, 2)] if seed_late else [])
    # The drafter reads the adapter's substituted ids, not the placeholders.
    draft_chunks = runner.execute_model_state.draft_chunks
    assert [c.input_ids.tolist() for c in draft_chunks] == [[10] * 4, [11] * 4]
    assert [s.substitution for s in adapter.snapshots] == pending
    assert len(pending) == 2
    forwarded = [c.kwargs["input_ids"] for c in runner.forward_model.call_args_list]
    assert [ids.tolist() for ids in forwarded] == [[10] * 4, [11] * 4]
    assert [md.draft_token_ids.tolist() for md in mds] == [[20, 20], [21, 21]]
    assert runner._pending_substitution is None


def test_initialize_kv_cache_calls_on_kv_cache_config(monkeypatch):
    """After the prefill checkpoint units, before the cache is allocated."""
    import contextlib

    monkeypatch.setattr(
        tpu_runner, "set_current_vllm_config", lambda cfg: contextlib.nullcontext()
    )
    hooks = _Recorder()
    config = object()
    runner = NS(
        model_hooks=hooks,
        _init_prefill_checkpoint_units=lambda cfg: hooks.calls.append(("units", cfg)),
        kv_cache_manager=NS(
            initialize_kv_cache=lambda cfg: hooks.calls.append(("allocate", cfg))
        ),
        vllm_config=NS(aux_output_config=NS(enabled=False)),
        pcp_manager=None,
    )
    TPUModelRunner.initialize_kv_cache(runner, config)
    assert hooks.calls == [
        ("units", config),
        ("on_kv_cache_config", config),
        ("allocate", config),
    ]


def test_load_model_ends_with_on_load(monkeypatch):
    """A registered `on_load` runs through `TPUModelRunner.load_model`, once
    the model is loaded and every later step of `load_model` has run."""
    import contextlib

    from vllm_torchtpu import model_loader_patches, rope_in_graph_flag
    from vllm_torchtpu.layers.adapter import (
        dp_vocab_parallel,
        expert_placement,
        moe_skip_policy,
    )
    from vllm_torchtpu.runner import distributed_sampling

    events = []
    model = torch.nn.Linear(1, 1)

    class _LoadRecorder(_Recorder):
        def on_load(self, runner):
            assert runner.model is model
            events.append("on_load")

    register_model_adapter([ARCH], _LoadRecorder)
    nullctx = lambda *a, **k: contextlib.nullcontext()  # noqa: E731
    real_device = torch.device
    monkeypatch.setattr(
        tpu_runner.torch,
        "device",
        lambda dev, *a, **k: real_device("cpu" if dev == "tpu" else dev, *a, **k),
    )
    monkeypatch.setattr(tpu_runner, "get_tpu_quantization_config", lambda cfg: None)
    monkeypatch.setattr(tpu_runner, "set_vllm_model_wrapper_context", nullctx)
    monkeypatch.setattr(tpu_runner, "set_current_vllm_config", nullctx)
    monkeypatch.setattr(moe_skip_policy, "bf16_policy_scope", nullctx)
    monkeypatch.setattr(expert_placement, "reset_model_state", lambda: None)
    monkeypatch.setattr(expert_placement, "check_routers_permuted", lambda: None)
    monkeypatch.setattr(
        tpu_runner,
        "get_model_loader",
        lambda cfg: NS(load_model=lambda **kw: events.append("load") or model),
    )
    monkeypatch.setattr(tpu_runner, "validate_online_fp8", lambda *a: None)
    monkeypatch.setattr(
        dp_vocab_parallel, "check_layers_sharded_over_dp", lambda m: False
    )
    monkeypatch.setattr(
        distributed_sampling, "get_vocab_parallel_sampling_config", lambda c: None
    )
    monkeypatch.setattr(rope_in_graph_flag, "in_graph_enabled", lambda c: False)
    monkeypatch.setattr(
        model_loader_patches, "evict_loaded_weights_page_cache", lambda: None
    )
    for flag in (
        "TPU_ROPE_CACHE_TRUNCATE",
        "TPU_ROPE_CACHE_ROW_MAJOR",
        "TPU_MOE_HASH_TABLE_ROW_MAJOR",
        "FUSED_MOE_DECODE_KERNEL",
        "TPU_MOE_SKIP_PADDED_TOKENS",
        "USE_MOE_TP_DECODE_KERNEL",
    ):
        monkeypatch.setattr(tpu_runner.envs, flag, False)

    runner = NS(
        model_config=NS(architecture=ARCH, quantization=None),
        kv_cache_manager=NS(),
        device_config=NS(),
        vllm_config=NS(),
        load_config=None,
        mesh=None,
        lora_config=None,
        parallel_config=NS(pipeline_parallel_size=1),
        is_pooling_model=True,
        _pp_is_last=True,
        _is_async_drafter=False,
        _resolve_bf16_moe_skip_policy=lambda: None,
        _prompt_logprobs_unsupported_reason=lambda: None,
        _resolve_static_pooler=lambda: events.append("pooler"),
        _initialize_pallas_kernels=lambda: events.append("kernels"),
        _install_model_all_reduce=lambda: events.append("all_reduce"),
        _arm_hier_reduce_scatter=lambda: events.append("hier_rs"),
        _update_num_xla_graphs=lambda case: events.append(case),
    )
    TPUModelRunner.load_model(runner)
    assert isinstance(runner.model_hooks, _LoadRecorder)
    assert runner.model is model
    assert events == [
        "load",
        "pooler",
        "kernels",
        "all_reduce",
        "hier_rs",
        "load_model",
        "on_load",
    ]
