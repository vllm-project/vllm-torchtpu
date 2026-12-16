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
"""Warm-ups of the compiled async spec-step programs: each runs at every shape
serving gives it, in its serving call's grad mode (dynamo guards on grad mode):
execute_model's programs under its no_grad, sample_tokens' in the caller's
mode. So the first serving call at a bucket finds its graph."""

import contextlib
import inspect
from types import SimpleNamespace

import pytest
import torch

import vllm_torchtpu.runner.tpu_runner as runner_mod
import vllm_torchtpu.runner.tpu_runner_async_output as async_output
from vllm_torchtpu.compilation.owned_args import static_shape_args_owned
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.worker.tpu_worker import TPUWorker

NUM_TOKENS_PADDINGS = [16, 32, 64]
NUM_REQS_PADDINGS = [8, 16]
K = 3
MAX_NUM_REQS = 16


def _runner(most_model_len_num_reqs=None):
    runner = SimpleNamespace(
        scheduler_config=SimpleNamespace(async_scheduling=True),
        speculative_config=SimpleNamespace(num_speculative_tokens=K),
        _is_async_drafter=True,
        max_num_reqs=MAX_NUM_REQS,
        num_reqs_paddings=NUM_REQS_PADDINGS,
        num_tokens_paddings=NUM_TOKENS_PADDINGS,
        num_reqs_max_model_len=MAX_NUM_REQS,
        most_model_len=None if most_model_len_num_reqs is None else 1024,
        num_reqs_most_model_len=most_model_len_num_reqs,
        uses_mrope=False,
        device=torch.device("cpu"),
        # The async-spec source a one-chunk step parks: max_num_reqs windows.
        _async_spec_source_rows=lambda: MAX_NUM_REQS,
        _update_num_xla_graphs=lambda _name: None,
    )
    # The real pass timer, which runs each warm-up under no_grad, as serving.
    runner._precompile_timed = TPUModelRunner._precompile_timed.__get__(runner)
    return runner


@pytest.fixture
def fresh_dynamo():
    """Dynamo's caches start and end empty, so compile counts are this test's
    and its graphs do not outlive it."""
    torch._dynamo.reset()
    try:
        yield
    finally:
        torch._dynamo.reset()


def _count_compiles(monkeypatch, module, name) -> list:
    """Replace `module.name`, a static-shape compiled program, with its
    function compiled whole on a backend that records each compile. Dynamo's
    guards decide whether a call reuses a graph, whatever the backend."""
    compiles = []

    def counting_backend(gm, example_inputs):
        compiles.append(
            [tuple(t.shape) for t in example_inputs if isinstance(t, torch.Tensor)]
        )
        return gm.forward

    fn = inspect.unwrap(getattr(module, name))
    compiled = torch.compile(
        fn, backend=counting_backend, fullgraph=True, dynamic=False
    )
    monkeypatch.setattr(module, name, static_shape_args_owned(compiled))
    return compiles


class _StepStopped(Exception):
    pass


class _EntryRunner:
    """A runner stand-in that runs `call` at the entry point's first read of
    it, inside the grad mode the entry point gives its body, then stops."""

    def __init__(self, call):
        self._call = call

    def __getattr__(self, name):
        self._call()
        raise _StepStopped


def _inside_sample_tokens(call) -> None:
    """Run `call` where sample_tokens' body runs, in the grad mode serving
    gives it: inside TPUWorker.sample_tokens and TPUModelRunner.sample_tokens,
    called as the engine calls them."""
    runner = _EntryRunner(call)
    worker = SimpleNamespace(
        model_runner=SimpleNamespace(
            sample_tokens=lambda grammar_output: TPUModelRunner.sample_tokens(
                runner, grammar_output
            )
        )
    )
    with pytest.raises(_StepStopped):
        TPUWorker.sample_tokens(worker, None)


def _inside_execute_model(call) -> None:
    """Run `call` at execute_model's first attribute read of the runner,
    inside TPUModelRunner.execute_model. Only the grad mode is the serving
    call site's; the step's inputs are not prepared."""
    with pytest.raises(_StepStopped):
        TPUModelRunner.execute_model(_EntryRunner(call), None)


@pytest.fixture
def recorded(monkeypatch):
    calls: dict[str, list] = {"substitute": [], "fused": []}

    def substitute(input_ids, indices, next_tokens):
        calls["substitute"].append(torch.is_grad_enabled())
        return input_ids

    def fused(input_ids, indices, next_tokens, logits_indices, target_indices):
        calls["fused"].append(torch.is_grad_enabled())
        return input_ids, input_ids[: target_indices.shape[0]]

    monkeypatch.setattr(runner_mod, "_substitute_placeholder_token", substitute)
    monkeypatch.setattr(runner_mod, "_substitute_and_extract_draft_token_ids", fused)
    monkeypatch.setattr(runner_mod, "synchronize_tensors", lambda *_a, **_k: None)
    return calls


def test_substitution_precompile_runs_under_no_grad(recorded):
    TPUModelRunner._precompile_substitute_placeholder_token(_runner())
    assert recorded["substitute"] and recorded["fused"]
    assert not any(recorded["substitute"] + recorded["fused"])


def test_fused_substitution_is_warmed_at_every_source_shape(monkeypatch):
    """The fused substitution and draft extraction is warmed at every token
    bucket and every source the previous step can park, int32 and int64: the
    [n, 1] tokens of each request bucket and the async drafter's
    _async_spec_source_rows windows of 1 + K."""
    calls = []

    def fused(input_ids, indices, next_tokens, logits_indices, target_indices):
        calls.append((input_ids.shape[0], tuple(next_tokens.shape), next_tokens.dtype))
        return input_ids, input_ids[: target_indices.shape[0]]

    monkeypatch.setattr(runner_mod, "_substitute_placeholder_token", lambda i, *_: i)
    monkeypatch.setattr(runner_mod, "_substitute_and_extract_draft_token_ids", fused)
    monkeypatch.setattr(runner_mod, "synchronize_tensors", lambda *_a, **_k: None)
    TPUModelRunner._precompile_substitute_placeholder_token(_runner())
    sources = [(n, 1) for n in NUM_REQS_PADDINGS] + [(MAX_NUM_REQS * (1 + K),)]
    assert sorted(calls, key=str) == sorted(
        (
            (num_tokens, shape, dtype)
            for num_tokens in NUM_TOKENS_PADDINGS
            for shape in sources
            for dtype in (torch.int32, torch.int64)
        ),
        key=str,
    )


def test_the_fused_substitution_is_not_warmed_at_a_one_token_bucket(monkeypatch):
    """With 1 among the token buckets (compile_sizes may hold it), the plain
    substitution is still warmed there, int64 and int32, but the fused
    substitution and draft extraction is not: serving takes it only on a
    verify step whose logits rows cover its tokens, and a verify step has at
    least two. The real fused body runs at every bucket it is warmed at; at
    one token its extract would read past the one-row logits index."""
    fused_body = inspect.unwrap(runner_mod._substitute_and_extract_draft_token_ids)
    plain, fused = [], []

    def substitute(input_ids, indices, next_tokens):
        plain.append((input_ids.shape[0], next_tokens.dtype))
        return input_ids

    def recording_fused(input_ids, *args):
        fused.append(input_ids.shape[0])
        return fused_body(input_ids, *args)

    monkeypatch.setattr(runner_mod, "_substitute_placeholder_token", substitute)
    monkeypatch.setattr(
        runner_mod, "_substitute_and_extract_draft_token_ids", recording_fused
    )
    monkeypatch.setattr(runner_mod, "synchronize_tensors", lambda *_a, **_k: None)
    runner = _runner()
    runner.num_tokens_paddings = [1, *NUM_TOKENS_PADDINGS]
    TPUModelRunner._precompile_substitute_placeholder_token(runner)
    num_sources = len(NUM_REQS_PADDINGS) + 1
    assert [p for p in plain if p[0] == 1] == [
        (1, torch.int64),
        (1, torch.int32),
    ] * num_sources
    assert sorted(set(fused)) == NUM_TOKENS_PADDINGS
    assert len(fused) == 2 * num_sources * len(NUM_TOKENS_PADDINGS)


def test_non_spec_chunk_padding_is_warmed_at_every_request_bucket(monkeypatch):
    calls = []

    def pad(selected, k):
        calls.append(
            (tuple(selected.shape), selected.dtype, k, torch.is_grad_enabled())
        )
        return selected

    monkeypatch.setattr(async_output, "_compiled_pad_non_spec_next_tokens", pad)
    monkeypatch.setattr(runner_mod, "synchronize_tensors", lambda *_a, **_k: None)
    TPUModelRunner._precompile_non_spec_chunk_padding(_runner())
    assert calls == [((n, 1), torch.int64, K, False) for n in NUM_REQS_PADDINGS]


@pytest.mark.usefixtures("fresh_dynamo")
@pytest.mark.parametrize("num_reqs", NUM_REQS_PADDINGS)
def test_the_warmed_chunk_padding_serves_sample_tokens_without_compiling(
    monkeypatch, num_reqs
):
    """The real padding program, warmed as capture_model warms it and then
    called from inside sample_tokens, as a spec step pads a draft-free chunk:
    the serving call reuses a warmed graph. A warm-up in another grad mode
    than sample_tokens' leaves the call to compile while serving."""
    compiles = _count_compiles(
        monkeypatch, async_output, "_compiled_pad_non_spec_next_tokens"
    )
    monkeypatch.setattr(runner_mod, "synchronize_tensors", lambda *_a, **_k: None)
    TPUModelRunner._precompile_non_spec_chunk_padding(_runner())
    warmed = len(compiles)
    assert warmed == len(NUM_REQS_PADDINGS)

    selected = torch.zeros((num_reqs, 1), dtype=torch.int64)
    _inside_sample_tokens(
        lambda: async_output._compiled_pad_non_spec_next_tokens(selected, K)
    )
    assert len(compiles) == warmed, compiles[warmed:]


class _WarmupStep:
    """A private runner method of the stand-in below: calling it records its
    name. It is falsy, so a private flag the stand-in does not set reads as
    off."""

    def __init__(self, calls, name):
        self.calls = calls
        self.name = name

    def __call__(self, *_args, **_kwargs):
        self.calls.append(self.name)

    def __bool__(self):
        return False


class _WarmupFlowRunner(SimpleNamespace):
    """A runner for capture_model whose private methods only record their
    names, so the test follows capture_model's own flow."""

    def __getattr__(self, name):
        if name.startswith("_") and not name.startswith("__"):
            return _WarmupStep(self.calls, name)
        raise AttributeError(name)


def test_the_async_drafter_warmup_pads_draft_free_chunks(monkeypatch):
    """capture_model runs the non-spec chunk padding warm-up for an async
    drafter that verifies, since serving pads a draft-free chunk in a spec
    step, next to the async-spec glue warm-up that compiles the rejected-token
    subtraction and the draft extract."""
    calls = []
    runner = _WarmupFlowRunner(
        calls=calls,
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        _pp_handoff=None,
        enforce_eager=False,
        _megakernel=None,
        model_adapter=None,
        lora_config=None,
        maybe_setup_dummy_loras=lambda _config: contextlib.nullcontext(),
        _precompile_timed=lambda _label: contextlib.nullcontext(),
        vllm_config=None,
        device=torch.device("cpu"),
        model=None,
        _mtp_prefill_only=False,
        _is_async_drafter=True,
        _async_drafter=SimpleNamespace(
            precompile=lambda: calls.append("drafter.precompile")
        ),
        _adaptive_verification=None,
    )
    monkeypatch.setattr(
        runner_mod, "maybe_create_mm_encoder_manager", lambda *_a, **_k: None
    )
    TPUModelRunner.capture_model(runner)
    assert "_precompile_verify" in calls
    assert "_precompile_non_spec_chunk_padding" in calls
    assert "_precompile_async_spec_glue" in calls


def _lengths_runner(async_drafter=True, prefill_only=False):
    """The runner state the LM-head warm-up lengths read: request buckets
    8, 16, 32 and token buckets 16 to 256, K = 3."""
    runner = SimpleNamespace(
        num_reqs_paddings=[8, 16, 32],
        num_tokens_paddings=[16, 32, 64, 128, 256],
        max_num_reqs=32,
        _is_async_drafter=async_drafter,
        _mtp_prefill_only=prefill_only,
        speculative_config=SimpleNamespace(num_speculative_tokens=K),
    )
    runner._spec_verify_bucket_reachable = lambda n, r: (
        TPUModelRunner._spec_verify_bucket_reachable(runner, n, r)
    )
    return runner


@pytest.mark.parametrize(
    "num_tokens,expected",
    [(16, [8, 16]), (64, [8, 16, 32, 64]), (256, [8, 16, 32, 64, 128])],
)
def test_selected_logits_lengths_add_the_reachable_verify_lengths(num_tokens, expected):
    """Request buckets up to `num_tokens`, then the verify lengths up to it
    that a verify chunk can reach: at most 32 * (K + 1) = 128 positions, so
    256 never; 16 is already a request bucket."""
    runner = _lengths_runner()
    assert TPUModelRunner._selected_logits_lengths(runner, num_tokens) == expected


def test_from_hidden_states_lengths_add_every_reachable_verify_length():
    runner = _lengths_runner()
    assert TPUModelRunner._from_hidden_states_lengths(runner) == [8, 16, 32, 64, 128]


@pytest.mark.parametrize("async_drafter,prefill_only", [(False, False), (True, True)])
def test_no_verify_lengths_without_an_async_verify_step(async_drafter, prefill_only):
    """Without an async drafter, and under prefill-only MTP (which never
    verifies), both warm-ups cover the request buckets only."""
    runner = _lengths_runner(async_drafter, prefill_only)
    assert TPUModelRunner._selected_logits_lengths(runner, 256) == [8, 16, 32]
    assert TPUModelRunner._from_hidden_states_lengths(runner) == [8, 16, 32]
    assert runner_mod._async_verify_logits_lengths(runner) == []
