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
"""VLLM_TPU_PP_LAST_ASYNC_OUTPUT: the last pipeline stage replies from the
worker's output thread in call order, its per-step hooks run in the same order
as without the flag, and the sampled tokens it did not wait for come back
through the scheduler's new_token_ids with the writes the synchronous path
makes."""

import random
import threading
import time
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import pytest
import torch
from vllm.v1.executor.multiproc_executor import WorkerProc
from vllm.v1.outputs import AsyncModelRunnerOutput

from tests.runner.runner_output_test_utils import (
    _sample_tokens_runner,
    run_sample_tokens,
)
from vllm_torchtpu.runner import pp_last_async_output
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import AsyncTPUModelRunnerOutput
from vllm_torchtpu.runner.vllm_v1.worker.gpu_model_runner import GPUModelRunner


class _ReplyRing:
    def __init__(self):
        self.replies = []
        self.cond = threading.Condition()

    def enqueue(self, item):
        with self.cond:
            self.replies.append(item)
            self.cond.notify_all()

    def wait_for(self, n, timeout=10.0):
        with self.cond:
            assert self.cond.wait_for(lambda: len(self.replies) >= n, timeout)
            return list(self.replies)


class _StepOutput:
    def __init__(self, step, tokens=None):
        self.step, self.tokens = step, tokens

    def __eq__(self, other):
        return (self.step, self.tokens) == (other.step, other.tokens)

    def __repr__(self):
        return f"out({self.step}, {self.tokens})"


class _Unwaited(AsyncModelRunnerOutput):
    """Stands in for AsyncTPUModelRunnerOutput: get_output blocks until the
    step's device work (here a timer or an explicit gate event) is done."""

    def __init__(self, step, ready_at, log, gate=None):
        self.step, self.ready_at, self.log, self.gate = step, ready_at, log, gate

    def get_output(self):
        if self.gate is not None:
            assert self.gate.wait(timeout=10.0)
        else:
            delay = self.ready_at - time.monotonic()
            if delay > 0:
                time.sleep(delay)
        self.log.append(("get_output", self.step, threading.current_thread().name))
        return _StepOutput(self.step, tokens=[1000 + self.step])

    def get_kv_connector_output(self):
        return None


class _Worker:
    """A last-stage worker: execute_model runs the per-step hooks in order (ring
    receive post, connector bind and load), sample_tokens polls the connector and
    returns the step's output, unwaited when ``unwaited`` is set."""

    def __init__(self, unwaited, delays, gate=None):
        self.unwaited, self.delays, self.gate = unwaited, delays, gate
        self.hooks = []
        self.last_forward_end = time.monotonic()

    def init_rpc(self, i):
        self.hooks.append(("init", i))
        return f"init{i}"

    def execute_model(self, step):
        self.hooks.append(("begin_step", step))
        self.hooks.append(("bind_connector_metadata", step))
        self.hooks.append(("start_load_kv", step))
        if step == 3:
            # A step without tokens: a concrete output (connector reports only).
            return _StepOutput(step)
        return None

    def sample_tokens(self, step):
        self.hooks.append(("get_finished", step))
        if step == 3:
            return None
        if step == 5:
            raise RuntimeError("sampler failed")
        # Forwards run back to back on the device, each `delay` long.
        self.last_forward_end = (
            max(self.last_forward_end, time.monotonic()) + self.delays[step]
        )
        out = _Unwaited(step, self.last_forward_end, self.log, gate=self.gate)
        return out if self.unwaited else out.get_output()


def _calls(steps):
    calls = [("init_rpc", 0), ("init_rpc", 1)]
    for step in range(steps):
        calls += [("execute_model", step), ("sample_tokens", step)]
    return calls


def _run(unwaited, steps, delays, gate=None):
    proc = object.__new__(WorkerProc)
    proc.rank = 7
    proc.use_async_scheduling = False
    proc.worker_response_mq = _ReplyRing()
    worker = _Worker(unwaited, delays, gate=gate)
    worker.log = []
    proc.worker = worker
    calls = _calls(steps)
    for method, arg in calls:
        proc._execute_worker_rpc((method, (arg,), {}, None))
    if gate is not None:
        assert not worker.log
        gate.set()
    replies = proc.worker_response_mq.wait_for(len(calls))
    return proc, worker, replies


@pytest.fixture
def patched():
    saved = WorkerProc.__dict__.get("handle_output")
    pp_last_async_output.install_worker_output_thread()
    yield
    WorkerProc.handle_output = saved
    WorkerProc._tpu_pp_last_async_output_patch = False


def test_replies_keep_call_order_through_the_output_thread(patched):
    random.seed(0)
    steps = 12
    delays = [0.0] * steps
    # Blocking get_output on a gate proves the main loop dispatches every RPC
    # before any copy completes, without depending on wall-clock timing.
    gate = threading.Event()
    proc, worker, replies = _run(True, steps, delays, gate=gate)
    _, ref_worker, ref_replies = _run(False, steps, delays)

    # Same replies, same order, as the synchronous worker; failures stay in place.
    assert replies == ref_replies
    ok, fail = WorkerProc.ResponseStatus.SUCCESS, WorkerProc.ResponseStatus.FAILURE
    expected = [(ok, "init0"), (ok, "init1")]
    for step in range(steps):
        expected.append((ok, _StepOutput(3) if step == 3 else None))
        if step == 3:
            expected.append((ok, None))
        elif step == 5:
            expected.append((fail, "sampler failed"))
        else:
            expected.append((ok, _StepOutput(step, [1000 + step])))
    assert replies == expected

    # The hooks (ring receive post, connector bind / load / poll) run on the main
    # thread in call order, the same sequence as without the thread.
    assert worker.hooks == ref_worker.hooks

    # The output thread started at the first unwaited output and waited on every
    # copy; replies before it were sent synchronously.
    assert (
        proc.use_async_scheduling
        and proc.async_output_copy_thread.name == "WorkerAsyncOutputCopy"
    )
    assert {name for kind, _, name in worker.log} == {"WorkerAsyncOutputCopy"}
    assert {name for kind, _, name in ref_worker.log} == {
        threading.current_thread().name
    }


def test_next_steps_hooks_run_before_the_previous_reply(patched):
    """The point of the flag: step N+1's hooks run while step N's copy is pending."""
    delays = [0.05] * 4
    proc = object.__new__(WorkerProc)
    proc.rank = 7
    proc.use_async_scheduling = False
    ring = proc.worker_response_mq = _ReplyRing()
    worker = proc.worker = _Worker(True, delays)
    worker.log = []
    events = []
    orig_enqueue = ring.enqueue

    def enqueue(item):
        events.append(("reply", len(ring.replies)))
        orig_enqueue(item)

    ring.enqueue = enqueue
    for method, arg in [
        ("execute_model", 0),
        ("sample_tokens", 0),
        ("execute_model", 1),
    ]:
        proc._execute_worker_rpc((method, (arg,), {}, None))
        events.append(("returned", method, arg))
    ring.wait_for(3)
    # execute_model(1) returned (its hooks ran) before sample_tokens(0)'s reply left.
    assert events.index(("returned", "execute_model", 1)) < events.index(("reply", 1))


def test_inert_without_an_unwaited_output(patched):
    proc = object.__new__(WorkerProc)
    proc.rank = 0
    proc.use_async_scheduling = False
    proc.worker_response_mq = _ReplyRing()
    proc.handle_output(None)
    proc.handle_output(_StepOutput(0))
    assert not proc.use_async_scheduling
    assert not hasattr(proc, "async_output_copy_thread")
    assert proc.worker_response_mq.replies == [
        (WorkerProc.ResponseStatus.SUCCESS, None),
        (WorkerProc.ResponseStatus.SUCCESS, _StepOutput(0)),
    ]


# -- which workers turn it on --------------------------------------------------

_DEFAULT_KV = object()


def _config(pp=8, tp=1, pcp=1, async_scheduling=False, spec=None, kv=_DEFAULT_KV):
    return NS(
        parallel_config=NS(
            pipeline_parallel_size=pp,
            tensor_parallel_size=tp,
            prefill_context_parallel_size=pcp,
        ),
        scheduler_config=NS(async_scheduling=async_scheduling),
        speculative_config=spec,
        kv_transfer_config=kv,
    )


def test_decide(monkeypatch):
    from vllm_torchtpu import envs

    monkeypatch.setattr(envs, "VLLM_TPU_PP_LAST_ASYNC_OUTPUT", False, raising=False)
    assert pp_last_async_output.decide(_config(), True, False) == (False, "flag off")
    monkeypatch.setattr(envs, "VLLM_TPU_PP_LAST_ASYNC_OUTPUT", True, raising=False)
    assert pp_last_async_output.decide(_config(), True, False) == (True, "on")
    assert pp_last_async_output.decide(_config(kv=None), True, False) == (True, "on")
    assert not pp_last_async_output.decide(_config(), False, False)[0]
    assert not pp_last_async_output.decide(_config(pp=1), True, False)[0]
    assert not pp_last_async_output.decide(_config(async_scheduling=True), True, False)[
        0
    ]
    assert not pp_last_async_output.decide(_config(spec=object()), True, False)[0]
    assert not pp_last_async_output.decide(_config(), True, True)[0]
    # A last stage of several ranks needs every rank's reply to reach the thread.
    assert not pp_last_async_output.decide(_config(tp=2, kv=None), True, False)[0]
    assert pp_last_async_output.decide(_config(tp=2), True, False)[0]


# -- the tokens it did not wait for --------------------------------------------


class _Req:
    def __init__(self, prompt, outputs=()):
        self.prompt_token_ids = list(prompt)
        self.num_prompt_tokens = len(prompt)
        self.output_token_ids = list(outputs)

    @property
    def num_tokens(self):
        return self.num_prompt_tokens + len(self.output_token_ids)


def _batch(requests, order):
    width = 64
    batch = NS(
        req_id_to_index={},
        token_ids_cpu=np.zeros((len(order), width), dtype=np.int32),
        num_tokens_no_spec=np.zeros(len(order), dtype=np.int32),
    )
    for idx, req_id in enumerate(order):
        req = requests[req_id]
        batch.req_id_to_index[req_id] = idx
        toks = req.prompt_token_ids + req.output_token_ids
        batch.token_ids_cpu[idx, : len(toks)] = toks
        batch.num_tokens_no_spec[idx] = len(toks)
    return batch


def _sync_update(requests, batch, sampled):
    """What the synchronous sample_tokens writes once the tokens reach the host."""
    for req_id, tokens in sampled.items():
        idx = batch.req_id_to_index.get(req_id)
        if idx is not None:
            start = batch.num_tokens_no_spec[idx]
            batch.token_ids_cpu[idx, start : start + len(tokens)] = tokens
            batch.num_tokens_no_spec[idx] = start + len(tokens)
        requests[req_id].output_token_ids.extend(tokens)


def _state(requests, batch):
    return (
        {r: list(q.output_token_ids) for r, q in requests.items()},
        batch.token_ids_cpu.copy().tolist(),
        batch.num_tokens_no_spec.copy().tolist(),
    )


def test_scheduled_token_ids_match_the_synchronous_update():
    def setup():
        reqs = {
            "done": _Req(range(10, 20)),  # prompt finished in step N: sampled 777
            "chunk": _Req(range(30, 60)),  # mid-prompt chunk: nothing sampled
            "decode": _Req(range(5), [41]),  # already decoding: sampled 88
            "resumed": _Req(
                range(70, 74)
            ),  # outside the batch, sampled 99 before preemption
        }
        return reqs, _batch(reqs, ["done", "chunk", "decode"])

    sync_reqs, sync_batch = setup()
    _sync_update(
        sync_reqs, sync_batch, {"done": [777], "decode": [88], "resumed": [99]}
    )

    reqs, batch = setup()
    # Step N+1's cached-request data as vLLM's scheduler builds it under PP
    # without async scheduling: each request's scheduled tokens from
    # num_computed_tokens on.
    req_data = NS(
        req_ids=["done", "chunk", "decode", "resumed"],
        new_token_ids=[[777], list(range(40, 50)), [88], list(range(70, 74)) + [99]],
        num_computed_tokens=[10, 10, 6, 0],
    )
    applied = pp_last_async_output.apply_scheduled_token_ids(reqs, batch, req_data)
    assert applied == 3
    assert _state(reqs, batch) == _state(sync_reqs, sync_batch)

    # A resumed request recomputing only part of its prompt gets its token later.
    reqs, batch = setup()
    req_data = NS(
        req_ids=["resumed"], new_token_ids=[[70, 71]], num_computed_tokens=[0]
    )
    assert pp_last_async_output.apply_scheduled_token_ids(reqs, batch, req_data) == 0
    assert reqs["resumed"].output_token_ids == []

    # Async scheduling sends no tokens: nothing to apply.
    assert (
        pp_last_async_output.apply_scheduled_token_ids(
            reqs,
            batch,
            NS(req_ids=["done"], new_token_ids=[], num_computed_tokens=[10]),
        )
        == 0
    )


def test_maybe_install_worker_output_thread_gates_on_flag_and_pp(monkeypatch):
    from vllm_torchtpu import envs

    installed = []
    monkeypatch.setattr(
        pp_last_async_output,
        "install_worker_output_thread",
        lambda: installed.append(True),
    )

    monkeypatch.setattr(envs, "VLLM_TPU_PP_LAST_ASYNC_OUTPUT", False, raising=False)
    pp_last_async_output.maybe_install_worker_output_thread(_config(pp=8))
    assert not installed

    monkeypatch.setattr(envs, "VLLM_TPU_PP_LAST_ASYNC_OUTPUT", True, raising=False)
    pp_last_async_output.maybe_install_worker_output_thread(_config(pp=1))
    assert not installed

    pp_last_async_output.maybe_install_worker_output_thread(_config(pp=8))
    assert installed == [True]


def test_runner_sample_tokens_returns_async_output_when_flag_on():
    logits = torch.zeros((2, 8), dtype=torch.float32)
    logits[0, 5] = 10.0
    logits[1, 3] = 10.0
    runner = _sample_tokens_runner([logits], [2], _pp_last_async_output=True)
    before_tokens = runner.input_batch.token_ids_cpu.copy()
    before_lens = list(runner.input_batch.num_tokens_no_spec)

    out = run_sample_tokens(runner)

    assert isinstance(out, AsyncTPUModelRunnerOutput)
    # Runner state is left untouched; tokens come back in the next _update_states.
    assert runner.requests["r0"].output_token_ids == []
    assert runner.requests["r1"].output_token_ids == []
    assert np.array_equal(runner.input_batch.token_ids_cpu, before_tokens)
    assert runner.input_batch.num_tokens_no_spec == before_lens
    assert out.get_output().sampled_token_ids == [[5], [3]]


def test_runner_update_states_applies_scheduled_tokens_when_flag_on():
    sync_reqs = {"r0": _Req([10, 11]), "r1": _Req([20, 21], [30])}
    sync_batch = _batch(sync_reqs, ["r0", "r1"])
    _sync_update(sync_reqs, sync_batch, {"r0": [5], "r1": [3]})

    reqs = {"r0": _Req([10, 11]), "r1": _Req([20, 21], [30])}
    batch = _batch(reqs, ["r0", "r1"])
    runner = object.__new__(TPUModelRunner)
    runner._pp_last_async_output = True
    runner.speculative_config = None
    runner.requests = reqs
    runner.input_batch = batch
    runner._mamba_state_pos = {}
    runner._mamba_slot_by_req_id = {}
    runner._free_mamba_slots = []
    runner._mamba_offset_seeded = set()
    runner._pre_async_results = None
    runner._install_spec_token_room_guard = lambda: None
    runner._min_tokens = NS(discard=lambda _: None, add=lambda *_: None)
    runner._thinking_budget = None
    runner.is_unified_pool_used = lambda: False
    runner._dense_kv_copy_supported = lambda: False

    scheduler_output = NS(
        finished_req_ids=set(),
        preempted_req_ids=None,
        kv_cache_block_copies=None,
        scheduled_new_reqs=[],
        scheduled_cached_reqs=NS(
            req_ids=["r0", "r1"],
            new_token_ids=[[5], [3]],
            num_computed_tokens=[2, 3],
        ),
    )
    with patch.object(GPUModelRunner, "_update_states", return_value=None):
        TPUModelRunner._update_states(runner, scheduler_output)

    assert _state(reqs, batch) == _state(sync_reqs, sync_batch)
