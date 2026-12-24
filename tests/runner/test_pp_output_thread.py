# SPDX-License-Identifier: Apache-2.0
"""TPU_PP_LAST_STAGE_ASYNC_OUTPUT: results leave a worker from the output
thread in call order, and the last stage records deferred sampled tokens in
its persistent batch before a step that needs them.

See `vllm_torchtpu.runner.pp_output_thread`.
"""

import collections
import threading
from types import SimpleNamespace

import numpy as np
from vllm.v1.executor.multiproc_executor import WorkerProc

from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.runner import pp_output_thread
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


def _configs(pp=4, async_scheduling=False):
    return (
        SimpleNamespace(pipeline_parallel_size=pp),
        SimpleNamespace(async_scheduling=async_scheduling),
    )


def test_enabled_only_for_a_synchronous_pipeline(monkeypatch):
    monkeypatch.setattr(pp_output_thread.envs, "TPU_PP_LAST_STAGE_ASYNC_OUTPUT", True)
    assert pp_output_thread.enabled(*_configs())
    assert not pp_output_thread.enabled(*_configs(pp=1))
    assert not pp_output_thread.enabled(*_configs(async_scheduling=True))
    monkeypatch.setattr(pp_output_thread.envs, "TPU_PP_LAST_STAGE_ASYNC_OUTPUT", False)
    assert not pp_output_thread.enabled(*_configs())


def test_results_leave_from_one_thread_in_call_order(monkeypatch):
    monkeypatch.setattr(pp_output_thread.envs, "TPU_PP_LAST_STAGE_ASYNC_OUTPUT", True)
    monkeypatch.setattr(WorkerProc, "handle_output", WorkerProc.handle_output)
    monkeypatch.setattr(WorkerProc, "_tpu_output_thread_patch", False, raising=False)
    pp_output_thread.patch_worker_output_thread()

    sent, done = [], threading.Event()

    class Proc:
        use_async_scheduling = False
        handle_output = WorkerProc.handle_output

        def async_output_busy_loop(self):
            while True:
                out = self.async_output_queue.get()
                sent.append((out, threading.current_thread().name))
                if out == "last":
                    done.set()
                    return

    proc = Proc()
    for out in ("exec 1", "sample 1", "exec 2", "last"):
        proc.handle_output(out)
    assert done.wait(5)
    assert [s[0] for s in sent] == ["exec 1", "sample 1", "exec 2", "last"]
    assert {s[1] for s in sent} == {"WorkerAsyncOutputCopy"}


class _Output:
    def __init__(self, tokens, ready):
        self.copy_state = SimpleNamespace(completed=ready, copy_ready_event=None)
        self._tokens = tokens
        self.resolved = False

    def valid_sampled_token_ids(self):
        self.resolved = True
        return self._tokens


def _runner(monkeypatch, req_ids):
    monkeypatch.setattr(
        "vllm_torchtpu.runner.gc_at_waits.event_pending", lambda event: True
    )
    batch = SimpleNamespace(
        req_id_to_index={r: i for i, r in enumerate(req_ids)},
        num_tokens_no_spec=np.array([4] * len(req_ids)),
        token_ids_cpu=np.zeros((len(req_ids), 8), dtype=np.int64),
    )
    return SimpleNamespace(input_batch=batch, _pending_sampled=collections.deque())


def _step(runner, req_id, token, ready):
    state = SimpleNamespace(output_token_ids=[])
    out = _Output([[token]], ready)
    runner._pending_sampled.append((out, [(0, state, 5, req_id)]))
    return out, state


def _commit(runner, scheduled):
    TPUModelRunner._commit_sampled(
        runner, SimpleNamespace(num_scheduled_tokens=dict.fromkeys(scheduled, 1))
    )


def test_tokens_on_the_host_are_recorded_and_pending_ones_wait(monkeypatch):
    runner = _runner(monkeypatch, ["a", "b"])
    out_a, state_a = _step(runner, "a", 7, ready=True)
    out_b, state_b = _step(runner, "b", 9, ready=False)
    _commit(runner, scheduled=[])
    assert out_a.resolved and state_a.output_token_ids == [7]
    assert runner.input_batch.token_ids_cpu[0, 4] == 7
    assert runner.input_batch.num_tokens_no_spec[0] == 5
    # Still on its way and not needed by this step: not waited for.
    assert not out_b.resolved and len(runner._pending_sampled) == 1


def test_a_step_that_runs_a_pending_request_waits_for_it_and_earlier_ones(
    monkeypatch,
):
    runner = _runner(monkeypatch, ["a", "b"])
    out_a, _ = _step(runner, "a", 7, ready=False)
    out_b, state_b = _step(runner, "b", 9, ready=False)
    _commit(runner, scheduled=["b"])
    assert out_a.resolved and out_b.resolved
    assert state_b.output_token_ids == [9]
    assert not runner._pending_sampled


def test_a_request_that_left_the_batch_keeps_its_token(monkeypatch):
    """Unscheduled while its step was in flight, the request left the
    batch; vLLM rebuilds its row from output_token_ids, so the token goes
    there and no row is written."""
    runner = _runner(monkeypatch, ["a"])
    out_gone, state_gone = _step(runner, "gone", 3, ready=True)
    _commit(runner, scheduled=[])
    assert out_gone.resolved and state_gone.output_token_ids == [3]
    assert runner.input_batch.num_tokens_no_spec.tolist() == [4]
    assert not runner._pending_sampled


def test_flag_stays_out_of_the_compile_cache_key():
    assert "TPU_PP_LAST_STAGE_ASYNC_OUTPUT" in tpu_compiler._TPU_COMPILE_ENV_IGNORED
