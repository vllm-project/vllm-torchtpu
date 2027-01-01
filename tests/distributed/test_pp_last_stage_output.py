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
"""When a pipeline's last stage returns its steps before their sampled tokens
reach the host, and vLLM's worker loop that then sends its replies from the
output thread."""

import contextlib
import threading
from types import SimpleNamespace

import pytest
from vllm.v1.executor.multiproc_executor import WorkerProc
from vllm.v1.outputs import AsyncModelRunnerOutput

from tests.log_capture import captured_records
from vllm_torchtpu.core.spin_wait import source_sha256
from vllm_torchtpu.distributed import pp_last_stage_output

ENV = "TPU_PP_LAST_STAGE_ASYNC_OUTPUT"
SUCCESS = WorkerProc.ResponseStatus.SUCCESS
FAILURE = WorkerProc.ResponseStatus.FAILURE
# How long a test waits for another thread to get somewhere it gets to at once.
TIMEOUT_S = 30.0
ARMED_LOG = (
    "Pipeline last stage returns each step before its sampled tokens reach "
    "the host (TPU_PP_LAST_STAGE_ASYNC_OUTPUT)."
)


@pytest.fixture
def worker_proc_class(monkeypatch):
    """Restores vLLM's WorkerProc and the record of the install after the
    test."""
    monkeypatch.setattr(
        WorkerProc, "worker_busy_loop", WorkerProc.__dict__["worker_busy_loop"]
    )
    monkeypatch.setattr(
        WorkerProc, pp_last_stage_output._PATCH_FLAG, False, raising=False
    )
    monkeypatch.setattr(pp_last_stage_output, "_installed", False)
    monkeypatch.delenv("TORCH_TPU_DP_SIZE", raising=False)


def _waits_log(reason):
    return (
        "Pipeline last stage waits for each step's sampled tokens although "
        f"TPU_PP_LAST_STAGE_ASYNC_OUTPUT is set: {reason}."
    )


def _config():
    """A single-slice four-stage pipeline's config on which the last stage
    returns its steps early."""
    return SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=4, data_parallel_size=1),
        scheduler_config=SimpleNamespace(async_scheduling=False),
        speculative_config=None,
        model_config=SimpleNamespace(runner_type="generate"),
        kv_transfer_config=None,
        ec_transfer_config=None,
        aux_output_config=SimpleNamespace(enabled=False),
        additional_config={},
    )


@pytest.mark.usefixtures("worker_proc_class")
def test_a_single_slice_pipeline_returns_its_last_stage_steps_early(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    monkeypatch.setattr(pp_last_stage_output, "_installed", True)
    with captured_records(pp_last_stage_output.logger) as records:
        assert pp_last_stage_output.returns_before_sampled_tokens(_config(), True)
    assert [(r.levelname, r.getMessage()) for r in records] == [("INFO", ARMED_LOG)]


@pytest.mark.usefixtures("worker_proc_class")
@pytest.mark.parametrize(
    ("env", "is_last_stage", "stages"),
    [(None, True, 4), ("0", True, 4), ("1", False, 4), ("1", True, 1)],
    ids=["unset", "off", "earlier_stage", "no_pipeline"],
)
def test_other_stages_and_an_unset_variable_change_nothing(
    monkeypatch, env, is_last_stage, stages
):
    if env is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, env)
    monkeypatch.setattr(pp_last_stage_output, "_installed", True)
    config = _config()
    config.parallel_config.pipeline_parallel_size = stages
    with captured_records(pp_last_stage_output.logger) as records:
        assert not pp_last_stage_output.returns_before_sampled_tokens(
            config, is_last_stage
        )
    assert records == []


@pytest.mark.usefixtures("worker_proc_class")
@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (
            lambda c: setattr(c.scheduler_config, "async_scheduling", True),
            "async scheduling",
        ),
        (lambda c: setattr(c, "speculative_config", object()), "speculative decoding"),
        (
            lambda c: setattr(c.model_config, "runner_type", "pooling"),
            "a pooling model",
        ),
        (
            lambda c: setattr(c.parallel_config, "data_parallel_size", 2),
            "data parallelism",
        ),
        (
            lambda c: setattr(c, "kv_transfer_config", object()),
            "a KV or EC transfer connector",
        ),
        (
            lambda c: setattr(c, "ec_transfer_config", object()),
            "a KV or EC transfer connector",
        ),
        (
            lambda c: setattr(c.aux_output_config, "enabled", True),
            "routed-experts output",
        ),
        (
            lambda c: c.additional_config.update(pp_slices=2),
            "a pipeline over several slices",
        ),
    ],
    ids=[
        "async_scheduling",
        "speculative",
        "pooling",
        "dp",
        "kv_connector",
        "ec_connector",
        "routed_experts",
        "slices",
    ],
)
def test_the_last_stage_says_why_it_waits_for_its_tokens(monkeypatch, change, reason):
    monkeypatch.setenv(ENV, "1")
    monkeypatch.setattr(pp_last_stage_output, "_installed", True)
    config = _config()
    change(config)
    with captured_records(pp_last_stage_output.logger) as records:
        assert not pp_last_stage_output.returns_before_sampled_tokens(config, True)
    assert [(r.levelname, r.getMessage()) for r in records] == [
        ("WARNING", _waits_log(reason))
    ]


@pytest.mark.usefixtures("worker_proc_class")
def test_the_last_stage_waits_without_the_worker_output_thread(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    with captured_records(pp_last_stage_output.logger) as records:
        assert not pp_last_stage_output.returns_before_sampled_tokens(_config(), True)
    assert [(r.levelname, r.getMessage()) for r in records] == [
        ("WARNING", _waits_log("vLLM's WorkerProc differs from v0.34.0's"))
    ]


@pytest.mark.usefixtures("worker_proc_class")
def test_the_torch_tpu_dp_size_counts_as_data_parallelism(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    monkeypatch.setenv("TORCH_TPU_DP_SIZE", "2")
    monkeypatch.setattr(pp_last_stage_output, "_installed", True)
    assert not pp_last_stage_output.returns_before_sampled_tokens(_config(), True)


@pytest.mark.usefixtures("worker_proc_class")
def test_the_worker_loop_is_vllms_without_the_variable(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    original = WorkerProc.worker_busy_loop
    pp_last_stage_output.patch_worker_output_thread()
    assert WorkerProc.worker_busy_loop is original
    assert not pp_last_stage_output._installed


@pytest.mark.usefixtures("worker_proc_class")
def test_the_worker_loop_is_wrapped_once(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    original = WorkerProc.worker_busy_loop
    pp_last_stage_output.patch_worker_output_thread()
    wrapped = WorkerProc.worker_busy_loop
    pp_last_stage_output.patch_worker_output_thread()
    assert WorkerProc.worker_busy_loop is wrapped
    assert wrapped.__wrapped__ is original
    assert pp_last_stage_output._installed


@pytest.mark.usefixtures("worker_proc_class")
def test_another_vllm_reply_path_keeps_vllms_worker_loop(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    monkeypatch.setattr(WorkerProc, "handle_output", lambda self, output: None)
    original = WorkerProc.worker_busy_loop
    with captured_records(pp_last_stage_output.logger) as records:
        pp_last_stage_output.patch_worker_output_thread()
    assert WorkerProc.worker_busy_loop is original
    assert not pp_last_stage_output._installed
    assert [r.getMessage() for r in records] == [
        "Pipeline last stage output thread not installed: vLLM's "
        "WorkerProc.handle_output differs from v0.34.0's."
    ]


def test_the_pinned_vllm_reply_path_is_the_one_the_hashes_name():
    for name, digest in pp_last_stage_output._WORKER_PROC_SOURCE_SHA256.items():
        assert source_sha256(getattr(WorkerProc, name)) == digest, name


class _Stop(Exception):
    """Ends the worker loop once it has read every call."""


class _Calls:
    """The engine's calls, as the worker reads them; reading past the last
    one raises _Stop."""

    def __init__(self, calls):
        self.calls = list(calls)

    def dequeue(self, indefinite=False):
        if not self.calls:
            raise _Stop
        return self.calls.pop(0)


class _Replies:
    """The worker's reply ring: keeps each reply and the thread that sent
    it."""

    def __init__(self):
        self.replies = []
        self.threads = []
        self.changed = threading.Condition()

    def enqueue(self, reply):
        with self.changed:
            self.replies.append(reply)
            self.threads.append(threading.current_thread().name)
            self.changed.notify_all()

    def wait_for(self, count):
        with self.changed:
            assert self.changed.wait_for(
                lambda: len(self.replies) >= count, TIMEOUT_S
            ), self.replies
            return list(self.replies)


class _Output(AsyncModelRunnerOutput):
    """A step's output, whose tokens land once ``landed`` is set."""

    def __init__(self, name, error=None):
        self.name = name
        self.error = error
        self.waiting = threading.Event()
        self.landed = threading.Event()

    def get_output(self):
        self.waiting.set()
        assert self.landed.wait(TIMEOUT_S)
        if self.error is not None:
            raise self.error
        return self.name

    def get_kv_connector_output(self):
        return None


def _worker_proc(outputs, armed, failing_step=None):
    """vLLM's WorkerProc, uninitialized, as the replying worker of a last
    stage that reads two steps' calls: execute_model returns None (or raises
    on ``failing_step``) and sample_tokens returns the step's output. Returns
    the worker and the calls it made, in order."""
    called = []

    def execute_model(step):
        called.append(f"execute_model {step}")
        if step == failing_step:
            raise RuntimeError(f"step {step} failed")

    def sample_tokens(step):
        called.append(f"sample_tokens {step}")
        return outputs[step - 1]

    proc = object.__new__(WorkerProc)
    proc.rank = 0
    proc.use_async_scheduling = False
    proc.rpc_broadcast_mq = _Calls(
        (method, (step,), {}, proc.rank)
        for step in (1, 2)
        for method in ("execute_model", "sample_tokens")
    )
    proc.worker_response_mq = _Replies()
    proc.worker = SimpleNamespace(
        model_runner=SimpleNamespace(_pp_last_async_output=armed),
        execute_model=execute_model,
        sample_tokens=sample_tokens,
    )
    return proc, called


def _run_until_stop(proc):
    with contextlib.suppress(_Stop):
        proc.worker_busy_loop()


@pytest.mark.usefixtures("worker_proc_class")
def test_an_armed_worker_reads_ahead_and_replies_in_call_order(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    pp_last_stage_output.patch_worker_output_thread()
    outputs = [_Output("out1"), _Output("out2")]
    proc, called = _worker_proc(outputs, armed=True)
    with captured_records(pp_last_stage_output.logger) as records, pytest.raises(_Stop):
        proc.worker_busy_loop()
    assert [r.getMessage() for r in records] == [
        "Pipeline last stage: worker 0 sends its replies from an output thread."
    ]
    # Every call ran while the first step's tokens were still on their way,
    # and only the reply before them has been sent.
    assert outputs[0].waiting.wait(TIMEOUT_S)
    assert called == [
        "execute_model 1",
        "sample_tokens 1",
        "execute_model 2",
        "sample_tokens 2",
    ]
    replies = proc.worker_response_mq
    assert replies.wait_for(1) == [(SUCCESS, None)]
    outputs[0].landed.set()
    assert outputs[1].waiting.wait(TIMEOUT_S)
    assert replies.wait_for(3) == [(SUCCESS, None), (SUCCESS, "out1"), (SUCCESS, None)]
    outputs[1].landed.set()
    assert replies.wait_for(4)[3] == (SUCCESS, "out2")
    assert set(replies.threads) == {"WorkerAsyncOutputCopy"}


@pytest.mark.usefixtures("worker_proc_class")
def test_an_output_that_fails_to_land_fails_in_its_place(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    pp_last_stage_output.patch_worker_output_thread()
    outputs = [_Output("out1", error=RuntimeError("copy failed")), _Output("out2")]
    for output in outputs:
        output.landed.set()
    proc, _ = _worker_proc(outputs, armed=True)
    with pytest.raises(_Stop):
        proc.worker_busy_loop()
    assert proc.worker_response_mq.wait_for(4) == [
        (SUCCESS, None),
        (FAILURE, "copy failed"),
        (SUCCESS, None),
        (SUCCESS, "out2"),
    ]


@pytest.mark.usefixtures("worker_proc_class")
def test_a_failing_call_fails_in_its_place(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    pp_last_stage_output.patch_worker_output_thread()
    outputs = [_Output("out1"), _Output("out2")]
    for output in outputs:
        output.landed.set()
    proc, called = _worker_proc(outputs, armed=True, failing_step=2)
    with pytest.raises(_Stop):
        proc.worker_busy_loop()
    assert proc.worker_response_mq.wait_for(4) == [
        (SUCCESS, None),
        (SUCCESS, "out1"),
        (FAILURE, "step 2 failed"),
        (SUCCESS, "out2"),
    ]
    assert called[-1] == "sample_tokens 2"


class _FailingReplies(_Replies):
    """A reply ring that cannot send the replies ``fails`` picks."""

    def __init__(self, fails):
        super().__init__()
        self.fails = fails

    def enqueue(self, reply):
        if self.fails(reply):
            raise TypeError("cannot pickle the reply")
        super().enqueue(reply)


def _thread_log(rank, *lines):
    """The records of worker ``rank``'s output thread, after the line that
    starts it."""
    return [
        (
            "INFO",
            f"Pipeline last stage: worker {rank} sends its replies from an "
            "output thread.",
        ),
        *(
            (level, f"Pipeline last stage: worker {rank} {line}")
            for level, line in lines
        ),
    ]


@pytest.mark.usefixtures("worker_proc_class")
def test_a_reply_that_fails_to_send_fails_in_its_place(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    pp_last_stage_output.patch_worker_output_thread()
    outputs = [_Output("out1"), _Output("out2")]
    for output in outputs:
        output.landed.set()
    proc, _ = _worker_proc(outputs, armed=True)
    proc.worker_response_mq = _FailingReplies(lambda reply: reply == (SUCCESS, "out1"))
    with captured_records(pp_last_stage_output.logger) as records:
        with pytest.raises(_Stop):
            proc.worker_busy_loop()
        replies = proc.worker_response_mq.wait_for(4)
    assert replies == [
        (SUCCESS, None),
        (FAILURE, "cannot pickle the reply"),
        (SUCCESS, None),
        (SUCCESS, "out2"),
    ]
    assert [(r.levelname, r.getMessage()) for r in records] == _thread_log(
        0, ("ERROR", "failed to send a reply.")
    )


@pytest.mark.usefixtures("worker_proc_class")
def test_a_worker_that_cannot_send_a_failure_exits(monkeypatch):
    """Without a way to reply, the worker process exits, which the executor
    sees at once."""
    monkeypatch.setenv(ENV, "1")
    pp_last_stage_output.patch_worker_output_thread()
    exits = []
    exited = threading.Condition()

    def _exit(code):
        with exited:
            exits.append(code)
            exited.notify_all()

    monkeypatch.setattr(pp_last_stage_output, "os", SimpleNamespace(_exit=_exit))
    outputs = [_Output("out1"), _Output("out2")]
    for output in outputs:
        output.landed.set()
    proc, _ = _worker_proc(outputs, armed=True)
    proc.worker_response_mq = _FailingReplies(lambda reply: True)
    with captured_records(pp_last_stage_output.logger) as records:
        with pytest.raises(_Stop):
            proc.worker_busy_loop()
        # The two steps' four replies each fail, and so do their failures.
        with exited:
            assert exited.wait_for(lambda: len(exits) == 4, TIMEOUT_S), exits
    assert exits == [1, 1, 1, 1]
    assert proc.worker_response_mq.replies == []
    assert [(r.levelname, r.getMessage()) for r in records] == _thread_log(
        0,
        *[
            ("ERROR", "failed to send a reply."),
            ("ERROR", "cannot send replies; exiting."),
        ]
        * 4,
    )


@pytest.mark.usefixtures("worker_proc_class")
def test_an_unarmed_worker_sends_each_reply_before_it_reads_on(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    pp_last_stage_output.patch_worker_output_thread()
    outputs = [_Output("out1"), _Output("out2")]
    proc, called = _worker_proc(outputs, armed=False)
    loop = threading.Thread(target=_run_until_stop, args=(proc,), name="WorkerMain")
    loop.start()
    assert outputs[0].waiting.wait(TIMEOUT_S)
    assert called == ["execute_model 1", "sample_tokens 1"]
    for output in outputs:
        output.landed.set()
    loop.join(TIMEOUT_S)
    assert not loop.is_alive()
    replies = proc.worker_response_mq
    assert replies.replies == [
        (SUCCESS, None),
        (SUCCESS, "out1"),
        (SUCCESS, None),
        (SUCCESS, "out2"),
    ]
    assert set(replies.threads) == {"WorkerMain"}
    assert not proc.use_async_scheduling


@pytest.mark.usefixtures("worker_proc_class")
def test_replies_after_shutdown_are_dropped_by_a_daemon_thread(monkeypatch):
    """WorkerProc.shutdown drops the reply ring; the output thread then drops
    the replies still waiting and keeps running, and does not hold the process
    open."""
    monkeypatch.setenv(ENV, "1")
    pp_last_stage_output.patch_worker_output_thread()
    outputs = [_Output("out1"), _Output("out2")]
    proc, _ = _worker_proc(outputs, armed=True)
    with pytest.raises(_Stop):
        proc.worker_busy_loop()
    assert outputs[0].waiting.wait(TIMEOUT_S)
    replies = proc.worker_response_mq
    proc.worker_response_mq = None
    for output in outputs:
        output.landed.set()
    # The thread reaches this output only after it has handled those before it.
    probe = _Output("probe")
    proc.async_output_queue.put(probe)
    assert probe.waiting.wait(TIMEOUT_S)
    probe.landed.set()
    assert replies.replies == [(SUCCESS, None)]
    assert proc.async_output_copy_thread.is_alive()
    assert proc.async_output_copy_thread.daemon
