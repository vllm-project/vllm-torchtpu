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
"""vLLM's engine core under a pipeline, with and without the admission of new
requests while its steps are in flight."""

import queue
from collections import deque
from types import SimpleNamespace

import pytest
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreRequestType
from vllm.v1.engine import core as engine_core
from vllm.v1.engine.core import EngineCore, EngineCoreProc, EngineShutdownState
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus

from tests.scheduler_test_utils import (
    _build_real_scheduler,
    _local_model_config,
    _make_real_request,
)
from vllm_torchtpu.core import pp_admission
from vllm_torchtpu.core.spin_wait import source_sha256

# The engine-loop tests pin vLLM v0.34.0's loop, the only one the patch
# installs over; vLLM v0.35.0 carries vllm-project/vllm#68614 instead.
requires_v0340_engine_core = pytest.mark.skipif(
    source_sha256(EngineCore.step_with_batch_queue) != pp_admission.STEP_SOURCE_SHA256
    or source_sha256(EngineCoreProc._wait_for_output)
    != pp_admission.WAIT_SOURCE_SHA256,
    reason="the pipeline admission installs only over vLLM v0.34.0's engine core",
)

# Steps a four-stage pipeline keeps in flight: one per stage and two more.
BATCH_QUEUE_SIZE = 6
# Tokens in a prompt chunk.
CHUNK = 16


class _Request:
    """The token counts vLLM's scheduler keeps for a request of ``chunks``
    prompt chunks that generates ``max_tokens`` tokens."""

    def __init__(self, request_id: str, chunks: int, max_tokens: int) -> None:
        self.request_id = request_id
        self.num_tokens = CHUNK * chunks
        self.num_computed_tokens = 0
        self.num_output_placeholders = 0
        self.num_output_tokens = 0
        self.max_tokens = max_tokens

    @property
    def num_tokens_with_spec(self) -> int:
        return self.num_tokens


class _Scheduler:
    """Each step takes a chunk of every running request with tokens left to
    compute and the first chunk of every waiting request; while every request
    is in flight, its steps are empty. A step that holds the last of a
    request's tokens samples its next one; the request finishes when its last
    token returns. Requests are one chunk and one token unless ``shapes``
    maps their id to (chunks, max_tokens). It holds the requests in ``held``
    until a step returns, and ``blocked`` more requests in a waiting queue
    for good, as requests whose KV has not arrived. While ``keep_alive`` is
    positive it has requests with none to schedule, as a scheduler does while
    a KV connector finishes its transfers; each empty step that returns
    counts it down."""

    def __init__(self) -> None:
        self.shapes: dict[str, tuple[int, int]] = {}
        self.waiting: list[_Request] = []
        self.running: list[_Request] = []
        self.held: list[str] = []
        self.finished: list[str] = []
        self.blocked = 0
        self.keep_alive = 0

    def _new_request(self, request_id: str) -> _Request:
        return _Request(request_id, *self.shapes.get(request_id, (1, 1)))

    def add_request(self, request) -> None:
        self.waiting.append(self._new_request(request.request_id))

    def get_request_counts(self) -> tuple[int, int]:
        return len(self.running), len(self.waiting) + len(self.held) + self.blocked

    def has_requests(self) -> bool:
        return bool(
            self.waiting
            or self.running
            or self.held
            or self.finished
            or self.blocked
            or self.keep_alive
        )

    def schedule(self, throttle_prefills: bool = False):
        self.running += self.waiting
        self.waiting = []
        req_ids, sampled = [], []
        for request in self.running:
            tokens = min(request.num_tokens - request.num_computed_tokens, CHUNK)
            if tokens > 0:
                request.num_computed_tokens += tokens
                req_ids.append(request.request_id)
                if request.num_computed_tokens == request.num_tokens:
                    sampled.append(request)
        finished, self.finished = self.finished, []
        return SimpleNamespace(
            req_ids=req_ids,
            sampled=sampled,
            finished_req_ids=finished,
            total_num_scheduled_tokens=CHUNK * len(req_ids),
            pending_structured_output_tokens=False,
        )

    def get_grammar_bitmask(self, scheduler_output):
        return None

    def update_from_output(self, scheduler_output, model_output) -> dict:
        for request in scheduler_output.sampled:
            if request not in self.running:
                continue
            request.num_output_tokens += 1
            if request.num_output_tokens == request.max_tokens:
                self.running.remove(request)
                self.finished.append(request.request_id)
            else:
                request.num_tokens += 1
        self.waiting += [self._new_request(req_id) for req_id in self.held]
        self.held = []
        if not scheduler_output.req_ids and self.keep_alive:
            self.keep_alive -= 1
        return {}

    def finish_requests(self, request_ids, finished_status) -> None:
        for requests in (self.waiting, self.running):
            requests[:] = [r for r in requests if r.request_id not in request_ids]
        self.finished += request_ids


class _Reply:
    """A step's reply from the workers, which the engine polls as it polls
    vLLM's FutureWrapper. Each poll of a step that has not returned first
    calls the workers' ``on_poll`` with the number of such polls so far."""

    def __init__(self, workers: "_Workers", req_ids: tuple[str, ...]) -> None:
        self.workers = workers
        self.req_ids = req_ids
        self.returned = False

    def poll(self) -> bool:
        if not self.returned:
            self.workers.polls += 1
            self.workers.on_poll(self.workers.polls)
        return self.returned

    def wait_briefly(self, pending, deadline: float) -> None:
        pass

    def result(self):
        # The engine blocks until the step returns.
        self.workers.return_step(self)
        return SimpleNamespace()


class _Workers:
    """The executor; records when each step is scheduled and returns, and
    the finished requests the steps deliver."""

    def __init__(self, on_poll) -> None:
        self.on_poll = on_poll
        self.polls = 0
        self.replies: list[_Reply] = []
        self.events: list[tuple[str, tuple[str, ...]]] = []
        self.finished: list[str] = []

    def execute_model(self, scheduler_output, non_block: bool = False) -> _Reply:
        reply = _Reply(self, tuple(scheduler_output.req_ids))
        self.replies.append(reply)
        self.events.append(("scheduled", reply.req_ids))
        self.finished += scheduler_output.finished_req_ids
        return reply

    def sample_tokens(self, grammar_output, non_block: bool = False) -> _Reply:
        return self.replies[-1]

    def return_step(self, reply: _Reply) -> None:
        if not reply.returned:
            reply.returned = True
            self.events.append(("returned", reply.req_ids))

    def return_oldest_step(self) -> None:
        for reply in self.replies:
            if not reply.returned:
                self.return_step(reply)
                return


def _request(req_id: str):
    return SimpleNamespace(
        request_id=req_id,
        pooling_params=None,
        kv_transfer_params=None,
        ec_transfer_params=None,
        abort_immediately=False,
    )


def _engine(workers: _Workers, data_parallel_size: int = 1) -> EngineCoreProc:
    """An engine-core process holding what its batch-queue step reads."""
    engine = EngineCoreProc.__new__(EngineCoreProc)
    engine.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=data_parallel_size),
        observability_config=SimpleNamespace(enable_logging_iteration_details=False),
    )
    engine.log_stats = False
    engine.scheduler = _Scheduler()
    engine.model_executor = workers
    engine.batch_queue_size = BATCH_QUEUE_SIZE
    engine.batch_queue = deque(maxlen=BATCH_QUEUE_SIZE)
    engine.is_mm_encoder_only = False
    engine.is_pooling_model = False
    engine.aborts_queue = queue.Queue()
    engine.input_queue = queue.Queue()
    engine._deferred_inputs = deque()
    engine.shutdown_state = EngineShutdownState.RUNNING
    engine.reject_new_requests = False
    engine._weight_version = "default"
    return engine


def _pipeline(stages: int):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=stages)
    )


@pytest.fixture
def engine_core_class(monkeypatch):
    """Restores vLLM's EngineCore after the test. While the engine waits for a
    step, it stops spinning for inputs at once."""
    for name in ("add_request", "step_with_batch_queue"):
        monkeypatch.setattr(EngineCore, name, EngineCore.__dict__[name])
    monkeypatch.setattr(EngineCore, "_tpu_idle_step", None, raising=False)
    monkeypatch.setattr(EngineCore, "_tpu_num_added", 0, raising=False)
    monkeypatch.setattr(engine_core, "_INPUT_SPIN_DURATION_S", 0.0)


def _admit(admits: bool) -> None:
    if admits:
        pp_admission.patch_engine_core_for_pp_admission(_pipeline(4))
        assert getattr(
            EngineCore.step_with_batch_queue, pp_admission._PATCH_FLAG, False
        ), "vLLM's EngineCore.step_with_batch_queue is not v0.34.0's"


def _steps_until(engine: EngineCoreProc, done) -> None:
    for _ in range(8 * BATCH_QUEUE_SIZE):
        engine.step_with_batch_queue()
        if done():
            return
    raise AssertionError("the engine did not get there")


def _idle(engine: EngineCoreProc) -> bool:
    return not engine.scheduler.has_requests() and not engine.batch_queue


def _empty_steps_in_flight(events) -> list[int]:
    """Empty steps in flight after each event."""
    counts, in_flight = [], 0
    for event in events:
        if event[1] == ():
            in_flight += 1 if event[0] == "scheduled" else -1
        counts.append(in_flight)
    return counts


@requires_v0340_engine_core
@pytest.mark.parametrize("admits", [False, True], ids=["vllm_loop", "admission"])
def test_request_arriving_during_a_step_is_scheduled_before_the_step_returns(
    engine_core_class, admits
):
    """Request b arrives while request a's step is in flight. vLLM's loop
    queues empty steps until the batch queue is full and schedules b only
    after a's step returns; with the admission, b's step is scheduled at
    once."""
    _admit(admits)

    def on_poll(polls: int) -> None:
        if polls == 1:
            engine.input_queue.put((EngineCoreRequestType.ADD, (_request("b"), 0)))
        elif polls == 50:
            workers.return_step(workers.replies[0])

    workers = _Workers(on_poll)
    engine = _engine(workers)
    engine.add_request(_request("a"))
    for _ in range(2 * BATCH_QUEUE_SIZE):
        engine.step_with_batch_queue()
        if ("scheduled", ("b",)) in workers.events:
            break
    events = workers.events
    b_scheduled = events.index(("scheduled", ("b",)))
    assert (("returned", ("a",)) not in events[:b_scheduled]) == admits


@requires_v0340_engine_core
def test_request_arriving_while_the_batch_queue_is_full_is_scheduled_next(
    engine_core_class,
):
    """The scheduler also holds a request it cannot schedule yet in a waiting
    queue, as one whose KV has not arrived. The engine counts a waiting
    request as work a step could take, so every step that returns lets one
    more empty step in. Requests b and c arrive while a's step is in flight,
    until an empty step fills the batch queue and the engine waits for a's
    step. The next empty step fills the queue again and the engine waits for
    the oldest step, an empty one; request d arrives during that wait and is
    scheduled in the next call, before b's step returns."""
    _admit(True)
    arrivals = {1: "b", 2: "c", 4: "d"}

    def on_poll(polls: int) -> None:
        if polls in arrivals:
            request = _request(arrivals[polls])
            engine.input_queue.put((EngineCoreRequestType.ADD, (request, 0)))
        else:
            workers.return_oldest_step()

    workers = _Workers(on_poll)
    engine = _engine(workers)
    engine.scheduler.blocked = 1
    engine.add_request(_request("a"))
    for _ in range(2 * BATCH_QUEUE_SIZE):
        engine.step_with_batch_queue()
        if ("scheduled", ("d",)) in workers.events:
            break
    events = workers.events
    d_scheduled = events.index(("scheduled", ("d",)))
    assert ("returned", ("b",)) not in events[:d_scheduled]


@requires_v0340_engine_core
@pytest.mark.parametrize(
    "admits,data_parallel_size,empty_steps",
    [(False, 1, BATCH_QUEUE_SIZE - 1), (True, 1, 1), (True, 2, BATCH_QUEUE_SIZE - 1)],
    ids=["vllm_loop", "admission", "data_parallel"],
)
def test_empty_steps_queued_behind_a_step(
    engine_core_class, admits, data_parallel_size, empty_steps
):
    """While request a's step is in flight and nothing arrives, the engine
    queues one empty step with the admission; vLLM's loop, and an engine
    with data parallelism, fill the batch queue with them."""
    _admit(admits)

    def on_poll(polls: int) -> None:
        if polls == 3:
            workers.return_step(workers.replies[0])

    workers = _Workers(on_poll)
    engine = _engine(workers, data_parallel_size)
    engine.add_request(_request("a"))
    for _ in range(2 * BATCH_QUEUE_SIZE):
        outputs, _ = engine.step_with_batch_queue()
        if outputs is not None:
            break
    events = workers.events
    a_returned = events.index(("returned", ("a",)))
    assert events[:a_returned].count(("scheduled", ())) == empty_steps
    assert not engine.scheduler.running


@requires_v0340_engine_core
@pytest.mark.parametrize("admits", [False, True], ids=["vllm_loop", "admission"])
@pytest.mark.parametrize("scheduled", [True, False], ids=["next_step", "held"])
def test_request_held_until_a_step_returns_is_scheduled_right_after(
    engine_core_class, scheduled, admits
):
    """The scheduler holds request a until a step returns: after a's first
    step, or from the start, like a request waiting for its KV. The engine
    schedules a right after the first step returns, while an empty step may
    still be in flight."""
    _admit(admits)

    def on_poll(polls: int) -> None:
        if polls % 3 == 0:
            workers.return_oldest_step()

    workers = _Workers(on_poll)
    engine = _engine(workers)
    engine.scheduler.held.append("a")
    if scheduled:
        engine.add_request(_request("a"))
    for _ in range(2 * BATCH_QUEUE_SIZE):
        engine.step_with_batch_queue()
    events = workers.events
    first_return = next(i for i, event in enumerate(events) if event[0] == "returned")
    assert events[first_return + 1 : first_return + 2] == [("scheduled", ("a",))]


@requires_v0340_engine_core
def test_request_sent_when_a_step_returns_takes_a_free_slot(engine_core_class):
    """Four requests each have a step in flight behind an empty step, and
    each client sends its next request once its step returns. The steps that
    return queue no other empty step, so e and f take free slots, f while c's
    step is in flight."""
    _admit(True)
    sent = []

    def send(req_id: str) -> None:
        sent.append(req_id)
        engine.input_queue.put((EngineCoreRequestType.ADD, (_request(req_id), 0)))

    def on_poll(polls: int) -> None:
        events = workers.events
        if ("returned", ("a",)) in events and "e" not in sent:
            send("e")
        elif ("returned", ("b",)) in events and "f" not in sent:
            send("f")
        else:
            workers.return_oldest_step()

    workers = _Workers(on_poll)
    engine = _engine(workers)
    for req_id in "abcd":
        engine.add_request(_request(req_id))
        engine.step_with_batch_queue()
    _steps_until(engine, lambda: ("scheduled", ("f",)) in workers.events)
    events = workers.events
    f_scheduled = events.index(("scheduled", ("f",)))
    assert events.index(("scheduled", ("e",))) < events.index(("returned", ("b",)))
    assert ("returned", ("c",)) not in events[:f_scheduled]
    assert events[:f_scheduled].count(("scheduled", ())) == 1


@requires_v0340_engine_core
def test_a_prompt_left_to_compute_is_scheduled_behind_an_empty_step(
    engine_core_class,
):
    """Request b, a prompt of three chunks, arrives while a's step and an
    empty step are in flight. The engine schedules b's chunks one per call,
    before any step returns."""
    _admit(True)

    def on_poll(polls: int) -> None:
        if polls == 1:
            engine.input_queue.put((EngineCoreRequestType.ADD, (_request("b"), 0)))
        else:
            workers.return_oldest_step()

    workers = _Workers(on_poll)
    engine = _engine(workers)
    engine.scheduler.shapes["b"] = (3, 1)
    engine.add_request(_request("a"))
    _steps_until(engine, lambda: ("returned", ("a",)) in workers.events)
    assert workers.events[:5] == [
        ("scheduled", ("a",)),
        ("scheduled", ()),
        ("scheduled", ("b",)),
        ("scheduled", ("b",)),
        ("scheduled", ("b",)),
    ]


@requires_v0340_engine_core
def test_a_decode_is_scheduled_as_soon_as_its_last_token_returns(engine_core_class):
    """Request a generates three tokens. Each time its step returns, with an
    empty step in flight, the engine schedules a's next token in the next
    call."""
    _admit(True)
    workers = _Workers(lambda polls: workers.return_oldest_step())
    engine = _engine(workers)
    engine.scheduler.shapes["a"] = (1, 3)
    engine.add_request(_request("a"))
    _steps_until(engine, lambda: _idle(engine))
    events = workers.events
    returns = [i for i, event in enumerate(events) if event == ("returned", ("a",))]
    assert len(returns) == 3
    empty_steps_in_flight = _empty_steps_in_flight(events)
    for i in returns[:-1]:
        assert empty_steps_in_flight[i] > 0
        assert events[i + 1] == ("scheduled", ("a",))
    assert workers.finished == ["a"]


@requires_v0340_engine_core
def test_aborting_the_only_request_leaves_the_engine_idle(engine_core_class):
    """Request a is aborted while its step and an empty step are in flight.
    The engine schedules no step with tokens, delivers a's abort in a later
    step and drains the batch queue, with one empty step at most in flight
    at a time."""
    _admit(True)

    def on_poll(polls: int) -> None:
        if polls == 1:
            engine.input_queue.put((EngineCoreRequestType.ABORT, ["a"]))
        else:
            workers.return_oldest_step()

    workers = _Workers(on_poll)
    engine = _engine(workers)
    engine.add_request(_request("a"))
    _steps_until(engine, lambda: _idle(engine))
    events = workers.events
    assert [e for e in events if e[0] == "scheduled"][1:] == [("scheduled", ())] * 2
    assert max(_empty_steps_in_flight(events)) == 1
    assert workers.finished == ["a"]


@requires_v0340_engine_core
def test_a_scheduler_kept_alive_without_work_keeps_getting_empty_steps(
    engine_core_class,
):
    """Request a finishes when its step returns, and the scheduler then
    stays alive for three empty steps, as it does while a KV connector
    finishes its transfers. The engine delivers a's finish and runs all
    three before it goes idle, one empty step at a time."""
    _admit(True)
    workers = _Workers(lambda polls: workers.return_oldest_step())
    engine = _engine(workers)
    engine.scheduler.keep_alive = 3
    engine.add_request(_request("a"))
    _steps_until(engine, lambda: _idle(engine))
    events = workers.events
    assert events.count(("scheduled", ())) == 3
    assert max(_empty_steps_in_flight(events)) == 1
    assert workers.finished == ["a"]


@pytest.fixture(scope="module")
def model_config(tmp_path_factory):
    return _local_model_config(tmp_path_factory)


def test_work_to_schedule_follows_vllms_scheduler(model_config):
    """On vLLM's own scheduler, a waiting request, the rest of a prompt and
    the next token of a request whose last token has returned are work to
    schedule; a request whose last step is in flight and an aborted one are
    not."""
    scheduler, hasher = _build_real_scheduler(
        model_config,
        scheduler_cls=Scheduler,
        num_blocks=64,
        max_num_seqs=4,
        max_num_batched_tokens=32,
    )
    has_work = pp_admission._has_work_to_schedule
    assert not has_work(scheduler)
    scheduler.add_request(_make_real_request("a", 48, hasher))
    assert has_work(scheduler)
    first = scheduler.schedule()
    assert first.num_scheduled_tokens == {"a": 32}
    assert has_work(scheduler)
    last = scheduler.schedule()
    assert last.num_scheduled_tokens == {"a": 16}
    assert not has_work(scheduler)
    scheduler.update_from_output(
        first, ModelRunnerOutput(req_ids=["a"], sampled_token_ids=[[]])
    )
    assert not has_work(scheduler)
    scheduler.update_from_output(
        last, ModelRunnerOutput(req_ids=["a"], sampled_token_ids=[[7]])
    )
    assert has_work(scheduler)
    assert scheduler.schedule().num_scheduled_tokens == {"a": 1}
    assert not has_work(scheduler)
    scheduler.finish_requests("a", RequestStatus.FINISHED_ABORTED)
    assert scheduler.has_requests() and not has_work(scheduler)


@pytest.mark.parametrize(
    "cls,name",
    [(EngineCore, "step_with_batch_queue"), (EngineCoreProc, "_wait_for_output")],
)
def test_engine_core_keeps_vllm_methods_without_a_pipeline_or_on_another_vllm(
    engine_core_class, monkeypatch, cls, name
):
    """Without a pipeline, or when vLLM's step_with_batch_queue or
    _wait_for_output is not v0.34.0's, the patch leaves the engine core as it
    is."""
    pp_admission.patch_engine_core_for_pp_admission(_pipeline(1))
    assert not getattr(
        EngineCore.step_with_batch_queue, pp_admission._PATCH_FLAG, False
    )

    def method_of_another_vllm(self, *args):
        return None

    monkeypatch.setattr(cls, name, method_of_another_vllm)
    pp_admission.patch_engine_core_for_pp_admission(_pipeline(4))
    assert not getattr(
        EngineCore.step_with_batch_queue, pp_admission._PATCH_FLAG, False
    )


def test_patch_applies_the_engine_logging_config_before_it_logs(
    engine_core_class, monkeypatch
):
    """A spawned engine core drops INFO records until logging is configured,
    and the patch runs before vLLM's run_engine_core configures it."""
    import vllm.logger

    seen = []
    monkeypatch.setattr(vllm.logger, "configure_logging_if_needed", seen.append)
    for level in ("info", "warning"):
        monkeypatch.setattr(
            pp_admission.logger, level, lambda *args, **kwargs: seen.append("log")
        )
    config = _pipeline(4)
    config.logging_config = object()
    pp_admission.patch_engine_core_for_pp_admission(config)
    assert seen == [config.logging_config, "log"]
