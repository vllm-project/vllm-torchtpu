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
import contextlib
import dataclasses
import itertools
import time
from collections import deque
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiKVConnectorMetadata,
)
from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput

from vllm_torchtpu import envs
from vllm_torchtpu.core import pp_early_load_completion as early
from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
    LoadMeta,
    SendMeta,
    TPUConnectorMetadata,
)
from vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector import (
    TPUMultiConnector,
)
from vllm_torchtpu.offload.raiden_connector import (
    RaidenOffloadingConnectorMetadata,
    TPURaidenOffloadingConnector,
)


@pytest.fixture(autouse=True)
def buffered_handoff(monkeypatch):
    """The loop runs under the buffered hand-off only."""
    monkeypatch.setenv("TPU_PP_HANDOFF", "buffered")


def _meta(**fields):
    return RaidenOffloadingConnectorMetadata(
        **{"load_jobs": {}, "store_jobs": {}, **fields}
    )


def _output(tokens=0, req="r", **fields):
    """A step as a prefill-only MTP (K=1) engine with the Raiden connector
    schedules it: the draft settings and connector metadata are set on
    every step."""
    scheduler_output = SchedulerOutput.make_empty()
    scheduler_output.total_num_scheduled_tokens = tokens
    if tokens:
        scheduler_output.num_scheduled_tokens = {req: tokens}
    scheduler_output.num_spec_tokens_to_schedule = 1
    scheduler_output.skip_drafts = True
    scheduler_output.num_common_prefix_blocks = [0]
    scheduler_output.kv_connector_metadata = _meta()
    for name, value in fields.items():
        setattr(scheduler_output, name, value)
    return scheduler_output


class _Ring:
    """A worker's reply ring as the engine sees it: remote, so the engine
    polls its socket."""

    _is_remote_reader = True

    def __init__(self):
        self.replies = deque()
        self.remote_socket = self

    def poll(self, timeout=None):
        assert timeout == 0, "the engine waited on a socket"
        return len(self.replies)


class _Reply(Future):
    """vLLM's FutureWrapper over the stub rings: one reply from each ring
    it reads, read oldest call first."""

    def __init__(self, executor, method, step):
        super().__init__()
        self.executor = executor
        self.method = method
        self.step = step
        executor.futures_queue.appendleft(self)

    def _wait_for_response(self):
        rings = self.executor.reply_rings()
        if not all(ring.replies for ring in rings):
            # vLLM's read waits here, up to its timeout.
            self.executor.waited += 1
            self.set_exception(TimeoutError(f"RPC call to {self.method} timed out."))
            return
        replies = [ring.replies.popleft() for ring in rings]
        assert all(reply.call is self for reply in replies)
        # vLLM's KV output aggregator: a load is finished once every
        # worker has reported it.
        finished = set.intersection(*(reply.finished_recving for reply in replies))
        last = replies[-1]
        self.set_result(
            SimpleNamespace(
                method=self.method,
                step=self.step,
                finished_recving=finished,
                drafts=last.drafts,
            )
        )

    def result(self, timeout=None):
        while not self.done():
            self.executor.futures_queue.pop()._wait_for_response()
        return super().result()


def _worker_reply(rank, call):
    """A worker's reply: a step's result echoes the loads its connector
    metadata says finished, and with MTP the last stage's sampling reply
    carries the step's drafts."""
    step = call.step
    result_call = call.method == "sample_tokens" or not step.total_num_scheduled_tokens
    meta = step.kv_connector_metadata
    echo = set(meta.finished_load_jobs.values()) if result_call and meta else set()
    drafts = None
    if call.method == "sample_tokens":
        drafts = {req: [rank] for req in step.num_scheduled_tokens}
    return SimpleNamespace(call=call, finished_recving=echo, drafts=drafts)


class _Executor:
    """vLLM's MultiprocExecutor as the engine loop uses it, with workers that
    reply only when a test says so."""

    def __init__(self, workers=2, aggregated=True):
        self.response_mqs = [_Ring() for _ in range(workers)]
        self.output_rank = workers - 1
        self.kv_output_aggregator = object() if aggregated else None
        self.ec_output_aggregator = None
        self.futures_queue = deque()
        self.calls = []
        self.answered = [0] * workers
        self.waited = 0
        self._step = None

    def reply_rings(self):
        if self.kv_output_aggregator is not None:
            return self.response_mqs
        return [self.response_mqs[self.output_rank]]

    def _call(self, method, step, non_block):
        future = _Reply(self, method, step)
        self.calls.append(future)
        return future if non_block else future.result()

    def execute_model(self, scheduler_output, non_block=False):
        self._step = scheduler_output
        return self._call("execute_model", scheduler_output, non_block)

    def sample_tokens(self, grammar_output, non_block=False):
        return self._call("sample_tokens", self._step, non_block)

    def take_draft_token_ids(self):
        return None

    def answer(self, ranks=None):
        """Workers in ``ranks``, every worker by default, reply to every
        call they have not answered, in call order."""
        for rank in range(len(self.response_mqs)) if ranks is None else ranks:
            for call in self.calls[self.answered[rank] :]:
                if self.kv_output_aggregator is not None or rank == self.output_rank:
                    self.response_mqs[rank].replies.append(_worker_reply(rank, call))
            self.answered[rank] = len(self.calls)

    def sent(self):
        """The steps sent to the workers, in order."""
        return [call.step for call in self.calls if call.method == "execute_model"]


class _Scheduler:
    """Requests waiting for async KV loads that schedule() polls, as the
    Raiden connector does, and that the workers' echo releases. Steps given
    up front come first."""

    def __init__(self, loading=(), steps=()):
        self.loading = set(loading)
        self.loaded = deque()
        self.ready = deque()
        self.steps = deque(steps)
        self.job_ids = itertools.count()
        self.schedules = 0
        self.processed = []
        self.results = []

    def has_requests(self):
        return bool(self.loading or self.ready or self.steps)

    def schedule(self, throttle_prefills):
        self.schedules += 1
        if self.steps:
            return self.steps.popleft()
        finished = {next(self.job_ids): req for req in self.loaded}
        self.loaded.clear()
        meta = _meta(finished_load_jobs=finished)
        if self.ready:
            return _output(64, self.ready.popleft(), kv_connector_metadata=meta)
        return _output(0, kv_connector_metadata=meta)

    def get_grammar_bitmask(self, scheduler_output):
        return None

    def update_from_output(self, scheduler_output, model_output):
        assert model_output.step is scheduler_output
        self.processed.append(scheduler_output)
        self.results.append(model_output)
        for req in sorted(model_output.finished_recving):
            self.loading.discard(req)
            self.ready.append(req)
        return {0: scheduler_output}


def _config(pp=8, dp=1):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=pp, data_parallel_size=dp
        )
    )


class _Core:
    """The parts of vLLM's EngineCore the batch-queue loop uses."""

    is_ec_consumer = True
    is_pooling_model = False
    check_for_draft_tokens = False
    async_scheduling = False

    def __init__(self, executor, scheduler, size=4):
        self.model_executor = executor
        self.scheduler = scheduler
        self.batch_queue = deque(maxlen=size)
        self.batch_queue_size = size
        self.vllm_config = _config()

    @contextlib.contextmanager
    def capture_iteration_details(self, scheduler_output):
        yield None

    @contextlib.contextmanager
    def log_error_detail(self, scheduler_output):
        yield

    def _should_throttle_prefills(self):
        return False

    def _process_aborts_queue(self):
        pass

    def _attach_iteration_details(self, outputs, iteration_details):
        pass


def _engine(loading=(), steps=(), size=4, **executor_kwargs):
    executor = _Executor(**executor_kwargs)
    scheduler = _Scheduler(loading, steps)
    core = _Core(executor, scheduler, size)
    return core, executor, scheduler, early.EarlyLoadCompletionStep(core)


def test_no_empty_step_is_queued_while_requests_only_wait_for_loads():
    core, executor, scheduler, step = _engine(
        loading={"a", "b"}, steps=[_output(64, "c")]
    )
    assert step() == (None, True)
    for _ in range(20):
        assert step() == (None, False)
    assert [call.method for call in executor.calls] == [
        "execute_model",
        "sample_tokens",
    ]
    assert len(core.batch_queue) == 1
    # schedule(), and with it the connector's poll, ran on every iteration
    assert scheduler.schedules == 21
    assert executor.waited == 0


def test_vllms_loop_fills_the_queue_with_empty_steps_and_waits():
    from vllm.v1.engine.core import EngineCore

    core, executor, scheduler, _ = _engine(loading={"a"}, steps=[_output(64, "c")])
    for _ in range(core.batch_queue_size - 1):
        EngineCore.step_with_batch_queue(core)
    with pytest.raises(TimeoutError):
        EngineCore.step_with_batch_queue(core)
    sent = executor.sent()
    assert [s.total_num_scheduled_tokens for s in sent] == [64, 0, 0, 0]
    assert executor.waited > 0
    assert scheduler.schedules == core.batch_queue_size


def test_a_load_finished_behind_a_step_in_flight_is_sent_on_the_next_iteration():
    core, executor, scheduler, step = _engine(loading={"a"}, steps=[_output(64, "c")])
    step()
    step()
    step()
    scheduler.loaded.append("a")
    assert step() == (None, False)
    in_flight, echo = executor.sent()
    assert echo.total_num_scheduled_tokens == 0
    assert set(echo.kv_connector_metadata.finished_load_jobs.values()) == {"a"}
    assert len(core.batch_queue) == 2
    assert executor.waited == 0
    # Every worker finishes the step in flight and echoes the load; the
    # engine reads both, in the order it sent them, and then runs a.
    executor.answer()
    assert step() == ({0: in_flight}, False)
    assert scheduler.ready == deque()
    assert step() == ({0: echo}, False)
    assert scheduler.ready == deque(["a"])
    assert step() == (None, True)
    assert executor.sent()[-1].num_scheduled_tokens == {"a": 64}
    assert scheduler.processed == [in_flight, echo]
    assert executor.waited == 0


def test_the_echo_is_read_only_once_every_worker_has_sent_it():
    core, executor, scheduler, step = _engine(loading={"a"})
    scheduler.loaded.append("a")
    step()
    (echo,) = executor.sent()
    executor.answer(ranks=[0])
    for _ in range(5):
        assert step() == (None, False)
    assert scheduler.loading == {"a"} and not scheduler.ready
    assert executor.sent() == [echo]
    executor.answer(ranks=[1])
    assert step() == ({0: echo}, False)
    assert step() == (None, True)
    assert executor.sent()[-1].num_scheduled_tokens == {"a": 64}
    assert executor.waited == 0


def test_mtp_results_and_echoes_are_read_in_the_order_they_were_sent():
    steps = [
        _output(64, "c"),
        _output(0, kv_connector_metadata=_meta(finished_load_jobs={0: "a"})),
        _output(64, "d"),
        _output(0, kv_connector_metadata=_meta(finished_load_jobs={1: "b"})),
    ]
    core, executor, scheduler, step = _engine(loading={"a", "b"}, steps=steps, size=8)
    for _ in steps:
        step()
    assert executor.sent() == steps
    executor.answer()
    while len(scheduler.processed) < len(steps):
        step()
    assert scheduler.processed == steps
    assert [result.drafts for result in scheduler.results] == [
        {"c": [1]},
        None,
        {"d": [1]},
        None,
    ]
    assert [result.finished_recving for result in scheduler.results] == [
        set(),
        {"a"},
        set(),
        {"b"},
    ]
    # a ran as soon as its echo was read, b's echo was read last
    assert [s.num_scheduled_tokens for s in executor.sent()[len(steps) :]] == [
        {"a": 64}
    ]
    assert list(scheduler.ready) == ["b"]
    assert executor.waited == 0


_RAIDEN_WORK = {
    "load_jobs": {1: object()},
    "store_jobs": {2: object()},
    "jobs_to_flush": {3},
    "fence_job_ids": {4},
    "finished_store_job_ids": [5],
    "finished_load_jobs": {6: "a"},
    "failed_load_device_block_ids": [7],
}


def test_every_raiden_metadata_field_is_covered():
    fields = dataclasses.fields(RaidenOffloadingConnectorMetadata)
    assert {field.name for field in fields} == set(_RAIDEN_WORK)


@pytest.mark.parametrize("name", sorted(_RAIDEN_WORK))
def test_a_step_with_raiden_work_is_always_sent(name):
    carrying = _output(0, kv_connector_metadata=_meta(**{name: _RAIDEN_WORK[name]}))
    core, executor, scheduler, step = _engine(
        loading={"b"}, steps=[_output(64, "c"), carrying]
    )
    step()
    step()
    assert executor.sent()[-1] is carrying
    assert len(core.batch_queue) == 2


def _cached(req_id):
    cached = CachedRequestData.make_empty()
    cached.req_ids = [req_id]
    return cached


@pytest.mark.parametrize(
    "fields",
    [
        {"finished_req_ids": {"x"}},
        {"preempted_req_ids": {"x"}},
        {"scheduled_cached_reqs": _cached("x")},
        {"kv_cache_block_copies": [object()]},
        {"new_block_ids_to_zero": [3]},
        {"free_encoder_mm_hashes": ["h"]},
        {"kv_connector_metadata": object()},
    ],
    ids=lambda fields: next(iter(fields)),
)
def test_a_step_that_changes_worker_state_holds_something(fields):
    assert not early._holds_nothing(_output(0, **fields))


def test_the_per_step_draft_and_connector_settings_hold_nothing():
    assert early._holds_nothing(_output(0))
    assert early._holds_nothing(_output(0, kv_connector_metadata=None))
    assert not early._holds_nothing(_output(64, "c"))


def test_with_no_step_in_flight_an_empty_step_is_sent():
    core, executor, scheduler, step = _engine(loading={"a"})
    assert step() == (None, False)
    (sent,) = executor.sent()
    assert sent.total_num_scheduled_tokens == 0
    assert len(core.batch_queue) == 1


def test_without_a_connector_only_the_output_rank_is_read():
    core, executor, scheduler, step = _engine(
        loading={"a"},
        steps=[_output(64, "c", kv_connector_metadata=None)],
        aggregated=False,
    )
    assert step.rings == [executor.response_mqs[-1]]
    step()
    executor.answer()
    assert step() == ({0: executor.sent()[0]}, False)
    assert executor.waited == 0


def test_a_late_step_is_read_past_vllms_timeout(monkeypatch):
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(early, "time", SimpleNamespace(monotonic=lambda: clock.now))
    core, executor, scheduler, step = _engine(loading={"a"}, steps=[_output(64, "c")])
    step.timeout = 10
    step()
    assert step() == (None, False)
    clock.now = 109.0
    assert step() == (None, False)
    clock.now = 111.0
    with pytest.raises(TimeoutError):
        step()
    assert executor.waited > 0


def test_matches_vllms_loop_when_no_step_is_dropped():
    from vllm.v1.engine.core import EngineCore

    steps = [
        _output(64, "c"),
        _output(64, "d"),
        _output(0, finished_req_ids={"c"}),
        _output(64, "e", pending_structured_output_tokens=True),
        _output(0, kv_connector_metadata=_meta(finished_store_job_ids=[7])),
        _output(64, "f"),
        _output(0, finished_req_ids={"d", "e", "f"}),
    ]

    def run(loop, core, executor):
        returned = []
        while core.scheduler.has_requests() or core.batch_queue:
            executor.answer()
            returned.append(loop())
        return returned

    ours = _engine(steps=steps)
    theirs = _engine(steps=steps)
    ours_returned = run(ours[3], ours[0], ours[1])
    theirs_returned = run(
        lambda: EngineCore.step_with_batch_queue(theirs[0]), theirs[0], theirs[1]
    )
    assert ours_returned == theirs_returned
    assert [(c.method, c.step) for c in ours[1].calls] == [
        (c.method, c.step) for c in theirs[1].calls
    ]
    assert ours[2].processed == theirs[2].processed == steps


class _Buffer:
    def __init__(self, metadata):
        self.metadata = metadata

    @contextlib.contextmanager
    def get_metadata(self, current_idx):
        yield self.metadata[current_idx]


@pytest.mark.parametrize(
    "flags, reader, waiting",
    [
        ([1, 0, 0], 0, True),
        ([1, 1, 0], 0, False),
        ([1, 1, 0], 1, True),
        ([0, 0, 0], 0, False),
    ],
)
def test_a_reply_in_shared_memory_waits_once_written_and_unread(flags, reader, waiting):
    ring = SimpleNamespace(
        _is_remote_reader=False,
        current_idx=3,
        local_reader_rank=reader,
        buffer=_Buffer({3: bytearray(flags)}),
    )
    assert early._reply_waiting(ring) is waiting


class _HoldScheduler:
    """vLLM's Scheduler as far as the send-hold log uses it: a finished
    request whose blocks are delay-freed stays in requests until its
    finished_sending (or, for a load in flight, finished_recving) frees it."""

    def __init__(self, connector=None):
        self.connector = connector
        self.ec_connector = None
        self.requests = {}
        self.deferred_frees = []

    def _free_request(self, request, delay_free_blocks=False):
        if not delay_free_blocks:
            self.requests.pop(request.request_id, None)
        return None, None

    def _update_from_kv_xfer_finished(self, kv_connector_output):
        for req_id in kv_connector_output.finished_sending or ():
            self.requests.pop(req_id)
        for req_id in kv_connector_output.finished_recving or ():
            self.requests.pop(req_id, None)


class _FakeEngineCore:
    def __init__(self, pp=8, connector=None):
        self.vllm_config = _config(pp)
        self.scheduler = _HoldScheduler(connector)
        self.model_executor = _Executor()
        self.batch_queue = deque()
        self.batch_queue_size = 12
        self.async_scheduling = False
        self.step_fn = "vllm"


@pytest.fixture
def engine_core_cls(monkeypatch):
    from vllm.v1.engine import core as engine_core

    class FakeEngineCore(_FakeEngineCore):
        pass

    monkeypatch.setattr(engine_core, "EngineCore", FakeEngineCore)
    return FakeEngineCore


def test_the_flag_off_leaves_the_engine_core_alone(monkeypatch, engine_core_cls):
    monkeypatch.delenv("TPU_PP_EARLY_LOAD_COMPLETION", raising=False)
    monkeypatch.delenv("TPU_STAGE_TIMING_LOG_INTERVAL", raising=False)
    init = engine_core_cls.__init__
    early.patch_engine_core_for_early_load_completion(_config(8))
    assert engine_core_cls.__init__ is init
    assert engine_core_cls().step_fn == "vllm"


def test_the_flag_on_installs_the_loop_once(monkeypatch, engine_core_cls):
    monkeypatch.setenv("TPU_PP_EARLY_LOAD_COMPLETION", "1")
    early.patch_engine_core_for_early_load_completion(_config(1))
    assert not hasattr(engine_core_cls, "_tpu_pp_early_load_patch")
    early.patch_engine_core_for_early_load_completion(_config(8))
    core = engine_core_cls()
    assert isinstance(core.step_fn, early.EarlyLoadCompletionStep)
    assert engine_core_cls(pp=1).step_fn == "vllm"
    init = engine_core_cls.__init__
    early.patch_engine_core_for_early_load_completion(_config(8))
    assert engine_core_cls.__init__ is init


def test_the_loop_composes_with_the_mtp_prefill_kv_patch(monkeypatch):
    """Both wrap the engine core's __init__: the MTP patch turns the draft
    check off, the loop replaces the step function."""
    from vllm.v1.engine import core as engine_core

    from vllm_torchtpu.platforms import pp_validation

    config = _config(8)
    config.speculative_config = SimpleNamespace(method="mtp")

    class FakeEngineCore(_FakeEngineCore):
        def __init__(self):
            super().__init__()
            self.vllm_config = config
            self.check_for_draft_tokens = True

    monkeypatch.setattr(engine_core, "EngineCore", FakeEngineCore)
    monkeypatch.setenv("TPU_PP_EARLY_LOAD_COMPLETION", "1")
    # As tests/platforms/test_pp_mtp_engine_core.py sets it: undoing that
    # setattr leaves the module attribute behind, which an env var would
    # not override.
    monkeypatch.setattr(envs, "TPU_PP_MTP_PREFILL_KV", True)
    pp_validation.patch_engine_core_for_pp_mtp_prefill_kv(config)
    early.patch_engine_core_for_early_load_completion(config)
    core = FakeEngineCore()
    assert core.check_for_draft_tokens is False
    assert isinstance(core.step_fn, early.EarlyLoadCompletionStep)


def test_the_lockstep_handoff_keeps_vllms_loop(monkeypatch):
    monkeypatch.setenv("TPU_PP_HANDOFF", "wave")
    blocker = early._blocker(_FakeEngineCore())
    assert blocker is not None and "lockstep" in blocker


def test_the_raiden_connector_lets_the_loop_run():
    assert TPURaidenOffloadingConnector.pp_empty_steps_droppable is True
    raiden = object.__new__(TPURaidenOffloadingConnector)
    assert early._blocker(_FakeEngineCore(connector=raiden)) is None


@pytest.mark.parametrize(
    "change, reason",
    [
        (lambda core: setattr(core, "vllm_config", _config(1)), "no pipeline"),
        (lambda core: setattr(core, "async_scheduling", True), "async"),
        (lambda core: setattr(core, "batch_queue", None), "no batch queue"),
        (lambda core: setattr(core, "vllm_config", _config(8, dp=2)), "data"),
        (lambda core: setattr(core.scheduler, "ec_connector", object()), "encoder"),
        (lambda core: setattr(core.scheduler, "connector", object()), "object"),
        (lambda core: setattr(core, "model_executor", object()), "executor"),
    ],
)
def test_other_setups_keep_vllms_loop(change, reason):
    core = _FakeEngineCore()
    assert early._blocker(core) is None
    change(core)
    blocker = early._blocker(core)
    assert blocker is not None and reason in blocker


# P/D producer: TPUMultiConnector over the Raiden transfer connector and the
# Raiden offloading connector.

_TRANSFER_WORK = {
    "reqs_to_send": {"x": SendMeta(uuid=1, local_block_ids=[1], expiration_time=0.0)},
    "reqs_to_load": {
        "x": LoadMeta(
            uuid=1,
            local_block_ids=[1],
            remote_block_ids=[1],
            remote_host="h",
            remote_port=1,
        )
    },
    "reqs_to_release": {"x": 1},
}


def _multi_meta(transfer=None, offload=None, extra_async_saves=None):
    return MultiKVConnectorMetadata(
        metadata=(transfer or TPUConnectorMetadata(), offload or _meta()),
        extra_async_saves=extra_async_saves,
    )


_MULTI_WORK = {
    **{
        f"transfer.{name}": _multi_meta(transfer=TPUConnectorMetadata(**{name: work}))
        for name, work in _TRANSFER_WORK.items()
    },
    **{
        f"offload.{name}": _multi_meta(offload=_meta(**{name: work}))
        for name, work in _RAIDEN_WORK.items()
    },
    "extra_async_saves": _multi_meta(extra_async_saves={"x": 1}),
}


def test_every_transfer_and_multi_metadata_field_is_covered():
    fields = dataclasses.fields(TPUConnectorMetadata)
    assert {field.name for field in fields} == set(_TRANSFER_WORK)
    fields = dataclasses.fields(MultiKVConnectorMetadata)
    assert {field.name for field in fields} == {"metadata", "extra_async_saves"}


@pytest.mark.parametrize("name", sorted(_MULTI_WORK))
def test_a_step_with_work_for_any_child_is_always_sent(name):
    carrying = _output(0, kv_connector_metadata=_MULTI_WORK[name])
    core, executor, scheduler, step = _engine(
        loading={"b"}, steps=[_output(64, "c"), carrying]
    )
    step()
    step()
    assert executor.sent()[-1] is carrying
    assert len(core.batch_queue) == 2


def test_a_step_with_nothing_for_any_child_is_dropped():
    empty = _output(0, kv_connector_metadata=_multi_meta())
    assert early._holds_nothing(empty)
    unknown = MultiKVConnectorMetadata(metadata=(TPUConnectorMetadata(), object()))
    assert not early._holds_nothing(_output(0, kv_connector_metadata=unknown))
    core, executor, scheduler, step = _engine(
        loading={"b"}, steps=[_output(64, "c"), empty]
    )
    step()
    assert step() == (None, False)
    assert len(executor.sent()) == 1
    assert len(core.batch_queue) == 1


def _transfer(monkeypatch, raiden=True, stage3=True, producer=True):
    """A Raiden transfer connector on the scheduler, as configured."""
    from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
        TPURaidenConnector,
    )

    transport = "raiden" if stage3 else "zmq"
    monkeypatch.setenv("TPU_KV_RESHARD_TRANSPORT", transport)
    # A test that monkeypatch.setattr()s this env on the envs module restores
    # it into the module __dict__ on undo, which pins it for the rest of the
    # session and hides setenv; set the attribute too.
    monkeypatch.setattr(envs, "TPU_KV_RESHARD_TRANSPORT", transport, raising=False)
    connector = object.__new__(TPURaidenConnector)
    connector.use_raiden = raiden
    connector._kv_transfer_config = SimpleNamespace(is_kv_producer=producer)
    return connector


def _multi(*children):
    multi = object.__new__(TPUMultiConnector)
    multi._connectors = list(children)
    return multi


@pytest.mark.parametrize(
    "raiden, stage3, producer, droppable",
    [
        (True, True, True, True),
        (True, True, False, False),
        (True, False, True, False),
        (False, True, True, False),
    ],
)
def test_only_a_raiden_stage3_producer_lets_empty_steps_drop(
    monkeypatch, raiden, stage3, producer, droppable
):
    connector = _transfer(monkeypatch, raiden, stage3, producer)
    assert connector.pp_empty_steps_droppable is droppable


def test_a_multi_connector_lets_empty_steps_drop_only_if_every_child_does(
    monkeypatch,
):
    offload = object.__new__(TPURaidenOffloadingConnector)
    producer = _transfer(monkeypatch)
    consumer = _transfer(monkeypatch, producer=False)
    assert _multi(producer, offload).pp_empty_steps_droppable
    assert _multi(producer).pp_empty_steps_droppable
    assert not _multi(consumer, offload).pp_empty_steps_droppable
    assert not _multi(producer, object()).pp_empty_steps_droppable
    assert not _multi().pp_empty_steps_droppable


def test_the_loop_runs_on_a_producer_multi_connector_not_a_consumer(monkeypatch):
    offload = object.__new__(TPURaidenOffloadingConnector)
    producer = _multi(_transfer(monkeypatch), offload)
    assert early._blocker(_FakeEngineCore(connector=producer)) is None
    consumer = _multi(_transfer(monkeypatch, producer=False), offload)
    blocker = early._blocker(_FakeEngineCore(connector=consumer))
    assert blocker is not None and "TPUMultiConnector" in blocker


def test_send_holds_are_logged_once_per_interval(monkeypatch):
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(early, "time", SimpleNamespace(monotonic=lambda: clock.now))
    log = MagicMock()
    monkeypatch.setattr(early, "logger", log)
    scheduler = _HoldScheduler(connector=object())
    early._SendHoldLog(scheduler, 1.0)
    for req_id in ("a", "b", "c"):
        scheduler.requests[req_id] = SimpleNamespace(request_id=req_id)
        scheduler._free_request(scheduler.requests[req_id], delay_free_blocks=True)
    scheduler.requests["d"] = SimpleNamespace(request_id="d")
    scheduler._free_request(scheduler.requests["d"])
    clock.now = 0.3
    finished = SimpleNamespace(finished_sending={"a"}, finished_recving={"c"})
    scheduler._update_from_kv_xfer_finished(finished)
    assert set(scheduler.requests) == {"b"}
    log.info.assert_not_called()
    clock.now = 1.2
    nothing = SimpleNamespace(finished_sending=None, finished_recving=None)
    scheduler._update_from_kv_xfer_finished(nothing)
    (call,) = log.info.call_args_list
    held, freed, interval, mean_ms, max_ms, deferred = call.args[1:]
    assert (held, freed, interval, deferred) == (1, 1, 1.0, 0)
    assert mean_ms == pytest.approx(300.0)
    assert max_ms == pytest.approx(300.0)


def test_the_send_hold_log_runs_without_the_flag(monkeypatch, engine_core_cls):
    monkeypatch.delenv("TPU_PP_EARLY_LOAD_COMPLETION", raising=False)
    monkeypatch.setenv("TPU_STAGE_TIMING_LOG_INTERVAL", "0.5")
    early.patch_engine_core_for_early_load_completion(_config(8))
    core = engine_core_cls(connector=object())
    assert core.step_fn == "vllm"
    assert "_free_request" in vars(core.scheduler)
    assert "_free_request" not in vars(engine_core_cls().scheduler)


class _WaitHook:
    """An engine-wait hook that answers the workers on its ``answer_on``-th
    call, and otherwise asks to run again at once (or never, with
    ``done``)."""

    def __init__(self, executor, answer_on, done=False):
        self.executor = executor
        self.answer_on = answer_on
        self.done = done
        self.calls = 0

    def __call__(self):
        self.calls += 1
        if self.calls == self.answer_on:
            self.executor.answer()
        return None if self.done else time.monotonic()


@pytest.fixture
def wait_hooks(monkeypatch):
    monkeypatch.setattr(early, "_wait_hooks", [])


def test_wait_hooks_run_until_the_oldest_steps_result_has_arrived(wait_hooks):
    core, executor, scheduler, step = _engine(
        steps=[_output(64, "a"), _output(64, "b")], size=2
    )
    hook = _WaitHook(executor, answer_on=3)
    early.add_wait_hook(hook.__call__)
    assert step() == (None, True)
    # The queue is full: the engine runs the hook while it waits, and reads
    # the result once every worker has replied.
    assert step() == ({0: scheduler.processed[0]}, True)
    assert hook.calls == 3
    assert executor.waited == 0


def test_a_hook_with_nothing_to_do_leaves_the_wait_to_vllm(wait_hooks):
    core, executor, scheduler, step = _engine(
        steps=[_output(64, "a"), _output(64, "b")], size=2
    )
    hook = _WaitHook(executor, answer_on=0, done=True)
    early.add_wait_hook(hook.__call__)
    step()
    with pytest.raises(TimeoutError):
        step()
    assert hook.calls == 1
    assert executor.waited > 0
