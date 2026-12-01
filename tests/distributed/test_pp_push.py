# SPDX-License-Identifier: Apache-2.0
from concurrent.futures import Future
from types import SimpleNamespace

import pytest

from vllm_torchtpu.distributed import pp_push


@pytest.fixture(autouse=True)
def fresh_ring_minimum(monkeypatch):
    monkeypatch.setattr(pp_push, "_ring_chunks_needed", 0)


@pytest.fixture
def queue(monkeypatch):
    """A stand-in for vLLM's MessageQueue, unpatched for each test."""
    from vllm.distributed.device_communicators import shm_broadcast

    class _Queue:
        def __init__(self, n_reader, n_local_reader, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setattr(shm_broadcast, "MessageQueue", _Queue)
    return _Queue


class _Executor:
    def __init__(self):
        self.output_rank = 7
        self.calls = []

    def collective_rpc(self, method, **kwargs):
        self.calls.append((method, kwargs))


def _done(value):
    f = Future()
    f.set_result(value)
    return f


def _futures(executor, wave, count):
    """Steps 1..count dispatched back to back."""
    futures = []
    for _ in range(count):
        step = wave.dispatched()
        futures.append(
            pp_push._PushFuture(_done(step), executor, wave, step, wave.real_steps)
        )
    return futures


def test_pushes_exactly_the_missing_later_steps():
    executor = _Executor()
    wave = pp_push._WaveState(stages=8)
    futures = _futures(executor, wave, 9)
    # step 1 with 8 later in flight: nothing to do
    assert futures[0].result() == 1
    assert executor.calls == []
    # step 5 with 4 later in flight needs 6: two pushes, replies not awaited
    assert futures[4].result() == 5
    assert (
        executor.calls == [("pp_push", {"non_block": True, "unique_reply_rank": 7})] * 2
    )
    assert wave.steps == 11 and wave.pushes == 2
    # the pushes count as later steps: step 6 now has 5 later, one push
    assert futures[5].result() == 6
    assert len(executor.calls) == 3
    assert wave.steps == 12
    # step 9 is the newest step the scheduler produced: nothing else is in
    # flight, so the wave settles instead of pushing
    assert futures[8].result() == 9
    assert [c[0] for c in executor.calls] == ["pp_push"] * 3 + ["pp_settle"]
    assert wave.open is False and wave.settles == 1
    # waiting again on an older step sends nothing more
    assert futures[7].result() == 8
    assert len(executor.calls) == 4


def test_settles_when_the_awaited_step_is_the_newest():
    executor = _Executor()
    wave = pp_push._WaveState(stages=4)
    first, second = _futures(executor, wave, 2)
    # step 1 with step 2 behind it: one push
    assert first.result() == 1
    assert [c[0] for c in executor.calls] == ["pp_push"]
    assert wave.open
    # step 2 is the newest: the settle carries it, no push
    assert second.result() == 2
    assert [c[0] for c in executor.calls] == ["pp_push", "pp_settle"]
    assert not wave.open
    # the next step opens a new burst; alone, it settles too
    (third,) = _futures(executor, wave, 1)
    assert wave.open
    assert third.result() == 4
    assert [c[0] for c in executor.calls] == ["pp_push", "pp_settle", "pp_settle"]


def test_two_stages_settle_without_pushes():
    executor = _Executor()
    wave = pp_push._WaveState(stages=2)
    assert _futures(executor, wave, 1)[0].result() == 1
    assert [c[0] for c in executor.calls] == ["pp_settle"]
    assert not wave.open


def test_the_future_forwards_to_the_executors_future():
    executor = _Executor()
    wave = pp_push._WaveState(stages=2)
    inner = Future()
    future = pp_push._PushFuture(inner, executor, wave, 1, 1)
    seen = []
    future.add_done_callback(seen.append)
    assert not future.done() and not future.running()
    inner.set_result("out")
    assert future.done() and seen == [future]
    assert future.result() == "out"
    assert future.exception(timeout=0) is None

    failed = Future()
    future = pp_push._PushFuture(failed, executor, wave, 1, 1)
    failed.set_exception(RuntimeError("boom"))
    assert isinstance(future.exception(), RuntimeError)
    with pytest.raises(RuntimeError, match="boom"):
        future.result()

    pending = Future()
    future = pp_push._PushFuture(pending, executor, wave, 1, 1)
    assert future.cancel() and future.cancelled() and pending.cancelled()


def test_waiting_for_the_exception_settles_too():
    executor = _Executor()
    wave = pp_push._WaveState(stages=8)
    step = wave.dispatched()
    assert (
        pp_push._PushFuture(_done(1), executor, wave, step, wave.real_steps).exception()
        is None
    )
    assert [c[0] for c in executor.calls] == ["pp_settle"]


def test_lazy_waits_settle_and_never_push():
    executor = _Executor()
    wave = pp_push._WaveState(stages=8)
    wave.lazy = True
    step = wave.dispatched()
    wave.dispatched()
    pending = Future()
    future = pp_push._PushFuture(pending, executor, wave, step, 1)
    # a finished step is read without sending anything
    assert pp_push._PushFuture(_done(1), executor, wave, step, 1).result() == 1
    assert executor.calls == [] and wave.open
    # waiting for an unfinished one settles, although a later step exists
    pending.set_running_or_notify_cancel()
    with pytest.raises(TimeoutError):
        future.result(timeout=0)
    assert [c[0] for c in executor.calls] == ["pp_settle"]
    assert wave.pushes == 0 and not wave.open


def test_push_and_settle_count_the_burst():
    executor = _Executor()
    wave = pp_push._WaveState(stages=4)
    # nothing dispatched: nothing to settle
    assert wave.settle(executor) is None and executor.calls == []
    wave.dispatched()
    step, _ = wave.push(executor)
    assert step == 2 and wave.steps == 2 and wave.pushes == 1
    # a push is not a step the scheduler produced
    assert wave.last_step == 1 and wave.real_steps == 1
    wave.settle(executor)
    assert not wave.open and wave.settles == 1
    reply = {"non_block": True, "unique_reply_rank": 7}
    assert executor.calls == [("pp_push", reply), ("pp_settle", reply)]
    # a push alone opens a burst
    wave.push(executor)
    assert wave.open


def test_rpc_ring_holds_the_pipeline_lookahead():
    assert pp_push.rpc_ring_chunks(8) == 40
    assert pp_push.rpc_ring_chunks(2) == 16


def test_widening_applies_to_every_ring(queue):
    pp_push._widen_rpc_ring(8)
    assert queue(8, 8, max_chunk_bytes=1).kwargs["max_chunks"] == 40
    assert queue(8, 8, max_chunks=64).kwargs["max_chunks"] == 64
    assert queue(1, 1).kwargs["max_chunks"] == 40


def test_a_deeper_pipeline_widens_the_rings_a_shallower_one_keeps_them(queue):
    pp_push._widen_rpc_ring(2)
    assert queue(1, 1).kwargs["max_chunks"] == 16
    pp_push._widen_rpc_ring(4)
    assert queue(1, 1).kwargs["max_chunks"] == 24
    pp_push._widen_rpc_ring(2)
    assert queue(1, 1).kwargs["max_chunks"] == 24


def _config(pp):
    return SimpleNamespace(parallel_config=SimpleNamespace(pipeline_parallel_size=pp))


def test_worker_side_widening_follows_the_pipeline_size(queue):
    pp_push.widen_message_rings(_config(1))
    assert "max_chunks" not in queue(1, 1).kwargs
    pp_push.widen_message_rings(_config(4))
    assert queue(1, 1).kwargs["max_chunks"] == 24


def test_patch_is_skipped_without_a_pipeline():
    pp_push.patch_executor_for_pp_wave(None)
    pp_push.patch_executor_for_pp_wave(_config(1))


def _install_on_fake_executor(monkeypatch, stages):
    from vllm.v1.executor import multiproc_executor

    class _FakeExecutor:
        def __init__(self, stages=stages):
            self.vllm_config = _config(stages)
            self.output_rank = stages - 1
            self.calls = []

        def execute_model(self, scheduler_output, non_block=False):
            future = _done(("forward", scheduler_output.step))
            return future if non_block else future.result()

        def sample_tokens(self, grammar_output, non_block=False):
            future = _done(("sample", grammar_output))
            return future if non_block else future.result()

        def collective_rpc(self, method, **kwargs):
            self.calls.append((method, kwargs))

    monkeypatch.setattr(multiproc_executor, "MultiprocExecutor", _FakeExecutor)
    pp_push.patch_executor_for_pp_wave(_config(stages))
    return _FakeExecutor()


def _step(tokens, step):
    return SimpleNamespace(total_num_scheduled_tokens=tokens, step=step)


def test_forward_futures_push_like_sampling_futures(monkeypatch, queue):
    # A pooling model waits on execute_model's future, never on sampling.
    executor = _install_on_fake_executor(monkeypatch, stages=4)
    futures = [
        executor.execute_model(_step(16, i), non_block=True) for i in range(1, 4)
    ]
    assert all(isinstance(f, pp_push._PushFuture) for f in futures)
    # step 1 with 2 later in flight: the wave carries it, no push
    assert futures[0].result() == ("forward", 1)
    assert executor.calls == []
    # step 2 with 1 later in flight: one push
    assert futures[1].result() == ("forward", 2)
    assert [c[0] for c in executor.calls] == ["pp_push"]
    # step 3 is the newest: the settle carries it
    assert futures[2].result() == ("forward", 3)
    assert [c[0] for c in executor.calls] == ["pp_push", "pp_settle"]


def test_sampling_waits_for_its_own_step(monkeypatch, queue):
    executor = _install_on_fake_executor(monkeypatch, stages=4)
    executor.execute_model(_step(16, 1), non_block=True)
    sample = executor.sample_tokens("grammar", non_block=True)
    assert sample.result() == ("sample", "grammar")
    # the sampling belongs to the lone step, which settles
    assert [c[0] for c in executor.calls] == ["pp_settle"]


def test_blocking_forward_call_returns_the_output(monkeypatch, queue):
    executor = _install_on_fake_executor(monkeypatch, stages=4)
    assert executor.execute_model(_step(16, 1)) == ("forward", 1)
    assert [c[0] for c in executor.calls] == ["pp_settle"]


def test_empty_steps_do_not_join_the_wave(monkeypatch, queue):
    executor = _install_on_fake_executor(monkeypatch, stages=4)
    future = executor.execute_model(_step(0, 1), non_block=True)
    assert not isinstance(future, pp_push._PushFuture)
    assert future.result() == ("forward", 1)
    assert executor.calls == []
    assert executor._tpu_wave_state.steps == 0


def test_each_executor_pushes_for_its_own_pipeline_size(monkeypatch, queue):
    two = _install_on_fake_executor(monkeypatch, stages=2)
    four = type(two)(stages=4)
    pp_push.patch_executor_for_pp_wave(four.vllm_config)
    # two stages: launches pair directly without pushes, but the burst still settles
    assert two.execute_model(_step(16, 1)) == ("forward", 1)
    assert [c[0] for c in two.calls] == ["pp_settle"]
    # four stages: the same lone step settles as well
    assert four.execute_model(_step(16, 1)) == ("forward", 1)
    assert [c[0] for c in four.calls] == ["pp_settle"]
    assert queue(1, 1).kwargs["max_chunks"] == 24


def test_pipeline_executor_never_asks_the_workers_for_draft_tokens(monkeypatch, queue):
    executor = _install_on_fake_executor(monkeypatch, stages=4)
    assert executor.take_draft_token_ids() is None
    assert executor.calls == []


# The ring hand-off (TPU_PP_HANDOFF=ring): no pushes or settles, half the
# stages again in flight, rings widened for them.


@pytest.fixture
def ring(monkeypatch):
    from vllm.config import VllmConfig

    monkeypatch.setenv("TPU_PP_HANDOFF", "ring")
    monkeypatch.delenv("TPU_PP_RING_DEPTH", raising=False)
    # The ring raises vLLM's steps in flight once per process: each test
    # starts from vLLM's property, unmarked, and both come back afterwards.
    monkeypatch.setattr(
        VllmConfig, "max_concurrent_batches", VllmConfig.max_concurrent_batches
    )
    monkeypatch.setattr(VllmConfig, "_tpu_pp_extra_steps", None, raising=False)
    monkeypatch.delattr(VllmConfig, "_tpu_pp_extra_steps")


def test_the_hand_off_flags_parse(monkeypatch):
    from vllm_torchtpu import envs

    monkeypatch.delenv("TPU_PP_HANDOFF", raising=False)
    monkeypatch.delenv("TPU_PP_RING_DEPTH", raising=False)
    assert envs.TPU_PP_HANDOFF == "wave" and not pp_push.ring_handoff()
    assert envs.TPU_PP_RING_DEPTH == 2
    monkeypatch.setenv("TPU_PP_HANDOFF", "ring")
    monkeypatch.setenv("TPU_PP_RING_DEPTH", "3")
    assert pp_push.ring_handoff() and envs.TPU_PP_RING_DEPTH == 3
    monkeypatch.setenv("TPU_PP_HANDOFF", "wave")
    assert not pp_push.ring_handoff()
    for value in ("Ring", "p2p"):
        monkeypatch.setenv("TPU_PP_HANDOFF", value)
        with pytest.raises(ValueError, match="TPU_PP_HANDOFF"):
            pp_push.ring_handoff()
    monkeypatch.setenv("TPU_PP_RING_DEPTH", "two")
    with pytest.raises(ValueError, match="TPU_PP_RING_DEPTH"):
        _ = envs.TPU_PP_RING_DEPTH


def test_the_ring_keeps_half_the_stages_again_in_flight():
    assert [pp_push.ring_extra_steps(stages) for stages in (2, 4, 8)] == [1, 2, 4]


def test_the_rings_hold_the_extra_steps(monkeypatch, ring, queue):
    assert pp_push.rpc_ring_chunks(8, 4) == 4 * 12 + 8
    _bare_executor_cls(monkeypatch)
    pp_push.patch_executor_for_pp_handoff(_config(8))
    assert queue(1, 1).kwargs["max_chunks"] == pp_push.rpc_ring_chunks(8, 4)


def test_the_ring_widens_the_worker_rings_for_its_steps(monkeypatch, ring, queue):
    from vllm.config import VllmConfig

    pp_push.widen_message_rings(_config(4))
    assert queue(1, 1).kwargs["max_chunks"] == pp_push.rpc_ring_chunks(
        4, pp_push.ring_extra_steps(4)
    )
    # the worker's config counts the extra steps as the engine's does
    steps = VllmConfig.max_concurrent_batches.fget
    assert steps(_engine_config(4, async_scheduling=False)) == 4 + 2
    # the depth caps a stage's send queue, not the engine's steps in flight
    monkeypatch.setenv("TPU_PP_RING_DEPTH", "4")
    pp_push.widen_message_rings(_config(8))
    assert queue(1, 1).kwargs["max_chunks"] == pp_push.rpc_ring_chunks(
        8, pp_push.ring_extra_steps(8)
    )
    # the wave keeps vLLM's steps in flight
    monkeypatch.setattr(pp_push, "_ring_chunks_needed", 0)
    monkeypatch.setenv("TPU_PP_HANDOFF", "wave")
    pp_push.widen_message_rings(_config(8))
    assert queue(1, 1).kwargs["max_chunks"] == pp_push.rpc_ring_chunks(8)


def _engine_config(pp, async_scheduling):
    """A VllmConfig stand-in carrying what vLLM's max_concurrent_batches
    reads."""
    return SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=pp),
        scheduler_config=SimpleNamespace(async_scheduling=async_scheduling),
        use_v2_model_runner=False,
    )


def test_the_ring_keeps_extra_steps_in_flight(monkeypatch, ring, queue):
    from vllm.config import VllmConfig

    vllm_steps = VllmConfig.max_concurrent_batches.fget
    _bare_executor_cls(monkeypatch)
    pp_push.patch_executor_for_pp_handoff(_config(8))
    steps = VllmConfig.max_concurrent_batches.fget
    assert steps(_engine_config(8, async_scheduling=False)) == 8 + 4
    # async scheduling sizes the queue for its own overlap (vLLM v0.34+: pp + 1)
    overlapped = _engine_config(8, async_scheduling=True)
    assert steps(overlapped) == vllm_steps(overlapped) == 9
    # an engine of one stage keeps vLLM's count
    single = _engine_config(1, async_scheduling=False)
    assert steps(single) == vllm_steps(single) == 1


def test_the_steps_in_flight_are_raised_once(monkeypatch, ring, queue):
    from vllm.config import VllmConfig

    _bare_executor_cls(monkeypatch)
    pp_push.patch_executor_for_pp_handoff(_config(8))
    raised = VllmConfig.max_concurrent_batches
    # a later call keeps the one patch and the first call's extra steps
    pp_push.patch_executor_for_pp_handoff(_config(8))
    pp_push.patch_executor_for_pp_handoff(_config(4))
    assert VllmConfig.max_concurrent_batches is raised
    assert VllmConfig._tpu_pp_extra_steps == 4
    assert raised.fget(_engine_config(8, async_scheduling=False)) == 12


def _bare_executor_cls(monkeypatch):
    """A MultiprocExecutor stand-in that neither patch has touched yet."""
    from vllm.v1.executor import multiproc_executor

    class _FakeExecutor:
        def __init__(self):
            self.vllm_config = _config(4)
            self.output_rank = 3
            self.calls = []

        def execute_model(self, scheduler_output, non_block=False):
            future = _done(("forward", scheduler_output.step))
            return future if non_block else future.result()

        def sample_tokens(self, grammar_output, non_block=False):
            future = _done(("sample", grammar_output))
            return future if non_block else future.result()

        def take_draft_token_ids(self):
            raise AssertionError("asked the workers for draft tokens")

        def collective_rpc(self, method, **kwargs):
            self.calls.append((method, kwargs))

    monkeypatch.setattr(multiproc_executor, "MultiprocExecutor", _FakeExecutor)
    return _FakeExecutor


def test_the_ring_installs_no_push_or_settle(monkeypatch, ring, queue):
    from vllm.config import VllmConfig

    dispatch_depth = VllmConfig.max_concurrent_batches
    executor_cls = _bare_executor_cls(monkeypatch)
    pp_push.patch_executor_for_pp_handoff(_config(4))
    executor = executor_cls()
    future = executor.execute_model(_step(16, 1), non_block=True)
    assert not isinstance(future, pp_push._PushFuture)
    assert future.result() == ("forward", 1)
    assert executor.take_draft_token_ids() is None
    assert executor.calls == []
    assert not getattr(executor_cls, "_tpu_pp_wave_patch", False)
    assert queue(1, 1).kwargs["max_chunks"] == pp_push.rpc_ring_chunks(4, 2)
    # the engine keeps more steps in flight than vLLM's one per stage
    assert VllmConfig.max_concurrent_batches is not dispatch_depth


def test_an_executor_without_a_pipeline_keeps_its_own_calls(monkeypatch, queue):
    monkeypatch.delenv("TPU_PP_HANDOFF", raising=False)
    executor_cls = _bare_executor_cls(monkeypatch)
    asked = []
    executor_cls.take_draft_token_ids = lambda self: asked.append(self) or "drafts"
    pp_push.patch_executor_for_pp_handoff(_config(4))
    # an engine of one stage built in the same process after a pipeline's
    single = executor_cls()
    single.vllm_config = _config(1)
    future = single.execute_model(_step(16, 1), non_block=True)
    assert not isinstance(future, pp_push._PushFuture)
    assert future.result() == ("forward", 1)
    sampled = single.sample_tokens("g", non_block=True)
    assert not isinstance(sampled, pp_push._PushFuture)
    assert single.take_draft_token_ids() == "drafts" and asked == [single]
    assert single.calls == []
    deep = executor_cls()
    pushed = deep.execute_model(_step(16, 1), non_block=True)
    assert isinstance(pushed, pp_push._PushFuture)
    assert deep.take_draft_token_ids() is None and asked == [single]


def test_the_ring_leaves_an_executor_without_a_pipeline_its_draft_tokens(
    monkeypatch, ring, queue
):
    executor_cls = _bare_executor_cls(monkeypatch)
    executor_cls.take_draft_token_ids = lambda self: "drafts"
    pp_push.patch_executor_for_pp_handoff(_config(4))
    single = executor_cls()
    single.vllm_config = _config(1)
    assert single.take_draft_token_ids() == "drafts"
    assert executor_cls().take_draft_token_ids() is None


def test_the_wave_flag_installs_the_wave(monkeypatch, queue):
    monkeypatch.delenv("TPU_PP_HANDOFF", raising=False)
    executor_cls = _bare_executor_cls(monkeypatch)
    pp_push.patch_executor_for_pp_handoff(_config(4))
    executor = executor_cls()
    assert isinstance(
        executor.execute_model(_step(16, 1), non_block=True), pp_push._PushFuture
    )
    assert executor_cls._tpu_pp_wave_patch
    assert not getattr(executor_cls, "_tpu_pp_ring_patch", False)
    assert queue(1, 1).kwargs["max_chunks"] == pp_push.rpc_ring_chunks(4)


# q38: TPU_PP_EXTRA_STEPS_IN_FLIGHT (the Qwen3.5 branch's knob) overrides the
# steps the engine keeps in flight beyond the stage count, for either hand-off.


@pytest.fixture
def fresh_steps(monkeypatch):
    from vllm.config import VllmConfig

    monkeypatch.setattr(
        VllmConfig, "max_concurrent_batches", VllmConfig.max_concurrent_batches
    )
    monkeypatch.setattr(VllmConfig, "_tpu_pp_extra_steps", None, raising=False)
    monkeypatch.delattr(VllmConfig, "_tpu_pp_extra_steps")
    monkeypatch.delenv("TPU_PP_EXTRA_STEPS_IN_FLIGHT", raising=False)
    monkeypatch.delenv("TPU_PP_HANDOFF", raising=False)


def test_q38_extra_steps_default_per_hand_off(monkeypatch, fresh_steps):
    assert pp_push.extra_steps_in_flight(8) == 0
    monkeypatch.setenv("TPU_PP_HANDOFF", "ring")
    assert pp_push.extra_steps_in_flight(8) == 4
    assert pp_push.extra_steps_in_flight(4) == 2


def test_q38_extra_steps_override_either_hand_off(monkeypatch, fresh_steps):
    monkeypatch.setenv("TPU_PP_EXTRA_STEPS_IN_FLIGHT", "2")
    assert pp_push.extra_steps_in_flight(8) == 2
    monkeypatch.setenv("TPU_PP_HANDOFF", "ring")
    assert pp_push.extra_steps_in_flight(8) == 2
    monkeypatch.setenv("TPU_PP_EXTRA_STEPS_IN_FLIGHT", "0")
    assert pp_push.extra_steps_in_flight(8) == 0


def test_q38_the_wave_keeps_extra_steps_when_asked(monkeypatch, fresh_steps, queue):
    from vllm.config import VllmConfig

    monkeypatch.setenv("TPU_PP_EXTRA_STEPS_IN_FLIGHT", "3")
    _bare_executor_cls(monkeypatch)
    pp_push.patch_executor_for_pp_handoff(_config(8))
    steps = VllmConfig.max_concurrent_batches.fget
    assert steps(_engine_config(8, async_scheduling=False)) == 8 + 3
    assert VllmConfig._tpu_pp_extra_steps == 3
    # the engine's rings hold the deeper queue
    assert queue(1, 1).kwargs["max_chunks"] == pp_push.rpc_ring_chunks(8, 3)


def test_q38_the_wave_keeps_vllms_steps_by_default(monkeypatch, fresh_steps, queue):
    from vllm.config import VllmConfig

    _bare_executor_cls(monkeypatch)
    pp_push.patch_executor_for_pp_handoff(_config(8))
    assert getattr(VllmConfig, "_tpu_pp_extra_steps", None) is None
    assert queue(1, 1).kwargs["max_chunks"] == pp_push.rpc_ring_chunks(8)


def test_q38_the_ring_can_be_held_to_vllms_steps(monkeypatch, fresh_steps, queue):
    from vllm.config import VllmConfig

    monkeypatch.setenv("TPU_PP_HANDOFF", "ring")
    monkeypatch.setenv("TPU_PP_EXTRA_STEPS_IN_FLIGHT", "0")
    _bare_executor_cls(monkeypatch)
    pp_push.patch_executor_for_pp_handoff(_config(8))
    assert getattr(VllmConfig, "_tpu_pp_extra_steps", None) is None
    assert queue(1, 1).kwargs["max_chunks"] == pp_push.rpc_ring_chunks(8)


def test_q38_worker_rings_follow_the_override(monkeypatch, fresh_steps, queue):
    monkeypatch.setenv("TPU_PP_EXTRA_STEPS_IN_FLIGHT", "5")
    pp_push.widen_message_rings(_config(8))
    assert queue(1, 1).kwargs["max_chunks"] == pp_push.rpc_ring_chunks(8, 5)


def test_q38_a_worker_states_its_steps_in_flight(monkeypatch, fresh_steps, queue):
    lines = []
    monkeypatch.setattr(
        pp_push.logger, "info", lambda fmt, *a, **k: lines.append(fmt % a)
    )
    monkeypatch.setenv("TPU_PP_HANDOFF", "ring")
    pp_push.widen_message_rings(_config(8))
    assert lines[-1].startswith("PP ring hand-off: 12 steps in flight (8 stages + 4)")
