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
"""The buffered pipeline hand-off, point to point, driven on CPU with a fake
transport.

Every device runs its own event stream in a thread, the way the runner calls
the hand-off. The fake transport behaves like the runtime's point-to-point path:
a send waits until the matching receive is posted and then copies its data
into the posted tensor, a receive returns at once, and a device reads a
received tensor only once its data has landed. A schedule whose transfers
do not pair therefore times out instead of passing by accident.
"""

import contextlib
import random
import threading
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
from torch.distributed import HashStore

from vllm_torchtpu.distributed import pp_buffered, pp_dcn_link, pp_slices

from .tpu_test_utils import run_in_isolated_process

HIDDEN = 128
MAX_ROWS = 64
BUCKETS = (8, 16, 32, 64)
SIDE = "topk_indices"
SIDE_WIDTH = 4
TIMEOUT = 20


class _Work:
    def wait(self):
        return True


class _Fence:
    def synchronize(self):
        pass


class _Transport:
    """``torch.distributed.isend``/``irecv`` between threads. Channels are
    keyed by (source, destination, tag) global ranks; ``stride`` is the
    distance between a device and the same column of the next stage."""

    def __init__(self, stride=1):
        self.stride = stride
        self.cv = threading.Condition()
        self.posted = {}
        # every receive posted, in the order it was posted
        self.receives = []
        self.landed = {}
        # every tensor a receive was posted into, by id
        self.ici = {}
        self.sends = []
        self.views_sent = 0
        self.fail_send = None
        self.fail_recv = None

    def deliver(self, tensor):
        return tensor

    def irecv(self, tensor, src, tag):
        if self.fail_recv is not None:
            raise self.fail_recv
        key = (src, src + self.stride, tag)
        with self.cv:
            assert key not in self.posted, f"receive {key} posted twice"
            self.posted[key] = tensor
            self.ici[id(tensor)] = tensor
            self.receives.append(key)
            self.cv.notify_all()
        return _Work()

    def isend(self, tensor, dst, tag):
        if self.fail_send is not None:
            raise self.fail_send
        key = (dst - self.stride, dst, tag)
        with self.cv:
            if not self.cv.wait_for(lambda: key in self.posted, timeout=TIMEOUT):
                raise TimeoutError(f"send {key} never found its receive")
            target = self.posted.pop(key)
            assert (target.shape, target.dtype) == (tensor.shape, tensor.dtype), (
                f"send {key}: {tuple(tensor.shape)} {tensor.dtype} into a "
                f"receive of {tuple(target.shape)} {target.dtype}"
            )
            if tensor._base is not None:
                self.views_sent += 1
            target.copy_(self.deliver(tensor))
            self.landed[id(target)] = target
            self.sends.append((key, int(tensor.shape[0])))
            self.cv.notify_all()
        return _Work()

    def wait_landed(self, tensor):
        """What the device does before a program reads ``tensor``. A tensor
        that came over TCP was on the device when its link returned it."""
        if self.ici.get(id(tensor)) is not tensor:
            return
        with self.cv:
            if not self.cv.wait_for(
                lambda: self.landed.get(id(tensor)) is tensor, timeout=TIMEOUT
            ):
                raise TimeoutError("a received tensor never landed")


def _template(side, hidden=HIDDEN):
    template = {
        "hidden_states": ((hidden,), torch.float32),
        "residual": ((hidden,), torch.float32),
    }
    if side:
        template[SIDE] = ((SIDE_WIDTH,), torch.int32)
    return template


def _unsliced_group(stages, columns):
    """The pipeline group factory of a pipeline in one torch world."""

    def group(stage, column):
        return SimpleNamespace(
            rank_in_group=stage,
            world_size=stages,
            ranks=[s * columns + column for s in range(stages)],
        )

    return group


# Under a sliced pipeline each slice is a torch.distributed world of its own,
# ranked from 0; here slice s's ranks are offset by s * OFFSET, so one fake
# transport carries the hops inside every slice without mixing them up, and
# a hop between two worlds shows as a send between offsets.
OFFSET = 1000


def _store():
    """An in-process rendezvous store whose waits give up after TIMEOUT."""
    store = HashStore()
    store.set_timeout(timedelta(seconds=TIMEOUT))
    return store


def _sliced_group(per_slice, columns, store, timeout=timedelta(seconds=TIMEOUT)):
    """The pipeline group factory of a pipeline cut into slices of
    ``per_slice`` stages each: the real stand-in over a fake group of the
    device's slice, whose hops between slices meet in ``store`` and wait at
    most ``timeout``."""
    # A host a stage, so slices of any number of stages cover whole hosts.
    layout = pp_slices.PipelineSlices(
        ranks=tuple(stages * columns for stages in per_slice),
        stages=sum(per_slice),
        nnodes=sum(per_slice),
    )

    def group(stage, column):
        slice_ = layout.slice_of_rank(stage * columns)
        first = layout.first_stage_of(slice_)
        stages = layout.stages_of(slice_)
        in_slice = SimpleNamespace(
            rank_in_group=stage - first,
            world_size=stages,
            ranks=[slice_ * OFFSET + s * columns + column for s in range(stages)],
        )
        return pp_slices.SlicedPipelineGroup(
            in_slice,
            layout,
            stage * columns + column,
            store,
            timeout=timeout,
        )

    return group


def _build(
    monkeypatch,
    stages,
    columns=1,
    side=False,
    depth=2,
    transport=None,
    group=None,
    device=None,
    hidden=HIDDEN,
):
    """One PPBuffered per device of ``stages`` stages of ``columns`` devices,
    keyed by (stage, column). ``group(stage, column)`` makes each device's
    pipeline group, one torch world by default; the hops inside a world go
    through one fake transport, those between slices over loopback TCP. On
    a ``device`` the runtime's own flush and fences run."""
    from vllm.distributed import parallel_state

    from vllm_torchtpu.distributed import pcp

    transport = transport or _Transport(stride=columns)
    group = group or _unsliced_group(stages, columns)
    monkeypatch.setattr(torch.distributed, "isend", transport.isend)
    monkeypatch.setattr(torch.distributed, "irecv", transport.irecv)
    monkeypatch.setattr(pp_dcn_link, "get_ip", lambda: "127.0.0.1")
    if device is None:
        device = torch.device("cpu")
        monkeypatch.setattr(pp_buffered, "_flush", lambda tensors: None)
        monkeypatch.setattr(pp_buffered, "_fence", _Fence)
    read = pp_buffered._first_and_last

    def first_and_last(x):
        transport.wait_landed(x)
        return read(x)

    monkeypatch.setattr(pp_buffered, "_first_and_last", first_and_last)
    current = {}
    monkeypatch.setattr(
        parallel_state,
        "get_pp_group",
        lambda: group(current["stage"], current["column"]),
    )
    monkeypatch.setattr(
        pcp,
        "get_pcp_group",
        lambda: SimpleNamespace(rank_in_group=current["column"], world_size=columns),
    )
    handoffs = {}
    for stage in range(stages):
        for column in range(columns):
            current.update(stage=stage, column=column)
            handoffs[stage, column] = pp_buffered.PPBuffered(
                device, MAX_ROWS, _template(side, hidden), depth=depth
            )
    return transport, handoffs


def _warm_up(handoffs):
    """Warms every hand-off up at once, as the devices do; returns the
    errors they raised."""
    errors = []

    def warmup(handoff):
        try:
            handoff.warmup()
        except RuntimeError as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=warmup, args=(handoff,), daemon=True)
        for handoff in handoffs.values()
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(TIMEOUT)
        assert not t.is_alive(), "a warmup never finished"
    return errors


def _forward(handoff, transport, received, rows, g, column):
    """One forward: the first stage seeds forward ``g`` with ``g`` plus 100
    per column as hidden states and a residual of 0.5, which every later
    stage must see as part of the sum; later stages add 1. The side tensor
    is seeded by the first stage as a view of a larger table and relayed
    unchanged. Returns what the last stage sees, None elsewhere."""
    side = SIDE in handoff.carried
    if handoff.rank == 0:
        assert received is None
        h = torch.full((rows, HIDDEN), float(g + 100 * column))
        r = torch.full((rows, HIDDEN), 0.5)
        table = torch.full((MAX_ROWS, SIDE_WIDTH), g, dtype=torch.int32)
        extra = table[:rows]
    else:
        for key in handoff.carried:
            transport.wait_landed(received[key])
        assert torch.equal(received["residual"], torch.zeros(rows, HIDDEN))
        h = received["hidden_states"] + 1
        r = received["residual"]
        extra = received[SIDE] if side else None
    if handoff.rank == handoff.last:
        handoff.end_forward(None, rows)
        return h, r, extra
    outgoing = {"hidden_states": h, "residual": r}
    if side:
        outgoing[SIDE] = extra
    handoff.end_forward(outgoing, rows)
    return None


def _run_device(handoff, transport, steps, results, errors, column):
    """A device's event stream as the runner drives it: each step is the
    padded token count of each of its forwards and whether the runner posts
    its receives first (serving steps) or not (warmup forwards). A step
    without tokens runs nothing."""
    try:
        handoff.warmup()
        g = 0
        for rows_per_forward, ahead in steps:
            if not rows_per_forward:
                continue
            if ahead and handoff.rank > 0:
                handoff.begin_step(rows_per_forward)
            for rows in rows_per_forward:
                received = handoff.start_forward(rows)
                out = _forward(handoff, transport, received, rows, g, column)
                if out is not None:
                    results.append((column, g, rows, *out))
                g += 1
        handoff.close()
    except BaseException as exc:  # reported by the test thread
        errors.append(((handoff.rank, column), exc))


def _run(handoffs, transport, steps, timeout=60):
    results, errors = [], []
    threads = [
        threading.Thread(
            target=_run_device,
            args=(handoff, transport, steps, results, errors, column),
            daemon=True,
        )
        for (_, column), handoff in handoffs.items()
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=timeout)
    # A device that failed leaves the ones it feeds waiting; its error says why.
    assert not errors, errors
    assert not any(t.is_alive() for t in threads), "a device never finished"
    return results


def _steps(rng, count):
    """Serving steps of one to three forwards, steps without tokens, and
    warmup forwards that post no receives ahead."""
    steps = []
    for _ in range(count):
        kind = rng.random()
        if kind < 0.2:
            steps.append(([], True))
        elif kind < 0.3:
            steps.append(([rng.choice(BUCKETS)], False))
        else:
            steps.append(
                ([rng.choice(BUCKETS) for _ in range(rng.randint(1, 3))], True)
            )
    return steps


def _check(results, steps, last, columns=1, side=False):
    forwards = [rows for rows_per_forward, _ in steps for rows in rows_per_forward]
    assert len(results) == len(forwards) * columns
    for column, g, rows, h, r, extra in results:
        assert rows == forwards[g]
        assert torch.equal(h, torch.full((rows, HIDDEN), g + 100 * column + last + 0.5))
        assert torch.equal(r, torch.zeros(rows, HIDDEN))
        if side:
            # relayed across every stage, unchanged and still paired with
            # its own forward
            assert torch.equal(
                extra, torch.full((rows, SIDE_WIDTH), g, dtype=torch.int32)
            )
    return forwards


@pytest.mark.parametrize("side", [False, True], ids=["activations", "with_side"])
@pytest.mark.parametrize("stages", [2, 3, 4])
def test_every_forward_reaches_the_last_stage(monkeypatch, stages, side):
    transport, handoffs = _build(monkeypatch, stages, side=side)
    steps = _steps(random.Random(stages), 24)
    results = _run(handoffs, transport, steps)
    forwards = _check(results, steps, stages - 1, side=side)
    carried = 2 if side else 1
    # The warmup and every forward cross each stage boundary once, with one
    # transfer per carried tensor; nothing is left posted.
    assert len(transport.sends) == (1 + len(forwards)) * (stages - 1) * carried
    assert transport.posted == {}
    assert transport.views_sent == 0
    # Each stage posts transfer by transfer, one receive per carried tensor.
    for stage in range(1, stages):
        tags = [tag for _, dst, tag in transport.receives if dst == stage]
        assert tags == list(range(carried, carried * (2 + len(forwards))))
    for (stage, _), handoff in handoffs.items():
        assert handoff.transfers == 1 + len(forwards)
        assert handoff.forwards == len(forwards)
        assert handoff.sent == (len(forwards) if stage < stages - 1 else 0)
        assert handoff.posted_through == (1 + len(forwards) if stage > 0 else 0)
        assert handoff.landed_through == 1 + len(forwards)


def test_columns_hand_off_to_the_same_column(monkeypatch):
    transport, handoffs = _build(monkeypatch, stages=3, columns=2, side=True)
    steps = _steps(random.Random(5), 12)
    results = _run(handoffs, transport, steps)
    _check(results, steps, last=2, columns=2, side=True)
    # Global ranks are stage * 2 + column: every transfer goes two ranks on.
    assert {dst - src for (src, dst, _), _ in transport.sends} == {2}


def test_steps_without_tokens_transfer_nothing(monkeypatch):
    transport, handoffs = _build(monkeypatch, stages=3)
    results = _run(handoffs, transport, [([], True)] * 5)
    assert results == []
    # the warmup alone
    assert len(transport.sends) == 2
    for handoff in handoffs.values():
        handoff.begin_step([])
        assert handoff.transfers == 1 and not handoff._posted


def _until(predicate, seconds=5.0):
    for _ in range(int(seconds / 0.01)):
        if predicate():
            return True
        threading.Event().wait(0.01)
    return predicate()


def test_unaligned_hidden_width_round_trips_as_a_flat_buffer(monkeypatch):
    width, rows = 8, 16
    transport, handoffs = _build(monkeypatch, stages=2, hidden=width)
    first, second = handoffs[0, 0], handoffs[1, 0]
    hidden = torch.arange(rows * width, dtype=torch.float32).reshape(rows, width)
    second.begin_step([rows])
    assert first.start_forward(rows) is None
    first.end_forward(
        {"hidden_states": hidden, "residual": torch.ones_like(hidden)}, rows
    )
    # CPU operations read eagerly. A TPU read runs after the posted copy lands.
    assert _until(lambda: len(transport.sends) == 1)
    received = second.start_forward(rows)
    assert transport.sends[0][1] == rows * width
    torch.testing.assert_close(received["hidden_states"], hidden + 1)
    torch.testing.assert_close(received["residual"], torch.zeros_like(hidden))
    second.end_forward(None, rows)
    first.close()
    second.close()


@pytest.mark.parametrize("depth", [1, 2])
def test_a_stage_that_runs_ahead_holds_at_most_depth_forwards(monkeypatch, depth):
    transport, handoffs = _build(monkeypatch, stages=2, side=True, depth=depth)
    first, second = handoffs[0, 0], handoffs[1, 0]
    assert not _warm_up(handoffs)
    rows = [16, 8, 32, 16, 8]
    queued = []

    def run_first():
        for g, n in enumerate(rows):
            _forward(first, transport, first.start_forward(n), n, g, 0)
            queued.append(g)

    ahead = threading.Thread(target=run_first, daemon=True)
    ahead.start()
    # The second stage has posted nothing: the first sends nothing and stops
    # once ``depth`` forwards wait in its queue.
    assert _until(lambda: len(queued) == depth)
    ahead.join(0.3)
    assert ahead.is_alive() and len(queued) == depth
    assert first.sent == 0 and len(first._sends) == depth

    results = []

    def run_second():
        second.begin_step(rows)
        for g, n in enumerate(rows):
            h, _, extra = _forward(second, transport, second.start_forward(n), n, g, 0)
            results.append((g, h, extra))

    behind = threading.Thread(target=run_second, daemon=True)
    behind.start()
    for t in (ahead, behind):
        t.join(TIMEOUT)
        assert not t.is_alive()
    first.close()
    assert first.sent == len(rows)
    for g, h, extra in results:
        assert torch.equal(h, torch.full((rows[g], HIDDEN), g + 1.5))
        assert torch.equal(
            extra, torch.full((rows[g], SIDE_WIDTH), g, dtype=torch.int32)
        )


def test_the_self_test_catches_data_from_the_wrong_sender(monkeypatch):
    class Misrouting(_Transport):
        def deliver(self, tensor):
            return tensor + 1

    transport, handoffs = _build(monkeypatch, stages=2, transport=Misrouting())
    (error,) = _warm_up(handoffs)
    assert "self-test tensor 'hidden_states'" in str(error)
    assert "received (2.0, 2.0), expected (1.0, 1.0) from global rank 0" in str(error)
    assert "libtpu" in str(error)


@pytest.mark.parametrize(
    ("rank", "digits"), [(0, (1.0, 1.0)), (255, (1.0, 256.0)), (300, (2.0, 45.0))]
)
def test_the_self_test_carries_a_rank_that_stays_exact_in_bfloat16(rank, digits):
    assert pp_buffered._rank_digits(rank) == digits
    for neighbour in (rank + 1, rank + 256):
        assert pp_buffered._rank_digits(neighbour) != digits
    exact = torch.tensor(digits, dtype=torch.bfloat16).float().tolist()
    assert tuple(exact) == digits


def test_a_transport_that_fails_fails_the_self_test_and_names_libtpu(monkeypatch):
    transport, handoffs = _build(monkeypatch, stages=2)
    transport.fail_recv = RuntimeError("cross-host receive unsupported")
    with pytest.raises(RuntimeError, match="self-test failed.*libtpu") as info:
        handoffs[1, 0].warmup()
    assert "unsupported" in str(info.value.__cause__)


def _outgoing(rows):
    return {
        "hidden_states": torch.zeros(rows, HIDDEN),
        "residual": torch.zeros(rows, HIDDEN),
    }


def test_a_send_failure_surfaces_on_the_next_call(monkeypatch):
    transport, handoffs = _build(monkeypatch, stages=2)
    first = handoffs[0, 0]
    transport.fail_send = ValueError("transport down")
    first.start_forward(8)
    first.end_forward(_outgoing(8), 8)
    assert _until(lambda: first._failure is not None)
    with pytest.raises(RuntimeError, match="send thread failed") as info:
        first.start_forward(8)
    assert isinstance(info.value.__cause__, ValueError)
    # it stays failed: nothing else could be handed on in order
    with pytest.raises(RuntimeError, match="send thread failed"):
        first.end_forward(_outgoing(8), 8)
    with pytest.raises(RuntimeError, match="send thread failed"):
        first.close()
    assert not first._sends


def test_a_forward_whose_rows_differ_from_its_posted_receive_is_refused(
    monkeypatch,
):
    _, handoffs = _build(monkeypatch, stages=2)
    second = handoffs[1, 0]
    second.begin_step([16])
    with pytest.raises(RuntimeError, match="posted for 16 rows"):
        second.start_forward(8)


def test_receives_posted_for_forwards_that_never_ran_are_reported(monkeypatch):
    _, handoffs = _build(monkeypatch, stages=2)
    second = handoffs[1, 0]
    second.begin_step([16, 16])
    second.start_forward(16)
    second.end_forward(None, 16)
    with pytest.raises(RuntimeError, match="1 receives were posted"):
        second.begin_step([8])


class _Gated(_Transport):
    """A receive blocks until ``gate`` opens, as a real one blocks until its
    landing buffer and receive flag are taken."""

    def __init__(self):
        super().__init__()
        self.gate = threading.Event()
        self.callers = []

    def irecv(self, tensor, src, tag):
        self.callers.append(threading.current_thread())
        if not self.gate.wait(TIMEOUT):
            raise TimeoutError("a receive was never released")
        return super().irecv(tensor, src, tag)


def test_receives_are_posted_off_the_thread_that_runs_the_step(monkeypatch):
    transport, handoffs = _build(monkeypatch, stages=2, transport=_Gated())
    second = handoffs[1, 0]
    second.begin_step([16, 8])
    # begin_step has returned while the first receive is still being posted
    assert _until(lambda: len(transport.callers) == 1)
    assert second.posted_through == 0 and transport.posted == {}
    got = []
    forward = threading.Thread(
        target=lambda: got.append(second.start_forward(16)), daemon=True
    )
    forward.start()
    forward.join(0.3)
    # the forward waits until its receive is posted
    assert forward.is_alive() and got == []
    transport.gate.set()
    forward.join(TIMEOUT)
    assert not forward.is_alive()
    assert got[0]["hidden_states"].shape == (16, HIDDEN)
    assert _until(lambda: second.posted_through == 2)
    # in transfer order, from one thread that is not the step's
    assert list(transport.posted) == [(0, 1, 1), (0, 1, 2)]
    (poster,) = set(transport.callers)
    assert (
        poster is not threading.current_thread() and poster.name == "pp-buffered-post"
    )
    assert second.start_forward(8)["hidden_states"].shape == (8, HIDDEN)
    second.close()
    assert not poster.is_alive()


class _Watched(_Transport):
    """Records, with each receive posted, the last transfer whose forward
    on ``handoff`` had completed by then."""

    def __init__(self):
        super().__init__()
        self.handoff = None
        self.landed_at_post = []

    def irecv(self, tensor, src, tag):
        transfer, index = divmod(tag, len(self.handoff.carried))
        self.landed_at_post.append((transfer, index, self.handoff.landed_through))
        return super().irecv(tensor, src, tag)


class _HeldFence:
    """A device fence that completes when the test sets ``done``, raising
    ``error`` if the test set one."""

    def __init__(self):
        self.done = threading.Event()
        self.error = None

    def synchronize(self):
        if not self.done.wait(TIMEOUT):
            raise TimeoutError("a fence never completed")
        if self.error is not None:
            raise self.error


def _hold_fences(monkeypatch):
    """Makes every fence the hand-off records a _HeldFence; returns them in the
    order they are recorded."""
    fences = []

    def record_fence():
        fences.append(_HeldFence())
        return fences[-1]

    monkeypatch.setattr(pp_buffered, "_fence", record_fence)
    return fences


@pytest.mark.parametrize("side", [False, True], ids=["activations", "with_side"])
def test_a_step_of_many_forwards_keeps_seven_receives_outstanding(monkeypatch, side):
    transport, handoffs = _build(monkeypatch, stages=2, side=side, transport=_Watched())
    fences = _hold_fences(monkeypatch)
    second = transport.handoff = handoffs[1, 0]
    carried = len(second.carried)
    # the transfers whose receive calls fit in seven
    ahead = 7 // carried
    second.begin_step([8] * 9)
    assert _until(lambda: second.posted_through == ahead)
    # forwards that took their receives free nothing until they complete
    for _ in range(ahead):
        second.start_forward(8)
        second.end_forward(None, 8)
    assert not _until(lambda: second.posted_through > ahead, seconds=0.3)
    for completed in range(1, 10 - ahead):
        fences[completed - 1].done.set()
        want = ahead + completed
        assert _until(lambda want=want: second.posted_through == want)
        second.start_forward(8)
        second.end_forward(None, 8)
    for fence in fences:
        fence.done.set()
    second.close()
    assert second.landed_through == 9
    calls = [(transfer, index) for transfer, index, _ in transport.landed_at_post]
    assert calls == [(t, i) for t in range(1, 10) for i in range(carried)]
    for transfer, index, landed in transport.landed_at_post:
        # a transfer beyond the first ``ahead`` only once the forwards before
        # it had completed, never more than seven calls outstanding
        assert landed >= transfer - ahead
        assert (transfer - 1 - landed) * carried + index + 1 <= 7


def test_forwards_that_post_their_own_receives_keep_seven_outstanding(monkeypatch):
    transport, handoffs = _build(monkeypatch, stages=2, transport=_Watched())
    fences = _hold_fences(monkeypatch)
    second = transport.handoff = handoffs[1, 0]
    errors = []

    def warmup():
        # warmup forwards: no begin_step, each posts its own receive
        try:
            for _ in range(9):
                second.start_forward(8)
                second.end_forward(None, 8)
        except BaseException as exc:  # reported by the test thread
            errors.append(exc)

    device = threading.Thread(target=warmup, daemon=True)
    device.start()
    assert _until(lambda: second.posted_through == 7)
    # the eighth forward waits until one before it completes
    assert not _until(lambda: second.posted_through > 7, seconds=0.3)
    for completed in range(1, 3):
        fences[completed - 1].done.set()
        want = 7 + completed
        assert _until(lambda want=want: second.posted_through == want)
    for fence in fences:
        fence.done.set()
    device.join(TIMEOUT)
    assert not device.is_alive() and not errors, errors
    second.close()
    assert second.landed_through == 9
    for transfer, index, landed in transport.landed_at_post:
        assert (transfer - 1 - landed) + index + 1 <= 7


def test_a_send_thread_failure_fails_a_forward_waiting_for_its_receive(monkeypatch):
    _, handoffs = _build(monkeypatch, stages=2)
    fences = _hold_fences(monkeypatch)
    second = handoffs[1, 0]
    second.begin_step([8] * 9)
    assert _until(lambda: second.posted_through == 7)
    for _ in range(7):
        second.start_forward(8)
        second.end_forward(None, 8)
    errors = []

    def eighth_forward():
        try:
            second.start_forward(8)
        except RuntimeError as exc:
            errors.append(exc)

    forward = threading.Thread(target=eighth_forward, daemon=True)
    forward.start()
    forward.join(0.3)
    # it waits for a receive the posting thread holds back
    assert forward.is_alive()
    fences[0].error = RuntimeError("program allocation failed")
    fences[0].done.set()
    forward.join(TIMEOUT)
    assert not forward.is_alive()
    (error,) = errors
    assert "the send thread failed" in str(error)
    assert str(error.__cause__) == "program allocation failed"
    assert _until(lambda: not second._post_thread.is_alive())
    assert not second._to_post


def test_closing_drops_receives_that_wait_for_room(monkeypatch):
    _, handoffs = _build(monkeypatch, stages=2)
    second = handoffs[1, 0]
    second.begin_step([8] * 9)
    assert _until(lambda: second.posted_through == 7)
    poster = second._post_thread
    second.close()
    assert not poster.is_alive() and not second._to_post
    assert [landing.cancelled() for *_, landing in second._posted] == (
        [False] * 7 + [True] * 2
    )


def test_a_post_failure_surfaces_on_the_forward_that_waits_for_it(monkeypatch):
    transport, handoffs = _build(monkeypatch, stages=2)
    second = handoffs[1, 0]
    transport.fail_recv = ValueError("no receive flag")
    second.begin_step([16, 8])
    with pytest.raises(RuntimeError, match="posting thread failed") as info:
        second.start_forward(16)
    assert isinstance(info.value.__cause__, ValueError)
    # it stays failed: no later receive could be posted in order
    with pytest.raises(RuntimeError, match="posting thread failed"):
        second.begin_step([8])
    with pytest.raises(RuntimeError, match="posting thread failed"):
        second.close()
    assert not second._to_post


def test_each_forward_size_reuses_one_zero_residual(monkeypatch):
    _, handoffs = _build(monkeypatch, stages=2)
    second = handoffs[1, 0]
    second.begin_step([16, 8, 16])
    residuals = []
    for rows in (16, 8, 16):
        residuals.append(second.start_forward(rows)["residual"])
        second.end_forward(None, rows)
    sixteen, eight, again = residuals
    assert again is sixteen and eight is not sixteen
    # whole tensors, not views of a larger one
    assert sixteen._base is None and eight._base is None
    assert torch.equal(sixteen, torch.zeros(16, HIDDEN))
    assert torch.equal(eight, torch.zeros(8, HIDDEN))
    assert sorted(second._zero_residuals) == [8, 16]


def test_the_hbm_reserve_covers_every_buffer_the_handoff_holds():
    row = HIDDEN * torch.float32.itemsize
    side_row = SIDE_WIDTH * torch.int32.itemsize
    zero_rows = sum(BUCKETS)
    # depth queued plus one held outgoing forward, seven landing tensors of
    # the widest carried tensor, and a zero residual per bucket
    assert pp_buffered.hbm_reserve_bytes(MAX_ROWS, _template(False), 2, zero_rows) == (
        (2 + 1) * MAX_ROWS * row + 7 * MAX_ROWS * row + zero_rows * row
    )
    assert pp_buffered.hbm_reserve_bytes(MAX_ROWS, _template(True), 3, zero_rows) == (
        (3 + 1) * MAX_ROWS * (row + side_row) + 7 * MAX_ROWS * row + zero_rows * row
    )
    # without a residual in the template there is no zero residual to hold
    hidden_only = {"hidden_states": ((HIDDEN,), torch.float32)}
    assert pp_buffered.hbm_reserve_bytes(MAX_ROWS, hidden_only, 1, zero_rows) == (
        (1 + 1 + 7) * MAX_ROWS * row
    )


@pytest.mark.parametrize(
    ("stages", "depth", "carried", "posted"),
    [
        # the last of two stages holds only the step it runs
        (2, 50, 1, 1),
        (2, 50, 2, 2),
        # no more than the six steps the engine keeps in flight: four stages
        # and two more
        (4, 50, 1, 6),
        # a stage that sends: the step it begins and ``depth`` unsent forwards
        (8, 2, 1, 3),
        (8, 2, 2, 6),
        (8, 6, 1, 7),
        (8, 7, 1, 8),
        (4, 3, 2, 8),
    ],
)
def test_receives_a_device_can_have_posted(stages, depth, carried, posted):
    assert pp_buffered.buffered_receives_posted(stages, depth, carried) == posted


def test_a_handoff_deeper_than_the_receive_flags_is_refused(monkeypatch):
    with pytest.raises(ValueError, match="at most 8 receives can be outstanding"):
        _build(monkeypatch, stages=4, side=True, depth=3)
    _build(monkeypatch, stages=4, side=True, depth=2)
    _build(monkeypatch, stages=2, side=True, depth=10)


def test_rows_beyond_the_hand_off_are_refused(monkeypatch):
    _, handoffs = _build(monkeypatch, stages=2)
    with pytest.raises(RuntimeError, match="1 to 64"):
        handoffs[1, 0].begin_step([MAX_ROWS + 1])


def test_a_forward_that_drops_a_side_tensor_is_refused(monkeypatch):
    _, handoffs = _build(monkeypatch, stages=3, side=True)
    first = handoffs[0, 0]
    first.start_forward(8)
    with pytest.raises(RuntimeError, match=f"no \\['{SIDE}'\\]"):
        first.end_forward(_outgoing(8), 8)


def test_the_first_and_last_stage_post_and_send_only_what_they_must(monkeypatch):
    transport, handoffs = _build(monkeypatch, stages=3)
    assert (handoffs[0, 0].prev, handoffs[0, 0].next) == (None, 1)
    assert (handoffs[1, 0].prev, handoffs[1, 0].next) == (0, 2)
    assert (handoffs[2, 0].prev, handoffs[2, 0].next) == (1, None)
    handoffs[0, 0].begin_step([16])
    assert transport.posted == {}


def test_tags_differ_per_transfer_and_tensor():
    template = _template(side=True)
    link = pp_buffered.IciLink(
        1, (template["hidden_states"], template[SIDE]), torch.device("cpu")
    )
    tags = {
        link._tag(transfer, index) for transfer in range(1, 100) for index in range(2)
    }
    assert len(tags) == 198
    assert link._tag(pp_buffered._TAG_SPAN, 0) == 0


def test_the_hand_off_always_carries_hidden_states_and_residual(monkeypatch):
    _build(monkeypatch, stages=2)
    with pytest.raises(ValueError, match="hidden_states and residual"):
        pp_buffered.PPBuffered(
            torch.device("cpu"),
            MAX_ROWS,
            {
                "hidden_states": ((HIDDEN,), torch.float32),
                "other": ((HIDDEN,), torch.float32),
            },
        )
    with pytest.raises(ValueError, match="depth of at least 1"):
        pp_buffered.PPBuffered(torch.device("cpu"), MAX_ROWS, _template(False), depth=0)


class _CopyingLink(pp_buffered.IciLink):
    """An ICI link whose ``stage`` returns new tensors, as a link that copies
    a forward's outputs does. Records each call with the thread that made it
    and the ids of the tensors involved."""

    def __init__(self, link, events):
        super().__init__(link.peer, link.specs, link.device)
        self.events = events

    def stage(self, tensors):
        staged = tuple(x.clone() for x in tensors)
        self.events.append(("stage", threading.current_thread(), staged))
        return staged

    def send(self, transfer, tensors):
        self.events.append(("send", threading.current_thread(), tensors))
        super().send(transfer, tensors)


def test_send_hands_on_what_stage_returned_after_the_fence(monkeypatch):
    transport, handoffs = _build(monkeypatch, stages=2)
    events = []
    first = handoffs[0, 0]
    first._outbound = _CopyingLink(first._outbound, events)

    def record_fence():
        events.append(("fence", threading.current_thread(), ()))
        return SimpleNamespace(
            synchronize=lambda: events.append(("wait", threading.current_thread(), ()))
        )

    monkeypatch.setattr(pp_buffered, "_fence", record_fence)
    steps = [([8], True), ([16], False)]
    results = _run(handoffs, transport, steps)
    _check(results, steps, last=1)
    staged = [event for event in events if event[0] == "stage"]
    sent = [event for event in events if event[0] == "send"]
    # The warmup and two forwards, each sending exactly what it staged.
    assert len(staged) == len(sent) == 3
    for (_, _, staged_tensors), (_, _, sent_tensors) in zip(staged, sent):
        assert len(sent_tensors) == len(staged_tensors)
        assert all(a is b for a, b in zip(sent_tensors, staged_tensors))
    # On the thread that runs the forwards, each forward stages its outputs
    # before it records its fence.
    worker = staged[0][1]
    order = [kind for kind, thread, _ in events if thread is worker]
    # The warmup waits for its staging before it sends.
    assert order == [
        "stage",
        "fence",
        "wait",
        "send",
        "stage",
        "fence",
        "stage",
        "fence",
    ]


class _ClosedLink(pp_buffered.IciLink):
    def __init__(self, link, closed):
        super().__init__(link.peer, link.specs, link.device)
        self.closed = closed

    def close(self):
        self.closed.append(self)


def test_closing_the_hand_off_closes_both_links(monkeypatch):
    _, handoffs = _build(monkeypatch, stages=3)
    middle = handoffs[1, 0]
    closed = []
    middle._inbound = inbound = _ClosedLink(middle._inbound, closed)
    middle._outbound = outbound = _ClosedLink(middle._outbound, closed)
    middle.close()
    assert closed == [inbound, outbound]


@pytest.fixture
def sliced(monkeypatch):
    """Builds the hand-offs of a pipeline cut into slices of ``per_slice``
    stages each, the hops between slices over loopback TCP links that meet
    in ``store``; closes them after the test."""
    built = {}

    def build(per_slice, columns=1, side=False, store=None, device=None, **group):
        store = _store() if store is None else store
        transport, handoffs = _build(
            monkeypatch,
            sum(per_slice),
            columns=columns,
            side=side,
            group=_sliced_group(per_slice, columns, store, **group),
            device=device,
        )
        built.update(handoffs)
        return transport, handoffs

    yield build
    for handoff in built.values():
        # A hand-off that failed raises its failure again; the test has
        # checked it.
        with contextlib.suppress(RuntimeError):
            handoff.close()


def _kind(link):
    return None if link is None else type(link)


def _slice_ends(per_slice):
    """The first and the last stage of every slice."""
    firsts, lasts, stage = set(), set(), 0
    for stages in per_slice:
        firsts.add(stage)
        lasts.add(stage + stages - 1)
        stage += stages
    return firsts, lasts


@pytest.mark.parametrize(
    ("per_slice", "columns", "side"),
    [
        ((2, 2), 1, False),
        ((2, 2), 1, True),
        ((2, 2, 2), 2, True),
        ((1, 1, 1), 1, False),
        ((4, 2), 1, True),
    ],
    ids=[
        "two_slices",
        "two_slices_with_side",
        "three_slices_of_two_columns",
        "three_slices_of_one_stage",
        "slices_of_4_and_2",
    ],
)
def test_a_pipeline_over_slices_hands_every_forward_to_the_last_stage(
    sliced, per_slice, columns, side
):
    transport, handoffs = sliced(per_slice, columns=columns, side=side)
    stages = sum(per_slice)
    steps = _steps(random.Random(stages + side), 16)
    results = _run(handoffs, transport, steps)
    forwards = _check(results, steps, stages - 1, columns=columns, side=side)
    firsts, lasts = _slice_ends(per_slice)
    ici, tcp = pp_buffered.IciLink, pp_dcn_link.DcnLink
    for (stage, _), handoff in handoffs.items():
        assert _kind(handoff._inbound) == (
            None if stage == 0 else tcp if stage in firsts else ici
        )
        assert _kind(handoff._outbound) == (
            None if stage == stages - 1 else tcp if stage in lasts else ici
        )
        assert handoff.transfers == 1 + len(forwards)
        assert handoff.sent == (len(forwards) if stage < stages - 1 else 0)
        assert handoff.posted_through == (1 + len(forwards) if stage > 0 else 0)
        assert handoff.landed_through == 1 + len(forwards)
        if isinstance(handoff._inbound, tcp):
            # Every receive over TCP was read by a forward that completed.
            assert not handoff._inbound._landing
        for link in (handoff._inbound, handoff._outbound):
            if isinstance(link, tcp):
                # The pipeline group's timeout, not the link's default.
                assert link._timeout == timedelta(seconds=TIMEOUT)
    # The fake carries only the hops inside a slice, between the ranks of
    # its own world (slice s ranked from s * OFFSET): the warmup and every
    # forward, once per carried tensor and column.
    carried = 2 if side else 1
    hops = {
        (s * OFFSET + hop * columns + column, s * OFFSET + (hop + 1) * columns + column)
        for s, count in enumerate(per_slice)
        for hop in range(count - 1)
        for column in range(columns)
    }
    assert {(src, dst) for (src, dst, _), _ in transport.sends} == hops
    hops_inside = sum(stages - 1 for stages in per_slice)
    assert len(transport.sends) == (1 + len(forwards)) * hops_inside * columns * carried
    assert transport.posted == {}


def test_steps_without_tokens_send_nothing_between_slices(sliced):
    transport, handoffs = sliced((2, 2))
    results = _run(handoffs, transport, [([], True)] * 5)
    assert results == []
    # the warmup alone, over the hop inside each slice
    assert len(transport.sends) == 2
    for handoff in handoffs.values():
        assert handoff.transfers == 1
    assert handoffs[2, 0].posted_through == 1


def test_the_self_test_catches_a_slice_boundary_wired_to_the_wrong_column(
    sliced, monkeypatch
):
    # One stage a slice, two columns: engine ranks 0 and 1 send to 2 and 3,
    # and each sending end gets the other column's address, as a wrongly
    # wired deployment would.
    init = pp_dcn_link.DcnLink.__init__
    crossed = {2: 3, 3: 2}

    def crossed_init(link, store, src, dst, rank, *args, **kwargs):
        init(link, store, src, dst, rank, *args, **kwargs)
        if rank == src:
            link._key = pp_dcn_link._ADDRESS_KEY.format(crossed[dst])

    monkeypatch.setattr(pp_dcn_link.DcnLink, "__init__", crossed_init)
    _, handoffs = sliced((1, 1), columns=2)
    messages = " | ".join(str(error) for error in _warm_up(handoffs))
    assert "received (1.0, 2.0), expected (1.0, 1.0) from global rank 0" in messages
    assert "received (1.0, 1.0), expected (1.0, 2.0) from global rank 1" in messages
    # A hop over TCP does not depend on the libtpu the ICI hand-off needs.
    assert "libtpu" not in messages


def _entered(handoff):
    """Sets the returned event once a receive of the inbound link starts:
    the posting thread's, or that of a forward posting its own."""
    entered = threading.Event()
    receive = handoff._inbound.receive

    def recorded(transfer, rows):
        entered.set()
        return receive(transfer, rows)

    handoff._inbound.receive = recorded
    return entered


@pytest.mark.parametrize("warm", [False, True], ids=["unconnected", "after_warmup"])
def test_closing_a_stage_whose_receive_waits_for_another_slice_returns(sliced, warm):
    # A link timeout past the closer's wait, so only the close can end the
    # receive.
    _, handoffs = sliced((2, 2), timeout=timedelta(seconds=10 * TIMEOUT))
    if warm:
        assert not _warm_up(handoffs)
    second = handoffs[2, 0]
    entered = _entered(second)
    second.begin_step([8])
    # In the receive: waiting for the previous slice to connect, or, after
    # the warmup, for data it will not send.
    assert entered.wait(TIMEOUT)
    poster = second._post_thread
    poster.join(0.3)
    assert poster.is_alive()
    errors = []

    def close():
        try:
            second.close()
        except BaseException as exc:  # reported by the test thread
            errors.append(exc)

    closer = threading.Thread(target=close, daemon=True)
    closer.start()
    closer.join(TIMEOUT)
    assert not closer.is_alive() and not errors, errors
    assert not poster.is_alive()
    with pytest.raises(RuntimeError, match="was closed|has failed"):
        second._inbound.receive(2, 8)


class _FailingFence:
    def synchronize(self):
        raise ValueError("the forward failed on the device")


def _fences_of_this_thread(monkeypatch, make):
    """Fences recorded on the calling thread come from ``make``; the other
    threads' complete at once."""
    thread = threading.current_thread()

    def fence():
        return make() if threading.current_thread() is thread else _Fence()

    monkeypatch.setattr(pp_buffered, "_fence", fence)


def _in_thread(target, *args):
    """Starts ``target`` in a thread; returns it and the list that gets what
    it raises."""
    errors = []

    def run():
        try:
            target(*args)
        except BaseException as exc:  # reported by the test thread
            errors.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, errors


def _joined(started, seconds=TIMEOUT):
    """Joins a thread from _in_thread; what it raised fails the test before
    the threads it left waiting do."""
    thread, errors = started
    thread.join(seconds)
    assert not errors, errors
    assert not thread.is_alive()


def _forwards(handoff, rows):
    """The first stage's forwards of ``rows`` rows each; a failure closes the
    hand-off, so the stage it feeds fails instead of waiting."""
    try:
        for n in rows:
            handoff.start_forward(n)
            handoff.end_forward(_outgoing(n), n)
    except BaseException:
        with contextlib.suppress(BaseException):
            handoff.close()
        raise


def test_a_send_that_fails_first_is_the_failure_every_call_raises(sliced, monkeypatch):
    _, handoffs = sliced((1, 1, 1))
    assert not _warm_up(handoffs)
    first, middle = handoffs[0, 0], handoffs[1, 0]
    middle.begin_step([8, 8])
    _joined(_in_thread(_forwards, first, [8]))
    middle.start_forward(8)
    # Transfer 3's receive waits for data when the send of transfer 2
    # fails; the closed link then fails that receive too.
    assert _until(lambda: middle.posted_through == 2 and not middle._to_post, TIMEOUT)
    _fences_of_this_thread(monkeypatch, _FailingFence)
    middle.end_forward(_outgoing(8), 8)
    # Both helper threads have handled their failures.
    assert _until(
        lambda: not middle._post_thread.is_alive() and not middle._thread.is_alive(),
        TIMEOUT,
    )
    for call in (lambda: middle.start_forward(8), middle.close):
        with pytest.raises(RuntimeError, match="the send thread failed") as info:
            call()
        assert isinstance(info.value.__cause__, ValueError)


def test_a_receive_that_fails_first_is_the_failure_every_call_raises(
    sliced, monkeypatch
):
    _, handoffs = sliced((1, 1, 1))
    assert not _warm_up(handoffs)
    first, middle = handoffs[0, 0], handoffs[1, 0]
    fences = []

    def held():
        fences.append(_HeldFence())
        return fences[-1]

    _fences_of_this_thread(monkeypatch, held)
    middle.begin_step([8, 8])
    _joined(_in_thread(_forwards, first, [8]))
    middle.start_forward(8)
    # The send of transfer 2 waits on its forward's fence while transfer 3
    # arrives with rows its receive does not expect.
    middle.end_forward(_outgoing(8), 8)
    _in_thread(_forwards, first, [16])
    # The posting thread has failed and closed the links.
    assert _until(lambda: not middle._post_thread.is_alive(), TIMEOUT)
    # The send then meets the closed outbound link: a consequence.
    fences[0].done.set()
    assert _until(lambda: not middle._thread.is_alive(), TIMEOUT)
    for call in (lambda: middle.start_forward(8), middle.close):
        with pytest.raises(RuntimeError, match="the posting thread failed") as info:
            call()
        assert "tensor 0 of 8 rows" in str(info.value.__cause__)


@pytest.mark.parametrize("helper", ["posting", "send"])
def test_a_failed_helper_thread_fails_the_next_slice_too(sliced, monkeypatch, helper):
    _, handoffs = sliced((1, 1, 1))
    assert not _warm_up(handoffs)
    first, middle, last = (handoffs[stage, 0] for stage in range(3))
    # The next slice waits in its receive of transfer 2.
    last.begin_step([8])
    waiting, errors = _in_thread(last.start_forward, 8)
    middle.begin_step([8])
    if helper == "send":
        _joined(_in_thread(_forwards, first, [8]))
        middle.start_forward(8)
        _fences_of_this_thread(monkeypatch, _FailingFence)
        middle.end_forward(_outgoing(8), 8)
    else:
        # Transfer 2 arrives with rows the receive does not expect.
        _in_thread(_forwards, first, [16])
    waiting.join(TIMEOUT)
    assert not waiting.is_alive()
    (error,) = errors
    assert "the posting thread failed" in str(error)


def test_a_send_that_fails_under_a_forwards_own_receive_is_what_it_raises(
    sliced, monkeypatch
):
    _, handoffs = sliced((1, 1, 1))
    assert not _warm_up(handoffs)
    first, middle = handoffs[0, 0], handoffs[1, 0]
    _joined(_in_thread(_forwards, first, [8]))
    middle.start_forward(8)
    fence = _HeldFence()
    fence.error = ValueError("the forward failed on the device")
    _fences_of_this_thread(monkeypatch, lambda: fence)
    middle.end_forward(_outgoing(8), 8)
    # A forward with no queued receive posts its own, which waits for data
    # when the send of transfer 2 fails and closes the links.
    entered = _entered(middle)
    forward, errors = _in_thread(middle.start_forward, 8)
    assert entered.wait(TIMEOUT)
    fence.done.set()
    forward.join(TIMEOUT)
    assert not forward.is_alive()
    (error,) = errors
    assert "the send thread failed" in str(error)
    assert isinstance(error.__cause__, ValueError)


def test_staging_on_a_link_a_failed_thread_closed_raises_that_failure(sliced):
    _, handoffs = sliced((1, 1))
    assert not _warm_up(handoffs)
    first = handoffs[0, 0]
    stage = first._outbound.stage

    def closed_meanwhile(outgoing):
        # The send thread fails and closes the links just before staging.
        with first._cv:
            first._fail("send", ValueError("the forward failed on the device"))
        first._outbound.close()
        return stage(outgoing)

    first._outbound.stage = closed_meanwhile
    first.start_forward(8)
    with pytest.raises(RuntimeError, match="the send thread failed") as info:
        first.end_forward(_outgoing(8), 8)
    assert isinstance(info.value.__cause__, ValueError)


def test_a_receives_buffers_come_back_only_after_its_forwards_fence(
    sliced, monkeypatch
):
    # A received tensor reads its host buffer, as an upload in progress does.
    monkeypatch.setattr(pp_dcn_link, "_start_to_device", lambda host, device: host)
    _, handoffs = sliced((1, 1))
    assert not _warm_up(handoffs)
    first, last = handoffs[0, 0], handoffs[1, 0]
    fences = []

    def held():
        fences.append(_HeldFence())
        return fences[-1]

    _fences_of_this_thread(monkeypatch, held)
    sender = _in_thread(_forwards, first, [8] * 4)
    buffers = []

    def forward(rows_per_step):
        last.begin_step(rows_per_step)
        for n in rows_per_step:
            buffers.append(last.start_forward(n)["hidden_states"].data_ptr())
            last.end_forward(None, n)

    forward([8, 8])
    forward([8])
    # Transfers 2 to 4 each hold a buffer of their own: no forward has
    # completed.
    assert len(set(buffers)) == 3
    fences[0].done.set()
    assert _until(lambda: last.landed_through == 2, TIMEOUT)
    # Transfer 2's forward has completed, so transfer 5 takes its buffer.
    forward([8])
    assert buffers[3] == buffers[0]
    for fence in fences:
        fence.done.set()
    _joined(sender)


@pytest.mark.tpu_test
def test_two_one_stage_slices_hand_off_on_a_device():
    # A spawned process holds the device, so later tests that start an
    # engine can open it.
    run_in_isolated_process(_two_one_stage_slices_hand_off_on_a_device, timeout=300)


def _two_one_stage_slices_hand_off_on_a_device():
    import torch_tpu  # noqa: F401

    device = torch.device("tpu")
    # The device runtime starts here, before the links' accept window opens.
    torch.zeros(1, device=device).cpu()
    # The process ends with the test, so nothing is undone.
    monkeypatch = pytest.MonkeyPatch()
    _, handoffs = _build(
        monkeypatch, 2, group=_sliced_group((1, 1), 1, _store()), device=device
    )
    first, last = handoffs[0, 0], handoffs[1, 0]
    rows, count = 16, 6
    results = []

    def closed_on_failure(handoff, run):
        # A failed stage closes its hand-off, so the other one fails too
        # instead of waiting for it.
        try:
            run()
        except BaseException:
            with contextlib.suppress(BaseException):
                handoff.close()
            raise
        handoff.close()

    def run_first():
        first.warmup()
        for g in range(count):
            first.start_forward(rows)
            hidden = torch.full((rows, HIDDEN), float(g), device=device)
            residual = torch.full((rows, HIDDEN), 0.5, device=device)
            first.end_forward({"hidden_states": hidden, "residual": residual}, rows)

    def run_last():
        last.warmup()
        last.begin_step([rows] * count)
        for _ in range(count):
            received = last.start_forward(rows)
            results.append(received["hidden_states"].cpu())
            last.end_forward(None, rows)

    started = [
        _in_thread(closed_on_failure, first, run_first),
        _in_thread(closed_on_failure, last, run_last),
    ]
    for thread, _ in started:
        thread.join(60)
    # Both stages' errors at once: the cause shows next to what it caused.
    errors = [error for _, raised in started for error in raised]
    assert not errors, [(error, error.__cause__) for error in errors]
    assert not any(thread.is_alive() for thread, _ in started)
    for g, hidden in enumerate(results):
        assert torch.equal(hidden, torch.full((rows, HIDDEN), g + 0.5))
