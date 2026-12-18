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
"""The pipeline ring's point-to-point hand-off, driven on CPU with a fake
transport.

Every device runs its own event stream in a thread, the way the runner calls
the ring. The fake transport behaves like the runtime's point-to-point path:
a send waits until the matching receive is posted and then copies its data
into the posted tensor, a receive returns at once, and a device reads a
received tensor only once its data has landed. A schedule whose transfers
do not pair therefore times out instead of passing by accident.
"""

import random
import threading
from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.distributed import pp_ring

HIDDEN = 8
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
        """What the device does before a program reads ``tensor``."""
        with self.cv:
            if not self.cv.wait_for(
                lambda: self.landed.get(id(tensor)) is tensor, timeout=TIMEOUT
            ):
                raise TimeoutError("a received tensor never landed")


def _template(side):
    template = {
        "hidden_states": ((HIDDEN,), torch.float32),
        "residual": ((HIDDEN,), torch.float32),
    }
    if side:
        template[SIDE] = ((SIDE_WIDTH,), torch.int32)
    return template


def _build(monkeypatch, stages, columns=1, side=False, depth=2, transport=None):
    """One PPRing per device of ``stages`` stages of ``columns`` devices,
    sharing one fake transport; keyed by (stage, column)."""
    from vllm.distributed import parallel_state

    from vllm_torchtpu.distributed import pcp

    transport = transport or _Transport(stride=columns)
    monkeypatch.setattr(torch.distributed, "isend", transport.isend)
    monkeypatch.setattr(torch.distributed, "irecv", transport.irecv)
    monkeypatch.setattr(pp_ring, "_flush", lambda tensors: None)
    monkeypatch.setattr(pp_ring, "_fence", _Fence)
    read = pp_ring._first_and_last

    def first_and_last(x):
        transport.wait_landed(x)
        return read(x)

    monkeypatch.setattr(pp_ring, "_first_and_last", first_and_last)
    current = {}
    monkeypatch.setattr(
        parallel_state,
        "get_pp_group",
        lambda: SimpleNamespace(
            rank_in_group=current["stage"],
            world_size=stages,
            ranks=[stage * columns + current["column"] for stage in range(stages)],
        ),
    )
    monkeypatch.setattr(
        pcp,
        "get_pcp_group",
        lambda: SimpleNamespace(rank_in_group=current["column"], world_size=columns),
    )
    rings = {}
    for stage in range(stages):
        for column in range(columns):
            current.update(stage=stage, column=column)
            rings[stage, column] = pp_ring.PPRing(
                torch.device("cpu"), MAX_ROWS, _template(side), depth=depth
            )
    return transport, rings


def _forward(ring, transport, received, rows, g, column):
    """One forward: the first stage seeds forward ``g`` with ``g`` plus 100
    per column as hidden states and a residual of 0.5, which every later
    stage must see as part of the sum; later stages add 1. The side tensor
    is seeded by the first stage as a view of a larger table and relayed
    unchanged. Returns what the last stage sees, None elsewhere."""
    side = SIDE in ring.carried
    if ring.rank == 0:
        assert received is None
        h = torch.full((rows, HIDDEN), float(g + 100 * column))
        r = torch.full((rows, HIDDEN), 0.5)
        table = torch.full((MAX_ROWS, SIDE_WIDTH), g, dtype=torch.int32)
        extra = table[:rows]
    else:
        for key in ring.carried:
            transport.wait_landed(received[key])
        assert torch.equal(received["residual"], torch.zeros(rows, HIDDEN))
        h = received["hidden_states"] + 1
        r = received["residual"]
        extra = received[SIDE] if side else None
    if ring.rank == ring.last:
        ring.end_forward(None, rows)
        return h, r, extra
    outgoing = {"hidden_states": h, "residual": r}
    if side:
        outgoing[SIDE] = extra
    ring.end_forward(outgoing, rows)
    return None


def _run_device(ring, transport, steps, results, errors, column):
    """A device's event stream as the runner drives it: each step is the
    padded token count of each of its forwards and whether the runner posts
    its receives first (serving steps) or not (warmup forwards). A step
    without tokens runs nothing."""
    try:
        ring.warmup()
        g = 0
        for rows_per_forward, ahead in steps:
            if not rows_per_forward:
                continue
            if ahead and ring.rank > 0:
                ring.begin_step(rows_per_forward)
            for rows in rows_per_forward:
                received = ring.start_forward(rows)
                out = _forward(ring, transport, received, rows, g, column)
                if out is not None:
                    results.append((column, g, rows, *out))
                g += 1
        ring.close()
    except BaseException as exc:  # reported by the test thread
        errors.append(((ring.rank, column), exc))


def _run(rings, transport, steps, timeout=60):
    results, errors = [], []
    threads = [
        threading.Thread(
            target=_run_device,
            args=(ring, transport, steps, results, errors, column),
            daemon=True,
        )
        for (_, column), ring in rings.items()
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=timeout)
    assert not any(t.is_alive() for t in threads), "a device never finished"
    assert not errors, errors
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
    transport, rings = _build(monkeypatch, stages, side=side)
    steps = _steps(random.Random(stages), 24)
    results = _run(rings, transport, steps)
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
    for (stage, _), ring in rings.items():
        assert ring.transfers == 1 + len(forwards)
        assert ring.forwards == len(forwards)
        assert ring.sent == (len(forwards) if stage < stages - 1 else 0)
        assert ring.posted_through == (1 + len(forwards) if stage > 0 else 0)
        assert ring.landed_through == 1 + len(forwards)


def test_columns_hand_off_to_the_same_column(monkeypatch):
    transport, rings = _build(monkeypatch, stages=3, columns=2, side=True)
    steps = _steps(random.Random(5), 12)
    results = _run(rings, transport, steps)
    _check(results, steps, last=2, columns=2, side=True)
    # Global ranks are stage * 2 + column: every transfer goes two ranks on.
    assert {dst - src for (src, dst, _), _ in transport.sends} == {2}


def test_steps_without_tokens_transfer_nothing(monkeypatch):
    transport, rings = _build(monkeypatch, stages=3)
    results = _run(rings, transport, [([], True)] * 5)
    assert results == []
    # the warmup alone
    assert len(transport.sends) == 2
    for ring in rings.values():
        ring.begin_step([])
        assert ring.transfers == 1 and not ring._posted


def _until(predicate, seconds=5.0):
    for _ in range(int(seconds / 0.01)):
        if predicate():
            return True
        threading.Event().wait(0.01)
    return predicate()


@pytest.mark.parametrize("depth", [1, 2])
def test_a_stage_that_runs_ahead_holds_at_most_depth_forwards(monkeypatch, depth):
    transport, rings = _build(monkeypatch, stages=2, side=True, depth=depth)
    first, second = rings[0, 0], rings[1, 0]
    warmups = [threading.Thread(target=r.warmup, daemon=True) for r in (first, second)]
    for t in warmups:
        t.start()
    for t in warmups:
        t.join(TIMEOUT)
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

    transport, rings = _build(monkeypatch, stages=2, transport=Misrouting())
    errors = []

    def warmup(ring):
        try:
            ring.warmup()
        except RuntimeError as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=warmup, args=(r,), daemon=True) for r in rings.values()
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(TIMEOUT)
    (error,) = errors
    assert "self-test tensor 'hidden_states'" in str(error)
    assert "expected 1.0 from global rank 0" in str(error)
    assert "libtpu" in str(error)


def test_a_transport_that_fails_fails_the_self_test_and_names_libtpu(monkeypatch):
    transport, rings = _build(monkeypatch, stages=2)
    transport.fail_recv = RuntimeError("cross-host receive unsupported")
    with pytest.raises(RuntimeError, match="self-test failed.*libtpu") as info:
        rings[1, 0].warmup()
    assert "unsupported" in str(info.value.__cause__)


def _outgoing(rows):
    return {
        "hidden_states": torch.zeros(rows, HIDDEN),
        "residual": torch.zeros(rows, HIDDEN),
    }


def test_a_send_failure_surfaces_on_the_next_call(monkeypatch):
    transport, rings = _build(monkeypatch, stages=2)
    first = rings[0, 0]
    transport.fail_send = ValueError("ring down")
    first.start_forward(8)
    first.end_forward(_outgoing(8), 8)
    assert _until(lambda: first._error is not None)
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
    _, rings = _build(monkeypatch, stages=2)
    second = rings[1, 0]
    second.begin_step([16])
    with pytest.raises(RuntimeError, match="posted for 16 rows"):
        second.start_forward(8)


def test_receives_posted_for_forwards_that_never_ran_are_reported(monkeypatch):
    _, rings = _build(monkeypatch, stages=2)
    second = rings[1, 0]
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
    transport, rings = _build(monkeypatch, stages=2, transport=_Gated())
    second = rings[1, 0]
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
    assert poster is not threading.current_thread() and poster.name == "pp-ring-post"
    assert second.start_forward(8)["hidden_states"].shape == (8, HIDDEN)
    second.close()
    assert not poster.is_alive()


class _Watched(_Transport):
    """Records, with each receive posted, the last transfer whose forward
    on ``ring`` had completed by then."""

    def __init__(self):
        super().__init__()
        self.ring = None
        self.landed_at_post = []

    def irecv(self, tensor, src, tag):
        transfer, index = divmod(tag, len(self.ring.carried))
        self.landed_at_post.append((transfer, index, self.ring.landed_through))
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
    """Makes every fence the ring records a _HeldFence; returns them in the
    order they are recorded."""
    fences = []

    def record_fence():
        fences.append(_HeldFence())
        return fences[-1]

    monkeypatch.setattr(pp_ring, "_fence", record_fence)
    return fences


@pytest.mark.parametrize("side", [False, True], ids=["activations", "with_side"])
def test_a_step_of_many_forwards_keeps_seven_receives_outstanding(monkeypatch, side):
    transport, rings = _build(monkeypatch, stages=2, side=side, transport=_Watched())
    fences = _hold_fences(monkeypatch)
    second = transport.ring = rings[1, 0]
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
    transport, rings = _build(monkeypatch, stages=2, transport=_Watched())
    fences = _hold_fences(monkeypatch)
    second = transport.ring = rings[1, 0]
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
    _, rings = _build(monkeypatch, stages=2)
    fences = _hold_fences(monkeypatch)
    second = rings[1, 0]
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
    _, rings = _build(monkeypatch, stages=2)
    second = rings[1, 0]
    second.begin_step([8] * 9)
    assert _until(lambda: second.posted_through == 7)
    poster = second._post_thread
    second.close()
    assert not poster.is_alive() and not second._to_post
    assert [landing.cancelled() for *_, landing in second._posted] == (
        [False] * 7 + [True] * 2
    )


def test_a_post_failure_surfaces_on_the_forward_that_waits_for_it(monkeypatch):
    transport, rings = _build(monkeypatch, stages=2)
    second = rings[1, 0]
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
    _, rings = _build(monkeypatch, stages=2)
    second = rings[1, 0]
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


def test_the_hbm_reserve_covers_every_buffer_the_ring_holds():
    row = HIDDEN * torch.float32.itemsize
    side_row = SIDE_WIDTH * torch.int32.itemsize
    zero_rows = sum(BUCKETS)
    # depth queued plus one held outgoing forward, seven landing tensors of
    # the widest carried tensor, and a zero residual per bucket
    assert pp_ring.hbm_reserve_bytes(MAX_ROWS, _template(False), 2, zero_rows) == (
        (2 + 1) * MAX_ROWS * row + 7 * MAX_ROWS * row + zero_rows * row
    )
    assert pp_ring.hbm_reserve_bytes(MAX_ROWS, _template(True), 3, zero_rows) == (
        (3 + 1) * MAX_ROWS * (row + side_row) + 7 * MAX_ROWS * row + zero_rows * row
    )
    # without a residual in the template there is no zero residual to hold
    hidden_only = {"hidden_states": ((HIDDEN,), torch.float32)}
    assert pp_ring.hbm_reserve_bytes(MAX_ROWS, hidden_only, 1, zero_rows) == (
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
    assert pp_ring.ring_receives_posted(stages, depth, carried) == posted


def test_a_ring_deeper_than_the_receive_flags_is_refused(monkeypatch):
    with pytest.raises(ValueError, match="at most 8 receives can be outstanding"):
        _build(monkeypatch, stages=4, side=True, depth=3)
    _build(monkeypatch, stages=4, side=True, depth=2)
    _build(monkeypatch, stages=2, side=True, depth=10)


def test_rows_beyond_the_hand_off_are_refused(monkeypatch):
    _, rings = _build(monkeypatch, stages=2)
    with pytest.raises(RuntimeError, match="1 to 64"):
        rings[1, 0].begin_step([MAX_ROWS + 1])


def test_a_forward_that_drops_a_side_tensor_is_refused(monkeypatch):
    _, rings = _build(monkeypatch, stages=3, side=True)
    first = rings[0, 0]
    first.start_forward(8)
    with pytest.raises(RuntimeError, match=f"no \\['{SIDE}'\\]"):
        first.end_forward(_outgoing(8), 8)


def test_push_settle_and_step_do_nothing(monkeypatch):
    transport, rings = _build(monkeypatch, stages=3)
    for ring in rings.values():
        with ring.step():
            ring.push()
            ring.settle()
        ring.close()
        assert ring.transfers == 0
        assert ring.drain_before_handoff is False
    assert transport.sends == [] and transport.posted == {}


def test_the_first_and_last_stage_post_and_send_only_what_they_must(monkeypatch):
    transport, rings = _build(monkeypatch, stages=3)
    assert (rings[0, 0].prev, rings[0, 0].next) == (None, 1)
    assert (rings[1, 0].prev, rings[1, 0].next) == (0, 2)
    assert (rings[2, 0].prev, rings[2, 0].next) == (1, None)
    rings[0, 0].begin_step([16])
    assert transport.posted == {}


def test_tags_differ_per_transfer_and_tensor():
    ring = SimpleNamespace(carried=("hidden_states", SIDE))
    tags = {
        pp_ring.PPRing._tag(ring, transfer, index)
        for transfer in range(1, 100)
        for index in range(2)
    }
    assert len(tags) == 198
    assert pp_ring.PPRing._tag(ring, pp_ring._TAG_SPAN, 0) == 0


def test_the_hand_off_always_carries_hidden_states_and_residual(monkeypatch):
    _build(monkeypatch, stages=2)
    with pytest.raises(ValueError, match="hidden_states and residual"):
        pp_ring.PPRing(
            torch.device("cpu"),
            MAX_ROWS,
            {
                "hidden_states": ((HIDDEN,), torch.float32),
                "other": ((HIDDEN,), torch.float32),
            },
        )
    with pytest.raises(ValueError, match="depth of at least 1"):
        pp_ring.PPRing(torch.device("cpu"), MAX_ROWS, _template(False), depth=0)


# The ring moves wide bfloat16 activations byte for byte across unaligned row
# counts, and TPU_PP_RING_VERIFY verifies it on hardware by digesting sampled
# transfers on both ends.

WIDE_WIDTH = 10240


def test_the_ring_delivers_wide_bfloat16_bytes_unchanged(monkeypatch):
    """What stage 1 receives is bit for bit the sum stage 0 handed on, for
    wide bfloat16 activations at unaligned row counts: the same tensor the wave
    delivers (its padded buffer's first ``rows`` rows), so the next stage's
    forward sees identical inputs under either hand-off."""
    import sys

    module = sys.modules[__name__]
    template = {
        "hidden_states": ((WIDE_WIDTH,), torch.bfloat16),
        "residual": ((WIDE_WIDTH,), torch.bfloat16),
    }
    monkeypatch.setattr(module, "_template", lambda side: dict(template))
    transport, rings = _build(monkeypatch, stages=2)
    sender, receiver = rings[0, 0], rings[1, 0]
    gen = torch.Generator().manual_seed(7)
    rows_list = [13, 64, 37]
    sent = []
    got = []

    def run_sender():
        sender.warmup()
        for rows in rows_list:
            assert sender.start_forward(rows) is None
            h = torch.randn((rows, WIDE_WIDTH), generator=gen).to(torch.bfloat16)
            r = torch.zeros_like(h)
            sent.append(h + r)
            sender.end_forward({"hidden_states": h, "residual": r}, rows)
        sender.close()

    def run_receiver():
        receiver.warmup()
        receiver.begin_step(rows_list)
        for rows in rows_list:
            received = receiver.start_forward(rows)
            transport.wait_landed(received["hidden_states"])
            got.append(received["hidden_states"].clone())
            receiver.end_forward(None, rows)
        receiver.close()

    threads = [
        threading.Thread(target=f, daemon=True) for f in (run_sender, run_receiver)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=TIMEOUT)
    assert not any(t.is_alive() for t in threads)
    assert len(got) == len(sent) == len(rows_list)
    for a, b, rows in zip(sent, got, rows_list):
        assert b.shape == (rows, WIDE_WIDTH) and b.dtype == torch.bfloat16
        assert torch.equal(a.view(torch.int16), b.view(torch.int16))
        # the wave's view of the same forward: its padded buffer's first rows
        padded = torch.cat(
            [a, torch.zeros((MAX_ROWS - rows, WIDE_WIDTH), dtype=a.dtype)]
        )
        assert torch.equal(padded[:rows].view(torch.int16), b.view(torch.int16))
    # only the forward's own rows travel (the wave pads every launch)
    assert [rows for _, rows in transport.sends[1:]] == rows_list


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_the_digest_tells_tensors_apart(dtype):
    gen = torch.Generator().manual_seed(3)
    x = torch.randn((48, 96), generator=gen).to(dtype)
    same = x.clone()
    assert pp_ring.activation_digest(x) == pp_ring.activation_digest(same)
    # one flipped bit changes the word sum
    flipped = pp_ring.activation_digest(x, flip=True)
    assert flipped[0] != pp_ring.activation_digest(x)[0]
    # two rows swapped keep the word sum and change the row-weighted sum
    swapped = x.clone()
    swapped[[3, 17]] = x[[17, 3]]
    a, b = pp_ring.activation_digest(x), pp_ring.activation_digest(swapped)
    assert a[0] == b[0] and a[1] != b[1]
    # two columns swapped change the column-weighted sum
    cols = x.clone()
    cols[:, [5, 60]] = x[:, [60, 5]]
    c = pp_ring.activation_digest(cols)
    assert a[0] == c[0] and a[2] != c[2]
    # flip digests a copy: the tensor itself is unchanged
    assert torch.equal(x, same)


def _verify_lines(records):
    """{(kind, link, transfer): digest} from the verify log lines."""
    out = {}
    for msg in records:
        if not msg.startswith("PP ring verify ") or "digest failed" in msg:
            continue
        parts = msg.split()
        kind, link, transfer = parts[3], parts[7], int(parts[9])
        key = (kind, link, transfer)
        assert key not in out, f"duplicate verify key {key}"
        out[key] = parts[13]
    return out


def _run_verified(
    monkeypatch, stages, verify, mutant=-1, period=2, columns=1, return_rings=False
):
    monkeypatch.setenv("TPU_PP_RING_VERIFY", str(verify))
    monkeypatch.setenv("TPU_PP_RING_VERIFY_MUTANT", str(mutant))
    monkeypatch.setattr(pp_ring, "_VERIFY_PERIOD", period)
    lines = []
    real_info = pp_ring.logger.info

    def info(fmt, *args, **kwargs):
        if isinstance(fmt, str) and fmt.startswith("PP ring verify"):
            lines.append(fmt % args)
        return real_info(fmt, *args, **kwargs)

    monkeypatch.setattr(pp_ring.logger, "info", info)
    transport, rings = _build(monkeypatch, stages, columns=columns)
    # A device reads a received tensor only once its data has landed (the
    # runtime orders the read after the copy); the fake transport's receive
    # returns at once, so the digest waits as the device would.
    digest = pp_ring.activation_digest

    def landed_digest(x, flip=False):
        with transport.cv:
            received = id(x) in transport.landed or any(
                t is x for t in transport.posted.values()
            )
        if received:
            transport.wait_landed(x)
        return digest(x, flip=flip)

    monkeypatch.setattr(pp_ring, "activation_digest", landed_digest)
    steps = [
        ([16, 8], True),
        ([32], True),
        ([], True),
        ([64, 16, 8], True),
        ([8], False),
    ]
    results = _run(rings, transport, steps)
    _check(results, steps, stages - 1, columns=columns)
    parsed = _verify_lines(lines)
    return (parsed, rings) if return_rings else parsed


def _pairs(lines):
    """Per directed global link ``src->dst``: matching and mismatching transfers."""
    links = {}
    for (kind, link, transfer), digest in lines.items():
        if kind != "send":
            continue
        recv = lines.get(("recv", link, transfer))
        assert recv is not None, f"transfer {transfer} logged by sender {link} only"
        ok, bad = links.get(link, (0, 0))
        links[link] = (ok + (recv == digest), bad + (recv != digest))
    return links


def test_verify_pairs_every_sampled_transfer_and_they_match(monkeypatch):
    lines = _run_verified(monkeypatch, stages=3, verify=3)
    links = _pairs(lines)
    # transfers 2, 4, 6 (period 2, three checks per end) on both links
    assert links == {"0->1": (3, 0), "1->2": (3, 0)}
    assert {t for (_, _, t) in lines} == {2, 4, 6}


def test_verify_pairs_distinct_links_across_pcp_columns(monkeypatch):
    lines = _run_verified(monkeypatch, stages=3, columns=2, verify=3)
    assert _pairs(lines) == {
        "0->2": (3, 0),
        "2->4": (3, 0),
        "1->3": (3, 0),
        "3->5": (3, 0),
    }
    # Distinct columns carry different data on the same stage and transfer.
    assert lines["send", "0->2", 2] != lines["send", "1->3", 2]


@pytest.mark.parametrize(
    "mutant,expected",
    [
        # Last stage (recv only): link 1->2 mismatches while link 0->1 matches.
        (2, {"0->1": (3, 0), "1->2": (0, 3)}),
        # Intermediate stage (both recv and send): only recv flips, so link 0->1
        # mismatches while outgoing link 1->2 still matches.
        (1, {"0->1": (0, 3), "1->2": (3, 0)}),
    ],
)
def test_verify_mutant_fails_only_its_incoming_link(monkeypatch, mutant, expected):
    lines = _run_verified(monkeypatch, stages=3, verify=3, mutant=mutant)
    assert _pairs(lines) == expected


def test_verify_off_logs_nothing(monkeypatch):
    assert _run_verified(monkeypatch, stages=3, verify=0) == {}


def test_a_failing_digest_turns_verification_off_and_serving_goes_on(monkeypatch):
    calls = 0

    def boom(*_a, **_k):
        nonlocal calls
        calls += 1
        raise RuntimeError("no bitcast on this device")

    monkeypatch.setattr(pp_ring, "activation_digest", boom)
    lines, rings = _run_verified(monkeypatch, stages=3, verify=3, return_rings=True)
    assert lines == {}
    # Each rank stops verifying on its first digest failure (at most one call
    # per end that could race, and both counters are cleared to 0).
    assert 3 <= calls <= 4
    assert all(r._verify_sends == 0 and r._verify_recvs == 0 for r in rings.values())


def test_every_device_logs_that_its_self_test_passed(monkeypatch):
    lines = []
    real_info = pp_ring.logger.info

    def info(fmt, *args, **kwargs):
        if isinstance(fmt, str) and "self-test passed" in fmt:
            lines.append(fmt % args)
        return real_info(fmt, *args, **kwargs)

    monkeypatch.setattr(pp_ring.logger, "info", info)
    transport, rings = _build(monkeypatch, stages=3)
    _run(rings, transport, [([8], True)])
    assert sorted(lines) == [
        "PP ring rank 0: hand-off self-test passed (from None, to 1)",
        "PP ring rank 1: hand-off self-test passed (from 0, to 2)",
        "PP ring rank 2: hand-off self-test passed (from 1, to None)",
    ]
