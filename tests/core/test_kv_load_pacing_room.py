# SPDX-License-Identifier: Apache-2.0
"""The KV-holding bound of core/kv_load_pacing.py: held_requests and load_room."""

from types import SimpleNamespace

import pytest

try:
    from vllm_torchtpu.core import kv_load_pacing as klp
except ImportError:
    pytest.skip("needs Q38_FORM=b1", allow_module_level=True)
from vllm.v1.request import RequestStatus


@pytest.fixture
def knobs():
    """Sets the lookahead / held cap for one test and puts the unset state
    (no bound) back."""

    def set_knobs(lookahead=-1, max_held=0):
        klp.set_lookahead(lookahead)
        klp.set_max_held(max_held)

    yield set_knobs
    set_knobs()


def _req(status=RequestStatus.WAITING, computed=0):
    return SimpleNamespace(status=status, num_computed_tokens=computed)


def _sched(running, waiting, skipped=(), seqs=96):
    return SimpleNamespace(
        running=[object()] * running,
        waiting=list(waiting),
        skipped_waiting=list(skipped),
        scheduler_config=SimpleNamespace(max_num_seqs=seqs),
    )


def test_held_counts_loads_in_flight_and_landed_waiting_requests():
    loading = RequestStatus.WAITING_FOR_REMOTE_KVS
    s = _sched(
        10,
        [_req(), _req(computed=64189), _req(loading)],
        skipped=[_req(loading), _req(loading), _req()],
    )
    assert klp.held_requests(s) == 4


def test_held_reads_the_kv_holding_queue():
    loading = RequestStatus.WAITING_FOR_REMOTE_KVS
    s = SimpleNamespace(
        running=[],
        waiting=[_req()],
        kv_holding_waiting=[_req(loading)] * 3 + [_req(computed=10)],
        scheduler_config=SimpleNamespace(max_num_seqs=8),
    )
    assert klp.held_requests(s) == 4


def test_held_reads_waiting_alone_without_a_skipped_queue():
    s = SimpleNamespace(
        running=[],
        waiting=[_req(RequestStatus.WAITING_FOR_REMOTE_KVS), _req()],
        scheduler_config=SimpleNamespace(max_num_seqs=8),
    )
    assert klp.held_requests(s) == 1


@pytest.mark.parametrize(
    "running,held,room",
    [(96, 15, True), (96, 16, False), (80, 31, True), (80, 32, False)],
)
def test_room_is_seats_plus_lookahead(knobs, running, held, room):
    s = _sched(running, [])
    knobs(lookahead=klp.LOOKAHEAD)
    assert klp.LOOKAHEAD == 16
    assert klp.load_room(s, held) is room


def test_room_unbounded_with_neither_knob_set(knobs):
    """Unset lookahead and held cap: every load has room (the scheduler as
    with the per-pass cap alone), and the queues are not scanned."""
    loading = RequestStatus.WAITING_FOR_REMOTE_KVS
    assert not klp.bound_active()
    assert klp.load_room(_sched(96, [], seqs=96), 500)
    assert klp.load_room(_sched(128, [_req(loading)] * 300, seqs=128))
    assert klp.load_room(SimpleNamespace())
    knobs(lookahead=0)
    assert klp.bound_active()
    assert not klp.load_room(_sched(96, [], seqs=96), 0)


def test_room_counts_the_queues_when_not_given(knobs):
    knobs(lookahead=klp.LOOKAHEAD)
    loading = RequestStatus.WAITING_FOR_REMOTE_KVS
    s = _sched(100, [_req(loading)] * 11, seqs=96)
    assert klp.load_room(s)
    s = _sched(100, [_req(loading)] * 12, seqs=96)
    assert not klp.load_room(s)


@pytest.mark.parametrize(
    "lookahead,running,held,room",
    [(0, 120, 7, True), (0, 120, 8, False), (8, 128, 7, True), (8, 128, 8, False)],
)
def test_room_follows_the_lookahead_knob(knobs, lookahead, running, held, room):
    """VLLM_TPU_KV_LOAD_LOOKAHEAD at 128 seats: the bound is max_num_seqs plus
    the knob; control: 16 lets the 8-held step through."""
    s = _sched(running, [], seqs=128)
    knobs(lookahead=lookahead)
    assert klp.load_room(s, held) is room
    knobs(lookahead=klp.LOOKAHEAD)
    assert klp.load_room(s, held)


@pytest.mark.parametrize(
    "running,held,room",
    [(40, 23, True), (40, 24, False), (120, 23, True), (128, 16, False)],
)
def test_room_caps_the_held_requests(knobs, running, held, room):
    """VLLM_TPU_KV_LOAD_MAX_HELD=24 with lookahead 16 at 128 seats: 24 held
    stop loads at any running count, and the seats-plus-lookahead bound still
    holds at 128 running; control: the cap unset, 40 running let 24 and more
    through."""
    s = _sched(running, [], seqs=128)
    knobs(lookahead=klp.LOOKAHEAD, max_held=24)
    assert klp.load_room(s, held) is room
    knobs(lookahead=klp.LOOKAHEAD)
    assert klp.load_room(_sched(40, [], seqs=128), 24)
    assert klp.load_room(_sched(40, [], seqs=128), 100)


def test_held_cap_alone_without_the_lookahead(knobs):
    """VLLM_TPU_KV_LOAD_MAX_HELD=24 with the lookahead unset: only the held
    count bounds loads, whatever the running count."""
    knobs(max_held=24)
    assert klp.load_room(_sched(500, [], seqs=128), 23)
    assert not klp.load_room(_sched(10, [], seqs=128), 24)
