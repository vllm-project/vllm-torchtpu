"""TPU_AUTO_PROFILE_*: the step window that starts and stops a worker trace
without a /start_profile call."""

import pytest

from vllm_torchtpu.worker import auto_profile


class _Calls:
    def __init__(self):
        self.events = []

    def start(self):
        self.events.append("start")

    def stop(self):
        self.events.append("stop")


def _run(window, tokens_per_step):
    seen = []
    for n in tokens_per_step:
        window.before_step(n)
        seen.append((window.steps, window.active))
    return seen


def test_window_covers_the_requested_steps():
    calls = _Calls()
    window = auto_profile.AutoProfileWindow(3, 2, calls.start, calls.stop)
    seen = _run(window, [8] * 6)
    # Started before step 3, stopped before step 5: steps 3 and 4 are traced.
    assert seen == [
        (1, False),
        (2, False),
        (3, True),
        (4, True),
        (5, False),
        (5, False),
    ]
    assert calls.events == ["start", "stop"]
    assert window.done


def test_empty_steps_do_not_count():
    calls = _Calls()
    window = auto_profile.AutoProfileWindow(2, 1, calls.start, calls.stop)
    _run(window, [0, 4, 0, 0, 4, 0, 4])
    assert window.steps == 3
    assert calls.events == ["start", "stop"]


def test_runs_once():
    calls = _Calls()
    window = auto_profile.AutoProfileWindow(1, 1, calls.start, calls.stop)
    _run(window, [1] * 10)
    assert calls.events == ["start", "stop"]


def test_a_start_failure_turns_the_window_off():
    def boom():
        raise RuntimeError("no profiler")

    calls = _Calls()
    window = auto_profile.AutoProfileWindow(1, 3, boom, calls.stop)
    _run(window, [1] * 5)
    assert window.done and not window.active
    assert calls.events == []


def test_a_stop_failure_leaves_the_window_done():
    def boom():
        raise RuntimeError("merge failed")

    calls = _Calls()
    window = auto_profile.AutoProfileWindow(1, 1, calls.start, boom)
    _run(window, [1] * 4)
    assert window.done and not window.active
    assert calls.events == ["start"]


@pytest.mark.parametrize("start_step, num_steps", [(0, 5), (5, 0), (-1, 3)])
def test_rejects_an_empty_window(start_step, num_steps):
    calls = _Calls()
    with pytest.raises(ValueError):
        auto_profile.AutoProfileWindow(start_step, num_steps, calls.start, calls.stop)
