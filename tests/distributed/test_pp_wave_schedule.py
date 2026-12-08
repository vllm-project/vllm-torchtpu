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
"""Collectives scheduled after a forward run in lockstep on every pipeline stage."""

import random
import threading

import pytest

from .test_pp_wave import BUCKETS, SETTLE, _build_stages, _template


class _Exchange:
    """A fake collective: completes when every stage issued the same call number."""

    def __init__(self, size):
        self.size = size
        self.count = [0] * size
        self.calls = {}
        self.cv = threading.Condition()

    def call(self, rank, key, done):
        with self.cv:
            pos = self.count[rank]
            self.calls[rank, pos] = (key, done)
            self.count[rank] += 1
            self.cv.notify_all()
            if not self.cv.wait_for(lambda: all(c > pos for c in self.count), 20):
                raise TimeoutError(f"rank {rank} exchange {pos} never paired")
            return [self.calls[r, pos] for r in range(self.size)]


def _run_stage(wave, events, marks, exchange, seen, errors):
    """Forwards and pushes; each marked forward schedules one exchange per stage."""
    try:
        wave.warmup()
        g = 0
        state = {"done": 0}
        for ev in events:
            if ev is None:
                wave.push()
                continue
            if ev == SETTLE:
                wave.settle()
                continue
            wave.start_forward(ev)
            out = (
                None
                if wave.rank == wave.last
                else {"hidden_states": _zeros(ev), "residual": _zeros(ev)}
            )
            wave.end_forward(out, ev)
            state["done"] = g + 1
            if g in marks:

                def fn(key=g):
                    got = exchange.call(wave.rank, key, state["done"])
                    seen.append((wave.rank, key, got))

                wave.schedule_after_forward(wave.forwards - 1, fn)
            g += 1
    except BaseException as exc:  # reported by the test thread
        errors.append((wave.rank, exc))


def _zeros(rows):
    import torch

    return torch.zeros(rows, 8)


def _events(rng, forwards, stages, bursts=3):
    events = []
    for _ in range(bursts):
        dispatched = 0
        for _ in range(forwards):
            events.append(rng.choice(BUCKETS))
            dispatched += 1
            if rng.random() < 0.4:
                waited = rng.randint(max(1, dispatched - stages), dispatched)
                need = max(stages - 2 - (dispatched - waited), 0)
                events.extend([None] * need)
                dispatched += need
        events.extend([None] * (stages - 2))
        events.append(SETTLE)
    return events


@pytest.mark.parametrize("size", [2, 4, 8])
@pytest.mark.parametrize("seed", [1, 7])
def test_scheduled_exchanges_pair_and_follow_their_forward(monkeypatch, size, seed):
    _, waves = _build_stages(monkeypatch, _template(False), size=size)
    rng = random.Random(seed)
    events = _events(rng, 10, size)
    forwards = sum(1 for e in events if e is not None and e != SETTLE)
    # Includes each burst's last forward, which only the settle can carry.
    marks = set(rng.sample(range(forwards), 6)) | {9, 19, forwards - 1}
    exchange = _Exchange(size)
    seen, errors = [], []
    threads = [
        threading.Thread(
            target=_run_stage,
            args=(w, events, marks, exchange, seen, errors),
            daemon=True,
        )
        for w in waves
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert not any(t.is_alive() for t in threads), "a stage never finished"
    assert not errors, errors
    assert len(seen) == size * len(marks)
    for _, key, got in seen:
        # Every stage issued the same exchange, after finishing that forward.
        assert {k for k, _ in got} == {key}
        assert all(done >= key + 1 for _, done in got)
    assert all(not w.scheduled for w in waves)


def test_a_closed_burst_runs_the_exchange_at_once(monkeypatch):
    _, waves = _build_stages(monkeypatch, _template(False), size=2)
    ran = []
    waves[0].schedule_after_forward(0, lambda: ran.append(1))
    assert ran == [1]


def test_only_finished_forwards_can_be_scheduled(monkeypatch):
    _, waves = _build_stages(monkeypatch, _template(False), size=2)
    wave = waves[0]
    wave.burst_open = True
    wave.forwards = 2
    with pytest.raises(ValueError, match="not a finished forward"):
        wave.schedule_after_forward(2, lambda: None)
    wave.burst_launches = 9
    with pytest.raises(RuntimeError, match="already passed"):
        wave.schedule_after_forward(0, lambda: None)
