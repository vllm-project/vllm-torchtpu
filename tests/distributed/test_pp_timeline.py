# SPDX-License-Identifier: Apache-2.0
"""VLLM_TPU_PP_TIMELINE: one PPTL line per sampled forward once every moment
the stage records has arrived, from any thread, in any order."""

import sys
import threading
import types

import pytest

from vllm_torchtpu.distributed import pp_timeline


def test_parse():
    assert pp_timeline.parse("") == (0, 0)
    assert pp_timeline.parse("0") == (0, 0)
    assert pp_timeline.parse("100") == (100, 100)
    assert pp_timeline.parse("5000:400") == (5000, 400)
    for bad in ("10:0", "10:11", "-1", "0:0:"):
        with pytest.raises(ValueError):
            pp_timeline.parse(bad)


def _lines(monkeypatch):
    lines = []
    monkeypatch.setattr(
        pp_timeline.logger, "info", lambda fmt, *args: lines.append(fmt % args)
    )
    return lines


@pytest.mark.parametrize(
    "rank,need",
    [
        (0, ("recv", "fwd0", "disp", "free", "end", "credit", "land")),
        (3, ("recv", "post", "fwd0", "disp", "free", "end", "credit", "land")),
        (7, ("recv", "post", "fwd0", "disp", "free", "end", "reply")),
    ],
)
def test_record_logs_once_complete(monkeypatch, rank, need):
    lines = _lines(monkeypatch)
    tl = pp_timeline.Timeline(rank, 7, period=10, window=2)
    # Out of window: nothing is kept.
    for field in need:
        tl.set(13, field, 1)
    assert not lines and not tl._records
    # In window, fields arrive out of order; the line appears with the last.
    for i, field in enumerate(reversed(need)):
        assert not lines
        tl.set(21, field, 100 + i, rows=6400)
    assert len(lines) == 1
    line = lines[0]
    assert line.startswith(f"PPTL r={rank} k=21 rows=6400 ")
    for field in need:
        assert f" {field}=" in line
    # The first value of a field stands.
    assert tl._records == {}
    tl.set(21, "end", 5)
    assert len(lines) == 1


def test_stale_records_are_dropped(monkeypatch):
    _lines(monkeypatch)
    tl = pp_timeline.Timeline(3, 7, period=10, window=10)
    for k in range(500):
        tl.set(k, "recv", k)
    assert 0 < len(tl._records) <= 4 * tl.window + 64
    assert max(tl._records) == 499


def test_watch_stamps_from_the_thread(monkeypatch):
    lines = _lines(monkeypatch)
    released = threading.Event()

    class FakeEvent:
        def record(self):
            pass

        def synchronize(self):
            released.wait(5)

    streams = types.ModuleType("torch_tpu._internal.stream.streams")
    streams.TpuEvent = FakeEvent
    for name in ("torch_tpu", "torch_tpu._internal", "torch_tpu._internal.stream"):
        monkeypatch.setitem(
            sys.modules, name, sys.modules.get(name) or types.ModuleType(name)
        )
    monkeypatch.setitem(sys.modules, "torch_tpu._internal.stream.streams", streams)
    tl = pp_timeline.Timeline(7, 7, period=4, window=4)
    for field in ("recv", "post", "fwd0", "disp", "reply"):
        tl.set(5, field, 1)
    tl.watch(5, "free")
    tl.watch(5, "end")
    assert not lines
    released.set()
    for _ in range(100):
        if lines:
            break
        threading.Event().wait(0.02)
    assert len(lines) == 1 and " free=" in lines[0] and " end=" in lines[0]


def test_reply_covers_the_step(monkeypatch):
    lines = _lines(monkeypatch)
    tl = pp_timeline.Timeline(7, 7, period=100, window=100)
    monkeypatch.setattr(pp_timeline, "_timeline", tl)
    for k in (8, 9):
        for field in ("recv", "post", "fwd0", "disp", "free", "end"):
            tl.set(k, field, 1)
    pp_timeline.reply(8, 9)
    assert [line.split()[2] for line in lines] == ["k=8", "k=9"]
