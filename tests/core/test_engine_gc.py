# SPDX-License-Identifier: Apache-2.0
import gc

import pytest

from vllm_torchtpu.core import engine_gc
from vllm_torchtpu.runner.utils import HASH_IGNORED_ADDITIONAL_CONFIG_KEYS
from vllm_torchtpu.tracing import host_trace as ht
from vllm_torchtpu.tracing.host_trace_hooks import install_gc_spans


def test_parse_absent_and_defaults():
    assert engine_gc.parse_config(None) is None
    assert engine_gc.parse_config({"x": 1}) is None
    assert engine_gc.parse_config({"engine_gc": False}) is None
    cfg = engine_gc.parse_config({"engine_gc": {}})
    assert cfg == engine_gc.EngineGCConfig() and not cfg.freezes
    cfg = engine_gc.parse_config(
        {"engine_gc": {"freeze_every_s": 60, "gen2_threshold": 100, "log_s": 30}}
    )
    assert cfg.freezes and cfg.gen2_threshold == 100 and cfg.log_s == 30.0


@pytest.mark.parametrize("bad", [{"nope": 1}, {"log_s": -1}, {"gen2_threshold": -5}, 3])
def test_parse_rejects(bad):
    with pytest.raises(ValueError):
        engine_gc.parse_config({"engine_gc": bad})


def test_hash_ignored():
    assert "engine_gc" in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS


def test_stats_callback_and_line():
    t = iter([1.0, 1.5, 2.0, 2.1])
    s = engine_gc.GCStats(clock=lambda: next(t))
    s.callback("start", {"generation": 2})
    s.callback("stop", {"generation": 2})
    s.callback("start", {"generation": 0})
    s.callback("stop", {"generation": 0})
    st = s.take()
    assert st[0] == [1, 0, 1] and st[2][2] == pytest.approx(0.5)
    assert s.n == [0, 0, 0]
    line = engine_gc.format_line(60, st, 3)
    assert "gen2 1 (0.50 s, max 0.50 s)" in line and "freezes 3" in line and "rss" in line


def test_freeze_now_moves_to_permanent():
    before = gc.get_freeze_count()
    keep = [[i] for i in range(1000)]
    try:
        engine_gc.freeze_now()
        assert gc.get_freeze_count() >= before + 1000
    finally:
        gc.unfreeze()
    del keep


def test_install_threshold_and_callback(monkeypatch):
    class C:
        additional_config = {"engine_gc": {"gen2_threshold": 123, "log_s": 0}}

    old = gc.get_threshold()
    n_cb = len(gc.callbacks)
    try:
        cfg = engine_gc.install(C())
        assert cfg.gen2_threshold == 123 and gc.get_threshold()[2] == 123
        assert len(gc.callbacks) == n_cb + 1
    finally:
        gc.set_threshold(*old)
        del gc.callbacks[n_cb:]
    assert engine_gc.install(type("D", (), {"additional_config": {}})()) is None


def test_host_trace_gc_span():
    cfg = ht.parse_config({"host_trace": {"gc": True, "period_s": 0, "min_dur_us": 0}})
    assert cfg.gc
    lines = []
    clock = iter(range(0, 10**9, 7000))
    tr = ht.HostTracer(cfg, pid="P-sched", main_tid="loop",
                       clock=lambda: next(clock), write=lambda fd, b: lines.append(b.decode()))
    cb = install_gc_spans(tr)
    try:
        cb("start", {"generation": 2})
        cb("stop", {"generation": 2})
    finally:
        gc.callbacks.remove(cb)
    assert any("name=P.gc.g2 " in ln and "tid=gc" in ln for ln in lines)
