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


@pytest.mark.parametrize(
    "bad",
    [{"nope": 1}, {"log_s": -1}, {"gen2_threshold": -5}, {"untrack_tokens": 1}, 3],
)
def test_parse_rejects(bad):
    with pytest.raises(ValueError):
        engine_gc.parse_config({"engine_gc": bad})


def test_hash_ignored():
    assert "engine_gc" in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS


def test_stats_callback_and_line(monkeypatch):
    t = iter([1.0, 1.5, 2.0, 2.1])
    s = engine_gc.GCStats(clock=lambda: next(t))
    s.callback("start", {"generation": 2})
    s.callback("stop", {"generation": 2})
    s.callback("start", {"generation": 0})
    s.callback("stop", {"generation": 0})
    st = s.take()
    assert st[0] == [1, 0, 1] and st[2][2] == pytest.approx(0.5)
    assert s.n == [0, 0, 0]
    monkeypatch.setattr(gc, "get_freeze_count", lambda: pytest.fail("O(frozen)"))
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


def test_parse_untrack_tokens():
    cfg = engine_gc.parse_config({"engine_gc": {"untrack_tokens": True}})
    assert cfg.untrack_tokens
    assert not engine_gc.parse_config({"engine_gc": {}}).untrack_tokens


def test_untrack_token_lists():
    req = type("R", (), {})()
    req.prompt_token_ids = list(range(1000, 2000))
    req._all_token_ids = req.prompt_token_ids.copy()
    engine_gc.untrack_token_lists(req)
    assert not gc.is_tracked(req.prompt_token_ids)
    assert not gc.is_tracked(req._all_token_ids)
    req._all_token_ids.extend([1, 2, 3])
    assert not gc.is_tracked(req._all_token_ids) and req._all_token_ids[-1] == 3
    req.prompt_token_ids = None
    engine_gc.untrack_token_lists(req)


def test_untracked_lists_are_not_traversed():
    req = type("R", (), {})()
    req.prompt_token_ids = [10**6 + i for i in range(1000)]
    req._all_token_ids = req.prompt_token_ids.copy()
    engine_gc.untrack_token_lists(req)
    gc.collect()
    tracked = {id(o) for o in gc.get_objects()}
    assert id(req.prompt_token_ids) not in tracked
    assert id(req._all_token_ids) not in tracked
    assert sum(req._all_token_ids) == sum(range(10**6, 10**6 + 1000))


def test_install_untrack_tokens_wraps_preprocess_once(monkeypatch):
    from vllm.v1.engine.core import EngineCore

    def prepare(self, request):
        req = type("R", (), {"prompt_token_ids": [5, 6], "_all_token_ids": [5, 6]})()
        return req, 3

    monkeypatch.setattr(EngineCore, "preprocess_add_request", prepare)
    monkeypatch.setattr(EngineCore, "_tpu_untrack_tokens", False, raising=False)
    engine_gc._install_untrack_tokens()
    wrapped = EngineCore.preprocess_add_request
    engine_gc._install_untrack_tokens()
    assert EngineCore.preprocess_add_request is wrapped
    req, wave = EngineCore.preprocess_add_request(None, None)
    assert wave == 3 and not gc.is_tracked(req.prompt_token_ids)
    assert not gc.is_tracked(req._all_token_ids)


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
