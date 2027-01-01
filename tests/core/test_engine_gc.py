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
import gc
from types import SimpleNamespace

import pytest

from vllm_torchtpu import envs
from vllm_torchtpu.core import compact_prompt_tokens as cpt
from vllm_torchtpu.core import engine_gc
from vllm_torchtpu.runner.utils import (
    ENGINE_GC_KEY,
    HASH_IGNORED_ADDITIONAL_CONFIG_KEYS,
)


def test_parse_absent_and_defaults():
    assert engine_gc.parse_config(None) is None
    assert engine_gc.parse_config({"x": 1}) is None
    assert engine_gc.parse_config({"engine_gc": False}) is None
    # VllmConfig.additional_config may be a non-Mapping SupportsHash object.
    assert (
        engine_gc.parse_config(SimpleNamespace(compute_hash=lambda: "custom")) is None
    )
    cfg_true = engine_gc.parse_config({"engine_gc": True})
    assert cfg_true == engine_gc.EngineGCConfig() and not cfg_true.freezes
    cfg = engine_gc.parse_config({"engine_gc": {}})
    assert cfg is not None and cfg == engine_gc.EngineGCConfig() and not cfg.freezes
    cfg = engine_gc.parse_config(
        {"engine_gc": {"freeze_every_s": 60, "gen2_threshold": 100, "log_s": 30}}
    )
    assert cfg is not None
    assert cfg.freezes and cfg.gen2_threshold == 100 and cfg.log_s == 30.0


@pytest.mark.parametrize(
    "bad",
    [
        {"nope": 1},
        {"log_s": -1},
        {"log_s": float("nan")},
        {"log_s": float("inf")},
        {"log_s": False},
        {"log_s": None},
        {"freeze_after_s": -0.5},
        {"freeze_after_s": float("nan")},
        {"freeze_every_s": float("inf")},
        {"freeze_every_s": True},
        {"gen2_threshold": -5},
        {"gen2_threshold": True},
        {"gen2_threshold": 10.5},
        {"untrack_tokens": 1},
        3,
    ],
)
def test_parse_rejects(bad):
    with pytest.raises(ValueError):
        engine_gc.parse_config({"engine_gc": bad})


def test_hash_ignored():
    assert ENGINE_GC_KEY == engine_gc.ENGINE_GC_KEY
    assert ENGINE_GC_KEY in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS


def test_stats_callback_and_line(monkeypatch):
    t = iter([1.0, 1.5, 2.0, 2.1])
    s = engine_gc.GCStats(clock=lambda: next(t))
    # Unpaired stop is ignored cleanly.
    s.callback("stop", {"generation": 2})
    s.callback("start", {"generation": 2})
    s.callback("stop", {"generation": 2})
    s.callback("start", {"generation": 0})
    s.callback("stop", {"generation": 0})
    st = s.take()
    assert st[0] == [1, 0, 1] and st[2][2] == pytest.approx(0.5)
    assert s.n == [0, 0, 0]
    monkeypatch.setattr(gc, "get_freeze_count", lambda: pytest.fail("O(frozen)"))
    line = engine_gc.format_line(60, st, 3)
    assert (
        "gen2 1 (0.50 s, max 0.50 s)" in line and "freezes 3" in line and "rss" in line
    )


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
    assert cfg is not None and cfg.untrack_tokens
    cfg_default = engine_gc.parse_config({"engine_gc": {}})
    assert cfg_default is not None and not cfg_default.untrack_tokens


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


def test_install_threshold_callback_and_idempotency(monkeypatch):
    class NoLogCfg:
        additional_config = {"engine_gc": {"gen2_threshold": 123, "log_s": 0}}

    old = gc.get_threshold()
    n_cb = len(gc.callbacks)
    monkeypatch.setattr(engine_gc, "_INSTALLED", False)
    try:
        cfg = engine_gc.install(NoLogCfg())
        assert cfg is not None
        assert cfg.gen2_threshold == 123 and gc.get_threshold()[2] == 123
        # log_s=0 registers no dead GCStats callback.
        assert len(gc.callbacks) == n_cb
        # Second install in the same process is a no-op.
        assert engine_gc.install(NoLogCfg()) is None
        assert len(gc.callbacks) == n_cb
    finally:
        gc.set_threshold(*old)
        del gc.callbacks[n_cb:]

    # With log_s > 0, callback is attached and daemon thread starts once.
    started: list[str] = []

    class FakeThread:
        def __init__(self, target, name, daemon):
            self.name = name
            self.daemon = daemon

        def start(self):
            started.append(self.name)

    class LogCfg:
        additional_config = {"engine_gc": {"log_s": 30}}

    monkeypatch.setattr(engine_gc, "_INSTALLED", False)
    monkeypatch.setattr(engine_gc.threading, "Thread", FakeThread)
    try:
        cfg = engine_gc.install(LogCfg())
        assert cfg is not None and cfg.log_s == 30.0
        assert len(gc.callbacks) == n_cb + 1
        assert started == ["engine-gc"]
        assert engine_gc.install(LogCfg()) is None
        assert len(gc.callbacks) == n_cb + 1
        assert started == ["engine-gc"]
    finally:
        del gc.callbacks[n_cb:]

    monkeypatch.setattr(engine_gc, "_INSTALLED", False)
    assert engine_gc.install(type("D", (), {"additional_config": {}})()) is None


def test_runner_executes_freezes_and_logs(monkeypatch):
    now = [0.0]
    sleeps: list[float] = []
    freeze_times: list[float] = []
    logs: list[str] = []

    def fake_sleep(dt: float) -> None:
        sleeps.append(dt)
        now[0] += dt

    def fake_freeze() -> None:
        freeze_times.append(now[0])
        # Simulate a slow freeze to verify next_freeze is scheduled after finish.
        now[0] += 5.0

    monkeypatch.setattr(
        engine_gc.logger,
        "info",
        lambda msg, *args: logs.append(msg % args if args else msg),
    )
    stats = engine_gc.GCStats(clock=lambda: now[0])
    cfg = engine_gc.EngineGCConfig(freeze_after_s=10.0, freeze_every_s=20.0, log_s=15.0)
    runner = engine_gc._Runner(
        cfg,
        stats,
        monotonic=lambda: now[0],
        perf_counter=lambda: now[0],
        sleep=fake_sleep,
        freeze_fn=fake_freeze,
    )
    runner.run(max_ticks=2)
    assert freeze_times == [10.0]
    assert runner.freezes == 1
    assert sleeps[0] == pytest.approx(10.0)
    assert any("freeze #1" in m for m in logs)
    assert any("EngineCore gc (" in m for m in logs)


def test_patch_engine_core_defers_install_until_after_init(monkeypatch):
    from vllm.v1.engine.core import EngineCore

    events: list[str] = []

    def fake_init(self, vllm_config):
        self.vllm_config = vllm_config
        events.append("init")

    def fake_install(vllm_config):
        events.append("install")
        return engine_gc.EngineGCConfig()

    monkeypatch.setattr(EngineCore, "__init__", fake_init)
    monkeypatch.setattr(EngineCore, "_tpu_engine_gc_patch", False, raising=False)
    monkeypatch.setattr(engine_gc, "install", fake_install)

    cfg_obj = SimpleNamespace(additional_config={"engine_gc": {"log_s": 0}})
    assert engine_gc.patch_engine_core_for_engine_gc(cfg_obj) is not None
    # Not installed before EngineCore.__init__ runs.
    assert events == []
    # Idempotent patch registration.
    wrapped = EngineCore.__init__
    engine_gc.patch_engine_core_for_engine_gc(cfg_obj)
    assert EngineCore.__init__ is wrapped

    core = EngineCore.__new__(EngineCore)
    EngineCore.__init__(core, cfg_obj)
    assert events == ["init", "install"]


def test_untrack_tokens_composes_with_compact_prompt_tokens(monkeypatch):
    from vllm.v1.core.sched.output import NewRequestData
    from vllm.v1.engine.core import EngineCore
    from vllm.v1.worker.gpu_input_batch import CachedRequestState

    saved = (
        (
            EngineCore,
            "preprocess_add_request",
            EngineCore.__dict__["preprocess_add_request"],
        ),
        (NewRequestData, "from_request", NewRequestData.__dict__["from_request"]),
        (
            CachedRequestState,
            "get_token_id",
            CachedRequestState.__dict__["get_token_id"],
        ),
    )
    try:
        ids = list(range(5000))
        req = SimpleNamespace(prompt_token_ids=ids, _all_token_ids=ids.copy())
        monkeypatch.setattr(
            EngineCore, "preprocess_add_request", lambda self, r: (req, 7)
        )
        monkeypatch.setattr(
            EngineCore, "_tpu_compact_prompt_tokens", False, raising=False
        )
        monkeypatch.setattr(
            NewRequestData, "_tpu_compact_prompt_tokens", False, raising=False
        )
        monkeypatch.setattr(
            CachedRequestState, "_tpu_compact_prompt_tokens", False, raising=False
        )
        monkeypatch.setattr(EngineCore, "_tpu_untrack_tokens", False, raising=False)
        monkeypatch.setattr(envs, "TPU_COMPACT_NEW_REQ_TOKENS", True, raising=False)
        monkeypatch.setattr(envs, "TPU_COMPACT_NEW_REQ_TOKENS_MIN", 4096, raising=False)

        cpt.install_compact_prompt_tokens()
        engine_gc._install_untrack_tokens()

        out, wave = EngineCore.preprocess_add_request(None, object())
        assert out is req and wave == 7
        assert not gc.is_tracked(req.prompt_token_ids)
        assert not gc.is_tracked(req._all_token_ids)
        assert getattr(req, cpt._ATTR).tolist() == ids
    finally:
        for cls, attr, orig in saved:
            setattr(cls, attr, orig)
        EngineCore._tpu_compact_prompt_tokens = False
        NewRequestData._tpu_compact_prompt_tokens = False
        CachedRequestState._tpu_compact_prompt_tokens = False
        EngineCore._tpu_untrack_tokens = False
