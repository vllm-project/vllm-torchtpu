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
"""CPU tests for the L6 step-time lever harness (core/l6_ab.py)."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.core import l6_ab

_KEYS = (
    "VLLM_TPU_L6_AB_PERIOD_MS",
    "VLLM_TPU_L6_AB_CLASSES",
    "VLLM_TPU_L6_AB_STEPS",
    "VLLM_TPU_L6_AB_CONFIRM",
    "VLLM_TPU_L6_AB_DIR",
    "VLLM_TPU_L6_CHECK_STEPS",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in (*_KEYS, *l6_ab.LEVERS.values()):
        monkeypatch.delenv(key, raising=False)
    l6_ab._resolve()
    yield
    for key in (*_KEYS, *l6_ab.LEVERS.values()):
        monkeypatch.delenv(key, raising=False)
    l6_ab._resolve()


def _resolve(monkeypatch, **env):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    l6_ab._resolve()


def test_keys_are_compile_ignored():
    for key in (*_KEYS, *l6_ab.LEVERS.values()):
        assert key in tpu_compiler._TPU_COMPILE_ENV_IGNORED, key


def test_default_off_is_inert():
    assert not l6_ab.ACTIVE
    l6_ab.begin_step()
    l6_ab.note("fskip", "skip")
    assert l6_ab.step_seq() == 0
    assert not l6_ab.on("fskip")
    assert l6_ab._state["counts"] == {}
    assert l6_ab.check_allowed()


@pytest.mark.parametrize(
    ("raw", "want"),
    [
        ("", (False, None)),
        ("0", (False, None)),
        ("off", (False, None)),
        ("1", (True, None)),
        ("on", (True, None)),
        ("ab:1", (False, frozenset({1}))),
        ("ab:0+1", (False, frozenset({0, 1}))),
    ],
)
def test_parse(raw, want):
    assert l6_ab._parse("X", raw, 2) == want


@pytest.mark.parametrize("raw", ["ab:2", "ab:", "yes", "ab:-1"])
def test_parse_refuses(raw):
    with pytest.raises(ValueError):
        l6_ab._parse("X", raw, 2)


def test_refuses_both_clocks_and_unclocked_windows(monkeypatch):
    with pytest.raises(ValueError, match="not both"):
        _resolve(monkeypatch, VLLM_TPU_L6_AB_PERIOD_MS="100", VLLM_TPU_L6_AB_STEPS="8")
    monkeypatch.delenv("VLLM_TPU_L6_AB_PERIOD_MS")
    monkeypatch.delenv("VLLM_TPU_L6_AB_STEPS")
    with pytest.raises(ValueError, match="neither"):
        _resolve(monkeypatch, VLLM_TPU_L6_FENCE_SKIP="ab:1")


def test_uniform_lever_on_every_step_and_counts(monkeypatch):
    _resolve(monkeypatch, VLLM_TPU_L6_FENCE_SKIP="1")
    assert l6_ab.ACTIVE and l6_ab.configured("fskip")
    assert not l6_ab.on("fskip")  # before the first begin_step
    for i in range(3):
        l6_ab.begin_step()
        assert l6_ab.on("fskip")
        assert l6_ab.step_seq() == i + 1
        l6_ab.note("fskip", "skip")
    assert l6_ab._state["counts"] == {"fskip.skip": 3}
    assert l6_ab.current_class() == "uniform"


def test_step_windows_single_rank(monkeypatch):
    _resolve(
        monkeypatch,
        VLLM_TPU_L6_FENCE_SKIP="ab:1",
        VLLM_TPU_L6_AB_STEPS="4",
        VLLM_TPU_L6_AB_CONFIRM="2",
    )
    monkeypatch.setattr(l6_ab, "_rank_world", lambda: (0, 1))
    states = []
    for _ in range(12):
        l6_ab.begin_step()
        states.append(l6_ab.on("fskip"))
    # j = 1..12: window k = j // 4, class k % 2; on in class 1 (k = 1).
    assert states == [False] * 3 + [True] * 4 + [False] * 4 + [True]


def test_window_line(monkeypatch, caplog):
    _resolve(monkeypatch, VLLM_TPU_L6_FENCE_SKIP="1", VLLM_TPU_L6_AB_PERIOD_MS="1000")
    t = [5_000_000_000]
    monkeypatch.setattr(l6_ab.time, "time_ns", lambda: t[0])
    l6_ab.begin_step()
    l6_ab.note("fskip", "rec_up", 2)
    t[0] += 1_000_000_000
    with caplog.at_level(logging.INFO, logger=l6_ab.logger.name):
        l6_ab.begin_step()
    lines = [r.getMessage() for r in caplog.records if "q38 L6AB" in r.getMessage()]
    assert lines == [
        "q38 L6AB role=worker window=5 class=1 steps=1 on=fskip counts=fskip.rec_up=2"
    ]
    assert l6_ab._state["counts"] == {}


def _so(ids_counts):
    return SimpleNamespace(
        num_scheduled_tokens=dict(ids_counts),
        total_num_scheduled_tokens=sum(n for _, n in ids_counts),
    )


def test_lockstep_confirms_equal_ranks(monkeypatch, tmp_path):
    _resolve(
        monkeypatch,
        VLLM_TPU_L6_FENCE_SKIP="ab:1",
        VLLM_TPU_L6_AB_STEPS="4",
        VLLM_TPU_L6_AB_CONFIRM="2",
        VLLM_TPU_L6_AB_DIR=str(tmp_path),
    )
    monkeypatch.setattr(l6_ab, "_rank_world", lambda: (0, 2))
    fp = l6_ab.sched_fingerprint(_so([("a", 4)]))
    # The peer rank wrote the same fingerprints for windows 1 and 2.
    (tmp_path / "w1_r1").write_text(fp)
    (tmp_path / "w2_r1").write_text(fp)
    states = []
    for _ in range(8):
        l6_ab.begin_step(fp_fn=lambda: fp)
        states.append(l6_ab.on("fskip"))
    assert (tmp_path / "w1_r0").read_text() == fp
    # Window 0 (j < 4) is never confirmed; window 1 is class 1; window 2 class 0.
    assert states == [False] * 3 + [True] * 4 + [False]
    assert not l6_ab._state["sync_off"]
    assert l6_ab._state["confirmed"] == 2


def test_lockstep_rejects_confirm_1_and_staggered_two_ranks_agree(
    monkeypatch, tmp_path
):
    """CONFIRM=1 would write and read on the same step k*S - 1 and race across
    ranks; requiring CONFIRM >= 2 ensures staggered ranks write before confirming."""
    with pytest.raises(ValueError, match="2 <= D <"):
        _resolve(
            monkeypatch,
            VLLM_TPU_L6_FENCE_SKIP="ab:1",
            VLLM_TPU_L6_AB_STEPS="4",
            VLLM_TPU_L6_AB_CONFIRM="1",
            VLLM_TPU_L6_AB_DIR=str(tmp_path),
        )

    _resolve(
        monkeypatch,
        VLLM_TPU_L6_FENCE_SKIP="ab:1",
        VLLM_TPU_L6_AB_STEPS="4",
        VLLM_TPU_L6_AB_CONFIRM="2",
        VLLM_TPU_L6_AB_DIR=str(tmp_path),
    )
    fp = l6_ab.sched_fingerprint(_so([("a", 4)]))
    states = [l6_ab._empty_state("worker"), l6_ab._empty_state("worker")]
    for rank, st in enumerate(states):
        st["rank_world"] = (rank, 2)
        st["store"] = str(tmp_path)
    # Staggered steps across 2 ranks: both write at j=2, both confirm at j=3.
    for j in range(1, 5):
        for st in states:
            l6_ab._lockstep(st, j, lambda: fp)
    assert all(not st["sync_off"] and st["confirmed"] == 1 for st in states)


def test_lockstep_disables_on_mismatch(monkeypatch, tmp_path, caplog):
    _resolve(
        monkeypatch,
        VLLM_TPU_L6_FENCE_SKIP="ab:1",
        VLLM_TPU_L6_AB_STEPS="4",
        VLLM_TPU_L6_AB_CONFIRM="2",
        VLLM_TPU_L6_AB_DIR=str(tmp_path),
    )
    monkeypatch.setattr(l6_ab, "_rank_world", lambda: (0, 2))
    (tmp_path / "w1_r1").write_text("other")
    with caplog.at_level(logging.ERROR, logger=l6_ab.logger.name):
        states = []
        for _ in range(8):
            l6_ab.begin_step(fp_fn=lambda: "mine")
            states.append(l6_ab.on("fskip"))
    assert not any(states)
    assert l6_ab._state["sync_off"]
    assert any("DISABLED" in r.getMessage() for r in caplog.records)


def test_uniform_lever_survives_lockstep_failure(monkeypatch, tmp_path):
    _resolve(
        monkeypatch,
        VLLM_TPU_L6_FENCE_SKIP="1",
        VLLM_TPU_L6_AB_STEPS="4",
        VLLM_TPU_L6_AB_CONFIRM="2",
        VLLM_TPU_L6_AB_DIR=str(tmp_path),
    )
    # A second, windowed lever arms the lockstep; no peer ever writes.
    monkeypatch.setitem(l6_ab._cfg, "other", (False, frozenset({1})))
    monkeypatch.setattr(l6_ab, "WINDOWED", True)
    monkeypatch.setattr(l6_ab, "_rank_world", lambda: (0, 2))
    for _ in range(8):
        l6_ab.begin_step(fp_fn=lambda: "x")
        assert l6_ab.on("fskip")
        assert not l6_ab.on("other")
    assert l6_ab._state["sync_off"]


def test_check_allowed_bounded(monkeypatch, caplog):
    _resolve(monkeypatch, VLLM_TPU_L6_FENCE_SKIP="1", VLLM_TPU_L6_CHECK_STEPS="2")
    seen = []
    with caplog.at_level(logging.INFO, logger=l6_ab.logger.name):
        for _ in range(4):
            l6_ab.begin_step()
            seen.append(l6_ab.check_allowed())
    assert seen == [True, True, False, False]
    closed = [r for r in caplog.records if "CHECK window closed" in r.getMessage()]
    assert len(closed) == 1


def test_fingerprint_is_order_sensitive():
    a = l6_ab.sched_fingerprint(_so([("a", 4), ("b", 1)]))
    b = l6_ab.sched_fingerprint(_so([("b", 1), ("a", 4)]))
    assert a != b
    assert l6_ab.sched_fingerprint(None) == l6_ab.sched_fingerprint(object())
