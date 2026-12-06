# SPDX-License-Identifier: Apache-2.0
"""Per-step records (runner/step_record.py): one STEPREC line per N steps,
each step's requests, tokens, bucket, the adapter's decision and the tokens
it emitted."""

import importlib

import pytest


@pytest.fixture
def rec(monkeypatch):
    monkeypatch.setenv("VLLM_TPU_STEP_RECORD", "3")
    from vllm_torchtpu.runner import step_record

    mod = importlib.reload(step_record)
    lines = []
    monkeypatch.setattr(mod.logger, "info", lambda fmt, *a: lines.append(fmt % a))
    mod.set_rank(0)
    yield mod, lines
    monkeypatch.delenv("VLLM_TPU_STEP_RECORD")
    importlib.reload(step_record)


def test_steps_are_logged_with_their_emitted_tokens(rec):
    mod, lines = rec
    keys = []
    for i in range(4):
        mod.begin()
        mod.note(9 + i, 4 * (9 + i), 64)
        mod.code("mk" if i % 2 == 0 else "mixed")
        key = object()
        keys.append(key)
        mod.pending(key)
        if i:
            mod.emitted(keys[i - 1], 30 + i)
    assert len(lines) == 1
    head, *recs = lines[0].split(" ")
    assert head == "STEPREC" and recs[0] == "first=0" and recs[1].startswith("t0_ns=")
    steps = [r.split(",") for r in recs[2:]]
    assert [s[1:] for s in steps] == [
        ["9", "36", "64", "mk", "31"],
        ["10", "40", "64", "mixed", "32"],
        ["11", "44", "64", "mk", "33"],
    ]
    assert steps[0][0] == "0" and all(int(s[0]) >= 0 for s in steps)


def test_steps_without_a_forward_are_logged_n_records_later(rec):
    """Records whose tokens nothing reports go out once N more have started."""
    mod, lines = rec
    for _ in range(5):
        mod.begin()
    assert not lines
    mod.begin()
    assert len(lines) == 1
    steps = lines[0].split(" ")[3:]
    assert len(steps) == 3 and all(r.endswith(",0,0,0,-,-1") for r in steps)


def test_off_on_other_ranks(monkeypatch):
    monkeypatch.setenv("VLLM_TPU_STEP_RECORD", "3")
    from vllm_torchtpu.runner import step_record

    mod = importlib.reload(step_record)
    mod.set_rank(5)
    for _ in range(10):
        mod.begin()
    assert not mod._recs
    monkeypatch.delenv("VLLM_TPU_STEP_RECORD")
    importlib.reload(step_record)
