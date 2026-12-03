# SPDX-License-Identifier: Apache-2.0
"""The cut op's module looped alone on a served call's operands
(TPU_MK_CUT_OPLOOP)."""

import json
import os
import sys
import types

import torch

from vllm_torchtpu.runner import mk_engine
from vllm_torchtpu.runner import mk_program as MP


class _Profiler:
    def __init__(self, run_dir, events):
        self.run_dir, self.events = run_dir, events

    def __enter__(self):
        self.events.append("enter")
        return self

    def __exit__(self, *a):
        self.events.append("exit")
        sub = os.path.join(self.run_dir, "plugins", "profile", "ts")
        os.makedirs(sub, exist_ok=True)
        with open(os.path.join(sub, "host.xplane.pb"), "wb") as f:
            f.write(b"x")


def _op(monkeypatch, tmp_path, events, rank=0, keep="0,8", hold=300):
    """A CutOp with no module: its call adds one to the residual rows it takes
    (in place, as the step does), returns them doubled, and records each
    execution and the rows it saw."""
    monkeypatch.setenv("CDK_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(MP.envs, "TPU_MK_CUT_OPLOOP", True, raising=False)
    monkeypatch.setattr(MP.envs, "TPU_MK_CUT_OPLOOP_PROFILE_CALLS", 2, raising=False)
    monkeypatch.setattr(MP.envs, "TPU_MK_CUT_OPLOOP_PROFILE_RANKS", keep, raising=False)
    monkeypatch.setattr(MP.envs, "TPU_MK_CUT_OPLOOP_HOLD", hold, raising=False)
    monkeypatch.setattr(
        MP, "_oploop_profiler", lambda run_dir: _Profiler(run_dir, events)
    )
    if rank:
        import torch.distributed as dist

        monkeypatch.setattr(dist, "is_initialized", lambda: True)
        monkeypatch.setattr(dist, "get_rank", lambda group=None: rank)
        monkeypatch.setattr(
            dist, "barrier", lambda group=None: events.append("barrier")
        )
        ps = types.ModuleType("vllm.distributed.parallel_state")
        ps.get_world_group = lambda: types.SimpleNamespace(cpu_group="cpu")
        monkeypatch.setitem(sys.modules, "vllm.distributed.parallel_state", ps)
    xs = [torch.ones(4), torch.zeros(2), torch.full((3,), 7.0)]
    seen = []

    def call(*args):
        assert all(a is x for a, x in zip(args, xs)) and len(args) == len(xs)
        events.append("call")
        seen.append(float(args[1][0]))
        args[1].add_(1.0)
        return [args[1] * 2, torch.zeros(1)]

    op = MP.CutOp.__new__(MP.CutOp)
    op.roles = [
        ("w", "weight", None, None, None),
        ("r", "rows", None, None, None),
        ("t", "table", None, None, None),
    ]
    op.calls = 0
    op.served = True
    pre = op._oploop_pre(xs)
    outs = call(*xs)
    op.calls = 1
    return op, call, xs, outs, pre, seen


def test_each_call_takes_the_operands_as_the_own_call_took_them(monkeypatch, tmp_path):
    """Every phase calls the module on the same operands, the rows its own
    call wrote put back first, then traces a profile's calls; the outputs
    match the own call's, the operands end as the own call left them, and
    the records count the module's executions; rank 0's capture is kept."""
    events: list[str] = []
    op, call, xs, outs, pre, seen = _op(monkeypatch, tmp_path, events)
    events.clear()
    recs = op._oploop(call, xs, outs, [3, 7], pre)
    assert events == (
        ["call"] * 3
        + ["enter", "call", "call", "exit"]
        + ["call"] * 7
        + ["enter", "call", "call", "exit"]
    )
    assert seen == [0.0] * (1 + 3 + 2 + 7 + 2)
    assert float(xs[1][0]) == 1.0 and float(xs[2][0]) == 7.0
    assert [r["phase"] for r in recs] == ["L0a", "L0b"]
    assert [r["calls"] for r in recs] == [3, 7]
    assert [r["op_calls_before"] for r in recs] == [1, 6]
    assert [r["profile"]["op_calls_before"] for r in recs] == [4, 13]
    assert op.calls == 15 and op.oploop_phases == 2
    assert recs[0]["restored"] == ["r"] and recs[0]["restored_bytes"] == 8
    assert recs[0]["same_as_own"] == [0, 0]
    assert recs[1]["batch_calls_ms"][0][0] == 7
    assert recs[0]["ms_a_call"] >= 0 and recs[0]["fingerprint"] is None
    prof = recs[0]["profile"]
    assert prof["calls"] == 2 and prof["dir"] == str(
        tmp_path / "mk-oploop-xprof" / "L0a" / "rank0"
    )
    assert prof["files"] == ["plugins/profile/ts/host.xplane.pb"]
    doc = json.loads((tmp_path / "mk-oploop-r0.json").read_text())
    assert [r["phase"] for r in doc] == ["L0a", "L0b"]


def test_calls_are_held_until_their_batch_is_waited_on(monkeypatch, tmp_path):
    """With TPU_MK_CUT_OPLOOP_HOLD calls a batch, a phase waits once a batch."""
    events: list[str] = []
    op, call, xs, outs, pre, _ = _op(monkeypatch, tmp_path, events, hold=3)
    recs = op._oploop(call, xs, outs, [7], pre)
    assert [b[0] for b in recs[0]["batch_calls_ms"]] == [3, 3, 1]


def test_ranks_meet_at_each_phase_and_drop_unkept_captures(monkeypatch, tmp_path):
    """A rank outside the kept set traces too, at the same barriers, and its
    capture is not kept."""
    events: list[str] = []
    op, call, xs, outs, pre, _ = _op(monkeypatch, tmp_path, events, rank=3)
    events.clear()
    recs = op._oploop(call, xs, outs, [2], pre)
    assert events == ["barrier", "barrier", "call", "call", "barrier", "enter"] + [
        "barrier",
        "call",
        "call",
        "exit",
    ]
    assert recs[0]["rank"] == 3 and recs[0]["profile"]["dir"] is None
    assert recs[0]["profile"]["files"] == 1
    assert not (tmp_path / "mk-oploop-xprof").exists()
    assert (tmp_path / "mk-oploop-r3.json").exists()


def test_first_phases_wait_for_a_served_call_and_a_rearm_runs_once(
    monkeypatch, tmp_path
):
    """Nothing is due before the adapter's warm-up is done; the configured
    phases run at the first served call only; an armed phase runs at the next
    call and is then spent."""
    events: list[str] = []
    op, call, xs, outs, pre, _ = _op(monkeypatch, tmp_path, events)
    monkeypatch.setattr(MP.envs, "TPU_MK_CUT_OPLOOP_CALLS", "2,3", raising=False)
    op.served = False
    assert not op._oploop_due()
    assert op._oploop_after(call, xs, outs, None) is None
    op.served = True
    assert op._oploop_due()
    events.clear()
    recs = op._oploop_after(call, xs, outs, pre)
    assert [(r["phase"], r["calls"]) for r in recs] == [("L0a", 2), ("L0b", 3)]
    assert not op._oploop_due()
    op.oploop_rearm = 4
    assert op._oploop_due()
    events.clear()
    pre = op._oploop_pre(xs)
    outs = call(*xs)
    recs = op._oploop_after(call, xs, outs, pre)
    assert [(r["phase"], r["calls"]) for r in recs[-1:]] == [("L0c", 4)]
    assert op.oploop_rearm == 0 and events.count("call") == 1 + 4 + 2
    assert not op._oploop_due()


def test_rearm_arms_every_op_once(monkeypatch):
    """MkEngine.oploop_rearm sets the armed calls on each distinct op, and
    says so when the hook is off."""
    eng = mk_engine.MkEngine.__new__(mk_engine.MkEngine)
    eng.rank = 1
    op = types.SimpleNamespace(rows=64, oploop_rearm=0)
    eng.ops = {64: op}
    monkeypatch.setattr(mk_engine.envs, "TPU_MK_CUT_OPLOOP", False, raising=False)
    assert "error" in eng.oploop_rearm() and op.oploop_rearm == 0
    monkeypatch.setattr(mk_engine.envs, "TPU_MK_CUT_OPLOOP", True, raising=False)
    monkeypatch.setattr(
        mk_engine.envs, "TPU_MK_CUT_OPLOOP_REARM_CALLS", 300, raising=False
    )
    got = eng.oploop_rearm()
    assert got == {"rank": 1, "calls": 300, "armed": [64]} and op.oploop_rearm == 300
    assert eng.oploop_rearm(12)["calls"] == 12 and op.oploop_rearm == 12


def test_a_call_phase_and_a_restore_phase(monkeypatch, tmp_path):
    """An armed "call" phase runs one call from the operands as the own call
    took them; a "restore" phase puts them back n times and calls nothing;
    both leave the operands as the own call left them and record the
    allocator's account before and after."""
    events: list[str] = []
    op, call, xs, outs, pre, seen = _op(monkeypatch, tmp_path, events)
    events.clear()
    recs = op._oploop(call, xs, outs, [1], pre, kind="call")
    assert events == ["call"] and seen == [0.0, 0.0]
    assert recs[-1]["kind"] == "call" and recs[-1]["same_as_own"] == [0, 0]
    assert "allocator" in recs[-1]["account_before"]
    assert "executables" in recs[-1]["account_after"]
    assert float(xs[1][0]) == 1.0 and op.calls == 2
    events.clear()
    recs = op._oploop(call, xs, outs, [7], pre, kind="restore")
    assert events == [] and recs[-1]["restores"] == 7 and recs[-1]["calls"] == 0
    assert recs[-1]["same_as_own"] is None and float(xs[1][0]) == 1.0
    assert [r["phase"] for r in recs] == ["L0a", "L0b"]


def test_arm_sets_the_phase_kind(monkeypatch):
    """MkEngine.oploop_arm arms one phase of the named kind and refuses an
    unknown one; the op takes the kind with the armed calls."""
    import pytest

    eng = mk_engine.MkEngine.__new__(mk_engine.MkEngine)
    eng.rank = 0
    op = types.SimpleNamespace(rows=64, oploop_rearm=0, oploop_kind="loop")
    eng.ops = {64: op}
    monkeypatch.setattr(mk_engine.envs, "TPU_MK_CUT_OPLOOP", True, raising=False)
    got = eng.oploop_arm("restore", 300)
    assert got["kind"] == "restore" and op.oploop_rearm == 300
    assert op.oploop_kind == "restore"
    with pytest.raises(ValueError):
        eng.oploop_arm("other", 1)


def test_flags_log_sums_each_union_row_over_the_ranks(monkeypatch, tmp_path):
    """TPU_MK_CUT_FLAGS_LOG: the labels, then a line a step with the op's
    call count and each union row's live tiles and requests summed over the
    ranks (the own-token rows left out)."""
    import numpy as np

    monkeypatch.setenv("CDK_OUTPUT_DIR", str(tmp_path))
    eng = mk_engine.MkEngine.__new__(mk_engine.MkEngine)
    eng.rank = 0
    eng.ops = {64: types.SimpleNamespace(calls=17)}
    union = types.SimpleNamespace(labels=[(0, "t0"), (1, "t1")])
    flags = types.SimpleNamespace(union=union, ranks=2, rows=3, n_union=2)
    a = np.zeros((6, 8), np.int32)
    a[0, 1], a[1, 1], a[3, 1], a[4, 1] = 5, 7, 6, 9
    a[0, 0], a[3, 0] = 2, 3
    a[2, 1] = 99
    copies = []
    monkeypatch.setattr(mk_engine, "_copy_every", lambda *a_: copies.append(a_[:2]))
    monkeypatch.chdir(tmp_path)
    eng._flags_log(64, flags, a)
    eng._flags_log(64, flags, a)
    eng._flag_logs[64].flush()
    assert copies == [("/tmp/mk-flags-b64.jsonl", str(tmp_path / "mk-flags-b64.jsonl"))]
    with open("/tmp/mk-flags-b64.jsonl") as f:
        lines = f.read().splitlines()
    assert json.loads(lines[0]) == {"labels": [[0, "t0"], [1, "t1"]]}
    assert json.loads(lines[1]) == {"c": 17, "t": [11, 16], "n": [5, 0]}
    assert len(lines) == 3


def test_no_first_phases_when_none_are_set(monkeypatch, tmp_path):
    """With TPU_MK_CUT_OPLOOP_CALLS empty nothing runs at the first served
    call; an armed phase still does."""
    events: list[str] = []
    op, call, xs, outs, pre, _ = _op(monkeypatch, tmp_path, events)
    monkeypatch.setattr(MP.envs, "TPU_MK_CUT_OPLOOP_CALLS", "", raising=False)
    assert op.served and not op._oploop_due()
    op.oploop_rearm, op.oploop_kind = 3, "restore"
    assert op._oploop_due()
    events.clear()
    recs = op._oploop_after(call, xs, outs, pre)
    assert events == [] and recs[-1]["kind"] == "restore" and op.oploop_rearm == 0
    assert op.oploop_kind == "loop"
