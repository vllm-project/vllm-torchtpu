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
"""q38 W0 with two programs in one process (``VLLM_TPU_W0_PROGRAM_32``): the
core's routing by live count and each program's capacity
(core/w0_core.py), the ranks' dispatch to the program the flag names, its
token bucket and request pad, rank 0's report over both programs
(runner/w0_step.py ``DualW0``), the packed weights and bind operands the
second program takes from the first (runner/w0_operands.py, runner/
w0_program.py) and the second program's snapshot import. Each check carries
a planted control that must fail or route the other way."""

import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.runner.test_w0_devfill import _bind, _double_with_bind
from tests.runner.test_w0_serve import _runner, _so, _w0
from vllm_torchtpu.core import w0_core
from vllm_torchtpu.runner import w0_operands as wo
from vllm_torchtpu.runner import w0_program as wp
from vllm_torchtpu.runner import w0_step
from vllm_torchtpu.runner.w0_check import Schedule

DUAL = (
    w0_core.ProgramRange(8, 32, 32),
    w0_core.ProgramRange(33, 64, 64),
)


def _core(cap32=None, cap64=None):
    c = w0_core.Core(Schedule(first=0, every=0, readback=0), programs=DUAL)
    c.armed = True
    c.capacity = {32: cap32 or (lambda ctx: ""), 64: cap64 or (lambda ctx: "")}
    return c


# The core ------------------------------------------------------------------------


def test_programs_of_the_knobs(monkeypatch):
    """One 64-slot program unset; two with the second program's file, the
    64-slot one from 33 whatever ``VLLM_TPU_W0_MIN_LIVE`` says. Control: a
    32-slot floor outside 1 to 32 refuses."""
    monkeypatch.delenv("VLLM_TPU_W0_PROGRAM_32", raising=False)
    monkeypatch.setenv("VLLM_TPU_W0_MIN_LIVE", "20")
    assert w0_core.programs_of() == (w0_core.ProgramRange(20, 64, 64),)
    monkeypatch.setenv("VLLM_TPU_W0_PROGRAM_32", "/root/w0-24dbd201.json")
    monkeypatch.delenv("VLLM_TPU_W0_MIN_LIVE_32", raising=False)
    assert w0_core.programs_of() == DUAL
    monkeypatch.setenv("VLLM_TPU_W0_MIN_LIVE_32", "12")
    assert w0_core.programs_of()[0] == w0_core.ProgramRange(12, 32, 32)
    for bad in ("0", "33"):
        monkeypatch.setenv("VLLM_TPU_W0_MIN_LIVE_32", bad)
        with pytest.raises(ValueError, match="VLLM_TPU_W0_MIN_LIVE_32"):
            w0_core.programs_of()


def test_core_routes_by_live_count_and_counts_by_program():
    """A 24-live step is the 32-slot program's, a 40-live step the 64-slot
    program's, a 6-live step stock's; decisions are counted by program."""
    c = _core()
    assert c.decide(_so([100] * 24)) == ("serve", 1, 32)
    assert c.decide(_so([100] * 40)) == ("serve", 2, 64)
    assert c.decide(_so([100] * 32)) == ("serve", 3, 32)
    assert c.decide(_so([100] * 33)) == ("serve", 4, 64)
    assert c.decide(_so([100] * 6)) is None
    assert c.decide(_so([100] * 65)) is None
    assert c.decisions == {"serve:32": 2, "serve:64": 2, "none:live": 2}
    # Control: one program from 20 takes the 24-live step itself.
    one = w0_core.Core(Schedule(first=0, every=0, readback=0), min_live=20)
    one.armed, one.capacity = True, {64: lambda ctx: ""}
    assert one.decide(_so([100] * 24)) == ("serve", 1, 64)
    assert one.decisions == {"serve": 1}


def test_core_32_slot_capacity_refusal_is_stock_not_the_64_slot_program():
    """The 32-slot program's capacity refuses a 24-live step: stock serves
    it (no flag), the 64-slot program's check is never asked. Control: the
    same step under a 32-slot check that admits it is flagged for 32."""
    asked = []
    c = _core(
        cap32=lambda ctx: "requests: over req_cap",
        cap64=lambda ctx: asked.append(ctx) or "",
    )
    assert c.decide(_so([100] * 24)) is None
    assert asked == [] and c.decisions == {"none:capacity:32": 1}
    assert c.decide(_so([100] * 40)) == ("serve", 1, 64) and len(asked) == 1
    assert _core().decide(_so([100] * 24)) == ("serve", 1, 32)


def test_core_arms_on_both_programs_capacity(monkeypatch):
    """The first report carries both programs' capacity descriptions and the
    core arms. Control: a report carrying the 64-slot program's alone turns
    W0 off (the core would have no check for the 32-slot steps)."""
    monkeypatch.setattr(w0_core, "capacity_check", lambda desc: lambda ctx: "")
    descs = {32: ("compare", "r32", {"t3": {}}), 64: ("compare", "r64", {"t3": {}})}
    c = w0_core.Core(Schedule(first=0, every=0, readback=0), programs=DUAL)
    c.read_state(w0_core.W0Report(None, False, True, capacity=descs))
    assert c.armed and sorted(c.capacity) == [32, 64] and c.off is None
    c = w0_core.Core(Schedule(first=0, every=0, readback=0), programs=DUAL)
    c.read_state(w0_core.W0Report(None, False, True, capacity={64: descs[64]}))
    assert not c.armed and "programs [64]" in c.off


# The ranks ------------------------------------------------------------------------


def _dual():
    big = _w0(0, world=1)
    small = _w0(0, world=1)
    for w, slots, tag in ((big, 64, w0_step.TAG), (small, 32, "model_w0_s32")):
        w.tp, w.summary_order = None, (0,)
        w.slots, w.rows, w.tag = slots, slots * 4, tag
        w.label = f"{slots}-slot"
        w.min_live = 33 if slots == 64 else 8
        w.capacity_desc = ("compare", f"r{slots}", {"t3": {"slots": slots}})
        w._step = lambda *a, **k: ("m", "s", "x", "sel", torch.zeros(1, 16))
    d = object.__new__(w0_step.DualW0)
    d.big, d.small, d.programs = big, small, (small, big)
    d.cur, d.capacity_sent, d.warm = None, False, False
    return d


def _step(d, live, flag, rows=None):
    so = _so([100] * live)
    so.w0 = flag
    so.total_num_scheduled_tokens = 4 * live
    runner = _runner(so)
    d.decide(runner, so, 1)
    n = rows or (runner._dp_target_bucket if runner._w0_e_step else 4 * live)
    hit, _ = d.try_forward(runner, torch.zeros(n), torch.zeros(n), None, None, {})
    return hit, runner, d.take_report(runner)


def test_ranks_run_the_program_the_flag_names_in_its_bucket():
    """A 24-live step flagged for 32 runs the 32-slot program in the 128-row
    bucket, 32 requests padded; a 40-live step flagged for 64 the 64-slot
    program at 256 rows; a 6-live step is stock's and no program runs.
    Control: the 32-slot program given the 256-row bucket stays out."""
    d = _dual()
    hit, runner, rep = _step(d, 24, ("serve", 1, 32))
    assert hit and runner._dp_target_bucket == 128
    assert runner._w0_e_bucket == (128, 32)
    assert d.small.counts["serving"] == {"served": 1} and d.big.counts["serving"] == {}
    assert rep.seq == 1 and rep.ran and rep.armed
    assert rep.capacity == {32: d.small.capacity_desc, 64: d.big.capacity_desc}
    hit, runner, rep = _step(d, 40, ("serve", 2, 64))
    assert hit and runner._w0_e_bucket == (256, 64) and rep.capacity is None
    assert d.big.counts["serving"] == {"served": 1}
    hit, runner, rep = _step(d, 6, None)
    assert not hit and not runner._w0_e_step and rep.seq is None
    assert d.small.counts["serving"] == {"served": 1, "stock:low_rows": 1}
    assert d.big.served == 1 and d.small.served == 1
    hit, _, rep = _step(d, 24, ("serve", 3, 32), rows=256)
    assert not hit and not rep.ran
    assert d.small.counts["serving"]["stock:bucket"] == 1 and d.small.served == 1


def test_ranks_32_slot_capacity_refusal_reaches_no_program():
    """The core's 32-slot capacity refusal leaves the 24-live step unflagged:
    the 32-slot program counts it stock's and the 64-slot program never sees
    it. Control: a 40-live step the core refused is the 64-slot program's
    count, not the 32-slot one's."""
    d = _dual()
    hit, _, _ = _step(d, 24, None)
    assert not hit and d.small.counts["serving"] == {"stock:core": 1}
    assert d.big.counts["serving"] == {} and d.big.served == 0
    hit, _, _ = _step(d, 40, None)
    assert d.big.counts["serving"] == {"stock:core": 1}


def test_classify_refuses_more_requests_than_the_slots():
    """The 32-slot program's guard (128 rows): a 40-live step is stock's by
    name; control: 24 live is E."""
    kw = dict(num_chunks=1, embeds=False, hooks=[], max_tokens=128, min_live=8)
    assert w0_step.classify([4] * 40, [3] * 40, 3, context_lens=[100] * 40, **kw) == (
        "stock",
        "slots",
    )
    assert w0_step.classify([4] * 24, [3] * 24, 3, context_lens=[100] * 24, **kw) == (
        "E",
        None,
    )


def test_one_program_not_armed_keeps_both_out():
    """After warm-up the 32-slot program refuses: the next 64-slot step goes
    to stock on the ranks and rank 0 reports disarmed (the core's turn-off).
    Control: with both armed the same step is served."""
    d = _dual()
    d.warm = True
    hit, _, rep = _step(d, 40, ("serve", 1, 64))
    assert hit and rep.armed
    d.small.watch.disarm_for("planted refusal on the 32-slot program")
    hit, _, rep = _step(d, 40, ("serve", 2, 64))
    assert not hit and not rep.ran and rep.armed is False
    assert "32-slot program is not armed" in d.big.entry_off
    assert d.big.counts["serving"]["stock:disarmed"] == 1


# Shared operands -------------------------------------------------------------------


def test_packer_reuses_equal_weights_and_lays_a_differing_one():
    """The second program's packer takes the first's tensor where a weight's
    digest is equal. Control: one byte changed in one weight is laid fresh."""
    w = {
        "w_a": np.arange(12, dtype=np.float32).reshape(3, 4),
        "w_b": np.ones((2, 2), np.int32),
    }
    model = torch.nn.Linear(1, 1)

    def packer(arrays):
        return SimpleNamespace(
            ranks=[0],
            fold_kinds=lambda: {},
            serve=SimpleNamespace(weights=lambda rank, get: dict(arrays)),
        )

    first = packer(w)
    got1 = wp.StepServeProgram.pack_weights(
        first, model, SimpleNamespace(rank=0, get=None)
    )
    reuse = {n: (first.weight_digests[n], t) for n, t in got1.items()}
    second = packer(w)
    got2 = wp.StepServeProgram.pack_weights(
        second, model, SimpleNamespace(rank=0, get=None), reuse=reuse
    )
    assert all(got2[n] is got1[n] for n in w)
    changed = dict(w, w_b=w["w_b"].copy())
    changed["w_b"][1, 1] = 2
    third = packer(changed)
    got3 = wp.StepServeProgram.pack_weights(
        third, model, SimpleNamespace(rank=0, get=None), reuse=reuse
    )
    assert got3["w_a"] is got1["w_a"] and got3["w_b"] is not got1["w_b"]
    assert got3["w_b"].tolist() == [[1, 1], [1, 2]]


def test_bind_shares_equal_bind_operands_and_counts_them_once():
    """A second bind with ``share`` takes the first's bind operands where
    their digests are equal and names them; the HBM line leaves them out.
    Control: a rotary operand with other values is laid fresh."""
    rope = np.zeros((16, 64), np.float32)
    good = {
        "qsa_fill_rope": np.ones((8, 128), np.float32),
        "qsa_fill_scales": np.array([0.5, 2.0], np.float32),
    }
    p1, _ = _double_with_bind(good)
    ops1 = _bind(p1, ((0.5, 2.0), rope))
    p2, _ = _double_with_bind(good)
    b = p2.spec.binding
    # The double's packer lays its one weight fresh; ``share`` passes reuse.
    pack = p2.pack_weights
    p2.pack_weights = lambda model, tensors, reuse=None: pack(model, tensors)
    from tests.runner.test_w0_interface import _model, _pool, _sink

    ops2 = wo.bind(
        p2,
        _model(),
        torch.device("cpu"),
        _pool(b),
        _sink(b),
        rank=0,
        constants=((0.5, 2.0), rope),
        share=ops1,
    )
    assert ops2.bound["qsa_fill_rope"] is ops1.bound["qsa_fill_rope"]
    assert sorted(ops2.shared) == ["qsa_fill_rope", "qsa_fill_scales"]
    assert "2 weights and bind operands" in wo.hbm_line(ops2, _model())
    other = dict(good, qsa_fill_rope=np.full((8, 128), 3.0, np.float32))
    p3, _ = _double_with_bind(other)
    pack3 = p3.pack_weights
    p3.pack_weights = lambda model, tensors, reuse=None: pack3(model, tensors)
    ops3 = wo.bind(
        p3,
        _model(),
        torch.device("cpu"),
        _pool(b),
        _sink(b),
        rank=0,
        constants=((0.5, 2.0), rope),
        share=ops1,
    )
    assert ops3.bound["qsa_fill_rope"] is not ops1.bound["qsa_fill_rope"]
    assert ops3.shared == ("qsa_fill_scales",)


# The second program's snapshot -----------------------------------------------------


def _snap(root, files):
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return str(root)


def test_second_snapshot_runs_the_loaded_package_and_names_the_differences(
    tmp_path, monkeypatch, caplog
):
    """With a bottomup package loaded from snapshot A, importing snapshot B
    returns A's module and logs the files that differ. Control: B's own
    package is never imported."""
    a = _snap(
        tmp_path / "a",
        {
            "REV": "aaaa",
            "bottomup/__init__.py": "",
            "bottomup/compose/qsa_fill.py": "x = 1\n",
            "bottomup/compose/step_serve.py": "WHICH = 'a'\n",
        },
    )
    b = _snap(
        tmp_path / "b",
        {
            "REV": "bbbb",
            "bottomup/__init__.py": "",
            "bottomup/compose/qsa_fill.py": "x = 2\n",
            "bottomup/compose/step_serve.py": "WHICH = 'a'\n",
        },
    )
    for name in [
        m for m in sys.modules if m == "bottomup" or m.startswith("bottomup.")
    ]:
        monkeypatch.delitem(sys.modules, name)
    pkg = types.ModuleType("bottomup")
    pkg.__file__ = f"{a}/bottomup/__init__.py"
    serve = types.ModuleType("bottomup.compose.step_serve")
    serve.WHICH = "a"
    monkeypatch.setitem(sys.modules, "bottomup", pkg)
    monkeypatch.setitem(sys.modules, "bottomup.compose", types.ModuleType("c"))
    monkeypatch.setitem(sys.modules, "bottomup.compose.step_serve", serve)
    monkeypatch.setattr(sys, "path", list(sys.path))
    assert wp.snapshot_differences(a, b) == ["bottomup/compose/qsa_fill.py"]
    assert wp.snapshot_differences(a, a) == []
    import logging

    with caplog.at_level(logging.WARNING):
        got = wp.import_snapshot(b, "bbbb")
    assert got is serve and b not in sys.path
    assert "files that differ: ['bottomup/compose/qsa_fill.py']" in caplog.text
