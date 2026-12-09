# SPDX-License-Identifier: Apache-2.0
"""q38 W0's stall record (runner/w0_ring.py): each served program step's
host inputs and flag words, the KV connector's stage-3 landings, written out
by the stall watchdog's hook (stall_watchdog.py). Each check carries a
planted control."""

import json
import logging
from types import SimpleNamespace

import numpy as np
import torch

from tests.runner.test_w0_dual import _dual, _step
from vllm_torchtpu import stall_watchdog
from vllm_torchtpu.runner import w0_ring, w0_step


class _Table:
    def __init__(self, rows):
        self.a = np.zeros((64, 16), np.int32)
        self.num_blocks_per_row = np.zeros(64, np.int32)
        for i, row in enumerate(rows):
            self.a[i, : len(row)] = row
            self.num_blocks_per_row[i] = len(row)

    def get_numpy_array(self):
        return self.a


def _runner(groups):
    return SimpleNamespace(
        input_batch=SimpleNamespace(
            block_table=SimpleNamespace(block_tables=[_Table(g) for g in groups])
        ),
        max_num_tokens=256,
        max_num_reqs=64,
    )


def _program(w, flag_words):
    w.program = SimpleNamespace(
        spec=SimpleNamespace(export_key="k"),
        reset_flags=(("qsai_tcflag", 1, None), ("qsai_scflag", 1, None)),
    )
    w.ops = SimpleNamespace(
        scratch={
            "qsai_tcflag": torch.tensor(flag_words, dtype=torch.int32),
            "qsai_scflag": torch.zeros(4, dtype=torch.int32),
        }
    )


def test_ring_records_served_steps_and_the_hook_writes_them(
    tmp_path, monkeypatch, caplog
):
    """Served 32-slot steps are recorded with their flag, live count,
    contexts, each group's block table rows cut to the longest row, flag
    words 0 and 16 copied at the step's entry, the first words after it and
    the last step's words again at the stall;
    a stage-3 landing logged by the connector is kept with its time; the
    stall hook writes the file and logs the tail. Control: a step the
    program left to stock is not recorded."""
    monkeypatch.setenv("CDK_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(stall_watchdog, "_on_stall", [])
    monkeypatch.setattr(stall_watchdog, "_seconds", lambda: 60.0)
    monkeypatch.setattr(w0_ring, "RING", None)
    ring = w0_ring.install(3)
    assert ring is w0_ring.RING and stall_watchdog._on_stall == [ring.dump]
    d = _dual()
    _program(d.small, [7, 7, 0, 0] + [0] * 12 + [12])
    _program(d.big, [1, 0, 0, 0])
    groups = [[[11, 12, 13]] + [[21]] * 7, [[5]] * 7 + [[6, 7]]]
    orig = w0_step.DualW0.decide

    def decide(self, runner, so, n):
        runner.input_batch.block_table = _runner(groups).input_batch.block_table
        for w in self.programs:
            w._runner = runner
        return orig(self, runner, so, n)

    monkeypatch.setattr(w0_step.DualW0, "decide", decide)
    step = d.small._step

    def call(*a, **k):
        # The call completes its protocol: word 0 of the 32-slot tcflag reads
        # 12 after it, 7 before.
        out = step(*a, **k)
        d.small.ops.scratch["qsai_tcflag"][0] = 12
        return out

    d.small._step = call
    # The pod's vLLM logging config holds the vllm logger at INFO.
    caplog.set_level(logging.INFO, logger="vllm")
    conn = logging.getLogger("vllm.vllm_torchtpu.distributed.kv_transfer.tpu_connector")
    conn.info(
        "%s",
        json.dumps({"event": "raiden_stage3_receiver_complete", "num_tokens": 117444}),
    )
    conn.info("Stage-3 admission A/B stats rank3 mode=ON")  # not a landing
    hit, _, _ = _step(d, 8, ("serve", 1, 32))
    assert hit
    hit, _, _ = _step(d, 24, ("serve", 2, 32), rows=256)  # control: stock:bucket
    assert not hit and len(ring.steps) == 1
    # The stalled call sets word 16 after the copies above were taken.
    d.small.ops.scratch["qsai_tcflag"][16] = 1
    with caplog.at_level(logging.WARNING):
        stall_watchdog.run_stall_hooks(75.0)
    (path,) = tmp_path.glob("w0-ring-rank3-*.json")
    snap = json.loads(path.read_text())
    (rec,) = snap["steps"]
    assert rec["flag"] == ["serve", 1, 32] and rec["live"] == 8
    assert rec["program"] == "32-slot" and rec["rows"] == 128
    assert rec["ctx"] == [100] * 8 and rec["served"] == 0
    assert rec["block_tables"] == {
        "0": [[11, 12, 13]] + [[21, 0, 0]] * 7,
        "1": [[5, 0]] * 7 + [[6, 7]],
    }
    assert rec["flags"] == {
        "qsai_tcflag": [12, 7, 0, 0] + [0] * 12 + [12],
        "qsai_scflag": [0, 0, 0, 0],
    }
    # Words 0 and 16 copied at the step's entry, before the call wrote word 0
    # (these buffers hold 17 and 4 words). Control: the copy after the call
    # above reads the call's 12.
    assert rec["flags_entry"] == {"qsai_tcflag": [7, 12], "qsai_scflag": [0]}
    # The other nonzero words at entry, [word, value].
    assert rec["flags_entry_nonzero"] == {"qsai_tcflag": [[1, 7]], "qsai_scflag": []}
    # Read again at the stall: word 16 as the device holds it then. Control:
    # the copies taken at entry and after the dispatch keep 12.
    assert rec["flags_stall"] == {"qsai_tcflag": [12, 1], "qsai_scflag": [0]}
    assert rec["flags_stall_nonzero"] == {"qsai_tcflag": [[1, 7]], "qsai_scflag": []}
    assert "flags_dev" not in rec
    (landing,) = snap["landings"]
    assert "117444" in landing[1] and snap["idle_s"] == 75.0
    assert "q38 W0 RING (rank 3): stall 75 s; 1 steps recorded" in caplog.text
    assert "q38 W0 RING step (rank 3)" in caplog.text
    root = logging.getLogger("vllm")
    for h in [h for h in root.handlers if isinstance(h, w0_ring._Landings)]:
        root.removeHandler(h)


def test_ring_keeps_the_sink_rows_draft_step0_read(tmp_path, monkeypatch):
    """After a served step's draft step 0 the record holds each request's
    sink row, its 16-row block, the count, min and max of the selected
    entries and a digest of the row. Controls: a second draft call with no
    new served step attaches nothing; a step whose draft copy never landed
    reads as not read."""
    monkeypatch.setenv("CDK_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(stall_watchdog, "_on_stall", [])
    monkeypatch.setattr(stall_watchdog, "_seconds", lambda: 60.0)
    monkeypatch.setattr(w0_ring, "RING", None)
    ring = w0_ring.install(0)
    d = _dual()
    _program(d.small, [12] * 17)
    orig = w0_step.DualW0.decide

    def decide(self, runner, so, n):
        runner.input_batch.block_table = _runner([[[1]] * 10]).input_batch.block_table
        for w in self.programs:
            w._runner = runner
        return orig(self, runner, so, n)

    monkeypatch.setattr(w0_step.DualW0, "decide", decide)
    carry = torch.full((257, 6), -1, dtype=torch.int32)
    holder = torch.nn.Module()
    holder.register_buffer("_selection_rows", carry, persistent=False)
    drafter = SimpleNamespace(draft_model=torch.nn.Sequential(holder))
    hit, _, _ = _step(d, 10, ("serve", 1, 32))
    assert hit
    carry[:10, :3] = torch.arange(30, dtype=torch.int32).reshape(10, 3)
    rows = torch.arange(3, 43, 4, dtype=torch.int32)  # each request's last row
    ring.after_draft(drafter, 10, rows)
    carry[0, 0] = 99  # after the copy: not in the record
    ring.after_draft(drafter, 10, rows + 1)  # control: no new served step
    rec = ring.snapshot()["steps"][-1]
    assert [e[:5] for e in rec["draft"][:2]] == [[3, 0, 3, 0, 2], [7, 0, 3, 3, 5]]
    assert rec["draft"][9][:2] == [39, 2] and len(rec["draft"]) == 10
    assert len({e[5] for e in rec["draft"]}) == 10
    hit, _, _ = _step(d, 10, ("serve", 2, 32))
    ring.after_draft(drafter, 10, rows)
    ring.steps[-1]["draft_rows"] = torch.empty(0).to("meta")  # never lands
    assert ring.snapshot()["steps"][-1]["draft"]["rows"] == "not copied"
    # A step whose copies are still pending at the stall (its event's query
    # is False) reads "not landed"; one whose event is done keeps its rows.
    pending = SimpleNamespace(query=lambda: False)
    ring.steps[-1]["draft_event"] = pending
    ring.steps[-1]["flags_event"] = pending
    last = ring.snapshot()["steps"][-1]
    assert last["draft"] == "not landed" and last["flags_landed"] is False
    ring.steps[-2]["draft_event"] = SimpleNamespace(query=lambda: True)
    assert isinstance(ring.snapshot()["steps"][-2]["draft"], list)
    root = logging.getLogger("vllm")
    for h in [h for h in root.handlers if isinstance(h, w0_ring._Landings)]:
        root.removeHandler(h)


def test_ring_off_without_the_watchdog_and_hooks_survive_a_raise(monkeypatch):
    """No watchdog, no ring and served steps record nothing. A hook that
    raises does not stop the next one."""
    monkeypatch.setattr(stall_watchdog, "_seconds", lambda: 0.0)
    monkeypatch.setattr(w0_ring, "RING", None)
    assert w0_ring.install(0) is None
    d = _dual()
    hit, _, _ = _step(d, 24, ("serve", 1, 32))
    assert hit and w0_ring.RING is None
    seen = []
    monkeypatch.setattr(stall_watchdog, "_on_stall", [])

    def bad(idle):
        raise RuntimeError("planted")

    stall_watchdog.on_stall(bad)
    stall_watchdog.on_stall(seen.append)
    stall_watchdog.run_stall_hooks(61.0)
    assert seen == [61.0]
