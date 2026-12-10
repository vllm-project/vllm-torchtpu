# SPDX-License-Identifier: Apache-2.0
"""q38 W0 with the combined part-0 keys: the span-clamp lane (ex.meta row 0
lane 7, ``span_clamp_lane`` v1) parsed from the sidecar, counted and logged on
served and shadow steps and never refused (runner/w0_program.py,
runner/w0_check.py, runner/w0_step.py); the context-balanced batch order over
the program's request shards (``VLLM_TPU_W0_LPT_SHARDS``, runner/w0_order.py);
and a ``DualW0`` whose 64-slot program holds the spare-rows GDN ring folding
its rings before a step the 32-slot program is picked for. Each check carries
a control that must read the other way."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.runner.test_w0_dual import _dual, _step
from tests.runner.test_w0_serve import MESH_ORDER, WORLD, _row, _so, _w0
from vllm_torchtpu.runner import w0_check, w0_order, w0_step
from vllm_torchtpu.runner import w0_program as wp

CLAMP_FORM = {
    "form": "span_clamp_lane",
    "lane": 7,
    "version": 1,
    "meaning": "requests whose landed slots passed the QSA span table's capacity",
}

# The span-clamp lane ---------------------------------------------------------------


def test_sidecar_span_clamp_lane_parsed_and_declared():
    """The combined keys' meta caps (dropped, timeout, marker, fill-over and
    span-clamp lanes) parse; lane 7 is a declared lane its writer must hold.
    Controls: version 2, two span-clamp lanes, and the form unknown to a
    reader without it refuse by name."""
    caps = [
        {"form": "dropped_lane", "lane": 3},
        {"form": "timeout_lane", "lane": 4},
        {"form": "marker_lane", "lane": 5, "value": 1447833687},
        {"form": "fill_over_lane", "lane": 6, "bits": {"requests": 1}},
        CLAMP_FORM,
    ]
    assert wp.span_clamp_of(caps) == 7
    assert wp.span_clamp_of(caps[:4]) is None
    # The lane forms are not cap forms: the cap test is the dropped lane's.
    assert wp.cap_refusal_of(caps).dropped_lane == 3
    prog = SimpleNamespace(span_clamp=7, side={})
    assert ("ex.meta", 7, "the span-clamp lane") in wp.declared_lanes(prog)
    assert wp.lanes_unwritten(prog, []) == [
        "the span-clamp lane (ex.meta lane 7): no writer named"
    ]
    with pytest.raises(wp.W0ProgramError, match="version 2"):
        wp.span_clamp_of([{**CLAMP_FORM, "version": 2}])
    with pytest.raises(wp.W0ProgramError, match="2 span-clamp lanes"):
        wp.span_clamp_of([CLAMP_FORM, {**CLAMP_FORM, "lane": 8}])
    with pytest.raises(wp.W0ProgramError, match="is not known"):
        wp.span_clamp_of([{"form": "span_clamp_lanes", "lane": 7}])


def _clamp_w0():
    w = _w0(0)
    w.watch.span_clamp = 7
    w.slots = 64
    return w


def test_served_summary_counts_a_clamp_and_refuses_nothing():
    """A served step whose rank 5 reads lane 7 = 3 and rank 2 = 1: no fault,
    one SPAN CLAMP line with the count by rank and the step's request slots,
    and the leg's counts. Control: the same rows with lane 7 at 0 log and
    count nothing; a program stating no span-clamp lane reads none."""
    w = _clamp_w0()
    off = w.plant_off
    sets = {5: [(7, 3)], 2: [(7, 1)]}
    rows = torch.stack(
        [_row(MESH_ORDER[m], 160, off, sets.get(MESH_ORDER[m], ())) for m in range(WORLD)]
    ).numpy()
    faults, lines = w.summary_faults(9, rows, live=(40, 121892))
    assert faults == {}
    (line,) = [x for x in lines if x.startswith("SPAN CLAMP")]
    assert "served step 9: 4 requests x QSA layers" in line
    assert "2: 1" in line and "5: 3" in line
    assert "40 live of 64 request slots, largest context 121892" in line
    assert "not refused" in line
    assert (w.watch.span_clamp_steps, w.watch.span_clamp_total) == (1, 4)
    assert w.watch.span_clamp_max == 4
    assert "steps with clamped QSA spans 1 of 1 read, clamps 4" in (
        w.watch.span_clamp_line()
    )
    clean = torch.stack([_row(MESH_ORDER[m], 160, off) for m in range(WORLD)]).numpy()
    faults, lines = w.summary_faults(10, clean, live=(40, 1))
    assert faults == {} and not [x for x in lines if "SPAN CLAMP" in x]
    assert w.watch.span_clamp_steps == 1
    plain = _w0(0)
    faults, lines = plain.summary_faults(11, rows, live=(40, 1))
    assert faults == {} and not [x for x in lines if "SPAN CLAMP" in x]
    assert plain.watch.span_clamp_steps == 0
    assert plain.watch.span_clamp_line() == "the program states no span-clamp lane"


def test_served_step_report_carries_its_live_requests():
    """Through a 64-slot served step and rank 0's report: the step's live
    requests and largest context ride the report, and its summary's lane 7
    is counted when the report is read. Control: the next unserved step's
    report carries none."""
    d = _dual()
    big = d.big
    big.watch.span_clamp = 7
    row = torch.zeros(1, w0_step.SUMMARY_LANES, dtype=torch.int32)
    row[0, 0], row[0, 1], row[0, 5], row[0, 7] = 10, 100, 1447833687, 6
    big._step = lambda *a, **k: ("m", "s", "x", "sel", row)
    hit, _, rep = _step(d, 40, ("serve", 1, 64))
    assert hit and rep.live == (40, 100)
    w0rep = rep.finish()
    assert w0rep.faults == {} and any("SPAN CLAMP served step 1: 6" in x for x in w0rep.lines)
    assert big.watch.span_clamp_steps == 1
    _, _, rep = _step(d, 40, None)
    assert rep.live is None


def test_shadow_drain_counts_a_clamp_without_disarming():
    """A shadow step's meta words with lane 7 = 2: the META line names the
    lane, a SPAN CLAMP line follows, nothing is seen that disarms. Control:
    lane 7 at 0 appends the lane and counts nothing."""
    w = w0_check.StepWatch(span_clamp=7)
    meta = np.zeros(128, np.int32)
    meta[0], meta[1], meta[7] = 10, 100, 2
    w.pending.append((1, "serving", ("a", "b"), 4, meta, None))
    lines = w.drain(lambda t: t)
    assert "span-clamp lane 7 = 2" in lines[0]
    assert any(x.startswith("SPAN CLAMP serving step 1: meta[7] = 2") for x in lines)
    assert w.seen is None and w.span_clamp_steps == 1
    w2 = w0_check.StepWatch(span_clamp=7)
    meta[7] = 0
    w2.pending.append((2, "serving", ("a",), 4, meta, None))
    lines = w2.drain(lambda t: t)
    assert "span-clamp lane 7 = 0" in lines[0] and len(lines) == 1
    assert w2.span_clamp_steps == 0


# The balanced batch order ----------------------------------------------------------


def test_shard_counts_follow_slot_position():
    """Shards are the program's slots split by position (index_bounds): 40
    live requests in 64 slots and 2 shards are 32 and 8. Control: slots that
    do not split refuse."""
    assert w0_order.shard_counts(40, 64, 2) == [32, 8]
    assert w0_order.shard_counts(64, 64, 2) == [32, 32]
    assert w0_order.shard_counts(20, 32, 2) == [16, 4]
    assert w0_order.shard_counts(10, 32, 2) == [10, 0]
    with pytest.raises(ValueError):
        w0_order.shard_counts(10, 64, 3)


def _no_improving_swap(w, slots, parts):
    """Whether no single swap between the heaviest and lightest occupied
    shards moves their loads nearer each other."""
    counts = w0_order.shard_counts(len(w), slots, parts)
    starts = np.cumsum([0, *counts])
    shards = [w[starts[p] : starts[p + 1]] for p in range(parts) if counts[p]]
    if len(shards) < 2:
        return True
    loads = [int(np.sum(s)) for s in shards]
    hi, lo = shards[int(np.argmax(loads))], shards[int(np.argmin(loads))]
    gap = max(loads) - min(loads)
    delta = np.subtract.outer(np.asarray(hi), np.asarray(lo))
    return not np.any((delta > 0) & (delta < gap))


class _Batch:
    """The input batch's request order: ids, contexts and each request's
    rows (4 a request) as swap_states moves them."""

    def __init__(self, ctx):
        n = len(ctx)
        self.num_reqs = n
        self.req_ids = [f"q{i}" for i in range(n)]
        self.num_computed_tokens_cpu = np.asarray(ctx, np.int64)
        self.rows = np.arange(4 * n).reshape(n, 4)
        self.swaps = []

    def swap_states(self, i, j):
        self.swaps.append((i, j))
        self.req_ids[i], self.req_ids[j] = self.req_ids[j], self.req_ids[i]
        c = self.num_computed_tokens_cpu
        c[i], c[j] = c[j], c[i]
        self.rows[[i, j]] = self.rows[[j, i]]


def test_balance_moves_whole_requests_across_shards_only():
    """64 requests, the long ones in shard 0: the swaps cross shards, every
    request's rows stay together and its own, requests not swapped keep their
    slots, each shard keeps 32 requests, the busiest shard's contexts drop to
    within one request of half and no improving swap remains. Control: the
    order as given leaves shard 0 holding all the long contexts."""
    rng = np.random.default_rng(3)
    ctx = np.concatenate([rng.integers(90_000, 150_000, 32), rng.integers(500, 4_000, 32)])
    before = w0_order.shard_loads(ctx, 64, 2)
    assert before[0] > 20 * before[1]
    swaps = w0_order.balance(ctx, 64, 2)
    b = _Batch(ctx)
    for i, j in swaps:
        assert i < 32 <= j
        b.swap_states(i, j)
    moved = {k for s in swaps for k in s}
    for k in range(64):
        rid = int(b.req_ids[k][1:])
        assert list(b.rows[k]) == [4 * rid + t for t in range(4)]
        if k not in moved:
            assert rid == k
    after = w0_order.shard_loads(b.num_computed_tokens_cpu, 64, 2)
    assert sum(after) == sum(before)
    assert max(after) - sum(after) / 2 <= ctx.max()
    assert _no_improving_swap(b.num_computed_tokens_cpu, 64, 2)
    # Balanced already: no swap.
    assert w0_order.balance(b.num_computed_tokens_cpu, 64, 2) == []


def test_balance_partial_shards_and_random_batches():
    """40 live in 64 slots (shards of 32 and 8): the long requests go to the
    8-request shard until no swap helps; random batches of every size end
    with no improving swap and the busiest shard no heavier. Control: one
    occupied shard (12 live of 32 slots in 2 shards) swaps nothing."""
    rng = np.random.default_rng(7)
    for _ in range(200):
        slots = int(rng.choice([32, 64]))
        parts = int(rng.choice([2, 4]))
        n = int(rng.integers(1, slots + 1))
        ctx = rng.integers(100, 160_000, n)
        before = max(w0_order.shard_loads(ctx, slots, parts))
        b = _Batch(ctx)
        for i, j in w0_order.balance(ctx, slots, parts):
            b.swap_states(i, j)
        assert max(w0_order.shard_loads(b.num_computed_tokens_cpu, slots, parts)) <= before
        if parts == 2:
            assert _no_improving_swap(b.num_computed_tokens_cpu, slots, parts)
        assert sorted(b.req_ids) == sorted(f"q{i}" for i in range(n))
    ctx = np.asarray([100] * 32 + [100_000] * 8)
    b = _Batch(ctx)
    for i, j in w0_order.balance(ctx, 64, 2):
        b.swap_states(i, j)
    loads = w0_order.shard_loads(b.num_computed_tokens_cpu, 64, 2)
    assert loads == [28 * 100 + 4 * 100_000, 4 * 100 + 4 * 100_000]
    assert w0_order.balance(rng.integers(1, 10**5, 12), 32, 2) == []


def _order_runner(ctx):
    return SimpleNamespace(
        input_batch=_Batch(ctx),
        supports_mm_inputs=False,
        max_num_tokens=256,
        max_num_reqs=64,
        _dp_target_bucket=None,
        _w0_e_step=False,
        warmup_done=True,
    )


def test_decide_balances_a_flagged_step_and_counts_it():
    """VLLM_TPU_W0_LPT_SHARDS=2: a flagged 48-live step's batch is swapped
    before the step's request ids and contexts are taken, which follow the
    batch's new order; the leg's counts read one step reordered. Controls:
    an unflagged step (stock's) and a W0 without the knob leave the batch
    order as it stands."""
    ctx = [120_000 - 1000 * i for i in range(32)] + [2_000] * 16
    w = _w0(0)
    w.slots = 64
    w.order = w0_order.OrderCounts(2)
    so = _so(ctx)
    so.w0 = ("serve", 1, 64)
    runner = _order_runner(ctx)
    w.decide(runner, so, 1)
    b = runner.input_batch
    assert runner._w0_e_step and b.swaps
    assert w.pending.req_ids == tuple(b.req_ids[:48])
    assert w.pending.ctx == [int(c) for c in b.num_computed_tokens_cpu[:48]]
    loads = w0_order.shard_loads(b.num_computed_tokens_cpu, 64, 2)
    assert max(loads) < max(w0_order.shard_loads(ctx, 64, 2))
    assert w.order.steps == 1 and w.order.reordered == 1
    assert w.order.swaps == len(b.swaps)
    assert "steps balanced 1, reordered 1" in w.order.line()
    so2 = _so(ctx)
    so2.w0 = None
    runner2 = _order_runner(ctx)
    w.decide(runner2, so2, 1)
    assert not runner2.input_batch.swaps and w.order.steps == 1
    plain = _w0(0)
    plain.slots = 64
    runner3 = _order_runner(ctx)
    plain.decide(runner3, so, 1)
    assert runner3._w0_e_step and not runner3.input_batch.swaps
    assert plain.pending.req_ids == tuple(f"q{i}" for i in range(48))


# The dual programs with the ring ---------------------------------------------------


def test_dual_ring_program_folds_before_the_other_programs_step():
    """The 64-slot program holds the ring: a step the 32-slot program is
    picked for (flagged, or stock's by live count) first has the ring
    program's counters kept and its rings folded, counted as the other
    program's; a step the ring program serves folds nothing outside its own
    path. Control: a dual whose programs hold no ring folds nothing."""
    d = _dual()
    calls = []
    big = d.big
    big.fold_op = object()
    big._fold_before_stock = lambda runner, other=False: calls.append(("fold", other))
    big._ring_keep = lambda runner: calls.append("keep")
    big.ring = object()
    hit, _, _ = _step(d, 24, ("serve", 1, 32))
    assert hit and calls == ["keep", ("fold", True)]
    calls.clear()
    hit, _, _ = _step(d, 6, None)
    assert not hit and calls == ["keep", ("fold", True)]
    calls.clear()
    big.ring = None
    hit, _, _ = _step(d, 40, ("serve", 2, 64))
    assert hit and calls == []
    plain = _dual()
    hit, _, _ = _step(plain, 24, ("serve", 1, 32))
    assert hit and plain.big.fold_op is None and plain.small.fold_op is None


def test_ring_counts_line_names_the_other_programs_folds():
    """The RING line reads the F runs on steps the other program was picked
    for beside all F runs. Control: a fold before stock is not counted
    there."""
    c = w0_step.RingCounts()
    c.f_runs, c.f_rows, c.other_runs, c.other_rows = 5, 40, 3, 30
    line = c.line(0)
    assert "F runs 5 (40 requests folded; on steps the other program was picked " in line
    assert "for 3 runs, 30 requests)" in line


# F paired by its ring form ---------------------------------------------------------


def test_fold_paired_by_equal_ring_form_digest(tmp_path):
    """F made for another ring key is taken where its ring-form digest equals
    the ring key's (from the ring key's sidecar, or from the record laid
    beside its module), and says so. Controls: a different digest, a record
    naming another ring key, and no digest on either side refuse by name."""
    from tests.runner.test_w0_gdnring import _fold_files

    rf = {"digest": "de5103cfd427f6e0a78a67a7", "version": 1, "form": {}}
    path, side = _fold_files(tmp_path, fold_of="8212b5a7", ring_form=rf)
    side["key"] = "4983f216"
    side["ring_form"] = rf
    f = wp.FoldExport.read(path, side, 8, "static")
    assert f.pairing.startswith("ring_form de5103cfd427f6e0a78a67a7 v1")
    del side["ring_form"]
    rec = tmp_path / "4983f216.ringform.json"
    rec.write_text(json.dumps({**rf, "ring_key": "4983f216"}))
    f = wp.FoldExport.read(path, side, 8, "static", ring_record=str(rec))
    assert str(rec) in f.pairing
    (tmp_path / "same").mkdir()
    same, side2 = _fold_files(tmp_path / "same", fold_of="4983f216")
    side2["key"] = "4983f216"
    assert wp.FoldExport.read(same, side2, 8, "static").pairing == "fold_of"
    rec.write_text(json.dumps({**rf, "ring_key": "8212b5a7"}))
    with pytest.raises(wp.W0ProgramError, match="names ring key '8212b5a7'"):
        wp.FoldExport.read(path, side, 8, "static", ring_record=str(rec))
    side["ring_form"] = {**rf, "digest": "0" * 24}
    with pytest.raises(wp.W0ProgramError, match="is not the ring key's"):
        wp.FoldExport.read(path, side, 8, "static")
    (tmp_path / "bare").mkdir()
    bare, side3 = _fold_files(tmp_path / "bare", fold_of="8212b5a7")
    side3["key"] = "4983f216"
    with pytest.raises(wp.W0ProgramError, match="made for '8212b5a7'"):
        wp.FoldExport.read(bare, side3, 8, "static")


def test_core_counters_line_every_knob(monkeypatch, caplog):
    """VLLM_TPU_W0_CORE_LOG_EVERY=3: the core's counters line every third
    decision. Control: unset, no line in the first 3 decisions."""
    import logging

    from vllm_torchtpu.core import w0_core

    monkeypatch.setenv("VLLM_TPU_W0_CORE_LOG_EVERY", "3")
    c = w0_core.Core(schedule=None)
    with caplog.at_level(logging.INFO):
        for _ in range(6):
            c._note("serve")
    lines = [r.getMessage() for r in caplog.records if "q38 W0 CORE steps" in r.getMessage()]
    assert len(lines) == 2 and "'serve': 6" in lines[-1]
    monkeypatch.delenv("VLLM_TPU_W0_CORE_LOG_EVERY")
    caplog.clear()
    c = w0_core.Core(schedule=None)
    with caplog.at_level(logging.INFO):
        for _ in range(3):
            c._note("serve")
    assert not [r for r in caplog.records if "q38 W0 CORE steps" in r.getMessage()]


# The token form and the drafts part beside the ring and two programs ---------------


def _token_backbone():
    from vllm_torchtpu.runner.w0_step import FIRST_LAYER

    ple = SimpleNamespace(
        _cs=(4, 2, 0), hidden_size=2560, hc_count=4, conv_state_len=3, prefix="ple"
    )
    layers = [SimpleNamespace(ple=None) for _ in range(FIRST_LAYER + 1)]
    layers[FIRST_LAYER] = SimpleNamespace(ple=ple)
    return SimpleNamespace(layers=layers, host_ple_index=None)


def test_token_form_arms_at_any_slot_count_but_not_with_the_ring():
    """The token form arms for the 64-slot program alone and as a multi-program
    member at 32, 16 or 8 slots (its PLE tables and save set are sized by the
    binding's request slots). Control: with the spare-rows ring it refuses by
    name."""
    from vllm_torchtpu.runner.w0_check import Schedule

    def w0(label="", slots=None):
        w = object.__new__(w0_step.W0)
        w.schedule = Schedule(first=0, every=0, readback=0)
        w.label, w.slots = label, slots
        return w

    prog = SimpleNamespace(
        fin_entry=2, entry_role="rowfinite", spec=SimpleNamespace(gdn_ring=None)
    )
    rows = w0()._token_form(_token_backbone(), prog)
    assert rows > 0
    for slots in (32, 16, 8):
        assert w0(f"{slots}-slot", slots)._token_form(_token_backbone(), prog) == rows
    ring = SimpleNamespace(
        fin_entry=2, entry_role="rowfinite", spec=SimpleNamespace(gdn_ring=object())
    )
    with pytest.raises(RuntimeError, match="spare-rows GDN ring is not checked"):
        w0("16-slot", 16)._token_form(_token_backbone(), ring)


def test_drafts_part_refused_with_the_ring_or_two_programs(tmp_path, monkeypatch):
    """A program file naming a drafts part: with the spare-rows ring or as a
    DualW0 program the bind refuses by name; the program's own file is read,
    not VLLM_TPU_W0_PROGRAM. Control: the one program without the ring goes
    on to load the part (here failing on the empty sidecar, not refused)."""
    pf = tmp_path / "w0-x.json"
    conf = {"root": "r", "rev": "v", "plan": "p", "step": "s", "module": "m.json"}
    pf.write_text(json.dumps({**conf, "drafts_module": "d.json"}))
    monkeypatch.setenv("TPU_MK_PROGRAM_ROOT", str(tmp_path))
    monkeypatch.setattr(w0_step.envs, "VLLM_TPU_W0_PROGRAM", "")

    def w0(label=""):
        w = object.__new__(w0_step.W0)
        w.program_file, w.label = str(pf), label
        return w

    ring = SimpleNamespace(spec=SimpleNamespace(gdn_ring=object()), side={})
    plain = SimpleNamespace(spec=SimpleNamespace(gdn_ring=None), side={})
    with pytest.raises(RuntimeError, match="drafts part with the spare-rows GDN ring"):
        w0()._bind_drafts(None, ring, None, None)
    with pytest.raises(RuntimeError, match=r"two programs \(64-slot\)"):
        w0("64-slot")._bind_drafts(None, plain, None, None)
    with pytest.raises(Exception) as e:
        w0()._bind_drafts(None, plain, None, None)
    assert "is not built" not in str(e.value)


# The serving counters at the stored module's rows -----------------------------------

# W8F 58d4f37b3c06a4095b9f8afd's sidecar outputs and out_avals (8 TP ranks, 32
# rows a rank): ex.fin is 128 rows a rank, the step's rows are 32.
W8F_OUTPUTS = ["out.streams", "out.mixed", "qsa.sink", "ex.fin", "ex.meta"]
W8F_AVALS = [
    [[256, 10240], "bfloat16"],
    [[256, 2560], "bfloat16"],
    [[256, 2051], "int32"],
    [[1024, 128], "int32"],
    [[64, 128], "int32"],
]


def _w8f_binding(rows=32):
    return SimpleNamespace(
        rows=rows, hc=4, hidden=2560, sink_rows=rows + 1, sink_width=2051, tp=8
    )


def test_counter_outputs_take_the_stored_modules_rows():
    """The program op's outputs at each rank's shape: the rows and the sink at
    the binding's, ex.fin and ex.meta at the stored module's out_avals over the
    ranks (W8F: ex.fin 128 rows a rank against 32 step rows), the sink at the
    binding's 33 rows over the module's 32. Controls: no stored module keeps
    the binding's shapes; a row output or dtype unlike the module's, a sink
    of more rows than the binding's, and a dim 0 that does not split over the
    ranks refuse by name."""
    slots = {
        o.name: (tuple(o.shape), o.dtype)
        for o in wp.output_slots(_w8f_binding(), W8F_OUTPUTS, W8F_AVALS)
    }
    assert slots["ex.fin"] == ((128, 128), torch.int32)
    assert slots["ex.meta"] == ((8, 128), torch.int32)
    assert slots["out.streams"] == ((32, 10240), torch.bfloat16)
    assert slots["qsa.sink"] == ((33, 2051), torch.int32)
    plain = {o.name: tuple(o.shape) for o in wp.output_slots(_w8f_binding(), W8F_OUTPUTS)}
    assert plain["ex.fin"] == (32, 128)
    with pytest.raises(wp.W0ProgramError, match=r"out.streams at \[64, 10240\]"):
        wp.output_slots(_w8f_binding(), W8F_OUTPUTS, [[[512, 10240], "bfloat16"], *W8F_AVALS[1:]])
    with pytest.raises(wp.W0ProgramError, match=r"qsa.sink at \[34, 2051\]"):
        wp.output_slots(_w8f_binding(), W8F_OUTPUTS, [*W8F_AVALS[:2], [[272, 2051], "int32"], *W8F_AVALS[3:]])
    with pytest.raises(wp.W0ProgramError, match="ex.fin as float32"):
        wp.output_slots(_w8f_binding(), W8F_OUTPUTS, [*W8F_AVALS[:3], [[1024, 128], "float32"], W8F_AVALS[4]])
    with pytest.raises(wp.W0ProgramError, match="does not split over 8 ranks"):
        wp.output_slots(_w8f_binding(), W8F_OUTPUTS, [*W8F_AVALS[:3], [[1020, 128], "int32"], W8F_AVALS[4]])
    with pytest.raises(wp.W0ProgramError, match="returns 4 outputs"):
        wp.output_slots(_w8f_binding(), W8F_OUTPUTS, W8F_AVALS[:4])


def _fin_op(name, shape, fin):
    """A program op returning ``fin`` (the module's ex.fin of a rank), traced
    at ``shape`` (the declared output slot), as build_program_op registers its
    fake."""

    @torch.library.custom_op(f"w0final_test::{name}", mutates_args=())
    def op(x: torch.Tensor) -> torch.Tensor:
        return fin.clone()

    @op.register_fake
    def _(x):
        return x.new_empty(shape, dtype=torch.int32)

    return op


def _served_summary(op, live, rows=32):
    """The served step's summary row as the compiled step model computes it:
    the op's ex.fin read by ``serve_summary`` in one torch.compile graph."""
    x = torch.ones(rows, 4)
    plant = torch.zeros(4, dtype=torch.int32)
    live_rows = torch.tensor([live * 4], dtype=torch.int32)

    def step(x, live_rows, plant):
        return w0_step.serve_summary(
            None, op(x), x, live_rows, plant, w0_check.FinLive(1, "live_mask"), window=4
        )

    torch._dynamo.reset()
    return torch.compile(step, backend="eager", fullgraph=True, dynamic=False)(
        x, live_rows, plant
    )


def test_live_four_in_the_eight_slot_band_reads_ex_fin_at_the_modules_rows():
    """W8F at live 4 (16 live rows of 32): the module's ex.fin, 128 rows a rank
    with lane 1 set on rows 0-15, read through the program op at the slot
    ``output_slots`` declares, gives no fin fault and no flagged row; so does
    live 8. Control: the op declared at the step's 32 rows (the shape the
    four-program leg j-199e53fe ran) traces fin.reshape(32, -1), reads rows 0,
    4, 8, ... and faults 'fin' with no flagged live row, as all 8 ranks of its
    first 8-slot served step did."""
    (fin_slot,) = (
        o for o in wp.output_slots(_w8f_binding(), W8F_OUTPUTS, W8F_AVALS) if o.name == "ex.fin"
    )
    for live in (4, 8):
        fin = torch.zeros(128, 128, dtype=torch.int32)
        fin[: live * 4, 1] = 1
        got = _served_summary(_fin_op(f"slot{live}", tuple(fin_slot.shape), fin), live)
        assert int(got[w0_step.S_FIN]) == 0
        assert int(got[w0_step.S_ROWFINITE]) == 0
        assert int(got[w0_step.S_NONFINITE]) == 0
        old = _served_summary(_fin_op(f"rows{live}", (32, 128), fin), live)
        assert int(old[w0_step.S_FIN]) == 1
        assert int(old[w0_step.S_ROWFINITE]) == 0
