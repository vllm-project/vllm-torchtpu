# SPDX-License-Identifier: Apache-2.0
"""q38 W0 on a decode of up to 128 seats: the arm check against an engine
holding more requests than the program's slots, a 128-slot program above
the 64-slot one (``VLLM_TPU_W0_PROGRAM_128``: the core's bands, the ranks'
dispatch in the 512-row bucket), the meta lanes' liveness bounds at the
program's rows, the core's served request-steps counter, and the
row-sharded indexer's predicate at a 512-token budget. Each check carries a
planted control that must fail or route the other way."""

from types import SimpleNamespace

import pytest
import torch

from tests.runner.test_w0_dual import _step
from tests.runner.test_w0_serve import _so, _w0
from vllm_torchtpu.core import w0_core
from vllm_torchtpu.models.vllm.qwen4_exp.qsa import compressed_row_shard_applies
from vllm_torchtpu.runner import w0_check, w0_step
from vllm_torchtpu.runner.w0_check import Schedule

BANDS = (
    w0_core.ProgramRange(41, 64, 64),
    w0_core.ProgramRange(65, 128, 128),
)
PADDINGS = [16, 32, 48, 64, 128, 256, 320, 384, 448, 512]


def _engine(max_num_reqs=128, paddings=PADDINGS):
    return SimpleNamespace(
        speculative_config=SimpleNamespace(method="mtp", num_speculative_tokens=3),
        max_num_reqs=max_num_reqs,
        max_num_tokens=paddings[-1],
        num_tokens_paddings=list(paddings),
        _dp_lockstep_enabled=lambda: False,
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
    )


def _env(monkeypatch, program_128=""):
    monkeypatch.setattr(w0_step.envs, "VLLM_TPU_W0", "serve", raising=False)
    monkeypatch.setattr(w0_step.envs, "VLLM_TPU_W0_STANDIN", 0.0, raising=False)
    monkeypatch.setenv("VLLM_TPU_W0_MIN_LIVE", "41")
    for s in w0_core.SMALL_PROGRAM_SLOTS:
        monkeypatch.delenv(f"VLLM_TPU_W0_PROGRAM_{s}", raising=False)
    if program_128:
        monkeypatch.setenv("VLLM_TPU_W0_PROGRAM_128", program_128)
    else:
        monkeypatch.delenv("VLLM_TPU_W0_PROGRAM_128", raising=False)


# The arm check -------------------------------------------------------------------


def test_64_slot_program_arms_on_an_engine_of_128_seats(monkeypatch):
    """The one 64-slot program at max_num_seqs 128 and a 512 budget: it arms
    (its 256-row bucket is there) and keeps its own 64 slots and 256 rows.
    Controls: no 256-token bucket, and an engine of 32 seats, refuse at
    init."""
    _env(monkeypatch)
    w = w0_step.maybe_create(_engine())
    assert isinstance(w, w0_step.W0) and w.not_loaded is None
    assert (w._slots(None), w._rows(None)) == (64, 256)
    w = w0_step.maybe_create(_engine(paddings=[16, 128, 384, 512]))
    assert w.not_loaded[0] == "init" and "no 256-token bucket" in w.not_loaded[1]
    w = w0_step.maybe_create(_engine(max_num_reqs=32, paddings=[16, 128]))
    assert "max_num_reqs 32 < the program's 64 request slots" in w.not_loaded[1]


def test_128_slot_program_beside_the_64_slot_one(monkeypatch):
    """``VLLM_TPU_W0_PROGRAM_128`` set: two programs, 64 slots at 256 rows and
    128 slots at 512 rows under their own tags, both armed at init on an
    engine of 128 seats with a 512 budget. Control: an engine of 64 seats
    leaves the 128-slot program not loaded at init."""
    _env(monkeypatch, "/root/w0root/w0-128.json")
    d = w0_step.maybe_create(_engine())
    assert isinstance(d, w0_step.DualW0)
    assert [(w.slots, w.rows, w.tag) for w in d.programs] == [
        (64, 256, w0_step.TAG),
        (128, 512, f"{w0_step.TAG}_s128"),
    ]
    assert d.programs[1].program_file == "/root/w0root/w0-128.json"
    assert all(w.not_loaded is None for w in d.programs)
    assert [w.min_live for w in d.programs] == [41, 65]
    d = w0_step.maybe_create(_engine(max_num_reqs=64, paddings=[16, 128, 256]))
    big, large = d.programs
    assert big.not_loaded is None
    assert "max_num_reqs 64 < the program's 128 request slots" in large.not_loaded[1]


# The core ------------------------------------------------------------------------


def test_programs_of_with_a_128_slot_program(monkeypatch):
    """The 64-slot program from ``VLLM_TPU_W0_MIN_LIVE`` to 64 and the 128-slot
    one from 65 to 128; with a 32-slot program too, three bands. Control:
    unset, one 64-slot band."""
    _env(monkeypatch, "/root/w0root/w0-128.json")
    assert w0_core.programs_of() == BANDS
    monkeypatch.setenv("VLLM_TPU_W0_PROGRAM_32", "/root/w0root/w0-32.json")
    monkeypatch.setenv("VLLM_TPU_W0_MIN_LIVE_32", "8")
    assert w0_core.programs_of() == (
        w0_core.ProgramRange(8, 32, 32),
        w0_core.ProgramRange(33, 64, 64),
        w0_core.ProgramRange(65, 128, 128),
    )
    _env(monkeypatch)
    assert w0_core.programs_of() == (w0_core.ProgramRange(41, 64, 64),)


def _core():
    c = w0_core.Core(Schedule(first=0, every=0, readback=0), programs=BANDS)
    c.armed = True
    c.capacity = {64: lambda ctx: "", 128: lambda ctx: ""}
    return c


def test_core_routes_65_to_128_live_to_the_128_slot_program():
    """100 and 65 live go to 128 slots, 64 and 41 to 64 slots, 40 and 129 to
    stock."""
    c = _core()
    assert c.decide(_so([100] * 100)) == ("serve", 1, 128)
    assert c.decide(_so([100] * 65)) == ("serve", 2, 128)
    assert c.decide(_so([100] * 64)) == ("serve", 3, 64)
    assert c.decide(_so([100] * 41)) == ("serve", 4, 64)
    assert c.decide(_so([100] * 40)) is None
    assert c.decide(_so([100] * 129)) is None
    assert c.decisions == {"serve:128": 2, "serve:64": 2, "none:live": 2}


def _mro(seq, ran=True, faults=None):
    return SimpleNamespace(
        w0=w0_core.W0Report(seq, ran, True, faults=faults or {}),
        req_ids=[],
        sampled_token_ids=[],
    )


def test_core_counts_served_request_steps(monkeypatch):
    """Lead L1082: the CORE line carries the steps W0 served and the sum of
    their live requests, by program. A served 100-live step adds 100 to the
    128-slot program and a served 50-live step 50 to the 64-slot one.
    Controls: a step the ranks did not run, a declined one, a shadow step and
    an unflagged step add nothing."""
    logged = []
    monkeypatch.setattr(
        w0_core.logger, "info", lambda fmt, *a: logged.append(fmt % a), raising=False
    )
    monkeypatch.setattr(w0_core.logger, "error", lambda *a: None, raising=False)
    c = _core()
    for live, seq in ((100, 1), (50, 2)):
        so = _so([100] * live)
        so.w0 = c.decide(so)
        assert so.w0[1] == seq
        assert c.before(None, so, _mro(seq)) is None
    assert c.served == {128: [1, 100], 64: [1, 50]}
    so = _so([100] * 70)
    so.w0 = ("serve", 3, 128)
    c.before(
        None,
        so,
        SimpleNamespace(w0=w0_core.W0Report(3, False, True, declined="operands")),
    )
    so.w0 = ("shadow", 4, 128)
    c.before(None, so, _mro(4))
    so.w0 = None
    c.before(None, so, _mro(None))
    assert c.served == {128: [1, 100], 64: [1, 50]}
    c.log_counts("steps")
    assert "served steps 2; serve_req_steps 150" in logged[-1]
    assert "{64: (1, 50), 128: (1, 100)}" in logged[-1]
    # Control: a step the ranks did not run turns W0 off and adds nothing.
    so.w0 = ("serve", 5, 64)
    c.before(None, so, _mro(5, ran=False))
    assert c.off and c.served == {128: [1, 100], 64: [1, 50]}


# The ranks ------------------------------------------------------------------------


def _dual128():
    big = _w0(0, world=1)
    large = _w0(0, world=1)
    for w, slots, tag in ((big, 64, w0_step.TAG), (large, 128, "model_w0_s128")):
        w.tp, w.summary_order = None, (0,)
        w.slots, w.rows, w.tag = slots, slots * 4, tag
        w.label = f"{slots}-slot"
        w.min_live = 41 if slots == 64 else 65
        w.capacity_desc = ("compare", f"r{slots}", {"t3": {"slots": slots}})
        w._step = lambda *a, **k: ("m", "s", "x", "sel", torch.zeros(1, 16))
    d = object.__new__(w0_step.DualW0)
    d.big, d.small, d.programs = big, big, (big, large)
    d.cur, d.capacity_sent, d.warm = None, False, False
    return d, big, large


def test_ranks_run_the_128_slot_program_in_the_512_row_bucket():
    """A 100-live step flagged for 128 runs the 128-slot program at 512 rows,
    128 requests padded; a 50-live step flagged for 64 the 64-slot program at
    256 rows; the first report carries both capacity descriptions. Controls:
    the 128-slot program given the 256-row bucket stays out, and an
    unflagged 100-live step is stock's."""
    d, big, large = _dual128()
    hit, runner, rep = _step(d, 100, ("serve", 1, 128))
    assert hit and runner._dp_target_bucket == 512
    assert runner._w0_e_bucket == (512, 128)
    assert large.counts["serving"] == {"served": 1} and big.counts["serving"] == {}
    assert rep.capacity == {64: big.capacity_desc, 128: large.capacity_desc}
    hit, runner, rep = _step(d, 50, ("serve", 2, 64))
    assert hit and runner._w0_e_bucket == (256, 64)
    assert big.counts["serving"] == {"served": 1}
    hit, _, rep = _step(d, 100, ("serve", 3, 128), rows=256)
    assert not hit and not rep.ran
    assert large.counts["serving"]["stock:bucket"] == 1
    hit, runner, _ = _step(d, 100, None)
    assert not hit and not runner._w0_e_step
    assert large.counts["serving"]["stock:core"] == 1


def test_64_slot_guard_leaves_more_live_requests_to_stock():
    """The 64-slot program's guard on an engine of 128 seats: 100 live is
    stock's by name ("slots"); control: 64 live is E."""
    kw = dict(num_chunks=1, embeds=False, hooks=[], max_tokens=256, min_live=41)
    assert w0_step.classify([4] * 100, [3] * 100, 3, context_lens=[9] * 100, **kw) == (
        "stock",
        "slots",
    )
    assert w0_step.classify([4] * 64, [3] * 64, 3, context_lens=[9] * 64, **kw) == (
        "E",
        None,
    )


# The meta lanes ----------------------------------------------------------------------


def test_meta_liveness_bounds_follow_the_program_rows():
    """L711's bounds up to 256 rows; a 512-row program takes the routing
    bound for 5,120 picks a rank, 222 entries and 6,496 sorted rows, so lane 1
    at 4,160 (twice the 2,080 measured at 256 rows) is live at 512 rows.
    Controls: the same words at 256 rows are not live, zeros or a word past
    the bound are not live at 512, and a program above the table refuses."""
    assert w0_check.meta_live_bounds(128) == ((1, 142), (1, 3760))
    assert w0_check.meta_live_bounds(256) == ((1, 142), (1, 3760))
    assert w0_check.meta_live_bounds(512) == ((1, 222), (1, 6496))
    assert w0_check.meta_live_bounds(480) == ((1, 217), (1, 6320))
    words = [130, 4160, 0, 0, 0, 0, 0, 0]
    assert w0_check.meta_not_live(words, rows=512) is None
    assert "lane 1 = 4160 outside 1-3760" in w0_check.meta_not_live(words)
    assert w0_check.meta_not_live([0] * 8, rows=512)
    assert "outside 1-6496" in w0_check.meta_not_live([130, 6497] + [0] * 6, rows=512)
    assert "outside 1-222" in w0_check.meta_not_live([223, 4160] + [0] * 6, rows=512)
    with pytest.raises(ValueError, match="1024-row"):
        w0_check.meta_live_bounds(1024)


def test_meta_plant_exceeds_the_program_bound():
    """A planted meta fault on a program without a marker lands past its own
    rows' entries bound (223 at 512 rows), so the planted fault reads as one;
    control: at 256 rows it is L711's 143."""
    d, big, large = _dual128()
    for w in (big, large):
        w.watch.marker = None
        w.watch.meta_rows = w.rows
    assert big.fault_lane("meta") == (w0_check.META_ENTRIES, 143)
    assert large.fault_lane("meta") == (w0_check.META_ENTRIES, 223)


# The row-sharded indexer at a 512 budget ----------------------------------------


class _Tokens(int):
    """A token count whose comparison with an upper bound is recorded (the
    inclusive bound that pins a trace at the budget)."""

    compared: list = []

    def __le__(self, other):
        _Tokens.compared.append(other)
        return int(self) <= other


def test_row_shard_predicate_leaves_out_the_bound_the_budget_implies():
    """At 128 slots of 4 rows and a 512 budget every graph is decode-shaped:
    the predicate holds at 512 tokens without comparing the token count
    (the comparison next to the fused HC mix's tokens < 512 gate pins the
    profile run's trace). Controls: with no budget given the bound is
    compared, a budget above slots x 4 compares it and refuses a
    prefill-shaped graph, and the other gates still apply."""
    _Tokens.compared = []
    assert compressed_row_shard_applies(_Tokens(512), 128, 2, 4, 128, budget=512)
    assert _Tokens.compared == []
    assert compressed_row_shard_applies(_Tokens(512), 128, 2, 4, 128)
    assert _Tokens.compared == [512]
    assert not compressed_row_shard_applies(_Tokens(6400), 14, 2, 4, 0, budget=6400)
    assert not compressed_row_shard_applies(97, 128, 2, 4, 0, budget=512)
    assert not compressed_row_shard_applies(64, 128, 2, 4, 128, budget=512)
    assert not compressed_row_shard_applies(512, 128, 1, 4, 0, budget=512)
    # The 64-seat decode (256 budget, 64 slots) reads as before.
    assert compressed_row_shard_applies(256, 64, 2, 4, 48, budget=256)
