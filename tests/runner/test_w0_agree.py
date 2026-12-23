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
"""q38 W0: the ranks agree before any rank enters the program (Flash Ruling
208 L962; runner/w0_step.py ``_entered``, ``_agree_entry``, ``_stay_out``).

Eight ranks, one thread a rank, each with its own gloo group over one store
(the TP CPU group the agreement runs on) and a second gloo group whose
all-reduce stands for the program's collective. A refusal planted on one rank
keeps every rank out and stock serves the step on all of them; the control
(each rank deciding alone) splits the ranks, and the ones that entered wait
in the program's collective for the rank that refused until it times out.

The served steps here are warm-up ones: under serve mode a serving step
follows the engine core's flag and takes no entry agreement (core/w0_core.py,
test_w0_serve.py); warm-up and shadow steps keep it."""

import datetime
import threading
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from vllm_torchtpu.runner import w0_check, w0_step
from vllm_torchtpu.runner.w0_check import Schedule

WORLD = 8
K = 3
PROGRAM_TIMEOUT_S = 3
SPLIT = "split: the ranks that entered timed out in the program's collective"


def _ranks(body, world=WORLD):
    """``body(rank, cpu_group, program_group)`` on every rank, each in its own
    thread with its own gloo groups; returns ("ok", value) or ("raised",
    exception) by rank."""
    cpu_store, program_store = dist.HashStore(), dist.HashStore()
    out: list = [None] * world

    def run(r):
        try:
            cpu = dist.ProcessGroupGloo(
                dist.PrefixStore("cpu", cpu_store),
                r,
                world,
                datetime.timedelta(seconds=60),
            )
            program = dist.ProcessGroupGloo(
                dist.PrefixStore("program", program_store),
                r,
                world,
                datetime.timedelta(seconds=PROGRAM_TIMEOUT_S),
            )
            out[r] = ("ok", body(r, cpu, program))
        except BaseException as e:  # noqa: BLE001 - the test reads it
            out[r] = ("raised", e)

    threads = [threading.Thread(target=run, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)
    assert not any(t.is_alive() for t in threads), "a rank never returned"
    return out


def _w0(rank, cpu, mode="serve", schedule=None, world=WORLD):
    w = object.__new__(w0_step.W0)
    w.mode = mode
    w.schedule = schedule or Schedule(first=0, every=0, readback=0)
    w.k = K
    w.active = True
    w.pending = None
    w.counts = {"warmup": {}, "serving": {}}
    w.eligible = {"warmup": 0, "serving": 0}
    w.served = 0
    w.shadows = 0
    w.host_pack = None
    w.watch = w0_check.StepWatch()
    w.other_roles = []
    w.program_steps = 0
    w.verdicts = []
    w.hash_state = "one"
    w.tp = SimpleNamespace(rank_in_group=rank, world_size=world, cpu_group=cpu)
    w.readbacks = {True: 0, False: 0}
    w.refusals = {}
    w.strict_error = None
    w.not_loaded = None
    w.entry_ns = []
    w.sink = "sink"
    w.plant_off = "off"
    # Gate 4's read-back on a warm-up served step: one sampled page, unchanged.
    w.pool = None
    w._readback_before = lambda kw: (
        torch.tensor([7], dtype=torch.int32),
        torch.zeros((1, 2), dtype=torch.long),
    )
    w.checksum_program = lambda pool, pages: torch.zeros(
        (len(pages), 2), dtype=torch.long
    )
    return w


def _program(rank, program, entered):
    """The program's call: entering it is a collective over every rank."""

    def step(input_ids, positions, kw, plant, sink, host_pack=None):
        entered.add(rank)
        t = torch.ones(1)
        try:
            dist.all_reduce(t, group=program)
        except RuntimeError as e:
            raise RuntimeError(f"{SPLIT}: {e}") from e
        # Entry streams: finite rows (the served step reads them for its
        # inputs, Flash Ruling 210 L968).
        return ("mixed", "streams", torch.ones(256, 8), "sel")

    return step


def _route(w, phase="serving", reqs=40):
    if phase == "warmup":
        # Warm-up alternates shadow and served steps: this one is served.
        w.eligible["warmup"] = 1
    w.pending = w0_step.Pending("E", None, reqs, phase, [100] * reqs)
    kw = {
        "context_lens": torch.full((64,), 100),
        "valid_tokens": torch.ones(256, dtype=torch.bool),
    }
    return w.try_forward(
        SimpleNamespace(max_num_tokens=256),
        torch.zeros(256, dtype=torch.int32),
        torch.zeros(256),
        None,
        None,
        kw,
    )


def _alone(w):
    """The control: each rank decides on its own refusal alone."""
    rank = int(w.tp.rank_in_group)
    return lambda cls: (({} if cls is None else {rank: cls}), False)


@pytest.fixture
def lines(monkeypatch):
    got = []
    for name in ("warning", "error", "info"):
        monkeypatch.setattr(
            w0_step.logger,
            name,
            lambda fmt, *a, name=name: got.append((name, fmt % a)),
            raising=False,
        )
    monkeypatch.setattr(
        w0_step.logger, "exception", lambda fmt, *a: got.append(("exception", fmt % a))
    )
    return got


def test_agree_clean_step_every_rank_enters(lines):
    entered = set()

    def body(r, cpu, program):
        w = _w0(r, cpu)
        w._step = _program(r, program, entered)
        return _route(w, "warmup"), w

    out = _ranks(body)
    assert all(kind == "ok" for kind, _ in out), out
    for _, (got, w) in out:
        assert got == (True, ("mixed", "streams"))
        assert w.counts["warmup"] == {"served": 1}
        assert w.entry_agreements == 1 and len(w.entry_ns) == 1
    assert entered == set(range(WORLD))


def _shadow_rank(r, cpu, dup_rank):
    """A W0 in shadow mode whose shadow step runs the real
    ``_shadow_prepare`` with its GDN save, read-back and host operands faked:
    rank ``dup_rank``'s GDN spans hold one page twice, so its disjoint check
    refuses (``spans``)."""
    w = _w0(r, cpu, mode="shadow", schedule=Schedule(first=4, every=0, readback=0))
    w.gdn_prefixes = ["g"]
    w.pool = torch.zeros(1)
    # One GDN span of 4 words a row (the FINITE line reads span 0 by region).
    w.save_buf = torch.zeros((1, 4, 4), dtype=torch.int32)
    w.gdn_class = SimpleNamespace(regions=(("state", 0, 4),))
    w.kv = None
    w.keys = None
    w._runner = SimpleNamespace(device=torch.device("cpu"))
    pages = [5, 5, -1] if r == dup_rank else [5, 6, -1]
    w.save_program = lambda *a: torch.tensor(pages, dtype=torch.int32)
    w._readback_before = lambda kw: (None, None)
    w.fill_program = lambda *a: ()
    w.plants = {None: "plant"}
    w.shadow_sink = "shadow sink"
    w.page0_bufs = (torch.zeros(1), torch.zeros(1))
    w.page0_pages = torch.zeros(1, dtype=torch.int32)
    w.page0_program = lambda pool, buf, pages: pages
    return w


@pytest.fixture
def shadow_fakes(monkeypatch):
    import vllm.forward_context as fc

    import vllm_torchtpu.utils as vu

    md = {
        "g": SimpleNamespace(
            mamba_state_indices=torch.zeros(64, dtype=torch.int32),
            mamba_slot_read_offsets=torch.zeros(64, dtype=torch.int32),
        )
    }
    monkeypatch.setattr(
        fc, "get_forward_context", lambda: SimpleNamespace(attn_metadata=md)
    )
    monkeypatch.setattr(vu, "synchronize_tensors", lambda *a, **k: None)


@pytest.mark.parametrize("agree", [True, False])
def test_agree_spans_refusal_on_one_rank_no_rank_enters(agree, shadow_fakes, lines):
    """A serving shadow step whose spans cannot be saved on rank 3 alone
    (its disjoint check, the hazard w0dup found at w0_step.py 2263-2268): with
    the agreement no rank enters and stock serves the step on all eight
    (``dup_pages``), the step only; the control splits the ranks, the seven
    that entered timing out in the program's collective."""
    entered = set()

    def body(r, cpu, program):
        w = _shadow_rank(r, cpu, dup_rank=3)
        w._step = _program(r, program, entered)
        if not agree:
            w._agree_entry = _alone(w)
        return _route(w), w

    out = _ranks(body)
    assert all(kind == "ok" for kind, _ in out), out
    if agree:
        assert entered == set()
        for _, (got, w) in out:
            assert got == (False, None)
            assert w.counts["serving"] == {"stock:dup_pages": 1}
            assert w.entry_off is None and w.watch.disarmed is None
        refused = [m for n, m in lines if m.startswith("q38 W0 ENTRY REFUSED")]
        assert refused == [
            (
                "q38 W0 ENTRY REFUSED (serving, agreement 0): rank 3 spans; no rank "
                "enters the program; stock serves the step"
            )
        ]
        assert any(
            m.startswith("q38 W0 shadow (serving, rank 3): 2 GDN spans hold duplicate")
            for _, m in lines
        )
        return
    assert entered == set(range(WORLD)) - {3}
    for r, (_, (got, w)) in enumerate(out):
        assert got == (False, None)
        if r == 3:
            assert w.counts["serving"] == {"stock:dup_pages": 1}
        else:
            assert w.counts["serving"] == {"stock:device_error": 1}
            assert SPLIT in w.watch.disarmed


@pytest.mark.parametrize("agree", [True, False])
def test_agree_error_before_entry_on_one_rank_keeps_every_rank_out(agree, lines):
    """Rank 5's host builder raises before entry: with the agreement no rank
    enters, rank 5 takes it as a step error and every other rank refuses as
    ``other_rank``, all for the process (``entry_off``), so the next step
    agrees nothing and goes to stock; the control splits the ranks."""
    entered = set()

    def body(r, cpu, program):
        w = _w0(r, cpu)
        w._step = _program(r, program, entered)
        if r == 5:

            def host(d):
                raise ValueError("planted host builder refusal")

            w._host = host
        if not agree:
            w._agree_entry = _alone(w)
        return [_route(w, "warmup"), _route(w, "warmup")], w

    out = _ranks(body)
    assert all(kind == "ok" for kind, _ in out), out
    if not agree:
        assert entered == set(range(WORLD)) - {5}
        assert all(
            SPLIT in w.watch.disarmed for r, (_, (_, w)) in enumerate(out) if r != 5
        )
        return
    assert entered == set()
    for r, (_, (got, w)) in enumerate(out):
        assert got == [(False, None), (False, None)]
        assert w.entry_off == "refused before entry: rank 5 error"
        assert w.entry_agreements == 1
        if r == 5:
            assert w.counts["warmup"] == {"stock:device_error": 1, "stock:disarmed": 1}
            assert w.refusals == {"step_error": 1}
            assert "planted host builder refusal" in w.watch.disarmed
        else:
            assert w.counts["warmup"] == {"stock:disarmed": 2}
            assert w.refusals == {"other_rank": 1}
            assert w.watch.disarmed == "refused before entry: rank 5 error"


def test_agree_rank_disarmed_alone_keeps_every_rank_out(lines):
    """Rank 2 disarmed on its own (a refusal it read alone, such as a reset
    flag or an error after entry): at the next step no rank enters."""
    entered = set()

    def body(r, cpu, program):
        w = _w0(r, cpu)
        w._step = _program(r, program, entered)
        if r == 2:
            w.watch.disarm_for("a reset flag at its bad value on rank 2")
        return _route(w, "warmup"), w

    out = _ranks(body)
    assert all(kind == "ok" for kind, _ in out), out
    assert entered == set()
    for r, (_, (got, w)) in enumerate(out):
        assert got == (False, None)
        assert w.counts["warmup"] == {"stock:disarmed": 1}
        assert w.refusals == ({} if r == 2 else {"other_rank": 1})


def test_agree_watch_on_one_rank_disarms_every_rank_under_its_class(lines):
    """Rank 6's drain reads timed-out polls in the last program step's
    words: every rank refuses under the drain's class, as ``_drain``'s
    any-rank disarm does, rank 6 with its reading."""
    entered = set()

    def body(r, cpu, program):
        w = _w0(r, cpu)
        w.watch.timeout_lane = 4
        w._step = _program(r, program, entered)
        meta = torch.zeros(64, 128, dtype=torch.int32)
        meta[0, :2] = torch.tensor([10, 100])
        meta[0, 4] = 3 if r == 6 else 0
        w.watch.push(1, "serving", ("a",), K + 1, meta, None)
        return _route(w, "warmup"), w

    out = _ranks(body)
    assert all(kind == "ok" for kind, _ in out), out
    assert entered == set()
    for r, (_, (got, w)) in enumerate(out):
        assert got == (False, None)
        assert w.refusals == {"watch": 1}
        if r == 6:
            assert "timed-out" in w.watch.disarmed
        else:
            assert w.watch.disarmed == ("a refusal read on another rank's drain")


def test_agree_ranks_at_different_counts_refuse_as_desync(lines):
    """A rank whose agreement count differs (it skipped an agreement) makes
    every rank refuse for the process."""

    def body(r, cpu, program):
        w = _w0(r, cpu)
        w._step = _program(r, program, set())
        w.entry_agreements = 1 if r == 4 else 0
        return _route(w, "warmup"), w

    out = _ranks(body)
    assert all(kind == "ok" for kind, _ in out), out
    for _, (got, w) in out:
        assert got == (False, None)
        assert w.entry_off == (
            "refused before entry: ranks at different agreement counts"
        )


def test_agree_strict_every_rank_raises_together(lines):
    """Under ``strict`` a refusal before entry on one rank raises on every
    rank in the same step."""

    def body(r, cpu, program):
        w = _w0(r, cpu, schedule=Schedule(first=0, every=0, readback=0, strict=1))
        w._step = _program(r, program, set())
        if r == 5:

            def host(d):
                raise ValueError("planted host builder refusal")

            w._host = host
        return _route(w, "warmup")

    out = _ranks(body)
    for r, (kind, e) in enumerate(out):
        assert kind == "raised", (r, e)
        if r == 5:
            assert "planted host builder refusal" in str(e)
        else:
            assert "strict, refusal other_rank: refused before entry: rank 5" in str(e)


def test_agree_word_past_one_int64_at_16_ranks(lines):
    """At 16 ranks the agreement's word takes two int64s: every rank reads
    rank 13's class, and rank 9 at another count makes the ranks read a
    desync."""

    def body(r, cpu, program):
        w = _w0(r, cpu, world=16)
        first = w._agree_entry("spans" if r == 13 else None)
        w.entry_agreements += r == 9
        return first, w._agree_entry(None)

    out = _ranks(body, world=16)
    assert all(kind == "ok" for kind, _ in out), out
    for _, (first, second) in out:
        assert first == ({13: "spans"}, False)
        assert second == ({}, True)


def _readback_rank(w, r, changed_rank):
    """Gate 4's read-back on every served step over page 0 and page 7; on
    ``changed_rank`` the W0 step leaves page 0's checksum changed."""
    w.schedule = Schedule(first=0, every=0, readback=1, strict=w.schedule.strict)
    w.pool = None
    pages = torch.tensor([0, 7], dtype=torch.int32)
    w._readback_before = lambda kw: (pages, torch.zeros((2, 2), dtype=torch.long))

    def checksum(pool, pages):
        after = torch.zeros((2, 2), dtype=torch.long)
        after[0, 0] = int(r == changed_rank)
        return after

    w.checksum_program = checksum


@pytest.mark.parametrize("strict", [False, True])
def test_agree_page0_changed_on_one_rank_refuses_every_rank(strict, lines):
    """Flash Ruling 210 L971 / 208 L961: rank 2's gate-4 read-back after a
    served step reads page 0 changed. Its watch holds the refusal for the
    next drain, so at the next step the entry agreement keeps every rank
    out: rank 2 refuses under page0, the others under watch, and under
    strict every rank raises in that same step."""
    entered = set()

    def body(r, cpu, program):
        w = _w0(r, cpu, schedule=Schedule(first=0, every=0, readback=0, strict=strict))
        _readback_rank(w, r, changed_rank=2)
        w._step = _program(r, program, entered)
        first = _route(w, "warmup")
        try:
            return first, _route(w, "warmup"), w
        except RuntimeError as e:
            return first, e, w

    out = _ranks(body)
    assert all(kind == "ok" for kind, _ in out), out
    assert entered == set(range(WORLD))
    for r, (_, (first, second, w)) in enumerate(out):
        assert first == (True, ("mixed", "streams"))
        if strict:
            assert isinstance(second, RuntimeError)
            want = "page0" if r == 2 else "watch"
            assert f"strict, refusal {want}: " in str(second)
            continue
        assert second == (False, None)
        assert w.entry_off == "refused before entry: rank 2 watch"
        if r == 2:
            assert w.refusals == {"page0": 1}
            assert w.watch.disarmed == "page 0 changed at warmup served step 0"
        else:
            assert w.refusals == {"watch": 1}
            assert w.watch.disarmed == "a refusal read on another rank's drain"
    assert any(
        m.startswith("q38 W0 PAGE0 CHANGED warmup served step 0: gate 4 reads")
        for _, m in lines
    )


@pytest.fixture
def shadow_cpu(monkeypatch):
    """test_w0_shadow.py's fixture setting: no device sync, tight region
    bounds, its forward context."""
    import vllm.forward_context as fc

    import vllm_torchtpu.utils as vu
    from tests.runner.test_w0_shadow import PAGES_OK, REQS, Fixture

    md = Fixture(PAGES_OK).md
    md["kv"] = SimpleNamespace(block_tables=torch.zeros((REQS, 2), dtype=torch.int32))
    monkeypatch.setattr(vu, "synchronize_tensors", lambda *a, **k: None)
    monkeypatch.setattr(
        w0_step.w0_check, "region_bounds", lambda regions: (1e-6,) * len(regions)
    )
    monkeypatch.setattr(
        fc, "get_forward_context", lambda: SimpleNamespace(attn_metadata=md)
    )


@pytest.mark.parametrize("strict,agree", [(False, True), (True, True), (False, False)])
def test_agree_shadow_step_page0_write_on_one_rank_refuses_every_rank(
    strict, agree, shadow_cpu, lines, monkeypatch
):
    """Rank 5's program writes the pad slots' rings onto page 0 in a shadow
    step (test_w0_shadow.py's PadFixture), the other ranks' programs write no
    pad slot: rank 5's gate 4 reads page 0 changed and the shadow step's own
    drain agrees it across the ranks, so every rank refuses in that step
    (rank 5 under page0, the rest under watch), and under strict every rank
    raises in it. Control: each rank deciding alone, rank 5 alone refuses and
    the other seven stay armed."""
    from tests.runner import test_w0_shadow as ts

    def body(r, cpu, program):
        f = ts.PadFixture(ts.PAGES_OK) if r == 5 else ts.KeyFixture(ts.PAGES_OK)
        w = ts._pad_w0(f, monkeypatch)
        w.schedule = Schedule(strict=strict)
        w.tp = SimpleNamespace(rank_in_group=r, world_size=WORLD, cpu_group=cpu)
        w.entry_ns = []
        w.hash_state = "one"
        if not agree:
            w._any_rank = lambda seen: seen
        kw = {"context_lens": torch.full((ts.REQS,), 50), "valid_tokens": f.valid}
        d = w0_step.Pending("E", None, f.live, "serving", [50] * f.live)
        runner = SimpleNamespace(
            model=SimpleNamespace(
                model=SimpleNamespace(layers=[None, SimpleNamespace(ple="p")])
            )
        )
        ids, positions = torch.zeros(ts.T), torch.arange(ts.T)
        try:
            out = w._shadow_step(runner, ids, positions, kw, d)
        except RuntimeError as e:
            return e, w
        return out, w

    out = _ranks(body)
    assert all(kind == "ok" for kind, _ in out), out
    for r, (_, (got, w)) in enumerate(out):
        want = "page0" if r == 5 else "watch"
        if not agree:
            assert got is not None
            assert w.refusals == ({"page0": 1} if r == 5 else {})
            continue
        if strict:
            assert isinstance(got, RuntimeError), (r, got)
            assert f"strict, refusal {want}: " in str(got)
            continue
        assert got is not None
        assert w.refusals == {want: 1}
        assert w.watch.disarmed == (
            "page 0 changed at serving shadow step 1"
            if r == 5
            else "a refusal read on another rank's drain"
        )
