# SPDX-License-Identifier: Apache-2.0
"""q38 W0 with the spare-rows GDN ring (addendum 2b P3 / P6 / P7 / P8 with note
1 and erratum 1): the fold flags and compact fold places, the host counters,
the ring tables of the device fill, the packed word in the read-offset update,
F before a chunk W0 does not take, and the binding checks
(runner/w0_tables.py, runner/w0_step.py, runner/w0_program.py,
runner/tpu_runner.py)."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm_torchtpu.runner.w0_check import Schedule

import vllm_torchtpu.runner.tpu_runner as tr
from vllm_torchtpu.runner import w0_check, w0_interface, w0_program, w0_step, w0_tables
from vllm_torchtpu.runner.tpu_runner_async_output import INVALID_TOKEN_ID

K = 3
W = K + 1
RPT = 8
RING = w0_interface.GdnRing(m=4, rpt=RPT, open=2, region=(429, 494))


# Fold flags, places, counters -------------------------------------------------


def test_flags_take_each_tiles_two_largest_counters_and_every_one_at_three():
    """Note 1 section 2: per tile the two live requests with the largest c
    (whatever their c, ties by slot) and any other at c 3; every live request
    on a shadow step; nothing past the live count."""
    c = [0, 2, 1, 2, 0, 3, 0, 3] + [1, 1, 1, 0, 3, 3, 0, 0] + [0, 0, 2]
    n, cap = len(c), 24
    f = w0_tables.ring_flags(c, n, RPT, cap)
    # Tile 0: the two largest are 5 and 7 (c 3); of the c-2 pair neither
    # folds. With slot 7 at c 0 the top two would be 5 and 1 (the lower slot
    # of the c-2 pair).
    assert np.flatnonzero(f[:8]).tolist() == [5, 7]
    g = w0_tables.ring_flags([0, 2, 1, 2, 0, 3, 0, 0], 8, RPT, 8)
    assert np.flatnonzero(g).tolist() == [1, 5]
    # A third request at c 3 folds beside the two open slots.
    h = w0_tables.ring_flags([3, 0, 3, 0, 3, 0, 0, 0], 8, RPT, 8)
    assert np.flatnonzero(h).tolist() == [0, 2, 4]
    # Tile 1: 12 and 13 at c 3 are the two largest; no other at 3.
    assert np.flatnonzero(f[8:16]).tolist() == [4, 5]
    # Partial tile 2 (3 live): the largest (c 2) then slot order among c 0.
    assert np.flatnonzero(f[16:24]).tolist() == [0, 2]
    assert not f[n:].any()
    # c all 0: still two a tile (the open slots run every step).
    z = w0_tables.ring_flags([0] * 16, 16, RPT, 16)
    assert np.flatnonzero(z).tolist() == [0, 1, 8, 9]
    s = w0_tables.ring_flags(c, n, RPT, cap, shadow=True)
    assert s[:n].all() and not s[n:].any()
    with pytest.raises(ValueError, match="live"):
        w0_tables.ring_flags(c, 30, RPT, cap)


def test_fold_places_are_compact_and_a_sentinel_before_a_place_is_a_fault():
    fold = np.zeros(16, np.int32)
    fold[[1, 3, 6, 9]] = 1
    t = w0_tables.ring_tfold(fold, 12, RPT, 16)
    assert t[:8].tolist() == [1, 3, 6, 8, 8, 8, 8, 8]
    assert t[8:].tolist() == [1, 8, 8, 8, 8, 8, 8, 8]
    assert w0_tables.tfold_faults(fold, t, 12, RPT) == []
    # Erratum 1 E2's control: a sentinel before tile 0's third place.
    bad = t.copy()
    bad[1], bad[2] = 8, 6
    (line,) = w0_tables.tfold_faults(fold, bad, 12, RPT)
    assert line.startswith("tile 0: places [1, 8, 6")
    op = w0_tables.ring_operand([0, 3, 0, 3] + [0] * 8, 12, RING, 16)
    assert op.shape == (3, 16) and op.dtype == np.int32
    assert op[w0_tables.RING_C].tolist()[:12] == [0, 3, 0, 3] + [0] * 8
    assert w0_tables.tfold_faults(op[0], op[1], 12, RPT) == []


def test_counters_commit_fold_keep_and_pending():
    rc = w0_tables.RingCounter()
    ids = ["a", "b", "c"]
    rc.commit(ids, np.array([1, 0, 0]))
    rc.commit(ids, np.array([0, 0, 1]))
    assert rc.counters(ids) == [1, 2, 0]
    assert rc.pending(["c", "b", "x", "a"]) == [1, 3]
    # Finish drops b; a's word was reset (not seeded): it drops too.
    rc.keep(live={"a", "c"}, seeded={"c"})
    assert rc.counters(ids) == [0, 0, 0] and rc.c == {"c": 0}
    rc.commit(["c"], np.array([0]))
    rc.folded(["c", "z"])
    assert rc.c == {}


def test_ring_tables_mask_the_operand_past_the_live_count():
    word = torch.tensor([5, 9, 0, 0, 0, 0, 0, 0, 0, 0], dtype=torch.int32)
    op = torch.full((3, 10), 7, dtype=torch.int32)
    t = w0_tables.ring_tables(word, op, torch.tensor([2], dtype=torch.int32), 4)
    assert t["gdn_word"] is word
    assert t["gdn_fold"].tolist() == [7, 7] + [0] * 8
    # Tile 0 (slots 0-3) holds live rows: its places as given; tiles past it
    # take the sentinel.
    assert t["gdn_tfold"].tolist() == [7] * 4 + [4] * 6


def test_word_update_and_range_check():
    """P6: d' = 0 on a fold or a pad row, else d + r + 1; r' in the low bits.
    P8: live rows with d outside [c, 4c] are counted."""
    pre = torch.tensor([(3 << 2) | 2, (5 << 2) | 1, 0, (2 << 2) | 3], dtype=torch.int32)
    off = torch.tensor([1, 0, 3, 2], dtype=torch.int32)
    fold = torch.tensor([0, 1, 0, 0], dtype=torch.int32)
    valid = torch.tensor([True, True, True, False])
    w = w0_tables.ring_words(pre, off, fold, valid)
    assert w.tolist() == [(6 << 2) | 1, 0, (1 << 2) | 3, 2]
    c = torch.tensor([1, 2, 0, 9], dtype=torch.int32)
    # Row 0: d 3 in [1, 4]; row 1: d 5 in [2, 8]; row 2: d 0 in [0, 0];
    # row 3 is not live.
    assert w0_tables.ring_range(pre, c, valid).tolist() == [0]
    c2 = torch.tensor([1, 1, 0, 0], dtype=torch.int32)
    assert w0_tables.ring_range(pre, c2, valid).tolist() == [1]


# The read-offset update -----------------------------------------------------------


def _next_tokens(accepted, width):
    nt = torch.full((width, K + 1), INVALID_TOKEN_ID, dtype=torch.int64)
    for i, a in enumerate(accepted):
        nt[i, : a + 1] = 7
    return nt


def test_update_writes_words_to_the_ring_groups_and_plain_r_to_the_others():
    read = torch.zeros(64, dtype=torch.int32)
    g0, g1, g2, ple = (
        torch.tensor([1 + 10 * k + i for i in range(3)] + [0]) for k in range(4)
    )
    read[g1[:3]] = read[g2[:3]] = torch.tensor(
        [(2 << 2) | 1, (1 << 2) | 0, 0], dtype=torch.int32
    )
    read[g0[:3]] = read[ple[:3]] = torch.tensor([1, 0, 0], dtype=torch.int32)
    tab = torch.zeros((3, 4), dtype=torch.int32)
    tab[0] = torch.tensor([0, 1, 0, 0])
    tab[2] = torch.tensor([1, 1, 0, 0])
    viol = torch.zeros(1, dtype=torch.int32)
    groups = [g0, g1, g2, ple]
    runner = SimpleNamespace(_w0_ring_post=(tab, viol, frozenset({id(g1), id(g2)})))
    ring = tr._w0_ring_args(runner, groups)
    assert ring[2] == (False, True, True, False) and not hasattr(
        runner, "_w0_ring_post"
    )
    fn = torch.compile(tr._update_read_offsets_impl, backend="eager", fullgraph=True)
    fn(read, groups, _next_tokens([2, 1, 3], 4), torch.tensor(3), ring)
    assert read[g1[:3]].tolist() == [(4 << 2) | 2, 1, (1 << 2) | 3]
    assert read[g2[:3]].tolist() == read[g1[:3]].tolist()
    assert read[g0[:3]].tolist() == read[ple[:3]].tolist() == [2, 1, 3]
    assert read[0] == 0 and viol.tolist() == [0]
    # Without a parked ring the update is stock's: plain r everywhere.
    tr._update_read_offsets_impl(
        read, groups, _next_tokens([0, 0, 1], 4), torch.tensor(3)
    )
    assert read[g1[:3]].tolist() == [0, 0, 1]
    # The groups holding the word must be exactly the program layers'.
    runner._w0_ring_post = (tab, viol, frozenset({id(g1), id(torch.zeros(1))}))
    with pytest.raises(RuntimeError, match="1 of the read-offset update's 4 groups"):
        tr._w0_ring_args(runner, groups)


# W0 with a ring program over a simulated pool -----------------------------------

R = 16
LG = 3
PREFIXES = [f"layers.{i}.linear_attn" for i in range(1, LG + 1)]
STOCK = "layers.0.linear_attn"
FOLD_INPUTS = (
    "gdn_pool",
    "gdn_page",
    "gdn_word",
    "gdn_fold",
    "gdn_tfold",
    "gdn_ntiles",
    "gdn_req0",
    "gdn_nreq",
)


def _ring_w0():
    w = object.__new__(w0_step.W0)
    w.mode = "serve"
    w.schedule = Schedule(first=0, every=0, readback=0)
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
    w.tp = None
    w.readbacks = {True: 0, False: 0}
    w.refusals = {}
    w.strict_error = None
    w.not_loaded = None
    w.entry_ns = []
    w.min_live = 9
    w.plant_off = torch.zeros(4, dtype=torch.int32)
    w.sink = "sink"
    w.binding = SimpleNamespace(requests=R)
    w.gdn_prefixes = list(PREFIXES)
    w.stock_gdn_prefixes = [STOCK]
    w.forward_ops = ()
    gfill = w0_interface.GdnFill(req_cap=R, rpt=RPT, period=1, layers=(1, 2, 3))
    w.program = SimpleNamespace(spec=SimpleNamespace(gdn_fill=gfill, export_key="k"))
    w.ring = RING
    w.ring_c = w0_tables.RingCounter()
    w.ring_counts = w0_step.RingCounts()
    w.ring_viol = torch.zeros(1, dtype=torch.int32)
    w.ring_host = []
    w.fold = SimpleNamespace(inputs=FOLD_INPUTS)
    w.fold_shapes = {n: (R,) for n in ("gdn_word", "gdn_fold", "gdn_tfold")}
    w.fold_shapes.update(
        {"gdn_page": (LG * R,), "gdn_ntiles": (2,), "gdn_req0": (2,), "gdn_nreq": (2,)}
    )
    w.ops = SimpleNamespace(pools={"gdn_pool": torch.zeros(4)}, static={})
    w.fold_static = {}
    return w


class Engine:
    """A runner stand-in over a read-offset buffer: requests with one page a
    GDN group (layer 0, the program's layers, the PLE), the forward context's
    state indices, the runner's offset reset for new owners, the read-offset
    update after the verify, and a host model of each request's depth d,
    read offset r and counter c (2b section 8 item 4) the device state is
    checked against."""

    def __init__(self, w, monkeypatch, seed=0):
        self.w = w
        self.rng = np.random.default_rng(seed)
        self.read = torch.zeros(4096, dtype=torch.int32)
        self.pages = {}
        self.next_page = 1
        self.live = []
        self.seeded = set()
        self.model = {}
        self.f_calls = []
        self.tables = []
        self.md = None
        self.groups = None
        self.runner = SimpleNamespace(
            supports_mm_inputs=False,
            max_num_tokens=W * R,
            _dp_target_bucket=None,
            _w0_e_step=False,
            warmup_done=True,
            device=torch.device("cpu"),
            mamba_slot_read_offsets=self.read,
        )
        w._runner = self.runner
        import vllm.forward_context as fc

        monkeypatch.setattr(
            fc, "get_forward_context", lambda: SimpleNamespace(attn_metadata=self.md)
        )
        monkeypatch.setattr(w0_step, "debug_hooks_on", lambda: [])

        def fold_op(args):
            self.f_calls.append({n: a.clone() for n, a in zip(FOLD_INPUTS, args)})
            return [torch.zeros(1, dtype=torch.int32)]

        w.fold_op = fold_op

        def step(input_ids, positions, kw, plant, sink, host_pack=None, ring=None):
            n = len(self.batch)
            valid = torch.zeros(W * R, dtype=torch.bool)
            valid[: n * W] = True
            t = w.fill(torch.arange(W * R), torch.full((R,), 100), valid, ring)
            self.tables.append({k: v.clone() for k, v in t.items()})
            return ("mixed", "streams", "x", "rows", torch.zeros(1))

        w._step = step

    def join(self, n):
        for _ in range(n):
            rid = f"q{self.next_page}"
            self.pages[rid] = self.next_page
            self.next_page += 1
            self.live.append(rid)
            self.model[rid] = [0, 0, 0]

    def finish(self, k):
        for rid in self.rng.choice(self.live, size=k, replace=False):
            self.live.remove(rid)
            del self.model[rid]

    def _group(self, g, batch):
        # Group g's page of each row (g 0: layer 0, 1..LG: program layers,
        # LG + 1: the PLE); pad rows the null block.
        return torch.tensor(
            [1000 * g + self.pages[r] for r in batch] + [0] * (R - len(batch)),
            dtype=torch.int32,
        )

    def step(self, batch, flag=True):
        """One step over ``batch`` (row order): decide, the offset reset of
        new owners, try_forward (served, or F then stock), the update."""
        self.batch = batch
        w, r = self.w, self.runner
        r.input_batch = SimpleNamespace(
            num_reqs=len(batch),
            req_ids=list(batch),
            num_computed_tokens_cpu=np.full(R, 100),
        )
        r.requests = set(self.live)
        r._mamba_offset_seeded = self.seeded
        so = SimpleNamespace(
            num_scheduled_tokens={i: W for i in batch},
            scheduled_spec_decode_tokens={i: [0] * K for i in batch},
        )
        if flag:
            so.w0 = ("serve", w.served + 1)
        w.decide(r, so, 1)
        self.groups = [self._group(g, batch) for g in range(LG + 2)]
        self.md = {
            STOCK: SimpleNamespace(
                mamba_state_indices=self.groups[0], mamba_slot_read_offsets=self.read
            )
        }
        for i, p in enumerate(PREFIXES):
            self.md[p] = SimpleNamespace(
                mamba_state_indices=self.groups[i + 1],
                mamba_slot_read_offsets=self.read,
            )
        # The runner's reset of new owners' words, then the chunk.
        for rid in batch:
            if rid not in self.seeded:
                self.seeded.add(rid)
                for g in self.groups:
                    self.read[g[batch.index(rid)]] = 0
        r._w0_chunk = (0, len(batch))
        before = dict(self.model)
        hit, _ = w.try_forward(
            r, torch.zeros(W * R), torch.zeros(W * R), None, None, {}
        )
        accepted = self.rng.integers(0, K + 1, size=len(batch)).tolist()
        # The runner's read-offset update after the verify, on the stand-in (a
        # served ring step's parked ring rides its __dict__).
        r._num_reqs_tensor = lambda n: torch.tensor(n)
        tr.TPUModelRunner._update_mamba_slot_read_offsets(
            r, self.groups, _next_tokens(accepted, R), len(batch)
        )
        return hit, accepted, before


def _host_after(engine, batch, hit, accepted, fold):
    """The host model after the step: a served ring step appends r + 1 rows
    unless the request folded; F leaves depth 0 for the chunk; r' the
    accepted drafts; c as P3 counts it."""
    for i, rid in enumerate(batch):
        d, r, c = engine.model[rid]
        if hit:
            d, c = (0, 0) if fold[i] else (d + r + 1, c + 1)
        else:
            d, c = 0, 0
        engine.model[rid] = [d, accepted[i], c]


def _check_words(engine, batch):
    for i, rid in enumerate(batch):
        d, r, _ = engine.model[rid]
        for g in range(1, LG + 1):
            assert int(engine.read[engine.groups[g][i]]) == (d << 2) | r, (rid, g)
        for g in (0, LG + 1):
            assert int(engine.read[engine.groups[g][i]]) == r, (rid, g)


def _run(monkeypatch, steps=150, seed=0):
    w = _ring_w0()
    e = Engine(w, monkeypatch, seed)
    e.join(14)
    for s in range(steps):
        if s % 7 == 3 and e.live:
            e.finish(int(e.rng.integers(1, 3)))
        if len(e.live) < 16 and s % 5 == 0:
            e.join(int(e.rng.integers(1, 16 - len(e.live) + 1)))
        batch = list(e.live)
        # A request left out of a step keeps its counter and its ring.
        if len(batch) > 9 and s % 11 == 5:
            batch.pop(int(e.rng.integers(0, len(batch))))
        # Below the live floor (9 here) a step is stock's; so is one the core
        # does not flag.
        if 60 <= s < 72:
            batch = batch[: 4 + s % 5]
        e.rng.shuffle(batch)
        e.tables.clear()
        f_before = len(e.f_calls)
        counters = w.ring_c.counters(batch)
        hit, accepted, _ = e.step(batch, flag=s % 13 != 6)
        fold = np.zeros(R, np.int32)
        if hit:
            (t,) = e.tables
            got = {n: t[n].numpy() for n in RING.tables}
            depth = [e.model[r][0] for r in batch]
            read = [e.model[r][1] for r in batch]
            assert (
                w0_tables.ring_differences(
                    got, depth=depth, read=read, c=counters, n=len(batch), rule=RING
                )
                == []
            ), s
            fold = got["gdn_fold"]
            assert len(e.f_calls) == f_before
        else:
            pending = [i for i, c in enumerate(counters) if c > 0]
            assert len(e.f_calls) == f_before + (1 if pending else 0), s
            if pending:
                # F takes the requests holding a ring alone, compacted: slots
                # 0..k-1 all flagged, their pages and their words as they stood.
                fc, k = e.f_calls[-1], len(pending)
                assert fc["gdn_fold"].tolist() == [1] * k + [0] * (R - k)
                assert fc["gdn_nreq"].tolist()[:1] == [k]
                assert (
                    w0_tables.tfold_faults(
                        fc["gdn_fold"].numpy(), fc["gdn_tfold"].numpy(), k, RPT
                    )
                    == []
                )
                want = [
                    (e.model[batch[i]][0] << 2) | e.model[batch[i]][1] for i in pending
                ]
                assert (
                    fc["gdn_word"].tolist()[:k] == want and not fc["gdn_word"][k:].any()
                )
                pages = fc["gdn_page"].reshape(LG, R)
                for g in range(LG):
                    assert pages[g, :k].tolist() == [
                        1000 * (g + 1) + e.pages[batch[i]] for i in pending
                    ]
                    assert not pages[g, k:].any()
        _host_after(e, batch, hit, accepted, fold)
        _check_words(e, batch)
        assert w.ring_viol.tolist() == [0], s
    return w, e


def test_served_and_stock_steps_keep_the_word_and_the_host_model_equal(monkeypatch):
    """Over steps with joins, finishes, a request left out and switches to
    stock below the live floor: every served step's ring tables equal the
    host's (word from the host model's d and r, flags from its counters,
    compact places), every stock step with a ring folds exactly the requests
    with c > 0 first, the words after each update are (d << 2) | r in the
    program's groups and plain r in layer 0's and the PLE's, and the range
    check (P8) counts nothing."""
    w, e = _run(monkeypatch)
    rc = w.ring_counts
    assert rc.steps > 100 and rc.f_runs > 3 and rc.update_missed == 0
    assert w.counts["serving"]["served"] == rc.steps
    # Note 1's detectors: two a tile on most steps, rarely past the open slots.
    assert rc.folds_max <= R and rc.past_open <= rc.steps


def test_a_wrong_word_or_a_stale_fold_fails_the_ring_compare(monkeypatch):
    """The device fill's ring tables against the host's: a wrong depth in one
    request's word, and fold flags of the step before (a stale operand), each
    fail by table; the range check (P8) counts the wrong depth."""
    w, e = _run(monkeypatch, steps=30, seed=3)
    batch = list(e.live)[:12]
    counters = w.ring_c.counters(batch)
    depth = [e.model[r][0] for r in batch]
    read = [e.model[r][1] for r in batch]
    # Planted wrong word: request 2's depth 13 rows deeper at its page of the
    # first program layer (past any 4c, c <= 3).
    page = 1000 * 1 + e.pages[batch[2]]
    e.read[page] += 13 << 2
    e.tables.clear()
    hit, accepted, _ = e.step(batch)
    assert hit
    got = {n: e.tables[0][n].numpy() for n in RING.tables}
    bad = w0_tables.ring_differences(
        got, depth=depth, read=read, c=counters, n=12, rule=RING
    )
    assert len(bad) == 1 and bad[0].startswith("gdn_word: 1 slots differ, first [2]")
    # Stale fold: the step before's operand handed to this step's fill.
    stale = w0_tables.ring_operand(counters, 12, RING, R)
    commit = list(counters)
    for i, f in enumerate(stale[0][:12]):
        commit[i] = 0 if f else commit[i] + 1
    valid = torch.zeros(W * R, dtype=torch.bool)
    valid[: 12 * W] = True
    e.batch = batch
    t = w.fill(
        torch.arange(W * R), torch.full((R,), 100), valid, torch.from_numpy(stale)
    )
    got = {n: t[n].numpy() for n in RING.tables}
    names = [
        b.split(":")[0]
        for b in w0_tables.ring_differences(
            got, depth=[0] * 12, read=[0] * 12, c=commit, n=12, rule=RING
        )
    ]
    assert "gdn_fold" in names and "gdn_tfold" in names
    # The wrong depth reached the range check at the step's update.
    assert w.ring_viol.tolist() == [1]


def test_a_refused_step_parks_no_ring_update_and_folds_before_stock(monkeypatch):
    """A flagged step W0 leaves to stock (here a differing executable hash):
    the program does not run, the counters do not advance, no ring update is
    parked for the verify, and F folds the requests holding a ring before
    stock reads their pages."""
    w, e = _run(monkeypatch, steps=12, seed=5)
    batch = list(e.live)
    counters = w.ring_c.counters(batch)
    assert any(counters)
    w.hash_state = "differ"
    f_before = len(e.f_calls)
    e.tables.clear()
    hit, accepted, before = e.step(batch)
    assert not hit and e.tables == []
    assert w.counts["serving"]["stock:hash_differ"] == 1
    assert len(e.f_calls) == f_before + 1
    assert "_w0_ring_post" not in e.runner.__dict__
    assert w.ring_c.counters(batch) == [0] * len(batch)
    _host_after(e, batch, False, accepted, None)
    _check_words(e, batch)


def test_a_parked_update_left_at_the_next_step_is_counted(monkeypatch):
    w = _ring_w0()
    e = Engine(w, monkeypatch)
    e.join(12)
    e.runner._w0_ring_post = ("left", None, frozenset())
    errors = []
    monkeypatch.setattr(w0_step.logger, "error", lambda fmt, *a: errors.append(fmt % a))
    e.runner.input_batch = SimpleNamespace(
        num_reqs=0, req_ids=[], num_computed_tokens_cpu=np.zeros(R)
    )
    e.runner.requests, e.runner._mamba_offset_seeded = set(), set()
    w.decide(
        e.runner,
        SimpleNamespace(num_scheduled_tokens={}, scheduled_spec_decode_tokens={}),
        1,
    )
    assert w.ring_counts.update_missed == 1 and errors[0].startswith(
        "q38 W0 RING UPDATE MISSED"
    )
    w.schedule = Schedule(first=0, every=0, readback=0, strict=1)
    e.runner._w0_ring_post = ("left", None, frozenset())
    with pytest.raises(RuntimeError, match="did not take the ring"):
        w.decide(
            e.runner,
            SimpleNamespace(num_scheduled_tokens={}, scheduled_spec_decode_tokens={}),
            1,
        )


def test_fold_before_stock_needs_the_runners_chunk(monkeypatch):
    w = _ring_w0()
    e = Engine(w, monkeypatch)
    w.ring_c.c["q1"] = 2
    e.runner._w0_chunk = None
    with pytest.raises(RuntimeError, match="outside the runner's chunk loop"):
        w._fold_before_stock(e.runner)
    w.ring_c.c.clear()
    w._fold_before_stock(e.runner)


# Binding checks -------------------------------------------------------------------


def _spec(m=4, ring=RING, regions=None):
    regions = regions or (
        ("state", 0, 384),
        ("conv", 384, 400),
        ("log", 400, 414),
        ("logc", 414, 429),
        ("ring", 429, 494),
    )
    b = SimpleNamespace(gdn_layers=(1, 2, 3), requests=R)
    spec = SimpleNamespace(
        write_form=w0_interface.WRITE_FORM_PLAIN_REF,
        gdn_m=m,
        gdn_ring=ring,
        span_classes=(w0_interface.SpanClass("gdn", 494, regions),),
        operands=(),
        outputs=(SimpleNamespace(role="meta"), SimpleNamespace(role="rowfinite")),
        gdn_fill=w0_interface.GdnFill(req_cap=R, rpt=RPT, period=1, layers=(1, 2, 3)),
        in_place=(),
        serve_ok=True,
        walked=lambda: True,
    )
    return spec, b


def test_check_spec_takes_the_spare_ring_and_refuses_other_forms():
    spec, b = _spec()
    cls = w0_step.check_spec(spec, b, 384, 16, "serve")
    assert ("ring", 429, 494) in cls.regions
    spec, b = _spec(ring=None)
    with pytest.raises(RuntimeError, match="m 4 without the spare-rows ring"):
        w0_step.check_spec(spec, b, 384, 16, "serve")
    ring = w0_interface.GdnRing(m=4, rpt=RPT, open=2, region=(420, 494))
    spec, b = _spec(ring=ring)
    with pytest.raises(RuntimeError, match="ring \\(420, 494\\)"):
        w0_step.check_spec(spec, b, 384, 16, "serve")
    ring = w0_interface.GdnRing(m=4, rpt=4, open=2, region=(429, 494))
    spec, b = _spec(ring=ring)
    with pytest.raises(RuntimeError, match="tile of 4 requests"):
        w0_step.check_spec(spec, b, 384, 16, "serve")


def test_check_ring_needs_f_and_no_shadow_step():
    spec, _ = _spec()
    ok = SimpleNamespace(fold_export=object())
    w0_step.check_ring(spec, ok, "serve", Schedule(first=0, every=0))
    with pytest.raises(RuntimeError, match="no F"):
        w0_step.check_ring(
            spec, SimpleNamespace(fold_export=None), "serve", Schedule(first=0, every=0)
        )
    with pytest.raises(RuntimeError, match="shadow steps first=64"):
        w0_step.check_ring(spec, ok, "serve", Schedule())
    with pytest.raises(RuntimeError, match="mode 'shadow'"):
        w0_step.check_ring(spec, ok, "shadow", Schedule(first=0, every=0))
    spec, _ = _spec(m=1, ring=None)
    w0_step.check_ring(spec, SimpleNamespace(fold_export=None), "shadow", Schedule())


WRITES = [
    {
        "class": "gdn",
        "span_rows": 494,
        "regions": [["state", 0, 384], ["conv", 384, 400], ["ring", 429, 494]],
    }
]
GFILL = w0_interface.GdnFill(req_cap=R, rpt=RPT, period=1, layers=(1, 2, 3))
FORM = [
    (n, "table", [n])
    for n in (
        "gdn_ntiles",
        "gdn_req0",
        "gdn_nreq",
        "gdn_page",
        "gdn_word",
        "gdn_fold",
        "gdn_tfold",
    )
]
CFG = {"m": 4, "ring_at": "spare", "ring_cap": 16, "fold_open": 2, "fold_group": True}


def test_gdn_ring_of_reads_the_spare_form_and_refuses_another():
    ring = w0_program.gdn_ring_of(CFG, GFILL, WRITES, FORM)
    assert ring == w0_interface.GdnRing(
        m=4, rpt=RPT, open=2, region=(429, 494), c_fold=3
    )
    assert w0_program.gdn_ring_of({"m": 1}, GFILL, WRITES, FORM) is None
    assert (
        w0_program.gdn_ring_of({"m": 4, "ring_at": "bench"}, GFILL, WRITES, FORM)
        is None
    )
    with pytest.raises(w0_program.W0ProgramError, match="no gdn_tfold; gdn_unf"):
        w0_program.gdn_ring_of(
            CFG,
            GFILL,
            WRITES,
            [f for f in FORM if f[0] != "gdn_tfold"] + [("gdn_unf", "table", [])],
        )
    with pytest.raises(w0_program.W0ProgramError, match="no ring region"):
        w0_program.gdn_ring_of(
            CFG, GFILL, [{"class": "gdn", "regions": [["state", 0, 384]]}], FORM
        )


def _fold_files(tmp_path, **over):
    side = {
        "key": "ringkey",
        "inputs": {
            "call_form": [
                {
                    "arg": "in.streams",
                    "role": "rows",
                    "shape": [256, 8],
                    "dtype": "bfloat16",
                },
                {
                    "arg": "gdn_pool",
                    "role": "pool",
                    "shape": [9, 512, 1, 4, 256],
                    "dtype": "float8_e4m3fn",
                },
                {"arg": "gdn_page", "role": "table", "shape": [48], "dtype": "int32"},
                {"arg": "gdn_word", "role": "table", "shape": [16], "dtype": "int32"},
                {"arg": "gdn_fold", "role": "table", "shape": [16], "dtype": "int32"},
                {"arg": "gdn_tfold", "role": "table", "shape": [16], "dtype": "int32"},
            ],
            "rank_order": [0, 1, 6, 7, 2, 3, 4, 5],
        },
    }
    fside = {
        "key": "foldkey",
        "fold_of": "ringkey",
        "inputs": {
            "call_form": [
                c for c in side["inputs"]["call_form"] if c["arg"] != "in.streams"
            ]
        },
        "rank_order": [0, 1, 6, 7, 2, 3, 4, 5],
        "outputs": ["fold.count"],
        "out_avals": [[[8], "int32"]],
    }
    fside.update(over)
    path = tmp_path / "foldkey.json"
    path.write_text(json.dumps(fside))
    (tmp_path / "foldkey.mlirbc").write_bytes(b"")
    return str(path), side


def test_fold_export_is_read_against_the_ring_step(tmp_path):
    path, side = _fold_files(tmp_path)
    f = w0_program.FoldExport.read(path, side, 8, "static")
    assert f.key == "foldkey" and f.inputs[0] == "gdn_pool"
    assert [(o.name, o.shape) for o in f.outputs] == [("fold.count", (1,))]
    path, side = _fold_files(tmp_path, fold_of="other")
    with pytest.raises(w0_program.W0ProgramError, match="made for 'other'"):
        w0_program.FoldExport.read(path, side, 8, "static")
    path, side = _fold_files(tmp_path, outputs=[], out_avals=[])
    with pytest.raises(w0_program.W0ProgramError, match="needs one at least"):
        w0_program.FoldExport.read(path, side, 8, "static")
    bad = [
        {"arg": "in.streams", "role": "rows", "shape": [256, 8], "dtype": "bfloat16"},
        {"arg": "gdn_word", "role": "table", "shape": [32], "dtype": "int32"},
    ]
    path, side = _fold_files(tmp_path, inputs={"call_form": bad})
    with pytest.raises(w0_program.W0ProgramError) as e:
        w0_program.FoldExport.read(path, side, 8, "static")
    msg = str(e.value)
    assert (
        "'in.streams' is not the pool" in msg
        and "gdn_word: [32]" in msg
        and "no pool input" in msg
    )


def _flags_ref(c, n, rpt, cap, open_slots=2, c_fold=3):
    """Note 1's rule tile by tile, as written."""
    fold = np.zeros(cap, np.int32)
    for t0 in range(0, n, rpt):
        tile = range(t0, min(t0 + rpt, n))
        top = sorted(tile, key=lambda i: (-int(c[i]), i))[:open_slots]
        for i in tile:
            fold[i] = int(i in top or int(c[i]) >= c_fold)
    return fold


def test_host_flags_and_places_equal_the_rule_tile_by_tile():
    rng = np.random.default_rng(7)
    for _ in range(300):
        n = int(rng.integers(0, 65))
        c = rng.integers(0, 4, size=64).tolist()
        f = w0_tables.ring_flags(c, n, RPT, 64)
        assert f.tolist() == _flags_ref(c, n, RPT, 64).tolist(), (n, c)
        t = w0_tables.ring_tfold(f, n, RPT, 64)
        assert w0_tables.tfold_faults(f, t, n, RPT) == []
        op = w0_tables.ring_operand(c, n, RING, 64)
        assert op[0].tolist() == f.tolist() and op[1].tolist() == t.tolist()
        assert op[2].tolist() == c[:n] + [0] * (64 - n)
        for t0 in range(0, 64, RPT):
            places = [i - t0 for i in range(t0, min(t0 + RPT, n)) if f[i]]
            assert t[t0 : t0 + RPT].tolist() == places + [RPT] * (RPT - len(places))
