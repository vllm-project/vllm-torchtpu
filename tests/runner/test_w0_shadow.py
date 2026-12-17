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
"""q38 W0: one shadow step end to end on CPU (runner/w0_step.py
``_shadow_step`` with the save, swap and stale bodies, the table fill and
its plants, the pool kernels in interpret mode, and a fake program and stock
program that read their tables and the pool and write a small int32 pool;
the fake program returns its rows and sink as values, as Compare's
``owned_rows`` build does, and writes the pool in place).

Each planted binding fault of gate 3 (Ruling 125 L578: a wrong operand, a
wrong table entry, a wrong address, a stale page) must fail the compare, and
the pool must hold the stock program's bytes afterwards."""

import contextlib
import dataclasses
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_torchtpu.kernels import q38_w0_pool as kp
from vllm_torchtpu.runner import w0_step, w0_tables
from vllm_torchtpu.runner.w0_check import Schedule

PAGES, ROWS, WIDTH = 40, 16, 128
REGIONS = ((0, 8), (8, 10), (10, 16))
REQS, K = 4, 3
W = K + 1
T = REQS * W
LAYERS = ("g1", "g2")
HIDDEN = 8


def _j(t):
    return jnp.asarray(t.numpy())


def _t(a):
    return torch.from_numpy(np.array(a))


def fake_gather(pool, buf, pages, rows):
    return _t(
        kp.gather_spans_local(
            _j(pool), _j(buf), _j(pages), _j(rows), span_rows=ROWS, interpret=True
        )
    )


def fake_swap(pool, buf, pages, rows):
    p, b = kp.swap_spans_local(
        _j(pool), _j(buf), _j(pages), _j(rows), span_rows=ROWS, interpret=True
    )
    return _t(p), _t(b)


def fake_copy(pool, src, dst):
    return _t(
        kp.copy_spans_local(
            _j(pool), _j(src), _j(dst), span_rows=ROWS, width=WIDTH, interpret=True
        )
    )


def fake_compare(pool, buf, pages):
    return _t(
        kp.compare_spans_local(
            _j(pool),
            _j(buf),
            _j(pages),
            _j(torch.zeros_like(pages)),
            span_rows=ROWS,
            regions=REGIONS,
            interpret=True,
        )
    )


def _gdn(old_words, r, xrow):
    """A GDN-like step of one (layer, request) page: the new state from the
    page as read, its read offset and the request's row."""
    old = old_words.view(torch.float32)
    new = old * 0.5 + float(r) + float(xrow.sum())
    return new.view(torch.int32)


class Fixture:
    def __init__(self, pages, live=3):
        rng = np.random.default_rng(0)
        self.pool0 = torch.from_numpy(
            rng.standard_normal((PAGES, ROWS, WIDTH)).astype(np.float32).view(np.int32)
        )
        self.pool = self.pool0.clone()
        self.live = live
        self.x = torch.from_numpy(
            rng.standard_normal((T, 4 * HIDDEN)).astype(np.float32)
        )
        self.valid = torch.zeros(T, dtype=torch.bool)
        self.valid[: live * W] = True
        self.sinks_passed = []
        # A selection a row: five token ids inside every request's 50-token
        # context, -1 on the step's pad rows (the sink check, L709).
        self.sel = torch.full((T, 5), -1, dtype=torch.int32)
        self.sel[: live * W] = torch.arange(5, dtype=torch.int32)
        self.stock_sel = self.sel.clone()
        self.md = {
            name: SimpleNamespace(
                mamba_state_indices=torch.tensor(pages[i], dtype=torch.int32),
                mamba_slot_read_offsets=torch.arange(PAGES, dtype=torch.int32) % W,
            )
            for i, name in enumerate(LAYERS)
        }

    def tables(self):
        return w0_tables.fill_tables(
            gdn_state_indices=[self.md[n].mamba_state_indices for n in LAYERS],
            read_offsets=self.md[LAYERS[0]].mamba_slot_read_offsets,
            context_lens=torch.full((REQS,), 50),
            positions=torch.arange(T),
            valid_tokens=self.valid,
            window=W,
            requests=REQS,
        )

    def run_layers(self, tables, x):
        for layer in range(len(LAYERS)):
            for s in range(self.live):
                page = int(tables["gdn_page"][layer, s])
                r = int(tables["gdn_unf"][s])
                self.pool[page] = _gdn(self.pool[page].clone(), r, x[s * W])

    def step(self, input_ids, positions, kw, plant, sink, host_pack=None):
        """The program as the step model runs it: the fill and its plant,
        the entry rows, then every live (layer, request) page read and
        written in place through the tables; the rows and the sink rows
        returned as values, the sink rows also written into ``sink``."""
        self.sinks_passed.append(sink)
        tables = w0_tables.plant_tables(self.tables(), plant, W)
        x_in = w0_tables.entry_rows(self.x, tables["live"], W, plant)
        self.run_layers(tables, x_in)
        sel = self.sel.clone()
        sink[:T] = sel
        mixed = x_in.reshape(T, 4, HIDDEN).mean(1)
        return mixed, x_in.clone(), self.x.clone(), sel, torch.ones(1)

    def stock(self, x, input_ids, positions, **kw):
        x_in = w0_tables.entry_rows(
            x, self.tables()["live"], W, torch.zeros(4, dtype=torch.int32)
        )
        self.run_layers(self.tables(), x_in)
        self.sink[:T] = self.stock_sel
        return x_in.reshape(T, 4, HIDDEN).mean(1), x_in

    def stock_only(self):
        """The pool after a stock step from the starting pool."""
        saved, saved_sink = self.pool, self.sink
        self.pool = self.pool0.clone()
        self.sink = torch.zeros(T + 1, 5, dtype=torch.int32)
        self.stock(self.x, None, None)
        out, self.pool, self.sink = self.pool, saved, saved_sink
        return out


def _w0(f: Fixture, schedule):
    w = object.__new__(w0_step.W0)
    w.mode = "shadow"
    w.schedule = schedule
    w.k = K
    w.shadows = 0
    w.verdicts = []
    w.tp = None
    w.pool = f.pool
    w.save_buf = torch.zeros((len(LAYERS) * REQS, ROWS, WIDTH), dtype=torch.int32)
    w.gdn_prefixes = list(LAYERS)
    w.shadow_sink = torch.zeros(T + 1, 5, dtype=torch.int32)
    w.host_pack = None
    w.kv = None
    w.keys = None
    w.watch = w0_step.w0_check.StepWatch()
    w.times = w0_step.w0_check.ProgramTimes()
    w.binding = SimpleNamespace(ratio=4, rows=T)

    def fill_program(indices, read, context_lens, positions, valid):
        t = w0_tables.fill_tables(
            gdn_state_indices=indices,
            read_offsets=read,
            context_lens=context_lens,
            positions=positions,
            valid_tokens=valid,
            **kw,
        )
        return tuple(t[n] for n in w0_tables.FILL_ORDER)

    w.fill_program = fill_program
    w.other_roles = ["word"]
    w.program_steps = 0
    w._runner = SimpleNamespace(device=torch.device("cpu"))
    w.gdn_class = SimpleNamespace(
        regions=tuple((f"r{i}", lo, hi) for i, (lo, hi) in enumerate(REGIONS))
    )
    w.sink = torch.full((T + 1, 5), -1, dtype=torch.int32)
    f.sink = w.sink
    w.plants = {
        None: torch.tensor([0, 0, 0, 0], dtype=torch.int32),
        "operand": torch.tensor([1, 0, 0, 0], dtype=torch.int32),
        "table": torch.tensor([2, 0, 0, 0], dtype=torch.int32),
        "address": torch.tensor([3, 0, 0, 1], dtype=torch.int32),
    }
    w.plants["stale"] = w.plants[None]
    w.plant_off = w.plants[None]
    kw = dict(window=W, requests=REQS)
    w.save_program = lambda pool, buf, *a: w0_step.save_body(
        fake_gather, pool, buf, *a, **kw
    )
    w.swap_program = lambda pool, buf, pages: w0_step.swap_body(
        fake_swap, pool, buf, pages
    )

    def stale(pool, pages):
        pool.copy_(fake_copy(pool, pages[1:2], pages[0:1]))

    w.stale_program = stale
    w.compare_program = fake_compare
    w.top1_program = lambda a, b: (a.argmax(-1), b.argmax(-1))
    # Gate 4's read-back: two pages outside every saved set as the sample, a
    # page's checksum its words' sum and count (lanes 0 and 1).
    w.main_cache_name = "kv"
    f.md["kv"] = SimpleNamespace(block_tables=torch.zeros((REQS, 2), dtype=torch.int32))
    w.sample_program = lambda table, ctx, valid: torch.tensor(
        [UNTOUCHED[0], UNTOUCHED[1], -1], dtype=torch.int32
    )
    w.checksum_program = lambda pool, pages: torch.stack(
        [
            torch.stack([pool[p].long().sum(), torch.tensor(pool[p].numel())])
            if p >= 0
            else torch.zeros(2, dtype=torch.long)
            for p in pages.tolist()
        ]
    )
    w.readbacks = {True: 0, False: 0}
    w.refusals = {}
    w.strict_error = None
    w.not_loaded = None
    w.counts = {"warmup": {}, "serving": {}}
    # Page 0 before and after the dry run (the page-0 line), a page's words.
    w.page0_bufs = tuple(
        torch.zeros((1, ROWS, WIDTH), dtype=torch.int32) for _ in range(2)
    )
    w.page0_pages = torch.zeros(1, dtype=torch.int32)
    w.page0_program = lambda pool, buf, pages: buf.copy_(pool[0:1])
    w._step = f.step
    w.stock_model = f.stock
    w._contexts = lambda runner, tag: contextlib.nullcontext()
    return w


@pytest.fixture
def cpu(monkeypatch):
    import vllm.forward_context as fc

    import vllm_torchtpu.utils as vu

    monkeypatch.setattr(vu, "synchronize_tensors", lambda *a, **k: None)
    monkeypatch.setattr(
        w0_step.w0_check, "region_bounds", lambda regions: (1e-6,) * len(regions)
    )
    return fc


def _run(f, w, monkeypatch, fc, phase="serving"):
    monkeypatch.setattr(
        fc, "get_forward_context", lambda: SimpleNamespace(attn_metadata=f.md)
    )
    layer1 = SimpleNamespace(ple="ple")
    runner = SimpleNamespace(
        model=SimpleNamespace(model=SimpleNamespace(layers=[None, layer1]))
    )
    kw = {"context_lens": torch.full((REQS,), 50), "valid_tokens": f.valid}
    d = w0_step.Pending("E", None, f.live, phase, [50] * f.live)
    out = w._shadow_step(runner, torch.zeros(T), torch.arange(T), kw, d)
    assert layer1.ple == "ple"  # held off only while the stock program ran
    return out


PAGES_OK = [[3, 5, 7, 30], [9, 11, 13, 31]]
# Pages no live request's step writes (gate 4's untouched sample).
UNTOUCHED = (20, 21)
KINDS = ["operand", "table", "address", "stale"]


def test_shadow_step_passes_restores_and_serves_stock(monkeypatch, cpu):
    f = Fixture(PAGES_OK)
    w = _w0(f, Schedule())
    mixed_s, _ = _run(f, w, monkeypatch, cpu)
    assert w.verdicts == [(1, True, None)]
    want = f.x.reshape(T, 4, HIDDEN).mean(1) * f.valid[:, None]
    assert torch.equal(mixed_s, want)
    # Written pages hold stock's bytes, every other page is as it was
    # (the pad requests' pages 30 and 31, page 0).
    assert torch.equal(f.pool, f.stock_only())
    # The program wrote its sink rows into the private buffer only; the
    # engine's sink holds stock's rows and its row past the step is untouched.
    assert f.sinks_passed == [w.shadow_sink]
    assert torch.equal(w.shadow_sink[:T], f.sel)
    assert torch.equal(w.sink[:T], f.sel) and (w.sink[T] == -1).all()


def test_shadow_step_reads_back_the_untouched_pages(monkeypatch, cpu):
    """Gate 4 on the shadow step: the sampled untouched pages read the same
    before the dry run and after the swap back; a dry run that writes one of
    them (outside its saved set, so nothing swaps it back: the planted
    control) reads FAIL."""
    f = Fixture(PAGES_OK)
    w = _w0(f, Schedule())
    lines = []
    monkeypatch.setattr(
        w0_step.logger, "info", lambda fmt, *a: lines.append(fmt % a), raising=False
    )
    _run(f, w, monkeypatch, cpu)
    (rb,) = [ln for ln in lines if ln.startswith("q38 W0 READBACK")]
    assert rb.startswith("q38 W0 READBACK PASS (serving, shadow step 1)")
    assert w.readbacks == {True: 1, False: 0}

    f = Fixture(PAGES_OK)
    w = _w0(f, Schedule())

    def stray(*a, **k):
        f.pool[UNTOUCHED[0]] += 1
        return f.step(*a, **k)

    w._step = stray
    lines.clear()
    _run(f, w, monkeypatch, cpu)
    (rb,) = [ln for ln in lines if ln.startswith("q38 W0 READBACK")]
    assert rb.startswith("q38 W0 READBACK FAIL") and f"[{UNTOUCHED[0]}]" in rb
    assert w.readbacks == {True: 0, False: 1}


def test_dry_run_over_the_bound_still_restores_stock_pages(monkeypatch, cpu):
    """Flash L871: a serving dry run over the wall-time bound, with no device
    error, still swaps the saved pages back before stock serves the step: the
    pool ends as stock alone leaves it, stock's rows serve, and W0 is
    disarmed after the step."""
    f = Fixture(PAGES_OK)
    w = _w0(f, Schedule())
    w.watch.dry_bound_ms = 0.0
    mixed_s, _ = _run(f, w, monkeypatch, cpu)
    assert torch.equal(f.pool, f.stock_only())
    want = f.x.reshape(T, 4, HIDDEN).mean(1) * f.valid[:, None]
    assert torch.equal(mixed_s, want)
    assert w.watch.dry_over_steps == 1 and len(w.watch.dry_ms) == 1
    assert w.watch.disarmed.startswith("dry run of")


def test_shadow_compares_the_returned_sink_rows(monkeypatch, cpu):
    """The compare takes the program's returned sink rows (the step's rows,
    pad rows included) against the rows stock wrote into the engine's sink,
    over the live rows: another selection of as many ids inside the context
    fails part 2 on these short contexts."""
    f = Fixture(PAGES_OK)
    f.stock_sel = f.sel + 5
    w = _w0(f, Schedule())
    seen = {}
    verdict = w0_step.w0_check.shadow_verdict

    def spy(**kw):
        seen.update(kw)
        out = verdict(**kw)
        seen["metrics"] = out.metrics
        return out

    monkeypatch.setattr(w0_step.w0_check, "shadow_verdict", spy)
    _run(f, w, monkeypatch, cpu)
    program, stock = seen["sink"]
    assert program.shape == (T, 5) and stock.shape == (f.live * W, 5)
    assert (program == f.sel.numpy()).all()
    assert (stock == f.sel.numpy()[: f.live * W] + 5).all()
    assert seen["sink_lens"] == [50 + W] * (f.live * W) and seen["sink_ratio"] == 4
    m = seen["metrics"]["sink"]
    assert m["rows_equal"] == 0.0 and m["exact_unequal"] == f.live * W
    assert torch.equal(f.pool, f.stock_only())


@pytest.mark.parametrize("kind", KINDS)
def test_each_planted_binding_fault_fails_and_the_pool_stays_stock(
    monkeypatch, cpu, kind
):
    f = Fixture(PAGES_OK)
    plant_at = 1 + KINDS.index(kind)
    w = _w0(f, Schedule(plant=1))
    for _ in range(plant_at):
        f.pool.copy_(f.pool0)
        _run(f, w, monkeypatch, cpu)
    shadow, passed, planted = w.verdicts[-1]
    assert (shadow, planted) == (plant_at, kind)
    assert not passed, f"plant {kind} missed"
    assert torch.equal(f.pool, f.stock_only())


def test_a_shadow_step_after_the_plants_passes_again(monkeypatch, cpu):
    f = Fixture(PAGES_OK)
    w = _w0(f, Schedule(plant=1))
    for _ in range(5):
        f.pool.copy_(f.pool0)
        _run(f, w, monkeypatch, cpu)
    assert [v[1] for v in w.verdicts] == [False, False, False, False, True]
    assert [v[2] for v in w.verdicts] == [*KINDS, None]


def test_written_check_reads_every_used_span_slot(monkeypatch, cpu):
    """The GDN spans lie layer-major over every request slot, so at 3 live
    of 4 slots the used spans are slots 0-2 of each layer, not the first six
    stats rows: the program's state of request 2 at layer g2 (page 13, slot
    6) twice stock's fails the written check. Control: the first six rows
    (layer g1's four slots and g2's first two) hold no difference."""
    f = Fixture(PAGES_OK)
    w = _w0(f, Schedule())
    step = f.step

    def doubled(*a, **k):
        out = step(*a, **k)
        f.pool[13] = (f.pool[13].view(torch.float32) * 2).view(torch.int32)
        return out

    w._step = doubled
    stats = []
    compare = w.compare_program
    w.compare_program = lambda *a: stats.append(compare(*a)) or stats[-1]
    seen = _verdict_spy(monkeypatch)
    _run(f, w, monkeypatch, cpu)
    v = seen["v"]
    assert not v.passed
    assert any(r.startswith("written gdn region 0") for r in v.reasons), v.reasons
    assert torch.equal(f.pool, f.stock_only())
    (st,) = stats
    old = w0_step.w0_check.region_errors(st.numpy(), 6, len(REGIONS))
    assert all(e["max_rel"] == 0.0 for e in old)
    assert st.numpy()[6, 0] > 0


def test_shadow_step_refuses_duplicate_pages(monkeypatch, cpu):
    f = Fixture([[3, 5, 3, 30], [9, 11, 13, 31]])
    w = _w0(f, Schedule())
    assert _run(f, w, monkeypatch, cpu) is None
    assert torch.equal(f.pool, f.pool0)
    # Every rank agrees before entry (Flash Ruling 208 L962): stock serves.
    assert w.counts["serving"] == {"stock:dup_pages": 1}


def test_warmup_shadow_step_on_shared_pages_runs_to_compile(monkeypatch, cpu):
    """The warm-up's dummy batches share pages (resource gate B a TPU run:
    every warm-up shadow step refused, so nothing compiled): a warm-up shadow
    step runs its programs on them, and no verdict is recorded."""
    f = Fixture([[3, 5, 3, 30], [9, 11, 13, 31]])
    w = _w0(f, Schedule())
    out = _run(f, w, monkeypatch, cpu, phase="warmup")
    assert out is not None and w.verdicts == [] and w.shadows == 0


# The paired KV class --------------------------------------------------------------

KV_ROWS = [33 * ROWS + 2, 33 * ROWS + 3, 35 * ROWS + 9, 0]  # three live, one pad


def _kv_word(i):
    """A paired KV row's word: four small positive e4m3fn codes."""
    b = [(i * 7 + k) & 0x3F for k in range(4)]
    return b[0] | b[1] << 8 | b[2] << 16 | b[3] << 24


class KvFixture(Fixture):
    """The fixture with the program and stock also writing paired KV rows
    (``KV_ROWS``, the first ``n``); ``kv_off`` moves the program's odd-ordinal
    K byte by that many codes."""

    def __init__(self, pages, n=3, kv_off=0):
        super().__init__(pages)
        self.n, self.kv_off = n, kv_off

    def write_kv(self, off):
        for i, row in enumerate(KV_ROWS[: self.n]):
            page, r = divmod(row, ROWS)
            w = _kv_word(i) + (off << 16)
            self.pool[page, r, :] = int(np.int64(w).astype(np.int32))

    def step(self, input_ids, positions, kw, plant, sink, host_pack=None):
        out = super().step(input_ids, positions, kw, plant, sink, host_pack)
        self.write_kv(self.kv_off)
        return out

    def stock(self, x, input_ids, positions, **kw):
        out = super().stock(x, input_ids, positions, **kw)
        self.write_kv(0)
        return out


def _kv(w, f):
    from vllm_torchtpu.runner import w0_interface as wi

    def save(pool, buf, pages, rows):
        buf.copy_(
            _t(
                kp.gather_spans_local(
                    _j(pool), _j(buf), _j(pages), _j(rows), span_rows=1, interpret=True
                )
            )
        )

    def swap(pool, buf, pages, rows):
        p, b = kp.swap_spans_local(
            _j(pool), _j(buf), _j(pages), _j(rows), span_rows=1, interpret=True
        )
        pool.copy_(_t(p))
        buf.copy_(_t(b))

    def compare(pool, buf, pages, rows):
        return _t(
            kp.compare_planes_local(
                _j(pool),
                _j(buf),
                _j(pages),
                _j(rows),
                span_rows=1,
                planes=(0, 1, 2, 3),
                interpret=True,
            )
        )

    w.kv = w0_step.KvSave(
        wi.kv_span_class(),
        w0_tables.KvSource("qsa_kvrow", "qsa_kvn", 1, page_rows=ROWS),
        torch.zeros((len(KV_ROWS), 1, WIDTH), dtype=torch.int32),
        save=save,
        swap=swap,
        compare=compare,
    )
    w._host_arrays = lambda d: {
        "qsa_kvrow": np.asarray(KV_ROWS, np.int32),
        "qsa_kvn": np.asarray([f.n], np.int32),
    }
    w._upload = lambda arrays: None
    return w


def test_kv_rows_saved_swapped_compared_by_plane_and_left_as_stock(monkeypatch, cpu):
    f = KvFixture(PAGES_OK)
    w = _kv(_w0(f, Schedule()), f)
    _run(f, w, monkeypatch, cpu)
    assert w.verdicts == [(1, True, None)]
    assert torch.equal(f.pool, f.stock_only())
    # The pad entry's row (page 0) and every row past the live ones untouched.
    assert torch.equal(f.pool[0], f.pool0[0])


def test_kv_byte_off_by_two_codes_fails_its_plane(monkeypatch, cpu):
    f = KvFixture(PAGES_OK, kv_off=2)
    w = _kv(_w0(f, Schedule()), f)
    seen = {}
    verdict = w0_step.w0_check.shadow_verdict

    def spy(**kw):
        out = verdict(**kw)
        seen["v"] = out
        return out

    monkeypatch.setattr(w0_step.w0_check, "shadow_verdict", spy)
    _run(f, w, monkeypatch, cpu)
    v = seen["v"]
    assert not v.passed and any("odd.K: 2 code steps" in r for r in v.reasons)
    planes = {e["plane"]: e for e in v.metrics["written_qsa_kv"]}
    assert planes["odd.K"]["unequal_bytes"] == 3 * WIDTH
    assert planes["even.K"]["unequal_bytes"] == 0
    assert torch.equal(f.pool, f.stock_only())


def test_kv_one_code_off_on_every_byte_fails_its_share(monkeypatch, cpu):
    """A systematic offset of one code (a slightly wrong scale) passes the
    one-code bound but not the share of bytes one code off (L617)."""
    f = KvFixture(PAGES_OK, kv_off=1)
    w = _kv(_w0(f, Schedule()), f)
    seen = {}
    verdict = w0_step.w0_check.shadow_verdict

    def spy(**kw):
        out = verdict(**kw)
        seen["v"] = out
        return out

    monkeypatch.setattr(w0_step.w0_check, "shadow_verdict", spy)
    _run(f, w, monkeypatch, cpu)
    v = seen["v"]
    planes = {e["plane"]: e for e in v.metrics["written_qsa_kv"]}
    assert planes["odd.K"]["max_steps"] == 1
    assert planes["odd.K"]["one_step_share"] == pytest.approx(1.0)
    assert not v.passed and any("odd.K: 1.000 of its bytes" in r for r in v.reasons)


def test_kv_row_on_a_gdn_page_is_refused(monkeypatch, cpu):
    f = KvFixture(PAGES_OK)
    w = _kv(_w0(f, Schedule()), f)
    w._host_arrays = lambda d: {
        "qsa_kvrow": np.asarray([5 * ROWS + 1, 0, 0, 0], np.int32),
        "qsa_kvn": np.asarray([1], np.int32),
    }
    assert _run(f, w, monkeypatch, cpu) is None
    assert torch.equal(f.pool, f.pool0)
    # Every rank agrees before entry (Flash Ruling 208 L962): stock serves.
    assert w.counts["serving"] == {"stock:dup_pages": 1}


KEY_PAGE, RING_PAGES = 36, (37, 38)


def _key_word(r):
    """A pair row's words [WIDTH]: bf16 sin(l + 7 r + 1) in word l's low half and
    cos(3 l + r) in its high half, so that two rows are unlike."""
    lane = np.arange(WIDTH)
    halves = [np.sin(lane + 7.0 * r + 1), np.cos(3.0 * lane + r)]
    lo, hi = (np.asarray(h, np.float32).view(np.uint32) >> 16 for h in halves)
    return torch.from_numpy((lo | (hi << 16)).astype(np.uint32).view(np.int32))


class KeyFixture(Fixture):
    """The fixture with the program and stock also writing a key block (rows
    0-7 of ``KEY_PAGE``) and two raw rings (rows 0-2 of ``RING_PAGES``: two
    rows of bf16 keys, then the tags); ``tag_off`` moves the program's first
    ring tag, ``key_nan`` makes its first key half a NaN, ``key_ulp`` moves
    its first key half by that many bf16 steps, ``key_owner`` writes the key
    block of another owner (other keys), ``ring_shift`` writes each ring's
    keys one row down."""

    def __init__(
        self,
        pages,
        tag_off=0,
        key_nan=False,
        key_ulp=0,
        key_owner=False,
        ring_shift=False,
    ):
        super().__init__(pages)
        self.tag_off, self.key_nan, self.key_ulp = tag_off, key_nan, key_ulp
        self.key_owner, self.ring_shift = key_owner, ring_shift

    def write_keys(self, program):
        owner = 16 if program and self.key_owner else 0
        for r in range(w0_tables.KEY_BLOCK_ROWS):
            self.pool[KEY_PAGE, r, :] = _key_word(r + owner)
        shift = 1 if program and self.ring_shift else 0
        for i, page in enumerate(RING_PAGES):
            for r in range(2):
                self.pool[page, r, :] = _key_word(r + shift + 4 * i)
            self.pool[page, 2, :] = 0
            self.pool[page, 2, :16] = torch.arange(16, dtype=torch.int32) + 100 * i
        if not program:
            return
        if self.tag_off:
            self.pool[RING_PAGES[0], 2, 0] += self.tag_off
        word = np.uint32(np.int32(int(_key_word(0)[0])).view(np.uint32))
        if self.key_nan:
            word = (word & 0xFFFF0000) | 0x7FC0
        word = word + self.key_ulp
        self.pool[KEY_PAGE, 0, 0] = int(np.uint32(word).view(np.int32))

    def step(self, input_ids, positions, kw, plant, sink, host_pack=None):
        out = super().step(input_ids, positions, kw, plant, sink, host_pack)
        self.write_keys(True)
        return out

    def stock(self, x, input_ids, positions, **kw):
        out = super().stock(x, input_ids, positions, **kw)
        self.write_keys(False)
        return out


class _KeySpans:
    """A key source over the fixture's pages: one key block (layer 0), two
    rings (layers 0 and 1)."""

    def spans(self, host):
        keys = (
            np.array([KEY_PAGE, -1], np.int32),
            np.zeros(2, np.int32),
            np.array([0, -1], np.int32),
        )
        rings = (
            np.array(RING_PAGES, np.int32),
            np.zeros(2, np.int32),
            np.array([0, 1], np.int32),
        )
        return keys, rings


def _keys(w, f):
    from vllm_torchtpu.runner import w0_interface as wi

    def programs(span_rows, row_spec):
        def save(pool, buf, pages, rows):
            buf.copy_(
                _t(
                    kp.gather_spans_local(
                        _j(pool),
                        _j(buf),
                        _j(pages),
                        _j(rows),
                        span_rows=span_rows,
                        interpret=True,
                    )
                )
            )

        def swap(pool, buf, pages, rows):
            p, b = kp.swap_spans_local(
                _j(pool),
                _j(buf),
                _j(pages),
                _j(rows),
                span_rows=span_rows,
                interpret=True,
            )
            pool.copy_(_t(p))
            buf.copy_(_t(b))

        def compare(pool, buf, pages, rows):
            return _t(
                kp.compare_rows_local(
                    _j(pool),
                    _j(buf),
                    _j(pages),
                    _j(rows),
                    span_rows=span_rows,
                    row_spec=row_spec,
                    interpret=True,
                )
            )

        return save, swap, compare

    parts = []
    for name, rows, spec in w0_step.KEY_PARTS:
        # (the fixture's rows are WIDTH words: the ring rows compared whole)
        spec = tuple((k, min(w, WIDTH)) for k, w in spec)
        buf = torch.zeros((2, rows, WIDTH), dtype=torch.int32)
        parts.append(w0_step.SpanSave(name, rows, spec, buf, *programs(rows, spec)))
    w.keys = w0_step.KeySave(
        wi.SpanClass("qsa_keys", None, ()), _KeySpans(), tuple(parts)
    )
    w._host_arrays = lambda d: {}
    w._upload = lambda arrays: None
    return w


def _verdict_spy(monkeypatch):
    seen = {}
    verdict = w0_step.w0_check.shadow_verdict

    def spy(**kw):
        seen["v"] = verdict(**kw)
        return seen["v"]

    monkeypatch.setattr(w0_step.w0_check, "shadow_verdict", spy)
    return seen


def test_key_blocks_and_rings_saved_swapped_compared_and_left_as_stock(
    monkeypatch, cpu
):
    f = KeyFixture(PAGES_OK)
    w = _keys(_w0(f, Schedule()), f)
    seen = _verdict_spy(monkeypatch)
    _run(f, w, monkeypatch, cpu)
    assert w.verdicts == [(1, True, None)]
    m = seen["v"].metrics
    # Per plane (layer, kind): rows compared, rows bit-equal, the ratios.
    assert m["written_qsa_keys.keys"] == {
        "0.bf16": {"rows": 8, "bit_equal": 8, "median": 0.0, "max": 0.0, "nonfinite": 0}
    }
    rings = m["written_qsa_keys.rings"]
    assert sorted(rings) == ["0.bf16", "0.int", "1.bf16", "1.int"]
    assert rings["1.bf16"]["rows"] == 2 and rings["1.int"] == {
        "rows": 1,
        "bit_equal": 1,
    }
    assert torch.equal(f.pool, f.stock_only())


def test_key_and_ring_bound_fails_a_wrong_owner_a_shifted_ring_a_tag_a_nan(
    monkeypatch, cpu
):
    """Ruling 141 L672: the row-norm bound fails a key block of another owner
    and a ring one row off; the tags are exact; a NaN key fails; a bf16 key
    one step off passes, its ratio logged."""
    for fixture, reason in (
        (KeyFixture(PAGES_OK, key_owner=True), "qsa_keys.keys 0.bf16: row norm ratio"),
        (
            KeyFixture(PAGES_OK, ring_shift=True),
            "qsa_keys.rings 0.bf16: row norm ratio",
        ),
        (KeyFixture(PAGES_OK, tag_off=1), "qsa_keys.rings 0.int: 1 unequal words"),
        (KeyFixture(PAGES_OK, key_nan=True), "qsa_keys.keys 0.bf16: 1 non-finite"),
    ):
        w = _keys(_w0(fixture, Schedule()), fixture)
        seen = _verdict_spy(monkeypatch)
        _run(fixture, w, monkeypatch, cpu)
        v = seen["v"]
        assert not v.passed and any(reason in r for r in v.reasons), v.reasons
        assert torch.equal(fixture.pool, fixture.stock_only())
    f = KeyFixture(PAGES_OK, key_ulp=1)
    w = _keys(_w0(f, Schedule()), f)
    seen = _verdict_spy(monkeypatch)
    _run(f, w, monkeypatch, cpu)
    keys = seen["v"].metrics["written_qsa_keys.keys"]["0.bf16"]
    assert seen["v"].passed and keys["bit_equal"] == 7 and 0 < keys["max"] < 0.01


class PadFixture(KeyFixture):
    """The key fixture with the program also writing the rings of the
    other-shard set's pad slots onto page 0 (the null block): zero lanes in
    rows 0-1, -1 tags in row 2, as 87d7d0dd does (qsa_index ``_ring_out``
    for a slot with context 0 and new 0). Stock does not write page 0."""

    def step(self, input_ids, positions, kw, plant, sink, host_pack=None):
        out = super().step(input_ids, positions, kw, plant, sink, host_pack)
        self.pool[0, :2, :] = 0
        self.pool[0, 2, :] = -1
        return out


def _pad_host():
    """The real KeySource over one QSA layer: the own set's two requests
    (rings on ``RING_PAGES``; request 0 completes group 12, owned by member
    0: its key block on ``KEY_PAGE`` rows 0-7; request 1's group 129 is
    member 1's), the other-shard set three pad slots (context 0, new 0, ring
    page 0)."""
    R, cap = w0_tables.REQ_WORDS, 3

    def tables(reqs, rtab, ctab):
        scal = np.zeros(8, np.int32)
        scal[w0_tables.S_NREQ] = len(reqs)
        req = np.zeros(cap * R, np.int32)
        for q, (ctx, new) in enumerate(reqs):
            req[R * q + w0_tables.R_CTX], req[R * q + w0_tables.R_NEW] = ctx, new
        return scal, req, np.asarray(ctab, np.int32), np.asarray(rtab, np.int32)

    own = tables([(50, 4), (516, 4)], [*RING_PAGES, 0], [KEY_PAGE, 0, 0, 0])
    other = tables([(0, 0)] * cap, [0] * cap, [0] * 4)
    host = {}
    for pre, t in (("", own), ("w", other)):
        for n, a in zip(("scal", "req", "ctab", "rtab"), t):
            host[f"qsai_{pre}{n}"] = a
    sets = tuple(
        w0_tables.KeyTables(
            f"qsai_{pre}scal", f"qsai_{pre}req", f"qsai_{pre}ctab", f"qsai_{pre}rtab"
        )
        for pre in ("", "w")
    )
    return w0_tables.KeySource(sets, layers=1, world=4), host


def _pad_w0(f, monkeypatch, spans=None):
    """The shadow W0 over ``PadFixture`` with the real KeySource (``spans``
    replaces its spans for a control), save buffers of its capacity and gate
    4's sample holding page 0 as the engine's ``untouched_sample`` does."""
    w = _keys(_w0(f, Schedule()), f)
    src, host = _pad_host()
    if spans is not None:
        monkeypatch.setattr(w0_tables.KeySource, "spans", spans)
    cap = src.capacity({n: a.shape for n, a in host.items()})
    w.keys = w0_step.KeySave(
        w.keys.cls,
        src,
        tuple(
            dataclasses.replace(
                part, buf=torch.zeros((cap, part.span_rows, WIDTH), dtype=torch.int32)
            )
            for part in w.keys.parts
        ),
    )
    w._host_arrays = lambda d: host
    w.sample_program = lambda table, ctx, valid: torch.tensor(
        [0, UNTOUCHED[0], UNTOUCHED[1]], dtype=torch.int32
    )
    return w


_KEY_SPANS = w0_tables.KeySource.spans


def _interim_pad_span(self, host):
    """KeySource.spans with the interim handling 2b2f2349b5 had (Flash Ruling
    208 L961 (ii)): the pad slots' ring pages laid once each after the live
    rings, layer -1, so the shadow step saves and restores page 0."""
    keys, (rp, rr, rl) = _KEY_SPANS(self, host)
    live = rp[rp >= 0]
    pages = np.full(rp.shape, -1, np.int32)
    pages[: live.size + 1] = np.concatenate([live, [0]])
    return keys, (pages, rr, rl)


def test_pad_write_onto_page0_is_refused(monkeypatch, cpu):
    """Flash Ruling 210 L971: a pad lays no span, so a program that writes
    the pad slots' rings onto page 0 (as 87d7d0dd did) leaves page 0 changed
    after the swap back; gate 4 reads it and the step refuses under page0:
    strict raises, otherwise W0 is disarmed. The live spans' verdict is
    taken. Control: the interim handling (the pad span saved and restored)
    absorbs the write, page 0 reads unchanged and nothing refuses."""
    f = PadFixture(PAGES_OK)
    w = _pad_w0(f, monkeypatch)
    w.schedule = Schedule(strict=1)
    with pytest.raises(RuntimeError, match="strict, refusal page0: page 0 changed"):
        _run(f, w, monkeypatch, cpu)
    assert w.readbacks == {True: 0, False: 1}
    assert f.pool[0, 2].eq(-1).all()

    f = PadFixture(PAGES_OK)
    w = _pad_w0(f, monkeypatch)
    seen = _verdict_spy(monkeypatch)
    assert _run(f, w, monkeypatch, cpu) is not None
    assert w.refusals == {"page0": 1} and w.watch.page0_steps == 1
    assert w.watch.disarmed == "page 0 changed at serving shadow step 1"
    assert seen["v"].passed, seen["v"].reasons

    f = PadFixture(PAGES_OK)
    w = _pad_w0(f, monkeypatch, _interim_pad_span)
    page0 = f.pool0[0].clone()
    assert _run(f, w, monkeypatch, cpu) is not None
    assert torch.equal(f.pool[0], page0)
    assert w.readbacks == {True: 1, False: 0}
    assert w.refusals == {} and w.watch.disarmed is None


def test_a_key_writing_no_pad_slot_passes_page0(monkeypatch, cpu):
    """The real KeySource over the pad tables with a program that writes no
    pad slot (the next key's form): page 0 unchanged, no refusal, the
    verdict passes and the pool is stock's."""
    f = KeyFixture(PAGES_OK)
    w = _pad_w0(f, monkeypatch)
    seen = _verdict_spy(monkeypatch)
    _run(f, w, monkeypatch, cpu)
    assert w.readbacks == {True: 1, False: 0}
    assert w.refusals == {} and seen["v"].passed, seen["v"].reasons
    assert torch.equal(f.pool, f.stock_only())


def _page0_lines(monkeypatch):
    got = []
    info = w0_step.logger.info

    def spy(fmt, *a):
        if fmt.startswith("q38 W0 PAGE0"):
            got.append(fmt % a)
        return info(fmt, *a)

    monkeypatch.setattr(w0_step.logger, "info", spy)
    return got


def test_page0_line_names_gate4_and_the_dry_runs_bytes_by_pool_role(monkeypatch, cpu):
    """Flash Ruling 208 L963: every shadow step logs, on every rank, gate 4's
    page-0 result and the bytes the dry run changed on page 0 by the pool
    role whose write set names the rows. A pad lays no span (L971), so the
    pad rings' bytes lie outside every span and gate 4 fails on page 0; with
    the interim pad span (control) page 0 passes and the bytes are the packed
    key pool's, in its one span there."""
    f = PadFixture(PAGES_OK)
    w = _pad_w0(f, monkeypatch)
    lines = _page0_lines(monkeypatch)
    _run(f, w, monkeypatch, cpu)
    p0 = f.pool0[0, :3].numpy()
    wrote = np.concatenate([np.zeros((2, WIDTH), np.int32), np.full((1, WIDTH), -1)])
    n = int((p0.view(np.uint8) != wrote.astype(np.int32).view(np.uint8)).sum())
    assert n > 0
    assert lines == [
        (
            "q38 W0 PAGE0 (serving, shadow 1, program step 1, rank 0, live 3): gate 4 "
            f"page 0 FAIL (changed); the dry run changed {n} bytes in 3 rows of page "
            "0 (rows 0-2); by pool role, bytes changed in the rows its write set names "
            "on page 0 (its spans there): gdn_pool 0 (0), qsa_pool 0 (0), qsai_cpool "
            f"0 (0); outside every span {n}"
        )
    ]

    f = PadFixture(PAGES_OK)
    w = _pad_w0(f, monkeypatch, _interim_pad_span)
    lines = _page0_lines(monkeypatch)
    _run(f, w, monkeypatch, cpu)
    (line,) = lines
    assert "gate 4 page 0 PASS (unchanged)" in line
    assert line.endswith(f"qsai_cpool {n} (1); outside every span 0")
    # A step whose sample leaves page 0 out says so.
    f = PadFixture(PAGES_OK)
    w = _pad_w0(f, monkeypatch)
    w.sample_program = lambda table, ctx, valid: torch.tensor(
        list(UNTOUCHED), dtype=torch.int32
    )
    lines = _page0_lines(monkeypatch)
    _run(f, w, monkeypatch, cpu)
    assert "gate 4 page 0 not sampled" in lines[0]


def test_a_key_span_on_a_gdn_page_is_refused(monkeypatch, cpu):
    f = KeyFixture(PAGES_OK)
    w = _keys(_w0(f, Schedule()), f)

    class OnGdn(_KeySpans):
        def spans(self, host):
            keys, rings = super().spans(host)
            return (np.array([PAGES_OK[0][1], -1], np.int32), *keys[1:]), rings

    w.keys.source = OnGdn()
    assert _run(f, w, monkeypatch, cpu) is None
    assert torch.equal(f.pool, f.pool0)
    # Every rank agrees before entry (Flash Ruling 208 L962): stock serves.
    assert w.counts["serving"] == {"stock:dup_pages": 1}


def _times_spy(w):
    seen = []
    log_times = w._log_times
    w._log_times = lambda d, times: seen.append(dict(times)) or log_times(d, times)
    return seen


def test_shadow_step_times_the_dry_run_the_fill_and_stock(monkeypatch, cpu):
    """One timing line a shadow step (Ruling 132 L620): the fill alone, the
    step model's dry run and the stock program, each from enqueue to outputs
    ready, in that order, and the step model call's dispatch (its return on
    the host, within the dry run); the running medians past the first
    calls."""
    f = Fixture(PAGES_OK)
    w = _w0(f, Schedule())
    seen = _times_spy(w)
    for _ in range(5):
        f.pool.copy_(f.pool0)
        _run(f, w, monkeypatch, cpu)
    assert len(seen) == 5 and all(
        set(t) == {"fill", "dispatch", "dry", "stock"} for t in seen
    )
    for t in seen:
        assert t["fill"][0] <= t["fill"][1] <= t["dry"][0] <= t["dry"][1]
        assert t["dispatch"][0] == t["dry"][0] <= t["dispatch"][1] <= t["dry"][1]
        assert t["dry"][1] <= t["stock"][0] <= t["stock"][1]
    med, n = w.times.median("dry")
    assert n == 5 - w0_step.w0_check.TIMES_SKIP and med is not None
    assert w.times.median("front") == (None, 0)


def test_pieces_time_the_front_fill_and_program_call_apart(monkeypatch, cpu):
    """With pieces=1 a shadow step runs the front, the fill and the program
    call as programs of their own, each timed, the front once and shared
    with stock; the verdict and the restore are as before."""
    f = Fixture(PAGES_OK)
    w = _w0(f, Schedule(pieces=1))
    calls = []

    def front_model(input_ids, positions, **kw):
        calls.append("front")
        return f.x.clone()

    def call_model(x, plant, sink, host_pack, **tables):
        calls.append(("call", sorted(tables) == sorted(w0_tables.FILL_ORDER)))
        mixed, streams, _, sel, word = f.step(None, None, None, plant, sink)
        return mixed, streams, sel, word

    w.front_model, w.call_model = front_model, call_model
    seen = _times_spy(w)
    mixed_s, _ = _run(f, w, monkeypatch, cpu)
    assert calls == ["front", ("call", True)]
    (t,) = seen
    assert set(t) == {"fill", "front", "call", "stock"}
    assert t["fill"][1] <= t["front"][0] <= t["front"][1] <= t["call"][0]
    assert t["call"][1] <= t["stock"][0]
    assert w.verdicts == [(1, True, None)]
    assert torch.equal(f.pool, f.stock_only())


def test_sink_compare_never_reads_past_the_steps_rows(monkeypatch, cpu):
    """Flash Ruling 167 L799: the sink row past the step's last has no writer;
    the compare reads the step's rows only."""
    f = Fixture(PAGES_OK)
    w = _w0(f, Schedule())
    w.binding = SimpleNamespace(ratio=4, rows=T - 1)
    with pytest.raises(RuntimeError, match="past the step's"):
        _run(f, w, monkeypatch, cpu)
