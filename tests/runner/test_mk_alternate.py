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
"""The two-step alternation check (runner/mk_alternate.py), on the host.

A verify step (MTP K = 3) with 1 to 3 rejected drafts run by one path and the
next step on the same sequences run by the other, both orders, through the
probe the adapter runs on device. The paths are host models
(mk_alternate_host.py): the engine's own writers' goldens for stock, and the
cut step's writes from the adapter's tables. The megakernel's records carry
rounding noise of their own, so every gate is a tolerance and none compares
the paths' outputs byte for byte. Where the two writers get the same records,
their pages must be equal byte for byte: that is the writers' layout, not
arithmetic.

The warm-up's metadata: every dummy request on its own pages, so stock's
index writer gets runs of one request a granule. CPU only.
"""

import os
import types

import numpy as np
import pytest
import torch

from tests.runner import mk_alternate_host as H
from vllm_torchtpu.runner import mk_alternate as MA
from vllm_torchtpu.runner import mk_engine
from vllm_torchtpu.runner import mk_engine_bench as MEB
from vllm_torchtpu.runner import mk_tables as MT

ROWS = 32
# Cached lengths before the first step: chunk and virtual-page boundaries
# inside the step's four positions (1022..1025, 2045..2048), short and long.
CTX1 = np.array([5, 61, 1018, 1022, 1500, 2045, 3000, 17])
# Committed tokens of the first step a request (1 to 3 drafts rejected; one
# request with all accepted as the control).
ACC = np.array([1, 2, 3, 1, 2, 3, 4, 2])
QLEN = np.full(8, 4)


def _tokens(seed, ctx):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 50000, (len(ctx), 4))


def _steps(kv: H.HostKV):
    """The two steps' metadata and records: the first step's tokens, and the
    second's starting at the first rejected position with another token."""
    t1 = _tokens(21, CTX1)
    ctx2 = CTX1 + ACC
    t2 = _tokens(22, ctx2)
    for q in range(len(CTX1)):
        if ACC[q] < 4:
            t2[q, 0] = t1[q, ACC[q]] + 1
        else:
            t2[q, 0] = t2[q, 0]
    out = []
    for i, (ctx, t) in enumerate(((CTX1, t1), (ctx2, t2))):
        md = kv.metadata(ctx, QLEN)
        rec = kv.records(ctx, QLEN, t)
        out.append((md, rec, H.perturb(rec, 100 + i)))
    return out


def _alternate(order, mutant=None, read_mutant=None, probe=True):
    kv = H.HostKV()
    kv.prefill(CTX1)
    kv.mutant, kv.read_mutant = mutant, read_mutant
    p = MA.AlternateProbe(kv.members, order, logits_fn=kv.logits) if probe else None
    for i, ((seq, qsl, bt), rec, rec_mk) in enumerate(_steps(kv)):
        run = kv.run(rec, rec_mk, seq, qsl, bt, ROWS, i)
        if p is not None:
            p.step(run, seq, qsl, bt, ROWS)
        else:
            run[order[i]]()
    return kv, p


def _pools(kv):
    return {
        (m, layer, kind): MA.storage(t).clone()
        for m in range(H.DCP)
        for layer, d in kv.pools[m].items()
        for kind, t in d.items()
    }


# ---------------------------------------------------------------- writers


@pytest.mark.parametrize("mutant", [None, "stale", "slot", "rope_lane", "index_stale"])
def test_cut_writes_equal_stock_writes_for_the_same_records(mutant):
    """Given the stock path's own records, the cut step's writes leave every
    member's pools byte for byte as the stock writers do; each mutant does
    not."""
    a, b = H.HostKV(), H.HostKV()
    a.prefill(CTX1)
    b.prefill(CTX1)
    b.mutant = mutant
    seq, qsl, bt = a.metadata(CTX1, QLEN)
    rec = a.records(CTX1, QLEN, _tokens(21, CTX1))
    a.stock_write(rec, seq, qsl, bt)
    b.cut_write(rec, seq, qsl, bt, ROWS)
    pa, pb = _pools(a), _pools(b)
    differ = sorted(k for k in pa if not torch.equal(pa[k], pb[k]))
    if mutant is None:
        assert differ == []
    else:
        assert differ, mutant
        kinds = {k[2] for k in differ}
        want = {"index_stale": {"index"}, "rope_lane": {"rope"}}.get(mutant)
        if want:
            assert kinds == want


def test_record_codecs_read_what_the_stock_writer_wrote():
    """The probe's record reads (token_bytes, unpack_words, values) give back
    the values the stock writer was handed."""
    kv = H.HostKV()
    seq, qsl, bt = kv.metadata(CTX1, QLEN)
    rec = kv.records(CTX1, QLEN, _tokens(21, CTX1))
    kv.stock_write(rec, seq, qsl, bt)
    for m, mem in enumerate(kv.members):
        rows = MT.engine_write_rows(seq, qsl, bt, ROWS, mem.geometry).numpy()
        t = np.nonzero(rows >= 0)[0]
        snap = MA.Snapshot.take(kv.members, {m: MA.page_ids(rows, H.PAGE)})
        for kind in ("nope", "rope", "index"):
            got = MA.values(kind, snap.records(m, 0, kind, rows[t]))
            raw = rec[kind][t] if kind == "index" else H._raw_words(kind, rec[kind][t])
            np.testing.assert_array_equal(got, MA.values(kind, raw))
    # Word bytes back to the token's own bytes.
    for kind in ("nope", "rope"):
        np.testing.assert_array_equal(
            MA.values(kind, H._raw_words(kind, rec[kind])), MA.e4m3(rec[kind])
        )


# ---------------------------------------------------------------- the probe


def test_requests_on_one_shared_prefix_match_by_the_page_under_their_last_token():
    """Requests whose tables start with one shared prefix's pages each match
    their own next step, in a batch order that differs between the steps, and
    with the committed tokens their contexts moved by."""
    vsize, W = 1024, 8
    ctx1 = np.array([2049, 2050, 3000, 4095, 5000, 6100, 7000, 4096])
    acc = np.array([1, 2, 3, 4, 2, 1, 3, 4])
    R = len(ctx1)
    pages = np.empty((R, W), np.int64)
    pages[:, :2] = [7, 8]  # the shared prefix's pages
    for q in range(R):
        pages[q, 2:] = 100 + q * W + np.arange(2, W)
    qlen = np.full(R, 4)
    v1 = MA.StepView({}, ctx1, qlen, pages[:, 0].copy(), pages, vsize)
    perm = np.array([3, 0, 7, 5, 1, 6, 2, 4])  # v2's request i is v1's perm[i]
    v2 = MA.StepView(
        {}, (ctx1 + acc)[perm], qlen, pages[perm, 0].copy(), pages[perm], vsize
    )
    assert len(set(v1.keys.tolist())) == 1
    got = sorted(MA.match_requests(v1, v2, 4))
    want = sorted((int(perm[q2]), q2, int(acc[perm[q2]])) for q2 in range(R))
    assert got == want
    # A request whose last token sits on a page another request also holds
    # is left out, not matched to the wrong request.
    ctx_b = ctx1.copy()
    ctx_b[:2] = [1500, 1600]
    v1b = MA.StepView({}, ctx_b, qlen, v1.keys, pages, vsize)
    v2b = MA.StepView({}, ctx_b + acc, qlen, v1.keys, pages, vsize)
    got_b = MA.match_requests(v1b, v2b, 4)
    assert sorted(q1 for q1, _, _ in got_b) == list(range(2, R))


@pytest.mark.parametrize("order", [("mk", "stock"), ("stock", "mk")])
def test_alternation_passes_and_leaves_the_arm(order):
    """Both orders pass every gate, and the probe leaves the pools exactly as
    the arm alone would have (its extra runs restored away)."""
    kv, p = _alternate(order)
    r = p.result()
    assert r["verdict"] == "pass", r["gates"]
    assert r["matched_requests"] == 8
    assert r["rejected_drafts"] == {"0": 1, "1": 2, "2": 3, "3": 2}
    # Rounding noise is present, so the gates are tolerances, not equality.
    w = r["writer_first_accepted"]["pools"]["nope"]
    assert 0 < w["max_rel"] < MA.Tolerance().record and w["same_bytes"] < w["records"]
    assert r["rejected_slots"]["records"] > 0
    alone, _ = _alternate(order, probe=False)
    pa, pb = _pools(kv), _pools(alone)
    assert all(torch.equal(pa[k], pb[k]) for k in pa)


@pytest.mark.parametrize(
    "order, mutant, read_mutant, failing",
    [
        (("mk", "stock"), "stale", None, {"writer_first_accepted"}),
        (("stock", "mk"), "stale", None, {"writer_second", "rejected_rewritten"}),
        (("mk", "stock"), "slot", None, {"writer_first_accepted", "stray_megakernel"}),
        (("stock", "mk"), "slot", None, {"writer_second", "stray_megakernel"}),
        (("mk", "stock"), "rope_lane", None, {"writer_first_accepted"}),
        (("stock", "mk"), "index_stale", None, {"writer_second", "rejected_rewritten"}),
        (("stock", "mk"), None, "unmasked", {"first_tokens"}),
    ],
)
def test_alternation_mutants_fail(order, mutant, read_mutant, failing):
    """A stale page, a wrong slot, a wrong rotary lane, an unwritten index
    record, a read of the step's own positions from the pools: each fails
    the gates named."""
    _, p = _alternate(order, mutant, read_mutant)
    r = p.result()
    assert r["verdict"] == "fail"
    bad = {g for g, ok in r["gates"].items() if not ok}
    assert failing <= bad, (bad, r["gates"])


def test_probe_without_rejections_has_no_verdict():
    kv = H.HostKV()
    kv.prefill(CTX1)
    p = MA.AlternateProbe(kv.members, ("mk", "stock"), logits_fn=kv.logits)
    t1 = _tokens(21, CTX1)
    for i, ctx in enumerate((CTX1, CTX1 + 4)):
        seq, qsl, bt = kv.metadata(ctx, QLEN)
        rec = kv.records(ctx, QLEN, t1 if i == 0 else _tokens(22, ctx))
        p.step(
            kv.run(rec, H.perturb(rec, 5), seq, qsl, bt, ROWS, i), seq, qsl, bt, ROWS
        )
    assert p.result()["verdict"] == "no verdict"


def test_probe_queue_counts_admitted_steps_and_aborts():
    made = []

    class Fake:
        def __init__(self, order):
            self.order, self.state, self.why = tuple(order), "armed", ""
            made.append(self)

        @property
        def waiting(self):
            return self.state in ("armed", "second")

        def abort(self, why):
            self.state, self.why = "aborted", why

        def result(self):
            return {
                "order": list(self.order),
                "verdict": "pass" if self.state == "done" else "no verdict",
            }

    q = MA.ProbeQueue([("mk", "stock"), ("stock", "mk")], Fake, after=2, gap=1)
    assert [q.begin(a) for a in (False, True, True)] == [False, False, False]
    assert q.begin(True) and len(made) == 1  # first step of probe 1
    made[0].state = "second"
    assert q.begin(True)  # its second step
    made[0].state = "done"
    q.after_step()
    assert q.begin(True) is False  # the gap
    assert q.begin(True) and len(made) == 2
    made[1].state = "second"
    assert q.begin(False, "prefill") is False  # second step declined
    assert made[1].state == "aborted" and q.finished
    assert [d["verdict"] for d in q.done] == ["pass", "no verdict"]
    s = MA.summarize(q.done)
    assert s["by_order"] == {
        "mk,stock": {"pass": 1, "fail": 0, "no verdict": 0},
        "stock,mk": {"pass": 0, "fail": 0, "no verdict": 1},
    }
    assert s["verdict"] == "no verdict"


# ---------------------------------------------------------------- the engine


def _engine(op, steps):
    eng = mk_engine.MkEngine.__new__(mk_engine.MkEngine)
    eng.rows, eng.ctx_cap, eng.op = [ROWS], 131072, op
    eng.ops = {ROWS: op}
    eng.enabled, eng.unbound, eng.log_every, eng.rank = True, None, 0, 0
    eng.counts, eng.decisions, eng.calls = {}, 0, {}
    eng.by_reqs, eng._step_reqs = {}, 0
    eng._pending = eng._force = None
    eng._probe_run, eng.probes = False, None
    eng.compare = mk_engine.Compare()
    eng.readback_left, eng.readbacks = 0, []
    eng.readback_at, eng._pending_reqs = set(), 0
    eng.steps = dict(steps)
    eng.scratch, eng.md_layer = [], "L0"
    eng.warm_shapes = {}
    eng.geometry = MT.TableGeometry.for_cap(
        ctx_cap=131072, num_pages=2904, page=256, dcp=4, interleave=4, member=1
    )
    return eng


def _dummy_md(S=48, W=128):
    """The runner's dummy step for a 32-row bucket: one row a request, every
    sequence one token long, block tables zero."""
    return types.SimpleNamespace(
        seq_lens=torch.ones(S, dtype=torch.int32),
        query_start_loc=torch.cat(
            [
                torch.arange(0, ROWS + 1, dtype=torch.int32),
                torch.full((S - ROWS,), ROWS, dtype=torch.int32),
            ]
        ),
        block_tables=torch.zeros(S * W, dtype=torch.int32),
    )


def _index_rows(md, g):
    tb = MT.fill_tables(md.seq_lens, md.query_start_loc, md.block_tables, ROWS, g)
    return MA.index_writer_rows(tb, ROWS)


def test_warm_metadata_meets_the_index_writer_contract(monkeypatch):
    """The runner's dummy step puts every request on page 0, the null block:
    the megakernel's tables drop those rows, so stock's index writer gets
    none of them, and in a step with only some requests on page 0 the rows
    left keep its rule on runs. Kept, the page-0 rows break that rule. The
    warm-up's metadata gives each request its own pages."""
    md = _dummy_md()
    g0 = MT.TableGeometry.for_cap(
        ctx_cap=131072, num_pages=2904, page=256, dcp=4, interleave=4, member=0
    )
    assert (_index_rows(md, g0) < 0).all()
    with monkeypatch.context() as mp:
        # The control: no page is the null block, so no row is dropped.
        mp.setattr(MT, "NULL_PAGE", -1)
        assert MA.sal_run_violations(_index_rows(md, g0).tolist(), 256)
    seq, qsl, bt = MA.warm_metadata(
        md.seq_lens, md.query_start_loc, md.block_tables, ROWS, 2904
    )
    assert seq.shape == md.seq_lens.shape and qsl.shape == md.query_start_loc.shape
    assert bt.shape == md.block_tables.shape and bt.dtype == md.block_tables.dtype
    R = ROWS // 4
    assert (qsl[1 : R + 1] - qsl[:R] == 4).all() and int(qsl[-1]) == ROWS
    first = bt.reshape(48, -1)[:R, 0] % 2904
    assert len(set(first.tolist())) == R and 0 not in first.tolist()
    warm = types.SimpleNamespace(seq_lens=seq, query_start_loc=qsl, block_tables=bt)
    for m in range(4):
        g = MT.TableGeometry.for_cap(
            ctx_cap=131072, num_pages=2904, page=256, dcp=4, interleave=4, member=m
        )
        rows = _index_rows(warm, g)
        assert not MA.sal_run_violations(rows.tolist(), 256)
        if m == 0:
            # Positions 0..3 are member 0's: one run of 4 a request.
            assert (rows >= 0).sum() == ROWS
    # The even requests on page 0, the odd ones on their own pages.
    half = bt.reshape(48, -1).clone()
    half[0:R:2] = 0
    mixed = types.SimpleNamespace(
        seq_lens=seq, query_start_loc=qsl, block_tables=half.reshape(-1)
    )
    per_req = _index_rows(mixed, g0).reshape(R, 4)
    assert (per_req[0::2] < 0).all() and (per_req[1::2] >= 0).all()
    assert not MA.sal_run_violations(per_req.reshape(-1).tolist(), 256)
    with monkeypatch.context() as mp:
        mp.setattr(MT, "NULL_PAGE", -1)
        assert MA.sal_run_violations(_index_rows(mixed, g0).tolist(), 256)


def test_sal_run_predicate_matches_the_writer():
    assert MA.sal_run_violations([0, 1, 2, 3, 256, 257], 256) == []
    assert MA.sal_run_violations([0, 1, 0], 256)  # a row twice
    assert MA.sal_run_violations([0, 1, 5, 6], 256)  # two runs in granule 0
    assert MA.sal_run_violations([0, 1, 300, 2], 256)  # granule 0 again
    assert MA.sal_run_violations([126, 127, 128, 129], 256) == []  # a run per granule


@pytest.mark.parametrize("reads_tables_only", [True, False])
def test_warm_up_step_takes_its_own_metadata(monkeypatch, reads_tables_only):
    """For an op that reads only its tables, the forced warm-up step sees the
    warm-up's metadata at its tables' layer; other layers and the context
    after it are the dummy run's. A stand-in op keeps the dummy's."""
    seen = {}
    md = _dummy_md()
    other = object()
    fc = types.SimpleNamespace(attn_metadata={"L0": md, "L1": other})

    def step(ids, pos, scratch):
        cur = fc.attn_metadata
        seen["md"], seen["L1"] = cur["L0"], cur["L1"]
        return ids

    op = types.SimpleNamespace(name="fake", reads_tables_only=reads_tables_only)
    eng = _engine(op, {ROWS: step})
    import vllm.forward_context as vfc

    monkeypatch.setattr(vfc, "get_forward_context", lambda: fc)

    class Runner:
        num_reqs_max_model_len, max_num_blocks_per_req = 48, 128

        def _dummy_run(self, rows, *a, **k):
            x = torch.zeros(rows, dtype=torch.int32)
            assert eng.try_forward(self, x, x, None, None) is not None

    import vllm_torchtpu.utils as vu

    monkeypatch.setattr(vu, "synchronize_tensors", lambda *a, **k: None)
    eng._dummy(Runner(), ROWS)
    assert eng.steps[ROWS] is step and fc.attn_metadata["L0"] is md
    assert seen["L1"] is other
    got = seen["md"]
    if reads_tables_only:
        assert got is not md
        assert int(got.query_start_loc[1]) == 4 and int(got.block_tables[0]) != 0
    else:
        assert got is md


def test_engine_routes_admitted_steps_through_the_probe(monkeypatch):
    """Armed probes take admitted steps only; the probe's step is the one
    the engine returns; a decline before a second step aborts the probe."""
    calls = []

    class Probe:
        def __init__(self, order):
            self.order, self.state = tuple(order), "armed"

        @property
        def waiting(self):
            return self.state in ("armed", "second")

        def step(self, run, seq, qsl, bt, rows):
            calls.append((self.state, rows))
            self.state = "second" if self.state == "armed" else "done"
            return run["mk"]() + 100

        def abort(self, why):
            self.state = "aborted"

        def result(self):
            return {"order": list(self.order), "verdict": self.state}

    eng = _engine(mk_engine.StandinOp(), {ROWS: lambda ids, pos, scratch: ids * 0 + 7})
    eng.probes = MA.ProbeQueue(
        [("mk", "stock"), ("stock", "mk")], Probe, after=1, gap=0
    )
    md = types.SimpleNamespace(
        query_start_loc=torch.zeros(9),
        seq_lens=torch.zeros(8),
        block_tables=torch.zeros(32),
    )
    eng.warm_shapes = {ROWS: ((ROWS,), (ROWS,), (9,), (8,), (32,))}
    import vllm.forward_context as vfc

    monkeypatch.setattr(
        vfc,
        "get_forward_context",
        lambda: types.SimpleNamespace(attn_metadata={"L0": md}),
    )
    ids = [f"r{i}" for i in range(8)]
    # (every block table entry block 7: no step writes block 0)
    table = torch.full((8, 128), 7, dtype=torch.int32)
    ib = types.SimpleNamespace(
        req_id_to_index={r: i for i, r in enumerate(ids)},
        num_computed_tokens_cpu=np.full(8, 900),
        num_prompt_tokens=np.full(8, 800),
        block_table=[types.SimpleNamespace(get_cpu_tensor=lambda: table)],
    )
    runner = types.SimpleNamespace(input_batch=ib, num_tokens_paddings=[16, 32])

    def sched(n_reqs, prefill=False):
        return types.SimpleNamespace(
            num_scheduled_tokens={r: 4 for r in ids[:n_reqs]},
            scheduled_spec_decode_tokens={}
            if prefill
            else {r: [-1, -1, -1] for r in ids[:n_reqs]},
            scheduled_cached_reqs=types.SimpleNamespace(
                req_ids=ids[:n_reqs], num_computed_tokens=[903] * n_reqs
            ),
            scheduled_new_reqs=[],
            scheduled_encoder_inputs={},
            total_num_scheduled_tokens=4 * n_reqs,
        )

    x = torch.ones(ROWS, dtype=torch.int32)
    outs = []
    for kind in ("mk", "mk", "mk", "mk", "prefill"):
        eng.begin_step(runner, sched(8, prefill=kind == "prefill"), 1)
        outs.append(eng.try_forward(runner, x, x, None, None))
    assert int(outs[0][0]) == 7  # the wait
    assert int(outs[1][0]) == 107 and int(outs[2][0]) == 107  # probe 1
    assert int(outs[3][0]) == 107 and outs[4] is None  # probe 2's first, then a decline
    assert [d["verdict"] for d in eng.probes.done] == ["done", "aborted"]
    assert eng.counts["mk_probe"] == 3 and eng.counts["mk"] == 1


def test_bench_driver_runs_the_probes_on_a_fake_engine():
    """mk_engine_bench.alternate end to end on a fake engine: armed on every
    rank, requests served until the probes finish, then aborted."""

    class Adapter:
        def __init__(self, rank):
            self.rank, self.enabled, self.steps, self.left = rank, False, 0, 1

        def set_enabled(self, on):
            self.enabled = on

        def alternate(self, orders, after, gap):
            self.left = len(orders)
            return {"armed": True}

        def alternate_status(self):
            return {"rank": self.rank, "finished": self.left == 0}

        def status(self):
            return {"rank": self.rank, "op": "cut"}

        def alternate_results(self):
            return [
                {"order": o.split(","), "verdict": "pass", "gates": {}}
                for o in ("mk,stock", "stock,mk")
            ]

    adapters = [Adapter(r) for r in range(2)]
    workers = [
        types.SimpleNamespace(model_runner=types.SimpleNamespace(_mk_engine=a))
        for a in adapters
    ]

    class Eng:
        def __init__(self):
            self.live, self.aborted = set(), []

        def get_tokenizer(self):
            return types.SimpleNamespace(encode=lambda s: list(range(len(s.split()))))

        def collective_rpc(self, fn, timeout=None, args=()):
            return [fn(w, *args) for w in workers]

        def add_request(self, rid, prompt, sp):
            self.live.add(rid)

        def step(self):
            for a in adapters:
                a.steps += 1
                if a.steps >= 10:
                    a.left = 0
            return []

        def abort_request(self, ids):
            self.aborted += list(ids)
            self.live -= set(ids)

        def has_unfinished_requests(self):
            return bool(self.live)

    class SP:
        def __init__(self, **kw):
            self.kw = kw

    eng = Eng()
    refused = MEB.alternate(eng, SP, reqs=4, pairs=1, words=20, require_op="program")
    assert refused["verdict"] == "no verdict" and "error" in refused
    assert not eng.live
    out = MEB.alternate(eng, SP, reqs=4, pairs=1, words=20, require_op="cut")
    assert out["verdict"] == "pass", out
    assert len(eng.aborted) == 4 and out["steps"] == 12
    assert all(not a.enabled for a in adapters)


@pytest.mark.skipif(
    not os.environ.get("MK_SR_ROOT")
    and not os.path.isdir(os.path.expanduser("~/workspace/serving-roofline-cmp-int")),
    reason="serving-roofline is not on this machine",
)
def test_cut_model_matches_serving_roofline_refs():
    """The host model's cut-step writes are serving-roofline's own: the
    lane's scatter reference (sc_mlagather.scattered_ref) and NewLatent's
    word packing (qsa_newkv.latent_words, rope_words), on the tables
    mk_tables lays."""
    import sys

    root = os.environ.get("MK_SR_ROOT") or os.path.expanduser(
        "~/workspace/serving-roofline-cmp-int"
    )
    if root not in sys.path:
        sys.path.insert(0, root)
    import jax.numpy as jnp
    from bottomup.templates import qsa_newkv as N
    from bottomup.templates import sc_mlagather as G

    kv = H.HostKV()
    seq, qsl, bt = kv.metadata(CTX1, QLEN)
    rec = kv.records(CTX1, QLEN, _tokens(21, CTX1))
    b = rec["nope"].astype(np.int32)
    np.testing.assert_array_equal(
        np.asarray(N.latent_words(b)).astype(np.uint32), H.latent_words(rec["nope"])
    )
    rb = np.zeros((rec["rope"].shape[0], 128), np.int32)
    rb[:, :64] = rec["rope"]
    np.testing.assert_array_equal(
        np.asarray(N.rope_words(jnp.asarray(rb)))[:, :16].astype(np.uint32),
        H.rope_words(rec["rope"]),
    )
    before = {
        m: {k: H._np32(kv.pools[m][0][k]).copy() for k in ("nope", "rope")}
        for m in range(4)
    }
    kv.cut_write(rec, seq, qsl, bt, ROWS)
    for m, mem in enumerate(kv.members):
        tb = MT.fill_tables(seq, qsl, bt, ROWS, mem.geometry)
        n = int(tb["nln"][0])
        tok = tb["nltok"][:n].numpy()
        stl = np.zeros((ROWS, 128), np.uint32)
        st_r = np.zeros((ROWS, 128), np.uint32)
        stl[:n] = H.latent_words(rec["nope"][tok])
        st_r[:n, :16] = H.rope_words(rec["rope"][tok])
        nope, rope = G.scattered_ref(
            before[m]["nope"],
            before[m]["rope"],
            stl,
            st_r,
            tb["nlrow"].numpy(),
            0,
            ROWS,
        )
        np.testing.assert_array_equal(
            nope.reshape(-1), H._np32(kv.pools[m][0]["nope"]).reshape(-1)
        )
        np.testing.assert_array_equal(
            rope.reshape(-1), H._np32(kv.pools[m][0]["rope"]).reshape(-1)
        )


def _sal_interpret(cache, src, dst):
    """Stock's seq-along-lane index writer kernel (kv_cache_append.scatter_rows'
    pallas_call) in Pallas' TPU interpret mode, which scatter_rows itself
    replaces by the reference off TPU."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import kv_cache_append as KA

    page = KA.cache_page_size(cache, H.SAL)
    wave = min(src.shape[0], KA._MAX_WAVE)
    k_in, kernel, scratch = KA._sal_launch(
        cache, src, page_size=page, wave=wave, short_run_fast_path=True
    )
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(cache.shape, cache.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[
                pl.BlockSpec(
                    k_in.shape, lambda *_: (0,) * k_in.ndim, memory_space=pltpu.VMEM
                ),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=scratch,
            grid=(1,),
        ),
        input_output_aliases={2: 0},
        interpret=pltpu.InterpretParams(),
    )(jnp.asarray(dst, jnp.int32), k_in, cache)


def test_stock_index_writer_kernel_on_the_warm_up_rows():
    """The rows the warm-up step hands stock's index writer (member 0 holds
    positions 0..3 of every request), through the writer's own kernel in
    interpret mode: the reference's result."""
    import jax.numpy as jnp

    from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import kv_cache_append as KA

    P = 40
    md = _dummy_md()
    seq, qsl, bt = MA.warm_metadata(
        md.seq_lens, md.query_start_loc, md.block_tables, ROWS, P
    )
    g = MT.TableGeometry.for_cap(
        ctx_cap=131072, num_pages=P, page=256, dcp=4, interleave=4, member=0
    )
    dst = _index_rows(
        types.SimpleNamespace(seq_lens=seq, query_start_loc=qsl, block_tables=bt), g
    )
    assert (dst >= 0).sum() == ROWS
    rng = np.random.default_rng(3)
    cache = jnp.asarray(rng.integers(0, 256, (P, 33, 4, 256), dtype=np.uint8))
    src = jnp.asarray(rng.integers(0, 256, (ROWS, H.IDX_B), dtype=np.uint8))
    got = _sal_interpret(cache, src, dst)
    want = KA.scatter_rows_reference(cache, src, jnp.asarray(dst, jnp.int32), H.SAL)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
