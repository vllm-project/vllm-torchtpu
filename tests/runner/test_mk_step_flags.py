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
"""Decode megakernel adapter: the cut step's flags.

The cut step returns each rank's union counts rows (int32 [rows, 8]: requests,
live tiles, the flag; ruling 120.2), and the own-token patch writes one flag a
patching kind into its operand (design 23.4). After each step the engine
gathers every rank's rows of both in one all-gather, checks them once the
step's sampled-token copy has landed, and stops on a raised row. The bind
refuses a gathered read whose tile cap is not the bound (ruling 120.1). CPU
only, with fakes for the build and the TP all-gather.
"""

import types

import numpy as np
import pytest
import torch

from vllm_torchtpu.runner import mk_engine
from vllm_torchtpu.runner import mk_tables as MT
from vllm_torchtpu.runner.tpu_runner_async_output import AsyncTPUCopyState

# A rank's rows as the 128-row build labels them: (call, records block).
LABELS = [
    (0, "mla_t1_rec"),
    (1, "mla_t1~t1_rec"),
    (2, "mla_t1~t1_rec"),
    (3, "mla_t3_rec"),
]
CAPS = {"t1": 288, "t1~t1": 288, "t3": 288}
RANKS, MEMBERS = 16, 4
# The patching kinds' own-token flags and the model layer of each ordinal.
OWN = ["nl_t1_nlgflag", "nl_t1~t1_nlgflag"]
OWN_LAYERS = {"nl_t1_nlgflag": [3], "nl_t1~t1_nlgflag": [4, 5, 7, 8]}


def rows(tiles=97, nreq=32):
    """Every rank's rows, none raised: [16 x 4, 8]."""
    a = np.zeros((RANKS * len(LABELS), 8), np.int32)
    a[:, MT.FLAG_NREQ] = nreq
    a[:, MT.FLAG_TILES] = tiles
    return a


def at(rank, row):
    return rank * len(LABELS) + row


def test_bound_is_288_at_128_rows_and_144_at_64():
    assert MT.union_tiles_bound(32, 4, 2048, 131072, 4) == 288
    assert MT.union_tiles_bound(16, 4, 2048, 131072, 4) == 144
    # A context under the rows' picks bounds them.
    assert MT.union_tiles_bound(32, 4, 2048, 4096, 4) == 32 * 5
    assert MT.union_kind("mla_t1~t1_rec") == "t1~t1"
    with pytest.raises(ValueError):
        MT.union_kind("dsai_t1_cpool")


def test_raised_flag_stops_naming_kind_call_member_tiles_and_cap():
    u = MT.UnionFlags(LABELS, CAPS, MEMBERS, RANKS)
    a = rows()
    # rank 5 (member 1): call 2's records skipped a request at 301 tiles
    a[at(5, 2), MT.FLAG_TILES] = 301
    a[at(5, 2), MT.FLAG_RAISED] = 1
    with pytest.raises(MT.UnionOverflow) as e:
        u.check(a, "b128 step")
    msg = str(e.value)
    assert "b128 step, 1 rows raised" in msg
    assert (
        "kind t1~t1 call 2 (mla_t1~t1_rec), rank 5 member 1: 32 requests, "
        "301 live tiles, cap 288, flag 1"
    ) in msg
    assert u.steps == 0
    # Live tiles over the cap with the flag word nought: raised as well (the
    # core's own overflow test).
    b = rows()
    b[at(14, 0), MT.FLAG_TILES] = 289
    with pytest.raises(MT.UnionOverflow, match=r"rank 14 member 2: .* 289 live tiles"):
        u.check(b)
    # Many raised rows: the first eight named, the rest counted.
    c = rows()
    c[:, MT.FLAG_RAISED] = 1
    with pytest.raises(MT.UnionOverflow, match=r"64 rows raised.*; 56 more$"):
        u.check(c)


def test_no_flag_folds_tiles_and_logs_a_line_a_window():
    now = [0.0]
    u = MT.UnionFlags(LABELS, CAPS, MEMBERS, RANKS, window_s=60.0, clock=lambda: now[0])
    a = rows()
    a[at(0, 1), MT.FLAG_TILES] = 145  # member 0, t1~t1
    a[at(9, 2), MT.FLAG_TILES] = 131  # member 1, t1~t1
    a[at(3, 3), MT.FLAG_TILES] = 150  # member 3, t3
    # (the window starts at its first check, not at the bind)
    now[0] = 500.0
    assert u.check(a) is None
    now[0] = 561.0
    line = u.check(rows(tiles=98))
    assert line is not None
    assert "over 61 s, 2 steps" in line
    assert "t1 98,98,98,98 of 288" in line
    assert "t1~t1 145,131,98,98 of 288" in line
    assert "t3 98,98,98,150 of 288" in line
    assert "least margin 138 (t3, member 3)" in line
    # The next window starts empty; the engine's life keeps the max.
    now[0] = 570.0
    assert u.check(rows(tiles=5)) is None
    now[0] = 622.0
    assert u.check(rows(tiles=5)) is None
    now[0] = 631.0
    line = u.check(rows(tiles=5))
    assert "over 61 s, 3 steps" in line and "t1~t1 5,5,5,5 of 288" in line
    st = u.status()
    assert st["steps"] == 5 and st["max_tiles"]["t1~t1"] == [145, 131, 98, 98]
    assert st["caps"] == CAPS and st["rows"] == 4


def test_rows_of_a_kind_without_a_cap_are_refused():
    with pytest.raises(ValueError, match=r"no tile cap: \['t3'\]"):
        MT.UnionFlags(LABELS, {"t1": 288, "t1~t1": 288}, MEMBERS, RANKS)
    u = MT.UnionFlags(LABELS, CAPS, MEMBERS, RANKS)
    with pytest.raises(ValueError, match="not \\[16 x 4"):
        u.check(np.zeros((4, 8), np.int32))


# ---------------------------------------------------------------- engine


class FakeEvent:
    def __init__(self):
        self.syncs = 0

    def synchronize(self):
        self.syncs += 1

    def query(self):
        return True


def copy_state():
    return AsyncTPUCopyState(
        chunks_cpu=[torch.zeros(4, dtype=torch.int32)],
        chunk_real_lens=[4],
        copy_ready_event=FakeEvent(),
    )


def own_words():
    """Every rank's own-token flag words, none raised: [16 x 2, 4]."""
    return np.zeros((RANKS * len(OWN), MT.OWN_WORDS), np.int32)


def flag_op(rank=0, union=True, own=True):
    """A CutOp holding the readers and operands take_flags reads: the union's
    output of the last call and the own-token flags' operands."""
    from vllm_torchtpu.runner.mk_program import CutOp

    op = CutOp.__new__(CutOp)
    op.rank = rank
    op.union = MT.UnionFlags(LABELS, CAPS, MEMBERS, RANKS) if union else None
    o = MT.OwnFlags(OWN, OWN_LAYERS, MEMBERS, RANKS) if own else None
    op.flags = MT.StepFlags(op.union, o, 8)
    op.args = [torch.zeros((8, 128), dtype=torch.int32) for _ in OWN]
    op.own_pos = (0, 1) if own else ()
    op.flags_dev = None
    return op


def combined(union_g, own_g, union=True, own=True):
    """Every rank's step rows as take_flags lays them: its union rows, then its
    own-token flags padded to 8 words."""
    parts = []
    if union:
        parts.append(union_g.reshape(RANKS, len(LABELS), 8))
    if own:
        w = np.zeros((RANKS, len(OWN), 8), np.int32)
        w[:, :, : MT.OWN_WORDS] = own_g.reshape(RANKS, len(OWN), MT.OWN_WORDS)
        parts.append(w)
    return np.concatenate(parts, axis=1).reshape(-1, 8)


def engine(monkeypatch, union_g, own_g, op=None, union=True, own=True):
    """An engine with one 128-row bucket whose step writes this rank's union
    rows (the op's output) and own-token flags (the operands, in place); the
    TP all-gather checks this rank's rows and returns every rank's."""
    import vllm.distributed as vd

    op = op or flag_op(union=union, own=own)
    eng = mk_engine.MkEngine.__new__(mk_engine.MkEngine)
    eng.op, eng.ops, eng.rank = op, {128: op}, 0
    eng.readback_left, eng.readback_at = 0, set()
    eng._pending_reqs, eng.scratch = 32, []
    eng.flag_check, eng._flag_reads = True, []
    nu, no, p = len(LABELS), len(OWN), op.rank

    def step(ids, pos, scratch):
        if union:
            op.flags_dev = torch.from_numpy(union_g[p * nu : (p + 1) * nu].copy())
        if own:
            for k, i in enumerate(op.own_pos):
                op.args[i][0, : MT.OWN_WORDS] = torch.from_numpy(own_g[p * no + k])
        return ids * 2

    eng.steps = {128: step}
    gathered = []

    def all_gather(x, dim=0):
        g = combined(union_g, own_g, union, own)
        n = g.shape[0] // RANKS
        assert dim == 0 and np.array_equal(x.numpy(), g[p * n : (p + 1) * n])
        gathered.append(x)
        return torch.from_numpy(g)

    monkeypatch.setattr(vd, "tensor_model_parallel_all_gather", all_gather)
    return eng, gathered


def test_engine_stops_at_the_steps_host_read_on_another_ranks_flag(monkeypatch):
    """A union flag raised on member 1's ranks alone: rank 0 reads it through
    the gather and its step's host read raises; the step's output is
    untouched and nothing is read before the copy's wait."""
    g = rows()
    for r in (1, 5, 9, 13):
        g[at(r, 3), MT.FLAG_RAISED] = 1
        g[at(r, 3), MT.FLAG_TILES] = 288
        g[at(r, 3), MT.FLAG_NREQ] = 30
    eng, gathered = engine(monkeypatch, g, own_words())
    x = torch.ones(128, dtype=torch.int32)
    out = eng._mk_step(None, 128, x, x, None)
    assert torch.equal(out, x * 2) and len(gathered) == 1
    assert len(eng._flag_reads) == 1
    cs = copy_state()
    eng.attach_host_read(cs)
    assert eng._flag_reads == [] and len(cs.before_release) == 1
    assert not cs.after_wait
    # The step thread's wait on the copy (the next step's) leaves the check to
    # the release.
    cs.wait()
    with pytest.raises(MT.UnionOverflow) as e:
        cs.release()
    msg = str(e.value)
    assert "b128 step, 4 rows raised" in msg
    assert "kind t3 call 3 (mla_t3_rec), rank 1 member 1: 30 requests, 288 live" in msg
    assert "rank 13 member 1" in msg and "own-token" not in msg
    # The check ran once; a second release does not repeat it.
    cs.release()
    assert cs.copy_ready_event.syncs == 1


def test_flags_checked_in_the_first_wait_with_the_release_switch_off(monkeypatch):
    """TPU_MK_CUT_FLAGS_AT_RELEASE=0: the check runs in the copy's first wait,
    whichever thread makes it, and only once."""
    monkeypatch.setenv("TPU_MK_CUT_FLAGS_AT_RELEASE", "0")
    # Once an earlier test has run envs.enable_envs_cache(), the switches are
    # read from a cache that the env var no longer reaches; a module dict entry
    # wins over both and is removed again at teardown.
    monkeypatch.setitem(vars(mk_engine.envs), "TPU_MK_CUT_FLAGS_AT_RELEASE", False)
    g = rows()
    g[at(5, 2), MT.FLAG_RAISED] = 1
    eng, _ = engine(monkeypatch, g, own_words())
    x = torch.ones(128, dtype=torch.int32)
    eng._mk_step(None, 128, x, x, None)
    cs = copy_state()
    eng.attach_host_read(cs)
    assert len(cs.after_wait) == 1 and not cs.before_release
    with pytest.raises(MT.UnionOverflow, match="rank 5 member 1"):
        cs.wait()
    cs.release()
    assert cs.copy_ready_event.syncs == 1


def test_take_flags_reads_own_operands_through_views():
    """take_flags lays the union rows and each own-token operand's first row,
    8 words of it, in one concatenation; an operand narrower than the flag
    width (or not int32) takes the padded copy of its first OWN_WORDS."""
    op = flag_op(rank=2)
    op.flags_dev = torch.arange(len(LABELS) * 8, dtype=torch.int32).reshape(-1, 8)
    op.args[1][0, :10] = torch.arange(1, 11, dtype=torch.int32)
    got = op.take_flags()
    assert tuple(got.shape) == (len(LABELS) + len(OWN), 8)
    assert len(op.own_views) == 2
    assert got[len(LABELS) + 1].tolist() == list(range(1, 9))
    # (a view: a later write to the operand is read at the next take)
    op.args[0][0, 0] = 7
    op.flags_dev = torch.zeros((len(LABELS), 8), dtype=torch.int32)
    assert op.take_flags()[len(LABELS), 0].item() == 7
    narrow = flag_op(rank=2)
    narrow.args = [torch.ones((8, 4), dtype=torch.int32) for _ in OWN]
    narrow.flags_dev = torch.zeros((len(LABELS), 8), dtype=torch.int32)
    got = narrow.take_flags()
    assert narrow.own_views == []
    assert got[len(LABELS)].tolist() == [1, 1, 1, 1, 0, 0, 0, 0]


def test_vectorized_check_matches_the_scatter_fold():
    """The step check's fold (max by kind and member over a reshape) equals
    np.maximum.at over every rank's rows, window summary included."""
    rng = np.random.default_rng(3)
    u = MT.UnionFlags(LABELS, CAPS, MEMBERS, RANKS)
    st = MT.StepFlags(u, MT.OwnFlags(OWN, OWN_LAYERS, MEMBERS, RANKS), 8)
    ref = np.zeros_like(u.max_tiles)
    for _ in range(5):
        g = rows()
        cap = np.array([CAPS[MT.union_kind(w)] for _c, w in LABELS])
        tiles = rng.integers(0, cap + 1, size=(RANKS, len(LABELS)))
        g.reshape(RANKS, len(LABELS), 8)[:, :, MT.FLAG_TILES] = tiles
        assert st.check(combined(g, own_words())) is None
        np.maximum.at(
            ref, (u._kind_ix[None, :], (np.arange(RANKS) % MEMBERS)[:, None]), tiles
        )
    assert np.array_equal(u.max_tiles, ref) and u.steps == 5


def test_own_flag_on_a_non_output_rank_stops_every_rank(monkeypatch):
    """An own-token flag raised on rank 9 alone (member 1) reaches rank 0 in the
    same all-gather as the union rows: its step's host read raises, naming the
    kind, the layer, the rank and the request. No blocking read in the step."""
    w = own_words()
    w[9 * len(OWN) + 1] = [1, 2, 17, 2]  # t1~t1, ordinal 2 = layer 7
    eng, gathered = engine(monkeypatch, rows(), w)
    x = torch.ones(128, dtype=torch.int32)
    assert torch.equal(eng._mk_step(None, 128, x, x, None), x * 2)
    assert len(gathered) == 1 and tuple(gathered[0].shape) == (6, 8)
    cs = copy_state()
    eng.attach_host_read(cs)
    with pytest.raises(MT.OwnFlagRaised) as e:
        cs.release()
    msg = str(e.value)
    assert "own-token patch" in msg and "b128 step, 1 flags raised" in msg
    assert (
        "kind t1~t1 layer 7 (ordinal 2, nl_t1~t1_nlgflag), rank 9 member 1: "
        "request 17, 2 groups missed"
    ) in msg
    assert "union" not in msg.split("|")[0][:60]
    # A union row and an own flag raised on one step: both named.
    g = rows()
    g[at(14, 0), MT.FLAG_RAISED] = 1
    eng, _ = engine(monkeypatch, g, w)
    eng._mk_step(None, 128, x, x, None)
    cs = copy_state()
    eng.attach_host_read(cs)
    with pytest.raises(MT.UnionOverflow, match=r"rank 14 member 2.* \| .*rank 9"):
        cs.release()


def test_engine_without_flags_changes_nothing(monkeypatch):
    eng, gathered = engine(monkeypatch, rows(), own_words())
    x = torch.ones(128, dtype=torch.int32)
    for _ in range(3):
        out = eng._mk_step(None, 128, x, x, None)
        assert torch.equal(out, x * 2)
    cs = copy_state()
    eng.attach_host_read(cs)
    cs.release()
    assert cs.completed and cs.sampled_token_ids_cpu.tolist() == [0, 0, 0, 0]
    assert eng.op.union.steps == 3 and len(gathered) == 3
    assert eng.op.union.status()["max_tiles"]["t1"] == [97] * 4


@pytest.mark.parametrize("union, own", [(False, True), (True, False)])
def test_either_reader_alone(monkeypatch, union, own):
    """An export without the union's output reads the own-token flags alone;
    with TPU_MK_CUT_OWN_FLAGS off the union's rows alone."""
    w, g = own_words(), rows()
    if own:
        w[3 * len(OWN)] = [1, 1, 4, 0]
    else:
        g[at(3, 1), MT.FLAG_RAISED] = 1
    eng, gathered = engine(monkeypatch, g, w, union=union, own=own)
    x = torch.ones(128, dtype=torch.int32)
    eng._mk_step(None, 128, x, x, None)
    n = (len(LABELS) if union else 0) + (len(OWN) if own else 0)
    assert tuple(gathered[0].shape) == (n, 8)
    cs = copy_state()
    eng.attach_host_read(cs)
    with pytest.raises(MT.OwnFlagRaised if own else MT.UnionOverflow, match="rank 3"):
        cs.release()


def test_flags_with_no_host_read_are_read_at_the_next_step(monkeypatch):
    """A step whose flags no sampled-token copy took: the next begin_step
    synchronizes and checks them."""
    import vllm_torchtpu.utils as U

    g, w = rows(), own_words()
    eng, _ = engine(monkeypatch, g, w)
    synced = []
    monkeypatch.setattr(U, "synchronize_tensors", lambda *a, **k: synced.append(a))
    x = torch.ones(128, dtype=torch.int32)
    eng._mk_step(None, 128, x, x, None)
    # (without a copy state the reads are checked at once, after a sync)
    eng.attach_host_read(None)
    assert synced and eng._flag_reads == [] and eng.op.union.steps == 1
    w[2 * len(OWN)] = [1, 1, 0, 0]
    eng._mk_step(None, 128, x, x, None)
    with pytest.raises(MT.OwnFlagRaised, match="rank 2 member 2"):
        eng.begin_step(None, None, 1)


def test_warm_up_flags_are_logged_not_raised_and_own_flags_cleared():
    """A warm-up step runs the dummy run's tokens: its raised rows are kept in
    `warm` and logged, the bind goes on, and the own-token flags (which the
    patch never clears) are zeroed so a served step reads its own."""
    op = flag_op(rank=6)
    eng = mk_engine.MkEngine.__new__(mk_engine.MkEngine)
    eng.ops, eng.warm, eng.rank = {128: op}, {}, 6
    a = np.zeros((len(LABELS), 8), np.int32)
    a[1, MT.FLAG_RAISED] = 1
    op.flags_dev = torch.from_numpy(a)
    op.args[1][0, :4] = torch.tensor([1, 1, 9, 1], dtype=torch.int32)
    eng._flags_warm(128)
    assert eng.warm["b128_flags_raised"] == 2 and op.flags_dev is None
    assert all(int(t.abs().sum()) == 0 for t in op.args)
    own = np.zeros((len(OWN), 8), np.int32)
    own[1, :4] = [1, 1, 9, 1]
    assert op.flags.faults(np.concatenate([a, own]), rank=6) == [
        "kind t1~t1 call 1 (mla_t1~t1_rec), rank 6 member 2: 0 requests, "
        "0 live tiles, cap 288, flag 1",
        "kind t1~t1 layer 5 (ordinal 1, nl_t1~t1_nlgflag), rank 6 member 2: "
        "request 9, 1 groups missed",
    ]


def test_each_bucket_takes_its_own_ops_flags(monkeypatch):
    """A step is admitted at the bucket the runner padded it to, and the flags
    of that bucket's op are taken."""
    import vllm.distributed as vd

    seen = []

    class Op:
        name, pads_rows, reads_tables_only = "cut", False, True
        flags = "reader"

        def __init__(self, r):
            self.r = r

        def take_flags(self):
            seen.append(self.r)
            return torch.zeros((6, 8), dtype=torch.int32)

    monkeypatch.setattr(vd, "tensor_model_parallel_all_gather", lambda x, dim=0: x)
    eng = mk_engine.MkEngine.__new__(mk_engine.MkEngine)
    eng.ops = {64: Op(64), 128: Op(128)}
    eng.readback_left, eng.scratch, eng.readback_at = 0, [], set()
    eng.flag_check, eng._flag_reads, eng._pending_reqs = True, [], 16
    eng.steps = {r: (lambda r: lambda ids, pos, s: ids * 0 + r)(r) for r in (64, 128)}
    out = eng._mk_step(None, 64, torch.ones(64), torch.ones(64), None)
    assert int(out[0]) == 64 and seen == [64] and eng._flag_reads[0][0] == 64


def test_ops_without_flags_are_not_read():
    """The stand-in and the composed program have no flags: the engine reads
    none (flag_check stays False)."""
    assert mk_engine.StandinOp.flags is None
    from vllm_torchtpu.runner.mk_program import CutOp, ProgramOp

    assert ProgramOp.flags is None and CutOp.flags is None
    with pytest.raises(ValueError, match="neither"):
        MT.StepFlags(None, None)


# ---------------------------------------------------------------- bind


def fake_build(caps, outs, flag_rows=LABELS, req_cap=32, kinds=None):
    """A CutServe and decode_mla as _union_bind reads them."""
    kinds = kinds or list(caps)
    cfgs = {
        c: types.SimpleNamespace(req_cap=req_cap, T=4, tiles_cap=cap)
        for c, cap in caps.items()
    }
    dm = types.SimpleNamespace(
        is_mla=lambda db, c: c in cfgs,
        read_form=lambda db, c: "gathered",
        cfg_of=lambda db, c: cfgs[c],
    )
    sv = types.SimpleNamespace(
        db=object(), kinds=kinds + ["dense"], outs=list(outs), flag_rows=flag_rows
    )
    return sv, dm


def cut_op(rank=5):
    from vllm_torchtpu.runner.mk_program import CutOp

    op = CutOp.__new__(CutOp)
    op.info, op.rank, op.config_path = {}, rank, "/m/engine-config-r128.json"
    op.spec = {"rows": 128, "T": 4, "ctx_cap": 131072, "world": 4, "member": rank % 4}
    return op


BACKBONE = types.SimpleNamespace(config=types.SimpleNamespace(index_topk=2048))
OUTS = ["res.normed", "res", MT.UNION_FLAGS]


def bind(monkeypatch, op, sv, dm):
    import importlib

    real = importlib.import_module

    def imp(name, *a):
        return dm if name == "bottomup.compose.decode_mla" else real(name, *a)

    monkeypatch.setattr(importlib, "import_module", imp)
    op._union_bind(sv, BACKBONE)


def test_bind_reads_the_flags_output_and_its_aval(monkeypatch):
    op = cut_op()
    sv, dm = fake_build(CAPS, OUTS)
    bind(monkeypatch, op, sv, dm)
    assert op.union is not None and op.union.labels == LABELS
    assert op.info["union_caps"] == CAPS and op.info["union_flags"] == 4
    av = types.SimpleNamespace
    stored = av(
        out_avals=[
            av(shape=(2048, 6144), dtype="bfloat16"),
            av(shape=(2048, 6144), dtype="bfloat16"),
            av(shape=(64, 8), dtype="int32"),
        ]
    )
    assert op._union_output(sv, stored) == 2
    stored.out_avals[2] = av(shape=(672, 8), dtype="int32")
    with pytest.raises(ValueError, match=r"\[672, 8\] int32, not int32 \[64"):
        op._union_output(sv, stored)


def test_an_export_without_the_flags_output_binds_where_no_union_runs(monkeypatch):
    """A step whose fill spec lays no S1b operands runs no union call: it
    binds without the flags output and has no union reader."""
    op = cut_op()
    sv, dm = fake_build(CAPS, ["res.normed", "res"], flag_rows=None)
    bind(monkeypatch, op, sv, dm)
    assert op.union is None and op.info["union_flags"] is None
    assert op._union_output(sv, types.SimpleNamespace(out_avals=[])) is None


S1B = {
    c: {"pt": f"mla_{c}_s1bpt", "own": f"mla_{c}_s1bown", "nreq": f"mla_{c}_s1bnreq"}
    for c in CAPS
}


def test_a_union_step_without_the_flags_output_never_binds(monkeypatch):
    """A key built without the flag rows whose step runs the union (S1b
    operands in its fill spec) is refused at bind, naming the kinds and the
    missing output, so no skipped request serves unseen; with the rows it
    binds."""
    op = cut_op()
    op.spec["s1b"] = dict(S1B)
    sv, dm = fake_build(CAPS, ["res.normed", "res"], flag_rows=None)
    with pytest.raises(
        ValueError,
        match=r"union for kinds \['t1', 't1~t1', 't3'\] but returns no "
        + MT.UNION_FLAGS,
    ):
        bind(monkeypatch, op, sv, dm)
    op = cut_op()
    op.spec["s1b"] = dict(S1B)
    sv, dm = fake_build(CAPS, OUTS)
    bind(monkeypatch, op, sv, dm)
    assert op.union is not None and op.info["union_flags"] == len(LABELS)


@pytest.mark.parametrize("req_cap, cap", [(32, 103), (32, 1055), (16, 288)])
def test_a_cap_other_than_a_bound_never_binds(monkeypatch, req_cap, cap):
    """A cap sized from a step (103 at 128 rows), one under the exact worst
    case, or the 128-row cap on a 64-row build: refused at bind, with the kind
    and both bounds."""
    op = cut_op()
    sv, dm = fake_build({"t1": cap, "t1~t1": cap, "t3": cap}, OUTS, req_cap=req_cap)
    split, exact = (288, 1056) if req_cap == 32 else (144, 528)
    with pytest.raises(
        ValueError,
        match=rf"t1: {cap}, the bound {split} at an even split or {exact} exact",
    ):
        bind(monkeypatch, op, sv, dm)
    # 64 rows at its even split's bound binds.
    op = cut_op()
    sv, dm = fake_build({"t1": 144, "t1~t1": 144, "t3": 144}, OUTS, req_cap=16)
    bind(monkeypatch, op, sv, dm)
    assert op.info["union_caps"]["t3"] == 144
    assert op.info["union_bounds"] == {"t1": "split", "t1~t1": "split", "t3": "split"}


def test_the_exact_worst_case_binds(monkeypatch):
    """The exact bound (every request's picks on one member, plan
    gather_bound true) binds: 1,056 at 128 rows over 4 members, and 132 at the
    FP4 16-row key's 4 requests over 8 members of a 1M context, where the even
    split's 20 skipped a request on a served step."""
    op = cut_op()
    sv, dm = fake_build({"t1": 1056, "t1~t1": 1056, "t3": 1056}, OUTS)
    bind(monkeypatch, op, sv, dm)
    assert op.info["union_bounds"] == {"t1": "exact", "t1~t1": "exact", "t3": "exact"}
    assert MT.union_tiles_exact(4, 4, 2048, 1048576, 8) == 132
    assert MT.union_tiles_bound(4, 4, 2048, 1048576, 8) == 20
    # A context under a member's share of the picks bounds them.
    assert MT.union_tiles_exact(4, 4, 2048, 4096, 8) == 4 * 3


def flags_bind(monkeypatch, op, own_env=True, names=OWN):
    from vllm_torchtpu import mk_envs as envs

    monkeypatch.setattr(envs, "TPU_MK_CUT_OWN_FLAGS", own_env)
    op.own_rb = {"flags": list(names), "flag_layers": OWN_LAYERS, "slots": []}
    op.roles = [(n, "scratch", None, None, None) for n in ["x", *names]]
    op._flags_bind()


def test_step_flags_bind_from_the_union_and_the_own_flags(monkeypatch):
    """The reader carries the union's rows where the step returns them and the
    own-token flags where TPU_MK_CUT_OWN_FLAGS asks, their operand positions
    taken from the roles; with neither there is none."""
    op = cut_op()
    sv, dm = fake_build(CAPS, OUTS)
    bind(monkeypatch, op, sv, dm)
    flags_bind(monkeypatch, op)
    assert (op.flags.n_union, op.flags.n_own, op.flags.rows) == (4, 2, 6)
    assert op.own_pos == (1, 2) and op.info["step_flags"] == {"union": 4, "own": 2}
    op = cut_op()
    sv, dm = fake_build(CAPS, ["res.normed", "res"], flag_rows=None)
    bind(monkeypatch, op, sv, dm)
    flags_bind(monkeypatch, op)
    assert op.flags.union is None and op.flags.rows == 2
    op = cut_op()
    bind(monkeypatch, op, sv, dm)
    flags_bind(monkeypatch, op, own_env=False)
    assert op.flags is None and op.info["step_flags"] is None


def test_member_is_rank_mod_the_group(monkeypatch):
    op = cut_op(rank=5)
    op.spec["member"] = 0
    sv, dm = fake_build(CAPS, OUTS)
    bind(monkeypatch, op, sv, dm)
    with pytest.raises(ValueError, match="rank % 4"):
        flags_bind(monkeypatch, op)


# ---------------------------------------------------------------- guards

# The MLA cores' overflow flags: one "mla_<kind>_flag" operand an MLA kind
# (8 x 128 int32 a rank, every word the core's 0 or 1), read after the call
# and taken after the digest rows; the model layers of each kind.
CORE = ["mla_t1_flag", "mla_t1~t1_flag", "mla_t3_flag"]
CORE_KIND_LAYERS = {"t1": [3], "t1~t1": [4, 5, 7, 8], "t3": [6, 9]}
CORE_LAYERS = {f"mla_{c}_flag": ls for c, ls in CORE_KIND_LAYERS.items()}

# The DSA index guards (ruling 279): one row an indexer kind's
# "dsai_<kind>_guard" operand after the own-token rows, its words at the
# builder's places (CutServe.guard_readback "words").
GUARDS = ["dsai_t1_guard", "dsai_t3_guard"]
GUARD_LAYERS = {"dsai_t1_guard": [3], "dsai_t3_guard": [6, 9]}
GUARD_RB = {
    "flags": GUARDS,
    "flag_layers": GUARD_LAYERS,
    "words": {w: i for i, w in enumerate(MT.GUARD_WORDS)},
}
PAGE = 256
# The per-lane DSA form's counters (ruling 316 P6): one row a per-lane kind's
# "dsam_<kind>_lcnt" operand after the guard rows, the rows that took the
# second round at word "round2" (CutServe.counter_readback); and a digest
# key's selection digests after them, their rows a rank (d159's 8 and 24).
LANE = ["dsam_t1_lcnt", "dsam_t3_lcnt"]
LANE_WORDS = {"round2": 0}
DIGESTS = [("dsar_t1_sdig", 8), ("dsar_t3_sdig", 24)]


def guard_words(seq_lens, pages, kind=1, ordinal=1):
    """Every rank's guard rows as the index writes them, from a stand-in of
    its check: a request whose context is past the places its table's pages
    hold is past its tiles; the row counts those requests and keeps the first
    one's slot, index row, extent, bound and context. [16 x 2, 8]."""
    w = np.zeros((RANKS, len(GUARDS), 8), np.int32)
    bound = np.asarray(pages) * PAGE
    over = np.nonzero(np.asarray(seq_lens) > bound)[0]
    if len(over):
        q = int(over[0])
        w[:, kind, :7] = [
            len(over),
            q,
            4 * q,
            ordinal,
            seq_lens[q],
            bound[q],
            seq_lens[q],
        ]
    return w.reshape(-1, 8)


def all_rows(union_g, own_g, guard_g):
    """Every rank's step rows as the flags output holds them under
    own_flags_out: union rows, own-token rows padded to 8 words, guard rows."""
    w = np.zeros((RANKS, len(OWN), 8), np.int32)
    w[:, :, : MT.OWN_WORDS] = own_g.reshape(RANKS, len(OWN), MT.OWN_WORDS)
    parts = [
        union_g.reshape(RANKS, len(LABELS), 8),
        w,
        guard_g.reshape(RANKS, len(GUARDS), 8),
    ]
    return np.concatenate(parts, axis=1).reshape(-1, 8)


def guard_engine(monkeypatch, g, guards=True):
    """An engine with one 128-row bucket whose step returns every row in one
    flags output (own_flags_out), the guards' after the own-token rows."""
    import vllm.distributed as vd

    from vllm_torchtpu.runner.mk_program import CutOp

    op = CutOp.__new__(CutOp)
    op.rank, op.own_out = 0, True
    op.union = MT.UnionFlags(LABELS, CAPS, MEMBERS, RANKS)
    guard = None
    if guards:
        guard = MT.GuardFlags(GUARDS, GUARD_LAYERS, GUARD_RB["words"], MEMBERS, RANKS)
    op.flags = MT.StepFlags(
        op.union, MT.OwnFlags(OWN, OWN_LAYERS, MEMBERS, RANKS), 8, guard
    )
    n = op.flags.rows
    eng = mk_engine.MkEngine.__new__(mk_engine.MkEngine)
    eng.op, eng.ops, eng.rank = op, {128: op}, 0
    eng.readback_left, eng.readback_at = 0, set()
    eng._pending_reqs, eng.scratch = 32, []
    eng.flag_check, eng._flag_reads = True, []

    def step(ids, pos, scratch):
        op.flags_dev = torch.from_numpy(g[:n].copy())
        return ids * 2

    eng.steps = {128: step}
    monkeypatch.setattr(
        vd, "tensor_model_parallel_all_gather", lambda x, dim=0: torch.from_numpy(g)
    )
    lines = []

    class Log:
        def warning(self, fmt, *a):
            lines.append(fmt % a)

        info = warning

    monkeypatch.setattr(mk_engine, "logger", Log())
    return eng, lines


def test_a_short_table_stops_the_step_with_the_guards_reason(monkeypatch):
    """Request 5's table planted two pages short of its context: the guard row
    of kind t3 raises on every rank, the step's host read stops it with the
    guard's reason (IndexGuardRaised: request, row, extent and bound), each
    raised row is counted and logged as MK_GUARD; the same step on whole
    tables passes."""
    import json

    seq_lens = [700] * 32
    pages = [3] * 32
    pages[5] = 1
    g = all_rows(rows(), own_words(), guard_words(seq_lens, pages))
    eng, lines = guard_engine(monkeypatch, g)
    x = torch.ones(128, dtype=torch.int32)
    assert torch.equal(eng._mk_step(None, 128, x, x, None), x * 2)
    cs = copy_state()
    eng.attach_host_read(cs)
    with pytest.raises(MT.IndexGuardRaised) as e:
        cs.release()
    msg = str(e.value)
    assert "DSA index guard found requests past their tiles' bound" in msg
    assert "16 rows raised" in msg and "union" not in msg
    assert (
        "kind t3 layer 9 (ordinal 1, dsai_t3_guard), rank 0 member 0: request 5, "
        "row 20, extent 700 past bound 256 (context 700), 1 requests past their "
        "tiles" in msg
    )
    assert eng.guard_hits == 16 and len(lines) == 16
    first = json.loads(lines[0][len("MK_GUARD ") :])
    assert first["request"] == 5 and first["extent"] == 700 and first["bound"] == 256
    assert first["row"] == 20 and first["layer"] == 9 and first["bucket"] == 128

    # (whole tables: nothing raised, nothing counted)
    g = all_rows(rows(), own_words(), guard_words(seq_lens, [3] * 32))
    eng, lines = guard_engine(monkeypatch, g)
    eng._mk_step(None, 128, x, x, None)
    cs = copy_state()
    eng.attach_host_read(cs)
    cs.release()
    assert eng.guard_hits == 0 and lines == []


def test_the_guard_names_the_request_by_batch_index_and_wins_over_the_union():
    """Under the share order the guard names the batch request at its slot;
    with a union row raised on the same step the guard's reason comes first
    and its class is raised."""
    u = MT.UnionFlags(LABELS, CAPS, MEMBERS, RANKS)
    guard = MT.GuardFlags(GUARDS, GUARD_LAYERS, GUARD_RB["words"], MEMBERS, RANKS)
    st = MT.StepFlags(u, MT.OwnFlags(OWN, OWN_LAYERS, MEMBERS, RANKS), 8, guard)
    pages = [3] * 32
    pages[5] = 1
    union_g = rows()
    union_g[at(2, 0), MT.FLAG_RAISED] = 1
    g = all_rows(union_g, own_words(), guard_words([700] * 32, pages))
    order = list(range(31, -1, -1))
    with pytest.raises(MT.IndexGuardRaised) as e:
        st.check(g, "b128 step", order=order)
    guard_msg, union_msg = str(e.value).split(" | ")
    assert "request 26 (slot 5)" in guard_msg and "union skipped" in union_msg
    assert [h["request"] for h in st.guard_hits(g, order=order)] == [26] * RANKS


def guard_bind(monkeypatch, op, guards=GUARDS, roles=None, own_out=True):
    """_flags_bind on a build whose step returns the own-token rows and the
    guards' in its flags output."""
    from vllm_torchtpu import mk_envs as envs

    monkeypatch.setattr(envs, "TPU_MK_CUT_OWN_FLAGS", True)
    op.own_rb = {"flags": list(OWN), "flag_layers": OWN_LAYERS, "slots": []}
    op.own_flag_rows = tuple(OWN) if own_out else ()
    op.guard_rb = dict(GUARD_RB, flags=list(guards))
    op.guard_flag_rows = tuple(guards)
    names = roles if roles is not None else ["x", *OWN, *guards]
    op.roles = [(n, "scratch", None, None, None) for n in names]
    op._flags_bind()


def flags_aval(n_rows, width=8):
    av = types.SimpleNamespace
    return av(
        out_avals=[
            av(shape=(2048, 6144), dtype="bfloat16"),
            av(shape=(2048, 6144), dtype="bfloat16"),
            av(shape=(16 * n_rows, width), dtype="int32"),
        ]
    )


def test_t1s_export_binds_and_a_guard_export_binds_only_where_read(monkeypatch):
    """T1's form (no guard rows; its sidecar records none or no flag rows at
    all) binds as before. An export whose flags output holds guard rows binds
    on a build that reads them, its sidecar's rows checked; on a build that
    does not, the bind is refused, by the sidecar or by the output's rows."""
    t1 = {"union": 4, "own": OWN, "guard": []}
    t3 = dict(t1, guard=GUARDS)
    for side in ({"inputs": {}}, {"inputs": {}, "flag_rows": t1}):
        op = cut_op()
        sv, dm = fake_build(CAPS, OUTS)
        bind(monkeypatch, op, sv, dm)
        flags_bind(monkeypatch, op)
        op.own_flag_rows, op.export_meta = tuple(OWN), side
        assert op._union_output(sv, flags_aval(6)) == 2
        assert op._flag_rows() == t1
        assert op.flags.rows == 6 and op.flags.guard is None
    op = cut_op()
    sv, dm = fake_build(CAPS, OUTS)
    bind(monkeypatch, op, sv, dm)
    guard_bind(monkeypatch, op)
    op.export_meta = {"inputs": {}, "flag_rows": t3}
    assert op._union_output(sv, flags_aval(8)) == 2
    assert (op.flags.n_union, op.flags.n_own, op.flags.n_guard) == (4, 2, 2)
    assert op.guard_pos == (3, 4)
    assert op.info["step_flags"] == {"union": 4, "own": 2, "guard": 2}
    # (the guard export on the T1 build: refused)
    op = cut_op()
    sv, dm = fake_build(CAPS, OUTS)
    bind(monkeypatch, op, sv, dm)
    flags_bind(monkeypatch, op)
    op.own_flag_rows, op.export_meta = tuple(OWN), {"inputs": {}, "flag_rows": t3}
    with pytest.raises(ValueError, match="sidecar records flag rows"):
        op._union_output(sv, flags_aval(8))
    op.export_meta = {"inputs": {}}
    with pytest.raises(ValueError, match=r"not int32 \[96, > 2\] \(4 union, 2 own"):
        op._union_output(sv, flags_aval(8))


def test_guard_rows_bind_only_with_their_operands_and_after_the_own_rows(
    monkeypatch,
):
    """A guard whose operand the step does not take (it could not be cleared
    after the warm-up), or guard rows behind own-token flags the reader takes
    from their operands (not from the flags output), refuse the bind."""
    op = cut_op()
    sv, dm = fake_build(CAPS, OUTS)
    bind(monkeypatch, op, sv, dm)
    with pytest.raises(ValueError, match=r"\['dsai_t3_guard'\]: no operand"):
        guard_bind(monkeypatch, op, roles=["x", *OWN, "dsai_t1_guard"])
    op = cut_op()
    bind(monkeypatch, op, sv, dm)
    with pytest.raises(ValueError, match="after its own-token rows"):
        guard_bind(monkeypatch, op, own_out=False)


def test_warm_up_guard_hits_are_counted_and_the_guards_cleared():
    """A warm-up step's guard hit (the dummy run's tables) is logged and
    counted in `warm`, not raised, and the guard operands are zeroed with the
    own-token flags, so a served step reads its own."""
    from vllm_torchtpu.runner.mk_program import CutOp

    op = CutOp.__new__(CutOp)
    op.rank, op.own_out = 6, True
    op.union = MT.UnionFlags(LABELS, CAPS, MEMBERS, RANKS)
    guard = MT.GuardFlags(GUARDS, GUARD_LAYERS, GUARD_RB["words"], MEMBERS, RANKS)
    op.flags = MT.StepFlags(
        op.union, MT.OwnFlags(OWN, OWN_LAYERS, MEMBERS, RANKS), 8, guard
    )
    op.args = [torch.zeros((8, 128), dtype=torch.int32) for _ in range(4)]
    op.own_pos, op.guard_pos = (0, 1), (2, 3)
    op.args[3][0, :7] = torch.tensor([1, 5, 20, 1, 700, 256, 700])
    pages = [3] * 32
    pages[5] = 1
    g = all_rows(rows(), own_words(), guard_words([700] * 32, pages))
    op.flags_dev = torch.from_numpy(g[6 * 8 : 7 * 8].copy())
    eng = mk_engine.MkEngine.__new__(mk_engine.MkEngine)
    eng.ops, eng.warm, eng.rank = {128: op}, {}, 6
    eng._flags_warm(128)
    assert eng.warm["b128_flags_raised"] == 1 and eng.warm["b128_guard_hits"] == 1
    assert all(int(t.abs().sum()) == 0 for t in op.args)


def bind_through(
    monkeypatch,
    tmp_path,
    own_rows,
    guard_rows,
    side=None,
    counter_rows=(),
    digest_rows=(),
    digest_form="serve",
    core_rows=(),
    core_reads=None,
    flag_or=True,
):
    """CutOp.bind on a fake build whose step's flags output holds the union's
    4 rows, `own_rows`, `guard_rows`, `counter_rows` and the rows of each of
    `digest_rows` ((operand, rows) each) a rank, its export's sidecar `side`:
    the build (_build_cut_op) checks the stored step's output where bind
    calls it. The builder names the digests as CutServe does
    (digest_form "serve": digest_flag_rows and digest_readback) or on its
    step function alone ("fn": fn.digest_rows, rows from part_ops). The step
    takes the MLA core flags `core_rows` as operands (no row of its flags
    output), each kind's read form `core_reads` ({kind: read}, default
    gathered), on a builder whose mla_core has flag_or (`flag_or`) or not.
    Returns the op and the rows the build saw."""
    import importlib
    import json
    import re

    import torch_tpu._internal.pallas as tp_pallas
    import vllm.distributed as vd

    from vllm_torchtpu.runner import mk_program as MP

    pages = 3500
    cfg = tmp_path / "engine-config-r128.json"
    cfg.write_text(json.dumps({"rows": 128, "mla_pool_pages": pages, "libtpu": "x"}))
    monkeypatch.setenv("CMP_RECORD_ROOT", str(tmp_path / "records"))
    roles = {"res_in": ("rows", "res", (8, 8), "int32")}
    roles.update(
        {
            n: ("scratch", None, (8, 128), "int32")
            for n in [*own_rows, *guard_rows, *counter_rows, *core_rows]
        }
    )
    roles.update({n: ("scratch", None, (r, 128), "int32") for n, r in digest_rows})
    spec = {
        "rows": 128,
        "T": 4,
        "ctx_cap": 131072,
        "world": MEMBERS,
        "member": 1,
        "dsa": {},
    }
    guard_rb = dict(GUARD_RB, flags=list(guard_rows))
    sv = types.SimpleNamespace(
        db=types.SimpleNamespace(mla_pool_pages=pages),
        kinds=list(CAPS),
        outs=["res.normed", "res", MT.UNION_FLAGS],
        flag_rows=LABELS,
        own_flag_rows=list(own_rows),
        own_readback=lambda: {
            "flags": list(own_rows),
            "flag_layers": OWN_LAYERS,
            "slots": [],
        },
        runs=None,
        builts=[object()],
        order=list(roles),
        source=lambda n, tabs: roles[n],
        carried="",
        exit="normed",
        pair=[],
        fill_spec=lambda rank: dict(spec),
        static_tables=lambda rank: {},
        plan_arrays=lambda rank: {},
        layers_by_kind=CORE_KIND_LAYERS,
    )
    if guard_rows:
        sv.guard_flag_rows = list(guard_rows)
        sv.guard_readback = lambda: guard_rb
    if counter_rows:
        sv.counter_flag_rows = list(counter_rows)
        sv.counter_readback = lambda: {
            "counters": list(counter_rows),
            "words": LANE_WORDS,
        }
    dig = [n for n, _r in digest_rows]
    if dig and digest_form == "serve":
        sv.digest_flag_rows = dig
        sv.digest_readback = lambda: {
            "digests": dig,
            "rows": dict(digest_rows),
            "layers": {},
            "words": {"count": 0, "hash": 1},
        }
    elif dig:
        sv.fn = types.SimpleNamespace(digest_rows=dig)
        sv.part_ops = {n: ((r, 128), "int32") for n, r in digest_rows}
    cfgs = {
        c: types.SimpleNamespace(
            req_cap=32, T=4, tiles_cap=cap, read=(core_reads or {}).get(c, "gathered")
        )
        for c, cap in CAPS.items()
    }
    mc = types.SimpleNamespace(FLAG_ORDINAL=1)
    if flag_or:
        mc.flag_or = lambda cfg: cfg.read in ("spans", "grid")
    fakes = {
        "bottomup.templates.mla_core": mc,
        "bottomup.compose.mk_serve": types.SimpleNamespace(
            CutServe=lambda *a, **k: sv,
            link_share=lambda p: [],
            STEP_TABLE=re.compile(r"^$"),
        ),
        "bottomup.compose.decode_mla": types.SimpleNamespace(
            is_mla=lambda db, c: c in cfgs,
            read_form=lambda db, c: "gathered",
            cfg_of=lambda db, c: cfgs[c],
            staged=lambda db, c: False,
            names=lambda c: {"flag": f"mla_{c}_flag"},
        ),
        "bottomup.templates.qsa_index": types.SimpleNamespace(
            STAGE_ROWS=8, DSA_PAGE_ROWS=8
        ),
        "bottomup.core.emit": types.SimpleNamespace(PLANT_IN="plant:"),
    }
    real = importlib.import_module
    monkeypatch.setattr(
        importlib, "import_module", lambda name, *a: fakes.get(name) or real(name, *a)
    )
    monkeypatch.setattr(tp_pallas, "get_pallas_mesh", lambda **k: None)
    monkeypatch.setattr(vd, "get_tensor_model_parallel_rank", lambda: 5)
    monkeypatch.setattr(MP, "lay_float_tables", lambda tabs, dts: [])
    monkeypatch.setattr(MP, "table_host_dtypes", lambda sv, rank: {})
    monkeypatch.setattr(MP, "check_float_tables", lambda names, laid: None)
    monkeypatch.setattr(MP, "check_bases", lambda names, xs: None)
    monkeypatch.setattr(
        MP, "lay_rotary", lambda host, dev, pack, shared, bf16=False: (host, None, 0, 0)
    )
    op = MP.CutOp.__new__(MP.CutOp)
    op.root, op.config_path, op.rows, op.info = str(tmp_path), str(cfg), 128, {}
    op._oproj_begin = lambda rank: None
    op._weights = lambda sv, rank, shared: {}
    op._check_trig = lambda sv: None
    op._digests = lambda host: {}
    stored = flags_aval(
        len(LABELS)
        + len(own_rows)
        + len(guard_rows)
        + len(counter_rows)
        + sum(r for _n, r in digest_rows),
        128 if digest_rows else 8,
    )
    seen = []

    def build(sv_):
        # (what the build reads where bind calls it: the stored step's output
        # against the flag rows, as _build_cut_op does after the lowering)
        op.export_meta = side
        op.flags_pos = op._union_output(sv_, stored)
        seen.append(op._flag_rows())

    op._build_cut_op = build
    layer = types.SimpleNamespace(
        self_attn=types.SimpleNamespace(
            rotary_emb=types.SimpleNamespace(cos_sin_cache=torch.zeros(4, 4))
        )
    )
    backbone = types.SimpleNamespace(
        config=types.SimpleNamespace(index_topk=2048),
        layers=[layer],
        start_layer=0,
        end_layer=0,
    )
    model = types.SimpleNamespace(
        named_parameters=lambda remove_duplicate=False: [],
        named_buffers=lambda remove_duplicate=False: [],
    )
    runner = types.SimpleNamespace(
        vllm_config=types.SimpleNamespace(
            model_config=types.SimpleNamespace(max_model_len=131072)
        ),
        device=torch.device("cpu"),
        model=model,
    )
    geometry = MT.TableGeometry(pages, 256, MEMBERS, 1, 1, 128)
    op.bind(backbone, None, runner=runner, geometry=geometry)
    return op, seen


@pytest.mark.parametrize(
    "own_rows, guard_rows",
    [([], []), (OWN, []), (OWN, GUARDS), ([], GUARDS)],
    ids=["t1-no-own", "t1-own", "guard-own", "guard-alone"],
)
def test_bind_checks_the_stored_flags_output_against_every_row_it_reads(
    monkeypatch, tmp_path, own_rows, guard_rows
):
    """Through CutOp.bind: the build checks the stored step's flags output
    against the union's, the own-token and the guard rows the builder names,
    so an export with own-token rows, guard rows or both binds, and T1's form
    still does; the sidecar the build writes records those rows."""
    op, seen = bind_through(monkeypatch, tmp_path, own_rows, guard_rows)
    rows = {"union": len(LABELS), "own": list(own_rows), "guard": list(guard_rows)}
    assert seen == [rows] and op.flags_pos == 2
    assert op.flags.rows == len(LABELS) + len(own_rows) + len(guard_rows)
    assert op.guard_pos == tuple(
        range(1 + len(own_rows), 1 + len(own_rows) + len(guard_rows))
    )
    # (the sidecar's own record, when it agrees, binds too)
    op, seen = bind_through(
        monkeypatch, tmp_path, own_rows, guard_rows, side={"flag_rows": rows}
    )
    assert seen == [rows]


def test_bind_takes_a_sidecar_that_miscounts_its_own_rows_by_the_output(
    monkeypatch, tmp_path
):
    """A sidecar whose flag rows do not count its module's output (one
    written while the build ran before the rows were read) is not the
    module's record: the output's rows decide. A sidecar that counts them
    and names other rows refuses the bind."""
    bad = {"union": len(LABELS), "own": [], "guard": []}
    op, seen = bind_through(monkeypatch, tmp_path, OWN, GUARDS, side={"flag_rows": bad})
    assert seen and op.flags.n_guard == len(GUARDS)
    other = {
        "union": len(LABELS),
        "own": OWN,
        "guard": ["dsai_t2_guard", "dsai_t3_guard"],
    }
    with pytest.raises(ValueError, match="sidecar records flag rows"):
        bind_through(monkeypatch, tmp_path, OWN, GUARDS, side={"flag_rows": other})


def test_a_check_word_beyond_the_guard_words_raises_and_is_named():
    """A key's added checks (named words past GUARD_WORDS, e.g. the units table
    and the no-key mark) are flag words: a row with one set is raised even
    with the raised word clear, and the hit names the check."""
    words = {w: i for i, w in enumerate(MT.GUARD_WORDS)} | {"units": 7, "nokey": 8}
    guard = MT.GuardFlags(GUARDS, GUARD_LAYERS, words, MEMBERS, RANKS)
    rows = np.zeros((RANKS * len(GUARDS), 16), np.int32)
    assert not guard.raised(rows.reshape(RANKS, len(GUARDS), 16))
    rows[5 * len(GUARDS) + 1, 8] = 1  # rank 5, dsai_t3_guard: the no-key mark only
    hits = guard.hits(rows)
    assert [(h["rank"], h["guard"], h["checks"]) for h in hits] == [
        (5, "dsai_t3_guard", ["nokey"])
    ]
    assert guard.raised(rows.reshape(RANKS, len(GUARDS), 16))
    assert "checks raised: nokey" in guard.faults(rows)[0]
    # A 16-word row reads the same as an 8-word one where only GUARD_WORDS are named.
    plain = MT.GuardFlags(GUARDS, GUARD_LAYERS, GUARD_RB["words"], MEMBERS, RANKS)
    assert plain.hits(np.zeros((RANKS * len(GUARDS), 16), np.int32)) == []


# ---------------------------------------------------------------- counters


@pytest.mark.parametrize(
    "counter_rows, digest_rows, form",
    [
        (LANE, [], "serve"),
        ([], DIGESTS, "serve"),
        (LANE, DIGESTS, "serve"),
        (LANE, DIGESTS, "fn"),
    ],
    ids=["lane", "digest", "lane-digest", "lane-digest-fn"],
)
def test_lane_and_digest_exports_bind_with_their_counter_and_digest_rows(
    monkeypatch, tmp_path, counter_rows, digest_rows, form
):
    """KL's form: 2 counters rows a rank after the guard rows (16 x 51 on KL);
    a digest key's 32 digest rows after those (16 x 83 on KLD, 16 x 81 on
    KFD). The stored sidecar records the union's, own-token and guard rows
    alone. Through CutOp.bind the build counts the counters and digest rows
    the builder names, so the export binds by its output, and the sidecar the
    build writes records them. Control: the count without them, as the wrapper
    had it, refuses the same export."""
    from vllm_torchtpu.runner import mk_program as MP

    kw = dict(counter_rows=counter_rows, digest_rows=digest_rows, digest_form=form)
    kl_side = {"flag_rows": {"union": len(LABELS), "own": OWN, "guard": GUARDS}}
    op, seen = bind_through(monkeypatch, tmp_path, OWN, GUARDS, side=kl_side, **kw)
    n_dig = sum(r for _n, r in digest_rows)
    want = {"union": len(LABELS), "own": OWN, "guard": GUARDS}
    if counter_rows:
        want["counter"] = list(counter_rows)
    if digest_rows:
        want["digest"] = [[n, r] for n, r in digest_rows]
    assert seen == [want] and op.flags_pos == 2
    assert (op.flags.n_guard, op.flags.n_counter, op.flags.n_digest) == (
        len(GUARDS),
        len(counter_rows),
        n_dig,
    )
    assert op.flags.rows == len(LABELS) + 4 + len(counter_rows) + n_dig
    first = 1 + len(OWN) + len(GUARDS)
    assert op.counter_pos == tuple(range(first, first + len(counter_rows)))
    assert (op.flags.counters is not None) == bool(counter_rows)
    assert op.flag_width == (128 if digest_rows else 8)
    # (a sidecar whose own record counts these rows binds too)
    op, seen = bind_through(
        monkeypatch, tmp_path, OWN, GUARDS, side={"flag_rows": want}, **kw
    )
    assert seen == [want]
    # Control: the count of the union's, own-token and guard rows alone.
    monkeypatch.setattr(
        MP,
        "_flag_row_count",
        lambda r: int(r["union"]) + len(r["own"]) + len(r["guard"]),
    )
    with pytest.raises(ValueError, match=r"not int32 \[128, > 2\]"):
        bind_through(monkeypatch, tmp_path, OWN, GUARDS, side=kl_side, **kw)


def lane_op(rank=0, digests=0):
    """A CutOp reading the union's, own-token, guard and counters rows (and
    `digests` digest rows) from one flags output. Its counters operands hold
    every rank's row, row p rank p's, so the one clear zeroes every rank's as
    each rank zeroes its own."""
    from vllm_torchtpu.runner.mk_program import CutOp

    op = CutOp.__new__(CutOp)
    op.rank, op.own_out = rank, True
    op.union = MT.UnionFlags(LABELS, CAPS, MEMBERS, RANKS)
    op.flags = MT.StepFlags(
        op.union,
        MT.OwnFlags(OWN, OWN_LAYERS, MEMBERS, RANKS),
        8,
        MT.GuardFlags(GUARDS, GUARD_LAYERS, GUARD_RB["words"], MEMBERS, RANKS),
        MT.CounterRows(LANE, LANE_WORDS, RANKS),
        digests,
    )
    op.args = [torch.zeros((RANKS, 128), dtype=torch.int32) for _ in LANE]
    op.own_pos, op.guard_pos, op.counter_pos = (), (), (0, 1)
    op.flags_dev = None
    return op


def lane_engine(monkeypatch, op, guard_g=None, digest_g=None):
    """An engine with one 128-row bucket whose step adds the next planted
    marks ([ranks, counters] rows, or None) to the counters operands, as each
    owner adds its marked rows, and returns every row in one flags output:
    the union's, own-token and guard rows (`guard_g`), the counters operands'
    first words, the digest rows (`digest_g`). The TP all-gather returns the
    step's rows of every rank; each is kept."""
    import vllm.distributed as vd

    import vllm_torchtpu.utils as U

    eng = mk_engine.MkEngine.__new__(mk_engine.MkEngine)
    eng.op, eng.ops, eng.rank = op, {128: op}, 0
    eng.readback_left, eng.readback_at = 0, set()
    eng._pending_reqs, eng.scratch = 32, []
    eng.flag_check, eng._flag_reads = True, []
    eng.counted = {128: op.flags.counters}
    if guard_g is None:
        guard_g = np.zeros((RANKS * len(GUARDS), 8), np.int32)
    plant, gathered, step_rows = [], [], []

    def step(ids, pos, scratch):
        marks = plant.pop(0)
        if marks is not None:
            for k, i in enumerate(op.counter_pos):
                op.args[i][:, LANE_WORDS["round2"]] += torch.from_numpy(marks[:, k])
        c = np.stack([op.args[i][:, :8].numpy() for i in op.counter_pos], axis=1)
        parts = [
            rows().reshape(RANKS, len(LABELS), 8),
            np.zeros((RANKS, len(OWN), 8), np.int32),
            guard_g.reshape(RANKS, len(GUARDS), 8),
            c,
        ]
        if op.flags.n_digest:
            parts.append(digest_g.reshape(RANKS, op.flags.n_digest, 8))
        g = np.concatenate(parts, axis=1).reshape(-1, 8)
        step_rows.append(g)
        n = op.flags.rows
        op.flags_dev = torch.from_numpy(g[op.rank * n : (op.rank + 1) * n].copy())
        return ids * 2

    def all_gather(x, dim=0):
        gathered.append(step_rows[-1])
        return torch.from_numpy(step_rows[-1])

    eng.steps = {128: step}
    monkeypatch.setattr(vd, "tensor_model_parallel_all_gather", all_gather)
    monkeypatch.setattr(U, "synchronize_tensors", lambda *a, **k: None)
    lines = []

    class Log:
        def warning(self, fmt, *a):
            lines.append(fmt % a)

        info = warning

    monkeypatch.setattr(mk_engine, "logger", Log())
    return eng, plant, gathered, lines


def two_marks():
    """Two marked rows on two layers: rank 2's owner marks one on t3's layer
    6, rank 7's one on its layer 9."""
    m = np.zeros((RANKS, len(LANE)), np.int32)
    m[2, 1] = m[7, 1] = 1
    return m


def held(op, gathered):
    """Each step's counters rows as read, summed over the ranks."""
    return [int(op.flags.counter_rows(g)[:, :, 0].sum()) for g in gathered]


@pytest.mark.parametrize("clear", [True, False], ids=["cleared", "control"])
def test_a_count_is_read_once_then_cleared_so_the_next_step_reads_nought(
    monkeypatch, clear
):
    """A step with two marked rows on two layers, then a step with none, each
    checked before the next runs: the first reads 2 (summed over the ranks),
    logs MK_ROUND2 and goes into the totals; the step thread clears the
    operands before the next call, so the second reads 0. Control, the clear
    disabled: the second step reads the first step's count again and the
    totals take it twice."""
    import json

    from vllm_torchtpu.runner.mk_program import CutOp

    if not clear:
        monkeypatch.setattr(CutOp, "clear_counters", lambda self: None)
    op = lane_op()
    eng, plant, gathered, lines = lane_engine(monkeypatch, op)
    plant += [two_marks(), None]
    x = torch.ones(128, dtype=torch.int32)
    for _ in range(2):
        eng._mk_step(None, 128, x, x, None)
        eng.attach_host_read(None)
    if not clear:
        assert held(op, gathered) == [2, 2]
        assert eng.counter_totals() == {"steps": 2, "round2": 4}
        return
    assert held(op, gathered) == [2, 0]
    assert eng.counter_totals() == {"steps": 1, "round2": 2}
    assert len(lines) == 1 and lines[0].startswith("MK_ROUND2 ")
    rec = json.loads(lines[0][len("MK_ROUND2 ") :])
    assert rec["bucket"] == 128 and rec["round2"] == 2 and rec["held"] == 2
    assert rec["by_counter"] == {
        "dsam_t1_lcnt": {"round2": 0},
        "dsam_t3_lcnt": {"round2": 2},
    }
    st = op.flags.counters.status()
    assert st["steps_read"] == 2 and st["clears"] == 1
    assert st["rows"]["dsam_t3_lcnt"]["round2"] == 2


def test_a_check_after_the_next_step_ran_counts_each_row_once(monkeypatch):
    """Served order: the flags are checked at the step's token release, after
    the next step was dispatched, so the clear the first check asks for lands
    after the second step, which reads the first step's count again. The
    second step's count is its read less the first's: the totals hold the 2
    rows once, while the reads sum to 4; the third step, after the clear,
    reads 0."""
    op = lane_op()
    eng, plant, gathered, _ = lane_engine(monkeypatch, op)
    plant += [two_marks(), None, None]
    x = torch.ones(128, dtype=torch.int32)
    eng._mk_step(None, 128, x, x, None)
    cs1 = copy_state()
    eng.attach_host_read(cs1)
    eng._mk_step(None, 128, x, x, None)
    cs1.release()
    cs2 = copy_state()
    eng.attach_host_read(cs2)
    eng._mk_step(None, 128, x, x, None)
    cs2.release()
    cs3 = copy_state()
    eng.attach_host_read(cs3)
    cs3.release()
    assert held(op, gathered) == [2, 2, 0]
    assert sum(held(op, gathered)) == 4
    assert eng.counter_totals() == {"steps": 1, "round2": 2}
    assert op.flags.counters.status()["clears"] == 1


def test_a_count_never_stops_the_step_and_a_raised_guard_still_does(monkeypatch):
    """Every rank's counters at 3 (word 0 of the counters row, where a guard
    row keeps its raised word) and digest rows set in every word: the step's
    check passes, MK_ROUND2 logs 96, nothing counts as a guard hit, and the
    next step reads 0 after the clear. Control: the same count with a guard
    row's word 0 set (request 5 past its tiles) stops the step
    (IndexGuardRaised); the count is still read into the totals, and no clear
    is asked, so the operands keep it."""
    pages = [3] * 32
    pages[5] = 1
    for raised in (False, True):
        op = lane_op(digests=4)
        guard_g = guard_words([700] * 32, pages if raised else [3] * 32)
        digest_g = np.full((RANKS * 4, 8), 7, np.int32)
        eng, plant, gathered, lines = lane_engine(
            monkeypatch, op, guard_g=guard_g, digest_g=digest_g
        )
        plant += [np.full((RANKS, len(LANE)), 3, np.int32), None]
        x = torch.ones(128, dtype=torch.int32)
        assert torch.equal(eng._mk_step(None, 128, x, x, None), x * 2)
        cs = copy_state()
        eng.attach_host_read(cs)
        if raised:
            with pytest.raises(MT.IndexGuardRaised, match="request 5"):
                cs.release()
            assert eng.counter_totals() == {"steps": 1, "round2": 96}
            eng._mk_step(None, 128, x, x, None)
            assert held(op, gathered) == [96, 96]
            continue
        cs.release()
        assert eng.guard_hits == 0
        assert any(ln.startswith("MK_ROUND2 ") and '"round2": 96' in ln for ln in lines)
        assert not op.flags.raised(gathered[0])
        eng._mk_step(None, 128, x, x, None)
        assert held(op, gathered) == [96, 0]


def test_warm_up_counts_are_logged_not_totalled_and_the_counters_cleared():
    """A warm-up step's count (the dummy run's tokens) goes into `warm`, not
    the totals; the counters are zeroed with the own-token flags and guards,
    and the reader starts the served steps from nought."""
    op = lane_op(rank=6)
    op.args[1][6, 0] = 5
    a = np.zeros((op.flags.rows, 8), np.int32)
    a[len(LABELS) + len(OWN) + len(GUARDS) + 1, 0] = 5
    op.flags_dev = torch.from_numpy(a)
    eng = mk_engine.MkEngine.__new__(mk_engine.MkEngine)
    eng.ops, eng.warm, eng.rank = {128: op}, {}, 6
    eng.counted = {128: op.flags.counters}
    eng._flags_warm(128)
    assert eng.warm["b128_round2"] == 5 and eng.warm["b128_flags_raised"] == 0
    assert all(int(t.abs().sum()) == 0 for t in op.args)
    assert eng.counter_totals() == {"steps": 0, "round2": 0}


# ---------------------------------------------------------------- core flags


def core_op(rank=9):
    """A CutOp reading the union's and own-token rows from its flags output
    and the MLA core flags CORE from their operands after the call (this
    rank's 8 x 128 int32 each, as the core writes them)."""
    from vllm_torchtpu.runner.mk_program import CutOp

    op = CutOp.__new__(CutOp)
    op.rank, op.own_out, op.flag_width = rank, True, 8
    op.union = MT.UnionFlags(LABELS, CAPS, MEMBERS, RANKS)
    op.flags = MT.StepFlags(
        op.union,
        MT.OwnFlags(OWN, OWN_LAYERS, MEMBERS, RANKS),
        8,
        core=MT.CoreFlags(CORE, CORE_LAYERS, MEMBERS, RANKS),
    )
    op.args = [torch.zeros((8, 128), dtype=torch.int32) for _ in CORE]
    op.own_pos, op.guard_pos, op.counter_pos = (), (), ()
    op.core_pos, op.core_views = (0, 1, 2), None
    op.flags_dev = None
    return op


def core_engine(monkeypatch, op, others=None):
    """An engine with one 128-row bucket whose step writes the next planted
    bits ({core flag index: bit} or None) into this rank's core flag
    operands, every word as the core writes them, and returns the union's
    and own-token rows (none raised) in its flags output. The TP all-gather
    lays the op's rows (CutOp.take_flags) at its rank and every other rank's
    as the step's, where the reader takes core rows with the core flags of
    `others` ({rank: {core flag index: bit}}) set."""
    import vllm.distributed as vd

    import vllm_torchtpu.utils as U

    eng = mk_engine.MkEngine.__new__(mk_engine.MkEngine)
    eng.op, eng.ops, eng.rank = op, {128: op}, 0
    eng.readback_left, eng.readback_at = 0, set()
    eng._pending_reqs, eng.scratch = 32, []
    eng.flag_check, eng._flag_reads = True, []
    eng.counted = {}
    plant, gathered = [], []
    n_out = len(LABELS) + len(OWN)

    def step(ids, pos, scratch):
        bits = plant.pop(0) or {}
        # (the core writes its flag whether or not the wrapper reads it)
        for k, a in enumerate(op.args):
            a[:] = int(bits.get(k, 0))
        out = np.concatenate(
            [
                rows().reshape(RANKS, len(LABELS), 8),
                np.zeros((RANKS, len(OWN), 8), np.int32),
            ],
            axis=1,
        )
        op.flags_dev = torch.from_numpy(out[op.rank].copy())
        return ids * 2

    def all_gather(x, dim=0):
        n = op.flags.rows
        assert tuple(x.shape) == (n, 8)
        g = np.zeros((RANKS, n, 8), np.int32)
        g[:, : len(LABELS)] = rows().reshape(RANKS, len(LABELS), 8)
        if op.flags.core is not None:
            for p, bits in (others or {}).items():
                for k, b in bits.items():
                    g[p, n_out + k] = b
        g[op.rank] = x.numpy()
        gathered.append(g.reshape(-1, 8))
        return torch.from_numpy(gathered[-1])

    eng.steps = {128: step}
    monkeypatch.setattr(vd, "tensor_model_parallel_all_gather", all_gather)
    monkeypatch.setattr(U, "synchronize_tensors", lambda *a, **k: None)
    lines = []

    class Log:
        def warning(self, fmt, *a):
            lines.append(fmt % a)

        info = warning

    monkeypatch.setattr(mk_engine, "logger", Log())
    return eng, plant, gathered, lines


@pytest.mark.parametrize("read", [True, False], ids=["read", "control"])
def test_a_planted_core_overflow_stops_the_step_naming_kind_and_layers(
    monkeypatch, read
):
    """The t1~t1 core's flag raised on rank 9 (this op's, read from its
    operand after the call) and on rank 2: the step's check raises
    CoreFlagRaised naming the kind, its layers and both ranks (summed over
    the ranks: 2 of 16), and rank 0 logs MK_CORE_FLAG. Control, the reader
    without the core rows (the wrapper reading only its flags output): the
    same step passes and nothing names the overflow."""
    import json

    op = core_op()
    if not read:
        op.core_pos = ()
        op.flags = MT.StepFlags(
            op.union, MT.OwnFlags(OWN, OWN_LAYERS, MEMBERS, RANKS), 8
        )
    eng, plant, gathered, lines = core_engine(monkeypatch, op, others={2: {1: 1}})
    plant.append({1: 1})
    x = torch.ones(128, dtype=torch.int32)
    assert torch.equal(eng._mk_step(None, 128, x, x, None), x * 2)
    if not read:
        eng.attach_host_read(None)
        assert not any("CORE" in ln for ln in lines) and eng.core_hits == 0
        return
    with pytest.raises(MT.CoreFlagRaised) as e:
        eng.attach_host_read(None)
    msg = str(e.value)
    assert "kind t1~t1 layers [4, 5, 7, 8] (mla_t1~t1_flag" in msg
    assert "raised on 2 of 16 ranks: rank 2 member 2, rank 9 member 1" in msg
    assert "kind t1 " not in msg and "kind t3 " not in msg
    assert eng.core_hits == 1
    (line,) = [ln for ln in lines if ln.startswith("MK_CORE_FLAG ")]
    rec = json.loads(line[len("MK_CORE_FLAG ") :])
    assert rec["kind"] == "t1~t1" and rec["layers"] == [4, 5, 7, 8]
    assert rec["ranks"] == [2, 9] and rec["count"] == 2 and rec["sum"] == 2
    # (the rows read: the flags output's, then each core flag's first row)
    g = gathered[0].reshape(RANKS, op.flags.rows, 8)
    assert g[9, len(LABELS) + len(OWN) :, 0].tolist() == [0, 1, 0]


@pytest.mark.parametrize("raised", [False, True], ids=["zero", "control"])
def test_zero_core_flags_pass_the_step(monkeypatch, raised):
    """Every core flag nought on every rank: the step passes, its union rows
    fold into the window, and nothing is logged or counted. Control: the
    same step with this rank's t3 flag set raises CoreFlagRaised."""
    op = core_op(rank=0)
    eng, plant, gathered, lines = core_engine(monkeypatch, op)
    plant.append({2: 1} if raised else None)
    x = torch.ones(128, dtype=torch.int32)
    eng._mk_step(None, 128, x, x, None)
    if raised:
        with pytest.raises(MT.CoreFlagRaised, match=r"kind t3 layers \[6, 9\]"):
            eng.attach_host_read(None)
        return
    eng.attach_host_read(None)
    assert not op.flags.raised(gathered[0]) and eng.core_hits == 0
    assert not any("CORE" in ln for ln in lines)
    assert op.union.steps == 1
    assert op.flags.core_hits(gathered[0]) == []


@pytest.mark.parametrize("core_rows", [[], CORE], ids=["no-core-flag", "control"])
def test_a_key_without_the_core_flag_binds_as_before(monkeypatch, tmp_path, core_rows):
    """Through CutOp.bind: a step that takes no "mla_<kind>_flag" operand
    binds with the reader and positions it had (the union's, own-token and
    guard rows), the build's flag rows unchanged. Control: the step that
    takes the three core flags binds them after the guard rows, at their
    operand positions, with each kind's layers; the flags output's rows (and
    the sidecar's record of them) stay the same."""
    op, seen = bind_through(monkeypatch, tmp_path, OWN, GUARDS, core_rows=core_rows)
    rows = {"union": len(LABELS), "own": OWN, "guard": GUARDS}
    assert seen == [rows] and op.flags_pos == 2
    base = len(LABELS) + len(OWN) + len(GUARDS)
    if not core_rows:
        assert op.flags.core is None and op.flags.rows == base
        assert op.core_pos == () and "core" not in op.info["step_flags"]
        assert "core_flag_rows" not in op.info
        return
    first = 1 + len(OWN) + len(GUARDS)
    assert op.core_pos == tuple(range(first, first + len(CORE)))
    assert op.flags.n_core == len(CORE) and op.flags.rows == base + len(CORE)
    assert op.flags.core.layers == CORE_LAYERS
    assert op.info["step_flags"]["core"] == len(CORE)
    # (a step that takes the core flags alone, no union or own-token rows,
    # still has a reader)
    from vllm_torchtpu.runner.mk_program import CutOp

    op2 = CutOp.__new__(CutOp)
    op2.info, op2.rank, op2.union, op2.flag_width = {}, 1, None, 8
    op2.spec = {"world": MEMBERS, "member": 1}
    op2.own_rb, op2.own_flag_rows = {"flags": [], "slots": []}, ()
    op2.guard_rb, op2.guard_flag_rows = {"flags": []}, ()
    op2.counter_rb, op2.counter_flag_rows, op2.digest_flag_rows = {}, (), ()
    op2.core_flag_rows, op2.core_layers = tuple(CORE), CORE_LAYERS
    op2.roles = [(n, "scratch", None, None, None) for n in ["x", *CORE]]
    op2._flags_bind()
    assert op2.flags.rows == len(CORE) and op2.core_pos == (1, 2, 3)


def test_a_span_kinds_core_flag_names_its_raising_layers():
    """A span kind's flag (t3, word 1 the raising layer's ordinal) raised on
    rank 4 at ordinal 1 and on rank 7 at ordinal 0 names layers 9 and 6 of its
    layers [6, 9]; a gathered kind's flag (t1~t1, every word the bit) names
    its layers, the last one's test. Control: reading word 1 as an ordinal for
    every kind names t1~t1's layer 5 (its word 1 is the bit, not an ordinal),
    which is why only the OR kinds take it."""
    rows = np.zeros((RANKS * len(CORE), 8), np.int32)
    rows[4 * len(CORE) + 2] = [1, 1, 1, 1, 1, 1, 1, 1]
    rows[7 * len(CORE) + 2] = [1, 0, 1, 1, 1, 1, 1, 1]
    rows[9 * len(CORE) + 1] = 1
    core = MT.CoreFlags(CORE, CORE_LAYERS, MEMBERS, RANKS, ordinals={"mla_t3_flag": 1})
    hits = {h["kind"]: h for h in core.hits(rows)}
    assert hits["t3"]["ordinals"] == [1, 0] and hits["t3"]["raised_layers"] == [6, 9]
    assert "ordinals" not in hits["t1~t1"]
    lines = core.faults(rows)
    assert any(
        "kind t3 layers [6, 9] raised (ordinals [1, 0]) of layers [6, 9]" in ln
        and "rank 4 member 0, rank 7 member 3" in ln
        for ln in lines
    ), lines
    assert any(
        "kind t1~t1 layers [4, 5, 7, 8] (mla_t1~t1_flag, the kind's last layer's test)"
        in ln
        for ln in lines
    ), lines
    # Control: an ordinal read for every kind.
    bad = MT.CoreFlags(
        CORE, CORE_LAYERS, MEMBERS, RANKS, ordinals=dict.fromkeys(CORE, 1)
    )
    got = {h["kind"]: h for h in bad.hits(rows)}
    assert got["t1~t1"]["raised_layers"] == [5]


@pytest.mark.parametrize("flag_or", [True, False], ids=["or-builder", "control"])
def test_bind_takes_the_ordinal_word_of_span_and_grid_kinds_only(
    monkeypatch, tmp_path, flag_or
):
    """Through CutOp.bind on a builder with mla_core.flag_or: of the three core
    flags, the span kind t3's reads its raising layer's ordinal from word
    FLAG_ORDINAL and the grid kind t1's too; the gathered kind t1~t1's reads
    none. Control, a builder before the OR (no flag_or): no flag takes an
    ordinal, as the reader bound before."""
    op, _seen = bind_through(
        monkeypatch,
        tmp_path,
        OWN,
        GUARDS,
        core_rows=CORE,
        core_reads={"t3": "spans", "t1": "grid"},
        flag_or=flag_or,
    )
    want = {"mla_t3_flag": 1, "mla_t1_flag": 1} if flag_or else {}
    assert op.flags.core.ordinals == want
    assert op.info.get("core_flag_ordinals", []) == sorted(want)
