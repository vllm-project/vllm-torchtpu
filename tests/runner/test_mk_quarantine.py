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
"""Decode megakernel adapter: the row quarantine's rows, stage 1.

The kernel zeroes a request's non-finite rows at a layer's norm and ORs the
rows into one persistent row a rank (word 0 the mask, bit i the rank's i-th
row of the bucket in slot order; word 1 the first raise's run layer; word 2
its norm point), which the step copies into its flags output after the digest
rows. Layer 0's entry test does the same on the rows the adapter lays and
returns its mask from the step program. A raised bit stops the engine with
RowQuarantined, naming each request by batch index under the step's order and
by id; a bit on no live row is a defect. The checkpoint's activation bound is
asserted when the weights are bound. CPU only, with fakes for the build and
the TP all-gather.
"""

import math
import types

import numpy as np
import pytest
import torch

from vllm_torchtpu.runner import mk_engine
from vllm_torchtpu.runner import mk_tables as MT
from vllm_torchtpu.runner.tpu_runner_async_output import AsyncTPUCopyState

RANKS, MEMBERS = 16, 4
QUAR = ["row_quar_flag"]
# A rank's union rows at 64 rows: (call, records block).
LABELS = [(0, "mla_t1_rec"), (1, "mla_t3_rec")]
CAPS = {"t1": 144, "t3": 144}


def quar_rows(hits=(), width=8):
    """Every rank's quarantine row: [16, width], `hits` (rank, mask, layer,
    point) set."""
    a = np.zeros((RANKS, width), np.int32)
    for rank, mask, layer, point in hits:
        a[rank, MT.QUAR_MASK] = mask
        a[rank, MT.QUAR_LAYER] = layer
        a[rank, MT.QUAR_POINT] = point
    return a


def union_rows(raised=()):
    a = np.zeros((RANKS * len(LABELS), 8), np.int32)
    a[:, MT.FLAG_NREQ] = 16
    a[:, MT.FLAG_TILES] = 40
    for r in raised:
        a[r, MT.FLAG_RAISED] = 1
    return a


def step_flags(rows=64, union=True):
    u = MT.UnionFlags(LABELS, CAPS, MEMBERS, RANKS) if union else None
    return MT.StepFlags(u, None, 8, quar=MT.QuarFlags(QUAR, rows, RANKS))


def gathered(u, q):
    """Every rank's step rows as the flags output holds them: its union rows,
    then its quarantine row."""
    parts = [u.reshape(RANKS, len(LABELS), 8), q.reshape(RANKS, 1, 8)]
    return np.concatenate(parts, axis=1).reshape(-1, 8)


# ---------------------------------------------------------------- the read


def test_a_bit_names_its_request_under_the_order_at_64_rows():
    """Rank 3's bits 1 and 2 at 64 rows are rows 13 and 14, slot 3; under the
    step's order slot 3 holds batch request 9, named by its id, with its first
    layer and norm point. No other request is named."""
    st = step_flags()
    order = [4, 0, 2, 9, 1, 3, 5, 6, 7, 8, 10, 11]
    ids = {i: f"req-{i}" for i in range(12)}
    g = gathered(union_rows(), quar_rows([(3, 0b0110, 17, 1)]))
    assert st.raised(g)
    with pytest.raises(MT.RowQuarantined) as e:
        st.check(g, "b64 step", order=order, live_rows=48, req_ids=ids)
    msg = str(e.value)
    assert "row quarantine zeroed non-finite rows of 1 requests on a b64 step" in msg
    assert (
        "request 9 (req-9), slot 3: rows [13, 14] on ranks [3], first layer 17 N2"
        in msg
    )
    assert "union" not in msg and msg.count("request ") == 1


def test_a_request_straddling_two_ranks_at_96_rows_is_named_once():
    """At 96 rows a rank holds 6 rows: slot 1 (rows 4 to 7) is rank 0's rows 4
    and 5 and rank 1's rows 6 and 7. One record, both ranks, the least
    (layer, point) of the two; the last live row (95, rank 15 bit 5) maps to
    slot 23."""
    q = MT.QuarFlags(QUAR, 96, RANKS)
    assert q.per_rank == 6
    a = quar_rows([(0, 0b110000, 30, 0), (1, 0b000011, 12, 1), (15, 0b100000, 2, 0)])
    named, defects = q.named(a, live_rows=96)
    assert defects == []
    assert [(h["request"], h["rows"], h["ranks"], h["first"]) for h in named] == [
        (1, [4, 5, 6, 7], [0, 1], (12, 1)),
        (23, [95], [15], (2, 0)),
    ]
    assert MT.QuarFlags.lines(named, ordered=False)[0] == (
        "request 1: rows [4, 5, 6, 7] on ranks [0, 1], first layer 12 N2"
    )


def test_a_bit_on_no_live_row_is_a_defect_with_its_own_message():
    """The kernel masks its bits to live rows: a bit at or past the step's
    live rows (row 40 of 40), or past a rank's rows (bit 4 at 64 rows), raises
    RowQuarantineDefect, which names the bits, not requests."""
    st = step_flags()
    g = gathered(union_rows(), quar_rows([(10, 0b0001, 5, 0), (2, 0b10000, 5, 0)]))
    with pytest.raises(MT.RowQuarantineDefect) as e:
        st.check(g, "b64 step", live_rows=40)
    msg = str(e.value)
    assert "quarantine bits on no live row on a b64 step (a kernel defect)" in msg
    assert "row 40 (rank 10) at or past the step's 40 live rows" in msg
    assert "rank 2 (row_quar_flag): bit 4 past its 4 rows" in msg
    # (the rows below the live count are a plain quarantine)
    g = gathered(union_rows(), quar_rows([(9, 0b1000, 5, 0)]))
    with pytest.raises(MT.RowQuarantined, match="request 9: rows \\[39\\]"):
        st.check(g, "b64 step", live_rows=40)


def test_the_other_rows_take_precedence_and_the_quarantine_is_still_named():
    """A union row raised in the same step stops it as UnionOverflow (the
    quarantine bit does not turn a union fault into a request's), and the
    message names the quarantined request too."""
    st = step_flags()
    g = gathered(union_rows(raised=[2 * 5 + 1]), quar_rows([(0, 0b1, 3, 0)]))
    with pytest.raises(MT.UnionOverflow) as e:
        st.check(g, "b64 step", live_rows=64)
    union_msg, quar_msg = str(e.value).split(" | ")
    assert "union skipped" in union_msg
    assert "request 0: rows [0] on ranks [0], first layer 3 N1" in quar_msg


def test_a_clean_step_raises_nothing_and_rows_sit_after_the_digests():
    """No bit: check passes. The quarantine rows follow the digest rows and
    precede the core rows the engine appends."""
    st = step_flags()
    st.check(gathered(union_rows(), quar_rows()), "b64 step", live_rows=64)
    words = {w: i for i, w in enumerate(MT.GUARD_WORDS)}
    guard = MT.GuardFlags(["dsai_t1_guard"], {}, words, MEMBERS, RANKS)
    counters = MT.CounterRows(["dsam_t1_lcnt"], {"round2": 0}, RANKS)
    core = MT.CoreFlags(["mla_t1_flag"], {"mla_t1_flag": [3]}, MEMBERS, RANKS)
    st = MT.StepFlags(
        MT.UnionFlags(LABELS, CAPS, MEMBERS, RANKS),
        None,
        8,
        guard,
        counters,
        3,
        core,
        MT.QuarFlags(QUAR, 64, RANKS),
    )
    assert (st.quar_at, st.core_at, st.rows) == (2 + 1 + 1 + 3, 7 + 1, 9)
    a = np.zeros((RANKS, 9, 8), np.int32)
    a[4, 7, MT.QUAR_MASK] = 1
    assert np.array_equal(st.quar_rows(a.reshape(-1, 8)), a[:, 7])
    assert st.raised(a.reshape(-1, 8))


# ---------------------------------------------------------------- layer 0's entry


def test_the_entry_test_zeroes_every_failing_row_and_names_live_ones():
    """NaN, inf, and finite values whose squares overflow fail the test;
    a failing padding row (row_req -1) is zeroed and not named; the other rows
    pass bit for bit."""
    g = torch.Generator().manual_seed(0)
    h = torch.randn((8, 16), generator=g).to(torch.bfloat16)
    h[1, 3] = float("nan")
    h[2, 0] = float("inf")
    h[3, :] = 3.0e38
    h[6, 5] = float("-inf")
    # (one huge value whose square, 1e38, is finite: the row's mean is too)
    h[5, 2] = 1.0e19
    row_req = torch.tensor([0, 0, 0, 0, 1, 1, -1, -1], dtype=torch.int32)
    ref = h.clone()
    out, mask = MT.entry_quarantine(h, row_req)
    assert mask.dtype == torch.int32
    assert mask.tolist() == [0, 1, 1, 1, 0, 0, 0, 0]
    for r in (1, 2, 3, 6):
        assert int(out[r].float().abs().sum()) == 0
    for r in (0, 4, 5, 7):
        assert torch.equal(out[r].view(torch.int16), ref[r].view(torch.int16))


def test_nonfinite_rows_is_the_exponent_test_on_every_f32_class():
    tiny = float(np.finfo(np.float32).tiny)
    rows = torch.tensor(
        [
            [0.0] * 4,
            [tiny / 4] * 4,
            [tiny] * 4,
            [1.5] * 4,
            [1.8e19] + [0.0] * 3,
            [1.9e19] + [0.0] * 3,
            [float("inf")] + [0.0] * 3,
            [float("-inf")] + [0.0] * 3,
            [float("nan")] + [0.0] * 3,
        ],
        dtype=torch.float32,
    )
    assert MT.nonfinite_rows(rows).tolist() == [False] * 5 + [True] * 4


class _EntryBackbone:
    def __init__(self, h):
        self.h = h

    def embed_input_ids(self, ids):
        return self.h.clone()


def test_run_step_tests_layer_0s_rows_before_the_op(monkeypatch):
    """With the step's entry test the op takes the rows with the failing ones
    zeroed (before its first input norm) and the step returns its rows and the
    mask; without it, the rows as embedded and the rows alone."""
    from vllm_torchtpu import mk_envs as envs

    monkeypatch.setattr(envs, "TPU_MK_CUT_TABLE_CHECK", False)
    row_req = torch.tensor([0] * 4 + [1] * 4 + [-1] * 8, dtype=torch.int32)
    monkeypatch.setattr(MT, "fill_tables", lambda *a, **k: {"row_req": row_req})
    h = torch.ones((16, 8), dtype=torch.bfloat16)
    h[5, 1] = float("nan")
    h[12, 0] = float("inf")
    seen = []

    def op(backbone, h_cols, h_full, tables, scratch):
        seen.append(h_full)
        return h_full * 2

    op.front = None

    md = types.SimpleNamespace(seq_lens=None, query_start_loc=None, block_tables=None)
    for test in (True, False):
        step = types.SimpleNamespace(
            rows=16,
            geometry=None,
            backbone=_EntryBackbone(h),
            op=op,
            cols=(0, 4),
            check_acc=None,
            member=None,
            entry_test=test,
        )
        got = mk_engine.run_step(step, md, torch.zeros(16), torch.zeros(16), [])
        if test:
            out, mask = got
            assert mask.tolist() == [0] * 5 + [1] + [0] * 10
            assert int(seen[-1][5].float().abs().sum()) == 0
            assert int(seen[-1][12].float().abs().sum()) == 0
            assert torch.equal(out, seen[-1] * 2)
        else:
            assert isinstance(got, torch.Tensor)
            assert bool(torch.isnan(seen[-1][5]).any())


# ---------------------------------------------------------------- the engine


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


def quar_op(rank=0, rows=64):
    """A CutOp whose step returns its union rows and its quarantine row in one
    flags output, and holds the quarantine operand."""
    from vllm_torchtpu.runner.mk_program import CutOp

    op = CutOp.__new__(CutOp)
    op.rank, op.own_out = rank, True
    op.union = MT.UnionFlags(LABELS, CAPS, MEMBERS, RANKS)
    op.flags = MT.StepFlags(op.union, None, 8, quar=MT.QuarFlags(QUAR, rows, RANKS))
    op.args = [torch.zeros((1, 8), dtype=torch.int32)]
    op.quar_pos = (0,)
    op.flags_dev = None
    return op


def quar_engine(monkeypatch, g, entry=None, live=12):
    """An engine with one 64-row bucket whose step writes this rank's rows of
    `g` (every rank's union rows and quarantine row) and returns its rows and
    layer 0's entry mask; the TP all-gather returns every rank's rows."""
    import vllm.distributed as vd

    op = quar_op()
    eng = mk_engine.MkEngine.__new__(mk_engine.MkEngine)
    eng.op, eng.ops, eng.rank = op, {64: op}, 0
    eng.readback_left, eng.readback_at = 0, set()
    eng._pending_reqs, eng.scratch = live, []
    eng.flag_check, eng._flag_reads = True, []
    eng.quar_buckets = frozenset({64})
    eng.stamp_calls = {}
    eng._stamp_const = {}
    eng._step_ids = {i: f"cmpl-{i}" for i in range(live)}
    n = op.flags.rows
    mask = torch.zeros(64, dtype=torch.int32) if entry is None else entry
    eng.stamps_seen = []

    def step(ids, pos, scratch, order, stamp):
        assert order is None
        eng.stamps_seen.append(stamp)
        op.flags_dev = torch.from_numpy(g[:n].copy())
        return ids * 2, mask.clone()

    eng.steps = {64: step}
    monkeypatch.setattr(
        vd, "tensor_model_parallel_all_gather", lambda x, dim=0: torch.from_numpy(g)
    )
    return eng


def test_the_engine_stops_at_the_steps_release_naming_the_request(monkeypatch):
    """A quarantine bit on rank 2 (rows 8 to 11, slot 2): the step's output is
    untouched, nothing is read before the copy's release, and the release
    raises RowQuarantined with the request's id from the step's own batch."""
    g = gathered(union_rows(), quar_rows([(2, 0b1111, 40, 0)]))
    eng = quar_engine(monkeypatch, g)
    x = torch.ones(64, dtype=torch.int32)
    out = eng._mk_step(None, 64, x, x, None)
    assert torch.equal(out, x * 2) and eng._entry is None
    read = eng._flag_reads[0][4]
    assert read.live_rows == 48 and read.req_ids[2] == "cmpl-2"
    cs = copy_state()
    eng.attach_host_read(cs)
    cs.wait()
    with pytest.raises(MT.RowQuarantined) as e:
        cs.release()
    assert "request 2 (cmpl-2): rows [8, 9, 10, 11] on ranks [2]" in str(e.value)
    assert "first layer 40 N1" in str(e.value)


def test_layer_0s_entry_mask_joins_the_steps_raise(monkeypatch):
    """Clean kernel rows and a live row in layer 0's entry mask: the read
    raises RowQuarantined with the layer given as entry; a mask on a row at or
    past the live rows is a defect."""
    entry = torch.zeros(64, dtype=torch.int32)
    entry[21] = 1
    eng = quar_engine(monkeypatch, gathered(union_rows(), quar_rows()), entry)
    x = torch.ones(64, dtype=torch.int32)
    eng._mk_step(None, 64, x, x, None)
    cs = copy_state()
    eng.attach_host_read(cs)
    with pytest.raises(MT.RowQuarantined, match="request 5 \\(cmpl-5\\): rows "):
        cs.release()
    entry = torch.zeros(64, dtype=torch.int32)
    entry[50] = 1
    eng = quar_engine(monkeypatch, gathered(union_rows(), quar_rows()), entry)
    eng._mk_step(None, 64, x, x, None)
    cs = copy_state()
    eng.attach_host_read(cs)
    with pytest.raises(MT.RowQuarantineDefect, match="row 50 \\(layer 0's entry\\)"):
        cs.release()


def test_a_read_left_over_at_begin_step_raises(monkeypatch):
    """A step whose flags no sampled-token copy took: the next begin_step
    synchronizes and raises on its quarantine bit as on any other row."""
    import vllm_torchtpu.utils as U

    monkeypatch.setattr(U, "synchronize_tensors", lambda *a, **k: None)
    g = gathered(union_rows(), quar_rows([(7, 0b0100, 9, 1)]))
    eng = quar_engine(monkeypatch, g, live=16)
    x = torch.ones(64, dtype=torch.int32)
    eng._mk_step(None, 64, x, x, None)
    with pytest.raises(
        MT.RowQuarantined, match="request 7 \\(cmpl-7\\): rows \\[30\\]"
    ):
        eng.begin_step(None, None, 1)
    assert eng._flag_reads == []


def test_warm_up_logs_the_quarantine_row_and_clears_it():
    """The warm-up step's raised quarantine row is logged and counted, not
    raised, and its operand zeroed, so a served step reads its own."""
    op = quar_op(rank=6)
    eng = mk_engine.MkEngine.__new__(mk_engine.MkEngine)
    eng.ops, eng.warm, eng.rank = {64: op}, {}, 6
    a = np.zeros((len(LABELS) + 1, 8), np.int32)
    a[2, :3] = [0b0011, 0, 1]
    op.flags_dev = torch.from_numpy(a)
    op.args[0][0, :3] = torch.tensor([0b0011, 0, 1], dtype=torch.int32)
    eng._flags_warm(64)
    assert eng.warm["b64_flags_raised"] == 1 and op.flags_dev is None
    assert int(op.args[0].abs().sum()) == 0
    assert op.flags.faults(a, rank=6) == [
        "rank 6 (row_quar_flag): mask 0x3, first layer 0 N2"
    ]


def test_begin_step_keeps_the_admitted_steps_request_ids():
    """An admitted step of a quarantine bucket keeps each scheduled request's
    id at its input batch index; a bucket without the quarantine keeps none."""
    eng = mk_engine.MkEngine.__new__(mk_engine.MkEngine)
    eng.rows, eng.ctx_cap, eng.op = [64], 131072, mk_engine.StandinOp()
    eng.ops = {64: eng.op}
    eng.enabled, eng.unbound, eng.log_every, eng.rank = True, None, 0, 0
    eng.counts, eng.decisions, eng.calls = {}, 0, {}
    eng.by_reqs, eng._step_reqs = {}, 0
    eng._pending = eng._force = None
    eng.steps = {64: None}
    eng.geometry = MT.TableGeometry.for_cap(
        ctx_cap=131072, num_pages=4096, page=256, dcp=1, interleave=1, member=0
    )
    ids = [f"r{i}" for i in range(16)]
    # (every block table entry block 7: no step writes block 0)
    table = torch.full((16, 512), 7, dtype=torch.int32)
    ib = types.SimpleNamespace(
        req_id_to_index={r: 15 - i for i, r in enumerate(ids)},
        num_computed_tokens_cpu=np.full(16, 86000),
        num_prompt_tokens=np.full(16, 83968),
        block_table=[types.SimpleNamespace(get_cpu_tensor=lambda: table)],
    )
    runner = types.SimpleNamespace(input_batch=ib, num_tokens_paddings=[64])
    sched = types.SimpleNamespace(
        num_scheduled_tokens={r: 4 for r in ids},
        scheduled_spec_decode_tokens={r: [-1, -1, -1] for r in ids},
        scheduled_cached_reqs=types.SimpleNamespace(
            req_ids=ids, num_computed_tokens=[86003] * 16
        ),
        scheduled_new_reqs=[],
        scheduled_encoder_inputs={},
        total_num_scheduled_tokens=64,
    )
    eng.begin_step(runner, sched, 1)
    assert eng._pending == 64 and eng._step_ids == {}
    eng.quar_buckets = frozenset({64})
    eng.begin_step(runner, sched, 1)
    assert eng._step_ids == {15 - i: r for i, r in enumerate(ids)}


# ---------------------------------------------------------------- bind


def test_bind_reads_the_quarantine_row_after_the_digest_rows(monkeypatch):
    """A build whose flags output holds the quarantine row: the reader takes
    it as the row after the guard rows, its operand position for the clear,
    and the export's flag rows record it; a row share other than rank x
    rows/16 or a quarantine operand the step does not take is refused."""
    from vllm_torchtpu import mk_envs as envs
    from vllm_torchtpu.runner.mk_program import CutOp, _flag_row_count

    monkeypatch.setattr(envs, "TPU_MK_CUT_OWN_FLAGS", True)

    def op(rank=5, share0=None, roles=("x", "row_quar_flag")):
        o = CutOp.__new__(CutOp)
        o.info, o.rank = {}, rank
        o.spec = {"rows": 64, "world": 4, "member": rank % 4}
        o.flag_width = 8
        o.share0 = rank * 4 if share0 is None else share0
        o.union = MT.UnionFlags(LABELS, CAPS, MEMBERS, RANKS)
        o.own_rb, o.own_flag_rows = {"flags": [], "slots": []}, ()
        o.quar_flag_rows = tuple(QUAR)
        o.roles = [(n, "scratch", None, None, None) for n in roles]
        return o

    o = op()
    o._flags_bind()
    assert o.flags.quar is not None and o.flags.quar.names == QUAR
    assert (o.flags.quar_at, o.flags.rows, o.quar_pos) == (2, 3, (1,))
    assert o.info["step_flags"] == {"union": 2, "own": 0, "quar": 1}
    rows = o._flag_rows()
    assert rows["quar"] == QUAR and _flag_row_count(rows) == 3
    with pytest.raises(ValueError, match="row share starts at 8, not 20"):
        op(share0=8)._flags_bind()
    with pytest.raises(ValueError, match="no operand of the step"):
        op(roles=("x",))._flags_bind()


def test_quar_bind_clears_the_rows_and_asserts_the_activation_bound(monkeypatch):
    """The bind notes the quarantine buckets and zeroes their rows; the
    activation bound's failure on this rank's weights is returned with its
    layer, and the warm-up raises it once every rank has passed the bind's
    collective."""
    op = quar_op()
    op.args[0][0, 0] = 7
    eng = mk_engine.MkEngine.__new__(mk_engine.MkEngine)
    eng.ops, eng.rank = {64: op, 128: types.SimpleNamespace(flags=None)}, 0
    eng.backbone = types.SimpleNamespace(config=GLM, start_layer=0, end_layer=5)
    eng.layer_pools = glm_pools(5, INDEXED)
    named = glm_weights()
    runner = types.SimpleNamespace(
        model=types.SimpleNamespace(
            named_parameters=lambda remove_duplicate=False: iter(named.items())
        ),
        vllm_config=types.SimpleNamespace(kv_transfer_config=None),
    )
    assert eng._quar_bind(runner) is None
    assert eng.quar_buckets == frozenset({64}) and int(op.args[0].abs().sum()) == 0
    named["model.layers.4.mlp.shared_experts.down_proj.weight_scale"][3] = math.nan
    why = eng._quar_bind(runner)
    assert why == eng.bound_why and "layer 4 shared: down bound nan" in why
    assert why.startswith("rank 0: the checkpoint's activation bound failed")
    monkeypatch.setattr(mk_engine, "_all_ranks", lambda ok: ok)
    eng._bind = lambda runner: why
    with pytest.raises(ValueError, match="layer 4 shared"):
        eng.warmup(runner)


def test_quar_bind_asserts_the_query_bound_on_the_indexer_layers_it_finds():
    """The bind's query bound reads the same weights: a latent projection
    scale large enough to overflow fails naming its layer and stage, and an
    indexer layer (one with an index pool) whose wq_b scale the engine does
    not hold fails by that parameter's name."""
    eng = mk_engine.MkEngine.__new__(mk_engine.MkEngine)
    eng.ops, eng.rank = {64: quar_op()}, 0
    eng.backbone = types.SimpleNamespace(config=GLM, start_layer=0, end_layer=5)
    eng.layer_pools = glm_pools(5, INDEXED)
    named = glm_weights()
    runner = types.SimpleNamespace(
        model=types.SimpleNamespace(
            named_parameters=lambda remove_duplicate=False: iter(named.items())
        ),
        vllm_config=types.SimpleNamespace(kv_transfer_config=None),
    )
    assert eng._quar_bind(runner) is None
    named["model.layers.2.self_attn.fused_qkv_a_proj.weight_scale"][9] = 1e33
    why = eng._quar_bind(runner)
    assert why.startswith("rank 0: the checkpoint's activation bound failed")
    assert "layer 2 attention: qkv_a bound" in why
    named["model.layers.2.self_attn.fused_qkv_a_proj.weight_scale"][9] = 1e-3
    eng.layer_pools = glm_pools(5, (*INDEXED, 4))
    why = eng._quar_bind(runner)
    assert "no model.layers.4.self_attn.indexer.wq_b.weight_scale" in why


def test_quar_bind_skips_the_bound_on_an_engine_without_a_checkpoint(monkeypatch):
    """With TPU_MK_QUAR_BOUND=0 the bind still notes the quarantine buckets and
    zeroes their rows, and reads no weight or config field for the bound, as
    a rehearsal's engine holds neither."""
    op = quar_op()
    op.args[0][0, 0] = 7
    eng = mk_engine.MkEngine.__new__(mk_engine.MkEngine)
    eng.ops, eng.rank = {64: op}, 0
    eng.backbone = types.SimpleNamespace(
        config=types.SimpleNamespace(hidden_size=6144, index_topk=2048),
        start_layer=0,
        end_layer=5,
    )
    runner = types.SimpleNamespace(
        model=types.SimpleNamespace(
            named_parameters=lambda remove_duplicate=False: iter(())
        ),
        vllm_config=types.SimpleNamespace(kv_transfer_config=None),
    )
    monkeypatch.setenv("TPU_MK_QUAR_BOUND", "0")
    assert eng._quar_bind(runner) is None
    assert eng.bound_why is None
    assert eng.quar_buckets == frozenset({64}) and int(op.args[0].abs().sum()) == 0


# ---------------------------------------------------------------- activation bound

GLM = types.SimpleNamespace(
    hidden_size=6144,
    intermediate_size=12288,
    moe_intermediate_size=2048,
    n_shared_experts=1,
    num_experts_per_tok=8,
    routed_scaling_factor=2.5,
    q_lora_rank=2048,
    qk_nope_head_dim=192,
)
# The layers of glm_weights that hold an indexer.
INDEXED = (0, 3)


def glm_pools(layers, indexed):
    """Each layer's KV pools as the bind finds them: an index pool on the
    layers in `indexed`."""
    return [
        types.SimpleNamespace(
            layer=li,
            pools={"nope": None, "rope": None}
            | ({"index": None} if li in indexed else {}),
        )
        for li in range(layers)
    ]


def glm_weights(layers=5, dense=3):
    """The engine's weights the bound reads, at the checkpoint's sizes of
    magnitude: norm gains near 0.2, scales near 1e-3."""
    named = {}
    for li in range(layers):
        p = f"model.layers.{li}."
        named[p + "post_attention_layernorm.weight"] = torch.full((6144,), 0.2)
        if li < dense:
            named[p + "mlp.gate_up_proj.weight_scale"] = torch.full((1536,), 1e-3)
            named[p + "mlp.down_proj.weight_scale"] = torch.full((384,), 1e-3)
            continue
        r = p + "mlp.experts.routed_experts."
        named[r + "w13_weight_scale_inv"] = torch.full((256, 1, 1, 256), 1e-3)
        named[r + "w2_weight_scale_inv"] = torch.full((256, 1, 1, 384), 1e-3)
        s = p + "mlp.shared_experts."
        named[s + "gate_up_proj.weight_scale"] = torch.full((256,), 1e-3)
        named[s + "down_proj.weight_scale"] = torch.full((384,), 1e-3)
    named.update(glm_query_weights(layers))
    return named


def glm_query_weights(layers=5, indexed=INDEXED):
    """The engine's weights the query bound reads, at the checkpoint's sizes
    of magnitude (gains below 1.4, scales near 1e-3, W_UK_T and the index
    key weights below 0.3), on this rank's shards: the q latent 2048 wide,
    q_b 16 heads of 256, W_UK_T 4 heads."""
    named = {}
    for li in range(layers):
        a = f"model.layers.{li}.self_attn."
        named[f"model.layers.{li}.input_layernorm.weight"] = torch.full((6144,), 0.2)
        named[a + "q_a_layernorm.weight"] = torch.full((2048,), 1.3)
        named[a + "fused_qkv_a_proj.weight_scale"] = torch.full((2624,), 1e-3)
        named[a + "q_b_proj.weight_scale"] = torch.full((4096,), 2e-3)
        named[a + "mla_attn.mla_attn.W_UK_T"] = torch.full(
            (4, 192, 512), 0.25, dtype=torch.bfloat16
        )
        if li in indexed:
            named[a + "indexer.wq_b.weight_scale"] = torch.full((4096,), 4e-3)
            named[a + "indexer.wk_weights_proj.weight"] = torch.full(
                (160, 6144), 0.05, dtype=torch.bfloat16
            )
    return named


def test_activation_inputs_read_each_layers_kinds_from_the_weights():
    named = glm_weights()
    named["model.layers.3.mlp.experts.routed_experts.w2_weight_scale_inv"][7] = 5e-3
    got = mk_engine.activation_inputs(named, GLM, range(5))
    assert sorted(got[0]) == ["dense"] and sorted(got[3]) == ["routed", "shared"]
    nw, sm, inter = got[3]["routed"]
    assert inter == 2048 and sm["down"] == pytest.approx(5e-3)
    assert nw == pytest.approx(0.2) and got[0]["dense"][2] == 12288
    del named["model.layers.4.mlp.shared_experts.down_proj.weight_scale"]
    with pytest.raises(ValueError, match="no model.layers.4.mlp.shared_experts"):
        mk_engine.activation_inputs(named, GLM, range(5))
    with pytest.raises(ValueError, match="layer 7: neither"):
        mk_engine.activation_inputs(
            {"model.layers.7.post_attention_layernorm.weight": torch.ones(4)},
            GLM,
            [7],
        )


def test_a_planted_bad_layer_raises_with_its_name():
    """The checkpoint's sizes of magnitude pass far under the limits; a routed
    gate scale 1e17 times larger raises naming layer 40, a NaN scale or an
    infinite gain raises naming its layer."""
    base = mk_engine.activation_inputs(glm_weights(), GLM, range(5))
    layers = {li: base[3 if li >= 3 else li] for li in range(78)}
    worst = MT.check_activation_bounds(layers, 6144, n_pick=8, route_max=2.5)
    assert worst[0] < 1e-10 and worst[1] is not None

    def planted(li, kind, q, value=None, scale=None):
        out = {k: dict(v) for k, v in layers.items()}
        nw, sm, inter = out[li][kind]
        sm = dict(sm)
        if q == "norm":
            nw = value
        else:
            sm[q] = value if value is not None else sm[q] * scale
        out[li][kind] = (nw, sm, inter)
        return out

    with pytest.raises(ValueError, match="layer 40 routed: gate bound"):
        MT.check_activation_bounds(planted(40, "routed", "gate", scale=1e17), 6144)
    with pytest.raises(ValueError, match="layer 5 shared: down bound nan"):
        MT.check_activation_bounds(planted(5, "shared", "down", math.nan), 6144)
    with pytest.raises(ValueError, match="layer 2 dense: gate"):
        MT.check_activation_bounds(planted(2, "dense", "norm", math.inf), 6144)


def test_query_inputs_read_each_layers_chain_from_the_weights():
    """The input norm's and q latent norm's gains, e4m3 scales times 448, the
    bf16 weights' largest values; the index stages on the indexed layers
    alone; a W_UK_T quantized on load times its scale. A parameter a layer's
    chain needs that the engine does not hold raises by name."""
    named = glm_query_weights()
    named["model.layers.3.self_attn.q_b_proj.weight_scale"][11] = 5e-3
    named["model.layers.3.self_attn.indexer.wk_weights_proj.weight"][7, 9] = -0.75
    got = mk_engine.query_inputs(named, range(5), INDEXED)
    gain, w = got[3]
    assert gain == {"input": pytest.approx(0.2), "q_a": pytest.approx(1.3)}
    assert w["q_b"] == pytest.approx(448 * 5e-3)
    assert w["qkv_a"] == pytest.approx(448 * 1e-3)
    assert w["uk"] == 0.25 and w["wk_weights"] == 0.75
    assert w["wq_b"] == pytest.approx(448 * 4e-3)
    assert sorted(got[1][1]) == ["q_b", "qkv_a", "uk"]
    uk = "model.layers.1.self_attn.mla_attn.mla_attn.W_UK_T"
    named[uk + "_scale"] = torch.full((4, 1, 512), 0.01)
    assert mk_engine.query_inputs(named, [1], ())[1][1]["uk"] == pytest.approx(0.0025)
    for gone in (
        "model.layers.4.self_attn.mla_attn.mla_attn.W_UK_T",
        "model.layers.0.self_attn.indexer.wq_b.weight_scale",
        "model.layers.2.self_attn.q_a_layernorm.weight",
    ):
        less = {k: v for k, v in named.items() if k != gone}
        with pytest.raises(ValueError, match=f"no {gone} among"):
            mk_engine.query_inputs(less, range(5), INDEXED)


def test_a_planted_query_stage_raises_with_its_layer_and_stage():
    """The checkpoint's sizes of magnitude pass far under bf16's limit; a q
    latent projection scale large enough to overflow raises naming layer 40
    and qkv_a; an infinite q latent gain, a NaN W_UK_T and a large wq_b scale
    raise naming q_b, query and index_q."""
    base = mk_engine.query_inputs(glm_query_weights(), range(5), INDEXED)
    layers = {li: base[3 if li % 2 else 1] for li in range(78)}
    worst = MT.check_query_bounds(layers, 6144, 2048, 192)
    assert worst[0] < 1e-25 and worst[1] is not None and worst[2] == "query"

    def planted(li, part, key, value):
        out = {k: (dict(g), dict(w)) for k, (g, w) in layers.items()}
        out[li][0 if part == "gain" else 1][key] = value
        return out

    with pytest.raises(ValueError, match="layer 40 attention: qkv_a bound"):
        MT.check_query_bounds(planted(40, "w", "qkv_a", 448 * 1e33), 6144, 2048, 192)
    with pytest.raises(ValueError, match="layer 7 attention: q_b bound inf"):
        MT.check_query_bounds(planted(7, "gain", "q_a", math.inf), 6144, 2048, 192)
    with pytest.raises(ValueError, match="layer 9 attention: query bound nan"):
        MT.check_query_bounds(planted(9, "w", "uk", math.nan), 6144, 2048, 192)
    with pytest.raises(ValueError, match="layer 11 attention: index_q bound"):
        MT.check_query_bounds(planted(11, "w", "wq_b", 448 * 1e34), 6144, 2048, 192)


def test_query_bound_stages_by_hand():
    """Each stage's bound, from the formula: the norms' L1 bounds times the
    largest weight, the absorbed query over the nope width plus the rotary
    columns' rotation, the index query rotated."""
    s = MT.ACT_SLACK
    b = MT.query_bound(
        {"input": 0.5, "q_a": 2.0},
        {"qkv_a": 3.0, "q_b": 5.0, "uk": 0.5, "wq_b": 7.0, "wk_weights": 11.0},
        H=8,
        q_lora=4,
        nope=6,
    )
    x_h, x_q = s * 8 * 0.5, s * 4 * 2.0
    assert b["qkv_a"] == pytest.approx(x_h * 3.0)
    assert b["q_b"] == pytest.approx(x_q * 5.0)
    assert b["query"] == pytest.approx(s * x_q * 5.0 * (6 * 0.5 + 2.0))
    assert b["index_q"] == pytest.approx(s * 2.0 * x_q * 7.0)
    assert b["index_kw"] == pytest.approx(x_h * 11.0)
    assert "index_q" not in MT.query_bound(
        {"input": 0.5, "q_a": 2.0}, {"qkv_a": 3.0, "q_b": 5.0, "uk": 0.5}, 8, 4, 6
    )


def test_exporting_connector_names_a_producer_or_an_offloading_tier():
    ns = types.SimpleNamespace
    assert mk_engine.exporting_connector(None) is None
    consumer = ns(
        kv_connector="TPURaidenConnector",
        kv_role="kv_consumer",
        kv_connector_extra_config={},
    )
    assert mk_engine.exporting_connector(consumer) is None
    producer = ns(kv_connector="TPURaidenConnector", kv_role="kv_producer")
    assert mk_engine.exporting_connector(producer) == "TPURaidenConnector (kv_producer)"
    multi = ns(
        kv_connector="TPUMultiConnector",
        kv_role="kv_consumer",
        kv_connector_extra_config={
            "connectors": [
                {"kv_connector": "TPURaidenConnector", "kv_role": "kv_consumer"},
                {"kv_connector": "TPURaidenOffloadingConnector", "kv_role": "kv_both"},
            ]
        },
    )
    assert mk_engine.exporting_connector(multi) == (
        "TPURaidenOffloadingConnector (kv_both) under TPUMultiConnector"
    )


def _fill_with_sum_live(sum_live, seq, qsl, stamp=7):
    from vllm_torchtpu.runner import mk_program as MP

    world, il, t, page, cap = 4, 4, 4, 256, 4096
    slots = {"S_RANK": 0, "S_WORLD": 1, "S_NREQ": 2, "S_NITILES": 3, "S_ROWS": 4}
    rows = 4 * len(seq)
    bt = np.arange(len(seq) * (cap // page), dtype=np.int32).reshape(len(seq), -1)
    g = MT.TableGeometry.for_cap(
        ctx_cap=cap, num_pages=int(bt.max()) + 2, page=page, dcp=world,
        interleave=il, member=0,
    )  # fmt: skip
    tb = MT.fill_tables(
        torch.tensor(seq, dtype=torch.int32), torch.tensor(qsl, dtype=torch.int32),
        torch.from_numpy(bt), rows, g,
    )  # fmt: skip
    if stamp is not None:
        tb["stamp"] = torch.tensor([stamp], dtype=torch.int32)
    spec = {"slots": slots, "req_words": 8, "share_row0": 0, "T": t,
            "world": world, "il": il, "member": 0, "ctx_cap": cap, "nl": [],
            "gscal": [], "trig": [], "grid_pt": 128, "dsa": {},
            "sum_live": sum_live}  # fmt: skip
    lens = {"sum_live": 8} if sum_live else {}
    cs = torch.zeros((cap, 64), dtype=torch.bfloat16)
    return tb, MP.fill(spec, tb, lens, cs)


def test_fill_lays_sum_live_as_the_steps_live_rows():
    seq = [100, 200, 300]
    qsl = [0, 4, 8, 12]
    tb, out = _fill_with_sum_live("sum_live", seq, qsl)
    got = out["sum_live"].tolist()
    assert got[0] == int(tb["live"][0]) == 4 * len(seq), got
    assert got[1] == 7 and got[2:] == [0] * 6, got
    assert out["sum_live"].dtype == torch.int32
    _, out = _fill_with_sum_live("sum_live", seq, qsl, stamp=MT.STAMP_MOD)
    assert out["sum_live"].tolist()[1] == 0x7FFFFFFF


def test_fill_refuses_a_quarantine_step_without_its_stamp():
    with pytest.raises(ValueError, match="stamp"):
        _fill_with_sum_live("sum_live", [100, 200], [0, 4, 8], stamp=None)


def test_fill_lays_no_sum_live_without_the_quarantine():
    _, out = _fill_with_sum_live(None, [100, 200], [0, 4, 8])
    assert "sum_live" not in out


# ---------------------------------------------------------------- the stamp


def test_stamps_are_positive_int32_never_0_and_wrap_to_1():
    got = [MT.stamp(n) for n in range(5)]
    assert got == [1, 2, 3, 4, 5]
    assert MT.STAMP_MOD == 0x7FFFFFFF == 2**31 - 1
    assert MT.stamp(MT.STAMP_MOD - 1) == 0x7FFFFFFF
    assert MT.stamp(MT.STAMP_MOD) == 1
    assert MT.stamp(2 * MT.STAMP_MOD + 4) == 5
    for n in (0, 1, MT.STAMP_MOD - 1, MT.STAMP_MOD, 3 * MT.STAMP_MOD - 1):
        s = MT.stamp(n)
        assert 0 < s <= 0x7FFFFFFF
        assert int(torch.tensor([s], dtype=torch.int32)) == s


def test_stage_1_passes_one_constant_stamp_operand(monkeypatch):
    """With stage 2 off every call of a quarantine bucket takes the same
    int32 [1] operand holding stamp 1, and no call count is kept."""
    g = gathered(union_rows(), quar_rows())
    eng = quar_engine(monkeypatch, g)
    eng.quar_stage2 = False
    ids = torch.zeros(64, dtype=torch.int32)
    for _ in range(3):
        eng._run(64, ids, ids, None)
    seen = eng.stamps_seen
    assert [int(s) for s in seen] == [1, 1, 1]
    assert len({id(s) for s in seen}) == 1
    assert seen[0].dtype == torch.int32 and seen[0].shape == (1,)
    assert eng.stamp_calls == {}


def test_each_call_of_a_quarantine_bucket_takes_a_fresh_stamp(monkeypatch):
    """With stage 2 on, consecutive calls take stamps 1, 2, 3, each in its own
    int32 [1] operand (a call in flight keeps its own); at the wrap the stamp
    goes from 0x7FFFFFFF to 1, never 0."""
    g = gathered(union_rows(), quar_rows())
    eng = quar_engine(monkeypatch, g)
    eng.quar_stage2 = True
    ids = torch.zeros(64, dtype=torch.int32)
    for _ in range(3):
        eng._run(64, ids, ids, None)
    seen = eng.stamps_seen
    assert [int(s) for s in seen] == [1, 2, 3]
    assert all(s.dtype == torch.int32 and s.shape == (1,) for s in seen)
    assert len({id(s) for s in seen}) == 3
    assert seen[0].data_ptr() != seen[1].data_ptr()
    eng.stamp_calls[64] = MT.STAMP_MOD - 1
    eng._run(64, ids, ids, None)
    eng._run(64, ids, ids, None)
    assert [int(s) for s in seen[3:]] == [0x7FFFFFFF, 1]
    assert eng.stamp_calls == {64: MT.STAMP_MOD + 1}


def test_a_bucket_without_the_quarantine_takes_no_stamp(monkeypatch):
    g = gathered(union_rows(), quar_rows())
    eng = quar_engine(monkeypatch, g)
    eng.quar_buckets = frozenset()
    calls = []
    eng.steps = {64: lambda *a: calls.append(a) or a[0]}
    eng._run(64, torch.zeros(64), torch.zeros(64), None)
    assert len(calls[0]) == 3 and eng.stamp_calls == {}


def test_run_step_hands_the_stamp_to_the_ops_tables(monkeypatch):
    from vllm_torchtpu import mk_envs as envs

    monkeypatch.setattr(envs, "TPU_MK_CUT_TABLE_CHECK", False)
    row_req = torch.tensor([0] * 4 + [-1] * 12, dtype=torch.int32)
    monkeypatch.setattr(MT, "fill_tables", lambda *a, **k: {"row_req": row_req})
    seen = []

    def op(backbone, h_cols, h_full, tables, scratch):
        seen.append(dict(tables))
        return h_full

    op.front = None

    step = types.SimpleNamespace(
        rows=16, geometry=None, backbone=_EntryBackbone(torch.ones((16, 8))),
        op=op, cols=(0, 4), check_acc=None, member=None, entry_test=True,
    )  # fmt: skip
    md = types.SimpleNamespace(seq_lens=None, query_start_loc=None, block_tables=None)
    st = torch.tensor([9], dtype=torch.int32)
    mk_engine.run_step(step, md, torch.zeros(16), torch.zeros(16), [], None, st)
    assert seen[-1]["stamp"] is st
    mk_engine.run_step(step, md, torch.zeros(16), torch.zeros(16), [])
    assert "stamp" not in seen[-1]
