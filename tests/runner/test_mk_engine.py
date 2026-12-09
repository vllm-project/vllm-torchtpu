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
"""Decode megakernel adapter: step admission, decline reasons, runtime tables.

The table checks run on a captured d127 step (TP16 DCP4, 32 requests x 4
verify rows, glm-mk-capture d127/128tok-c1-s0 rank 0: its attention metadata,
positions and scheduler view in data/mk_d127_128tok_c1s0.npz). CPU only.
"""

import contextlib
import dataclasses
import functools
import json
import os
import re
import types

import numpy as np
import pytest
import torch

from vllm_torchtpu.runner import mk_engine
from vllm_torchtpu.runner import mk_tables as MT

DATA = os.path.join(os.path.dirname(__file__), "data", "mk_d127_128tok_c1s0.npz")


@pytest.fixture(scope="module")
def cap():
    return dict(np.load(DATA))


def geometry(cap, member):
    return MT.TableGeometry.for_cap(
        ctx_cap=131072,
        num_pages=int(cap["num_pages"]),
        page=int(cap["page"]),
        dcp=int(cap["dcp"]),
        interleave=int(cap["interleave"]),
        member=member,
    )


def tables(cap, member, rows=128, seq=None, qsl=None):
    t = torch.from_numpy
    return MT.fill_tables(
        t(cap["seq_lens"] if seq is None else seq),
        t(cap["query_start_loc"] if qsl is None else qsl),
        t(cap["block_tables"]),
        rows,
        geometry(cap, member),
    )


def verify(n=32, ctx=86000):
    return [MT.ReqView(4, 3, False, ctx) for _ in range(n)]


def classify(reqs, **kw):
    args = dict(
        num_chunks=1,
        has_encoder=False,
        buckets=[128],
        runner_rows=sum(r.tokens for r in reqs),
        ctx_cap=131072,
        pads_rows=False,
    )
    args.update(kw)
    return MT.classify_step(reqs, **args)


# ---------------------------------------------------------------- admission


def test_captured_step_is_admitted(cap):
    reqs = [
        MT.ReqView(int(n), int(k), bool(c < p), int(s) + int(n))
        for n, k, c, p, s in zip(
            cap["sched_tokens"],
            cap["sched_drafts"],
            cap["num_computed_cpu"],
            cap["num_prompt"],
            cap["sched_computed"],
        )
    ]
    d = classify(reqs, runner_rows=128)
    assert (d.bucket, d.reason) == (128, "mk")
    # The scheduler's count is an upper bound of the real sequence lengths.
    assert all(r.ctx_upper >= s for r, s in zip(reqs, cap["seq_lens"][:32]))


@pytest.mark.parametrize(
    "reqs, kw, reason",
    [
        (verify(), {"num_chunks": 2}, "multi_chunk"),
        (verify(), {"has_encoder": True}, "encoder"),
        ([], {}, "empty"),
        ([MT.ReqView(256, 0, True, 4096)], {}, "prefill"),
        (verify(31) + [MT.ReqView(4, 0, True, 900)], {}, "mixed"),
        ([MT.ReqView(1, 0, False, 900)] * 32, {}, "no_draft"),
        (verify(31) + [MT.ReqView(3, 2, False, 900)], {}, "rows"),
        (verify(40), {}, "over_bucket"),
        (verify(24), {"runner_rows": 96}, "runner_bucket"),
        # The runner's 48-row bucket (9 to 12 requests) beside a 64-row arm.
        (verify(12), {"buckets": [64], "runner_rows": 48}, "runner_bucket"),
        (verify(31) + [MT.ReqView(4, 3, False, 131073)], {}, "ctx_cap"),
    ],
)
def test_decline_reasons(reqs, kw, reason):
    d = classify(reqs, **kw)
    assert d.bucket is None
    assert d.reason == reason


@pytest.mark.parametrize("dcp", [4, 16])
def test_replay_own_slots_are_the_engine_writer_rows(dcp):
    """mk_replay._own_slots names the (page, offset) the engine's DCP writer
    aims each owned row at, at the decode layout's DCP size."""
    from vllm_torchtpu.runner import mk_replay

    reqs, rpr, page, num_pages = 16, 4, 256, 5120
    seq = torch.tensor([9000 + 977 * q for q in range(reqs)], dtype=torch.int32)
    qsl = torch.arange(0, (reqs + 1) * rpr, rpr, dtype=torch.int32)
    pos = torch.cat([torch.arange(int(s) - rpr, int(s)) for s in seq])
    width = -(-131072 // (page * dcp))
    bt = torch.randint(0, 4 * num_pages, (reqs, width), dtype=torch.int32)
    step = {
        "fwd0/in/positions": pos,
        "attn_md/0/seq_lens": seq,
        "attn_md/0/block_tables": bt.reshape(-1),
    }
    for member in range(dcp):
        g = MT.TableGeometry.for_cap(
            ctx_cap=131072,
            num_pages=num_pages,
            page=page,
            dcp=dcp,
            interleave=4,
            member=member,
        )
        want = MT.engine_write_rows(seq, qsl, bt, reqs * rpr, g).tolist()
        got = [-1] * (reqs * rpr)
        for row, pg, off in mk_replay._own_slots(
            step, reqs * rpr, member, dcp, num_pages
        ):
            got[row] = pg * page + off
        assert got == want, member


def test_fewer_rows_than_bucket():
    # 31 requests: the runner pads 124 rows to its 128 bucket, which is built.
    assert classify(verify(31), runner_rows=128).bucket == 128
    # An op that pads rows itself takes a step the runner padded elsewhere.
    assert classify(verify(24), runner_rows=96, pads_rows=True).bucket == 128


def test_parse_rows_and_runner_bucket():
    assert mk_engine.parse_rows("160,128") == [128, 160]
    with pytest.raises(ValueError):
        mk_engine.parse_rows("130")
    assert mk_engine.padded_rows([16, 32, 64, 96, 128, 160], 124) == 128
    assert mk_engine.padded_rows([16, 32, 64, 96, 128, 160], 96) == 96


def _host_table(reqs, width, block=7):
    """The input batch's block tables, one a KV cache group: every entry
    `block`, so no admitted step writes block 0, the pools' zero page."""
    t = torch.full((reqs, width), block, dtype=torch.int32)
    return [types.SimpleNamespace(get_cpu_tensor=lambda: t)]


def test_engine_counts_declines_and_runs_admitted_steps(monkeypatch):
    """begin_step counts a decline at once; an admitted step is counted when
    try_forward runs its program."""
    eng = mk_engine.MkEngine.__new__(mk_engine.MkEngine)
    eng.rows, eng.ctx_cap, eng.op = [128], 131072, mk_engine.StandinOp()
    eng.ops = {128: eng.op}
    eng.enabled, eng.unbound, eng.log_every, eng.rank = True, None, 0, 0
    eng.counts, eng.decisions, eng.calls = {}, 0, {}
    eng.by_reqs, eng._step_reqs = {}, 0
    eng._pending = eng._force = None
    eng.compare = mk_engine.Compare()
    eng.readback_left, eng.readbacks = 0, []
    eng.readback_at, eng._pending_reqs = set(), 0
    eng.steps = {128: lambda ids, pos, scratch: ids * 0 + 7}
    eng.scratch, eng.md_layer = [], "L0"
    eng.geometry = MT.TableGeometry.for_cap(
        ctx_cap=131072, num_pages=4096, page=256, dcp=1, interleave=1, member=0
    )
    md = types.SimpleNamespace(
        query_start_loc=torch.zeros(49),
        seq_lens=torch.zeros(48),
        block_tables=torch.zeros(49152),
    )
    shapes = ((128,), (128,), (49,), (48,), (49152,))
    eng.warm_shapes = {128: shapes}
    ids = [f"r{i}" for i in range(32)]
    ib = types.SimpleNamespace(
        req_id_to_index={r: i for i, r in enumerate(ids)},
        num_computed_tokens_cpu=np.full(32, 86000),
        num_prompt_tokens=np.full(32, 83968),
        block_table=_host_table(32, 512),
    )
    runner = types.SimpleNamespace(
        input_batch=ib, num_tokens_paddings=[64, 96, 128, 160]
    )

    def sched(n_reqs):
        return types.SimpleNamespace(
            num_scheduled_tokens={r: 4 for r in ids[:n_reqs]},
            scheduled_spec_decode_tokens={r: [-1, -1, -1] for r in ids[:n_reqs]},
            scheduled_cached_reqs=types.SimpleNamespace(
                req_ids=ids[:n_reqs], num_computed_tokens=[86003] * n_reqs
            ),
            scheduled_new_reqs=[],
            scheduled_encoder_inputs={},
            total_num_scheduled_tokens=4 * n_reqs,
        )

    import vllm.forward_context as fc

    monkeypatch.setattr(
        fc,
        "get_forward_context",
        lambda: types.SimpleNamespace(attn_metadata={"L0": md}),
    )
    eng.begin_step(runner, sched(32), 1)
    x = torch.ones(128, dtype=torch.int32)
    out = eng.try_forward(runner, x, x, None, None)
    assert out is not None and int(out[0]) == 7
    eng.begin_step(runner, sched(24), 1)
    assert eng.try_forward(runner, x[:96], x[:96], None, None) is None
    eng.set_enabled(False)
    eng.begin_step(runner, sched(32), 1)
    assert eng.try_forward(runner, x, x, None, None) is None
    assert eng.counts == {"mk": 1, "mk_b128": 1, "runner_bucket": 1, "off": 1}
    assert eng.decisions == 3 and eng.calls == {128: 1}
    assert eng.by_reqs == {32: {"mk": 1, "off": 1}, 24: {"runner_bucket": 1}}


SERVED_PADDINGS = [4, 8, 16, 32, 64, 96, 112, 128, 160, 192, 256]


@pytest.mark.parametrize(
    "n, reason",
    [(n, "mk") for n in range(9, 17)]
    + [(n, "runner_bucket") for n in (1, 4, 8)]
    + [(n, "over_bucket") for n in (17, 24, 48)],
)
def test_the_64_row_module_alone_runs_nine_to_sixteen_requests(n, reason):
    """With TPU_MK_ENGINE_ROWS=64 and the served decode's token buckets (no
    derived list): 9 to 16 verify requests pad to 64 rows and run the op, 8
    or fewer stay on stock's smaller buckets, 17 or more on stock's larger
    ones (declined as over the bucket)."""
    reqs = verify(n)
    d = classify(
        reqs,
        buckets=[64],
        runner_rows=mk_engine.padded_rows(SERVED_PADDINGS, 4 * n),
        ctx_cap=1048576,
    )
    assert d.reason == reason and (d.bucket == 64) == (reason == "mk")


def test_the_derived_list_at_64_rows_keeps_stocks_list():
    """design 23.5's derived list with the 64-row op alone at about 20 ms
    keeps every stock entry under 64 (stock at 32 rows is 18.49 ms), so the
    list is stock's; TPU_MK_ENGINE_BUCKETS=derived would only add the cap at
    16 requests."""
    kept, why = MT.derived_buckets(SERVED_PADDINGS, [64], MT.STOCK_D127_MS, {64: 20.0})
    assert kept == SERVED_PADDINGS
    assert why[32].startswith("kept: stock 18.49 ms < op at b64 20.00 ms")


# ---------------------------------------------------------------- tables


def newlatent_tables_ref(ctx, T, ptab, rank, world, il, cpage, cap, units):
    """serving-roofline bottomup/templates/qsa_newkv.newlatent_tables, as written."""

    def dcp_owned(n):
        cyc = world * il
        return (n // cyc) * il + min(max(n % cyc - rank * il, 0), il)

    nltok, nlrow, nlru, nlrl, nliu, nlil = ([0] * cap for _ in range(6))
    rr, ir = [], []
    n = 0
    for q, cq in enumerate(int(x) for x in ctx):
        for j in range(T):
            p = cq + j
            if ((p % (world * il)) // il) != rank:
                continue
            i = dcp_owned(p)
            page = int(ptab[q, i // cpage])
            slot = i % cpage
            nltok[n], nlrow[n] = q * T + j, page * cpage + slot
            r = page * (cpage // 8) + slot // 8
            if r not in rr:
                rr.append(r)
            nlru[n], nlrl[n] = rr.index(r), slot % 8
            t = page * 2 + slot // 128
            if t not in ir:
                ir.append(t)
            nliu[n], nlil[n] = ir.index(t), slot % 128
            n += 1
    pad = lambda v, k, x=0: np.asarray(v + [x] * (k - len(v)), np.int32)  # noqa: E731
    nln = np.zeros((8,), np.int32)
    nln[0], nln[1], nln[2] = n, len(rr), len(ir)
    return {
        "nln": nln,
        "nltok": pad(nltok[:n], cap),
        "nlrow": pad(nlrow[:n], cap, -1),
        "nlru": pad(nlru[:n], cap),
        "nlrl": pad(nlrl[:n], cap),
        "nliu": pad(nliu[:n], cap),
        "nlil": pad(nlil[:n], cap),
        "nlrr": pad(rr, units),
        "nlir": pad(ir, units),
    }


def ptab_ref(cap, member, R=32):
    """decode_mla.page_table's rule over the engine's block table."""
    g = geometry(cap, member)
    cyc = g.dcp * g.interleave
    bt = cap["block_tables"].reshape(cap["seq_lens"].shape[0], -1) % g.num_pages
    out = np.zeros((R, g.width), np.int32)
    for q in range(R):
        n = int(cap["seq_lens"][q])
        owned = (n // cyc) * g.interleave + min(
            max(n % cyc - member * g.interleave, 0), g.interleave
        )
        vp = -(-owned // g.page)
        out[q, :vp] = bt[q, :vp]
    return out


@pytest.mark.parametrize("member", [0, 1, 2, 3])
def test_tables_equal_reference_on_captured_step(cap, member):
    tb = {k: v.numpy() for k, v in tables(cap, member).items()}
    ctx = cap["seq_lens"][:32] - 4
    assert np.array_equal(tb["ctx"], ctx)
    # Each row's position is the one the runner fed the captured step.
    assert np.array_equal(tb["row_pos"], cap["positions"])
    assert np.array_equal(tb["row_req"], np.arange(128) // 4)
    assert np.array_equal(tb["live"][:4], [128, 32, member, 4])
    ptab = ptab_ref(cap, member)
    assert np.array_equal(tb["ptab"], ptab)
    ref = newlatent_tables_ref(ctx, 4, ptab, member, 4, 4, 256, 128, 128)
    for k, v in ref.items():
        assert np.array_equal(tb[k], v), k


def test_page_writes_equal_engine_writer(cap):
    """Over the four members every row is written exactly once, at the pool
    row the engine's DCP writer aims it at."""
    t = torch.from_numpy
    written = np.zeros(128, np.int32)
    for member in range(4):
        g = geometry(cap, member)
        tb = tables(cap, member)
        eng = MT.engine_write_rows(
            t(cap["seq_lens"]),
            t(cap["query_start_loc"]),
            t(cap["block_tables"]),
            128,
            g,
        )
        n = int(tb["nln"][0])
        mine = np.full(128, -1)
        mine[tb["nltok"][:n].numpy()] = tb["nlrow"][:n].numpy()
        assert np.array_equal(mine, eng.numpy())
        written[tb["nltok"][:n].numpy()] += 1
        counts = MT.check_counts(tb, t(cap["positions"]), eng).tolist()
        assert counts[:5] == [1, 128, 0, 0, 0]
    assert (written == 1).all()


def test_check_counts_flag_a_wrong_position(cap):
    t = torch.from_numpy
    g = geometry(cap, 0)
    tb = tables(cap, 0)
    eng = MT.engine_write_rows(
        t(cap["seq_lens"]), t(cap["query_start_loc"]), t(cap["block_tables"]), 128, g
    )
    pos = cap["positions"].copy()
    pos[5] += 1
    counts = MT.check_counts(tb, t(pos), eng).tolist()
    assert counts[2] == 1 and counts[4] == 1


def test_dead_rows_write_nothing(cap):
    """31 live requests in the 128 bucket: the last 4 rows are padding."""
    seq = cap["seq_lens"].copy()
    qsl = cap["query_start_loc"].copy()
    qsl[32:] = 124
    for member in range(4):
        tb = {k: v.numpy() for k, v in tables(cap, member, seq=seq, qsl=qsl).items()}
        assert (tb["row_req"][124:] == -1).all() and (tb["row_pos"][124:] == 0).all()
        assert (tb["ptab"][31] == 0).all() and tb["ctx"][31] == 0
        n = int(tb["nln"][0])
        assert (tb["nltok"][:n] < 124).all() and (tb["nlrow"][n:] == -1).all()
        assert tb["live"][0] == 124 and tb["live"][1] == 31


@pytest.mark.parametrize("ordered", [False, True])
def test_table_graph_lowers_on_tpu_terms(cap, ordered):
    """The tables trace to ops the TPU lowering takes: every integer value is
    int32 except a scatter's index, every concatenation joins one dtype, and
    every gather takes one index tensor (a mixed-dtype multi-index gather
    lowers to a concatenate the TPU export rejects). Under the share order
    too: the step laid in slot order and its output rows put back."""
    from torch.fx.experimental.proxy_tensor import make_fx

    g = geometry(cap, 1)

    def step(seq, qsl, bt, pos, order, out):
        if ordered:
            _ids, pos, seq, qsl, bt = MT.permute_step(
                order, pos, pos, seq, qsl, bt, 128
            )
        tb = MT.fill_tables(seq, qsl, bt, 128, g)
        er = MT.engine_write_rows(seq, qsl, bt, 128, g)
        if ordered:
            out = MT.restore_rows(out, order, 128)
        return MT.check_counts(tb, pos, er), out, *tb.values()

    t = torch.from_numpy
    order = _mixed_step(cap)[2]
    gm = make_fx(step)(
        t(cap["seq_lens"]),
        t(cap["query_start_loc"]),
        t(cap["block_tables"]),
        t(cap["positions"]),
        t(MT.order_operand(order, 32)),
        torch.zeros((128, 16), dtype=torch.bfloat16),
    )
    aten = torch.ops.aten
    for node in gm.graph.nodes:
        if node.op != "call_function":
            continue
        val = node.meta.get("val")
        if isinstance(val, torch.Tensor) and val.dtype == torch.int64:
            for user in node.users:
                assert (
                    user.target in (aten.scatter.src, aten.scatter.value)
                    and user.args[2] is node
                ), (
                    node,
                    user,
                )
        if node.target == aten.cat.default:
            dtypes = {x.meta["val"].dtype for x in node.args[0]}
            assert len(dtypes) == 1, (node, dtypes)
        if node.target == aten.index.Tensor:
            assert sum(i is not None for i in node.args[1]) == 1, node


def patch_own_ref(ctx, T, member, world, il, cap, nltok, n, live):
    """serving-roofline decode_mla.patch_tables under the own group
    (qsa_newkv.patch_own_layout over each owned token's request and its place
    among the request's positions this member owns), as written."""

    def owner(p):
        return (p % (world * il)) // il

    nlgj, nlgr, nlgq, nlgqs = (np.zeros(cap, np.int32) for _ in range(4))
    nlgs = np.full(4 * cap, -1, np.int32)
    groups = {}
    for k in range(n):
        q, jj = divmod(int(nltok[k]), T)
        assert q < live
        mine = [int(ctx[q]) + j for j in range(T) if owner(int(ctx[q]) + j) == member]
        b = mine.index(int(ctx[q]) + jj)
        nlgj[k], nlgr[k] = k, q << 2 | b
        groups.setdefault(q, {})[b] = k
    ns = 0
    for g_, (q, mem) in enumerate(groups.items()):
        nlgq[g_] = q
        j0 = mem.get(0, -1)
        if len(mem) == 4 and j0 % 4 == 0 and all(mem[b] == j0 + b for b in range(4)):
            nlgqs[g_] = j0
        else:
            nlgqs[g_] = cap + ns
            for b, j in mem.items():
                nlgs[4 * ns + b] = j
            ns += 1
    return {
        "nlgn": np.array([len(groups), n, ns], np.int32),
        "nlgj": nlgj,
        "nlgr": nlgr,
        "nlgq": nlgq,
        "nlgqs": nlgqs,
        "nlgs": nlgs,
    }


def _partial(cap, live, rows_live=None):
    """The captured step with its first `live` requests scheduled (and
    `rows_live` rows in all, default 4 a request): the runner's padding."""
    seq = cap["seq_lens"].copy()
    qsl = cap["query_start_loc"].copy()
    n = 4 * live if rows_live is None else rows_live
    qsl[live + 1 :] = n
    return seq, qsl


@pytest.mark.parametrize("live", [32, 20, 1])
@pytest.mark.parametrize("member", [0, 1, 2, 3])
def test_own_patch_tables_equal_reference(cap, member, live):
    """The own-token patch tables on the captured step, a partial step and a
    step with one request: equal to the builder's rule, groups for live
    requests only, every owned token patched."""
    seq, qsl = _partial(cap, live)
    tb = {k: v.numpy() for k, v in tables(cap, member, seq=seq, qsl=qsl).items()}
    ctx = cap["seq_lens"][:32] - 4
    n = int(tb["nln"][0])
    ref = patch_own_ref(ctx, 4, member, 4, 4, 128, tb["nltok"], n, live)
    for k, v in ref.items():
        assert np.array_equal(tb[k], v), k
    ng = int(tb["nlgn"][0])
    assert (tb["nlgq"][:ng] < live).all() and ng <= live
    assert int(tb["nlgn"][1]) == n and ng >= (n + 3) // 4


def test_fill_puts_patch_counts_in_the_patching_kinds_only(cap):
    """`fill` writes the patch tables and counts for the kinds the spec lists
    as patching and leaves the other kinds' count words 3-5 nought."""
    from vllm_torchtpu.runner import mk_program as MP

    tb = tables(cap, 2)
    names = {}
    for p in ("nl_t0_nl", "nl_t1_nl"):
        for k in ("n", "tok", "row", "ru", "rl", "rr", "iu", "il", "ir"):
            names[f"{p}{k}"] = 128 if k != "n" else 8
    for k in ("gj", "gr", "gq", "gqs", "gs"):
        names[f"nl_t1_nl{k}"] = 512 if k == "gs" else 128
    spec = {
        "slots": {},
        "T": 4,
        "world": 4,
        "il": 4,
        "member": 2,
        "ctx_cap": 131072,
        "nl": ["nl_t0_nl", "nl_t1_nl"],
        "nl_patch": ["nl_t1_nl"],
        "gscal": [],
        "trig": [],
        "grid_pt": 128,
        "dsa": {},
    }
    cs = torch.zeros((131072, 64), dtype=torch.bfloat16)
    out = MP.fill(spec, tb, names, cs)
    assert out["nl_t0_nln"][3:].tolist() == [0] * 5
    assert out["nl_t1_nln"][:3].tolist() == tb["nln"][:3].tolist()
    assert out["nl_t1_nln"][3:6].tolist() == tb["nlgn"].tolist()
    for k in ("gj", "gr", "gq", "gqs", "gs"):
        assert torch.equal(out[f"nl_t1_nl{k}"], tb[f"nl{k}"]), k
    assert "nl_t0_nlgr" not in out


@pytest.mark.parametrize("live", [32, 20, 9])
@pytest.mark.parametrize("member", [0, 1, 2, 3])
def test_fill_lays_the_second_rounds_scalars_every_step(cap, member, live):
    """`fill` lays a DSA kind's second-round scalars (dsa2_<kind>_scal) every
    step as the rows item's without the picks segment: the member, the group
    and the share's live rows, nought on a share with no live request; a kind
    the build lays no second round for gets none. The cut op's bind keeps them
    out of its static tables (MP.WRAPPER_STEP_TABLE)."""
    from vllm_torchtpu.runner import mk_program as MP

    seq, qsl = _partial(cap, live)
    tb = tables(cap, member, seq=seq, qsl=qsl)
    slots = {"S_RANK": 0, "S_WORLD": 1, "S_NREQ": 2, "S_NITILES": 3, "S_ROWS": 4,
             "R_ROW0": 0, "R_CTX": 1, "R_NEW": 2, "R_ITILE0": 3, "R_NITILES": 4,
             "R_CTAB": 5}  # fmt: skip
    kind = {"ireq": 8, "ct_cap": 512, "itiles_cap": 64, "kg": 4096, "cpage": 256,
            "share_pos": member, "irows": 32, "orows": 8, "a2a": False,
            "picks": True, "own_scan": True, "itrip": 1}  # fmt: skip
    spec = {
        "slots": slots,
        "req_words": 8,
        "share_row0": 5,
        "T": 4,
        "world": 4,
        "il": 4,
        "member": member,
        "ctx_cap": 131072,
        "nl": [],
        "gscal": [],
        "trig": [],
        "grid_pt": 128,
        "dsa": {
            c: dict(kind, prefix_i=f"dsai_{c}", prefix_m=f"dsam_{c}",
                    prefix_r=f"dsar_{c}")
            for c in ("t0", "t2")
        },
    }  # fmt: skip
    lens = {}
    for c in ("t0", "t2"):
        for p in ("dsai", "dsam", "dsar"):
            lens[f"{p}_{c}_scal"] = 8
        for k in ("req", "itile", "pgt"):
            lens[f"dsai_{c}_{k}"] = 1
    lens["dsa2_t2_scal"] = 8
    cs = torch.zeros((131072, 64), dtype=torch.bfloat16)
    out = MP.fill(spec, tb, lens, cs)
    rows = 4 * max(0, min(8, live - 8 * member))
    got = out["dsa2_t2_scal"].tolist()
    assert got == [member, 4, 0, 0, rows, 0, 0, 0]
    r = out["dsar_t2_scal"].tolist()
    assert r[5] == member * 32 and r[:5] == got[:5]
    assert out["dsai_t2_scal"].tolist()[4] == rows
    assert "dsa2_t0_scal" not in out
    for n in ("dsa2_t2_scal", "dsa2_t1~t1_scal#p3"):
        assert MP.WRAPPER_STEP_TABLE.match(n.partition("#p")[0])
    for n in ("dsar_t2_scal", "dsam_t2_scal", "dsai_t2_scal", "mla_t2_gcodes"):
        assert not MP.WRAPPER_STEP_TABLE.match(n)


# ------------------------------------------------- the front graph by rank

# The b64 export's step at TP16 DCP4 (rows 64, 16 requests of 4 rows): rank r
# is DCP member r % 4 and holds index share r // 4 of 4 requests, for the DSA
# kinds t0 and t2. Slots are qsa_cfg's, table lengths the export's sidecar's.
FRONT_SLOTS = {"R_CTAB": 10, "R_CTX": 1, "R_GNEW": 7, "R_INEW": 8, "R_ITILE0": 4,
               "R_NEW": 2, "R_NITILES": 5, "R_NOWN": 6, "R_PTAB": 9, "R_ROW0": 0,
               "R_SLOT": 3, "R_SOFF": 11, "R_SROWS": 12, "S_NITILES": 3,
               "S_NREQ": 2, "S_RANK": 0, "S_ROWS": 4, "S_SROWS": 5,
               "S_WORLD": 1}  # fmt: skip
FRONT_NL = ("t0", "t1", "t2", "t3", "t1~t1")
FRONT_DSA = ("t0", "t2")
FRONT_H = 64


def _front_spec(rank, form):
    """The fill spec of the kept form (k5: each kind's units table), of the
    second round as the wrapper lays it (mg: no prefix_2, the build's static
    table replaced at bind) or as a builder step table (prefix_2)."""
    dsa = {}
    for c in FRONT_DSA:
        d = {"prefix_i": f"dsai_{c}", "prefix_m": f"dsam_{c}",
             "prefix_r": f"dsar_{c}", "ireq": 4, "ct_cap": 1024,
             "itiles_cap": 512, "kg": 2048, "cpage": 256, "share_pos": rank // 4,
             "irows": 16, "orows": 4, "a2a": True, "picks": True, "gcap": 64,
             "own_scan": True, "itrip": 2}  # fmt: skip
        if form == "k5":
            d["kunit"] = dict(KUNIT_64)
        if form == "prefix_2":
            d["prefix_2"] = f"dsa2_{c}"
        dsa[c] = d
    return {"rows": 64, "reqs": 16, "T": 4, "world": 4, "ctx_cap": 131072,
            "il": 4, "grid_pt": 128, "dsa": dsa,
            "nl": [f"nl_{c}_nl" for c in FRONT_NL],
            "nl_patch": [f"nl_{c}_nl" for c in FRONT_NL], "gscal": [],
            "trig": list(FRONT_NL), "slots": FRONT_SLOTS, "req_words": 16,
            "share_row0": 6, "member": rank % 4,
            "idst": {f"dsai_{c}_idst": {"rows": 64, "cpage": 256}
                     for c in FRONT_DSA}}  # fmt: skip


def _front_lens(form):
    lens = {}
    for c in FRONT_NL:
        for k in ("n", "tok", "row", "ru", "rl", "rr", "iu", "il", "ir",
                  "gj", "gr", "gq", "gqs", "gs"):  # fmt: skip
            lens[f"nl_{c}_nl{k}"] = {"n": 8, "gs": 256}.get(k, 64)
    for c in FRONT_DSA:
        for k, n in (("scal", 8), ("req", 64), ("itile", 2048), ("pgt", 4096)):
            lens[f"dsai_{c}_{k}"] = n
        lens[f"dsam_{c}_scal"] = lens[f"dsar_{c}_scal"] = 8
        if form == "k5":
            lens[f"dsai_{c}_kunit"] = 1032
        else:
            lens[f"dsa2_{c}_scal"] = 8
    return lens


class _FrontBackbone:
    """The backbone's embedding and first input norm as plain ops."""

    def __init__(self):
        self.layers = [types.SimpleNamespace(input_layernorm=lambda x: x * 2.0)]

    def embed_input_ids(self, ids):
        cols = torch.arange(FRONT_H, dtype=torch.float32)
        return (ids.to(torch.float32)[:, None] + cols[None, :]).to(torch.bfloat16)


def _front_op(spec, lens, names):
    """A cut op whose front is CutOp's (the fill, the entry rows, the
    operands) with every fill table an operand, the res rows, the carried
    gather and res.normed as entry rows, and the custom op itself a stand-in
    that keeps the operands it is given (`seen`)."""
    from vllm_torchtpu.runner import mk_program as MP

    op = object.__new__(MP.CutOp)
    n, bf = spec["rows"] // 16, torch.bfloat16
    op.spec, op.table_lens, op.cos_sin_pack = spec, lens, 1
    op.exit, op.carried_short, op.carried_plant, op.xn_pos = "normed", None, {1}, 2
    op.roles = [
        ("res", "rows", "res", (n, FRONT_H), bf),
        ("carried", "carried", "o", (2, spec["rows"], FRONT_H), bf),
        ("xn", "act", "normed", (n, FRONT_H), bf),
    ] + [(nm, "table", None, None, None) for nm in names]
    op.args = [None] * len(op.roles)
    op.writes_back, op.out_pos, op.pair = [], {"o": 0}, ("o",)

    def custom(xs):
        op.seen = list(xs)
        return [xs[0]]

    op.op = custom
    return op


def _front_run(
    cap,
    rank,
    form,
    trace,
    seqs=None,
    width=None,
    order=None,
    spec_fn=None,
    stamp=None,
    entry_test=False,
    **geo,
):
    """The step's front graph (mk_engine.run_step through the cut op's
    operands) on the captured step's first 9 requests: traced (`trace`) to
    its code and constants after dead code goes, as dynamo hands the graph to
    the backend, or run, to the operands by name. `seqs` and `width` lay the
    attention metadata for that many request slots (the engine's
    --max-num-seqs) and block table entries a request instead of the
    captured step's 48 and 1024; `order` is the step's order operand
    (mk_tables.order_operand), `spec_fn` the fill spec by rank and form
    (_front_spec where None); `stamp` the call's stamp operand (the row
    quarantine's sum_live word 1) and `entry_test` layer 0's entry test, whose
    mask comes back as "entry"; `geo` replaces fields of the table
    geometry."""
    from torch.fx.experimental.proxy_tensor import make_fx

    from vllm_torchtpu.runner import mk_program as MP

    t = torch.from_numpy
    cpu = torch.device("cpu")
    spec, lens = (spec_fn or _front_spec)(rank, form), _front_lens(form)
    g = dataclasses.replace(geometry(cap, rank % 4), **geo)
    seq, qsl = _partial(cap, 9)
    bt = cap["block_tables"].reshape(len(seq), -1)
    n, w = seqs or len(seq), width or bt.shape[1]
    seq, qsl, bt = seq[:n], qsl[: n + 1], np.ascontiguousarray(bt[:n, :w]).reshape(-1)
    args = [t(seq), t(qsl), t(bt)]
    cs = torch.randn((131072, 64), generator=torch.Generator().manual_seed(3))
    tb = MT.fill_tables(*args, 64, g)
    if order is not None and len(order) > 32:
        tb["share_bounds"] = t(np.asarray(order[32:], np.int32))
    if spec.get("sum_live"):
        lens[spec["sum_live"]] = 8
    st = None if stamp is None else torch.tensor([stamp], dtype=torch.int32)
    if st is not None:
        tb["stamp"] = st
    names = sorted(MP.fill(spec, tb, lens, cs))
    op = _front_op(spec, lens, names)
    # (the engine's columns of the rank, which no op reads)
    cols = (rank * FRONT_H // 16, (rank + 1) * FRONT_H // 16)

    def front(seq, qsl, bt, ids, pos, check_acc, member, rank_words, cos_sin, *od):
        op.rank_words, op.cos_sin = rank_words, cos_sin
        step = types.SimpleNamespace(rows=64, geometry=g, backbone=_FrontBackbone(),
                                     op=op, cols=cols, check_acc=check_acc,
                                     member=member, entry_test=entry_test)  # fmt: skip
        md = types.SimpleNamespace(seq_lens=seq, query_start_loc=qsl, block_tables=bt)
        o_in = od[0] if order is not None else None
        s_in = od[-1] if stamp is not None else None
        out = mk_engine.run_step(step, md, ids, pos, [], o_in, s_in)
        if entry_test:
            out, entry = out
            return [out, check_acc] + op.seen + [entry]
        return [out, check_acc] + op.seen

    ins = (
        args
        + [
            torch.arange(64, dtype=torch.int32) * 7 + 3,
            t(cap["positions"][:64].copy()),
            torch.zeros(8, dtype=torch.int32),
            MT.member_operand(g, cpu),
            MP.rank_operand(spec, rank * 4, cpu),
            cs,
        ]
        + ([] if order is None else [t(np.asarray(order, np.int32))])
        + ([] if st is None else [st])
    )
    if not trace:
        got = front(*ins)
        keys = ["out", "check"] + [r[0] for r in op.roles]
        return dict(zip(keys + (["entry"] if entry_test else []), got))
    gm = make_fx(front)(*ins)
    gm.graph.eliminate_dead_code()
    gm.recompile()
    # (make_fx keeps a tensor constant as a buffer of the module, older
    # releases as a plain attribute)
    held = {**vars(gm), **dict(gm.named_buffers())}
    consts = [
        (k, v.dtype, tuple(v.shape), v.tolist())
        for k, v in sorted(held.items())
        if k.startswith("_tensor_constant") and isinstance(v, torch.Tensor)
    ]
    return gm.code, consts


@pytest.mark.parametrize("form", ["k5", "mg", "prefix_2"])
def test_front_graph_is_one_graph_across_ranks(cap, form, monkeypatch):
    """The step's front graph (the tables, the table check, the fill, the
    entry rows and the operands up to the cut op) traces to one graph,
    constants included, on ranks of every DCP member and index share, for
    the kept form's fill (K5), the second round's as the wrapper lays it (MG)
    and as a builder step table (prefix_2): a rank's member, row share and
    index shares reach it in its operands only (MT.member_operand,
    MP.rank_operand). The ranks' programs meet in the embedding's all-reduce;
    a graph that differs by rank lets the compiler lay each rank's program
    apart (MG's share-0 ranks had one sync flag fewer than the others, and
    the step never got past its all-reduce). The values are the rank's own:
    the member, the share's live rows, its picks segment, its trig rows and
    its res rows."""
    import vllm.distributed

    from vllm_torchtpu.runner import mk_program as MP

    monkeypatch.setattr(MP, "check_bases", lambda names, xs: None)
    monkeypatch.setattr(
        vllm.distributed,
        "tensor_model_parallel_all_gather",
        lambda x, dim=0: torch.cat([x] * 16, dim),
    )
    ref = _front_run(cap, 0, form, trace=True)
    for rank in (1, 4, 6, 11, 15):
        assert _front_run(cap, rank, form, trace=True) == ref, rank
    h = _FrontBackbone().embed_input_ids(torch.arange(64, dtype=torch.int32) * 7 + 3)
    for rank in (0, 3, 4, 9, 14):
        mem, share = rank % 4, rank // 4
        got = _front_run(cap, rank, form, trace=False)
        assert got["check"].tolist() == [1, 36, 0, 0, 0, 0, 0, 0]
        # 9 live requests: shares of 4, 4, 1 and 0
        rows = 4 * max(0, min(4, 9 - 4 * share))
        for c in FRONT_DSA:
            i = got[f"dsai_{c}_scal"].tolist()
            want = (mem, 4, rows // 4, rows, 16 * share)
            assert (i[0], i[1], i[2], i[4], i[6]) == want
            r = got[f"dsar_{c}_scal"].tolist()
            assert r == [mem, 4, 0, 0, rows, 0, 16 * share, 0]
            m = got[f"dsam_{c}_scal"].tolist()
            assert m == [mem, 4, 0, 0, max(0, min(4, rows - 4 * mem)), 0, 0, 0]
            if form == "k5":
                assert f"dsa2_{c}_scal" not in got
            else:
                assert got[f"dsa2_{c}_scal"].tolist() == [mem, 4, 0, 0, rows, 0, 0, 0]
            tr = got["mla_t0_trc"][16 * share : 16 * share + 16]
            assert torch.equal(got[f"dsai_{c}_trc"], tr)
        assert torch.equal(got["res"][:4], h[4 * rank : 4 * rank + 4])
        assert torch.equal(got["xn"][:4], (h * 2.0)[4 * rank : 4 * rank + 4])


def _quar_spec(rank, form):
    """_front_spec with the row quarantine's step table (sum_live)."""
    return {**_front_spec(rank, form), "sum_live": "quar_live"}


@pytest.mark.parametrize("form", ["k5", "mg"])
def test_quarantine_front_graph_is_one_graph_across_ranks_and_stamps(
    cap, form, monkeypatch
):
    """Under the row quarantine (layer 0's entry test, and the sum_live step
    table holding the step's live rows and the call's stamp) the step's front
    graph traces to one graph, constants included, on ranks of every DCP
    member and index share and at every stamp: stage 2's per-call stamp and
    stage 1's constant one reach the cut op only through the stamp operand
    the fill lays into sum_live, so no rank and no call compiles a front piece
    of its own, and the op's operands carry no rank or stamp as a constant of
    the graph. The control: the same front with the rank folded into sum_live
    as a constant traces to a graph that differs by rank."""
    import vllm.distributed

    from vllm_torchtpu.runner import mk_program as MP

    monkeypatch.setattr(MP, "check_bases", lambda names, xs: None)
    monkeypatch.setattr(
        vllm.distributed,
        "tensor_model_parallel_all_gather",
        lambda x, dim=0: torch.cat([x] * 16, dim),
    )

    def run(rank, stamp, trace=True):
        return _front_run(
            cap, rank, form, trace, spec_fn=_quar_spec, stamp=stamp, entry_test=True
        )

    ref = run(0, 1)
    for rank, stamp in ((1, 1), (4, 2), (6, 1), (11, 0x7FFFFFFF), (15, 5)):
        assert run(rank, stamp) == ref, (rank, stamp)
    assert _front_run(cap, 0, form, trace=True) != ref
    # 9 live requests of 4 rows each
    for rank, stamp in ((0, 1), (9, 0x7FFFFFFF)):
        got = run(rank, stamp, trace=False)
        assert got["quar_live"].tolist() == [36, stamp, 0, 0, 0, 0, 0, 0]
        assert got["quar_live"].dtype == torch.int32
        assert got["entry"].tolist() == [0] * 64

    fill = MP.fill
    folded = {"rank": 0}

    def fill_folding_the_rank(spec, tables, lens, *a, **k):
        out = fill(spec, tables, lens, *a, **k)
        out["quar_live"] = out["quar_live"] + torch.tensor(
            [folded["rank"]] * 8, dtype=torch.int32
        )
        return out

    monkeypatch.setattr(MP, "fill", fill_folding_the_rank)
    planted = run(0, 1)
    folded["rank"] = 4
    assert run(4, 1) != planted


def test_front_graph_settings_are_the_ones_it_traces(cap, monkeypatch):
    """What MK_IDENTITY's front_settings name reaches the traced front graph:
    the request slots (the engine's --max-num-seqs), the block table entries
    a request, the table geometry and the table check. The KV fold, its wire,
    the DCP identity, the recompute warm-up and the step record do not
    (MK_FRONT_NOT_TRACED)."""
    import vllm.distributed

    from vllm_torchtpu.runner import mk_program as MP

    monkeypatch.setattr(MP, "check_bases", lambda names, xs: None)
    monkeypatch.setattr(
        vllm.distributed,
        "tensor_model_parallel_all_gather",
        lambda x, dim=0: torch.cat([x] * 16, dim),
    )
    for name in mk_engine.MK_FRONT_NOT_TRACED:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("TPU_MK_CUT_TABLE_CHECK", raising=False)
    ref = _front_run(cap, 0, "mg", trace=True)
    assert _front_run(cap, 0, "mg", trace=True, seqs=32) != ref
    assert _front_run(cap, 0, "mg", trace=True, width=512) != ref
    g = geometry(cap, 0)
    assert _front_run(cap, 0, "mg", trace=True, num_pages=g.num_pages - 64) != ref
    monkeypatch.setenv("TPU_MK_CUT_TABLE_CHECK", "0")
    assert _front_run(cap, 0, "mg", trace=True) != ref
    monkeypatch.delenv("TPU_MK_CUT_TABLE_CHECK")
    values = {
        "TPU_RAIDEN_GLM_DCP_FOLD": "4",
        "TPU_RAIDEN_GLM_DCP_FOLD_WIRE": "lane",
        "TPU_RAIDEN_GLM_DCP_IDENTITY": "1",
        "VLLM_TPU_STEP_RECORD": "100",
    }
    assert sorted(values) == sorted(mk_engine.MK_FRONT_NOT_TRACED)
    for name, value in values.items():
        with monkeypatch.context() as m:
            m.setenv(name, value)
            assert _front_run(cap, 0, "mg", trace=True) == ref, name


def test_share_rows_equal_the_slice():
    from vllm_torchtpu.runner import mk_program as MP

    x = torch.randn((64, 8))
    for r0 in (0, 4, 60):
        got = MP.share_rows(x, torch.tensor([r0], dtype=torch.int32), 4)
        assert torch.equal(got, x[r0 : r0 + 4])


@pytest.mark.parametrize("n, rot", [(1000, 64), (1001, 64), (999, 32), (64, 96)])
def test_packed_rotary_rows_equal_the_plain_gather(n, rot):
    """The rotary cache packed to 128-word rows (128 / rot positions a row,
    the last row padded) gathers the same rows as the cache as laid; a rot
    that does not divide 128 stays unpacked."""
    from vllm_torchtpu.runner import mk_program as MP

    host = torch.randn((n, rot), dtype=torch.float32).to(torch.bfloat16)
    packed, k = MP._pack_rotary(host)
    if 128 % rot:
        assert k == 1 and tuple(packed.shape) == (n, rot)
    else:
        assert k == 128 // rot and tuple(packed.shape) == (-(-n // k), 128)
    pos = torch.tensor([0, 1, n - 1, n - 2, 7, 7, 3 % n], dtype=torch.int64)
    got = MP.rotary_rows(packed, pos, k)
    assert torch.equal(got, host.float()[pos])
    assert torch.equal(MP.rotary_rows(host, pos, 1), host[pos])


@pytest.mark.parametrize("pack", [True, False])
def test_rotary_table_laid_once_for_the_buckets(pack):
    """lay_rotary: the first bucket's bind lays the table and records it in
    `shared`; a second bucket's bind on the same cache takes that tensor and
    lays nothing; a cache with other bytes, or no `shared`, lays its own."""
    from vllm_torchtpu.runner import mk_program as MP

    host = torch.randn((1000, 64), dtype=torch.float32).to(torch.bfloat16)
    dev = torch.device("cpu")
    shared: dict = {}
    t128, k128, laid128, reused128 = MP.lay_rotary(host, dev, pack, shared)
    nbytes = 1000 * 64 * 4
    assert (laid128, reused128) == (nbytes, 0)
    assert k128 == (2 if pack else 1) and t128.dtype == torch.float32
    t64, k64, laid64, reused64 = MP.lay_rotary(host.clone(), dev, pack, shared)
    assert t64 is t128 and k64 == k128
    assert (laid64, reused64) == (0, nbytes)
    pos = torch.arange(1000)
    assert torch.equal(MP.rotary_rows(t64, pos, k64), host.float())
    other = host.clone()
    other[3, 5] += 1
    t_o, _, laid_o, _ = MP.lay_rotary(other, dev, pack, shared)
    assert t_o is not t128 and laid_o == nbytes
    t_n, _, laid_n, reused_n = MP.lay_rotary(host, dev, pack, None)
    assert t_n is not t128 and (laid_n, reused_n) == (nbytes, 0)
    assert all(k[0] == MP.ROTARY_KEY for k in shared)


def test_fast_call_reuses_what_the_first_call_resolved(monkeypatch):
    """_FastCall: the first call goes through the callable; later calls go
    straight to the registered kernel with the fingerprint, output shapes,
    donation and devices the callable keyed for the bound operands."""
    from vllm_torchtpu.runner import mk_program as MP

    calls, keys = [], []

    class Tree:
        def unflatten(self, xs):
            return tuple(xs)

    class Pallas:
        def call_custom_kernel(self, name, fp, **kw):
            calls.append((name, fp, kw))
            return [x + 1 for x in kw["inputs"]]

    pi = types.SimpleNamespace(tpu_torch_pallas=Pallas())

    def key(trace, args, kwargs, static):
        keys.append(tuple(tuple(a.shape) for a in args))
        return ("k", trace, keys[-1])

    pi._get_kernel_invocation_key = key

    class Cal:
        name, trace_key, static_argnums = "glm_mk_cut_b64", "t", ()
        donate_argnums = [1]
        mesh = types.SimpleNamespace(
            devices=np.array([types.SimpleNamespace(id=i) for i in (3, 1, 2, 0)])
        )

        def __init__(self):
            self.output_shapes, self.kernel_key_to_mlir_fingerprint = {}, {}
            self.slow = 0

        def __call__(self, *xs):
            self.slow += 1
            k = key(self.trace_key, xs, {}, ())
            self.output_shapes[k] = (["shape"], Tree())
            self.kernel_key_to_mlir_fingerprint[k] = "fp0"
            return tuple(x * 2 for x in xs)

    cal = Cal()
    fc = MP._FastCall(cal, pi)
    a, b = torch.ones(2), torch.ones(3)
    first = fc(a, b)
    assert cal.slow == 1 and torch.equal(first[1], b * 2) and not calls
    for _ in range(3):
        out = fc(a, b)
    assert cal.slow == 1 and len(calls) == 3 and len(keys) == 2
    name, fp, kw = calls[-1]
    assert (name, fp) == ("glm_mk_cut_b64", "fp0")
    assert kw["output_shapes"] == ["shape"] and kw["donate_argnums"] == [1]
    assert kw["device_assignment"] == [3, 1, 2, 0]
    assert torch.equal(out[0], a + 1) and torch.equal(out[1], b + 1)
    # (the donation is read at each call: the rebind path sets it on the
    # callable after the wrapper is made)
    cal.donate_argnums = [0, 1]
    fc(a, b)
    assert calls[-1][2]["donate_argnums"] == [0, 1]


SR_ROOT = os.environ.get("MK_SERVING_ROOFLINE") or os.environ.get("TPU_MK_PROGRAM_ROOT")


@pytest.mark.skipif(
    not SR_ROOT
    or not os.path.isfile(
        os.path.join(SR_ROOT, "bottomup", "templates", "mla_core.py")
    ),
    reason="no serving-roofline tree (MK_SERVING_ROOFLINE)",
)
def test_own_group_readback_finds_each_request_at_one_tile_head():
    """CutOp._own_group on a slot laid as the item lays it (a two-tile request
    placed after the one-tile ones, a dead request absent): every live
    request's own tokens' latent rows head exactly one tile and its rotary row
    holds their keys. A wrong latent row, a wrong rotary byte, a group written
    at two tiles and a raised flag each fail it."""
    import sys

    if SR_ROOT not in sys.path:
        sys.path.insert(0, SR_ROOT)
    from bottomup.templates import mla_core as MC

    from vllm_torchtpu.runner.mk_program import CutOp

    tile, G, tcap, SRows = 256, 320, 12, 12 * 320
    rng = np.random.default_rng(3)
    # requests 0..4 live with 2, 1, 4, 3, 1 own tokens here, request 5 dead
    counts = [2, 1, 4, 3, 1, 0]
    own, d = [], 1000
    for q, c in enumerate(counts):
        for j in range(c):
            own.append((q * 4 + j, d))
            d += 1
    first = {0: 0, 2: 1, 3: 2, 4: 3, 1: 4}
    pages = sorted({x // 256 for _t, x in own})
    nope = {p: rng.integers(0, 2**32, (256, 128), dtype=np.uint32) for p in pages}
    rope = {p: rng.integers(0, 2**32, (32, 128), dtype=np.uint32) for p in pages}
    layer, slot = 76, 1
    buf = rng.integers(0, 2**32, (2 * SRows, 128), dtype=np.uint32)
    byq = {}
    for t, x in own:
        byq.setdefault(t // 4, []).append(x)
    for q, xs in byq.items():
        r0 = slot * SRows + first[q] * G
        w16 = np.zeros((4, 16), np.uint32)
        for b, x in enumerate(xs):
            buf[r0 + b] = nope[x // 256][x % 256]
            w16[b] = rope[x // 256].reshape(256, -1)[x % 256]
        keep = MC.rope_quads(
            np.where(np.arange(4)[:, None] < len(xs), 0, 0xFF).astype(np.uint8)
        )[0]
        buf[r0 + tile] = (MC.rope_quads(MC.rope_bytes(w16))[0] & ~keep) | (
            buf[r0 + tile] & keep
        )
    op = CutOp.__new__(CutOp)
    op.spec = {"T": 4}
    op.own_rb = {
        "flags": ["nl_t1~t1_nlgflag", "nl_t3_nlgflag"],
        "buffer": "mla_gslots",
        "slots": [
            {
                "slot": slot,
                "layer": layer,
                "kind": "t1~t1",
                "flag": "nl_t1~t1_nlgflag",
                "tile": tile,
                "gath_rows": G,
                "tiles_cap": tcap,
                "slot_rows": SRows,
            }
        ],
    }
    names = ["nl_t1~t1_nlgflag", "nl_t3_nlgflag", "mla_gslots"]
    op.roles = [(n, "scratch", None, None, None) for n in names]
    op.args = [
        torch.zeros((8, 128), dtype=torch.int32),
        torch.zeros((8, 128), dtype=torch.int32),
        torch.from_numpy(buf.copy()),
    ]
    words = op.args[2].view(torch.int32)
    after = {(layer, "nope"): nope, (layer, "rope"): rope}
    rep = op._own_group(after, own)
    assert rep["ok"] is True, rep
    s = rep["slots"][0]
    assert (s["groups"], s["tokens"]) == (5, 11)
    assert s["first_tiles"] == sorted(first.values())
    # a wrong latent row of the two-tile request: its group is found nowhere
    r1 = slot * SRows + first[1] * G
    words[r1, 3] ^= 1
    rep = op._own_group(after, own)
    assert rep["ok"] is False
    assert rep["slots"][0]["requests_without_their_group"] == [1]
    words[r1, 3] ^= 1
    # a wrong rotary byte of request 3's first token
    r3 = slot * SRows + first[3] * G + tile
    words[r3, 0] ^= 1
    rep = op._own_group(after, own)
    assert rep["ok"] is False and rep["slots"][0]["rotary_rows_differing"] == 1
    words[r3, 0] ^= 1
    # request 4's group written at a second tile too
    r4, r9 = slot * SRows + first[4] * G, slot * SRows + 9 * G
    words[r9 : r9 + 4] = words[r4 : r4 + 4]
    rep = op._own_group(after, own)
    assert rep["ok"] is False and rep["slots"][0]["requests_at_two_tiles"] == [4]
    words[r9 : r9 + 4] = 0
    assert op._own_group(after, own)["ok"] is True
    op.args[1][0, 0] = 1
    assert op._own_group(after, own)["ok"] is False


# ---------------------------------------------------------------- row buckets

STOCK_LIST = [4, 8, 16, 32, 64, 96, 112, 128, 160, 192, 256, 512]


def test_stock_time_between_measured_buckets():
    # 112 rows: the line between 96 (30.55) and 128 (38.99).
    assert MT.step_ms_at(MT.STOCK_D127_MS, 112) == pytest.approx(34.77)
    assert MT.step_ms_at(MT.STOCK_D127_MS, 96) == 30.55
    assert MT.step_ms_at(MT.STOCK_D127_MS, 8) is None
    assert MT.step_ms_at(MT.STOCK_D127_MS, 192) is None


def test_derived_buckets_with_the_128_row_op_alone():
    """The 128-row op alone: an engine step at 128 between stock's 96 (30.55)
    and 112 (~34.8) drops 112 only (ruling 109.4 today); one under 30.55
    drops 96 as well, so its steps pad to 128."""
    kept, why = MT.derived_buckets(STOCK_LIST, [128], MT.STOCK_D127_MS, {128: 31.0})
    assert kept == [4, 8, 16, 32, 64, 96, 128, 160, 192, 256, 512]
    assert why[112].startswith("dropped") and why[96].startswith("kept")
    kept, why = MT.derived_buckets(STOCK_LIST, [128], MT.STOCK_D127_MS, {128: 28.8})
    assert kept == [4, 8, 16, 32, 64, 128, 160, 192, 256, 512]


def test_derived_buckets_with_three_row_counts():
    """An entry below a megakernel bucket stays only where stock there is
    faster than the op at the next megakernel bucket above it; an entry with
    no stock time (4, 8: below the measured range) or no op time stays."""
    op = {64: 17.0, 96: 22.0, 128: 28.8}
    kept, why = MT.derived_buckets(STOCK_LIST, [64, 96, 128], MT.STOCK_D127_MS, op)
    # 16: 13.13 < 17.0 stays; 32: 18.49 >= 17.0 goes; 112: 34.77 >= 28.8 goes.
    assert kept == [4, 8, 16, 64, 96, 128, 160, 192, 256, 512]
    assert why[32].startswith("dropped") and why[16].startswith("kept")
    # Without the op's time at 64, nothing below 64 is decided.
    kept, _ = MT.derived_buckets(
        STOCK_LIST, [64, 96, 128], MT.STOCK_D127_MS, {128: 28.8}
    )
    assert kept == [4, 8, 16, 32, 64, 96, 128, 160, 192, 256, 512]
    # A megakernel bucket stock's list lacks is added.
    kept, _ = MT.derived_buckets([16, 32, 64, 128], [80, 128], MT.STOCK_D127_MS, {})
    assert kept == [16, 32, 64, 80, 128]
    assert MT.parse_ms("128:28.8, 64:17") == {128: 28.8, 64: 17.0}


def test_cut_op_a_bucket_from_one_config_template(monkeypatch):
    """With several buckets the cut op is one op a bucket, each with the
    config its row count names; a config path without {rows} is refused."""
    from vllm_torchtpu import mk_envs as envs
    from vllm_torchtpu.runner.mk_program import CutOp

    monkeypatch.setattr(envs, "TPU_MK_PROGRAM_CONFIG", "/m/engine-config-r{rows}.json")
    ops = mk_engine.make_ops("cut", [64, 96, 128])
    assert sorted(ops) == [64, 96, 128]
    assert all(isinstance(o, CutOp) and o.rows == r for r, o in ops.items())
    assert ops[64].config_path == "/m/engine-config-r64.json"
    assert len({id(o) for o in ops.values()}) == 3
    # One bucket from the template: its own op too.
    assert mk_engine.make_ops("cut", [96])[96].rows == 96
    # One bucket: the one op of the config as given.
    monkeypatch.setattr(envs, "TPU_MK_PROGRAM_CONFIG", "/m/engine-config.json")
    one = mk_engine.make_ops("cut", [128])
    assert one[128].rows is None and one[128].config_path == "/m/engine-config.json"
    with pytest.raises(ValueError, match="no {rows}"):
        mk_engine.make_ops("cut", [64, 128])
    st = mk_engine.make_ops("standin", [64, 128])
    assert st[64] is st[128]


def test_each_bucket_runs_its_own_op(monkeypatch):
    """A step is admitted at the bucket the runner padded it to, and the
    program of that bucket's op runs (its flags: test_mk_step_flags.py)."""
    eng = mk_engine.MkEngine.__new__(mk_engine.MkEngine)

    class Op:
        name, pads_rows, reads_tables_only = "cut", False, True

        def __init__(self, r):
            self.r = r

    from vllm_torchtpu.runner import mk_program

    monkeypatch.setattr(mk_program, "CutOp", Op)
    eng.rows, eng.ctx_cap = [64, 128], 131072
    eng.ops = {64: Op(64), 128: Op(128)}
    eng.op = eng.ops[128]
    eng.readback_left, eng.scratch = 0, []
    eng.readback_at, eng._pending_reqs = set(), 16
    eng.steps = {r: (lambda r: lambda ids, pos, s: ids * 0 + r)(r) for r in (64, 128)}
    out = eng._mk_step(None, 64, torch.ones(64), torch.ones(64), None)
    assert int(out[0]) == 64
    assert [o.r for o in eng._unique_ops()] == [128, 64]
    d = classify(verify(16), buckets=[64, 128], runner_rows=64)
    assert (d.bucket, d.reason) == (64, "mk")
    # 112 dropped from the runner's list: 25-28 requests pad to 128, and run there.
    d = classify(verify(25), buckets=[64, 128], runner_rows=128)
    assert (d.bucket, d.reason) == (128, "mk")
    d = classify(verify(20), buckets=[64, 128], runner_rows=96)
    assert d.reason == "runner_bucket"


def test_hold_after_waits_for_the_step_and_logs_launch_times(monkeypatch, caplog):
    """TPU_MK_CUT_HOLD_AFTER synchronizes the device after an admitted step's
    call, before the piece after it; TPU_MK_CUT_LAUNCH_LOG logs the call,
    return and hold-end times of that many steps, then stops."""
    import json
    import logging

    from vllm_torchtpu import utils

    eng = mk_engine.MkEngine.__new__(mk_engine.MkEngine)
    eng.readback_left, eng.scratch, eng.readback_at = 0, [], set()
    eng._pending_reqs, eng.rank, eng._launch_left = 16, 3, 1
    order = []
    eng.steps = {64: lambda ids, pos, s: order.append("step") or ids}
    monkeypatch.setattr(
        utils, "synchronize_tensors", lambda t=None: order.append("sync")
    )
    monkeypatch.setattr(mk_engine.envs, "TPU_MK_CUT_HOLD_AFTER", True)
    with caplog.at_level(logging.INFO):
        eng._mk_step(None, 64, torch.ones(64), torch.ones(64), None)
        eng._mk_step(None, 64, torch.ones(64), torch.ones(64), None)
    assert order == ["step", "sync", "step", "sync"]
    recs = [
        json.loads(r.getMessage().split("MK_LAUNCH ", 1)[1])
        for r in caplog.records
        if "MK_LAUNCH" in r.getMessage()
    ]
    assert len(recs) == 1 and recs[0]["rank"] == 3 and recs[0]["live"] == 16
    assert recs[0]["call_ns"] <= recs[0]["return_ns"] <= recs[0]["done_ns"]
    monkeypatch.setattr(mk_engine.envs, "TPU_MK_CUT_HOLD_AFTER", False)
    order.clear()
    eng._mk_step(None, 64, torch.ones(64), torch.ones(64), None)
    assert order == ["step"]


@pytest.mark.parametrize("rows, seg", [(64, 96), (96, 144)])
def test_carried_short_layout(rows, seg):
    """The carried gather under a short share (4 or 6 rows a rank over TP16):
    each member's rows as u32 halves (word c holds column c low, column
    c + 3072 high), block k of 128 words at segment rows k x n, each segment
    padded to whole 8-row tiles; plain rows stay as they are."""
    from vllm_torchtpu.runner.mk_program import CutOp

    op = CutOp.__new__(CutOp)
    h = torch.randn((rows, 6144), generator=torch.Generator().manual_seed(1)).to(
        torch.bfloat16
    )
    assert torch.equal(op._carried_lay(h, torch.bfloat16), h)
    n = rows // 16
    op.carried_short = {"n": n, "nb": 24, "seg": seg, "members": 16}
    got = op._carried_lay(h, torch.uint32).view(torch.int32).numpy().view(np.uint32)
    b = h.view(torch.int16).numpy().view(np.uint16).astype(np.uint32)
    words = b[:, :3072] | (b[:, 3072:] << 16)
    ref = np.zeros((16 * seg, 128), np.uint32)
    for m in range(16):
        for r in range(n):
            for k in range(24):
                ref[m * seg + k * n + r] = words[m * n + r, k * 128 : (k + 1) * 128]
    assert got.shape == (16 * seg, 128) and np.array_equal(got, ref)


def test_dummy_write_pages_name_page_zero_and_the_dummy_slots_next_pages(cap):
    """A partial step (25 of the capture's 32 requests scheduled): page 0 and,
    for each slot with no rows, the pages its stale block table row names for
    the positions around its sequence length that the member owns; none of
    the live requests' own write pages unless shared."""
    t = torch.from_numpy
    seq, qsl = _partial(cap, 25)
    g = geometry(cap, 1)
    pages = MT.dummy_write_pages(t(seq), t(qsl), t(cap["block_tables"]), 128, g)
    assert pages[0] == 0
    bt = cap["block_tables"].reshape(seq.shape[0], -1) % g.num_pages
    want = {0}
    for q in range(25, 32):
        n = int(seq[q])
        for p in range(n - 4, n + 4):
            if (p % 16) // 4 == 1:
                want.add(int(bt[q, ((p // 16) * 4 + p % 4) // g.page]))
    assert pages == sorted(want) and len(pages) > 1
    full = MT.dummy_write_pages(
        t(cap["seq_lens"]), t(cap["query_start_loc"]), t(cap["block_tables"]), 128, g
    )
    assert full == [0]


def test_probe_changed_counts_slots_outside_the_own_rows():
    """CutOp.probe_changed: a change at an own row is not counted, one at
    another slot of a probe page is, in every pool form; after_mk compares
    against the state stored at the first call."""
    from vllm_torchtpu.runner.mk_program import CutOp

    op = CutOp.__new__(CutOp)
    nope = torch.zeros((4, 256, 128), dtype=torch.int32)
    rope = torch.zeros((4, 32, 128), dtype=torch.int32)
    idx = torch.zeros((4, 33, 4, 256), dtype=torch.uint8)
    op.pools = {0: {"nope": nope, "rope": rope, "index": idx}}
    st = {"rows": np.array([2 * 256 + 5, -1]), "probe_pages": [0, 2]}
    st["probe_before"] = op._pool_pages(st["rows"], st["probe_pages"])
    nope[2, 5] = 1  # the own row
    assert op.probe_changed(st)["changed"] == 0
    idx[0, 3, 1, 9] = 7  # a dummy slot of page 0
    rope[2, 1, 16:32] = 3  # token 9 of page 2 (16 words a token)
    got = op.probe_changed(st, after_mk=True)
    assert got["changed"] == 2  # against the state stored at the first call
    got = op.probe_changed(st)
    assert got["changed"] == 2
    assert sorted((x[1], x[2], x[4][0]) for x in got["first"]) == [
        ("index", 0, 9),
        ("rope", 2, 9),
    ]


def test_readback_runs_at_the_listed_live_counts():
    """TPU_MK_CUT_READBACK_AT: the first admitted step with each listed live
    request count gets a read-back (once), other steps none."""
    from vllm_torchtpu.runner.mk_program import CutOp

    eng = mk_engine.MkEngine.__new__(mk_engine.MkEngine)
    op = CutOp.__new__(CutOp)
    seen = []
    op.readback_begin = lambda rows, probe: {"rows": rows, "probe": probe}
    op.entry_check = lambda bb, ids: {}
    eng.op, eng.readback_left = op, 0
    eng.ops = {128: op}
    eng.readback_at, eng.backbone, eng.scratch = {31, 25}, None, []
    eng.geometry = MT.TableGeometry.for_cap(
        ctx_cap=131072, num_pages=2904, page=256, dcp=4, interleave=4, member=1
    )
    eng.steps = {128: lambda ids, pos, scratch: ids}
    eng._readback = lambda op_, rb, *a: seen.append(rb["live_reqs"])
    md = types.SimpleNamespace(
        seq_lens=torch.full((48,), 9000, dtype=torch.int32),
        query_start_loc=torch.arange(49, dtype=torch.int32).clamp(max=32) * 4,
        block_tables=torch.ones(48 * 40, dtype=torch.int32),
    )
    x = torch.ones(128, dtype=torch.int32)
    for live in (32, 31, 31, 30, 25, 25):
        eng._pending_reqs = live
        eng._mk_step(None, 128, x, x, md)
    assert seen == [31, 25] and eng.readback_at == set()


def _readback_engine(at, below):
    from vllm_torchtpu.runner.mk_program import CutOp

    eng = mk_engine.MkEngine.__new__(mk_engine.MkEngine)
    op = CutOp.__new__(CutOp)
    seen = []
    op.readback_begin = lambda rows, probe: {"rows": rows, "probe": probe}
    op.entry_check = lambda bb, ids: {}
    eng.op, eng.readback_left = op, 0
    eng.ops = {128: op}
    eng.readback_at, eng.backbone, eng.scratch = set(at), None, []
    eng.readback_below = frozenset(below)
    eng.geometry = MT.TableGeometry.for_cap(
        ctx_cap=131072, num_pages=2904, page=256, dcp=4, interleave=4, member=1
    )
    eng.steps = {128: lambda ids, pos, scratch: ids}
    eng._readback = lambda op_, rb, *a: seen.append(
        (rb["live_reqs"], rb["readback_at"])
    )
    md = types.SimpleNamespace(
        seq_lens=torch.full((48,), 9000, dtype=torch.int32),
        query_start_loc=torch.arange(49, dtype=torch.int32).clamp(max=32) * 4,
        block_tables=torch.ones(48 * 40, dtype=torch.int32),
    )
    x = torch.ones(128, dtype=torch.int32)

    def run(lives):
        for live in lives:
            eng._pending_reqs = live
            eng._mk_step(None, 128, x, x, md)

    return eng, seen, run


@pytest.mark.parametrize(
    "lives, want",
    [
        # The set steps 12, 11, 10: each entry once, "<11" on 10.
        ((13, 12, 12, 11, 10, 9, 8), [(12, [12]), (11, [11]), (10, ["<11"])]),
        # It steps over 9 (11 -> 10 -> 8): "<11" still fires, on 10.
        ((11, 10, 8), [(11, [11]), (10, ["<11"])]),
        # It drops past every listed count: only "<11" fires.
        ((13, 8, 7), [(8, ["<11"])]),
    ],
)
def test_readback_below_a_count_fires_once_on_the_first_step_under_it(lives, want):
    """TPU_MK_CUT_READBACK_AT=12,11,<11: the exact counts fire on their first
    step, "<11" on the first admitted step with fewer than 11 live requests,
    each once."""
    eng, seen, run = _readback_engine({12, 11}, {11})
    run(lives)
    assert seen == want
    assert not eng.readback_below


def test_one_step_takes_every_entry_it_meets():
    """A step that meets an exact count and a bound at once gets one read-back
    and takes both."""
    eng, seen, run = _readback_engine({10}, {11, 12})
    run((12, 10, 9))
    assert seen == [(10, [10, "<11", "<12"])]
    assert eng.readback_at == set() and not eng.readback_below


def test_readback_at_parses_counts_and_bounds(monkeypatch):
    """TPU_MK_CUT_READBACK_AT lists counts and "<n" bounds, distinct, counts
    first; a count below 1 or a bound below 2 is refused."""
    from vllm_torchtpu import mk_envs as envs

    monkeypatch.setenv("TPU_MK_CUT_READBACK_AT", "12, 11,<11,12")
    assert envs.TPU_MK_CUT_READBACK_AT == ["11", "12", "<11"]
    for bad in ("0", "<1", "x", "<"):
        monkeypatch.setenv("TPU_MK_CUT_READBACK_AT", bad)
        with pytest.raises(ValueError):
            envs.TPU_MK_CUT_READBACK_AT  # noqa: B018
    monkeypatch.delenv("TPU_MK_CUT_READBACK_AT")
    assert envs.TPU_MK_CUT_READBACK_AT == []


def test_scratch_is_its_own_buffer_and_views_are_refused():
    """_zeros makes uint32 and float8 scratch as tensors of their own dtype
    (no dtype view, which the op would take as a copy made every call), and
    check_bases refuses a slice and a reshape by name."""
    from vllm_torchtpu.runner import mk_program as MP

    for dt in (torch.uint32, torch.float8_e4m3fn, torch.int32, torch.bfloat16):
        z = MP._zeros((8, 128), dt, "cpu")
        assert z.dtype == dt and MP._not_base(z) is None
    base = torch.zeros((8, 128), dtype=torch.int32)
    MP.check_bases(["a", "b"], [base, None])
    for bad, why in (
        (base[2:], "a view"),
        (base.reshape(-1), "a view"),
    ):
        with pytest.raises(RuntimeError, match=rf"x: {why}"):
            MP.check_bases(["a", "x"], [base, bad])


def test_a_packed_fp4_tensor_on_its_device_storage_is_its_own_buffer():
    """A float4_e2m1fn_x2 tensor (two values an element) whose storage holds
    one byte a value, as the device lays it, is its own buffer; one whose
    storage holds its packed bytes too; a larger storage, a slice and a view
    are refused by name."""
    from vllm_torchtpu.runner import mk_program as MP

    if not hasattr(torch, "float4_e2m1fn_x2"):
        pytest.skip("no float4_e2m1fn_x2 in this torch")
    fp4 = torch.float4_e2m1fn_x2

    def on(nbytes, shape=(4, 8, 16)):
        store = torch.empty(nbytes, dtype=torch.uint8).untyped_storage()
        return torch.empty(0, dtype=fp4).set_(store, 0, shape)

    n = 4 * 8 * 16
    dev, host = on(2 * n), on(n)
    assert MP._not_base(dev) is None and MP._not_base(host) is None
    MP.check_bases(["w13:t1#0", "w2:t1#0"], [dev, host])
    for bad, why in (
        (on(3 * n), "a part of its storage"),
        (dev[1:], "a view"),
        (dev.reshape(-1), "a view"),
    ):
        with pytest.raises(RuntimeError, match=rf"x: {why}"):
            MP.check_bases(["a", "x"], [dev, bad])
    # (a one-byte dtype keeps the strict count: twice its bytes is a part)
    i8 = torch.empty(0, dtype=torch.int8).set_(
        torch.empty(2 * n, dtype=torch.uint8).untyped_storage(), 0, (n,)
    )
    assert MP._not_base(i8) == "a part of its storage"


def test_device_digest_equals_host_digest():
    """digest_device (int32 arithmetic on the tensor's device, chunked) gives
    digest_host's value for every dtype the op's weights take, and the digest
    follows the order of the bytes."""
    import ml_dtypes

    from vllm_torchtpu.runner import mk_program as MP

    rng = np.random.default_rng(9)
    old = MP.DIGEST_CHUNK
    MP.DIGEST_CHUNK = 1000  # several chunks, the last a short one
    try:
        for a in (
            rng.integers(0, 2**32, (7, 129), dtype=np.uint32),
            rng.standard_normal((5, 300)).astype(ml_dtypes.bfloat16),
            rng.standard_normal((3, 4097)).astype(ml_dtypes.float8_e4m3fn),
            rng.standard_normal((11,)).astype(np.float32),
        ):
            assert MP.digest_device(MP._torch(a)) == MP.digest_host(a)
        a = rng.integers(0, 2**32, (64,), dtype=np.uint32)
        assert MP.digest_host(a) != MP.digest_host(a[::-1].copy())
    finally:
        MP.DIGEST_CHUNK = old


def _digest_ref(a) -> int:
    """digest_host's definition in uint64 arithmetic, term by term."""
    b = np.ascontiguousarray(a).view(np.uint8).reshape(-1)
    if b.size % 4:
        b = np.concatenate([b, np.zeros(4 - b.size % 4, np.uint8)])
    w = b.view(np.uint32).astype(np.uint64)
    i = np.arange(w.size, dtype=np.uint64)
    x = (w ^ ((i * 0x9E3779B1) & 0xFFFFFFFF)) * (i | 1)
    return int((x & 0xFFFFFFFF).sum() & 0xFFFFFFFF)


@pytest.mark.parametrize("chunk", [1000, 999])
def test_readback_digests_equal_device_digests(chunk):
    """The bind check's host form (host_bytes, digests_of) gives digest_device's
    value for each tensor whole and for each t[o], for every dtype the op's
    weights and experts take, and digest_host follows its definition for any
    chunk size."""
    import ml_dtypes

    from vllm_torchtpu.runner import mk_program as MP

    rng = np.random.default_rng(11)
    old = MP.DIGEST_CHUNK
    MP.DIGEST_CHUNK = chunk  # several chunks, the last a short one
    try:
        for a in (
            rng.integers(0, 2**32, (7, 129), dtype=np.uint32),
            rng.standard_normal((5, 300)).astype(ml_dtypes.bfloat16),
            rng.standard_normal((3, 4097)).astype(ml_dtypes.float8_e4m3fn),
            rng.standard_normal((4, 3, 11)).astype(np.float32),
            rng.standard_normal((11,)).astype(np.float32),
        ):
            t = MP._torch(a)
            want = [MP.digest_device(t)] + [
                MP.digest_device(t[o]) for o in range(t.shape[0])
            ]
            assert MP.digests_of(MP.host_bytes(t), True) == want
            assert MP.digest_host(a) == _digest_ref(a)
    finally:
        MP.DIGEST_CHUNK = old


def _bind_case():
    """An op's roles and bound operands (two stacked weights, an expert, a
    scratch buffer) and the weights' host digests before the upload."""
    import ml_dtypes

    from vllm_torchtpu.runner import mk_program as MP

    rng = np.random.default_rng(5)
    host = {
        "wq": rng.standard_normal((3, 64, 16)).astype(ml_dtypes.bfloat16),
        "wk": rng.standard_normal((3, 32, 128)).astype(ml_dtypes.float8_e4m3fn),
    }
    expert = rng.standard_normal((4, 8, 128)).astype(ml_dtypes.float8_e4m3fn)
    roles = [
        ("wq", "weight", None, None, None),
        ("x0", "expert", None, None, None),
        ("s0", "scratch", None, None, None),
        ("wk", "weight", None, None, None),
    ]
    args = [
        MP._torch(host["wq"]),
        MP._torch(expert),
        torch.zeros(16, dtype=torch.float32),
        MP._torch(host["wk"]),
    ]
    return roles, args, {n: MP.digest_host(v) for n, v in host.items()}


def test_bind_check_fails_on_a_corrupted_operand(tmp_path, monkeypatch):
    """The bind check passes on the operands as laid and raises, naming it, on
    a weight operand whose bound bytes differ from the array laid (one byte
    flipped after the upload), through CutOp._digests; a reference that
    differs only for another operand neither hides the mismatch nor raises
    on its own."""
    import json

    from vllm_torchtpu import mk_envs as envs
    from vllm_torchtpu.runner import mk_program as MP

    roles, args, host = _bind_case()
    op = types.SimpleNamespace(
        device=torch.device("meta"), roles=roles, args=args, rank=2
    )
    monkeypatch.setattr(envs, "TPU_MK_CUT_DIGESTS_REF", "", raising=False)
    rep = MP.CutOp._digests(op, host)
    assert rep["operands"] == 3 and rep["weights_checked"] == 2
    assert rep["form"] == "readback" and rep["bytes"] == sum(
        a.numel() * a.element_size() for a in (args[0], args[1], args[3])
    )
    assert set(op.digests_bound) == {"wq", "x0", "wk"}
    assert len(op.digests_bound["wq"]) == 1 + 3
    assert len(op.digests_bound["x0"]) == 1

    # A reference that differs at the expert only: logged, no raise.
    ref = {n: list(v) for n, v in op.digests_bound.items()}
    ref["x0"][0] ^= 1
    path = tmp_path / "ref.json"
    path.write_text(json.dumps({"2": ref}))
    monkeypatch.setattr(envs, "TPU_MK_CUT_DIGESTS_REF", str(path), raising=False)
    MP.CutOp._digests(op, host)

    # One byte of the second weight's last layer flipped on the bound tensor.
    args[3].view(torch.uint8).reshape(-1)[-7] ^= 0x10
    path.write_text(json.dumps({"2": {"x0": ref["x0"]}}))
    with pytest.raises(RuntimeError, match=r"1 weight operands differ.*'wk'"):
        MP.CutOp._digests(op, host)
    monkeypatch.setattr(envs, "TPU_MK_CUT_DIGESTS_REF", "", raising=False)
    with pytest.raises(RuntimeError, match=r"'wk'"):
        MP.bind_digests(roles, args, host, 2)


def test_cut_digests_switch_keeps_every_compile_key(monkeypatch):
    """TPU_MK_CUT_DIGESTS: on by default, and hashed at its default whatever
    the env sets, so a layout that never sets it keeps its compile key and
    turning it moves none."""
    from vllm_torchtpu import mk_envs as envs
    from vllm_torchtpu.compilation import tpu_compiler as TC

    monkeypatch.delenv("TPU_MK_CUT_DIGESTS", raising=False)
    assert envs.TPU_MK_CUT_DIGESTS is True
    unset = TC._mk_compile_env_factors()
    assert unset["TPU_MK_CUT_DIGESTS"] is envs.TPU_MK_CUT_DIGESTS
    monkeypatch.setenv("TPU_MK_CUT_DIGESTS", "0")
    assert envs.TPU_MK_CUT_DIGESTS is False
    assert TC._mk_compile_env_factors() == unset
    assert "TPU_MK_CUT_DIGESTS" not in TC._MK_COMPILE_ENV_IGNORED


def test_an_unarmed_start_keeps_the_compile_key_of_the_tree_without_it(monkeypatch):
    """With TPU_MK_ENGINE and TPU_MK_CAPTURE off, the compile key holds no
    megakernel switch and none of its sources, whatever the other megakernel
    and tooling switches say; arming either adds both."""
    from pathlib import Path

    from vllm_torchtpu.compilation import tpu_compiler as TC

    ns = types.SimpleNamespace
    cfg = ns(
        cache_config=ns(
            gpu_memory_utilization=0.9,
            resolved_gpu_memory_utilization=0.9,
            num_gpu_blocks=12345,
            mamba_cache_mode="none",
        ),
        scheduler_config=ns(max_num_batched_tokens=8192, max_num_seqs=64),
        model_config=ns(max_model_len=202752),
        speculative_config=None,
        parallel_config=ns(data_parallel_size=1),
    )
    root = Path(TC.__file__).resolve().parents[2]
    for name in ("TPU_MK_ENGINE", "TPU_MK_CAPTURE"):
        monkeypatch.delenv(name, raising=False)
    files = {
        p.relative_to(root).as_posix() for p in TC._iter_runtime_cache_key_files(root)
    }
    assert not files & set(TC._MK_RUNTIME_CACHE_KEY_PATHS)
    off = TC.compute_tpu_compilation_hash(cfg)
    for name, value in (
        ("TPU_MK_CUT_DIGESTS", "0"),
        ("TPU_MK_ENGINE_ROWS", "64"),
        ("TPU_HBM_ACCOUNT", "1"),
        ("VLLM_TPU_HOST_PHASES", "100"),
        ("VLLM_TPU_STEP_RECORD", "100"),
    ):
        monkeypatch.setenv(name, value)
    assert TC.compute_tpu_compilation_hash(cfg) == off
    for name in ("TPU_MK_ENGINE", "TPU_MK_CAPTURE"):
        with monkeypatch.context() as m:
            m.setenv(name, "1")
            files = TC._iter_runtime_cache_key_files(root)
            got = {p.relative_to(root).as_posix() for p in files}
            assert set(TC._MK_RUNTIME_CACHE_KEY_PATHS) <= got
            assert TC.compute_tpu_compilation_hash(cfg) != off
    # (the tooling switches stay out of an armed start's key too)
    factors = TC._mk_compile_env_factors()
    for name in (
        "TPU_HBM_ACCOUNT",
        "TPU_HBM_ACCOUNT_DETAIL_RANKS",
        "VLLM_TPU_HOST_PHASES",
        "VLLM_TPU_STEP_RECORD",
    ):
        assert name not in factors


def test_readback_switches_keep_every_compile_key(monkeypatch):
    """The read-back switches are hashed at their defaults whatever the env
    sets: a layout that never sets them keeps its key, and a leg that sets
    them compiles under the key of the same layout without them."""
    from vllm_torchtpu import mk_envs as envs
    from vllm_torchtpu.compilation import tpu_compiler as TC

    names = (
        "TPU_MK_CUT_READBACK",
        "TPU_MK_CUT_READBACK_AT",
        "TPU_MK_READBACK_ROWS_ALL",
    )
    for name in names:
        monkeypatch.delenv(name, raising=False)
    unset = TC._mk_compile_env_factors()
    for name in names:
        assert unset[name] == getattr(envs, name)
    monkeypatch.setenv("TPU_MK_CUT_READBACK", "4")
    monkeypatch.setenv("TPU_MK_CUT_READBACK_AT", "12,11,<11")
    monkeypatch.setenv("TPU_MK_READBACK_ROWS_ALL", "0")
    assert envs.TPU_MK_CUT_READBACK == 4
    assert envs.TPU_MK_CUT_READBACK_AT == ["11", "12", "<11"]
    assert TC._mk_compile_env_factors() == unset


def test_readback_stock_compares_slab_pool_and_stock(tmp_path, monkeypatch):
    """readback_stock: the slab, the megakernel's pool rows and stock's rows of
    a kind's last layer compared (a slab equal to the pool and both off
    stock's, all-zero rows counted), every layer's rows by request, and rank
    0's raw rows kept in mk-rows-rank00-<n>.npz."""
    from vllm_torchtpu.runner.mk_program import CutOp

    monkeypatch.setenv("CDK_OUTPUT_DIR", str(tmp_path))
    op = CutOp.__new__(CutOp)
    op.rank, op.stage_slabs = 0, {"t0": 3}
    nope = torch.zeros((4, 256, 128), dtype=torch.int32)
    rope = torch.zeros((4, 32, 128), dtype=torch.int32)
    op.pools = {0: {"nope": nope, "rope": rope}}
    own = [(0, 2 * 256 + 5), (1, 2 * 256 + 6)]
    st = {"rows": np.array([d for _t, d in own]), "own": own}
    st["before"] = op._pool_pages(st["rows"])
    st["after"] = op._pool_pages(st["rows"])  # the megakernel left zeros
    slab = np.zeros((3 * 8, 128), np.uint32)
    st["stg"] = {"nl_t0_stl": slab}
    st["latent"] = [("t0", 0, 0)]
    nope[2, 5] = 7  # stock's rows
    nope[2, 6] = 9
    got = op.readback_stock(st)["layers"]
    e = next(x for x in got if x["layer"] == 0)
    assert e["mk_eq_stock_nope"] == 0 and e["zero_rows_mk_nope"] == 2
    assert e["slab_eq_mk_pool"] is True and e["slab_eq_stock"] is False
    assert e["zero_rows_slab"] == 2 and e["zero_rows_stock_nope"] == 0
    assert e["bytes_mk_nope"] == {"0x00": 2 * 512, "0x80": 0, "other": 0}
    assert e["bytes_stock_nope"] == {"0x00": 2 * 384, "0x80": 0, "other": 2 * 128}
    assert e["unchanged_rows_mk_nope"] == 2 and e["nope_rel_l2"] == 1.0
    q = e["by_request"]
    assert q["req"] == [0] and q["zero_rows"] == [2] and q["unchanged_rows"] == [2]
    # (each of the two rows' 128 words carries one non-zero e4m3 byte, 7 or 9
    # steps from the megakernel's zero)
    assert (
        q["nope_one"] == [0] and q["nope_over"] == [256] and q["nope_rel_l2"] == [1.0]
    )
    z = np.load(tmp_path / "mk-rows-rank00-00.npz")
    assert (z["L0_stock_nope"][:, 0] == [7, 9]).all() and not z["L0_mk_nope"].any()
    op.readback_stock(st)
    assert (tmp_path / "mk-rows-rank00-01.npz").exists()


def _index_record(codes, scale: int) -> np.ndarray:
    """An index pool record: 128 e4m3 key bytes, the UE8M0 scale byte, three
    zero bytes."""
    rec = np.zeros(132, np.uint8)
    rec[:128] = codes
    rec[128] = scale
    return rec


def test_index_steps_take_the_megakernel_key_to_stock_scale():
    """_index_steps: equal scale bytes count code steps; a key one scale step
    up is taken to stock's scale first, so 448 at 2^-7 against 224 at 2^-6 is
    0 steps and against 240 one."""
    from vllm_torchtpu.runner import mk_program as MP

    k = np.full(128, 0x38, np.uint8)  # 1.0
    a = _index_record(k, 120)
    b = a.copy()
    b[3] = 0x3A  # 1.25: two steps
    d = MP._index_steps(a[None], b[None])
    assert d[0, 3] == 2 and d.sum() == 2
    a[0], b[0] = 0x7E, 0x76  # 448 at 2^-7, 224 at 2^-6
    a[128], b[128] = 120, 121
    b[1:128] = 0x30  # 0.5 at 2^-6, the megakernel's 1.0 at 2^-7
    a[3] = 0x38
    assert MP._index_steps(a[None], b[None]).sum() == 0
    b[0] = 0x77  # 240
    assert MP._index_steps(a[None], b[None]).sum() == 1


def test_readback_placement_puts_pages_back_and_reads_index_records(
    tmp_path, monkeypatch
):
    """TPU_MK_READBACK_PLACEMENT: readback_end finds the index slots the
    megakernel's step changed anywhere in each index pool, readback_restore
    puts every changed page back as readback_begin found it, and after the
    stock step readback_stock reads each indexer layer's records against
    stock's (scale bytes, key steps in stock's units, the scale-step edge
    rows apart) and the slots each step changed: a stray write on another
    page of an index pool and one on an own page of a latent pool are each
    counted for the megakernel alone."""
    from vllm_torchtpu.runner.mk_program import CutOp

    monkeypatch.setenv("CDK_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setenv("TPU_MK_READBACK_PLACEMENT", "1")
    rng = np.random.default_rng(7)
    op = CutOp.__new__(CutOp)
    op.rank, op.stage_slabs, op.roles, op.args = 0, {}, [], []
    op.own_rb = {"flags": []}

    def layer(index: bool) -> dict:
        d = {
            "nope": torch.from_numpy(
                rng.integers(-(2**31), 2**31, (6, 256, 128), dtype=np.int32)
            ),
            "rope": torch.from_numpy(
                rng.integers(-(2**31), 2**31, (6, 32, 128), dtype=np.int32)
            ),
        }
        if index:
            d["index"] = torch.from_numpy(
                rng.integers(0, 256, (6, 33, 4, 256), dtype=np.uint8)
            )
        return d

    op.pools = {0: layer(True), 1: layer(False), 2: layer(True)}
    rows = np.array([2 * 256 + 5, 2 * 256 + 6, -1, -1, 3 * 256])
    own = [(0, 517), (1, 518), (4, 768)]
    st = op.readback_begin(torch.from_numpy(rows), probe=[0])
    assert sorted(st["index_whole"]) == [0, 2]
    before = {(li, w): t.clone() for li, d in op.pools.items() for w, t in d.items()}

    one = np.full(128, 0x38, np.uint8)
    recs = {
        0: [_index_record(one, 120 + i) for i in range(3)],
        2: [_index_record(one, 120), _index_record(one, 120), _index_record(one, 121)],
    }
    recs[2][1][0] = 0x7E  # 448 at 2^-7, which stock writes as 224 at 2^-6
    stock_recs = {0: [r.copy() for r in recs[0]], 2: [r.copy() for r in recs[2]]}
    stock_recs[2][1][128] = 121
    stock_recs[2][1][0] = 0x76
    stock_recs[2][1][1:128] = 0x30
    stock_recs[2][2][9] = 0x3A  # two steps off

    def write(rs, stray: bool) -> None:
        for li, d in op.pools.items():
            for k, (_t, row) in enumerate(own):
                p, sl = divmod(row, 256)
                d["nope"][p, sl] = 1000 + li * 10 + k
                d["rope"][p].reshape(256, -1)[sl] = 2000 + k
                if "index" in d:
                    d["index"][p, :, :, sl] = torch.from_numpy(rs[li][k].reshape(33, 4))
        if stray:
            op.pools[0]["index"][4, :, :, 9] = 0  # another page
            op.pools[1]["nope"][2, 7] = 5  # an own page, not an own row

    write(recs, stray=True)
    rep = op.readback_end(st)
    assert rep["changed_of_written"]["index"] == [6, 6]
    assert rep["touched_pages_other_slots_changed"]["nope"] == 1
    assert sorted(st["index_mk_whole"][0].tolist()) == [517, 518, 768, 4 * 256 + 9]
    got = op.readback_restore(st)
    # (pages 2 and 3 of the eight pools, and page 4 of layer 0's index pool)
    assert got["bad"] == 0 and got["pools"] == 8 and got["pages"] == 17
    for key, t in before.items():
        assert torch.equal(op.pools[key[0]][key[1]], t), key
    write(stock_recs, stray=False)
    assert op.probe_changed(st, after_mk=True)["changed"] == 0
    res = op.readback_stock(st)

    by = {e["layer"]: e for e in res["index"]}
    assert sorted(by) == [0, 2]
    assert by[0]["rows_equal"] == 3 and by[0]["scale_differ"] == 0
    assert by[0]["key_steps"]["over_one_step"] == 0
    e = by[2]
    assert e["rows"] == 3 and e["rows_equal"] == 1 and e["scale_differ"] == 1
    assert e["scale_differ_rows"] == [[1, 0, 120, 121, 0x7E, 0x76]]
    assert e["key_steps"] == {
        "elements": 384,
        "one_step": 0,
        "over_one_step": 1,
        "max_steps": 2,
    }
    assert e["edge"]["rows"] == 1 and e["edge"]["scale_differ"] == 1
    assert e["by_request"]["req"] == [0, 1] and e["by_request"]["over"] == [0, 1]
    assert e["unchanged_rows_mk"] == 0 and e["tail_differ"] == 0

    plc = res["placement"]
    pages = {(w, r[0]): r for w, v in plc["pages"].items() for r in v}
    # [layer, mk, stock, mk alone, stock alone, own rows mk left, mk off own,
    # own rows stock left, stock off own]
    assert pages[("index", 0)] == [0, 3, 3, 0, 0, 0, 0, 0, 0]
    assert pages[("nope", 1)] == [1, 4, 3, 1, 0, 0, 1, 0, 0]
    assert pages[("rope", 2)] == [2, 3, 3, 0, 0, 0, 0, 0, 0]
    whole = {r[0]: r for r in plc["index_whole"]}
    assert whole[0] == [0, 4, 3, 1, 0, 0, 1, 0, 0, 1, 0]
    assert whole[2] == [2, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0]
    assert plc["equal"] is False
    assert [0, "index_whole", 4, 9, "mk"] in plc["first"]
    assert [1, "nope", 2, 7, "mk"] in plc["first"]
    z = np.load(tmp_path / "mk-rows-rank00-00.npz")
    assert np.array_equal(z["L2_mk_index"][1], recs[2][1])
    assert np.array_equal(z["L2_stock_index"][1], stock_recs[2][1])
    assert z["L0_before_index"].shape == (3, 132)


def test_readback_sentinel_observes_the_slots_each_arm_writes(tmp_path, monkeypatch):
    """TPU_MK_READBACK_SENTINEL: the read-back fills every own slot of every
    pool with the sentinel before each arm's step, and a slot an arm wrote is
    one whose sentinel is gone: a megakernel write of the bytes the slot held
    counts as written, an own slot left counts as not written for that arm
    alone, and an own slot stock left takes back its old bytes afterwards."""
    from vllm_torchtpu.runner.mk_program import CutOp

    monkeypatch.setenv("CDK_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setenv("TPU_MK_READBACK_PLACEMENT", "1")
    monkeypatch.setenv("TPU_MK_READBACK_SENTINEL", "7e")
    rng = np.random.default_rng(11)
    op = CutOp.__new__(CutOp)
    op.rank, op.stage_slabs, op.roles, op.args = 0, {}, [], []
    op.own_rb = {"flags": []}

    def layer(index: bool) -> dict:
        d = {
            "nope": torch.from_numpy(
                rng.integers(-(2**31), 2**31, (6, 256, 128), dtype=np.int32)
            ),
            "rope": torch.from_numpy(
                rng.integers(-(2**31), 2**31, (6, 32, 128), dtype=np.int32)
            ),
        }
        if index:
            d["index"] = torch.from_numpy(
                rng.integers(0, 256, (6, 33, 4, 256), dtype=np.uint8)
            )
        return d

    op.pools = {0: layer(True), 1: layer(False), 2: layer(True)}
    own = [(0, 517), (1, 518), (4, 768)]
    rows = np.array([517, 518, -1, -1, 768])
    before = {(li, w): t.clone() for li, d in op.pools.items() for w, t in d.items()}
    st = op.readback_begin(torch.from_numpy(rows), probe=[0])
    assert st["sentinel_put"]["bad"] == 0
    assert (op.pools[0]["index"][2, :, :, 5] == 0x7E).all()
    assert (op.pools[1]["rope"][3].reshape(256, -1)[0] == 0x7E7E7E7E).all()
    assert torch.equal(op.pools[1]["nope"][2, 7], before[(1, "nope")][2, 7])

    def write(skip: set, echo: set) -> None:
        for li, d in op.pools.items():
            for k, (_t, row) in enumerate(own):
                p, sl = divmod(row, 256)
                for w, t in d.items():
                    if (li, w, row) in skip:
                        continue
                    if (li, w, row) in echo:
                        src = before[(li, w)]
                        if w == "index":
                            t[p, :, :, sl] = src[p, :, :, sl]
                        else:
                            t[p].reshape(256, -1)[sl] = src[p].reshape(256, -1)[sl]
                        continue
                    if w == "index":
                        t[p, :, :, sl] = 10 + k
                    else:
                        t[p].reshape(256, -1)[sl] = 1000 + 10 * li + k

    write(skip={(2, "index", 768)}, echo={(0, "index", 517)})
    op.readback_end(st)
    got = op.readback_restore(st)
    assert got["bad"] == 0
    assert (op.pools[0]["index"][2, :, :, 5] == 0x7E).all()
    write(skip={(1, "nope", 518)}, echo=set())
    op.probe_changed(st, after_mk=True)
    res = op.readback_stock(st)

    pages = {(w, r[0]): r for w, v in res["placement"]["pages"].items() for r in v}
    # [layer, mk, stock, mk alone, stock alone, own rows mk left, mk off own,
    # own rows stock left, stock off own]
    assert pages[("index", 0)] == [0, 3, 3, 0, 0, 0, 0, 0, 0]
    assert pages[("index", 2)] == [2, 2, 3, 0, 1, 1, 0, 0, 0]
    assert pages[("nope", 1)] == [1, 3, 2, 1, 0, 0, 0, 1, 0]
    whole = {r[0]: r for r in res["placement"]["index_whole"]}
    assert whole[2] == [2, 2, 3, 0, 1, 1, 0, 0, 0, 0, 0]
    assert res["placement"]["sentinel"] == 0x7E
    idx = {e["layer"]: e for e in res["index"]}
    assert idx[2]["sentinel_rows_mk"] == 1 and idx[2]["sentinel_rows_stock"] == 0
    assert idx[0]["unchanged_rows_mk"] == 1 and idx[0]["sentinel_rows_mk"] == 0
    lat = {e["layer"]: e for e in res["layers"]}
    assert (
        lat[1]["sentinel_rows_stock_nope"] == 1 and lat[1]["sentinel_rows_mk_nope"] == 0
    )
    left = res["sentinel_left"]
    assert left["slots"] == 1 and left["first"] == [[1, "nope", 2, 6]]
    assert left["put"]["bad"] == 0
    assert torch.equal(op.pools[1]["nope"][2, 6], before[(1, "nope")][2, 6])


def test_ro_digest_names_a_written_read_only_operand(monkeypatch):
    """TPU_MK_RO_DIGEST: the op's read-only operands (experts, laid weights,
    tables, plans, the run-time zero) digested at bind and again after its
    calls; writes into pools, scratch and rows move nothing, a write into a
    weight or the zero is named; a check with no call since the last returns
    the last."""
    import ml_dtypes

    from vllm_torchtpu.runner import mk_program as MP

    monkeypatch.setenv("TPU_MK_RO_DIGEST", "1")
    rng = np.random.default_rng(5)
    op = MP.CutOp.__new__(MP.CutOp)
    op.rank, op.info, op.calls = 0, {}, 0
    w = MP._torch(rng.standard_normal((4, 64)).astype(ml_dtypes.bfloat16))
    e = MP._torch(rng.standard_normal((3, 128)).astype(ml_dtypes.float8_e4m3fn))
    tab = torch.arange(32, dtype=torch.int32)
    zero = torch.zeros(16, dtype=torch.int32)
    pool = torch.zeros((2, 256, 128), dtype=torch.int32)
    scr = torch.zeros(64, dtype=torch.int32)
    op.roles = [
        ("w", "weight", None, (4, 64), torch.bfloat16),
        ("e", "expert", (3, "w13"), (3, 128), torch.float8_e4m3fn),
        ("t", "table", ("t", None), (32,), torch.int32),
        ("check:zero", "zero", None, (16,), torch.int32),
        ("nl_t0_nope#0", "pool", (0, "nope"), (2, 256, 128), torch.int32),
        ("s", "scratch", None, (64,), torch.int32),
        ("res", "rows", "res", (64, 6144), torch.bfloat16),
    ]
    op.args = [w, e, tab, zero, pool, scr, None]
    op.ro_digest_bind()
    assert op.info["ro_digest"]["operands"] == 4
    pool[1, 3] = 7
    scr[5] = 9
    op.calls = 1
    got = op.ro_digest_check()
    assert got["n_differ"] == 0 and got["operands"] == 4 and got["calls"] == 1
    assert op.ro_digest_check() is got
    w[1, 2] = 3.0
    zero[0] = 1
    op.calls = 2
    got = op.ro_digest_check()
    assert got["n_differ"] == 2 and got["differ"] == ["check:zero", "w"]


def test_exit_rows_by_row_and_next_token():
    """_exit_rows: each row's relative L2, the live rows over 0.3, and the live
    rows' argmax against stock's with stock's margin and its gap to the
    megakernel's pick where they differ; the padded rows take no logits
    verdict."""
    from vllm_torchtpu.runner.mk_engine import MkEngine

    eng = MkEngine.__new__(MkEngine)
    w = torch.eye(4, 6)
    eng.logits_fn = lambda h: h.float() @ w
    ref = torch.tensor([[3.0, 1, 0, 0]] * 4 + [[1.0, 0, 0, 0]] * 4)
    out = ref.clone()
    out[1] = torch.tensor([1.0, 3, 0, 0])  # another next token, rel 0.89
    out[2] = torch.tensor([3.0, 1.2, 0, 0])  # same token, rel 0.063
    out[6] = torch.tensor([0.0, 9, 0, 0])  # a padded row
    got = eng._exit_rows(out, ref, 1)
    assert got["rows"] == 8 and got["live_rows"] == 4
    assert got["live_over_0_3"] == 1 and got["top1_agree"] == 3
    assert got["top1_differ"] == [
        {
            "row": 1,
            "mk": 1,
            "stock": 0,
            "stock_margin": 2.0,
            "stock_gap_to_mk": 2.0,
            "rel_l2": round(float(np.sqrt(8 / 10)), 4),
        }
    ]
    assert (
        got["rel_l2"][2] == round(0.2 / float(np.sqrt(10)), 4) and got["rel_l2"][6] > 1
    )


@pytest.mark.parametrize("rq, pc", [(16, 128), (24, 128), (32, 128)])
def test_s1b_operands_are_their_own_buffers(rq, pc):
    """The S1b operands reach the op as buffers of their own at every bucket
    (a reshape of the page table would be a view the op takes as a copy)."""
    from vllm_torchtpu.runner import mk_program as MP

    ctx = torch.full((48,), 9000, dtype=torch.int32)
    ptab = torch.arange(48 * 40, dtype=torch.int32).reshape(48, 40)
    d = {
        "req_cap": rq,
        "pt_cap": pc,
        "T": 4,
        "lim_off": rq * 4 + 8,
        "own_words": rq * 6 + 16,
    }
    pt, own, nreq = MP.s1b_operands(
        ctx, ptab, torch.tensor(rq - 1), member=1, world=4, il=4, d=d
    )
    assert [MP._not_base(x) for x in (pt, own, nreq)] == [None, None, None]
    assert pt.shape == (rq * pc,)
    assert torch.equal(pt.view(rq, pc)[:, :40], ptab[:rq])
    assert int(pt.view(rq, pc)[:, 40:].abs().sum()) == 0


def test_slot_first_call_takes_a_free_slot_once(tmp_path):
    """TPU_MK_CUT_COMPILE_SLOTS: the first call waits for a free host slot (a
    lock file another process may hold), runs, and frees it; later calls go
    straight through."""
    import fcntl

    from vllm_torchtpu.runner import mk_program as MP

    calls = []
    held = os.open(str(tmp_path / "mk-compile-slot-0.lock"), os.O_CREAT | os.O_RDWR)
    fcntl.flock(held, fcntl.LOCK_EX)
    f = MP._SlotFirstCall(
        lambda *xs: calls.append(xs) or len(xs), 2, folder=str(tmp_path)
    )
    assert f(1, 2) == 2 and f.first is False and "first_call_s" in f.info
    # slot 1 was taken and freed: another process can take it now
    other = os.open(str(tmp_path / "mk-compile-slot-1.lock"), os.O_RDWR)
    fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert f(3) == 1 and calls == [(1, 2), (3,)]
    os.close(other)
    os.close(held)


def test_copy_ranges_retries_a_gcs_throttle(tmp_path):
    """copy_ranges from gs://: a read the service throttles (HTTP 429) or
    fails (5xx) is tried again; another error is raised at once."""
    from vllm_torchtpu.runner import mk_program as MP

    data = bytes(range(256)) * 1000
    calls = {"read": 0}

    class Gcs:
        def listing(self, uri):
            return [(uri, len(data))]

        def read(self, uri, a, b):
            calls["read"] += 1
            if calls["read"] in (1, 2):
                raise RuntimeError(f"{uri}: <HTTPError 429: 'Too Many Requests'>")
            if calls["read"] == 3:
                raise RuntimeError(f"{uri}: <HTTPError 503: 'Service Unavailable'>")
            return data[a:b]

    slept = []
    orig = MP.gcs_retry
    MP.gcs_retry = lambda fn, tries=MP.GCS_TRIES, sleep=None: orig(
        fn, tries, slept.append
    )
    try:
        dst = tmp_path / "out"
        n = MP.copy_ranges("gs://b/o", str(dst), Gcs(), threads=1, chunk=len(data))
    finally:
        MP.gcs_retry = orig
    assert n == len(data) and dst.read_bytes() == data and len(slept) == 3
    with pytest.raises(ValueError):
        MP.gcs_retry(
            lambda: (_ for _ in ()).throw(ValueError("no")), sleep=slept.append
        )


def test_copy_ranges_copies_a_file_whole(tmp_path):
    """copy_ranges: a file copied by ranges (the last range short) is the
    source byte for byte, renamed into place with no part file left."""
    from vllm_torchtpu.runner import mk_program as MP

    src = tmp_path / "src.bin"
    data = np.random.default_rng(3).integers(0, 256, (1 << 20) + 3, dtype=np.uint8)
    src.write_bytes(data.tobytes())
    dst = tmp_path / "dst.bin"
    n = MP.copy_ranges(str(src), str(dst), None, threads=4, chunk=65536)
    assert n == data.size
    assert dst.read_bytes() == data.tobytes()
    assert not (tmp_path / "dst.bin.part").exists()


def test_copy_ranges_reads_a_file_serially_in_small_ranges(tmp_path, monkeypatch):
    """copy_ranges from a file: whatever `threads` and `chunk` ask, one read
    runs at a time and none asks more than LOCAL_CHUNK bytes."""
    import threading

    from vllm_torchtpu.runner import mk_program as MP

    monkeypatch.setattr(MP, "LOCAL_CHUNK", 4096)
    src = tmp_path / "src.bin"
    data = np.random.default_rng(5).integers(0, 256, 5 * 4096 + 7, dtype=np.uint8)
    src.write_bytes(data.tobytes())
    real = os.pread
    lock = threading.Lock()
    state = {"live": 0, "most": 0, "sizes": []}

    def pread(fd, n, off):
        with lock:
            state["live"] += 1
            state["most"] = max(state["most"], state["live"])
            state["sizes"].append(n)
        try:
            return real(fd, n, off)
        finally:
            with lock:
                state["live"] -= 1

    monkeypatch.setattr(MP.os, "pread", pread)
    dst = tmp_path / "dst.bin"
    n = MP.copy_ranges(str(src), str(dst), None, threads=8, chunk=64 << 20)
    assert n == data.size and dst.read_bytes() == data.tobytes()
    assert state["most"] == 1
    assert max(state["sizes"]) <= 4096 and len(state["sizes"]) == 6


def test_np_dtype_is_the_host_arrays():
    """_np_dtype names the dtype _np gives a tensor, with no read of it."""
    from vllm_torchtpu.runner import mk_program as MP

    for dt in (
        torch.bfloat16,
        torch.float8_e4m3fn,
        torch.uint32,
        torch.float32,
        torch.int32,
    ):
        t = torch.zeros((3, 4), dtype=dt)
        assert MP._np_dtype(dt) == MP._np(t).dtype


def test_oproj_read_on_a_thread_is_taken_once(monkeypatch):
    """_oproj_begin reads the rank's DCP group's o_proj on a thread;
    _oproj_take returns it with the thread's seconds, then reads again itself
    (seconds None), and a failure on the thread is raised at the take."""
    from vllm.distributed import parallel_state as ps

    from vllm_torchtpu.runner import mk_program as MP

    monkeypatch.setattr(
        ps, "get_dcp_group", lambda: types.SimpleNamespace(world_size=4)
    )
    op = MP.CutOp()
    op.oproj = "gs://bucket/oproj"
    calls = []

    def read(g):
        calls.append(g)
        if g == 3:
            raise OSError("no file")
        return {"g": g}

    monkeypatch.setattr(op, "_group_oproj", read)
    op._oproj_begin(5)
    wo, s = op._oproj_take(1)
    assert wo == {"g": 1} and s is not None and calls == [1]
    wo, s = op._oproj_take(1)
    assert wo == {"g": 1} and s is None and calls == [1, 1]
    op._oproj_begin(13)
    with pytest.raises(OSError, match="no file"):
        op._oproj_take(3)


FIT = dict(
    export_cap=1048576,
    export_pages=3500,
    max_model_len=1048576,
    engine_pages=3500,
    adapter_cap=1048576,
)


def test_an_export_at_the_engine_limit_and_pool_fits():
    assert MT.export_fit_refusal(**FIT) is None
    assert MT.export_fit_refusal(**{**FIT, "max_model_len": 524288}) is None


@pytest.mark.parametrize(
    "change, words",
    [
        (
            {"export_cap": 131072, "adapter_cap": 131072},
            "context cap 131072 is under the engine's max_model_len 1048576",
        ),
        ({"engine_pages": 2904}, "lays 3500 pool pages a rank, the engine has 2904"),
        ({"export_pages": None}, "no fixed pool page count"),
        ({"adapter_cap": 131072}, "TPU_MK_ENGINE_CTX_CAP 131072 is not"),
    ],
)
def test_an_export_that_does_not_fit_the_engine_is_refused(change, words):
    why = MT.export_fit_refusal(**{**FIT, **change})
    assert why is not None and words in why


def test_cut_bind_refuses_before_the_build(tmp_path, monkeypatch):
    """CutOp.bind checks the config's cap and pool against the engine before
    it builds the step: 607828ed's config (no mk_ctx_cap, 2904 pages) on an
    engine of max_model_len 1,048,576 never reaches CutServe."""
    import importlib
    import json

    from vllm_torchtpu.runner import mk_program as MP

    cfg = tmp_path / "engine-config-r64.json"
    cfg.write_text(json.dumps({"rows": 64, "mla_pool_pages": 2904}))
    built = []

    class Serve:
        def __init__(self, *a, **k):
            built.append(1)

    real = importlib.import_module
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name, *a: (
            types.SimpleNamespace(CutServe=Serve, link_share=lambda p: [])
            if name == "bottomup.compose.mk_serve"
            else real(name, *a)
        ),
    )
    op = MP.CutOp.__new__(MP.CutOp)
    op.root, op.config_path, op.rows, op.info = str(tmp_path), str(cfg), 64, {}
    runner = types.SimpleNamespace(
        vllm_config=types.SimpleNamespace(
            model_config=types.SimpleNamespace(max_model_len=1048576)
        )
    )
    geo = MT.TableGeometry.for_cap(
        ctx_cap=131072, num_pages=2904, page=256, dcp=4, interleave=4, member=0
    )
    with pytest.raises(ValueError, match="under the engine's max_model_len"):
        op.bind(None, [], runner=runner, geometry=geo)
    monkeypatch.setenv("TPU_MK_ENGINE_CTX_CAP", "1048576")
    cfg.write_text(
        json.dumps({"rows": 64, "mla_pool_pages": 3500, "mk_ctx_cap": 1048576})
    )
    with pytest.raises(ValueError, match="3500 pool pages a rank, the engine has 2904"):
        op.bind(None, [], runner=runner, geometry=geo)
    assert not built


def test_expected_key_by_bucket():
    from vllm_torchtpu.runner.mk_program import expected_key

    assert expected_key("", 64) is None
    assert expected_key("64:aa11,128:bb22", 64) == "aa11"
    assert expected_key("64:aa11,128:bb22", 128) == "bb22"
    with pytest.raises(ValueError, match="names no key for b96"):
        expected_key("64:aa11", 96)
    with pytest.raises(ValueError, match="need <rows>:<key>"):
        expected_key("aa11", 64)


@pytest.fixture
def built_for_xla(monkeypatch):
    """A builder that records no prologue form, its made-up keys listed in
    TPU_MK_CUT_FORM_OLD."""
    from vllm_torchtpu.runner import mk_program as MP

    monkeypatch.setattr(MP, "builder_form", lambda rows: None)
    monkeypatch.setenv("TPU_MK_CUT_FORM_OLD", "aa11,k,c3")


def test_a_named_key_is_loaded_or_refused_never_lowered(
    tmp_path, monkeypatch, built_for_xla
):
    """With TPU_MK_CUT_EXPECT_KEY the bind takes only that stored key: another
    computed key or an unstored one is refused before any lowering."""
    from vllm_torchtpu.runner import mk_export
    from vllm_torchtpu.runner import mk_program as MP

    op = MP.CutOp.__new__(MP.CutOp)
    op.root, op.cfg, op.rows, op.info, op.rank = str(tmp_path), {}, 64, {}, 0
    sv = types.SimpleNamespace(
        db=types.SimpleNamespace(program=types.SimpleNamespace(side_effects=False)),
        order=[],
        outs=[],
        share_rule=lambda: None,
    )
    op.spec = None
    monkeypatch.setenv("TPU_MK_CUT_EXPORT", str(tmp_path / "export"))
    monkeypatch.setattr(mk_export, "key", lambda inputs: "aa11")
    stored = {}
    monkeypatch.setattr(mk_export, "load", lambda folder, name: stored.get(name))

    def lower(*a, **k):
        raise AssertionError("lowered")

    monkeypatch.setattr(mk_export, "export_step", lower)
    monkeypatch.setenv("TPU_MK_CUT_EXPECT_KEY", "64:bb22")
    with pytest.raises(ValueError, match="computes export key aa11"):
        op._lowered_step(sv, None, [], [])
    monkeypatch.setenv("TPU_MK_CUT_EXPECT_KEY", "64:aa11")
    with pytest.raises(ValueError, match="export aa11 is not stored"):
        op._lowered_step(sv, None, [], [])
    stored["aa11"] = ("the step", {"side_effects": "checked"})
    assert op._lowered_step(sv, None, [], []) == "the step"
    assert op.info["export"] == "loaded"


def test_a_single_bucket_op_takes_the_key_of_its_config_rows(
    tmp_path, monkeypatch, built_for_xla
):
    """The one op of a single bucket (CutOp() with rows None, its config path
    without "{rows}") is matched to TPU_MK_CUT_EXPECT_KEY by the row count its
    config builds."""
    from vllm_torchtpu.runner import mk_export
    from vllm_torchtpu.runner import mk_program as MP

    op = MP.CutOp.__new__(MP.CutOp)
    op.root, op.cfg, op.rows, op.info, op.rank = (
        str(tmp_path),
        {"rows": 64},
        None,
        {},
        0,
    )
    sv = types.SimpleNamespace(
        db=types.SimpleNamespace(program=types.SimpleNamespace(side_effects=False)),
        order=[],
        outs=[],
        share_rule=lambda: None,
    )
    op.spec = None
    monkeypatch.setenv("TPU_MK_CUT_EXPORT", str(tmp_path / "export"))
    monkeypatch.setattr(mk_export, "key", lambda inputs: "aa11")
    monkeypatch.setattr(
        mk_export,
        "load",
        lambda folder, name: ("the step", {"side_effects": "checked"}),
    )
    monkeypatch.setenv("TPU_MK_CUT_EXPECT_KEY", "64:aa11")
    assert op._lowered_step(sv, None, [], []) == "the step"
    monkeypatch.setenv("TPU_MK_CUT_EXPECT_KEY", "128:aa11")
    with pytest.raises(ValueError, match="names no key for b64"):
        op._lowered_step(sv, None, [], [])


def test_export_key_does_not_read_the_share_order(tmp_path, monkeypatch, built_for_xla):
    """The cut step's export key hashes the same inputs with
    TPU_MK_CUT_SHARE_ORDER off and on: the order operand is the step
    program's, not the op's."""
    from vllm_torchtpu.runner import mk_export
    from vllm_torchtpu.runner import mk_program as MP

    op = MP.CutOp.__new__(MP.CutOp)
    op.root, op.cfg, op.rows, op.info, op.rank = str(tmp_path), {"a": 1}, 64, {}, 0
    sv = types.SimpleNamespace(
        db=types.SimpleNamespace(program=types.SimpleNamespace(side_effects=False)),
        order=["x", "y"],
        outs=["z"],
        share_rule=lambda: None,
    )
    op.spec = None
    seen = []
    monkeypatch.setenv("TPU_MK_CUT_EXPORT", str(tmp_path / "export"))
    monkeypatch.setattr(mk_export, "key", lambda inputs: seen.append(inputs) or "k")
    monkeypatch.setattr(
        mk_export, "load", lambda f, n: ("the step", {"side_effects": "checked"})
    )
    for on in ("0", "1"):
        monkeypatch.setenv("TPU_MK_CUT_SHARE_ORDER", on)
        assert op._lowered_step(sv, None, [], []) == "the step"
    assert len(seen) == 2 and seen[0] == seen[1]


def test_the_bind_records_whether_the_export_key_signs_its_parts(
    tmp_path, monkeypatch, built_for_xla
):
    """Every bind's record carries parts_signed: false on this wrapper, whose
    export key holds no part signatures (its inputs have no "parts"), and the
    field leaves the key's inputs as they were."""
    from vllm_torchtpu.runner import mk_export
    from vllm_torchtpu.runner import mk_program as MP

    op = MP.CutOp.__new__(MP.CutOp)
    op.root, op.cfg, op.rows, op.info, op.rank = str(tmp_path), {"a": 1}, 64, {}, 0
    sv = types.SimpleNamespace(
        db=types.SimpleNamespace(program=types.SimpleNamespace(side_effects=False)),
        order=["x", "y"],
        outs=["z"],
        share_rule=lambda: None,
    )
    op.spec = None
    seen = []
    monkeypatch.setenv("TPU_MK_CUT_EXPORT", str(tmp_path / "export"))
    monkeypatch.delenv("TPU_MK_CUT_EXPECT_KEY", raising=False)
    monkeypatch.setattr(
        mk_export, "key", lambda inputs: seen.append(dict(inputs)) or "k"
    )
    monkeypatch.setattr(
        mk_export, "load", lambda f, n: ("the step", {"side_effects": "checked"})
    )
    assert op._lowered_step(sv, None, [], []) == "the step"
    assert op.info["parts_signed"] is False
    assert len(seen) == 1 and "parts" not in seen[0] and "parts_signed" not in seen[0]


def test_the_bind_refuses_a_share_rule_this_wrapper_does_not_lay(
    tmp_path, monkeypatch, built_for_xla
):
    """The builder's share order rule and kg (CutServe.share_rule) go into the
    export key's inputs and so into the sidecar. The bind takes scan tiles at
    the fill spec's kg; another rule, another kg, no record where the index
    splits, or a builder without the record is refused before the export
    folder is read or anything is lowered, with TPU_MK_CUT_EXPECT_KEY unset
    or naming the key; a stored sidecar whose rule is not the builder's is
    refused at load."""
    from vllm_torchtpu.runner import mk_export
    from vllm_torchtpu.runner import mk_program as MP

    assert MP.SHARE_RULES == ("scan_tiles", "group_extent")
    split = {
        "reqs": 16,
        "T": 4,
        "world": 4,
        "il": 4,
        "dsa": {
            "t0": {"ireq": 4, "kg": 2048, "own_scan": True, "picks": True},
            "t2": {"ireq": 4, "kg": 2048, "own_scan": True, "picks": True},
        },
    }
    monkeypatch.setenv("TPU_MK_CUT_EXPORT", str(tmp_path / "export"))
    monkeypatch.delenv("TPU_MK_CUT_EXPECT_KEY", raising=False)
    loads, keyed = [], []
    side = {"share_rule": {"rule": "scan_tiles", "kg": 2048}}

    def load(folder, name):
        loads.append(name)
        return ("the step", {"side_effects": "checked", "inputs": dict(side)})

    def lower(*a, **k):
        raise AssertionError("lowered")

    monkeypatch.setattr(mk_export, "load", load)
    monkeypatch.setattr(mk_export, "export_step", lower)
    monkeypatch.setattr(mk_export, "key", lambda inputs: keyed.append(inputs) or "c3")

    def bind(rule, spec=split, has_rule=True):
        op = MP.CutOp.__new__(MP.CutOp)
        op.root, op.cfg, op.rows, op.info, op.rank = str(tmp_path), {}, 64, {}, 0
        op.spec = spec
        sv = types.SimpleNamespace(
            db=types.SimpleNamespace(program=types.SimpleNamespace(side_effects=False)),
            order=[],
            outs=[],
        )
        if has_rule:
            sv.share_rule = lambda: rule
        return op._lowered_step(sv, None, [], [])

    lays = "lays \\['scan_tiles', 'group_extent'\\]"
    assert bind({"rule": "scan_tiles", "kg": 2048}) == "the step"
    assert keyed[-1]["share_rule"] == {"rule": "scan_tiles", "kg": 2048}
    assert loads == ["c3"]
    for rule, spec, has, why in (
        ({"rule": "index_pages", "kg": 2048}, split, True, lays),
        (
            {"rule": "scan_tiles", "kg": 4096},
            split,
            True,
            "at kg 4096, the fill spec at 2048",
        ),
        ({"rule": "scan_tiles", "kg": 2048}, None, True, "fill spec at no split"),
        (None, split, True, "records no share order, yet"),
        (None, split, False, "records no share order rule"),
    ):
        with pytest.raises(ValueError, match=why):
            bind(rule, spec, has)
    monkeypatch.setenv("TPU_MK_CUT_EXPECT_KEY", "64:c3")
    with pytest.raises(ValueError, match=lays):
        bind({"rule": "index_pages", "kg": 2048})
    assert loads == ["c3"]
    # No split and no record: the step binds.
    side.pop("share_rule")
    assert (
        bind(None, {"reqs": 16, "T": 4, "world": 4, "il": 4, "dsa": {}}) == "the step"
    )
    # A sidecar recording another rule than the builder's.
    side["share_rule"] = {"rule": "scan_tiles", "kg": 4096}
    with pytest.raises(ValueError, match="sidecar records share rule"):
        bind({"rule": "scan_tiles", "kg": 2048})


def test_the_bind_refuses_a_step_built_for_another_prologue_form(tmp_path, monkeypatch):
    """The builder's decode prologue form by layer (mla.latent_held at the
    bucket's rows, with and without a residual: the main pass's first layer,
    its later layers, an MTP block) goes into the export key's inputs. The bind
    refuses it when the engine's env selects another form at any of them
    (stock: the first layer and MTP blocks on the XLA path, later layers fused
    under TPU_FUSED_ADD_RMSNORM and TPU_FUSED_NORM_QKVA up to
    fused_norm_qkva.MAX_ROWS rows), before the export folder is read or
    anything is lowered, with TPU_MK_CUT_EXPECT_KEY naming the key or not; a
    sidecar recording another form is refused at load. A builder that takes
    one form at every layer, fused, is refused at the first layer. A builder
    that names no form binds only as a key TPU_MK_CUT_FORM_OLD lists, with no
    form in its key's inputs."""
    import sys

    from vllm_torchtpu.runner import mk_export
    from vllm_torchtpu.runner import mk_program as MP

    assert MP.PROLOGUE_FORMS == ("fused_norm_qkva", "xla")
    assert MP.PROLOGUE_LAYERS == ("first", "rest", "draft")
    from vllm_torchtpu.kernels import fused_norm_qkva as FNQ

    cap = FNQ.MAX_ROWS
    by_layer = types.ModuleType("bottomup.compose.mla")

    def latent_held(rows, residual=True):
        return "bf16" if residual and rows <= cap else "e4m3"

    by_layer.latent_held = latent_held
    monkeypatch.setitem(sys.modules, "bottomup.compose.mla", by_layer)
    monkeypatch.setenv("TPU_MK_CUT_EXPORT", str(tmp_path / "export"))
    monkeypatch.delenv("TPU_MK_CUT_EXPECT_KEY", raising=False)
    monkeypatch.delenv("TPU_MK_CUT_FORM_OLD", raising=False)
    monkeypatch.setenv("TPU_FUSED_ADD_RMSNORM", "1")
    monkeypatch.setenv("TPU_FUSED_NORM_QKVA", "1")
    served = {"first": "xla", "rest": "fused_norm_qkva", "draft": "xla"}
    xla = {"first": "xla", "rest": "xla", "draft": "xla"}
    loads, keyed = [], []
    side = {"arith_form": {"prologue": dict(served)}}

    def load(folder, name):
        loads.append(name)
        return ("the step", {"side_effects": "checked", "inputs": dict(side)})

    def lower(*a, **k):
        raise AssertionError("lowered")

    monkeypatch.setattr(mk_export, "load", load)
    monkeypatch.setattr(mk_export, "export_step", lower)
    monkeypatch.setattr(mk_export, "key", lambda inputs: keyed.append(inputs) or "kfx")

    def bind(rows=64):
        op = MP.CutOp.__new__(MP.CutOp)
        op.root, op.cfg, op.rows, op.info, op.rank = str(tmp_path), {}, rows, {}, 0
        op.spec = None
        sv = types.SimpleNamespace(
            db=types.SimpleNamespace(program=types.SimpleNamespace(side_effects=False)),
            order=[],
            outs=[],
            share_rule=lambda: None,
        )
        assert op._lowered_step(sv, None, [], []) == "the step"
        return op.info

    # Built by layer as stock serves it: binds.
    assert MP.engine_form(64) == {"prologue": served}
    assert bind()["arith_form"] == "first xla, rest fused_norm_qkva, draft xla"
    assert keyed[-1]["arith_form"] == {"prologue": served}
    assert loads == ["kfx"]
    # The engine runs the XLA path at every layer: refused at "rest" before the
    # folder is read, with or without the named key.
    for env in ({"TPU_FUSED_NORM_QKVA": "0"}, {"TPU_FUSED_ADD_RMSNORM": "0"}):
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        for expect in ("", "64:kfx"):
            monkeypatch.setenv("TPU_MK_CUT_EXPECT_KEY", expect)
            with pytest.raises(ValueError, match="rest fused_norm_qkva against xla"):
                bind()
        monkeypatch.setenv("TPU_FUSED_ADD_RMSNORM", "1")
        monkeypatch.setenv("TPU_FUSED_NORM_QKVA", "1")
    monkeypatch.delenv("TPU_MK_CUT_EXPECT_KEY")
    assert loads == ["kfx"]
    # A draft kind on the fused dot: refused at "draft" alone.
    real = MP.builder_form
    monkeypatch.setattr(
        MP,
        "builder_form",
        lambda rows: {"prologue": dict(served, draft="fused_norm_qkva")},
    )
    with pytest.raises(ValueError, match="draft fused_norm_qkva against xla") as e:
        bind()
    assert "first" not in str(e.value) and "rest " not in str(e.value)
    monkeypatch.setattr(MP, "builder_form", real)
    assert loads == ["kfx"]
    # Past the fused kernel's rows every layer takes the XLA path's product.
    side["arith_form"] = {"prologue": dict(xla)}
    assert bind(cap + 16)["arith_form"] == "first xla, rest xla, draft xla"
    # A sidecar recording another form than the builder's.
    with pytest.raises(ValueError, match="sidecar records the prologue form"):
        bind(64)

    # One form at every layer (latent_held without a residual): the fused dot
    # at the first layer and in MTP blocks, which stock runs on the XLA path.
    one = types.ModuleType("bottomup.compose.mla")
    one.latent_held = lambda rows: "bf16" if rows <= cap else "e4m3"
    monkeypatch.setitem(sys.modules, "bottomup.compose.mla", one)
    n = len(loads)
    with pytest.raises(
        ValueError, match="first fused_norm_qkva against xla; draft fused_norm_qkva"
    ):
        bind()
    assert len(loads) == n

    # A builder that names no form (no latent_held).
    monkeypatch.setitem(sys.modules, "bottomup.compose.mla", types.ModuleType("m"))
    side.pop("arith_form")
    for old in ("", "other"):
        monkeypatch.setenv("TPU_MK_CUT_FORM_OLD", old)
        with pytest.raises(ValueError, match="records no decode prologue form"):
            bind()
    assert len(loads) == n
    monkeypatch.setenv("TPU_MK_CUT_FORM_OLD", "other, kfx")
    assert bind()["arith_form"] == "xla, unrecorded (TPU_MK_CUT_FORM_OLD)"
    assert "arith_form" not in keyed[-1]


def _sr_has(rel: str, text: str) -> bool:
    path = os.path.join(SR_ROOT or "", rel)
    if not SR_ROOT or not os.path.isfile(path):
        return False
    with open(path) as f:
        return text in f.read()


@pytest.mark.skipif(
    not _sr_has("bottomup/compose/mla.py", "residual: bool"),
    reason="no serving-roofline tree with mla.latent_held(rows, residual)",
)
def test_builder_prologue_rows_equal_the_fused_kernels():
    """The builder takes the fused prologue's dot on exactly the layers and
    buckets the served kernel takes: mla.FUSED_PROLOGUE_ROWS is
    fused_norm_qkva.MAX_ROWS, and builder_form and engine_form agree by layer
    at every row count in the served env."""
    import sys

    if SR_ROOT not in sys.path:
        sys.path.insert(0, SR_ROOT)
    from bottomup.compose import mla

    from vllm_torchtpu.kernels import fused_norm_qkva as FNQ
    from vllm_torchtpu.runner import mk_program as MP

    assert mla.FUSED_PROLOGUE_ROWS == FNQ.MAX_ROWS
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TPU_FUSED_ADD_RMSNORM", "1")
        mp.setenv("TPU_FUSED_NORM_QKVA", "1")
        for rows in (16, 48, 64, 96, 128, 256):
            assert MP.builder_form(rows) == MP.engine_form(rows), rows


def test_float_tables_are_laid_as_float32():
    """lay_float_tables: a table the host holds in float32, given as its bits
    viewed as int32 (Serve.static_tables), is laid as float32 with the same
    bits, so the kernel reads its k scale as 1.0, not 1065353216; int tables
    stay; check_float_tables names a float table laid as int32."""
    from vllm_torchtpu.runner import mk_program as MP

    f = np.zeros(128, np.float32)
    f[0] = 1.0
    tabs = {
        "nl_t0_nlf32": f.view(np.int32),
        "nl_t0_nln": np.arange(128, dtype=np.int32),
    }
    host = {"nl_t0_nlf32": np.dtype(np.float32), "nl_t0_nln": np.dtype(np.int32)}
    assert int(tabs["nl_t0_nlf32"][0]) == 1065353216
    names = MP.lay_float_tables(tabs, host)
    assert names == ["nl_t0_nlf32"]
    assert tabs["nl_t0_nlf32"].dtype == np.float32 and tabs["nl_t0_nlf32"][0] == 1.0
    assert tabs["nl_t0_nln"].dtype == np.int32
    laid = {n: torch.from_numpy(np.ascontiguousarray(v)) for n, v in tabs.items()}
    MP.check_float_tables(names, laid)
    laid["nl_t0_nlf32"] = laid["nl_t0_nlf32"].view(torch.int32)
    with pytest.raises(ValueError, match="nl_t0_nlf32"):
        MP.check_float_tables(names, laid)


def test_e4m3_steps_and_nonzero_map():
    """_e4m3_steps counts one-step and larger differences on the e4m3 grid
    (both zeros alike); _nonzero_map counts a float's signed zeros as bits but
    not as magnitude, by row and column block."""
    from vllm_torchtpu.runner import mk_program as MP

    a = np.array([[0x00, 0x80, 0x01, 0x10]], np.uint8)
    b = np.array([[0x80, 0x00, 0x02, 0x13]], np.uint8)
    assert MP._e4m3_steps(a, b) == {
        "elements": 4,
        "one_step": 1,
        "over_one_step": 1,
        "max_steps": 3,
    }
    t = torch.zeros((4, 256), dtype=torch.bfloat16)
    t[1, 0] = -0.0
    t[2, 130] = 1.5
    bits, vals = MP._host_bits(t)
    m = MP._nonzero_map(bits, float_bits=vals is not None)
    assert m["nonzero"] == 2 and m["nonzero_mag"] == 1
    assert m["rows_nonzero"] == 1 and m["row_runs"] == [[2, 3]]
    assert m["col_blocks"] == [0, 1]


def test_tap_reads_entry_operands_and_scratch():
    """CutOp's tap on a tap rank: the entry operands as the call takes them
    against the rows entry_rows laid, and every scratch operand's map after
    the call; one call only."""
    from vllm_torchtpu.runner.mk_program import CutOp

    op = CutOp.__new__(CutOp)
    op.rank = 5
    res = torch.zeros((8, 16), dtype=torch.bfloat16)
    res[:3] = 1.0
    plant = torch.zeros((1, 32, 16), dtype=torch.bfloat16)
    scr = torch.zeros((4, 256), dtype=torch.float32)
    op.roles = [
        ("res", "rows", "res", (8, 16), torch.bfloat16),
        ("plant:x", "plant", None, (1, 32, 16), torch.bfloat16),
        ("s", "scratch", None, (4, 256), torch.float32),
    ]
    op.scratch_bufs = {"s": scr}
    want_res = res.clone()
    want_res[2] = 2.0  # one row the op does not take
    op.arm_tap(
        {0: want_res.view(torch.int16).numpy(), 1: plant.view(torch.int16).numpy()}
    )
    xs = [res, plant, scr]
    op._tap_before(xs)
    scr[3, 200] = 7.0
    op._tap_after(xs)
    op._tap_before([res * 0, plant, scr])  # a second call reads nothing
    tap = op.take_tap()
    assert op.tap is None
    b = tap["before"]
    assert b["res"]["rows_nonzero"] == 3 and b["res"]["rows_equal_expected"] == 7
    assert b["res"]["equal_expected"] is False
    assert b["plant:x"]["nonzero"] == 0 and b["plant:x"]["equal_expected"] is True
    s = tap["after"]["s"]
    assert (
        s["nonzero_mag"] == 1
        and s["row_runs"] == [[3, 4]]
        and s["col_blocks"] == [0, 1]
    )
    op.rank = 1
    op.arm_tap({})
    assert op.tap is None


def test_table_check_switch(monkeypatch):
    """TPU_MK_CUT_TABLE_CHECK: on by default; 0 leaves the per-step table
    check out of the megakernel step."""
    from vllm_torchtpu import mk_envs as envs

    monkeypatch.delenv("TPU_MK_CUT_TABLE_CHECK", raising=False)
    assert envs.TPU_MK_CUT_TABLE_CHECK is True
    monkeypatch.setenv("TPU_MK_CUT_TABLE_CHECK", "0")
    assert envs.TPU_MK_CUT_TABLE_CHECK is False


# ---------------------------------------------------------------- share order

# R2-37's served context mix (16 requests, cached tokens), in its batch order.
MIX = [798713, 712012, 366635, 298866, 250843, 225048, 204638, 181557, 163410,
       142943, 124305, 112150, 96177, 81944, 65499, 40454]  # fmt: skip
MIX_ORDER = [0, 10, 12, 15, 1, 8, 13, 14, 2, 5, 7, 11, 3, 4, 6, 9]


def _tiles(seqs, kg=4096, dcp=4, il=4):
    return [MT.scan_tiles(s, kg, dcp, il) for s in seqs]


def test_share_order_on_the_served_mix():
    """In batch order the mix's first share scans its four longest requests
    (135 of 243 tiles); in the share order each share scans 56-66. Equal
    contexts keep batch order."""
    tiles = _tiles([c + 4 for c in MIX])
    order = MT.share_order(tiles, 4)
    assert order == MIX_ORDER
    work = [sum(tiles[i] for i in order[4 * p : 4 * p + 4]) for p in range(4)]
    assert work == [66, 64, 56, 57]
    for n in range(1, 17):
        assert MT.share_order(_tiles([83972] * n), 4) == list(range(n))
    assert MT.share_caps(9, 4) == [4, 4, 1]


@pytest.mark.parametrize("own_scan", [False, True])
def test_share_order_keeps_the_canonical_capture_in_batch_order(cap, own_scan):
    """The canonical d127 step (84,074-86,120 tokens) scans 6 tiles a
    request, so it and its partial steps keep batch order at 64 and 128
    rows, the step's rows in the scan or not."""
    sc = MT.ShareScan(4, 4096, own_scan, 4, 4, 4)
    tiles = sc.tiles(cap["seq_lens"][:32].tolist())
    assert set(tiles) == {6}
    for n in range(1, 33):
        assert MT.share_order(tiles[:n], 8) == list(range(n))
        if n <= 16:
            assert MT.share_order(tiles[:n], 4) == list(range(n))


def test_share_scan_tiles_follow_the_fill():
    """ShareScan.tiles counts DCP member 0's owned positions of what the
    index scan streams (mk_program.fill: the cached length under own_scan,
    else the sequence), in tiles of kg: the most any member's table lists."""
    seqs = [16388, 16389, 4, 798717, 83972]
    for own_scan in (False, True):
        sc = MT.ShareScan(4, 4096, own_scan, 4, 4, 4)
        keys = torch.tensor([s - 4 if own_scan else s for s in seqs])
        per_member = [-(-MT.owned_count(keys, m, 4, 4) // 4096) for m in range(4)]
        assert list(sc.tiles(seqs)) == per_member[0].tolist()
        assert list(sc.tiles(seqs)) == torch.stack(per_member).amax(0).tolist()
    assert MT.ShareScan(4, 4096, True, 4, 4, 4).tiles(seqs) == (1, 2, 0, 49, 6)
    assert MT.ShareScan(4, 4096, False, 4, 4, 4).tiles(seqs) == (2, 2, 1, 49, 6)


def _builder_share_order():
    """serving-roofline's share_order module, loaded from its file (its
    package's init needs jax)."""
    import importlib.util

    path = os.path.join(SR_ROOT or "", "bottomup", "compose", "share_order.py")
    spec = importlib.util.spec_from_file_location("sr_share_order", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# sha256 of serving-roofline bottomup/compose/share_order.py at the P1 line
# (v2-cmp-dcp4share d9c7c1a3e, rowcore line e772f5290), which
# runner/share_order.py keeps byte for byte.
SHARE_ORDER_SHA256 = "6607a6efb064ecd144487fbb19b2fc60fa141d2cb50921f5da1b0508ceb6e61c"


def test_share_order_is_the_builders_file_byte_for_byte():
    """The adapter deals by the builder's own rule file: runner/share_order.py
    hashes to the builder's file, mk_tables takes its rules from it, and with
    a serving-roofline tree (MK_SERVING_ROOFLINE) the two files are equal
    byte for byte. CutOp.bind compares the program root's file again under
    "group_extent" (MP.check_share_order_file)."""
    import hashlib

    from vllm_torchtpu.runner import mk_program as MP
    from vllm_torchtpu.runner import share_order as SO

    with open(SO.__file__, "rb") as f:
        mine = f.read()
    assert hashlib.sha256(mine).hexdigest() == SHARE_ORDER_SHA256
    assert MT.share_order is SO.share_order and MT.scan_tiles is SO.scan_tiles
    assert MT.share_caps is SO.share_caps and MP.SHARE_RULES == SO.RULES
    path = os.path.join(SR_ROOT or "", "bottomup", "compose", "share_order.py")
    if SR_ROOT and os.path.isfile(path):
        with open(path, "rb") as f:
            assert f.read() == mine


def _mixed_step(cap, seed=5):
    """The captured step (32 requests, 128 rows) at mixed contexts that its
    block tables hold, its positions, and its share order over shares of 8
    requests."""
    rng = np.random.default_rng(seed)
    seq = cap["seq_lens"].copy()
    seq[:32] = [int(rng.integers(6000, int(s))) for s in seq[:32]]
    t = np.arange(128)
    pos = (seq[t // 4] - 4 + t % 4).astype(np.int32)
    order = MT.share_order(_tiles(seq[:32].tolist()), 8)
    assert order != list(range(32))
    return seq, pos, order


@pytest.mark.parametrize("member", [0, 1, 2, 3])
def test_tables_from_permuted_inputs_are_the_permuted_tables(cap, member):
    """permute_step lays the step in the share order: the tables of the
    permuted inputs are the batch tables with each request at its slot, the
    page write of every own token the same, and the table check clean."""
    t = torch.from_numpy
    seq, pos, order = _mixed_step(cap)
    g = geometry(cap, member)
    qsl, bt = cap["query_start_loc"], cap["block_tables"]
    op = t(MT.order_operand(order, 32))
    src, back = MT.order_rows(order, 128)
    ids = t(np.arange(128, dtype=np.int32) + 1000)
    p_ids, p_pos, p_seq, p_qsl, p_bt = MT.permute_step(
        op, ids, t(pos), t(seq), t(qsl), t(bt), 128
    )
    assert np.array_equal(p_ids.numpy(), ids.numpy()[src])
    assert np.array_equal(p_pos.numpy(), pos[src])
    assert np.array_equal(p_qsl.numpy(), qsl)
    sq = np.asarray(order + list(range(32, 48)))
    assert np.array_equal(p_seq.numpy(), seq[sq])
    assert np.array_equal(p_bt.numpy().reshape(48, -1), bt.reshape(48, -1)[sq])
    tb = MT.fill_tables(t(seq), t(qsl), t(bt), 128, g)
    tb = {k: v.numpy() for k, v in tb.items()}
    tp = MT.fill_tables(p_seq, p_qsl, p_bt, 128, g)
    tp = {k: v.numpy() for k, v in tp.items()}
    for k in ("ptab", "ctx"):
        assert np.array_equal(tp[k], tb[k][order]), k
    assert np.array_equal(tp["row_pos"], tb["row_pos"][src])
    assert np.array_equal(tp["row_req"], np.arange(128) // 4)
    for k in ("live", "nln"):
        assert np.array_equal(tp[k], tb[k]), k
    # (the own groups and their tokens; how many groups start off a 4-row
    # boundary of the staged order follows the order)
    assert np.array_equal(tp["nlgn"][:2], tb["nlgn"][:2])

    def own(tab, rows_of):
        n = int(tab["nln"][0])
        return sorted(
            (
                int(rows_of[tab["nltok"][k]]),
                int(tab["nlrow"][k]),
                int(tab["nlrr"][tab["nlru"][k]]),
                int(tab["nlrl"][k]),
                int(tab["nlir"][tab["nliu"][k]]),
                int(tab["nlil"][k]),
            )
            for k in range(n)
        )

    assert own(tp, src) == own(tb, np.arange(128))
    groups = int(tb["nlgn"][0])
    assert sorted(np.asarray(order)[tp["nlgq"][:groups]]) == sorted(tb["nlgq"][:groups])
    ew_b = MT.engine_write_rows(t(seq), t(qsl), t(bt), 128, g).numpy()
    ew_p = MT.engine_write_rows(p_seq, p_qsl, p_bt, 128, g)
    assert np.array_equal(ew_p.numpy(), ew_b[src])
    tpt = MT.fill_tables(p_seq, p_qsl, p_bt, 128, g)
    assert MT.check_counts(tpt, p_pos, ew_p).tolist()[:5] == [1, 128, 0, 0, 0]
    # A partial step: the live requests are permuted among themselves, the
    # padding keeps its place.
    seq_q, qsl_q = _partial(cap, 20)
    order20 = MT.share_order(_tiles(seq[:20].tolist()), 8)
    seq_q[:20] = seq[:20]
    op20 = t(MT.order_operand(order20, 32))
    _i, _p, s20, q20, _b = MT.permute_step(
        op20, ids, t(pos), t(seq_q), t(qsl_q), t(bt), 128
    )
    assert np.array_equal(q20.numpy(), qsl_q)
    assert np.array_equal(s20.numpy()[20:], seq_q[20:])


class _RowBackbone:
    """A backbone whose embedding lays each token id in its row and whose
    norm adds the residual."""

    def embed_input_ids(self, ids):
        return ids.to(torch.float64)[:, None].expand(-1, 8).clone()

    def norm(self, hidden, residual):
        return hidden + residual, None


class _RowOp:
    """An op whose output row is its row's token id plus 1000 x its table
    position, and its request's first physical page in the residual's first
    column; it keeps the tables it saw."""

    front = None

    def __init__(self):
        self.seen = []

    def __call__(self, backbone, h_cols, h, tables, scratch):
        self.seen.append(tables)
        hidden = h + 1000.0 * tables["row_pos"].to(torch.float64)[:, None]
        res = torch.zeros_like(hidden)
        q = torch.clamp(tables["row_req"], min=0)
        res[:, 0] = tables["ptab"][q, 0].to(torch.float64)
        return hidden, res


def test_output_rows_come_back_in_batch_order(cap):
    """run_step with the order operand: the op takes the rows in slot order
    (its tables, tokens and positions move together, the table check stays
    clean), and the step's output rows equal batch order's row for row."""
    t = torch.from_numpy
    seq, pos, order = _mixed_step(cap)
    md = types.SimpleNamespace(
        seq_lens=t(seq),
        query_start_loc=t(cap["query_start_loc"]),
        block_tables=t(cap["block_tables"]),
    )
    ids = t(np.arange(128, dtype=np.int32) * 7 + 3)

    def step():
        return types.SimpleNamespace(
            rows=128,
            geometry=geometry(cap, 1),
            backbone=_RowBackbone(),
            op=_RowOp(),
            cols=(0, 8),
            check_acc=torch.zeros(8, dtype=torch.int32),
            member=MT.member_operand(geometry(cap, 1), torch.device("cpu")),
            entry_test=False,
        )

    plain, ordered = step(), step()
    want = mk_engine.run_step(plain, md, ids, t(pos), [])
    op = t(MT.order_operand(order, 32))
    got = mk_engine.run_step(ordered, md, ids, t(pos), [], op)
    assert torch.equal(got, want)
    assert np.array_equal(got[:, 1].numpy(), ids.numpy() + 1000.0 * pos)
    src, _back = MT.order_rows(order, 128)
    seen = ordered.op.seen[0]
    assert np.array_equal(seen["row_pos"].numpy(), pos[src])
    assert ordered.check_acc.tolist()[:5] == [1, 128, 0, 0, 0]
    assert not torch.equal(seen["ptab"], plain.op.seen[0]["ptab"])


def _order_engine(monkeypatch, seqs, bucket=64, ireq=4, own_scan=True):
    """An engine whose bucket's op splits the index over shares of `ireq`
    requests (scan tiles of 4,096 owned keys, cached positions alone under
    `own_scan`), at sequence lengths `seqs` (the scheduler's), and whose step
    keeps the order operand it is given."""
    eng = mk_engine.MkEngine.__new__(mk_engine.MkEngine)
    eng.rows, eng.ctx_cap, eng.op = [bucket], 1048576, mk_engine.StandinOp()
    eng.ops = {bucket: eng.op}
    eng.enabled, eng.unbound, eng.log_every, eng.rank = True, None, 0, 0
    eng.counts, eng.decisions, eng.calls = {}, 0, {}
    eng.by_reqs, eng._step_reqs = {}, 0
    eng._pending = eng._force = None
    eng.compare = mk_engine.Compare()
    eng.readback_left, eng.readbacks = 0, []
    eng.readback_at, eng._pending_reqs = set(), 0
    eng.flag_check, eng._flag_reads = False, []
    eng.order_on = True
    eng.share_scan = {bucket: MT.ShareScan(ireq, 4096, own_scan, 4, 4, 4)}
    eng.order_counts = {"steps": 0, "moved": 0, "unordered": 0}
    eng.geometry = MT.TableGeometry.for_cap(
        ctx_cap=1048576, num_pages=3067, page=256, dcp=4, interleave=4, member=0
    )
    seen = []

    def run(ids, pos, scratch, order=None):
        seen.append(order)
        return ids

    eng.steps, eng.scratch, eng.md_layer = {bucket: run}, [], "L0"
    n = len(seqs)
    ids = [f"r{i}" for i in range(n)]
    ib = types.SimpleNamespace(
        req_id_to_index={r: i for i, r in enumerate(ids)},
        num_computed_tokens_cpu=np.asarray(seqs) - 4,
        num_prompt_tokens=np.full(n, 1024),
        block_table=_host_table(n, 1024),
    )
    runner = types.SimpleNamespace(input_batch=ib, num_tokens_paddings=[bucket])
    sched = types.SimpleNamespace(
        # (the scheduler's dict in another order than the batch's)
        num_scheduled_tokens={r: 4 for r in reversed(ids)},
        scheduled_spec_decode_tokens={r: [-1, -1, -1] for r in ids},
        scheduled_cached_reqs=types.SimpleNamespace(
            req_ids=ids, num_computed_tokens=[s - 4 for s in seqs]
        ),
        scheduled_new_reqs=[],
        scheduled_encoder_inputs={},
        total_num_scheduled_tokens=4 * n,
    )
    md = types.SimpleNamespace(
        query_start_loc=torch.zeros(n + 1),
        seq_lens=torch.zeros(n),
        block_tables=torch.zeros(n * 1024),
    )
    eng.warm_shapes = {bucket: ((bucket,), (bucket,), (n + 1,), (n,), (n * 1024,))}
    import vllm.forward_context as fc

    monkeypatch.setattr(
        fc,
        "get_forward_context",
        lambda: types.SimpleNamespace(attn_metadata={"L0": md}),
    )
    return eng, runner, sched, seen


def test_engine_hands_the_step_its_share_order(monkeypatch):
    """begin_step orders an admitted step's requests from the scheduler's
    sequence lengths by batch index; the step gets the order operand (the
    warm-up's batch order too) and the status counts it."""
    seqs = [c + 4 for c in MIX]
    eng, runner, sched, seen = _order_engine(monkeypatch, seqs)
    eng.begin_step(runner, sched, 1)
    assert eng._order == MIX_ORDER
    x = torch.zeros(64, dtype=torch.int32)
    assert eng.try_forward(runner, x, x, None, None) is not None
    want = MT.order_operand(MIX_ORDER, 16)
    assert np.array_equal(seen[-1].numpy(), want)
    assert eng.order_counts == {"steps": 1, "moved": 1, "unordered": 0}
    # The next step at the same scan tiles reuses the order and its operand.
    eng.begin_step(runner, sched, 1)
    eng.try_forward(runner, x, x, None, None)
    assert seen[-1] is seen[-2] and eng.order_counts["steps"] == 2
    eng._force = 64
    eng.try_forward(runner, x, x, None, None)
    assert np.array_equal(seen[-1].numpy(), MT.order_operand([], 16))
    eng._force = None
    # Off: the step is called as before, with no operand.
    eng.share_scan = {}
    eng.begin_step(runner, sched, 1)
    eng.try_forward(runner, x, x, None, None)
    assert eng._order is None and seen[-1] is None


def test_own_flag_names_the_batch_request_under_the_order():
    """A raised own-token flag names its request by slot; with the step's
    share order the check names the batch request, its slot beside it."""
    own = MT.OwnFlags(["nl_t1_nlgflag"], {"nl_t1_nlgflag": [3]}, 4, 1)
    rows = np.zeros((1, 8), np.int32)
    rows[0, :4] = [1, 1, 1, 0]
    st = MT.StepFlags(None, own, 8)
    with pytest.raises(MT.OwnFlagRaised, match=r"request 1, 1 groups"):
        st.check(rows)
    with pytest.raises(MT.OwnFlagRaised, match=r"request 10 \(slot 1\), 1 groups"):
        st.check(rows, order=MIX_ORDER)


def test_order_rows_match_the_device_maps():
    order = MT.share_order(_tiles([c + 4 for c in MIX[:11]]), 4)
    assert order != list(range(11))
    src, back = MT.order_rows(order, 64)
    op = torch.from_numpy(MT.order_operand(order, 16))
    assert np.array_equal(MT.slot_rows(op[:16], 64).numpy(), src)
    assert np.array_equal(MT.slot_rows(op[16:], 64).numpy(), back)
    assert np.array_equal(src[back], np.arange(64))
    assert np.array_equal(src[44:], np.arange(44, 64))
    with pytest.raises(ValueError):
        MT.order_operand([0, 0], 16)


# The 64-row step's kept-form units at the cap of 1,048,576 with 3,104 pool
# pages (mk_serve fill_spec's "kunit"): units of 32 registers, 2,048 kept keys
# a row, 2,048 slot rows of scores a row over the share's 16 rows.
KUNIT_64 = dict(
    unit=32, entries=128, kept=2048, icap=2048, tail0=32768, R=16, head=8, words=4
)


class _UnitsOp:
    """An op that lays each index share's units table from the tables it is
    given, as mk_program.fill does for DCP member 0 (shares of 4 requests)."""

    front = None

    def __init__(self, ireq=4, T=4):
        self.ireq, self.T = ireq, T
        self.units = []

    def __call__(self, backbone, h_cols, h, tables, scratch):
        from vllm_torchtpu.runner import mk_program as MP

        ctx = tables["ctx"].to(torch.int32)
        n_live = tables["live"][1:2].to(torch.int32)
        j = torch.arange(self.ireq, dtype=torch.int32)
        got = []
        for q0 in range(0, ctx.shape[0], self.ireq):
            nq = torch.clamp(n_live - q0, 0, self.ireq)
            valid = j < nq
            cq = torch.where(valid, ctx[q0 + j], torch.zeros_like(j))
            got.append(
                MP.share_units(
                    KUNIT_64,
                    cq,
                    valid,
                    nq * self.T,
                    T=self.T,
                    member=0,
                    world=4,
                    il=4,
                    irows=self.ireq * self.T,
                )  # fmt: skip
            )
        self.units.append(got)
        return h, torch.zeros_like(h)


def _host_units(cached, slots=16, ireq=4, T=4, member=0, dcp=4, il=4):
    """Each share's units table from the live requests' cached lengths in slot
    order, each row's visible keys counted on the host."""
    from vllm_torchtpu.runner import mk_program as MP

    out = []
    for q0 in range(0, slots, ireq):
        vis = []
        for q in range(q0, q0 + ireq):
            for r in range(T):
                n = cached[q] + r + 1 if q < len(cached) else 0
                p = np.arange(n)
                vis.append(int(((p // il) % dcp == member).sum()))
        nrows = max(0, min(ireq, len(cached) - q0)) * T
        out.append(
            MP.kept_unit_table(
                torch.tensor(vis, dtype=torch.int32),
                torch.tensor([nrows], dtype=torch.int32),
                irows=ireq * T,
                **KUNIT_64,
            )
        )
    return out


@pytest.mark.parametrize("live", [16, 11])
def test_units_table_reads_the_share_order(live):
    """The share order and the kept form's units together: each share's
    units table, laid from the tables of the step run with the order operand,
    is the host's table over the requests at their share slots, and the table
    of the same step handed over in that order with no operand; batch order
    lays other tables."""
    t = torch.from_numpy
    T, R, rows = 4, 16, 64
    seqs = [c + T for c in MIX[:live]]
    order = MT.share_order(_tiles(seqs), 4)
    assert order != list(range(live))
    g = MT.TableGeometry.for_cap(
        ctx_cap=1048576, num_pages=4096, page=256, dcp=4, interleave=4, member=0
    )
    W = 1048576 // (256 * 4)

    def step_of(lens):
        seq = np.zeros(R, np.int32)
        seq[: len(lens)] = lens
        qsl = np.minimum(np.arange(R + 1), len(lens)).astype(np.int32) * T
        bt = np.zeros((R, W), np.int32)
        o = 1
        for q, s in enumerate(lens):
            v = -(-s // (256 * 4))  # the request's KV pages a DCP member
            bt[q, :v] = np.arange(o, o + v) % 4095 + 1
            o += v
        pos = np.zeros(rows, np.int32)
        pos[: len(lens) * T] = np.concatenate([np.arange(s - T, s) for s in lens])
        md = types.SimpleNamespace(
            seq_lens=t(seq), query_start_loc=t(qsl), block_tables=t(bt.reshape(-1))
        )
        return md, t(pos)

    def run(lens, op=None):
        st = types.SimpleNamespace(
            rows=rows,
            geometry=g,
            backbone=_RowBackbone(),
            op=_UnitsOp(),
            cols=(0, 8),
            check_acc=torch.zeros(8, dtype=torch.int32),
            member=MT.member_operand(g, torch.device("cpu")),
            entry_test=False,
        )
        md, pos = step_of(lens)
        ids = torch.arange(rows, dtype=torch.int32)
        mk_engine.run_step(st, md, ids, pos, [], op)
        return st.op.units[0]

    ordered = run(seqs, t(MT.order_operand(order, R)))
    slot_seqs = [seqs[q] for q in order]
    handed = run(slot_seqs)
    plain = run(seqs)
    want = _host_units([s - T for s in slot_seqs])
    for got_o, got_h, w in zip(ordered, handed, want):
        assert torch.equal(got_o, w)
        assert torch.equal(got_h, w)
    assert any(not torch.equal(a, w) for a, w in zip(plain, want))
    # The longest request (798,717 tokens) is a row of 7 units in its share.
    n_multi = [int(w[2]) for w in want]
    assert sum(n_multi) > 0 and max(int(w[0]) for w in want) >= 16


@pytest.mark.skipif(
    not SR_ROOT
    or not os.path.isfile(
        os.path.join(SR_ROOT, "bottomup", "templates", "qsa_index.py")
    ),
    reason="no serving-roofline tree (MK_SERVING_ROOFLINE)",
)
def test_units_table_equals_the_builders():
    """The device units table is the builder's (qsa_index.kept_unit_table)
    on the mix in its share order, its partial steps and random rows, with
    the step's entries from the pool (qsa_index.kept_unit_entries)."""
    import random
    import sys

    sys.path.insert(0, SR_ROOT)
    from bottomup.templates import qsa_index as QI

    from vllm_torchtpu.runner import mk_program as MP

    assert QI.kept_unit_entries(16, 4, 3104 * 256, 32, 16) == KUNIT_64["entries"]
    assert (KUNIT_64["head"], KUNIT_64["words"]) == (QI.KU_HEAD, QI.KU_WORDS)
    kw = {k: v for k, v in KUNIT_64.items() if k not in ("head", "words")}
    cases = []
    for live in range(1, 17):
        seqs = [c + 4 for c in MIX[:live]]
        slot = [seqs[q] - 4 for q in MT.share_order(_tiles(seqs), 4)]
        for q0 in range(0, 16, 4):
            vis = [
                int(MT.owned_count(torch.tensor(slot[q] + r + 1), 0, 4, 4))
                if q < live else 0
                for q in range(q0, q0 + 4) for r in range(4)
            ]  # fmt: skip
            cases.append((vis, max(0, min(4, live - q0)) * 4))
    rng = random.Random(5)
    for _ in range(200):
        nrows = rng.randint(0, 4) * 4
        vis = [rng.choice([0, rng.randint(1, 2048), rng.randint(1, 1 << 18)])
               for _ in range(16)]  # fmt: skip
        cases.append((vis, nrows))
    for vis, nrows in cases:
        want = QI.kept_unit_table(vis, nrows, irows=16, **kw)
        got = MP.kept_unit_table(
            torch.tensor(vis, dtype=torch.int32),
            torch.tensor([nrows], dtype=torch.int32),
            irows=16,
            **KUNIT_64,
        )
        assert np.array_equal(got.numpy(), want), (vis, nrows)


def test_share_order_switch_is_off_and_outside_the_compile_key(monkeypatch):
    """TPU_MK_CUT_SHARE_ORDER: off by default, and out of the compile key (it
    changes only the step program's graph, whose folder carries it)."""
    from vllm_torchtpu import mk_envs as envs
    from vllm_torchtpu.compilation import tpu_compiler as TC

    monkeypatch.delenv("TPU_MK_CUT_SHARE_ORDER", raising=False)
    assert envs.TPU_MK_CUT_SHARE_ORDER is False
    monkeypatch.setenv("TPU_MK_CUT_SHARE_ORDER", "1")
    assert envs.TPU_MK_CUT_SHARE_ORDER is True
    assert "TPU_MK_CUT_SHARE_ORDER" in TC._MK_COMPILE_ENV_IGNORED


def test_share_scan_from_the_fill_spec():
    def spec(*kinds):
        return {
            "reqs": 16,
            "T": 4,
            "world": 4,
            "il": 4,
            "dsa": {
                f"k{i}": {"ireq": r, "picks": p, "kg": 4096, "own_scan": o}
                for i, (r, p, o) in enumerate(kinds)
            },
        }

    assert MT.share_scan(spec((4, True, True))) == MT.ShareScan(4, 4096, True, 4, 4, 4)
    assert MT.share_scan(spec((4, True, False), (16, False, True))) == MT.ShareScan(
        4, 4096, False, 4, 4, 4
    )
    assert MT.share_scan(spec((16, True, True))) is None
    assert MT.share_scan(spec((4, False, True))) is None
    with pytest.raises(ValueError):
        MT.share_scan(spec((4, True, True), (8, True, True)))
    with pytest.raises(ValueError):
        MT.share_scan(spec((4, True, True), (4, True, False)))


# ------------------------------------------- the group_extent share deal (P1)

# The 8-live capture's cached tokens (d127pd8) and the 16-live capture's
# (duocap16k/64tok-c0-s0), batch order: cmp-dcp4share data/share-table.md.
P1_C8 = [763708, 144499, 140633, 138508, 123989, 105107, 89284, 78783]
P1_C16 = [763708, 364147, 284129, 275734, 257286, 160011, 144499, 140633,
          138508, 131015, 123989, 105107, 89284, 78783, 74608, 36763]  # fmt: skip
P1_BOUNDS_8 = [0, 1, 3, 5, 8]


def _p1_scan(shares=4):
    return MT.ShareScan(4, 2048, True, 4, 4, 4, "group_extent", shares)


def _p1_spec(rank, rule="group_extent", form="prefix_2"):
    """The b64 front spec (TP16 DCP4, kinds t0 and t2 split over 4 shares of
    4 requests) under `rule`: "group_extent" names the rule and lays S1b's
    run-time shares for kind t0 (its live requests operand's words 8 .. 12)."""
    spec = _front_spec(rank, form)
    if rule != "scan_tiles":
        spec["share_rule"] = rule
    s1b = {"pt": "mla_t0_s1bpt", "own": "mla_t0_s1bown", "nreq": "mla_t0_s1bnreq",
           "req_cap": 16, "pt_cap": 64, "T": 4, "own_words": 128,
           "lim_off": 64}  # fmt: skip
    if rule != "scan_tiles":
        s1b.update(shares=4, bound0=8)
    spec["s1b"] = {"t0": s1b}
    return spec


def _p1_readers(form="prefix_2"):
    """Every step-table word the deal's bounds reach for kinds t0 and t2
    (serving-roofline decode_mla.share_readers on the front spec: the a2a
    form has no merge reader; S1b's bounds on kind t0)."""
    out = {}
    for c in FRONT_DSA:
        rs = [{"table": f"dsai_{c}_scal", "word": 2, "reads": "requests"},
              {"table": f"dsai_{c}_scal", "word": 6, "reads": "first row"},
              {"table": f"dsai_{c}_scal", "word": 4, "reads": "rows"},
              {"table": f"dsar_{c}_scal", "word": 4, "reads": "rows"}]  # fmt: skip
        if form == "prefix_2":
            rs.append({"table": f"dsa2_{c}_scal", "word": 4, "reads": "rows"})
        if c == "t0":
            rs += [{"table": "mla_t0_s1bnreq", "word": 8 + k, "reads": f"bound {k}"}
                   for k in range(5)]  # fmt: skip
        out[c] = rs
    return out


def _share_words_ref(readers, bounds, pos, T):
    """serving-roofline decode_mla.share_words (d9c7c1a3e), the expected rule
    of the share words gate."""
    q0, n = int(bounds[pos]), int(bounds[pos + 1] - bounds[pos])
    want = {"requests": n, "first row": q0 * T, "rows": n * T, "share": int(pos)}
    out = {}
    for r in readers:
        rd = r["reads"]
        out[(r["table"], int(r["word"]))] = (
            int(bounds[int(rd.split()[1])]) if rd.startswith("bound ") else want[rd]
        )
    return out


def _p1_fill(cap, rank, bounds, live, rule="group_extent"):
    """The fill of rank `rank` on the captured step's first `live` requests
    under `rule`, the deal's `bounds` in tables["share_bounds"]."""
    from vllm_torchtpu.runner import mk_program as MP

    spec = _p1_spec(rank, rule)
    lens = _front_lens("prefix_2")
    seq, qsl = _partial(cap, live)
    tb = tables(cap, rank % 4, rows=64, seq=seq[:48], qsl=qsl[:49])
    if bounds is not None:
        tb["share_bounds"] = torch.tensor(bounds, dtype=torch.int32)
    cs = torch.zeros((131072, 64), dtype=torch.bfloat16)
    rank_op = MP.rank_operand(spec, rank * 4, torch.device("cpu"))
    return spec, tb, MP.fill(spec, tb, lens, cs, 1, rank_op)


def _words(out, readers):
    return {
        (r["table"], int(r["word"])): int(out[r["table"]].reshape(-1)[int(r["word"])])
        for rs in readers.values()
        for r in rs
    }


@pytest.mark.parametrize("bounds", [P1_BOUNDS_8, [0, 2, 2, 5, 8], [0, 4, 8, 8, 8]])
def test_group_extent_fill_lays_each_share_from_the_bounds(cap, bounds):
    """Under "group_extent" each rank's share takes slots bounds[p] ..
    bounds[p + 1] - 1: its index requests (S_NREQ, the request table's rows
    from that slot), its first row of the step's rows and its rows in the
    index's, rows item's and second round's scalars, its trig rows; S1b's
    live requests operand holds the bounds in words 8 .. 12 after the live
    count. Every reader's word is what the builder's share_words gives; the
    rows item's landing segment stays at p x irows."""
    readers = _p1_readers()
    for rank in range(16):
        p = rank // 4
        spec, tb, out = _p1_fill(cap, rank, bounds, 8)
        assert _words(out, readers) == {
            k: v
            for c in FRONT_DSA
            for k, v in _share_words_ref(readers[c], bounds, p, 4).items()
        }
        q0, nq = bounds[p], bounds[p + 1] - bounds[p]
        for c in FRONT_DSA:
            req = out[f"dsai_{c}_req"].reshape(-1)[: 4 * 16].reshape(4, 16)
            ctx = tb["ctx"]
            for j in range(4):
                live = j < nq
                assert int(req[j, FRONT_SLOTS["R_CTX"]]) == (
                    int(ctx[q0 + j]) if live else 0
                )
                assert int(req[j, FRONT_SLOTS["R_ROW0"]]) == (4 * j if live else 0)
                assert int(req[j, FRONT_SLOTS["R_CTAB"]]) == (
                    (q0 + j) * 1024 if live else 0
                )
            assert int(out[f"dsar_{c}_scal"][6]) == p * 16
        nreq = out["mla_t0_s1bnreq"].tolist()
        assert nreq[0] == 8 and nreq[8:13] == bounds and nreq[13:] == [0] * 3


@pytest.mark.parametrize("form", ["mg", "prefix_2", "k5"])
def test_group_extent_front_graph_is_one_graph_across_ranks(cap, form, monkeypatch):
    """Under "group_extent" the step's front graph, with the order operand
    and its bounds, traces to one graph, constants included, on ranks of
    every DCP member and share: the bounds reach the fill as an operand and
    each rank's share is read from its rank operand. Run, each rank's index
    scalars are its share's under the deal of the captured step's first 9
    requests."""
    import vllm.distributed

    from vllm_torchtpu.runner import mk_program as MP

    monkeypatch.setattr(MP, "check_bases", lambda names, xs: None)
    monkeypatch.setattr(
        vllm.distributed,
        "tensor_model_parallel_all_gather",
        lambda x, dim=0: torch.cat([x] * 16, dim),
    )
    seq, _qsl = _partial(cap, 9)
    sc = _p1_scan()
    order, bounds = sc.deal([int(x) for x in seq[:9]])
    op = MT.order_operand(order, 16, bounds).tolist()

    def spec_fn(rank, form):
        spec = _p1_spec(rank, form=form)
        del spec["s1b"]
        return spec

    ref = _front_run(cap, 0, form, True, order=op, spec_fn=spec_fn)
    for rank in (5, 10, 15):
        assert _front_run(cap, rank, form, True, order=op, spec_fn=spec_fn) == ref
    for rank in (0, 5, 10, 15):
        got = _front_run(cap, rank, form, False, order=op, spec_fn=spec_fn)
        p = rank // 4
        w = got["dsai_t0_scal"].tolist()
        n = bounds[p + 1] - bounds[p]
        assert (w[2], w[4], w[6]) == (n, 4 * n, 4 * bounds[p]), (rank, bounds)


def test_group_extent_fill_refuses_a_step_without_bounds(cap):
    """A "group_extent" fill takes the step's bounds; S1b's run-time shares
    take shares + 1 of them."""
    with pytest.raises(ValueError, match="share bounds"):
        _p1_fill(cap, 0, None, 8)
    with pytest.raises(ValueError, match="take the step's 5 bounds"):
        _p1_fill(cap, 0, [0, 4, 8], 8)


def test_a_reader_left_on_p_ireq_differs_on_a_partial_deal(cap):
    """The words control (Ruling 511.2 (a)): readers left on the live-prefix
    shares (share p from p x ireq: the scan_tiles fill) read otherwise than
    the deal's words on the partial deals [1, 2, 2, 3] and [2, 2, 2, 2] at 8
    live, in non-empty shares' words; they read alike on the full 16-live
    deal. On the live-prefix deal itself only an empty share's first row
    differs (p x ireq x T against the live count's row), which no reader of
    an empty share takes."""
    readers = _p1_readers()
    readers = {c: [r for r in rs if not r["reads"].startswith("bound")]
               for c, rs in readers.items()}  # fmt: skip

    def differ(bounds, live):
        out = set()
        for rank in range(0, 16, 4):
            p = rank // 4
            _s, _t, base = _p1_fill(cap, rank, None, live, "scan_tiles")
            got = _words(base, readers)
            for c in FRONT_DSA:
                for k, v in _share_words_ref(readers[c], bounds, p, 4).items():
                    if got[k] != v:
                        out.add(
                            (p, bounds[p + 1] > bounds[p], k[0].split("_")[0], k[1])
                        )
        return out

    for bounds in (P1_BOUNDS_8, [0, 2, 4, 6, 8]):
        assert any(nonempty for _p, nonempty, _t, _w in differ(bounds, 8)), bounds
    assert differ([0, 4, 8, 12, 16], 16) == set()
    assert differ([0, 4, 8, 8, 8], 8) == {(3, False, "dsai", 6)}


def test_scan_tiles_fill_is_unchanged_by_the_rule_switch(cap):
    """A key without "share_rule" (scan_tiles, and every DCP16 key, whose
    index splits no requests) fills as before, whether or not the step
    carries share bounds. A "group_extent" fill given the live-prefix bounds
    lays every non-empty share's tables as the scan_tiles fill does, S1b's
    bound words apart; an empty share takes no request and no row either
    way."""
    from vllm_torchtpu.runner import mk_program as MP

    for rank in (0, 5, 10, 15):
        _s, _t, base = _p1_fill(cap, rank, None, 11, "scan_tiles")
        _s, _t, with_b = _p1_fill(cap, rank, [0, 4, 8, 11, 11], 11, "scan_tiles")
        _s, _t, p1 = _p1_fill(cap, rank, [0, 4, 8, 11, 11], 11)
        assert sorted(base) == sorted(with_b) == sorted(p1)
        for k in base:
            assert torch.equal(base[k], with_b[k]), k
            if k != "mla_t0_s1bnreq" and rank // 4 < 3:
                assert torch.equal(base[k], p1[k]), k
        if rank // 4 == 3:
            for c in FRONT_DSA:
                for out in (base, p1):
                    w = out[f"dsai_{c}_scal"].tolist()
                    assert w[2] == 0 and w[4] == 0
    # DCP16: no split, no rule, no bounds read.
    spec = _front_spec(0, "prefix_2")
    for d in spec["dsa"].values():
        d["ireq"], d["share_pos"] = 16, 0
    assert MT.share_scan(spec) is None and MP.adapter_rule(spec) is None


def test_share_scan_reads_the_rule_and_share_ranks():
    spec = _p1_spec(0)
    assert MT.share_scan(spec) == _p1_scan()
    del spec["s1b"]
    assert MT.share_scan(spec) == _p1_scan()
    spec["s1b"] = {"a": {"shares": 4}, "b": {"shares": 5}}
    with pytest.raises(ValueError, match="run-time shares"):
        MT.share_scan(spec)
    spec = _p1_spec(0, "scan_tiles")
    assert MT.share_scan(spec) == MT.ShareScan(4, 2048, True, 4, 4, 4)
    spec["share_rule"] = "index_pages"
    with pytest.raises(ValueError, match="one of"):
        MT.share_scan(spec)
    spec = _p1_spec(0)
    for d in spec["dsa"].values():
        d["ireq"] = 16
    with pytest.raises(ValueError, match="no index kind splits"):
        MT.share_scan(spec)


def test_order_operand_carries_the_bounds_after_the_maps():
    sc = _p1_scan()
    order, bounds = sc.deal([c + 4 for c in P1_C8])
    assert bounds == P1_BOUNDS_8 and sorted(order) == list(range(8))
    op = MT.order_operand(order, 16, bounds)
    assert op.tolist() == MT.order_operand(order, 16).tolist() + bounds
    assert sc.prefix_bounds(8) == [0, 4, 8, 8, 8]
    assert sc.prefix_bounds(16) == [0, 4, 8, 12, 16]
    with pytest.raises(ValueError, match="not the shares"):
        MT.order_operand(order, 16, [0, 4, 8, 12, 16])


def _p1_engine(monkeypatch, seqs, ids=None):
    """_order_engine's engine under a "group_extent" key, the scheduler's
    requests `ids` (r0 .. by default) at batch indices 0 .. in that order."""
    eng, runner, sched, seen = _order_engine(monkeypatch, seqs, own_scan=True)
    eng.share_scan = {64: _p1_scan()}
    eng.deal_time = mk_engine.DealTime()
    _p1_batch(runner, sched, seqs, ids)
    return eng, runner, sched, seen


def _p1_batch(runner, sched, seqs, ids=None):
    """Lays the input batch and the scheduler's requests: `ids` at batch
    indices 0 .., sequence lengths `seqs`."""
    ids = ids or [f"r{i}" for i in range(len(seqs))]
    runner.input_batch.req_id_to_index = {r: i for i, r in enumerate(ids)}
    runner.input_batch.num_computed_tokens_cpu = np.asarray(seqs) - 4
    sched.num_scheduled_tokens = {r: 4 for r in reversed(ids)}
    sched.scheduled_cached_reqs = types.SimpleNamespace(
        req_ids=list(ids), num_computed_tokens=[s - 4 for s in seqs]
    )
    sched.scheduled_spec_decode_tokens = {r: [-1, -1, -1] for r in ids}
    sched.total_num_scheduled_tokens = 4 * len(ids)


def test_engine_deals_once_per_live_set(monkeypatch):
    """Under "group_extent" begin_step deals the live requests by the rule
    (ShareScan.deal over the scheduler's sequences) and keeps the deal while
    the live requests stay: growing contexts reuse it and its operand, a
    batch reordering of the same requests maps it to their new indices, a
    join or a finish deals again. The call takes the order operand with the
    bounds after the maps; the warm-up's call its requests in batch order
    and their live-prefix bounds. The host time is counted a step."""
    seqs = [c + 4 for c in P1_C8]
    eng, runner, sched, seen = _p1_engine(monkeypatch, seqs)
    eng.begin_step(runner, sched, 1)
    order, bounds = _p1_scan().deal(seqs)
    assert (eng._order, eng._bounds) == (order, bounds) and bounds == P1_BOUNDS_8
    x = torch.zeros(64, dtype=torch.int32)
    eng.try_forward(runner, x, x, None, None)
    assert seen[-1].tolist() == MT.order_operand(order, 16, bounds).tolist()
    assert eng.deal_time.steps == 1 and eng.deal_time.deals == 1
    # Contexts grow: the same deal, the same operand.
    _p1_batch(runner, sched, [s + 4 for s in seqs])
    eng.begin_step(runner, sched, 1)
    eng.try_forward(runner, x, x, None, None)
    assert seen[-1] is seen[-2] and eng.deal_time.deals == 1
    # The same requests at other batch indices: the deal's requests mapped.
    ids = [f"r{i}" for i in range(8)]
    perm = ids[::-1]
    _p1_batch(runner, sched, seqs[::-1], perm)
    eng.begin_step(runner, sched, 1)
    assert eng.deal_time.deals == 1 and eng._bounds == bounds
    assert [perm[i] for i in eng._order] == [ids[i] for i in order]
    eng.try_forward(runner, x, x, None, None)
    # A finish deals again; so does a join.
    _p1_batch(runner, sched, seqs[:7], ids[:7])
    eng.begin_step(runner, sched, 1)
    assert (eng._order, eng._bounds) == _p1_scan().deal(seqs[:7])
    eng.try_forward(runner, x, x, None, None)
    _p1_batch(runner, sched, seqs[:7] + [900004], ids[:7] + ["r9"])
    eng.begin_step(runner, sched, 1)
    assert (eng._order, eng._bounds) == _p1_scan().deal(seqs[:7] + [900004])
    eng.try_forward(runner, x, x, None, None)
    assert eng.deal_time.deals == 3 and eng.deal_time.steps == 5
    rec = eng._deal_status()
    assert rec["rule"] == {"64": ["group_extent", 4]}
    assert rec["host"]["steps"] == 5 and rec["host"]["deals"] == 3
    # The warm-up's forced call: batch order, 16 requests in the live-prefix
    # shares; not counted.
    eng._force = 64
    md = types.SimpleNamespace(
        query_start_loc=torch.zeros(9), seq_lens=torch.zeros(48),
        block_tables=torch.zeros(8 * 1024),
    )  # fmt: skip
    assert eng._warm_deal(64, md) == (list(range(16)), [0, 4, 8, 12, 16])
    eng._force = None
    assert eng.deal_time.steps == 5
    # The scheduled requests not the batch's first ones: batch order in the
    # live-prefix shares.
    _p1_batch(runner, sched, seqs[:7], ids[:7])
    runner.input_batch.req_id_to_index = {r: i + 1 for i, r in enumerate(ids[:7])}
    runner.input_batch.num_computed_tokens_cpu = np.asarray(seqs) - 4
    eng.begin_step(runner, sched, 1)
    assert eng._order == list(range(7)) and eng._bounds == [0, 4, 7, 7, 7]
    assert eng.order_counts["unordered"] == 1


def test_engine_refuses_a_group_extent_key_without_the_order_operand():
    """The deal's bounds ride the order operand: a "group_extent" call
    without them is refused."""
    eng = mk_engine.MkEngine.__new__(mk_engine.MkEngine)
    eng.share_scan = {64: _p1_scan()}
    eng._operand_memo, eng._force = None, None
    eng.counted, eng.steps = {}, {64: lambda *a: a}
    eng._quar = lambda b: False
    x = torch.zeros(64, dtype=torch.int32)
    with pytest.raises(ValueError, match="takes the deal's share bounds"):
        eng._run(64, x, x, list(range(8)), None)


# The warm-up's dummy runs: request slots and table entries a request.
WARM_REQS, WARM_BLOCKS = 48, 8


def _warm_engine(monkeypatch, rule, reads_tables_only, probe):
    """An engine of buckets 64 and 32 whose index splits over shares of 4
    requests by `rule` ("group_extent", "scan_tiles", or None: no share
    order), and a runner whose dummy run lays a warm-up step's metadata
    (WARM_REQS request slots, zero lengths and block tables) and calls the
    engine's forward as tpu_runner._forward_model does. With `probe` set,
    TPU_MK_PAGE0_PROBE is that period and the page 0 probe wraps the runner.
    Returns the engine, the runner, the order operand each step call took
    (None without one), the seq_lens each call saw, and the probe's lines."""
    from vllm_torchtpu.runner import page0_probe

    eng, _, _, _ = _order_engine(monkeypatch, [8] * 16)
    eng.rows = [64, 32]
    eng.op = types.SimpleNamespace(reads_tables_only=reads_tables_only)
    eng.ops = {64: eng.op, 32: eng.op}
    scans = {
        "group_extent": _p1_scan(),
        "scan_tiles": MT.ShareScan(4, 2048, True, 4, 4, 4),
    }
    eng.share_scan = {} if rule is None else {64: scans[rule], 32: scans[rule]}
    eng.warm_shapes = {}
    eng.layer_pools = [
        types.SimpleNamespace(layer=3, pools={"nope": torch.zeros(4, 8)})
    ]
    fc = types.SimpleNamespace(attn_metadata=None)
    import vllm.forward_context

    monkeypatch.setattr(vllm.forward_context, "get_forward_context", lambda: fc)
    monkeypatch.setattr("vllm_torchtpu.utils.synchronize_tensors", lambda *a: None)
    seen, lens = [], []

    def step(ids, pos, scratch, order=None):
        seen.append(order)
        lens.append(fc.attn_metadata["L0"].seq_lens.clone())
        return ids

    eng.steps = {64: step, 32: step}

    def dummy_run(num_tokens, num_reqs, num_blocks, use_max_model_len=True):
        fc.attn_metadata = {
            "L0": types.SimpleNamespace(
                query_start_loc=torch.zeros(num_reqs + 1, dtype=torch.int32),
                seq_lens=torch.zeros(num_reqs, dtype=torch.int32),
                block_tables=torch.zeros(num_reqs * num_blocks, dtype=torch.int32),
            )
        }
        x = torch.zeros(num_tokens, dtype=torch.int32)
        try:
            return eng.try_forward(runner, x, x, None, None)
        finally:
            fc.attn_metadata = None

    @contextlib.contextmanager
    def precompile_timed(name):
        yield

    runner = types.SimpleNamespace(
        _mk_engine=eng,
        _dummy_run=dummy_run,
        num_reqs_max_model_len=WARM_REQS,
        max_num_blocks_per_req=WARM_BLOCKS,
        initialize_kv_cache=lambda *a, **k: None,
        _precompile_timed=precompile_timed,
        execute_model=lambda *a, **k: None,
    )
    lines = []
    if probe:
        monkeypatch.setenv("TPU_MK_PAGE0_PROBE", str(probe))
    else:
        monkeypatch.delenv("TPU_MK_PAGE0_PROBE", raising=False)
    monkeypatch.setattr(page0_probe.atexit, "register", lambda f: None)
    monkeypatch.setattr(
        page0_probe,
        "logger",
        types.SimpleNamespace(warning=lambda f, *a: lines.append(f % a)),
    )
    page0_probe.install(runner)
    assert (runner._dummy_run is dummy_run) == (not probe)
    return eng, runner, seen, lens, lines


@pytest.mark.parametrize("probe", [0, 500])
@pytest.mark.parametrize("reads_tables_only", [False, True])
@pytest.mark.parametrize("rule", ["group_extent", "scan_tiles", None])
def test_warm_up_dummy_runs_at_every_bucket(
    monkeypatch, rule, reads_tables_only, probe
):
    """MkEngine._dummy, the megakernel warm-up's forced call of each bucket,
    under every share rule, with the stock or the warm-up's own metadata
    (WarmStep), with the page 0 probe on and off. Under "group_extent" the
    call's order operand holds the warm-up's live requests in batch order
    and their live-prefix bounds, the form an unordered served step takes,
    and its live count is the requests the warm-up's metadata lays; under
    "scan_tiles" batch order alone; with no share order no operand. Its
    control: the call with no live order beside the bounds raises in
    order_operand."""
    eng, runner, seen, lens, lines = _warm_engine(
        monkeypatch, rule, reads_tables_only, probe
    )
    for rows in eng.rows:
        step = eng.steps[rows]
        eng._dummy(runner, rows)
        assert eng._force is None and eng.steps[rows] is step
        R = rows // MT.ROWS_PER_REQ
        live = min(R, WARM_REQS)
        if rule is None:
            assert seen[-1] is None
            continue
        op = seen[-1].numpy().tolist()
        assert op[: 2 * R] == list(range(R)) * 2
        if rule == "scan_tiles":
            assert op == MT.order_operand([], R).tolist()
            continue
        bounds = eng.share_scan[rows].prefix_bounds(live)
        assert op == MT.order_operand(list(range(live)), R, bounds).tolist()
        assert op[2 * R :] == bounds and bounds[-1] == live
        if reads_tables_only:
            # (WarmStep's metadata: the operand's live count is its requests)
            assert int((lens[-1] > 0).sum()) == bounds[-1]
    if probe:
        assert lines[0] == f"PAGE0_PROBE installed (period {probe} served steps)"
        rec = json.loads(lines[1].split(" ", 1)[1])
        assert rec["tag"] == "dummy#1" and rec["rows"] == 64
        assert rec["mk_forced"] == 64 and rec["words"] == 0
    else:
        assert lines == []
    if rule == "group_extent":
        eng._operand_memo = None
        eng._warm_deal = lambda b, md: (None, eng.share_scan[b].prefix_bounds(16))
        with pytest.raises(
            ValueError,
            match=re.escape("bounds [0, 4, 8, 12, 16]: not the shares of 0 live"),
        ):
            eng._dummy(runner, 64)
        assert eng._force is None


def test_deal_host_time_is_printed_in_the_host_phases(monkeypatch):
    """The share order's host time a step goes into the leg's HOSTPHASES line
    as the nested phase mk_share_deal, outside the phases' total."""
    from vllm_torchtpu.runner import host_phases as HP

    lines = []
    monkeypatch.setattr(HP, "_EVERY", 2)
    monkeypatch.setattr(HP, "_samples", {})
    monkeypatch.setattr(HP, "_nested", {})
    monkeypatch.setattr(HP, "_last", None)
    monkeypatch.setattr(HP, "_steps", 0)
    monkeypatch.setattr(
        HP, "logger", types.SimpleNamespace(info=lambda f, *a: lines.append(f % a))
    )
    seqs = [c + 4 for c in P1_C8]
    eng, runner, sched, seen = _p1_engine(monkeypatch, seqs)
    x = torch.zeros(64, dtype=torch.int32)
    for _ in range(2):
        HP.begin_step()
        eng.begin_step(runner, sched, 1)
        HP.mark("reorder_count")
        eng.try_forward(runner, x, x, None, None)
        HP.mark("forward_dispatch")
    HP.begin_step()
    (line,) = lines
    assert " within: mk_share_deal=" in line
    head = line.split(" within: ")[0]
    assert "mk_share_deal" not in head


def _p1_guard(order_words=(1,)):
    """A guard reader of kind t0 split over 4 shares of 4 requests (rank r in
    share r // 4) with rank 9's guard row raised at its share's request j."""
    words = {w: i for i, w in enumerate(MT.GUARD_WORDS)}
    shares = {"dsai_t0_guard": (4, [r // 4 for r in range(16)])}
    g = MT.GuardFlags(["dsai_t0_guard"], {"dsai_t0_guard": [3]}, words, 4, 16, shares)
    rows = np.zeros((16, 8), np.int32)
    rows[9, :7] = [1, order_words[0], 4 * order_words[0], 0, 900, 512, 899996]
    return g, rows


def test_a_split_guard_names_its_slot_from_the_share_bounds():
    """A split index's guard records its share's request j: under the deal
    its slot is bounds[p] + j, under the live-prefix shares p x ireq + j, and
    the batch request is the order's at that slot. A guard of an unsplit
    index names the slot it records."""
    g, rows = _p1_guard()
    order = _p1_scan().deal([c + 4 for c in P1_C8])[0]
    (h,) = g.hits(rows, order=order, bounds=P1_BOUNDS_8)
    assert (h["slot"], h["share"], h["share_req"]) == (4, 2, 1)
    assert h["request"] == order[4]
    (h,) = g.hits(rows)
    assert (h["slot"], h["request"]) == (9, 9)
    (line,) = g.faults(rows, order=order, bounds=P1_BOUNDS_8)
    assert f"request {order[4]} (slot 4) (share 2 request 1)" in line
    plain = MT.GuardFlags(["dsai_t0_guard"], {}, dict(g.words), 4, 16)
    assert [h["slot"] for h in plain.hits(rows)] == [1]


def test_the_quarantine_names_the_batch_request_under_the_deal():
    """The deal keeps the live prefix: a quarantine bit's step row // 4 is
    its slot, named by the batch request the deal's order puts there
    (QuarFlags.named, as under scan_tiles). Rank 4's bit 1 at 64 rows is row
    17, slot 4."""
    order = _p1_scan().deal([c + 4 for c in P1_C8])[0]
    st = MT.StepFlags(None, None, 8, quar=MT.QuarFlags(["row_quar_flag"], 64, 16))
    g = np.zeros((16, 8), np.int32)
    g[4, MT.QUAR_MASK], g[4, MT.QUAR_LAYER], g[4, MT.QUAR_POINT] = 0b10, 5, 1
    ids = {i: f"req-{i}" for i in range(8)}
    with pytest.raises(MT.RowQuarantined) as e:
        st.check(g, "b64 step", order=order, live_rows=32, req_ids=ids,
                 bounds=P1_BOUNDS_8)  # fmt: skip
    assert f"request {order[4]} (req-{order[4]}), slot 4: rows [17]" in str(e.value)


def _p1_bind(tmp_path, monkeypatch, rule, side_rule, spec, root_file=None):
    """CutOp._lowered_step of a b64 step with the builder's share record
    `rule`, a stored sidecar recording `side_rule`, and the fill spec `spec`;
    the program root's share_order.py is `root_file` (this wrapper's where
    None). Returns the op and its log lines."""
    from vllm_torchtpu.runner import mk_export
    from vllm_torchtpu.runner import mk_program as MP
    from vllm_torchtpu.runner import share_order as SO

    lines = []
    monkeypatch.setattr(
        MP, "logger", types.SimpleNamespace(info=lambda f, *a: lines.append(f % a))
    )
    monkeypatch.setattr(
        MP, "builder_share_order_file", lambda: root_file or SO.__file__
    )
    monkeypatch.setenv("TPU_MK_CUT_EXPORT", str(tmp_path / "export"))
    monkeypatch.delenv("TPU_MK_CUT_EXPECT_KEY", raising=False)
    monkeypatch.setattr(mk_export, "key", lambda inputs: "c3")
    monkeypatch.setattr(
        mk_export,
        "load",
        lambda f, n: (
            "the step",
            {"side_effects": "checked", "inputs": {"share_rule": side_rule}},
        ),
    )

    def lower(*a, **k):
        raise AssertionError("lowered")

    monkeypatch.setattr(mk_export, "export_step", lower)
    op = MP.CutOp.__new__(MP.CutOp)
    op.root, op.cfg, op.rows, op.info, op.rank = str(tmp_path), {}, 64, {}, 0
    op.spec = spec
    sv = types.SimpleNamespace(
        db=types.SimpleNamespace(program=types.SimpleNamespace(side_effects=False)),
        order=[],
        outs=[],
        share_rule=lambda: rule,
    )
    return op, op._lowered_step(sv, None, [], []), lines


P1_RECORD = {"rule": "group_extent", "kg": 2048, "group": 2, "readers": _p1_readers()}
P0_RECORD = {"rule": "scan_tiles", "kg": 2048}


def test_the_p1_bind_takes_a_group_extent_key_and_logs_the_rule(
    tmp_path, monkeypatch, built_for_xla
):
    """A bucket whose fill lays "group_extent" binds a key that records it,
    builder and sidecar alike, logging SHARE_RULE read / expected and the
    rule file's SHARE_ORDER sha256 read / expected."""
    op, got, lines = _p1_bind(tmp_path, monkeypatch, P1_RECORD, P1_RECORD, _p1_spec(0))
    assert got == "the step"
    assert any("SHARE_RULE read group_extent expected group_extent" in x for x in lines)
    assert any(
        f"SHARE_ORDER sha256 read {SHARE_ORDER_SHA256} expected {SHARE_ORDER_SHA256}"
        in x
        for x in lines
    )
    assert op.info["share_rule_bind"] == {
        "read": "group_extent",
        "expected": "group_extent",
        "from": "sidecar",
    }


@pytest.mark.parametrize(
    "rule, side, spec_rule, why",
    [
        # The P1 adapter (the bucket's fill lays group_extent) and a scan_tiles
        # key: refused by the builder's record, or by the sidecar's.
        (P0_RECORD, P0_RECORD, "group_extent",
         "records share rule 'scan_tiles', the fill spec lays 'group_extent'"),
        (P1_RECORD, P0_RECORD, "group_extent",
         "SHARE_RULE read scan_tiles expected group_extent"),
        # A scan_tiles fill and a group_extent key, either way.
        (P1_RECORD, P1_RECORD, "scan_tiles",
         "records share rule 'group_extent', the fill spec lays 'scan_tiles'"),
        (P0_RECORD, P1_RECORD, "scan_tiles",
         "SHARE_RULE read group_extent expected scan_tiles"),
        # A group_extent record without its work model's group or its readers.
        ({**P1_RECORD, "group": 3}, P1_RECORD, "group_extent", "pairs 3 requests"),
        ({k: v for k, v in P1_RECORD.items() if k != "readers"}, P1_RECORD,
         "group_extent", "records no readers"),
    ],
)  # fmt: skip
def test_the_bind_refuses_a_key_of_another_share_rule(
    tmp_path, monkeypatch, built_for_xla, rule, side, spec_rule, why
):
    """Ruling 506.4, both ways: the bind refuses a key whose deal (the
    builder's record or the stored sidecar) is not the one the bucket's fill
    lays, before anything is lowered."""
    with pytest.raises(ValueError, match=why):
        _p1_bind(tmp_path, monkeypatch, rule, side, _p1_spec(0, spec_rule))


def test_the_old_adapter_refuses_a_group_extent_key(
    tmp_path, monkeypatch, built_for_xla
):
    """The adapter before the P1 fill (SHARE_RULES ("scan_tiles",), as at
    glm-mk-main e96e1199b3) refuses a group_extent key by name; so does this
    one given a rule it does not lay."""
    from vllm_torchtpu.runner import mk_program as MP

    monkeypatch.setattr(MP, "SHARE_RULES", ("scan_tiles",))
    with pytest.raises(
        ValueError, match=r"by 'group_extent'; this wrapper lays \['scan_tiles'\]"
    ):
        _p1_bind(tmp_path, monkeypatch, P1_RECORD, P1_RECORD, _p1_spec(0))
    monkeypatch.setattr(MP, "SHARE_RULES", ("scan_tiles", "group_extent"))
    with pytest.raises(ValueError, match="by 'index_pages'"):
        _p1_bind(
            tmp_path,
            monkeypatch,
            {**P1_RECORD, "rule": "index_pages"},
            P1_RECORD,
            _p1_spec(0),
        )


def test_the_bind_refuses_a_root_dealing_by_another_rule_file(
    tmp_path, monkeypatch, built_for_xla
):
    """Under "group_extent" the program root's share_order.py must be this
    wrapper's byte for byte; a root whose file differs is refused, its sha256
    read / expected in the message. A scan_tiles key reads no file."""
    other = tmp_path / "share_order.py"
    other.write_text("RULE = 'scan_tiles'\n")
    with pytest.raises(ValueError, match="another share_order.py"):
        _p1_bind(tmp_path, monkeypatch, P1_RECORD, P1_RECORD, _p1_spec(0), str(other))
    op, got, lines = _p1_bind(
        tmp_path, monkeypatch, P0_RECORD, P0_RECORD, _p1_spec(0, "scan_tiles"),
        str(other),
    )  # fmt: skip
    assert got == "the step" and not any("SHARE_ORDER" in x for x in lines)
    assert any("SHARE_RULE read scan_tiles expected scan_tiles" in x for x in lines)


def test_the_bind_writes_the_keys_rule_into_the_fill_spec(
    tmp_path, monkeypatch, built_for_xla
):
    """Ruling 521.1 (a): the bucket's fill lays the rule its key records (its
    sidecar's), written into the op's fill spec at bind, the builder's spec
    naming only "group_extent"; every bucket logs SHARE_RULE read / expected,
    a bucket whose index takes every request as None / None."""
    from vllm_torchtpu.runner import mk_program as MP

    raw = _p1_spec(0, "scan_tiles")
    assert "share_rule" not in raw
    op, _got, lines = _p1_bind(tmp_path, monkeypatch, P0_RECORD, P0_RECORD, raw)
    assert op.spec["share_rule"] == "scan_tiles" and "share_rule" not in raw
    assert MT.share_scan(op.spec).rule == "scan_tiles"
    op, _got, lines = _p1_bind(tmp_path, monkeypatch, P1_RECORD, P1_RECORD, _p1_spec(0))
    assert op.spec["share_rule"] == "group_extent"
    unsplit = _front_spec(0, "prefix_2")
    for d in unsplit["dsa"].values():
        d["ireq"], d["share_pos"] = 16, 0
    op, _got, lines = _p1_bind(tmp_path, monkeypatch, None, None, unsplit)
    assert "share_rule" not in op.spec
    assert any("SHARE_RULE read None expected None (sidecar)" in x for x in lines)
    assert MP.adapter_rule(op.spec) is None


def _law_engine(rules):
    """An engine whose buckets' ops carry fill specs of `rules` ({rows:
    rule}, None: an index that takes every request)."""
    eng = mk_engine.MkEngine.__new__(mk_engine.MkEngine)
    eng.rank, eng.ops = 0, {}
    for rows, rule in rules.items():
        spec = _p1_spec(0, rule or "scan_tiles")
        spec["share_rule"] = rule or "scan_tiles"
        if rule is None:
            for d in spec["dsa"].values():
                d["ireq"] = 16
            del spec["share_rule"]
        eng.ops[rows] = types.SimpleNamespace(spec=spec)
    return eng


def test_buckets_of_different_share_rules_are_refused_on_a_leg_of_record(
    monkeypatch,
):
    """Ruling 521.1 (b): an engine whose buckets deal by different rules is
    refused at bind unless TPU_MK_CUT_SHARE_RULES_MIXED names the leg a test
    leg; one rule (with unsplit buckets beside it) is the engine's deal law,
    logged as SHARE_RULES and carried in MK_COUNTS share_deal."""
    lines = []
    monkeypatch.setattr(
        mk_engine,
        "logger",
        types.SimpleNamespace(info=lambda f, *a: lines.append(f % a)),
    )
    monkeypatch.delenv("TPU_MK_CUT_SHARE_RULES_MIXED", raising=False)
    mixed = _law_engine({64: "group_extent", 32: "scan_tiles"})
    with pytest.raises(ValueError, match="a leg of record has one deal law"):
        mixed._share_law()
    assert mixed.share_law == "mixed"
    assert (
        "SHARE_RULES law mixed buckets {'b32': 'scan_tiles', 'b64': 'group_extent'}"
        in (lines[-1])
    )
    monkeypatch.setenv("TPU_MK_CUT_SHARE_RULES_MIXED", "1")
    assert sorted(mixed._share_law()) == [32, 64] and mixed.share_law == "mixed"
    assert "(test leg, TPU_MK_CUT_SHARE_RULES_MIXED)" in lines[-1]
    monkeypatch.delenv("TPU_MK_CUT_SHARE_RULES_MIXED")
    one = _law_engine({64: "group_extent", 32: "group_extent", 16: None})
    assert sorted(one._share_law()) == [32, 64] and one.share_law == "group_extent"
    one.share_scan = {64: _p1_scan()}
    assert one._deal_status()["law"] == "group_extent"
    assert _law_engine({16: None})._share_law() == {}


def test_a_group_extent_buckets_compile_cache_folder_is_named_apart():
    """The deal's bounds change the step program's graph: a group_extent
    bucket's step model (and compile-cache folder) is named apart from a
    scan_tiles bucket's under the share order, and from an unordered one."""
    eng = mk_engine.MkEngine.__new__(mk_engine.MkEngine)
    op = types.SimpleNamespace(name="cut")
    eng.ops = {64: op, 32: op, 16: op}
    eng.share_scan = {64: _p1_scan(), 32: MT.ShareScan(4, 2048, True, 4, 4, 4)}
    assert eng._prefix(64) == "glm_mk_cut_b64_deal"
    assert eng._prefix(32) == "glm_mk_cut_b32_order"
    assert eng._prefix(16) == "glm_mk_cut_b16"


def test_share_positions_are_the_deals_shares():
    """Each split kind's share on every rank, from the fill specs; under
    "group_extent" the ranks hold exactly the deal's shares."""
    from vllm_torchtpu.runner import mk_program as MP

    sv = types.SimpleNamespace(fill_spec=lambda r: _p1_spec(r))
    got = MP.share_positions(sv, _p1_spec(0), 16)
    assert got == {c: [r // 4 for r in range(16)] for c in FRONT_DSA}
    sv = types.SimpleNamespace(fill_spec=lambda r: _p1_spec(r % 8))
    with pytest.raises(ValueError, match="not the deal's 4 shares"):
        MP.share_positions(sv, _p1_spec(0), 16)
    spec = _front_spec(0, "prefix_2")
    for d in spec["dsa"].values():
        d["ireq"] = 16
    assert MP.share_positions(sv, spec, 16) == {}


def _p1_words_op(rank, pack=True):
    """A cut op of rank `rank` under the front spec with the share readers
    placed: the index, rows item and second round scalars in the step pack
    (or as tables of their own) and S1b's live requests operand."""
    from vllm_torchtpu.runner import mk_program as MP

    op = object.__new__(MP.CutOp)
    op.spec, op.rank, op.info = _p1_spec(rank), rank, {}
    op.share_positions = {c: [r // 4 for r in range(16)] for c in FRONT_DSA}
    lens = _front_lens("prefix_2")
    scal = [
        f"{p}_{c}_scal" for c in FRONT_DSA for p in ("dsai", "dsam", "dsar", "dsa2")
    ]
    if pack:
        op.step_pack = {"members": [(n, lens[n]) for n in scal]}
        names = [MP.STEP_PACK, "mla_t0_s1bnreq"]
        shapes = [(8 * len(scal),), (16,)]
    else:
        op.step_pack = None
        names = scal + ["mla_t0_s1bnreq"]
        shapes = [(8,)] * len(scal) + [(16,)]
    op.roles = [(n, "table", None, shp, torch.int32) for n, shp in zip(names, shapes)]
    op.args = [None] * len(op.roles)
    op.table_lens = lens
    return op, scal


def _p1_xs(op, scal, out):
    """The call's operands from the fill's tables `out`, as the op takes them."""
    from vllm_torchtpu.runner import mk_program as MP

    by = {}
    if op.step_pack is not None:
        by[MP.STEP_PACK] = torch.cat([out[n].reshape(-1) for n in scal])
    else:
        by.update({n: out[n] for n in scal})
    by["mla_t0_s1bnreq"] = out["mla_t0_s1bnreq"]
    return [by[r[0]] for r in op.roles]


@pytest.mark.parametrize("pack", [True, False])
def test_share_words_gate_reads_the_words_the_op_takes(cap, monkeypatch, pack):
    """The words gate (Ruling 511.2 (a)): the bind places every reader in
    the call's operands (the step pack or its own table); the armed call
    reads each word as the op takes it; the gate prints read / expected
    against the builder's share_words for the rank's share and passes on the
    deal's fill. Words of the live-prefix fill on a partial deal (a reader
    left on p x ireq) differ and refuse it; a call that read nothing is
    refused; a reader the call does not take refuses the bind."""
    from vllm_torchtpu.runner import mk_program as MP

    monkeypatch.setattr(MP, "builder_share_words", lambda: _share_words_ref)
    for rank in (0, 6, 15):
        op, scal = _p1_words_op(rank, pack)
        op._share_words_bind(P1_RECORD)
        assert op.info["share_readers"] == {"t0": 10, "t2": 5}
        _s, _t, out = _p1_fill(cap, rank, P1_BOUNDS_8, 8)
        op.arm_share_words()
        op._share_words_read(_p1_xs(op, scal, out))
        ok, lines = op.share_words_gate(P1_BOUNDS_8)
        assert ok, lines
        gate = [x for x in lines if x.startswith("SHARE_WORDS_GATE")]
        assert len(gate) == 2 and all("PASS readers=" in x for x in gate)
        assert f"bounds={P1_BOUNDS_8}" in gate[0]
        p = rank // 4
        assert (
            f"SHARE_WORDS t0 rank {rank} share {p} dsai_t0_scal[6] read "
            f"{4 * P1_BOUNDS_8[p]} expected {4 * P1_BOUNDS_8[p]} ok" in lines
        )
    # A reader left on p x ireq: rank 6 (share 1) of the live-prefix fill.
    op, scal = _p1_words_op(6, pack)
    op._share_words_bind(P1_RECORD)
    _s, _t, base = _p1_fill(cap, 6, None, 8, "scan_tiles")
    base["mla_t0_s1bnreq"] = out["mla_t0_s1bnreq"]
    op.arm_share_words()
    op._share_words_read(_p1_xs(op, scal, base))
    ok, lines = op.share_words_gate(P1_BOUNDS_8)
    assert not ok and any(x.endswith("DIFFER") for x in lines)
    assert any("REFUSED" in x for x in lines)
    # Armed, but the call read nothing.
    op.arm_share_words()
    ok, lines = op.share_words_gate(P1_BOUNDS_8)
    assert not ok and "read no share words" in lines[0]
    # A reader no operand holds.
    bad = {**P1_RECORD, "readers": {"t0": [{"table": "dsar_t0_pext", "word": 0,
                                            "reads": "share"}]}}  # fmt: skip
    with pytest.raises(ValueError, match=r"share readers \['dsar_t0_pext\[0\]'\]"):
        op._share_words_bind(bad)
    # A scan_tiles key places no readers and arms nothing.
    op._share_words_bind(P0_RECORD)
    op.arm_share_words()
    assert op.share_readers is None and op.words_tap is None


def test_share_words_bind_places_a_reader_in_a_static_pack(cap, monkeypatch):
    """A share reader in a pack the call takes other than the step pack (the
    picks extent table dsar_<k>_pext, word 0 the rank's share, which the
    builder packs with the static tables) is placed at its offset in that
    pack, read as the op takes it and gated against the rank's share; the
    same reader in a pack the call does not take refuses the bind."""
    from vllm_torchtpu.runner import mk_program as MP

    monkeypatch.setattr(MP, "builder_share_words", lambda: _share_words_ref)
    ext = {"table": "dsar_t0_pext", "word": 0, "reads": "share"}
    readers = {**P1_RECORD["readers"], "t0": P1_RECORD["readers"]["t0"] + [ext]}
    rec = {**P1_RECORD, "readers": readers}
    rank = 6
    op, scal = _p1_words_op(rank)
    op.roles.append(("tabpack:s", "table", None, (40,), torch.int32))
    op.args.append(None)
    op.pack_tables = {"dsai_t0_lens": ("tabpack:s", 0, 16),
                      "dsar_t0_pext": ("tabpack:s", 16, 8)}  # fmt: skip
    op._share_words_bind(rec)
    assert op.info["share_readers"] == {"t0": 11, "t2": 5}
    at = [(i, k) for r, i, k in op.share_readers["t0"] if r["table"] == "dsar_t0_pext"]
    assert at == [(len(op.roles) - 1, 16)]
    _s, _t, out = _p1_fill(cap, rank, P1_BOUNDS_8, 8)
    roles, op.roles = op.roles, op.roles[:-1]
    xs = _p1_xs(op, scal, out)
    op.roles = roles
    pack_s = torch.zeros(40, dtype=torch.int32)
    pack_s[16] = rank // 4
    xs.append(pack_s)
    op.arm_share_words()
    op._share_words_read(xs)
    ok, lines = op.share_words_gate(P1_BOUNDS_8)
    assert ok, lines
    assert any(
        f"dsar_t0_pext[0] read {rank // 4} expected {rank // 4} ok" in x for x in lines
    )
    # The extent table's word read wrong (another share's position) refuses.
    pack_s[16] = rank // 4 + 1
    op.arm_share_words()
    op._share_words_read(xs)
    ok, lines = op.share_words_gate(P1_BOUNDS_8)
    assert not ok and any(
        "dsar_t0_pext[0]" in x and x.endswith("DIFFER") for x in lines
    )
    # The static pack is not among the call's operands: the reader is no word
    # the call takes.
    op2, _scal = _p1_words_op(rank)
    op2.pack_tables = {"dsar_t0_pext": ("tabpack:s", 16, 8)}
    with pytest.raises(ValueError, match=r"share readers \['dsar_t0_pext\[0\]'\]"):
        op2._share_words_bind(rec)


class _WordsOp:
    """The engine's view of a cut op's share words: what each armed call's
    gate returns."""

    def __init__(self, ok=True):
        self.ok, self.armed, self.gated = ok, 0, []

    def arm_share_words(self):
        self.armed += 1

    def share_words_gate(self, bounds):
        self.gated.append(list(bounds))
        verdict = "PASS" if self.ok else "REFUSED"
        return self.ok, [
            f"SHARE_WORDS_GATE t0 rank 0 share 0 {verdict} bounds={list(bounds)}"
        ]


def test_engine_reads_the_share_words_at_its_first_and_first_partial_step(
    monkeypatch,
):
    """The engine arms the words read at a "group_extent" bucket's first
    admitted step and, where that step's deal is the live prefix's, again at
    the first step whose deal is not; a gate that refuses on any rank stops
    the engine on every rank."""
    seqs16 = [c + 4 for c in P1_C16]
    eng, runner, sched, seen = _p1_engine(monkeypatch, seqs16)
    op = _WordsOp()
    eng.ops = {64: op}
    eng.words_due = {64: "first"}
    monkeypatch.setattr(mk_engine, "_all_ranks", lambda ok: ok)
    import vllm_torchtpu.utils as U

    monkeypatch.setattr(U, "synchronize_tensors", lambda *_: None)
    x = torch.zeros(64, dtype=torch.int32)
    eng.begin_step(runner, sched, 1)
    assert eng._bounds == [0, 4, 8, 12, 16]
    eng.try_forward(runner, x, x, None, None)
    assert op.gated == [[0, 4, 8, 12, 16]] and eng.words_due == {64: "partial"}
    # The same full deal again: not read.
    eng.begin_step(runner, sched, 1)
    eng.try_forward(runner, x, x, None, None)
    assert op.armed == 1
    # 8 live: a partial deal, read once.
    _p1_batch(runner, sched, [c + 4 for c in P1_C8], [f"q{i}" for i in range(8)])
    eng.begin_step(runner, sched, 1)
    eng.try_forward(runner, x, x, None, None)
    assert op.gated[-1] == P1_BOUNDS_8 and eng.words_due == {}
    assert eng.share_words["b64_partial"]["gate"] == "PASS"
    eng.begin_step(runner, sched, 1)
    eng.try_forward(runner, x, x, None, None)
    assert op.armed == 2
    # A refusing gate stops the engine.
    eng.words_due, eng.ops = {64: "first"}, {64: _WordsOp(ok=False)}
    eng.begin_step(runner, sched, 1)
    with pytest.raises(ValueError, match="share words gate refused the first step"):
        eng.try_forward(runner, x, x, None, None)


def _identity_op(mesh_ids, fps, export_key="64:5e33a3b802be79c378302907"):
    cal = types.SimpleNamespace(
        mesh=types.SimpleNamespace(
            devices=np.array([types.SimpleNamespace(id=i) for i in mesh_ids])
        ),
        kernel_key_to_mlir_fingerprint={f"k{i}": fp for i, fp in enumerate(fps)},
    )
    return types.SimpleNamespace(
        callable=cal,
        info={"export_key": export_key, "registered": fps[0] if fps else None},
    )


@pytest.mark.parametrize("z0, layout", [(0, "dlo"), (1, "dhi"), (None, "?")])
def test_identity_names_the_layout_mesh_key_and_both_fingerprints(z0, layout):
    """MK_IDENTITY's record on rank 3: the layout from rank 0's z coordinate,
    the op's mesh and this rank's device, the export key, the module
    fingerprint the kernel is registered under, and the bucket's step pieces
    (front = subgraph 0) with how each came and its graph fingerprint; pieces
    of other prefixes are not the bucket's."""
    mesh = [8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7]
    op = _identity_op(mesh, ["e2ea2baead78c6bc"])
    prefix = "glm_mk_cut_b64_order"
    root = "/compile-cache/vllm/torch_compile_cache/0c8bd67bee/rank_3_0"
    artifacts = {
        (f"{root}/{prefix}", "artifact_compile_range_64_64_subgraph_1"): {
            "how": "compiled",
            "graph_fp": "b1",
        },
        (f"{root}/{prefix}", "artifact_compile_range_64_64_subgraph_0"): {
            "how": "loaded",
            "graph_fp": "a0",
        },
        (f"{root}/backbone", "artifact_compile_range_64_64_subgraph_0"): {
            "how": "compiled",
            "graph_fp": "zz",
        },
    }
    coords = [None if z0 is None else [0, 0, z0]] + [[1, 0, 1]] * 15
    rec = mk_engine.identity(3, [(64, op, prefix)], coords, artifacts)

    assert rec["layout"] == layout
    assert rec["mesh"] == mesh and rec["device"] == 11
    assert rec["coords"] == [1, 0, 1]
    assert rec["export_key"] == "64:5e33a3b802be79c378302907"
    assert rec["mk_fp"] == "e2ea2baead78c6bc"
    assert rec["front_fp"] == "a0"
    (b,) = rec["buckets"]
    assert b["front_key"] == "artifact_compile_range_64_64_subgraph_0"
    assert b["front_how"] == "loaded"
    assert sorted(b["pieces"]) == [
        "artifact_compile_range_64_64_subgraph_0",
        "artifact_compile_range_64_64_subgraph_1",
    ]
    assert rec["kinds"]["executable_fp"] == "not readable in the process"
    import json

    json.dumps(rec)


def test_identity_without_a_mesh_or_a_registered_module():
    """A callable that holds no mesh and no registered module, and a bucket
    with no recorded pieces: the record says so with nulls."""
    op = types.SimpleNamespace(callable=object(), info={})
    rec = mk_engine.identity(0, [(64, op, "glm_mk_cut_b64")], [[0, 0, 0]], {})
    assert rec["layout"] == "dlo"
    assert rec["mesh"] == [] and rec["device"] is None
    assert rec["mk_fp"] is None and rec["front_fp"] is None
    assert rec["export_key"] is None


def _libtpu_log(log_dir, pid, flags, port=8071, name="tpu_driver.h.u.log"):
    """A libtpu INFO log for `pid` whose argv holds `flags` and the slice's
    per-process entries."""
    argv = [
        "./tpu_driver",
        f"--deepsea_slice_builder_worker_port={port}",
        f"--deepsea_slice_builder_worker_addresses=10.0.0.{port % 7}:8070",
        *flags,
    ]
    path = log_dir / f"{name}.INFO.20261203-023100.{pid}"
    with open(path, "w") as f:
        f.write("Log file created at: 2026/12/03 02:31:00\n")
        for i, a in enumerate(argv):
            f.write(
                f"I1203 02:31:00.000001  {pid} b295d63588a.cc:909] argv[{i}]: '{a}'\n"
            )
        f.write(f"I1203 02:31:00.000002  {pid} b295d63588a.cc:910] started\n")
    return path


def test_libtpu_identity_hashes_the_argv_without_the_slice_addresses(tmp_path):
    """Two processes whose argv differs only in the slice builder's port and
    addresses hash alike; a --xla flag changes both hashes, another flag only
    argv_sha; with no log of the process only LIBTPU_INIT_ARGS is hashed."""
    ident = mk_engine.libtpu_identity
    flags = ["--log_dir=/x", "--xla_tpu_a=1"]
    _libtpu_log(tmp_path, 11, flags, port=8071)
    _libtpu_log(tmp_path, 12, flags, port=8072)
    _libtpu_log(tmp_path, 13, ["--log_dir=/y", "--xla_tpu_a=1"])
    _libtpu_log(tmp_path, 14, ["--log_dir=/x", "--xla_tpu_a=2"])
    _libtpu_log(tmp_path, 111, ["--xla_tpu_a=3"])
    a, b, c, d = (
        ident(str(tmp_path), pid, "--xla_tpu_a=1") for pid in (11, 12, 13, 14)
    )
    assert a["argv_n"] == 5 and a["source"].endswith(".11")
    assert a["dropped"] == [
        "--deepsea_slice_builder_worker_addresses",
        "--deepsea_slice_builder_worker_port",
    ]
    assert a["argv_sha"] == b["argv_sha"] and a["xla_flags_sha"] == b["xla_flags_sha"]
    assert c["argv_sha"] != a["argv_sha"] and c["xla_flags_sha"] == a["xla_flags_sha"]
    assert d["argv_sha"] != a["argv_sha"] and d["xla_flags_sha"] != a["xla_flags_sha"]
    assert a["init_args_sha"] == d["init_args_sha"]
    none = ident(str(tmp_path), 99, "--xla_tpu_a=1 --xla_tpu_b=2")
    assert none == {
        "init_args_sha": none["init_args_sha"],
        "init_args_n": 2,
        "source": None,
    }
    assert none["init_args_sha"] != a["init_args_sha"]


def test_warmup_logs_one_identity_line_a_rank(monkeypatch, tmp_path):
    """_log_identity gathers the coordinates and logs MK_IDENTITY with the
    record as JSON, each bucket's front graph settings, the settings that do
    not reach the graph, libtpu's flags and where the step flags are checked
    (a warning when off the release); a record that cannot be built is a
    warning, not a failed start."""
    import json

    lines = []

    class Log:
        def info(self, fmt, *a):
            lines.append(("info", fmt % a))

        def warning(self, fmt, *a):
            lines.append(("warning", fmt % a))

    monkeypatch.setattr(mk_engine, "logger", Log())
    monkeypatch.setattr(mk_engine, "_gather_coords", lambda: [[0, 0, 1], [0, 1, 1]])
    monkeypatch.setenv("TPU_LOG_DIR", str(tmp_path))
    monkeypatch.setenv("LIBTPU_INIT_ARGS", "--xla_tpu_a=1 --xla_tpu_b=2")
    monkeypatch.setenv("TPU_RAIDEN_GLM_DCP_IDENTITY", "1")
    _libtpu_log(tmp_path, os.getpid(), ["--xla_tpu_a=1"])
    op = _identity_op([8, 9], ["fp0"])
    op.split_op = "cut"
    eng = types.SimpleNamespace(
        rank=1,
        rows=[64, 32],
        ops={64: op, 32: op},
        _prefix=lambda rows: f"glm_mk_cut_b{rows}",
        geometry=MT.TableGeometry(5120, 256, 4, 1, 1, 128),
        _ordered=lambda rows: rows == 64,
        _quar=lambda rows: False,
        share_scan={64: MT.ShareScan(4, 4096, True, 4, 4, 4)},
    )
    eng._front_settings = functools.partial(mk_engine.MkEngine._front_settings, eng)
    runner = types.SimpleNamespace(
        max_num_reqs=48,
        max_num_blocks_per_req=1024,
        vllm_config=types.SimpleNamespace(
            scheduler_config=types.SimpleNamespace(max_num_seqs=48),
            model_config=types.SimpleNamespace(max_model_len=131072),
            cache_config=types.SimpleNamespace(block_size=128),
            parallel_config=types.SimpleNamespace(tensor_parallel_size=16),
        ),
    )
    mk_engine.MkEngine._log_identity(eng, runner)
    ((kind, line),) = lines
    assert kind == "info" and line.startswith("MK_IDENTITY {")
    rec = json.loads(line[len("MK_IDENTITY ") :])
    assert rec["rank"] == 1 and rec["layout"] == "dhi" and rec["device"] == 9
    assert rec["mk_fp"] == "fp0"
    b64, b32 = rec["buckets"]
    assert (
        rec["front_settings"]
        == b64["front_settings"]
        == {
            "rows": 64,
            "max_num_seqs": 48,
            "max_num_reqs": 48,
            "max_num_blocks_per_req": 1024,
            "max_model_len": 131072,
            "block_size": 128,
            "geometry": {
                "num_pages": 5120,
                "page": 256,
                "dcp": 4,
                "interleave": 1,
                "width": 128,
                "rows_per_req": MT.ROWS_PER_REQ,
            },
            "share_order": True,
            "entry_test": False,
            "table_check": True,
            "split_op": "cut",
            "tp": 16,
        }
    )
    assert b32["front_settings"]["rows"] == 32
    assert not b32["front_settings"]["share_order"]
    assert rec["front_not_traced"]["TPU_RAIDEN_GLM_DCP_IDENTITY"] is True
    assert set(rec["front_not_traced"]) == set(mk_engine.MK_FRONT_NOT_TRACED)
    assert rec["libtpu"]["source"].startswith(str(tmp_path))
    assert rec["libtpu"]["init_args_n"] == 2 and rec["libtpu"]["argv_n"] == 4
    assert rec["flags_at_release"] is True

    # (the flag check off the release: the line says so and a warning follows)
    lines.clear()
    monkeypatch.setenv("TPU_MK_CUT_FLAGS_AT_RELEASE", "0")
    mk_engine.MkEngine._log_identity(eng, runner)
    (kind, line), (wkind, warning) = lines
    assert json.loads(line[len("MK_IDENTITY ") :])["flags_at_release"] is False
    assert wkind == "warning" and "TPU_MK_CUT_FLAGS_AT_RELEASE is off" in warning
    monkeypatch.delenv("TPU_MK_CUT_FLAGS_AT_RELEASE")

    lines.clear()
    eng.ops = {64: types.SimpleNamespace(callable=None)}
    mk_engine.MkEngine._log_identity(eng, runner)
    ((kind, line),) = lines
    assert kind == "warning" and "MK_IDENTITY rank 1 not logged" in line


@pytest.mark.parametrize(
    "unbound,fails,want",
    [
        (None, False, "ready"),
        ("rank 3 declined", False, "unbound: rank 3 declined"),
        (None, True, "raised: RuntimeError: bind"),
    ],
    ids=["ready", "unbound", "raised"],
)
def test_the_compose_logs_its_start_and_end(monkeypatch, unbound, fails, want):
    """warmup logs an MK_COMPOSE start and end line (UTC, rank, buckets,
    seconds, outcome) around the compose, the end line also when it raises."""
    eng = mk_engine.MkEngine.__new__(mk_engine.MkEngine)
    eng.rank, eng.rows = 2, [16, 32]

    def compose(runner, t0):
        eng.unbound = unbound
        if fails:
            raise RuntimeError("bind")

    monkeypatch.setattr(eng, "_compose", compose)
    lines = []
    monkeypatch.setattr(
        mk_engine,
        "logger",
        types.SimpleNamespace(
            info=lambda fmt, *a: lines.append(fmt % a),
            exception=lambda fmt, *a: lines.append("EXC " + fmt % a),
        ),
    )
    with pytest.raises(RuntimeError) if fails else contextlib.nullcontext():
        eng.warmup(None)
    assert ("EXC MK_COMPOSE raised (rank 2)" in lines) == fails
    recs = [
        json.loads(ln.split(" ", 1)[1]) for ln in lines if ln.startswith("MK_COMPOSE ")
    ]
    assert [r["at"] for r in recs] == ["start", "end"]
    assert recs[0]["buckets"] == [16, 32] and recs[1]["outcome"] == want
    assert all(
        r["rank"] == 2 and re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", r["utc"])
        for r in recs
    )


@pytest.mark.parametrize(
    "paddings,buckets,want",
    [
        ([8, 16, 32, 64, 128, 256], [16], [16, 32, 64, 128, 256]),
        ([4, 8, 16, 32, 48, 64, 128], [64], [64, 128]),
        ([8, 16, 32, 48, 64, 96, 128], [32, 64, 96], [32, 64, 96, 128]),
        ([16, 32, 64], [16], [16, 32, 64]),
    ],
    ids=["c16-key16", "c48-key64", "keys-32-64-96", "unchanged"],
)
def test_paddings_under_a_bucket_are_left_out(paddings, buckets, want):
    """A step whose rows fit a key's bucket pads to that bucket: the runner's
    paddings under the largest bucket that are no bucket are left out (the
    fp4ctl presets' 8 and 48 made 2-live and 12-live steps run stock)."""
    assert mk_engine.mk_paddings(paddings, buckets) == want
    runner = types.SimpleNamespace(
        num_tokens_paddings=list(paddings),
        vllm_config=types.SimpleNamespace(
            compilation_config=types.SimpleNamespace(compile_sizes=list(paddings))
        ),
    )
    gone = mk_engine.bucket_paddings(runner, buckets)
    assert runner.num_tokens_paddings == want
    assert runner.vllm_config.compilation_config.compile_sizes == want
    assert gone == sorted(set(paddings) - set(want))
    # A step of 2 live requests (8 rows) now pads to a bucket the op runs at.
    assert mk_engine.padded_rows(want, 8) in buckets


@pytest.mark.parametrize(
    "live, partial, want",
    [
        (4, False, (16, "mk")),
        (3, False, (None, "partial_bucket")),
        (3, True, (16, "mk")),
        (1, False, (None, "partial_bucket")),
    ],
)
def test_a_step_that_leaves_slots_empty_runs_stock_unless_partial(live, partial, want):
    d = classify(verify(live), buckets=[16], runner_rows=16, partial=partial)
    assert (d.bucket, d.reason) == want


def test_partial_buckets_takes_a_declaration_of_each_buckets_key(tmp_path, monkeypatch):
    for rows in (16, 32):
        (tmp_path / f"c{rows}.json").write_text(json.dumps({"rows": rows}))
    (tmp_path / "c16.partial.json").write_text(
        json.dumps({"partial_buckets": True, "keys": ["16:aaa"]})
    )
    monkeypatch.setattr(
        mk_engine.envs, "TPU_MK_PROGRAM_CONFIG", str(tmp_path / "c{rows}.json")
    )
    monkeypatch.setattr(mk_engine.envs, "TPU_MK_CUT_EXPECT_KEY", "16:aaa")
    assert mk_engine.partial_buckets([16]) == {16: True}
    # another key for the bucket, a bucket without a declaration, no key named
    monkeypatch.setattr(mk_engine.envs, "TPU_MK_CUT_EXPECT_KEY", "16:bbb")
    assert mk_engine.partial_buckets([16]) == {16: False}
    monkeypatch.setattr(mk_engine.envs, "TPU_MK_CUT_EXPECT_KEY", "16:aaa,32:ccc")
    assert mk_engine.partial_buckets([16, 32]) == {16: True, 32: False}
    monkeypatch.setattr(mk_engine.envs, "TPU_MK_CUT_EXPECT_KEY", "")
    assert mk_engine.partial_buckets([16]) == {16: False}
    # a declaration limited to the live counts its read-back passed
    (tmp_path / "c32.partial.json").write_text(
        json.dumps(
            {"partial_buckets": True, "keys": ["32:ccc"], "live": {"32:ccc": [2, 4]}}
        )
    )
    monkeypatch.setattr(mk_engine.envs, "TPU_MK_CUT_EXPECT_KEY", "16:aaa,32:ccc")
    assert mk_engine.partial_buckets([16, 32]) == {16: True, 32: frozenset({2, 4})}


@pytest.mark.parametrize(
    "live, want", [(4, "mk"), (2, "mk"), (3, "partial_bucket"), (8, "mk")]
)
def test_a_declaration_limited_to_live_counts_admits_only_those(live, want):
    d = classify(
        verify(live), buckets=[32], runner_rows=32, partial={32: frozenset({2, 4})}
    )
    assert d.reason == want


def test_hbm_phases_record_each_compose_phase_and_restart_the_peaks(monkeypatch):
    from vllm_torchtpu.worker import hbm_account

    peaks = iter([7, 5, 9])
    resets = []
    monkeypatch.setattr(hbm_account, "enabled", lambda: True)
    monkeypatch.setattr(
        hbm_account, "allocator_stats", lambda: {"peak_allocated": next(peaks)}
    )
    monkeypatch.setattr(hbm_account, "reset_peaks", lambda: resets.append(1))
    eng = object.__new__(mk_engine.MkEngine)
    eng.rank, eng.warm = 0, {}
    for phase in ("stock_warm", "bind", "build"):
        eng._hbm_phase(phase)
    assert eng.warm["hbm_phases"] == {
        "stock_warm": {"peak_allocated": 7},
        "bind": {"peak_allocated": 5},
        "build": {"peak_allocated": 9},
    }
    assert len(resets) == 3
    monkeypatch.setattr(hbm_account, "enabled", lambda: False)
    eng._hbm_phase("compile_warm")
    assert "compile_warm" not in eng.warm["hbm_phases"] and len(resets) == 3


def test_release_device_hold_asks_past_free_and_records_both_sides(monkeypatch):
    from vllm_torchtpu import utils

    limit = 100 << 30
    state = {"allocated": 90 << 30, "reserved": 5 << 30}
    asks, syncs = [], []

    def zeros(shape, dtype, device):
        n = shape[0] * shape[1]
        asks.append((n, dtype, device))
        # the runtime's retry: a defragment unloads the loaded programs
        state["allocated"] -= state["reserved"]
        state["reserved"] = 0
        return torch.empty(0)

    monkeypatch.setattr(
        torch.accelerator,
        "memory_stats",
        lambda: {
            "allocated_bytes.all.current": state["allocated"],
            "reserved_bytes.all.current": state["reserved"],
        },
    )
    monkeypatch.setattr(torch.accelerator, "get_memory_info", lambda: (0, limit))
    monkeypatch.setattr(mk_engine.torch, "zeros", zeros)
    monkeypatch.setattr(utils, "synchronize_tensors", lambda t=None: syncs.append(t))
    rec = mk_engine.release_device_hold("tpu:0")
    free = limit - (90 << 30)
    assert rec["before"] == {"allocated": 90 << 30, "reserved": 5 << 30, "free": free}
    assert rec["ask"] == free + mk_engine.RELEASE_ASK_OVER
    n, dtype, device = asks[0]
    assert n >= rec["ask"] and n - rec["ask"] < 1024
    assert dtype == torch.uint8 and device == "tpu:0"
    assert rec["landed"] and len(syncs) == 2
    assert rec["after"] == {
        "allocated": 85 << 30,
        "reserved": 0,
        "free": free + (5 << 30),
    }


def test_release_device_hold_records_an_ask_that_does_not_land(monkeypatch):
    from vllm_torchtpu import utils

    monkeypatch.setattr(
        torch.accelerator,
        "memory_stats",
        lambda: {"allocated_bytes.all.current": 10, "reserved_bytes.all.current": 0},
    )
    monkeypatch.setattr(torch.accelerator, "get_memory_info", lambda: (0, 100))

    def zeros(shape, dtype, device):
        raise RuntimeError("RESOURCE_EXHAUSTED: Attempting to allocate")

    monkeypatch.setattr(mk_engine.torch, "zeros", zeros)
    monkeypatch.setattr(utils, "synchronize_tensors", lambda t=None: None)
    rec = mk_engine.release_device_hold("tpu:0")
    assert not rec["landed"] and "RESOURCE_EXHAUSTED" in rec["why"]
    assert rec["after"] == rec["before"] == {"allocated": 10, "reserved": 0, "free": 90}


def test_compose_releases_the_device_before_the_bind(monkeypatch):
    order = []
    eng = object.__new__(mk_engine.MkEngine)
    eng.rank, eng.warm = 0, {}
    monkeypatch.setattr(
        mk_engine,
        "release_device_hold",
        lambda device: order.append("hold") or {"landed": True},
    )
    monkeypatch.setattr(
        eng, "_hbm_phase", lambda phase: order.append(phase), raising=False
    )

    def bind(runner):
        order.append("bind")
        raise StopIteration

    monkeypatch.setattr(eng, "_bind", bind, raising=False)
    runner = type("R", (), {"device": "tpu:0"})()
    with pytest.raises(StopIteration):
        eng._compose(runner, 0.0)
    assert order == ["stock_warm", "hold", "release", "bind"]
    assert eng.warm["release"] == {"landed": True}


def test_serving_hbm_reads_the_peak_since_ready_under_the_account(monkeypatch):
    from vllm_torchtpu.worker import hbm_account

    monkeypatch.setattr(hbm_account, "enabled", lambda: True)
    monkeypatch.setattr(
        hbm_account,
        "allocator_stats",
        lambda: {
            "limit": 100,
            "allocated": 90,
            "reserved": 1,
            "peak_allocated": 95,
            "peak_in_use": 94,
            "in_use": 89,
        },
    )
    assert mk_engine._serving_hbm() == {
        "allocated": 90,
        "reserved": 1,
        "peak_allocated": 95,
        "peak_in_use": 94,
        "limit": 100,
        "free_at_peak": 5,
    }
    monkeypatch.setattr(hbm_account, "enabled", lambda: False)
    assert mk_engine._serving_hbm() == {}


def test_compose_releases_host_memory_after_each_bucket_compile(
    monkeypatch,
):
    from vllm_torchtpu.worker import tpu_worker

    order = []
    eng = object.__new__(mk_engine.MkEngine)
    eng.rank, eng.warm, eng.rows, eng.steps = 0, {}, (32, 64), {}
    monkeypatch.setattr(mk_engine, "release_device_hold", lambda device: {})
    monkeypatch.setattr(mk_engine, "_all_ranks", lambda ok: ok)
    monkeypatch.setattr(eng, "_hbm_phase", lambda phase: None, raising=False)
    monkeypatch.setattr(eng, "_bind", lambda runner: None, raising=False)
    monkeypatch.setattr(
        eng, "_build", lambda runner, rows: order.append(f"build{rows}"), raising=False
    )
    monkeypatch.setattr(
        eng,
        "_dummy",
        lambda runner, rows: order.append(f"compile{rows}"),
        raising=False,
    )
    monkeypatch.setattr(
        tpu_worker, "release_compile_host_memory", lambda where: order.append(where)
    )
    entries = iter([0])
    monkeypatch.setattr(mk_engine, "_xla_entries", lambda: next(entries))
    runner = type("R", (), {"device": "tpu:0"})()
    with pytest.raises(StopIteration):
        eng._compose(runner, 0.0)
    assert order == [
        "build32",
        "build64",
        "compile32",
        "after the megakernel b32 compile",
        "compile64",
        "after the megakernel b64 compile",
    ]


def test_bind_releases_host_memory_after_each_bucket_bind():
    """Each bucket's bind (its host-only compose) ends with the release."""
    import inspect

    src = inspect.getsource(mk_engine.MkEngine._bind)
    loop = src.index("for op in self._unique_ops():\n            op.bind(")
    release = src.index('"after the megakernel b%s bind"', loop)
    after = src.index("self.reload_guard(runner.model)", loop)
    assert loop < release < after
