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
"""The step program's fill in its compare forms equals its plain-index form
(tests/runner/mk_fill_plain.py) word for word: `mk_tables.fill_tables`,
`engine_write_rows`, `check_counts`, `permute_step` and `mk_program.fill`
with the step pack, on random 32-row and 16-row steps of an EP2xTP4-like
spec (three kinds, two with the DSA index, the own-token patch, S1b and the
index destinations) at DCP 8: live counts 0 to all, cached lengths from 0
to the cap, dead requests, pages on the null block, share positions and
members of every rank. CPU only.

Each compare form also gets a control: a planted change of one input word
that the plain form's output shows must show in the compare form's too."""

import mk_fill_plain as PL  # noqa: E402  (tests/runner on sys.path via conftest)
import numpy as np
import pytest
import torch

from vllm_torchtpu.runner import mk_program as MP
from vllm_torchtpu.runner import mk_tables as MT

SLOTS = {"S_RANK": 0, "S_WORLD": 1, "S_NREQ": 2, "S_NITILES": 3, "S_ROWS": 4,
         "S_SROWS": 5, "R_ROW0": 0, "R_CTX": 1, "R_NEW": 2, "R_SLOT": 3,
         "R_ITILE0": 4, "R_NITILES": 5, "R_NOWN": 6, "R_GNEW": 7, "R_INEW": 8,
         "R_PTAB": 9, "R_CTAB": 10, "R_SOFF": 11, "R_SROWS": 12}  # fmt: skip
DCP, IL, PAGE, CAP, PAGES = 8, 4, 256, 1 << 20, 2759
KG, CPAGE, ITILES = 4096, 256, 256


def geometry(member: int) -> MT.TableGeometry:
    return MT.TableGeometry.for_cap(
        ctx_cap=CAP, num_pages=PAGES, page=PAGE, dcp=DCP, interleave=IL, member=member
    )


def spec_for(rows: int, member: int, a2a: bool) -> dict:
    T = 4
    reqs = rows // T
    kinds = ("t0", "t1", "t2")
    dsa = {}
    for c in ("t0", "t2"):
        dsa[c] = {"prefix_i": f"dsai_{c}", "prefix_m": f"dsam_{c}",
                  "prefix_r": f"dsar_{c}", "prefix_2": f"dsa2_{c}", "ireq": reqs,
                  "ct_cap": 1024, "itiles_cap": ITILES, "kg": KG, "cpage": CPAGE,
                  "share_pos": 0, "irows": rows, "orows": rows // 2, "a2a": a2a,
                  "picks": True, "gcap": 64, "own_scan": True, "itrip": 2}  # fmt: skip
    s1b = {c: {"pt": f"mla_{c}_s1bpt", "own": f"mla_{c}_s1bown",
               "nreq": f"mla_{c}_s1bnreq", "req_cap": reqs, "pt_cap": 512, "T": T,
               "own_words": 128, "lim_off": 64} for c in kinds}  # fmt: skip
    return {"rows": rows, "reqs": reqs, "T": T, "world": DCP, "ctx_cap": CAP,
            "il": IL, "grid_pt": 128, "dsa": dsa, "slots": SLOTS, "req_words": 16,
            "share_row0": 6, "member": member, "gscal": ["mla_t1_gscal"],
            "gscal_nreq": 3, "nl": [f"nl_{c}" for c in kinds],
            "nl_patch": [f"nl_{c}" for c in kinds], "trig": list(kinds),
            "s1b": s1b, "sum_live": "spec_live",
            "idst": {"dsai_t0_idst": {"rows": rows, "cpage": CPAGE},
                     "dsai_t2_idst": {"rows": rows, "cpage": CPAGE}}}  # fmt: skip


def lens_for(spec: dict) -> dict[str, int]:
    rows, reqs = spec["rows"], spec["reqs"]
    lens = {"mla_t1_gscal": 8, "spec_live": 8}
    for p in spec["nl"]:
        for k, n in (("n", 8), ("tok", rows), ("row", rows), ("ru", rows),
                     ("rl", rows), ("rr", rows), ("iu", rows), ("il", rows),
                     ("ir", rows), ("gj", rows), ("gr", rows), ("gq", rows),
                     ("gqs", rows), ("gs", 4 * rows)):  # fmt: skip
            lens[f"{p}{k}"] = n
    for d in spec["dsa"].values():
        lens[f"{d['prefix_i']}_req"] = reqs * 16
        lens[f"{d['prefix_i']}_itile"] = ITILES * 4
        lens[f"{d['prefix_i']}_pgt"] = ITILES * (KG // CPAGE)
        for p in (d["prefix_i"], d["prefix_m"], d["prefix_r"], d["prefix_2"]):
            lens[f"{p}_scal"] = 8
    return lens


def step_inputs(rng, rows: int, width_engine: int = 512):
    """Attention metadata of a random step: S request slots (R of the bucket,
    a padded tail beyond), each live with 4 rows or dead."""
    R = rows // 4
    S = R + int(rng.integers(0, 3))
    n_live = int(rng.integers(0, R + 1))
    kind = rng.integers(0, 6, size=n_live)
    seq = np.zeros(S, np.int32)
    for i, k in enumerate(kind):
        lengths = (
            4,
            int(rng.integers(5, 5000)),
            int(rng.integers(5000, 200000)),
            CAP - int(rng.integers(0, 3)),
            int(rng.integers(1, 16)) * 2048,
            int(rng.integers(1, 64)) * KG * DCP // 4 + int(rng.integers(-2, 3)),
        )
        seq[i] = max(4, min(CAP, lengths[int(k)]))
    qlen = np.zeros(S, np.int32)
    qlen[:n_live] = 4
    qsl = np.concatenate([[0], np.cumsum(qlen)]).astype(np.int32)
    bt = rng.integers(1, PAGES * 3, size=(S, width_engine)).astype(np.int32)
    # Some requests on the null block (a dummy run's zero table).
    for i in range(S):
        if rng.random() < 0.15:
            bt[i, :] = 0
    bt[rng.random(bt.shape) < 0.01] = 0
    pos = np.zeros(rows, np.int64)
    for i in range(n_live):
        pos[4 * i : 4 * i + 4] = seq[i] - 4 + np.arange(4)
    ids = rng.integers(0, 150000, size=rows).astype(np.int64)
    return (
        torch.from_numpy(seq),
        torch.from_numpy(qsl),
        torch.from_numpy(bt.reshape(-1)),
        torch.from_numpy(pos),
        torch.from_numpy(ids),
        n_live,
    )


def same(a: dict, b: dict, what: str) -> None:
    assert set(a) == set(b), (what, sorted(set(a) ^ set(b)))
    for k in a:
        x, y = a[k], b[k]
        if isinstance(x, (tuple, list)):
            for i, (u, v) in enumerate(zip(x, y)):
                same({f"{k}[{i}]": u}, {f"{k}[{i}]": v}, what)
            continue
        assert x.shape == y.shape and x.dtype == y.dtype, (
            what,
            k,
            x.shape,
            y.shape,
            x.dtype,
            y.dtype,
        )
        if x.dtype == torch.bfloat16:
            x, y = x.view(torch.int16), y.view(torch.int16)
        assert torch.equal(x, y), (what, k, (x != y).nonzero()[:8].tolist())


CASES = [(rows, seed) for rows in (32, 16) for seed in range(12)]


@pytest.mark.parametrize("rows,seed", CASES)
def test_fill_tables_check_and_permute_equal_the_plain_form(rows, seed):
    rng = np.random.default_rng(1000 * rows + seed)
    seq, qsl, bt, pos, ids, n_live = step_inputs(rng, rows)
    for member in (0, 3, 7):
        g = geometry(member)
        mem = MT.member_operand(g, torch.device("cpu"))
        a = MT.fill_tables(seq, qsl, bt, rows, g, mem)
        b = PL.fill_tables(seq, qsl, bt, rows, g, mem)
        same(a, b, f"fill_tables m{member}")
        ea = MT.engine_write_rows(seq, qsl, bt, rows, g, mem)
        eb = PL.engine_write_rows(seq, qsl, bt, rows, g, mem)
        same({"rows": ea}, {"rows": eb}, "engine_write_rows")
        same(
            {"c": MT.check_counts(a, pos, ea)},
            {"c": PL.check_counts(b, pos, eb)},
            "check",
        )
    R = rows // 4
    perm = list(rng.permutation(n_live)) if n_live else []
    order = torch.from_numpy(MT.order_operand(perm, R))
    pa = MT.permute_step(order, ids, pos, seq, qsl, bt, rows)
    pb = PL.permute_step(order, ids, pos, seq, qsl, bt, rows)
    same({"p": pa}, {"p": pb}, "permute_step")


@pytest.mark.parametrize("rows,seed", CASES)
def test_fill_and_step_pack_equal_the_plain_form(rows, seed):
    rng = np.random.default_rng(7 + 1000 * rows + seed)
    seq, qsl, bt, pos, ids, n_live = step_inputs(rng, rows)
    cos_sin = torch.from_numpy(
        rng.standard_normal((CAP // 2, 128)).astype(np.float32)
    ).to(torch.bfloat16)
    for member, share0 in ((0, 0), (5, rows // 2), (7, rows - rows // 8)):
        a2a = bool(seed % 2)
        spec = spec_for(rows, member, a2a)
        for c, d in spec["dsa"].items():
            d["share_pos"] = int(rng.integers(0, 2))
        lens = lens_for(spec)
        g = geometry(member)
        tabs = MT.fill_tables(
            seq, qsl, bt, rows, g, MT.member_operand(g, torch.device("cpu"))
        )
        tabs["stamp"] = torch.tensor([int(rng.integers(1, 1 << 30))], dtype=torch.int32)
        rank = MP.rank_operand(spec, share0, torch.device("cpu"))
        a = MP.fill(spec, tabs, lens, cos_sin, 2, rank)
        b = PL.fill(spec, tabs, lens, cos_sin, 2, rank)
        same(a, b, f"fill m{member}")
        # The step pack: the members back to back, as _step_pack lays them.
        names = sorted(n for n in a if n in lens)
        pack_a = torch.cat([a[n].reshape(-1) for n in names])
        pack_b = torch.cat([b[n].reshape(-1) for n in names])
        assert torch.equal(pack_a, pack_b)


def test_tile_pages_equals_the_gather_at_every_clamp():
    rng = np.random.default_rng(3)
    for R, W, P in ((8, 512, 16), (4, 128, 16), (8, 520, 16), (3, 96, 32)):
        ptab = torch.from_numpy(rng.integers(0, 1 << 31, size=(R, W)).astype(np.int32))
        n = 300
        rowq = torch.from_numpy(rng.integers(0, R, size=n).astype(np.int32))
        tk = torch.from_numpy(rng.integers(-3, W // P + 4, size=n).astype(np.int32))
        col = torch.clamp(
            tk[:, None] * P + torch.arange(P, dtype=torch.int32)[None, :], 0, W - 1
        )
        want = ptab.reshape(-1)[(rowq[:, None] * W + col).reshape(-1)].reshape(n, P)
        assert torch.equal(MP.tile_pages(ptab, rowq, tk, P), want), (R, W, P)


def test_take_blocks_is_exact_on_every_byte_and_reads_noughts_past_the_table():
    blocks = torch.tensor(
        [
            [0, 1, 255, 256],
            [65535, 65536, (1 << 24) - 1, 1 << 24],
            [(1 << 31) - 1, 2**30, 12345678, 7],
        ],
        dtype=torch.int32,
    )
    b = torch.tensor([2, 0, 1, 1, 3, -1], dtype=torch.int32)
    got = MP.take_blocks(blocks, b)
    assert torch.equal(got[:4], blocks[[2, 0, 1, 1]])
    assert not got[4:].any()


def test_controls_a_planted_word_shows_in_both_forms():
    """A control for the compare forms: move one page of the block table and
    one cached length; the plain form's outputs move, and the compare forms'
    move in the same tables."""
    rows, member = 32, 0
    rng = np.random.default_rng(11)
    seq, qsl, bt, pos, ids, n_live = step_inputs(rng, rows)
    while n_live < 6 or not bt.view(-1, 512)[0, 0]:
        seq, qsl, bt, pos, ids, n_live = step_inputs(rng, rows)
    g = geometry(member)
    mem = MT.member_operand(g, torch.device("cpu"))
    spec = spec_for(rows, member, False)
    lens = lens_for(spec)
    cos_sin = torch.zeros((CAP // 2, 128), dtype=torch.bfloat16)
    rank = MP.rank_operand(spec, 0, torch.device("cpu"))
    forms = {"cmp": (MT.fill_tables, MP.fill), "plain": (PL.fill_tables, PL.fill)}

    def run(form, s, b):
        t = forms[form][0](s, qsl, b, rows, g, mem)
        t["stamp"] = torch.tensor([1], dtype=torch.int32)
        return {**t, **forms[form][1](spec, t, lens, cos_sin, 2, rank)}

    base = {f: run(f, seq, bt) for f in forms}
    bt2 = bt.clone()
    bt2.view(-1, 512)[0, 0] += 1
    seq2 = seq.clone()
    seq2[1] += KG * DCP
    for what, s, b in (("page", seq, bt2), ("length", seq2, bt)):
        moved = {}
        for f in forms:
            got = run(f, s, b)
            moved[f] = sorted(
                k
                for k in got
                if got[k].dtype != torch.bfloat16
                and not torch.equal(got[k], base[f][k])
            )
        assert moved["plain"], what
        assert moved["cmp"] == moved["plain"], (what, moved)


# ---------------------------------------------------------------- the forms


GATHERS = ("index.Tensor", "gather.default", "index_select.default", "take.default")
SCATTERS = ("scatter", "index_put", "slice_scatter", "select_scatter", "copy_")


def traced_ops(fn, *tensors):
    """(op name, output shape, output dtype, input shapes) of each aten call
    in fn's traced graph."""
    from torch.fx.experimental.proxy_tensor import make_fx

    gm = make_fx(fn)(*tensors)
    out = []
    for node in gm.graph.nodes:
        if node.op != "call_function":
            continue
        val = node.meta.get("val")
        shp = tuple(val.shape) if isinstance(val, torch.Tensor) else None
        dt = val.dtype if isinstance(val, torch.Tensor) else None
        ins = []
        for a in node.args:
            for x in a if isinstance(a, (list, tuple)) else [a]:
                v = getattr(x, "meta", {}).get("val") if hasattr(x, "meta") else None
                ins.append(tuple(v.shape) if isinstance(v, torch.Tensor) else None)
        out.append((str(node.target), shp, dt, ins))
    return out


def step_case(rows: int = 32, member: int = 3):
    rng = np.random.default_rng(5)
    seq, qsl, bt, pos, ids, n_live = step_inputs(rng, rows)
    g = geometry(member)
    mem = MT.member_operand(g, torch.device("cpu"))
    spec = spec_for(rows, member, False)
    return seq, qsl, bt, pos, ids, g, mem, spec, lens_for(spec)


def fill_ops(rows: int = 32):
    seq, qsl, bt, pos, ids, g, mem, spec, lens = step_case(rows)
    tabs = MT.fill_tables(seq, qsl, bt, rows, g, mem)
    tabs["stamp"] = torch.tensor([3], dtype=torch.int32)
    names = sorted(tabs)
    cos_sin = torch.zeros((CAP // 2, 128), dtype=torch.bfloat16)
    rank = MP.rank_operand(spec, 0, torch.device("cpu"))

    def fn(cs, rk, *vals):
        out = MP.fill(spec, dict(zip(names, vals)), lens, cs, 2, rk)
        return [out[k] for k in sorted(out)]

    return traced_ops(fn, cos_sin, rank, *[tabs[k] for k in names])


def tables_ops(rows: int = 32):
    seq, qsl, bt, pos, ids, g, mem, spec, lens = step_case(rows)
    R = rows // 4
    order = torch.from_numpy(MT.order_operand(list(range(R // 2)), R))

    def fn(order, ids, pos, seq, qsl, bt, mem):
        ids, pos, seq, qsl, bt = MT.permute_step(order, ids, pos, seq, qsl, bt, rows)
        t = MT.fill_tables(seq, qsl, bt, rows, g, mem)
        e = MT.engine_write_rows(seq, qsl, bt, rows, g, mem)
        return [MT.check_counts(t, pos, e)] + [t[k] for k in sorted(t)]

    return traced_ops(fn, order, ids, pos, seq, qsl, bt, mem)


def test_page_table_reads_take_no_gather_of_the_tile_pages():
    """The tiles' pages (dsai_*_pgt, 4,096 words a kind) come from one dot,
    not a gather of 4,096 words, which XLA hands to the SparseCore (16 us a
    kind on tpu7x, the TensorCore waiting on it)."""
    big = [
        (op, shp)
        for op, shp, dt, _ins in fill_ops()
        if op.endswith(GATHERS)
        and dt == torch.int32
        and shp
        and int(np.prod(shp)) >= 1024
    ]
    assert not big, big


def test_scalar_tables_are_laid_as_vectors_not_stacks_of_scalars():
    """No stack or concatenate of one-word operands in the fill, the tables
    and the check: each is a concatenate of one operand a word in XLA (and
    the step pack's concatenate takes them all)."""
    bad = [
        (op, shp)
        for ops in (fill_ops(), tables_ops())
        for op, shp, _dt, ins in ops
        if op.startswith(("aten.stack", "aten.cat"))
        and any(s is not None and int(np.prod(s)) <= 1 for s in ins)
    ]
    assert not bad, bad


def test_tile_map_lays_the_tiles_along_the_last_axis():
    """No [tiles, requests] table in the tile map (its sums over requests then
    lay [tiles, 1] columns, 8 words a vector register: 4.3 us for 256 tiles
    on tpu7x); the requests go on the leading axis."""
    reqs = 8
    bad = [(op, shp) for op, shp, _dt, _ins in fill_ops() if shp == (ITILES, reqs)]
    assert not bad, bad


def test_tables_check_and_permute_take_no_gather_scatter_or_cumsum():
    bad = [
        (op, shp)
        for op, shp, _dt, _ins in tables_ops()
        if op.endswith(GATHERS) or "cumsum" in op or any(s in op for s in SCATTERS)
    ]
    assert not bad, bad


def test_the_step_and_share_trig_rows_come_from_one_rotary_gather():
    """The rows of the DSA kinds' shares are read from the rotary cache in the
    step's own gather, at their rows' positions, not gathered again from the
    step's trig (two gathers a kind, each an op of its own)."""
    rot = [
        (op, shp)
        for op, shp, dt, _ins in fill_ops()
        if op.endswith(GATHERS) and dt in (torch.bfloat16, torch.float32)
    ]
    assert len(rot) == 1, rot


def test_read_only_kinds_share_their_identical_operands_and_others_do_not():
    """With every operand read-only by the writes record, the kinds' S1b
    operands, index destinations and page write tables that take the same
    words are one tensor each, with the same words as the plain form; an
    operand the record leaves writable keeps a tensor of its own."""
    rows, member = 32, 2
    rng = np.random.default_rng(21)
    seq, qsl, bt, pos, ids, n_live = step_inputs(rng, rows)
    g = geometry(member)
    spec = spec_for(rows, member, False)
    lens = lens_for(spec)
    tabs = MT.fill_tables(
        seq, qsl, bt, rows, g, MT.member_operand(g, torch.device("cpu"))
    )
    tabs["stamp"] = torch.tensor([9], dtype=torch.int32)
    cos_sin = torch.zeros((CAP // 2, 128), dtype=torch.bfloat16)
    rank = MP.rank_operand(spec, 0, torch.device("cpu"))
    plain = PL.fill(spec, tabs, lens, cos_sin, 2, rank)
    names = set(plain)
    every = MP.fill(spec, tabs, lens, cos_sin, 2, rank, read_only=frozenset(names))
    same(every, plain, "read-only fill")
    assert every["mla_t0_s1bpt"] is every["mla_t1_s1bpt"] is every["mla_t2_s1bpt"]
    assert every["dsai_t0_idst"] is every["dsai_t2_idst"]
    assert every["nl_t0tok"] is every["nl_t2tok"]
    some = MP.fill(
        spec,
        tabs,
        lens,
        cos_sin,
        2,
        rank,
        read_only=frozenset(names - {"mla_t1_s1bown", "dsai_t2_idst"}),
    )
    assert some["mla_t1_s1bpt"] is not some["mla_t0_s1bpt"]
    assert some["mla_t0_s1bpt"] is some["mla_t2_s1bpt"]
    assert some["dsai_t2_idst"] is not some["dsai_t0_idst"]
    none = MP.fill(spec, tabs, lens, cos_sin, 2, rank)
    assert none["mla_t0_s1bpt"] is not none["mla_t1_s1bpt"]
