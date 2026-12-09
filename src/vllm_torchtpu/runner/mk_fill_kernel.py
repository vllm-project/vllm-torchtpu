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
"""The cut step's front piece as one Pallas kernel: the runtime tables
(`mk_tables.fill_tables`), the table check (`engine_write_rows`,
`check_counts`) and the fill's step tables and operands (`mk_program.fill`),
word for word, from the step's attention metadata.

As XLA ops, the front piece is some sixty fusions on tables of a few hundred
words, each an HBM round trip of 0.6 to 3 us (a fusion on scalars costs the
most). The kernel computes them in VMEM in one call. What it leaves to XLA is
the data movement XLA does in one op each: the page table's mask, the tiles'
pages (`mk_program.tile_pages`, one MXU dot), the rotary rows (one gather)
and the step pack's concatenate.

Every table is laid in one orientation per use: a value read at a computed
index (a gather) is a compare against a column vector and a sum over its
sublanes, so the code keeps per-request and per-row values as columns
[n, 1] where they are gathered and as rows [1, n] where they are laid. All
divisions are by powers of two (shifts); a geometry with another divisor is
refused by name (`refusal`), and the step then takes the torch fill.
"""

from __future__ import annotations

import dataclasses
from typing import Any

# The fill's words a scalar table of the index items holds (qsa_cfg.SCAL).
SCAL_WORDS = 8


def _lg(k: int) -> int | None:
    k = int(k)
    return k.bit_length() - 1 if k > 0 and k & (k - 1) == 0 else None


@dataclasses.dataclass(frozen=True)
class DsaForm:
    """One DSA kind's share of the step as the fill lays it."""

    prefix_i: str
    prefix_m: str
    prefix_r: str
    prefix_2: str | None
    ireq: int
    ct_cap: int
    cap: int
    kg: int
    cpage: int
    irows: int
    orows: int
    a2a: bool
    picks: bool
    own_scan: bool
    trip: int


@dataclasses.dataclass(frozen=True)
class S1bForm:
    pt: str
    own: str
    nreq: str
    req_cap: int
    pt_cap: int
    T: int
    own_words: int
    lim_off: int


@dataclasses.dataclass(frozen=True)
class FrontForm:
    """The static shape of one bucket's front piece: the table geometry, the
    fill spec's forms and each table's padded length."""

    rows: int  # the bucket's rows (fill_tables' T)
    R: int  # request slots of the bucket
    W: int  # the page table's width (TableGeometry.width)
    rpr: int
    page: int
    dcp: int
    il: int
    T: int  # the fill's rows a request (spec["T"])
    world: int
    sil: int  # the fill's interleave (spec["il"])
    ctx_cap: int
    slots: tuple[tuple[str, int], ...]
    req_words: int
    share_row0: int
    nl: tuple[str, ...]
    nl_patch: tuple[str, ...]
    gscal: tuple[str, ...]
    gscal_nreq: int
    sum_live: str | None
    dsa: tuple[DsaForm, ...]
    s1b: tuple[S1bForm, ...]
    idst: tuple[tuple[str, int, int], ...]  # (name, rows, cpage)
    lens: tuple[tuple[str, int], ...]
    check: bool
    stamp: bool

    def slot(self, k: str) -> int:
        return dict(self.slots)[k]

    def length(self, name: str) -> int:
        return dict(self.lens)[name]


NL_KEYS = ("n", "tok", "row", "ru", "rl", "rr", "iu", "il", "ir")
PATCH_KEYS = ("gj", "gr", "gq", "gqs", "gs")


def refusal(
    spec: dict, geometry: Any, rows: int, consumed: frozenset[str] | None = None
) -> str | None:
    """Why the kernel does not lay this step (a form it does not cover), or
    None. The step then takes the torch fill. `consumed`: the tables and
    operands the step reads (the step pack's members and the operands); a
    form whose table nothing reads is no refusal (None: every table is read)."""
    missing = [
        k
        for k in (
            "T",
            "il",
            "world",
            "slots",
            "req_words",
            "share_row0",
            "ctx_cap",
            "dsa",
            "nl",
            "gscal",
            "trig",
            "grid_pt",
        )
        if k not in spec
    ]
    if missing:
        return f"the fill spec has no {missing}"
    if spec.get("share_rule") not in (None, "scan_tiles"):
        return (
            f"share rule {spec.get('share_rule')!r} (the kernel lays scan_tiles shares)"
        )
    for c, d in spec["dsa"].items():
        if d.get("spread"):
            return f"DSA kind {c}: the spread tile lay"
        if "kunit" in d and (consumed is None or f"{d['prefix_i']}_kunit" in consumed):
            return f"DSA kind {c}: the kept form's units table"
        for k in ("kg", "cpage"):
            if _lg(d[k]) is None:
                return f"DSA kind {c}: {k} {d[k]} is no power of two"
        if _lg(d["kg"] // d["cpage"]) is None:
            return f"DSA kind {c}: {d['kg'] // d['cpage']} pieces a tile"
    for d in spec.get("s1b", {}).values():
        if "shares" in d:
            return "S1b operands with run-time shares"
    for name, v in (
        ("page", geometry.page),
        ("DCP interleave", geometry.interleave),
        ("DCP cycle", geometry.dcp * geometry.interleave),
        ("rows a request", geometry.rows_per_req),
        ("fill rows a request", spec["T"]),
        ("fill interleave", spec["il"]),
        ("fill cycle", spec["il"] * spec["world"]),
        ("DCP page", geometry.page * geometry.dcp),
    ):
        if _lg(v) is None:
            return f"{name} {v} is no power of two"
    if geometry.page % 128:
        return f"page {geometry.page} is not whole 128-slot tiles"
    if rows % geometry.rows_per_req:
        return f"{rows} rows, not whole requests of {geometry.rows_per_req}"
    for name, d in spec.get("idst", {}).items():
        if _lg(d["cpage"]) is None:
            return f"{name}: cpage {d['cpage']} is no power of two"
    return None


def front_form(
    spec: dict, lens: dict, geometry: Any, rows: int, check: bool, stamp: bool
) -> FrontForm:
    """The kernel's static form of one bucket (`refusal` is None)."""
    dsa = tuple(
        DsaForm(
            prefix_i=d["prefix_i"],
            prefix_m=d["prefix_m"],
            prefix_r=d["prefix_r"],
            prefix_2=(
                d.get("prefix_2", f"dsa2_{c}")
                if f"{d.get('prefix_2', f'dsa2_{c}')}_scal" in lens
                else None
            ),
            ireq=int(d["ireq"]),
            ct_cap=int(d["ct_cap"]),
            cap=int(d["itiles_cap"]),
            kg=int(d["kg"]),
            cpage=int(d["cpage"]),
            irows=int(d["irows"]),
            orows=int(d["orows"]),
            a2a=bool(d["a2a"]),
            picks=bool(d["picks"]),
            own_scan=bool(d.get("own_scan")),
            trip=int(d.get("itrip", 1)),
        )
        for c, d in spec["dsa"].items()
    )
    s1b = tuple(
        S1bForm(
            d["pt"],
            d["own"],
            d["nreq"],
            int(d["req_cap"]),
            int(d["pt_cap"]),
            int(d["T"]),
            int(d["own_words"]),
            int(d["lim_off"]),
        )
        for d in spec.get("s1b", {}).values()
    )
    return FrontForm(
        rows=int(rows),
        R=int(rows) // int(geometry.rows_per_req),
        W=int(geometry.width),
        rpr=int(geometry.rows_per_req),
        page=int(geometry.page),
        dcp=int(geometry.dcp),
        il=int(geometry.interleave),
        T=int(spec["T"]),
        world=int(spec["world"]),
        sil=int(spec["il"]),
        ctx_cap=int(spec["ctx_cap"]),
        slots=tuple(sorted((k, int(v)) for k, v in spec["slots"].items())),
        req_words=int(spec["req_words"]),
        share_row0=int(spec["share_row0"]),
        nl=tuple(spec["nl"]),
        nl_patch=tuple(spec.get("nl_patch", ())),
        gscal=tuple(spec["gscal"]),
        gscal_nreq=int(spec.get("gscal_nreq", 0)),
        sum_live=spec.get("sum_live") or None,
        dsa=dsa,
        s1b=s1b,
        idst=tuple(
            (n, int(d["rows"]), int(d["cpage"]))
            for n, d in spec.get("idst", {}).items()
        ),
        lens=tuple(sorted((k, int(v)) for k, v in lens.items())),
        check=bool(check),
        stamp=bool(stamp),
    )


# ---------------------------------------------------------------- the core


def core(f: FrontForm, inp: dict) -> dict:
    """The front piece's outputs from its inputs, as jnp ops a Mosaic kernel
    lowers (and plain JAX runs alike).

    Inputs (int32): seq_c [S, 1] the sequence lengths, qsl_c [S1, 1] the query
    start locations, ptab [R, W] the step's page table (mk_tables.fill_tables'
    ptab), member [1, 1], rank [1, 2 + kinds] (`rank_words`), and with the
    check local [S, We] (the engine block table mod the pool's pages) and
    positions [1, rows]; with the stamp, stamp [1, 1].

    Outputs (int32, by name): the fill's step tables and operands it lays
    word for word (each at its padded length, [1, n] or [n / 128, 128]), and
    "row_req" [1, rows], "check" [1, 8], per DSA kind k "tile_rowq.k",
    "tile_tk.k", "tile_live.k" [1, cap] (`tile_pages`' operands and the
    tiles' mask), and the rotary rows' positions "pos" [1, rows] and per kind
    "pos.k" [1, ireq T] with "inb.k" (rows within the step)."""
    import jax.numpy as jnp
    from jax import lax

    i32 = jnp.int32

    def ir(n: int):
        return lax.broadcasted_iota(i32, (1, n), 1)

    def ic(n: int):
        return lax.broadcasted_iota(i32, (n, 1), 0)

    def zero(x):
        return jnp.zeros_like(x)

    def gat(xc, idx):
        # xc [n, 1] at idx [1, m]: one compare and a sum over sublanes.
        n = xc.shape[0]
        return jnp.sum(jnp.where(ic(n) == idx, xc, 0), axis=0, keepdims=True)

    def gat_c(xr, idx_c):
        # xr [1, n] at idx_c [m, 1]: a sum over lanes.
        n = xr.shape[1]
        return jnp.sum(jnp.where(ir(n) == idx_c, xr, 0), axis=1, keepdims=True)

    def col(xr):
        n = xr.shape[1]
        return jnp.sum(jnp.where(ic(n) == ir(n), xr, 0), axis=1, keepdims=True)

    def row(xc):
        n = xc.shape[0]
        return jnp.sum(jnp.where(ic(n) == ir(n), xc, 0), axis=0, keepdims=True)

    def lsum(xr):
        return jnp.sum(xr, axis=1, keepdims=True)

    def cum_r(xc):
        # inclusive prefix sum of a column, laid as a row
        n = xc.shape[0]
        return jnp.sum(jnp.where(ic(n) <= ir(n), xc, 0), axis=0, keepdims=True)

    def cum_c(xr):
        # inclusive prefix sum of a row, laid as a column
        n = xr.shape[1]
        return jnp.sum(jnp.where(ir(n) <= ic(n), xr, 0), axis=1, keepdims=True)

    def div(x, k):
        s = _lg(k)
        assert s is not None, k
        return x >> s

    def mod(x, k):
        s = _lg(k)
        assert s is not None, k
        return x & (k - 1)

    def owned(n, member, dcp, il):
        cyc = dcp * il
        return div(n, cyc) * il + jnp.clip(mod(n, cyc) - member * il, 0, il)

    def words(n: int, ws: list) -> Any:
        # [1, n]: word i the last value given for it (a [1, 1] array or int)
        w = ir(n)
        out = jnp.zeros((1, n), i32)
        for i, v in ws:
            out = jnp.where(w == int(i), v, out)
        return out

    def take_flat(xc, n: int, out: int):
        # [1, out]: x's n words then noughts (a column x laid as a row)
        idx = ir(out)
        return jnp.where(idx < n, gat(xc, idx), 0)

    out: dict = {}
    R, T, W = f.R, f.rows, f.W
    # (the metadata's request slots and query starts, as the step lays them)
    S, S1 = inp["seq_c"].shape[0], inp["qsl_c"].shape[0]
    assert R <= S, (R, S)
    member = inp["member"]
    qsl_c = inp["qsl_c"]
    seq_c = inp["seq_c"]
    ptab = inp["ptab"]

    # ---- fill_tables
    rq_r = ir(R)
    qlo = gat(qsl_c, rq_r)
    qlen_r = gat(qsl_c, rq_r + 1) - qlo
    seq_r = gat(seq_c, rq_r)
    live_req_r = qlen_r > 0
    ctx_r = jnp.where(live_req_r, seq_r - qlen_r, 0)
    ctx_c, qlen_c = col(ctx_r), col(qlen_r)
    live_req_c = qlen_c > 0
    total = gat(qsl_c, jnp.full((1, 1), S, i32))
    t_r, t_c = ir(T), ic(T)
    q_r, q_c = div(t_r, f.rpr), div(t_c, f.rpr)
    j_r, j_c = mod(t_r, f.rpr), mod(t_c, f.rpr)

    def per_row(xc):
        return gat(xc, q_r)

    def per_row_c(xc):
        return jnp.sum(jnp.where(ir(R) == q_c, row(xc), 0), axis=1, keepdims=True)

    live_row_r = (
        (t_r < total) & (per_row(live_req_c.astype(i32)) > 0) & (j_r < per_row(qlen_c))
    )
    live_row_c = (
        (t_c < total)
        & (per_row_c(live_req_c.astype(i32)) > 0)
        & (j_c < per_row_c(qlen_c))
    )
    row_pos_r = jnp.where(live_row_r, per_row(ctx_c) + j_r, 0)
    row_pos_c = jnp.where(live_row_c, per_row_c(ctx_c) + j_c, 0)
    out["row_req"] = jnp.where(live_row_r, q_r, -1)

    cyc = f.dcp * f.il

    def write_at(row_pos):
        owner = div(mod(row_pos, cyc), f.il)
        own_idx = div(row_pos, cyc) * f.il + mod(row_pos, f.il)
        vpage = jnp.clip(div(own_idx, f.page), 0, W - 1)
        return owner, own_idx, vpage

    owner_r, own_idx_r, vpage_r = write_at(row_pos_r)
    owner_c, own_idx_c, vpage_c = write_at(row_pos_c)
    # ptab[q, vpage] for each row: the row's request's pages, then the column.
    r3 = lax.broadcasted_iota(i32, (R, T, W), 0)
    q3 = div(lax.broadcasted_iota(i32, (R, T, W), 1), f.rpr)
    prow = jnp.sum(jnp.where(r3 == q3, ptab[:, None, :], 0), axis=0)
    page_c = jnp.sum(jnp.where(ir(W) == vpage_c, prow, 0), axis=1, keepdims=True)
    page_r = row(page_c)
    mine_r = live_row_r & (owner_r == member) & (page_r != 0)
    mine_c = live_row_c & (owner_c == member) & (page_c != 0)
    slot_r, slot_c = mod(own_idx_r, f.page), mod(own_idx_c, f.page)
    nrow_c = page_c * f.page + slot_c
    rope_c = page_c * (f.page // 8) + div(slot_c, 8)
    rope_r = page_r * (f.page // 8) + div(slot_r, 8)
    tile_c = page_c * 2 + div(slot_c, 128)
    tile_r = page_r * 2 + div(slot_r, 128)

    def first_seen(keys_c, keys_r):
        # (unit as a row, unit as a column, units as a row, count [1, 1])
        same = (keys_c == keys_r) & mine_c & mine_r  # [T, T], symmetric
        earlier_ij = ir(T) < ic(T)  # j before i, i on sublanes
        first_c = mine_c & ~(
            jnp.sum((same & earlier_ij).astype(i32), axis=1, keepdims=True) > 0
        )
        first_r = mine_r & ~(
            jnp.sum((same & (ic(T) < ir(T))).astype(i32), axis=0, keepdims=True) > 0
        )
        order_r = cum_r(first_c.astype(i32)) - 1
        order_c = cum_c(first_r.astype(i32)) - 1
        unit_r = jnp.sum(jnp.where(same & first_c, order_c, 0), axis=0, keepdims=True)
        unit_c = jnp.sum(jnp.where(same & first_r, order_r, 0), axis=1, keepdims=True)
        hit = first_c & (order_c == ir(T))
        units_r = jnp.sum(jnp.where(hit, keys_c, 0), axis=0, keepdims=True)
        return unit_r, unit_c, units_r, lsum(first_r.astype(i32))

    ru_r, ru_c, rr_r, n_rr = first_seen(rope_c, rope_r)
    iu_r, iu_c, ir_r, n_ir = first_seen(tile_c, tile_r)
    mine_i_r = mine_r.astype(i32)
    mine_i_c = mine_c.astype(i32)
    n = lsum(mine_i_r)

    # The own-token patch (fill_tables): a row's place among its request's
    # owned rows, each request's count, the requests' first staged rows.
    same_req = q_c == q_r
    place_c = jnp.sum(
        jnp.where(same_req & (ir(T) < ic(T)), mine_i_r, 0), axis=1, keepdims=True
    )
    cnt_r = jnp.sum(jnp.where(q_c == ir(R), mine_i_c, 0), axis=0, keepdims=True)
    cnt_c = col(cnt_r)
    k0_r = jnp.sum(jnp.where(ic(R) < ir(R), cnt_c, 0), axis=0, keepdims=True)
    k0_c = col(k0_r)
    has_c = cnt_c > 0
    whole_c = (cnt_c == 4) & (mod(k0_c, 4) == 0)
    other_c = has_c & ~whole_c
    other_r = row(other_c.astype(i32)) > 0
    orank_c = cum_c(other_r.astype(i32)) - 1

    # Compaction by `mine`: entry k (a column) goes to slot order[k].
    order_m_c = cum_c(mine_i_r) - 1
    hitm = mine_c & (order_m_c == ir(T))
    under_n = ir(T) < n

    def packed(vc, fill: int):
        got = jnp.sum(jnp.where(hitm, vc, 0), axis=0, keepdims=True)
        return jnp.where(under_n, got, fill)

    tabs = {
        "nltok": packed(t_c, 0),
        "nlrow": packed(nrow_c, -1),
        "nlru": packed(ru_c, 0),
        "nlrl": packed(mod(slot_c, 8), 0),
        "nliu": packed(iu_c, 0),
        "nlil": packed(mod(slot_c, 128), 0),
        "nlgr": packed(q_c * 4 + place_c, 0),
        "nlrr": rr_r,
        "nlir": ir_r,
    }
    order_h_c = cum_c(row(has_c.astype(i32))) - 1
    hith = has_c & (order_h_c == ir(T))
    n_has = jnp.sum(has_c.astype(i32), axis=0, keepdims=True)

    def per_group(vc):
        got = jnp.sum(jnp.where(hith, vc, 0), axis=0, keepdims=True)
        return jnp.where(ir(T) < n_has, got, 0)

    tabs["nlgq"] = per_group(ic(R))
    tabs["nlgqs"] = per_group(jnp.where(whole_c, k0_c, T + orank_c))
    # The other groups' slots: word orank[r] x 4 + b of each other group r is
    # its token b's staged row (k0[r] + b, -1 past its tokens).
    wd = ir(4 * T)
    gmatch = other_c & (orank_c == div(wd, 4))
    gb = mod(wd, 4)
    gval = jnp.where(gb < cnt_c, k0_c + gb, -1)
    tabs["nlgs"] = jnp.where(
        jnp.sum(gmatch.astype(i32), axis=0, keepdims=True) > 0,
        jnp.sum(jnp.where(gmatch, gval, 0), axis=0, keepdims=True),
        -1,
    )
    n_other = jnp.sum(other_c.astype(i32), axis=0, keepdims=True)
    tabs["nlgn"] = words(3, [(0, n_has), (1, n), (2, n_other)])
    tabs["nln"] = words(8, [(0, n), (1, n_rr), (2, n_ir)])
    live_rows = lsum(live_row_r.astype(i32))
    live_reqs = lsum(live_req_r.astype(i32))
    tabs["nlgj"] = jnp.where(t_r < n, t_r, 0)

    # ---- the table check (engine_write_rows, check_counts)
    if f.check:
        local = inp["local"]
        We = local.shape[1]
        tok = t_r
        ss = ic(S1)
        seq_id = jnp.sum(
            jnp.where((ss >= 1) & (qsl_c <= tok), 1, 0), axis=0, keepdims=True
        )
        valid = tok < gat(qsl_c, jnp.full((1, 1), S1 - 1, i32))
        seq_id = jnp.minimum(seq_id, S - 1)
        e_q0 = gat(qsl_c, seq_id)
        e_qlen = gat(qsl_c, seq_id + 1) - e_q0
        pos = gat(seq_c, seq_id) - e_qlen + (tok - e_q0)
        vsize = f.page * f.dcp
        offset = mod(pos, vsize)
        e_owner = div(mod(offset, cyc), f.il)
        e_slot = div(offset, cyc) * f.il + mod(offset, f.il)
        e_vpage = jnp.clip(div(pos, vsize), 0, We - 1)
        seq_id_c, e_vpage_c = col(seq_id), col(e_vpage)
        s3 = lax.broadcasted_iota(i32, (S, T, We), 0)
        lrow = jnp.sum(
            jnp.where(s3 == seq_id_c[None, :, :], local[:, None, :], 0), axis=0
        )
        e_page_c = jnp.sum(
            jnp.where(ir(We) == e_vpage_c, lrow, 0), axis=1, keepdims=True
        )
        e_page = row(e_page_c)
        ok = valid & (e_owner == member) & (e_page != 0)
        engine_rows = jnp.where(ok, e_page * f.page + e_slot, -1)
        pos_bad = lsum(
            ((out["row_req"] >= 0) & (row_pos_r != inp["positions"])).astype(i32)
        )
        # the page write's row of each step row: nlrow[k] at row nltok[k]
        tok_c, row_c = col(tabs["nltok"]), col(tabs["nlrow"])
        hitw = (ic(T) < n) & (tok_c == ir(T))
        mine_rows = jnp.where(
            jnp.sum(hitw.astype(i32), axis=0, keepdims=True) > 0,
            jnp.sum(jnp.where(hitw, row_c, 0), axis=0, keepdims=True),
            -1,
        )
        row_bad = lsum((mine_rows != engine_rows).astype(i32))
        any_bad = ((pos_bad + row_bad) > 0).astype(i32)
        out["check"] = words(
            8,
            [
                (0, 1),
                (1, lsum((out["row_req"] >= 0).astype(i32))),
                (2, pos_bad),
                (3, row_bad),
                (4, any_bad),
            ],
        )

    # ---- fill
    Tq = f.T
    world, sil = f.world, f.sil
    ctx_r2 = jnp.minimum(ctx_r, f.ctx_cap - Tq)
    ctx_c2 = col(ctx_r2)
    n_live = live_reqs
    for p in f.nl:
        for k in NL_KEYS:
            name = f"{p}{k}"
            if name in dict(f.lens):
                v = tabs[f"nl{k}"]
                out[name] = _pad_row(jnp, v, f.length(name))
    if f.nl_patch:
        nln = tabs["nln"]
        nw = ir(8)
        gn = jnp.zeros((1, 8), i32)
        for i in range(3):
            gn = jnp.where(
                nw == 3 + i, gat(col(tabs["nlgn"]), jnp.full((1, 1), i, i32)), gn
            )
        nln_patch = jnp.where((nw >= 3) & (nw < 6), gn, nln)
        for p in f.nl_patch:
            for k in PATCH_KEYS:
                out[f"{p}{k}"] = _pad_row(jnp, tabs[f"nl{k}"], f.length(f"{p}{k}"))
            out[f"{p}n"] = _pad_row(jnp, nln_patch, f.length(f"{p}n"))
    for name in f.gscal:
        out[name] = _pad_row(
            jnp, words(SCAL_WORDS, [(f.gscal_nreq, n_live)]), f.length(name)
        )
    if f.sum_live:
        out[f.sum_live] = _pad_row(
            jnp,
            words(SCAL_WORDS, [(0, live_rows), (1, inp["stamp"])]),
            f.length(f.sum_live),
        )
    pos_rows = jnp.minimum(row_pos_r, f.ctx_cap - 1)
    out["pos"] = pos_rows
    pos_rows_c = col(pos_rows)
    rank = inp["rank"]
    rank_c = col(rank)
    # (the fill's DCP member is the rank operand's word 0, `rank_words`)
    fmem = gat(rank_c, jnp.full((1, 1), 0, i32))
    sl = dict(f.slots)

    def tile_map(t_all, nraw, t_end_c, t0_c, ntiles, ireq):
        # each tile's request (clamped), tile within it and liveness
        tt = jnp.minimum(t_all, jnp.maximum(nraw - 1, 0))
        tj = jnp.zeros_like(tt)
        for jj in range(ireq):
            tj = tj + (gat(t_end_c, jnp.full((1, 1), jj, i32)) <= tt).astype(i32)
        tjc = jnp.clip(tj, 0, ireq - 1)
        t0_at = jnp.zeros_like(tt)
        for jj in range(ireq):
            t0_at = jnp.where(tjc == jj, gat(t0_c, jnp.full((1, 1), jj, i32)), t0_at)
        return tjc, tt - t0_at, t_all < ntiles

    for k, d in enumerate(f.dsa):
        share_pos = gat(rank_c, jnp.full((1, 1), 2 + k, i32))
        q0 = share_pos * d.ireq
        nq = jnp.clip(n_live - q0, 0, d.ireq)
        # the share's rows' positions for the rotary rows, nought past the step
        src = q0 * Tq + ir(d.ireq * Tq)
        out[f"inb.{k}"] = (src < T).astype(i32)
        out[f"pos.{k}"] = gat(pos_rows_c, jnp.clip(src, 0, T - 1))
        jc = ic(d.ireq)
        qreq_c = q0 + jc
        valid_c = jc < nq
        qcl_c = jnp.clip(qreq_c, 0, R - 1)
        cq_c = jnp.where(valid_c, gat_c(ctx_r2, qcl_c), 0)
        owned_c = owned(cq_c if d.own_scan else cq_c + Tq, fmem, world, sil)
        lgk = _lg(d.kg)
        nt_c = jnp.where(valid_c, (owned_c + d.kg - 1) >> lgk, 0)
        t_end_r = cum_r(nt_c)
        t_end_c = col(t_end_r)
        t0_c = t_end_c - nt_c
        nraw = gat(t_end_c, jnp.full((1, 1), d.ireq - 1, i32))
        ntiles = (
            (nraw + d.trip - 1) // d.trip * d.trip
            if _lg(d.trip) is None
            else (((nraw + d.trip - 1) >> _lg(d.trip)) << _lg(d.trip))
        )
        vi_c = valid_c.astype(i32)
        # the request words, [ireq x req_words] row-major
        wq = ir(d.ireq * f.req_words)
        wj = div(wq, f.req_words) if _lg(f.req_words) is not None else wq // f.req_words
        wcol = wq - wj * f.req_words
        cols_ = (
            ("R_ROW0", jc * Tq * vi_c),
            ("R_CTX", cq_c),
            ("R_NEW", Tq * vi_c),
            ("R_ITILE0", t0_c * vi_c),
            ("R_NITILES", nt_c),
            ("R_CTAB", qreq_c * d.ct_cap * vi_c),
        )
        req = jnp.zeros((1, d.ireq * f.req_words), i32)
        for slot, vc in cols_:
            req = jnp.where(wcol == sl[slot], gat(vc, wj), req)
        out[f"{d.prefix_i}_req"] = _pad_row(jnp, req, f.length(f"{d.prefix_i}_req"))

        tm = (nraw, t_end_c, t0_c, ntiles, d.ireq)
        tjc_r, tk_r, live_t_r = tile_map(ir(d.cap), *tm)
        out[f"tile_rowq.{k}"] = jnp.clip(q0 + tjc_r, 0, R - 1)
        out[f"tile_tk.{k}"] = tk_r
        out[f"tile_live.{k}"] = live_t_r.astype(i32)
        # the tile table, [cap x 4] row-major, laid [cap x 4 / 128, 128]
        n_it = d.cap * 4
        shape = (n_it // 128, 128) if n_it % 128 == 0 else (1, n_it)
        wi = lax.broadcasted_iota(i32, shape, 0) * shape[1] + lax.broadcasted_iota(
            i32, shape, 1
        )
        ttile, tcol = div(wi, 4), mod(wi, 4)
        tjc_w, tk_w, live_w = tile_map(ttile, *tm)
        itile = jnp.where(
            live_w & (tcol == 0), tjc_w, jnp.where(live_w & (tcol == 1), tk_w, 0)
        )
        out[f"{d.prefix_i}_itile"] = itile
        rows_n = nq * Tq
        base = [("S_RANK", fmem), ("S_WORLD", world)]

        def scal(ws):
            return words(SCAL_WORDS, [(sl.get(k_, f.share_row0), v) for k_, v in ws])

        out[f"{d.prefix_i}_scal"] = _pad_row(
            jnp,
            scal(
                base
                + [
                    ("S_NREQ", nq),
                    ("S_NITILES", ntiles),
                    ("S_ROWS", rows_n),
                    ("share_row0", q0 * Tq),
                ]
            ),
            f.length(f"{d.prefix_i}_scal"),
        )
        m_rows = rows_n
        if d.a2a:
            m_rows = jnp.clip(rows_n - fmem * d.orows, 0, d.orows)
        out[f"{d.prefix_m}_scal"] = _pad_row(
            jnp, scal(base + [("S_ROWS", m_rows)]), f.length(f"{d.prefix_m}_scal")
        )
        rws = base + [("S_ROWS", rows_n)]
        if d.picks:
            rws = rws + [("share_row0", share_pos * d.irows)]
        out[f"{d.prefix_r}_scal"] = _pad_row(
            jnp, scal(rws), f.length(f"{d.prefix_r}_scal")
        )
        if d.prefix_2:
            out[f"{d.prefix_2}_scal"] = _pad_row(
                jnp, scal(base + [("S_ROWS", rows_n)]), f.length(f"{d.prefix_2}_scal")
            )
    for d in f.s1b:
        rq, Ts = d.req_cap, d.T
        nw_ = d.own_words
        w = ir(nw_)
        lgT = _lg(Ts)
        wq = (w >> lgT) if lgT is not None else w // Ts
        wjj = w - wq * Ts
        wqc = jnp.clip(wq, 0, rq - 1)
        live_w = wq < n_live
        cq_w = jnp.where(live_w, gat(ctx_c2, jnp.clip(wqc, 0, R - 1)), 0)
        p_w = cq_w + wjj
        mine_w = (mod(div(p_w, sil), world) == fmem) & live_w
        idx_w = div(p_w, sil * world) * sil + mod(p_w, sil)
        lq = w - d.lim_off
        lqc = jnp.clip(lq, 0, rq - 1)
        lim_live = lqc < n_live
        lcq = jnp.where(lim_live, gat(ctx_c2, jnp.clip(lqc, 0, R - 1)), 0)
        lim_w = jnp.where(lim_live, owned(lcq, fmem, world, sil), 0)
        own = jnp.where(
            w < rq * Ts,
            jnp.where(mine_w, idx_w, -1),
            jnp.where(w < d.lim_off, -1, jnp.where(w < d.lim_off + rq, lim_w, 0)),
        )
        out[d.own] = own
        out[d.nreq] = words(16, [(0, n_live)])
    for name, nrows, cpage in f.idst:
        t2 = ir(nrows)
        qd = div(t2, Tq)
        qdc = jnp.clip(qd, 0, R - 1)
        pd = gat(ctx_c2, qdc) + mod(t2, Tq)
        mine_d = (mod(div(pd, sil), world) == fmem) & (qd < n_live) & (qd < R)
        i_d = owned(pd, fmem, world, sil)
        cold = jnp.clip(div(i_d, cpage), 0, W - 1)
        qdc_c, cold_c = col(qdc), col(cold)
        r3d = lax.broadcasted_iota(i32, (R, nrows, W), 0)
        prow_d = jnp.sum(
            jnp.where(r3d == qdc_c[None, :, :], ptab[:, None, :], 0), axis=0
        )
        page_d = row(
            jnp.sum(jnp.where(ir(W) == cold_c, prow_d, 0), axis=1, keepdims=True)
        )
        out[name] = jnp.where(mine_d, page_d * cpage + mod(i_d, cpage), -1)
    return out


def _pad_row(jnp: Any, v: Any, n: int) -> Any:
    """A [1, m] row padded with noughts to [1, n] (a compare-sum, not a
    concatenate at an unaligned lane)."""
    from jax import lax

    m = v.shape[1]
    if m == n:
        return v
    assert m < n, (m, n)
    i32 = jnp.int32
    vc = jnp.sum(
        jnp.where(
            lax.broadcasted_iota(i32, (m, 1), 0)
            == lax.broadcasted_iota(i32, (1, m), 1),
            v,
            0,
        ),
        axis=1,
        keepdims=True,
    )
    idx = lax.broadcasted_iota(i32, (1, n), 1)
    got = jnp.sum(
        jnp.where(lax.broadcasted_iota(i32, (m, 1), 0) == idx, vc, 0),
        axis=0,
        keepdims=True,
    )
    return jnp.where(idx < m, got, 0)


def outputs(f: FrontForm) -> dict[str, tuple[int, ...]]:
    """Each output's shape, by name (`core`'s outputs)."""
    ln = dict(f.lens)
    o: dict[str, tuple[int, ...]] = {"row_req": (1, f.rows), "pos": (1, f.rows)}
    if f.check:
        o["check"] = (1, 8)
    for p in f.nl:
        for k in NL_KEYS:
            if f"{p}{k}" in ln:
                o[f"{p}{k}"] = (1, ln[f"{p}{k}"])
    for p in f.nl_patch:
        for k in PATCH_KEYS + ("n",):
            o[f"{p}{k}"] = (1, ln[f"{p}{k}"])
    for name in f.gscal:
        o[name] = (1, ln[name])
    if f.sum_live:
        o[f.sum_live] = (1, ln[f.sum_live])
    for k, d in enumerate(f.dsa):
        o[f"inb.{k}"] = (1, d.ireq * f.T)
        o[f"pos.{k}"] = (1, d.ireq * f.T)
        o[f"{d.prefix_i}_req"] = (1, ln[f"{d.prefix_i}_req"])
        for t in ("tile_rowq", "tile_tk", "tile_live"):
            o[f"{t}.{k}"] = (1, d.cap)
        n_it = d.cap * 4
        o[f"{d.prefix_i}_itile"] = (n_it // 128, 128) if n_it % 128 == 0 else (1, n_it)
        for p in (d.prefix_i, d.prefix_m, d.prefix_r) + (
            (d.prefix_2,) if d.prefix_2 else ()
        ):
            o[f"{p}_scal"] = (1, ln[f"{p}_scal"])
    for d in f.s1b:
        o[d.own] = (1, d.own_words)
        o[d.nreq] = (1, 16)
    for name, nrows, _cpage in f.idst:
        o[name] = (1, nrows)
    return o


def input_names(f: FrontForm) -> list[str]:
    names = ["seq_c", "qsl_c", "ptab", "member", "rank"]
    if f.check:
        names += ["local", "positions"]
    if f.stamp:
        names.append("stamp")
    return names


def pallas_front(f: FrontForm):
    """(fn, input names, output names): fn(*inputs) runs `core` as one Pallas
    kernel and returns the outputs in the order of the names."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl

    names_in = input_names(f)
    shapes = outputs(f)
    names_out = sorted(shapes)

    def kernel(*refs):
        ins = {n: refs[i][...] for i, n in enumerate(names_in)}
        got = core(f, ins)
        for j, n in enumerate(names_out):
            refs[len(names_in) + j][...] = got[n].astype(jnp.int32)

    def fn(*args):
        return pl.pallas_call(
            kernel,
            out_shape=[jax.ShapeDtypeStruct(shapes[n], jnp.int32) for n in names_out],
        )(*args)

    return fn, names_in, names_out


def input_shapes(f: FrontForm, S: int, S1: int, We: int) -> dict[str, tuple[int, int]]:
    s = {
        "seq_c": (S, 1),
        "qsl_c": (S1, 1),
        "ptab": (f.R, f.W),
        "member": (1, 1),
        "rank": (1, 2 + len(f.dsa)),
        "local": (S, We),
        "positions": (1, f.rows),
        "stamp": (1, 1),
    }
    return {n: s[n] for n in input_names(f)}
