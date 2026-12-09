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
"""The step program's fill in its plain-index form: gathers, scatters,
cumsums and stacks of scalars, as `mk_tables` and `mk_program` laid them
before their compare forms. The oracle `test_mk_fill_forms.py` checks the
fill against, word for word."""

import torch

from vllm_torchtpu.runner import mk_program as MP
from vllm_torchtpu.runner import share_order as SO
from vllm_torchtpu.runner.mk_program import (
    bind_tile_spread,
    rank_operand,
    rotary_rows,
    share_units,
)
from vllm_torchtpu.runner.mk_tables import (
    NULL_PAGE,
    ROWS_PER_REQ,
    TableGeometry,
    owned_count,
    slot_rows,
)


def _first_seen(keys: torch.Tensor, valid: torch.Tensor):
    """Unit index of each valid key in first-seen order, the units' keys and
    their count: `units.index(k)` and `units` of a list built by appending each
    key not seen yet. Invalid entries get unit 0 and add no unit; `units` is 0
    past the count. Every result is int32."""
    i32 = torch.int32
    n = keys.shape[0]
    idx = torch.arange(n, device=keys.device, dtype=i32)
    same = (keys[:, None] == keys[None, :]) & valid[:, None] & valid[None, :]
    earlier = idx[None, :] < idx[:, None]
    first = valid & ~(same & earlier).any(dim=1)
    order = torch.cumsum(first.to(i32), 0, dtype=i32) - 1
    # The first occurrence of each valid key: the lowest index holding it.
    first_at = torch.where(
        same, idx[None, :].expand(n, n), torch.full_like(same, n, dtype=i32)
    )
    first_at = torch.clamp(first_at.amin(dim=1), max=n - 1)
    unit = torch.where(valid, order[first_at], torch.zeros_like(order))
    dst = torch.where(first, order, torch.full_like(order, n))
    units = torch.zeros(n + 1, dtype=i32, device=keys.device)
    units = units.scatter(
        0, dst.long(), torch.where(first, keys, torch.zeros_like(keys)).to(i32)
    )
    return unit, units[:n], first.to(i32).sum(dtype=i32)


def _compact(values: torch.Tensor, keep: torch.Tensor, fill: int) -> torch.Tensor:
    """The kept entries of `values` moved to the front in order, `fill` after."""
    n = values.shape[0]
    order = torch.cumsum(keep.to(torch.int32), 0, dtype=torch.int32) - 1
    dst = torch.where(keep, order, torch.full_like(order, n))
    out = torch.full((n + 1,), fill, dtype=values.dtype, device=values.device)
    kept = torch.where(keep, values, torch.full_like(values, fill))
    return out.scatter(0, dst.long(), kept)[:n]


def fill_tables(
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    block_tables: torch.Tensor,
    rows: int,
    g: TableGeometry,
    member: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """One rank's runtime tables for a step of `rows` rows (the bucket).

    Inputs are the engine's attention metadata: `seq_lens` [S] (with the step's
    rows), `query_start_loc` [S + 1], `block_tables` [S * W_engine] of virtual
    page ordinals. The live requests are the leading ones with rows this step;
    a step the adapter admits has `rows_per_req` rows each. `member` is
    `g.member` as an int32 [1] device operand (`member_operand`), which keeps
    the step's graph the same on every rank; without it the member is a
    constant of the graph.

    Returns int32 tensors:
      ptab [R, width]   physical pages of each request on this member, 0 past
                        the virtual pages it owns tokens of (R = rows / 4)
      ctx [R]           cached length (sequence length less its rows), 0 dead
      row_pos [rows]    each row's position (cached length + row in request)
      row_req [rows]    each row's request, -1 past the live rows
      live [8]          [live rows, live requests, member, dcp, 0...]
      nln, nltok, nlrow, nlru, nlrl, nliu, nlil, nlrr, nlir
                        the page write of this member's new tokens, as
                        `qsa_newkv.newlatent_tables` lays it with cap = units
                        = rows (nlrow -1 past the owned tokens)
      nlgn [3], nlgj, nlgr, nlgq, nlgqs, nlgs
                        the page write's own-token patch under the own
                        group, as `qsa_newkv.patch_own_layout` lays it: the
                        counts (groups, tokens, other groups) for `nln`
                        words 3-5; each owned token's staged row and its
                        request << 2 | its place among the request's own
                        positions on this member; each group's request, the
                        groups being the live requests with an owned token;
                        the rotary source rows and the other groups' slots.
                        The rows in the gathered buffer are the device's
                        (the item reads each request's first tile from the
                        core's records)
    """
    dev = seq_lens.device
    i32 = torch.int32
    T = rows
    R = rows // g.rows_per_req
    S = seq_lens.shape[0]
    seq = seq_lens[:R].to(i32)
    qsl = query_start_loc.to(i32)
    qlen = qsl[1 : R + 1] - qsl[:R]
    live_req = qlen > 0
    ctx = torch.where(live_req, seq - qlen, torch.zeros_like(seq))
    total = qsl[S]

    t = torch.arange(T, device=dev, dtype=i32)
    q = t // g.rows_per_req
    j = t % g.rows_per_req
    live_row = (t < total) & live_req[q] & (j < qlen[q])
    row_pos = torch.where(live_row, ctx[q] + j, torch.zeros_like(t))
    row_req = torch.where(live_row, q, torch.full_like(t, -1))

    bt = block_tables.to(i32).reshape(S, -1)
    width_engine = bt.shape[1]
    w = min(g.width, width_engine)
    phys = torch.remainder(bt[:R, :w], g.num_pages)
    if w < g.width:
        phys = torch.cat(
            [phys, torch.zeros((R, g.width - w), dtype=i32, device=dev)], dim=1
        )
    mem = g.member if member is None else member
    owned_pages = -(-owned_count(seq, mem, g.dcp, g.interleave) // g.page)
    vp = torch.arange(g.width, device=dev, dtype=i32)
    ptab = torch.where(
        (vp[None, :] < owned_pages[:, None]) & live_req[:, None],
        phys,
        torch.zeros_like(phys),
    )

    cyc = g.dcp * g.interleave
    owner = (row_pos % cyc) // g.interleave
    own_idx = (row_pos // cyc) * g.interleave + row_pos % g.interleave
    vpage = torch.clamp(own_idx // g.page, 0, g.width - 1)
    # One flat index: gathers here take a single int32 index tensor.
    page = ptab.reshape(-1)[torch.clamp(q, 0, R - 1) * g.width + vpage]
    # Page 0 is the allocator's null block, the pools' zero page (NULL_PAGE): a
    # row on it (a dummy run's request, whose block table is zeros) writes nothing.
    mine = live_row & (owner == mem) & (page != NULL_PAGE)
    slot = own_idx % g.page
    row = page * g.page + slot
    rope_row = page * (g.page // 8) + slot // 8
    idx_tile = page * 2 + slot // 128
    ru, rr, n_rr = _first_seen(rope_row, mine)
    iu, ir, n_ir = _first_seen(idx_tile, mine)
    n = mine.to(i32).sum(dtype=i32)

    def packed(v: torch.Tensor, fill: int = 0) -> torch.Tensor:
        return _compact(v.to(i32), mine, fill)

    # The own-token patch. A request's owned rows are consecutive in the
    # staged order, so its first one sits at the count of the requests'
    # before it, and a token's place in the group is the count of its
    # request's owned rows before it.
    rpr = g.rows_per_req
    m4 = mine.to(i32).reshape(R, rpr)
    place = (torch.cumsum(m4, 1, dtype=i32) - m4).reshape(-1)
    cnt = m4.sum(1, dtype=i32)
    k0 = torch.cumsum(cnt, 0, dtype=i32) - cnt
    has = cnt > 0
    whole = (cnt == 4) & (k0 % 4 == 0)
    other = has & ~whole
    orank = torch.cumsum(other.to(i32), 0, dtype=i32) - 1
    reqs = torch.arange(R, device=dev, dtype=i32)
    k = torch.arange(T, device=dev, dtype=i32)

    def per_group(v: torch.Tensor) -> torch.Tensor:
        out = _compact(v.to(i32), has, 0)
        return torch.cat([out, torch.zeros(T - R, dtype=i32, device=dev)])

    b4 = torch.arange(4, device=dev, dtype=i32)
    gs_val = torch.where(
        b4[None, :] < cnt[:, None], k0[:, None] + b4[None, :], torch.full_like(m4, -1)
    )
    gs_dst = torch.where(
        other[:, None], orank[:, None] * 4 + b4[None, :], torch.full_like(m4, 4 * T)
    )
    nlgs = torch.full((4 * T + 1,), -1, dtype=i32, device=dev)
    nlgs = nlgs.scatter(0, gs_dst.reshape(-1).long(), gs_val.reshape(-1))[: 4 * T]
    nlgn = torch.stack(
        [has.to(i32).sum(dtype=i32), n, other.to(i32).sum(dtype=i32)]
    ).to(i32)

    zeros8 = torch.zeros(8, dtype=i32, device=dev)
    nln = torch.stack([n, n_rr, n_ir]).to(i32)
    nln = torch.cat([nln, zeros8[:5]])
    live = torch.stack(
        [
            live_row.to(i32).sum(dtype=i32),
            live_req.to(i32).sum(dtype=i32),
            # (factory ops: torch_tpu's graph lowering takes a constant lifted
            # into the graph as int64 whatever its dtype)
            torch.full((), g.member, dtype=i32, device=dev)
            if member is None
            else member.reshape(()).to(i32),
            torch.full((), g.dcp, dtype=i32, device=dev),
        ]
    )
    live = torch.cat([live, zeros8[:4]])
    return {
        "ptab": ptab,
        "ctx": ctx,
        "row_pos": row_pos,
        "row_req": row_req,
        "live": live,
        "nln": nln,
        "nltok": packed(t),
        "nlrow": packed(row, -1),
        "nlru": packed(ru),
        "nlrl": packed(slot % 8),
        "nliu": packed(iu),
        "nlil": packed(slot % 128),
        "nlrr": rr,
        "nlir": ir,
        "nlgn": nlgn,
        "nlgj": torch.where(k < n, k, torch.zeros_like(k)),
        "nlgr": packed(q * 4 + place),
        "nlgq": per_group(reqs),
        "nlgqs": per_group(torch.where(whole, k0, T + orank)),
        "nlgs": nlgs,
    }


def engine_write_rows(
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    block_tables: torch.Tensor,
    rows: int,
    g: TableGeometry,
    member: torch.Tensor | None = None,
) -> torch.Tensor:
    """The flat pool row (page * page_size + slot) the engine's DCP writer
    aims each step row at on this member, -1 where it writes nothing.

    A torch transcription of `_row_positions` and `_get_dcp_page_and_slot`
    (kernels/mla/kv_cache_utils.py), kept apart from `fill_tables` so the step
    can count where the two disagree. `member` as in `fill_tables`.
    """
    i32 = torch.int32
    S = seq_lens.shape[0]
    qsl = query_start_loc.to(i32)
    tok = torch.arange(rows, device=seq_lens.device, dtype=i32)
    # searchsorted(qsl[1:], tok, side="right") as a count: qsl is sorted.
    seq_id = (qsl[None, 1:] <= tok[:, None]).to(i32).sum(dim=1, dtype=i32)
    valid = tok < qsl[-1]
    seq_id = torch.clamp(seq_id, max=S - 1)
    q_len = qsl[seq_id + 1] - qsl[seq_id]
    pos = seq_lens.to(i32)[seq_id] - q_len + (tok - qsl[seq_id])
    vsize = g.page * g.dcp
    cycle = g.dcp * g.interleave
    offset = pos % vsize
    owner = (offset % cycle) // g.interleave
    slot = (offset // cycle) * g.interleave + offset % g.interleave
    local = torch.remainder(block_tables.to(i32), g.num_pages).reshape(S, -1)
    vpage = torch.clamp(pos // vsize, 0, local.shape[1] - 1)
    page = local.reshape(-1)[seq_id * local.shape[1] + vpage]
    # (the null block's rows write nothing, as `fill_tables` lays the page write)
    ok = (
        valid
        & (owner == (g.member if member is None else member))
        & (page != NULL_PAGE)
    )
    return torch.where(ok, page * g.page + slot, torch.full_like(page, -1))


def check_counts(
    tables: dict[str, torch.Tensor],
    positions: torch.Tensor,
    engine_rows: torch.Tensor,
) -> torch.Tensor:
    """int32 [8] counts of one step's table check against the engine:
    [1 step, live rows, rows whose row_pos differs from the runner's
    positions, rows whose page write differs from the engine writer's,
    1 if any differs, 0, 0, 0]."""
    i32 = torch.int32
    T = tables["row_pos"].shape[0]
    live = tables["row_req"] >= 0
    pos_bad = (
        (live & (tables["row_pos"] != positions[:T].to(i32))).to(i32).sum(dtype=i32)
    )
    mine_rows = torch.full((T + 1,), -1, dtype=i32, device=positions.device)
    tok = tables["nltok"]
    n = tables["nln"][0]
    k = torch.arange(T, device=positions.device, dtype=i32)
    dst = torch.where(k < n, tok, torch.full_like(tok, T))
    mine_rows = mine_rows.scatter(0, dst.long(), tables["nlrow"])[:T]
    row_bad = (mine_rows != engine_rows[:T]).to(i32).sum(dtype=i32)
    any_bad = ((pos_bad + row_bad) > 0).to(i32)
    one = torch.ones((), dtype=i32, device=positions.device)
    zero = torch.zeros((), dtype=i32, device=positions.device)
    return torch.stack(
        [one, live.to(i32).sum(dtype=i32), pos_bad, row_bad, any_bad, zero, zero, zero]
    )


def permute_step(
    order: torch.Tensor,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    block_tables: torch.Tensor,
    rows: int,
    rows_per_req: int = ROWS_PER_REQ,
) -> tuple[torch.Tensor, ...]:
    """The step's tokens, positions and attention metadata with the batch
    request `order[k]` at slot k (`order`: the order operand on the device,
    `order_operand`), as torch ops: what `fill_tables` and the op read, laid
    for the share order. Requests past the bucket keep their place. Returns
    (input_ids, positions, seq_lens, query_start_loc, block_tables), each in
    the shape it came in."""
    i32 = torch.int32
    dev = seq_lens.device
    R = rows // rows_per_req
    S = seq_lens.shape[0]
    src = order[:R].to(i32)
    row_src = slot_rows(src, rows, rows_per_req)
    if S > R:
        req = torch.cat([src, torch.arange(R, S, device=dev, dtype=i32)])
    else:
        req = src[:S]
    qsl = query_start_loc
    qlen = qsl[1 : S + 1] - qsl[:S]
    parts = [qsl[:1], qsl[:1] + torch.cumsum(qlen[req], 0, dtype=qsl.dtype)]
    if qsl.shape[0] > S + 1:
        parts.append(qsl[S + 1 :])
    qsl_p = torch.cat(parts)
    # One flat index: gathers here take a single int32 index tensor.
    W = block_tables.numel() // S
    cols = torch.arange(W, device=dev, dtype=i32)
    flat = (req[:, None] * W + cols[None, :]).reshape(-1)
    bt = block_tables.reshape(-1)[flat].reshape(block_tables.shape)
    return input_ids[row_src], positions[row_src], seq_lens[req], qsl_p, bt


def index_dst(
    ctx: torch.Tensor,
    ptab: torch.Tensor,
    n_live: torch.Tensor,
    *,
    T: int,
    member: int | torch.Tensor,
    world: int,
    il: int,
    rows: int,
    cpage: int = 256,
) -> torch.Tensor:
    """The index page writer's destinations, int32 [rows]: step row q T + r
    (position ctx[q] + r of live request q) at page x cpage + slot of the
    member's owned index of that position, -1 where another member owns it
    or the row holds no live request (serving-roofline
    `dsa_pagewrite.dst_rows`; stock's get_dcp_page_and_slot and
    get_dst_rows)."""
    i32 = torch.int32
    t = torch.arange(rows, device=ctx.device, dtype=i32)
    q = t // T
    qc = torch.clamp(q, 0, ctx.shape[0] - 1)
    p = ctx[qc].to(i32) + t % T
    mine = ((p // il) % world == member) & (q < n_live) & (q < ctx.shape[0])
    i = owned_count(p, member, world, il)
    col = torch.clamp(i // cpage, 0, ptab.shape[1] - 1)
    dst = ptab[qc, col].to(i32) * cpage + i % cpage
    return torch.where(mine, dst, torch.full_like(t, -1))


def s1b_operands(
    ctx: torch.Tensor,
    ptab: torch.Tensor,
    n_live: torch.Tensor,
    *,
    member: int | torch.Tensor,
    world: int,
    il: int,
    d: dict,
    bounds: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A gathered kind's S1b operands for the step (serving-roofline
    decode_mla.s1b_operands): the member's page table [req_cap, pt_cap], the
    own table (word q T + j the owned index of request q's own position
    ctx[q] + j, -1 where another member owns it or past the live requests;
    word lim_off + q the owned positions before ctx[q]) and the live requests
    in word 0 of 16; where the kind's spec has run-time shares ("shares" S,
    "bound0"), the step's `bounds` (each share's first slot, then the live
    count) in words bound0 .. bound0 + S, where S1b finds a request's
    selection rows."""
    i32 = torch.int32
    dev = ctx.device
    rq, pc, T = d["req_cap"], d["pt_cap"], d["T"]
    # (laid flat, a buffer of its own: a reshape of a [req_cap, pt_cap] table
    # reaches the op as a copy made in front of it, `check_bases`)
    pt = torch.zeros((rq * pc,), dtype=i32, device=dev)
    r_, c_ = min(rq, ptab.shape[0]), min(pc, ptab.shape[1])
    pt.view(rq, pc)[:r_, :c_] = ptab[:r_, :c_].to(i32)
    q = torch.arange(rq, device=dev, dtype=i32)
    live = q < n_live
    cq = torch.where(
        live, ctx[torch.clamp(q, 0, ctx.shape[0] - 1)].to(i32), torch.zeros_like(q)
    )
    p = cq[:, None] + torch.arange(T, device=dev, dtype=i32)[None, :]
    mine = ((p // il) % world == member) & live[:, None]
    idx = (p // (il * world)) * il + p % il
    # Laid by concatenation, no scalar stores: a Python scalar written into a
    # slice reaches torch_tpu's lowering as a lifted constant, read as int64.
    lim_off, words = d["lim_off"], d["own_words"]
    assert rq * T <= lim_off and lim_off + rq <= words, (rq, T, lim_off, words)
    lim = torch.where(live, owned_count(cq, member, world, il), torch.zeros_like(q))
    own = torch.cat(
        [
            torch.where(mine, idx, torch.full_like(idx, -1)).reshape(-1),
            torch.full((lim_off - rq * T,), -1, dtype=i32, device=dev),
            lim.to(i32),
            torch.zeros((words - lim_off - rq,), dtype=i32, device=dev),
        ]
    )
    if "shares" not in d:
        nreq = torch.zeros((16,), dtype=i32, device=dev)
        nreq[:1] = n_live.to(i32).reshape(1)
        return pt, own, nreq
    S, b0 = int(d["shares"]), int(d["bound0"])
    if bounds is None or bounds.shape[0] != S + 1:
        raise ValueError(
            f"S1b {d['nreq']}: {S} run-time shares take the step's {S + 1} bounds, "
            f"got {None if bounds is None else tuple(bounds.shape)}"
        )
    assert b0 >= 1 and b0 + S + 1 <= 16, (b0, S)
    nreq = torch.cat(
        [
            n_live.to(i32).reshape(1),
            torch.zeros((b0 - 1,), dtype=i32, device=dev),
            bounds.to(i32),
            torch.zeros((16 - b0 - S - 1,), dtype=i32, device=dev),
        ]
    )
    return pt, own, nreq


def fill(
    spec: dict,
    tables: dict[str, torch.Tensor],
    lens: dict[str, int],
    cos_sin: torch.Tensor,
    pack: int = 1,
    rank: torch.Tensor | None = None,
    trig_rows: int | None = None,
) -> dict[str, torch.Tensor]:
    """One rank's step tables and step operands of the program, as torch ops
    on the device, from the adapter's tables (`mk_tables.fill_tables`: the
    page table, cached lengths, row positions, the page write).

    `spec` is `Serve.fill_spec(rank)`; `lens` each table's padded length;
    `trig_rows` the rows the program declares for the kinds' rotary trig
    (`ProgramOp.trig_rows`), past the step's rows where the bucket is under
    the program's row tile;
    `cos_sin` the engine's rotary cache [positions, rot] (cos half, sin half),
    or with `pack` > 1 that cache `pack` positions to a row (`_pack_rotary`);
    `rank` the rank's operand (`rank_operand`), from which the fill takes the
    rank's member and shares, so that the graph is the same on every rank.
    Without it the fill lays one from the spec.
    The forms are those of the builder's host tables
    (bottomup/compose/decode_mla.py `dsa_tables`, `dsa_share`, `step_trig`,
    `grid_ptab`; bottomup/templates/qsa_step.py `build_dsa`).
    """
    dev = tables["ctx"].device
    i32 = torch.int32
    sl = spec["slots"]
    T, world, il = spec["T"], spec["world"], spec["il"]
    if rank is None:
        rank = rank_operand(spec, 0, dev)
    # Each of the rank's values is a one-element slice of its operand (see
    # the scalars' note below), never a Python number.
    mem = rank[0:1]
    # An admitted step's sequences are within the build's cap; the clamp only
    # keeps the warm-up's dummy step (sequences at the model's length) inside
    # every capacity the build laid.
    cap = spec["ctx_cap"]
    ctx = torch.clamp(tables["ctx"].to(i32), max=cap - T)
    R = ctx.shape[0]
    # The step's scalars are kept as one-element vectors, not 0-d tensors:
    # torch_tpu's graph lowering takes a 0-d operand of where/minimum as an
    # int64 scalar while the graph's metadata keeps int32.
    n_live = tables["live"][1:2].to(i32)
    # Under "group_extent" each split kind's share takes the step's slots
    # bounds[p] .. bounds[p + 1] - 1 (tables["share_bounds"], the order
    # operand's tail: each share's first slot, then the live count); under
    # "scan_tiles" share p takes the live requests p x ireq onward.
    bounds = None
    if spec.get("share_rule", SO.RULE) != SO.RULE:
        if "share_bounds" not in tables:
            raise ValueError(
                f"share rule {spec['share_rule']!r}: the fill takes the step's "
                "share bounds (tables['share_bounds']), and this step has none"
            )
        bounds = tables["share_bounds"].to(i32)
    out: dict[str, torch.Tensor] = {}

    def pad(name: str, v: torch.Tensor) -> torch.Tensor:
        # (a buffer of its own in every case: a reshape of the adapter's table
        # would reach the op as a copy made in front of it, `check_bases`)
        v = v.reshape(-1).to(i32)
        n = lens[name]
        if v.shape[0] < n:
            return torch.cat([v, torch.zeros(n - v.shape[0], dtype=i32, device=dev)])
        return v.clone()

    def const(x: int) -> torch.Tensor:
        # A factory op, not torch.tensor: torch_tpu's graph lowering takes a
        # constant lifted into the graph as int64 whatever its dtype, while
        # the graph's metadata keeps int32 (the operand then reaches the op
        # as int64).
        return torch.full((), int(x), dtype=i32, device=dev)

    def scal(**kw) -> torch.Tensor:
        words = [torch.zeros((), dtype=i32, device=dev)] * 8
        for k, x in kw.items():
            words[sl[k] if k in sl else spec[k]] = x.reshape(()).to(i32)
        return torch.stack(words).to(i32)

    for p in spec["nl"]:
        for k in ("n", "tok", "row", "ru", "rl", "rr", "iu", "il", "ir"):
            name = f"{p}{k}"
            if name in lens:
                out[name] = pad(name, tables[f"nl{k}"])
    # The own-token patch of the kinds whose page write patches the gathered
    # buffer: its tables, and its counts in words 3-5 of the write's counts.
    for p in spec.get("nl_patch", ()):
        for k in ("gj", "gr", "gq", "gqs", "gs"):
            out[f"{p}{k}"] = pad(f"{p}{k}", tables[f"nl{k}"])
        nln = tables["nln"].to(i32)
        out[f"{p}n"] = pad(
            f"{p}n", torch.cat([nln[:3], tables["nlgn"].to(i32), nln[6:]])
        )
    for name in spec["gscal"]:
        words = [torch.zeros((), dtype=i32, device=dev)] * 8
        words[spec["gscal_nreq"]] = n_live.reshape(())
        out[name] = pad(name, torch.stack(words).to(i32))
    # The row quarantine's live rows (word 0): the step's live row count over
    # every rank, the same on each, by which the kernel masks its flag bits
    # (bit i of a rank's row counts only while shard_row0 + i < it); word 1:
    # the call's stamp (mk_tables.stamp, the step program's operand
    # tables["stamp"]), which the kernel writes into the flag row it raises.
    # The build names the table only when it lays the quarantine.
    if spec.get("sum_live"):
        name = spec["sum_live"]
        if "stamp" not in tables:
            raise ValueError(
                f"step table {name!r}: the row quarantine's table takes the "
                "call's stamp (tables['stamp']), and this step has none"
            )
        words = [torch.zeros((), dtype=i32, device=dev)] * 8
        words[0] = tables["live"][0:1].to(i32).reshape(())
        words[1] = tables["stamp"][0:1].to(i32).reshape(())
        out[name] = pad(name, torch.stack(words).to(i32))

    # Rotary trig of the step's rows: C = cos, cos, 1; S = -sin, sin, 0.
    pos = torch.clamp(tables["row_pos"], max=cap - 1).long()
    cs = rotary_rows(cos_sin, pos, pack).float()
    h = cs.shape[1] // 2
    cos, sin = cs[:, :h], cs[:, h:]
    rows = pos.shape[0]
    one = torch.ones((rows, 128 - 2 * h), dtype=torch.float32, device=dev)
    C = torch.cat([cos, cos, one], dim=1).to(torch.bfloat16)
    S = torch.cat([-sin, sin, torch.zeros_like(one)], dim=1).to(torch.bfloat16)
    # (The kinds' trig at the rows the program declares, `trig_rows`: a bucket
    # under the program's row tile takes nought rows past its own, one C and
    # one S for every kind.)
    Ck, Sk = C, S
    if trig_rows is not None and trig_rows > rows:
        z = torch.zeros((trig_rows - rows, 128), dtype=torch.bfloat16, device=dev)
        Ck, Sk = torch.cat([C, z]), torch.cat([S, z])
    for c in spec["trig"]:
        out[f"mla_{c}_trc"], out[f"mla_{c}_trs"] = Ck, Sk

    ptab = tables["ptab"].to(i32)
    gpt = spec["grid_pt"]
    if ptab.shape[1] < gpt:
        gptab = torch.cat(
            [ptab, torch.zeros((R, gpt - ptab.shape[1]), dtype=i32, device=dev)], 1
        )
    else:
        gptab = ptab[:, :gpt].clone()
    for c in spec["trig"]:
        out[f"mla_{c}_gptab"] = gptab

    for k_dsa, (c, d) in enumerate(spec["dsa"].items()):
        ireq, ct_cap, cap, kg = d["ireq"], d["ct_cap"], d["itiles_cap"], d["kg"]
        pieces = kg // d["cpage"]
        share_pos = rank[2 + k_dsa : 3 + k_dsa]
        if bounds is not None and d["picks"] and ireq < spec["reqs"]:
            nb = bounds.shape[0]
            q0 = bounds[torch.clamp(share_pos, 0, nb - 2).long()]
            nq = torch.clamp(
                bounds[torch.clamp(share_pos + 1, 1, nb - 1).long()] - q0, 0, ireq
            )
        else:
            q0 = share_pos * ireq
            nq = torch.clamp(n_live - q0, 0, ireq)
        j = torch.arange(ireq, device=dev, dtype=i32)
        q = q0 + j
        valid = j < nq
        qc = torch.clamp(q, 0, R - 1)
        cq = torch.where(valid, ctx[qc], torch.zeros_like(j))
        # With the index written at the cuts the scan streams cached positions
        # only; the step's own keys come from the staged records.
        owned = owned_count(cq if d.get("own_scan") else cq + T, mem, world, il)
        nt = torch.where(valid, -(-owned // kg), torch.zeros_like(j))
        t_end = torch.cumsum(nt, 0, dtype=i32)
        t0 = t_end - nt
        nraw = t_end[-1:]
        # The tile table in whole trips of the index's tile loop: the tiles past
        # the requests' are copies of the last one (qsa_index.index_pad_tiles).
        trip = int(d.get("itrip", 1))
        ntiles = (nraw + trip - 1) // trip * trip
        req = torch.zeros((ireq, spec["req_words"]), dtype=i32, device=dev)
        vi = valid.to(i32)
        req[:, sl["R_ROW0"]] = j * T * vi
        req[:, sl["R_CTX"]] = cq
        req[:, sl["R_NEW"]] = T * vi
        req[:, sl["R_ITILE0"]] = t0 * vi
        req[:, sl["R_NITILES"]] = nt
        req[:, sl["R_CTAB"]] = q * ct_cap * vi
        t_all = torch.arange(cap, device=dev, dtype=i32)
        live_t = t_all < ntiles
        t = torch.minimum(t_all, torch.clamp(nraw - 1, min=0))
        tj = (t_end[None, :] <= t[:, None]).to(i32).sum(1, dtype=i32)
        tjc = torch.clamp(tj, 0, ireq - 1)
        tk = t - t0[tjc]
        itile = torch.zeros((cap, 4), dtype=i32, device=dev)
        itile[:, 0] = torch.where(live_t, tjc, torch.zeros_like(t))
        itile[:, 1] = torch.where(live_t, tk, torch.zeros_like(t))
        pidx = torch.arange(pieces, device=dev, dtype=i32)
        col = tk[:, None] * pieces + pidx[None, :]
        rowq = torch.clamp(q0 + tjc, 0, R - 1)
        flat = (
            rowq[:, None] * ptab.shape[1] + torch.clamp(col, 0, ptab.shape[1] - 1)
        ).reshape(-1)
        pg = ptab.reshape(-1)[flat].reshape(cap, pieces)
        pg = torch.where(live_t[:, None] & (col < ct_cap), pg, torch.zeros_like(pg))
        if d.get("spread"):
            # The tile tables laid by serving-roofline bottomup/templates/qsa_tiles.py
            # index_tables_spread, the bench's own lay: a tile's pieces past its
            # request's scanned pages and the padding tiles on pages apart from the
            # copies around them; every value kept.
            bind_tile_spread(spec)
            QT = MP._QSA_TILES
            assert QT is not None
            pages_q = -(-owned // d["cpage"])
            live = QT.tile_live(pages_q[tjc], tk, pieces, torch)
            pg, itile = QT.index_tables_spread(pg, itile, live, nraw, ntiles)
        pi_, pm_, pr_ = d["prefix_i"], d["prefix_m"], d["prefix_r"]
        out[f"{pi_}_req"] = pad(f"{pi_}_req", req)
        out[f"{pi_}_itile"] = pad(f"{pi_}_itile", itile)
        out[f"{pi_}_pgt"] = pad(f"{pi_}_pgt", pg)
        rows_n = nq * T
        out[f"{pi_}_scal"] = pad(
            f"{pi_}_scal",
            scal(
                S_RANK=mem,
                S_WORLD=const(world),
                S_NREQ=nq,
                S_NITILES=ntiles,
                S_ROWS=rows_n,
                share_row0=q0 * T,
            ),
        )
        base = dict(
            S_RANK=mem,
            S_WORLD=const(world),
        )
        m_rows = rows_n
        if d["a2a"]:
            L = d["orows"]
            m_rows = torch.clamp(rows_n - mem * L, 0, L)
        out[f"{pm_}_scal"] = pad(f"{pm_}_scal", scal(S_ROWS=m_rows, **base))
        rkw = dict(base, S_ROWS=rows_n)
        if d["picks"]:
            rkw["share_row0"] = share_pos * d["irows"]
        out[f"{pr_}_scal"] = pad(f"{pr_}_scal", scal(**rkw))
        # The second round walks the share's rows of the index (its keys in at
        # row i icap, the exchange at row i's slots): the rows item's scalars
        # without the picks segment.
        p2_ = d.get("prefix_2", f"dsa2_{c}")
        if f"{p2_}_scal" in lens:
            out[f"{p2_}_scal"] = pad(f"{p2_}_scal", scal(**dict(base, S_ROWS=rows_n)))
        if "kunit" in d:
            out[f"{pi_}_kunit"] = pad(
                f"{pi_}_kunit",
                share_units(
                    d["kunit"],
                    cq,
                    valid,
                    rows_n,
                    T=T,
                    member=mem,
                    world=world,
                    il=il,
                    irows=d["irows"],
                ),
            )
        # The share's rows of the trig, nought past the step's rows.
        src = q0 * T + torch.arange(ireq * T, device=dev, dtype=i32)
        inb = (src < rows)[:, None]
        src = torch.clamp(src, 0, rows - 1).long()
        Cp, Sp = C[src], S[src]
        out[f"{pi_}_trc"] = torch.where(inb, Cp, torch.zeros_like(Cp))
        out[f"{pi_}_trs"] = torch.where(inb, Sp, torch.zeros_like(Sp))
    for d in spec.get("s1b", {}).values():
        out[d["pt"]], out[d["own"]], out[d["nreq"]] = s1b_operands(
            ctx, ptab, n_live, member=mem, world=world, il=il, d=d, bounds=bounds
        )
    for name, d in spec.get("idst", {}).items():
        out[name] = index_dst(
            ctx,
            ptab,
            n_live,
            T=T,
            member=mem,
            world=world,
            il=il,
            rows=d["rows"],
            cpage=d["cpage"],
        )
    return out
