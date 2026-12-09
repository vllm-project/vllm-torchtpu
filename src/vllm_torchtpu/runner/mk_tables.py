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
"""Step admission, runtime tables, share order and union flags of the decode
megakernel adapter.

Four pieces of `mk_engine` that need neither vLLM nor a TPU:

`classify_step` decides, from what every rank's host knows identically (the
scheduler output, the request bookkeeping, the runner's token bucket), whether
a step runs the megakernel and at which row bucket, or names the reason it is
declined.

`fill_tables` builds the program's runtime array operands from the engine's
own attention metadata, as torch ops, so they are part of the step program and
read the device copies of the metadata. Under async scheduling the host copies
of `seq_lens` and positions are optimistic (every draft of the previous step
assumed accepted) and the runner corrects them on the device, so only the
device copies hold a request's real length. The engine's conventions:

- `block_tables` holds virtual page ordinals; a rank's physical page is the
  ordinal mod its pool's pages, the resolution every DCP reader and writer of
  the engine uses (kernels/mla/kv_cache_utils.py `_get_dcp_page_and_slot`);
- `seq_lens` includes the step's rows, so a request's cached length is its
  sequence length less its rows this step;
- a virtual page spans `page * dcp` positions, and DCP member m owns the
  `il` positions at offset `m * il` of every `dcp * il` cycle.

The tables take the forms the composed decode program reads (serving-roofline
bottomup/compose/decode_mla.py: `page_table`, `row_positions`, `pw_tables`;
bottomup/templates/qsa_newkv.py: `newlatent_tables`), for one DCP member.
Every shape is fixed by the bucket and the width cap, and rows past the live
ones are padding: position 0, request -1, no page write.

`share_order` (TPU_MK_CUT_SHARE_ORDER) is the order in which the cut step's
index shares take a step's requests, balanced by index scan tiles; under a key
that deals by "group_extent", `ShareScan.deal` gives the order and each share's
first slot (the bounds the order operand carries after its maps). `permute_step`
lays the step's tokens, positions and metadata in that order before
`fill_tables`, and `restore_rows` puts the op's output rows back in batch
order.

`StepFlags` reads the cut step's flag rows of every rank after a step: the
union's counts rows (`UnionFlags`, ruling 120.2: a member whose selection
passed the gathered read's tile cap skipped requests), the own-token
patch's flags (`OwnFlags`, design 23.4), the DSA index guards
(`GuardFlags`, ruling 279), the MLA cores' overflow flags (`CoreFlags`) and
the row quarantine's rows (`QuarFlags`, spec-rowquar); the engine stops on a
raised one.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch

from vllm_torchtpu.runner import share_deal_fast as SDF
from vllm_torchtpu.runner import share_order as SO
from vllm_torchtpu.runner.share_order import scan_tiles as scan_tiles
from vllm_torchtpu.runner.share_order import share_bounds as share_bounds
from vllm_torchtpu.runner.share_order import share_caps as share_caps
from vllm_torchtpu.runner.share_order import share_order as share_order

# Rows a verify request carries: its last accepted token plus K = 3 drafts.
ROWS_PER_REQ = 4

# The pools' zero page. Block 0 of every pool of a backbone layer is the
# allocator's null block (vLLM v1 BlockPool.null_block, the first block its
# free queue pops at init, vllm/v1/core/block_pool.py:188-191, which no
# request's block table names) and holds all-zero words in the pool's stored
# form, its latent rows (nope), its packed rotary words (rope) and, on a
# selecting layer, its index rows (index), for the pool's life: the
# megakernel's gather reads it for its padding slots, and row quarantine
# stage 2 reads it zero (`MkEngine.page0_nonzero`, over the same pools). Its
# writers:
# - the step's page write and staged scatter: `fill_tables` drops every row on
#   it, and each admitted step's host block table rows for its written
#   positions are held off it (`MkEngine._writes_off_null_page`);
# - the prefill-to-decode fill of the decode pools (tpu_connector
#   `_update_stage3_state_after_alloc`, the destination pages of the
#   allocator's `blocks.get_block_ids()`) and
#   the offload restore (raiden_connector's device blocks from the scheduler's
#   load spec): `assert_off_null_page` at each, with TPU_MK_ENGINE;
# - dummy runs, over zero block tables: the runner's stock warmups and the
#   megakernel's own all come before `MkEngine.warmup`'s last act, which zeroes
#   it (`zero_null_page`) and reads it zero (`null_page_refusal`), refusing the
#   bind by name otherwise; the first served step refuses the engine if any
#   forward ran in between, and the bind refuses data or pipeline parallelism,
#   whose idle steps and chunk profile run dummy forwards after warmup.
NULL_PAGE = 0

DECLINE_REASONS = (
    "off",
    "unbound",
    "multi_chunk",
    "encoder",
    "empty",
    "prefill",
    "mixed",
    "no_draft",
    "rows",
    "over_bucket",
    "runner_bucket",
    "ctx_cap",
    "embeds",
    "shape",
)


@dataclasses.dataclass(frozen=True)
class ReqView:
    """One scheduled request as the classifier sees it.

    `ctx_upper` is the scheduler's count of computed tokens plus the step's
    scheduled ones: at or above the request's real sequence length, since the
    scheduler counts every draft of the previous step as accepted.
    """

    tokens: int
    drafts: int
    in_prompt: bool
    ctx_upper: int


@dataclasses.dataclass(frozen=True)
class Decision:
    bucket: int | None
    reason: str
    detail: str


def classify_step(
    reqs: Sequence[ReqView],
    *,
    num_chunks: int,
    has_encoder: bool,
    buckets: Sequence[int],
    runner_rows: int,
    ctx_cap: int,
    pads_rows: bool,
    rows_per_req: int = ROWS_PER_REQ,
    partial: bool | dict = True,
) -> Decision:
    """The bucket a step runs the megakernel at, or why it runs stock.

    A step is admitted only if it is one chunk with no encoder input, every
    request is a verify request (past its prompt, 1 + its drafts scheduled)
    with exactly `rows_per_req` rows, its live rows fit a bucket, they fill
    it unless the op takes partial buckets (`partial`: True, or per bucket
    True or the live request counts it takes), the runner padded it
    to that bucket (or the op pads rows itself), and no request's sequence
    exceeds `ctx_cap`. The checks run in that order and the first that fails
    names the reason.
    """
    if num_chunks != 1:
        return Decision(None, "multi_chunk", f"{num_chunks} chunks")
    if has_encoder:
        return Decision(None, "encoder", "")
    if not reqs:
        return Decision(None, "empty", "no scheduled request")
    n_ver = n_pref = n_nodraft = 0
    odd_rows = 0
    for r in reqs:
        if r.in_prompt or r.tokens != 1 + r.drafts:
            n_pref += 1
        elif r.drafts == 0:
            n_nodraft += 1
        else:
            n_ver += 1
            if r.tokens != rows_per_req:
                odd_rows += 1
    rows = sum(r.tokens for r in reqs)
    detail = (
        f"{len(reqs)} reqs, {rows} rows: {n_ver} verify, {n_pref} prefill, "
        f"{n_nodraft} decode without drafts"
    )
    if n_ver and (n_pref or n_nodraft):
        return Decision(None, "mixed", detail)
    if n_pref:
        return Decision(None, "prefill", detail)
    if n_nodraft:
        return Decision(None, "no_draft", detail)
    if odd_rows:
        return Decision(
            None, "rows", f"{detail}; {odd_rows} not at {rows_per_req} rows"
        )
    fit = [b for b in sorted(buckets) if rows <= b]
    if not fit:
        return Decision(None, "over_bucket", f"{detail}; buckets {sorted(buckets)}")
    bucket = fit[0]
    ok = partial if isinstance(partial, bool) else partial.get(bucket, False)
    if rows != bucket and not (ok is True or (ok and len(reqs) in ok)):
        return Decision(
            None,
            "partial_bucket",
            f"{detail}; {rows} of bucket {bucket}'s rows, its program built "
            "for every request slot live",
        )
    if not pads_rows and runner_rows != bucket:
        return Decision(
            None,
            "runner_bucket",
            f"{detail}; runner pads to {runner_rows}, bucket {bucket}",
        )
    longest = max(r.ctx_upper for r in reqs)
    if longest > ctx_cap:
        return Decision(None, "ctx_cap", f"{detail}; longest {longest} > {ctx_cap}")
    return Decision(bucket, "mk", f"b{bucket}")


# Stock d127 decode step time by row bucket at the canonical case (context
# 83,968, ms, mean of the two windows' medians; glm52 lt050/data/table-d127.md,
# arm f1b-d127-gke).
STOCK_D127_MS = {16: 13.13, 32: 18.49, 64: 23.77, 96: 30.55, 128: 38.99, 160: 44.33}


def step_ms_at(times: dict[int, float], rows: int) -> float | None:
    """The step time at `rows`: the measured one, else the straight line
    between the nearest measured row counts below and above, else None."""
    if rows in times:
        return float(times[rows])
    lo = [r for r in times if r < rows]
    hi = [r for r in times if r > rows]
    if not lo or not hi:
        return None
    a, b = max(lo), min(hi)
    return float(times[a]) + (float(times[b]) - float(times[a])) * (rows - a) / (b - a)


def derived_buckets(
    stock: Sequence[int],
    mk: Sequence[int],
    stock_ms: dict[int, float],
    op_ms: dict[int, float],
) -> tuple[list[int], dict[int, str]]:
    """The megakernel arm's decode bucket list (design 23.5) and why each
    entry at or below the largest megakernel bucket stays or goes.

    Every megakernel bucket is in the list. An entry of stock's list below
    the largest megakernel bucket stays only if stock at that entry is faster
    than the op at the next megakernel bucket above it; a dropped entry's
    steps are padded by the runner to that bucket. An entry whose stock time
    or op time is not known stays. Entries above the largest megakernel
    bucket are left as stock has them.
    """
    mk = sorted({int(r) for r in mk})
    top = mk[-1]
    keep: set[int] = set(mk)
    why: dict[int, str] = {r: "megakernel bucket" for r in mk}
    for e in sorted({int(r) for r in stock}):
        if e in keep:
            continue
        if e > top:
            keep.add(e)
            continue
        m = min(r for r in mk if r > e)
        s, o = step_ms_at(stock_ms, e), op_ms.get(m)
        if s is None or o is None:
            keep.add(e)
            why[e] = f"kept: stock {s} ms, op at b{m} {o} ms (not both known)"
        elif s < o:
            keep.add(e)
            why[e] = f"kept: stock {s:.2f} ms < op at b{m} {o:.2f} ms"
        else:
            why[e] = f"dropped: stock {s:.2f} ms >= op at b{m} {o:.2f} ms"
    return sorted(keep), why


def parse_ms(value: str) -> dict[int, float]:
    """`rows:ms` pairs, comma-separated ("128:28.8,96:22.1")."""
    out: dict[int, float] = {}
    for part in value.split(","):
        if part.strip():
            r, ms = part.split(":")
            out[int(r)] = float(ms)
    return out


@dataclasses.dataclass(frozen=True)
class TableGeometry:
    """What the tables of one rank are laid for."""

    num_pages: int  # the rank's pool pages
    page: int  # tokens a physical page holds (256)
    dcp: int  # DCP group size
    interleave: int  # positions a DCP member owns a turn
    member: int  # this rank's place in its DCP group
    width: int  # virtual pages a request's page table holds
    rows_per_req: int = ROWS_PER_REQ

    @classmethod
    def for_cap(
        cls,
        *,
        ctx_cap: int,
        num_pages: int,
        page: int,
        dcp: int,
        interleave: int,
        member: int,
        rows_per_req: int = ROWS_PER_REQ,
    ) -> TableGeometry:
        """The geometry whose page tables hold a sequence of `ctx_cap` tokens."""
        width = -(-int(ctx_cap) // (page * dcp))
        return cls(num_pages, page, dcp, interleave, member, width, rows_per_req)


def member_operand(g: TableGeometry, device: torch.device) -> torch.Tensor:
    """The rank's DCP member as an int32 [1] device operand of the step graph.

    A member written into the graph as a constant lets the compiler simplify
    the graph differently on different ranks, and the ranks' programs, which
    meet in the embedding's all-reduce, then differ.
    """
    return torch.tensor([g.member], dtype=torch.int32).to(device)


def owned_count(
    n: torch.Tensor, member: int | torch.Tensor, dcp: int, il: int
) -> torch.Tensor:
    """Positions among [0, n) DCP member `member` owns (its share of a
    sequence of n), the engine's chunk interleave."""
    cyc = dcp * il
    return (n // cyc) * il + torch.clamp(n % cyc - member * il, 0, il)


# The step program's tables are a few hundred words: each torch op on them
# lowers to an XLA op of about 0.6 us (an HBM round trip) whatever its size,
# a gather or scatter to an op of its own (past a few thousand words, a
# SparseCore call the TensorCore waits on), and a stack of scalars to a
# concatenate of one operand a scalar (~0.2 us each). The helpers below lay
# short gathers, scatters and prefix sums as compares and sums, which XLA
# fuses with the ops around them, and scalar tables as one vector each.


def take(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """x[idx] of an integer `x` with a short leading axis, for an index of
    any shape (the result idx.shape + x.shape[1:]): one compare of the index
    with each position of that axis and one sum over them. An index outside
    [0, len(x)) reads 0."""
    n, rest = x.shape[0], tuple(x.shape[1:])
    k = torch.arange(n, device=x.device, dtype=idx.dtype)
    hit = idx.unsqueeze(0) == k.reshape((n,) + (1,) * idx.dim())
    hit = hit.reshape(tuple(hit.shape) + (1,) * len(rest))
    xs = x.reshape((n,) + (1,) * idx.dim() + rest)
    return torch.where(hit, xs, torch.zeros_like(xs)).sum(0, dtype=x.dtype)


def cumsum_small(x: torch.Tensor, dim: int = 0) -> torch.Tensor:
    """torch.cumsum(x, dim) of a short integer `x`, as one masked sum over
    the positions at or before each one."""
    n = x.shape[dim]
    i = torch.arange(n, device=x.device, dtype=torch.int32)
    # [n summed, n out]: k <= i
    tri = i[:, None] <= i[None, :]
    xm = x.movedim(dim, -1)[..., :, None]
    out = torch.where(tri, xm, torch.zeros_like(xm)).sum(-2, dtype=x.dtype)
    return out.movedim(-1, dim)


def word_vector(
    n: int, words: Sequence[tuple[int, torch.Tensor]], dev: Any
) -> torch.Tensor:
    """int32 [n]: word i the last value `words` gives it (a 0-d or one-element
    tensor), nought where none does; one select a word over an iota."""
    w = torch.arange(n, device=dev, dtype=torch.int32)
    out = torch.zeros((n,), dtype=torch.int32, device=dev)
    for i, v in words:
        out = torch.where(w == int(i), v.reshape(1).to(torch.int32), out)
    return out


def compact_rows(
    values: torch.Tensor, keep: torch.Tensor, fills: Sequence[int]
) -> torch.Tensor:
    """int32 [m, n]: each row of `values` [m, n] with its kept entries
    (`keep` [n], alike for every row) moved to the front in order and the
    row's fill `fills[r]` after them; one compare of each kept entry's place
    with each slot and one sum over the entries, every row at once."""
    i32 = torch.int32
    m, n = values.shape
    dev = values.device
    k32 = keep.to(i32)
    order = cumsum_small(k32) - 1
    slot = torch.arange(n, device=dev, dtype=i32)
    # [n entries, n slots]
    hit = keep[:, None] & (order[:, None] == slot[None, :])
    v = values.to(i32)[:, :, None]
    got = torch.where(hit[None], v, torch.zeros_like(v)).sum(1, dtype=i32)
    fill = word_vector(
        m,
        [
            (r, torch.full((), int(f), dtype=i32, device=dev))
            for r, f in enumerate(fills)
        ],
        dev,
    )
    return torch.where(slot[None, :] < k32.sum(dtype=i32), got, fill[:, None])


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
    order = cumsum_small(first.to(i32)) - 1
    zero = torch.zeros((n, n), dtype=i32, device=keys.device)
    # A valid key's unit is the order of its first occurrence: the one entry
    # holding the same key that is a first. An invalid entry matches none.
    unit = torch.where(same & first[None, :], order[None, :], zero).sum(1, dtype=i32)
    # Unit u's key: the first whose order is u; 0 past the count.
    hit = first[:, None] & (order[:, None] == idx[None, :])
    units = torch.where(hit, keys.to(i32)[:, None], zero).sum(0, dtype=i32)
    return unit, units, first.to(i32).sum(dtype=i32)


def _compact(values: torch.Tensor, keep: torch.Tensor, fill: int) -> torch.Tensor:
    """The kept entries of `values` moved to the front in order, `fill` after."""
    return compact_rows(values.reshape(1, -1), keep, [fill])[0].to(values.dtype)


TABLE_NAMES = (
    "ptab",
    "ctx",
    "row_pos",
    "row_req",
    "live",
    "nln",
    "nltok",
    "nlrow",
    "nlru",
    "nlrl",
    "nliu",
    "nlil",
    "nlrr",
    "nlir",
    "nlgn",
    "nlgj",
    "nlgr",
    "nlgq",
    "nlgqs",
    "nlgs",
)


def page_table(
    seq: torch.Tensor,
    live_req: torch.Tensor,
    block_tables: torch.Tensor,
    S: int,
    R: int,
    g: TableGeometry,
    member: int | torch.Tensor,
) -> torch.Tensor:
    """int32 [R, width]: each request's physical pages on this member, 0
    past the virtual pages it owns tokens of and for a dead request
    (`fill_tables`' ptab); `seq` [R] the sequence lengths, `live_req` [R]."""
    i32 = torch.int32
    dev = seq.device
    bt = block_tables.to(i32).reshape(S, -1)
    w = min(g.width, bt.shape[1])
    phys = torch.remainder(bt[:R, :w], g.num_pages)
    if w < g.width:
        phys = torch.cat(
            [phys, torch.zeros((R, g.width - w), dtype=i32, device=dev)], dim=1
        )
    owned_pages = -(-owned_count(seq, member, g.dcp, g.interleave) // g.page)
    vp = torch.arange(g.width, device=dev, dtype=i32)
    return torch.where(
        (vp[None, :] < owned_pages[:, None]) & live_req[:, None],
        phys,
        torch.zeros_like(phys),
    )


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
    rpr = g.rows_per_req
    R = rows // rpr
    S = seq_lens.shape[0]
    seq = seq_lens[:R].to(i32)
    qsl = query_start_loc.to(i32)
    qlen = qsl[1 : R + 1] - qsl[:R]
    live_req = qlen > 0
    ctx = torch.where(live_req, seq - qlen, torch.zeros_like(seq))
    total = qsl[S]

    t = torch.arange(T, device=dev, dtype=i32)
    q = t // rpr
    j = t % rpr

    def per_row(x: torch.Tensor) -> torch.Tensor:
        # x[q] of a per-request x: each request's value on its rows.
        if R * rpr == T:
            return x[:, None].expand(R, rpr).reshape(T)
        return take(x, q)

    live_row = (t < total) & per_row(live_req.to(i32)).bool() & (j < per_row(qlen))
    row_pos = torch.where(live_row, per_row(ctx) + j, torch.zeros_like(t))
    row_req = torch.where(live_row, q, torch.full_like(t, -1))

    mem = g.member if member is None else member
    ptab = page_table(seq, live_req, block_tables, S, R, g, mem)
    vp = torch.arange(g.width, device=dev, dtype=i32)

    cyc = g.dcp * g.interleave
    owner = (row_pos % cyc) // g.interleave
    own_idx = (row_pos // cyc) * g.interleave + row_pos % g.interleave
    vpage = torch.clamp(own_idx // g.page, 0, g.width - 1)
    # ptab[q, vpage]: the row's request's pages, then the column by compares.
    if R * rpr == T:
        ptq = ptab[:, None, :].expand(R, rpr, g.width).reshape(T, g.width)
    else:
        ptq = take(ptab.reshape(R, g.width), q)
    page = torch.where(vp[None, :] == vpage[:, None], ptq, torch.zeros_like(ptq)).sum(
        1, dtype=i32
    )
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

    # The own-token patch. A request's owned rows are consecutive in the
    # staged order, so its first one sits at the count of the requests'
    # before it, and a token's place in the group is the count of its
    # request's owned rows before it.
    m4 = mine.to(i32).reshape(R, rpr)
    place = (cumsum_small(m4, 1) - m4).reshape(-1)
    cnt = m4.sum(1, dtype=i32)
    k0 = cumsum_small(cnt) - cnt
    has = cnt > 0
    whole = (cnt == 4) & (k0 % 4 == 0)
    other = has & ~whole
    orank = cumsum_small(other.to(i32)) - 1
    reqs = torch.arange(R, device=dev, dtype=i32)
    k = torch.arange(T, device=dev, dtype=i32)

    # Every table packed by `mine` in one compaction, likewise by `has`.
    nltok, nlrow, nlru, nlrl, nliu, nlil, nlgr = compact_rows(
        torch.stack([t, row, ru, slot % 8, iu, slot % 128, q * 4 + place]).to(i32),
        mine,
        [0, -1, 0, 0, 0, 0, 0],
    ).unbind(0)
    grp = compact_rows(
        torch.stack([reqs, torch.where(whole, k0, T + orank)]).to(i32), has, [0, 0]
    )
    nlgq, nlgqs = torch.cat(
        [grp, torch.zeros((2, T - R), dtype=i32, device=dev)], dim=1
    ).unbind(0)

    # The other groups' slots: word orank[r] x 4 + b of each other group r is
    # its token b's staged row (k0[r] + b, -1 past its tokens), -1 elsewhere.
    b4 = torch.arange(4, device=dev, dtype=i32)
    gs_val = torch.where(
        b4[None, :] < cnt[:, None], k0[:, None] + b4[None, :], torch.full_like(m4, -1)
    ).reshape(-1)
    gs_dst = torch.where(
        other[:, None], orank[:, None] * 4 + b4[None, :], torch.full_like(m4, 4 * T)
    ).reshape(-1)
    wd = torch.arange(4 * T, device=dev, dtype=i32)
    gs_hit = gs_dst[:, None] == wd[None, :]
    nlgs = torch.where(
        gs_hit.any(0),
        torch.where(gs_hit, gs_val[:, None], torch.zeros_like(gs_val)[:, None]).sum(
            0, dtype=i32
        ),
        torch.full_like(wd, -1),
    )
    nlgn = word_vector(
        3,
        [(0, has.to(i32).sum(dtype=i32)), (1, n), (2, other.to(i32).sum(dtype=i32))],
        dev,
    )
    nln = word_vector(8, [(0, n), (1, n_rr), (2, n_ir)], dev)
    live = word_vector(
        8,
        [
            (0, live_row.to(i32).sum(dtype=i32)),
            (1, live_req.to(i32).sum(dtype=i32)),
            # (factory ops: torch_tpu's graph lowering takes a constant lifted
            # into the graph as int64 whatever its dtype)
            (
                2,
                torch.full((), g.member, dtype=i32, device=dev)
                if member is None
                else member.reshape(()).to(i32),
            ),
            (3, torch.full((), g.dcp, dtype=i32, device=dev)),
        ],
        dev,
    )
    return {
        "ptab": ptab,
        "ctx": ctx,
        "row_pos": row_pos,
        "row_req": row_req,
        "live": live,
        "nln": nln,
        "nltok": nltok,
        "nlrow": nlrow,
        "nlru": nlru,
        "nlrl": nlrl,
        "nliu": nliu,
        "nlil": nlil,
        "nlrr": rr,
        "nlir": ir,
        "nlgn": nlgn,
        "nlgj": torch.where(k < n, k, torch.zeros_like(k)),
        "nlgr": nlgr,
        "nlgq": nlgq,
        "nlgqs": nlgqs,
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
    seq_id = (qsl[1:, None] <= tok[None, :]).to(i32).sum(dim=0, dtype=i32)
    valid = tok < qsl[-1]
    seq_id = torch.clamp(seq_id, max=S - 1)
    q0 = take(qsl, seq_id)
    q_len = take(qsl, seq_id + 1) - q0
    pos = take(seq_lens.to(i32), seq_id) - q_len + (tok - q0)
    vsize = g.page * g.dcp
    cycle = g.dcp * g.interleave
    offset = pos % vsize
    owner = (offset % cycle) // g.interleave
    slot = (offset // cycle) * g.interleave + offset % g.interleave
    local = torch.remainder(block_tables.to(i32), g.num_pages).reshape(S, -1)
    W = local.shape[1]
    vpage = torch.clamp(pos // vsize, 0, W - 1)
    # local[seq_id, vpage]: the row's sequence's pages, then the column.
    lrow = take(local, seq_id)
    col = torch.arange(W, device=seq_lens.device, dtype=i32)
    page = torch.where(
        col[None, :] == vpage[:, None], lrow, torch.zeros_like(lrow)
    ).sum(1, dtype=i32)
    # (the null block's rows write nothing, as `fill_tables` lays the page write)
    ok = (
        valid
        & (owner == (g.member if member is None else member))
        & (page != NULL_PAGE)
    )
    return torch.where(ok, page * g.page + slot, torch.full_like(page, -1))


def dummy_write_pages(
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    block_tables: torch.Tensor,
    rows: int,
    g: TableGeometry,
) -> list[int]:
    """Pages of this member a step must leave alone outside its own rows:
    page 0 (the dummy run's page) and, for every request slot of the bucket
    with no rows this step, the pages its block table row names for the
    positions around its stale sequence length that this member owns (where
    a write that took the slot for a live request would land). Host values:
    the read-back reads them before and after the step."""
    R = rows // g.rows_per_req
    seq = seq_lens.cpu().to(torch.int64).tolist()
    qsl = query_start_loc.cpu().to(torch.int64).tolist()
    S = len(seq)
    bt = block_tables.cpu().to(torch.int64).reshape(S, -1)
    cyc = g.dcp * g.interleave
    pages = {0}
    for q in range(min(R, S)):
        if qsl[q + 1] - qsl[q] > 0:
            continue
        n = int(seq[q])
        for p in range(max(0, n - g.rows_per_req), n + g.rows_per_req):
            if (p % cyc) // g.interleave != g.member:
                continue
            vp = ((p // cyc) * g.interleave + p % g.interleave) // g.page
            if vp < bt.shape[1]:
                pages.add(int(bt[q, vp]) % g.num_pages)
    return sorted(pages)


def assert_off_null_page(block_ids, what: str) -> None:
    """Refuses a write into the pools' zero page: `block_ids` (host ints) a
    writer of `what` aims at must not name block NULL_PAGE."""
    ids = [int(b) for b in block_ids]
    if NULL_PAGE in ids:
        raise AssertionError(
            f"{what} writes block {NULL_PAGE}, the null block the pools keep "
            f"zero (at {ids.index(NULL_PAGE)} of {len(ids)} blocks)"
        )


def null_block_id() -> int:
    """The block id vLLM's allocator keeps as its null block: a two-block
    BlockPool's `null_block` (vllm/v1/core/block_pool.py:188-191)."""
    from vllm.v1.core.block_pool import BlockPool

    return int(BlockPool(2, False, 1).null_block.block_id)


def null_page_words(layer_pools) -> list[tuple[int, str, int]]:
    """(layer, pool, non-zero elements) of block NULL_PAGE of every pool of
    `layer_pools` (`LayerPools`' nope, rope and index) that holds any. Each
    pool's page is counted on the device over the page's own elements, and
    one host read takes every count."""
    keys, counts = [], []
    for lp in layer_pools:
        for what, t in lp.pools.items():
            p = t[NULL_PAGE]
            if p.is_floating_point():
                # (one-byte floats have no device compare; float32 holds them)
                p = p.float()
            keys.append((int(lp.layer), what))
            counts.append((p != 0).sum().to(torch.int64).reshape(1))
    if not counts:
        return []
    got = torch.cat(counts).cpu().tolist()
    return [(li, what, int(n)) for (li, what), n in zip(keys, got) if n]


def null_page_refusal(layer_pools) -> str | None:
    """Why the engine may not serve with these pools (the allocator's null block
    is not block NULL_PAGE, or block NULL_PAGE of a pool holds a non-zero
    element), or None."""
    nb = null_block_id()
    if nb != NULL_PAGE:
        return f"the allocator's null block is block {nb}, not {NULL_PAGE}"
    bad = null_page_words(layer_pools)
    if bad:
        li, what, n = bad[0]
        return (
            f"block {NULL_PAGE} of layer {li}'s {what} pool holds {n} non-zero "
            f"elements ({len(bad)} pools)"
        )
    return None


@dataclasses.dataclass(frozen=True)
class PageForm:
    """A pool's page shape and dtype, which a null-page kernel is built for."""

    page_shape: tuple[int, ...]
    dtype: str

    @classmethod
    def of(cls, pool: torch.Tensor) -> PageForm:
        return cls(
            page_shape=tuple(int(d) for d in pool.shape[1:]),
            dtype=str(pool.dtype).replace("torch.", ""),
        )


def null_page_jax(pool, zero, *, interpret: bool = False):
    """`pool` with block NULL_PAGE replaced by `zero` (one page `[1, *page]`),
    `pool` aliased to the result: one DMA writes the page and no other byte
    of the pool moves."""
    import jax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    def body(zero_ref, pool_in_ref, pool_out_ref):
        del pool_in_ref

        def copy(sem):
            dma = pltpu.make_async_copy(
                zero_ref, pool_out_ref.at[pl.ds(NULL_PAGE, 1)], sem
            )
            dma.start()
            dma.wait()

        pl.run_scoped(copy, pltpu.SemaphoreType.DMA)

    return pl.pallas_call(
        body,
        out_shape=jax.ShapeDtypeStruct(pool.shape, pool.dtype),
        grid=(1,),
        in_specs=[
            pl.BlockSpec(memory_space=pl.ANY),
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        input_output_aliases={1: 0},
        interpret=pltpu.InterpretParams() if interpret else False,
        name="mk_null_page",
    )(zero, pool)


@functools.cache
def _null_page_op(form: PageForm, interpret: bool):
    """The op that writes a zero page over one pool's block NULL_PAGE: on the
    device a jax_op that donates the pool (its result is the pool's own
    buffer), on the host the same kernel interpreted."""
    if interpret:
        import jax.numpy as jnp

        def host(pool, zero):
            n = pool.shape[0]
            out = null_page_jax(
                jnp.asarray(pool.reshape(n, -1).view(torch.uint8).numpy()),
                jnp.asarray(zero.reshape(1, -1).view(torch.uint8).numpy()),
                interpret=True,
            )
            return torch.from_numpy(np.array(out)).view(pool.dtype).reshape(pool.shape)

        return host

    import jax
    from torch_tpu._internal import pallas

    def fn(pool, zero):
        return null_page_jax(pool, zero)

    fn.__annotations__ = {"pool": jax.Array, "zero": jax.Array, "return": jax.Array}
    shape = "x".join(map(str, form.page_shape))
    op = pallas.jax_op(
        f"pallas::mk_null_page_{shape}_{form.dtype}", fn, donate_argnums=(0,)
    )

    def fake(pool, zero):
        del zero
        return torch.empty_like(pool)

    op.register_fake(fake)
    return op


@functools.cache
def null_page_program(forms: tuple[PageForm, ...], interpret: bool = False):
    """One program writing a zero page over block NULL_PAGE of pools of these
    forms, called as ``program(pools, zeros)`` with one zero page
    ``[1, *page]`` of each distinct form in first-seen order.

    Each pool is donated to its op and written back whole with ``copy_``
    inside the compiled graph, as the fold program writes the pools
    (glm_dcp_fold._fold_program), so every pool keeps its HBM buffer, the
    one Raiden registered, and the step allocates no pool. A ``copy_`` into
    a page view of a pool would instead make a new buffer of the whole pool
    (torch_tpu's view write-back does not donate the base).
    """
    kinds = tuple(dict.fromkeys(forms))
    run = null_page_run(
        [_null_page_op(f, interpret) for f in kinds],
        tuple(kinds.index(f) for f in forms),
    )
    if interpret:
        return run
    from vllm_torchtpu.compilation.decorators import tpu_compile

    return tpu_compile(run)


def null_page_run(ops: Sequence[Callable], which: Sequence[int]) -> Callable:
    """The body of `null_page_program`: pool i is written back whole from
    ``ops[which[i]](pool, zeros[which[i]])``, and nothing else writes it."""

    def run(pools, zeros):
        for pool, k in zip(pools, which):
            pool.copy_(ops[k](pool, zeros[k]))

    return run


def zero_null_page(layer_pools) -> int:
    """Block NULL_PAGE of every pool of `layer_pools` (nope, rope and index)
    set to zero words in place (the runner's stock warmups write it through
    their zero block tables), by `null_page_program`; the pools zeroed. Pools
    on the host take the same kernel interpreted."""
    pools = [t for lp in layer_pools for t in lp.pools.values()]
    if not pools:
        return 0
    forms = tuple(PageForm.of(t) for t in pools)
    dev = pools[0].device
    # (zero pages made on the host and uploaded: uint32 and float8 have no
    # device fill kernel, as the engine makes its pools)
    zeros = [
        torch.zeros((1, *f.page_shape), dtype=getattr(torch, f.dtype)).to(dev)
        for f in dict.fromkeys(forms)
    ]
    null_page_program(forms, dev.type == "cpu")(pools, zeros)
    return len(pools)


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
    tok = tables["nltok"]
    n = tables["nln"][0:1]
    k = torch.arange(T, device=positions.device, dtype=i32)
    # The page write's row of each step row: nlrow[k] at row nltok[k] for the
    # n written tokens, -1 at the rows none writes.
    hit = (k[:, None] < n) & (tok[:, None] == k[None, :])
    nlrow = tables["nlrow"][:, None]
    mine_rows = torch.where(
        hit.any(0),
        torch.where(hit, nlrow, torch.zeros_like(nlrow)).sum(0, dtype=i32),
        torch.full_like(k, -1),
    )
    row_bad = (mine_rows != engine_rows[:T]).to(i32).sum(dtype=i32)
    any_bad = ((pos_bad + row_bad) > 0).to(i32)
    one = torch.ones((), dtype=i32, device=positions.device)
    return word_vector(
        8,
        [
            (0, one),
            (1, live.to(i32).sum(dtype=i32)),
            (2, pos_bad),
            (3, row_bad),
            (4, any_bad),
        ],
        positions.device,
    )


# ---------------------------------------------------------------- share order

# The cut step splits its index's requests over the ranks that hold the same
# keys. Under "scan_tiles" share p takes the live requests p x ireq onward,
# ireq at most; under "group_extent" share p takes the slots bounds[p] ..
# bounds[p + 1] - 1 of the live prefix, the bounds a run-time operand
# (mk_program.fill). The rules are serving-roofline's
# bottomup/compose/share_order.py, kept byte for byte as share_order.py
# beside this file (tests/runner/test_mk_share_deal.py pins its sha256 and
# CutOp.bind compares it with the program root's under "group_extent").


@dataclasses.dataclass(frozen=True)
class ShareScan:
    """How a bucket's step program splits its index's requests over the
    share ranks, and what each request's index scan streams."""

    ireq: int  # requests a share takes
    kg: int  # owned keys a scan tile
    own_scan: bool  # the scan streams cached positions (index written at the cuts)
    T: int  # rows a request
    world: int  # DCP group size
    il: int  # positions a DCP member owns a turn
    rule: str = SO.RULE  # the deal's rule (share_order.RULES)
    shares: int = 0  # share ranks under "group_extent" (the bounds' words less 1)

    def keys(self, seqs: Sequence[int]) -> list[int]:
        """Each request's scanned positions from its sequence length (the
        step's rows included): the cached length under own_scan, else the
        sequence (share_order.scan_tiles' keys)."""
        off = self.T if self.own_scan else 0
        return [int(s) - off for s in seqs]

    def tiles(self, seqs: Sequence[int]) -> tuple[int, ...]:
        """Each request's scan tiles from its sequence length (the step's
        rows included), as mk_program.fill lists them on DCP member 0."""
        return tuple(
            scan_tiles(k, self.kg, self.world, self.il) for k in self.keys(seqs)
        )

    def deal(self, seqs: Sequence[int]) -> tuple[list[int], list[int]]:
        """The "group_extent" deal of the live requests (sequence lengths
        `seqs` in batch order) over the shares: (order, bounds), `order[k]`
        the batch index at slot k, share p holding slots bounds[p] ..
        bounds[p + 1] - 1 (share_order.deal; share_deal_fast.share_deal, the
        same deal compiled, once warmed)."""
        if self.rule != SO.RULE_GROUPS:
            return SO.deal(
                self.rule,
                self.keys(seqs),
                kg=self.kg,
                world=self.world,
                il=self.il,
                ireq=self.ireq,
                shares=self.shares,
            )
        return SDF.deal_keys(
            self.keys(seqs), self.world, self.il, self.ireq, self.shares
        )

    def prefix_bounds(self, live: int) -> list[int]:
        """The bounds of `live` requests in the live-prefix shares (share p
        from slot p x ireq), the deal of a step left in batch order."""
        return share_bounds(share_caps(live, self.ireq), self.shares)

    def prefix_deal(self, live: int) -> tuple[list[int], list[int]]:
        """The (order, bounds) of `live` requests left in batch order: slot k
        takes batch request k, in the live-prefix shares. The order carries
        the live count the bounds end at (`order_operand`)."""
        return list(range(live)), self.prefix_bounds(live)


def share_scan(spec: dict) -> ShareScan | None:
    """The index split of a step program (`spec`: mk_serve's fill_spec) where
    it splits a step's requests over the ranks holding the same keys (a DSA
    kind with its picks gather and fewer requests a share than the step's),
    else None. One order serves every such kind, so they take the same
    requests a share and count their tiles alike. The rule is the spec's
    "share_rule" (written only under "group_extent"), and its share ranks
    those of S1b's run-time shares where the spec lays them, else the fewest
    shares of ireq that hold the step's requests."""
    got = {
        (int(d["ireq"]), int(d["kg"]), bool(d.get("own_scan")))
        for d in (spec.get("dsa") or {}).values()
        if d.get("picks") and int(d["ireq"]) < int(spec["reqs"])
    }
    if len(got) > 1:
        raise ValueError(
            f"index kinds split requests as (ireq, kg, own_scan) {sorted(got)}"
        )
    rule = spec.get("share_rule", SO.RULE)
    if rule not in SO.RULES:
        raise ValueError(f"share rule {rule!r}: one of {list(SO.RULES)}")
    if not got:
        if rule != SO.RULE:
            raise ValueError(
                f"share rule {rule!r} where no index kind splits its requests"
            )
        return None
    ireq, kg, own_scan = got.pop()
    shares = 0
    if rule != SO.RULE:
        s1b = {
            int(d["shares"]) for d in (spec.get("s1b") or {}).values() if "shares" in d
        }
        if len(s1b) > 1:
            raise ValueError(f"S1b kinds lay {sorted(s1b)} run-time shares")
        shares = s1b.pop() if s1b else -(-int(spec["reqs"]) // ireq)
        if shares * ireq < int(spec["reqs"]):
            raise ValueError(
                f"{shares} shares of {ireq} requests hold fewer than the step's "
                f"{spec['reqs']}"
            )
    return ShareScan(
        ireq,
        kg,
        own_scan,
        int(spec["T"]),
        int(spec["world"]),
        int(spec["il"]),
        rule,
        shares,
    )


def order_operand(
    order: Sequence[int], reqs: int, bounds: Sequence[int] | None = None
) -> np.ndarray:
    """The step's order operand, int32 [2 x reqs] (+ shares + 1): the batch
    request at each slot (`order` for the live ones, the rest in place), then
    each batch request's slot, then under "group_extent" the deal's `bounds`
    (each share's first slot and the live count)."""
    src = [int(q) for q in order] + list(range(len(order), int(reqs)))
    if sorted(src) != list(range(int(reqs))):
        raise ValueError(f"order {list(order)}: not a permutation of the live requests")
    back = [0] * len(src)
    for k, q in enumerate(src):
        back[q] = k
    if bounds is None:
        return np.asarray(src + back, np.int32)
    b = [int(x) for x in bounds]
    if b[0] != 0 or b[-1] != len(order) or any(x > y for x, y in zip(b, b[1:])):
        raise ValueError(f"bounds {b}: not the shares of {len(order)} live requests")
    return np.asarray(src + back + b, np.int32)


def order_rows(
    order: Sequence[int], rows: int, rows_per_req: int = ROWS_PER_REQ
) -> tuple[np.ndarray, np.ndarray]:
    """Host maps of a step's rows under its share order: the batch row each
    slot row takes, and the slot row of each batch row (int64 [rows] each)."""
    op = order_operand(order, rows // rows_per_req).astype(np.int64)
    R = rows // rows_per_req
    t = np.arange(rows)
    j = t % rows_per_req
    return op[:R][t // rows_per_req] * rows_per_req + j, op[R:][
        t // rows_per_req
    ] * rows_per_req + j


def slot_rows(slots: torch.Tensor, rows: int, rows_per_req: int = ROWS_PER_REQ):
    """Each row's counterpart under a request map: row q x rows_per_req + j to
    row slots[q] x rows_per_req + j."""
    t = torch.arange(rows, device=slots.device, dtype=torch.int32)
    return slots.to(torch.int32)[t // rows_per_req] * rows_per_req + t % rows_per_req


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
    t = torch.arange(rows, device=dev, dtype=i32)
    if rows == R * rows_per_req:
        row_src = src[:, None].expand(R, rows_per_req).reshape(rows) * rows_per_req
        row_src = row_src + t % rows_per_req
    else:
        row_src = take(src, t // rows_per_req) * rows_per_req + t % rows_per_req
    if S > R:
        req = torch.cat([src, torch.arange(R, S, device=dev, dtype=i32)])
    else:
        req = src[:S]
    qsl = query_start_loc
    qlen_p = take((qsl[1 : S + 1] - qsl[:S]).to(i32), req)
    # Each start is the first one plus the lengths of the slots before it.
    k = torch.arange(S, device=dev, dtype=i32)
    i = torch.arange(S + 1, device=dev, dtype=i32)
    zl = torch.zeros_like(qlen_p)[:, None]
    before = torch.where(k[:, None] < i[None, :], qlen_p[:, None], zl).sum(0, dtype=i32)
    qsl_p = qsl[:1] + before.to(qsl.dtype)
    if qsl.shape[0] > S + 1:
        qsl_p = torch.cat([qsl_p, qsl[S + 1 :]])
    W = block_tables.numel() // S
    bt = take(block_tables.to(i32).reshape(S, W), req).to(block_tables.dtype)

    def rows_of(x: torch.Tensor) -> torch.Tensor:
        return take(x.to(i32), row_src).to(x.dtype)

    return (
        rows_of(input_ids),
        rows_of(positions),
        take(seq_lens.to(i32), req).to(seq_lens.dtype),
        qsl_p,
        bt.reshape(block_tables.shape),
    )


def restore_rows(
    out: torch.Tensor, order: torch.Tensor, rows: int, rows_per_req: int = ROWS_PER_REQ
) -> torch.Tensor:
    """The op's output rows (slot order) back in batch order."""
    R = rows // rows_per_req
    return out[slot_rows(order[R : 2 * R], rows, rows_per_req)]


# ---------------------------------------------------------------- union flags

# The cut step's output of the union's counts rows (serving-roofline
# bottomup/compose/sampler.py UNION_FLAGS): int32 [rows, 8] a rank, a row each
# MLA lane call's S1b records block of a kind, in call order, its words
# mla_core.S_NREQ, S_NTILES and S_FLAG.
UNION_FLAGS = "mla_union_flags"
FLAG_NREQ, FLAG_TILES, FLAG_RAISED = 0, 1, 2
FLAG_WORDS = 8
# Rows of the gathered read's tile (mla_core MLACfg.tile).
UNION_TILE = 256
# Raised rows a stop message names; the rest are counted.
UNION_NAMED = 8


def export_fit_refusal(
    *,
    export_cap: int,
    export_pages: int | None,
    max_model_len: int,
    engine_pages: int,
    adapter_cap: int,
) -> str | None:
    """Why a cut step's export does not fit the engine that binds it, or None
    (ruling 124.3). The export's context cap is at least the engine's
    max_model_len, so no sequence the engine holds is past what its tables
    lay; its pool page count is the engine's; and the adapter admits by the
    export's cap (TPU_MK_ENGINE_CTX_CAP), which sizes the page tables it
    fills."""
    why = []
    if export_cap < max_model_len:
        why.append(
            f"the export's context cap {export_cap} is under the engine's "
            f"max_model_len {max_model_len}"
        )
    if export_pages is None:
        why.append("the export lays no fixed pool page count (mla_pool_pages)")
    elif export_pages != engine_pages:
        why.append(
            f"the export lays {export_pages} pool pages a rank, the engine has "
            f"{engine_pages}"
        )
    if adapter_cap != export_cap:
        why.append(
            f"TPU_MK_ENGINE_CTX_CAP {adapter_cap} is not the export's context "
            f"cap {export_cap}"
        )
    return "; ".join(why) or None


def union_tiles_bound(
    req_cap: int, T: int, topk: int, context: int, members: int, tile: int = UNION_TILE
) -> int:
    """The gathered read's tile cap a member at the bound (ruling 120.1): every
    one of the bucket's `req_cap` requests at its rows' picks (T x topk, at most
    `context` positions) split evenly over the DCP members, in tiles, and one
    tile more. 32 x 9 = 288 at 128 rows, 16 x 9 = 144 at 64 (T 4, top-k 2048,
    4 members)."""
    return int(req_cap) * (
        -(-min(int(T) * int(topk), int(context)) // (int(members) * tile)) + 1
    )


# The gathered read's slots at the head of a request's first tile for the step's
# own positions (serving-roofline mla_core.OWN_GROUP).
UNION_OWN_GROUP = 4


def union_tiles_exact(
    req_cap: int, T: int, topk: int, context: int, members: int, tile: int = UNION_TILE
) -> int:
    """The gathered read's tile cap at its exact worst case (serving-roofline
    mla_core.gathered_bound, plan gather_bound true): every one of the bucket's
    `req_cap` requests at its own group and its rows' picks (T x topk, at most
    the member's share of `context` positions), all on one member, in tiles.
    No placement of the picks over the members skips a request. 4 x 33 = 132
    at 16 rows (T 4, top-k 2048, 8 members, a 1M context)."""
    owned = -(-int(context) // int(members))
    return int(req_cap) * max(
        1, -(-(UNION_OWN_GROUP + min(int(T) * int(topk), owned)) // tile)
    )


def union_kind(records: str) -> str:
    """The MLA kind of a records block's write name ("mla_<kind>_rec",
    serving-roofline decode_mla.names)."""
    if not (records.startswith("mla_") and records.endswith("_rec")):
        raise ValueError(f"union flags row {records!r}: not an MLA records block")
    return records[len("mla_") : -len("_rec")]


class StepFlagRaised(RuntimeError):
    """A flag the cut step raised: its output is not the model's for some
    requests."""


class UnionOverflow(StepFlagRaised):
    """A union skipped requests on a step."""


class OwnFlagRaised(StepFlagRaised):
    """The own-token patch wrote none of some request's own group."""


class IndexGuardRaised(StepFlagRaised):
    """A DSA index found a request whose visible extent is past its tiles'
    bound: the step's tables are short for it."""


class CoreFlagRaised(StepFlagRaised):
    """An MLA core's overflow flag: its records counted more live tiles than
    the core's cap (or carried the union's flag), so the core read none past
    the cap."""


class RowQuarantined(StepFlagRaised):
    """The row quarantine zeroed a request's non-finite rows on a step (at a
    layer's norm in the kernel, or at layer 0's entry): the step's output is
    not delivered."""


class RowQuarantineDefect(StepFlagRaised):
    """A quarantine bit on no live row of the step: a bit past the rank's
    rows, or on a row at or past the step's live rows."""


class NonFiniteExit(StepFlagRaised):
    """A live row of the step's exit (the hidden states the sampler reads)
    holds a NaN or an infinity."""


def _union_message(bad: list[str], where: str) -> str:
    more = len(bad) - UNION_NAMED
    return (
        f"decode megakernel: the gathered read's union skipped requests on a "
        f"{where}, {len(bad)} rows raised (ruling 120.2): "
        + "; ".join(bad[:UNION_NAMED])
        + (f"; {more} more" if more > 0 else "")
    )


def _guard_message(bad: list[str], where: str) -> str:
    more = len(bad) - UNION_NAMED
    return (
        f"decode megakernel: the DSA index guard found requests past their "
        f"tiles' bound (the step's tables are short for them) on a {where}, "
        f"{len(bad)} rows raised (ruling 279): "
        + "; ".join(bad[:UNION_NAMED])
        + (f"; {more} more" if more > 0 else "")
    )


def _core_message(bad: list[str], where: str) -> str:
    more = len(bad) - UNION_NAMED
    return (
        f"decode megakernel: an MLA core's overflow flag was raised (its "
        f"records' live tiles past the core's cap) on a {where}, {len(bad)} "
        f"kinds raised: "
        + "; ".join(bad[:UNION_NAMED])
        + (f"; {more} more" if more > 0 else "")
    )


def _own_message(bad: list[str], where: str) -> str:
    more = len(bad) - UNION_NAMED
    return (
        f"decode megakernel: the own-token patch found requests with no first "
        f"tile in the step's records and wrote none of their own groups on a "
        f"{where}, {len(bad)} flags raised (design 23.4): "
        + "; ".join(bad[:UNION_NAMED])
        + (f"; {more} more" if more > 0 else "")
    )


class UnionFlags:
    """The union's counts rows of every rank after a step (ruling 120.2).

    `labels` names each of a rank's rows (call, records block), `caps` the
    gathered read's tile cap of each MLA kind, `members` the DCP group's size
    (rank p is member p % members). A row is raised where its flag word is set
    or its live tiles pass the kind's cap (the core's own overflow test,
    mla_core `over`); `check` stops on any raised row. Each check folds the
    step's live tiles into the max by kind and member, kept for the engine's
    life and for a window, from the first check after the last summary,
    that `check` closes once `window_s` has passed, returning its one-line
    summary.
    """

    def __init__(
        self,
        labels: Sequence[tuple[int, str]],
        caps: dict[str, int],
        members: int,
        ranks: int,
        window_s: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.labels = [(int(c), str(w)) for c, w in labels]
        self.row_kinds = [union_kind(w) for _c, w in self.labels]
        missing = sorted({k for k in self.row_kinds if k not in caps})
        if missing:
            raise ValueError(f"union flags rows of kinds with no tile cap: {missing}")
        self.kinds = list(dict.fromkeys(self.row_kinds))
        self.caps = {k: int(caps[k]) for k in self.kinds}
        self.members, self.ranks = int(members), int(ranks)
        self.window_s, self.clock = float(window_s), clock
        self._cap_row = np.array([self.caps[k] for k in self.row_kinds], np.int64)
        self._kind_ix = np.array(
            [self.kinds.index(k) for k in self.row_kinds], np.int64
        )
        self._member = np.arange(self.ranks) % self.members
        # Each kind's rows, for the fold's max by kind (ranks run over the
        # members in order, so a [groups, members] reshape gives the member).
        self._kind_rows = [
            np.nonzero(self._kind_ix == k)[0] for k in range(len(self.kinds))
        ]
        self.steps = 0
        self.max_tiles = np.zeros((len(self.kinds), self.members), np.int64)
        self._win = np.zeros_like(self.max_tiles)
        self._win_steps = 0
        self._win_t0: float | None = None
        # (a step's check runs where its host read lands: the worker's output
        # thread or the next step's own wait)
        self._lock = threading.Lock()

    def _rows(self, flags, ranks: int) -> np.ndarray:
        a = np.asarray(flags)
        n = len(self.labels)
        if a.ndim != 2 or a.shape[0] != ranks * n or a.shape[1] <= FLAG_RAISED:
            raise ValueError(
                f"union flags {list(a.shape)}: not "
                f"[{ranks} x {n}, >= {FLAG_RAISED + 1}]"
            )
        return a.reshape(ranks, n, a.shape[1]).astype(np.int64)

    def faults(self, flags, rank: int | None = None) -> list[str]:
        """Each raised row: its kind, call and records block, rank and member,
        requests, live tiles, the cap and the flag word. `flags` holds every
        rank's rows in rank order, or with `rank` that rank's alone."""
        a = self._rows(flags, self.ranks if rank is None else 1)
        first = 0 if rank is None else int(rank)
        raised = (a[:, :, FLAG_RAISED] != 0) | (
            a[:, :, FLAG_TILES] > self._cap_row[None, :]
        )
        out = []
        for i, j in zip(*np.nonzero(raised)):
            call, rec = self.labels[j]
            p = first + int(i)
            out.append(
                f"kind {self.row_kinds[j]} call {call} ({rec}), rank {p} member "
                f"{p % self.members}: {a[i, j, FLAG_NREQ]} requests, "
                f"{a[i, j, FLAG_TILES]} live tiles, cap {self._cap_row[j]}, "
                f"flag {a[i, j, FLAG_RAISED]}"
            )
        return out

    def raised(self, rows: np.ndarray) -> bool:
        """Whether any of `rows` (every rank's, [ranks, rows, words]) is
        raised, as `faults` has it."""
        return bool(
            (rows[:, :, FLAG_RAISED] != 0).any()
            or (rows[:, :, FLAG_TILES] > self._cap_row[None, :]).any()
        )

    def check(self, flags, where: str = "step") -> str | None:
        """Raises UnionOverflow on any raised row; otherwise folds the step's
        live tiles in and returns the window's summary when it closes."""
        a = self._rows(flags, self.ranks)
        if self.raised(a):
            raise UnionOverflow(_union_message(self.faults(flags), where))
        return self.fold(a[:, :, FLAG_TILES])

    def fold(self, tiles: np.ndarray) -> str | None:
        """Folds a step's live tiles (every rank's, [ranks, rows]) into the
        max by kind and member; returns the window's summary when it
        closes."""
        if self.ranks % self.members == 0:
            m = tiles.reshape(-1, self.members, tiles.shape[1]).max(axis=0)
            got = np.zeros_like(self.max_tiles)
            for k, ix in enumerate(self._kind_rows):
                if ix.size:
                    got[k] = m[:, ix].max(axis=1)
        else:
            got = np.zeros_like(self.max_tiles)
            np.maximum.at(
                got,
                (self._kind_ix[None, :], self._member[:, None]),
                tiles,
            )
        with self._lock:
            self.steps += 1
            np.maximum(self.max_tiles, got, out=self.max_tiles)
            np.maximum(self._win, got, out=self._win)
            self._win_steps += 1
            now = self.clock()
            if self._win_t0 is None:
                self._win_t0 = now
            if now - self._win_t0 < self.window_s:
                return None
            line = self._summary(self._win, self._win_steps, now - self._win_t0)
            self._win[:] = 0
            self._win_steps, self._win_t0 = 0, None
        return line

    def _summary(self, m: np.ndarray, steps: int, seconds: float) -> str:
        margin = np.array([self.caps[k] for k in self.kinds])[:, None] - m
        ki, mi = np.unravel_index(int(np.argmin(margin)), margin.shape)
        by_kind = "; ".join(
            f"{k} {','.join(str(int(x)) for x in m[i])} of {self.caps[k]}"
            for i, k in enumerate(self.kinds)
        )
        return (
            f"union live tiles over {seconds:.0f} s, {steps} steps, max by kind "
            f"and member 0-{self.members - 1}: {by_kind}; least margin "
            f"{int(margin[ki, mi])} ({self.kinds[ki]}, member {mi})"
        )

    def status(self) -> dict:
        with self._lock:
            return {
                "steps": self.steps,
                "caps": dict(self.caps),
                "max_tiles": {
                    k: [int(x) for x in self.max_tiles[i]]
                    for i, k in enumerate(self.kinds)
                },
                "rows": len(self.labels),
            }


# The own-token patch's flag item, the first words of its operand's first row
# (serving-roofline qsa_newkv NewLatent patch_own): raised, the groups missed,
# the first such request, the layer's ordinal in its kind.
OWN_RAISED, OWN_MISSED, OWN_REQ, OWN_ORDINAL = 0, 1, 2, 3
OWN_WORDS = 4


def own_kind(name: str) -> str:
    """The MLA kind of an own-token flag operand ("nl_<kind>_nlgflag")."""
    if name.startswith("nl_") and name.endswith("_nlgflag"):
        return name[len("nl_") : -len("_nlgflag")]
    return name


class OwnFlags:
    """The own-token patch's flags of every rank after a step (design 23.4):
    one row a patching kind's flag operand (`names`), its words OWN_*;
    `layers` the model layer of each of a flag's ordinals
    (CutServe.own_readback "flag_layers"). A row whose raised or missed word
    is set is raised: a layer's page write found a request the host listed
    with no first tile in the step's records and wrote none of its own
    group."""

    def __init__(
        self,
        names: Sequence[str],
        layers: dict[str, list[int]],
        members: int,
        ranks: int,
    ) -> None:
        self.names = [str(n) for n in names]
        self.layers = {n: [int(x) for x in layers.get(n, ())] for n in self.names}
        self.members, self.ranks = int(members), int(ranks)

    def raised(self, rows: np.ndarray) -> bool:
        """Whether any of `rows` (every rank's, [ranks, flags, words]) is
        raised, as `faults` has it."""
        return bool(
            (rows[:, :, OWN_RAISED] != 0).any() or (rows[:, :, OWN_MISSED] != 0).any()
        )

    def faults(
        self, rows, rank: int | None = None, order: Sequence[int] | None = None
    ) -> list[str]:
        """Each raised flag: its kind, layer and ordinal, rank and member, the
        first request and the groups missed. `rows` holds every rank's rows in
        rank order, or with `rank` that rank's alone. The flag names the
        request by its slot in the step's tables; with the step's share order
        (`share_order`: the batch request at each slot) it is named by its
        batch index, its slot beside it."""
        a = np.asarray(rows)
        n, ranks = len(self.names), self.ranks if rank is None else 1
        if a.ndim != 2 or a.shape[0] != ranks * n or a.shape[1] < OWN_WORDS:
            raise ValueError(
                f"own-token flags {list(a.shape)}: not [{ranks} x {n}, >= {OWN_WORDS}]"
            )
        a = a.reshape(ranks, n, a.shape[1]).astype(np.int64)
        first = 0 if rank is None else int(rank)
        raised = (a[:, :, OWN_RAISED] != 0) | (a[:, :, OWN_MISSED] != 0)
        out = []
        for i, j in zip(*np.nonzero(raised)):
            name, p = self.names[j], first + int(i)
            o = int(a[i, j, OWN_ORDINAL])
            ls = self.layers[name]
            li = ls[o] if 0 <= o < len(ls) else None
            k = int(a[i, j, OWN_REQ])
            req = f"request {k}"
            if order is not None and 0 <= k < len(order):
                req = f"request {int(order[k])} (slot {k})"
            out.append(
                f"kind {own_kind(name)} layer {li} (ordinal {o}, {name}), rank {p} "
                f"member {p % self.members}: {req}, "
                f"{a[i, j, OWN_MISSED]} groups missed"
            )
        return out


# The DSA index guard's row (serving-roofline qsa_index GUARD_*, the step's
# "dsai_<kind>_guard" operand, its first row, written by a layer whose share
# held a request past its tiles): the requests past them, the first one's slot
# in the step's tables, its first index row, the layer's ordinal, its visible
# extent and its tiles' bound (owned places on the rank), its context length.
GUARD_WORDS = ("raised", "req", "row", "ordinal", "extent", "bound", "ctx")


def guard_kind(name: str) -> str:
    """The MLA kind of a guard operand ("dsai_<kind>_guard")."""
    if name.startswith("dsai_") and name.endswith("_guard"):
        return name[len("dsai_") : -len("_guard")]
    return name


class GuardFlags:
    """The DSA index guards of every rank after a step (ruling 279): one row
    an indexer kind's guard operand (`names`), its words at `words`
    (CutServe.guard_readback "words", each of GUARD_WORDS); `layers` the
    model layer of each of a guard's ordinals. A row whose raised word is set
    is raised: a layer's share held that many requests whose visible extent
    is past their tiles' bound."""

    def __init__(
        self,
        names: Sequence[str],
        layers: dict[str, list[int]],
        words: dict[str, int],
        members: int,
        ranks: int,
        shares: dict[str, tuple[int, list[int]]] | None = None,
    ) -> None:
        missing = [w for w in GUARD_WORDS if w not in words]
        if missing:
            raise ValueError(f"guard rows name no place for words {missing}")
        # The guards of a kind whose index splits its requests over share
        # ranks: {guard: (ireq, each rank's share)}. Such a guard's request
        # word is the share's request j, step slot bounds[p] + j (p x ireq + j
        # under the live-prefix shares).
        self.shares = {
            str(n): (int(q), [int(x) for x in ps])
            for n, (q, ps) in (shares or {}).items()
        }
        self.names = [str(n) for n in names]
        self.layers = {n: [int(x) for x in layers.get(n, ())] for n in self.names}
        self.words = {w: int(words[w]) for w in GUARD_WORDS}
        # Words the build names beyond GUARD_WORDS are the checks a key adds
        # (the units table, the no-key mark); each is a flag word, so a row
        # with any of them set counts as raised and the hit names it.
        self.checks = {str(w): int(i) for w, i in words.items() if w not in GUARD_WORDS}
        self.n_words = max([*self.words.values(), *self.checks.values()]) + 1
        self.members, self.ranks = int(members), int(ranks)

    def raised(self, rows: np.ndarray) -> bool:
        """Whether any of `rows` (every rank's, [ranks, guards, words]) is
        raised."""
        return bool(self._raised(np.asarray(rows)).any())

    def _raised(self, a: np.ndarray) -> np.ndarray:
        """[ranks, guards] of rows whose raised word or any check word is set."""
        hit = a[:, :, self.words["raised"]] != 0
        for i in self.checks.values():
            hit = hit | (a[:, :, i] != 0)
        return hit

    def hits(
        self,
        rows,
        rank: int | None = None,
        order: Sequence[int] | None = None,
        bounds: Sequence[int] | None = None,
    ) -> list[dict[str, Any]]:
        """Each raised guard row as a record: its kind, guard, layer and
        ordinal, rank and member, the requests past their tiles, the first
        one's slot (its batch index under the step's share order `order`),
        index row, visible extent, bound and context length. `rows` holds
        every rank's rows in rank order, or with `rank` that rank's alone.
        A guard of a split index (`shares`) records its share's request j:
        its slot is the share's first slot (`bounds[p]`, the step's deal, or
        p x ireq where None) plus j, and the record names the share and j."""
        a = np.asarray(rows)
        n, ranks = len(self.names), self.ranks if rank is None else 1
        if a.ndim != 2 or a.shape[0] != ranks * n or a.shape[1] < self.n_words:
            raise ValueError(
                f"guard flags {list(a.shape)}: not [{ranks} x {n}, >= {self.n_words}]"
            )
        a = a.reshape(ranks, n, a.shape[1]).astype(np.int64)
        first = 0 if rank is None else int(rank)
        w = self.words
        out = []
        for i, j in zip(*np.nonzero(self._raised(a))):
            name, p = self.names[j], first + int(i)
            o = int(a[i, j, w["ordinal"]])
            ls = self.layers[name]
            slot = int(a[i, j, w["req"]])
            share = None
            if name in self.shares and slot >= 0:
                ireq, ps = self.shares[name]
                sp = ps[p]
                share = {"share": sp, "share_req": slot}
                slot += int(bounds[sp]) if bounds is not None else sp * ireq
            req = slot
            if order is not None and 0 <= slot < len(order):
                req = int(order[slot])
            out.append(
                {
                    "kind": guard_kind(name),
                    "guard": name,
                    "layer": ls[o] if 0 <= o < len(ls) else None,
                    "ordinal": o,
                    "rank": p,
                    "member": p % self.members,
                    "count": int(a[i, j, w["raised"]]),
                    "request": req,
                    "slot": slot,
                    "row": int(a[i, j, w["row"]]),
                    "extent": int(a[i, j, w["extent"]]),
                    "bound": int(a[i, j, w["bound"]]),
                    "ctx": int(a[i, j, w["ctx"]]),
                    "checks": [c for c, k in self.checks.items() if a[i, j, k] != 0],
                    **(share or {}),
                }
            )
        return out

    def faults(
        self,
        rows,
        rank: int | None = None,
        order: Sequence[int] | None = None,
        bounds: Sequence[int] | None = None,
    ) -> list[str]:
        """Each raised guard row as a line (`hits`)."""
        out = []
        for h in self.hits(rows, rank, order, bounds):
            req = f"request {h['request']}"
            if order is not None:
                req += f" (slot {h['slot']})"
            if "share" in h:
                req += f" (share {h['share']} request {h['share_req']})"
            out.append(
                f"kind {h['kind']} layer {h['layer']} (ordinal {h['ordinal']}, "
                f"{h['guard']}), rank {h['rank']} member {h['member']}: {req}, "
                f"row {h['row']}, extent {h['extent']} past bound {h['bound']} "
                f"(context {h['ctx']}), {h['count']} requests past their tiles"
                + (f"; checks raised: {', '.join(h['checks'])}" if h["checks"] else "")
            )
        return out


# The MLA core's overflow flag (serving-roofline mla_core, the step's
# "mla_<kind>_flag" operand, 8 x 128 int32 a rank): its test is the records'
# live tiles past the cap, or the records' flag set, a bit, not a count. A
# gathered read writes the test into every word at every layer, so after a
# step the flag holds the kind's last layer's test; the union's rows carry
# the same test for every lane call, so no layer goes unread. A span or grid
# read (mla_core.flag_or) writes its row only at a layer whose test is raised,
# word mla_core.FLAG_ORDINAL the layer's ordinal, so the flag holds the OR of
# the kind's layers and names the last raising one.
CORE_RAISED = 0


def core_kind(name: str) -> str:
    """The MLA kind of a core flag operand ("mla_<kind>_flag")."""
    if name.startswith("mla_") and name.endswith("_flag"):
        return name[len("mla_") : -len("_flag")]
    return name


class CoreFlags:
    """The MLA cores' overflow flags of every rank after a step: one row an
    MLA kind's flag operand (`names`, its first row as the operand holds it
    after the call), word CORE_RAISED its bit; `layers` the model layers of
    each kind; `ordinals` the word that holds the raising layer's ordinal for
    each flag whose kind ORs its layers (a span or grid read), none for the
    others. A row whose word CORE_RAISED is set is raised: the kind's core on
    that rank counted more live tiles than its cap and read none past it."""

    def __init__(
        self,
        names: Sequence[str],
        layers: dict[str, list[int]],
        members: int,
        ranks: int,
        ordinals: dict[str, int] | None = None,
    ) -> None:
        self.names = [str(n) for n in names]
        self.layers = {n: [int(x) for x in layers.get(n, ())] for n in self.names}
        self.members, self.ranks = int(members), int(ranks)
        self.ordinals = {
            str(n): int(w) for n, w in (ordinals or {}).items() if n in self.layers
        }

    def raised(self, rows: np.ndarray) -> bool:
        """Whether any of `rows` (every rank's, [ranks, flags, words]) is
        raised."""
        return bool((np.asarray(rows)[:, :, CORE_RAISED] != 0).any())

    def hits(self, rows, rank: int | None = None) -> list[dict[str, Any]]:
        """Each raised kind as a record: its kind, flag operand and layers,
        the ranks that raised it (with their members) and their count, the
        word summed over the ranks. `rows` holds every rank's rows in rank
        order, or with `rank` that rank's alone."""
        a = np.asarray(rows)
        n, ranks = len(self.names), self.ranks if rank is None else 1
        width = max([CORE_RAISED, *self.ordinals.values()]) + 1
        if a.ndim != 2 or a.shape[0] != ranks * n or a.shape[1] < width:
            raise ValueError(
                f"core flags {list(a.shape)}: not [{ranks} x {n}, >= {width}]"
            )
        a = a.reshape(ranks, n, a.shape[1]).astype(np.int64)
        w = a[:, :, CORE_RAISED]
        first = 0 if rank is None else int(rank)
        out = []
        for j, name in enumerate(self.names):
            hit = np.nonzero(w[:, j] != 0)[0]
            if not hit.size:
                continue
            on = [first + int(i) for i in hit]
            h: dict[str, Any] = {
                "kind": core_kind(name),
                "flag": name,
                "layers": list(self.layers[name]),
                "ranks": on,
                "members": [p % self.members for p in on],
                "count": len(on),
                "of": ranks,
                "sum": int(w[:, j].sum()),
            }
            if name in self.ordinals:
                # (the last raising layer of the kind on each raising rank)
                ls = self.layers[name]
                ords = [int(a[i, j, self.ordinals[name]]) for i in hit]
                h["ordinals"] = ords
                h["raised_layers"] = sorted(
                    {ls[o] if 0 <= o < len(ls) else None for o in ords},
                    key=lambda x: -1 if x is None else x,
                )
            out.append(h)
        return out

    def faults(self, rows, rank: int | None = None) -> list[str]:
        """Each raised kind as a line (`hits`)."""
        out = []
        for h in self.hits(rows, rank):
            ranks = ", ".join(
                f"rank {p} member {m}" for p, m in zip(h["ranks"], h["members"])
            )
            where = (
                f"layers {h['raised_layers']} raised (ordinals {h['ordinals']}) "
                f"of layers {h['layers']} ({h['flag']}, its layers' OR)"
                if "ordinals" in h
                else f"layers {h['layers']} ({h['flag']}, the kind's last layer's test)"
            )
            out.append(
                f"kind {h['kind']} {where}, raised on {h['count']} of {h['of']} "
                f"ranks: {ranks}"
            )
        return out


# The per-lane DSA form's counters (serving-roofline qsa_index COUNT_*, the
# step's "<dsam>_lcnt" operand, its first row): "round2", the rows the owners'
# round 1 merges marked over the step's layers, which took the second round
# (design 23.37 P6).
COUNTER_WORDS = ("round2",)


class CounterRows:
    """The per-lane DSA form's counters of every rank after each step (ruling
    316 P6): one row a per-lane kind's counters operand (`names`), its words at
    `words` (CutServe.counter_readback "words", each of COUNTER_WORDS). A count
    raises nothing. Each owner adds its marked rows to the operand layer after
    layer, and nothing on the device clears it, so a read holds every count
    since the last clear: a step's count is its read less the read before it,
    or the whole read where a clear landed between the two.

    The engine calls `clear_due` before each call of the op and zeroes the
    operands when it returns True, `taken` at each step's flag take, both on
    the thread that runs the steps, and `read` at each step's check, on any
    thread, in take order. Totals over the process's steps are kept for the
    hour's record (`status`)."""

    def __init__(self, names: Sequence[str], words: dict[str, int], ranks: int) -> None:
        missing = [w for w in COUNTER_WORDS if w not in words]
        if missing:
            raise ValueError(f"counter rows name no place for words {missing}")
        self.names = [str(n) for n in names]
        self.words = {str(w): int(i) for w, i in words.items()}
        self.n_words = max(self.words.values()) + 1
        self.ranks = int(ranks)
        self._ix = list(self.words.values())
        # Steps taken and read; the takes after which a clear was issued (it
        # lands after that step and before the next); whether the last read
        # asks for one.
        self.takes = 0
        self.reads = 0
        self._cleared: set[int] = set()
        self._want = False
        self.clears = 0
        # The last read's sums over the ranks, [counters, words]; the totals of
        # the steps' counts and the steps with a count.
        self._last = np.zeros((len(self.names), len(self._ix)), np.int64)
        self.total = np.zeros_like(self._last)
        self.steps = 0
        self._lock = threading.Lock()

    def clear_due(self) -> bool:
        """Whether the operands are to be zeroed before the op's next call: a
        read found a count that no clear issued since covers."""
        with self._lock:
            if not self._want:
                return False
            self._want = False
            self._cleared.add(self.takes)
            self.clears += 1
            return True

    def taken(self) -> None:
        """A step's flags taken: the step the next `read` reads."""
        with self._lock:
            self.takes += 1

    def cleared(self) -> None:
        """The operands zeroed outside `clear_due` (the warm-up's clear): the
        next step read starts from nought."""
        with self._lock:
            self._cleared.add(self.takes)
            self._want = False

    def read(
        self, rows, raised: Callable[[], bool]
    ) -> tuple[dict[str, int], dict[str, dict[str, int]], int]:
        """The step's counts from every rank's counters rows (`rows`, [ranks,
        counters, >= n_words]): by word summed over the ranks and counters, by
        counter, and the read's own sum (what the operands hold). Adds them to
        the totals and, where the read is not nought and the step raised
        nothing (`raised`, asked only then), asks for a clear."""
        a = np.asarray(rows)
        if (
            a.ndim != 3
            or a.shape[0] != self.ranks
            or a.shape[1] != len(self.names)
            or a.shape[2] < self.n_words
        ):
            raise ValueError(
                f"counter rows {list(a.shape)}: not [{self.ranks}, "
                f"{len(self.names)}, >= {self.n_words}]"
            )
        now = a[:, :, self._ix].astype(np.int64).sum(axis=0)
        with self._lock:
            self.reads += 1
            s = self.reads
            got = now if (s - 1) in self._cleared else now - self._last
            self._cleared = {t for t in self._cleared if t >= s}
            self._last = now
            self.total += got
            if got.any():
                self.steps += 1
            covered = self._want or any(t >= s for t in self._cleared)
        if now.any() and not covered and not raised():
            with self._lock:
                self._want = True
        sums = {w: int(got[:, k].sum()) for k, w in enumerate(self.words)}
        by = {
            n: {w: int(got[j, k]) for k, w in enumerate(self.words)}
            for j, n in enumerate(self.names)
        }
        return sums, by, int(now.sum())

    def status(self) -> dict:
        with self._lock:
            return {
                "steps_read": self.reads,
                "steps_counted": self.steps,
                "clears": self.clears,
                "totals": {
                    w: int(self.total[:, k].sum()) for k, w in enumerate(self.words)
                },
                "rows": {
                    n: {w: int(self.total[j, k]) for k, w in enumerate(self.words)}
                    for j, n in enumerate(self.names)
                },
            }


# ---------------------------------------------------------------- row quarantine

# The row quarantine's flag row (spec-rowquar r2 part 4, serving-roofline
# operand "row_quar_flag", CutServe.quar_flag_rows): one persistent row a rank
# that each part writes in place by a gated read-modify-write where a norm
# zeroed a live row, copied into the step's flags output after the digest
# rows, and cleared only by clear_own_flags. Word QUAR_MASK holds a bit for
# each of the rank's rows that was zeroed (bit i: the rank's i-th row of the
# bucket, in slot order), word QUAR_LAYER the run position (0 to 77) of the
# layer whose sublayer input the first raise normed (an N1 raise is recorded
# by the previous layer's combine sum as its run layer + 1, an N2 raise by
# the layer's own) and word QUAR_POINT its norm point (QUAR_POINTS: 0 the
# attention input N1, 1 the MoE input N2); a later raise ORs its mask in and
# keeps both. Only live rows raise: the kernel masks the bits by the step
# table "sum_live" (word 0, the step's live rows), which `mk_program.fill`
# lays. Word QUAR_STAMP holds the stamp of the call that last wrote the row,
# sum_live's word 1 (`stamp`); a cleared row holds 0, which no call lays. A
# call whose part raises on a row holding another call's stamp writes the
# mask, layer, point and its own stamp; on its own stamp it ORs the mask in.
# Stage 1's check reads every raised mask bit whatever the stamp; stage 2's
# (`QuarFlags.named` with the step's stamp) counts a row's bits only under the
# step's own stamp.
QUAR_MASK, QUAR_LAYER, QUAR_POINT, QUAR_STAMP = 0, 1, 2, 3
QUAR_WORDS = 3
QUAR_POINTS = ("N1", "N2")
# Stamps run 1 to STAMP_MOD and wrap to 1: positive int32, never 0.
STAMP_MOD = 0x7FFFFFFF


def stamp(n: int) -> int:
    """The stamp of a bucket's n-th call (n from 0)."""
    return n % STAMP_MOD + 1


def stamp_delta(a: int, b: int) -> int:
    """How far stamp `a` is ahead of stamp `b` (negative: behind) on the
    stamps' wrapping circle of STAMP_MOD values, in (-STAMP_MOD / 2,
    STAMP_MOD / 2]."""
    d = (int(a) - int(b)) % STAMP_MOD
    return d - STAMP_MOD if d > STAMP_MOD // 2 else d


# The first layer of a request whose rows layer 0's entry test zeroed.
QUAR_ENTRY = "entry"


def nonfinite_rows(x: torch.Tensor) -> torch.Tensor:
    """Marks each row of `x` whose mean of squares in f32 is not finite (its
    exponent bits all ones), the kernel's row test at a norm (spec-rowquar r2
    part 1): bool [rows]."""
    ms = x.to(torch.float32).square().mean(dim=-1)
    return (ms.view(torch.int32) & 0x7F800000) == 0x7F800000


def entry_quarantine(
    h: torch.Tensor, row_req: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Layer 0's rows under the row quarantine: every row of `h` (the bucket's
    rows in slot order, before the first layer's input norm) that fails
    `nonfinite_rows` zeroed, live or not, and int32 [rows] holding 1 at each
    failing live row (`row_req` >= 0, as fill_tables lays it)."""
    bad = nonfinite_rows(h)
    h = torch.where(bad[:, None], torch.zeros_like(h), h)
    return h, (bad & (row_req >= 0)).to(torch.int32)


def quar_point(point: int) -> str:
    return QUAR_POINTS[point] if 0 <= point < len(QUAR_POINTS) else f"point {point}"


class QuarFlags:
    """The row quarantine's rows of every rank after a step: one row a
    quarantine operand (`names`), its words QUAR_MASK, QUAR_LAYER and
    QUAR_POINT. Rank r holds the `rows // ranks` consecutive rows of the
    bucket's `rows` from r x (rows // ranks), in slot order, so its bit i is
    that row plus i, and a request's ROWS_PER_REQ rows can fall on two ranks
    (6 a rank at 96 rows)."""

    def __init__(self, names: Sequence[str], rows: int, ranks: int) -> None:
        self.names = [str(n) for n in names]
        self.rows, self.ranks = int(rows), int(ranks)
        if self.rows % self.ranks:
            raise ValueError(
                f"quarantine rows: a {self.rows}-row bucket does not split over "
                f"{self.ranks} ranks"
            )
        self.per_rank = self.rows // self.ranks

    def raised(self, rows) -> bool:
        """Whether any mask word of `rows` ([ranks, names, words]) is set."""
        return bool((np.asarray(rows)[..., QUAR_MASK] != 0).any())

    def _rows(self, rows, ranks: int) -> np.ndarray:
        a = np.asarray(rows)
        n = len(self.names)
        if a.ndim != 2 or a.shape[0] != ranks * n or a.shape[1] < QUAR_WORDS:
            raise ValueError(
                f"quarantine rows {list(a.shape)}: not [{ranks} x {n}, >= {QUAR_WORDS}]"
            )
        return a.reshape(ranks, n, a.shape[1]).astype(np.int64)

    def faults(self, rows, rank: int | None = None) -> list[str]:
        """Each raised row as a line, unmapped: rank, operand, mask, first
        layer and norm point. `rows` holds every rank's rows in rank order,
        or with `rank` that rank's alone."""
        a = self._rows(rows, self.ranks if rank is None else 1)
        first = 0 if rank is None else int(rank)
        out = []
        for i, j in zip(*np.nonzero(a[:, :, QUAR_MASK])):
            mask = int(a[i, j, QUAR_MASK]) & 0xFFFFFFFF
            out.append(
                f"rank {first + int(i)} ({self.names[j]}): mask {mask:#x}, first "
                f"layer {int(a[i, j, QUAR_LAYER])} "
                f"{quar_point(int(a[i, j, QUAR_POINT]))}"
            )
        return out

    def named(
        self,
        rows,
        live_rows: int | None = None,
        order: Sequence[int] | None = None,
        req_ids: dict[int, str] | None = None,
        entry=None,
        stamp: int | None = None,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """The requests the step's quarantine names, and its defects. `rows`
        holds every rank's rows in rank order; `entry` is layer 0's entry
        mask (int32 [rows], entry_quarantine). Each set bit's row maps to its
        slot (row // ROWS_PER_REQ), the slot to its batch index under the
        step's share order `order`, and the batch index to its request id in
        `req_ids`. A bit past the rank's rows, or on a row at or past the
        step's `live_rows`, is a defect. One record a request: its batch index,
        slot, id, rows, ranks and first raise (QUAR_ENTRY for the entry test,
        else the least (layer, norm point) of its ranks' rows).

        With the step's `stamp` a raised row counts only under that stamp: a
        row under a stamp behind it is an earlier call's and is passed over;
        a stamp ahead of it (no later call has run when the step's flags are
        stacked) or a raised mask under stamp 0 (which no call writes) is a
        defect. The entry mask is the step's own output and has no stamp."""
        a = self._rows(rows, self.ranks)
        if stamp is not None and a.shape[2] <= QUAR_STAMP:
            raise ValueError(
                f"quarantine rows of {a.shape[2]} words hold no stamp (word "
                f"{QUAR_STAMP})"
            )
        live = self.rows if live_rows is None else int(live_rows)
        by: dict[int, dict[str, Any]] = {}
        defects: list[str] = []

        def put(row: int, rank: int | None, first: tuple[int, int] | str) -> None:
            where = f"rank {rank}" if rank is not None else "layer 0's entry"
            if row >= live:
                defects.append(
                    f"row {row} ({where}) at or past the step's {live} live rows"
                )
                return
            slot = row // ROWS_PER_REQ
            req = int(order[slot]) if order is not None and slot < len(order) else slot
            rec = by.setdefault(
                req,
                {
                    "request": req,
                    "slot": slot,
                    "id": (req_ids or {}).get(req),
                    "rows": set(),
                    "ranks": set(),
                    "first": None,
                },
            )
            rec["rows"].add(row)
            if rank is not None:
                rec["ranks"].add(rank)
            f = rec["first"]
            if first == QUAR_ENTRY or f == QUAR_ENTRY:
                rec["first"] = QUAR_ENTRY
            elif f is None or first < f:
                rec["first"] = first

        for r, j in zip(*np.nonzero(a[:, :, QUAR_MASK])):
            mask = int(a[r, j, QUAR_MASK]) & 0xFFFFFFFF
            if stamp is not None:
                got = int(a[r, j, QUAR_STAMP])
                ahead = stamp_delta(got, stamp)
                if got == 0 or ahead > 0:
                    defects.append(
                        f"rank {int(r)} ({self.names[j]}): mask {mask:#x} under "
                        + (
                            "stamp 0, which no call writes"
                            if got == 0
                            else f"stamp {got}, ahead of the step's {int(stamp)}"
                        )
                    )
                    continue
                if ahead < 0:
                    continue
            first = (int(a[r, j, QUAR_LAYER]), int(a[r, j, QUAR_POINT]))
            for bit in range(32):
                if not (mask >> bit) & 1:
                    continue
                if bit >= self.per_rank:
                    defects.append(
                        f"rank {int(r)} ({self.names[j]}): bit {bit} past its "
                        f"{self.per_rank} rows"
                    )
                    continue
                put(int(r) * self.per_rank + bit, int(r), first)
        if entry is not None:
            e = np.asarray(entry).reshape(-1)
            if e.shape[0] != self.rows:
                raise ValueError(
                    f"layer 0's entry mask has {e.shape[0]} rows, the bucket "
                    f"{self.rows}"
                )
            for row in np.nonzero(e)[0]:
                put(int(row), None, QUAR_ENTRY)
        out = []
        for req in sorted(by):
            rec = by[req]
            rec["rows"], rec["ranks"] = sorted(rec["rows"]), sorted(rec["ranks"])
            out.append(rec)
        return out, defects

    @staticmethod
    def lines(named: list[dict[str, Any]], ordered: bool) -> list[str]:
        """Each named request as a line (`named`)."""
        out = []
        for h in named:
            req = f"request {h['request']}"
            if h["id"] is not None:
                req += f" ({h['id']})"
            if ordered:
                req += f", slot {h['slot']}"
            first = h["first"]
            at = (
                f"first layer {QUAR_ENTRY}"
                if first == QUAR_ENTRY
                else f"first layer {first[0]} {quar_point(first[1])}"
            )
            out.append(f"{req}: rows {h['rows']} on ranks {h['ranks']}, {at}")
        return out


# The checkpoint's activation bounds (spec-rowquar r2 check I11), asserted at
# bind: a row that is finite after its norm stays finite through the MLP. A
# normed row has rms 1 before its gain, so its L1 norm is at most H x
# max|gain|; an e4m3 weight times its scale is at most 448 x scale, block or
# per-channel scales alike; ACT_SLACK covers the bf16 and e4m3 roundings at
# each stage (the wire's activation quantization raises a dequantized value at
# most 2^-8 above its block's max). Gate and up stay below sqrt(bf16 max) so
# their product is finite.
ACT_F8_MAX = 448.0
ACT_BF16_MAX = float.fromhex("0x1.fep127")
ACT_GU_LIMIT = math.sqrt(ACT_BF16_MAX)
ACT_SLACK = 1.1


def activation_bound(
    norm_max_w: float,
    scale_max: dict[str, float],
    H: int,
    inter: int,
    *,
    w_max: float = ACT_F8_MAX,
    route_max: float = 2.5,
) -> dict[str, float]:
    """Bounds one MLP kind's gate, up, SwiGLU output (`hmid`), down output and
    routed-weighted output. `norm_max_w` is the max |gain| of the norm that
    feeds the MLP; `scale_max` the largest weight scale of "gate", "up" and
    "down" over the kind's experts; `H` the hidden size and `inter` the
    kind's intermediate size; `w_max` the largest weight value before its scale;
    `route_max` the largest routing weight one pick carries."""
    x1 = ACT_SLACK * H * norm_max_w
    gate = x1 * w_max * scale_max["gate"]
    up = x1 * w_max * scale_max["up"]
    hmid = ACT_SLACK * gate * up
    down = ACT_SLACK * inter * hmid * w_max * scale_max["down"]
    return {
        "x_l1": x1,
        "gate": gate,
        "up": up,
        "hmid": hmid,
        "down": down,
        "weighted": ACT_SLACK * route_max * down,
    }


def check_activation_bounds(
    layers: dict[int, dict[str, tuple[float, dict[str, float], int]]],
    H: int,
    *,
    n_pick: int = 8,
    route_max: float = 2.5,
    margin: float = 1.0,
) -> tuple[float, int | None, str | None, str | None]:
    """Asserts every layer's MLP activations stay finite: raises ValueError
    naming the first layer and kind whose bound reaches its limit over
    `margin`, a NaN or inf input included. `layers` maps a layer to
    {kind: (norm_max_w, scale_max, inter)}, kind "dense", "routed" or
    "shared";
    the routed combine (`n_pick` weighted routed outputs plus the shared
    output) is checked a layer. Returns the worst ratio of bound to limit,
    with its layer, kind and quantity."""
    worst: tuple[float, int | None, str | None, str | None] = (0.0, None, None, None)
    limits = (
        ("gate", ACT_GU_LIMIT),
        ("up", ACT_GU_LIMIT),
        ("hmid", ACT_BF16_MAX),
        ("down", ACT_BF16_MAX),
        ("weighted", ACT_BF16_MAX),
    )
    for layer, kinds in layers.items():
        b = {}
        for kind, (nw, sm, inter) in kinds.items():
            b[kind] = activation_bound(
                nw, sm, H, inter, route_max=route_max if kind == "routed" else 1.0
            )
            for q, lim in limits:
                v = b[kind][q]
                if not v < lim / margin:
                    raise ValueError(
                        f"layer {layer} {kind}: {q} bound {v:.4g} reaches "
                        f"{lim:.4g} / {margin:g}; norm max |w| {nw!r}, scale max "
                        f"{sm!r}"
                    )
                if v / lim > worst[0]:
                    worst = (v / lim, layer, kind, q)
        if "routed" in b:
            comb = ACT_SLACK * (
                n_pick * b["routed"]["weighted"]
                + (b["shared"]["down"] if "shared" in b else 0.0)
            )
            if not comb < ACT_BF16_MAX / margin:
                raise ValueError(
                    f"layer {layer}: combine bound {comb:.4g} reaches "
                    f"{ACT_BF16_MAX:.4g} / {margin:g}"
                )
            if comb / ACT_BF16_MAX > worst[0]:
                worst = (comb / ACT_BF16_MAX, layer, "combine", "sum")
    return worst


# The same bound on the attention's query side: a row finite after the input
# norm keeps the query and index query projections finite. Each stage is an
# L1 bound in times the largest |weight| after its scale (an e4m3 weight's is
# ACT_F8_MAX x its largest scale, a bf16 weight's its largest value); a norm
# resets the bound to its width x max|gain|. Every stage's output is bf16 on
# the served paths, so each is held below ACT_BF16_MAX. A rotated rotary value
# is at most ACT_ROPE times its pair's largest (|x cos - y sin| <= |x| + |y|).
ACT_ROPE = 2.0


def query_bound(
    gain: dict[str, float], w: dict[str, float], H: int, q_lora: int, nope: int
) -> dict[str, float]:
    """Bounds one layer's query stages. `gain` holds the max |gain| of the
    input norm ("input") and of the q latent's norm ("q_a"); `w` the largest
    |weight| after its scale of the latent projection ("qkv_a", its q latent,
    kv latent and rotary key columns), q_b ("q_b"), the absorbed W_UK ("uk"),
    and on an indexer layer the index query's wq_b ("wq_b") and the fused
    index key and head weights projection ("wk_weights"). `H` is the hidden
    size, `q_lora` the q latent's width and `nope` a head's non-rotary query
    width. "query" bounds the absorbed query's columns (a nope dot through
    W_UK or a rotated rotary value: the sum of their bounds), "index_q" the
    rotated index query, "index_kw" the index key before its norm and the
    index head weights."""
    x_h = ACT_SLACK * H * gain["input"]
    x_q = ACT_SLACK * q_lora * gain["q_a"]
    q_b = x_q * w["q_b"]
    out = {
        "qkv_a": x_h * w["qkv_a"],
        "q_b": q_b,
        "query": ACT_SLACK * q_b * (nope * w["uk"] + ACT_ROPE),
    }
    if "wq_b" in w:
        out["index_q"] = ACT_SLACK * ACT_ROPE * x_q * w["wq_b"]
        out["index_kw"] = x_h * w["wk_weights"]
    return out


def check_query_bounds(
    layers: dict[int, tuple[dict[str, float], dict[str, float]]],
    H: int,
    q_lora: int,
    nope: int,
    *,
    margin: float = 1.0,
) -> tuple[float, int | None, str | None]:
    """Asserts every layer's query stages stay finite (query_bound): raises
    ValueError naming the first layer and stage whose bound reaches
    ACT_BF16_MAX over `margin`, a NaN or inf input included. `layers` maps a
    layer to its (gain, w). Returns the worst ratio of bound to limit, with
    its layer and stage."""
    worst: tuple[float, int | None, str | None] = (0.0, None, None)
    for layer, (gain, w) in layers.items():
        for q, v in query_bound(gain, w, H, q_lora, nope).items():
            if not v < ACT_BF16_MAX / margin:
                raise ValueError(
                    f"layer {layer} attention: {q} bound {v:.4g} reaches "
                    f"{ACT_BF16_MAX:.4g} / {margin:g}; norm max |w| {gain!r}, "
                    f"weight max {w!r}"
                )
            if v / ACT_BF16_MAX > worst[0]:
                worst = (v / ACT_BF16_MAX, layer, q)
    return worst


def _quar_message(bad: list[str], where: str) -> str:
    more = len(bad) - UNION_NAMED
    return (
        f"decode megakernel: the row quarantine zeroed non-finite rows of "
        f"{len(bad)} requests on a {where} (spec-rowquar): "
        + "; ".join(bad[:UNION_NAMED])
        + (f"; {more} more" if more > 0 else "")
    )


def _quar_defect_message(bad: list[str], where: str) -> str:
    more = len(bad) - UNION_NAMED
    return (
        f"decode megakernel: quarantine bits on no live row on a {where} (a "
        f"kernel defect), {len(bad)} bits: "
        + "; ".join(bad[:UNION_NAMED])
        + (f"; {more} more" if more > 0 else "")
    )


class StepFlags:
    """A step's flag rows of one rank as the engine gathers them, `width`
    words a row: the union's counts rows (`union`), then one row a patching
    kind's own-token flag (`own`), then one row an indexer kind's DSA index
    guard (`guard`), then one row a per-lane kind's counters (`counters`),
    then `digests` rows of the selection digests, then one row a quarantine
    operand (`quar`), then one row an MLA kind's core overflow flag (`core`);
    any may be None or nought. `check` takes every rank's rows in rank order
    and stops on a raised one of the union's, own-token, guard, core or
    quarantine rows; the counters and digests rows raise nothing."""

    def __init__(
        self,
        union: UnionFlags | None,
        own: OwnFlags | None,
        width: int = 8,
        guard: GuardFlags | None = None,
        counters: CounterRows | None = None,
        digests: int = 0,
        core: CoreFlags | None = None,
        quar: QuarFlags | None = None,
    ) -> None:
        self.union, self.own, self.guard = union, own, guard
        self.counters, self.core, self.quar = counters, core, quar
        self.width = int(width)
        self.n_union = len(union.labels) if union is not None else 0
        self.n_own = len(own.names) if own is not None else 0
        self.n_guard = len(guard.names) if guard is not None else 0
        self.n_counter = len(counters.names) if counters is not None else 0
        self.n_digest = int(digests)
        self.n_quar = len(quar.names) if quar is not None else 0
        self.n_core = len(core.names) if core is not None else 0
        # (the quarantine rows' first row: after the digests; the core rows'
        # after the quarantine rows)
        self.quar_at = (
            self.n_union + self.n_own + self.n_guard + self.n_counter + self.n_digest
        )
        self.core_at = self.quar_at + self.n_quar
        self.rows = self.core_at + self.n_core
        for reader in (union, own, guard, core, quar):
            if reader is not None:
                self.ranks = reader.ranks
                break
        else:
            raise ValueError(
                "step flags with neither union, own-token, guard nor core flags"
            )

    def _split(
        self, flags, ranks: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        a = np.asarray(flags)
        if a.ndim != 2 or a.shape[0] != ranks * self.rows:
            raise ValueError(
                f"step flags {list(a.shape)}: not [{ranks} x {self.rows}, {self.width}]"
            )
        a = a.reshape(ranks, self.rows, a.shape[1])
        w, g = a.shape[2], self.n_union + self.n_own
        return (
            a[:, : self.n_union].reshape(-1, w),
            a[:, self.n_union : g].reshape(-1, w),
            a[:, g : g + self.n_guard].reshape(-1, w),
            a[:, self.core_at :].reshape(-1, w),
        )

    def counter_rows(self, flags, ranks: int | None = None) -> np.ndarray:
        """The counters rows, [ranks, counters, words]: every rank's, or with
        `ranks` 1 one rank's alone."""
        r = self.ranks if ranks is None else int(ranks)
        a = np.asarray(flags)
        if a.ndim != 2 or a.shape[0] != r * self.rows:
            raise ValueError(
                f"step flags {list(a.shape)}: not [{r} x {self.rows}, {self.width}]"
            )
        g = self.n_union + self.n_own + self.n_guard
        return a.reshape(r, self.rows, a.shape[1])[:, g : g + self.n_counter]

    def _raised_other(self, a: np.ndarray) -> bool:
        """Whether any of the union's, own-token, guard or core rows of `a`
        (every rank's, [ranks, rows, words]) is raised."""
        n = self.n_union + self.n_own
        u, o = a[:, : self.n_union], a[:, self.n_union : n]
        g = a[:, n : n + self.n_guard]
        return bool(
            (self.union is not None and self.union.raised(u))
            or (self.own is not None and self.own.raised(o))
            or (self.guard is not None and self.guard.raised(g))
            or (self.core is not None and self.core.raised(a[:, self.core_at :]))
        )

    def _raised(self, a: np.ndarray) -> bool:
        """Whether any of the union's, own-token, guard, core or quarantine
        rows of `a` (every rank's, [ranks, rows, words]) is raised."""
        return self._raised_other(a) or bool(
            self.quar is not None
            and self.quar.raised(a[:, self.quar_at : self.core_at])
        )

    def quar_rows(self, flags, ranks: int | None = None) -> np.ndarray:
        """The quarantine rows, [ranks * quarantine rows, words]: every
        rank's, or with `ranks` 1 one rank's alone."""
        r = self.ranks if ranks is None else int(ranks)
        a = np.asarray(flags)
        a = a.reshape(r, self.rows, a.shape[-1])[:, self.quar_at : self.core_at]
        return a.reshape(-1, a.shape[-1])

    def raised(self, flags) -> bool:
        """Whether `check` stops on the step's rows (every rank's): a union,
        own-token, guard, core or quarantine row raised."""
        a = np.asarray(flags)
        return self._raised(a.reshape(self.ranks, self.rows, a.shape[-1]))

    def _faults(
        self,
        flags,
        rank: int | None,
        order: Sequence[int] | None = None,
        bounds: Sequence[int] | None = None,
    ) -> tuple[list[str], list[str], list[str], list[str]]:
        u, o, g, c = self._split(flags, self.ranks if rank is None else 1)
        bad_u = self.union.faults(u, rank) if self.union is not None else []
        bad_o = self.own.faults(o, rank, order) if self.own is not None else []
        bad_g = (
            self.guard.faults(g, rank, order, bounds) if self.guard is not None else []
        )
        bad_c = self.core.faults(c, rank) if self.core is not None else []
        return bad_u, bad_o, bad_g, bad_c

    def faults(
        self, flags, rank: int | None = None, order: Sequence[int] | None = None
    ) -> list[str]:
        """Every raised row of any reader (`UnionFlags.faults`,
        `OwnFlags.faults`, `GuardFlags.faults`, `CoreFlags.faults`,
        `QuarFlags.faults`)."""
        bad_u, bad_o, bad_g, bad_c = self._faults(flags, rank, order)
        bad_q = []
        if self.quar is not None:
            q = self.quar_rows(flags, None if rank is None else 1)
            bad_q = self.quar.faults(q, rank)
        return bad_g + bad_u + bad_c + bad_o + bad_q

    def guard_hits(
        self,
        flags,
        rank: int | None = None,
        order: Sequence[int] | None = None,
        bounds: Sequence[int] | None = None,
    ) -> list[dict[str, Any]]:
        """The raised guard rows as records (`GuardFlags.hits`): every rank's,
        or with `rank` that rank's alone."""
        if self.guard is None:
            return []
        g = self._split(flags, self.ranks if rank is None else 1)[2]
        return self.guard.hits(g, rank, order, bounds)

    def core_hits(self, flags, rank: int | None = None) -> list[dict[str, Any]]:
        """The raised core flags as records (`CoreFlags.hits`): every rank's,
        or with `rank` that rank's alone."""
        if self.core is None:
            return []
        c = self._split(flags, self.ranks if rank is None else 1)[3]
        return self.core.hits(c, rank)

    def check(
        self,
        flags,
        where: str = "step",
        order: Sequence[int] | None = None,
        *,
        live_rows: int | None = None,
        req_ids: dict[int, str] | None = None,
        entry=None,
        stamp: int | None = None,
        quarantined: list[dict[str, Any]] | None = None,
        bounds: Sequence[int] | None = None,
    ) -> str | None:
        """Raises IndexGuardRaised (a guard row raised: the step's tables are
        short for a request), else UnionOverflow (the union's rows raised),
        else CoreFlagRaised (an MLA core's overflow flag raised), else
        OwnFlagRaised (an own-token flag raised), else RowQuarantineDefect (a
        quarantine bit on no live row), else RowQuarantined (the quarantine
        rows, or layer 0's entry mask `entry`, named requests), the message
        naming every raised row of all of them (requests by batch index under
        the step's share order `order`, and by id where `req_ids` holds it;
        `live_rows` the step's live rows); otherwise the union's window
        summary when it closes (UnionFlags.check).

        Stage 2 of the row quarantine passes `quarantined`, a list, with the
        step's `stamp`: the quarantine rows are read under that stamp
        (QuarFlags.named), and requests they or the entry mask name are
        appended to it as QuarFlags.named's records instead of raising
        RowQuarantined. Every other raise is unchanged. `bounds`: the step's
        share deal under "group_extent", by which a split index's guard names
        its slot (GuardFlags.hits)."""
        a = np.asarray(flags)
        if a.ndim != 2 or a.shape[0] != self.ranks * self.rows:
            raise ValueError(
                f"step flags {list(a.shape)}: not [{self.ranks} x {self.rows}, "
                f"{self.width}]"
            )
        a = a.reshape(self.ranks, self.rows, a.shape[1])
        u = a[:, : self.n_union]
        named: list[dict[str, Any]] = []
        defects: list[str] = []
        if self.quar is not None and (
            self.quar.raised(a[:, self.quar_at : self.core_at])
            or (entry is not None and bool(np.any(entry)))
        ):
            named, defects = self.quar.named(
                self.quar_rows(flags), live_rows, order, req_ids, entry, stamp
            )
        if self._raised_other(a) or defects or (named and quarantined is None):
            bad_u, bad_o, bad_g, bad_c = self._faults(flags, None, order, bounds)
            bad_q = QuarFlags.lines(named, order is not None)
            parts = (
                ([_guard_message(bad_g, where)] if bad_g else [])
                + ([_union_message(bad_u, where)] if bad_u else [])
                + ([_core_message(bad_c, where)] if bad_c else [])
                + ([_own_message(bad_o, where)] if bad_o else [])
                + ([_quar_defect_message(defects, where)] if defects else [])
                + ([_quar_message(bad_q, where)] if bad_q else [])
            )
            kind = (
                IndexGuardRaised
                if bad_g
                else UnionOverflow
                if bad_u
                else CoreFlagRaised
                if bad_c
                else OwnFlagRaised
                if bad_o or not (defects or bad_q)
                else RowQuarantineDefect
                if defects
                else RowQuarantined
            )
            raise kind(" | ".join(parts))
        if quarantined is not None:
            quarantined.extend(named)
        if self.union is None:
            return None
        if u.shape[2] <= FLAG_RAISED:
            raise ValueError(
                f"union flags {list(u.shape)}: not [{self.ranks} x "
                f"{self.n_union}, >= {FLAG_RAISED + 1}]"
            )
        return self.union.fold(u[:, :, FLAG_TILES].astype(np.int64))
