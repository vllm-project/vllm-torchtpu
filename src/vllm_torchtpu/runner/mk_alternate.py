# SPDX-License-Identifier: Apache-2.0
"""Two-step alternation check of the decode megakernel against the stock path.

The acceptance canary resets requests between windows, so it never has stock
code read pages a megakernel step wrote. This check does, on the same
sequences: a verify step run by one path (X) followed by the next verify step
run by the other (Y), in both orders. It runs inside the adapter
(`mk_engine.MkEngine.alternate_next`) on device, and in the host tests
(tests/runner/test_mk_alternate.py) against host models of the two paths.

At the first step the probe snapshots the pages the step writes (whole pages,
every layer, every pool, copied to the host), runs X, snapshots, restores the
pages, runs the other path O on the same inputs, snapshots, and puts X's pages
back. At the second step it runs Y on X's pages, then the stock path on the
pages a stock first step would have left (O's or X's, whichever was stock),
and puts Y's pages back. So the arm itself is what serving would have done,
and each comparison differs in one factor.

Gates (never byte equality of anything computed by the serving stack):
- writer: at each step, every record the step writes (latent nope and rope
  bytes, the selecting layers' index records) agrees with the stock path's
  record for the same row within `Tolerance.record` (relative L2 of the
  dequantized values); at the first step it is gated on the accepted rows;
- stray: a megakernel step changes no slot of the pages it touches other than
  its own rows;
- rejected: the first step's rejected slots hold the second step's records
  after the second step (the second step's own rows overwrite them; until then
  they lie past every request's cached length);
- first tokens: the second step's first token of each request (row 0's
  argmax) agrees with the stock reference's, at most `Tolerance.first_flips`
  requests differing.

Snapshots and comparisons run on the host from page copies, so device memory
holds only one pool's pages at a time. The pools' forms (the engine's):
nope u32 [pages, page, 128] and rope u32 [pages, page / 8, 128] are token
major (512 and 64 bytes a token); the index pool u8 [pages, G, 4, page] is
seq-along-lane (a token is a 4 G byte column).
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch

from vllm_torchtpu.runner import mk_tables as MT

POOLS = ("nope", "rope", "index")
# Bytes a token's packed word holds: the SparseCore pools pack byte b of word
# w from band b of the token (kernels/mla/kv_cache_utils.pack_tokens).
WORD_BYTES = 4
INDEX_KEY_BYTES = 128


@dataclasses.dataclass
class LayerPools:
    """One decoder layer's KV tensors: "nope", "rope" and, on a selecting
    layer, "index"."""

    layer: int
    pools: dict[str, torch.Tensor]


@dataclasses.dataclass
class Member:
    """One DCP member's pools and table geometry (one rank on device)."""

    geometry: MT.TableGeometry
    layers: list[LayerPools]


@dataclasses.dataclass(frozen=True)
class Tolerance:
    # Relative L2 of a record's dequantized values against the stock record.
    # One e4m3 ulp is 2^-3 of a value, so records that differ only by the
    # rounding of near-equal inputs stay well under it, and a record of
    # another token or position lands near sqrt(2).
    record: float = 0.25
    # Requests whose second-step first token may differ from the reference.
    first_flips: int = 2


DEFAULT_TOLERANCE = Tolerance()

# ---------------------------------------------------------------- records


def storage(t: torch.Tensor) -> torch.Tensor:
    """A same-width view of `t` that index_select and index_copy_ take on
    every backend (uint32 as int32, one-byte floats as uint8)."""
    if t.dtype == torch.uint32:
        return t.view(torch.int32)
    if t.element_size() == 1 and t.dtype != torch.uint8:
        return t.view(torch.uint8)
    return t


def is_lane_major(shape: Sequence[int], page: int) -> bool:
    """Whether a pool lays a page's tokens along its last axis: the index
    pool's seq-along-lane form [pages, head_dim / 4 + 1, 4, page], not its
    head-along-sublane form [pages, page / 4, 4, width]."""
    return (
        len(shape) == 4
        and int(shape[2]) == WORD_BYTES
        and int(shape[3]) == page
        and int(shape[1]) * WORD_BYTES != page
    )


def token_bytes(pages: np.ndarray, page: int) -> np.ndarray:
    """uint8 [n, page, B]: each slot's record bytes of `n` page copies of one
    pool, in the pool's own byte order."""
    u8 = np.ascontiguousarray(pages).view(np.uint8)
    if is_lane_major(pages.shape, page):
        n, g, w, _ = pages.shape
        return u8.reshape(n, g, w, page).transpose(0, 3, 1, 2).reshape(n, page, g * w)
    return u8.reshape(pages.shape[0], page, -1)


def unpack_words(raw: np.ndarray) -> np.ndarray:
    """A SparseCore pool token's bytes in their own order from its words'
    bytes: token byte b W + w is byte b of word w (W words a token)."""
    n, nb = raw.shape
    w = nb // WORD_BYTES
    return raw.reshape(n, w, WORD_BYTES).transpose(0, 2, 1).reshape(n, nb)


def e4m3(b: np.ndarray) -> np.ndarray:
    """float32 values of e4m3 bytes (NaN codes as 0)."""
    t = torch.from_numpy(np.ascontiguousarray(b, dtype=np.uint8))
    v = t.view(torch.float8_e4m3fn).float().numpy()
    return np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)


def values(kind: str, raw: np.ndarray) -> np.ndarray:
    """Dequantized float64 values [n, d] of records [n, B] of a pool: nope and rope
    e4m3 (their static scale left out), index keys e4m3 times their UE8M0
    scale (byte 128)."""
    if kind == "index":
        key = e4m3(raw[:, :INDEX_KEY_BYTES]).astype(np.float64)
        scale = np.ldexp(1.0, raw[:, INDEX_KEY_BYTES].astype(np.int32) - 127)
        return key * scale[:, None]
    return e4m3(unpack_words(raw)).astype(np.float64)


def rel_l2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per row ||a - b|| / max(||a||, ||b||), 0 where both are zero."""
    num = np.linalg.norm(a - b, axis=-1)
    den = np.maximum(np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1))
    return np.where(den > 0, num / np.maximum(den, 1e-30), 0.0)


# ---------------------------------------------------------------- snapshots


class Snapshot:
    """Host copies of whole pages: per (member, layer, pool) the page ids and
    their contents."""

    def __init__(self, page: int):
        self.page = page
        self.ids: dict[int, np.ndarray] = {}
        self.data: dict[tuple[int, int, str], np.ndarray] = {}

    @classmethod
    def take(cls, members: Sequence[Member], ids: dict[int, np.ndarray]) -> Snapshot:
        page = members[0].geometry.page
        s = cls(page)
        for m, mem in enumerate(members):
            pid = np.asarray(sorted(set(int(x) for x in ids.get(m, ()))), np.int64)
            s.ids[m] = pid
            if not pid.size:
                continue
            for lp in mem.layers:
                for kind, t in lp.pools.items():
                    # int32 page ids on the pool's own dtype, as mk_capture
                    # reads pages; the dtype view is taken on the host copy.
                    idx = torch.from_numpy(pid.astype(np.int32)).to(t.device)
                    got = t.index_select(0, idx).to("cpu").contiguous()
                    s.data[(m, lp.layer, kind)] = storage(got).numpy()
        return s

    def restore(self, members: Sequence[Member]) -> None:
        for m, mem in enumerate(members):
            pid = self.ids.get(m)
            if pid is None or not pid.size:
                continue
            for lp in mem.layers:
                for kind, t in lp.pools.items():
                    got = self.data.get((m, lp.layer, kind))
                    if got is None:
                        continue
                    put_pages(t, pid, got)

    def overlay(self, other: Snapshot) -> Snapshot:
        """This snapshot with `other`'s copy of every page both hold."""
        out = Snapshot(self.page)
        out.ids = dict(self.ids)
        for key, d in self.data.items():
            m = key[0]
            d = d.copy()
            od = other.data.get(key)
            if od is not None:
                pos = {int(p): i for i, p in enumerate(self.ids[m])}
                for j, p in enumerate(other.ids.get(m, ())):
                    i = pos.get(int(p))
                    if i is not None:
                        d[i] = od[j]
            out.data[key] = d
        return out

    def records(
        self, m: int, layer: int, kind: str, rows: np.ndarray
    ) -> np.ndarray | None:
        """uint8 [len(rows), B]: the records at flat pool rows `rows` (each
        page * page + slot, on a page this snapshot holds), or None if it
        holds no such pool."""
        d = self.data.get((m, layer, kind))
        if d is None:
            return None
        tb = token_bytes(d, self.page)
        pos = {int(p): i for i, p in enumerate(self.ids[m])}
        pi = np.asarray([pos[int(r) // self.page] for r in rows], np.int64)
        return tb[pi, np.asarray(rows, np.int64) % self.page]


def put_pages(t: torch.Tensor, pid: np.ndarray, got: np.ndarray) -> None:
    """Writes host page copies `got` back at pages `pid` of pool `t`, in
    place. On a device the pages go through the in-place Pallas slot write
    (kernels/partial_kv_update.pallas_index_copy_): an eager index_put_ there
    allocates two pool-sized buffers a call. The count is padded to a power
    of two of at least 64 with copies of the first page, so the compiled
    write takes one shape a pool."""
    if t.device.type == "cpu":
        idx = torch.from_numpy(pid.astype(np.int64))
        storage(t).index_put_((idx,), torch.from_numpy(got))
        return
    from vllm_torchtpu.kernels.partial_kv_update import pallas_index_copy_

    n = int(pid.size)
    m = max(64, 1 << (n - 1).bit_length())
    ids = np.concatenate([pid, np.full(m - n, pid[0])]).astype(np.int32)
    upd = np.concatenate([got, np.repeat(got[:1], m - n, axis=0)])
    upd_t = torch.from_numpy(np.ascontiguousarray(upd))
    if upd_t.dtype != t.dtype:
        upd_t = upd_t.view(t.dtype)
    pallas_index_copy_(t, torch.from_numpy(ids).to(t.device), upd_t.to(t.device))


def page_ids(rows: np.ndarray, page: int) -> np.ndarray:
    r = np.asarray(rows, np.int64)
    return np.unique(r[r >= 0] // page)


# ---------------------------------------------------------------- the step


@dataclasses.dataclass
class StepView:
    """What the probe reads of a step: per member the flat row each step row
    writes (-1 none), and per request its cached length, rows and key."""

    rows: dict[int, np.ndarray]
    ctx: np.ndarray
    qlen: np.ndarray
    keys: np.ndarray  # a request's first virtual page, -1 dead
    pages: np.ndarray  # a request's page table [R, W]
    vsize: int  # tokens a virtual page holds


def step_view(
    members: Sequence[Member],
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    block_tables: torch.Tensor,
    rows: int,
) -> StepView:
    """The step's writes by the engine's own address rule (the stock writer's,
    mk_tables.engine_write_rows) and its requests, from host copies of the
    attention metadata."""
    seq = seq_lens.detach().to("cpu").to(torch.int32)
    qsl = query_start_loc.detach().to("cpu").to(torch.int32)
    bt = block_tables.detach().to("cpu").to(torch.int32)
    out = {}
    for m, mem in enumerate(members):
        out[m] = (
            MT.engine_write_rows(seq, qsl, bt, rows, mem.geometry)
            .numpy()
            .astype(np.int64)
        )
    rpr = members[0].geometry.rows_per_req
    R = rows // rpr
    S = seq.shape[0]
    q = qsl.numpy().astype(np.int64)
    qlen = (q[1 : R + 1] - q[:R]) if R <= S else np.zeros(R, np.int64)
    s = seq.numpy().astype(np.int64)[:R]
    ctx = np.where(qlen > 0, s - qlen, 0)
    pages = bt.numpy().astype(np.int64).reshape(S, -1)[:R]
    keys = np.where(qlen > 0, pages[:, 0], -1)
    g = members[0].geometry
    return StepView(out, ctx, qlen, keys, pages, g.page * g.dcp)


def match_requests(v1: StepView, v2: StepView, rpr: int) -> list[tuple[int, int, int]]:
    """(q1, q2, committed tokens) for every request of v1 that ran a full
    verify step and is seen again in v2.

    A request is known by the virtual page that holds its last cached token,
    with that page's place in its table. Requests on one shared prefix hold the
    same first pages, so the first page names only one of them; the page under
    a request's last token is its own. A page two requests of v1 hold names
    neither of them.
    """

    def key(view: StepView, q: int, ctx: int) -> tuple[int, int]:
        vp = (ctx - 1) // view.vsize
        return vp, int(view.pages[q, vp])

    first: dict[tuple[int, int], int | None] = {}
    for q1 in range(len(v1.qlen)):
        c1 = int(v1.ctx[q1])
        if v1.keys[q1] < 0 or int(v1.qlen[q1]) != rpr or c1 < 1:
            continue
        k = key(v1, q1, c1)
        first[k] = None if k in first else q1
    out = []
    for q2 in range(len(v2.qlen)):
        if v2.keys[q2] < 0:
            continue
        for acc in range(1, rpr + 1):
            c1 = int(v2.ctx[q2]) - acc
            if c1 < 1:
                break
            q1 = first.get(key(v2, q2, c1))
            if q1 is not None and int(v1.ctx[q1]) == c1:
                out.append((q1, q2, acc))
                break
    return out


def _row_index(view: StepView, rpr: int) -> dict[tuple[int, int], int]:
    """(request, row in request) -> step row, for the live rows."""
    out = {}
    for qi, n in enumerate(view.qlen):
        for j in range(int(n)):
            out[(qi, j)] = qi * rpr + j
    return out


# ---------------------------------------------------------------- gates


def compare_records(
    members: Sequence[Member],
    a: Snapshot,
    b: Snapshot,
    rows: dict[int, np.ndarray],
    select: dict[int, np.ndarray],
    tol: Tolerance,
) -> dict:
    """Records at the selected step rows of `a` against `b`: per pool the
    count, the largest relative L2, the rows over tolerance, the share of
    records with equal bytes."""
    out: dict[str, Any] = {"pools": {}, "over": 0, "records": 0}
    for m, mem in enumerate(members):
        sel = np.asarray(select.get(m, ()), np.int64)
        if not sel.size:
            continue
        r = rows[m][sel]
        keep = r >= 0
        r, sel = r[keep], sel[keep]
        if not r.size:
            continue
        for lp in mem.layers:
            for kind in lp.pools:
                ra = a.records(m, lp.layer, kind, r)
                rb = b.records(m, lp.layer, kind, r)
                if ra is None or rb is None:
                    continue
                e = rel_l2(values(kind, ra), values(kind, rb))
                same = (ra == rb).all(axis=1)
                p = out["pools"].setdefault(
                    kind,
                    {
                        "records": 0,
                        "max_rel": 0.0,
                        "over": 0,
                        "same_bytes": 0,
                        "first_over": None,
                    },
                )
                p["records"] += int(r.size)
                p["max_rel"] = max(p["max_rel"], float(e.max()))
                bad = np.nonzero(~(e <= tol.record))[0]
                p["over"] += int(bad.size)
                p["same_bytes"] += int(same.sum())
                if bad.size and p["first_over"] is None:
                    i = int(bad[0])
                    p["first_over"] = {
                        "member": m,
                        "layer": lp.layer,
                        "step_row": int(sel[i]),
                        "pool_row": int(r[i]),
                        "rel": float(e[i]),
                    }
                out["over"] += int(bad.size)
                out["records"] += int(r.size)
    return out


def stray_writes(
    members: Sequence[Member],
    before: Snapshot,
    after: Snapshot,
    rows: dict[int, np.ndarray],
    limit: int = 8,
) -> dict:
    """Slots of the snapshot's pages that changed between `before` and
    `after` and are none of the step's rows."""
    page = before.page
    out: dict[str, Any] = {"count": 0, "first": []}
    for m, mem in enumerate(members):
        pid = before.ids.get(m)
        if pid is None or not pid.size:
            continue
        own = set(int(x) for x in rows.get(m, ()) if x >= 0)
        for lp in mem.layers:
            for kind in lp.pools:
                d0 = before.data.get((m, lp.layer, kind))
                d1 = after.data.get((m, lp.layer, kind))
                if d0 is None or d1 is None:
                    continue
                diff = (token_bytes(d0, page) != token_bytes(d1, page)).any(axis=2)
                for i, s in zip(*np.nonzero(diff)):
                    flat = int(pid[i]) * page + int(s)
                    if flat in own:
                        continue
                    out["count"] += 1
                    if len(out["first"]) < limit:
                        out["first"].append(
                            {
                                "member": m,
                                "layer": lp.layer,
                                "pool": kind,
                                "pool_row": flat,
                            }
                        )
    return out


def first_tokens(
    a: np.ndarray, b: np.ndarray, reqs: Sequence[int], rpr: int, tol: Tolerance
) -> dict:
    """Each listed request's first token (its row 0's argmax) in `a` against
    `b`: the requests that differ."""
    ta = a.argmax(axis=-1)
    tb = b.argmax(axis=-1)
    flips = [int(q) for q in reqs if ta[q * rpr] != tb[q * rpr]]
    rows = [q * rpr + j for q in reqs for j in range(rpr)]
    return {
        "requests": len(reqs),
        "flips": len(flips),
        "flipped": flips[:8],
        "rows_agree": int(sum(int(ta[r] == tb[r]) for r in rows)),
        "rows": len(rows),
        "pass": len(flips) <= tol.first_flips,
    }


# ---------------------------------------------------------------- the probe


Run = dict[str, Callable[[], torch.Tensor]]


class AlternateProbe:
    """One alternation: the next two admitted steps, `order` = (X, Y), one of
    ("mk", "stock") and ("stock", "mk")."""

    def __init__(
        self,
        members: Sequence[Member],
        order: Sequence[str] = ("mk", "stock"),
        *,
        logits_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        tol: Tolerance = DEFAULT_TOLERANCE,
        sync: Callable[[], None] | None = None,
        hbm_free: Callable[[], int | None] | None = None,
    ) -> None:
        order = tuple(order)
        if sorted(order) != ["mk", "stock"]:
            raise ValueError(f"order {order}: one of (mk, stock) and (stock, mk)")
        self.members = list(members)
        self.order = order
        self.logits_fn = logits_fn or (lambda h: h)
        self.tol = tol
        # `sync` waits for the device's queued work (timings); `hbm_free` is
        # the device's free HBM in bytes.
        self.sync = sync or (lambda: None)
        self.hbm_free = hbm_free or (lambda: None)
        self.costs: dict[str, Any] = {
            "take_s": [],
            "restore_s": [],
            "verify_s": [],
            "snapshot_bytes": [],
            "restores": 0,
            "restore_mismatch_pages": 0,
            "run_s": [],
            "hbm_free": [],
        }
        self.rpr = self.members[0].geometry.rows_per_req
        self.state = "armed"
        self.why = ""
        self.first: dict[str, Any] = {}
        self.report: dict[str, Any] = {}

    @property
    def waiting(self) -> bool:
        return self.state in ("armed", "second")

    def abort(self, why: str) -> None:
        """Ends a probe whose next step will not run through it (every rank
        decides alike, so every rank aborts alike)."""
        if self.waiting:
            self.state, self.why = "aborted", why

    def _logits(self, out: torch.Tensor) -> np.ndarray:
        return self.logits_fn(out).float().to("cpu").numpy()

    def _take(self, ids: dict[int, np.ndarray]) -> Snapshot:
        self.sync()
        t0 = time.monotonic()
        snap = Snapshot.take(self.members, ids)
        self.costs["take_s"].append(round(time.monotonic() - t0, 4))
        self.costs["snapshot_bytes"].append(
            int(sum(d.nbytes for d in snap.data.values()))
        )
        return snap

    def _restore(self, snap: Snapshot) -> None:
        """Puts `snap`'s pages back and reads them again: every page must
        hold exactly the bytes put back."""
        self.sync()
        t0 = time.monotonic()
        snap.restore(self.members)
        self.sync()
        t1 = time.monotonic()
        back = Snapshot.take(self.members, snap.ids)
        bad = 0
        for key, d in snap.data.items():
            got = back.data[key]
            bad += int(
                (got.reshape(got.shape[0], -1) != d.reshape(d.shape[0], -1))
                .any(axis=1)
                .sum()
            )
        c = self.costs
        c["restore_s"].append(round(t1 - t0, 4))
        c["verify_s"].append(round(time.monotonic() - t1, 4))
        c["restores"] += 1
        c["restore_mismatch_pages"] += bad
        c["hbm_free"].append(self.hbm_free())

    def _run(self, run: Run, path: str) -> tuple[torch.Tensor, np.ndarray]:
        """The path's output (copied: a path may return a buffer its next
        call reuses) and its logits."""
        t0 = time.monotonic()
        out = run[path]().clone()
        lg = self._logits(out)
        self.costs["run_s"].append((path, round(time.monotonic() - t0, 4)))
        return out, lg

    def step(
        self,
        run: Run,
        seq_lens: torch.Tensor,
        query_start_loc: torch.Tensor,
        block_tables: torch.Tensor,
        rows: int,
    ) -> torch.Tensor:
        """Runs an admitted step through the probe; returns the arm's output
        (the hidden states serving goes on with)."""
        view = step_view(self.members, seq_lens, query_start_loc, block_tables, rows)
        if self.state == "armed":
            return self._first(run, view)
        if self.state == "second":
            return self._second(run, view)
        raise RuntimeError(f"alternation probe is {self.state}")

    def _ids(self, *views: StepView) -> dict[int, np.ndarray]:
        page = self.members[0].geometry.page
        out = {}
        for m in range(len(self.members)):
            out[m] = np.unique(
                np.concatenate([page_ids(v.rows[m], page) for v in views])
            )
        return out

    def _first(self, run: Run, view: StepView) -> torch.Tensor:
        x = self.order[0]
        o = self.order[1]
        ids = self._ids(view)
        self.costs["hbm_free"].append(self.hbm_free())
        p0 = self._take(ids)
        out_x, lx = self._run(run, x)
        px = self._take(ids)
        self._restore(p0)
        _, lo = self._run(run, o)
        po = self._take(ids)
        self._restore(px)
        self.first = {"view": view, "p0": p0, "px": px, "po": po, "lx": lx, "lo": lo}
        self.state = "second"
        return out_x

    def _second(self, run: Run, view: StepView) -> torch.Tensor:
        f = self.first
        v1: StepView = f["view"]
        ids = self._ids(v1, view)
        p1 = self._take(ids)
        y = self.order[1]
        out_y, ly = self._run(run, y)
        py = self._take(ids)
        # The reference: the stock second step on the pages a stock first
        # step left (O's when X is the megakernel, X's own otherwise).
        stock_first = f["po"] if self.order[0] == "mk" else f["px"]
        self._restore(p1.overlay(stock_first))
        _, lr = self._run(run, "stock")
        pr = self._take(ids)
        self._restore(py)
        self.report = self._gates(view, p1, py, pr, ly, lr)
        self.state = "done"
        self.first = {}
        return out_y

    def _gates(self, v2, p1, py, pr, ly, lr) -> dict:
        f = self.first
        v1: StepView = f["view"]
        rpr, tol, M = self.rpr, self.tol, len(self.members)
        r1 = _row_index(v1, rpr)
        r2 = _row_index(v2, rpr)
        matched, acc_of = [], {}
        for q1, q2, acc in match_requests(v1, v2, rpr):
            matched.append((q1, q2))
            acc_of[q2] = acc
        rejected = {r: 0 for r in range(rpr)}
        for q2, acc in acc_of.items():
            rejected[rpr - acc] += 1
        acc_rows = [r1[(q1, j)] for q1, q2 in matched for j in range(acc_of[q2])]
        rej_rows2 = []
        for q1, q2 in matched:
            acc = acc_of[q2]
            for j in range(acc, rpr):
                j2 = int(v1.ctx[q1]) + j - int(v2.ctx[q2])
                if (q2, j2) in r2:
                    rej_rows2.append(r2[(q2, j2)])
        all1 = sorted(r1.values())
        all2 = sorted(r2.values())

        def sel(step_rows):
            return {m: np.asarray(step_rows, np.int64) for m in range(M)}

        mk_first = self.order[0] == "mk"
        p_mk1 = f["px"] if mk_first else f["po"]
        p_st1 = f["po"] if mk_first else f["px"]
        writer1 = compare_records(
            self.members, p_mk1, p_st1, v1.rows, sel(acc_rows), tol
        )
        writer1_all = compare_records(
            self.members, p_mk1, p_st1, v1.rows, sel(all1), tol
        )
        stray1 = stray_writes(self.members, f["p0"], p_mk1, v1.rows)
        stray1_stock = stray_writes(self.members, f["p0"], p_st1, v1.rows)
        writer2 = compare_records(self.members, py, pr, v2.rows, sel(all2), tol)
        rej = compare_records(self.members, py, pr, v2.rows, sel(rej_rows2), tol)
        stale = compare_records(
            self.members, py, p1, v2.rows, sel(rej_rows2), Tolerance(record=0.0)
        )
        stray2 = stray_writes(self.members, p1, py, v2.rows)
        q2s = [q2 for _, q2 in matched]
        first = first_tokens(ly, lr, q2s, rpr, tol)
        in_step = first_tokens(f["lx"], f["lo"], [q1 for q1, _ in matched], rpr, tol)
        with_rej = sum(rejected[r] for r in range(1, rpr))

        def gate(ok: bool, checked: int) -> bool | None:
            # None: nothing of this kind on this member's pages this time.
            return bool(ok) if checked else None

        gates = {
            "writer_first_accepted": gate(writer1["over"] == 0, writer1["records"]),
            "stray_megakernel": stray1["count"] == 0
            and (self.order[1] != "mk" or stray2["count"] == 0),
            "writer_second": gate(writer2["over"] == 0, writer2["records"]),
            "rejected_rewritten": gate(rej["over"] == 0, rej["records"]),
            "first_tokens": gate(first["pass"], first["requests"]),
        }
        if not matched or not with_rej:
            verdict = "no verdict"
        elif any(v is False for v in gates.values()):
            verdict = "fail"
        elif gates["writer_first_accepted"] and gates["first_tokens"]:
            verdict = "pass"
        else:
            verdict = "no verdict"
        h = np.asarray(ly, np.float64)
        hr = np.asarray(lr, np.float64)
        live2 = all2
        rel = (
            float(
                np.linalg.norm(h[live2] - hr[live2])
                / max(np.linalg.norm(hr[live2]), 1e-30)
            )
            if live2
            else None
        )
        return {
            "order": list(self.order),
            "verdict": verdict,
            "gates": gates,
            "matched_requests": len(matched),
            "rejected_drafts": {str(k): v for k, v in rejected.items()},
            "writer_first_accepted": writer1,
            "writer_first_all_rows": writer1_all,
            "stray_first_megakernel": stray1,
            "stray_first_stock": stray1_stock,
            "writer_second": writer2,
            "rejected_slots": rej,
            # same_bytes: rejected slots still holding the first step's record.
            "rejected_slots_vs_first_step": stale["pools"],
            "stray_second": stray2,
            "first_tokens": first,
            "first_step_in_step_first_tokens": in_step,
            "second_logits_rel_l2": rel,
            "costs": self.costs,
        }

    def result(self) -> dict:
        if self.state == "done":
            return self.report
        return {
            "order": list(self.order),
            "verdict": "no verdict",
            "state": self.state,
            "why": self.why,
            "costs": self.costs,
        }


# ---------------------------------------------------------------- warm-up


def warm_metadata(
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    block_tables: torch.Tensor,
    rows: int,
    num_pages: int,
    rows_per_req: int = MT.ROWS_PER_REQ,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The warm-up step's (seq_lens, query_start_loc, block_tables), shaped
    like the dummy run's: `rows // rows_per_req` verify requests of
    `rows_per_req` rows at positions 0 .. rows_per_req - 1, each on its own
    pages (request q's virtual page i is 1 + (q + i R) mod (num_pages - 1),
    page 0 never), the rest empty. Stock's index writer takes runs in one
    128-lane granule from one request only, which a step whose requests all
    point at page 0 breaks."""
    dev = seq_lens.device
    S = int(seq_lens.shape[0])
    W = int(block_tables.numel()) // S
    R = min(rows // rows_per_req, S)
    q = torch.arange(S, dtype=torch.int32)
    live = q < R
    seq = torch.where(live, torch.full_like(q, rows_per_req), torch.zeros_like(q))
    qlen = seq.clone()
    qsl = torch.cat(
        [torch.zeros(1, dtype=torch.int32), torch.cumsum(qlen, 0, dtype=torch.int32)]
    )
    i = torch.arange(W, dtype=torch.int32)
    span = max(num_pages - 1, 1)
    bt = 1 + torch.remainder(q[:, None] + i[None, :] * max(R, 1), span)
    return (
        seq.to(seq_lens.dtype).to(dev),
        qsl.to(query_start_loc.dtype).to(dev),
        bt.reshape(-1).to(block_tables.dtype).to(dev),
    )


def sal_run_violations(
    dst_rows: Sequence[int], page: int, lanes: int = 128
) -> list[str]:
    """Where `dst_rows` (the order a step hands stock's seq-along-lane index
    writer its rows, -1 skipped) breaks the writer's contract
    (kv_cache_append.scatter_rows): no two tokens on one row, and the tokens
    bound for one 128-lane granule adjacent once skipped rows are dropped."""
    out = []
    seen_rows: set[int] = set()
    run_granules: set[int] = set()
    next_row = -1
    # The runs as `_find_runs` forms them: a run ends where the next row is
    # not the following one or a granule starts.
    for r in (int(x) for x in dst_rows):
        if r < 0:
            continue
        if r in seen_rows:
            out.append(f"row {r} written twice")
        seen_rows.add(r)
        if r != next_row or r % lanes == 0:
            g = r // lanes
            if g in run_granules:
                out.append(f"granule {g} (page {r // page}) in two runs")
            run_granules.add(g)
        next_row = r + 1
    return out


def index_writer_rows(tables: dict[str, torch.Tensor], rows: int) -> np.ndarray:
    """Per step row, the flat index pool row the megakernel's tables write it
    at (-1 none): the order its staged index records reach stock's writer."""
    out = np.full(rows, -1, np.int64)
    n = int(tables["nln"][0])
    tok = tables["nltok"][:n].numpy().astype(np.int64)
    out[tok] = tables["nlrow"][:n].numpy().astype(np.int64)
    return out


# ---------------------------------------------------------------- the queue


class ProbeQueue:
    """Alternation probes run one after another on admitted steps.

    Armed while the engine is idle, it counts admitted steps from the same
    step on every rank: the first probe engages after `after` admitted steps,
    each next one `gap` admitted steps after the previous one ends. Every
    decision reads only the adapter's admissions, which every rank makes
    alike, so every rank runs the same paths at the same steps (the probe
    runs extra forwards with collectives). A probe whose second step is
    declined is aborted and the queue goes on.
    """

    def __init__(
        self,
        orders: Sequence[Sequence[str]],
        factory: Callable[[Sequence[str]], AlternateProbe],
        *,
        after: int = 8,
        gap: int = 4,
    ) -> None:
        self.pending = [tuple(o) for o in orders]
        self.factory = factory
        self.wait = int(after)
        self.gap = int(gap)
        self.active: AlternateProbe | None = None
        self.done: list[dict] = []

    @property
    def finished(self) -> bool:
        return self.active is None and not self.pending

    def begin(self, admitted: bool, reason: str = "") -> bool:
        """Called once a step is decided; whether it runs through the active
        probe."""
        p = self.active
        if p is not None and p.state == "second":
            if admitted:
                return True
            self.abort(f"second step declined: {reason}")
            return False
        if p is None and self.pending and admitted:
            if self.wait > 0:
                self.wait -= 1
                return False
            self.active = self.factory(self.pending.pop(0))
            return True
        return False

    def abort(self, why: str) -> None:
        if self.active is not None:
            self.active.abort(why)
            self._end()

    def after_step(self) -> None:
        if self.active is not None and not self.active.waiting:
            self._end()

    def _end(self) -> None:
        assert self.active is not None
        self.done.append(self.active.result())
        self.active = None
        self.wait = self.gap

    def status(self) -> dict:
        return {
            "pending": [list(o) for o in self.pending],
            "active": None if self.active is None else self.active.state,
            "wait": self.wait,
            "done": len(self.done),
            "finished": self.finished,
        }


def summarize(results: Sequence[dict]) -> dict:
    """One rank's probes: verdicts by order, and per gate how often it held,
    failed or had nothing to check. Pass: no gate failed, each order passed
    at least once, and every gate held at least once."""
    out: dict[str, Any] = {"by_order": {}, "gates": {}}
    for r in results:
        key = ",".join(r.get("order") or ())
        d = out["by_order"].setdefault(key, {"pass": 0, "fail": 0, "no verdict": 0})
        d[r.get("verdict", "no verdict")] += 1
        for g, ok in (r.get("gates") or {}).items():
            c = out["gates"].setdefault(g, {"held": 0, "failed": 0, "unchecked": 0})
            c["held" if ok else "unchecked" if ok is None else "failed"] += 1
    orders = out["by_order"]
    failed = any(v["fail"] for v in orders.values()) or any(
        c["failed"] for c in out["gates"].values()
    )
    covered = all(
        orders.get(k, {}).get("pass", 0) > 0 for k in ("mk,stock", "stock,mk")
    )
    held = all(c["held"] > 0 for c in out["gates"].values())
    out["verdict"] = (
        "fail" if failed else ("pass" if covered and held else "no verdict")
    )
    return out
