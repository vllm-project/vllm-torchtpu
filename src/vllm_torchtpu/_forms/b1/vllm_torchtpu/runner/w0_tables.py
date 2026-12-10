# SPDX-License-Identifier: Apache-2.0
"""q38 W0: the table-fill piece of the step model (design 4.1 item 2), the
non-QSA tables.

Runs on the device inside the step model, after the stock front, on the
step's own device tensors: positions and context lengths already carry the
previous step's rejections (the runner corrects them on the device), and the
GDN layers' metadata is the forward context's. Every entry past the live
count is 0, decided by the live count alone and never by table contents, so
a pad entry holding a stale id or -1 is never handed to the program.

The live count is the step's real rows over the window: an eligible step is
uniform, every live request has exactly ``window`` rows, and the padding
mask (``valid_tokens``) marks exactly those rows.

Tables (names as Compare's laid list where it has them, cmp-w0iface 2.5):

    live        int32[1]
    ctx         int32[R]      context lengths
    positions   int32[T]      row positions
    gdn_page    int32[Lg, R]  page of (GDN layer of 1-47, request)
    gdn_read    int32[Lg, R]  read offset at that page
    gdn_unf     int32[R]      read offset of each request (every layer of a
                              request holds the same one at m 1; the first
                              layer's)
    gdn_nreq    int32[1]      the live count
    gdn_req0    int32[1]      0 (one wave)
    gdn_ntiles  int32[1]      the core's tiles: ceil(live / rpt) rounded up
                              to a multiple of ``period``
    live_rows   int32[1]      the live rows at the main pass's shape: live x
                              window
    live_rows_d int32[1]      the live rows at a draft pass's shape (one row
                              a request): live
    ple_read    int32[R]      a program from the token ids: the PLE group's
                              checkpoint page each request resumes from
                              (``ple_speculative_state``'s read ids)
    ple_ckpt    int32[R, W]   its checkpoint page of each verify position
                              (the group's ``mamba_ckpt_indices``)

``live_rows`` and ``live_rows_d`` are Compare's ``decode.LIVE_ROWS`` /
``LIVE_ROWS_D`` under ``live_reqs``, which the program's pad-row zeroing
(``pad_rows_post``) and ex.fin's live mask read. ``live_rows`` is the count
the engine's ex.fin prediction (w0_check ``FinLive``) takes, ``len(req_ids)
x window``: on a step the program runs every request has ``window`` rows
and ``valid_tokens`` marks rows below ``query_start_loc[-1]``, so ``live``
is ``len(req_ids)``.

The GDN count tables and ``gdn_page`` / ``gdn_unf`` are Compare's GDN step tables
(``step_serve.gdn_fill``, the host's ``decode.gdn_served_tables`` rule);
the program takes ``gdn_page`` layer-major and every table padded with
zeros to its operand's length (``fit``). ``ordered`` refuses a table nobody
filled. Operands the program's host builder fills (``HostPack``) travel
packed in one uploaded int32 operand a step, sliced inside the step model.

A program that fills its QSA tables on the device takes the QSA owners'
block tables from the forward context instead (``OwnerTables.on_device``),
with ``ctx`` above as each slot's context before the step.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import numpy as np
import torch


def live_count(valid_tokens: torch.Tensor, window: int) -> torch.Tensor:
    """int32[1]: live requests of a uniform step."""
    # Divided as a one-element tensor: torch_tpu lowers integer arithmetic
    # between a 0-d tensor and a Python number to i64 while torch types it
    # int32, and a table derived from it then fails the program call's operand
    # type check (the traversal's inliner, resource gate B j-13aef01c).
    return valid_tokens.to(torch.int32).sum(dtype=torch.int32).reshape(1) // window


def fill_tables(
    *,
    gdn_state_indices: Sequence[torch.Tensor],
    read_offsets: torch.Tensor,
    context_lens: torch.Tensor,
    positions: torch.Tensor,
    valid_tokens: torch.Tensor,
    window: int,
    requests: int,
    rpt: int = 1,
    period: int = 1,
    ple_state: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """The engine-filled tables above.

    ``gdn_state_indices``: per GDN layer of the program (layers 1-47, in
    order) its ``mamba_state_indices`` [>= requests]; ``read_offsets``: the
    runner's slot-indexed ``mamba_slot_read_offsets``. A layer's read offset
    of request ``s`` is ``read_offsets[page]`` at its page, as the stock GDN
    kernel reads it. ``ple_state``: the PLE group's (read ids [>= requests],
    checkpoint pages [>= requests, >= window]) (``model.ple_speculative_state``)
    for a program from the token ids, else None."""
    out = live_tables(context_lens, valid_tokens, window, requests)
    live = out["live"]
    req = torch.arange(requests, dtype=torch.int32, device=live.device)
    keep = req < live
    pages = torch.stack([s[:requests].to(torch.int32) for s in gdn_state_indices])
    pages = torch.where(keep[None, :], pages, 0)
    read = read_offsets.to(torch.int32)[pages.reshape(-1).long()].reshape(pages.shape)
    read = torch.where(keep[None, :], read, 0)
    tiles = (live + rpt - 1) // rpt
    out.update(
        {
            "positions": positions.to(torch.int32),
            "gdn_page": pages,
            "gdn_read": read,
            "gdn_unf": read[0],
            "gdn_nreq": live,
            "gdn_req0": torch.zeros_like(live),
            "gdn_ntiles": (tiles + period - 1) // period * period,
        }
    )
    if ple_state is not None:
        read_ids, ckpt = ple_state
        read_ids = read_ids[:requests].to(torch.int32)
        ckpt = ckpt[:requests, :window].to(torch.int32)
        out["ple_read"] = torch.where(keep, read_ids, 0)
        out["ple_ckpt"] = torch.where(keep[:, None], ckpt, 0)
    return out


def live_tables(
    context_lens: torch.Tensor, valid_tokens: torch.Tensor, window: int, requests: int
) -> dict[str, torch.Tensor]:
    """The tables above that read only the live count and the contexts:
    ``live``, ``ctx`` (0 past the live count), ``live_rows``, ``live_rows_d``."""
    live = live_count(valid_tokens, window)
    req = torch.arange(requests, dtype=torch.int32, device=live.device)
    ctx = torch.where(req < live, context_lens[:requests].to(torch.int32), 0)
    return {
        "live": live,
        "ctx": ctx,
        "live_rows": live * window,
        "live_rows_d": live,
    }


# Planted binding faults of the shadow steps (Ruling 125 L578): the plant
# operand is int32[4] = [kind, request, layer, other request].
PLANT_NONE = 0
PLANT_OPERAND = 1  # in.streams: the request's first row negated
PLANT_TABLE = 2  # the request's read offset one off (gdn_unf and gdn_read)
PLANT_ADDRESS = 3  # gdn_page[layer, request] = gdn_page[layer, other]
PLANT_MISSING = 4  # gdn_page[layer, request] = 0: the page left out
# A program from the token ids carries the operand plant on its n-gram row
# ids: the request's first row's first id one row on (a wrong PLE lookup).


def entry_rows(
    x: torch.Tensor, live: torch.Tensor, window: int, plant: torch.Tensor
) -> torch.Tensor:
    """``in.streams``: rows past the live count zeroed (Compare's entry copies
    rows as they are); under the operand plant the planted request's first
    row negated."""
    rows = torch.arange(x.shape[0], dtype=torch.int32, device=x.device)[:, None]
    x = torch.where(rows < live * window, x, torch.zeros_like(x))
    hit = (plant[0] == PLANT_OPERAND) & (rows == plant[1:2] * window)
    return torch.where(hit, -x, x)


def token_rows(
    input_ids: torch.Tensor,
    ple_ids: torch.Tensor,
    live: torch.Tensor,
    window: int,
    plant: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``emb_tokens`` and ``ple_ids`` of a program from the token ids: ids past
    the live rows 0 and their n-gram rows -1 (read and written nowhere);
    under the operand plant the planted request's first row's first n-gram
    row id one row on."""
    rows = torch.arange(input_ids.shape[0], dtype=torch.int32, device=input_ids.device)
    keep = rows < live * window
    tokens = torch.where(keep, input_ids.to(torch.int32), 0)
    ids = torch.where(keep[:, None], ple_ids.to(torch.int32), -1)
    col = torch.arange(ids.shape[1], dtype=torch.int32, device=ids.device)[None, :]
    hit = (
        (plant[0] == PLANT_OPERAND)
        & (rows[:, None] == plant[1:2] * window)
        & (col == 0)
        & (ids >= 0)
    )
    return tokens, torch.where(hit, ids + 1, ids)


def plant_tables(
    tables: dict[str, torch.Tensor], plant: torch.Tensor, window: int
) -> dict[str, torch.Tensor]:
    """The tables with the table, address or missing-page plant applied
    (unchanged for any other kind): small elementwise selects, the same graph
    for every kind."""
    page, read = tables["gdn_page"], tables["gdn_read"]
    lg, reqs = page.shape
    layer = torch.arange(lg, dtype=torch.int32, device=page.device)[:, None]
    req = torch.arange(reqs, dtype=torch.int32, device=page.device)[None, :]
    at_req = req == plant[1]
    off = torch.where((plant[0] == PLANT_TABLE) & at_req, (read + 1) % window, read)
    # A one-element index tensor: indexing by the 0-d plant[3] reads its value
    # on the host, which the step model's fullgraph capture refuses.
    other = page.index_select(1, plant[3:4].long().clamp(0, reqs - 1))
    hit = (plant[0] == PLANT_ADDRESS) & at_req & (layer == plant[2])
    missing = (plant[0] == PLANT_MISSING) & at_req & (layer == plant[2])
    out = dict(tables)
    out["gdn_read"] = off
    out["gdn_unf"] = off[0]
    out["gdn_page"] = torch.where(missing, 0, torch.where(hit, other, page))
    return out


# The engine fill's tables in a fixed order, for a program that returns them
# apart from the step model (the shadow steps' pieces).
FILL_ORDER = (
    "live",
    "ctx",
    "positions",
    "gdn_page",
    "gdn_read",
    "gdn_unf",
    "gdn_nreq",
    "gdn_req0",
    "gdn_ntiles",
    "live_rows",
    "live_rows_d",
)


def fit(table: torch.Tensor, length: int) -> torch.Tensor:
    """``table`` flattened and padded with zeros to ``length`` entries (a
    table operand's length, Compare's ``emit.table_len``)."""
    flat = table.reshape(-1)
    if flat.shape[0] > length:
        raise ValueError(
            f"W0 table of {flat.shape[0]} entries > its operand's {length}"
        )
    if flat.shape[0] == length:
        return flat
    return torch.nn.functional.pad(flat, (0, length - flat.shape[0]))


class HostPack:
    """The step's host-filled operands (``slots``: tables and step operands
    of int32 or float32) in one int32 array, each at a multiple of 128
    words: ``pack`` on the host, one upload, ``unpack`` inside the step
    model (a slice each, bitcast where the operand is float32)."""

    def __init__(self, slots) -> None:
        self.entries = []
        offset = 0
        for o in slots:
            if o.dtype not in (torch.int32, torch.float32):
                raise ValueError(f"W0 host operand {o.name}: dtype {o.dtype}")
            n = int(np.prod(o.shape, dtype=np.int64))
            self.entries.append((o.name, offset, n, tuple(o.shape), o.dtype))
            offset += -(-n // 128) * 128
        self.words = max(offset, 128)

    def pack(self, arrays: dict[str, np.ndarray]) -> np.ndarray:
        want = {name for name, *_ in self.entries}
        if set(arrays) != want:
            raise ValueError(
                f"W0 host builder gave {sorted(arrays)}, the program takes "
                f"{sorted(want)}"
            )
        out = np.zeros(self.words, np.int32)
        for name, offset, _, shape, dtype in self.entries:
            np_dtype = np.int32 if dtype == torch.int32 else np.float32
            a = np.ascontiguousarray(arrays[name])
            if a.shape != shape or a.dtype != np_dtype:
                raise ValueError(
                    f"W0 host operand {name}: {a.shape} {a.dtype}, the program "
                    f"takes {shape} {np.dtype(np_dtype)}"
                )
            flat = a.reshape(-1).view(np.int32)
            out[offset : offset + flat.size] = flat
        return out

    def unpack(self, flat: torch.Tensor) -> dict[str, torch.Tensor]:
        """Each operand's slice of ``flat``. Traced inside the step model, so it
        reads only the sizes computed at construction (a numpy product here
        breaks the fullgraph capture)."""
        out = {}
        for name, offset, n, shape, dtype in self.entries:
            words = flat[offset : offset + n]
            if dtype == torch.float32:
                words = words.view(torch.float32)
            out[name] = words.reshape(shape)
        return out


# Layer slots of a compressed-key page: the QSA layers in model order fill
# owner group 0's slots 0-7, then group 1's (Compare's qsa_math.ckey_place;
# the engine's packed compressed keys, pool_layout.py packed_slots).
CK_SLOTS = 8


@dataclasses.dataclass(frozen=True)
class OwnerTables:
    """The engine's block tables of a step's QSA owners in the program's block
    order (Compare's per-owner tables, stacked under one name each): ``pairs``
    the main-KV pair owners (pair m: QSA ordinals 2m and 2m + 1, qsa_ptab /
    qsa_ptabv block m), ``groups`` the compressed-key owner groups (group g:
    ordinals ``CK_SLOTS`` g on, qsai_ctab / qsai_wctab block g), ``rings``
    each QSA layer's raw ring (qsai_rtab / qsai_wrtab block o); each a
    forward-context metadata name."""

    pairs: tuple[str, ...]
    groups: tuple[str, ...]
    rings: tuple[str, ...]

    def read(self, md: dict) -> dict[str, np.ndarray]:
        """One step's tables on the host by kind, int32 [owners, requests,
        entries], each owner's rows padded with zeros to the kind's widest.

        The attention metadata builder lays every group's table flat, request
        row by request row ([rows x width], rows = its ``seq_lens``' length;
        layers/core/attention_metadata.py ``build``), so each is reshaped by
        that row count. A raw ring's state slot is its row's entry 0."""

        def rows_of(n):
            m = md[n]
            flat = m.block_tables.reshape(-1)
            rows = int(m.seq_lens.shape[0])
            if rows == 0 or flat.shape[0] % rows:
                raise ValueError(
                    f"W0: {n}'s block table of {flat.shape[0]} entries is not "
                    f"{rows} request rows"
                )
            return flat.reshape(rows, -1)

        def stack(names):
            tabs = [rows_of(n) for n in names]
            width = max(int(t.shape[-1]) for t in tabs)
            tabs = [
                torch.nn.functional.pad(t, (0, width - int(t.shape[-1]))) for t in tabs
            ]
            return torch.stack(tabs).to(torch.int32).cpu().numpy()

        return {
            "pair_tables": stack(self.pairs),
            "key_tables": stack(self.groups),
            "ring_tables": stack(self.rings),
        }

    @property
    def names(self) -> tuple[str, ...]:
        """Every owner's metadata name: the pairs, the groups, the rings."""
        return (*self.pairs, *self.groups, *self.rings)

    def tensors(self, md: dict) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """{owner: (its flat block table, its seq lens)} from the forward
        context's metadata ``md``, for ``on_device``."""
        return {n: (md[n].block_tables, md[n].seq_lens) for n in self.names}

    def on_device(
        self, tabs: dict, requests: int, widths: dict[str, int]
    ) -> dict[str, torch.Tensor]:
        """One step's tables on the device as a program's device fill takes
        them, int32 [owners, ``requests``, width] by kind ("pairs", "keys",
        "rings"; the kinds ``widths`` names), from ``tabs`` (``tensors``): each
        owner's request rows of its flat block table (``read``'s layout, one
        row a seq lens entry), cut or padded with zeros to ``requests`` rows
        and the kind's width in ``widths`` (1 for a raw ring: its state slot,
        entry 0). Traced inside the step model; nothing is read on the host."""

        def rows_of(n, width):
            table, seq_lens = tabs[n]
            t = table.reshape(seq_lens.shape[0], -1)[:requests, :width]
            t = t.to(torch.int32)
            return torch.nn.functional.pad(
                t, (0, width - t.shape[1], 0, requests - t.shape[0])
            )

        return {
            kind: torch.stack([rows_of(n, int(widths[kind])) for n in names])
            for kind, names in (
                ("pairs", self.pairs),
                ("keys", self.groups),
                ("rings", self.rings),
            )
            if kind in widths
        }


def owner_tables(attns: Sequence) -> OwnerTables:
    """The owners of the QSA layers ``attns`` (their attention modules in
    model order: ``main_cache_name``, ``compressed_cache_name``, ``prefix``),
    checked to be the program's blocks: one main owner a pair and a new one
    each pair, one compressed owner a group of ``CK_SLOTS`` and a new one each
    group, the raw ring each layer's own."""
    attns = list(attns)
    bad = []
    if len(attns) % 2:
        bad.append(f"{len(attns)} QSA layers do not pair")
    pairs = []
    for m in range(len(attns) // 2):
        a, b = attns[2 * m].main_cache_name, attns[2 * m + 1].main_cache_name
        if a != b:
            bad.append(f"pair {m}: main owners {a!r} and {b!r}")
        pairs.append(a)
    groups = []
    for g in range(-(-len(attns) // CK_SLOTS)):
        names = sorted(
            {x.compressed_cache_name for x in attns[CK_SLOTS * g : CK_SLOTS * (g + 1)]}
        )
        if len(names) != 1:
            bad.append(f"owner group {g}: compressed owners {names}")
        groups.append(names[0])
    for kind, names in (("pair", pairs), ("group", groups)):
        if len(set(names)) != len(names):
            bad.append(f"{kind} owners {names} repeat")
    if bad:
        raise ValueError(
            "W0: the engine's QSA owners are not the program's blocks: "
            + "; ".join(bad)
        )
    rings = tuple(x.prefix + ".raw_ring" for x in attns)
    return OwnerTables(tuple(pairs), tuple(groups), rings)


def qsa_constants(attns: Sequence, rotary_dim: int):
    """The QSA layers' one KV scale pair and one rotary table (the first
    layer's ``rope_cache`` [positions, rotary_dim] as float32 on the host:
    vLLM's cos_sin_cache rows, cos then sin), checked to be every layer's."""
    attns = list(attns)
    scales = {(float(a._k_scale_float), float(a._v_scale_float)) for a in attns}
    if len(scales) != 1:
        raise ValueError(
            f"W0: the QSA layers hold KV scales {sorted(scales)}, not one pair"
        )
    first = attns[0].rope_cache
    if any(
        a.rope_cache.shape != first.shape or not torch.equal(a.rope_cache, first)
        for a in attns[1:]
    ):
        raise ValueError("W0: the QSA layers' rotary tables differ")
    if first.shape[-1] < rotary_dim:
        raise ValueError(
            f"W0: rotary table {tuple(first.shape)} for rotary dim {rotary_dim}"
        )
    rope = first[:, :rotary_dim].to(torch.float32).cpu().numpy()
    return scales.pop(), rope


@dataclasses.dataclass(frozen=True)
class KvSource:
    """Where a step's paired KV write set comes from: the host operand
    holding every layer pair's pool row ids, one block a pair in pair order
    (Compare's ``qsa_kvrow`` [pairs x rows]), and the one whose first entry
    is their count, the same in every pair (``qsa_kvn``: the rank's new
    positions, not pages)."""

    kvrow: str
    kvn: str
    pairs: int
    page_rows: int = 512

    def spans(self, host: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        rows = np.asarray(host[self.kvrow]).reshape(self.pairs, -1)
        n = int(np.asarray(host[self.kvn]).reshape(-1)[0])
        return kv_spans(rows, np.full(self.pairs, n), self.page_rows)


# Words of a key pair row the keys fill (Compare's qsa_math.CK_LANES); the
# row's other words are neither read nor written.
CK_LANES = 128
# Compare's QSA request tables (templates/qsa_cfg.py): REQ words a request,
# its context, new rows and first compressed-table word; the scal words'
# member and request count.
REQ_WORDS = 16
R_CTX, R_NEW, R_CTAB = 1, 2, 10
S_RANK, S_NREQ = 0, 2
# The packed compressed-key page (templates/qsa_math.py): groups of a 512-token
# unit (a page entry's owned groups), pair rows of a layer's slot, the block
# of 8 pair rows (16 keys) a completed key is merged into, and the rows of a
# raw ring page the ring and its tags take.
CK_UNIT = 128
CK_SLOT_ROWS = 64
KEY_BLOCK_ROWS = 8
RING_ROWS = 3


@dataclasses.dataclass(frozen=True)
class KeyTables:
    """One set of a step's compressed-key and ring write tables: the index
    item's own requests (qsai_scal, qsai_req, qsai_ctab, qsai_rtab) or the
    other row shards' (qsai_wscal, qsai_wreq, qsai_wctab, qsai_wrtab)."""

    scal: str
    req: str
    ctab: str
    rtab: str


@dataclasses.dataclass(frozen=True)
class KeySource:
    """Where a step's compressed-key and ring write set comes from (Compare's
    qsa_index and qsa_dcpwrites over its per-owner tables): for each table
    set and each of its first ``scal[S_NREQ]`` requests q, every QSA layer's
    ring, rows [0, ``RING_ROWS``) of page ``rtab`` block o [q]; and where the
    step completes a group g (its first position = 3 mod 4 at or after the
    context, inside the step) whose unit the rank's member owns
    (``(g // CK_UNIT) % world == scal[S_RANK]``), each layer's block of
    ``KEY_BLOCK_ROWS`` pair rows holding it: page ``ctab`` block grp
    [req[R_CTAB] + go // CK_UNIT], row ``CK_SLOT_ROWS`` s + (go % CK_UNIT) //
    16 * 8, with go the group's owned index and (grp, s) the layer's owner
    group and slot (``CK_SLOTS`` slots a group, in model order).

    A slot with no new rows is a pad, which no key writes through (Flash
    Ruling 208 L961): it lays no span. A key that writes a pad's ring writes
    outside the saved set, onto the page the pad's table names (page 0, the
    null block), and gate 4's page-0 read refuses the step."""

    sets: tuple[KeyTables, ...]
    layers: int
    world: int
    ratio: int = 4

    def capacity(self, shapes: dict) -> int:
        """Spans of each kind (keys, rings) a step can hold: every request
        slot of every set, every layer."""
        reqs = sum(int(np.prod(shapes[t.req])) // REQ_WORDS for t in self.sets)
        return reqs * self.layers

    def spans(self, host: dict[str, np.ndarray]):
        """((key pages, key first rows, key layers), (ring pages, ring first
        rows, ring layers)) of the step, each padded with page -1 (layer -1)
        to ``capacity``; a span's layer is its QSA ordinal."""
        groups = -(-self.layers // CK_SLOTS)
        kp, kr, kl, rp, rl = [], [], [], [], []
        cap = 0
        for t in self.sets:
            scal = np.asarray(host[t.scal]).reshape(-1)
            req = np.asarray(host[t.req]).reshape(-1)
            ctab = np.asarray(host[t.ctab]).reshape(groups, -1)
            rtab = np.asarray(host[t.rtab]).reshape(self.layers, -1)
            cap += (req.size // REQ_WORDS) * self.layers
            member = int(scal[S_RANK])
            for q in range(int(scal[S_NREQ])):
                ctx, new, base = (
                    int(req[REQ_WORDS * q + f]) for f in (R_CTX, R_NEW, R_CTAB)
                )
                if new == 0:
                    continue
                rp.extend(int(rtab[o, q]) for o in range(self.layers))
                rl.extend(range(self.layers))
                e0 = ctx + (3 - ctx % 4)
                g = e0 // self.ratio
                if not (e0 < ctx + new and (g // CK_UNIT) % self.world == member):
                    continue
                go = (g // (CK_UNIT * self.world)) * CK_UNIT + g % CK_UNIT
                row = (go % CK_UNIT) // 16 * 8
                for o in range(self.layers):
                    grp, slot = divmod(o, CK_SLOTS)
                    kp.append(int(ctab[grp, base + go // CK_UNIT]))
                    kr.append(CK_SLOT_ROWS * slot + row)
                    kl.append(o)

        def pad(pages, rows, layers):
            p = np.full(cap, -1, np.int32)
            r = np.zeros(cap, np.int32)
            lay = np.full(cap, -1, np.int32)
            p[: len(pages)], r[: len(rows)], lay[: len(layers)] = pages, rows, layers
            return p, r, lay

        return pad(kp, kr, kl), pad(rp, [0] * len(rp), rl)


def kv_spans(
    kvrow: np.ndarray, kvn: np.ndarray, page_rows: int
) -> tuple[np.ndarray, np.ndarray]:
    """The paired KV class's write set from the host's KV tables (Compare's
    ``qsa_core.host_kv_tables``): for each layer pair ``p``, its first
    ``kvn[p]`` rows ``kvrow[p, i]`` (pool row ids) as one-row spans, page
    ``row // page_rows`` and row ``row % page_rows``, in request order;
    (pages, rows) flattened pair-major, page -1 past each pair's count."""
    kvrow = np.atleast_2d(np.asarray(kvrow, np.int64))
    kvn = np.asarray(kvn, np.int64).reshape(-1)
    if kvn.shape[0] != kvrow.shape[0]:
        raise ValueError(f"W0 KV counts {kvn.shape} for {kvrow.shape[0]} pairs")
    keep = np.arange(kvrow.shape[1])[None, :] < kvn[:, None]
    pages = np.where(keep, kvrow // page_rows, -1).astype(np.int32)
    rows = np.where(keep, kvrow % page_rows, 0).astype(np.int32)
    return pages.reshape(-1), rows.reshape(-1)


def ordered(
    tables: dict[str, torch.Tensor], names: Sequence[str]
) -> list[torch.Tensor]:
    """The tables in the program's call order; a name the fill does not
    produce (a tiling or QSA table before Compare's fill spec and the QSA
    binding) raises."""
    missing = [n for n in names if n not in tables]
    if missing:
        raise KeyError(f"W0 tables not filled: {missing}")
    return [tables[n] for n in names]


# The spare-rows GDN page ring (addendum 2b P3 / P6 / P7 / P8 with note 1 and
# erratum 1; Compare's fill rule "gdn_ring", cmp-gdnring's
# data/gdn-ring-fill-spec.md). A request's ring depth d (committed rows not
# yet folded into its state rows) and read offset r ride the read-offset word
# of every W0 GDN group, (d << 2) | r; the host keeps a counter c a request
# (W0 steps since its last fold, F or reset) and picks the fold flags from it.

# Rows of a ring step's host operand, int32 [GDN_RING_ROWS, requests]: the
# fold flags, each tile's compact fold places, each request's counter before
# the step (the range check's reference, P8).
GDN_RING_ROWS = 3
RING_FOLD, RING_TFOLD, RING_C = 0, 1, 2


def ring_flags(
    c: Sequence[int],
    n: int,
    rpt: int,
    cap: int,
    *,
    open_slots: int = 2,
    c_fold: int = 3,
    shadow: bool = False,
) -> np.ndarray:
    """int32[cap]: a ring step's fold flags (note 1 section 2). In each tile of
    ``rpt`` request slots the ``open_slots`` live requests with the largest
    counter ``c`` are flagged whatever their counter, ties by slot, and every
    other at ``c_fold`` or more; on a shadow step every live request; 0 past
    the ``n`` live requests. Vectorized: it runs on the host every W0 step."""
    if not 0 <= n <= cap or len(c) < n or cap % rpt:
        raise ValueError(f"W0 ring: {n} live requests, {len(c)} counters, {cap} slots")
    fold = np.zeros(cap, np.int32)
    if shadow:
        fold[:n] = 1
        return fold
    nt = -(-n // rpt)
    # Pad slots hold -1: they sort after every live request and never fold.
    t = np.full(nt * rpt, -1, np.int64)
    t[:n] = np.asarray(c[:n], np.int64)
    t = t.reshape(nt, rpt)
    top = np.argsort(-t, axis=1, kind="stable")[:, :open_slots]
    f = t >= c_fold
    np.put_along_axis(f, top, True, axis=1)
    fold[: nt * rpt] = (f & (t >= 0)).reshape(-1)
    return fold


def ring_tfold(fold: np.ndarray, n: int, rpt: int, cap: int) -> np.ndarray:
    """int32[cap]: tile t's entry ``t * rpt + f`` is the place in the tile of
    its f-th folding request, compact from f = 0 in request order, then the
    sentinel ``rpt``. The kernel's tile guard reads entry 2 and each slot its
    own entry, so a sentinel before a place skips that fold (erratum 1 E2)."""
    tfold = np.full(cap, rpt, np.int32)
    nt = -(-n // rpt)
    f = np.zeros(nt * rpt, bool)
    f[:n] = np.asarray(fold[:n]) != 0
    f = f.reshape(nt, rpt)
    order = np.argsort(~f, axis=1, kind="stable")
    k = f.sum(axis=1)
    places = np.where(np.arange(rpt)[None, :] < k[:, None], order, rpt)
    tfold[: nt * rpt] = places.reshape(-1)
    return tfold


def tfold_faults(fold: np.ndarray, tfold: np.ndarray, n: int, rpt: int) -> list[str]:
    """The tiles whose fold places are not ``ring_tfold`` of the flags: a
    sentinel before a place, a place out of order, or a count unlike the
    tile's flags. Empty for a compact fill."""
    want = ring_tfold(np.asarray(fold), n, rpt, len(tfold))
    bad = []
    for t0 in range(0, n, rpt):
        got = [int(x) for x in tfold[t0 : t0 + rpt]]
        exp = [int(x) for x in want[t0 : t0 + rpt]]
        if got != exp:
            bad.append(f"tile {t0 // rpt}: places {got}, flags give {exp}")
    return bad


def ring_operand(
    c: Sequence[int], n: int, rule, cap: int, *, shadow: bool = False
) -> np.ndarray:
    """A ring step's host operand, int32 [GDN_RING_ROWS, cap], for the ``n``
    live requests with counters ``c`` in the step's row order and ``rule``
    (w0_interface.GdnRing): ``ring_flags`` and ``ring_tfold`` in one pass over
    each tile (it runs on the host every W0 step; a pass of plain integers
    costs a third of the array form at 64 requests)."""
    rpt, open_slots, c_fold = rule.rpt, rule.open, rule.c_fold
    if shadow or open_slots != 2:
        fold = ring_flags(
            c, n, rpt, cap, open_slots=open_slots, c_fold=c_fold, shadow=shadow
        )
        out = np.zeros((GDN_RING_ROWS, cap), np.int32)
        out[RING_FOLD], out[RING_TFOLD] = fold, ring_tfold(fold, n, rpt, cap)
        out[RING_C, :n] = np.asarray(c[:n], np.int32)
        return out
    if not 0 <= n <= cap or len(c) < n or cap % rpt:
        raise ValueError(f"W0 ring: {n} live requests, {len(c)} counters, {cap} slots")
    c = [int(v) for v in c[:n]]
    fold = [0] * cap
    tfold = [rpt] * cap
    for t0 in range(0, n, rpt):
        tile = c[t0 : t0 + rpt]
        # The two largest counters of the tile, the lower slot first on a tie.
        a = b = -1
        for i, v in enumerate(tile):
            if a < 0 or v > tile[a]:
                a, b = i, a
            elif b < 0 or v > tile[b]:
                b = i
        k = 0
        for i, v in enumerate(tile):
            if i in (a, b) or v >= c_fold:
                fold[t0 + i] = 1
                tfold[t0 + k] = i
                k += 1
    out = np.zeros((GDN_RING_ROWS, cap), np.int32)
    out[RING_FOLD], out[RING_TFOLD] = fold, tfold
    out[RING_C, :n] = c
    return out


class RingCounter:
    """The host counter c of each request (P3): W0 ring steps dispatched for it
    without a fold since its last fold, its last F, or its word's reset. A
    request leaves the record at finish, preemption or reset (its word is
    cleared); one not scheduled keeps its counter and its ring."""

    def __init__(self) -> None:
        self.c: dict[str, int] = {}

    def keep(self, live, seeded) -> None:
        """Drops every request not in ``live`` (the runner's requests) or not
        in ``seeded`` (requests whose read-offset words the runner has not
        cleared since they took their state: a new or resumed owner's word is
        cleared before its first forward, so its counter starts at 0)."""
        for r in [r for r in self.c if r not in live or r not in seeded]:
            del self.c[r]

    def counters(self, req_ids: Sequence[str]) -> list[int]:
        return [self.c.get(r, 0) for r in req_ids]

    def commit(self, req_ids: Sequence[str], fold: np.ndarray) -> None:
        """A served ring step: 0 for a request that folded, else one more."""
        c = self.c
        for r, f in zip(req_ids, np.asarray(fold).tolist()):
            c[r] = 0 if f else c.get(r, 0) + 1

    def pending(self, req_ids: Sequence[str]) -> list[int]:
        """The rows of ``req_ids`` whose counter is above 0 (rings to fold
        before a step W0 does not take, P7)."""
        return [i for i, r in enumerate(req_ids) if self.c.get(r, 0) > 0]

    def folded(self, req_ids: Sequence[str]) -> None:
        """After F: every request of the chunk at 0."""
        for r in req_ids:
            self.c.pop(r, None)


def ring_tables(
    word: torch.Tensor, ring: torch.Tensor, live: torch.Tensor, rpt: int
) -> dict[str, torch.Tensor]:
    """The ring's step tables as the program takes them: ``gdn_word`` each
    request's word at its page of the program's first GDN layer (every W0
    group holds the same word, P6; 0 past the live count, as the fill reads
    it), ``gdn_fold`` and ``gdn_tfold`` from the step's host operand ``ring``,
    0 and the sentinel ``rpt`` past the live count whatever the operand
    holds there. Traced inside the step model."""
    req = torch.arange(word.shape[0], dtype=torch.int32, device=word.device)
    fold = torch.where(req < live, ring[RING_FOLD], 0)
    tfold = torch.where(req // rpt * rpt < live, ring[RING_TFOLD], rpt)
    return {"gdn_word": word, "gdn_fold": fold, "gdn_tfold": tfold}


def ring_words(
    pre: torch.Tensor, offsets: torch.Tensor, fold: torch.Tensor, valid: torch.Tensor
) -> torch.Tensor:
    """The words after a W0 ring step's verify (P6): depth 0 where the request
    folded or is not a live row, else d + r + 1 (the step appended its log's r
    rows and position 0's row), from the pre-step word ``pre`` = (d << 2) | r;
    the verify's read offsets ``offsets`` in the low two bits. Words are not
    negative, so the shifts are written as exact divisions and products by 4,
    elementwise ops the read-offset programs already lower."""
    d = torch.div(pre, 4, rounding_mode="floor")
    r = pre - 4 * d
    depth = torch.where((fold != 0) | ~valid, 0, d + r + 1).to(pre.dtype)
    return 4 * depth + offsets.to(pre.dtype)


def ring_range(pre: torch.Tensor, c: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """int32[1]: live rows whose pre-step depth is outside [c, 4c] for their
    host counter c (P8): a depth lost or left behind by any site that writes
    the word. 0 on every correct step."""
    d = torch.div(pre, 4, rounding_mode="floor")
    c = c.to(d.dtype)
    bad = valid & ((d < c) | (d > 4 * c))
    return bad.sum(dtype=torch.int32).reshape(1)


def ring_differences(
    got: dict[str, np.ndarray],
    *,
    depth: Sequence[int],
    read: Sequence[int],
    c: Sequence[int],
    n: int,
    rule,
    shadow: bool = False,
) -> list[str]:
    """The ring tables a device fill laid (``got``: gdn_word, gdn_fold,
    gdn_tfold, each int32 over the request slots) against the host's for the
    ``n`` live requests: the words (d << 2) | r of ``depth`` and ``read``, the
    flags of the counters ``c`` (``ring_flags``) and their compact places, 0
    and the sentinel past the live count. Each table that differs, with its
    first differing slots."""
    cap = len(got["gdn_fold"])
    want_fold = ring_flags(
        c, n, rule.rpt, cap, open_slots=rule.open, c_fold=rule.c_fold, shadow=shadow
    )
    want = {
        "gdn_word": np.zeros(cap, np.int32),
        "gdn_fold": want_fold,
        "gdn_tfold": ring_tfold(want_fold, n, rule.rpt, cap),
    }
    want["gdn_word"][:n] = [(int(d) << 2) | int(r) for d, r in zip(depth[:n], read[:n])]
    out = []
    for name in rule.tables:
        a = np.asarray(got[name]).reshape(-1)[:cap]
        b = want[name]
        idx = np.flatnonzero(a != b)
        if idx.size:
            first = idx[:4].tolist()
            out.append(
                f"{name}: {idx.size} slots differ, first {first}: got "
                f"{a[first].tolist()}, host {b[first].tolist()}"
            )
    return out


def fold_tables(
    gdn_state_indices: Sequence[torch.Tensor],
    read_offsets: torch.Tensor,
    n: int,
    ring: torch.Tensor,
    *,
    requests: int,
    rpt: int,
    period: int,
) -> dict[str, torch.Tensor]:
    """F's tables for a chunk of ``n`` requests W0 does not take (2b P7): each
    program GDN layer's page of each request (``gdn_page`` [Lg, requests], 0
    past ``n`` and past a layer's own width), the counts of one wave (at least
    one period of tiles), and the ring tables from the word at the first
    layer's page and the chunk's host operand ``ring`` (its flags the
    requests whose counter is above 0)."""
    if not 0 <= n <= requests:
        raise ValueError(f"W0 ring: F over {n} requests of {requests} slots")
    dev = read_offsets.device
    req = torch.arange(requests, dtype=torch.int32, device=dev)
    keep = req < n
    rows = []
    for s in gdn_state_indices:
        s = s[:requests].to(torch.int32)
        rows.append(torch.nn.functional.pad(s, (0, requests - s.shape[0])))
    pages = torch.where(keep[None, :], torch.stack(rows), 0)
    word = read_offsets.to(torch.int32)[pages[0].long()]
    word = torch.where(keep, word, 0)
    live = torch.full((1,), n, dtype=torch.int32, device=dev)
    tiles = max(-(-n // rpt), 1)
    out = {
        "gdn_page": pages,
        "gdn_nreq": live,
        "gdn_req0": torch.zeros_like(live),
        "gdn_ntiles": torch.full_like(live, -(-tiles // period) * period),
    }
    out.update(ring_tables(word, ring, live, rpt))
    return out


def fold_words(
    read_offsets: torch.Tensor,
    pages: torch.Tensor,
    word: torch.Tensor,
    fold: torch.Tensor,
) -> None:
    """After F (2b P7): each folded request's word at depth 0 (``word & 3``) at
    its page of every program GDN layer (``pages`` [Lg, R], every W0 group);
    the other requests' words written back as they were (pad slots' pages are
    the null block, whose word is 0)."""
    new = torch.where(
        fold != 0, word - 4 * torch.div(word, 4, rounding_mode="floor"), word
    )
    idx = pages.reshape(-1).long()
    read_offsets.index_put_((idx,), new.repeat(pages.shape[0]).to(read_offsets.dtype))
