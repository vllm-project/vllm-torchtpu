# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The prefill program's window plan: a step's prompt rows packed into windows.

The aggregate engine splits a step by request: the prompt side computes each
request's known tokens up to its next-to-last one and never samples; the
decode program computes the last known token as an ordinary row (the N-1
rule). :func:`prompt_chunks` takes the prompt side's rows of each request,
positions ``[start, end)`` with ``end <= num_tokens - 1``, from the runner's
:class:`RequestInput` (the runner's ``split_row``).

**Pieces and windows.** :func:`plan_pieces` splits a chunk into pieces of at
most the largest window (and at most the largest decoder bucket of decoder
rows); the ``i``-th pieces of all chunks form wave ``i``, and
:func:`pack_windows` packs each wave greedily, in order, into windows of at
most :data:`SLOTS` sequences, each piece at a :data:`ALIGN`-row aligned
window offset (attention row tiles hold rows of one piece). A window's size
is the smallest compiled window holding its last piece; a later piece of a
request runs in a later window than its earlier one (it reads the pools that
window's commit wrote). Rows between and after pieces are padding (position
-1): they route nowhere and write nothing.

The scheduler leaves ``K - 1 = 4`` draft slots per scheduled request with
DSpark K = 5 (``W - 4 k`` prompt rows for ``k`` requests in a ``W``-token
budget); aligned piece starts add up to ``ALIGN - 1`` rows per piece, so a
window of ``k`` pieces may need the next window size, or, past the largest,
a second window (:func:`step_windows`).

**Rows each piece runs** (the stock's CED, ``v2/ced.py``):

- every row through the encoder (layers 0-19), SWA keys clipped at the
  request's ``replay_start`` (the SWA bounded replay start of a prefix hit,
  0 without one);
- rows at or past ``decoder_start = max(0, prompt_len - 128, replay_start)``
  through the decoder (layers 20-39), SWA keys clipped there; under the N-1
  rule a final chunk's decoder rows are ``[N - 128, N - 2]``;
- the DSpark draft context of rows at or past ``num_tokens - 128`` (a subset
  of the decoder rows: the first draft after the prompt reads ``[N - 128,
  N - 1]``, the decode program writes ``N - 1``).

**What the commit writes** (decision D3: only rows a later reader can see):

- SWA rows of the last 127 positions of each piece, per encoder layer, and
  of the piece's decoder rows among them, per decoder layer. A later reader
  of SWA row ``q`` reads at a position ``p <= q + 127``: the next chunk of
  the request (its first rows read back to ``end - 127``), the decode
  program's row ``N - 1`` (``[N - 128, N - 1]``), a verify or draft row.
  SWA is not prefix-cached: a hit replays its last 128 tokens and clips
  their windows at the replay start; preemption recomputes. Rows a piece
  writes but no later reader sees are left as they were (the stock writes
  every row).
- the draft SWA rows of the draft context rows;
- every compressed record and index key of a non-replayed row (records are
  prefix-cached and read by every later row);
- the compressor ring rows of the last 8 positions of each piece (replay
  rows included).

:class:`Window` carries the plan; :meth:`Window.descriptor` its per-piece
SMEM table (:data:`FIELDS`), :meth:`Window.positions` and friends the
per-row tables, and :func:`pool_tables` the page tables bound to vLLM's
pool.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import numpy as np

from vllm_torchtpu.megakernel.deepseek_v41.kernels.prefill_window import (
    BLOCK_TOKENS,
    FIELD,
    FIELDS,
    RING_ROWS,
    SLOTS,
    SWA_COLUMNS,
    SWA_PAGE,
    key_pages,
)
from vllm_torchtpu.megakernel.program import RequestInput

WINDOWS = (512, 1024, 2048, 4096, 8192)
DECODER_BUCKETS = (128, 256, 512, 1024, 2048)
ALIGN = 16  # window rows: every piece starts at a multiple
RANKS = 8
SWA_WINDOW = 128  # SWA keys of a row: positions [p - 127, p]; replay rows
RATIOS = (2, 1)
FIELDS_PER_RATIO = ("lo", "hi", "shift", "pg", "pn", "pb")


def _round_up(value: int, multiple: int) -> int:
    return -(-value // multiple) * multiple


@dataclasses.dataclass(frozen=True)
class PromptChunk:
    """The prompt side's rows of one request in a step: positions ``[start,
    end)``. ``request`` is the request's index in the step's batch;
    ``prompt_len`` the prompt tokens (CED's window), ``num_tokens`` the
    known tokens ``N`` (``end <= N - 1``: the decode program computes
    ``N - 1``); ``replay_start`` the SWA bounded replay start of a prefix
    hit (the hit minus 128, 0 without one), the first position of the
    request's first chunk after the hit."""

    request: int
    start: int
    end: int
    prompt_len: int
    num_tokens: int
    replay_start: int = 0

    def __post_init__(self):
        if not 0 <= self.start < self.end <= self.num_tokens - 1:
            raise ValueError(
                f"rows [{self.start}, {self.end}) of {self.num_tokens} known tokens: "
                "the prompt side computes up to the next-to-last one"
            )
        if not 0 < self.prompt_len <= self.num_tokens:
            raise ValueError(f"prompt of {self.prompt_len} of {self.num_tokens} tokens")
        if not 0 <= self.replay_start <= self.start:
            raise ValueError(
                f"replay start {self.replay_start} past the chunk start {self.start}"
            )

    @property
    def decoder_start(self) -> int:
        return max(0, self.prompt_len - SWA_WINDOW, self.replay_start)


def prompt_rows(computed: int, scheduled: int, num_tokens: int) -> int:
    """Tokens the prompt side computes from ``computed`` in a split step: the
    known tokens before the last one (the runner's ``split_row``)."""
    if scheduled <= 0:
        return 0
    return max(min(computed + scheduled, num_tokens - 1) - computed, 0)


def prompt_chunks(requests: Sequence[RequestInput]) -> list[PromptChunk]:
    """The step's prompt-side chunks from the runner's requests as the split
    step hands them (``computed``, ``scheduled`` the scheduler's); a request
    with no row before its last known token has none. A request resumed at
    its SWA bounded replay start after a prefix hit carries it in
    ``replay_start`` (-1: none)."""
    out = []
    for i, request in enumerate(requests):
        rows = prompt_rows(request.computed, request.scheduled, request.num_tokens)
        if not rows:
            continue
        out.append(
            PromptChunk(
                request=i,
                start=request.computed,
                end=request.computed + rows,
                prompt_len=request.num_prompt_tokens,
                num_tokens=request.num_tokens,
                replay_start=max(int(request.replay_start), 0),
            )
        )
    return out


@dataclasses.dataclass(frozen=True)
class Piece:
    """Positions ``[start, end)`` of one chunk, run in one window."""

    request: int
    start: int
    end: int
    prompt_len: int
    num_tokens: int
    replay_start: int = 0

    @property
    def length(self) -> int:
        return self.end - self.start

    @property
    def rows(self) -> int:
        """Window rows taken, padding to the next piece's aligned start."""
        return _round_up(self.length, ALIGN)

    @property
    def decoder_start(self) -> int:
        return max(0, self.prompt_len - SWA_WINDOW, self.replay_start)

    @property
    def decoder_first(self) -> int:
        return max(self.start, self.decoder_start)

    @property
    def decoder_length(self) -> int:
        return max(0, self.end - self.decoder_first)

    @property
    def decoder_rows(self) -> int:
        """Decoder-block rows taken (aligned like the window's)."""
        return _round_up(self.decoder_length, ALIGN)

    @property
    def draft_first(self) -> int:
        return max(self.start, self.num_tokens - SWA_WINDOW)

    @property
    def draft_length(self) -> int:
        return max(0, self.end - self.draft_first)

    @property
    def replay_end(self) -> int:
        return self.replay_start + SWA_WINDOW if self.replay_start > 0 else 0

    @property
    def swa_first(self) -> int:
        return max(self.start, self.end - (SWA_WINDOW - 1))

    @property
    def decoder_swa_first(self) -> int:
        return max(self.decoder_first, self.swa_first)

    @property
    def ring_first(self) -> int:
        return max(self.start, self.end - RING_ROWS)

    @property
    def final(self) -> bool:
        return self.end == self.num_tokens - 1

    def replayed(self, position: int) -> bool:
        """Whether row ``position`` is a prefix-hit replay row (it rewrites
        SWA and ring rows, never records or index keys)."""
        return self.replay_start > 0 and self.replay_start <= position < self.replay_end

    @property
    def first_emitting(self) -> int:
        """First position past the replay rows (the stock ``_replayed``)."""
        return max(self.start, self.replay_end)

    def records(self, ratio: int) -> tuple[int, int]:
        """``[lo, hi)``: the record ids (and index keys) this piece emits."""
        lo, hi = self.first_emitting // ratio, self.end // ratio
        return lo, max(lo, hi)

    def key_pages(self, ratio: int) -> tuple[int, int]:
        """``(pg, pn)``: the first pool page of the emitted ids and the
        pages they touch (``BLOCK_TOKENS / ratio`` ids a page). The indexer
        reads pages below ``pg`` from the pool, the others from the window:
        without ids every visible page is the pool's."""
        per = BLOCK_TOKENS // ratio
        lo, hi = self.records(ratio)
        if hi <= lo:
            return -(-lo // per), 0
        return lo // per, -(-hi // per) - lo // per

    def record_positions(self, ratio: int) -> np.ndarray:
        """Positions whose compressed record (and index key) this piece
        commits: complete groups of ``ratio`` rows, not replayed."""
        p = np.arange(self.start, self.end)
        keep = (p % ratio == ratio - 1) & ~(
            (self.replay_start > 0) & (p >= self.replay_start) & (p < self.replay_end)
        )
        return p[keep]


def plan_pieces(
    chunk: PromptChunk, largest: int, max_decoder: int = DECODER_BUCKETS[-1]
) -> list[Piece]:
    """Split ``chunk`` into pieces of at most ``largest`` rows and at most
    ``max_decoder`` decoder rows each (a resumed request's decoder rows can
    pass 127: every row at or past ``prompt_len - 128``). Consecutive pieces
    must run in consecutive windows."""
    out = []
    start = chunk.start
    first = chunk.decoder_start
    while start < chunk.end:
        end = min(start + largest, chunk.end)
        if end - max(start, first) > max_decoder:
            end = max(start, first) + max_decoder
        out.append(
            Piece(
                chunk.request,
                start,
                end,
                chunk.prompt_len,
                chunk.num_tokens,
                chunk.replay_start,
            )
        )
        start = end
    return out


@dataclasses.dataclass(frozen=True)
class Window:
    """One packed window: ``size`` rows (a compiled window), ``pieces`` at
    ``offsets``; ``decoder_size`` rows of the decoder block (a compiled
    bucket, 0: no decoder rows) with each piece's decoder rows at
    ``decoder_offsets``."""

    size: int
    pieces: tuple[Piece, ...]
    offsets: tuple[int, ...]
    decoder_size: int
    decoder_offsets: tuple[int, ...]

    def __post_init__(self):
        if len(self.pieces) > SLOTS:
            raise ValueError(f"{len(self.pieces)} pieces exceed {SLOTS} slots")
        if self.size % (RANKS * ALIGN):
            raise ValueError(f"window {self.size} is not {RANKS} aligned stripes")
        end = 0
        for piece, offset in zip(self.pieces, self.offsets, strict=True):
            if offset % ALIGN or offset < end:
                raise ValueError(f"piece offset {offset} overlaps or is unaligned")
            end = offset + piece.length
        if end > self.size:
            raise ValueError(f"pieces end at {end}, past the {self.size}-row window")
        end = 0
        for piece, offset in zip(self.pieces, self.decoder_offsets, strict=True):
            if piece.decoder_length and (offset % ALIGN or offset < end):
                raise ValueError(f"decoder offset {offset} overlaps or is unaligned")
            end = offset + piece.decoder_length if piece.decoder_length else end
        if end > self.decoder_size:
            raise ValueError(f"decoder rows end at {end}, past {self.decoder_size}")
        if len({p.request for p in self.pieces}) != len(self.pieces):
            raise ValueError("a request has two pieces in one window")

    @property
    def stripe_rows(self) -> int:
        """Window rows each rank owns (rank ``k``: ``[k * stripe_rows, ..)``)."""
        return self.size // RANKS

    @property
    def rows(self) -> int:
        """Real rows (padding excluded)."""
        return sum(p.length for p in self.pieces)

    def spans(self, decoder: bool = False) -> np.ndarray:
        """The window rows that hold a row of a piece (``decoder``: rows of
        the decoder block), ``[2 * SLOTS]`` int32: per piece slot ``[first,
        end)`` (0, 0 without rows). Pieces start at aligned rows, so padding
        sits between them as well as after the last."""
        out = np.zeros((SLOTS, 2), np.int32)
        for i, (piece, offset, doff) in enumerate(
            zip(self.pieces, self.offsets, self.decoder_offsets)
        ):
            first, n = (
                (doff, piece.decoder_length) if decoder else (offset, piece.length)
            )
            if n:
                out[i] = first, first + n
        return out.reshape(-1)

    def descriptor(
        self, ring_base: Sequence[int] | np.ndarray | None = None
    ) -> np.ndarray:
        """The per-piece table ``[len(FIELDS), SLOTS]`` int32 (SMEM);
        ``ring_base`` each piece's ring record 0 (:func:`pool_tables`)."""
        out = np.zeros((len(FIELDS), SLOTS), np.int32)
        pages = dict.fromkeys(RATIOS, 0)
        for i, (piece, offset, doff) in enumerate(
            zip(self.pieces, self.offsets, self.decoder_offsets)
        ):
            for r in RATIOS:
                lo, hi = piece.records(r)
                pg, pn = piece.key_pages(r)
                out[FIELD[f"lo{r}"], i] = lo
                out[FIELD[f"hi{r}"], i] = hi
                out[FIELD[f"shift{r}"], i] = piece.start // r - offset // r
                out[FIELD[f"pg{r}"], i] = pg
                out[FIELD[f"pn{r}"], i] = pn
                out[FIELD[f"pb{r}"], i] = pages[r]
                pages[r] += pn
            if ring_base is not None:
                out[FIELD["ring_base"], i] = ring_base[i]
            values = {
                "offset": offset,
                "length": piece.length,
                "start": piece.start,
                "prompt_len": piece.prompt_len,
                "num_tokens": piece.num_tokens,
                "window_start": piece.replay_start,
                "replay_end": piece.replay_end,
                "decoder_start": piece.decoder_start,
                "decoder_offset": doff,
                "decoder_length": piece.decoder_length,
                "decoder_first": piece.decoder_first,
                "draft_first": piece.draft_first,
                "swa_first": piece.swa_first,
                "decoder_swa_first": piece.decoder_swa_first,
                "ring_first": piece.ring_first,
                "final": int(piece.final),
            }
            for name, value in values.items():
                out[FIELD[name], i] = value
        for r in RATIOS:
            if pages[r] > key_pages(self.size):
                raise ValueError(f"{pages[r]} key pages exceed the window's")
        return out

    def positions(self) -> np.ndarray:
        """Each window row's position ``[size]`` int32 (-1: padding)."""
        out = np.full(self.size, -1, np.int32)
        for piece, offset in zip(self.pieces, self.offsets):
            out[offset : offset + piece.length] = np.arange(piece.start, piece.end)
        return out

    def row_slots(self) -> np.ndarray:
        """Each window row's piece slot ``[size]`` int32 (-1: padding)."""
        out = np.full(self.size, -1, np.int32)
        for i, (piece, offset) in enumerate(zip(self.pieces, self.offsets)):
            out[offset : offset + piece.length] = i
        return out

    def decoder_rows(self) -> np.ndarray:
        """Each decoder-block row's window row ``[decoder_size]`` int32 (-1:
        padding): the decoder op gathers its input rows from the encoder's
        output by this table."""
        out = np.full(self.decoder_size, -1, np.int32)
        for piece, offset, doff in zip(self.pieces, self.offsets, self.decoder_offsets):
            n = piece.decoder_length
            if n:
                first = offset + piece.decoder_first - piece.start
                out[doff : doff + n] = np.arange(first, first + n)
        return out

    def decoder_slots(self) -> np.ndarray:
        """Each decoder-block row's piece slot ``[decoder_size]`` (-1: padding)."""
        rows = self.decoder_rows()
        return np.where(rows >= 0, self.row_slots()[np.maximum(rows, 0)], -1).astype(
            np.int32
        )

    def decoder_positions(self) -> np.ndarray:
        """Each decoder-block row's position ``[decoder_size]`` (-1: padding)."""
        rows = self.decoder_rows()
        return np.where(rows >= 0, self.positions()[np.maximum(rows, 0)], -1).astype(
            np.int32
        )

    def segments(self, rank: int) -> list[tuple[int, int, int, int]]:
        """Rank ``rank``'s stripe cut at piece edges: ``(slot, first window
        row, rows, first position)`` of every run of one piece's rows in it
        (padding rows left out)."""
        lo, hi = rank * self.stripe_rows, (rank + 1) * self.stripe_rows
        out = []
        for i, (piece, offset) in enumerate(zip(self.pieces, self.offsets)):
            a, b = max(lo, offset), min(hi, offset + piece.length)
            if a < b:
                out.append((i, a, b - a, piece.start + a - offset))
        return out


def _smallest(sizes: Sequence[int], extent: int) -> int:
    return min(s for s in sizes if s >= extent)


def pack_windows(
    pieces: Sequence[Piece],
    windows: Sequence[int] = WINDOWS,
    slots: int = SLOTS,
    decoder_buckets: Sequence[int] = DECODER_BUCKETS,
) -> list[Window]:
    """Greedy, in order: ``pieces`` (one wave: at most one per request, each
    within the largest window and decoder bucket) into windows of at most
    ``slots`` pieces, each at an aligned offset, closing a window when the
    next piece would pass the largest window or decoder bucket."""
    largest, deepest = max(windows), max(decoder_buckets)
    out: list[Window] = []
    members: list[tuple[Piece, int, int]] = []
    offset = decoder = 0

    def close():
        extent = members[-1][1] + members[-1][0].length
        dec = [d + p.decoder_length for p, _, d in members if p.decoder_length]
        out.append(
            Window(
                size=_smallest(windows, extent),
                pieces=tuple(p for p, _, _ in members),
                offsets=tuple(o for _, o, _ in members),
                decoder_size=_smallest(decoder_buckets, max(dec)) if dec else 0,
                decoder_offsets=tuple(d for _, _, d in members),
            )
        )

    for piece in pieces:
        if piece.length > largest or piece.decoder_length > deepest:
            raise ValueError(
                f"piece of {piece.length} rows ({piece.decoder_length} decoder rows) "
                f"is larger than the {largest}-row window or {deepest}-row bucket"
            )
        if members and (
            len(members) == slots
            or offset + piece.length > largest
            or (piece.decoder_length and decoder + piece.decoder_length > deepest)
        ):
            close()
            members, offset, decoder = [], 0, 0
        members.append((piece, offset, decoder))
        offset += piece.rows
        decoder += piece.decoder_rows
    if members:
        close()
    return out


def step_windows(
    chunks: Sequence[PromptChunk],
    windows: Sequence[int] = WINDOWS,
    slots: int = SLOTS,
    decoder_buckets: Sequence[int] = DECODER_BUCKETS,
) -> list[Window]:
    """The windows of one step's prompt chunks, in run order: each chunk
    split by :func:`plan_pieces`, the ``i``-th pieces of all chunks packed
    as wave ``i`` (so a request's later piece runs in a later window)."""
    if len({c.request for c in chunks}) != len(chunks):
        raise ValueError("one chunk per request")
    planned = [plan_pieces(c, max(windows), max(decoder_buckets)) for c in chunks]
    out: list[Window] = []
    for wave in range(max((len(p) for p in planned), default=0)):
        pieces = [p[wave] for p in planned if wave < len(p)]
        out += pack_windows(pieces, windows, slots, decoder_buckets)
    return out


# -- tables bound to vLLM's pool ---------------------------------------------


@dataclasses.dataclass(frozen=True)
class SwaLayer:
    """Where one SWA layer's pages sit: page unit of block ``k`` of its KV
    group's table is ``k * stride + offset`` (``step_bindings.swa_units``)."""

    group: int
    stride: int
    offset: int


def _units(
    window: Window,
    layer: SwaLayer,
    tables: Sequence[Sequence[np.ndarray]],
    first_page,
) -> np.ndarray:
    """``[SLOTS, SWA_COLUMNS]`` units of logical pages ``first_page(piece)``
    on (0, the null page, past the request's table or an empty slot)."""
    out = np.zeros((SLOTS, SWA_COLUMNS), np.int64)
    for i, piece in enumerate(window.pieces):
        table = np.asarray(tables[piece.request][layer.group])
        page = first_page(piece)
        for c in range(SWA_COLUMNS):
            if 0 <= page + c < table.size:
                out[i, c] = int(table[page + c]) * layer.stride + layer.offset
    return out


def swa_read_page(piece: Piece) -> int:
    """Logical page of column 0 of a piece's SWA history table: the pages of
    ``[start - 127, start)`` (the pool rows its first rows read)."""
    return max(piece.start - (SWA_WINDOW - 1), 0) // SWA_PAGE


def swa_write_page(piece: Piece) -> int:
    """Logical page of column 0 of a piece's SWA commit table: the pages of
    ``[swa_first, end)`` (draft rows included)."""
    return piece.swa_first // SWA_PAGE


def pool_tables(
    window: Window,
    tables: Sequence[Sequence[np.ndarray]],
    swa_layers: Sequence[SwaLayer],
    draft_layers: Sequence[SwaLayer] = (),
    *,
    record_group: int,
    ring_group: int,
    block_columns: int,
    ring_base=None,
) -> dict[str, np.ndarray]:
    """The window's page tables (int32, SMEM) from each request's block-table
    rows ``tables[request][group]``:

    - ``swa_read`` ``[layers, SLOTS, 3]``: the pool units of every layer's
      SWA pages from :func:`swa_read_page` on (the history before a piece);
    - ``swa_write`` ``[layers, SLOTS, 3]`` and ``draft_write`` ``[3, SLOTS,
      3]``: the units from :func:`swa_write_page` on (the committed rows);
    - ``blocks`` ``[SLOTS, block_columns]``: each piece's compressed-group
      blocks (records, scales and index-key pages of both ratios);
    - ``ring_base`` ``[SLOTS]``: each piece's ring record 0
      (``ring_base(block)`` of its ring group's first block, e.g.
      ``stack.BoundPool.ring_base``; the block id itself when None)."""
    out = {
        "swa_read": np.stack(
            [_units(window, layer, tables, swa_read_page) for layer in swa_layers]
        ),
        "swa_write": np.stack(
            [_units(window, layer, tables, swa_write_page) for layer in swa_layers]
        ),
    }
    if draft_layers:
        out["draft_write"] = np.stack(
            [_units(window, layer, tables, swa_write_page) for layer in draft_layers]
        )
    blocks = np.zeros((SLOTS, block_columns), np.int64)
    rings = np.zeros(SLOTS, np.int64)
    for i, piece in enumerate(window.pieces):
        row = np.asarray(tables[piece.request][record_group])[:block_columns]
        blocks[i, : row.size] = row
        block = int(np.asarray(tables[piece.request][ring_group])[0])
        rings[i] = ring_base(block) if ring_base is not None else block
    out["blocks"], out["ring_base"] = blocks, rings
    for name, value in out.items():
        if value.max(initial=0) >= 2**31:
            raise ValueError(f"{name} exceeds int32")
        out[name] = value.astype(np.int32)
    return out
