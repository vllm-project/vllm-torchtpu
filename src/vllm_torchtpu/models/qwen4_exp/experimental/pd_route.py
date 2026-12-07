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
"""Routed Stage-3 spans for a staged TP>1 Qwen decode (QWEN4_EXP_PD_ROUTED_DST).

Today a TP1 pipeline producer sends every page to every decode rank (pd_staging,
"the producer broadcasts each span to every decode unit"): 8 copies per decode
host, of which a rank reads about a third. Routed, each decode rank receives
only what its staged repack reads, into its own dense compact staging space:

- main KV: the 512-token runs of its main-KV DCP slice (both KV heads stay in
  each 1,024-byte row: they are byte-interleaved within the row's 32-bit
  words, so a head is not a byte span). Slice ``d`` goes to every rank with
  ``rank % dcp == d``, at compact row ``entry * block + t % block``;
- compressed keys: every page's live rows, to every rank (compact, dense);
- GDN state: its own value heads' SSM rows (contiguous 64 KiB per head) plus
  the whole conv state;
- raw ring and PLE state: the first ``min(producer block, decode block)`` rows,
  which is all the repack copies.

This module is the contract both legs derive their addresses from: the
producer's byte spans (destination offsets in the rank-local request-global
space, ``dst_space_version=1``) and the decode's staging page counts, prefix
clips and repack source rows. Raiden's planner requires each destination
rank's coverage to be dense, with only its final destination block partial,
and one destination page list per tag for all ranks: every slice is padded to
the longest slice with copies of producer rows the repack never reads.
"""

import dataclasses
import functools
import math

import numpy as np

ROW_BYTES = 1024  # one [4 sublanes, 256 lanes] FP8 row of the pooled carriers


@dataclasses.dataclass(frozen=True)
class RouteGeometry:
    """What both legs must agree on (it is part of the layout fingerprint)."""

    tp: int  # decode TP workers (destination units, tp_rank order)
    dcp: int  # decode main-KV DCP degree
    dst_block: int  # decode manager block: the DCP run length in tokens
    src_block: int  # producer page tokens
    ratio: int  # indexer compress ratio (a compressed pair covers 2 * ratio tokens)
    ssm_rows_src: int  # producer GDN page: SSM rows (all value heads)
    conv_rows_src: int  # producer GDN page: conv rows (all channels)
    ssm_rows_dst: int  # one decode rank's SSM rows (its value heads)
    stage_rows: int = 256  # rows per compact staging page

    def __post_init__(self):
        if self.tp <= 0 or self.dcp <= 0 or self.tp % self.dcp:
            raise ValueError(
                f"routed decode needs dcp | tp, got tp={self.tp} dcp={self.dcp}"
            )
        if self.ssm_rows_dst * self.tp != self.ssm_rows_src:
            raise ValueError(
                "routed GDN state needs each rank's value heads to fill whole rows: "
                f"{self.tp} x {self.ssm_rows_dst} != {self.ssm_rows_src}"
            )
        if self.src_block % (2 * self.ratio):
            raise ValueError("a producer page must hold whole compressed pairs")
        if self.prefix_rows % self.stage_rows or self.gdn_rows % self.stage_rows:
            raise ValueError("ring/PLE and GDN extents must be whole staging pages")

    @property
    def entry(self) -> int:
        """Tokens of one decode main-KV table entry (D x B)."""
        return self.dcp * self.dst_block

    @property
    def pairs_per_src_page(self) -> int:
        return self.src_block // (2 * self.ratio)

    @property
    def prefix_rows(self) -> int:
        """Rows of a ring / PLE page the repack copies."""
        return min(self.src_block, self.dst_block)

    @property
    def gdn_rows(self) -> int:
        return self.ssm_rows_dst + self.conv_rows_src

    def ranks_of_slice(self, d: int) -> list[int]:
        if 0 <= d < self.dcp:
            return list(range(d, self.tp, self.dcp))
        return []

    def key(self) -> list[int]:
        return [
            self.tp,
            self.dcp,
            self.dst_block,
            self.src_block,
            self.ratio,
            self.ssm_rows_src,
            self.conv_rows_src,
            self.ssm_rows_dst,
            self.stage_rows,
        ]


def parse_route_env(value: str | None) -> tuple[int, int, int] | None:
    """``"<decode tp>,<decode dcp>,<decode block>"`` or empty (routing off).

    ``":"`` separates too: the recipes' comma-separated ``*_EXTRA_SERVER_ENV``
    lists cannot carry a comma inside a value.
    """
    value = (value or "").strip()
    if not value:
        return None
    parts = [int(x) for x in value.replace(":", ",").split(",")]
    if len(parts) != 3 or min(parts) <= 0:
        raise ValueError(
            f"QWEN4_EXP_PD_ROUTED_DST must be 'tp,dcp,block', got {value!r}"
        )
    return parts[0], parts[1], parts[2]


# --- extents --------------------------------------------------------------------


def slice_rows(num_tokens: int, g: RouteGeometry, d: int) -> int:
    """Tokens of main-KV DCP slice ``d`` in ``[0, num_tokens)``."""
    b, dcp = g.dst_block, g.dcp
    runs = -(-num_tokens // b)
    if runs <= d:
        return 0
    count = 1 + (runs - 1 - d) // dcp
    last_k = d + (count - 1) * dcp
    if last_k == runs - 1:
        return (count - 1 - last_k) * b + num_tokens
    return count * b


def main_rows(num_tokens: int, g: RouteGeometry) -> int:
    """Every rank's main-KV compact extent: the longest slice."""
    # Blocks are round-robin assigned to slices d = k % dcp, so slice 0
    # always receives at least as many tokens as every other slice.
    return slice_rows(num_tokens, g, 0)


def compressed_rows(num_src_pages: int, g: RouteGeometry) -> int:
    return num_src_pages * g.pairs_per_src_page


def skip_rows(kind: str, skip_tokens: int, g: RouteGeometry) -> int:
    """Compact rows a prefix-aware load leaves out (its decode-local prefix)."""
    if not skip_tokens:
        return 0
    if skip_tokens % g.entry or skip_tokens % (2 * g.ratio):
        raise ValueError(
            f"routed prefix {skip_tokens} is not on a {g.entry}-token entry"
        )
    rows = {
        "main": skip_tokens // g.dcp,
        "compressed": skip_tokens // (2 * g.ratio),
    }.get(kind, 0)
    if rows % g.stage_rows:
        raise ValueError(
            f"routed prefix {skip_tokens} clips {kind} at row {rows}, not a "
            f"{g.stage_rows}-row staging page"
        )
    return rows


def extent_rows(
    kind: str, num_tokens: int, num_src_pages: int, g: RouteGeometry
) -> int:
    if kind == "main":
        return main_rows(num_tokens, g)
    if kind == "compressed":
        return compressed_rows(num_src_pages, g)
    if kind == "gdn":
        return g.gdn_rows
    if kind in ("ring", "ple"):
        return g.prefix_rows
    raise ValueError(f"no routed extent for cache kind {kind}")


def staging_pages(
    kind: str, num_tokens: int, num_src_pages: int, skip_tokens: int, g: RouteGeometry
) -> int:
    """Compact staging pages one owner of ``kind`` takes for a load
    (equal on all ranks)."""
    rows = extent_rows(kind, num_tokens, num_src_pages, g) - skip_rows(
        kind, skip_tokens, g
    )
    if rows <= 0:
        raise ValueError("A prefix-aware load must leave every group a suffix")
    return math.ceil(rows / g.stage_rows)


# --- producer spans --------------------------------------------------------------
# (src page ordinal, src byte offset, dst byte offset, bytes, dst unit or None)
Span = tuple[int, int, int, int, int | None]


def _main_spans(num_tokens: int, g: RouteGeometry) -> list[Span]:
    rb, P, B, dcp, tp = ROW_BYTES, g.src_block, g.dst_block, g.dcp, g.tp
    runs = -(-num_tokens // B)
    common = slice_rows(num_tokens, g, 0)
    if B <= P:
        step_t = dcp * B
        B_rb = B * rb
        lim = P - B
        spans: list[Span] = []
        for d in range(dcp):
            n_runs = (runs - 1 - d) // dcp + 1 if d < runs else 0
            d_B = d * B
            if n_runs:
                full_runs = n_runs - 1
                last_t = d_B + full_runs * step_t
                if last_t + B <= num_tokens:
                    full_runs = n_runs
                    pos = n_runs * B
                    has_tail = False
                else:
                    tail_delta = num_tokens - last_t
                    pos = full_runs * B + tail_delta
                    has_tail = True
                t = d_B
                do = 0
                if tp == dcp:
                    for _ in range(full_runs):
                        pg = t // P
                        off = t - pg * P
                        so = off * rb
                        if off <= lim:
                            spans += ((pg, so, do, B_rb, d),)
                        else:
                            n1 = (P - off) * rb
                            spans += (
                                (pg, so, do, n1, d),
                                (pg + 1, 0, do + n1, B_rb - n1, d),
                            )
                        t += step_t
                        do += B_rb
                    if has_tail:
                        pg = last_t // P
                        off = last_t - pg * P
                        so = off * rb
                        if off + tail_delta <= P:
                            spans += ((pg, so, do, tail_delta * rb, d),)
                        else:
                            n1 = (P - off) * rb
                            spans += (
                                (pg, so, do, n1, d),
                                (pg + 1, 0, do + n1, tail_delta * rb - n1, d),
                            )
                elif tp == 2 * dcp:
                    u1 = d + dcp
                    for _ in range(full_runs):
                        pg = t // P
                        off = t - pg * P
                        so = off * rb
                        if off <= lim:
                            spans += (
                                (pg, so, do, B_rb, d),
                                (pg, so, do, B_rb, u1),
                            )
                        else:
                            n1 = (P - off) * rb
                            do2 = do + n1
                            n2 = B_rb - n1
                            spans += (
                                (pg, so, do, n1, d),
                                (pg, so, do, n1, u1),
                                (pg + 1, 0, do2, n2, d),
                                (pg + 1, 0, do2, n2, u1),
                            )
                        t += step_t
                        do += B_rb
                    if has_tail:
                        pg = last_t // P
                        off = last_t - pg * P
                        so = off * rb
                        if off + tail_delta <= P:
                            n = tail_delta * rb
                            spans += ((pg, so, do, n, d), (pg, so, do, n, u1))
                        else:
                            n1 = (P - off) * rb
                            do2 = do + n1
                            n2 = tail_delta * rb - n1
                            spans += (
                                (pg, so, do, n1, d),
                                (pg, so, do, n1, u1),
                                (pg + 1, 0, do2, n2, d),
                                (pg + 1, 0, do2, n2, u1),
                            )
                else:
                    units = range(d, tp, dcp)
                    for _ in range(full_runs):
                        pg = t // P
                        off = t - pg * P
                        so = off * rb
                        if off <= lim:
                            spans += [(pg, so, do, B_rb, u) for u in units]
                        else:
                            n1 = (P - off) * rb
                            do2 = do + n1
                            n2 = B_rb - n1
                            spans += [(pg, so, do, n1, u) for u in units]
                            spans += [(pg + 1, 0, do2, n2, u) for u in units]
                        t += step_t
                        do += B_rb
                    if has_tail:
                        pg = last_t // P
                        off = last_t - pg * P
                        so = off * rb
                        if off + tail_delta <= P:
                            n = tail_delta * rb
                            spans += [(pg, so, do, n, u) for u in units]
                        else:
                            n1 = (P - off) * rb
                            do2 = do + n1
                            n2 = tail_delta * rb - n1
                            spans += [(pg, so, do, n1, u) for u in units]
                            spans += [(pg + 1, 0, do2, n2, u) for u in units]
            else:
                pos = 0
            # Pad to the common extent with producer rows nothing reads: one
            # destination page list per tag serves every rank, and Raiden only
            # accepts a partial final destination block.
            pad = common - pos
            if pad:
                if pad > P:
                    raise ValueError("routed main-KV padding exceeds one producer page")
                do = pos * rb
                n = pad * rb
                if tp == dcp:
                    spans += ((0, 0, do, n, d),)
                elif tp == 2 * dcp:
                    spans += ((0, 0, do, n, d), (0, 0, do, n, d + dcp))
                else:
                    spans += [(0, 0, do, n, u) for u in range(d, tp, dcp)]
        return spans

    spans = []
    append_span = spans.append
    ranks_of_slice = g.ranks_of_slice
    for d in range(dcp):
        units = ranks_of_slice(d)
        pos = 0
        if len(units) == 1:
            u0 = units[0]
            for k in range(d, runs, dcp):
                t = k * B
                end = t + B
                if end > num_tokens:
                    end = num_tokens
                while t < end:
                    page = t // P
                    page_end = (page + 1) * P
                    stop = end if end < page_end else page_end
                    delta = stop - t
                    append_span((page, (t - page * P) * rb, pos * rb, delta * rb, u0))
                    pos += delta
                    t = stop
            # Pad to the common extent with producer rows nothing reads: one
            # destination page list per tag serves every rank, and Raiden only
            # accepts a partial final destination block.
            pad = common - pos
            if pad:
                if pad > P:
                    raise ValueError("routed main-KV padding exceeds one producer page")
                append_span((0, 0, pos * rb, pad * rb, u0))
        else:
            for k in range(d, runs, dcp):
                t = k * B
                end = t + B
                if end > num_tokens:
                    end = num_tokens
                while t < end:
                    page = t // P
                    page_end = (page + 1) * P
                    stop = end if end < page_end else page_end
                    delta = stop - t
                    so = (t - page * P) * rb
                    do = pos * rb
                    n = delta * rb
                    for u in units:
                        append_span((page, so, do, n, u))
                    pos += delta
                    t = stop
            pad = common - pos
            if pad:
                if pad > P:
                    raise ValueError("routed main-KV padding exceeds one producer page")
                do = pos * rb
                n = pad * rb
                for u in units:
                    append_span((0, 0, do, n, u))
    return spans


@functools.lru_cache(maxsize=4096)
def _producer_spans_cached(
    kind: str, num_tokens: int, num_src_pages: int, g: RouteGeometry
) -> tuple[Span, ...]:
    rb = ROW_BYTES
    if kind == "main":
        return tuple(_main_spans(num_tokens, g))
    if kind == "compressed":
        n = g.pairs_per_src_page * rb
        return tuple([(i, 0, i * n, n, None) for i in range(num_src_pages)])
    if kind == "gdn":
        spans: list[Span] = [
            (0, r * g.ssm_rows_dst * rb, 0, g.ssm_rows_dst * rb, r) for r in range(g.tp)
        ]
        spans.append(
            (0, g.ssm_rows_src * rb, g.ssm_rows_dst * rb, g.conv_rows_src * rb, None)
        )
        return tuple(spans)
    if kind in ("ring", "ple"):
        return ((0, 0, 0, g.prefix_rows * rb, None),)
    raise ValueError(f"no routed spans for cache kind {kind}")


def producer_spans(
    kind: str, num_tokens: int, num_src_pages: int, g: RouteGeometry
) -> list[Span]:
    """Every span one producer owner declares for a load (all destination ranks)."""
    if kind == "main":
        nt, src_pages = int(num_tokens), 0
    elif kind == "compressed":
        nt, src_pages = 0, int(num_src_pages)
    elif kind in ("gdn", "ring", "ple"):
        nt, src_pages = 0, 0
    else:
        nt, src_pages = int(num_tokens), int(num_src_pages)
    return list(_producer_spans_cached(kind, nt, src_pages, g))


# --- decode repack source rows ----------------------------------------------------


@functools.lru_cache(maxsize=32)
def _stage_arange(stage_rows: int) -> np.ndarray:
    arr = np.arange(stage_rows, dtype=np.int64)
    arr.setflags(write=False)
    return arr


def _flat(pages, rows: np.ndarray, g: RouteGeometry) -> np.ndarray:
    pg = np.asarray(pages, dtype=np.int64)
    return pg[rows // g.stage_rows] * g.stage_rows + rows % g.stage_rows


def _flat_arange(pages, count: int, stage_rows: int) -> np.ndarray:
    if count <= 0:
        return np.empty(0, dtype=np.int64)
    pg = np.asarray(pages, dtype=np.int64)
    n_pg = (count + stage_rows - 1) // stage_rows
    if len(pg) < n_pg:
        raise IndexError(
            f"index {n_pg - 1} is out of bounds for axis 0 with size {len(pg)}"
        )
    out = (pg[:n_pg, None] * stage_rows + _stage_arange(stage_rows)).ravel()
    return out if count == n_pg * stage_rows else out[:count]


def main_src_rows(
    num_tokens: int, skip_tokens: int, rank: int, pages, g: RouteGeometry
):
    """(staging row, compact row) of every token ``rank`` keeps from ``skip_tokens`` on,
    in the order ``pd_staging.main_rows_np`` lists them."""
    sr = skip_rows("main", skip_tokens, g)
    if skip_tokens < 0:
        t = np.arange(skip_tokens, num_tokens, dtype=np.int64)
        t = t[(t // g.dst_block) % g.dcp == rank % g.dcp]
        rows = (t // g.entry) * g.dst_block + t % g.dst_block - sr
        return _flat(pages, rows, g)
    if num_tokens <= skip_tokens:
        return np.empty(0, dtype=np.int64)
    count = slice_rows(num_tokens, g, rank % g.dcp) - sr
    return _flat_arange(pages, count, g.stage_rows)


def compressed_src_rows(
    num_tokens: int, skip_tokens: int, pages, g: RouteGeometry, rank=None
):
    """Staging row of every compressed pair from ``skip_tokens`` on, in the order
    ``pd_staging.compressed_rows_np`` lists them. ``rank`` (a decode TP rank, for
    compressed keys split under VLLM_TPU_QSA_COMPRESSED_DCP): only the pairs it
    owns, those of the ``dst_block``-token blocks ``b`` with ``b % dcp == rank %
    dcp``; every rank still receives every pair."""
    sr = skip_rows("compressed", skip_tokens, g)
    span = 2 * g.ratio
    pairs = math.ceil(math.ceil(num_tokens / g.ratio) / 2)
    start = skip_tokens // span
    if rank is None or g.dcp == 1:
        if skip_tokens >= 0:
            return _flat_arange(pages, pairs - start, g.stage_rows)
        index = np.arange(start, pairs, dtype=np.int64)
        return _flat(pages, index - sr, g)
    index = np.arange(start, pairs, dtype=np.int64)
    index = index[(index * span // g.dst_block) % g.dcp == rank % g.dcp]
    return _flat(pages, index - sr, g)


def prefix_src_rows(pages, g: RouteGeometry):
    return _flat_arange(pages, g.prefix_rows, g.stage_rows)


def unit_bytes(kind: str, num_tokens: int, num_src_pages: int, g: RouteGeometry) -> int:
    """Bytes one decode rank receives for one owner of ``kind`` (logging, tests)."""
    return extent_rows(kind, num_tokens, num_src_pages, g) * ROW_BYTES
