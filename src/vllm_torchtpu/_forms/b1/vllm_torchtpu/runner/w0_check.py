# SPDX-License-Identifier: Apache-2.0
"""q38 W0: the engine checks of the whole-step program (design section 8,
gates 3 to 5), host side.

- Gate 3, shadow steps: which eligible steps are shadow steps (the first 64,
  then every 512th), which carry a planted binding fault, and the
  verdict of a shadow step from the program's and the stock program's
  outputs: mixed rows and streams (largest row relative error over the live
  rows), logits top-1 agreement on the live rows (at least 98%), the sink
  (``sink_check``: exact on ids, set-equal on short contexts, overlap on the
  rest), and the written bytes per span class and region
  (``compare_spans`` stats: largest |W0 - stock| / largest |stock|, unequal
  words). The context lengths of the compared rows are logged, with counts
  above 32k and 100k tokens.
- Gate 4, read-back: which served steps read back (every 512th), and the
  verdict from checksums of page 0 and a sample of pages the step does not
  write, before and after the step, and of the written spans against the
  program's digest when it returns one.
- Gate 5: one executable across ranks, from the step model's compiled
  artifacts in vLLM's compile cache, all-gathered over the TP group; the
  line names the snap the program was lowered from and the snap Compare's
  bit-for-bit walk passed (L578).
- Design 4.2's compile check: the optimized-HLO dump holds the program in
  exactly one module (``one_executable``, for resource gate B's dump).
"""

from __future__ import annotations

import dataclasses
import glob
import hashlib
import os
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

SHADOW_FIRST = 64
SHADOW_EVERY = 512
READBACK_EVERY = 512
# Gate 3's numbers. Top-1: design 8 gate 3. Row error: v2 section 7's
# row_max_rel bound (L206 item 8, carried by L242). Written GDN state and the
# other GDN rows: gate 1's bounds (cmp-gdnserved: state 1.85e-4, rows 3.13e-3).
TOP1_MIN = 0.98
ROW_MAX_REL = 0.375
GDN_STATE_BOUND = 1.85e-4
GDN_ROWS_BOUND = 3.13e-3
# Written paired KV bytes (Ruling 131 L617): the largest e4m3fn code-step
# distance a shadow compare allows, and the largest share of a plane's
# compared bytes that may sit exactly one code off (a quarter, the lead's line
# until the first pod run's shares).
KV_CODE_STEPS = 1
KV_ONE_STEP_SHARE_MAX = 0.25
CTX_MARKS = (32_768, 100_000)
# Gate 3's planted binding faults (Ruling 125 L578), one control each that
# must fail: a wrong operand, a wrong table entry, a wrong address, a stale
# page. The end-state compare detects binding faults; composition rests on
# Compare's bit-for-bit walk of the snap that serves.
PLANT_KINDS = ("operand", "table", "address", "stale")
# A program from the token ids: the operand plant is a wrong PLE lookup id
# (its n-gram rows), and a fifth leaves layer 0's page of a request out.
TOKEN_PLANT_KINDS = (*PLANT_KINDS, "missing")


# Schedules ------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Schedule:
    """Shadow steps among eligible steps (0-based count ``k``): the first
    ``first``, then every ``every``-th (k = every, 2 * every, ...); from the
    ``plant``-th shadow step (1-based; 0 = none) the shadow steps carry one
    planted binding fault each (``kinds``); read-back on every
    ``readback``-th served step (1-based)."""

    first: int = SHADOW_FIRST
    every: int = SHADOW_EVERY
    readback: int = READBACK_EVERY
    plant: int = 0
    # 1: shadow steps run the step model's pieces as programs of their own
    # (front, table fill, program call) so each is timed apart (Ruling 132
    # L620); a second executable then holds the program.
    pieces: int = 0
    # 1: a refusal at or after arm raises (validation legs fail loudly); 0:
    # it disarms W0 and stock serves (Flash Ruling 193 L902).
    strict: int = 0
    # The planted kinds in order (the bind sets the token form's).
    kinds: tuple[str, ...] = PLANT_KINDS

    def shadow(self, k: int) -> bool:
        return k < self.first or (self.every > 0 and k % self.every == 0)

    def planted(self, shadow_index: int) -> str | None:
        """The binding fault planted on shadow step ``shadow_index``: the
        ``plant``-th and the ones after it carry one kind each (``kinds``)."""
        i = shadow_index - self.plant
        if self.plant <= 0 or not 0 <= i < len(self.kinds):
            return None
        return self.kinds[i]

    def readback_due(self, served: int) -> bool:
        return self.readback > 0 and served > 0 and served % self.readback == 0


def parse_options(raw: str) -> tuple[str, Schedule]:
    """``VLLM_TPU_W0``: ``mode[,key=value...]``; mode ``shadow`` or
    ``serve``, keys ``shadow_first``, ``shadow_every``, ``readback_every``,
    ``plant``, ``pieces``, ``strict`` (``strict`` alone is ``strict=1``).
    ``;`` separates options as ``,`` does (a recipe's comma-separated server
    environment cannot carry a comma). An empty or ``0`` value is ``off``."""
    parts = [p.strip() for p in raw.replace(";", ",").split(",") if p.strip()]
    if not parts or parts[0].lower() in ("0", "off", "false", "no", "none"):
        return "off", Schedule()
    mode = parts[0].lower()
    if mode not in ("shadow", "serve"):
        raise ValueError(f"VLLM_TPU_W0 mode {parts[0]!r}: expected shadow or serve")
    keys = {
        "shadow_first": "first",
        "shadow_every": "every",
        "readback_every": "readback",
        "plant": "plant",
        "pieces": "pieces",
        "strict": "strict",
    }
    kw: dict[str, int] = {}
    for p in parts[1:]:
        if p == "strict":
            kw["strict"] = 1
            continue
        k, sep, v = p.partition("=")
        if not sep or k not in keys:
            raise ValueError(
                f"VLLM_TPU_W0 option {p!r}: expected one of {sorted(keys)}=<int>"
            )
        n = int(v)
        if n < 0:
            raise ValueError(f"VLLM_TPU_W0 option {p!r}: negative")
        kw[keys[k]] = n
    return mode, Schedule(**kw)


# Gate 3 -------------------------------------------------------------------------------


# The compressed keys' and raw ring keys' bound on a shadow step (Flash Ruling
# 141 L672): each compared row's |W0 - stock|_2 at most this share of
# |stock|_2. A wrong row, page or owner, or a stale ring, reads about 1.4;
# rounding reads under 0.01. Any non-finite element fails; the tags are exact.
KEY_ROW_NORM_MAX = 1 / 8


def region_bounds(regions: Sequence[tuple[str, int, int]]) -> tuple[float, ...]:
    """Each named region's bound: the state region gate 1's state bound,
    every other region (conv window, log, log conv inputs) its rows bound."""
    return tuple(
        GDN_STATE_BOUND if name == "state" else GDN_ROWS_BOUND for name, _, _ in regions
    )


def row_max_rel(a: np.ndarray, b: np.ndarray, rows: int) -> float:
    """Largest over rows ``< rows`` of max |a - b| / max |b| (row-wise); a
    non-finite value in either gives inf."""
    if rows <= 0:
        return 0.0
    x = np.asarray(a[:rows], np.float64)
    y = np.asarray(b[:rows], np.float64)
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        return float("inf")
    diff = np.abs(x - y).max(axis=1)
    ref = np.maximum(np.abs(y).max(axis=1), 1e-30)
    return float((diff / ref).max())


def top1_agree(ta: np.ndarray, tb: np.ndarray, rows: int) -> float:
    if rows <= 0:
        return 1.0
    return float(np.mean(np.asarray(ta[:rows]) == np.asarray(tb[:rows])))


# Which side a shadow step's non-finite rows sit on (the FINITE line). Both
# sides take the same entry streams (the stock front's), so a non-finite
# entry row reaches both; stock non-finite where the program is too means the
# step's inputs are not valid for either; the program alone means a program
# fault on that input.
FINITE_ENTRY = "entry streams"
FINITE_BOTH = "both"
FINITE_PROGRAM = "program only"
FINITE_STOCK = "stock only"
FINITE_NEITHER = "neither"


def nonfinite_rows(a: np.ndarray, rows: int) -> np.ndarray:
    """The rows below ``rows`` of ``a`` holding a non-finite value."""
    x = np.asarray(a[:rows])
    if x.shape[0] == 0:
        return np.zeros(0, np.int64)
    x = x.reshape(x.shape[0], -1)
    return np.nonzero(~np.isfinite(x).all(axis=1))[0]


def flagged_rows(fin: np.ndarray, rows: int) -> np.ndarray:
    """The rows below ``rows`` an ex.fin write flags non-finite (lane 0 of
    [rows, 128], or flat flags)."""
    v = np.asarray(fin)
    flags = v[:, 0] if v.ndim == 2 else v.reshape(-1)
    return np.nonzero(flags[:rows])[0]


def e4m3_nan_codes(words: np.ndarray) -> int:
    """How many bytes of ``words`` are e4m3fn NaN codes (0x7F, 0xFF): the
    bytes a reader of the pool as fp8 KV takes as NaN."""
    b = np.ascontiguousarray(words).reshape(-1).view(np.uint8)
    return int(np.count_nonzero((b & 0x7F) == 0x7F))


def nonfinite_words(span: np.ndarray, regions: Sequence[tuple[int, int]]) -> list[int]:
    """Non-finite f32 words in each row range ``(lo, hi)`` of one span
    ([rows, words] int32)."""
    f = np.ascontiguousarray(span).view(np.float32)
    return [int(np.count_nonzero(~np.isfinite(f[lo:hi]))) for lo, hi in regions]


def finite_reading(entry: int, stock: int, program: int) -> str:
    """The side a step's non-finite rows sit on, from the live rows non-finite
    in the entry streams, on stock's side (mixed or streams) and on the
    program's (mixed, streams or ex.fin)."""
    if entry:
        return FINITE_ENTRY
    if stock and program:
        return FINITE_BOTH
    if program:
        return FINITE_PROGRAM
    if stock:
        return FINITE_STOCK
    return FINITE_NEITHER


def _runs(rows: np.ndarray, most: int = 4) -> str:
    """Row indices as runs (``0-3, 8``), the first ``most`` of them."""
    runs: list[list[int]] = []
    for r in np.asarray(rows).tolist():
        if runs and runs[-1][1] == r - 1:
            runs[-1][1] = r
        else:
            runs.append([r, r])
    text = ", ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in runs[:most])
    return text + (", ..." if len(runs) > most else "")


def finite_rows(
    sides: Sequence[tuple[str, np.ndarray]],
    flagged: np.ndarray | None,
    rows: int,
) -> dict[str, np.ndarray]:
    """For each named side (``entry streams``, ``stock mixed``, ``stock
    streams``, ``program mixed``, ``program streams``; host rows) the live
    rows of ``rows`` holding a non-finite value, then as ``program ex.fin``
    the rows the program's ex.fin flags (None: no rowfinite output)."""
    named = {name: nonfinite_rows(a, rows) for name, a in sides}
    if flagged is not None:
        named["program ex.fin"] = np.asarray(flagged)
    return named


def finite_line(
    sides: Sequence[tuple[str, np.ndarray]],
    flagged: np.ndarray | None,
    rows: int,
) -> tuple[str, str]:
    """The FINITE line's counts and its reading (``finite_text`` of
    ``finite_rows``)."""
    return finite_text(finite_rows(sides, flagged, rows), rows)


def finite_text(named: dict[str, np.ndarray], rows: int) -> tuple[str, str]:
    """The FINITE line's counts and its reading from ``finite_rows``: each
    side's rows with their first runs, and the side they sit on."""
    counts: dict[str, int] = {}
    parts = []
    for name, bad in named.items():
        counts[name] = int(bad.size)
        parts.append(
            f"{name} {bad.size}" + (f" (rows {_runs(bad)})" if bad.size else "")
        )
    stock = max(counts.get("stock mixed", 0), counts.get("stock streams", 0))
    program = max(
        counts.get("program mixed", 0),
        counts.get("program streams", 0),
        counts.get("program ex.fin", 0),
    )
    reading = finite_reading(counts.get("entry streams", 0), stock, program)
    return f"{', '.join(parts)} of {rows} live rows non-finite", reading


# Which live rows a shadow step is judged on (Flash Ruling 210 L968, Flash
# Ruling 213 L985). A live row whose entry stream (the stock front's, which
# both sides take) holds a non-finite value has invalid inputs. Its request is
# left out of the compare on both sides, its rows and its written state: the
# request's later rows read its earlier rows' keys and values, and the state
# it writes (GDN, KV rows, keys, rings) is computed from every row of its
# window. A request with finite entry streams that holds a row non-finite on
# both sides has no finite stock result to compare with: it is left out the
# same way under its own class, "both non-finite", counted and named apart
# from the pass and fail counts, and refuses nothing (expected in warm-up,
# whose pool is uninitialised past what the warm-up wrote; a served fault on
# a serving step). A step with no judged row is not judged. A row with finite
# entry streams non-finite on the program's side alone, or on stock's alone,
# refuses (``ROWS_PROGRAM_ONLY``, ``ROWS_STOCK_ONLY``).
ROWS_PROGRAM_ONLY = "rows_program_only"
ROWS_STOCK_ONLY = "rows_stock_only"
# The refusal class of a W0 step after which gate 4 reads page 0, the null
# block, changed (Flash Ruling 208 L961: no step writes it).
PAGE0_CHANGED = "page0"
# Serving requests left out that the standing readout names.
INPUT_NAMES_KEPT = 256
# Gate 3's columns, a shadow step's requests by class (Flash Ruling 213 L985).
# Only "judged and different" can refuse.
GATE3_EQUAL = "judged and equal"
GATE3_DIFFERENT = "judged and different"
GATE3_INVALID = "inputs invalid"
GATE3_BOTH = "both non-finite"
GATE3_COLUMNS = (GATE3_EQUAL, GATE3_DIFFERENT, GATE3_INVALID, GATE3_BOTH)


@dataclasses.dataclass(frozen=True)
class StepInputs:
    """A shadow step's live rows by the validity of their inputs and results:
    ``invalid`` the live rows whose entry stream holds a non-finite value,
    ``excluded`` the requests (batch indices) holding one, ``both`` the
    requests left out as both non-finite, ``judged`` the live rows of every
    other request, ``window`` rows a request."""

    live_rows: int
    window: int
    invalid: np.ndarray
    excluded: np.ndarray
    judged: np.ndarray
    both: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(0, np.int64))

    @property
    def unjudged(self) -> bool:
        return self.judged.size == 0

    @property
    def all_invalid(self) -> bool:
        """Every live request holds a row with a non-finite entry stream."""
        return self.excluded.size * self.window >= self.live_rows

    @property
    def left_out(self) -> np.ndarray:
        """The requests left out of the compare, of either class."""
        return np.union1d(self.excluded, self.both).astype(np.int64)


def step_inputs(invalid: np.ndarray, live_rows: int, window: int) -> StepInputs:
    """``StepInputs`` from the live rows whose entry stream is non-finite."""
    invalid = np.asarray(invalid, np.int64)
    excluded = np.unique(invalid // window)
    rows = np.arange(live_rows)
    judged = rows[~np.isin(rows // window, excluded)]
    return StepInputs(live_rows, window, invalid, excluded, judged)


def both_nonfinite(inputs: StepInputs, rows: np.ndarray) -> StepInputs:
    """``inputs`` with the requests of ``rows`` (rows with finite entry
    streams non-finite on both sides, ``judged_sides``'s third) left out as
    both non-finite."""
    both = np.setdiff1d(
        np.unique(np.asarray(rows, np.int64) // inputs.window), inputs.excluded
    ).astype(np.int64)
    judged = inputs.judged[~np.isin(inputs.judged // inputs.window, both)]
    return dataclasses.replace(inputs, both=both, judged=judged)


def gate3_counts(inputs: StepInputs, passed: bool | None) -> dict[str, int]:
    """A shadow step's requests in gate 3's columns. The judged requests are
    compared together, so the step's verdict (``passed``; None on a step with
    no verdict) places them all as equal or all as different."""
    judged = inputs.live_rows // inputs.window - int(inputs.left_out.size)
    return {
        GATE3_EQUAL: judged if passed is True else 0,
        GATE3_DIFFERENT: judged if passed is False else 0,
        GATE3_INVALID: int(inputs.excluded.size),
        GATE3_BOTH: int(inputs.both.size),
    }


def gate3_text(counts: dict[str, int]) -> str:
    """Gate 3's four columns as one field of a line."""
    return ", ".join(f"{c} {int(counts.get(c, 0))}" for c in GATE3_COLUMNS)


def judged_sides(
    bad: dict[str, np.ndarray], judged: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """From ``finite_rows``, the judged rows non-finite on the program's side
    alone (mixed, streams or ex.fin), on stock's alone (mixed or streams), and
    on both."""
    empty = np.zeros(0, np.int64)

    def union(names):
        got = [np.asarray(bad[n], np.int64) for n in names if n in bad]
        return np.union1d(empty, np.concatenate(got)) if got else empty

    program = np.intersect1d(
        judged, union(("program mixed", "program streams", "program ex.fin"))
    )
    stock = np.intersect1d(judged, union(("stock mixed", "stock streams")))
    return (
        np.setdiff1d(program, stock),
        np.setdiff1d(stock, program),
        np.intersect1d(program, stock),
    )


def rows_text(rows: np.ndarray) -> str:
    """Row indices as their first runs (``0-3, 8``)."""
    return _runs(rows)


def gdn_layers_nonfinite(
    stats: np.ndarray, layers: int, requests: int, live: int, regions: int
) -> tuple[list[int], list[int]]:
    """The GDN layers (ordinals in the program's order) whose written state
    is non-finite in some live request's span, from ``compare_spans`` stats
    (spans layer-major, ``requests`` a layer; stock's written words ``a``,
    the program's ``b``): on the program's side (a region's max |b| lane
    inf), and on stock's side alone (a region's max |a - b| lane inf with
    the program's side finite). A layer's state is written from its input
    rows and the state it reads, so the first layer on the program's side
    bounds where its rows first went non-finite."""
    s = np.asarray(stats, np.float64)[: layers * requests]
    s = s.reshape(layers, requests, -1)[:, :live]
    diff = s[..., [4 * r for r in range(regions)]]
    ref = s[..., [4 * r + 1 for r in range(regions)]]
    program = np.isinf(ref).any(axis=(1, 2))
    stock = (np.isinf(diff) & ~np.isinf(ref)).any(axis=(1, 2))
    return np.nonzero(program)[0].tolist(), np.nonzero(stock)[0].tolist()


# The sink on a shadow step (Flash Ruling 148 L709). A row holds the token ids
# the target's last QSA layer selected for that token row (top groups of
# ``ratio`` tokens each, then the partial group's tokens, -1 pads), which
# draft step 0 reads. On live rows:
# (1) exact on every row: as many ids as stock's row, distinct, each inside
#     the request's context; the step's pad rows -1 throughout;
# (2) a row whose request context holds at most SINK_EXACT_GROUPS groups
#     selects every group, so its set equals stock's; such rows stay out of
#     the overlap mean;
# (3) every other row: mean overlap at least SINK_MEAN_MIN and no row under
#     SINK_ROW_MIN (the lead's line until the first pod table).
SINK_EXACT_GROUPS = 512
SINK_MEAN_MIN = 0.99
SINK_ROW_MIN = 0.9


def _ctx_bin(n: int) -> str:
    lo = 0
    for mark in CTX_MARKS:
        if n <= mark:
            return f"{lo}-{mark}"
        lo = mark
    return f">{lo}"


def sink_check(
    w: np.ndarray,
    s: np.ndarray,
    live_rows: int,
    lens: Sequence[int],
    ratio: int,
    rows: Sequence[int] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """The program's sink rows ``w`` (the step's rows, pad rows included)
    against stock's ``s`` on the ``live_rows`` live rows (``rows`` of them
    when given, the judged ones), ``lens`` each live row's request context in
    tokens (its computed tokens plus the step's window): the step's metrics
    and its failures by the three parts above."""
    w = np.asarray(w)
    s = np.asarray(s)
    rows = range(live_rows) if rows is None else [int(r) for r in rows]
    count, repeat, outside = [], [], []
    exact_rows, exact_bad = 0, []
    equal = 0
    overlaps: list[tuple[float, int, int]] = []
    for r in rows:
        ids = w[r][w[r] != -1]
        ref = s[r][s[r] != -1]
        n = int(lens[r])
        if ids.size != ref.size:
            count.append(r)
        if np.unique(ids).size != ids.size:
            repeat.append(r)
        if ids.size and (int(ids.min()) < 0 or int(ids.max()) >= n):
            outside.append(r)
        a, b = set(ids.tolist()), set(ref.tolist())
        equal += a == b
        if n // ratio <= SINK_EXACT_GROUPS:
            exact_rows += 1
            if a != b:
                exact_bad.append(r)
        else:
            denom = max(len(a), len(b))
            overlaps.append((1.0 if denom == 0 else len(a & b) / denom, r, n))
    pad = w[live_rows:]
    pad_bad = [live_rows + int(i) for i in np.nonzero((pad != -1).any(axis=1))[0]]
    m: dict[str, Any] = {
        "rows_equal": equal / len(rows) if len(rows) else 1.0,
        "exact_rows": exact_rows,
        "exact_unequal": len(exact_bad),
        "overlap_rows": len(overlaps),
        "mean_overlap": float(np.mean([o for o, _, _ in overlaps]))
        if overlaps
        else 1.0,
        "lowest": None,
        "mean_by_ctx": {},
    }
    if overlaps:
        low = min(overlaps)
        m["lowest"] = {"overlap": low[0], "row": low[1], "ctx": low[2]}
        bins: dict[str, list[float]] = {}
        for o, _, n in overlaps:
            bins.setdefault(_ctx_bin(n), []).append(o)
        m["mean_by_ctx"] = {k: float(np.mean(v)) for k, v in bins.items()}
    fails = []
    for name, rows in (
        ("a count unlike stock's row", count),
        ("a repeated id", repeat),
        ("an id outside the request's context", outside),
    ):
        if rows:
            fails.append(
                f"sink: {len(rows)} live rows with {name} (first row {rows[0]})"
            )
    if pad_bad:
        fails.append(f"sink: {len(pad_bad)} pad rows not -1 (first row {pad_bad[0]})")
    if exact_bad:
        r = exact_bad[0]
        fails.append(
            f"sink: {len(exact_bad)} of {exact_rows} rows with at most "
            f"{SINK_EXACT_GROUPS} groups unlike stock's set (first row {r}, "
            f"ctx {int(lens[r])})"
        )
    if overlaps and not m["mean_overlap"] >= SINK_MEAN_MIN:
        fails.append(f"sink: mean overlap {m['mean_overlap']:.4f} < {SINK_MEAN_MIN}")
    if overlaps and not m["lowest"]["overlap"] >= SINK_ROW_MIN:
        low = m["lowest"]
        fails.append(
            f"sink: row {low['row']} overlap {low['overlap']:.4f} < {SINK_ROW_MIN} "
            f"(ctx {low['ctx']})"
        )
    return m, fails


def ctx_census(ctx: Sequence[int]) -> dict[str, int]:
    c = np.asarray(ctx, np.int64)
    out = {
        "rows": int(c.size),
        "min": int(c.min()) if c.size else 0,
        "max": int(c.max()) if c.size else 0,
    }
    for mark in CTX_MARKS:
        out[f"above_{mark}"] = int((c > mark).sum())
    return out


def region_errors(
    stats: np.ndarray, used: int, n_regions: int
) -> list[dict[str, float]]:
    """Per region over the first ``used`` spans of ``compare_spans`` stats:
    the largest max-diff / max-ref ratio of a span and the unequal words."""
    s = np.asarray(stats[:used], np.float64)
    out = []
    for r in range(n_regions):
        diff, ref, neq = s[:, 4 * r], s[:, 4 * r + 1], s[:, 4 * r + 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.where(ref > 0, diff / ref, np.where(diff > 0, np.inf, 0.0))
        out.append(
            {
                "max_rel": float(rel.max()) if used else 0.0,
                "max_abs": float(diff.max()) if used else 0.0,
                "unequal_words": int(neq.sum()),
            }
        )
    return out


def plane_errors(
    stats: np.ndarray, used: int, names: Sequence[str], span_bytes: int
) -> list[dict]:
    """Per named byte plane over the first ``used`` spans of
    ``compare_planes`` stats: the largest code-step distance, the unequal
    bytes, the NaN bytes, and the bytes one code off with their share of the
    plane's compared bytes (``span_bytes`` a span)."""
    s = np.asarray(stats[:used], np.float64)
    compared = used * span_bytes
    out = []
    for k, name in enumerate(names):
        one = int(s[:, 4 * k + 3].sum())
        out.append(
            {
                "plane": name,
                "max_steps": int(s[:, 4 * k].max()) if used else 0,
                "unequal_bytes": int(s[:, 4 * k + 1].sum()),
                "nan_bytes": int(s[:, 4 * k + 2].sum()),
                "one_step_bytes": one,
                "one_step_share": one / compared if compared else 0.0,
            }
        )
    return out


@dataclasses.dataclass
class ShadowVerdict:
    passed: bool
    reasons: list[str]
    metrics: dict[str, Any]


def shadow_verdict(
    *,
    mixed: tuple[np.ndarray, np.ndarray],
    streams: tuple[np.ndarray, np.ndarray],
    top1: tuple[np.ndarray, np.ndarray],
    sink: tuple[np.ndarray, np.ndarray] | None,
    written: Sequence[tuple[str, np.ndarray, int, Sequence[float]]],
    live_rows: int,
    ctx: Sequence[int],
    planes: Sequence[tuple[str, np.ndarray, int, Sequence[str], int]] = (),
    row_norms: Sequence[tuple[str, np.ndarray, np.ndarray, int, Sequence[str]]] = (),
    sink_lens: Sequence[int],
    sink_ratio: int,
    judged: Sequence[int] | None = None,
) -> ShadowVerdict:
    """The verdict of one shadow step on its ``judged`` live rows (every live
    row when None; Flash Ruling 210 L968): (W0, stock) pairs of each output
    (the sink's W0 side the step's rows, pad rows included, checked by
    ``sink_check`` with ``sink_lens`` and ``sink_ratio``), per
    row class ``(name, compare stats, used spans, region bounds)``, per
    row-norm class ``(name, compare_rows stats, layer of each span, used
    spans, row kinds)`` (``row_norm_errors``: a bf16 row fails past
    ``KEY_ROW_NORM_MAX`` or with a non-finite element, an exact row with an
    unequal word) and per
    byte-plane class ``(name, compare_planes stats, used spans, plane
    names, bytes a span)``: a plane fails past ``KV_CODE_STEPS``, with a NaN
    byte, or with more than ``KV_ONE_STEP_SHARE_MAX`` of its bytes one code
    off."""
    reasons: list[str] = []
    rows = np.arange(live_rows) if judged is None else np.asarray(judged, np.int64)
    n = int(rows.size)

    def pick(pair):
        return tuple(np.asarray(a)[rows] for a in pair)

    m = {
        "mixed_row_max_rel": row_max_rel(*pick(mixed), n),
        "streams_row_max_rel": row_max_rel(*pick(streams), n),
        "top1_agree": top1_agree(*pick(top1), n),
        "ctx": ctx_census([ctx[r] for r in rows]),
        "live_rows": live_rows,
        "judged_rows": n,
    }
    # None: no stock selection to compare (the program's sink goes to a
    # private buffer when the MTP draft runs its own selection).
    m["sink"], sink_fails = (
        (None, [])
        if sink is None
        else sink_check(
            *sink, live_rows, sink_lens, sink_ratio, rows=None if judged is None else rows
        )
    )
    if not m["mixed_row_max_rel"] <= ROW_MAX_REL:
        reasons.append(
            f"mixed row_max_rel {m['mixed_row_max_rel']:.4g} > {ROW_MAX_REL}"
        )
    if not m["streams_row_max_rel"] <= ROW_MAX_REL:
        reasons.append(
            f"streams row_max_rel {m['streams_row_max_rel']:.4g} > {ROW_MAX_REL}"
        )
    if not m["top1_agree"] >= TOP1_MIN:
        reasons.append(f"top-1 agreement {m['top1_agree']:.4f} < {TOP1_MIN}")
    reasons += sink_fails
    for name, stats, used, bounds in written:
        errs = region_errors(stats, used, len(bounds))
        m[f"written_{name}"] = errs
        for r, (e, bound) in enumerate(zip(errs, bounds)):
            if not e["max_rel"] <= bound:
                reasons.append(
                    f"written {name} region {r} max_rel {e['max_rel']:.4g} > {bound}"
                )
    for name, stats, used, plane_names, span_bytes in planes:
        errs = plane_errors(stats, used, plane_names, span_bytes)
        m[f"written_{name}"] = errs
        for e in errs:
            if e["max_steps"] > KV_CODE_STEPS or e["nan_bytes"]:
                reasons.append(
                    f"written {name} {e['plane']}: {e['max_steps']} code steps "
                    f"> {KV_CODE_STEPS} or {e['nan_bytes']} NaN bytes"
                )
            if e["one_step_share"] > KV_ONE_STEP_SHARE_MAX:
                reasons.append(
                    f"written {name} {e['plane']}: {e['one_step_share']:.3f} of its "
                    f"bytes one code off > {KV_ONE_STEP_SHARE_MAX}"
                )
    for name, stats, layers, used, kinds in row_norms:
        planes_m, fails = row_norm_errors(stats, layers, used, kinds)
        m[f"written_{name}"] = planes_m
        reasons += [f"written {name} {f}" for f in fails]
    return ShadowVerdict(not reasons, reasons, m)


def row_norm_errors(
    stats: np.ndarray, layers: np.ndarray, used: int, kinds: Sequence[str]
) -> tuple[dict, list[str]]:
    """Per plane (layer, row kind) over the first ``used`` spans of
    ``compare_rows`` stats (``kinds[r]`` the kind of span row r): the rows
    compared, the rows bit-equal, and for a "bf16" plane the median and the
    largest |W0 - stock|_2 / |stock|_2 of a row (0 for two zero rows, inf
    for a zero stock row against another) and the non-finite elements. A
    "bf16" row fails past ``KEY_ROW_NORM_MAX`` or with a non-finite element,
    an "int" row with an unequal word. Returns (the planes, the failures)."""
    s = np.asarray(stats[:used], np.float64)
    lay = np.asarray(layers[:used])
    out, fails = {}, []
    for kind in dict.fromkeys(kinds):
        rows = [r for r, k in enumerate(kinds) if k == kind]
        for layer in sorted(set(lay.tolist())):
            at = s[lay == layer][:, [4 * r for r in rows]]
            ref = s[lay == layer][:, [4 * r + 1 for r in rows]]
            neq = s[lay == layer][:, [4 * r + 2 for r in rows]]
            bad = s[lay == layer][:, [4 * r + 3 for r in rows]]
            key = f"{layer}.{kind}"
            plane = {"rows": int(neq.size), "bit_equal": int((neq == 0).sum())}
            if kind == "int":
                if neq.sum():
                    fails.append(f"{key}: {int(neq.sum())} unequal words, exact")
            else:
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratio = np.where(
                        ref > 0, np.sqrt(at / ref), np.where(at > 0, np.inf, 0.0)
                    )
                plane["median"] = float(np.median(ratio)) if ratio.size else 0.0
                plane["max"] = float(ratio.max()) if ratio.size else 0.0
                plane["nonfinite"] = int(bad.sum())
                if plane["nonfinite"]:
                    fails.append(f"{key}: {plane['nonfinite']} non-finite elements")
                if plane["max"] > KEY_ROW_NORM_MAX:
                    fails.append(
                        f"{key}: row norm ratio {plane['max']:.4g} > {KEY_ROW_NORM_MAX}"
                    )
            out[key] = plane
    return out, fails


# The program's per-step words (Ruling 131 L615, L616) ---------------------------------

# The meta words (Compare's ex.meta row 0): the most touched-list entries and
# the most sorted rows a layer took, and the over-cap flag (a step over the
# expert caps drops other tokens' rows and only sets this flag), OR'ed over
# the main pass; each rank's own.
META_ENTRIES = 0
META_SORTED = 1
META_OVERCAP = 2
# Rows dropped at a cap: local picks minus the rows of the final list's
# entries, summed over layers, main and draft kinds (Compare, from the cut
# after d298d153; Flash Ruling 147 L702). The engine refuses on a non-zero.
META_DROPPED = 3
# The experts item's caps (Flash Ruling 147 L702): touched-list entries a
# rank's layer holds (the worst case of 2,560 picks over 64 experts in tiles
# of 32 rows: (2560 + 64 x 31) / 32) and sorted rows it takes.
SLOTS_CAP = 142
SORTED_CAP = 3840
# The counters' liveness (Flash Ruling 148 L711): a meta write on a program
# step holds, on every rank, at least one entry and one sorted row and at
# most the experts item's worst case, 142 entries and 3,760 rows for 2,560
# picks a rank (SORTED_CAP keeps 80 rows over it). Zeros, an unwritten buffer
# and another output's words fall outside.
META_ENTRIES_LIVE = (1, SLOTS_CAP)
META_SORTED_LIVE = (1, 3760)
# The rows of the program those bounds are the worst case of (2,560 picks a
# rank is 256 rows x 10 picks).
META_LIVE_ROWS = 256
# The upper bounds (entries, sorted rows) by program rows above 256: the
# experts' routing bound for rows x 10 picks over 64 local experts in 32-row
# tiles (Compare's EX._list1_compact_bound(rows, rows x 10, 64, 32, 256, 0) on
# snap 2e6116785, the form's list1 in compact windows), which gives L711's
# 142 / 3,760 at 256 rows.
META_LIVE_UPPER = {
    256: (SLOTS_CAP, META_SORTED_LIVE[1]),
    384: (182, 5120),
    448: (202, 5808),
    496: (217, 6320),
    512: (222, 6496),
}


def meta_live_bounds(rows: int = META_LIVE_ROWS) -> tuple[tuple[int, int], ...]:
    """Lanes 0 and 1's liveness bounds for a program of ``rows`` rows: L711's
    bounds up to 256 rows, the routing bound of the smallest listed program
    holding the rows above."""
    fits = [r for r in META_LIVE_UPPER if r >= max(int(rows), META_LIVE_ROWS)]
    if not fits:
        raise ValueError(
            f"no meta liveness bound for a {rows}-row program "
            f"(listed up to {max(META_LIVE_UPPER)} rows)"
        )
    entries_hi, sorted_hi = META_LIVE_UPPER[min(fits)]
    return (
        (META_ENTRIES_LIVE[0], entries_hi),
        (META_SORTED_LIVE[0], sorted_hi),
    )


# On a judged step with requests left out (Flash Ruling 210 L968) the meta
# words still count every row the program routes, the left-out ones too,
# whose non-finite scores send their picks wherever they fall (on j-b5060d48
# every pick to rank 0's experts). The upper bounds hold whatever the rows
# hold (they are the worst case of every row on one rank), so they are read
# on every judged step. The lower bound (each rank reached by some pick) is
# the premise L711 set for a step of judged rows, every E step holding more
# than half of the 256-row bucket; it is read when the judged rows alone are
# as many, and not read on a step with fewer. A program that declares its
# liveness marker (``StepWatch.marker``, Flash Ruling 213 L985 (ii)) has the
# marker read instead, on every step, judged or not, and this lower bound is
# not read.
META_FLOOR_ROWS = 129


def meta_not_live(
    words,
    floor: bool = True,
    marker: tuple[int, int] | None = None,
    bounds: bool = True,
    rows: int = META_LIVE_ROWS,
) -> str | None:
    """Why a step's meta words are not a live write, or None: lanes 0 and 1
    within their bounds for a program of ``rows`` rows (``bounds``;
    ``floor`` False takes 0 as the lower bound of both), and the ``marker``
    (lane, value) lane holding its value."""
    bad = []
    entries, sorted_rows = meta_live_bounds(rows)
    lanes = (META_ENTRIES, entries), (META_SORTED, sorted_rows)
    for lane, (lo, hi) in lanes if bounds else ():
        v, lo = int(words[lane]), lo if floor else 0
        if not lo <= v <= hi:
            bad.append(f"lane {lane} = {v} outside {lo}-{hi}")
    if marker is not None:
        lane, value = marker
        if int(words[lane]) != value:
            bad.append(f"lane {lane} = {int(words[lane])}, not the marker {value}")
    return "; ".join(bad) or None


# The refusal class of a program step whose ex.fin flags every live row
# non-finite (Flash Ruling 204 L945). The router then puts every pick on the
# lowest expert ids, so the ranks that hold none of them write zero counts and
# the counters' liveness (L711) would name the counters, not the rows.
ALL_ROWS_NONFINITE = "all_rows_nonfinite"
# The refusal class of a program step whose meta fill-over lane is not 0
# (``StepWatch.fill_over``): the step's device fill met a table limit on a
# step the engine let enter, where the fill alone read 0 on the same inputs
# before entry.
FILL_OVER = "fill_over"
# A shadow step's device fill alone against the host builder (Flash Ruling 211
# L974 (B)): equal, different, or its overflow word set.
FILL_OUTCOMES = ("equal", "different", "over")


def over_bits(word: int, bits: dict[str, int]) -> list[str]:
    """The limits a fill-over word names (``bits`` {limit: bit}), with any bit
    no limit names as its value."""
    names = [n for n, b in bits.items() if word & b]
    rest = word & ~sum(bits.values())
    return names + ([f"unnamed bits {rest:#x}"] if rest else [])


def all_rows_nonfinite(v, live: int, rows: np.ndarray | None = None) -> bool:
    """Whether a step's rowfinite words flag every one of its ``live`` live
    rows non-finite (every one of ``rows``, the judged live rows, when given):
    as flags (lane 0 of [rows, 128], or flat), every such row set and no pad
    row set; as a count, at least ``live`` (a count names no row)."""
    if live <= 0 or (rows is not None and len(rows) == 0):
        return False
    v = np.asarray(v)
    flags = v[:, 0] if v.ndim == 2 else v.reshape(-1)
    if flags.size == 0:
        return False
    if flags.size == 1:
        return int(flags[0]) >= live
    if flags.size < live:
        return False
    at = flags[:live] if rows is None else flags[np.asarray(rows, np.int64)]
    return bool(np.all(at != 0)) and not np.any(flags[live:])


@dataclasses.dataclass(frozen=True)
class FinLive:
    """The value ex.fin's write carries that the engine predicts on every
    program step and rank (Flash Ruling 148 L711), in the form the program's
    sidecar states: ``live_mask``, lane ``lane`` of row r is 1 for each live
    row and 0 for each pad row; ``live_count``, lane ``lane`` of row 0 is the
    live row count. Either way lane 0, the rowfinite flag, is 0 or 1, and 0 on
    every pad row."""

    lane: int = 1
    form: str = "live_mask"

    def mismatch(self, v, live: int) -> str | None:
        """How the step's ex.fin words differ from the prediction for
        ``live`` live rows, or None."""
        v = np.asarray(v)
        if v.ndim != 2 or v.shape[1] <= self.lane:
            return f"ex.fin {list(v.shape)} has no lane {self.lane}"
        bad = []
        col = v[:, self.lane]
        if self.form == "live_count":
            if int(col[0]) != live:
                bad.append(f"live count {int(col[0])}, {live} expected")
        else:
            want = (np.arange(col.size) < live).astype(col.dtype)
            off = np.nonzero(col != want)[0]
            if off.size:
                r = int(off[0])
                bad.append(
                    f"lane {self.lane} unlike the live mask of {live} rows on "
                    f"{off.size} rows (first row {r}: {int(col[r])})"
                )
        flag = v[:, 0]
        off = np.nonzero((flag != 0) & (flag != 1))[0]
        if off.size:
            bad.append(
                f"lane 0 not 0 or 1 on {off.size} rows (first row {int(off[0])})"
            )
        off = np.nonzero(flag[live:])[0]
        if off.size:
            bad.append(
                f"lane 0 set on {off.size} pad rows (first row {live + int(off[0])})"
            )
        return "; ".join(bad) or None


@dataclasses.dataclass(frozen=True)
class CapRefusal:
    """When a program step dropped rows at a cap (an entry clamped at the slots
    cap or a row not taken at the sorted cap, in any experts item; Flash
    Ruling 147 L702), in the form the program's meta words state: lanes 0
    and 1 as counts before the clamp, over the caps (``dropped_lane``
    None), or a lane holding the dropped count."""

    slots_cap: int = SLOTS_CAP
    sorted_cap: int = SORTED_CAP
    dropped_lane: int | None = None

    def dropped(self, words) -> str | None:
        """What dropped rows in a step's meta words, or None."""
        if self.dropped_lane is not None:
            n = int(words[self.dropped_lane])
            return f"{n} rows dropped (meta[{self.dropped_lane}])" if n else None
        entries, rows = int(words[META_ENTRIES]), int(words[META_SORTED])
        bad = []
        if entries > self.slots_cap:
            bad.append(f"entries {entries} > slots cap {self.slots_cap}")
        if rows > self.sorted_cap:
            bad.append(f"sorted rows {rows} > sorted cap {self.sorted_cap}")
        return "; ".join(bad) or None


@dataclasses.dataclass
class StepWatch:
    """The program's per-step words, read on the host one program step late
    (before the next program step runs). Each step's meta lanes 0-2 are
    logged (``META`` lines). Lane ``META_OVERCAP`` is list1's tile overflow
    OR, the ordinary path on every live step (Flash Ruling 147 L702): it is
    counted as a share of steps and refuses nothing. Three things disarm the
    program for the rest of the run, since its writes are in place, once the
    ranks agree that one of them saw one (``disarm``); each is counted and
    logged with its step: rows dropped at a cap (``refusal``, a
    ``CapRefusal``; None until the program's cut states its form, the lanes
    logged only), meta words that are not a live write (``meta_not_live``,
    on every rank and step), and ex.fin words unlike the engine's prediction
    (``fin_live``, a ``FinLive``, the form the program's sidecar states).
    A step whose rowfinite words flag every live row non-finite disarms
    under its own class (``ALL_ROWS_NONFINITE``, Flash Ruling 204 L945),
    read on every rank after the timed-out polls and before the caps and the
    counters' liveness, so the refusal names the rows, not the zero counts
    they leave on the ranks the router skipped. Short of every live row, the
    live rows rowfinite selected out (``rowfinite``: a count, or a flag per
    row that names the requests) are logged with their requests, a
    diagnostic until Compare's two-sided control reads (L706).

    A shadow step's judgement (``judge``, Flash Ruling 210 L968) is read
    with its words; its judged rows leave out the requests of both classes
    (inputs invalid, both non-finite). On a step with no judged row the
    timeout lane, the caps
    and the meta lanes are read, and the counters' liveness (meta and
    ex.fin, L711), the all-rows-non-finite class and the rowfinite rows are
    not. On a judged step those three read the judged rows: the class needs
    every judged row flagged, the rowfinite rows are the judged ones, the
    meta words' lower bound is read when the judged rows number at least
    ``meta_floor_rows`` (``META_FLOOR_ROWS``), or the program's liveness
    marker (``marker``) instead on every step, and their upper bounds always;
    and the step's row refusals (``ROWS_PROGRAM_ONLY``, ``ROWS_STOCK_ONLY``)
    are read after the class. A step with no judgement (a served step) is
    read on every live row."""

    refusal: CapRefusal | None = None
    fin_live: FinLive | None = None
    # The meta lane counting hand-off polls that reached their trip limit
    # (Flash Ruling 170 L814): non-zero disarms, reported apart from dropped
    # rows. The count is sticky from W0's bind (Flash Ruling 190 L887): the
    # TensorCore's timed-out polls since the bind zeroed the ready buffer's
    # count word, plus the step's own SparseCore ones.
    timeout_lane: int | None = None
    timeout_steps: int = 0
    # (lane, value) of the program's liveness marker in its meta words; None
    # reads the lower bound of lanes 0 and 1 instead.
    marker: tuple[int, int] | None = None
    # (lane, {limit: bit}) of the program's fill-over word in its meta words:
    # not 0 disarms (``FILL_OVER``); None reads no such lane.
    fill_over: tuple[int, dict[str, int]] | None = None
    fill_over_steps: int = 0
    # The meta lane counting the step's clamped QSA spans (requests whose
    # landed slots passed the span table, summed over the rank's QSA layers):
    # counted and logged with its step, never a refusal. None reads no such
    # lane. The counts: steps with a clamp, the clamps summed (over every rank
    # on a served step, this rank's on a shadow step) and the most in a step.
    span_clamp: int | None = None
    span_clamp_steps: int = 0
    span_clamp_total: int = 0
    span_clamp_max: int = 0
    # The timeout lane at the last step read, None before one.
    last_timeout: int | None = None
    # A serving shadow step's dry run over its wall-time bound (Flash Ruling
    # 170 L814: stock's step waits behind it) is counted and disarms; None
    # applies no bound.
    dry_bound_ms: float | None = None
    dry_over_steps: int = 0
    # Every serving shadow step's dry-run wall time, ms (Flash L871: logged as
    # p50 / p99 / max).
    dry_ms: list = dataclasses.field(default_factory=list)
    # A device error in a W0 call (Flash Ruling 167 L798): the program stays
    # disarmed for the life of the process and is never armed again.
    dead: bool = False
    # Whether this rank logs the rowfinite rows (rank 0: the flags are the
    # same on every rank, which each check ex.fin's liveness).
    name_rows: bool = True
    meta_steps: int = 0
    overflow_steps: int = 0
    overcap_steps: int = 0
    meta_dead_steps: int = 0
    nonfinite_steps: int = 0
    fin_steps: int = 0
    fin_dead_steps: int = 0
    rowfinite_steps: int = 0
    rowfinite_rows: int = 0
    program_only_steps: int = 0
    stock_only_steps: int = 0
    meta_floor_rows: int = META_FLOOR_ROWS
    # The program's rows, which set the meta lanes' upper bounds
    # (``meta_live_bounds``).
    meta_rows: int = META_LIVE_ROWS
    # The most entries and sorted rows any step's layer took (how near the
    # caps steps run).
    max_entries: int = 0
    max_sorted: int = 0
    disarmed: str | None = None
    # The first over-cap this rank read in the last ``drain``, and its
    # refusal class.
    seen: str | None = None
    seen_class: str | None = None
    pending: list = dataclasses.field(default_factory=list)
    # By program step: (judged live rows, row refusals) of a shadow step.
    judgements: dict = dataclasses.field(default_factory=dict)
    # Refusals read on the host after a W0 step (gate 4's page 0), (why,
    # class, line) each, for the next drain.
    held: list = dataclasses.field(default_factory=list)
    page0_steps: int = 0
    # Shadow steps by their inputs (Flash Ruling 210 L968), by phase: not
    # judged, judged with requests left out, and the live rows whose entry
    # stream was non-finite; the serving requests left out by name, with how
    # many steps left each out (the first ``INPUT_NAMES_KEPT`` names).
    unjudged_steps: dict = dataclasses.field(
        default_factory=lambda: {"warmup": 0, "serving": 0}
    )
    excluded_steps: dict = dataclasses.field(
        default_factory=lambda: {"warmup": 0, "serving": 0}
    )
    invalid_rows: dict = dataclasses.field(
        default_factory=lambda: {"warmup": 0, "serving": 0}
    )
    excluded_names: dict = dataclasses.field(default_factory=dict)
    # Requests left out as both non-finite (Flash Ruling 213 L985), by phase,
    # and the serving ones by name with how many steps left each out (the
    # first ``INPUT_NAMES_KEPT`` names).
    both_requests: dict = dataclasses.field(
        default_factory=lambda: {"warmup": 0, "serving": 0}
    )
    both_names: dict = dataclasses.field(default_factory=dict)
    # Served program steps the watch reads (warm-up's under serve mode) by
    # their inputs (Flash Ruling 210 L968), by phase: not judged, judged with
    # requests left out, and the live rows whose entry stream was non-finite.
    served_inputs: dict = dataclasses.field(
        default_factory=lambda: {"warmup": [0, 0, 0], "serving": [0, 0, 0]}
    )
    # Shadow steps by their device fill's compare (``FILL_OUTCOMES``), by
    # phase; empty for a program without a device fill.
    fill_steps: dict = dataclasses.field(default_factory=dict)
    # Gate 3's columns summed over the shadow steps without a plant, by phase
    # (``gate3_counts``).
    gate3: dict = dataclasses.field(
        default_factory=lambda: {
            "warmup": dict.fromkeys(GATE3_COLUMNS, 0),
            "serving": dict.fromkeys(GATE3_COLUMNS, 0),
        }
    )

    def disarm(self, any_rank: bool) -> None:
        """Disarms the program when any rank read rows dropped at a cap or
        counters that are not live."""
        if any_rank and self.disarmed is None:
            self.disarmed = self.seen or "a refusal read on another rank's drain"

    def _saw(self, why: str, cls: str = "watch") -> None:
        if self.seen is None:
            self.seen = why
            self.seen_class = cls

    def dry_run(self, phase: str, step: int, ms: float) -> str | None:
        """Counts a serving dry run over its bound; returns why it is, None for
        one within it (the ranks then agree before ``disarm_for``)."""
        if self.dry_bound_ms is None or phase != "serving" or ms <= self.dry_bound_ms:
            return None
        self.dry_over_steps += 1
        return (
            f"dry run of {ms:.1f} ms over its bound of {self.dry_bound_ms:g} ms at "
            f"{phase} shadow step {step}"
        )

    def disarm_for(self, why: str) -> None:
        if self.disarmed is None:
            self.disarmed = why

    def device_error(self, why: str) -> None:
        """Disarms the program for the life of the process after a device error
        in one of its calls, on this rank at once (the call did not finish, so
        the ranks cannot agree first)."""
        self.dead = True
        if self.disarmed is None:
            self.disarmed = f"device error in a W0 call: {why}"

    @property
    def waiting(self) -> bool:
        """Whether a drain has words or held refusals to read."""
        return bool(self.pending or self.held)

    def hold(self, why: str, cls: str, line: str) -> None:
        """Holds a refusal this rank read after a W0 step for the next drain,
        which the ranks agree on."""
        self.held.append((why, cls, line))

    def push(
        self, step: int, phase: str, req_ids, window: int, meta, rowfinite
    ) -> None:
        if meta is not None or rowfinite is not None:
            self.pending.append((step, phase, tuple(req_ids), window, meta, rowfinite))

    def count_inputs(
        self, phase: str, inputs: StepInputs, names, both_names=()
    ) -> None:
        """Counts a shadow step by its inputs; ``names`` the requests left
        out for their inputs and ``both_names`` those left out as both
        non-finite, kept for a serving step."""
        if inputs.unjudged:
            self.unjudged_steps[phase] += 1
        elif inputs.excluded.size:
            self.excluded_steps[phase] += 1
        self.invalid_rows[phase] += int(inputs.invalid.size)
        self.both_requests[phase] += int(inputs.both.size)
        if phase != "serving":
            return
        for kept, got in ((self.excluded_names, names), (self.both_names, both_names)):
            for name in got:
                if name in kept or len(kept) < INPUT_NAMES_KEPT:
                    kept[name] = kept.get(name, 0) + 1

    def count_served_inputs(self, phase: str, inputs: StepInputs) -> None:
        """Counts a served program step with requests left out for their
        inputs."""
        got = self.served_inputs[phase]
        got[0] += int(inputs.unjudged)
        got[1] += int(not inputs.unjudged and inputs.excluded.size > 0)
        got[2] += int(inputs.invalid.size)

    def count_fill(self, phase: str, outcome: str) -> None:
        """Counts a shadow step's device fill compare (``FILL_OUTCOMES``)."""
        got = self.fill_steps.setdefault(phase, dict.fromkeys(FILL_OUTCOMES, 0))
        got[outcome] += 1

    def count_gate3(self, phase: str, counts: dict[str, int]) -> None:
        """Adds a shadow step's gate 3 columns (``gate3_counts``)."""
        for c in GATE3_COLUMNS:
            self.gate3[phase][c] += int(counts[c])

    def inputs_line(self) -> str:
        """The standing readout of the shadow steps' requests in gate 3's
        columns and of their inputs, warm-up and serving apart, the serving
        requests left out by name."""
        parts = [
            f"gate 3 requests {phase} (planted steps not counted): "
            f"{gate3_text(self.gate3[phase])}"
            for phase in ("warmup", "serving")
        ]
        for phase in ("warmup", "serving"):
            parts.append(
                f"{phase}: {self.unjudged_steps[phase]} shadow steps not judged "
                f"(no request left to compare), "
                f"{self.excluded_steps[phase]} judged with requests left out, "
                f"{self.invalid_rows[phase]} live rows with a non-finite entry "
                "stream"
            )
        for phase, (unjudged, excluded, rows) in self.served_inputs.items():
            if unjudged or excluded:
                parts.append(
                    f"served {phase}: {unjudged} steps not judged (every live "
                    f"request's entry streams non-finite), {excluded} judged with "
                    f"requests left out, {rows} live rows with a non-finite entry "
                    "stream"
                )
        for phase, got in self.fill_steps.items():
            parts.append(
                f"fill {phase} (the device fill alone against the host builder at "
                "the true context): "
                + ", ".join(f"{k} {got[k]}" for k in FILL_OUTCOMES)
            )
        for what, names in (
            ("left out", self.excluded_names),
            ("both non-finite", self.both_names),
        ):
            parts.append(
                f"serving requests {what} {dict(names) if names else 'none'}"
                + (
                    f" (the first {INPUT_NAMES_KEPT} names)"
                    if len(names) >= INPUT_NAMES_KEPT
                    else ""
                )
            )
        return "; ".join(parts)

    def add_span_clamp(self, n: int) -> None:
        """Counts a step whose span-clamp lane read ``n`` (> 0)."""
        self.span_clamp_steps += 1
        self.span_clamp_total += n
        self.span_clamp_max = max(self.span_clamp_max, n)

    def span_clamp_line(self) -> str:
        """The leg's span-clamp counts, or that the program has no such lane."""
        if self.span_clamp is None:
            return "the program states no span-clamp lane"
        return (
            f"meta row 0 lane {self.span_clamp}: steps with clamped QSA spans "
            f"{self.span_clamp_steps} of {self.meta_steps} read, clamps "
            f"{self.span_clamp_total} (requests x QSA layers, summed over the "
            f"ranks on served steps), most in a step {self.span_clamp_max}"
        )

    def judge(
        self, step: int, phase: str, req_ids, window: int, judged, refusals=()
    ) -> None:
        """Records a shadow step's judged live rows (indices) and its row
        refusals ((class, why, line) each), read by the next ``drain`` with
        the step's words (a step without words is read for them alone)."""
        if not any(p[0] == step for p in self.pending):
            self.pending.append((step, phase, tuple(req_ids), window, None, None))
        self.judgements[step] = (np.asarray(judged, np.int64), tuple(refusals))

    def drain(self, to_host: Callable[[Any], np.ndarray]) -> list[str]:
        """Reads every pending step's words; returns the lines to log."""
        lines = []
        self.seen = None
        self.seen_class = None
        for step, phase, req_ids, window, meta, rowfinite in self.pending:
            live = len(req_ids) * window
            judged, row_refusals = self.judgements.pop(step, (None, ()))
            unjudged = judged is not None and judged.size == 0
            floor = self.marker is None and (
                judged is None or judged.size >= self.meta_floor_rows
            )
            fin = None if rowfinite is None else np.asarray(to_host(rowfinite))
            off = (
                self.fin_live.mismatch(fin, live)
                if fin is not None and self.fin_live is not None
                else None
            )
            words = None
            if meta is not None:
                words = np.asarray(to_host(meta)).reshape(-1)
                entries, rows = int(words[META_ENTRIES]), int(words[META_SORTED])
                self.max_entries = max(self.max_entries, entries)
                self.max_sorted = max(self.max_sorted, rows)
                overflow = int(words[META_OVERCAP])
                self.meta_steps += 1
                self.overflow_steps += bool(overflow)
                if self.marker is not None:
                    lane, value = self.marker
                    note = f"; marker lane {lane} = {int(words[lane])} (live {value})"
                    if unjudged:
                        note += (
                            "; the step is not judged: liveness read from the "
                            "marker alone"
                        )
                elif unjudged:
                    note = "; the step is not judged: liveness not read"
                elif not floor:
                    note = (
                        f"; {judged.size} judged rows, fewer than "
                        f"{self.meta_floor_rows}: lower bound not read"
                    )
                else:
                    note = ""
                lines.append(
                    f"META {phase} step {step}: lanes 0-2 = {entries}, {rows}, "
                    f"{overflow} (most entries, most sorted rows, list1 tile overflow "
                    f"OR; lane 2 refuses nothing){note}"
                )
                if self.fill_over is not None:
                    lane, bits = self.fill_over
                    over = int(words[lane])
                    lines[-1] += f"; fill-over lane {lane} = {over}"
                    if over:
                        named = over_bits(over, bits)
                        self.fill_over_steps += 1
                        self._saw(
                            f"fill over at {phase} step {step}: meta[{lane}] = {over} "
                            f"({', '.join(named)})",
                            FILL_OVER,
                        )
                        lines.append(
                            f"FILL OVER {phase} step {step}: meta[{lane}] = {over} "
                            f"({', '.join(named)}): the step's device fill met a "
                            "table limit on a step the engine let enter; the program "
                            "is disarmed for the rest of the run"
                        )
                if self.span_clamp is not None:
                    lane = self.span_clamp
                    clamped = int(words[lane])
                    lines[-1] += f"; span-clamp lane {lane} = {clamped}"
                    if clamped:
                        self.add_span_clamp(clamped)
                        lines.append(
                            f"SPAN CLAMP {phase} step {step}: meta[{lane}] = "
                            f"{clamped} requests x QSA layers on this rank had landed "
                            "slots past the span table (those slots left out); "
                            f"{len(req_ids)} live requests, {live} live rows; "
                            "counted, not refused"
                        )
                if self.timeout_lane is not None:
                    self.last_timeout = int(words[self.timeout_lane])
                if self.timeout_lane is not None and self.last_timeout:
                    n = self.last_timeout
                    self.timeout_steps += 1
                    self._saw(f"timed-out polls at {phase} step {step}: {n} since bind")
                    lines.append(
                        f"TIMEOUT {phase} step {step}: {n} hand-off polls reached "
                        f"their trip limit since W0's bind (meta[{self.timeout_lane}]: "
                        "the TensorCore's since the bind, sticky, plus this step's "
                        "SparseCore ones); the program is disarmed for the rest of the "
                        "run"
                    )
            # Lane 0 of an ex.fin write unlike FinLive's prediction (``off``) is
            # not read as flags.
            if (
                not unjudged
                and fin is not None
                and off is None
                and all_rows_nonfinite(fin, live, judged)
            ):
                self.nonfinite_steps += 1
                rows_named = (
                    f"all {live} live rows"
                    if judged is None or judged.size == live
                    else f"all {judged.size} judged rows of {live} live"
                )
                self._saw(
                    f"all rows non-finite at {phase} step {step}: ex.fin flags "
                    f"{rows_named} non-finite",
                    ALL_ROWS_NONFINITE,
                )
                lines.append(
                    f"ALL ROWS NON-FINITE {phase} step {step}: ex.fin flags "
                    f"{rows_named} non-finite (the step's meta counts the "
                    "routing of non-finite rows); the program is disarmed for the "
                    "rest of the run"
                )
            for cls, why, line in row_refusals:
                if cls == ROWS_PROGRAM_ONLY:
                    self.program_only_steps += 1
                elif cls == ROWS_STOCK_ONLY:
                    self.stock_only_steps += 1
                self._saw(why, cls)
                lines.append(line)
            if words is not None:
                why = self.refusal.dropped(words) if self.refusal is not None else None
                if why:
                    self.overcap_steps += 1
                    self._saw(f"rows dropped at a cap at {phase} step {step}: {why}")
                    lines.append(
                        f"OVERCAP {phase} step {step}: {why}; the program is disarmed "
                        "for the rest of the run"
                    )
                dead = (
                    meta_not_live(
                        words,
                        floor,
                        self.marker,
                        bounds=not unjudged,
                        rows=self.meta_rows,
                    )
                    if self.marker is not None or not unjudged
                    else None
                )
                if dead:
                    self.meta_dead_steps += 1
                    self._saw(f"meta not live at {phase} step {step}: {dead}")
                    lines.append(
                        f"META NOT LIVE {phase} step {step}: {dead}; the program is "
                        "disarmed for the rest of the run"
                    )
            if fin is not None and not unjudged:
                if self.fin_live is not None:
                    self.fin_steps += 1
                    if off:
                        self.fin_dead_steps += 1
                        self._saw(f"ex.fin not live at {phase} step {step}: {off}")
                        lines.append(
                            f"FIN NOT LIVE {phase} step {step}: {off}; the program is "
                            "disarmed for the rest of the run"
                        )
                # A flag a row in lane 0 of [rows, 128] (Compare's ex.fin), or
                # flat flags, or a count.
                v = fin[:, 0] if fin.ndim == 2 else fin.reshape(-1)
                rows = np.nonzero(v)[0] if v.size > 1 else np.zeros(0, np.int64)
                if judged is not None:
                    rows = np.intersect1d(rows, judged)
                count = int(rows.size) if v.size > 1 else int(v[0])
                if count and self.name_rows:
                    self.rowfinite_steps += 1
                    self.rowfinite_rows += count
                    reqs = sorted(
                        {
                            req_ids[r // window]
                            for r in rows
                            if r // window < len(req_ids)
                        }
                    )
                    named = f"requests {reqs}" if v.size > 1 else "requests not named"
                    part = judged is not None and judged.size < live
                    lines.append(
                        f"ROWFINITE {phase} step {step}: {count} "
                        f"{'judged' if part else 'live'} rows selected "
                        f"out ({named}; diagnostic until Compare's two-sided control, "
                        "L706)"
                    )
        for why, cls, line in self.held:
            self.page0_steps += cls == PAGE0_CHANGED
            self._saw(why, cls)
            lines.append(line)
        self.pending.clear()
        self.judgements.clear()
        self.held.clear()
        return lines


# Shadow-step program times (Ruling 132 L620) -----------------------------------------

# Calls of each program left out of the running median (compile and first-touch).
TIMES_SKIP = 3


@dataclasses.dataclass
class ProgramTimes:
    """Each program's time from enqueue to outputs ready on this rank, per
    shadow step in serving: a running median over every call after the first
    ``TIMES_SKIP``."""

    samples: dict[str, list[float]] = dataclasses.field(default_factory=dict)
    seen: dict[str, int] = dataclasses.field(default_factory=dict)

    def add(self, name: str, ms: float) -> None:
        n = self.seen.get(name, 0) + 1
        self.seen[name] = n
        if n > TIMES_SKIP:
            self.samples.setdefault(name, []).append(ms)

    def median(self, name: str) -> tuple[float | None, int]:
        v = self.samples.get(name, [])
        return (float(np.median(v)) if v else None), len(v)


# Gate 4 -------------------------------------------------------------------------------


def readback_verdict(
    before: np.ndarray,
    after: np.ndarray,
    pages: Sequence[int],
    *,
    written: np.ndarray | None = None,
    digest: np.ndarray | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Checksums (lanes 0 and 1) of the sampled untouched pages before and
    after the step must be equal; written spans' checksums must equal the
    program's digest when it returns one."""
    used = [i for i, p in enumerate(pages) if p >= 0]
    changed = [
        int(pages[i]) for i in used if tuple(before[i, :2]) != tuple(after[i, :2])
    ]
    m: dict[str, Any] = {"untouched_pages": len(used), "changed_pages": changed}
    ok = not changed
    if written is not None and digest is not None:
        n = min(len(written), len(digest))
        bad = int(
            np.sum(
                np.any(
                    np.asarray(written[:n, :2]) != np.asarray(digest[:n, :2]), axis=1
                )
            )
        )
        m["written_spans"] = n
        m["written_mismatch"] = bad
        ok = ok and bad == 0
    return ok, m


# One executable (design 4.2; resource gate B) --------------------------------


def program_modules(paths: Sequence[str], fragments: Sequence[str]) -> list[str]:
    """The optimized-HLO dump files (text) that hold any of ``fragments``
    (the program's kernel or call names): exactly one must, for the compile
    check's "one executable holds the program"."""
    hits = []
    for path in paths:
        with open(path, errors="replace") as fh:
            text = fh.read()
        if any(f in text for f in fragments):
            hits.append(path)
    return hits


def one_executable(
    paths: Sequence[str], fragments: Sequence[str]
) -> tuple[bool, list[str]]:
    hits = program_modules(paths, fragments)
    return len(hits) == 1, hits


# Gate 5 -------------------------------------------------------------------------------


def percentiles(ms: Sequence[float]) -> str:
    """ "p50 / p99 / max" of ``ms``, "-" without samples."""
    if not len(ms):
        return "-"
    v = np.asarray(ms, dtype=np.float64)
    return " / ".join(f"{x:.1f}" for x in (*np.percentile(v, [50, 99]), v.max()))


def artifact_identity(path: str) -> str | None:
    """A compiled artifact's identity across ranks: its key and the
    fingerprint of the graph it was built from (``TpuCompilationHandle``, the
    identity the engine requires before it replays another rank's
    artifact). The file's bytes are not: they carry the compile's wall time
    and a process counter, and its neighbours carry the rank's path and
    records (resource gate B j-314980ff: the executable bytes equal on all
    eight ranks, every file differing). The handle is read without loading
    its executable onto the device. None without a fingerprint."""
    import pickle

    class _NoExecutable(pickle.Unpickler):
        def find_class(self, module: str, name: str):
            if name == "_unpickle_compiled_executable":
                return lambda *args, **kwargs: None
            return super().find_class(module, name)

    with open(path, "rb") as fh:
        handle = _NoExecutable(fh).load()
    key = getattr(handle, "key", None)
    fingerprint = getattr(handle, "fingerprint", None)
    if fingerprint is None:
        return None
    return f"{key}:{fingerprint}"


# An artifact without a graph fingerprint (saved with peer replay off,
# TPU_PRECOMPILE_PEER_REPLAY): equal identities would prove nothing, so the
# rank's hash is this and gate 5 reads unverified.
UNFINGERPRINTED = "unfingerprinted"


def artifact_files(root: str, rank: int, tag: str) -> list[tuple[str, str]]:
    """(name below the tag directory, path) of each compiled artifact of model
    tag ``tag`` under vLLM's compile cache ``root`` for TP rank ``rank``,
    sorted."""
    dirs = sorted(glob.glob(os.path.join(root, "*", f"rank_{rank}_*", tag)))
    files: list[tuple[str, str]] = []
    for d in dirs:
        for base, _, names in os.walk(d):
            for n in names:
                if n.startswith("artifact_") and "." not in n:
                    full = os.path.join(base, n)
                    files.append((os.path.relpath(full, d), full))
    return sorted(files)


def artifact_hash(root: str, rank: int, tag: str) -> tuple[str, int]:
    """sha256 over the identities (``artifact_identity``) of the rank's
    compiled artifacts of ``tag`` and the artifact count; ``("none", 0)``
    without artifacts, ``UNFINGERPRINTED`` when one has no fingerprint."""
    files = artifact_files(root, rank, tag)
    if not files:
        return "none", 0
    h = hashlib.sha256()
    for rel, full in files:
        ident = artifact_identity(full)
        if ident is None:
            return UNFINGERPRINTED, len(files)
        h.update(rel.encode())
        h.update(ident.encode())
    return h.hexdigest()[:16], len(files)


def artifact_inodes(root: str, rank: int, tag: str) -> dict[str, str]:
    """The file (device and inode) behind each of the rank's artifacts of
    ``tag``: a rank that replayed a peer's artifact holds a hard link to that
    peer's file."""
    out = {}
    for rel, full in artifact_files(root, rank, tag):
        st = os.stat(full)
        out[rel] = f"{st.st_dev}:{st.st_ino}"
    return out


def replay_count(per_rank: Sequence[dict[str, str]]) -> tuple[int, int]:
    """(artifacts, compiles past the first) over the ranks' ``artifact_inodes``:
    an artifact every rank links to one file was compiled once."""
    files: dict[str, set[str]] = {}
    for inodes in per_rank:
        for rel, ino in inodes.items():
            files.setdefault(rel, set()).add(ino)
    return len(files), sum(len(v) - 1 for v in files.values())


def own_compile_ranks(per_rank: Sequence[dict[str, str]]) -> list[int]:
    """The ranks past the first that hold an artifact of their own compile
    (Flash Ruling 193 L897, gate 5 on every pod): a file not rank 0's under
    the same name, or a name rank 0 does not hold."""
    if not per_rank:
        return []
    first = per_rank[0]
    return [
        r
        for r, inodes in enumerate(per_rank)
        if r > 0 and any(first.get(rel) != ino for rel, ino in inodes.items())
    ]


def hash_verdict(hashes: Sequence[str]) -> tuple[str, str]:
    """``("one", hash)`` when every rank holds the same artifact hash,
    ``("unverified", ...)`` when no rank has an artifact or the artifacts
    carry no fingerprint, else ``("differ", ...)``."""
    distinct = sorted(set(hashes))
    if distinct in (["none"], [UNFINGERPRINTED]):
        return "unverified", distinct[0]
    if len(distinct) == 1:
        return "one", distinct[0]
    return "differ", ",".join(distinct)


def gather_strings(value: str, group: Any, world: int) -> list[str]:
    """``value`` from every rank of a torch.distributed CPU group."""
    import torch.distributed as dist

    out: list[Any] = [None] * world
    dist.all_gather_object(out, value, group=group)
    return [str(v) for v in out]


def executable_hash(
    root: str, rank: int, tag: str, gather: Callable[[str], list[str]]
) -> tuple[str, str, list[str], int]:
    """(state, hash, per-rank hashes, this rank's file count) of the step
    model's artifacts over the TP group."""
    local, files = artifact_hash(root, rank, tag)
    hashes = gather(local)
    state, value = hash_verdict(hashes)
    return state, value, hashes, files
