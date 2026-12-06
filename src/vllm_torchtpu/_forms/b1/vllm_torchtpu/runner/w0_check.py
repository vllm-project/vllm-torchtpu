# SPDX-License-Identifier: Apache-2.0
"""q38 W0: the engine checks of the whole-step program (design section 8,
gates 3 to 5), host side.

- Gate 3, shadow steps: which eligible steps are shadow steps (the first 64,
  then every 512th), which carry a planted binding fault, and the
  verdict of a shadow step from the program's and the stock program's
  outputs: mixed rows and streams (largest row relative error over the live
  rows), logits top-1 agreement on the live rows (at least 98%), the sink
  (rows equal, mean overlap), and the written bytes per span class and region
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


# Schedules ------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Schedule:
    """Shadow steps among eligible steps (0-based count ``k``): the first
    ``first``, then every ``every``-th (k = every, 2 * every, ...); from the
    ``plant``-th shadow step (1-based; 0 = none) four shadow steps carry one
    planted binding fault each (``PLANT_KINDS``); read-back on every
    ``readback``-th served step (1-based)."""

    first: int = SHADOW_FIRST
    every: int = SHADOW_EVERY
    readback: int = READBACK_EVERY
    plant: int = 0
    # 1: shadow steps run the step model's pieces as programs of their own
    # (front, table fill, program call) so each is timed apart (Ruling 132
    # L620); a second executable then holds the program.
    pieces: int = 0

    def shadow(self, k: int) -> bool:
        return k < self.first or (self.every > 0 and k % self.every == 0)

    def planted(self, shadow_index: int) -> str | None:
        """The binding fault planted on shadow step ``shadow_index``: the
        ``plant``-th and the three after it carry one kind each."""
        i = shadow_index - self.plant
        if self.plant <= 0 or not 0 <= i < len(PLANT_KINDS):
            return None
        return PLANT_KINDS[i]

    def readback_due(self, served: int) -> bool:
        return self.readback > 0 and served > 0 and served % self.readback == 0


def parse_options(raw: str) -> tuple[str, Schedule]:
    """``VLLM_TPU_W0``: ``mode[,key=value...]``; mode ``shadow`` or
    ``serve``, keys ``shadow_first``, ``shadow_every``, ``readback_every``,
    ``plant``, ``pieces``. An empty or ``0`` value is ``off``."""
    parts = [p.strip() for p in raw.split(",") if p.strip()]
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
    }
    kw: dict[str, int] = {}
    for p in parts[1:]:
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


def sink_overlap(sa: np.ndarray, sb: np.ndarray, rows: int) -> dict[str, float]:
    """Rows of two sinks as sets of selected token ids (-1 ignored): the
    share of equal rows and the mean |A & B| / max(|A|, |B|)."""
    if rows <= 0:
        return {"rows_equal": 1.0, "mean_overlap": 1.0, "rows_differ": 0}
    equal, overlap = 0, 0.0
    for r in range(rows):
        a = set(int(v) for v in sa[r] if v >= 0)
        b = set(int(v) for v in sb[r] if v >= 0)
        equal += a == b
        denom = max(len(a), len(b))
        overlap += 1.0 if denom == 0 else len(a & b) / denom
    return {
        "rows_equal": equal / rows,
        "mean_overlap": overlap / rows,
        "rows_differ": rows - equal,
    }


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
    sink: tuple[np.ndarray, np.ndarray],
    written: Sequence[tuple[str, np.ndarray, int, Sequence[float]]],
    live_rows: int,
    ctx: Sequence[int],
    planes: Sequence[tuple[str, np.ndarray, int, Sequence[str], int]] = (),
    row_norms: Sequence[tuple[str, np.ndarray, np.ndarray, int, Sequence[str]]] = (),
) -> ShadowVerdict:
    """The verdict of one shadow step: (W0, stock) pairs of each output, per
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
    m = {
        "mixed_row_max_rel": row_max_rel(*mixed, live_rows),
        "streams_row_max_rel": row_max_rel(*streams, live_rows),
        "top1_agree": top1_agree(*top1, live_rows),
        "sink": sink_overlap(*sink, live_rows),
        "ctx": ctx_census(ctx),
        "live_rows": live_rows,
    }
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
    counted as a share of steps and refuses nothing. Rows dropped at a cap
    (``refusal``, a ``CapRefusal``; None until the program's cut states its
    form, the lanes logged only) are counted, logged with the step and, once
    the ranks agree that one of them saw it (``disarm``), disarm the program
    for the rest of the run, since its writes are in place. The live rows
    rowfinite selected out (``rowfinite``: a count, or a flag per row that
    names the requests) are logged with their requests, a diagnostic until
    Compare's two-sided control reads (L706)."""

    refusal: CapRefusal | None = None
    meta_steps: int = 0
    overflow_steps: int = 0
    overcap_steps: int = 0
    rowfinite_steps: int = 0
    rowfinite_rows: int = 0
    # The most entries and sorted rows any step's layer took (how near the
    # caps steps run).
    max_entries: int = 0
    max_sorted: int = 0
    disarmed: str | None = None
    # The first over-cap this rank read in the last ``drain``.
    seen: str | None = None
    pending: list = dataclasses.field(default_factory=list)

    def disarm(self, any_rank: bool) -> None:
        """Disarms the program when any rank read rows dropped at a cap."""
        if any_rank and self.disarmed is None:
            self.disarmed = self.seen or "an over-cap flag read on another rank"

    def push(
        self, step: int, phase: str, req_ids, window: int, meta, rowfinite
    ) -> None:
        if meta is not None or rowfinite is not None:
            self.pending.append((step, phase, tuple(req_ids), window, meta, rowfinite))

    def drain(self, to_host: Callable[[Any], np.ndarray]) -> list[str]:
        """Reads every pending step's words; returns the lines to log."""
        lines = []
        self.seen = None
        for step, phase, req_ids, window, meta, rowfinite in self.pending:
            if meta is not None:
                words = np.asarray(to_host(meta)).reshape(-1)
                entries, rows = int(words[META_ENTRIES]), int(words[META_SORTED])
                self.max_entries = max(self.max_entries, entries)
                self.max_sorted = max(self.max_sorted, rows)
                overflow = int(words[META_OVERCAP])
                self.meta_steps += 1
                self.overflow_steps += bool(overflow)
                lines.append(
                    f"META {phase} step {step}: lanes 0-2 = {entries}, {rows}, "
                    f"{overflow} (most entries, most sorted rows, list1 tile overflow "
                    "OR; lane 2 refuses nothing)"
                )
                why = self.refusal.dropped(words) if self.refusal is not None else None
                if why:
                    self.overcap_steps += 1
                    if self.seen is None:
                        self.seen = (
                            f"rows dropped at a cap at {phase} step {step}: {why}"
                        )
                    lines.append(
                        f"OVERCAP {phase} step {step}: {why}; the program is disarmed "
                        "for the rest of the run"
                    )
            if rowfinite is not None:
                v = np.asarray(to_host(rowfinite))
                # A flag a row in lane 0 of [rows, 128] (Compare's ex.fin), or
                # flat flags, or a count.
                v = v[:, 0] if v.ndim == 2 else v.reshape(-1)
                rows = np.nonzero(v)[0] if v.size > 1 else np.zeros(0, np.int64)
                count = int(rows.size) if v.size > 1 else int(v[0])
                if count:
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
                    lines.append(
                        f"ROWFINITE {phase} step {step}: {count} live rows selected "
                        f"out ({named}; diagnostic until Compare's two-sided control, "
                        "L706)"
                    )
        self.pending.clear()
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


def artifact_hash(root: str, rank: int, tag: str) -> tuple[str, int]:
    """sha256 over the bytes of the compiled artifacts of model tag ``tag``
    under vLLM's compile cache ``root`` for TP rank ``rank`` (relative paths
    below the tag directory, sorted, then each file's bytes), and the file
    count; ``("none", 0)`` without artifacts."""
    dirs = sorted(glob.glob(os.path.join(root, "*", f"rank_{rank}_*", tag)))
    files: list[tuple[str, str]] = []
    for d in dirs:
        for base, _, names in os.walk(d):
            for n in names:
                full = os.path.join(base, n)
                files.append((os.path.relpath(full, d), full))
    if not files:
        return "none", 0
    h = hashlib.sha256()
    for rel, full in sorted(files):
        h.update(rel.encode())
        with open(full, "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()[:16], len(files)


def hash_verdict(hashes: Sequence[str]) -> tuple[str, str]:
    """``("one", hash)`` when every rank holds the same artifact hash,
    ``("unverified", "none")`` when no rank has an artifact, else
    ``("differ", ...)``."""
    distinct = sorted(set(hashes))
    if distinct == ["none"]:
        return "unverified", "none"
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
