#!/usr/bin/env python3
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
# Printf-style formatting stays as validated: this script regenerates the published
# dashboard files byte for byte.
# ruff: noqa: UP031
"""Measured Pareto frontiers (mean TTFT vs new tok/s/chip) from q38pb-prefill RESULT
logs, one chip count per format.

usage: python3 -I analysis/frontier.py --log LOG[:SELECT] [LOG[:SELECT] ...]
           [--cmp CSV ...] [--min-ttft 1.0] [--tie-pct 1] [--chips FMT=N[,FMT=N]]
           [--repeats first|all] [--plateau-pct 1] [--routing ARM=ROUTING[,ARM=ROUTING]]
           [--exclude-suffixes fold,base,fnat] [--md OUT.md]
           [--points-series PREFIX [--points-out FILE]]

Candidates: the gate=ok RESULT cells of each log's candidate arms. Within a log, a later
  line for the same (arm, name, workload, c) replaces an earlier one (compare.py's
  rule). SELECT, a comma list of ARM[@routing=ROUTING] items, sets the log's candidate
  arms (and, optionally, their MoE routing). Without SELECT an arm qualifies unless its
  model ends in -L<n> (a reduced-layer proxy) or its name ends in -<s> for an s in
  --exclude-suffixes (default fold,base,fnat: A/B ablations and the FP8 natural-routing
  control). Proxies never qualify; naming one in SELECT is an error. chips = pp*pcp*tp
  of layout= / 2. RESULT lines missing gate= or another key (cut by a watcher) are
  counted, not used.
MoE routing per arm: SELECT's @routing= or --routing ARM=ROUTING (explicit), else the
  arm's PLAN line in the log (VLLM_MOE_ROUTING_SIMULATION_STRATEGY in its env=; natural
  when absent), else the name rule: a name containing "fu" or ending in "u" =
  uniform_random, any other name = natural. An explicit value wins over the PLAN line
  and the PLAN line over the name; every disagreement is warned. A workload whose
  candidates mix routings is warned.
Copies and repeats (over candidate cells, logs in --log order): a RESULT payload (the
  text after "RESULT ") found in several logs is one measurement; the first log's line
  is used. Job = the job id in the file name, else the most frequent full job id in the
  log text, else the file itself. Two logs of one job holding the same (arm, name,
  workload, c) with different values: the later timestamped line is used (without
  timestamps: the first log's). A repeat = the same config (fmt, model, layout, stages,
  attn, admit, stack, routing, workload, c) from different jobs; it is not a repeat when
  both logs carry PLAN lines for the arms and these differ (moe, flags, scoff, attn,
  mnbt, kv, maxseqs, env, unset, libtpu). --repeats first (default) keeps the earliest
  cell (RESULT timestamp; --log order when a cell has none) and drops the later ones;
  --repeats all keeps every repeat as a candidate (the frontier then takes the best of
  the noise). Both warn.
Frontier: per (fmt, workload) and chip count, over every layout of that count; new
  tok/s/chip = steady_new_tok_s / chips (new uncached prompt tokens/s). Exact dominance
  on the logged decimals (fractions, no tolerance): p dominates q iff ttft(p) <= ttft(q)
  and tpc(p) >= tpc(q), one of them strict; cells equal in both are all kept. It spans
  every TTFT (a cell under the threshold can dominate one above); the tables show TTFT
  >= --min-ttft plus the best cell below (context only). Chart: the best frontier cell
  below --min-ttft (its highest tok/s/chip) is the chart's left end; the other cells
  below are off the chart. From the left end (else from the first cell) a frontier cell
  is charted only when it beats the last charted cell by more than --plateau-pct %; the
  rest stay on the frontier, labelled "no (plateau: +x% ...; off the chart)". Rows sort
  by (TTFT, -tok/s/chip, chips, arm, log, c).
Chip count (one per format): E_k(T) = the best tok/s/chip of the k-chip cells with TTFT
  <= T. At a TTFT budget T, the counts within --tie-pct % of the top E_k tie. The count
  is, in this order: the only count with candidates; --chips FMT=N; the one count that
  leads or ties at every budget >= --min-ttft in every workload; else (mixed, or several
  counts tie everywhere) the geometric-mean rule: per workload, G_k = the
  log(TTFT)-weighted geometric mean of E_k over the common range [max(--min-ttft, each
  count's lowest TTFT), the lowest of the counts' highest TTFTs]; the top G_k wins the
  workload, a count within --tie-pct % of it ties. One winner (the other workloads tie)
  -> it; W1 and W2 winners differ -> the W2 winner, flagged for the user; every workload
  ties -> the higher W2 G_k, flagged. The chosen count's frontier is the main table;
  each other count's frontier follows as a secondary table. Column "vs other counts" = a
  cell's margin over each other count's E_k at the cell's TTFT.
% of floor: from the compare.py --csv row of the cell (log file name, arm name,
  workload, c; else another log's row with the same arm, workload, c and tok_s). "% of
  floor (88 GB/s links)" = measured new tok/s / floor_tok_s (exact floor, 88 GB/s per
  ICI link, no wraparound); "% of gen floor (116 GB/s + wrap)" = measured /
  gen_floor_tok_s (116 GB/s links plus, on 32-chip layouts only, the 2x4x4 y/z
  wraparound). Both floors are at the same concurrency (same layout), not the same TTFT.
  A row whose tok_s differs from the log's value is not used.
--points-series PREFIX: the chosen count's chart cells (the left end below --min-ttft
  and the "yes" cells at or above it) as a JSON list of {series, key, rank, log, arm,
  workload, c, routing, frontier, pct_of_floor, pct_of_gen_floor, ...}. series =
  PREFIX-<wl>-<fmt>-frontier. key = SERIES-c<c> (mk_points' scheme); while keys collide,
  -<chips>c-<arm> and then -<log tag> are appended. rank 1 = the lowest TTFT. Written to
  --points-out (default: stdout, after the markdown). Times are shown in PST.
"""

import argparse
import csv
import gzip
import json
import math
import os
import re
import sys
from collections import Counter
from datetime import UTC, datetime, timedelta, timezone
from fractions import Fraction

LINE = re.compile(r"\bRESULT (arm=\S+ .*)$")
PLAN_LINE = re.compile(r"\bPLAN (arm=\S+ .*)$")
VERSIONS_LINE = re.compile(r"\bARM_SUMMARY arm=(\S+) name=(\S+) versions (.*)$")
STAMP = re.compile(r"\[(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)\]")
PROXY = re.compile(r"-L\d+$")  # model=<dir>-L<n>: a reduced-layer proxy
JOB = re.compile(
    r"(?<![0-9a-z])j-?([0-9a-f]{8})"
)  # job id in a log file name (smoke3-j62e6cf71-...)
FULL_JOB = re.compile(
    r"(?<![0-9A-Za-z-])j-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}(?:-[0-9a-f]{12})?(?![0-9a-f])"
)
ROUTING_ENV = "VLLM_MOE_ROUTING_SIMULATION_STRATEGY"
ROUTING_VALUE = re.compile(r"[a-z][a-z0-9_]*")
PLAN_FLAGS = ("moe", "flags", "scoff", "attn", "mnbt", "kv", "maxseqs")
REQUIRED = ("name", "workload", "c", "layout", "gate")
WL_LABEL = {"w1": "W1 8K fresh", "w2": "W2 120K hit + 8K"}
PRIMARY_WL = "w2"  # the geometric-mean rule's choice when the workloads disagree
FMT_ORDER = ["nvfp4", "fp8"]
CORES_PER_CHIP = 2
COLS = [
    "workload",
    "c",
    "layout",
    "chips",
    "routing",
    "mean TTFT (s)",
    "p90 TTFT (s)",
    "new tok/s",
    "new tok/s/chip",
    "% of floor (88 GB/s links)",
    "% of gen floor (116 GB/s + wrap)",
    "frontier",
    "vs other counts",
    "source",
    "note",
]
RIGHT = {
    "c",
    "chips",
    "mean TTFT (s)",
    "p90 TTFT (s)",
    "new tok/s",
    "new tok/s/chip",
    "% of floor (88 GB/s links)",
    "% of gen floor (116 GB/s + wrap)",
}
WARNINGS = []


def die(msg):
    sys.exit("frontier.py: " + msg)


def warn(msg):
    WARNINGS.append(msg)
    print("frontier.py: warning: " + msg, file=sys.stderr)


def chips_of(layout):
    m = re.fullmatch(r"(?:pp(\d+))?(?:pcp(\d+))?(?:tp(\d+))?", layout or "")
    cores = 1
    for g in m.groups() if m else ():
        cores *= int(g) if g else 1
    if not m or not layout or cores % CORES_PER_CHIP:
        raise ValueError("cannot read chips from layout=%r" % layout)
    return cores // CORES_PER_CHIP


def layout_label(d):
    """PP4xPCP16 etc.; ' cube' when every logged stage box is 2x2x2, ' plane' for other
    pp4pcp16 boxes (compare.py)."""
    lab = "x".join(
        k.upper() + n for k, n in re.findall(r"(pcp|pp|tp)(\d+)", d["layout"])
    )
    shapes = [s for s in d.get("stages", "").split("+") if s and s != "unknown"]
    if shapes and all(s == "2x2x2" for s in shapes):
        lab += " cube"
    elif shapes and d["layout"] == "pp4pcp16":
        lab += " plane"
    return lab


def pst(utc):
    """'2027-01-01T02:56:18Z' -> an aware datetime in America/Los_Angeles (fixed UTC-8
    'PST' without tzdata)."""
    t = datetime.strptime(utc, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
    try:
        from zoneinfo import ZoneInfo

        return t.astimezone(ZoneInfo("America/Los_Angeles"))
    except Exception:  # no tzdata: PST is right for the winter dates these runs have
        return t.astimezone(timezone(timedelta(hours=-8), "PST"))


def window_pst(stamps):
    if not stamps:
        return ""
    a, b = pst(min(stamps)), pst(max(stamps))
    if a.strftime("%Y-%m-%d %H:%M") == b.strftime("%Y-%m-%d %H:%M"):
        return "%s %s" % (a.strftime("%Y-%m-%d %H:%M"), a.tzname())
    if a.date() == b.date():
        return "%s-%s %s" % (
            a.strftime("%Y-%m-%d %H:%M"),
            b.strftime("%H:%M"),
            b.tzname(),
        )
    return "%s %s - %s %s" % (
        a.strftime("%Y-%m-%d %H:%M"),
        a.tzname(),
        b.strftime("%Y-%m-%d %H:%M"),
        b.tzname(),
    )


# --------------------------------------------------------------------------------------
# inputs
# --------------------------------------------------------------------------------------
def parse_plan(payload):
    """A harness PLAN line: {fields (before env=), env {K: V}, unset, libtpu}."""
    fields, env, unset, libtpu, mode = {}, {}, "", "", "fields"
    toks = payload.split()
    for i, t in enumerate(toks):
        if t.startswith("libtpu="):
            libtpu = " ".join([t[len("libtpu=") :]] + toks[i + 1 :])
            break
        if t.startswith("unset="):
            unset, mode = t[len("unset=") :], "after"
            continue
        if t.startswith("env="):
            t, mode = t[len("env=") :], "env"
        if "=" in t and mode != "after":
            k, v = t.split("=", 1)
            (env if mode == "env" else fields)[k] = v
    return dict(fields=fields, env=env, unset=unset, libtpu=libtpu)


def parse_log(path):
    """(RESULT dicts, PLAN dicts by (arm, name), version strings by (arm, name), Counter
    of full job ids, cut lines)."""
    cells, plans, versions, ids, cut = {}, {}, {}, Counter(), 0
    with (gzip.open if path.endswith(".gz") else open)(
        path, "rt", errors="replace"
    ) as fh:
        for i, line in enumerate(fh):
            line = line.rstrip("\n")
            ids.update(FULL_JOB.findall(line))
            m = LINE.search(line)
            if m:
                d = dict(t.split("=", 1) for t in m.group(1).split() if "=" in t)
                if not all(k in d for k in REQUIRED):
                    cut += 1
                    continue
                s = STAMP.search(line[: m.start()])
                d.update(_payload=m.group(1), _utc=s.group(1) if s else None, _line=i)
                cells[(d.get("arm"), d["name"], d["workload"], d["c"])] = d
                continue
            m = PLAN_LINE.search(line)
            if m:
                p = parse_plan(m.group(1))
                plans[(p["fields"].get("arm"), p["fields"].get("name"))] = p
                continue
            m = VERSIONS_LINE.search(line)
            if m:
                versions[(m.group(1), m.group(2))] = m.group(3).strip()
    return list(cells.values()), plans, versions, ids, cut


def job_of(path, ids):
    """(display tag, job key, full job id or None) of a log."""
    b = os.path.basename(path)
    m = JOB.search(b)
    full = ids.most_common(1)[0][0] if ids else None
    if len(ids) > 1:
        warn(
            "%s: the log text names several job ids (%s); the most frequent is "
            "taken as the log's job"
            % (path, ", ".join("%s x%d" % kv for kv in ids.most_common()))
        )
    if m:
        tag = "j-" + m.group(1)
        if full and full[:10] != tag:
            warn(
                "%s: the file name says %s, the log text names %s; the file "
                "name is used" % (path, tag, full)
            )
            full = None
        return tag, tag, full
    if full:
        return full[:10], full[:10], full
    for suf in (".gz", ".txt", ".log", "-results"):
        b = b[: -len(suf)] if b.endswith(suf) else b
    return b, os.path.realpath(path), None


def parse_spec(spec):
    """LOG[:ARM[@routing=R],...] -> (path, None | {arm: routing or None})."""
    if os.path.exists(spec) or ":" not in spec:
        return spec, None
    path, sel = spec.rsplit(":", 1)
    select = {}
    for item in sel.split(","):
        if not item:
            continue
        name, _, opt = item.partition("@")
        k, _, v = opt.partition("=")
        if opt and (k != "routing" or not ROUTING_VALUE.fullmatch(v)):
            die(
                "--log %s: SELECT item %r: use ARM or "
                "ARM@routing=<uniform_random|natural>" % (spec, item)
            )
        select[name] = v or None
    if not select:
        die("empty SELECT in --log %s" % spec)
    return path, select


def parse_pairs(vals, what, check):
    out = {}
    for item in (i for v in vals or () for i in v.split(",") if i):
        k, sep, v = item.partition("=")
        if not sep or not k or not check(v):
            die(
                "%s %r: use %s"
                % (
                    what,
                    item,
                    {
                        "--chips": "FMT=N (e.g. nvfp4=16)",
                        "--routing": "ARM=<uniform_random|natural>",
                    }[what],
                )
            )
        k = k.lower() if what == "--chips" else k
        if out.get(k, v) != v:
            die("%s gives %s twice" % (what, k))
        out[k] = v
    return out


def name_routing(name):
    return "uniform_random" if "fu" in name or name.endswith("u") else "natural"


def resolve_routing(path, name, arm_ids, sel_value, opt_value, plans):
    """(routing, source) of a candidate arm."""
    if sel_value and opt_value and sel_value != opt_value:
        warn(
            "%s %s: SELECT says routing %s, --routing says %s; SELECT is used"
            % (path, name, sel_value, opt_value)
        )
    explicit = sel_value or opt_value
    plan = next((plans[(i, name)] for i in sorted(arm_ids) if (i, name) in plans), None)
    by_plan = (plan["env"].get(ROUTING_ENV) or "natural") if plan else None
    if explicit:
        if by_plan and by_plan != explicit:
            warn(
                "%s %s: routing %s given, but the arm's PLAN line sets %s; the "
                "given value is used" % (path, name, explicit, by_plan)
            )
        return explicit, "option"
    if by_plan:
        if by_plan != name_routing(name):
            warn(
                "%s %s: the PLAN line sets routing %s, the name rule says %s; "
                "the PLAN line is used" % (path, name, by_plan, name_routing(name))
            )
        return by_plan, "PLAN line"
    return name_routing(name), "name rule"


def make_cell(path, job, d, route, plan, version, order):
    where = "%s %s %s c%s" % (job[0], d["name"], d["workload"], d["c"])
    try:
        c, chips = int(d["c"]), chips_of(d["layout"])
        tok, ttft = Fraction(d["steady_new_tok_s"]), Fraction(d["mean_ttft_s"])
    except (KeyError, ValueError, ZeroDivisionError) as e:
        warn("%s: skipped (%s)" % (where, e))
        return None
    if tok <= 0 or ttft <= 0:
        warn("%s: skipped (tok/s %s, TTFT %s)" % (where, tok, ttft))
        return None
    return dict(
        log=path,
        tag=job[0],
        job=job[1],
        jobid=job[2],
        arm=d["name"],
        arm_index=d.get("arm", ""),
        wl=d["workload"].lower(),
        fmt=d.get("fmt", "?").lower(),
        model=d.get("model", ""),
        layout=d["layout"],
        stages=d.get("stages", ""),
        attn=d.get("attn", ""),
        admit=d.get("admit", ""),
        stack=d.get("stack", "?"),
        label=layout_label(d),
        chips=chips,
        c=c,
        tok=tok,
        ttft=ttft,
        tpc=tok / chips,
        p90=d.get("p90_ttft_s", ""),
        routing=route[0],
        routing_src=route[1],
        plan=plan,
        versions=version,
        utc=d["_utc"],
        payload=d["_payload"],
        order=(order, d["_line"]),
        pct=None,
        gpct=None,
        floor=None,
        gen_floor=None,
        notes=[],
    )


def load(specs, suffixes, routing_opt):
    cells, inputs, seen = [], [], set()
    for order, spec in enumerate(specs):
        path, select = parse_spec(spec)
        if os.path.realpath(path) in seen:
            die("log %s given twice" % path)
        seen.add(os.path.realpath(path))
        try:
            rows, plans, versions, ids, cut = parse_log(path)
        except OSError as e:
            die("cannot read %s: %s" % (path, e))
        job = job_of(path, ids)
        models, fmts, arm_ids = {}, {}, {}
        for d in rows:
            models.setdefault(d["name"], set()).add(d.get("model", ""))
            fmts.setdefault(d["name"], set()).add(d.get("fmt", "?").lower())
            arm_ids.setdefault(d["name"], set()).add(d.get("arm", ""))
        proxy = {n for n, ms in models.items() if any(PROXY.search(m) for m in ms)}
        why = {}
        if select is None:
            for n in models:
                s = next((s for s in suffixes if n.endswith("-" + s)), None)
                if n in proxy or s:
                    why[n] = (
                        ("proxy model " + ",".join(sorted(models[n])))
                        if n in proxy
                        else "suffix -" + s
                    )
        else:
            bad = sorted(set(select) & proxy)
            if bad:
                die(
                    "%s: SELECT names reduced-layer proxy arm(s) %s (model "
                    "...-L<n>); proxies never enter the frontier"
                    % (path, ", ".join(bad))
                )
            missing = sorted(set(select) - set(models))
            if missing:
                warn(
                    "%s: SELECT arm(s) not in the log: %s" % (path, ", ".join(missing))
                )
            why = {n: "not in SELECT" for n in models if n not in select}
        cand = set(models) - set(why)
        routes = {
            n: resolve_routing(
                path, n, arm_ids[n], (select or {}).get(n), routing_opt.get(n), plans
            )
            for n in sorted(cand)
        }
        n_ok = n_gate = 0
        for d in rows:
            if d["name"] not in cand:
                continue
            if d["gate"] != "ok":
                n_gate += 1
                continue
            key = (d.get("arm"), d["name"])
            cell = make_cell(
                path,
                job,
                d,
                routes[d["name"]],
                plans.get(key),
                versions.get(key),
                order,
            )
            if cell:
                cells.append(cell)
                n_ok += 1
        if cut:
            warn(
                "%s: %d RESULT line(s) lack gate=/name=/workload=/c=/layout= "
                "(cut short, e.g. by a watcher's 500-char "
                "limit) and are not used; feed the pod log (-h0.log) or its "
                "RESULT lines" % (path, cut)
            )
        inputs.append(
            dict(
                path=path,
                tag=job[0],
                jobid=job[2],
                rule="SELECT" if select else "default rule",
                cand=sorted(cand),
                why=why,
                fmts=fmts,
                n_ok=n_ok,
                n_gate=n_gate,
                routes=routes,
            )
        )
    return cells, inputs


def plan_sig(p):
    return tuple(p["fields"].get(k) for k in PLAN_FLAGS) + (
        tuple(sorted(p["env"].items())),
        p["unset"],
        p["libtpu"],
    )


def plan_diff(x, y):
    """Names of the harness flags in which the PLAN lines of two cells differ ([] =
    same, or a PLAN line missing)."""
    if x["plan"] is None or y["plan"] is None:
        return []
    names = list(PLAN_FLAGS) + ["env", "unset", "libtpu"]
    return [
        n
        for n, a, b in zip(names, plan_sig(x["plan"]), plan_sig(y["plan"]), strict=True)
        if a != b
    ]


def config_key(x):
    return (
        x["fmt"],
        x["model"],
        x["layout"],
        x["stages"],
        x["attn"],
        x["admit"],
        x["stack"],
        x["routing"],
        x["wl"],
        x["c"],
    )


def short(x):
    return "%s %s %s c%d" % (x["tag"], x["arm"], x["wl"], x["c"])


def spread(y, x):
    """y against x: '+0.12% tok/s, -0.12% TTFT'."""
    return "%+.2f%% tok/s, %+.2f%% TTFT" % (
        float(y["tok"] / x["tok"] - 1) * 100,
        float(y["ttft"] / x["ttft"] - 1) * 100,
    )


def dedupe(cells, mode):
    """Drop copies of one measurement, stale lines of one job and (mode 'first') repeats
    across jobs."""
    cells = sorted(cells, key=lambda x: x["order"])
    first, out, copies = {}, [], Counter()
    for x in cells:
        y = first.setdefault(x["payload"], x)
        if y is x:
            out.append(x)
        else:
            copies[(x["log"], y["log"])] += 1
    for (a, b), n in sorted(copies.items()):
        warn(
            "%s: %d candidate RESULT line(s) identical to lines of %s (one "
            "measurement in two files); the lines of %s "
            "are used" % (a, n, b, b)
        )
    same = {}
    # two logs of one job (e.g. a snapshot and the pod log) with different lines for one
    # cell
    for x in out:
        k = (x["job"], x["arm_index"], x["arm"], x["wl"], x["c"])
        y = same.setdefault(k, x)
        if y is not x:
            later = x if x["utc"] and y["utc"] and x["utc"] > y["utc"] else y
            warn(
                "%s and %s (job %s) hold different lines for %s %s c%d; the %s "
                "line of %s is used"
                % (
                    y["log"],
                    x["log"],
                    x["tag"],
                    x["arm"],
                    x["wl"],
                    x["c"],
                    "later" if x["utc"] and y["utc"] else "first",
                    later["log"],
                )
            )
            same[k] = later
    out = [
        x
        for x in out
        if same[(x["job"], x["arm_index"], x["arm"], x["wl"], x["c"])] is x
    ]
    groups = {}
    for x in out:
        groups.setdefault(config_key(x), []).append(x)
    kept = []
    for xs in groups.values():
        if len({x["job"] for x in xs}) < 2:
            kept += xs
            continue
        timed = all(x["utc"] for x in xs)
        xs.sort(key=lambda x: (x["utc"], x["order"]) if timed else x["order"])
        keep = []
        for y in xs:
            ref, differ = None, []
            for x in keep:
                if x["job"] != y["job"]:
                    d = plan_diff(x, y)
                    if not d:
                        ref = x
                        break
                    differ.append((x, d))
            if ref is None:
                for x, d in differ:
                    warn(
                        "%s and %s: same RESULT config, but the PLAN lines "
                        "differ in %s; both stay candidates"
                        % (short(x), short(y), ", ".join(d))
                    )
                keep.append(y)
                continue
            known = (
                "PLAN lines compared"
                if ref["plan"] and y["plan"]
                else "harness flags not compared (no PLAN line)"
            )
            if mode == "first":
                warn(
                    "--repeats first: %s repeats %s (%s; %s): not used"
                    % (short(y), short(ref), spread(y, ref), known)
                )
                ref["notes"].append(
                    "repeat %s %s: %s (not used)" % (y["tag"], y["arm"], spread(y, ref))
                )
            else:
                warn(
                    "--repeats all: %s repeats %s (%s; %s): both are candidates"
                    % (short(y), short(ref), spread(y, ref), known)
                )
                y["notes"].append(
                    "repeat of %s %s (%s)" % (ref["tag"], ref["arm"], spread(y, ref))
                )
                keep.append(y)
        kept += keep
    return sorted(kept, key=lambda x: x["order"])


def num(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) and x > 0 else None


def attach_floors(cells, paths):
    """(cells with a floor, of them matched by value to another log's row)."""
    by_log, by_val = {}, {}
    for p in paths:
        try:
            with open(p, newline="") as fh:
                rows = list(csv.DictReader(fh))
        except OSError as e:
            die("cannot read %s: %s" % (p, e))
        for r in rows:
            try:
                k = (r["name"], r["workload"].lower(), int(r["c"]))
            except (KeyError, ValueError, AttributeError, TypeError):
                continue
            lk = (os.path.basename(r.get("log") or ""),) + k
            old = by_log.setdefault(lk, r)
            if old is not r and (
                old.get("floor_tok_s"),
                old.get("gen_floor_tok_s"),
            ) != (r.get("floor_tok_s"), r.get("gen_floor_tok_s")):
                warn(
                    "%s: second compare row for %s with other floors; the first is used"
                    % (p, "/".join(map(str, lk)))
                )
            by_val.setdefault(k, []).append(r)

    def same_tok(r, x):
        t = num(r.get("tok_s"))
        return t is not None and abs(t - float(x["tok"])) <= 1e-9 * float(x["tok"])

    matched = by_value = 0
    for x in cells:
        k = (x["arm"], x["wl"], x["c"])
        r, other = by_log.get((os.path.basename(x["log"]),) + k), False
        if r is None or not same_tok(r, x):
            alt = next((q for q in by_val.get(k, ()) if same_tok(q, x)), None)
            if r is not None and alt is None:
                warn(
                    "%s: compare row tok_s %s != log %s; floor not used"
                    % (short(x), r.get("tok_s"), float(x["tok"]))
                )
                continue
            r, other = alt, True
        if r is None:
            continue
        if r.get("chips") and r["chips"] != str(x["chips"]):
            warn(
                "%s: compare row says %s chips, layout says %d"
                % (short(x), r["chips"], x["chips"])
            )
        x["floor"], x["gen_floor"] = (
            num(r.get("floor_tok_s")),
            num(r.get("gen_floor_tok_s")),
        )
        x["pct"] = 100.0 * float(x["tok"]) / x["floor"] if x["floor"] else None
        x["gpct"] = 100.0 * float(x["tok"]) / x["gen_floor"] if x["gen_floor"] else None
        if x["pct"] is not None or x["gpct"] is not None:
            matched += 1
            by_value += other
    return matched, by_value


# --------------------------------------------------------------------------------------
# frontier and chip count
# --------------------------------------------------------------------------------------
def dominates(p, q):
    return (
        p["ttft"] <= q["ttft"]
        and p["tpc"] >= q["tpc"]
        and (p["ttft"] < q["ttft"] or p["tpc"] > q["tpc"])
    )


def order(x):
    return (x["ttft"], -x["tpc"], x["chips"], x["arm"], x["log"], x["c"])


def frontier(cells):
    return sorted(
        (q for q in cells if not any(dominates(p, q) for p in cells)), key=order
    )


def best_within(cells, t):
    ok = [x for x in cells if x["ttft"] <= t]
    return min(ok, key=lambda x: (-x["tpc"],) + order(x)) if ok else None


def shown(front, t0):
    """(in-region cells, context cells): TTFT >= t0, and the best frontier cell below t0
    (with its exact ties)."""
    below = [x for x in front if x["ttft"] < t0]
    ctx = (
        [
            x
            for x in below
            if (x["ttft"], x["tpc"]) == (below[-1]["ttft"], below[-1]["tpc"])
        ]
        if below
        else []
    )
    return [x for x in front if x["ttft"] >= t0], ctx


def labels(front, t0, t0s, plateau):
    """id -> (frontier label, notes) for the cells of one frontier.

    The chart's left end is the best frontier cell below --min-ttft (the highest
    tok/s/chip there, with its exact ties: the cells shown() gives as context), labelled
    "yes, < t0 s (left end of the chart)"; the other cells below --min-ttft are off the
    chart. From the left end (or, with no cell below, from the first cell, which is
    kept) a cell is charted only when it beats the best charted cell at a lower TTFT by
    more than --plateau-pct; the others are labelled "no (plateau: ...)".
    """
    out = {}
    below = [x for x in front if x["ttft"] < t0]
    left = (
        below[-1] if below else None
    )  # frontier order: the last cell below t0 has the most tok/s/chip there
    best = None
    for x in front:
        notes = [
            "tie with " + short(y)
            for y in front
            if y is not x and (y["ttft"], y["tpc"]) == (x["ttft"], x["tpc"])
        ]
        if x["ttft"] < t0 and (x["ttft"], x["tpc"]) != (left["ttft"], left["tpc"]):
            out[id(x)] = (
                "no (< %s s, under the left end c%d: %+.2f%% tok/s/chip; off the chart)"
                % (t0s, left["c"], float(x["tpc"] / left["tpc"] - 1) * 100),
                notes + x["notes"],
            )
            continue
        if x["ttft"] < t0:
            lab = "yes, < %s s (left end of the chart)" % t0s
            best = x
        elif best is None or plateau <= 0 or x["tpc"] > best["tpc"] * (1 + plateau):
            lab = "yes"
            best = x
        else:
            r = float(x["ttft"] / best["ttft"])
            lab = "no (plateau: %+.2f%% over c%d for %sx TTFT; off the chart)" % (
                float(x["tpc"] / best["tpc"] - 1) * 100,
                best["c"],
                ("%.2f" if r < 1.1 else "%.1f") % r,
            )
        out[id(x)] = (lab, notes + x["notes"])
    return out


def margins(x, by_k):
    """[(k, margin % or None when k has no cell within x's TTFT)] of x's tok/s/chip over
    each other count's E_k."""
    out = []
    for k in sorted(by_k):
        if k != x["chips"]:
            b = best_within(by_k[k], x["ttft"])
            out.append((k, None if b is None else float(x["tpc"] / b["tpc"] - 1) * 100))
    return out


def vs_text(x, by_k):
    return (
        "; ".join(
            ("no %dc cell <= %.2f s" % (k, float(x["ttft"])))
            if m is None
            else "%s vs %dc" % (pct(m), k)
            for k, m in margins(x, by_k)
        )
        or "-"
    )


def budget_segments(by_k, t0, tol):
    """Merged TTFT-budget intervals from t0 up: [{lead: k | 'tie' | None, tops, start,
    end (None = open), margins}]."""
    ts = sorted(
        {t0} | {x["ttft"] for cs in by_k.values() for x in cs if x["ttft"] > t0}
    )
    segs = []
    for i, t in enumerate(ts):
        have = {
            k: b["tpc"]
            for k, b in ((k, best_within(cs, t)) for k, cs in by_k.items())
            if b
        }
        tops, lead, m = frozenset(), None, None
        if have:
            top = max(have.values())
            tops = frozenset(k for k, v in have.items() if v * (1 + tol) >= top)
            lead = next(iter(tops)) if len(tops) == 1 else "tie"
            rest = [v for k, v in have.items() if k not in tops]
            if lead != "tie" and rest and len(have) == len(by_k):
                m = float(top / max(rest) - 1) * 100
        end = ts[i + 1] if i + 1 < len(ts) else None
        if segs and segs[-1]["lead"] == lead and segs[-1]["tops"] == tops:
            segs[-1]["end"] = end
            segs[-1]["margins"].append(m)
        else:
            segs.append(dict(lead=lead, tops=tops, start=t, end=end, margins=[m]))
    return segs


def seg_text(s, with_margin=True):
    who = (
        "no cell"
        if s["lead"] is None
        else "tie (%s)" % ", ".join("%dc" % k for k in sorted(s["tops"]))
        if s["lead"] == "tie"
        else "%dc" % s["lead"]
    )
    span = (
        ("[%.2f, %.2f) s" % (s["start"], s["end"]))
        if s["end"] is not None
        else "from %.2f s" % s["start"]
    )
    if not with_margin or s["lead"] in (None, "tie"):
        return "%s %s" % (who, span)
    ms = [m for m in s["margins"] if m is not None]
    extra = []
    if ms:
        lo, hi = min(ms), max(ms)
        extra.append(
            pct(lo) if pct(lo) == pct(hi) else "%s..%s" % (pct(lo)[:-1], pct(hi))
        )
    if len(ms) < len(s["margins"]):
        extra.append("another count has no cell within part of it")
    return "%s %s%s" % (who, span, (" (" + "; ".join(extra) + ")") if extra else "")


def geo_means(f, pool, t0, tol):
    """G_k of one workload over the common TTFT range of the counts in pool that have
    cells in it."""
    have = {k: f["by_k"][k] for k in pool if k in f["by_k"]}
    if len(have) < 2:
        return dict(only=sorted(have))
    first = {k: min(x["ttft"] for x in cs) for k, cs in have.items()}
    lo = max([t0] + list(first.values()))
    hi = min(max(x["ttft"] for x in cs) for cs in have.values())
    start = max(t0, min(first.values()))  # budgets below it: no count has a cell
    late = [
        "no %dc cell below %.2f s" % (k, v)
        for k, v in sorted(first.items())
        if v > start
    ]
    if hi <= lo:
        return dict(lo=lo, hi=hi, gm=None, late=late)
    ts = sorted(
        {lo, hi}
        | {x["ttft"] for cs in have.values() for x in cs if lo < x["ttft"] < hi}
    )
    span = math.log(float(hi / lo))
    gm = {
        k: math.exp(
            sum(
                math.log(float(best_within(cs, a)["tpc"])) * math.log(float(b / a))
                for a, b in zip(ts, ts[1:], strict=False)
            )
            / span
        )
        for k, cs in have.items()
    }
    top = max(gm.values())
    lead = min(k for k, v in gm.items() if v == top)
    tied = sorted(k for k, v in gm.items() if v * (1 + tol) >= top)
    return dict(
        lo=lo,
        hi=hi,
        gm=gm,
        lead=lead,
        tied=tied,
        late=late,
        margin=(top / max(v for k, v in gm.items() if k != lead) - 1) * 100,
    )


def decide(fmt, facts, t0, tol, forced):
    """The chip count of one format; facts = [{wl, by_k, segs, cells}] in workload
    order."""
    counts = sorted({k for f in facts for k in f["by_k"]})
    dec = dict(
        k=None, rule_k=None, how=None, counts=counts, gm={}, flags=[], pool=counts
    )
    if not counts:
        return dec
    never = set(counts)
    for f in facts:
        never &= set(f["by_k"])
        for s in f["segs"]:
            if s["lead"] is not None:
                never &= s["tops"]
    if len(counts) == 1:
        dec.update(rule_k=counts[0], how="only")
    elif len(never) == 1:
        dec.update(rule_k=next(iter(never)), how="budget")
    else:
        pool = sorted(never) if never else counts
        gm = {f["wl"]: geo_means(f, pool, t0, tol) for f in facts}
        won = {
            wl: g["lead"] for wl, g in gm.items() if g.get("gm") and len(g["tied"]) == 1
        }
        won.update(
            {wl: g["only"][0] for wl, g in gm.items() if len(g.get("only", ())) == 1}
        )
        flags = []
        if len(set(won.values())) == 1:
            k = next(iter(won.values()))
        elif won:
            k = won.get(PRIMARY_WL, won[sorted(won)[-1]])
            flags.append(
                "the workloads disagree (%s); defaulting to %dc, the %s winner"
                % (
                    ", ".join(
                        "%s prefers %dc" % (wl.upper(), v)
                        for wl, v in sorted(won.items())
                    ),
                    k,
                    PRIMARY_WL.upper()
                    if PRIMARY_WL in won
                    else sorted(won)[-1].upper(),
                )
            )
        else:
            g = (
                gm.get(PRIMARY_WL)
                if (gm.get(PRIMARY_WL) or {}).get("gm")
                else next((g for g in gm.values() if g.get("gm")), None)
            )
            if g:
                k = g["lead"]
                flags.append(
                    "G_k ties within the tolerance in every workload; "
                    "defaulting to %dc, the top %s G_k "
                    "(fewer chips on an exact tie)"
                    % (
                        k,
                        PRIMARY_WL.upper() if g is gm.get(PRIMARY_WL) else "available",
                    )
                )
            else:
                own = Counter(
                    x["chips"]
                    for f in facts
                    for x in shown(frontier(f["cells"]), t0)[0]
                    if x["chips"] in pool
                )
                k = min(pool, key=lambda j: (-own[j], j))
                flags.append(
                    "no common TTFT range >= the threshold in any workload; "
                    "defaulting to %dc, the count "
                    "owning the most combined-frontier cells" % k
                )
        dec.update(
            rule_k=k, how="gm", gm=gm, flags=flags, pool=pool, tie_all=len(never) > 1
        )
    dec["k"] = dec["rule_k"]
    if fmt in forced:  # the user's choice: the rule's flags are moot
        dec.update(k=forced[fmt], how_rule=dec["how"], how="forced", flags=[])
    return dec


# --------------------------------------------------------------------------------------
# markdown
# --------------------------------------------------------------------------------------
def pct(m):
    """A signed margin in %: one decimal, two below 0.1%."""
    return ("%+.1f%%" if abs(m) >= 0.1 else "%+.2f%%") % m


def f2(x):
    try:
        return "%.2f" % float(x)
    except (TypeError, ValueError):
        return "-"


def row(x, by_k, lab):
    vals = {
        "workload": WL_LABEL.get(x["wl"], x["wl"].upper()),
        "c": str(x["c"]),
        "layout": x["label"],
        "chips": str(x["chips"]),
        "routing": x["routing"],
        "mean TTFT (s)": f2(x["ttft"]),
        "p90 TTFT (s)": f2(x["p90"]),
        "new tok/s": "{:,.0f}".format(float(x["tok"])),
        "new tok/s/chip": "{:,.0f}".format(float(x["tpc"])),
        "% of floor (88 GB/s links)": "-" if x["pct"] is None else "%.0f" % x["pct"],
        "% of gen floor (116 GB/s + wrap)": "-"
        if x["gpct"] is None
        else "%.0f" % x["gpct"],
        "frontier": lab[0],
        "vs other counts": vs_text(x, by_k),
        "source": "%s %s" % (x["tag"], x["arm"]),
        "note": "; ".join(lab[1]),
    }
    return "| " + " | ".join(vals[c] for c in COLS) + " |"


def table(rows_):
    return [
        "| " + " | ".join(COLS) + " |",
        "|" + "|".join("---:" if c in RIGHT else "---" for c in COLS) + "|",
    ] + rows_


def count_table(k, by_k, t0, t0s, plateau, role):
    front = frontier(by_k[k])
    labs = labels(front, t0, t0s, plateau)
    region, ctx = shown(front, t0)
    out = [
        "%d-chip frontier (%s; %d candidate cells): TTFT >= %s s, plus the "
        "best cell below." % (k, role, len(by_k[k]), t0s),
        "",
    ]
    out += table([row(x, by_k, labs[id(x)]) for x in ctx + region])
    if not region:
        out += ["", "No %d-chip frontier cell at TTFT >= %s s." % (k, t0s)]
    return out, ctx + region, labs


def section(fmt, f, dec, t0, t0s, plateau, tol_s):
    """Markdown lines of one (fmt, workload); the chosen count's frontier cells at TTFT
    >= t0 with their labels."""
    by_k, k0, wl = f["by_k"], dec["k"], f["wl"]
    out = ["## %s %s: %d chips" % (fmt.upper(), WL_LABEL.get(wl, wl.upper()), k0), ""]
    stacks = sorted({x["stack"] for x in f["cells"]})
    if len(stacks) > 1:
        out += [
            "**Warning: candidates come from different stacks (%s).**"
            % ", ".join(stacks),
            "",
        ]
    routes = Counter(x["routing"] for x in f["cells"])
    if len(routes) > 1:
        msg = "candidates of %s %s mix MoE routing (%s)" % (
            fmt.upper(),
            wl.upper(),
            ", ".join(
                "%s: %d cell%s" % (r, n, "" if n == 1 else "s")
                for r, n in sorted(routes.items())
            ),
        )
        warn(msg)
        out += ["**Warning: %s.**" % msg, ""]
    region, labs = [], {}
    if k0 in by_k:
        lines, region, labs = count_table(
            k0, by_k, t0, t0s, plateau, "the chosen count"
        )
        out += lines
    else:
        out.append("No %d-chip candidate cells in %s." % (k0, wl.upper()))
    if len(by_k) > 1:
        out += [
            "",
            "Best new tok/s/chip within a TTFT budget (leader of E_k and its "
            "margin over the runner-up; counts "
            "within %s%% tie): %s."
            % (tol_s, "; ".join(seg_text(s) for s in f["segs"])),
        ]
    for k in sorted(by_k):
        if k != k0:
            out += [""] + count_table(
                k, by_k, t0, t0s, plateau, "secondary, not the chosen count"
            )[0]
    out.append("")
    return out, [
        (x, labs[id(x)][0]) for x in region if labs[id(x)][0].startswith("yes")
    ]


def own_text(facts, t0s, t0):
    own = Counter(x["chips"] for f in facts for x in shown(frontier(f["cells"]), t0)[0])
    n = sum(own.values())
    if not n:
        return "no frontier cell at TTFT >= %s s" % t0s
    if len({k for f in facts for k in f["by_k"]}) == 1:
        return "%d frontier cells at TTFT >= %s s" % (n, t0s)
    return "combined frontier of all counts at TTFT >= %s s: %s" % (
        t0s,
        ", ".join("%dc %d/%d cells" % (k, own[k], n) for k in sorted(own)),
    )


def gm_text(dec, tol_s):
    parts = []
    for wl, g in dec["gm"].items():
        if "only" in g:
            parts.append(
                "%s: %s"
                % (
                    wl.upper(),
                    "only %dc has cells" % g["only"][0] if g["only"] else "no cells",
                )
            )
        elif g["gm"] is None:
            parts.append(
                "%s: no common TTFT range (%.2f-%.2f s)"
                % (wl.upper(), g["lo"], g["hi"])
            )
        else:
            vals = " vs ".join(
                "%dc %s" % (k, "{:,.0f}".format(v))
                for k, v in sorted(g["gm"].items(), key=lambda kv: -kv[1])
            )
            res = ("%dc %s" % (g["lead"], pct(g["margin"]))) + (
                ", a tie within %s%%" % tol_s if len(g["tied"]) > 1 else ""
            )
            parts.append(
                "%s over [%.2f, %.2f] s: %s (%s)%s"
                % (
                    wl.upper(),
                    g["lo"],
                    g["hi"],
                    vals,
                    res,
                    ("; " + ", ".join(g["late"])) if g["late"] else "",
                )
            )
    return "; ".join(parts)


def verdict(fmt, dec, facts, t0, t0s, tol_s, inputs):
    F = fmt.upper()
    if not dec["counts"]:
        ex = list(
            dict.fromkeys(
                "%s %s (%s)" % (i["tag"], n, w)
                for i in inputs
                for n, w in sorted(i["why"].items())
                if fmt in i["fmts"].get(n, ())
            )
        )
        return "%s: no candidate cells%s." % (
            F,
            (" (excluded arms: " + ", ".join(ex) + ")") if ex else "",
        )
    wls = " and ".join(f["wl"].upper() for f in facts)
    partial = [
        "%s: %s only"
        % (f["wl"].upper(), "/".join("%dc" % k for k in sorted(f["by_k"])))
        for f in facts
        if sorted(f["by_k"]) != dec["counts"]
    ]
    qual = (" (" + "; ".join(partial) + ")") if partial else ""
    own = own_text(facts, t0s, t0)
    how = dec.get("how_rule", dec["how"])
    k = dec["rule_k"]
    if how == "only":
        why = "%d chips, the only chip count with candidate cells (%s)" % (k, wls)
    elif how == "budget":
        ms = [
            m
            for f in facts
            if k in f["by_k"]
            for x in shown(frontier(f["by_k"][k]), t0)[0]
            for _, m in margins(x, f["by_k"])
            if m is not None
        ]
        by = (
            " (its frontier cells %s..%s over the best other-count cell within "
            "the same TTFT)" % (pct(min(ms))[:-1], pct(max(ms)))
            if ms
            else ""
        )
        why = (
            "%d chips: leads or ties (within %s%%) the best new tok/s/chip at "
            "every TTFT budget >= %s s in %s%s%s" % (k, tol_s, t0s, wls, qual, by)
        )
    else:
        if dec.get("tie_all"):
            mixed = "%s lead or tie at every TTFT budget >= %s s" % (
                " and ".join("%dc" % j for j in dec["pool"]),
                t0s,
            )
        else:
            mixed = "budget leads are mixed: " + "; ".join(
                "%s: %s"
                % (
                    f["wl"].upper(),
                    ", ".join(seg_text(s, False) for s in f["segs"])
                    if f["segs"]
                    else "%s only" % "/".join("%dc" % j for j in sorted(f["by_k"])),
                )
                for f in facts
            )
        why = "%d chips by the geometric-mean rule (%s). G_k: %s" % (
            k,
            mixed,
            gm_text(dec, tol_s),
        )
    text = "%s: %s; %s." % (F, why, own)
    if dec["how"] == "forced":
        text = "%s: %d chips, forced by --chips %s=%d (the rule: %s); %s." % (
            F,
            dec["k"],
            fmt,
            dec["k"],
            why,
            own,
        )
    if dec["flags"]:
        text += " **Flag for the user: %s; force a count with --chips %s=N.**" % (
            "; ".join(dec["flags"]),
            fmt,
        )
    return text


def point_entries(chosen, prefix, decs):
    out = []
    for (fmt, wl), xs in chosen:
        series = "%s-%s-%s-frontier" % (prefix, wl, fmt)
        keys = ["%s-c%d" % (series, x["c"]) for x, _ in xs]
        for extra in (
            lambda x: "-%dc-%s" % (x["chips"], x["arm"]),
            lambda x: "-" + x["tag"],
        ):
            dup = {k for k in keys if keys.count(k) > 1}
            keys = [
                k + extra(x) if k in dup else k
                for k, (x, _) in zip(keys, xs, strict=True)
            ]
        if len(set(keys)) < len(keys):
            die("frontier point keys still collide in series %s: %s" % (series, keys))
        for rank, (k, (x, lab)) in enumerate(zip(keys, xs, strict=True), 1):
            e = dict(
                series=series,
                key=k,
                rank=rank,
                log=os.path.abspath(x["log"]),
                arm=x["arm"],
                arm_index=x["arm_index"],
                workload=wl,
                c=x["c"],
                fmt=fmt,
                chips=x["chips"],
                chips_rule=decs[fmt]["how"],
                layout=x["layout"],
                stages=x["stages"],
                routing=x["routing"],
                routing_source=x["routing_src"],
                mean_ttft_s=float(x["ttft"]),
                new_token_throughput_per_chip=round(float(x["tpc"]), 1),
                frontier=lab,
                pct_of_floor=None if x["pct"] is None else round(x["pct"], 1),
                pct_of_gen_floor=None if x["gpct"] is None else round(x["gpct"], 1),
                source_job=x["jobid"] or x["tag"],
                measured_utc=x["utc"],
            )
            if x["plan"]:
                e["harness"] = {
                    n: x["plan"]["fields"][n]
                    for n in PLAN_FLAGS
                    if n in x["plan"]["fields"]
                }
            if x["versions"]:
                e["versions"] = x["versions"]
            out.append(e)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--log", action="extend", nargs="+", required=True, metavar="LOG[:SELECT]"
    )
    ap.add_argument(
        "--cmp",
        action="extend",
        nargs="+",
        default=[],
        metavar="CSV",
        help="compare.py --csv outputs",
    )
    ap.add_argument(
        "--min-ttft",
        default="1.0",
        help="TTFT region of interest: mean TTFT >= this (s; default 1.0)",
    )
    ap.add_argument(
        "--tie-pct",
        default="1",
        help="chip counts within this %% of the best E_k (or G_k) tie (default 1)",
    )
    ap.add_argument(
        "--chips",
        action="append",
        metavar="FMT=N",
        help="force the chip count of a format (repeatable)",
    )
    ap.add_argument(
        "--repeats",
        choices=("first", "all"),
        default="first",
        help="same config from different jobs: keep the earliest cell (first, "
        "default) or all",
    )
    ap.add_argument(
        "--plateau-pct",
        "--marginal",
        dest="plateau",
        default="1",
        help="label frontier cells gaining < this %% over the previous one as "
        "plateau (0 = off)",
    )
    ap.add_argument(
        "--routing",
        action="append",
        metavar="ARM=ROUTING",
        help="MoE routing of arms by name in every log (uniform_random|natural); "
        "SELECT's @routing= wins",
    )
    ap.add_argument("--md", help="also write the markdown here")
    ap.add_argument(
        "--points-series",
        metavar="PREFIX",
        help="emit the chosen count's frontier points as series "
        "PREFIX-<wl>-<fmt>-frontier",
    )
    ap.add_argument(
        "--points-out",
        default="-",
        help="file for the points JSON (default -: stdout after the markdown)",
    )
    ap.add_argument(
        "--exclude-suffixes",
        default="fold,base,fnat",
        help="default rule: arm names ending in -<s> are not candidates (comma "
        "list; '' = none)",
    )
    a = ap.parse_args()
    fr = {}
    for opt, v in (
        ("--min-ttft", a.min_ttft),
        ("--tie-pct", a.tie_pct),
        ("--plateau-pct", a.plateau),
    ):
        try:
            fr[opt] = Fraction(v)
        except (ValueError, ZeroDivisionError):
            die("%s %r is not a number" % (opt, v))
        if fr[opt] < 0:
            die("%s must be >= 0" % opt)
    t0, tol, plateau = (
        fr["--min-ttft"],
        fr["--tie-pct"] / 100,
        fr["--plateau-pct"] / 100,
    )
    t0s, tol_s = a.min_ttft, a.tie_pct
    if a.points_out != "-" and a.points_series is None:
        die("--points-out needs --points-series PREFIX")
    if a.points_series is not None and not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9._-]*", a.points_series
    ):
        die(
            "--points-series %r: use letters, digits, '.', '_', '-' "
            "(frontier.py appends -<wl>-<fmt>-frontier)" % a.points_series
        )
    forced = {
        f: int(n)
        for f, n in parse_pairs(
            a.chips, "--chips", lambda v: v.isdigit() and int(v) > 0
        ).items()
    }
    routing_opt = parse_pairs(a.routing, "--routing", ROUTING_VALUE.fullmatch)
    suffixes = [s for s in a.exclude_suffixes.split(",") if s]
    cells, inputs = load(a.log, suffixes, routing_opt)
    for n in sorted(set(routing_opt) - {c for i in inputs for c in i["cand"]}):
        warn("--routing %s: no candidate arm of that name" % n)
    cells = dedupe(cells, a.repeats)
    matched = attach_floors(cells, a.cmp) if a.cmp else None

    groups = {}
    for x in cells:
        groups.setdefault((x["fmt"], x["wl"]), []).append(x)
    fmts = sorted(
        {f for f, _ in groups} | set(FMT_ORDER) | set(forced),
        key=lambda f: (FMT_ORDER.index(f) if f in FMT_ORDER else len(FMT_ORDER), f),
    )
    body, chosen, verdicts, decs = [], [], [], {}
    for fmt in fmts:
        facts = []
        for wl in sorted(w for f, w in groups if f == fmt):
            by_k = {}
            for x in groups[(fmt, wl)]:
                by_k.setdefault(x["chips"], []).append(x)
            facts.append(
                dict(
                    wl=wl,
                    cells=groups[(fmt, wl)],
                    by_k=by_k,
                    segs=budget_segments(by_k, t0, tol) if len(by_k) > 1 else [],
                )
            )
        counts = sorted({k for f in facts for k in f["by_k"]})
        if fmt in forced and forced[fmt] not in counts:
            if counts:
                die(
                    "--chips %s=%d: no %d-chip %s candidate cells (counts with "
                    "cells: %s)"
                    % (
                        fmt,
                        forced[fmt],
                        forced[fmt],
                        fmt.upper(),
                        ", ".join("%dc" % k for k in counts),
                    )
                )
            warn(
                "--chips %s=%d: %s has no candidate cells; ignored"
                % (fmt, forced[fmt], fmt.upper())
            )
            forced.pop(fmt)
        dec = decs[fmt] = decide(fmt, facts, t0, tol, forced)
        verdicts.append(verdict(fmt, dec, facts, t0, t0s, tol_s, inputs))
        for f in facts:
            lines, region = section(fmt, f, dec, t0, t0s, plateau, tol_s)
            body += lines
            chosen.append(((fmt, f["wl"]), region))

    md = [
        "# Measured Pareto frontier: mean TTFT vs new tok/s/chip, one chip "
        "count per format (TTFT >= %s s)" % t0s,
        "",
        "Inputs:",
    ]
    for i in inputs:
        used = [x for x in cells if x["log"] == i["path"]]
        ex = ", ".join("%s (%s)" % (n, w) for n, w in sorted(i["why"].items()))
        when = window_pst([x["utc"] for x in used if x["utc"]])
        md.append(
            "- %s (%s%s): candidates %s [%s]; routing %s; %d gate-ok candidate "
            "cells, %d used after copies/"
            "repeats%s%s%s"
            % (
                i["path"],
                i["tag"],
                ", job " + i["jobid"] if i["jobid"] else "",
                ", ".join(i["cand"]) or "none",
                i["rule"],
                ", ".join(
                    "%s %s (%s)" % (n, r, s)
                    for n, (r, s) in sorted(i["routes"].items())
                )
                or "-",
                i["n_ok"],
                len(used),
                ", RESULT lines " + when if when else "",
                ", %d with gate != ok skipped" % i["n_gate"] if i["n_gate"] else "",
                "; excluded " + ex if ex else "",
            )
        )
    if a.cmp:
        md.append(
            "- floors: %s (matched %d of %d used cells%s)"
            % (
                ", ".join(a.cmp),
                matched[0],
                len(cells),
                ("; %d by value from another log's row" % matched[1])
                if matched[1]
                else "",
            )
        )
    md += ["- warning: " + w for w in WARNINGS]
    md += [
        "",
        (
            "Floor basis: compare.py --csv (model/floors.py). % of floor (88 "
            "GB/s links) = measured new tok/s / "
            "floor_tok_s, the exact hardware floor with 88 GB/s per ICI link "
            "and no wraparound; % of gen floor "
            "(116 GB/s + wrap) = measured new tok/s / gen_floor_tok_s, 116 "
            "GB/s links plus, on 32-chip layouts "
            "only, the 2x4x4 y/z wraparound. Both floors are taken at the same "
            "concurrency (same layout), not at "
            "the same TTFT."
        )
        if a.cmp
        else "Floor basis: no compare.py --csv given; the % of floor columns are "
        "empty.",
        "",
        "Rules: new tok/s = new (uncached) prompt tokens/s of the whole "
        "system, per chip over the chips "
        "serving the model. Dominance is exact on the logged decimals "
        "(lower-or-equal TTFT and higher-or-equal "
        "tok/s/chip, one strict); cells equal in both are all kept; %s. Each "
        "frontier spans every TTFT; the tables "
        "show TTFT >= %s s plus the best cell below (context only). Copies: "
        "identical RESULT payloads count once; "
        "repeats of one config from different jobs: --repeats %s. Chip count "
        "per format, in this order: the only "
        "count; --chips; the count that leads or ties (within %s%%) the best "
        "tok/s/chip within every TTFT budget "
        ">= %s s in every workload; else per workload the log(TTFT)-weighted "
        "geometric mean G_k of the count's best "
        "tok/s/chip within budget T, over the common range of T from max(%s s, "
        "each count's lowest TTFT) to the "
        "lowest of the counts' highest TTFTs: the top G_k wins the workload "
        "(within %s%% = tie); one winner -> it; "
        "W1 and W2 winners differ -> the W2 winner, flagged for the user; "
        "every workload ties -> the top W2 G_k, "
        "flagged."
        % (
            (
                "the chart starts at the best frontier cell below %s s (its "
                "left end) and keeps a frontier cell "
                "only when it beats the best kept cell at a lower TTFT by more "
                'than %s%% (others: "no (plateau '
                '...)"); labels as in the table' % (t0s, a.plateau)
            )
            if plateau
            else "plateau labels off",
            t0s,
            a.repeats
            + (
                " (the earliest cell is used)"
                if a.repeats == "first"
                else " (every repeat is a candidate)"
            ),
            tol_s,
            t0s,
            t0s,
            tol_s,
        ),
        "",
        "## Verdicts: chip count per format",
        "",
    ]
    md += ["- " + v for v in verdicts] + [""] + body
    text = "\n".join(md).rstrip("\n") + "\n"
    if a.md:
        with open(a.md, "w") as fh:
            fh.write(text)
    sys.stdout.write(text)
    if a.points_series is not None:
        pts = point_entries(chosen, a.points_series, decs)
        js = json.dumps(pts, indent=1) + "\n"
        if a.points_out == "-":
            sys.stdout.write("\n<!-- frontier points -->\n```json\n" + js + "```\n")
        else:
            with open(a.points_out, "w") as fh:
                fh.write(js)
            print(
                "frontier.py: wrote %d frontier points to %s"
                % (len(pts), a.points_out),
                file=sys.stderr,
            )
    return 0 if cells else 1


if __name__ == "__main__":
    sys.exit(main())
