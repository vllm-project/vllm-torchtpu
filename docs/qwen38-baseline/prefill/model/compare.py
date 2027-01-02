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
"""Measured vs expected vs floor for q38pb-prefill RESULT lines (Qwen3.8 92L dummy
prefill on v7).

Reads RESULT lines from job logs (host 0's pod log or any text log; .gz ok; any prefix
before "RESULT"):
  RESULT arm=<k> name=<arm name> workload=<w1|w2> model=<model dir>[-L<layers>]
         fmt=<nvfp4|fp8> layout=<pp4pcp8|..> c=<c> n=<n> ok=<ok>/<n>
         steady_new_tok_s=<x> mean_ttft_s=<s> p50_ttft_s=<s> p90_ttft_s=<s>
         hit_share=<x> running_p50=<x> running_max=<x> waiting_p50=<x> waiting_max=<x>
         window=<a..b> ... gate=<ok|FAIL:..>
and joins each point with
  EXPECTED  pred_frontier.csv (sim.py: calibrated MODEL ESTIMATE, a what-if of the
            main-based tree: the b78 build plus both pipeline admission fixes and the
            2-page PCP attention, pipeline layouts only; median over timing members,
            band = members + device-cost bands; bimodal cells list their modes),
  FLOOR     floors_curve.csv (exact, base links 88 GB/s no wraparound),
            floors_curve_gen.csv (116 GB/s + 2x4x4 y/z wraparound) and the built floor
            (b78 algorithms at peak) at the same concurrency.
Per point it prints measured / expected [band] / floor, flags a point outside its band
with the likely causes (floors report + simulator + reviews, 2026-12-31), flags any
point that beats a floor (then the floor model is wrong), and prints the measured Pareto
frontier per workload x format (92-layer points; NVFP4 = 16 + 32 chips) next to the
expected one. Times in logs are whatever the harness printed; nothing here converts
clocks. The tables are outputs of the floor model and the simulator, which are not in
this directory.

Layout keys: pp4pcp16 maps to the 2x2x2 cube prediction when the RESULT line's stages=
(the stage boxes the harness logged) are all 2x2x2, to the 2x4x1 PLANE prediction when
they are not; without stages= (older harness, or no placement that decodes), to the
plane unless the arm name contains "cube" or --pp4pcp16 cube is given; an arm name
containing "ec0" maps to config EC0 (TPU_PP_EQUAL_COST_CHUNKS=0); model "...-L46" maps
to the 46-layer proxies (PP4xPCP8-46L, PP2xPCP16-46L).

usage: python3 -I -B compare.py LOG [LOG ...] [--pp4pcp16 plane|cube] [--ec0 ARM,..]
       [--pred pred_frontier.csv] [--model-dir DIR] [--csv OUT.csv] [--quiet]
"""

import argparse
import csv
import gzip
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LINE = re.compile(r"\bRESULT (arm=\S+ .*)$")
HARNESS_LAYOUT = {
    "pp4pcp8": ("PP4xPCP8", 4, 8, 1),
    "pcp16tp2": ("PCP16xTP2", 1, 16, 2),
    "pp8pcp8": ("PP8xPCP8", 8, 8, 1),
    "pp4pcp16": ("PP4xPCP16", 4, 16, 1),
    "pp2pcp16": ("PP2xPCP16", 2, 16, 1),
    "pcp16tp4": ("PCP16xTP4", 1, 16, 4),
    "pcp32tp2": ("PCP32xTP2", 1, 32, 2),
    "pp2pcp32": ("PP2xPCP32", 2, 32, 1),
}
FRONT_LAYOUTS = {
    "PCP16xTP2",
    "PP4xPCP8",
    "PP8xPCP8",
    "PP4xPCP16",
    "PP4xPCP16-plane",
    "PCP16xTP4",
    "PCP32xTP2",
    "PP2xPCP32",
}
# a value within 2% outside the band edge still counts as in band (run-to-run noise)
TOL = 0.02


def num(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------------------
# inputs
# --------------------------------------------------------------------------------------
def parse_logs(paths):
    """RESULT dicts; a later line for the same (log, arm, name, workload, c) replaces an
    earlier one."""
    out = {}
    for path in paths:
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt", errors="replace") as fh:
            for line in fh:
                m = LINE.search(line.rstrip("\n"))
                if not m:
                    continue
                d = dict(t.split("=", 1) for t in m.group(1).split() if "=" in t)
                if "workload" not in d or "c" not in d or "layout" not in d:
                    continue  # an older harness's RESULT line
                d["_log"] = path
                out[(path, d.get("arm"), d.get("name"), d["workload"], d["c"])] = d
    return list(out.values())


def read_csv(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


class Model:
    def __init__(self, mdir, pred="pred_frontier.csv"):
        self.pred = {}
        for r in read_csv(pred if os.path.isabs(pred) else os.path.join(mdir, pred)):
            self.pred[
                (r["workload"], r["format"], r["layout"], r["config"], int(r["c"]))
            ] = r
        self.floor = {}
        for tag in ("", "_gen"):
            path = os.path.join(mdir, "floors_curve%s.csv" % tag)
            if not os.path.exists(path):
                continue
            for r in read_csv(path):
                self.floor[
                    (
                        tag,
                        r["variant"],
                        r["workload"],
                        r["format"].upper(),
                        r["layout"],
                        int(r["c"]),
                    )
                ] = r
        self.plan = {}
        path = os.path.join(mdir, "plan.csv")
        if os.path.exists(path):
            for r in read_csv(path):
                self.plan[
                    (r["workload"], r["format"], r["layout"], r["config"], int(r["c"]))
                ] = r

    def expected(self, wl, fmt, lay, cfg, c):
        """pred.csv row at c, or interpolated linearly in log(c) between the
        neighbouring predicted c."""
        r = self.pred.get((wl, fmt, lay, cfg, c))
        if r is not None:
            return dict(r, _interp="")
        cs = sorted(k[4] for k in self.pred if k[:4] == (wl, fmt, lay, cfg))
        if not cs:
            return None
        lo = max([x for x in cs if x < c], default=None)
        hi = min([x for x in cs if x > c], default=None)
        if lo is None or hi is None:
            near = lo if hi is None else hi
            return dict(
                self.pred[(wl, fmt, lay, cfg, near)], _interp="nearest c%d" % near
            )
        a, b = self.pred[(wl, fmt, lay, cfg, lo)], self.pred[(wl, fmt, lay, cfg, hi)]
        w = (math.log(c) - math.log(lo)) / (math.log(hi) - math.log(lo))
        out = dict(a)
        for k in (
            "ttft_s",
            "new_tok_s",
            "new_tok_s_lo",
            "new_tok_s_hi",
            "ttft_s_lo",
            "ttft_s_hi",
            "tok_s_chip",
            "util_max",
            "step_reqs",
        ):
            x, y = num(a.get(k)), num(b.get(k))
            if x is not None and y is not None:
                out[k] = x + w * (y - x)
        out["bimodal"] = "1" if "1" in (a.get("bimodal"), b.get("bimodal")) else "0"
        out["modes"] = "interp c%d..c%d" % (lo, hi)
        out["_interp"] = "interp c%d..c%d" % (lo, hi)
        return out

    def floor_at(self, tag, variant, wl, fmt, lay, c):
        r = self.floor.get((tag, variant, wl, fmt, lay, c))
        if r is None:
            return None, None
        return num(r["tok_s"]), num(r["ttft"])


# arm names run with TPU_PP_EQUAL_COST_CHUNKS=0 (--ec0; the RESULT line does not carry
# the env)
EC0_ARMS = set()


def model_key(d, placement):
    """(layout key in pred.csv / floors, chips, config, note) for a RESULT dict."""
    lay = d.get("layout", "")
    if lay not in HARNESS_LAYOUT:
        return None, None, None, "unknown layout %r" % lay
    base, pp, pcp, tp = HARNESS_LAYOUT[lay]
    chips = pp * pcp * tp // 2
    name = d.get("name", "").lower()
    m = re.search(r"-L(\d+)$", d.get("model", ""))
    layers = int(m.group(1)) if m else 92
    note = ""
    if layers != 92:
        if layers == 46 and base in ("PP4xPCP8", "PP2xPCP16"):
            key = base + "-46L"
        else:
            return (
                None,
                chips,
                None,
                "no prediction for %d layers on %s" % (layers, lay),
            )
    elif base == "PP2xPCP16":
        return None, chips, None, "no prediction for a 92-layer PP2xPCP16"
    elif base == "PP4xPCP16":
        # The stage boxes the harness logged for the arm's node order (RESULT stages=,
        # placement.py shapes), else the arm name / --pp4pcp16.
        shapes = [t for t in d.get("stages", "").split("+") if t and t != "unknown"]
        if shapes:
            cube = all(t == "2x2x2" for t in shapes)
            src = "stages=" + "+".join(shapes)
        else:
            cube = "cube" in name or placement == "cube"
            src = "arm name/--pp4pcp16" if cube or placement else "default"
        key = "PP4xPCP16" if cube else "PP4xPCP16-plane"
        note = "placement %s (%s)%s" % (
            "2x2x2 cube" if cube else "2x4x1 plane (or not a box)",
            src,
            "" if shapes else "; check the per-host chip coordinates in the boot log",
        )
    else:
        key = base
    cfg = (
        "-"
        if pp == 1
        else ("EC0" if ("ec0" in name or d.get("name", "") in EC0_ARMS) else "EC1")
    )
    return key, chips, cfg, note


# --------------------------------------------------------------------------------------
# diagnosis
# --------------------------------------------------------------------------------------
def likely_causes(key, wl, fmt, c, verdict, exp, d):
    """Ordered likely causes for a point outside its band (from the floors report, the
    simulator and the reviews of 2026-12-31). Returns a list of strings."""
    pp = key.startswith("PP")
    out = []
    util = num(exp.get("util_max")) if exp else None
    stage_ms = exp.get("stage_ms_max") if exp else ""
    reqs = exp.get("step_reqs") if exp else ""
    lowc = pp and c <= 16
    if verdict == "ABOVE":
        out.append(
            "model too pessimistic here (calibration is a fit on 16-chip W2; "
            "W1 and every 32-chip layout are "
            "out of sample) or a faster admission mode than the timing grid "
            "holds; check the completion grouping"
        )
        if wl == "W1" and pp:
            out.append(
                "W1: requests may not pay the 8 core-ms/request-layer overhead "
                "(band-0 hypothesis: 16-chip "
                "PP4xPCP8 c64 ~120K instead of 89.9K)"
            )
        if key.startswith("PP4xPCP16-plane"):
            out.append(
                "placement: a cube (or 2x4x4 y-ring wraparound) runs ~1.4x the "
                "plane at W1 saturation; check "
                "the boot log's per-host chip coordinates and rerun compare.py "
                "with --pp4pcp16 cube"
            )
        return out
    if lowc:
        out.append(
            "admission at step return (vLLM 0.33 batch queue fills with empty "
            "steps; arrivals wait for the "
            "oldest real step): check the completion grouping (sizes and "
            "gaps), a bimodal per-request TTFT "
            "(p90/p50), and running+waiting < c (on vLLM 0.33 a blocked "
            "request is in neither Waiting nor "
            "request_queue_time). Bimodal cells: compare with each mode in "
            "pred.csv 'modes'. Fix A"
        )
        if wl == "W2" and c >= 8:
            out.append(
                "lone-prompt step limit counts each waiting W2 request's full "
                "131,072-token prompt "
                "(pp_chunk_scheduler.py L171-179): few big steps underfill the "
                "pipeline (expected %s req/step); "
                "fix B (hit-aware pending)" % reqs
            )
    if key.startswith("PP4xPCP16"):
        out.append(
            "placement: plane stages (2-link cut) predicted x0.73 of cube at "
            "W1 c64; confirm per-host chip "
            "coordinates; rerun with --pp4pcp16 cube if the stages are 2x2x2"
        )
    if pp:
        out.append(
            "slowest stage slower than modelled (expected %s ms per stage step "
            "at %s req/step, util %s): per-stage "
            "pjrt intervals (TPU_VMODULE=tpu_pjrt_client=1) vs that and the "
            "floor stage; bubbles = idle gaps "
            "between forwards" % (stage_ms, reqs, util)
        )
    else:
        out.append(
            "device step slower than modelled (expected %s ms per step, %s "
            "req/step): XLA all-gather time per layer "
            "and 'Fused EP MoE armed ... ep=%s' (EP64 per-core all-gather of "
            "every token's row), TP4 all-reduce "
            "on one x-link per chip pair"
            % (stage_ms, reqs, "64" if key in ("PCP16xTP4", "PCP32xTP2") else "32")
        )
        if key == "PCP32xTP2":
            out.append(
                "PCP32: 8K prompts pad to the 16K bucket; 256 rows per rank "
                "half-fill the 512-row attention Q tile"
            )
    if wl == "W2":
        out.append(
            "attention kernel (~2/3 of the W2 floor): per FA layer vs b x "
            "floor per request (8.28 ms on an "
            "8-core stage, 4.14 ms on 16 cores, 1.04 ms on 64); the S3 "
            "microbench ran at 37-38% of floor "
            "(1-page softmax state updates); kernels "
            "pcp_streaming_attention_history_output_page_groups_multi_head"
            " / ..._current_state_page_groups_multi_head"
        )
    else:
        out.append(
            "non-attention (the W1 floor is link-bound): fused_ep_moe_v2_* + "
            "moe_v2_combine_t*_k10_b64_sh and "
            "the fused GDN PCP exchange vs their link floors (one host, 32K "
            "tokens: combine 3.8 ms, GDN 3.5 ms, "
            "dispatch 0.8 ms per layer); b78 lacks the GDN PCP kernels "
            "#3291-#3293 of the calibration stack"
        )
    if fmt == "FP8":
        out.append(
            "FP8 fused EP v2 at prefetch distance 0 (log 'fit at prefetch "
            "distance 0 (1 weight slots'): "
            "modelled 7/11/15 ms per stage step; compare FP8 vs NVFP4 on the "
            "same stage (Job X)"
        )
    out.append(
        "host: b78 uploads per-step inputs from host temporaries "
        "(tpu_runner.py L3819-3824; no staged H2D), "
        "which on torch_tpu 0.3.0 can serialize behind the device; 8-host runs "
        "copy each scheduler message to "
        "56 remote workers"
    )
    return out


def diagnose(d, c, pp):
    """Signals readable from the RESULT line itself."""
    notes = []
    p50, p90 = num(d.get("p50_ttft_s")), num(d.get("p90_ttft_s"))
    if p50 and p90 and p90 > 1.3 * p50:
        notes.append("p90/p50 TTFT %.2f: bimodal admission or a stall" % (p90 / p50))
    run, wait = num(d.get("running_p50")), num(d.get("waiting_p50"))
    if pp and run is not None and wait is not None and c <= 16 and run + wait < c - 1:
        notes.append(
            "running+waiting p50 %.0f < c=%d: requests held in the engine "
            "input queue (normal while the "
            "batch queue is full of real steps; a stall sign when tok/s is low "
            "or the cell is bimodal)" % (run + wait, c)
        )
    hs = d.get("hit_share")
    if (
        d.get("workload") == "w2"
        and hs not in (None, "na")
        and num(hs) is not None
        and num(hs) < 0.9999
    ):
        notes.append("W2 hit share %s < 1: not all prefixes hit" % hs)
    return notes


def verdict_of(meas, lo, hi):
    if meas is None or lo is None or hi is None:
        return "?"
    if meas < lo * (1 - TOL):
        return "BELOW"
    if meas > hi * (1 + TOL):
        return "ABOVE"
    return "IN"


def nearest_mode(exp, tok):
    modes = exp.get("modes", "") if exp else ""
    best = None
    for part in modes.split("|"):
        m = re.match(r"([\d.]+)K@([\d.]+)s:(\d+)%", part)
        if not m:
            continue
        t = float(m.group(1)) * 1e3
        if best is None or abs(math.log(tok / t)) < abs(math.log(tok / best[0])):
            best = (t, float(m.group(2)), int(m.group(3)))
    return best


# --------------------------------------------------------------------------------------
def evaluate(points, model, placement):
    rows = []
    for d in points:
        key, chips, cfg, note = model_key(d, placement)
        wl, fmt = d["workload"].upper(), d.get("fmt", "").upper()
        c = int(d["c"])
        tok, ttft = num(d.get("steady_new_tok_s")), num(d.get("mean_ttft_s"))
        row = dict(
            log=d["_log"],
            arm=d.get("arm"),
            name=d.get("name"),
            workload=wl,
            format=fmt,
            layout=key or d.get("layout"),
            config=cfg,
            c=c,
            chips=chips,
            gate=d.get("gate", "?"),
            tok_s=tok,
            ttft_s=ttft,
            tok_s_chip=tok / chips if tok and chips else None,
            note=note,
            diag=diagnose(d, c, bool(key) and key.startswith("PP")),
            verdict="?",
            causes=[],
            exp=None,
        )
        rows.append(row)
        if not d.get("gate", "").startswith("ok"):
            row["verdict"] = "GATE"
            continue
        if key is None:
            row["verdict"] = "NOMODEL"
            continue
        exp = model.expected(wl, fmt, key, cfg, c)
        row["exp"] = exp
        fe_tok, fe_ttft = model.floor_at("", "exact", wl, fmt, key, c)
        fb_tok, _ = model.floor_at("", "built", wl, fmt, key, c)
        fg_tok, fg_ttft = model.floor_at("_gen", "exact", wl, fmt, key, c)
        row.update(
            floor_tok_s=fe_tok,
            floor_ttft_s=fe_ttft,
            built_floor_tok_s=fb_tok,
            gen_floor_tok_s=fg_tok,
            gen_floor_ttft_s=fg_ttft,
            planned=bool(model.plan.get((wl, fmt, key, cfg, c))),
        )
        if exp is None:
            row["verdict"] = "NOMODEL"
            continue
        v_tok = verdict_of(tok, num(exp["new_tok_s_lo"]), num(exp["new_tok_s_hi"]))
        lo_t, hi_t = num(exp["ttft_s_lo"]), num(exp["ttft_s_hi"])
        v_ttft = (
            "?"
            if ttft is None
            else (
                "ABOVE"
                if ttft < lo_t * (1 - TOL)
                else "BELOW"
                if ttft > hi_t * (1 + TOL)
                else "IN"
            )
        )  # ABOVE = better (lower TTFT) than the band
        row["verdict_ttft"] = v_ttft
        verdict = v_tok if v_tok != "IN" else (v_ttft if v_ttft != "IN" else "IN")
        floor_note = []
        if (
            fe_tok
            and tok
            and tok > fe_tok * 1.0001
            or (fe_ttft and ttft and ttft < fe_ttft * 0.9999)
        ):
            if (
                fg_tok
                and tok
                and (tok > fg_tok * 1.0001 or (fg_ttft and ttft < fg_ttft * 0.9999))
            ):
                floor_note.append(
                    "BEATS EVEN THE GENEROUS FLOOR: the floor model is wrong "
                    "(constants or dataflow)"
                )
            else:
                floor_note.append(
                    "beats the base-link floor (88 GB/s, no wraparound) but "
                    "not the generous one: "
                    "evidence for faster links / 2x4x4 wraparound; rank by the "
                    "generous floors"
                )
            verdict = "FLOOR!"
        row["floor_note"] = floor_note
        row["verdict"] = verdict
        if exp.get("bimodal") == "1" and tok:
            nm = nearest_mode(exp, tok)
            if nm:
                row["diag"].append(
                    "bimodal cell: nearest mode %.1fK tok/s @ %.2f s (%d%% of "
                    "timing members)" % (nm[0] / 1e3, nm[1], nm[2])
                )
        if verdict in ("BELOW", "ABOVE"):
            row["causes"] = likely_causes(key, wl, fmt, c, verdict, exp, d)
    return rows


def pareto(points):
    """Pareto set (min TTFT, max tok/s/chip) of (ttft, tok_s_chip, label) tuples, sorted
    by TTFT."""
    pts = sorted((p for p in points if p[0] and p[1]), key=lambda p: (p[0], -p[1]))
    out, best = [], -1.0
    for p in pts:
        if p[1] > best:
            out.append(p)
            best = p[1]
    return out


def fmtk(x, nd=1):
    return "-" if x is None else ("%.*fK" % (nd, x / 1e3))


def fmts(x, nd=3):
    return "-" if x is None else "%.*f" % (nd, x)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("logs", nargs="+")
    ap.add_argument(
        "--pp4pcp16",
        choices=("plane", "cube"),
        default=None,
        help="placement of pp4pcp16 arms without 'cube' in the name (default: plane)",
    )
    ap.add_argument("--model-dir", default=HERE)
    ap.add_argument(
        "--pred",
        default="pred_frontier.csv",
        help="expectation table (default pred_frontier.csv: the WHAT-IF of the "
        "main-based tree, fixes A+B + 2-page attention; PP only)",
    )
    ap.add_argument("--csv", default=None, help="also write the joined rows here")
    ap.add_argument("--quiet", action="store_true", help="no likely-cause lists")
    ap.add_argument(
        "--ec0",
        default="",
        help="comma list of arm names run with TPU_PP_EQUAL_COST_CHUNKS=0 "
        "(names containing 'ec0' are detected)",
    )
    a = ap.parse_args()
    EC0_ARMS.update(x for x in a.ec0.split(",") if x)
    points = parse_logs(a.logs)
    if not points:
        print("no q38pb RESULT lines found")
        return 1
    model = Model(a.model_dir, a.pred)
    rows = evaluate(points, model, a.pp4pcp16)
    rows.sort(
        key=lambda r: (
            r["workload"],
            r["format"],
            str(r["layout"]),
            r["config"] or "",
            r["c"],
            str(r["name"]),
        )
    )
    print(
        "MEASURED vs EXPECTED (sim.py MODEL ESTIMATE from %s) vs FLOOR "
        "(floors.py bound: exact base links; "
        "gen = 116 GB/s + 2x4x4 wraparound)" % a.pred
    )
    print(
        "verdict: IN = inside the expected band (+-%d%%); BELOW/ABOVE = "
        "outside (perf issue / model miss); FLOOR! = "
        "beats a floor; GATE = harness gate failed; NOMODEL = no prediction\n"
        % round(TOL * 100)
    )
    hdr = (
        "| verdict | arm | wl | fmt | layout | cfg | c | meas tok/s (/chip) | "
        "exp tok/s [band] | meas TTFT | "
        "exp TTFT [band] | floor /chip @ TTFT (gen) | meas % of floor |"
    )
    print(hdr)
    print("|---|---|---|---|---|---|---:|---|---|---:|---|---|---:|")
    for r in rows:
        e = r["exp"]
        chips = r["chips"] or 1
        if e:
            et = "%s [%s-%s]%s" % (
                fmtk(num(e["new_tok_s"])),
                fmtk(num(e["new_tok_s_lo"])),
                fmtk(num(e["new_tok_s_hi"])),
                " (%s)" % e["_interp"] if e.get("_interp") else "",
            )
            es = "%s [%s-%s]" % (
                fmts(num(e["ttft_s"]), 2),
                fmts(num(e["ttft_s_lo"]), 2),
                fmts(num(e["ttft_s_hi"]), 2),
            )
        else:
            et = es = "-"
        fl = r.get("floor_tok_s")
        fcell = (
            "%.0f @ %s (%s)"
            % (
                fl / chips,
                fmts(r.get("floor_ttft_s"), 3),
                "%.0f" % (r["gen_floor_tok_s"] / chips)
                if r.get("gen_floor_tok_s")
                else "-",
            )
            if fl
            else "-"
        )
        pct = "%.0f%%" % (100 * r["tok_s"] / fl) if fl and r["tok_s"] else "-"
        print(
            "| %s | %s | %s | %s | %s | %s | %d | %s (%s) | %s | %s | %s | %s | %s |"
            % (
                r["verdict"],
                r["name"],
                r["workload"],
                r["format"],
                r["layout"],
                r["config"] or "-",
                r["c"],
                fmtk(r["tok_s"]),
                "%.0f" % r["tok_s_chip"] if r["tok_s_chip"] else "-",
                et,
                fmts(r["ttft_s"], 2),
                es,
                fcell,
                pct,
            )
        )

    # details for flagged points
    def matters(
        r,
    ):  # IN points print their signals only for bimodal (limit-cycle) cells
        return r["verdict"] != "IN" or bool(
            r["exp"] and r["exp"].get("bimodal") == "1" and r["diag"]
        )

    flagged = [r for r in rows if matters(r)]
    if flagged:
        print("\n### Flags and likely causes\n")
    for r in flagged:
        head = "- **%s** %s %s %s %s c%d (%s)" % (
            r["verdict"],
            r["name"],
            r["workload"],
            r["format"],
            r["layout"],
            r["c"],
            os.path.basename(r["log"]),
        )
        print(head)
        if r["verdict"] == "GATE":
            print(
                "  - gate %s: not comparable (failed requests, empty window or "
                "wrong hit share)" % r["gate"]
            )
        if r["verdict"] == "NOMODEL":
            print(
                "  - %s"
                % (r["note"] or "no pred.csv row for this layout/format/config")
            )
        for x in r.get("floor_note", []):
            print("  - %s" % x)
        if r.get("note") and r["verdict"] != "NOMODEL":
            print("  - %s" % r["note"])
        for x in r["diag"]:
            print("  - signal: %s" % x)
        if r.get("verdict_ttft") not in (None, "IN", "?") and r["verdict"] == "IN":
            print(
                "  - TTFT %s its band while tok/s is inside"
                % ("better than" if r["verdict_ttft"] == "ABOVE" else "worse than")
            )
        if not a.quiet:
            for i, x in enumerate(r["causes"], 1):
                print("  - likely cause %d: %s" % (i, x))
    # measured frontier
    print(
        "\n### Measured Pareto frontier (92-layer points, gate ok; NVFP4 = 16 "
        "+ 32 chips) vs expected\n"
    )
    for wl in ("W1", "W2"):
        for fmt in ("NVFP4", "FP8"):
            sel = [
                r
                for r in rows
                if r["workload"] == wl
                and r["format"] == fmt
                and r["verdict"] not in ("GATE",)
                and r["layout"] in FRONT_LAYOUTS
                and r["tok_s_chip"]
            ]
            if not sel:
                continue
            front = pareto([(r["ttft_s"], r["tok_s_chip"], r) for r in sel])
            print("**%s %s** measured frontier:" % (wl, fmt))
            for t, tpc, r in front:
                e = r["exp"]
                print(
                    "  - %s %s c%d: %.2f s, %.0f tok/s/chip (expected %s/chip "
                    "at %s s; floor %s/chip)%s"
                    % (
                        r["layout"],
                        r["config"],
                        r["c"],
                        t,
                        tpc,
                        "%.0f" % (num(e["new_tok_s"]) / r["chips"]) if e else "-",
                        fmts(num(e["ttft_s"]), 2) if e else "-",
                        "%.0f" % (r["floor_tok_s"] / r["chips"])
                        if r.get("floor_tok_s")
                        else "-",
                        "" if r["verdict"] == "IN" else "  [%s]" % r["verdict"],
                    )
                )
            # expected frontier over the measured cells only (did the order come out as
            # predicted?)
            efront = pareto(
                [
                    (
                        num(r["exp"]["ttft_s"]),
                        num(r["exp"]["new_tok_s"]) / r["chips"],
                        r,
                    )
                    for r in sel
                    if r["exp"]
                ]
            )
            got = {(r["layout"], r["config"], r["c"]) for _, _, r in front}
            miss = [
                r for _, _, r in efront if (r["layout"], r["config"], r["c"]) not in got
            ]
            if miss:
                print(
                    "  - predicted on the frontier of these cells but measured "
                    "off it: %s"
                    % ", ".join(
                        "%s %s c%d" % (r["layout"], r["config"], r["c"]) for r in miss
                    )
                )
            print()
    if a.csv:
        cols = [
            "verdict",
            "log",
            "arm",
            "name",
            "workload",
            "format",
            "layout",
            "config",
            "c",
            "chips",
            "gate",
            "tok_s",
            "tok_s_chip",
            "ttft_s",
            "exp_tok_s",
            "exp_tok_s_lo",
            "exp_tok_s_hi",
            "exp_ttft_s",
            "exp_ttft_lo",
            "exp_ttft_hi",
            "floor_tok_s",
            "floor_ttft_s",
            "built_floor_tok_s",
            "gen_floor_tok_s",
            "planned",
            "diag",
            "causes",
        ]
        with open(a.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                e = r["exp"] or {}
                w.writerow(
                    dict(
                        r,
                        exp_tok_s=e.get("new_tok_s"),
                        exp_tok_s_lo=e.get("new_tok_s_lo"),
                        exp_tok_s_hi=e.get("new_tok_s_hi"),
                        exp_ttft_s=e.get("ttft_s"),
                        exp_ttft_lo=e.get("ttft_s_lo"),
                        exp_ttft_hi=e.get("ttft_s_hi"),
                        diag="; ".join(r["diag"]),
                        causes=" | ".join(r["causes"]),
                    )
                )
    return 0


if __name__ == "__main__":
    sys.exit(main())
