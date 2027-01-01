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
"""Turn q38pb-prefill RESULT lines into q38pb-publish points (one CDK job per point on a
`cdk dash`).

usage: python3 -I analysis/mk_points.py --results LOG [--results LOG ...]
           --cmp CMP.csv --commit SHA --branch NAME
           --select ARM=SERIES[@routing=natural|uniform_random][,ARM=SERIES...]
           [--source-job JOB] [--watch FILE ...] [--overlay-tgz TGZ [--overlay-sha256
           HEX]] [--versions K=V,...] [--concs 4,8,..] [--workloads w1,w2]
           [--repeats first|all] [--allow-nonseries] [--points OUT.json]

One run = one measurement job.
- LOG: the job's RESULT lines (logs/*-results.txt or host 0's log); identical lines in
  several LOGs count once, and a later line for the same (arm, workload, c) replaces an
  earlier one (compare.py's rule). Only gate=ok cells are taken. CMP.csv: compare.py
  --csv over the same log; its row must carry the log's tok/s (else the CSV is stale:
  error).
- --concs / --workloads: only these concurrencies / workloads (both filters apply;
  default all). To publish only the chart cells of a mixed series, run once per (arm,
  workload) with that pair's chart concurrencies.
- SERIES: the sheet tag and bench; {wl} becomes w1 / w2. @routing= sets
  provenance.moe_routing (default natural). An arm's PLAN / SERVE_START env
  (VLLM_MOE_ROUTING_SIMULATION_STRATEGY) wins over the default and must agree with an
  explicit value; without that env, an arm named *-fu* or *u (the uniform-routing
  labels) needs an explicit @routing=. Proxy (model -L<n>) and ablation / control arms
  (-fold, -base, -fnat) are refused unless --allow-nonseries.
- --watch FILE: the job's watcher output and/or host 0's log (PLAN and BENCH_START lines
  are only in the latter). Read per arm: the ARM_SUMMARY versions line verbatim (else
  the job's VERSIONS line), PLAN (flags preset, MoE kernel, mnbt, KV blocks, max_seqs,
  env), the pp_scheduler line (equal-cost); per job: BOOT image, OVERLAY name + sha
  prefix, the job id (must equal --source-job, which defaults to it). The same fact read
  twice must agree. Env / config provenance per arm: harness_env = the PLAN env (K=V
  ..., as the harness set it; else SERVE_START's without LIBTPU_INIT_ARGS, which that
  line cuts), harness_env_unset = PLAN unset=; node_order = SERVE_START's (the order the
  arm ran; PLAN's when there is no SERVE_START line); config = the knobs and switches of
  CONFIG_KNOBS found in the env and, for its lower-case names, in the arm's additional
  config keys (ACFG=, the PLAN / SERVE_START acfg= field) ("partition 23,24,23,22",
  "lone-prompt off", "step floor; last-stage async output; GDN vector metadata; GDN
  norm+quant layout", ...; "default" when none), config_env = those K=V (else "none");
  pp_lone_prompt = on / off from the pp_scheduler line. A knob or key whose PLAN and
  SERVE_START values differ stops.
- --overlay-tgz: the overlay the job ran (sha256 computed here; checked against the
  OVERLAY line and --overlay-sha256).
- Points merge into OUT.json (default q38pb-points.json beside the q38pb-publish
  recipe), keyed SERIES-c<c>. A point from the same job, arm and time is regenerated. A
  repeat (another job or time, the same c and the same provenance apart from job, arm,
  time and branch name: format, model, layout, stages, attention, admission, stack,
  routing, harness knobs and env/config, commit, overlay, versions) under a taken key:
  --repeats first (default) keeps the earliest measured cell, all adds the later one as
  SERIES-c<c>-r<job8>; both warn. Any other clash is an error. A file holding the old
  metric names (points schema 1) is never written.

Metrics (steady window; closed loop, 1 output token; per_chip = over the chips serving
  the model): new_token_throughput[_per_chip]      uncached (new) prompt tokens/s, whole
  system prompt_token_throughput[_per_chip]   new x prompt_len / input_len = cached +
  new prompt tokens/s (InferenceX-like) floor_token_throughput_per_chip, floor_ttft_ms,
  pct_of_floor   exact floor, 88 GB/s links, no wraparound
                 gen_floor_token_throughput_per_chip, pct_of_gen_floor         116 GB/s
                 links + 2x4x4 y/z wraparound (32 chips)
  both floors from compare.py at the same concurrency and layout; concurrency (never
  conc / max_concurrency: result- updater would file the point under c<N>.metrics.*);
  mean/p50/p90_ttft_ms; num_chips; num_requests; input_len (new tokens);
  cached_prefix_len; prompt_len; prefix_cache_hit_rate (the design rate: gate=ok holds
  W2's hit share at 1.0 and W1's below 0.01).
"""

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from datetime import UTC, datetime, timedelta, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
RECIPE_DIR = os.path.join(
    HERE, "..", "cdk-recipes", "recipes", "experimental", "torchtpu-vllm", "q38pb"
)
DEFAULT_POINTS = os.path.join(RECIPE_DIR, "q38pb-points.json")
SCHEMA = 2
OLD_METRICS = ("token_throughput_per_chip", "total_token_throughput")
WORKLOADS = {"w1": ("8K fresh", 8192, 0), "w2": ("120K hit + 8K", 8192, 122880)}
CORES_PER_CHIP = 2
RESULT = re.compile(r"\bRESULT (arm=\S+ .*)$")
STAMP = re.compile(r"^\[([0-9T:-]+Z)\]")
JOB_ID = re.compile(r"\bj-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}\b")
ENV_NAME = re.compile(r"[A-Z][A-Z0-9_]*")
VERSION_KEYS = (
    "vllm",
    "torch",
    "torch_tpu",
    "libtpu",
    "jax",
    "jaxlib",
    "transformers",
    "python",
)
ROUTING_ENV = "VLLM_MOE_ROUTING_SIMULATION_STRATEGY"
NONSERIES_SUFFIXES = ("fold", "base", "fnat")
PER_MEASUREMENT = (
    "source_job",
    "source_arm",
    "measured_utc",
    "measured_window_pst",
    "vllm_torchtpu_branch",
)


def _switch(label):
    """An on/off switch: "label" for 1, "label off" for 0, else "label <value>"."""
    return (
        lambda v: label if v == "1" else label + " off" if v == "0" else label + " " + v
    )


# Scheduler knobs and switches a point's config may set (config per point); label(value)
# names it in provenance.config, in this order. A lower-case name is an
# --additional-config key the arm sets with ACFG=. The chart's switches: step floor,
# last-stage async output, GDN vector metadata, GDN norm+quant (layout: token-major XLA
# ops; kernel: one Pallas kernel), the GDN QKVZ projection step and weight ring, the
# causal attention pass's fast blocks and KV groups, the history pass's lane-dense sum
# and KV pages per block (tpu_pcp_attn_kv_pages), and on FP8 the streamed FP8 expert
# weights.
CONFIG_KNOBS = (
    ("VLLM_PP_LAYER_PARTITION", lambda v: "partition " + v),
    (
        "TPU_PP_LONE_PROMPT_CHUNKS",
        lambda v: "lone-prompt off" if v == "0" else "lone-prompt chunks " + v,
    ),
    ("TPU_PP_STEP_FLOOR", _switch("step floor")),
    ("TPU_PP_LAST_STAGE_ASYNC_OUTPUT", _switch("last-stage async output")),
    ("TPU_GDN_VECTOR_METADATA", _switch("GDN vector metadata")),
    (
        "TPU_GDN_NORM_QUANT_FUSED",
        lambda v: "GDN norm+quant off" if v == "0" else "GDN norm+quant " + v,
    ),
    (
        "TPU_GDN_PCP_PROJECTION_TOKENS",
        lambda v: "GDN projection step " + ("default" if v == "0" else v + " rows"),
    ),
    (
        "TPU_GDN_PCP_PROJECTION_WEIGHT_SLOTS",
        lambda v: "GDN weight ring " + ("off" if v == "0" else v + " slots"),
    ),
    ("TPU_PCP_ATTN_CAUSAL_FAST_BLOCKS", _switch("causal fast blocks")),
    ("TPU_PCP_ATTN_CAUSAL_KV_GROUPS", lambda v: "causal KV groups " + v),
    ("TPU_PCP_ATTN_DENSE_STATE", _switch("history lane-dense sum")),
    ("tpu_pcp_attn_kv_pages", lambda v: "history KV pages " + v),
    (
        "MOE_FUSED_EP_V2_FP8_STREAM",
        lambda v: "FP8 expert stream " + ("off" if v == "0" else v + " chunks"),
    ),
)


def die(msg):
    sys.exit("mk_points.py: " + msg)


def warn(msg):
    print("mk_points.py: warning: " + msg, file=sys.stderr)


def chips_of(layout):
    m = re.fullmatch(r"(?:pp(\d+))?(?:pcp(\d+))?(?:tp(\d+))?", layout or "")
    cores = 1
    for g in m.groups() if m else ():
        cores *= int(g) if g else 1
    if not m or not layout or cores % CORES_PER_CHIP:
        die("cannot read chips from layout=%r" % layout)
    return cores // CORES_PER_CHIP


def pst(utc):
    t = datetime.strptime(utc, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
    try:
        from zoneinfo import ZoneInfo

        return t.astimezone(ZoneInfo("America/Los_Angeles"))
    except Exception:  # no tz database: PST is UTC-8 (these runs are in winter)
        return t.astimezone(timezone(timedelta(hours=-8), "PST"))


def window_pst(start, end):
    e = pst(end)
    if not start:
        return e.strftime("%Y-%m-%d %H:%M:%S ") + e.tzname() + " (cell end)"
    s = pst(start)
    return (
        s.strftime("%Y-%m-%d %H:%M:%S")
        + e.strftime("-%H:%M:%S" if s.date() == e.date() else " - %Y-%m-%d %H:%M:%S")
        + " "
        + e.tzname()
    )


# --------------------------------------------------------------------------------------
def parse_results(paths):
    """{(arm, name, workload, c): cell}; a cell is its RESULT fields + utc + the
    basenames of the files holding it."""
    seen, cells = {}, {}
    for p in paths:
        with open(p, errors="replace") as fh:
            for line in fh:
                m = RESULT.search(line.rstrip("\n"))
                if not m:
                    continue
                s = STAMP.match(line)
                payload = (s.group(1) if s else "", m.group(1))
                if (
                    payload in seen
                ):  # the same line in another file (h0 log + results file): one cell
                    seen[payload]["_files"].add(os.path.basename(p))
                    continue
                d = dict(t.split("=", 1) for t in m.group(1).split() if "=" in t)
                if not all(k in d for k in ("name", "workload", "c", "layout")):
                    continue  # an older harness's RESULT line
                d.update(utc=payload[0], _files={os.path.basename(p)})
                seen[payload] = d
                k = (d.get("arm"), d["name"], d["workload"], d["c"])
                if k in cells:
                    warn(
                        "%s: a second RESULT for arm %s %s %s c%s replaces the "
                        "one at %s"
                        % (
                            p,
                            d.get("arm"),
                            d["name"],
                            d["workload"],
                            d["c"],
                            cells[k]["utc"],
                        )
                    )
                cells[k] = d
    return cells


def parse_fields(rest):
    """key=value fields of a PLAN / SERVE_START line and env = its K=V tokens after
    env=, up to unset=. complete = unset= is there (the env is whole). fields["unset"] =
    the unset= token (PLAN: a comma list); a PLAN line's acfg= after it is read too."""
    fields, env, mode, complete = {}, {}, None, False
    for t in rest.split():
        k, eq, v = t.partition("=")
        if mode == "env" and k != "unset":
            if eq and ENV_NAME.fullmatch(k):
                env[k] = v
            continue  # LIBTPU_INIT_ARGS spills its flags over several tokens
        if mode == "tail":
            # A PLAN line prints acfg= after unset=, then libtpu=, whose flags run to
            # the end.
            if k == "libtpu":
                break
            if k == "acfg":
                fields[k] = v
            continue
        if k == "env":
            mode = "env"
            k2, eq2, v2 = v.partition("=")
            if eq2 and ENV_NAME.fullmatch(k2):
                env[k2] = v2
        elif k == "unset":
            fields["unset"] = v
            complete, mode = mode == "env", "tail"
        elif eq:
            fields[k] = v
    return fields, env, complete


def parse_watch(paths):
    """Per-job and per-arm facts of the watch files; a fact read twice must agree. An
    arm the harness restarted in another node order (ARM_REORDER arm=K ... to=ORDER)
    logs SERVE_START once per boot: only its last boot's line, the one with
    node_order=ORDER, counts."""
    job, arms = {"job_ids": set()}, {}
    reordered = {}
    for p in paths:
        with open(p, errors="replace") as fh:
            for line in fh:
                m = re.search(r"\bARM_REORDER arm=(\d+) .*?\bto=(\S+)", line)
                if m:
                    reordered[m.group(1)] = m.group(2)

    def put(d, k, v, where):
        if d.get(k, v) != v:
            die("%s: %s %r disagrees with %r read before" % (where, k, v, d[k]))
        d[k] = v

    for p in paths:
        with open(p, errors="replace") as fh:
            for line in fh:
                line = line.rstrip("\n")
                job["job_ids"].update(JOB_ID.findall(line))
                if (
                    len(line) == 500
                ):  # watch.sh's `cut -c1-500`: the last token may be cut
                    line = line.rsplit(" ", 1)[0]
                s = STAMP.match(line)
                m = re.search(
                    r"\bARM_SUMMARY arm=(\d+) name=(\S+) versions (.*)$", line
                )
                if m:
                    a = arms.setdefault(m.group(1), {})
                    put(a, "name", m.group(2), p)
                    put(
                        a,
                        "versions",
                        dict(t.split("=", 1) for t in m.group(3).split() if "=" in t),
                        p,
                    )
                    continue
                m = re.search(r"\bVERSIONS (vllm=.*)$", line)
                if m:
                    put(
                        job,
                        "versions",
                        dict(t.split("=", 1) for t in m.group(1).split() if "=" in t),
                        p,
                    )
                    continue
                m = re.search(r"\b(PLAN|SERVE_START) arm=(\d+) name=(\S+) (.*)$", line)
                if m:
                    fields, env, complete = parse_fields(m.group(4))
                    if (
                        m.group(1) == "SERVE_START"
                        and m.group(2) in reordered
                        and fields.get("node_order") != reordered[m.group(2)]
                    ):
                        continue  # the boot before the harness's reorder
                    a = arms.setdefault(m.group(2), {})
                    put(a, "name", m.group(3), p)
                    src = m.group(1).lower()
                    for fk, fv in fields.items():
                        put(a, src + ":" + fk, fv, p)
                    if complete:
                        put(a, src + "_env", env, p)
                    elif (
                        ROUTING_ENV in env
                        # a cut line: the variable is there, the rest of the env may not
                        # be
                    ):
                        put(a, src + "_env_partial_routing", env[ROUTING_ENV], p)
                    continue
                m = re.search(
                    r"\bARM_SUMMARY arm=(\d+) pp_scheduler .*?lone-prompt "
                    r"(True|False), equal-cost (True|False)",
                    line,
                )
                if m:
                    put(
                        arms.setdefault(m.group(1), {}),
                        "equal_cost",
                        "on" if m.group(3) == "True" else "off",
                        p,
                    )
                    put(
                        arms[m.group(1)],
                        "lone_prompt",
                        "on" if m.group(2) == "True" else "off",
                        p,
                    )
                    continue
                m = re.search(r"\bBENCH_START a(\d+)-(.+)-(w\d+)-c(\d+) conc=", line)
                if m and s:
                    arms.setdefault(m.group(1), {}).setdefault("starts", {}).setdefault(
                        (m.group(3), m.group(4)), set()
                    ).add(s.group(1))
                    continue
                m = re.search(r"\bBOOT .*?\bimage=(\S+)", line)
                if m:
                    put(job, "image", m.group(1), p)
                    continue
                m = re.search(r"\bOVERLAY (\S+) sha=([0-9a-f]+)", line)
                if m:
                    put(job, "overlay", (m.group(1), m.group(2)), p)
    return job, arms


def parse_select(spec):
    out = {}
    for item in spec.split(","):
        arm, eq, rest = item.partition("=")
        if not eq or not arm or not rest:
            die("--select %r: use ARM=SERIES[@routing=...]" % item)
        series, *opts = rest.split("@")
        o = dict(x.partition("=")[::2] for x in opts)
        if set(o) - {"routing"} or any(not v for v in o.values()):
            die(
                "--select %r: the only option is @routing=<natural|uniform_random|...>"
                % item
            )
        if not re.fullmatch(r"[a-z0-9][a-z0-9.{}-]*", series) or re.search(
            r"-c\d+$", series
        ):
            die(
                "--select %r: series must be a lower-case tag not ending in "
                "-c<N> (result-updater reads that as a "
                "concurrency)" % item
            )
        out[arm] = (series, o.get("routing"))
    return out


def routing_of(name, sel_routing, arm):
    env = arm.get("plan_env", arm.get("serve_start_env"))
    if env is not None:
        found = env.get(ROUTING_ENV) or "natural"
    else:
        found = arm.get("plan_env_partial_routing") or arm.get(
            "serve_start_env_partial_routing"
        )
    if found:
        if sel_routing and sel_routing != found:
            die(
                "arm %s: @routing=%s, but its PLAN/SERVE_START env says %s"
                % (name, sel_routing, found)
            )
        return found
    if sel_routing:
        return sel_routing
    if "-fu" in name or name.endswith("u"):
        die(
            "arm %s is named like a uniform-routing arm and no PLAN line shows "
            "its env: pass @routing=" % name
        )
    return "natural"


def floor_basis(chips):
    gen = (
        "116 GB/s links + 2x4x4 y/z wraparound"
        if chips == 32
        else "116 GB/s links; the 2x4x4 y/z wraparound term applies to 32-chip "
        "layouts only"
    )
    return (
        "model/floors.py via compare.py --csv, at the same concurrency and "
        "layout (closed loop, 1 output token). "
        "floor (floors_curve.csv): exact dataflow at hardware peak, 88 GB/s "
        "per ICI link per direction, no "
        "wraparound. gen floor (floors_curve_gen.csv): the same with %s." % gen
    )


def identity(pt):
    """What makes two cells one config: the provenance apart from where and when it was
    measured, and c."""
    out = {k: str(v) for k, v in pt["provenance"].items() if k not in PER_MEASUREMENT}
    out["concurrency"] = str(pt["metrics"]["concurrency"])
    return out


def source(pt):
    pr = pt["provenance"]
    return (pr["source_job"], pr["source_arm"], pr["measured_utc"])


# --------------------------------------------------------------------------------------
def job_provenance(a, job):
    """Provenance shared by every point of the job: source job, tree, overlay, image,
    --versions extras."""
    if len(job["job_ids"]) > 1:
        die("the watch files name several jobs: %s" % ", ".join(sorted(job["job_ids"])))
    src_job = a.source_job or next(iter(job["job_ids"]), "")
    if not JOB_ID.fullmatch(src_job):
        die(
            "--source-job %r is not a full job id (j-xxxxxxxx-xxxx-xxxx-xxxx)" % src_job
        )
    if job["job_ids"] and src_job not in job["job_ids"]:
        die(
            "--source-job %s, but the watch files belong to %s"
            % (src_job, next(iter(job["job_ids"])))
        )
    base = {
        "source_job": src_job,
        "weights": "dummy",
        "vllm_torchtpu_branch": a.branch,
        "vllm_torchtpu_commit": a.commit,
        "vllm_torchtpu_repo": "github.com/vllm-project/vllm-torchtpu",
    }
    ov_name, ov_sha = "", a.overlay_sha256.lower()
    if a.overlay_tgz:
        ov_name = os.path.basename(a.overlay_tgz)
        with open(a.overlay_tgz, "rb") as fh:
            h = hashlib.sha256(fh.read()).hexdigest()
        if ov_sha and ov_sha != h:
            die("%s: sha256 %s, --overlay-sha256 says %s" % (a.overlay_tgz, h, ov_sha))
        ov_sha = h
    if "overlay" in job:
        name, prefix = job["overlay"]
        if ov_name and ov_name != name or ov_sha and not ov_sha.startswith(prefix):
            die(
                "overlay %s %s differs from the job's OVERLAY line %s sha=%s"
                % (ov_name, ov_sha, name, prefix)
            )
        ov_name = ov_name or name
    if ov_name:
        base["overlay_tgz"] = ov_name
        short = re.search(r"-([0-9a-f]{7,40})\.tgz$", ov_name)
        if short and not a.commit.startswith(short.group(1)):
            warn("overlay %s is not named after --commit %s" % (ov_name, a.commit))
    if ov_sha:
        base["overlay_sha256"] = ov_sha
    if "image" in job:
        base["image"] = job["image"]
    for k, v in (kv.split("=", 1) for kv in a.versions.split(",") if kv):
        if base.get(k, v) != v:
            die("--versions %s=%s disagrees with %r from the job" % (k, v, base[k]))
        base[k] = v
    return base


def compare_row(floors, d, where, cmp_path):
    """The compare.py row of a cell: same log file (else the one with the same tok/s),
    same tok/s, floors set."""
    cands = floors.get((d["name"], d["workload"], int(d["c"])), [])
    tok = float(d["steady_new_tok_s"])
    rows = [r for r in cands if os.path.basename(r["log"]) in d["_files"]]
    rows = rows or [r for r in cands if abs(float(r["tok_s"] or 0) - tok) <= 1e-9 * tok]
    if len(rows) != 1:
        die("%s: %d compare rows in %s (want 1)" % (where, len(rows), cmp_path))
    f = rows[0]
    if abs(float(f["tok_s"] or 0) - tok) > 1e-9 * tok:
        die(
            "%s: compare row tok_s %s != log %s (stale %s)"
            % (where, f["tok_s"], d["steady_new_tok_s"], cmp_path)
        )
    if not (
        f.get("floor_tok_s") and f.get("gen_floor_tok_s") and f.get("floor_ttft_s")
    ):
        die("%s: no floor in the compare row (verdict %s)" % (where, f.get("verdict")))
    return f


def make_metrics(d, f, chips):
    _, new_len, cached = WORKLOADS[d["workload"]]
    prompt_len, tok = new_len + cached, float(d["steady_new_tok_s"])
    fl, gfl, prompt_tok = (
        float(f["floor_tok_s"]),
        float(f["gen_floor_tok_s"]),
        tok * prompt_len / new_len,
    )
    return {
        "concurrency": int(d["c"]),
        "new_token_throughput": round(tok, 1),
        "new_token_throughput_per_chip": round(tok / chips, 1),
        "prompt_token_throughput": round(prompt_tok, 1),
        "prompt_token_throughput_per_chip": round(prompt_tok / chips, 1),
        "mean_ttft_ms": round(float(d["mean_ttft_s"]) * 1000, 1),
        "p50_ttft_ms": round(float(d["p50_ttft_s"]) * 1000, 1),
        "p90_ttft_ms": round(float(d["p90_ttft_s"]) * 1000, 1),
        "num_chips": chips,
        "num_requests": int(d["n"]),
        "input_len": new_len,
        "cached_prefix_len": cached,
        "prompt_len": prompt_len,
        "prefix_cache_hit_rate": round(cached / prompt_len, 4),
        "floor_token_throughput_per_chip": round(fl / chips, 1),
        "gen_floor_token_throughput_per_chip": round(gfl / chips, 1),
        "floor_ttft_ms": round(float(f["floor_ttft_s"]) * 1000, 1),
        "pct_of_floor": round(100.0 * tok / fl, 1),
        "pct_of_gen_floor": round(100.0 * tok / gfl, 1),
    }


def additional_config(arm, where):
    """The --additional-config keys the arm set with ACFG= (the PLAN / SERVE_START
    acfg= field, a JSON object; the two lines must agree); {} without one."""
    plan, serve = arm.get("plan:acfg"), arm.get("serve_start:acfg")
    if plan is not None and serve is not None and plan != serve:
        die("%s: acfg is %r on the PLAN line, %r on SERVE_START" % (where, plan, serve))
    text = plan if plan is not None else serve
    if not text:
        return {}
    try:
        cfg = json.loads(text)
    except ValueError:
        cfg = None
    if not isinstance(cfg, dict):
        die("%s: acfg %r is not a JSON object" % (where, text))
    return cfg


def make_provenance(base, d, arm, job, sel_routing, chips, where):
    name, wl, cs = d["name"], d["workload"], d["c"]
    if arm.get("name", name) != name:
        die("%s: the watch files call arm %s %r" % (where, d.get("arm"), arm["name"]))
    start = max(
        (t for t in arm.get("starts", {}).get((wl, cs), ()) if t <= d["utc"]),
        default="",
    )
    prov = dict(
        base,
        source_arm=name,
        measured_utc=d["utc"],
        measured_window_pst=window_pst(start, d["utc"]),
        workload=WORKLOADS[wl][0],
        format=d["fmt"],
        layout=d["layout"],
        stages=d.get("stages", ""),
        attention=d.get("attn", ""),
        pp_admission=d.get("admit", ""),
        harness_stack=d.get("stack", ""),
        model=d["model"],
        moe_routing=routing_of(name, sel_routing, arm),
        floor_basis=floor_basis(chips),
    )
    if (
        arm.get("versions")
        and job.get("versions")
        and arm["versions"] != job["versions"]
    ):
        warn(
            "%s: the arm's versions line differs from the job's VERSIONS line; "
            "the arm's is used" % where
        )
    vers = arm.get("versions") or job.get("versions") or {}
    prov.update((k, vers[k]) for k in VERSION_KEYS if k in vers)
    for key, pk, sk, conv in (
        ("harness_flags_preset", "flags", "flags", str),
        ("moe_kernel", "moe", "moe", str),
        ("max_num_batched_tokens", "mnbt", "mnbt", int),
        ("num_gpu_blocks_override", "kv", "kv_blocks", int),
        ("max_num_seqs", "maxseqs", "max_seqs", int),
    ):
        v = arm.get("plan:" + pk, arm.get("serve_start:" + sk))
        if v not in (None, "", "-", "auto"):
            prov[key] = conv(v)
    ec, env = arm.get("equal_cost"), arm.get("plan_env", arm.get("serve_start_env"))
    if ec is None and env is not None and env.get("TPU_PP_EQUAL_COST_CHUNKS") == "0":
        ec = "off"
    if ec:
        prov["pp_equal_cost_chunks"] = ec
    if arm.get("lone_prompt"):
        prov["pp_lone_prompt"] = arm["lone_prompt"]
    # Env / config: what the harness set for this arm (the PLAN line), and the
    # config-per-point knobs in it.
    plan_env, serve_env = arm.get("plan_env"), arm.get("serve_start_env")
    if plan_env is not None:
        prov["harness_env"] = " ".join("%s=%s" % kv for kv in plan_env.items())
    elif (
        serve_env is not None
    ):  # SERVE_START cuts LIBTPU_INIT_ARGS to its first flag: leave it out
        prov["harness_env"] = " ".join(
            "%s=%s" % kv for kv in serve_env.items() if kv[0] != "LIBTPU_INIT_ARGS"
        )
    if arm.get("plan:unset"):
        prov["harness_env_unset"] = arm["plan:unset"]
    order, plan_order = (
        arm.get("serve_start:node_order") or arm.get("plan:node_order"),
        arm.get("plan:node_order"),
    )
    if order:
        prov["node_order"] = order
        if plan_order not in (None, "auto", order):
            warn(
                "%s: PLAN node_order %s, SERVE_START %s: recorded the order "
                "the arm ran on" % (where, plan_order, order)
            )
    if env is not None:
        labels, knob_env = [], []
        acfg = additional_config(arm, where)
        for knob, label in CONFIG_KNOBS:
            if knob.islower():  # an --additional-config key (ACFG=)
                if knob in acfg:
                    v = acfg[knob]
                    v = v if isinstance(v, str) else json.dumps(v)
                    labels.append(label(v))
                    knob_env.append("%s=%s" % (knob, v))
                continue
            if (
                plan_env is not None
                and serve_env is not None
                and plan_env.get(knob) != serve_env.get(knob)
            ):
                die(
                    "%s: %s is %r on the PLAN line, %r on SERVE_START"
                    % (where, knob, plan_env.get(knob), serve_env.get(knob))
                )
            if env.get(knob) is not None:
                labels.append(label(env[knob]))
                knob_env.append("%s=%s" % (knob, env[knob]))
        prov["config"] = "; ".join(labels) or "default"
        prov["config_env"] = " ".join(knob_env) or "none"
    return prov


def merge(pts, new, repeats):
    """Merge (key, point) pairs into pts; returns the keys this run wrote."""
    added = []
    for key, pt in new:
        old = pts.get(key)
        if old is None or source(old) == source(pt):
            pts[key] = pt
            added.append(key)
            continue
        io, ip = identity(old), identity(pt)
        if io != ip:
            diff = ", ".join(
                "%s %s vs %s" % (k, io.get(k), ip.get(k))
                for k in sorted(set(io) | set(ip))
                if io.get(k) != ip.get(k)
            )
            die(
                "%s already holds %s arm %s; %s arm %s is another config (%s): "
                "use another series" % (key, *source(old)[:2], *source(pt)[:2], diff)
            )
        first, later = (old, pt) if source(old)[2] <= source(pt)[2] else (pt, old)
        pts[key] = first
        if first is pt:
            added.append(key)
        msg = "%s: repeat of one config: %s arm %s at %s and %s arm %s at %s" % (
            key,
            *source(first),
            *source(later),
        )
        if repeats == "first":
            warn(msg + "; kept the first")
            continue
        tag = "-r" + source(later)[0][2:10]
        if key + tag in pts and source(pts[key + tag]) != source(later):
            die("%s: %s is taken by another cell" % (msg, key + tag))
        pts[key + tag] = dict(later, job=later["job"] + tag)
        if later is pt:
            added.append(key + tag)
        warn(msg + "; kept both (%s)" % (key + tag))
    return added


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", action="append", required=True)
    ap.add_argument("--cmp", required=True)
    ap.add_argument("--select", required=True)
    ap.add_argument("--source-job", default="")
    ap.add_argument("--commit", required=True)
    ap.add_argument("--branch", required=True)
    ap.add_argument("--watch", action="append", default=[])
    ap.add_argument("--overlay-tgz", default="")
    ap.add_argument("--overlay-sha256", default="")
    ap.add_argument(
        "--versions",
        default="",
        help="extra provenance K=V,... (must agree with --watch facts)",
    )
    ap.add_argument(
        "--concs", default="", help="only these concurrencies (comma list); default all"
    )
    ap.add_argument(
        "--workloads",
        default="",
        help="only these workloads (comma list of %s); default all"
        % ", ".join(sorted(WORKLOADS)),
    )
    ap.add_argument("--repeats", choices=("first", "all"), default="first")
    ap.add_argument("--allow-nonseries", action="store_true")
    ap.add_argument("--points", default=DEFAULT_POINTS)
    a = ap.parse_args()

    select = parse_select(a.select)
    concs = {int(x) for x in a.concs.split(",") if x}
    wls = {x for x in a.workloads.split(",") if x}
    if wls - set(WORKLOADS):
        die(
            "--workloads %s: unknown workload(s) %s"
            % (a.workloads, ", ".join(sorted(wls - set(WORKLOADS))))
        )
    job, arms = parse_watch(a.watch)
    base = job_provenance(a, job)
    floors = {}
    with open(a.cmp, newline="") as fh:
        for r in csv.DictReader(fh):
            floors.setdefault(
                (r["name"], r["workload"].lower(), int(r["c"])), []
            ).append(r)
    cells = parse_results(a.results)
    absent = sorted(set(select) - {d["name"] for d in cells.values()})
    if absent:
        die("selected arm(s) not in the logs: %s" % ", ".join(absent))

    new, missing = [], set()
    for (k, name, wl, cs), d in sorted(cells.items(), key=lambda kv: kv[1]["utc"]):
        if (
            name not in select
            or (concs and int(cs) not in concs)
            or (wls and wl not in wls)
        ):
            continue
        where = "arm %s %s %s c%s" % (k, name, wl, cs)
        if d.get("gate") != "ok":
            warn("%s: gate=%s, skipped" % (where, d.get("gate")))
            continue
        if not a.allow_nonseries and (
            re.search(r"-L\d+$", d.get("model", ""))
            or any(name.endswith("-" + s) for s in NONSERIES_SUFFIXES)
        ):
            die(
                "%s is a proxy / ablation / control arm (model %s); pass "
                "--allow-nonseries to publish it" % (where, d.get("model"))
            )
        series, sel_routing = select[name]
        series, chips = series.replace("{wl}", wl), chips_of(d["layout"])
        metrics = make_metrics(d, compare_row(floors, d, where, a.cmp), chips)
        prov = make_provenance(base, d, arms.get(k, {}), job, sel_routing, chips, where)
        missing.update(
            x
            for x in (
                "image",
                "overlay_tgz",
                "overlay_sha256",
                "harness_flags_preset",
                "max_num_batched_tokens",
                "num_gpu_blocks_override",
                "max_num_seqs",
                "pp_equal_cost_chunks",
                "pp_lone_prompt",
                "harness_env",
                "node_order",
                "config",
            )
            + VERSION_KEYS
            if x not in prov
        )
        new.append(
            (
                "%s-c%s" % (series, cs),
                {
                    "job": "q38mp-%s%s%d-%s-c%s"
                    % (wl, d["fmt"][0], chips, d["layout"], cs),
                    "bench": series,
                    "series": series,
                    "metrics": metrics,
                    "provenance": prov,
                },
            )
        )
    if not new:
        die("no gate=ok cell of the selected arms")
    if missing:
        warn(
            "provenance without: %s (pass --watch / --overlay-tgz / --versions)"
            % ", ".join(sorted(missing))
        )

    doc = {"schema": SCHEMA, "points": {}}
    if os.path.exists(a.points):
        with open(a.points) as fh:
            doc = json.load(fh)
        old = sorted(
            {
                m
                for p in doc.get("points", {}).values()
                for m in p.get("metrics", {})
                if m in OLD_METRICS
            }
        )
        if old or doc.get("schema") != SCHEMA:
            die(
                "%s holds schema-1 points (%s): not written; use a new --points file"
                % (a.points, ", ".join(old) or "no schema marker")
            )
    added = merge(doc["points"], new, a.repeats)
    os.makedirs(os.path.dirname(os.path.abspath(a.points)), exist_ok=True)
    with open(a.points, "w") as fh:
        json.dump(doc, fh, indent=1, sort_keys=True)
        fh.write("\n")
    print(
        "wrote %s: %d points (%d from this run): %s"
        % (a.points, len(doc["points"]), len(added), " ".join(added))
    )


if __name__ == "__main__":
    main()
