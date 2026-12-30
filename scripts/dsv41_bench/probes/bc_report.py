#!/usr/bin/env python3
"""Probe BC gates, one phase per call (plan_agentx_pd.md v5.1, probe BC).

    bc_report.py smoke <smoke_rank*.txt>
    bc_report.py 1a --level <out>/1a/agentx/c800 --p-log p_server.log --mem mem.tsv
    bc_report.py 1b --p-log p_server.log --steps steps.json
    bc_report.py 2  --level <out>/2/agentx/c570 --proxy-log proxy_2.log [--d-metrics <dir>]

Exit 0 = go, 1 = a gate missed (keep going), 2 = stop (smoke failed, 1a p > 0.35,
1b < 10.6 GB/s). Windows are the AgentX profiling phase (aiperf.log), as agentx_summary.py.
Runs from the tree (scripts/dsv41_bench/probes) or anywhere with --tree <vllm-torchtpu>.
"""
import argparse
import ast
import collections
import json
import pathlib
import re
import statistics
import sys

STOP, MISS, GO = 2, 1, 0


def window(level: pathlib.Path) -> tuple[float, float]:
    """The profiling phase's start and end, epoch seconds."""
    log = (level / "aiperf.log").read_text(errors="replace")
    m = re.search(r"phase_name='profiling'.*?start_ns=(\d+).*?requests_end_ns=(\d+)", log)
    if m is None:
        sys.exit(f"no profiling phase in {level}/aiperf.log")
    return int(m.group(1)) / 1e9, int(m.group(2)) / 1e9


def scrapes(metrics: pathlib.Path, lo: float, hi: float) -> list[tuple[int, pathlib.Path]]:
    """Epoch-stamped scrapes; the first and last are those nearest lo and hi."""
    stamped = sorted((int(p.stem), p) for p in metrics.glob("*.prom") if p.stem.isdigit())
    if not stamped:
        sys.exit(f"no scrapes in {metrics}")
    first = min(stamped, key=lambda s: abs(s[0] - lo))
    last = min(stamped, key=lambda s: abs(s[0] - hi))
    return [s for s in stamped if first[0] <= s[0] <= last[0]]


# The logprob gap under which two first tokens are a tie: the same prompt moves by 0.1 to 1.4 between the PD
# path and the reference in passing runs. A prompt with broken KV answers with words outside the reference's top.
TIE = 1.0


def smoke(files: list[str]) -> int:
    """PASS when every pd / pd_hit row starts with the direct-D reference's first word, or one tied with it."""
    rows = []
    for name in files:
        for line in open(name, errors="replace"):
            m = re.search(
                r"^\s*(\d+) (pd|pd_hit)\s+text (.+?) vs ref (.+?) max\|dlogprob\| (\S+)\s+ref top5 (\[.*\])", line
            )
            if m:
                pd, ref = (ast.literal_eval(m.group(i)).split()[:1] for i in (3, 4))
                top = ast.literal_eval(m.group(6))
                tied = [token.split()[:1] for token, logprob in top if top[0][1] - logprob <= TIE]
                rows.append((name, m.group(1), m.group(2), pd == ref or pd in tied, m.group(5)))
    for row in rows:
        print("smoke", *row)
    ok = len(rows) == 4 * len(files) and all(r[3] for r in rows)
    print(f"smoke {'PASS' if ok else 'FAIL'}: {sum(r[3] for r in rows)}/{4 * len(files)} first tokens match")
    return GO if ok else STOP


def hostkv(p_log: str, lo: float, hi: float, year: int) -> dict[str, float]:
    """Per-engine h2d rate (load GB over load DMA seconds) from HOSTKV stats lines."""
    gb, secs = collections.Counter(), collections.Counter()
    for line in open(p_log, errors="replace"):
        if "HOSTKV stats" not in line or (m := re.search(r"load: .*?GB=([\d.]+) GBps=([\d.]+)", line)) is None:
            continue
        t = dcn_rate.epoch(line, year)
        if t is None or not lo <= t <= hi or float(m.group(2)) == 0:
            continue
        engine = re.search(r"DP\d+|pid=\d+", line)  # vLLM's worker log prefix
        key = engine.group(0) if engine else "?"
        gb[key] += float(m.group(1))
        secs[key] += float(m.group(1)) / float(m.group(2))
    return {k: gb[k] / secs[k] for k in gb}


def phase_1a(args: argparse.Namespace) -> int:
    lo, hi = window(args.level)
    series = scrapes(args.level / "metrics", lo, hi)
    (t0, first), (t1, last) = series[0], series[-1]
    start, end = agentx_summary.prom(first), agentx_summary.prom(last)
    delta = {k: end.get(k, 0.0) - start.get(k, 0.0) for k in end}
    # InferenceX counts only the requests the client saw succeed, over its own window: P's
    # success counter also counts prefills whose request then failed or was cancelled.
    client = json.loads((args.level / "artifacts/profile_export_aiperf.json").read_text())
    r_p = client["request_count"]["avg"] / client["benchmark_duration"]["avg"]
    p = 8 / r_p if r_p else float("inf")
    queries = delta.get("vllm:prefix_cache_queries_total", 0.0)
    hit = 100 * (delta.get("vllm:prefix_cache_hits_total", 0.0)
                 + delta.get("vllm:external_prefix_cache_hits_total", 0.0)) / queries if queries else float("nan")
    waiting = statistics.mean(agentx_summary.prom(f).get("vllm:num_requests_waiting", 0.0) for _, f in series)
    h2d = hostkv(args.p_log, lo, hi, args.year)
    mem = [line.split() for line in open(args.mem) if line.strip()]
    mem = [(int(t), int(avail) / 2**20, int(cg) / 2**30) for t, avail, cg in mem if lo <= int(t) <= hi]
    min_avail = min((m[1] for m in mem), default=float("nan"))
    max_cg = max((m[2] for m in mem), default=float("nan"))
    h2d_min = min(h2d.values(), default=float("nan"))
    print(f"1a window {t1 - t0:.0f} s  R_P {r_p:.2f} successful req/s  p = 8/R_P {p:.3f} rank-s  "
          f"P waiting (mean) {waiting:.1f}  hit {hit:.2f}%  h2d min {h2d_min:.2f} GB/s over {len(h2d)} engines  "
          f"MemAvailable min {min_avail:.0f} GiB  pod cgroup max {max_cg:.0f} GiB (limit 900)")
    print("1a h2d per engine:", " ".join(f"{k}:{v:.2f}" for k, v in sorted(h2d.items())))
    if waiting < 1:
        print("1a WARNING: P queue near empty, P may not be saturated (p is then an upper bound)")
    if p > 0.35:
        print("1a STOP: p > 0.35 (plateau 426.6 / p < 1,210)")
        return STOP
    misses = [name for name, bad in (("p > 0.25", p > 0.25), ("hit < 96%", not hit >= 96),
                                     ("h2d < 1.6 GB/s", not h2d_min >= 1.6),
                                     ("MemAvailable < 455 GiB", not min_avail >= 455)) if bad]
    print(f"1a {'GO' if not misses else 'MISS: ' + ', '.join(misses)}")
    return MISS if misses else GO


def phase_1b(args: argparse.Namespace) -> int:
    sends = dcn_rate.completions(args.p_log, args.year)
    best = 0.0
    for step in json.load(open(args.steps)):
        inside = [b for t, b in sends if step["start"] <= t < step["end"]]
        gbps = sum(inside) / 1e9 / (step["end"] - step["start"])
        mean_mb = sum(inside) / len(inside) / 1e6 if inside else 0.0
        best = max(best, gbps)
        print(f"1b {step['label']:>5} sends {len(inside):5d}  {gbps:6.2f} GB/s  {mean_mb:5.0f} MB/send  "
              f"client {step['rps']:.1f} req/s p50 {step['p50_s']} s errors {step['errors']}")
    bands = ((14.9, "GO everywhere"), (12.3, "x 197 at parity"), (10.6, "x 138 only"))
    verdict = next((name for floor, name in bands if best >= floor), None)
    print(f"1b best {best:.2f} GB/s: {verdict or 'STOP (< 10.6 GB/s)'}")
    return GO if best >= 14.9 else MISS if verdict else STOP


def histogram_median(metrics: pathlib.Path, name: str, lo: float, hi: float) -> float:
    """Median of a Prometheus histogram's increase over [lo, hi], summed over labels."""
    def buckets(path: pathlib.Path) -> dict[float, float]:
        out = collections.Counter()
        for line in path.read_text(errors="replace").splitlines():
            m = re.match(name + r'_bucket\{.*?le="([^"]+)".*?\}\s+(\S+)', line)
            if m:
                out[float(m.group(1))] += float(m.group(2))
        return out
    series = scrapes(metrics, lo, hi)
    first, last = buckets(series[0][1]), buckets(series[-1][1])
    cum = sorted((le, last[le] - first.get(le, 0.0)) for le in last)
    if not cum or cum[-1][1] <= 0:
        return float("nan")
    half, prev_le, prev_n = cum[-1][1] / 2, 0.0, 0.0
    for le, n in cum:
        if n >= half:
            return prev_le + (le - prev_le) * (half - prev_n) / max(n - prev_n, 1e-9)
        prev_le, prev_n = le, n
    return float("nan")


def phase_2(args: argparse.Namespace) -> int:
    print((args.level.parent / "summary.tsv").read_text(), end="")
    waits = [float(m.group(1)) for line in open(args.proxy_log, errors="replace")
             if (m := re.search(r"decode_reserve .*?wait_ms=([\d.]+)", line))]
    if waits:
        q = statistics.quantiles(waits, n=10)
        print(f"2 D reservation wait ms: p50 {statistics.median(waits):.1f} p90 {q[8]:.1f} "
              f"max {max(waits):.1f}; waited > 10 ms: {100 * sum(w > 10 for w in waits) / len(waits):.1f}%")
    if args.d_metrics:
        lo, hi = window(args.level)
        itl = histogram_median(args.d_metrics, "vllm:inter_token_latency_seconds", lo, hi)
        print(f"2 D median ITL (server histogram) {itl * 1e3:.2f} ms")
    return GO


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("smoke", "1a", "1b", "2"))
    ap.add_argument("files", nargs="*")
    ap.add_argument("--level", type=pathlib.Path)
    ap.add_argument("--p-log")
    ap.add_argument("--mem")
    ap.add_argument("--steps")
    ap.add_argument("--proxy-log")
    ap.add_argument("--d-metrics", type=pathlib.Path)
    ap.add_argument("--year", type=int, default=2026)
    ap.add_argument("--tree", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[3])
    args = ap.parse_args()
    global TREE, agentx_summary, dcn_rate
    TREE = args.tree
    sys.path[:0] = [str(TREE / "scripts/dsv41_bench/agentx"), str(TREE / "scripts/dsv41_pd")]
    import agentx_summary  # noqa: E402 (path set above)
    import dcn_rate  # noqa: E402
    run = {"smoke": lambda a: smoke(a.files), "1a": phase_1a, "1b": phase_1b, "2": phase_2}
    sys.exit(run[args.phase](args))


if __name__ == "__main__":
    main()
