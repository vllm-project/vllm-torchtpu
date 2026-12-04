"""Summarizes an AgentX sweep: one TSV row per concurrency level.

Usage: agentx_summary.py <sweep dir> [--chips 8] [--usd-per-chip-hour 1.21]

Reads <dir>/c<N>/artifacts/profile_export_aiperf.json and the /metrics scrapes.
Server counters (prefix hit, acceptance) cover the profiling phase only, as the
client's theoretical hit and its token counts do: the scrapes nearest the phase's
start_ns and requests_end_ns in aiperf.log (warm-up primes cold sessions, 84.5%
hit vs 93.5% profiling in ax8-sticky; start.prom/end.prom read 89.7%). Interactivity = 1000 / P90 inter-token latency (ms), the
x axis of the team frontier dashboard and of the InferenceX GB200 rows it plots
(checked 12-02: Forge r12 c256 P90 TPOT 5.67 ms -> 176.4, dashboard 176.3); tokens per $1 counts input (incl. cached) plus
output tokens over the benchmark duration.
"""

import argparse
import json
import pathlib
import re


def prom(path: pathlib.Path) -> dict[str, float]:
  """Sums each metric's samples over labels."""
  out: dict[str, float] = {}
  if not path.exists():
    return out
  for line in path.read_text(errors="replace").splitlines():
    if not line or line.startswith("#"):
      continue
    m = re.match(r"([A-Za-z_:][A-Za-z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eE]+|NaN)", line)
    if m and m.group(3) != "NaN":
      out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(3))
  return out


def profiling_scrapes(level: pathlib.Path) -> tuple[dict[str, float], dict[str, float]]:
  """The /metrics scrapes nearest the profiling phase's start and end."""
  metrics = level / "metrics"
  log = (level / "aiperf.log").read_text(errors="replace") if (level / "aiperf.log").exists() else ""
  m = re.search(r"phase_name='profiling'.*?start_ns=(\d+).*?requests_end_ns=(\d+)", log)
  stamped = sorted((int(p.stem), p) for p in metrics.glob("*.prom") if p.stem.isdigit())
  if not m or not stamped:
    return prom(metrics / "start.prom"), prom(metrics / "end.prom")
  lo, hi = (int(x) / 1e9 for x in m.groups())
  nearest = lambda t: min(stamped, key=lambda s: abs(s[0] - t))[1]
  return prom(nearest(lo)), prom(nearest(hi))


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("sweep", type=pathlib.Path)
  parser.add_argument("--chips", type=int, default=8)
  parser.add_argument("--usd-per-chip-hour", type=float, default=1.21)
  args = parser.parse_args()
  cols = ["conc", "requests", "error_pct", "ttft_p50_s", "ttft_p90_s", "tpot_p50_ms",
          "tpot_p90_ms", "interactivity", "total_tok_s", "tok_s_per_chip",
          "tokens_per_usd_M", "prefix_hit_pct", "accepted_per_draft_step", "complete"]
  print("\t".join(cols))
  levels = sorted(args.sweep.glob("c*/artifacts/profile_export_aiperf.json"),
                  key=lambda p: int(p.parent.parent.name[1:]))
  for path in levels:
    d = json.loads(path.read_text())
    conc = path.parent.parent.name[1:]
    itl = d["full_response_inter_token_latency"]
    ttft = d["time_to_first_token"]
    secs = d["benchmark_duration"]["avg"]
    total = d["total_isl"]["avg"] + d["total_osl"]["avg"]
    tok_s = total / secs
    per_chip = tok_s / args.chips
    per_usd = per_chip * 3600 / args.usd_per_chip_hour / 1e6
    reqs = d["request_count"]["avg"]
    err_pct = d.get("request_error_rate", {}).get("avg", 0.0)
    start, end = profiling_scrapes(path.parent.parent)
    delta = {k: end.get(k, 0.0) - start.get(k, 0.0) for k in end}
    q = delta.get("vllm:prefix_cache_queries_total", 0.0)
    hit = 100 * delta.get("vllm:prefix_cache_hits_total", 0.0) / q if q else float("nan")
    drafts = delta.get("vllm:spec_decode_num_drafts_total", 0.0)
    acc = (1 + delta.get("vllm:spec_decode_num_accepted_tokens_total", 0.0) / drafts
           if drafts else float("nan"))
    row = [conc, f"{reqs:.0f}", f"{err_pct:.2f}",
           f"{ttft['p50'] / 1e3:.2f}", f"{ttft['p90'] / 1e3:.2f}", f"{itl['p50']:.2f}",
           f"{itl['p90']:.2f}", f"{1000 / itl['p90']:.1f}", f"{tok_s:.0f}",
           f"{per_chip:.0f}", f"{per_usd:.1f}", f"{hit:.1f}", f"{acc:.2f}",
           str(d.get("is_complete"))]
    print("\t".join(row))


if __name__ == "__main__":
  main()
