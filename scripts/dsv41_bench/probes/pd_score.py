#!/usr/bin/env python3
"""Tokens per dollar of a P/D layout, counted the way InferenceX counts AgentX.

    pd_score.py <P outbox or level dir>... [--d-steps 12:15.49,16:16.29,...]

InferenceX scores a disaggregated run as the client's (input + output) tokens of
successful requests over the measured window, divided by every prefill and
decode chip, at $1.21 per v7x chip-hour. A P run (probe BC phase 1a) measures
prefill capacity on one v7x-8: successful requests per second and their mean
prompt length, both from the client's profile_export_aiperf.json. The decode
v7x-16 side comes from its server-step sweep: at n requests per rank,
x = 1000 * AL / (c * S) and R_D = ranks * n * f / (OSL / AL * S).

Each row takes R = min(R_D, k * R_P) with k whole P hosts, credits every request
its measured mean prompt plus the target output length, and keeps the k with the
best tokens per dollar. It also prints the prefill rate per P chip that would
tie the target at that row's x, under the same accounting.

The old formula (426.6 * R / (8 + R * p / 2)) credits 143.4K tokens per request
whatever the measured window held, and buys prefill in fractional chips; it is
printed alongside for comparison.
"""

import argparse
import json
import math
import pathlib

USD_PER_CHIP_HOUR = 1.21
P_CHIPS_PER_HOST = 4  # one v7x-8 job: 4 chips, 8 ranks
# Target: InferenceX AgentX GB300 NVL72 Dynamo vLLM disaggregated (rows 448284, 448279,
# 448283; 2026-11-20): (x = 1000 / p90 TPOT, M tok/$ at $2.31 per GPU-hour).
TARGET = ((141.8, 1817), (196.9, 1653), (336.7, 810))


def target_at(x: float) -> float:
    """The target curve at x, linear between its points (nan outside them)."""
    for (x0, y0), (x1, y1) in zip(TARGET, TARGET[1:]):
        if x0 <= x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return math.nan


def prefill_runs(paths: list[pathlib.Path]) -> list[tuple[str, dict]]:
    """Every profile_export_aiperf.json under the given dirs, with a label."""
    found = []
    for root in paths:
        for path in sorted(root.rglob("artifacts/profile_export_aiperf.json")):
            found.append((f"{root.name}/{path.parent.parent.name}", json.loads(path.read_text())))
    return found


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=pathlib.Path)
    ap.add_argument("--d-chips", type=int, default=8, help="decode chips (v7x-16: 8)")
    ap.add_argument("--d-steps", default="12:15.49,16:16.29,32:21.68,48:29.46",
                    help="n per rank:median decode step ms (pdD9, d16.env)")
    ap.add_argument("--al", type=float, default=3.51, help="InferenceX golden acceptance length")
    ap.add_argument("--c", type=float, default=1.08, help="p90 TPOT x AL / median step")
    ap.add_argument("--fill", type=float, default=0.8, help="decode slot fill (assumed)")
    ap.add_argument("--osl", type=float, default=1024, help="output tokens per request (InferenceX AgentX)")
    args = ap.parse_args()
    ranks = 2 * args.d_chips
    steps = [tuple(map(float, s.split(":"))) for s in args.d_steps.split(",")]
    usd = USD_PER_CHIP_HOUR / 3600

    print("run\tok_req\terr_pct\tR_P/host\tISL_mean\tP_in_tok/s/chip\tp_succ\t"
          "n\tx\tR_D\tk_P\tchips\tM_tok/$\told_M_tok/$\tGB300\tratio\tP_tok/s/chip_to_tie")
    for label, run in prefill_runs(args.runs):
        ok = run["request_count"]["avg"]
        err = run.get("error_request_count", {}).get("avg", 0.0)
        secs = run["benchmark_duration"]["avg"]
        isl = run["total_isl"]["avg"] / ok
        r_p = ok / secs  # successful requests per second, one P host
        p_tok = run["total_isl"]["avg"] / secs / P_CHIPS_PER_HOST
        p_succ = 2 * P_CHIPS_PER_HOST / r_p  # rank-seconds per successful request
        tokens = isl + args.osl
        for n, step_ms in steps:
            x = 1000 * args.al / (args.c * step_ms)
            r_d = ranks * n * args.fill / (args.osl / args.al * step_ms / 1000)
            best = max(
                (min(r_d, k * r_p) * tokens * 3600 / USD_PER_CHIP_HOUR / 1e6
                 / (P_CHIPS_PER_HOST * k + args.d_chips), k)
                for k in range(1, math.ceil(r_d / r_p) + 1))
            y, k = best
            old = 426.6 * r_d / (args.d_chips + r_d * p_succ / 2)
            tie = target_at(x)
            # Decode-bound with k hosts ties when its tokens per chip reach the target's;
            # the most hosts that still allows it sets the least prefill rate per chip.
            d_tok = r_d * tokens
            k_max = math.floor(d_tok / (tie * 1e6 * usd) / P_CHIPS_PER_HOST
                               - args.d_chips / P_CHIPS_PER_HOST) if not math.isnan(tie) else 0
            need = d_tok / (P_CHIPS_PER_HOST * k_max) * isl / tokens if k_max >= 1 else math.inf
            print(f"{label}\t{ok:.0f}\t{100 * err / (ok + err):.2f}\t{r_p:.2f}\t{isl:.0f}\t{p_tok:.0f}\t"
                  f"{p_succ:.3f}\t{n:.0f}\t{x:.1f}\t{r_d:.1f}\t{k}\t{P_CHIPS_PER_HOST * k + args.d_chips}\t"
                  f"{y:.0f}\t{old:.0f}\t{tie:.0f}\t{y / tie:.2f}\t{need:.0f}")


if __name__ == "__main__":
    main()
