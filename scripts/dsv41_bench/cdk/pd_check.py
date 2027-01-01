"""Score a pd_run.sh result and say whether to use the score: pd_check.py <dir>...

One line per decode slice and one for the whole run. Exit status 1 when a check fails:
- the smoke phase passed, at most 0.5% of the requests failed, and two slices differ by
  at most 1%;
- up to 21 slots, decode's mean step over the second half of the run is at most 0.4 ms
  above that of good runs at the same number of streams: 15.5 ms at 302 streams and
  0.028 ms per stream. Twelve good slices sit within 0.25 ms of it; two runs whose ranks
  ran a larger program than their rows need sat 0.8 and 1.3 ms above.
"""

import csv
import pathlib
import sys

STEP_COUNT = "vllm:tpu_runner_device_elapsed_seconds_count"


def counters(sample: pathlib.Path) -> tuple[float, float]:
    """(decode steps, mean of the ranks; requests running) of one /metrics sample."""
    steps, running = [], 0.0
    for line in sample.read_text(errors="replace").splitlines():
        if line.startswith(STEP_COUNT) and 'stage="main_forward"' in line:
            steps.append(float(line.rsplit(" ", 1)[1]))
        elif line.startswith("vllm:num_requests_running"):
            running += float(line.rsplit(" ", 1)[1])
    return sum(steps) / max(len(steps), 1), running


def decode_step(metrics_dir: pathlib.Path) -> tuple[float, float] | None:
    """(mean step in ms, mean streams) over the second half of the samples."""
    samples = {int(p.stem): p for p in metrics_dir.glob("*.prom")}
    if not samples:
        return None
    first, last = min(samples), max(samples)
    times = sorted(t for t in samples if (first + last) / 2 <= t <= last - 120)
    if len(times) < 10:
        return None
    values = [counters(samples[t]) for t in times]
    steps = values[-1][0] - values[0][0]
    if steps <= 0:
        return None
    streams = sum(v[1] for v in values) / len(values)
    return (times[-1] - times[0]) / steps * 1e3, streams


def check(run: pathlib.Path) -> bool:
    slices = sorted(run.glob("d[0-9]")) or [run]
    scores, good = [], True
    for d in slices:
        why, step_text = [], ""
        verdicts = [v for v in (d / "verdict", run / "verdict") if v.exists()]
        if not verdicts or "smoke PASS" not in verdicts[0].read_text(errors="replace"):
            why.append("smoke did not pass")
        summary = next(iter((d / "2").glob("**/summary.tsv")), None)
        if summary is None:
            print(f"FAIL {d}: no score")
            good = False
            continue
        row = list(csv.DictReader(summary.read_text().splitlines(), delimiter="\t"))[-1]
        score, x = float(row["tokens_per_usd_M"]), float(row["interactivity"])
        errors = float(row["error_pct"])
        scores.append((score, x))
        if errors > 0.5:
            why.append("more than 0.5% errors")
        measured = decode_step(d / "2" / "d_metrics")
        if measured is None:
            why.append("no decode metrics in the second half")
        else:
            step, streams = measured
            step_text = f", step {step:.2f} ms at {streams:.0f} streams"
            if streams <= 336 and step > 15.5 + 0.028 * (streams - 302) + 0.4:
                why.append("decode step too slow for its streams")
        text = f"{d}: {score:,.0f} M tok/$ at x {x:.1f}, errors {errors:.2f}%"
        text += step_text + (f" ({'; '.join(why)})" if why else "")
        print("FAIL" if why else "ok  ", text)
        good &= not why
    if len(scores) == len(slices):
        mean, x = (sum(v) / len(scores) for v in zip(*scores, strict=True))
        if max(s for s, _ in scores) > 1.01 * min(s for s, _ in scores):
            good = False
            print(f"FAIL {run}: the decode slices differ by more than 1%")
        print("PASS" if good else "FAIL", f"{run}: {mean:,.0f} M tok/$ at x {x:.1f}")
    return good


if __name__ == "__main__":
    sys.exit(not all([check(pathlib.Path(run)) for run in sys.argv[1:]]))
