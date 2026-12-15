#!/usr/bin/env python3
"""Aggregate P -> D KV bytes per second, from the prefill log alone.

    python3 dcn_rate.py <prefill_log> [--window 10] [--steps steps.json]

A transfer counts in the second its producer logged `raiden_stage3_sender_complete`,
with the bytes its registration declared (`declared_bytes`, summed over KV pools).
When D holds part of the prompt it pulls less than that, so this is the host's egress
only when D misses (the DCN probe salts D's prefix cache). transfer_stats.py gives
the per-pull rate instead. --steps takes [{"label", "start", "end"}] in epoch
seconds and prints each step's mean rate; the log's clock is UTC, second resolution.
"""
import argparse
import collections
import datetime
import json
import re

TS = re.compile(r"(\d\d-\d\d \d\d:\d\d:\d\d)")


def epoch(line, year):
    m = TS.search(line)
    if m is None:
        return None
    t = datetime.datetime.strptime(f"{year}-{m.group(1)}", "%Y-%m-%d %H:%M:%S")
    return t.replace(tzinfo=datetime.timezone.utc).timestamp()


def completions(path, year):
    """(epoch second, bytes) per completed send."""
    declared, done = {}, []
    for line in open(path, errors="replace"):
        if "declared_bytes" not in line and "raiden_stage3_sender_complete" not in line:
            continue
        try:
            event = json.loads(line[line.index("{"):])
        except (ValueError, json.JSONDecodeError):
            continue
        if "declared_bytes" in event and event.get("uuid") is not None:
            declared[event["uuid"]] = sum(event["declared_bytes"].values())
        elif event.get("event") == "raiden_stage3_sender_complete":
            t = epoch(line, year)
            if t is not None:
                done.append((t, event.get("uuid")))
    return [(t, declared[u]) for t, u in done if u in declared]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefill_log")
    ap.add_argument("--window", type=float, default=10)
    ap.add_argument("--steps", help="JSON list of {label, start, end} (epoch seconds)")
    ap.add_argument("--year", type=int, default=datetime.datetime.now(datetime.timezone.utc).year)
    args = ap.parse_args()
    sends = completions(args.prefill_log, args.year)
    if args.steps:
        for step in json.load(open(args.steps)):
            total = sum(b for t, b in sends if step["start"] <= t < step["end"])
            n = sum(1 for t, _ in sends if step["start"] <= t < step["end"])
            secs = step["end"] - step["start"]
            print(f"{step['label']:>12} sends={n:6d} GB={total / 1e9:8.1f} GBps={total / 1e9 / secs:6.2f}")
        return
    windows = collections.Counter()
    for t, b in sends:
        windows[int(t // args.window)] += b
    for w in sorted(windows):
        stamp = datetime.datetime.fromtimestamp(w * args.window, datetime.timezone.utc)
        print(f"{stamp:%H:%M:%S} GBps={windows[w] / 1e9 / args.window:6.2f}")


if __name__ == "__main__":
    main()
