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
"""Steady-state metrics of one W1 or W2 cell (ids_client.py JSON or `vllm bench serve
--save-detailed` JSON).

The rule, for both workloads: completions are ordered by finish time
(start + TTFT; output length 1); with K = max(10, concurrency) the window holds
completions K+1 .. N-K of the N successful ones; new tokens/s = window completions x
8,192 / (finish of completion N-K - finish of completion K); TTFT mean / p50 / p90 over
the same completions (p90 by linear interpolation, numpy's default). Every request
counts 8,192 tokens: the new tokens after a 122,880-token cached prefix (W2) or the
whole fresh prompt (W1). HIT_TOKENS (the server's prefix-cache hit counter delta over
the pass) / (requests x 122,880) is W2's hit share (gate: 1.0000, every request hit its
whole prefix); W1's is HIT_TOKENS / (requests x 8,192) (gate: below 0.01). Gate also:
every request succeeded and the window is not empty. SAMPLES (metrics_sampler.py JSONL)
gives p50 / max of the engine's running and waiting requests and KV usage over the
samples taken inside the steady window (gauge_window=steady; "requests" = first start ..
last finish when there is no window), placed with the ids_client JSON's perf_to_epoch_s;
a JSON without it (vllm bench) uses every sample (gauge_window=all).

usage: steady_cell.py RESULT.json [--workload w2|w1] [--hits HIT_TOKENS] [--samples
                      FILE] [--tag "k=v ..."] [--json OUT.json]
  no --tag: one JSON line; --tag: one "RESULT <tag> c=... gate=..." line (the tag's
  fields come first).
"""

import argparse
import json
import statistics as st

TOKENS = 8192
PREFIX = {"w2": 122880, "w1": 8192}


def p90(xs):
    return st.quantiles(xs, n=10, method="inclusive")[8] if len(xs) > 1 else xs[0]


def steady(d):
    c = int(d["max_concurrency"])
    s, t, err = d["start_times"], d["ttfts"], d["errors"]
    ok = [i for i in range(len(s)) if not err[i] and t[i] is not None]
    order = sorted(ok, key=lambda i: s[i] + t[i])
    n, k = len(order), max(10, c)
    res = {"conc": c, "n": len(s), "ok": n, "failed": len(s) - n, "k": k}
    # client clock: steady window, else first start .. last finish of the successful
    # requests
    span = None
    if n > 2 * k + 1:
        win = order[k : n - k]
        t_a = s[order[k - 1]] + t[order[k - 1]]
        t_b = s[win[-1]] + t[win[-1]]
        tt = [t[i] for i in win]
        res.update(
            window=len(win),
            window_first=k + 1,
            window_last=n - k,
            window_s=round(t_b - t_a, 3),
            new_tok_s=round(len(win) * TOKENS / (t_b - t_a), 1),
            ttft_mean_s=round(st.mean(tt), 4),
            ttft_p50_s=round(st.median(tt), 4),
            ttft_p90_s=round(p90(tt), 4),
        )
        span = ("steady", t_a, t_b)
    elif order:
        span = ("requests", min(s[i] for i in order), max(s[i] + t[i] for i in order))
    res.update(
        whole_duration_s=round(d["duration"], 3),
        whole_ttft_mean_s=round(d["mean_ttft_ms"] / 1e3, 4)
        if d.get("mean_ttft_ms") is not None
        else None,
    )
    return res, span


def gauges(path, lo=None, hi=None):
    """p50 / max of the sampler's gauges, over the samples taken in [lo, hi] (epoch s)
    when given."""
    vals = {"running": [], "waiting": [], "kv": []}
    try:
        with open(path) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except ValueError:  # a line cut by the sampler's SIGTERM
                    continue
                if lo is not None and not (
                    isinstance(r.get("t"), (int, float)) and lo <= r["t"] <= hi
                ):
                    continue
                for key, xs in vals.items():
                    if r.get(key) is not None:
                        xs.append(float(r[key]))
    except FileNotFoundError:
        pass
    out = {"samples": max(len(xs) for xs in vals.values())}
    for key, xs in vals.items():
        out[f"{key}_p50"] = st.median(xs) if xs else None
        out[f"{key}_max"] = max(xs) if xs else None
    return out


def fmt(x, digits=None):
    if x is None:
        return "na"
    if digits is not None:
        return f"{x:.{digits}f}"
    return f"{x:g}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result")
    ap.add_argument("--workload", choices=sorted(PREFIX), default="w2")
    ap.add_argument("--hits", type=int)
    ap.add_argument("--samples")
    ap.add_argument("--tag")
    ap.add_argument("--json")
    a = ap.parse_args()
    with open(a.result) as fh:
        d = json.load(fh)
    st_res, span = steady(d)
    res = {"file": a.result.rsplit("/", 1)[-1], "workload": a.workload, **st_res}
    if a.hits is not None:
        res["hit_tokens"] = a.hits
        res["hit_share"] = round(a.hits / (res["n"] * PREFIX[a.workload]), 4)
    if a.samples:
        # ids_client.py JSONs map the client clock to epoch (the samples' clock): keep
        # the samples of the steady window (or of the requests). Without it (vllm bench
        # JSON) every sample of the pass counts.
        off = d.get("perf_to_epoch_s")
        if off is not None and span is not None:
            res.update(
                gauges(a.samples, span[1] + off, span[2] + off), gauge_window=span[0]
            )
        else:
            res.update(gauges(a.samples), gauge_window="all")
    why = []
    if res["failed"]:
        why.append(f"failed={res['failed']}")
    if "new_tok_s" not in res:
        why.append("no_window")
    if "hit_share" in res:
        if a.workload == "w2" and res["hit_share"] != 1.0:
            why.append("hit_share")
        if a.workload == "w1" and res["hit_share"] >= 0.01:
            why.append("hit_share")
    else:
        why.append("no_hits")
    res["gate"] = "ok" if not why else "FAIL:" + ",".join(why)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f)
    if not a.tag:
        print(json.dumps(res))
        return
    win = f"{res['window_first']}..{res['window_last']}" if "window" in res else "na"
    print(
        f"RESULT {a.tag} c={res['conc']} n={res['n']} ok={res['ok']}/{res['n']}"
        f" steady_new_tok_s={fmt(res.get('new_tok_s'), 1)} "
        f"mean_ttft_s={fmt(res.get('ttft_mean_s'), 4)}"
        f" p50_ttft_s={fmt(res.get('ttft_p50_s'), 4)} "
        f"p90_ttft_s={fmt(res.get('ttft_p90_s'), 4)}"
        f" hit_share={fmt(res.get('hit_share'), 4)}"
        f" running_p50={fmt(res.get('running_p50'))} "
        f"running_max={fmt(res.get('running_max'))}"
        f" waiting_p50={fmt(res.get('waiting_p50'))} "
        f"waiting_max={fmt(res.get('waiting_max'))}"
        f" window={win} kv_p50={fmt(res.get('kv_p50'), 3)} "
        f"kv_max={fmt(res.get('kv_max'), 3)}"
        f" samples={res.get('samples', 0)} "
        f"gauge_window={res.get('gauge_window', 'na')} gate={res['gate']}"
    )


if __name__ == "__main__":
    main()
