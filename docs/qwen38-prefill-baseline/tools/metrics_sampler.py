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
"""Samples the vLLM server's /metrics gauges every INTERVAL seconds until SIGTERM.

One JSON line per sample: {"t": epoch s, "running": vllm:num_requests_running,
"waiting": vllm:num_requests_waiting, "kv": vllm:kv_cache_usage_perc (fraction;
vllm:gpu_cache_usage_perc on older vLLM)}. Names match with or without a _total suffix;
running and waiting sum over label sets (engines), KV takes the largest; a missing gauge
is null and a failed scrape writes no line. steady_cell.py --samples summarizes the
file.

usage: metrics_sampler.py METRICS_URL OUT.jsonl [INTERVAL_S]
"""

import contextlib
import json
import re
import signal
import sys
import time
import urllib.request

NAMES = {
    "running": ("vllm:num_requests_running",),
    "waiting": ("vllm:num_requests_waiting",),
    "kv": ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"),
}
LINE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(\{[^}]*\})?\s+(\S+)")


def scrape(url):
    text = urllib.request.urlopen(url, timeout=5).read().decode("utf-8", "replace")
    vals = {key: [] for key in NAMES}
    for line in text.splitlines():
        m = LINE.match(line)
        if not m:
            continue
        name = m.group(1)
        if name.endswith("_total"):
            name = name[: -len("_total")]
        for key, names in NAMES.items():
            if name in names:
                with contextlib.suppress(ValueError):
                    vals[key].append(float(m.group(3)))
    return {
        "running": sum(vals["running"]) if vals["running"] else None,
        "waiting": sum(vals["waiting"]) if vals["waiting"] else None,
        "kv": max(vals["kv"]) if vals["kv"] else None,
    }


def main():
    url, out = sys.argv[1], sys.argv[2]
    interval = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    with open(out, "a", buffering=1) as f:
        while True:
            t0 = time.time()
            # a failed scrape is a missing sample
            with contextlib.suppress(Exception):
                f.write(json.dumps({"t": round(t0, 3), **scrape(url)}) + "\n")
            time.sleep(max(0.0, interval - (time.time() - t0)))


if __name__ == "__main__":
    main()
