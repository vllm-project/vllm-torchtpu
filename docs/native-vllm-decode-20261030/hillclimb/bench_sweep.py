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
"""Fixed-length P/D streaming client for any engine layout.

Fixed-length token-id prompts, paced arrivals and steady-window statistics
for the layouts of layout.sh: requests are spread evenly over the engines,
each engine is addressed through its host's API server (and
X-data-parallel-rank for hosts that run several engines).

  LAYOUT=tp32dcp8 GLOBAL_SEQS=96 python bench_sweep.py --stage tp32dcp8-s96-k3 \
      --input 131072 --output 1024 --arrival-interval 0.25

Reads NATIVE_HOST_IPS (the hosts in rank order), NATIVE_BENCH_DATASET (the
prompts of ../make_prompts.py), NATIVE_BENCH_OUTPUT_DIR, NATIVE_HTTP_PORT (the
API servers' port, default 8000) and the BENCH_* variables below.
Also records the spec-decode and step counters from /metrics before and after the
run, so the MTP acceptance per draft position can be derived.
"""

import argparse
import asyncio
import hashlib
import json
import os
import statistics
import time
import uuid
from pathlib import Path

import aiohttp

ROOT = Path(os.environ.get("NATIVE_BENCH_OUTPUT_DIR", "./benchmark-results"))
ROOT.mkdir(parents=True, exist_ok=True)
HOSTS = os.environ["NATIVE_HOST_IPS"].split(",")
PORT = os.environ.get("NATIVE_HTTP_PORT", "8000")
LAYOUT = os.environ.get("LAYOUT", "dp8tp4")
GLOBAL_SEQS = int(os.environ.get("GLOBAL_SEQS", "96"))

# Sampling sent with every request: greedy unless BENCH_TEMPERATURE is set.
SAMPLING = {"temperature": float(os.environ.get("BENCH_TEMPERATURE", "0") or 0)}
if os.environ.get("BENCH_TOP_P"):
    SAMPLING["top_p"] = float(os.environ["BENCH_TOP_P"])
if os.environ.get("BENCH_TOP_K"):
    SAMPLING["top_k"] = int(os.environ["BENCH_TOP_K"])

# BENCH_SAVE_IDS=1 keeps every request's token ids (request-*.json) and adds their
# digest to the summary (greedy identity checks).
SAVE_IDS = os.environ.get("BENCH_SAVE_IDS") == "1"

# BENCH_MIN_TOKENS=0 leaves min_tokens out of the requests (ignore_eos alone keeps
# every output at --output).
MIN_TOKENS = os.environ.get("BENCH_MIN_TOKENS", "1") != "0"

# BENCH_PROMPTS_NPZ=<file.npz> (arrays prefix [G, P], unique [N, U], suffix [S]):
# request k of engine e gets prefix[e % G] + unique[k % N][: input - P - S] + suffix,
# so the requests of one engine share a long prefix (prefix caching) and differ in
# their tails. Unset: the NATIVE_BENCH_DATASET prompts.
PROMPTS_NPZ = os.environ.get("BENCH_PROMPTS_NPZ", "")
# BENCH_WARM=1: before the timed pass, send every request's prompt once with
# max_tokens=1 (per engine: the first request alone, then the rest), so the timed
# pass starts from prefix-cache hits; the counters and the steady window cover the
# timed pass only. Hits are whole KV blocks: an input of k x block + 1 tokens leaves
# one token to recompute.
WARM = os.environ.get("BENCH_WARM") == "1"
# BENCH_INPUT / BENCH_ARRIVAL replace --input / --arrival-interval; BENCH_OUTPUT
# replaces --output on timed runs (stages not ending in -greedy), so a greedy check
# keeps its own length.

# engine -> (host index, local data-parallel rank or None)
ENGINE_MAP = {
    "dp8tp4": [(i // 2, i % 2) for i in range(8)],
    "dp16tp4": [(i // 2, i % 2) for i in range(16)],
    "dp32tp4": [(i // 2, i % 2) for i in range(32)],
    "dp4tp8dcp2": [(i, 0) for i in range(4)],
    "dp4tp8": [(i, 0) for i in range(4)],
    "tp32dcp8": [(0, None)],
    "tp32dcp4": [(0, None)],
    "dp2tp16dcp4": [
        (0, None),
        (0, None),
    ],  # one API server on host 0 fronts both engines
    "tp8": [(0, None)],
    "tp8xdcp2": [(0, None)],
    "dp2xtp4": [(0, 0), (0, 1)],
}
METRIC_KEYS = [
    "spec_decode",
    "prefix_cache",
    "request_success",
    "num_preemptions",
    "num_requests_running",
    "iteration",
    "generation_tokens",
]


def percentile(v, q):
    v = sorted(v)
    return v[int((len(v) - 1) * q)] if v else None


async def run(a):
    dataset = json.loads(Path(os.environ["NATIVE_BENCH_DATASET"]).read_text())
    engines = ENGINE_MAP[LAYOUT]
    per_engine = GLOBAL_SEQS // len(engines)
    assert per_engine * len(engines) == GLOBAL_SEQS, (GLOBAL_SEQS, len(engines))
    assignments = [(e, s) for e in range(len(engines)) for s in range(per_engine)]
    run_id = f"{LAYOUT}-" + uuid.uuid4().hex[:12]
    root = ROOT / "benchmarks" / run_id
    root.mkdir(parents=True)
    (root / "parameters.json").write_text(
        json.dumps({**vars(a), "layout": LAYOUT, "global_seqs": GLOBAL_SEQS}, indent=2)
    )
    timeout = aiohttp.ClientTimeout(total=7200, sock_read=7200)
    api_hosts = sorted({HOSTS[h] for h, _ in engines})
    async with aiohttp.ClientSession(
        read_bufsize=16 << 20,
        timeout=timeout,
        # No connection cap: every request of the arm must be in flight at once.
        connector=aiohttp.TCPConnector(limit=0),
    ) as client:

        async def metrics():
            out = {}
            for host in api_hosts:
                try:
                    async with client.get(f"http://{host}:{PORT}/metrics") as response:
                        response.raise_for_status()
                        text = await response.text()
                except Exception as e:  # metrics are best effort
                    out[host] = {"error": repr(e)}
                    continue
                rows = {}
                for line in text.splitlines():
                    if line.startswith("#") or not any(k in line for k in METRIC_KEYS):
                        continue
                    try:
                        name, value = line.rsplit(" ", 1)
                        rows[name] = float(value)
                    except ValueError:
                        continue
                out[host] = rows
            return out

        npz = None
        if PROMPTS_NPZ:
            import numpy as np

            z = np.load(PROMPTS_NPZ)
            npz = (z["prefix"], z["unique"], z["suffix"].tolist())

        def prompt_for(engine, slot):
            k = engine * per_engine + slot
            if npz is not None:
                prefix, unique, suffix = npz
                tail = a.input - prefix.shape[1] - len(suffix)
                assert 0 <= tail <= unique.shape[1], (tail, prefix.shape, unique.shape)
                prompt = (
                    prefix[engine % len(prefix)].tolist()
                    + unique[k % len(unique)][:tail].tolist()
                    + suffix
                )
                assert len(prompt) == a.input, (len(prompt), a.input)
                return prompt
            # 128 prompts x 262144 tokens: index by (engine, slot); beyond 128 take the
            # second half of a prompt so every request still has distinct content.
            # Beyond 256, later rounds take evenly spaced windows inside the prompt.
            item = dataset[k % len(dataset)]
            suffix = item["suffix_ids"]
            body_len = a.input - len(suffix)
            offset = (k // len(dataset)) * body_len
            rounds = -(-GLOBAL_SEQS // len(dataset))
            if rounds > 2:
                span = len(item["token_ids"]) - body_len
                offset = (k // len(dataset)) * (span // (rounds - 1))
            prompt = item["token_ids"][offset : offset + body_len] + suffix
            assert len(prompt) == a.input, (len(prompt), a.input)
            return prompt

        def headers_for(engine, tag):
            host_idx, local_rank = engines[engine]
            h = {"X-Request-Id": tag}
            if local_rank is not None:
                h["X-data-parallel-rank"] = str(local_rank)
            return HOSTS[host_idx], h

        warm_seconds = None
        if WARM:
            # Warm requests use their own session whose connections close after each
            # request: pooled connections left idle by the warm pass outlive the
            # server's keep-alive timeout, and timed requests that reuse them fail
            # with "Server disconnected" (7 of 416 greedy requests in one run).
            warm_client = aiohttp.ClientSession(
                timeout=timeout,
                connector=aiohttp.TCPConnector(limit=0, force_close=True),
            )

            async def warm_one(i, engine, slot):
                host, headers = headers_for(engine, f"{run_id}-warm-{i}")
                payload = {
                    "model": "qwen38-native-dummy",
                    "prompt": prompt_for(engine, slot),
                    "max_tokens": 1,
                    "temperature": 0,
                    "ignore_eos": True,
                }
                async with warm_client.post(
                    f"http://{host}:{PORT}/v1/completions",
                    json=payload,
                    headers=headers,
                ) as response:
                    body = await response.text()
                    if response.status != 200:
                        raise RuntimeError(
                            f"warm request {i} (engine {engine}): "
                            f"HTTP {response.status}: {body[:1500]}"
                        )
                    finish = (json.loads(body).get("choices") or [{}])[0].get(
                        "finish_reason"
                    )
                    if finish not in ("length", "stop"):
                        raise RuntimeError(
                            f"warm request {i} (engine {engine}) finished with "
                            f"{finish!r}: {body[:500]}"
                        )

            async def warm_engine(engine):
                # The first request computes the engine's shared prefix; the rest then
                # hit it in the prefix cache instead of each recomputing it
                # concurrently.
                own = [(i, s) for i, (e, s) in enumerate(assignments) if e == engine]
                await warm_one(own[0][0], engine, own[0][1])
                print(
                    f"WARM engine {engine} prefix done at "
                    f"{time.perf_counter() - w0:.1f} s",
                    flush=True,
                )
                await asyncio.gather(*(warm_one(i, engine, s) for i, s in own[1:]))
                print(
                    f"WARM engine {engine} all {len(own)} done at "
                    f"{time.perf_counter() - w0:.1f} s",
                    flush=True,
                )

            w0 = time.perf_counter()
            try:
                await asyncio.gather(*(warm_engine(e) for e in range(len(engines))))
            finally:
                await warm_client.close()
            warm_seconds = time.perf_counter() - w0
            print(
                f"WARM {len(assignments)} prompts in {warm_seconds:.1f} s", flush=True
            )

        before = await metrics()
        ready = asyncio.Event()
        all_events = [[] for _ in assignments]

        async def one(i, engine, slot):
            host_idx, local_rank = engines[engine]
            prompt = prompt_for(engine, slot)
            await ready.wait()
            await asyncio.sleep((i % (2 * per_engine)) * a.arrival_interval)
            start = time.perf_counter()
            row = {
                "index": i,
                "engine": engine,
                "host": host_idx,
                "local_dp": local_rank,
                "slot": slot,
                "start": start,
                "wall_start": time.time(),
            }
            events = all_events[i]
            payload = {
                "model": "qwen38-native-dummy",
                "prompt": prompt,
                "max_tokens": a.output,
                **({"min_tokens": a.output} if MIN_TOKENS else {}),
                "ignore_eos": True,
                **SAMPLING,
                "stream": True,
                "stream_options": {"include_usage": True},
                "return_token_ids": True,
            }
            headers = {"X-Request-Id": f"{run_id}-{i}"}
            if local_rank is not None:
                headers["X-data-parallel-rank"] = str(local_rank)
            try:
                async with client.post(
                    f"http://{HOSTS[host_idx]}:{PORT}/v1/completions",
                    json=payload,
                    headers=headers,
                ) as response:
                    if response.status != 200:
                        raise RuntimeError(
                            f"HTTP {response.status}: " + (await response.text())[:1500]
                        )
                    async for raw in response.content:
                        line = raw.decode().strip()
                        if not line.startswith("data:"):
                            continue
                        value = line[5:].strip()
                        if value == "[DONE]":
                            break
                        d = json.loads(value)
                        if "error" in d:
                            raise RuntimeError(str(d["error"]))
                        if d.get("usage"):
                            row["usage"] = d["usage"]
                        for c in d.get("choices", []):
                            ids = c.get("token_ids") or []
                            if c.get("finish_reason") in ["error", "abort"]:
                                raise RuntimeError(str(c))
                            if ids:
                                events.append(
                                    {"time": time.perf_counter(), "tokens": len(ids)}
                                )
                                if SAVE_IDS:
                                    row.setdefault("ids", []).extend(ids)
                            if c.get("finish_reason"):
                                row["finish_reason"] = c["finish_reason"]
            except Exception as e:
                row["error"] = repr(e)
            row["end"] = time.perf_counter()
            row["tokens"] = sum(e["tokens"] for e in events)
            if events:
                row["first"] = events[0]["time"]
                row["last"] = events[-1]["time"]
                row["ttft_s"] = row["first"] - start
                if row["tokens"] > events[0]["tokens"]:
                    row["tpot_ms"] = (
                        (row["last"] - row["first"])
                        * 1000
                        / (row["tokens"] - events[0]["tokens"])
                    )
            (root / f"request-{i}.json").write_text(
                json.dumps({"summary": row, "events": events})
            )
            print(
                json.dumps(
                    {
                        "completed": i,
                        **{k: v for k, v in row.items() if k not in ("usage", "ids")},
                    }
                ),
                flush=True,
            )
            return row

        tasks = [
            asyncio.create_task(one(i, *pair)) for i, pair in enumerate(assignments)
        ]
        started = time.perf_counter()
        ready.set()
        rows = await asyncio.gather(*tasks)
        await asyncio.sleep(2)
        after = await metrics()
    result = {
        "run_id": run_id,
        "layout": LAYOUT,
        "global_seqs": GLOBAL_SEQS,
        "engines": len(engines),
        "parameters": vars(a),
        "sampling": SAMPLING,
        "requests": rows,
        "metrics_before": before,
        "metrics_after": after,
        "elapsed_seconds": time.perf_counter() - started,
        "wall_end": time.time(),
        "all_exact_output": all(
            r["tokens"] == a.output and "error" not in r for r in rows
        ),
    }
    if SAVE_IDS:
        ids = json.dumps([r.get("ids", []) for r in rows]).encode()
        result["ids_sha256"] = hashlib.sha256(ids).hexdigest()[:16]
        result["requests"] = [
            {k: v for k, v in r.items() if k != "ids"} for r in result["requests"]
        ]
    tpots = [r["tpot_ms"] for r in rows if "tpot_ms" in r]
    result["full_request_mean_tpot_ms"] = statistics.mean(tpots) if tpots else None
    ttfts = [r["ttft_s"] for r in rows if "ttft_s" in r]
    result["ttft_s"] = (
        {"min": min(ttfts), "max": max(ttfts), "mean": statistics.mean(ttfts)}
        if ttfts
        else None
    )
    cached = [
        r.get("usage", {}).get("prompt_tokens_details", {}).get("cached_tokens")
        for r in rows
    ]
    result["cached_tokens_hist"] = {str(c): cached.count(c) for c in set(cached)}
    result["warm_seconds"] = warm_seconds
    result["prompts_npz"] = PROMPTS_NPZ or None
    if all("first" in r for r in rows):
        lo = max(r["first"] for r in rows) + 2
        hi = min(r["last"] for r in rows) - 2
        if hi > lo:
            counts = [
                sum(e["tokens"] for e in events if lo < e["time"] <= hi)
                for events in all_events
            ]
            total = sum(counts)
            tp = [1000 * (hi - lo) / n for n in counts if n]
            result["steady"] = {
                "seconds": hi - lo,
                "tokens": total,
                "tokens_per_second": total / (hi - lo),
                "amortized_tpot_ms": len(rows) * 1000 * (hi - lo) / total,
                "mean_request_tpot_ms": statistics.mean(tp),
                "p95_request_tpot_ms": percentile(tp, 0.95),
                "all_requests_progressed": all(counts),
                "min_request_tokens": min(counts),
                "max_request_tokens": max(counts),
            }
    # spec-decode acceptance from the counters, when the server exposes them
    accept = {}
    for host, rows_after in after.items():
        if not isinstance(rows_after, dict) or "error" in rows_after:
            continue
        for name, v in rows_after.items():
            if "spec_decode" in name:
                accept[f"{host} {name}"] = v - before.get(host, {}).get(name, 0.0)
    result["spec_decode_counter_deltas"] = accept
    (root / "summary.json").write_text(json.dumps(result, indent=2))
    (ROOT / (a.stage + ".summary.json")).write_text(json.dumps(result, indent=2))
    print(
        "SUMMARY",
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in ["requests", "metrics_before", "metrics_after"]
            }
        ),
        flush=True,
    )
    assert result["all_exact_output"], "Invalid output count or request error"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True)
    p.add_argument("--input", type=int, default=131072)
    p.add_argument("--output", type=int, default=1024)
    p.add_argument("--arrival-interval", type=float, default=0.25)
    args = p.parse_args()
    args.input = int(os.environ.get("BENCH_INPUT") or args.input)
    args.arrival_interval = float(
        os.environ.get("BENCH_ARRIVAL") or args.arrival_interval
    )
    if not args.stage.endswith("-greedy"):
        args.output = int(os.environ.get("BENCH_OUTPUT") or args.output)
    asyncio.run(run(args))
