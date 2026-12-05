# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode step time of a running server, by context length and batch size.

For each (context, B): one warmup wave, then one measured wave of the same B
prompts, so the measured wave hits the prefix cache and every request starts
decoding in the same step. Each wave is queued while the engine is paused
(/pause) and released (/resume) once the server has logged every request.
Every streamed chunk is timestamped on arrival.

Step time is the median interval between consecutive token-carrying chunks of
a request, over the window in which all B requests are decoding.

The server must run with --enable-log-requests (its log is read for request
admission) and VLLM_SERVER_DEV_MODE=1 (export it before serve.sh).

    python decode_step.py --server-log server.log --prompts-dir PROMPTS \\
        --contexts 8k 128k 256k --batches 1 2 4 8 16 --dp 1 --out-dir OUT
"""

import argparse
import asyncio
import json
import re
import statistics
import time
import uuid
from pathlib import Path

import aiohttp

ADDED = re.compile(r"Added request (\S+)-[0-9a-f]{8}\.")


async def wait_admitted(log_path, offset, rids, tasks, timeout):
    pending = {f"cmpl-{rid}-0" for rid in rids}
    deadline = time.monotonic() + timeout
    with open(log_path, errors="replace") as f:
        f.seek(offset)
        buf = ""
        while pending:
            for t in tasks:
                if t.done():
                    t.result()
                    raise RuntimeError("request finished while the engine was paused")
            buf += f.read()
            *lines, buf = buf.split("\n")
            for line in lines:
                if m := ADDED.search(line):
                    pending.discard(m[1])
            if pending and time.monotonic() > deadline:
                raise TimeoutError(
                    f"{len(pending)} of {len(rids)} requests not admitted"
                )
            await asyncio.sleep(0.05)


async def stream(session, url, prompt, max_tokens, rid, rank):
    """Returns (arrival_ns, cumulative completion tokens) per chunk."""
    payload = {
        "model": "deepseek-v41",
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "request_id": rid,
        "stream": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
    }
    chunks = []
    async with session.post(
        f"{url}/v1/completions",
        json=payload,
        headers={"X-data-parallel-rank": str(rank)},
    ) as r:
        if r.status != 200:
            raise RuntimeError(f"{rid}: HTTP {r.status} {await r.text()}")
        async for raw in r.content:
            t = time.perf_counter_ns()
            line = raw.strip()
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            tokens = (json.loads(line[5:]).get("usage") or {}).get("completion_tokens")
            if tokens is not None:
                chunks.append((t, tokens))
    return chunks


async def control(session, url):
    async with session.post(url, json={}) as r:
        if r.status != 200:
            raise RuntimeError(
                f"{url}: HTTP {r.status} (serve with VLLM_SERVER_DEV_MODE=1)"
            )


async def wave(args, session, prompts):
    tag = uuid.uuid4().hex[:12]
    rids = [f"step-{tag}-{i}" for i in range(len(prompts))]
    await control(session, f"{args.url}/pause?mode=keep&clear_cache=false")
    offset = Path(args.server_log).stat().st_size
    tasks = [
        asyncio.create_task(
            stream(session, args.url, p, args.max_tokens, rid, i % args.dp)
        )
        for i, (p, rid) in enumerate(zip(prompts, rids))
    ]
    try:
        await wait_admitted(
            args.server_log, offset, rids, tasks, args.admission_timeout
        )
    finally:
        await control(session, f"{args.url}/resume")
    return await asyncio.gather(*tasks)


def step_stats(requests, skip_head=2, skip_tail=1):
    """Median and p90 step time (ms) and mean tokens per step in the window
    where all requests are decoding."""
    per = []
    for chunks in requests:
        steps, prev = [], 0
        for t, n in chunks:
            if n > prev:
                steps.append((t, n - prev))
                prev = n
        per.append(steps)
    lo = max(s[skip_head][0] for s in per)
    hi = min(s[-1 - skip_tail][0] for s in per)
    intervals, tokens = [], []
    for steps in per:
        for (ta, _), (tb, n) in zip(steps, steps[1:]):
            if ta >= lo and tb <= hi:
                intervals.append((tb - ta) / 1e6)
                tokens.append(n)
    if not intervals:
        raise RuntimeError("no window in which all requests decode")
    return {
        "step_median_ms": statistics.median(intervals),
        "step_p90_ms": statistics.quantiles(intervals, n=10, method="inclusive")[8],
        "tokens_per_step": statistics.fmean(tokens),
        "intervals": len(intervals),
    }


async def run(args):
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    timeout = aiohttp.ClientTimeout(total=None, sock_read=1800)
    async with aiohttp.ClientSession(
        timeout=timeout, connector=aiohttp.TCPConnector(limit=0)
    ) as session:
        for ctx in args.contexts:
            prompts = json.loads(
                (args.prompts_dir / f"prompts-{ctx}.json").read_text()
            )["prompts"]
            for b in args.batches:
                await wave(args, session, prompts[:b])
                stats = step_stats(await wave(args, session, prompts[:b]))
                row = {"context": ctx, "batch": b, **stats}
                (args.out_dir / f"{ctx}-B{b}.json").write_text(
                    json.dumps(row, indent=1)
                )
                print(json.dumps(row), flush=True)
                rows.append(row)
    print("\n| context | batch | step median ms | step p90 ms | tokens/step |")
    print("|---|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['context']} | {r['batch']} | {r['step_median_ms']:.2f} | "
            f"{r['step_p90_ms']:.2f} | {r['tokens_per_step']:.2f} |"
        )


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--server-log", required=True)
    p.add_argument("--prompts-dir", type=Path, required=True)
    p.add_argument("--contexts", nargs="+", default=["8k", "128k", "256k"])
    p.add_argument(
        "--batches", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6, 7, 8, 16]
    )
    p.add_argument(
        "--dp",
        type=int,
        default=1,
        help="data-parallel ranks; request i goes to rank i %% dp",
    )
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--admission-timeout", type=float, default=600)
    p.add_argument("--out-dir", type=Path, required=True)
    asyncio.run(run(p.parse_args()))


if __name__ == "__main__":
    main()
