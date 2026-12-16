#!/usr/bin/env python3
"""Probe BC phase 1b: drive P -> D KV transfer at rising concurrency through the proxy.

    python3 dcn_load.py --url http://127.0.0.1:8000 --steps-out steps.json

Each request is one of --bases random-token prompts of --base-tokens, pinned to P rank
base % --p-dp so P serves it from its prefix cache, plus --new-tokens fresh random tokens,
max_tokens 1. With the proxy salting D's prefix cache (PROXY_DECODE_CACHE_SALT=1) D pulls
the whole prompt's KV every time: P computes ~1K tokens and ships ~148K tokens of KV.
After one warm request per base, each level runs --step-seconds at its concurrency; the
ramp stops once completions per second grow less than 5%. Step windows (epoch seconds)
go to --steps-out for bc_report.py 1b, which reads the bytes from P's log.
"""
import argparse
import asyncio
import json
import random
import statistics
import time

import httpx


def ids(rng: random.Random, n: int) -> bytes:
    # Plain-text token range: clear of the special and reserved ids at both ends.
    return ",".join(str(rng.randrange(1000, 100000)) for _ in range(n)).encode()


async def post(client: httpx.AsyncClient, url: str, base: tuple[int, bytes],
               rng: random.Random, args: argparse.Namespace) -> float:
    """One request: base prefix pinned to its P rank plus fresh tokens; returns seconds."""
    p_rank, prefix = base
    body = (b'{"model":"deepseek-v41","max_tokens":1,"temperature":0,"prompt":['
            + prefix + b"," + ids(rng, args.new_tokens) + b"]}")
    headers = {"Content-Type": "application/json", "X-data-parallel-rank": str(p_rank)}
    started = time.monotonic()
    r = await client.post(url, content=body, headers=headers)
    r.raise_for_status()
    return time.monotonic() - started


async def level(client: httpx.AsyncClient, url: str, bases: list[tuple[int, bytes]],
                conc: int, args: argparse.Namespace) -> dict:
    """`conc` closed-loop clients for --step-seconds; the window closes at the deadline
    (requests still in flight finish outside it)."""
    start = time.time()
    deadline = time.monotonic() + args.step_seconds
    latencies, errors = [], 0

    async def worker(i: int) -> None:
        nonlocal errors
        rng, k = random.Random(args.seed * 100003 + conc * 1009 + i), i
        while time.monotonic() < deadline:
            try:
                lat = await post(client, url, bases[k % len(bases)], rng, args)
                if time.monotonic() <= deadline:
                    latencies.append(lat)
            except httpx.HTTPError:
                errors += 1
                await asyncio.sleep(1)
            k += conc

    await asyncio.gather(*(worker(i) for i in range(conc)))
    end = start + args.step_seconds
    return {
        "label": f"c{conc}", "start": start, "end": end, "done": len(latencies),
        "errors": errors, "rps": len(latencies) / args.step_seconds,
        "p50_s": statistics.median(latencies) if latencies else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--steps-out", required=True)
    ap.add_argument("--bases", type=int, default=32)
    ap.add_argument("--base-tokens", type=int, default=147456)
    ap.add_argument("--new-tokens", type=int, default=1024)
    ap.add_argument("--p-dp", type=int, default=8)
    ap.add_argument("--levels", default="16,32,64,128")
    ap.add_argument("--step-seconds", type=float, default=120)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    asyncio.run(run(args))


async def run(args: argparse.Namespace) -> None:
    """Warms every base, then ramps concurrency until the rate stops growing."""
    url = args.url + "/v1/completions"
    rng = random.Random(args.seed)
    bases = [(b % args.p_dp, ids(rng, args.base_tokens)) for b in range(args.bases)]
    limits = httpx.Limits(max_connections=1024, max_keepalive_connections=1024)
    async with httpx.AsyncClient(timeout=900, limits=limits) as client:
        t0 = time.monotonic()
        for wave in range(0, len(bases), args.p_dp):  # one prefill per P rank at a time
            await asyncio.gather(*(post(client, url, base, rng, args) for base in bases[wave:wave + args.p_dp]))
        print(f"warm: {len(bases)} bases in {time.monotonic() - t0:.0f} s", flush=True)
        steps, prev = [], 0.0
        for conc in map(int, args.levels.split(",")):
            step = await level(client, url, bases, conc, args)
            steps.append(step)
            print(json.dumps(step), flush=True)
            with open(args.steps_out, "w") as f:
                json.dump(steps, f, indent=1)
            if step["rps"] < 1.05 * prev:
                break
            prev = step["rps"]


if __name__ == "__main__":
    main()
