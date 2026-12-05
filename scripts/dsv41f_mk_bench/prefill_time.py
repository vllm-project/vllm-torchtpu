# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill time of one prompt alone: the time to a one-token completion, with
the prompt's first token drawn at random on every run so nothing is served from
the prefix cache.

    python prefill_time.py --prompts-dir PROMPTS [--url URL] [--repeats 2]
"""

import argparse
import json
import random
import time
import urllib.request
from pathlib import Path


def complete(url, ids):
    body = json.dumps(
        {
            "model": "deepseek-v41",
            "prompt": ids,
            "max_tokens": 1,
            "temperature": 0,
            "ignore_eos": True,
        }
    ).encode()
    req = urllib.request.Request(
        f"{url}/v1/completions", body, {"Content-Type": "application/json"}
    )
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=1800) as r:
        json.load(r)
    return time.perf_counter() - t


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--prompts-dir", type=Path, required=True)
    p.add_argument("--contexts", nargs="+", default=["8k", "128k", "256k"])
    p.add_argument("--repeats", type=int, default=2, help="prompts per context")
    args = p.parse_args()
    rng = random.Random()
    # A short request first, so the first timed one pays no one-time setup.
    complete(args.url, [0, 5, 7, 9] * 16)
    for ctx in args.contexts:
        prompts = json.loads((args.prompts_dir / f"prompts-{ctx}.json").read_text())[
            "prompts"
        ]
        times = []
        for ids in prompts[: args.repeats]:
            ids = [rng.randrange(1000, 100000)] + ids[1:]
            times.append(complete(args.url, ids))
        print(
            f"{ctx}: {len(prompts[0])} tokens, prefill "
            + " / ".join(f"{t:.3f}" for t in times)
            + " s",
            flush=True,
        )


if __name__ == "__main__":
    main()
