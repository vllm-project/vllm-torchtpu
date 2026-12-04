#!/usr/bin/env python3
"""Prefix-cache probe for the DSv4.1 decode engine, sized to its hit granularity.

DSv4.1-Flash runs the hybrid KV cache manager with groups of block sizes
(128, 128, 128, 1024, 64) (engine log: "kv cache group sizes"), so prefix-cache
hits land on lcm = 1024-token boundaries ("kv lcm block sizes 1024"; vLLM
HybridKVCacheCoordinator, no Mamba group so no fine-grained hash hits). The
scheduler also never caches a prompt's last token (max hit = prompt_len - 1),
and DSpark does not use the EAGLE trailing-block drop. A prompt of N tokens can
therefore reuse at most round_down(N - 1, 1024) tokens: a 1,000-token prompt
always reports cached_tokens 0, which is what mh8_l1/cache_probe.txt saw.

This probe sends prompts on both sides of the boundary and checks
usage.prompt_tokens_details.cached_tokens against expected_cached_tokens().
Run in the head pod while the engine is up (server needs
--enable-prompt-tokens-details):

    python3 prefix_cache_probe.py [--url http://127.0.0.1:9400] [--rank 0]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request

HIT_UNIT = 1024  # lcm of the DSv4.1 KV cache group block sizes


def round_down(x: int, unit: int) -> int:
    return (max(0, x) // unit) * unit


def expected_cached_tokens(prompt_len: int, shared_prefix_len: int, hit_unit: int = HIT_UNIT) -> int:
    """Tokens a warm repeat can reuse: bounded by the cached request's shared
    prefix and by prompt_len - 1, rounded down to the hit unit."""
    return round_down(min(prompt_len - 1, shared_prefix_len), hit_unit)


def common_prefix_len(a: list[int], b: list[int]) -> int:
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def plan(lengths: list[int]) -> list[tuple[str, int, str, str]]:
    """(name, prompt_len, salt, expectation) per request, in send order.

    expectation: "cold" (first sight of this salt+len), "repeat" (identical
    prompt already served), "shared" (other salt, shares header+body)."""
    out = []
    for n in lengths:
        out += [(f"A{n} first", n, f"pA{n}", "cold"), (f"A{n} again", n, f"pA{n}", "repeat"),
                (f"B{n} other salt", n, f"pB{n}", "shared")]
    return out


def _post(url: str, ids: list[int], rank: int, model: str) -> dict:
    body = json.dumps({"model": model, "prompt": ids, "max_tokens": 4, "min_tokens": 4,
                       "ignore_eos": True, "temperature": 0.0}).encode()
    req = urllib.request.Request(f"{url}/v1/completions", data=body, headers={
        "Content-Type": "application/json", "X-data-parallel-rank": str(rank)})
    return json.loads(urllib.request.urlopen(req, timeout=600).read())["usage"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:9400")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--tokenizer", default="/dev/shm/DeepSeek-V4.1-Flash/tokenizer.json")
    ap.add_argument("--lengths", default="1000,1100,2100,3100")
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pd"))
    import pd_gates as G  # noqa: E402
    from tokenizers import Tokenizer  # noqa: E402

    tok = Tokenizer.from_file(a.tokenizer)
    lengths = [int(x) for x in a.lengths.split(",")]
    first: dict[int, list[int]] = {}
    bad = 0
    for name, n, salt, kind in plan(lengths):
        ids = G.build_prompt_ids(tok, n, salt=salt, treatise=True)
        if kind == "cold":
            first[n] = ids
            want = None  # may hit a prefix an earlier request already cached
        elif kind == "repeat":
            want = expected_cached_tokens(len(ids), len(ids))
        else:
            want = expected_cached_tokens(len(ids), common_prefix_len(ids, first[n]))
        t = time.time()
        u = _post(a.url, ids, a.rank, G.MODEL)
        got = ((u.get("prompt_tokens_details") or {}).get("cached_tokens"))
        ok = want is None or got == want
        bad += not ok
        print(f"[PROBE] {name:18s} len={len(ids):5d} cached={got} expected={want} "
              f"{'OK' if ok else 'MISMATCH'} ({time.time() - t:.2f}s)", flush=True)
    print(f"[PROBE] {'PASS' if bad == 0 else f'FAIL ({bad} mismatches)'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
