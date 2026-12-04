#!/usr/bin/env python3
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
"""Decode-local prefix hit through a DeepSeek-V4 P/D pair, warm against cold.

Sending one prompt twice does not produce a local hit on the decode replica.
A replica that only loaded a request holds, for each windowed cache group,
just the pages of that request's last window, so vLLM finds a hit for a later
request only at a page boundary of the largest group that an earlier request
ended a few tokens past. This probe builds that case from token ids, on one
DP rank, since each rank has its own prefix cache:

  long   = T[:N]        cold, then again: no hit, and the same output
  short  = T[:B + 4]    cold: leaves every group's window at B in the cache
  short  again          local hit at B, three more tokens pulled
  long   again          local hit at B, the rest pulled; must equal the cold run

B is --hit-pages pages of the largest group. The warm requests keep the pages
below B and pull only what follows, so equal token ids and logprobs mean the
kept pages and the pulled ones line up. With --decode-log the probe also
checks that the decode scheduler logged loads that skipped B tokens, so a run
that never hit locally cannot pass.
"""

import argparse
import json
import os
import re
import sys
import time
import urllib.request


def post(url: str, payload: dict, headers: dict, timeout: int) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode())


def complete(args, headers: dict, name: str, token_ids: list[int]) -> dict:
    start = time.time()
    body = post(
        f"{args.proxy}/v1/completions",
        {
            "model": args.model,
            "prompt": token_ids,
            "max_tokens": args.max_tokens,
            "temperature": 0.0,
            "logprobs": 5,
            "return_token_ids": True,
        },
        headers,
        args.timeout,
    )
    choice = body["choices"][0]
    result = {
        "name": name,
        "prompt_tokens": body["usage"]["prompt_tokens"],
        "elapsed_s": round(time.time() - start, 3),
        "text": choice["text"],
        "token_ids": choice["token_ids"],
        "token_logprobs": choice["logprobs"]["token_logprobs"],
    }
    print("PREFIX_HIT_RESULT " + json.dumps(result, ensure_ascii=False), flush=True)
    return result


def same_output(left: dict, right: dict) -> bool:
    return all(
        left[key] == right[key] for key in ("text", "token_ids", "token_logprobs")
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--proxy", required=True, help="P/D proxy base URL.")
    parser.add_argument(
        "--tokenize-url", required=True, help="/tokenize of either engine."
    )
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--page-tokens",
        type=int,
        default=1024,
        help="Page size of the largest cache group; DeepSeek-V4-Flash's is 1024.",
    )
    parser.add_argument(
        "--hit-pages",
        type=int,
        default=2,
        help="Where the local hit lands, in pages of the largest group.",
    )
    parser.add_argument(
        "--long-tokens",
        type=int,
        default=3372,
        help="Length of the long prompt. Any length past hit_pages * page_tokens "
        "+ 4 works; the default leaves a suffix of more than one page that "
        "does not end on a page boundary.",
    )
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--data-parallel-rank", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument(
        "--decode-log",
        help="Decode server log. When given, the probe requires the two warm "
        "loads to appear in it, after the point the log had reached when the "
        "probe started, with the local hit as skip_tokens.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    headers = {"X-data-parallel-rank": str(args.data_parallel_rank)}
    log_start = os.path.getsize(args.decode_log) if args.decode_log else 0
    boundary = args.hit_pages * args.page_tokens
    # Past the boundary by less than any group's smallest window, so every
    # windowed group still holds the pages that end at the boundary.
    short_len = boundary + 4
    if args.long_tokens <= short_len:
        raise SystemExit("--long-tokens must exceed the short prompt")

    salt = f"prefix-hit-{int(time.time() * 1000)}"
    lines = [f"Decode-local prefix hit probe salt={salt}."]
    line = 0
    tokens: list[int] = []
    while len(tokens) < args.long_tokens:
        lines += [
            f"code line {index:04d}: value={(index * 7919 + 1234) % 10000:04d}; "
            f"salt={salt}."
            for index in range(line, line + 100)
        ]
        line += 100
        tokenized = post(
            args.tokenize_url,
            {"model": args.model, "prompt": "\n".join(lines)},
            {},
            args.timeout,
        )
        tokens = [int(token) for token in tokenized["tokens"]]
    long_ids, short_ids = tokens[: args.long_tokens], tokens[:short_len]
    print(
        f"PREFIX_HIT_SETUP boundary={boundary} short={short_len} "
        f"long={args.long_tokens}",
        flush=True,
    )

    long_cold = complete(args, headers, "long_cold", long_ids)
    long_again = complete(args, headers, "long_again_no_hit", long_ids)
    short_cold = complete(args, headers, "short_cold", short_ids)
    short_warm = complete(args, headers, "short_warm_hit", short_ids)
    long_warm = complete(args, headers, "long_warm_hit", long_ids)

    checks = {
        "long_repeat_equals_cold": same_output(long_cold, long_again),
        "short_warm_equals_cold": same_output(short_cold, short_warm),
        "long_warm_equals_cold": same_output(long_cold, long_warm),
    }
    if args.decode_log:
        # Only what this probe's requests logged, not an earlier run's loads.
        with open(args.decode_log, "rb") as log:
            log.seek(log_start)
            text = log.read().decode(errors="replace")
        skipped = [int(n) for n in re.findall(r" skip_tokens=(\d+) ", text)]
        hits = skipped.count(boundary)
        print(f"PREFIX_HIT_DECODE_LOADS total={len(skipped)} at_boundary={hits}")
        checks["decode_logged_both_local_hits"] = hits >= 2
    print("PREFIX_HIT_CHECKS " + json.dumps(checks), flush=True)
    ok = all(checks.values())
    print(f"PREFIX_HIT_OK {int(ok)}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
