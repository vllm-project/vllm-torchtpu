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
"""Check token-only generation and prefix reuse on one local GLM Loop server."""

import argparse
import json
import random
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from pathlib import Path

DEFAULT_READY_TIMEOUT_S = 5400


def wait_ready(
    port: int,
    timeout: int = DEFAULT_READY_TIMEOUT_S,
    *,
    poll_interval: float = 2.0,
) -> float:
    """Poll GET /health until HTTP 200 so cold XLA/MTP compiles are not cut off."""
    if timeout < 1:
        raise ValueError("Expected a positive readiness timeout")
    start = time.perf_counter()
    deadline = start + timeout
    while True:
        conn = HTTPConnection("127.0.0.1", port, timeout=min(10, timeout))
        try:
            conn.request("GET", "/health")
            response = conn.getresponse()
            response.read()
            if response.status == 200:
                return time.perf_counter() - start
        except OSError:
            pass
        finally:
            conn.close()
        if time.perf_counter() >= deadline:
            raise TimeoutError(
                f"Server on port {port} did not become ready within {timeout}s"
            )
        time.sleep(poll_interval)


def _complete(port: int, rank: int, payload: dict, *, timeout: int = 600) -> dict:
    conn = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request(
            "POST",
            "/v1/completions",
            json.dumps(payload, separators=(",", ":")),
            {"Content-Type": "application/json", "X-data-parallel-rank": str(rank)},
        )
        response = conn.getresponse()
        data = response.read()
        if response.status != 200:
            raise RuntimeError(f"DP {rank}: HTTP {response.status}: {data[:512]!r}")
        return json.loads(data)
    finally:
        conn.close()


def _request(
    port: int,
    rank: int,
    prompt: list[int],
    salt: str,
    expected_hit: int,
    count: int,
) -> list[int]:
    result = _complete(
        port,
        rank,
        dict(
            model="glm54",
            prompt=prompt,
            cache_salt=salt,
            temperature=0,
            ignore_eos=True,
            return_token_ids=True,
            max_tokens=count,
        ),
    )
    usage = result["usage"]
    tokens = result["choices"][0]["token_ids"]
    if not (
        usage["prompt_tokens"] == len(prompt)
        and usage["completion_tokens"] == count
        and usage["prompt_tokens_details"]["cached_tokens"] == expected_hit
        and isinstance(tokens, list)
        and len(tokens) == count
        and all(type(token) is int and token >= 0 for token in tokens)
    ):
        raise ValueError(
            f"DP {rank}: expected prompt={len(prompt)}, cached={expected_hit}, "
            f"output={count}; got {usage}, token_ids={tokens}"
        )
    return tokens


def probe(port: int, rank: int, seed: int, length: int = 4225, count: int = 16) -> dict:
    """Compare a cold request with a separately primed extend on the same DP."""
    rng = random.Random(seed)
    prefix = 4096
    prompt = [rng.randrange(32, 32000) for _ in range(length)]
    cold = _request(port, rank, prompt, uuid.uuid4().hex, 0, count)
    result = dict(rank=rank, seed=seed, prompt_tokens=length, token_ids=cold)
    salt = uuid.uuid4().hex
    # MTP hashes include lookahead tokens. Share a short tail beyond the
    # block boundary, then diverge before another whole block can match.
    split = prefix + 16
    if length <= split:
        return result
    _request(port, rank, prompt[:split] + [prompt[split] + 1], salt, 0, 1)
    warm = _request(port, rank, prompt, salt, prefix, count)
    if cold != warm:
        raise ValueError(f"DP {rank}, seed {seed}: cold={cold}, extend={warm}")
    return dict(result, cached_tokens=prefix)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--wait-ready",
        nargs="?",
        const=DEFAULT_READY_TIMEOUT_S,
        type=int,
        metavar="SECONDS",
        help=f"Wait for /health before probing (default {DEFAULT_READY_TIMEOUT_S}s)",
    )
    parser.add_argument(
        "--boundaries", action="store_true", help="Check window and page boundaries"
    )
    parser.add_argument(
        "--decode-batch", action="store_true", help="Also send 8 requests per DP on DP4"
    )
    args = parser.parse_args()
    if args.wait_ready is not None and args.wait_ready < 1:
        parser.error("--wait-ready must be positive")
    report: dict[str, object] = {}
    if args.wait_ready is not None:
        report["ready_wait_s"] = wait_ready(args.port, args.wait_ready)
    report["probe"] = probe(args.port, 0, 0)
    if args.boundaries:
        lengths = (127, 128, 129, 1023, 1024, 1025, 2047, 2048, 2049, 4223, 4224, 4225)
        report["boundaries"] = [
            probe(args.port, 0, seed, length, 8)
            for seed, length in enumerate(lengths, start=11)
        ]
    if args.decode_batch:

        def decode(index: int) -> list[int]:
            rng = random.Random(index + 1)
            prompt = [rng.randrange(32, 32000) for _ in range(2049)]
            return _request(args.port, index % 4, prompt, uuid.uuid4().hex, 0, 64)

        with ThreadPoolExecutor(max_workers=32) as pool:
            report["decode"] = list(pool.map(decode, range(32)))
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
