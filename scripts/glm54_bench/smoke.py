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
import statistics
import time
import uuid
from array import array
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from http.client import HTTPConnection
from pathlib import Path

# Physical chip count and workload map to (DP size, supported client counts).
DEFAULT_READY_TIMEOUT_S = 5400
_LONG_CONTEXT = {
    (4, "prefill"): (2, (16, 8)),
    (4, "decode"): (4, (32,)),
    (8, "prefill"): (4, (16, 32)),
    (16, "decode"): (16, (128,)),
}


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
            json.dumps(payload, default=list, separators=(",", ":")),
            {"Content-Type": "application/json", "X-data-parallel-rank": str(rank)},
        )
        response = conn.getresponse()
        if payload.get("stream") and response.status == 200:
            # Disconnect only once the engine has started generating.
            while line := response.readline():
                if line.startswith(b"data: ") and b"[DONE]" not in line:
                    chunk = json.loads(line[6:])
                    if chunk.get("choices") and chunk["choices"][0].get("token_ids"):
                        response.close()
                        return chunk
            raise RuntimeError("Stream ended before the first token")
        data = response.read()
        if response.status != 200:
            raise RuntimeError(f"DP {rank}: HTTP {response.status}: {data[:512]!r}")
        return json.loads(data)
    finally:
        conn.close()


def _request(
    port: int,
    rank: int,
    prompt: list[int] | array,
    salt: str,
    expected_hit: int,
    count: int,
    *,
    timeout: int | None = None,
) -> list[int]:
    complete = _complete if timeout is None else partial(_complete, timeout=timeout)
    result = complete(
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


def pipeline_probe(port: int) -> dict:
    """Alternate active DP columns, overlap requests and disconnect a stream."""

    def run(rank: int, seed: int, length: int) -> list[int]:
        rng = random.Random(seed)
        prompt = [rng.randrange(32, 32000) for _ in range(length)]
        return _request(port, rank, prompt, uuid.uuid4().hex, 0, 8)

    single = run(0, 0, 1024)
    if run(1, 0, 1024) != single:
        raise ValueError("Single-chunk IDs differ across DP columns")
    cases = [(0, 9, 4225), (0, 10, 2049), (1, 11, 4225), (1, 12, 2049)]
    serial = [run(*case) for case in cases]
    with ThreadPoolExecutor(max_workers=4) as pool:
        requests = [pool.submit(run, *case) for case in cases]
        results = [future.result() for future in requests]
    if results != serial:
        raise ValueError("Concurrent multi-chunk IDs differ from serial replay")
    rng = random.Random(99)
    first = _complete(
        port,
        0,
        dict(
            model="glm54",
            prompt=[rng.randrange(32, 32000) for _ in range(2049)],
            cache_salt=uuid.uuid4().hex,
            temperature=0,
            ignore_eos=True,
            stream=True,
            return_token_ids=True,
            max_tokens=1024,
        ),
    )
    if run(0, 0, 1024) != single:
        raise ValueError("Output changed after disconnect")
    return dict(
        single=single, serial=serial, concurrent=results, disconnected=first["id"]
    )


def long_context(
    port: int,
    mode: str,
    per_rank: int | None = None,
    *,
    chips: int = 4,
    decode_length: int = 90000,
    output_len: int | None = None,
    trials: int = 1,
    timeout: int | None = None,
) -> dict:
    """Prime distinct prefixes, then time the hot wave including client I/O."""
    if (chips, mode) not in _LONG_CONTEXT:
        raise ValueError(f"Unsupported workload: {chips} chips, {mode}")
    if trials < 1:
        raise ValueError("Expected at least one trial")
    if output_len is not None and output_len < 1:
        raise ValueError("Expected a positive output length")
    dp, supported = _LONG_CONTEXT[chips, mode]
    if per_rank is None:
        per_rank = supported[0] // dp
    concurrency = dp * per_rank
    if mode == "prefill":
        length, shared, hit, warm = 61440, 49152, 49152, 1
        generated = 1 if output_len is None else output_len
    else:
        length, warm = decode_length, 64
        generated = 1024 if output_len is None else output_len
        shared = length - 16
        # DCP2 stripes each 1024-token local page over two ranks.
        hit = shared // 2048 * 2048
    # C128 has 11.52M input IDs. Keep them as uint16 (~22 MiB) and convert
    # only while serializing each POST body. Never put IDs in the URL.
    prompts = []
    for index in range(concurrency):
        rng = random.Random(290 + index)
        prompts.append(array("H", (rng.randrange(32, 32000) for _ in range(length))))
    request = _request if timeout is None else partial(_request, timeout=timeout)

    def prime(index: int) -> None:
        prompt = prompts[index]
        # Complete the last prefix page, but never match the next token.
        prefix = prompt[:shared]
        prefix.append(prompt[shared] + 1)
        if mode == "decode":
            prefix.append(17)
        request(port, index % dp, prefix, salts[index], 0, warm)

    def extend(index: int) -> list[int]:
        return request(port, index % dp, prompts[index], salts[index], hit, generated)

    timings = []
    outputs: list[list[int]] = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for _ in range(trials):
            salts = [uuid.uuid4().hex for _ in prompts]
            start = time.perf_counter()
            list(pool.map(prime, range(concurrency)))
            primed = time.perf_counter()
            outputs = list(pool.map(extend, range(concurrency)))
            elapsed = time.perf_counter() - primed
            timings.append(dict(warm_wall_s=primed - start, hot_wall_s=elapsed))
    median_hot = statistics.median(t["hot_wall_s"] for t in timings)
    measured_tokens = length - hit if mode == "prefill" else generated
    return dict(
        mode=mode,
        chips=chips,
        concurrency=concurrency,
        dp=dp,
        per_rank=per_rank,
        trials=trials,
        timings=timings,
        warm_prompt_tokens=shared + (2 if mode == "decode" else 1),
        warm_output_tokens=warm,
        warm_cached_tokens=0,
        prompt_tokens=length,
        shared_tokens=shared,
        cached_tokens=hit,
        output_tokens=generated,
        wall_statistic="median",
        hot_token_basis="uncached_prompt" if mode == "prefill" else "completion",
        warm_wall_s=statistics.median(t["warm_wall_s"] for t in timings),
        hot_wall_s=median_hot,
        hot_tokens_per_s_per_chip=concurrency * measured_tokens / median_hot / chips,
        token_ids=outputs,
    )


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
    workload = parser.add_mutually_exclusive_group()
    workload.add_argument(
        "--long-context",
        choices=("prefill", "decode"),
        help="Run warm and hot waves. Wall times are medians, IDs are the final wave.",
    )
    parser.add_argument(
        "--decode-length",
        type=int,
        choices=(90000, 100000),
        help="Input tokens per decode request (default 90000)",
    )
    parser.add_argument("--chips", type=int, choices=(4, 8, 16), default=4)
    parser.add_argument(
        "--concurrency",
        type=int,
        help="4 chips: prefill 16 (default) or 8, or decode 32. "
        "8 chips: prefill 16 (default) or 32. 16 chips: decode 128.",
    )
    parser.add_argument(
        "--output-len",
        type=int,
        help="Generated tokens per hot request "
        "(default 1 for prefill, 1024 for decode)",
    )
    parser.add_argument("--trials", type=int, help="Warm/hot pairs (default 1)")
    parser.add_argument(
        "--timeout",
        type=int,
        help="Socket timeout in seconds (600 on 4 chips, 7200 otherwise)",
    )
    workload.add_argument(
        "--decode-batch", action="store_true", help="Also send 8 requests per DP on DP4"
    )
    workload.add_argument(
        "--pipeline", action="store_true", help="Check two PP columns and disconnect"
    )
    args = parser.parse_args()
    if args.wait_ready is not None and args.wait_ready < 1:
        parser.error("--wait-ready must be positive")
    if args.decode_length is not None and args.long_context != "decode":
        parser.error("--decode-length requires --long-context decode")
    if args.long_context:
        if args.boundaries:
            parser.error("Run the boundary sweep separately before --long-context")
        key = args.chips, args.long_context
        if key not in _LONG_CONTEXT:
            parser.error(f"{args.chips} chips do not support {args.long_context}")
        dp, supported = _LONG_CONTEXT[key]
        clients = args.concurrency if args.concurrency is not None else supported[0]
        if clients not in supported:
            parser.error(f"Choose --concurrency from {supported} for {key}")
        if args.output_len is not None and args.output_len < 1:
            parser.error("--output-len must be positive")
        if args.trials is not None and args.trials < 1:
            parser.error("--trials must be positive")
        if args.timeout is not None and args.timeout < 1:
            parser.error("--timeout must be positive")
        ready_wait_s = (
            wait_ready(args.port, args.wait_ready)
            if args.wait_ready is not None
            else None
        )
        result = long_context(
            args.port,
            args.long_context,
            clients // dp,
            chips=args.chips,
            decode_length=args.decode_length or 90000,
            output_len=args.output_len,
            trials=args.trials or 1,
            timeout=args.timeout or (7200 if args.chips > 4 else None),
        )
        if ready_wait_s is not None:
            result["ready_wait_s"] = ready_wait_s
        args.output.write_text(json.dumps(result) + "\n")
        return
    if args.chips != 4 or any(
        arg is not None
        for arg in (args.concurrency, args.output_len, args.trials, args.timeout)
    ):
        parser.error("Larger topologies and timing options require --long-context")
    report: dict[str, object] = {}
    if args.wait_ready is not None:
        report["ready_wait_s"] = wait_ready(args.port, args.wait_ready)
    if args.pipeline:
        report["pipeline"] = pipeline_probe(args.port)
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
