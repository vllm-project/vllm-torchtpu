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
"""Replay GLM Loop LongBench workloads on a warm, isolated server."""

import argparse
import asyncio
import hashlib
import json
import re
import time
import uuid
from pathlib import Path
from statistics import median

import aiohttp
import numpy as np

DATASETS = {
    "prefill": "9a393227fb7104feef12440dba1d104dc1c2c6a5a54fc956d9225000b1e25c53",
    "decode": "25fa180c615737e183500eb542ff66026258245015635fe16063e2401e83f183",
}


async def rpc(session, method, **kwargs):
    async with session.post(
        "/collective_rpc", json={"method": method, "kwargs": kwargs, "timeout": 180}
    ) as response:
        response.raise_for_status()
        await response.read()


def load_inputs(mode: str, path: Path) -> tuple[np.ndarray, str]:
    prefill = mode == "prefill"
    shape = (64, 61440) if prefill else (128, 90000)
    if path == Path("synthetic-100k"):
        if prefill:
            raise ValueError("The 100K capacity check requires decode")
        shape = (128, 100000)
    if path in (Path("synthetic"), Path("synthetic-100k")):
        data = np.random.default_rng(290).integers(32, 32000, shape, dtype=np.uint16)
        return data, hashlib.sha256(data).hexdigest()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != DATASETS[mode]:
        raise ValueError(f"Expected reference {mode} matrix, got SHA256 {digest}")
    data = np.load(path, allow_pickle=False, mmap_mode="r")
    if (
        data.ndim != 2
        or data.dtype.kind not in "iu"
        or (prefill and (data.shape[0] < 48 or data.shape[1] < shape[1]))
        or (not prefill and data.shape != shape)
    ):
        raise ValueError(f"Invalid token matrix: {data.shape}, {data.dtype}")
    return data[:, : shape[1]], digest


def idle(metrics: str, dp: int) -> bool:
    values = re.findall(
        r'^vllm:num_requests_(running|waiting)\{[^}]*\bengine="(\d+)"[^}]*\}\s+(\S+)',
        metrics,
        re.MULTILINE,
    )
    expected = {(name, rank) for name in ("running", "waiting") for rank in range(dp)}
    if {(name, int(rank)) for name, rank, _ in values} != expected:
        raise ValueError("Missing or unexpected per-engine queue metrics")
    return all(float(value) == 0 for _, _, value in values)


async def wait_server_idle(session: aiohttp.ClientSession, dp: int) -> None:
    """Keep worker RPCs out of in-flight DP idle/model collectives."""
    deadline = time.monotonic() + 180
    drained = None
    while time.monotonic() < deadline:
        async with session.get(
            "/metrics", timeout=aiohttp.ClientTimeout(total=10)
        ) as r:
            r.raise_for_status()
            if idle(await r.text(), dp):
                if drained is None:
                    drained = time.monotonic()
                elif time.monotonic() - drained >= 5:
                    return
            else:
                drained = None
        await asyncio.sleep(1)
    raise TimeoutError("Engines did not drain before profile RPC")


async def counters(session: aiohttp.ClientSession) -> dict:
    async with session.get("/metrics", timeout=aiohttp.ClientTimeout(total=10)) as r:
        r.raise_for_status()
        text = await r.text()
    values = re.findall(
        r"^vllm:(num_preemptions_total|kv_cache_usage_perc|"
        r"spec_decode_num_(?:drafts|draft_tokens|accepted_tokens)_total)"
        r'\{[^}]*\bengine="(\d+)"[^}]*\}\s+(\S+)',
        text,
        re.MULTILINE,
    )
    result = {}
    for name, rank, value in values:
        result.setdefault(name, {})[rank] = float(value)
    return result


async def request(
    session: aiohttp.ClientSession,
    row: np.ndarray,
    index: int,
    dp: int,
    phase: str,
    trial: str,
    output_len: int,
    hit: int,
) -> dict:
    prompt = row.tolist()
    if phase == "prime":
        # Diverge *after* the prefix. Decode needs one more token for warmup.
        prefill = len(prompt) == 61440
        n = 49152 if prefill else len(prompt) - 16
        prompt = prompt[:n] + [(prompt[n] + 1) % 10000]
        if not prefill:
            prompt.append(17)
    headers = {
        "X-data-parallel-rank": str(index % dp),
        "X-Request-Id": f"glm54-{phase}-{trial}-{index}",
    }
    body = dict(
        model="glm54",
        prompt=prompt,
        cache_salt=f"{trial}-{index}",
        temperature=0,
        ignore_eos=True,
        max_tokens=output_len,
        return_token_ids=True,
        stream=True,
        stream_options={"include_usage": True},
    )
    tokens = []
    first = usage = None
    start = time.perf_counter()
    async with session.post("/v1/completions", json=body, headers=headers) as response:
        if response.status != 200:
            raise RuntimeError(
                f"HTTP {response.status}: {await response.content.read(512)}"
            )
        async for line in response.content:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[6:])
            if event.get("error"):
                raise ValueError(f"Request {index}: {event['error']}")
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices", []):
                tokens.extend(choice.get("token_ids") or ())
                if first is None and tokens:
                    first = time.perf_counter()
    elapsed = time.perf_counter() - start
    if (
        not usage
        or usage["prompt_tokens"] != len(prompt)
        or usage["completion_tokens"] != output_len
        or usage["prompt_tokens_details"]["cached_tokens"] != hit
        or first is None
        or len(tokens) != output_len
        or any(type(token) is not int or token < 0 for token in tokens)
    ):
        raise ValueError(
            f"{phase} request {index} expected {len(prompt)}/{hit}/{output_len} "
            f"prompt/cached/generated, got {usage}, returned {len(tokens)} IDs"
        )
    return dict(
        dp=index % dp,
        ttft_s=first - start,
        latency_s=elapsed,
        token_sha256=hashlib.sha256(np.asarray(tokens, dtype="<u4")).hexdigest(),
    )


async def wave(
    session: aiohttp.ClientSession,
    rows: np.ndarray,
    dp: int,
    phase: str,
    trial: str,
    output_len: int,
    hit: int,
) -> dict:
    start = time.perf_counter()
    responses = await asyncio.gather(
        *(
            request(session, row, i, dp, phase, trial, output_len, hit)
            for i, row in enumerate(rows)
        )
    )
    return dict(
        wall_s=time.perf_counter() - start,
        requests=responses,
        ttft_p50_s=median(r["ttft_s"] for r in responses),
        cached=hit,
        output_len=output_len,
    )


async def run(args: argparse.Namespace) -> None:
    data, digest = load_inputs(args.mode, args.dataset)
    prefill = args.mode == "prefill"
    # DCP2 stripes a pair of 1024-token pages. The last 16 tokens diverge.
    length = data.shape[1]
    warm_len, hit = (1, 49152) if prefill else (64, (length - 16) // 2048 * 2048)
    capacity = length == 100000
    decode_case = f"decode-{length // 1000}k-c"
    if args.dummy:
        chips = 4
        dp = 2 if prefill else 4
        cases = (
            {"prefill-c8": data[:8], "prefill-c16": data[32:48]}
            if prefill
            else {decode_case + "32": data[:32]}
        )
    elif prefill:
        dp, chips = 4, 8
        cases = {"prefill-c16": data[32:48], "prefill-c32": data[:32]}
    else:
        dp, chips = 16, 16
        cases = {decode_case + "128": data}
    benchmark_only = args.dummy or capacity
    phase = args.phase or ("benchmark" if benchmark_only else "all")
    if benchmark_only and phase in ("profile", "all"):
        raise ValueError("Profiling requires multihost prefill or 90K decode")
    phases = ["benchmark", "profile"] if phase == "all" else [phase]
    report = dict(
        mode=args.mode,
        chips=chips,
        dataset=str(args.dataset),
        dataset_sha256=digest,
        trials=[],
        medians={},
        complete=False,
    )
    if args.output.exists():
        raise FileExistsError(f"Use a fresh result path: {args.output}")
    async with aiohttp.ClientSession(
        args.url,
        connector=aiohttp.TCPConnector(limit=0, force_close=True),
        timeout=aiohttp.ClientTimeout(total=3600),
        # The first token-ID event can also contain all 90K prompt IDs.
        read_bufsize=1024 * 1024,
    ) as session:
        for phase in phases:
            profile = phase == "profile"
            default_output_len = 1 if prefill else (512 if profile else 1024)
            output_len = (
                args.output_len
                if getattr(args, "output_len", None) is not None
                else default_output_len
            )
            if output_len < 1:
                raise ValueError("--output-len must be positive")
            for case, rows in cases.items():
                rates = []
                for _ in range(3 if phase == "benchmark" else 1):
                    trial = uuid.uuid4().hex
                    print(f"Priming {case} {phase} trial {trial}", flush=True)
                    warm = await wave(session, rows, dp, "prime", trial, warm_len, 0)
                    before = await counters(session)
                    if profile:
                        await wait_server_idle(session, dp)
                        await rpc(session, "arm_glm_profile", case=case)
                        await asyncio.sleep(1)
                    print(f"Running {case} {phase} trial {trial}", flush=True)
                    hot = await wave(session, rows, dp, phase, trial, output_len, hit)
                    hot["counters_before"] = before
                    hot["counters_after"] = await counters(session)
                    if profile:
                        await wait_server_idle(session, dp)
                        await rpc(session, "check_glm_profile")
                    else:
                        tokens = len(rows) * (12288 if prefill else output_len)
                        hot["client_tok_s_chip"] = tokens / chips / hot["wall_s"]
                        rates.append(hot["client_tok_s_chip"])
                    report["trials"].append(
                        dict(
                            id=trial,
                            phase=phase,
                            case=case,
                            warm_wall_s=warm["wall_s"],
                            hot=hot,
                        )
                    )
                    args.output.write_text(json.dumps(report, indent=2) + "\n")
                if rates:
                    report["medians"][case] = median(rates)
    report["complete"] = True
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=DATASETS)
    parser.add_argument(
        "dataset",
        type=Path,
        help="Reference matrix, synthetic or synthetic-100k (decode capacity)",
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--phase", choices=("all", "benchmark", "profile", "replay"))
    parser.add_argument(
        "--output-len",
        type=int,
        help="Generated tokens per hot request "
        "(default 1 for prefill, 512 for decode profile, 1024 for decode)",
    )
    parser.add_argument(
        "--dummy",
        action="store_true",
        help="Benchmark the four-chip server from serve.py",
    )
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    if args.output_len is not None and args.output_len < 1:
        parser.error("--output-len must be positive")
    asyncio.run(run(args))
