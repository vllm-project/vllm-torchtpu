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
"""Replay the fixed GLM-5.2 serving workloads on the leader."""

import argparse
import asyncio
import hashlib
import json
import statistics
import time
import uuid
from pathlib import Path

import aiohttp
import numpy as np

DATASETS = {
    "prefill": "9a393227fb7104feef12440dba1d104dc1c2c6a5a54fc956d9225000b1e25c53",
    "decode": "25fa180c615737e183500eb542ff66026258245015635fe16063e2401e83f183",
}


async def wave(session, matrix, *, dp, salt, phase, output_len, cached):
    async def request(index, row):
        prompt = row.tolist()
        if phase == "prime":
            prompt = prompt[:49152] + [(prompt[49152] + 1) % 10000]
        elif phase == "warm":
            prompt = prompt[:89984] + [(prompt[89984] + 1) % 10000, 17]
        prefix = "glm52-90k-c128" if dp == 16 else "glm52-prefill"
        headers = {
            "X-data-parallel-rank": str(index % dp),
            "X-Request-Id": f"{prefix}-{phase}-{salt}-{index}",
        }
        payload = dict(
            model="glm52",
            prompt=prompt,
            cache_salt=salt,
            temperature=0,
            max_tokens=output_len,
            ignore_eos=True,
            stream=True,
            stream_options={"include_usage": True},
        )
        start = time.perf_counter()
        first = usage = None
        async with session.post(
            "/v1/completions", json=payload, headers=headers
        ) as response:
            response.raise_for_status()
            async for line in response.content:
                if line.startswith(b"data: ") and line.strip() != b"data: [DONE]":
                    msg = json.loads(line[6:])
                    if first is None and any(
                        c.get("text") for c in msg.get("choices", [])
                    ):
                        first = time.perf_counter()
                    if msg.get("usage"):
                        usage = msg["usage"]
        if (
            not usage
            or usage["prompt_tokens"] != len(prompt)
            or usage["completion_tokens"] != output_len
        ):
            raise ValueError(f"Incomplete response for request {index}: {usage}")
        if (
            cached is not None
            and usage["prompt_tokens_details"]["cached_tokens"] != cached
        ):
            raise ValueError(f"Unexpected prefix hit for request {index}: {usage}")
        return first - start if first is not None else None

    start = time.perf_counter()
    first_tokens = await asyncio.gather(
        *(request(i, row) for i, row in enumerate(matrix))
    )
    return {
        "wall_s": time.perf_counter() - start,
        "ttft_p50_s": statistics.median(t for t in first_tokens if t is not None)
        if any(t is not None for t in first_tokens)
        else None,
    }


async def rpc(session, method, **kwargs):
    async with session.post(
        "/collective_rpc", json={"method": method, "kwargs": kwargs, "timeout": 180}
    ) as response:
        response.raise_for_status()
        await response.read()


async def run(args):
    digest = hashlib.sha256(args.dataset.read_bytes()).hexdigest()
    if digest != (args.dataset_sha256 or DATASETS[args.mode]):
        raise ValueError(f"Unexpected {args.mode} input SHA256: {digest}")
    matrix = np.load(args.dataset, allow_pickle=False, mmap_mode="r")
    if (
        matrix.ndim != 2
        or matrix.dtype.kind not in "iu"
        or (args.mode == "decode" and matrix.shape != (128, 90000))
        or (
            args.mode == "prefill" and (matrix.shape[0] < 48 or matrix.shape[1] < 61440)
        )
    ):
        raise ValueError(f"Invalid token matrix: {matrix.shape}, {matrix.dtype}")
    run_id = uuid.uuid4().hex
    results = {"dataset_sha256": digest, "run_id": run_id}
    measure = args.phase in ("all", "benchmark")
    profile = args.phase in ("all", "profile")
    async with aiohttp.ClientSession(
        args.url,
        connector=aiohttp.TCPConnector(limit=0, force_close=True),
        timeout=aiohttp.ClientTimeout(total=3600),
    ) as session:
        if args.mode == "decode":
            waves = [("warm", 64)]
            if measure:
                waves.append(("measure", 1024))
            if profile:
                waves.append(("profile", 512))
            for phase, length in waves:
                if phase == "profile":
                    await rpc(session, "arm_glm_profile", case="decode-90k-c128")
                results[phase] = await wave(
                    session,
                    matrix,
                    dp=16,
                    salt=run_id,
                    phase=phase,
                    output_len=length,
                    cached=None if phase == "warm" else 88064,
                )
            if profile:
                await rpc(session, "check_glm_profile")
            args.output.write_text(json.dumps(results, indent=2) + "\n")
        else:
            for c, offset, length in [(16, 32, 1), (32, 0, 16)]:
                case = f"prefill-c{c}"
                inputs = matrix[offset : offset + c, :61440]
                trials = ["t0", "t1"] if measure else []
                if profile:
                    trials.append("profile")
                for trial in trials:
                    salt = f"{run_id}-{case}-{trial}"
                    await wave(
                        session,
                        inputs,
                        dp=4,
                        salt=salt,
                        phase="prime",
                        output_len=1,
                        cached=None,
                    )
                    if trial == "profile":
                        await rpc(session, "arm_glm_profile", case=case)
                    result = await wave(
                        session,
                        inputs,
                        dp=4,
                        salt=salt,
                        phase="measure",
                        output_len=length,
                        cached=49152,
                    )
                    if trial == "profile":
                        await rpc(session, "check_glm_profile")
                    else:
                        result["new_tok_s_chip"] = c * 12288 / 8 / result["wall_s"]
                    results[f"{case}-{trial}"] = result
                    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=DATASETS)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--dataset-sha256",
        help="Use a different token matrix; results are workload-specific",
    )
    parser.add_argument(
        "--phase",
        choices=("all", "benchmark", "profile"),
        default="all",
        help="Run formal measurements, XProf waves, or both on one service",
    )
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    asyncio.run(run(parser.parse_args()))
