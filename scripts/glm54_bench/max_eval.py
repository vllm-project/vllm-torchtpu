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
"""Run max-effort nucleus sampling against an idle GLM Loop decode server."""

import argparse
import asyncio
import gzip
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import aiohttp

from scripts.glm54_bench.bench import counters, wait_server_idle
from scripts.glm54_bench.eval_protocol import (
    DP,
    MAX_TOKENS,
    PLAN,
    SAMPLING,
    SEEDS,
    assignments,
    chat_ids,
    complete,
    mtp_delta,
    score,
    stop_ids,
    stop_markers,
    summarize,
)

MC = (
    "Choose the best option. End with a separate line of the form Answer: X "
    "where X is one option letter.\n\n"
)
AIME = r"Solve the problem. Put only the final integer inside \boxed{}." + "\n\n"
_INSTRUCTIONS = {
    "math500": r"Solve the problem. Put your final answer inside \boxed{}." + "\n\n",
    "gpqa": MC,
    "aime24": AIME,
    "aime25": AIME,
    "humaneval": (
        "Complete the Python function below. Return one fenced Python "
        "code block with the full function, including its signature and "
        "any imports. No tests.\n\n"
    ),
    "mmlu": MC,
    "gsm8k": (
        "Solve the problem. End with a line containing #### followed by "
        "the final numeric answer.\n\n"
    ),
}
SLOTS = 8


async def reset_streams(session: aiohttp.ClientSession) -> None:
    """Reset the shared TP generator on idle engines. TPU rejects request seeds."""
    await wait_server_idle(session, DP)
    body = dict(method="glm_sample_stream", kwargs=dict(seeds=SEEDS), timeout=120)
    async with session.post(
        "/collective_rpc", json=body, timeout=aiohttp.ClientTimeout(total=140)
    ) as response:
        response.raise_for_status()
        groups = (await response.json())["results"]
    receipts = [(r["dp"], r["tp"], r["seed"]) for group in groups for r in group]
    expected = [(dp, tp, seed) for dp, seed in enumerate(SEEDS) for tp in range(2)]
    if sorted(receipts) != expected:
        raise ValueError("Missing, duplicate or inconsistent DP/TP sampling seeds")


async def request(
    session: aiohttp.ClientSession,
    tokenizer: Any,
    prompt: list[int],
    stops: list[int],
    salt: str,
    dp: int,
) -> dict:
    failures = []
    for attempt in range(3):
        try:
            result = await complete(
                session,
                tokenizer,
                prompt,
                stops,
                f"{salt}-{attempt}",
                dp,
            )
            return dict(result, failures=failures)
        except (aiohttp.ClientError, TimeoutError, ValueError) as exc:
            failures.append(f"{type(exc).__name__}: {exc}"[:300])
            if isinstance(exc, aiohttp.ClientResponseError) and exc.status in (
                400,
                401,
                403,
                404,
                422,
            ):
                break
            if attempt < 2:
                await asyncio.sleep(2**attempt)
    return dict(
        finish="error",
        failures=failures,
        prompt=len(prompt),
        completion=0,
        answer="",
        raw="",
        server_finish=None,
        unfinished_thinking=False,
    )


async def batch(
    session: aiohttp.ClientSession,
    tokenizer: Any,
    stops: list[int],
    name: str,
    prompts: list[list[int]],
    questions: list[dict],
    salt: str,
    path: Path,
) -> list[dict]:
    lanes = assignments(name, len(questions))
    total = sum(map(len, lanes))
    rows = []

    async def slot(dp, pending):
        for i in pending:
            q = questions[i]
            result = await request(
                session, tokenizer, prompts[i], stops, f"{salt}-{dp}-{i}", dp
            )
            values = score(name, result["answer"], q["gold"])
            row = dict(
                index=i, id=q["id"], subject=q["subject"], dp=dp, **result, **values
            )
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows.append(row)
            if len(rows) % 32 == 0 or len(rows) == total:
                print(
                    name,
                    len(rows),
                    total,
                    dict(Counter(r["finish"] for r in rows)),
                    flush=True,
                )

    with path.open("x", encoding="utf-8", buffering=1) as log:
        async with asyncio.TaskGroup() as group:
            for dp, lane in enumerate(lanes):
                pending = iter(lane)
                for _ in range(min(len(lane), SLOTS)):
                    group.create_task(slot(dp, pending))
    return rows


async def run_dataset(
    args: argparse.Namespace,
    session: aiohttp.ClientSession,
    tokenizer: Any,
    stops: list[int],
    name: str,
    run_id: str,
    questions: list[dict],
    prompts: list[list[int]],
) -> None:
    path = args.output / f"{name}.jsonl"
    markers = stop_markers(tokenizer, stops)
    await reset_streams(session)
    before = await counters(session)
    print("START", name, len(prompts), max(map(len, prompts)), flush=True)
    start = time.perf_counter()
    rows = await batch(
        session, tokenizer, stops, name, prompts, questions, f"{run_id}-{name}", path
    )
    elapsed = time.perf_counter() - start
    await wait_server_idle(session, DP)
    after = await counters(session)
    stats = summarize(name, rows, elapsed)
    stats.update(
        mtp=mtp_delta(before, after),
        **SAMPLING,
        seeds=SEEDS,
        max_tokens=MAX_TOKENS,
        instruction=_INSTRUCTIONS[name],
        effort="max",
        stop_token_ids=stops,
        stop_markers=markers,
        run_id=run_id,
        input_sha=args.sha256,
        prompt_example=tokenizer.decode(prompts[0], skip_special_tokens=False)[:110],
    )
    print("DONE", name, json.dumps(stats), flush=True)
    stats.update(before=before, after=after)
    with path.with_suffix(".json").open("x") as stream:
        json.dump(stats, stream, indent=2)


async def run(
    args: argparse.Namespace, session: aiohttp.ClientSession, chat: Any, data: dict
) -> None:
    tokenizer = chat.backend_tokenizer
    stops = stop_ids(args.model, tokenizer)
    run_id = str(time.time_ns())
    args.output.mkdir()
    manifest = dict(run_id=run_id, input_sha=args.sha256, datasets=args.datasets)
    (args.output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for name in args.datasets:
        questions = data["test" if name == "gsm8k" else name]
        prompts = [
            chat_ids(chat, _INSTRUCTIONS[name] + q["question"]) for q in questions
        ]
        await run_dataset(
            args, session, tokenizer, stops, name, run_id, questions, prompts
        )


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument(
        "--datasets", choices=tuple(PLAN), nargs="+", default=list(PLAN)
    )
    parser.add_argument(
        "--timeout", type=int, default=86400, help="Overall run limit in seconds"
    )
    args = parser.parse_args()
    if args.timeout <= 0 or len(set(args.datasets)) != len(args.datasets):
        parser.error("Use a positive timeout and distinct datasets")
    from transformers import AutoTokenizer

    encoded = args.inputs.read_bytes()
    if hashlib.sha256(encoded).hexdigest() != args.sha256:
        raise ValueError("Check offline input bundle SHA-256")
    data = json.loads(gzip.decompress(encoded))
    chat = AutoTokenizer.from_pretrained(
        str(args.model), local_files_only=True, trust_remote_code=False
    )
    async with aiohttp.ClientSession(
        "http://127.0.0.1:8000",
        connector=aiohttp.TCPConnector(limit=DP * SLOTS + 2),
        timeout=aiohttp.ClientTimeout(total=6450),
        read_bufsize=1024 * 1024,
    ) as session:
        await asyncio.wait_for(run(args, session, chat, data), args.timeout)


if __name__ == "__main__":
    asyncio.run(main())
