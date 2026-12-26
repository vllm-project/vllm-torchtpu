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
"""Evaluate via python -m scripts.glm54_bench.multi_eval."""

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

from scripts.glm54_bench import eval_protocol
from scripts.glm54_bench.bench import counters, wait_server_idle
from scripts.glm54_bench.eval_protocol import (
    DP,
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
    "anchor": "",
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
PLAN = {
    name: (task.max_tokens, _INSTRUCTIONS[name])
    for name, task in eval_protocol.PLAN.items()
}
SLOTS = 8


def prepare(name: str, data: dict, chat: Any) -> tuple[list[dict], list[list[int]]]:
    questions = data["test" if name in ("anchor", "gsm8k") else name]
    if name == "anchor":
        prefix = "".join(
            f"Question: {r['question']}\nAnswer: {r['gold']}\n\n" for r in data["shots"]
        )
        prompts = [
            chat.backend_tokenizer.encode(
                f"{prefix}Question: {r['question']}\nAnswer:", add_special_tokens=False
            ).ids
            for r in questions
        ]
    else:
        prefix = PLAN[name][1]
        prompts = [chat_ids(chat, prefix + r["question"], "low") for r in questions]
    return questions, prompts


async def request(
    session: aiohttp.ClientSession,
    tokenizer: Any,
    prompt: list[int],
    stops: list[int],
    name: str,
    salt: str,
    dp: int,
    *,
    max_tokens: int | None = None,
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
                PLAN[name][0] if max_tokens is None else max_tokens,
                anchor=name == "anchor",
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
        client_stop=False,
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
    *,
    max_tokens: int | None = None,
) -> list[dict]:
    pending = iter(enumerate(zip(prompts, questions, strict=True)))
    rows = []

    async def slot(dp):
        for i, (prompt, q) in pending:
            result = await request(
                session,
                tokenizer,
                prompt,
                stops,
                name,
                f"{salt}-{i}",
                dp,
                max_tokens=max_tokens,
            )
            values = score(name, result["answer"], q["gold"])
            row = dict(
                index=i, id=q["id"], subject=q["subject"], dp=dp, **result, **values
            )
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows.append(row)
            if len(rows) % 32 == 0 or len(rows) == len(questions):
                print(
                    name,
                    len(rows),
                    len(questions),
                    dict(Counter(r["finish"] for r in rows)),
                    flush=True,
                )

    with path.open("x", encoding="utf-8", buffering=1) as log:
        async with asyncio.TaskGroup() as group:
            for i in range(min(len(prompts), DP * SLOTS)):
                group.create_task(slot(i % DP))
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
    *,
    deadline: float,
    effort: str = "low",
) -> None:
    key = name + "_max" if effort == "max" else name
    path = args.output / f"{key}.jsonl"
    if path.exists() or path.with_suffix(".json").exists():
        raise FileExistsError(path)
    markers = stop_markers(tokenizer, stops)
    max_tokens = eval_protocol.MAX_TOKENS if effort == "max" else PLAN[name][0]
    base = f"{run_id}-{key}"
    if name == "anchor":
        probe = await batch(
            session,
            tokenizer,
            stops,
            name,
            prompts[:4],
            questions[:4],
            base + "-probe",
            args.output / "probe.jsonl",
        )
        if not all(
            r["finish"] == "stop"
            and r["prediction"] is not None
            and r["flexible"] is not None
            for r in probe
        ):
            raise ValueError("Check GSM8K probe before scoring")
    await wait_server_idle(session, DP)
    before = await counters(session)
    print(
        "START",
        key,
        len(prompts),
        max(map(len, prompts)),
        round(deadline - time.monotonic()),
        flush=True,
    )
    start = time.perf_counter()
    rows = await batch(
        session,
        tokenizer,
        stops,
        name,
        prompts,
        questions,
        base,
        path,
        max_tokens=max_tokens,
    )
    elapsed = time.perf_counter() - start
    await wait_server_idle(session, DP)
    after = await counters(session)
    stats = summarize(name, rows, elapsed)
    stats.update(
        mtp=mtp_delta(before, after),
        temperature=0,
        seed=None,
        max_tokens=max_tokens,
        instruction=PLAN[name][1],
        effort=None if name == "anchor" else effort,
        stop_token_ids=stops,
        stop_markers=markers,
        run_id=run_id,
        input_sha=args.sha256,
        prompt_example=tokenizer.decode(prompts[0], skip_special_tokens=False)[:110],
    )
    print("DONE", key, json.dumps(stats), flush=True)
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
    for name in PLAN:
        questions, prompts = prepare(name, data, chat)
        await run_dataset(
            args,
            session,
            tokenizer,
            stops,
            name,
            run_id,
            questions,
            prompts,
            deadline=args.deadline,
        )


def client_parser(description: str | None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("model", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sha256", required=True)
    return parser


def load_inputs(args: argparse.Namespace) -> tuple[Any, dict]:
    from transformers import AutoTokenizer

    encoded = args.inputs.read_bytes()
    if hashlib.sha256(encoded).hexdigest() != args.sha256:
        raise ValueError("Check offline input bundle SHA-256")
    data = json.loads(gzip.decompress(encoded))
    chat = AutoTokenizer.from_pretrained(
        str(args.model), local_files_only=True, trust_remote_code=False
    )
    return chat, data


def client_session(timeout: int) -> aiohttp.ClientSession:
    return aiohttp.ClientSession(
        "http://127.0.0.1:8000",
        connector=aiohttp.TCPConnector(limit=DP * SLOTS + 2),
        timeout=aiohttp.ClientTimeout(total=timeout),
        read_bufsize=1024 * 1024,
    )


async def main() -> None:
    parser = client_parser(__doc__)
    parser.add_argument(
        "--deadline",
        type=float,
        required=True,
        help="Deadline on the local monotonic clock",
    )
    args = parser.parse_args()
    chat, data = load_inputs(args)
    async with client_session(1400) as session:
        await asyncio.wait_for(
            run(args, session, chat, data), args.deadline - time.monotonic()
        )


if __name__ == "__main__":
    asyncio.run(main())
