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
"""Run a separate greedy max-effort comparison on the same idle token-ID server."""

import argparse
import asyncio
import time
from typing import Any

import aiohttp

from scripts.glm54_bench import multi_eval as suite
from scripts.glm54_bench.eval_protocol import MAX_TASKS, chat_ids, stop_ids


def remaining(args: argparse.Namespace) -> float:
    return min(args.end, args.hard_end) - time.time()


def prompts_for(name: str, questions: list[dict], chat: Any) -> list[list[int]]:
    return [
        chat_ids(chat, suite.PLAN[name][1] + q["question"], "max") for q in questions
    ]


async def evaluate(
    args: argparse.Namespace, session: aiohttp.ClientSession, chat: Any, data: dict
) -> None:
    tokenizer = chat.backend_tokenizer
    stops = stop_ids(args.model, tokenizer)
    run_id = str(time.time_ns())
    for name in MAX_TASKS:
        if name == "gpqa" and args.hard_end - time.time() < 1500:
            print("SKIP GPQA: less than 25 minutes remaining", flush=True)
            return
        await suite.run_dataset(
            args,
            session,
            tokenizer,
            stops,
            name,
            run_id,
            data[name],
            prompts_for(name, data[name], chat),
            deadline=time.monotonic() + remaining(args),
            effort="max",
        )


async def main() -> None:
    parser = suite.client_parser(__doc__)
    parser.add_argument(
        "--end", type=float, required=True, help="Client cutoff, Unix time"
    )
    parser.add_argument(
        "--hard-end", type=float, required=True, help="Hard deadline, Unix time"
    )
    args = parser.parse_args()
    chat, data = suite.load_inputs(args)
    async with suite.client_session(3000) as session:
        await asyncio.wait_for(evaluate(args, session, chat, data), remaining(args))


if __name__ == "__main__":
    asyncio.run(main())
