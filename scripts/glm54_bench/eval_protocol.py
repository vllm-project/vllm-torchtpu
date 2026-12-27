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
"""Scoring rules and archive format shared by GLM Loop evaluation clients."""

import re
from collections import Counter
from decimal import Decimal
from typing import NamedTuple


class Task(NamedTuple):
    max_tokens: int
    rule: str
    comparison: str | None = None


PLAN = {
    "anchor": Task(1024, "strict", "flexible"),
    "math500": Task(8192, "math-verify", "exact"),
    "gpqa": Task(16384, "simple-evals", "strict-line"),
    "aime24": Task(24576, "boxed_integer"),
    "aime25": Task(24576, "boxed_integer"),
    "humaneval": Task(8192, "pass@1"),
    "mmlu": Task(8192, "mmlu-pro", "strict-line"),
    "gsm8k": Task(4096, "strict", "flexible"),
}
DP = 16
PHYSICAL_CHIPS = 16
MAX_TOKENS = 65536
MAX_TASKS = ("aime24", "aime25", "gpqa")

_NEXT = re.compile(r"\n+Question:")
_STOP_MARKERS = (
    "<|endoftext|>",
    "<|im_end|>",
    "<|user|>",
    "<|observation|>",
    "<|eot_id|>",
)


def extract(text: str) -> tuple[str | None, str | None]:
    """Return normalized strict and flexible answers from one completion."""
    text = re.sub(r"<think>.*?(?:</think>|$)", "", text, flags=re.S)
    text = _NEXT.split(text.rsplit("</think>", 1)[-1], 1)[0].replace("$", "")
    match = re.search(r"####\s*(\-?[0-9\.\,]+)", text)
    numbers = re.findall(r"-?(?:\d[\d,]*(?:\.\d+)?|\.\d+)", text)

    def normalize(value: str) -> str | None:
        value = value.replace(",", "").removesuffix(".")
        if re.fullmatch(r"-?(?:\d+(?:\.\d*)?|\.\d+)", value):
            return format(Decimal(value).normalize(), "f")
        return None

    return (
        normalize(match[1]) if match else None,
        normalize(numbers[-1]) if numbers else None,
    )


def parse_raw(raw: str, *, anchor: bool, stop_markers: list[str] | None = None) -> dict:
    """Reconstruct the final answer and termination flags from decoded token IDs."""
    # Older archives stripped the built-in markers only in chat mode.
    if stop_markers is None:
        stop_markers = [] if anchor else list(_STOP_MARKERS)
    for token in sorted(stop_markers, key=len, reverse=True):
        if raw.endswith(token):
            raw = raw.removesuffix(token)
            break
    if anchor:
        parts = _NEXT.split(raw, 1)
        return dict(
            answer=parts[0].strip(),
            client_stop=len(parts) == 2,
            unfinished_thinking=False,
        )
    # The generation prompt already opens the only permitted thinking span.
    unfinished = raw.count("</think>") != 1 or "<think>" in raw
    answer = "" if unfinished else raw.partition("</think>")[2]
    return dict(
        answer=answer.strip(), client_stop=False, unfinished_thinking=unfinished
    )


def validate_finish(
    server_finish: str | None, client_stop: bool, completion: int, max_tokens: int
) -> str:
    """Preserve a same-frame server length even when the anchor delimiter arrived."""
    if (
        type(max_tokens) is not int
        or max_tokens < 1
        or type(completion) is not int
        or not 0 <= completion <= max_tokens
        or (server_finish == "length" and completion != max_tokens)
    ):
        raise ValueError("Completion length inconsistent with finish or token budget")
    if client_stop and server_finish is None:
        return "stop"
    if server_finish not in ("stop", "length"):
        raise ValueError("Missing or invalid server finish")
    return server_finish


def boxed(text: str) -> str | None:
    """Read the last box. Reject nested boxes and an incomplete final box."""
    depth = 0
    answer = None
    start = 0
    escaped = False
    for i, c in enumerate(text):
        if escaped:
            escaped = False
            continue
        if c == "\\":
            if text.startswith(r"\boxed{", i):
                if depth:
                    return None
                start = i + len(r"\boxed{")
            escaped = True
        elif c == "{" and (depth or i + 1 == start):
            depth += 1
        elif c == "}" and depth:
            depth -= 1
            if not depth:
                answer = text[start:i].strip() or None
    return None if depth else answer


def score(name: str, text: str, gold: str) -> dict:
    if name in ("anchor", "gsm8k"):
        expected, _ = extract(gold)
        if expected is None:
            raise ValueError("Missing GSM8K reference answer")
        strict, flexible = extract(text)
        return dict(
            gold=expected,
            prediction=strict,
            flexible=flexible,
            correct=strict == expected,
        )
    if name == "humaneval":
        blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.S | re.I)
        code = blocks[-1] if blocks else text
        return dict(gold=gold, prediction=code.strip() or None, correct=None)
    if name in ("gpqa", "mmlu"):
        matches = re.findall(r"(?im)^\s*Answer:\s*([A-J])\s*\.?\s*$", text)
        pred = matches[-1].upper() if matches else None
    else:
        pred = boxed(text)
        if name.startswith("aime"):
            pred = (pred or "").removesuffix(r"^\circ")
            pred = str(int(pred)) if re.fullmatch(r"[0-9]{1,3}", pred) else None
    return dict(gold=gold, prediction=pred, correct=pred == gold)


def mtp_delta(before: dict, after: dict) -> dict:
    counts = {}
    for metric in ("drafts", "draft_tokens", "accepted_tokens"):
        key = f"spec_decode_num_{metric}_total"
        if any(
            set(sample.get(key, {})) != set(map(str, range(DP)))
            for sample in (before, after)
        ):
            return {"error": f"Incomplete DP samples for {metric}"}
        delta = [after[key][k] - v for k, v in before[key].items()]
        if min(delta) < 0:
            return {"error": f"Counter reset for {metric}"}
        counts[metric] = sum(delta)
    if (
        not counts["drafts"]
        or not counts["draft_tokens"]
        or counts["accepted_tokens"] > counts["draft_tokens"]
    ):
        return {"error": "Invalid draft counters", **counts}
    return dict(
        **counts,
        acceptance=counts["accepted_tokens"] / counts["draft_tokens"],
        tokens_per_verify=1 + counts["accepted_tokens"] / counts["drafts"],
    )


def summarize(name: str, rows: list[dict], elapsed: float) -> dict:
    output = sum(r["completion"] for r in rows)
    return dict(
        n=len(rows),
        correct=None if name == "humaneval" else sum(r["correct"] for r in rows),
        flexible=sum(r.get("flexible") == r["gold"] for r in rows)
        if name in ("anchor", "gsm8k")
        else None,
        finish=dict(Counter(r["finish"] for r in rows)),
        unfinished_thinking=sum(bool(r.get("unfinished_thinking")) for r in rows),
        client_stop=sum(bool(r.get("client_stop")) for r in rows),
        empty=sum(not r["answer"] for r in rows),
        unparsed=sum(r["prediction"] is None for r in rows),
        retried=sum(bool(r["failures"]) for r in rows),
        wall_s=elapsed,
        prompt_tokens=sum(r["prompt"] for r in rows),
        completion_tokens=output,
        tok_s_chip=output / elapsed / PHYSICAL_CHIPS,
        req_s=len(rows) / elapsed,
    )
