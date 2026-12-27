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

import json
import re
import time
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    import aiohttp
    from tokenizers import Tokenizer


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


def stop_ids(model: Path, tokenizer: "Tokenizer") -> list[int]:
    ids = set()
    for name in ("config", "generation_config", "tokenizer_config"):
        path = model / f"{name}.json"
        if not path.exists():
            continue
        cfg = json.loads(path.read_text())
        for source in (cfg, cfg.get("text_config") or {}):
            eos = source.get("eos_token_id", [])
            ids.update(eos if isinstance(eos, list) else [eos])
            token = source.get("eos_token")
            if isinstance(token, dict):
                token = token.get("content")
            if token:
                ids.add(tokenizer.token_to_id(token))
    for token in _STOP_MARKERS:
        ids.add(tokenizer.token_to_id(token))
    stops = sorted(i for i in ids if type(i) is int and i >= 0)
    if not stops:
        raise ValueError("No EOS or end-of-turn IDs in the local checkpoint")
    return stops


def stop_markers(tokenizer: "Tokenizer", stops: list[int]) -> list[str]:
    """Decode in ID order so offline scoring needs no checkpoint."""
    markers = [tokenizer.decode([i], skip_special_tokens=False) for i in stops]
    if not all(markers):
        raise ValueError("Empty stop marker in the local checkpoint")
    return markers


def _event(data: bytes) -> tuple[list[int], str | None, dict | None]:
    event = json.loads(data)
    if not isinstance(event, dict) or event.get("error"):
        raise ValueError("Invalid completion event or server error")
    usage = event.get("usage")
    if usage is not None and (
        not isinstance(usage, dict)
        or any(
            type(usage.get(k)) is not int or usage[k] < 0
            for k in ("prompt_tokens", "completion_tokens")
        )
    ):
        raise ValueError("Invalid completion usage")
    choices = event.get("choices", [])
    if usage is not None and choices == []:
        return [], None, usage
    if (
        not isinstance(choices, list)
        or len(choices) != 1
        or not isinstance(choices[0], dict)
    ):
        raise ValueError("Expected a single completion choice")
    delta = choices[0].get("token_ids")
    if not isinstance(delta, list) or any(
        type(t) is not int or not 0 <= t < 2**32 for t in delta
    ):
        raise ValueError("Expected a list of unsigned token IDs")
    reason = choices[0].get("finish_reason")
    if reason not in (None, "length", "stop"):
        raise ValueError("Unexpected server finish reason")
    return delta, reason, usage


async def complete(
    session: "aiohttp.ClientSession",
    tokenizer: "Tokenizer",
    prompt: list[int],
    stops: list[int],
    salt: str,
    dp: int,
    max_tokens: int,
    *,
    anchor: bool,
) -> dict:
    body = dict(
        model="glm54",
        prompt=prompt,
        temperature=0,
        max_tokens=max_tokens,
        cache_salt=salt,
        stop_token_ids=stops,
        return_token_ids=True,
        stream=True,
        stream_options={"include_usage": True},
    )
    headers = {"X-data-parallel-rank": str(dp), "X-Request-Id": f"eval-{salt}"}
    tokens = []
    first = usage = None
    client_stop = False
    server_finish = None
    start = time.perf_counter()
    async with session.post("/v1/completions", json=body, headers=headers) as response:
        response.raise_for_status()
        async for line in response.content:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            delta, reason, counts = _event(data)
            if server_finish is not None and (delta or reason is not None):
                raise ValueError("Received a choice after the server finish")
            if len(tokens) + len(delta) > max_tokens:
                raise ValueError("Completion exceeds the requested token budget")
            tokens.extend(delta)
            if first is None and tokens:
                first = time.perf_counter() - start
            if counts is not None:
                usage = counts
            if reason is not None:
                server_finish = reason
            # The next question can span two speculative decoding steps.
            if (
                anchor
                and delta
                and _NEXT.search(tokenizer.decode(tokens[-len(delta) - 12 :]))
            ):
                client_stop = True
                break
    elapsed = time.perf_counter() - start
    finish = validate_finish(server_finish, client_stop, len(tokens), max_tokens)
    if not client_stop and (
        not usage
        or usage["completion_tokens"] != len(tokens)
        or usage["prompt_tokens"] != len(prompt)
    ):
        raise ValueError(f"Inconsistent usage for {salt}: {usage}")
    raw = tokenizer.decode(tokens, skip_special_tokens=False)
    parsed = parse_raw(raw, anchor=anchor, stop_markers=stop_markers(tokenizer, stops))
    if parsed["client_stop"] != client_stop:
        raise ValueError("Inconsistent anchor delimiter in decoded response")
    return dict(
        finish=finish,
        server_finish=server_finish,
        prompt=len(prompt),
        completion=len(tokens),
        ttft=first,
        latency=elapsed,
        raw=raw,
        **parsed,
    )


def chat_ids(chat: Any, content: str, effort: str) -> list[int]:
    messages = [{"role": "user", "content": content}]
    ids = chat.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=False,
        reasoning_effort=effort,
        clear_thinking=False,
    )
    decoded = chat.decode(ids, skip_special_tokens=False)
    if not (
        decoded.startswith("[gMASK]<sop>")
        and "<|user|>" in decoded
        and decoded.endswith("<|assistant|><think>")
        and f"Reasoning Effort: {effort.capitalize()}" in decoded
    ):
        raise ValueError(
            f"Check the local template and reasoning effort: {decoded[:48]!r}"
        )
    return ids
