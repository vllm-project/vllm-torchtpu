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
"""Smoke test for a running Hy4-Flash server: questions with known answers.

Greedy chat and completion requests whose replies must contain a known
answer, one longer reply checked for coherence, and one fact buried in about
8,000 tokens of filler, which the DSA layers must select beyond their
512-token windows. Prints one line per check and exits 1 on any failure.

Run:  python scripts/vllm/integration/smoke_hy4_flash.py --port 8000
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request

# (prompt, pattern the reply must match, max_tokens)
CHAT_CASES = [
    ("What is the capital of France? Answer in one word.", r"\bParis\b", 16),
    ("What is 17 * 23? Reply with only the number.", r"\b391\b", 16),
    ("Which planet is known as the Red Planet? One word.", r"\bMars\b", 16),
    ("Who wrote 'Romeo and Juliet'? Give just the name.", r"Shakespeare", 24),
    (
        "Translate 'good morning' into Spanish. Reply with the translation only.",
        r"(?i)buenos d[ií]as",
        16,
    ),
    ("What is the chemical symbol for gold?", r"\bAu\b", 32),
    (
        "Write a Python function `add(a, b)` that returns the sum. Code only.",
        r"def add\(a, ?b\)",
        96,
    ),
    (
        "List the first five prime numbers, comma separated.",
        r"2,\s*3,\s*5,\s*7,\s*11",
        32,
    ),
    (
        "Explain in two sentences why the sky is blue.",
        r"(?i)(scatter|rayleigh|wavelength)",
        128,
    ),
]

COMPLETION_CASES = [
    ("The quick brown fox jumps over the lazy", r"(?i)\bdog\b", 8),
    ("1, 2, 3, 4, 5,", r"6", 8),
]

PASSPHRASE = "violet-kangaroo-42"


def looks_garbled(text: str) -> str | None:
    """Signs of broken output: empty, replacement characters, heavy repetition."""
    if not text.strip():
        return "empty"
    if "\ufffd" in text:
        return "replacement character"
    words = text.split()
    if len(words) >= 12 and len(set(words)) / len(words) < 0.3:
        return "highly repetitive"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", default="tencent/Hy4-flash-FP8")
    args = parser.parse_args()
    base = f"http://{args.host}:{args.port}/v1"
    no_think = {"chat_template_kwargs": {"reasoning_effort": "no_think"}}

    def post(path: str, body: dict) -> dict:
        req = urllib.request.Request(
            base + path,
            data=json.dumps({"model": args.model, "temperature": 0, **body}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.load(r)

    def chat(content: str, max_tokens: int) -> dict:
        return post(
            "/chat/completions",
            {
                "messages": [{"role": "user", "content": content}],
                "max_tokens": max_tokens,
                **no_think,
            },
        )

    results = []
    for prompt, pattern, max_tokens in CHAT_CASES:
        start = time.time()
        text = chat(prompt, max_tokens)["choices"][0]["message"]["content"] or ""
        bad = looks_garbled(text)
        ok = bool(re.search(pattern, text)) and not bad
        results.append(ok)
        print(
            f"[{'PASS' if ok else 'FAIL'}] ({time.time() - start:.2f}s) chat: {prompt}"
        )
        print(f"       -> {text.strip()!r}" + (f"  [{bad}]" if bad else ""))

    for prompt, pattern, max_tokens in COMPLETION_CASES:
        text = post("/completions", {"prompt": prompt, "max_tokens": max_tokens})[
            "choices"
        ][0]["text"]
        ok = bool(re.search(pattern, text))
        results.append(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] completion: {prompt!r}")
        print(f"       -> {text!r}")

    text = (
        chat(
            "Write a short paragraph (about 120 words) describing how a TPU "
            "differs from a CPU.",
            300,
        )["choices"][0]["message"]["content"]
        or ""
    )
    bad = looks_garbled(text)
    results.append(not bad)
    print(
        f"[{'FAIL' if bad else 'PASS'}] long-form coherence"
        + (f" [{bad}]" if bad else "")
    )
    print(text)

    filler = " ".join(
        f"Note {i}: the weather on day {i} was mild and uneventful." for i in range(480)
    )
    third = len(filler) // 3
    haystack = (
        f"{filler[:third]} The secret passphrase is '{PASSPHRASE}'. {filler[third:]}"
    )
    out = chat(haystack + "\n\nWhat is the secret passphrase? Reply with it only.", 32)
    text = out["choices"][0]["message"]["content"] or ""
    ok = PASSPHRASE in text
    results.append(ok)
    print(
        f"[{'PASS' if ok else 'FAIL'}] long-context recall "
        f"({out['usage']['prompt_tokens']} prompt tokens) -> {text.strip()!r}"
    )

    print(f"\n{sum(results)}/{len(results)} passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
