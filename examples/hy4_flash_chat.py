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
"""Interactive chat with a `vllm serve` OpenAI-compatible endpoint.

Start the server first, for example Hy4-Flash on a TPU v6e-8:

    TPU_SPARSE_MLA_NOPE_LAYOUT=tensorcore TPU_SPARSE_MLA_ROPE_LAYOUT=tensorcore \\
    USE_MOE_SPARSE_CORE=0 TPU_MOE_SKIP_PADDED_TOKENS=1 \\
    ONEHOT_MOE_PERMUTE_THRESHOLD=1024 \\
    vllm serve tencent/Hy4-flash-FP8 \\
        --tensor-parallel-size 8 --enable-expert-parallel \\
        --kv-cache-dtype fp8 --no-enable-prefix-caching \\
        --max-model-len 10240 --max-num-batched-tokens 1024

then run:

    python examples/hy4_flash_chat.py [--think] [--base-url URL]

Type a message and press Enter. Commands: `/reset` clears the history,
`/think` toggles the reasoning mode, `/exit` (or Ctrl-D) quits. Uses only the
standard library.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

THINK_OPEN = "<think:opensource>"
THINK_CLOSE = "</think:opensource>"


def _stream_chat(
    base_url: str, payload: dict, timeout: float
) -> tuple[str, int, float, float]:
    """Stream one completion to stdout.

    Returns:
        (text, completion tokens, time to first token, total seconds).
    """
    request = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    first = None
    pieces: list[str] = []
    tokens = 0
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[len("data:") :].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("usage"):
                tokens = chunk["usage"].get("completion_tokens", tokens)
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {})
                text = (delta.get("reasoning_content") or "") + (
                    delta.get("content") or ""
                )
                if text:
                    if first is None:
                        first = time.perf_counter() - start
                    pieces.append(text)
                    shown = text.replace(THINK_OPEN, "")
                    shown = shown.replace(THINK_CLOSE, "\n--- answer ---\n")
                    sys.stdout.write(shown)
                    sys.stdout.flush()
    total = time.perf_counter() - start
    return "".join(pieces), tokens, first or total, total


def _strip_thinking(text: str) -> str:
    """Drop the reasoning so it is not resent as history."""
    if THINK_CLOSE in text:
        return text.split(THINK_CLOSE, 1)[1].strip()
    return text.replace(THINK_OPEN, "").strip()


def _served_model(base_url: str, timeout: float) -> str:
    with urllib.request.urlopen(f"{base_url}/models", timeout=timeout) as response:
        return json.load(response)["data"][0]["id"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", help="Defaults to the served model")
    parser.add_argument("--system", help="Optional system prompt")
    parser.add_argument(
        "--think",
        action="store_true",
        help="Start in reasoning mode (reasoning_effort=high)",
    )
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--timeout", type=float, default=600.0)
    args = parser.parse_args()

    try:
        model = args.model or _served_model(args.base_url, args.timeout)
    except (urllib.error.URLError, OSError) as error:
        print(f"Cannot reach {args.base_url}: {error}", file=sys.stderr)
        return 1
    think = args.think
    history: list[dict] = []
    print(f"Chatting with {model} (thinking {'on' if think else 'off'}).")
    print("Commands: /reset, /think, /exit.\n")
    while True:
        try:
            user = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not user:
            continue
        if user in ("/exit", "/quit"):
            return 0
        if user == "/reset":
            history.clear()
            print("(history cleared)\n")
            continue
        if user == "/think":
            think = not think
            print(f"(thinking {'on' if think else 'off'})\n")
            continue
        messages = [{"role": "system", "content": args.system}] if args.system else []
        messages += history + [{"role": "user", "content": user}]
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {
                "reasoning_effort": "high" if think else "no_think"
            },
        }
        sys.stdout.write("bot> ")
        try:
            text, tokens, ttft, total = _stream_chat(
                args.base_url, payload, args.timeout
            )
        except (urllib.error.URLError, OSError) as error:
            print(f"\n(request failed: {error})\n")
            continue
        decode = total - ttft
        rate = (tokens - 1) / decode if tokens > 1 and decode > 0 else 0.0
        print(
            f"\n[{tokens} tokens, TTFT {ttft * 1000:.0f} ms, "
            f"{rate:.1f} tok/s, {total:.1f} s]\n"
        )
        history += [
            {"role": "user", "content": user},
            {"role": "assistant", "content": _strip_thinking(text)},
        ]


if __name__ == "__main__":
    sys.exit(main())
