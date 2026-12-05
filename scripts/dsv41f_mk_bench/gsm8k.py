# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GSM8K accuracy on the first 100 test questions, greedy, up to 1024 tokens,
with N requests in flight.

    python gsm8k.py --data test.parquet --tokenizer MODEL_DIR --concurrency 1 8 16 32

--data is main/test-00000-of-00001.parquet of openai/gsm8k. The prompt, the
answer extraction and the question set are the benchmark guide's, which the
lm-eval tasks in scripts/vllm/benchmarking do not reproduce.
"""

import argparse
import concurrent.futures
import json
import re
import urllib.request

import pandas as pd
from transformers import AutoTokenizer

SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def extract(text):
    """The last number in the last \\boxed{...}, else the last number in the text."""
    boxed = re.findall(r"\\boxed\{([^}]*)\}", text)
    found = NUMBER.findall(boxed[-1] if boxed else text)
    if not found and boxed:
        found = NUMBER.findall(text)
    if not found:
        return None
    return found[-1].replace(",", "")


def correct(text, answer):
    got = extract(text)
    if got is None:
        return False
    try:
        return abs(float(got) - float(answer)) < 1e-6
    except ValueError:
        return got == answer


def complete(url, ids):
    body = json.dumps(
        {"model": "deepseek-v41", "prompt": ids, "max_tokens": 1024, "temperature": 0}
    ).encode()
    req = urllib.request.Request(
        f"{url}/v1/completions", body, {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.load(r)["choices"][0]["text"]


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--data", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--concurrency", nargs="+", type=int, default=[1, 8, 16, 32])
    p.add_argument("--questions", type=int, default=100)
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    gsm = pd.read_parquet(args.data)
    rows = []
    for i in range(args.questions):
        ids = tok.apply_chat_template(
            [{"role": "user", "content": gsm.question[i] + SUFFIX}],
            tokenize=True,
            add_generation_prompt=True,
            thinking_mode="chat",
        )
        ids = ids["input_ids"] if hasattr(ids, "keys") else ids
        answer = gsm.answer[i].split("####")[-1].strip().replace(",", "")
        rows.append(([int(t) for t in ids], answer))

    for conc in args.concurrency:
        with concurrent.futures.ThreadPoolExecutor(conc) as pool:
            texts = list(pool.map(lambda row: complete(args.url, row[0]), rows))
        right = sum(correct(t, a) for t, (_, a) in zip(texts, rows))
        print(f"GSM8K at {conc} in flight: {right}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
