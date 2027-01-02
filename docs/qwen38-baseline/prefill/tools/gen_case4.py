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
"""Case 4 prompts: eight 122,880-token prefixes, a warm file (prefix + 1,024-token
tail, one row per prefix) and one timed file per concurrency (prefix + distinct
8,192-token suffix, N/8 rows per prefix, shuffled).

Every prompt is decoded to text and re-encoded: the prefix must survive the
junction token for token and the prompt must have exactly prefix + tail tokens
(the tail is redrawn otherwise), so a timed request can hit its whole prefix.

usage: gen_case4.py TOKENIZER OUT_DIR SEED "C:N C:N ..." [PROCS]
"""

import json
import multiprocessing as mp
import random
import sys

import numpy as np
from transformers import AutoTokenizer


def gen_prompt_decode_to_target_len(
    tokenizer,
    token_sequence,
    target_token_len,
    max_retry=10,
    add_special_tokens=False,
    rng=None,
):
    """vllm.benchmarks.datasets.gen_prompt_decode_to_target_len of vLLM v0.34.0 (rng
    path), copied so that this process imports no vLLM platform."""
    remain_num_try = max_retry
    token_mismatch = 0
    while True:
        prompt = tokenizer.decode(token_sequence)
        token_sequence = tokenizer.encode(prompt, add_special_tokens=add_special_tokens)
        if remain_num_try <= 0:
            if len(token_sequence) != target_token_len:
                token_mismatch = len(token_sequence) - target_token_len
            break
        if len(token_sequence) == target_token_len:
            break
        elif len(token_sequence) < target_token_len:
            extra_tokens = rng.integers(
                0, tokenizer.vocab_size, size=target_token_len - len(token_sequence)
            ).tolist()
            token_sequence.extend(extra_tokens)
        elif len(token_sequence) > target_token_len:
            token_sequence = token_sequence[:target_token_len]
        remain_num_try -= 1
    return prompt, token_sequence, token_mismatch


PREFIX_LEN, SUFFIX_LEN, WARM_TAIL, NUM_PREFIXES = 122880, 8192, 1024, 8
tok_path, out, seed, cells = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
procs = int(sys.argv[5]) if len(sys.argv) > 5 else 32
tok = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True)
PREFIXES = []


def exact(rng, n):
    ids = rng.integers(0, tok.vocab_size, size=n).tolist()
    return gen_prompt_decode_to_target_len(
        tok, ids, n, add_special_tokens=False, rng=rng
    )[1]


def make_prefix(i):
    p = exact(np.random.default_rng([seed, 0, i]), PREFIX_LEN)
    if len(p) != PREFIX_LEN:
        raise RuntimeError(f"prefix {i} is {len(p)} tokens")
    return p


def join(job):
    i, tail_len, key = job
    rng = np.random.default_rng([seed, 1, *key])
    prefix = PREFIXES[i]
    for _ in range(20):
        text = tok.decode(prefix + exact(rng, tail_len))
        ids = tok.encode(text, add_special_tokens=False)
        if ids[:PREFIX_LEN] == prefix and len(ids) == PREFIX_LEN + tail_len:
            return text
    raise RuntimeError(f"prefix {i} does not survive re-tokenization ({key})")


if __name__ == "__main__":
    ctx = mp.get_context("fork")
    with ctx.Pool(NUM_PREFIXES) as pool:
        PREFIXES.extend(pool.map(make_prefix, range(NUM_PREFIXES)))
    plan = [("warm", [(i, WARM_TAIL, (0, i, 0)) for i in range(NUM_PREFIXES)], 8)]
    for cell in cells.split():
        c, n = (int(x) for x in cell.split(":"))
        assert n % NUM_PREFIXES == 0, n
        plan.append(
            (
                f"c{c}",
                [
                    (i, SUFFIX_LEN, (c, i, j))
                    for i in range(NUM_PREFIXES)
                    for j in range(n // NUM_PREFIXES)
                ],
                c,
            )
        )
    with ctx.Pool(procs) as pool:
        for name, jobs, c in plan:
            rows = pool.map(join, jobs, chunksize=4)
            if name != "warm":
                random.Random(seed * 1000 + c).shuffle(rows)
            with open(f"{out}/{name}.jsonl", "w", encoding="utf-8") as f:
                for t in rows:
                    f.write(
                        json.dumps(
                            {"prompt": t, "output_tokens": 1}, ensure_ascii=False
                        )
                        + "\n"
                    )
            print(f"GEN {name} rows={len(rows)}", flush=True)
    print("GEN_DONE", flush=True)
