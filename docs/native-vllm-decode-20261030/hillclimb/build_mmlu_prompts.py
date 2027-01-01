#!/usr/bin/env python3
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
"""Natural-text token-id prompts for real-weight decode runs.

From MMLU (data/auxiliary_train + test of the original data.tar: RACE / MCTest
passages, law, science questions), formatted as worked multiple-choice items and
tokenized with the checkpoint's tokenizer.json. Output npz:
  prefix [G, P] int32: G distinct shared prefixes (one per engine group)
  unique [N, U] int32: N distinct per-request segments
  suffix [S]    int32: common closing instruction
bench_sweep.py (BENCH_PROMPTS_NPZ) builds request k of engine e as
  prefix[e % G] + unique[k % N][: input - P - S] + suffix.
Items are shuffled with a fixed seed (PROMPT_SEED, default 20261231) and used once
each (prefixes and segments never share an item). With the Qwen3.8-2.4T-A95B-FP8
tokenizer and the defaults (16 122880 416 8192):
  PROMPT_SEED unset -> mmlu-16x122880-416x8192.npz, sha256 d44840465ea1...
  PROMPT_SEED=7     -> mmlu-heldout-16x122880-416x8192.npz (held-out set),
                       sha256 b35f67269b9a...

    python3 -I build_mmlu_prompts.py DATA_DIR TOKENIZER_JSON OUT.npz [G P N U]
"""

import csv
import glob
import os
import random
import sys

import numpy as np
from tokenizers import Tokenizer

data, tok_path, out = sys.argv[1:4]
G, P, N, U = (
    int(x) for x in (sys.argv[4:8] if len(sys.argv) > 4 else (16, 122880, 416, 8192))
)
csv.field_size_limit(1 << 30)
items = []
for path in sorted(
    glob.glob(f"{data}/auxiliary_train/*.csv") + glob.glob(f"{data}/test/*.csv")
):
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) < 6:
                continue
            q, a, b, c, d, ans = row[:6]
            items.append(
                f"Question: {q.strip()}\nA. {a}\nB. {b}\nC. {c}\nD. {d}\n"
                f"Answer: {ans.strip()}\n\n"
            )
random.Random(int(os.environ.get("PROMPT_SEED", "20261231"))).shuffle(items)
tok = Tokenizer.from_file(tok_path)
need = G * P + N * U
ids, used = [], 0
batch = 2048
while len(ids) < need and used < len(items):
    enc = tok.encode_batch(items[used : used + batch], add_special_tokens=False)
    for e in enc:
        ids.extend(e.ids)
    used += batch
assert len(ids) >= need, (len(ids), need, len(items))
arr = np.asarray(ids[:need], dtype=np.int32)
prefix = arr[: G * P].reshape(G, P)
unique = arr[G * P :].reshape(N, U)
suffix = np.asarray(
    tok.encode(
        "Continue with the next question and answer it, explaining the reasoning.\n",
        add_special_tokens=False,
    ).ids,
    dtype=np.int32,
)
np.savez(out, prefix=prefix, unique=unique, suffix=suffix)
print(
    f"items {len(items)} used {used} tokens {need} prefix {prefix.shape} "
    f"unique {unique.shape} suffix {suffix.shape} vocab_max {int(arr.max())}"
)
