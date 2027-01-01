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
"""W1 prompts (Part 2 Case 2: fresh 8,192-token prompts, prefix caching on) as token
ids.

Writes OUT_DIR/w1-warm.jsonl (16 rows) and OUT_DIR/w1-c<C>.jsonl (N rows per cell
"C:N"). Every row is {"prompt_ids": [8,192 ids], "output_tokens": 1}: ids drawn
uniformly from the tokenizer's regular vocabulary ([0, vocab_size) minus every special
and added token id), from numpy's default_rng([SEED, 2, C, ROW]) (C = 0 for the warm
file), so a row depends only on (seed, cell, row). No two rows of all files share their
first 384 ids (one KV block), hence no row repeats and no prompt can hit another's
cached blocks; a clash redraws that row. ids_client.py sends the rows as they are (no
tokenization).

usage: gen_w1.py TOKENIZER OUT_DIR SEED "C:N C:N ..."
"""

import json
import sys

import numpy as np
from transformers import AutoTokenizer

PROMPT_LEN, WARM_ROWS, HEAD = 8192, 16, 384


def regular_ids(tok):
    special = set(tok.all_special_ids) | set(tok.get_added_vocab().values())
    ids = np.array(
        [i for i in range(tok.vocab_size) if i not in special], dtype=np.int64
    )
    return ids, len(special)


def main():
    tok_path, out, seed, cells = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    tok = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True)
    vocab, n_special = regular_ids(tok)
    print(
        f"GEN_W1 vocab_size={tok.vocab_size} regular={len(vocab)} excluded={n_special} "
        f"max_id={int(vocab.max())}",
        flush=True,
    )
    plan = [("w1-warm", 0, WARM_ROWS)]
    for cell in cells.split():
        c, n = (int(x) for x in cell.split(":"))
        assert c > 0 and n > 0, cell
        plan.append((f"w1-c{c}", c, n))
    seen = set()
    for name, c, n in plan:
        with open(f"{out}/{name}.jsonl", "w", encoding="utf-8") as f:
            for j in range(n):
                for attempt in range(100):
                    key = [seed, 2, c, j] + ([attempt] if attempt else [])
                    row = np.random.default_rng(key).choice(vocab, size=PROMPT_LEN)
                    head = row[:HEAD].tobytes()
                    if head not in seen:
                        break
                else:
                    raise RuntimeError(f"{name} row {j}: no unique draw")
                seen.add(head)
                f.write(
                    json.dumps({"prompt_ids": row.tolist(), "output_tokens": 1}) + "\n"
                )
        print(f"GEN {name} rows={n}", flush=True)
    print(f"GEN_W1_DONE rows={len(seen)}", flush=True)


if __name__ == "__main__":
    main()
