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

"""Create substitute token-ID prompts; these are not the measured dataset."""

import argparse
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--output", required=True)
a = p.parse_args()
tokenizer = AutoTokenizer.from_pretrained(a.model)
base = tokenizer.encode(
    "This is synthetic context for a decode performance benchmark. ",
    add_special_tokens=False,
)
assert base
items = []
for index in range(128):
    head = tokenizer.encode(f"Document {index}. ", add_special_tokens=False)
    suffix = tokenizer.encode(
        f"\nQuestion {index}: continue the text.\n", add_special_tokens=False
    )
    ids = (head + base * (262144 // len(base) + 1))[:262144]
    items.append({"token_ids": ids, "suffix_ids": suffix})
payload = json.dumps(items).encode()
Path(a.output).write_bytes(payload)
print("sha256", hashlib.sha256(payload).hexdigest())
