#!/bin/bash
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
# check_ids_client.sh: ids_client.py on a mixed prompts file (2 text rows, 2 prompt_ids rows) against the mock server;
# the server must receive tokenizer.encode(text) for text rows and the given ids, untouched, for prompt_ids rows.
# The tokenizer comes from the NVFP4 model of the map-dir Q38PB_MAPDIR (make_mapdir.sh). Needs python3 with numpy
# and transformers, curl.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
TOOLS=$HERE/../tools
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
tar -xzf "${Q38PB_MAPDIR:?Set Q38PB_MAPDIR to a map-dir (make_mapdir.sh)}/model/dummy-92L-nvfp4.tgz" -C "$T"
TOK=$T/dummy-92L-nvfp4
python3 -I - "$TOK" "$T/mixed.jsonl" "$T/expect.txt" <<'PY'
import hashlib, json, sys
import numpy as np
from transformers import AutoTokenizer
tok_path, out, exp = sys.argv[1:4]
tok = AutoTokenizer.from_pretrained(tok_path)
rows = [{"prompt": "hello world, this is a text row " * 50, "output_tokens": 1},
        {"prompt_ids": np.random.default_rng(1).integers(0, 1000, 700).tolist(), "output_tokens": 1},
        {"prompt": "second text row with other words " * 30, "output_tokens": 1},
        {"prompt_ids": [7] * 9000, "output_tokens": 1}]
with open(out, "w") as f, open(exp, "w") as e:
    for r in rows:
        f.write(json.dumps(r) + "\n")
        ids = r["prompt_ids"] if "prompt_ids" in r else tok.encode(r["prompt"], add_special_tokens=False)
        e.write(f"len={len(ids)} sha1={hashlib.sha1(json.dumps(ids).encode()).hexdigest()}\n")
PY
MOCK_LOG_PROMPTS=1 setsid "$HERE/mock/vllm" serve "$TOK" --port 18123 \
  --max-num-seqs 4 > "$T/server.log" 2>&1 &
SP=$!
for _ in $(seq 1 30); do curl -sf "http://[::1]:18123/health" >/dev/null && break; sleep 0.5; done
python3 "$TOOLS/ids_client.py" "http://[::1]:18123" q38 "$TOK" "$T/mixed.jsonl" 2 "$T/out.json" 4 | tee "$T/client.log"
kill -TERM -- -$SP 2>/dev/null; sleep 0.5
grep -o "len=[0-9]* sha1=[0-9a-f]*" "$T/server.log" | sort > "$T/got.txt"; sort "$T/expect.txt" > "$T/want.txt"
if cmp -s "$T/got.txt" "$T/want.txt" && grep -q "passthrough=2" "$T/client.log" && grep -q "Successful requests: 4" "$T/client.log"; then
  echo "IDS_PASSTHROUGH_OK (server received exactly the expected 4 prompts; 2 sent untokenized)"
else
  echo "IDS_PASSTHROUGH_FAIL"; diff "$T/got.txt" "$T/want.txt"; exit 1
fi
python3 -I -c "import json; d=json.load(open('$T/out.json')); print({k: d[k] for k in ('client','max_concurrency','num_prompts','completed','failed')})"
