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
# check_fixes.sh: local checks of the review fixes (no TPU, no vLLM; mock server = test/mock/vllm):
#   1. ids_client.py: a streamed error event under HTTP 200 counts as a failure; a 2 MB first event still parses;
#      the JSON carries perf_to_epoch_s.
#   2. steady_cell.py --samples: only the samples inside the steady window count (the sampler starts 6 s before the
#      client, as cell() does before the client's tokenization); a JSON without the anchor uses every sample.
#   3. arm_summary.py: the last argv token of a flag name is the effective one; DUP lists a name with two values.
# The tokenizer comes from the NVFP4 model of the map-dir Q38PB_MAPDIR (make_mapdir.sh). Needs python3 with numpy
# and transformers, curl.
# Lint: `check && ok ... || bad ...` runs bad only for a failed check (ok only prints; SC2015).
# shellcheck disable=SC2015
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
TOOLS=$HERE/../tools
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
tar -xzf "${Q38PB_MAPDIR:?Set Q38PB_MAPDIR to a map-dir (make_mapdir.sh)}/model/dummy-92L-nvfp4.tgz" -C "$T"
TOK=$T/dummy-92L-nvfp4
fails=0
ok() { echo "OK   $*"; }
bad() { echo "FAIL $*"; fails=$((fails + 1)); }
# 64 W1-like rows (8,192 ids, unique heads) and 20 short rows.
python3 -I - "$T" <<'PY'
import json, sys
import numpy as np
out = sys.argv[1]
with open(f"{out}/w1.jsonl", "w") as f:
    for j in range(64):
        f.write(json.dumps({"prompt_ids": np.random.default_rng([7, j]).integers(0, 200000, 8192).tolist(),
                            "output_tokens": 1}) + "\n")
with open(f"{out}/short.jsonl", "w") as f:
    for j in range(20):
        f.write(json.dumps({"prompt_ids": np.random.default_rng([8, j]).integers(0, 200000, 600).tolist(),
                            "output_tokens": 1}) + "\n")
PY
serve() {  # serve PORT ENV... : mock server in its own session
  local port=$1; shift
  env "$@" setsid "$HERE/mock/vllm" serve "$TOK" --port "$port" --max-num-seqs 64 > "$T/server-$port.log" 2>&1 &
  echo $! > "$T/server-$port.pid"
  for i in $(seq 1 40); do curl -sf "http://[::1]:$port/health" >/dev/null && return 0; sleep 0.25; done
  return 1
}
unserve() { kill -TERM -- -"$(cat "$T/server-$1.pid")" 2>/dev/null; sleep 0.3; }

# 1a. error events
serve 18131 MOCK_ERR_EVERY=5 || bad "mock 18131 did not start"
python3 "$TOOLS/ids_client.py" "http://[::1]:18131" q38 "$TOK" "$T/short.jsonl" 4 "$T/err.json" 4 > "$T/err.log" 2>&1
unserve 18131
python3 -I - "$T/err.json" <<'PY' && ok "error events: 4 of 20 failed with 'stream error', 16 ok, perf_to_epoch_s present" || bad "error events (see above)"
import json, sys
d = json.load(open(sys.argv[1]))
errs = [e for e in d["errors"] if e]
print("  completed", d["completed"], "failed", d["failed"], "first error", errs[:1], "perf_to_epoch_s", d.get("perf_to_epoch_s"))
assert d["failed"] == 4 and d["completed"] == 16 and all(e.startswith("stream error:") for e in errs), d["failed"]
assert isinstance(d.get("perf_to_epoch_s"), float)
PY
# 1b. a 2 MB first event
serve 18132 MOCK_FIRST_TEXT_BYTES=2000000 || bad "mock 18132 did not start"
python3 "$TOOLS/ids_client.py" "http://[::1]:18132" q38 "$TOK" "$T/short.jsonl" 2 "$T/big.json" 4 > "$T/big.log" 2>&1
unserve 18132
python3 -I -c "
import json, sys
d = json.load(open(sys.argv[1]))
print('  completed', d['completed'], 'failed', d['failed'], [e for e in d['errors'] if e][:1])
assert d['completed'] == 20 and d['failed'] == 0
" "$T/big.json" && ok "2 MB first event: 20 of 20 succeeded" || bad "2 MB first event"

# 2. gauge window: sampler 6 s before the client, 0.25 s interval; c4, ~0.2 s per request (one at a time on the
# mock's device, so 4 are running and up to 0 waiting while requests are in flight).
serve 18133 MOCK_TOK_PER_S=40000 || bad "mock 18133 did not start"
python3 -I "$TOOLS/metrics_sampler.py" "http://[::1]:18133/metrics" "$T/g.samples.jsonl" 0.25 & SP=$!
sleep 6
python3 "$TOOLS/ids_client.py" "http://[::1]:18133" q38 "$TOK" "$T/w1.jsonl" 4 "$T/g.json" 4 > "$T/g.log" 2>&1
sleep 2; kill "$SP"; wait "$SP" 2>/dev/null
unserve 18133
python3 -I "$TOOLS/steady_cell.py" "$T/g.json" --workload w1 --hits 0 --samples "$T/g.samples.jsonl" --tag "arm=0 name=t" > "$T/g.result"
python3 -I - "$T/g.json" "$T/g.samples.jsonl" <<'PY' > "$T/g.noanchor.json"
import json, sys
d = json.load(open(sys.argv[1])); d.pop("perf_to_epoch_s")
json.dump(d, sys.stdout)
PY
python3 -I "$TOOLS/steady_cell.py" "$T/g.noanchor.json" --workload w1 --hits 0 --samples "$T/g.samples.jsonl" --tag "arm=0 name=t" > "$T/g.noanchor.result"
cat "$T/g.result" "$T/g.noanchor.result" | sed 's/^/  /'
python3 -I - "$T/g.json" "$T/g.samples.jsonl" "$T/g.result" "$T/g.noanchor.result" <<'PY' && ok "gauges: exactly the steady-window samples count (running 3-4, no idle sample); without the anchor every sample counts (gauge_window=all)" || bad "gauge window"
import json, sys
d = json.load(open(sys.argv[1]))
samples = [json.loads(l) for l in open(sys.argv[2])]
res = dict(t.split("=", 1) for t in open(sys.argv[3]).read().split() if "=" in t)
res_all = dict(t.split("=", 1) for t in open(sys.argv[4]).read().split() if "=" in t)
off, s, t = d["perf_to_epoch_s"], d["start_times"], d["ttfts"]
fin = sorted(a + b for a, b in zip(s, t))
k = max(10, d["max_concurrency"])
lo, hi = fin[k - 1] + off, fin[len(fin) - k - 1] + off  # finish of completion K and N-K (independent of steady_cell)
win = [x for x in samples if lo <= x["t"] <= hi]
idle = [x for x in samples if x["t"] < min(s) + off]
print(f"  samples {len(samples)}: {len(idle)} before the first request (running {sorted({x['running'] for x in idle})}),"
      f" {len(win)} in the steady window (running {sorted({x['running'] for x in win})})")
assert len(idle) >= 20 and res["gauge_window"] == "steady" and int(res["samples"]) == len(win) > 0
assert min(x["running"] for x in win) >= 3 and float(res["running_p50"]) == 4.0  # 3 = between a finish and the next start
assert res_all["gauge_window"] == "all" and int(res_all["samples"]) == len(samples)
PY

# 3. arm_summary: last token wins, DUP note
printf '%s\n' "--xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes=1048576" > "$T/exp.flags"
mk() { local i=0 a; for a in "$@"; do echo "I1231 10:00:00.00000$i   111 fa4.cc:915] argv[$i]: '$a'"; i=$((i + 1)); done; }
F=--xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes
r1=$(mk ./tpu_driver "$F=1048576" "$F=67108864" | python3 -I "$TOOLS/arm_summary.py" 0 v2 "$T/exp.flags" --flags-only | grep flags_check)
r2=$(mk ./tpu_driver "$F=67108864" "$F=1048576" | python3 -I "$TOOLS/arm_summary.py" 0 v2 "$T/exp.flags" --flags-only | grep flags_check)
r3=$(mk ./tpu_driver "$F=1048576" | python3 -I "$TOOLS/arm_summary.py" 0 v2 "$T/exp.flags" --flags-only | grep flags_check)
printf '  %s\n' "$r1" "$r2" "$r3"
case "$r1" in *"flags_check MISMATCH"*" DUP "*) ok "1 MiB then 64 MiB: MISMATCH + DUP" ;; *) bad "1 MiB then 64 MiB" ;; esac
case "$r2" in *"flags_check ok DUP "*) ok "64 MiB then 1 MiB: ok (last wins) + DUP" ;; *) bad "64 MiB then 1 MiB" ;; esac
case "$r3" in *"flags_check ok") ok "single 1 MiB: ok, no DUP" ;; *) bad "single 1 MiB" ;; esac

echo; [ $fails = 0 ] && echo "ALL_OK" || echo "FAILURES=$fails"
exit $((fails > 0))
