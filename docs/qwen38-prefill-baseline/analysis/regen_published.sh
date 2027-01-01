#!/bin/bash
# Copyright 2027 Google LLC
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

# regen_published.sh [DIR]: regenerate the dashboard's comparison with the model, its frontier and its 16 points from
# the host-0 logs of the two dashboard jobs, then check the points against the committed q38pb-points.json (byte for
# byte) and the frontier's chart cells against the points' cells.
#   DIR (default ./q38pb-regen) gets logs/pub16-h0.log and logs/pub32-h0.log from getlog.sh unless they are there
#   (cdk access; Q38PB_CDK_ENV, Q38PB_CDK and Q38PB_CDK_FLAGS as in launch.sh), then in DIR/logs:
#     pub16-j32dc54e8-results.txt, pub32-j7b8dcfb8-results.txt     the RESULT lines (compare.py's input; the
#                                                                  comparison names this file in every row)
#     pub16-j32dc54e8_cmp.{csv,txt}, pub32-j7b8dcfb8_cmp.{csv,txt}  model/compare.py
#     frontier-v4.{md,txt}, frontier-v4-points.json                 analysis/frontier.py over all four arms, with
#                                                                  each arm's routing given
#   and DIR/q38pb-points.json: analysis/mk_points.py, one run per chart (arm, workload) with its concurrencies (the
#   FP8 series is one per workload, qwen-38-max-prefill-{wl}-fp8-32c, whatever the layout).
# The points record the commit and overlay the jobs ran (RAN_COMMIT, RAN_OVERLAY_SHA256: src/ of this branch at
# 430ba8770, the overlay make_mapdir.sh builds); mk_points.py checks the sha against each job's OVERLAY line.
# Needs python3 (standard library). Exits 1 when a check fails.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
D=${1:-$PWD/q38pb-regen}
mkdir -p "$D/logs"
D=$(cd "$D" && pwd)
cd "$D"
J16='j-32dc54e8-c071-4aff-9548'
J32='j-7b8dcfb8-2865-43bf-863e'
RAN_COMMIT=430ba877060254ed3e9e42d1dec90bec96c2ea2d
RAN_OVERLAY_SHA256=2445fd26b53e0eb11dd84763e156098c0129f46959bf2bead64b686626ed822f
POINTS=$HERE/cdk-recipes/recipes/experimental/torchtpu-vllm/q38pb/q38pb-points.json
for tj in "pub16 $J16" "pub32 $J32"; do
  t=${tj% *}
  j=${tj#* }
  if [ ! -s "logs/$t-h0.log" ]; then
    echo "fetching host 0's log of $j into logs/$t-h0.log"
    "$HERE/getlog.sh" "$j" 0 "logs/$t-h0.log" || { echo "getlog.sh $j failed" >&2; exit 1; }
  fi
done
R16=logs/pub16-j32dc54e8
R32=logs/pub32-j7b8dcfb8
grep ' RESULT ' logs/pub16-h0.log > "$R16-results.txt"
grep ' RESULT ' logs/pub32-h0.log > "$R32-results.txt"
echo "RESULT lines: $(grep -c . "$R16-results.txt") (16 chips), $(grep -c . "$R32-results.txt") (32 chips)"
for r in "$R16" "$R32"; do
  python3 -I -B "$HERE/model/compare.py" "$r-results.txt" --pp4pcp16 cube --pred pred_frontier.csv \
    --csv "${r}_cmp.csv" > "${r}_cmp.txt"
done
python3 -I - "${R16}_cmp.csv" "${R32}_cmp.csv" <<'PY'
import collections, csv, sys
n = collections.Counter(r["verdict"] for f in sys.argv[1:] for r in csv.DictReader(open(f, newline="")))
print("compare.py verdicts: " + ", ".join("%d %s" % (n[k], k) for k in sorted(n)))
PY
python3 -I "$HERE/analysis/frontier.py" \
  --log "logs/pub16-h0.log:pp4pcp8-best@routing=natural,pp4pcp8-default@routing=natural" \
  "logs/pub32-h0.log:pp8pcp8-fubest@routing=uniform_random,pp4pcp16-fucubebest@routing=uniform_random" \
  --cmp "${R16}_cmp.csv" "${R32}_cmp.csv" --repeats first --plateau-pct 1 --tie-pct 1 \
  --md logs/frontier-v4.md --points-series qwen-38-max-prefill --points-out logs/frontier-v4-points.json \
  > logs/frontier-v4.txt
grep -A3 '^## Verdicts' logs/frontier-v4.md | tail -n +2 | grep .
P=$D/q38pb-points.json
rm -f "$P"
S='qwen-38-max-prefill-{wl}'
COMMON=(--commit "$RAN_COMMIT" --branch yinlin/q38-max-baseline --overlay-sha256 "$RAN_OVERLAY_SHA256"
  --points "$P")
NV=(--results "$R16-results.txt" --cmp "${R16}_cmp.csv" --watch logs/pub16-h0.log --source-job "$J16")
FP=(--results "$R32-results.txt" --cmp "${R32}_cmp.csv" --watch logs/pub32-h0.log --source-job "$J32")
mk() { python3 -I "$HERE/analysis/mk_points.py" "$@" "${COMMON[@]}" | sed 's/: qwen-38.*//'; }
mk "${NV[@]}" --select "pp4pcp8-best=$S-nvfp4-16c-pp4pcp8@routing=natural" --workloads w1 --concs 12,16,20,32
mk "${NV[@]}" --select "pp4pcp8-best=$S-nvfp4-16c-pp4pcp8@routing=natural" --workloads w2 --concs 5,10,12,16,20
mk "${FP[@]}" --select "pp8pcp8-fubest=$S-fp8-32c@routing=uniform_random" --workloads w1 --concs 20,32,48
mk "${FP[@]}" --select "pp8pcp8-fubest=$S-fp8-32c@routing=uniform_random" --workloads w2 --concs 10,20,32,48
fail=0
if cmp -s "$P" "$POINTS"; then
  echo "OK   $P is byte for byte the committed q38pb-points.json"
else
  echo "FAIL $P differs from the committed $POINTS"; fail=1
fi
python3 -I - logs/frontier-v4-points.json "$POINTS" <<'PY' || fail=1
import json, re, sys
chart = {(p["source_job"], p["arm"], p["workload"], p["c"]) for p in json.load(open(sys.argv[1]))}
pts = json.load(open(sys.argv[2]))["points"].values()
pub = {(p["provenance"]["source_job"], p["provenance"]["source_arm"],
        re.search(r"-(w[12])-", p["bench"]).group(1), p["metrics"]["concurrency"]) for p in pts}
if chart == pub:
    print("OK   the frontier's %d chart cells are the committed points' cells" % len(chart))
else:
    print("FAIL chart cells vs points: only in the frontier %s; only in the points %s"
          % (sorted(chart - pub), sorted(pub - chart)))
    sys.exit(1)
PY
exit "$fail"
