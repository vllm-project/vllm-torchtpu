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
# mockrun.sh NAME [KEY=VALUE ...]: local dry run of host 0 of a q38pb-prefill job (no TPU, no vLLM, no torch_tpu).
# Renders MOCK_RECIPE (default q38pb-prefill; q38-prefill-nvfp4 / q38-prefill-fp8 take no KEY=VALUE) with `cdk
# recipe render` from the cdk-recipes checkout Q38PB_RECIPES (which holds these recipes), takes the container script,
# rewrites its absolute paths (/root, /workspace, /tmp, /dev/shm) into a scratch root, shortens sleeps, makes the
# server pattern unique, then runs it as host 0 with mocks first on PATH: vllm (test/mock/vllm), pip (stub packages
# named after the wheels), getent (every host -> ::1, so the one local host answers for all hosts' state). The tools,
# models, overlay and gate list come from the map-dir Q38PB_MAPDIR (make_mapdir.sh; the wheels are replaced by empty
# files of the same names); the plan / gate / client / steady / summary / placement code is the real one. The image
# source is `git archive IMAGE_SRC_REV src` (default 33c2fc151, main's commit of the STACK=main image); fake
# dist-infos give vllm 0.34.0+empty and jax / jaxlib (FAKE_JAX, default 0.12.0). The slice (4 or 8 hosts) is the
# recipe's (SLICE=; presets fix it). Q38PB_CDK / Q38PB_CDK_FLAGS as in launch.sh. The image source comes from the
# vllm-torchtpu clone Q38PB_REPO (default: the clone holding this script). Needs cdk, gcc (a stub LD_PRELOAD
# library), python3 with numpy, transformers and PyYAML, curl. Scratch root: Q38PB_MOCK_ROOT (default
# ${TMPDIR:-/tmp})/q38pb-mock-NAME.
# Exit status: the script's when it fails; else 3 when a cell or an arm did not run as planned (a RESULT line
# without gate=ok, no RESULT line, no ALL_ARMS_DONE, or ARM_SKIPPED / ARM_GATE_FAIL / ARM_PLACEMENT_FAIL /
# ARM_BOOT_FAILED / ARM_ABORTED / SERVER_EXITED / STOP_TIMEOUT / GATE_FAIL / STEADY_ERR / FATAL: the last line
# counts them); 0 otherwise.
# MOCK_SEED_PLACEMENT=1 seeds the placement map a previous arm would leave (4 hosts: worker z-planes 3,1,0,2 as in
# a 2x2x4 job; 8 hosts: worker w at y-block w%2, z w/2), so NODE_ORDER=auto arms take a suggested order.
# Other hosts' placement and state: every host name resolves to ::1, so host 0's state server answers for all hosts; a
# fake-hosts loop writes each other worker's placement record (place-a<BOOT>-w<i>) next to host 0's as soon as host 0
# records its own for a boot, and each other worker's state (state-w<i>): host 0's, "stopped BOOT" MOCK_STOP_LAG=S
# seconds late (default 0), so host 0's waits for every host to stop are tested; MOCK_WORKER's (below) its own.
# MOCK_PLACEMENT="IDS0 IDS1 ..." (one comma-separated chip list per worker, worker order) gives every
# worker its chips (worker 0's go to the mock server as MOCK_HOST_IDS); without it every worker repeats host 0's chips
# (a map placement.py refuses, so a NODE_ORDER=auto arm with stages of several hosts is skipped). The presets
# default to the dashboard jobs' placement (their PLACEMENT lines): q38-prefill-nvfp4 "0,1,2,3 4,5,6,7 8,9,10,11
# 12,13,14,15", q38-prefill-fp8 "24,25,26,27 20,21,22,23 4,5,6,7 28,29,30,31 0,1,2,3 16,17,18,19 8,9,10,11
# 12,13,14,15"; MOCK_PLACEMENT= (empty) turns that off. MOCK_READY_S=S delays the mock API's readiness (the
# boot-time placement check needs the chips before the arm is ready, as on TPU). MOCK_PLACEMENT_R1 (same form, worker
# 0 as in MOCK_PLACEMENT) is the other workers' placement in an arm's restart (boot K r1), e.g. a placement that moved.
# MOCK_PORT_OFFSET=N (0, 100, ..., 900 or 3000, 3100, ..., 3900) moves the API / phase / state ports (18000 / 17000 /
# 17001) by N, so dry runs with different offsets can run side by side (a worker instance takes 18050+N / 17051+N).
# MOCK_WORKER=W also runs the rendered script as worker W (log q38pb-mock-NAME-wW/run.log) against host 0's phase
# server: it derives its node ranks (the plan's order, or order-a<BOOT> from the phase server for auto arms and
# restarts) and starts / stops its headless mock servers with every boot; host 0 reads its real state.
# Lint: each `A && B || C` line means "C unless A and B" (SC2015); the single-quoted bash -c programs expand
# their own arguments (SC2016); overlay names are plain (SC2012).
# shellcheck disable=SC2012,SC2015,SC2016
set -u
NAME=${1:?name}; shift
HERE=$(cd "$(dirname "$0")/.." && pwd)
M=${Q38PB_MAPDIR:?Set Q38PB_MAPDIR to a map-dir (make_mapdir.sh)}
RECIPES=${Q38PB_RECIPES:?Set Q38PB_RECIPES to the cdk-recipes checkout holding the q38pb recipes}
RECIPE=${MOCK_RECIPE:-q38pb-prefill}
F=${Q38PB_MOCK_ROOT:-${TMPDIR:-/tmp}}/q38pb-mock-$NAME
STACK=main; REPO=${Q38PB_REPO:-$(git -C "$HERE" rev-parse --show-toplevel 2>/dev/null)}
git -C "${REPO:-/nonexistent}" cat-file -e "${IMAGE_SRC_REV:-33c2fc151}^{commit}" 2>/dev/null \
  || { echo "mockrun.sh needs a vllm-torchtpu clone holding ${IMAGE_SRC_REV:-33c2fc151} (the image's source;" \
    "git fetch origin main): run this copy from such a clone or set Q38PB_REPO=<clone>"; exit 1; }
if [ -z "${MOCK_PLACEMENT+x}" ]; then
  case "$RECIPE" in
    q38-prefill-nvfp4) MOCK_PLACEMENT="0,1,2,3 4,5,6,7 8,9,10,11 12,13,14,15" ;;
    q38-prefill-fp8) MOCK_PLACEMENT="24,25,26,27 20,21,22,23 4,5,6,7 28,29,30,31 0,1,2,3 16,17,18,19 8,9,10,11 12,13,14,15" ;;
  esac
  [ -z "${MOCK_PLACEMENT:-}" ] || echo "MOCK_PLACEMENT: the dashboard job's placement for $RECIPE ($MOCK_PLACEMENT)"
fi
read -r -a FLAGS <<< "${Q38PB_CDK_FLAGS:-}"
rm -rf "$F"; mkdir -p "$F"/{root/inputs,workspace/vllm-torchtpu,tmp,out,shm,bin,lib,fakesite}
# render: the preset recipes fix every input; q38pb-prefill gets the map-dir's (like launch.sh; MOCK_NHOST=8 picks
# SLICE=2x4x4, MOCK_MODELS reorders MODELS)
I=/root/inputs
RARGS=()
case "$RECIPE" in
  q38pb-prefill)
    case "${MOCK_NHOST:-4}" in 4) RS=4x4 ;; 8) RS=2x4x4 ;; *) echo "MOCK_NHOST 4 or 8"; exit 1 ;; esac
    OVN=$(cd "$M/overlay" && ls src-q38pf-*.tgz | head -1)
    WH=$(cd "$M/wheel" && for w in *.whl; do printf '%s ' "$I/wheel/$w"; done)
    RARGS=(SLICE="$RS" STACK=main OVERLAY="$I/overlay/$OVN" WHEELS="${WH% }"
      MODELS="${MOCK_MODELS:-$I/model/dummy-92L-nvfp4.tgz $I/model/dummy-92L-fp8.tgz}" TOOLS="$I/tools") ;;
esac
(cd /tmp && CDK_ROOT_DIR="$RECIPES" "${Q38PB_CDK:-cdk}" recipe render "${FLAGS[@]}" --cluster cdk-tpu-exos "$RECIPE" \
  "${RARGS[@]}" "$@") > "$F/render.yaml" || { echo "render failed"; exit 1; }
read -r NH TOPO < <(python3 -I -c "
import sys, yaml
js = list(yaml.safe_load_all(open(sys.argv[1])))[0]
c = js['spec']['replicatedJobs'][0]['template']['spec']['template']['spec']['containers'][0]
s = c['args'][0]
open(sys.argv[2], 'w').write(s[s.index('set -o pipefail'):])
env = {e['name']: e.get('value') for e in c.get('env', [])}
print(env['Q38PB_NHOST'], env['Q38PB_SLICE_TOPOLOGY'])
" "$F/render.yaml" "$F/script.orig.sh") || { echo "cannot read the rendered job"; exit 1; }
WH_NAMES=$(seq -s, 0 $((NH - 1)) | sed 's/[0-9]\+/h&/g')
PL=(); read -r -a PL <<< "${MOCK_PLACEMENT:-}"; PL1=(); read -r -a PL1 <<< "${MOCK_PLACEMENT_R1:-}"
[ -z "${MOCK_PLACEMENT:-}" ] || [ "${#PL[@]}" = "$NH" ] || { echo "MOCK_PLACEMENT needs $NH chip lists, got ${#PL[@]}"; exit 1; }
[ -z "${MOCK_PLACEMENT_R1:-}" ] || { [ "${#PL1[@]}" = "$NH" ] && [ "${PL1[0]}" = "${PL[0]:-}" ]; } \
  || { echo "MOCK_PLACEMENT_R1 needs $NH chip lists and worker 0's chips of MOCK_PLACEMENT"; exit 1; }
PO=${MOCK_PORT_OFFSET:-0}
case "$PO" in *[!0-9]*|'') echo "MOCK_PORT_OFFSET must be 0, 100, ..., 900 or 3000, ..., 3900"; exit 1 ;; esac
{ [ $((PO % 100)) = 0 ] && { [ "$PO" -lt 1000 ] || { [ "$PO" -ge 3000 ] && [ "$PO" -lt 4000 ]; }; }; } \
  || { echo "MOCK_PORT_OFFSET must be 0, 100, ..., 900 or 3000, ..., 3900"; exit 1; }
LAG=${MOCK_STOP_LAG:-0}; case "$LAG" in *[!0-9]*|'') echo "MOCK_STOP_LAG must be a number of seconds"; exit 1 ;; esac
# inputs: the map-dir, wheels as empty files of the same names (the mock pip reads names only)
cp -r "$M/overlay" "$M/model" "$M/tools" "$F/root/inputs/"
mkdir -p "$F/root/inputs/wheel"; for w in "$M"/wheel/*.whl; do : > "$F/root/inputs/wheel/$(basename "$w")"; done
VLLM_V=0.34.0+empty; JAX_V=${FAKE_JAX:-0.12.0}
git -C "$REPO" archive "${IMAGE_SRC_REV:-33c2fc151}" src | tar -x -C "$F/workspace/vllm-torchtpu"
cp "$HERE"/test/mock/{vllm,pip,getent} "$F/bin/"
echo 'int q38pb_mock_preload;' > "$F/lib/e.c" && gcc -shared -fPIC -o "$F/lib/exos_ipv6_preload.so" "$F/lib/e.c"
mkdir -p "$F/fakesite/vllm"; echo 'raise ImportError("dry run: no vLLM")' > "$F/fakesite/vllm/__init__.py"
for nv in "vllm $VLLM_V" "jax $JAX_V" "jaxlib $JAX_V"; do
  n=${nv% *}; v=${nv#* }; mkdir -p "$F/fakesite/$n-$v.dist-info"
  printf 'Metadata-Version: 2.1\nName: %s\nVersion: %s\n' "$n" "$v" > "$F/fakesite/$n-$v.dist-info/METADATA"
done
# rewrite for the scratch root
rewrite() {  # rewrite ROOT TAG API_PORT STATE_PORT: $ROOT/script.sh from $F/script.orig.sh (phase port: host 0's)
  local R=$1 T=$2 AP=$3 SP=$4
  sed -e "s#/root/#$R/root/#g" -e "s#/workspace/vllm-torchtpu#$R/workspace/vllm-torchtpu#g" -e "s#/tmp/#$R/tmp/#g" \
      -e "s#/dev/shm/torch_tpu_cache#$R/shm/torch_tpu_cache#g" \
      -e "s#^echo 'import sys; sys.path.insert(0, \"$R/root/wheel-site\")' > .*#: dry run: no .pth#" \
      -e "s#^export PYTHONPATH=\(.*\)#export PYTHONPATH=\1:$R/root/wheel-site:$R/fakesite#" \
      -e "s#SERVE_RE=\"bin/vll\"\"m serve|VLL\"\"M::|Engine\"\"Core\"#SERVE_RE=\"mock-$T/bin/vll\"\"m serve\"#" \
      -e 's#sleep 60#sleep 1#g; s#sleep 30#sleep 1#g; s#sleep 10#sleep 1#g; s#sleep 20#sleep 1#g' \
      -e "s#^API_PORT=18000; PHASE_PORT=17000; STATE_PORT=17001\$#API_PORT=$AP; PHASE_PORT=$((17000 + PO)); STATE_PORT=$SP#" \
      "$F/script.orig.sh" > "$R/script.sh"
  grep -q "^API_PORT=$AP; PHASE_PORT=$((17000 + PO)); STATE_PORT=$SP\$" "$R/script.sh" || { echo "port rewrite failed"; return 1; }
  grep -q ": dry run: no .pth" "$R/script.sh" && grep -q "SERVE_RE=\"mock-$T/" "$R/script.sh" || { echo "rewrite failed"; return 1; }
  ! grep -nE "(^|[^a-z0-9/._-])/(root|workspace|tmp)/" "$R/script.sh" | grep -v "$R" | grep -v '/tmp/workspace' || { echo "unrewritten paths above"; return 1; }
  bash -n "$R/script.sh"
}
rewrite "$F" "$NAME" $((18000 + PO)) $((17001 + PO)) || exit 1
# MOCK_WORKER=W: also run the script as worker W (its own scratch root mock-NAME-wW, inputs shared, own copies of the
# mocks so each instance's server pattern matches only its own servers) against host 0's phase server; its state
# server (17051 + offset) is not read by host 0, whose state server answers for every host.
MW=${MOCK_WORKER:-}; FW=""
if [ -n "$MW" ]; then
  [ "$MW" -ge 1 ] && [ "$MW" -lt "$NH" ] || { echo "MOCK_WORKER must be 1..$((NH - 1))"; exit 1; }
  FW=$F-w$MW; rm -rf "$FW"; mkdir -p "$FW"/{root,tmp,out,shm,bin}
  ln -s "$F/root/inputs" "$FW/root/inputs"; ln -s "$F/workspace" "$FW/workspace"; ln -s "$F/fakesite" "$FW/fakesite"
  cp "$F"/bin/* "$FW/bin/"
  rewrite "$FW" "$NAME-w$MW" $((18050 + PO)) $((17051 + PO)) || exit 1
fi
if [ "${MOCK_SEED_PLACEMENT:-0}" = 1 ]; then
  if [ "$NH" = 4 ]; then printf '0 12,13,14,15\n1 4,5,6,7\n2 0,1,2,3\n3 8,9,10,11\n' > "$F/tmp/placement.map"
  else for w in $(seq 0 7); do b=$((4 * (w % 2) + 8 * (w / 2))); echo "$w $b,$((b + 1)),$((b + 2)),$((b + 3))"; done > "$F/tmp/placement.map"; fi
  echo seed > "$F/tmp/placement.arm"
fi
echo "dry run $NAME (STACK=$STACK) in $F"
XENV=()
[ -n "${MOCK_PLACEMENT:-}" ] && XENV+=(MOCK_HOST_IDS="${PL[0]}")
[ -n "${MOCK_READY_S:-}" ] && XENV+=(MOCK_READY_S="$MOCK_READY_S")
fake_hosts() {  # the other workers' placement records for every boot host 0 records, and their states
  local f b w s0 sv last="" since=0
  while :; do
    for f in "$F"/tmp/st/place-a*-w0; do
      [ -e "$f" ] || continue
      b=${f%-w0}
      for w in $(seq 1 $((NH - 1))); do
        [ -e "$b-w$w" ] && continue
        if [ -n "${MOCK_PLACEMENT_R1:-}" ] && [ "${b%r1}" != "$b" ]; then echo "${PL1[$w]}" > "$b-w$w.tmp"
        elif [ -n "${MOCK_PLACEMENT:-}" ]; then echo "${PL[$w]}" > "$b-w$w.tmp"
        else cp "$f" "$b-w$w.tmp"; fi
        mv "$b-w$w.tmp" "$b-w$w"
      done
    done
    s0=$(cat "$F/tmp/st/state-w0" 2>/dev/null)
    if [ -n "$s0" ]; then
      [ "$s0" = "$last" ] || { last=$s0; since=$(date +%s); }
      for w in $(seq 1 $((NH - 1))); do
        if [ "$w" = "$MW" ]; then sv=$(cat "$FW/tmp/st/state-w$MW" 2>/dev/null)
        elif [ "${s0#stopped }" != "$s0" ] && [ $(( $(date +%s) - since )) -lt "$LAG" ]; then continue
        else sv=$s0; fi
        [ -n "$sv" ] && [ "$(cat "$F/tmp/st/state-w$w" 2>/dev/null)" != "$sv" ] || continue
        echo "$sv" > "$F/tmp/st/state-w$w.tmp" && mv "$F/tmp/st/state-w$w.tmp" "$F/tmp/st/state-w$w"
      done
    fi
    sleep 0.5
  done
}
fake_hosts & FHPID=$!
trap 'kill "$FHPID" 2>/dev/null' EXIT
# Own session, so the state / phase servers and every other child go with it; inherited TPU_PP_LAZY_PUSH and
# MOE_REQUANTIZE_BLOCK_SIZE check that the script drops / overrides / unsets them.
env -i HOME="$HOME" PATH="$F/bin:$PATH" LANG=C.UTF-8 TPU_WORKER_ID=0 JOBSET_JOB_INDEX=0 EXOS_POOL_PLATFORM=ghostfish \
  LD_PRELOAD="$F/lib/exos_ipv6_preload.so" Q38PB_NHOST="$NH" Q38PB_SLICE_TOPOLOGY="$TOPO" Q38PB_IMAGE=mock-image \
  JS_NAME=mockjs TPU_WORKER_HOSTNAMES="$WH_NAMES" TPU_ACCELERATOR_TYPE=tpu7x-$((NH * 8)) CDK_OUTPUT_DIR="$F/out" MOCK_STACK="$STACK" \
  TPU_PP_LAZY_PUSH=1 MOE_REQUANTIZE_BLOCK_SIZE=999 "${XENV[@]}" \
  setsid bash -c 'exec timeout "$1" bash "$2"' _ "${MOCK_TIMEOUT:-1500}" "$F/script.sh" > "$F/run.log" 2>&1 &
SID=$!
WID=""
if [ -n "$MW" ]; then
  MWID=(); [ -n "${MOCK_PLACEMENT:-}" ] && MWID=(MOCK_HOST_IDS="${PL[$MW]}")
  env -i HOME="$HOME" PATH="$FW/bin:$PATH" LANG=C.UTF-8 TPU_WORKER_ID="$MW" JOBSET_JOB_INDEX="$MW" EXOS_POOL_PLATFORM=ghostfish \
    LD_PRELOAD="$F/lib/exos_ipv6_preload.so" Q38PB_NHOST="$NH" Q38PB_SLICE_TOPOLOGY="$TOPO" Q38PB_IMAGE=mock-image \
    JS_NAME=mockjs TPU_WORKER_HOSTNAMES="$WH_NAMES" TPU_ACCELERATOR_TYPE=tpu7x-$((NH * 8)) CDK_OUTPUT_DIR="$FW/out" MOCK_STACK="$STACK" \
    TPU_PP_LAZY_PUSH=1 MOE_REQUANTIZE_BLOCK_SIZE=999 "${MWID[@]}" \
    setsid bash -c 'exec timeout "$1" bash "$2"' _ "${MOCK_TIMEOUT:-1500}" "$FW/script.sh" > "$FW/run.log" 2>&1 &
  WID=$!
fi
wait $SID; rc=$?
if [ -n "$WID" ]; then
  for _ in $(seq 1 60); do kill -0 "$WID" 2>/dev/null || break; sleep 1; done
  kill -TERM -- -"$WID" 2>/dev/null; sleep 1; kill -KILL -- -"$WID" 2>/dev/null
  pkill -9 -f "mock-$NAME-w$MW/bin/vllm serve" 2>/dev/null
fi
kill "$FHPID" 2>/dev/null; wait "$FHPID" 2>/dev/null
kill -TERM -- -$SID 2>/dev/null; sleep 1; kill -KILL -- -$SID 2>/dev/null
pkill -9 -f "mock-$NAME/bin/vllm serve" 2>/dev/null
# Did every arm and cell run as planned?
cells=$(grep -c ' h0 RESULT ' "$F/run.log"); okc=$(grep ' h0 RESULT ' "$F/run.log" | grep -cE ' gate=ok( |$)')
ev='ARM_SKIPPED|ARM_GATE_FAIL|ARM_PLACEMENT_FAIL|ARM_BOOT_FAILED|ARM_ABORTED|SERVER_EXITED|STOP_TIMEOUT|GATE_FAIL'
ev+='|STEADY_ERR|FATAL'
events=$(grep -oE " h0 ($ev)" "$F/run.log" | sort | uniq -c | awk '{printf "%s%s=%s", (NR > 1 ? " " : ""), $3, $1}')
done_=$(grep -c ' h0 ALL_ARMS_DONE' "$F/run.log")
echo "cells=$cells gate_ok=$okc all_arms_done=$done_${events:+ events: $events}"
if [ "$rc" = 0 ] && { [ "$cells" = 0 ] || [ "$okc" != "$cells" ] || [ "$done_" = 0 ] || [ -n "$events" ]; }; then
  echo "NOT_AS_PLANNED: see the lines above in the log"; rc=3
fi
echo "rc=$rc log=$F/run.log${FW:+ worker_log=$FW/run.log}"
exit "$rc"
