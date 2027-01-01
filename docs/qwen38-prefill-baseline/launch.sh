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

# launch.sh PRESET|SLICE [KEY=VALUE ...]: one job of the q38pb recipes (Qwen3.8 92-layer dummy prefill runs of
# vllm-torchtpu on one Exos tpu7x slice) on the map-dir Q38PB_MAPDIR (make_mapdir.sh writes it), after the local
# checks below.
#   PRESET = q38-prefill-nvfp4 (4x4) or q38-prefill-fp8 (2x4x4): that preset recipe, which fixes every value of the
#     dashboard points. KEY=VALUE may only give the values it leaves open (BOOT_TIMEOUT, PROF, PROF_CONC, PROF_N,
#     PROF_DELAY, PROF_S, AUTO_ORDER_FALLBACK, RUNNER_GROUP, RUNNER_GROUP_ID) or repeat a fixed one.
#   SLICE = 4x4 or 2x4x4: a q38pb-prefill job. KEY=VALUE are the recipe's values (ARMS=..., CONCS=..., STACK=...;
#     q38pb-prefill.libsonnet); launch.sh sets OVERLAY, WHEELS, MODELS and TOOLS from the map-dir. STACK=main
#     (default; the map-dir's src-q38pf-*.tgz, which make_mapdir.sh writes) or b78 (an older stack's
#     src-q38pb-*.tgz, which make_mapdir.sh does not write); exactly one overlay of the stack must be there. MODELS:
#     SLICE=4x4 ships the NVFP4 model only (FP8 experts do not fit 16 chips; an arm with MODEL=dummy-92L-fp8 adds it
#     for LAYERS<=46 proxies), SLICE=2x4x4 ships FP8 then NVFP4 (the first is the default arm model and the client
#     tokenizer).
# Both render the recipe first (`cdk recipe render`), so a value the recipe refuses, or a cdk-recipes checkout that
# is too old, stops here; every map-dir file the rendered job names must exist.
#
# Environment (no defaults unless given):
#   Q38PB_MAPDIR        the map-dir (required)
#   Q38PB_RECIPES       the cdk-recipes checkout holding the q38pb recipes and their recipes.yml entries (required;
#                       from 2026-12-17 or later, see README.md)
#   Q38PB_REPO          the vllm-torchtpu clone for the local overlay gate (default: the clone holding this script)
#   Q38PB_CDK           the cdk command (default cdk)
#   Q38PB_CDK_FLAGS     extra flags your cdk setup needs after every subcommand
#   Q38PB_CDK_ENV       environment assignments that select the creating account, e.g. CDK_AS=<second user>
#   Q38PB_CDK_USER      that account's cdk user, for listing its jobs (cdk job list -u)
#   Q38PB_OTHER_CDK_ENV, Q38PB_OTHER_CDK_USER
#                       a second account whose Exos jobs share the slices (optional); see the 2x4x4 rule below
#   Q38PB_MAPDIR_HOST, Q38PB_MAPDIR_REMOTE
#                       when cdk job create runs on another host (for example a cdk VM your cdk wrapper uses):
#                       rsync the map-dir to HOST:REMOTE first and pass REMOTE to --map-dir
#   Q38PB_TAGS          job tags, comma-separated
#   Q38PB_LEDGER        file that gets one line per created job (default ./q38pb-jobs.txt)
#   PENDING_TIMEOUT     the job's queue-wait limit in seconds (default 21600)
# Examples (Q38PB_MAPDIR=~/q38pb-map Q38PB_RECIPES=~/cloud-devkit-recipes exported):
#   ./launch.sh q38-prefill-nvfp4
#   ./launch.sh 4x4 ARMS='pp4pcp8@best@TPU_PP_STEP_FLOOR=1@CONCS=8,16'
#
# Refuses (exit 2):
#   - while a q38pb job of either account is queued or running on the same slice, or on a slice it cannot tell
#     (one job per pool size; cdk stores each job's map-dir at create time, so re-building the map-dir does not
#     touch a created job);
#   - on SLICE=2x4x4, when the other account (Q38PB_OTHER_CDK_ENV) runs a job on the 2x4x4 (or on a slice it cannot
#     tell) and this account runs none there: under Kueue fair share a job queued on one account may preempt the
#     other account's running job, so queue behind it on the same account. ALLOW_CROSS_ACCOUNT=1 overrides.
# Stops (exit 1) when the render fails, a map-dir file is missing, or the overlay gate fails locally: tools/ovgate.py
# on `git archive IMAGE_SRC_COMMIT src` (the rendered job's image source) against the overlay and the stack's gate
# list, the check the container makes after the queue wait. SKIP_LOCAL_OVGATE=1 skips the gate (and needs no clone).
# A job's slice comes from the SLICE= of its create command (cdk job desc), else from its host count (4 -> 4x4,
# 8 -> 2x4x4). Appends the created job id and arguments to Q38PB_LEDGER (times PST).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
TARGET=${1:?PRESET (q38-prefill-nvfp4 or q38-prefill-fp8) or SLICE (4x4 or 2x4x4)}; shift
case "$TARGET" in
  q38-prefill-nvfp4) RECIPE=$TARGET; SLICE=4x4 ;;
  q38-prefill-fp8) RECIPE=$TARGET; SLICE=2x4x4 ;;
  4x4|2x4x4) RECIPE=q38pb-prefill; SLICE=$TARGET ;;
  *) echo "the first argument is a PRESET (q38-prefill-nvfp4 or q38-prefill-fp8) or a SLICE (4x4 or 2x4x4)"; exit 1 ;;
esac
M=${Q38PB_MAPDIR:?Set Q38PB_MAPDIR to the map-dir (make_mapdir.sh)}
RECIPES=${Q38PB_RECIPES:?Set Q38PB_RECIPES to the cdk-recipes checkout holding the q38pb recipes}
[ -f "$RECIPES/recipes.yml" ] || { echo "no recipes.yml in $RECIPES"; exit 1; }
grep -q "^- name: $RECIPE\$" "$RECIPES/recipes.yml" \
  || { echo "$RECIPES/recipes.yml has no $RECIPE entry (README.md, step 2)"; exit 1; }
M=$(cd "$M" && pwd) || exit 1
CDK=${Q38PB_CDK:-cdk}
read -r -a FLAGS <<< "${Q38PB_CDK_FLAGS:-}"
LEDGER=${Q38PB_LEDGER:-$PWD/q38pb-jobs.txt}
I=/root/inputs
for a in "$@"; do
  case "$a" in
    SLICE=*|OVERLAY=*|WHEELS=*|MODELS=*|TOOLS=*)
      [ "$RECIPE" != q38pb-prefill ] || { echo "$a is set by launch.sh"; exit 1; } ;;
    *=*) ;;
    *) echo "not KEY=VALUE: $a"; exit 1 ;;
  esac
done
cdk_as() {  # cdk_as LABEL ARGS...: cdk with the account of LABEL (me / other)
  local label=$1 envs; shift
  if [ "$label" = other ]; then envs=${Q38PB_OTHER_CDK_ENV:-}; else envs=${Q38PB_CDK_ENV:-}; fi
  local -a E; read -r -a E <<< "$envs"
  env -u CDK_PROFILE -u CDK_AS "${E[@]}" "$CDK" "$@"
}
# The job's values: a preset fixes them; for q38pb-prefill they come from the map-dir.
ARGS=()
if [ "$RECIPE" = q38pb-prefill ]; then
  STACK=""
  for a in "$@"; do case "$a" in STACK=*) STACK=${a#STACK=} ;; esac; done
  # The recipe's own default stack is b78; launch.sh passes STACK=main unless the job gives one.
  [ -n "$STACK" ] || { STACK=main; ARGS+=(STACK=main); }
  case "$STACK" in
    main) OVP=src-q38pf ;;
    b78) OVP=src-q38pb ;;
    *) echo "STACK must be main or b78"; exit 1 ;;
  esac
  OVS=$(cd "$M/overlay" && ls "$OVP"-*.tgz 2>/dev/null)
  [ "$(printf '%s\n' "$OVS" | grep -c .)" = 1 ] \
    || { echo "STACK=$STACK needs exactly one $M/overlay/$OVP-*.tgz, found: ${OVS:-none}"; exit 1; }
  WHEELS=$(cd "$M/wheel" && for w in *.whl; do printf '%s ' "$I/wheel/$w"; done)
  if [ "$SLICE" = 4x4 ]; then
    # 16-chip jobs carry the FP8 checkpoint only for reduced-layer arms (LAYERS<=46; the planner checks the fit).
    MODELS="$I/model/dummy-92L-nvfp4.tgz"
    case " $* " in *MODEL=dummy-92L-fp8*) MODELS="$MODELS $I/model/dummy-92L-fp8.tgz" ;; esac
  else MODELS="$I/model/dummy-92L-fp8.tgz $I/model/dummy-92L-nvfp4.tgz"; fi
  ARGS+=(SLICE="$SLICE" OVERLAY="$I/overlay/$OVS" WHEELS="${WHEELS% }" MODELS="$MODELS" TOOLS="$I/tools")
fi
# Render the job as it would be created, then read back its inputs, stack and image source.
RENDER=$(mktemp)
if ! (cd "$RECIPES" && CDK_ROOT_DIR=$RECIPES cdk_as me recipe render "${FLAGS[@]}" --cluster cdk-tpu-exos "$RECIPE" \
    "${ARGS[@]}" "$@") > "$RENDER" 2>&1 </dev/null; then
  echo "refused: cdk recipe render $RECIPE failed:"; grep -m3 -E 'ERROR|rror:' "$RENDER" || tail -5 "$RENDER"
  rm -f "$RENDER"; exit 1
fi
rv() { sed -n "s/^ *$1='\([^']*\)'\$/\1/p" "$RENDER" | head -1; }
R_OVERLAY=$(rv OVERLAY); R_WHEELS=$(rv WHEELS); R_MODELS=$(rv MODELS); R_TOOLS=$(rv TOOLS)
R_STACK=$(rv STACK); IMG_SRC=$(rv IMAGE_SRC_COMMIT)
rm -f "$RENDER"
missing=""
for p in $R_OVERLAY $R_WHEELS $R_MODELS $R_TOOLS; do
  case "$p" in "$I"/*) [ -e "$M/${p#"$I"/}" ] || missing+=" ${p#"$I"/}" ;; *) missing+=" $p(not under $I)" ;; esac
done
if [ -z "$R_OVERLAY" ] || [ -z "$R_TOOLS" ] || [ -z "$IMG_SRC" ]; then
  echo "refused: cannot read OVERLAY / TOOLS / IMAGE_SRC_COMMIT from the rendered $RECIPE"; exit 1
fi
[ -z "$missing" ] || { echo "refused: $RECIPE needs these files in $M:$missing (make_mapdir.sh writes them)"; exit 1; }
OVS=$(basename "$R_OVERLAY")
case "$R_STACK" in main) OVD=expected_ovdiff.main.txt ;; b78) OVD=expected_ovdiff.txt ;; *) echo "STACK=$R_STACK?"; exit 1 ;; esac
[ -f "$M/tools/$OVD" ] || { echo "STACK=$R_STACK needs $M/tools/$OVD (make_mapdir.sh writes it)"; exit 1; }
if [ "${SKIP_LOCAL_OVGATE:-0}" != 1 ]; then
  # The container's overlay gate, run here before the queue wait: the image source tree vs the overlay vs the list.
  REPO=${Q38PB_REPO:-$(git -C "$HERE" rev-parse --show-toplevel 2>/dev/null)}
  git -C "${REPO:-/nonexistent}" cat-file -e "$IMG_SRC^{commit}" 2>/dev/null \
    || { echo "the local overlay gate needs a vllm-torchtpu clone holding $IMG_SRC (git fetch origin main):" \
      "run this copy from such a clone or set Q38PB_REPO=<clone> (SKIP_LOCAL_OVGATE=1 skips the gate)"; exit 1; }
  G=$(mktemp -d); mkdir -p "$G/img" "$G/ov"
  git -C "$REPO" -c core.fsmonitor=false archive "$IMG_SRC" src | tar -x -C "$G/img" \
    && tar --no-same-owner -xzf "$M/overlay/$OVS" -C "$G/ov" \
    && python3 -I "$M/tools/ovgate.py" "$G/img" "$G/ov" "$M/tools/$OVD" > "$G/gate.log" 2>&1; rc=$?
  gl=$(tail -1 "$G/gate.log" 2>/dev/null); rm -rf "$G"
  [ "$rc" = 0 ] || { echo "refused: the overlay gate fails locally for STACK=$R_STACK ($OVS vs tools/$OVD on" \
    "$IMG_SRC): ${gl:-no gate output}"; exit 1; }
  echo "local overlay gate: $gl ($OVS vs tools/$OVD on ${IMG_SRC:0:9})"
fi
# cdk map-dir uploads of this size worked; larger ones were never tried.
[ "$(du -sm "$M" | cut -f1)" -lt 300 ] || { echo "map-dir over 300 MB"; exit 1; }
find "$M" -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null
# Active jobs of this account (and of the other one): LABEL JOB RECIPE STATE STATUS CREATED CLUSTER.
active=$("$HERE/active_jobs.sh" me) || { echo "cannot list active jobs"; exit 1; }
if [ -n "${Q38PB_OTHER_CDK_ENV:-}${Q38PB_OTHER_CDK_USER:-}" ]; then
  active+=$'\n'$(Q38PB_CDK_ENV=${Q38PB_OTHER_CDK_ENV:-} Q38PB_CDK_USER=${Q38PB_OTHER_CDK_USER:-} \
    "$HERE/active_jobs.sh" other) || { echo "cannot list the other account's active jobs"; exit 1; }
fi
job_slice() {  # job_slice LABEL JOB [RECIPE]: a preset fixes its slice, so its recipe name tells it
  case "${3:-}" in q38-prefill-nvfp4) echo 4x4; return ;; q38-prefill-fp8) echo 2x4x4; return ;; esac
  local d s n
  d=$(cdk_as "$1" job desc "${FLAGS[@]}" "$2" 2>/dev/null </dev/null) || { echo '?'; return; }
  s=$(printf '%s\n' "$d" | sed -n 's/^cmd: //p' | grep -oE '(^| )SLICE=[^ ]+' | head -1 | sed 's/.*SLICE=//')
  [ -n "$s" ] && { echo "$s"; return; }
  n=$(printf '%s\n' "$d" | grep -cE "^  - name: $2-")
  case "$n" in 4) echo 4x4 ;; 8) echo 2x4x4 ;; *) echo '?' ;; esac
}
# Active Exos (and q38pb) jobs: LABEL JOB RECIPE STATUS SLICE. A status other than InQueue (Running) holds a slice.
exos=$(echo "$active" | awk 'NF >= 7 && ($7 == "cdk-tpu-exos" || $3 ~ /q38pb|q38-prefill/) {print $1, $2, $3, $5}' \
  | while read -r acct job recipe st; do echo "$acct $job $recipe $st $(job_slice "$acct" "$job" "$recipe")"; done)
[ -n "$exos" ] && { echo "active Exos jobs (account job recipe status slice):"; echo "$exos"; }
busy=$(echo "$exos" | awk -v s="$SLICE" '$3 ~ /q38pb|q38-prefill/ && ($5 == s || $5 == "?")')
[ -z "$busy" ] || { echo "refused: a q38pb job is active on SLICE=$SLICE (or on a slice not known):"; echo "$busy"; exit 2; }
if [ "$SLICE" = 2x4x4 ]; then
  theirs=$(echo "$exos" | awk '$1 == "other" && $4 != "InQueue" && ($5 == "2x4x4" || $5 == "?")')
  mine=$(echo "$exos" | awk '$1 == "me" && $4 != "InQueue" && $5 == "2x4x4"')
  if [ -n "$theirs" ] && [ -z "$mine" ]; then
    if [ "${ALLOW_CROSS_ACCOUNT:-0}" = 1 ]; then
      echo "WARNING (ALLOW_CROSS_ACCOUNT=1): the other account runs on the 2x4x4 (or on a slice not known):"
      echo "$theirs"
    else
      echo "refused: the other account runs a job on the 2x4x4 (or on a slice not known) and this one runs none"
      echo "there; queue behind it on that account, or set ALLOW_CROSS_ACCOUNT=1:"; echo "$theirs"; exit 2
    fi
  fi
fi
MAPDIR=$M
if [ -n "${Q38PB_MAPDIR_HOST:-}" ]; then
  MAPDIR=${Q38PB_MAPDIR_REMOTE:?Set Q38PB_MAPDIR_REMOTE with Q38PB_MAPDIR_HOST}
  rsync -a --delete "$M/" "$Q38PB_MAPDIR_HOST:$MAPDIR/" || { echo "rsync to $Q38PB_MAPDIR_HOST failed"; exit 1; }
fi
TAGS=(); [ -n "${Q38PB_TAGS:-}" ] && TAGS=(--tags "$Q38PB_TAGS")
OUTF=$(mktemp)
(cd "$RECIPES" && CDK_ROOT_DIR=$RECIPES cdk_as me job create "${FLAGS[@]}" "${TAGS[@]}" --cluster cdk-tpu-exos \
  --pending-timeout-seconds "${PENDING_TIMEOUT:-21600}" --map-dir "$MAPDIR:server:$I" "$RECIPE" "${ARGS[@]}" "$@") 2>&1 \
  | tee "$OUTF"
rc=${PIPESTATUS[0]}
JOB=$(grep -oE 'j-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}' "$OUTF" | head -1); rm -f "$OUTF"
if [ "$rc" != 0 ] || [ -z "$JOB" ]; then echo "job create failed (rc=$rc, job=${JOB:-none}); nothing recorded"; exit 1; fi
ARGQ=""; [ $# = 0 ] || ARGQ=$(printf '%q ' "$@")
echo "$JOB $RECIPE SLICE=$SLICE ${ARGQ}overlay=$OVS, created" \
  "$(TZ=America/Los_Angeles date '+%F %H:%M %Z')" >> "$LEDGER"
echo "recorded $JOB in $LEDGER"
