#!/bin/bash
# One PD AgentX run on Cloud DevKit from this checkout's HEAD: K_P P workbenches (v7x-8) and one
# D workbench, AgentX through the proxy for AGENTX_SECONDS, results in ./pd-<name>/ and scored.
# Run on a host where `cdk` and `gcloud` work (the CDK VM), from a vllm-torchtpu checkout:
#
#   bash scripts/dsv41_bench/cdk/pd_run.sh <name>
#
# Env (defaults reproduce the README baseline):
#   RECIPE          workbench recipe as registered (README.md here)  shyhuang-dsv41-workbench
#   IMAGE           image, pinned by digest                           the baseline digest below
#   CLUSTER         cdk cluster (its nodes must allow MEM)            cloud-tpu-shared-capacity-cdk
#   MEM             pod memory: above 900Gi a full node dies first     900Gi
#   AGENTX_SECONDS  measured window                                   3600
#   P_USERS         AgentX users on the one P host (see p_task.sh)    800
#   K_P             P hosts; the first drives (proxy, client)         1
#   CLIENT_POD      1: the proxy and client get a host of their own   0
#                   (no P there; not scored), so they never squeeze P
#   D_TOPO          ep8: D on a v7x-8; dp16: D on a v7x-16 (the       ep8
#                   RECIPE-dp16 workbench, d16.env)
#   K_D             D workbenches (dp16); each gets its own proxy, client  1
#                   and 1/K_D of the P ranks. SYS_USERS and SYS_SLOTS are
#                   per D, and each D's point is scored on its share
#   PHASES          p_task.sh phases; SYS_USERS, SYS_SLOTS set its    smoke 1a
#                   system phase 2, scored on all P and D chips;
#                   gsm8k measures accuracy, never with a timed phase
#   P_JOB, D_JOB    reuse ready workbenches (P_JOB: the driving host;  ""
#                   D_JOB: up to K_D of them); too old ones are replaced
#   PEER_JOBS       reuse ready workbenches as the other P hosts      ""
#   D_PRELOAD       requests a D rank holds beyond SYS_SLOTS, whose KV  2
#                   it pulls while they wait for a slot (dp16)
#   D_LATE          1: the proxy takes a D slot only once P answered  1
#   D_AFFINITY      1: the proxy prefers the D rank caching the prefix 1
#   P_API_SERVERS, D_API_SERVERS  API server processes per P host / on D 8, 16
#   BACKEND_KEEPALIVE 1: the proxy reuses pooled P/D connections, which  0
#                   pins load to the few API servers that accepted them
#   P_RANKS         "<first> <count>": the only P ranks the proxy uses  "" = all
#                   (PROXY_P_RANKS); SYS_CHIPS then scores their share  4 x K_P + D's
#   API_TIMING      1: P and D API servers log per-request timing       0
#   D_STREAM_INTERVAL tokens per D stream chunk (first and last are sent  16
#                   at once); every chunk costs the proxy a relay
#   D_TAP           1: D records its expert routing (probes/d_tap); not a   ""
#                   timing run
#   D_TRACE_AT      seconds into an AgentX level at which D traces 20   ""
#                   live steps on every rank (dp16; in D's profile/;
#                   serving stalls ~1 min, so not for a scored run)
#   P_TRACE_AT      the same for the first P host (in its profile/)     ""
#   CDK, TAGS       cdk command and job tags                          cdk, workbench
# Only committed code runs (git archive HEAD): commit a change before measuring it.
set -euo pipefail
name=${1:?usage: pd_run.sh <name>}
RECIPE=${RECIPE:-shyhuang-dsv41-workbench}
IMAGE=${IMAGE:-us-central1-docker.pkg.dev/cloud-tpu-inference-test/vllm-tpu-rdna/vllm-torchtpu-dsv41-int@sha256:75b1fa611ea23893ac52124d897152ca9bb523cd2e3772b6ad70b396104d26f0}
CLUSTER=${CLUSTER:-cloud-tpu-shared-capacity-cdk} MEM=${MEM:-900Gi} AGENTX_SECONDS=${AGENTX_SECONDS:-3600} P_USERS=${P_USERS:-800} CDK=${CDK:-cdk} TAGS=${TAGS:-workbench}
K_P=${K_P:-1} K_D=${K_D:-1} D_TOPO=${D_TOPO:-ep8} PHASES=${PHASES:-smoke 1a} SYS_USERS=${SYS_USERS:-570} SYS_SLOTS=${SYS_SLOTS:-11}
case $D_TOPO in
  ep8) D_RECIPE=$RECIPE D_TASK=d_ep8.sh D_CHIPS=4 D_PRELOAD=0 ;;
  dp16) D_RECIPE=$RECIPE-dp16 D_TASK=d16_task.sh D_CHIPS=8 D_PRELOAD=${D_PRELOAD:-2} ;;
  *) echo "D_TOPO is ep8 or dp16" >&2; exit 2 ;;
esac
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel); head=$(git -C "$repo" rev-parse --short=10 HEAD)
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
git -C "$repo" archive HEAD | { mkdir -p "$work/tree"; tar -x -C "$work/tree"; }
log() { echo "$(date -u +%FT%TZ) [pd_run $name] $*"; }

create() {  # create <recipe> <pod memory>: a workbench job mapping this HEAD; prints its id
  # The task limit covers P's whole life: <= 180 min for D to get a slice and start, then the window and 90 min.
  $CDK job create "$1" -t "$TAGS" --cluster "$CLUSTER" \
    --map-dir "$work/tree:slice:/workspace/vllm-torchtpu" IMAGE="$IMAGE" TASK_TIMEOUT_S=$(( AGENTX_SECONDS + 16200 )) MEM="$2" 2>&1 \
    | awk '/successfully created/{print $2}'
}
prefix() {  # prefix <job>: output prefix of its newest ready pod (a reclaimed pod restarts under a new one)
  gcloud storage ls -l "gs://cloud-devkit/jobs/$1/outputs/**/ready" 2>/dev/null \
    | awk '$3 ~ /^gs:/{print $2, $3}' | sort | tail -1 | awk '{sub(/\/ready$/, "", $2); print $2}' || true
}
ready() {  # ready <job>: wait for its pod, <= 180 min with the time in the cluster queue, while the job lives
  local i p; for i in $(seq 1080); do
    p=$(prefix "$1"); [[ -n $p ]] && { echo "$p"; return; }
    (( i % 6 )) || [[ -z $(ended "$1") ]] || break
    sleep 10
  done
  log "workbench $1 ended or not ready after 180 min" >&2; exit 1
}
is_d16() { [[ $D_TOPO == dp16 && " ${ds[*]} " == *" $1 "* ]]; }  # is_d16 <job>: a v7x-16 D
inbox() {  # inbox <job>: where its pods take tasks (a v7x-16's two pods share the job's)
  local p; if is_d16 "$1"; then p="gs://cloud-devkit/jobs/$1"; else p=$(ready "$1") || exit 1; fi
  echo "$p/inbox"
}
queued_after() {  # queued_after <job>: another run's task waits or runs there (sent or started, no rc, not cancelled)
  gcloud storage ls "gs://cloud-devkit/jobs/$1/**" 2>/dev/null | awk -v own="$name-" '
    match($0, /\/inbox\/[^\/]*\.(tar|cancel)$/) {t = substr($0, RSTART + 7); e = t; sub(/.*\./, "", e); sub(/\.[a-z]*$/, "", t)
      if (e == "tar") open[t]; else over[t]; next}
    match($0, /\/outbox\/[^\/]+\//) {t = substr($0, RSTART + 8, RLENGTH - 9); open[t]; if ($0 ~ /\/outbox\/[^\/]+\/rc$/) over[t]}
    END {for (t in open) if (!(t in over) && index(t, own) != 1) f = 1; exit !f}'
}
submit() {  # submit <inbox> <task> <command>: the pod runs <command> in this HEAD with OUT=outbox/<task>
  mkdir -p "$work/$2"; ln -sfn "$work/tree" "$work/$2/tree"
  printf 'set -o pipefail\n%s\n' "$3" > "$work/$2/run.sh"
  tar -C "$work/$2" -chf "$work/$2.tar" tree run.sh
  # The pod skips a task that has a .cancel mark: one left by an earlier run of this name must go.
  gcloud storage rm -q "$1/$2.cancel" 2>/dev/null || true
  gcloud storage cp -q "$work/$2.tar" "$1/$2.tar"
}

# cdk kills a job 12 h after it starts (job create --active-deadline-seconds, default 43200): a
# reused workbench must outlive the servers' cold start (~25 min), the window and the drain (~20 min).
lives() {  # lives <job>: created recently enough to outlive this run
  local c; c=$($CDK job list -o json | python3 -c "import json,sys; print(next((j['create_time'] for j in json.load(sys.stdin) if j['id'] == sys.argv[1]), ''))" "$1")
  [[ -n $c ]] && (( $(date -d "$c" +%s) + 43200 > $(date +%s) + AGENTX_SECONDS + 5400 ))
}
ended() {  # ended <job>...: those that are over, in one line
  $CDK job list -o json 2>/dev/null | python3 -c "import json,sys; print(*(j['id'] for j in json.load(sys.stdin) if j['id'] in sys.argv[1:] and j.get('complete_time')))" "$@" 2>/dev/null || true
}
stop_tasks() {  # cancel every task of this run
  local i t tasks=("$PP/inbox/$name-p" "${d_inbox[@]/%//$name-d}")
  for i in "${!peers[@]}"; do tasks+=("${peer_inbox[i]}/$name-p$i"); done
  for t in "${tasks[@]}"; do echo | gcloud storage cp -q - "$t.cancel"; done
}
reusable() {  # reusable <job>...: those that outlive this run, in one line
  local j ok=(); for j in "$@"; do if lives "$j"; then ok+=("$j"); else log "not reusing $j: its 12 h limit ends within this run" >&2; fi; done
  echo "${ok[*]}"
}
P_JOB=$(reusable ${P_JOB:-}); read -ra peers <<< "$(reusable ${PEER_JOBS:-})"; read -ra ds <<< "$(reusable ${D_JOB:-})"

created=()
[[ -n ${P_JOB:-} ]] || { P_JOB=$(create "$RECIPE" "$MEM"); created+=("$P_JOB"); }
while (( ${#ds[@]} < K_D )); do j=$(create "$D_RECIPE" 900Gi); [[ -n $j ]] || break; ds+=("$j"); created+=("$j"); done
CLIENT_POD=${CLIENT_POD:-0}; n_peers=$(( K_P - 1 + CLIENT_POD ))
while (( ${#peers[@]} < n_peers )); do j=$(create "$RECIPE" "$MEM"); [[ -n $j ]] || break; peers+=("$j"); created+=("$j"); done
[[ -n $P_JOB && ${#ds[@]} == "$K_D" && ${#peers[@]} == "$n_peers" ]] || { log "job create failed"; exit 1; }
log "HEAD $head, P $P_JOB ${peers[*]}, D ${ds[*]} ($D_TOPO), image ${IMAGE##*@}, cluster $CLUSTER"
outbox() { echo "gs://cloud-devkit/jobs/$1/outputs/**/outbox/$2"; }  # outbox <job> <task>
done_glob=$(outbox "$P_JOB" "$name-p")/done
# A reused workbench keeps an earlier run's outbox under the same task names: its rc, done and
# d_addr would end this run before it starts.
for j in "$P_JOB" "${ds[@]}" "${peers[@]}"; do gcloud storage rm -r -q "$(outbox "$j" "$name-*")" 2>/dev/null || true; done
# Synthetic acceptance keeps drafts the model would reject: right for timing, wrong for answers.
spec=
[[ " $PHASES " != *" gsm8k "* ]] || spec="SPECULATIVE_CONFIG='"'{"method":"dspark","num_speculative_tokens":5,"model":"gs://cloud-devkit/ckpt/hf/deepseek-ai/DeepSeek-V4.1-Flash","draft_sample_method":"probabilistic","enable_adaptive_verification":false}'"' "
d_cmd="${spec}SYS_SLOTS=$SYS_SLOTS D_PRELOAD=$D_PRELOAD D_TAP=${D_TAP:-} D_TRACE_AT=${D_TRACE_AT:-} API_SERVERS=${D_API_SERVERS:-16} API_TIMING=${API_TIMING:-0} STREAM_INTERVAL=${D_STREAM_INTERVAL:-16} P_DONE_GLOB='$done_glob' bash scripts/dsv41_bench/probes/$D_TASK"
d_inbox=() d_globs=
for i in "${!ds[@]}"; do
  d_inbox[i]=$(inbox "${ds[$i]}"); submit "${d_inbox[i]}" "$name-d" "$d_cmd"
  d_globs+="$(outbox "${ds[$i]}" "$name-d")/pd/d_addr "
done
peer_globs= peer_inbox=()
peer_cmd="${spec}API_SERVERS=${P_API_SERVERS:-8} API_TIMING=${API_TIMING:-0} PHASES=serve P_DONE_GLOB='$done_glob' bash scripts/dsv41_bench/probes/p_task.sh"
for i in "${!peers[@]}"; do
  peer_inbox[i]=$(inbox "${peers[$i]}"); submit "${peer_inbox[i]}" "$name-p$i" "$peer_cmd"
  peer_globs+="$(outbox "${peers[$i]}" "$name-p$i")/p_addr "
done
PP=$(ready "$P_JOB")
submit "$PP/inbox" "$name-p" "${spec}P_TRACE_AT=${P_TRACE_AT:-} D_TRACE_AT=${D_TRACE_AT:-} API_SERVERS=${P_API_SERVERS:-8} API_TIMING=${API_TIMING:-0} AGENTX_SECONDS=$AGENTX_SECONDS P_USERS=$P_USERS PHASES='$PHASES' \
P_SERVE=$(( 1 - CLIENT_POD )) GSM_SPLIT=${GSM_SPLIT:-test} GSM_PASSES=${GSM_PASSES:-10} D_PRELOAD=$D_PRELOAD D_LATE=${D_LATE:-1} D_AFFINITY=${D_AFFINITY:-1} BACKEND_KEEPALIVE=${BACKEND_KEEPALIVE:-0} SYS_USERS='$SYS_USERS' SYS_SLOTS=$SYS_SLOTS SYS_CHIPS=${SYS_CHIPS:-$(( (4 * K_P + D_CHIPS * K_D) / K_D ))} P_RANKS='${P_RANKS:-}' P_PEER_GLOBS='$peer_globs' \
D_ADDR_GLOB='$d_globs' bash scripts/dsv41_bench/probes/p_task.sh"
log "queued; P and D start within ~25 min, then $PHASES"
for _ in $(seq 1800); do  # <= 5 h
  gcloud storage cat "$PP/outbox/$name-p/rc" > /dev/null 2>&1 && break
  [[ $(prefix "$P_JOB") == "$PP" ]] || { log "P pod restarted (reclaimed); rerun"; exit 1; }
  # A server ended before the client did (rc != 0): the others would wait hours for its address.
  # Stop them; the workbenches stay up for reuse.
  servers=(); for j in "${ds[@]}"; do servers+=("$(outbox "$j" "$name-d")"); done
  for i in "${!peers[@]}"; do servers+=("$(outbox "${peers[$i]}" "$name-p$i")"); done
  for o in "${servers[@]}"; do
    gcloud storage cat "$o/rc" 2>/dev/null | grep -qv '^0$' || continue
    stop_tasks; log "server failed: $o has its log; reuse with P_JOB=$P_JOB PEER_JOBS='${peers[*]}' D_JOB='${ds[*]}'"; exit 1
  done
  # A pod killed for memory (or a job deleted by hand) leaves no rc.
  gone=$(ended "$P_JOB" "${peers[@]}" "${ds[@]}")
  [[ -z $gone ]] || { stop_tasks; log "server failed: job $gone ended without a result; see its events with job desc"; exit 1; }
  # A reclaimed v7x-8 pod restarts with an empty inbox (a v7x-16's is the job's): hand it its
  # task again; the driving P waits for peers and D long enough for one restart.
  for i in "${!peers[@]}"; do
    j=$(prefix "${peers[$i]}")/inbox
    [[ $j != /inbox && $j != "${peer_inbox[i]}" ]] && { log "P host $i restarted; task resubmitted"; peer_inbox[i]=$j; submit "$j" "$name-p$i" "$peer_cmd"; }
  done
  if [[ $D_TOPO == ep8 ]]; then
    for i in "${!ds[@]}"; do
      j=$(prefix "${ds[$i]}")/inbox
      [[ $j != /inbox && $j != "${d_inbox[i]}" ]] && { log "D $i restarted; task resubmitted"; d_inbox[i]=$j; submit "$j" "$name-d" "$d_cmd"; }
    done
  fi
  sleep 10
done
out="$PWD/pd-$name"; mkdir -p "$out"
gcloud storage cp -r -q "$PP/outbox/$name-p/*" "$out/"
for j in "${created[@]}"; do
  if is_d16 "$j"; then i="gs://cloud-devkit/jobs/$j/inbox"; else p=$(prefix "$j"); i=${p:+$p/inbox}; fi
  [[ -n $i ]] || continue
  if queued_after "$j"; then log "kept $j: another run queued on it"; else echo | gcloud storage cp -q - "$i/release"; fi
done
cat "$out/verdict" "$out"/d[0-9]/verdict 2>/dev/null | grep -E 'smoke|window|MISS|PASS|GSM8K' || true
[[ " $PHASES " == *" 1a "* ]] && python3 "$repo/scripts/dsv41_bench/probes/pd_score.py" "$out/1a"
log "results in $out"
[[ " $PHASES " != *" 2 "* || $D_TOPO != dp16 ]] || python3 "$repo/scripts/dsv41_bench/cdk/pd_check.py" "$out"  # the exit status
