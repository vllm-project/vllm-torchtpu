#!/bin/bash
# One PD AgentX run on Cloud DevKit from this checkout's HEAD: P and D on two v7x-8 workbenches,
# AgentX 800 users through the proxy for AGENTX_SECONDS, results in ./pd-<name>/ and scored.
# Run on a host where `cdk` and `gcloud` work (the CDK VM), from a vllm-torchtpu checkout:
#
#   bash scripts/dsv41_bench/cdk/pd_run.sh <name>
#
# Env (defaults reproduce the README baseline):
#   RECIPE          workbench recipe as registered (README.md here)  shyhuang-dsv41-workbench
#   IMAGE           image, pinned by digest                           the baseline digest below
#   CLUSTER         cdk cluster; empty = cdk's default                ""
#   MEM             pod memory; empty = the recipe's 900Gi            ""
#   AGENTX_SECONDS  measured window                                   3600
#   P_USERS         AgentX users on the one P host (see p_task.sh)    800
#   P_JOB, D_JOB    reuse ready workbenches instead of creating two   ""
#   CDK, TAGS       cdk command and job tags                          cdk, workbench
# Only committed code runs (git archive HEAD): commit a change before measuring it.
set -euo pipefail
name=${1:?usage: pd_run.sh <name>}
RECIPE=${RECIPE:-shyhuang-dsv41-workbench}
IMAGE=${IMAGE:-us-central1-docker.pkg.dev/cloud-tpu-inference-test/vllm-tpu-rdna/vllm-torchtpu-dsv41-int@sha256:75b1fa611ea23893ac52124d897152ca9bb523cd2e3772b6ad70b396104d26f0}
CLUSTER=${CLUSTER:-} MEM=${MEM:-} AGENTX_SECONDS=${AGENTX_SECONDS:-3600} P_USERS=${P_USERS:-800} CDK=${CDK:-cdk} TAGS=${TAGS:-workbench}
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel); head=$(git -C "$repo" rev-parse --short=10 HEAD)
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
git -C "$repo" archive HEAD | { mkdir -p "$work/tree"; tar -x -C "$work/tree"; }
log() { echo "$(date -u +%FT%TZ) [pd_run $name] $*"; }

create() {  # create <role>: a workbench job mapping this HEAD; prints its id
  $CDK job create "$RECIPE" -t "$TAGS" ${CLUSTER:+--cluster "$CLUSTER"} \
    --map-dir "$work/tree:slice:/workspace/vllm-torchtpu" IMAGE="$IMAGE" TASK_TIMEOUT_S=10800 ${MEM:+MEM="$MEM"} 2>&1 \
    | awk '/successfully created/{print $2}'
}
prefix() {  # prefix <job>: output prefix of its newest ready pod (a reclaimed pod restarts under a new one)
  gcloud storage ls -l "gs://cloud-devkit/jobs/$1/outputs/**/ready" 2>/dev/null \
    | awk '$3 ~ /^gs:/{print $2, $3}' | sort | tail -1 | awk '{sub(/\/ready$/, "", $2); print $2}' || true
}
ready() {  # ready <job>: wait <= 60 min for the pod
  local p; for _ in $(seq 360); do p=$(prefix "$1"); [[ -n $p ]] && { echo "$p"; return; }; sleep 10; done
  log "workbench $1 not ready after 60 min" >&2; exit 1
}
submit() {  # submit <prefix> <task> <command>: the pod runs <command> in this HEAD with OUT=outbox/<task>
  mkdir -p "$work/$2"; ln -sfn "$work/tree" "$work/$2/tree"
  printf 'set -o pipefail\n%s\n' "$3" > "$work/$2/run.sh"
  tar -C "$work/$2" -chf "$work/$2.tar" tree run.sh
  gcloud storage cp -q "$work/$2.tar" "$1/inbox/$2.tar"
}

created=()
[[ -n ${P_JOB:-} ]] || { P_JOB=$(create P); created+=("$P_JOB"); }
[[ -n ${D_JOB:-} ]] || { D_JOB=$(create D); created+=("$D_JOB"); }
[[ -n $P_JOB && -n $D_JOB ]] || { log "job create failed"; exit 1; }
log "HEAD $head, P $P_JOB, D $D_JOB, image ${IMAGE##*@}, cluster ${CLUSTER:-default}"
PP=$(ready "$P_JOB"); DP=$(ready "$D_JOB")
submit "$DP" "$name-d" "P_DONE_GLOB='gs://cloud-devkit/jobs/$P_JOB/outputs/**/outbox/$name-p/done' bash scripts/dsv41_bench/probes/d_ep8.sh"
submit "$PP" "$name-p" "AGENTX_SECONDS=$AGENTX_SECONDS P_USERS=$P_USERS PHASES='smoke 1a' D_ADDR_GLOB='gs://cloud-devkit/jobs/$D_JOB/outputs/**/outbox/$name-d/pd/d_addr' bash scripts/dsv41_bench/probes/p_task.sh"
log "queued; P startup ~6 min, D ~35 min, then smoke and the ${AGENTX_SECONDS} s window"
for _ in $(seq 1440); do  # <= 4 h
  gcloud storage cat "$PP/outbox/$name-p/rc" > /dev/null 2>&1 && break
  [[ $(prefix "$P_JOB") == "$PP" ]] || { log "P pod restarted (reclaimed); rerun"; exit 1; }
  sleep 10
done
out="$PWD/pd-$name"; mkdir -p "$out"
gcloud storage cp -r -q "$PP/outbox/$name-p/*" "$out/"
for j in "${created[@]}"; do p=$(prefix "$j"); [[ -n $p ]] && echo | gcloud storage cp -q - "$p/inbox/release"; done
grep -E 'smoke|window|MISS|PASS' "$out/verdict" || true
python3 "$repo/scripts/dsv41_bench/probes/pd_score.py" "$out"
log "results in $out"
