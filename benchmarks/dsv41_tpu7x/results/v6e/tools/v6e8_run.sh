#!/usr/bin/env bash
# One 8-chip v6e spot pod (no checkpoint): set up, then run CMD in the pod. Retries on spot preemption.
# Usage: v6e8_run.sh <tag> '<command run in /workspace/vllm-torchtpu>' [file to copy to /tmp ...]
set -uo pipefail
C=KUBE_CONTEXT
A=LOCAL_PATH
S=$A/scratch/v6e; W=$A/scratch/port/vtt-main; P=dsv41-v6e-smoke
TAG=$1; CMD=$2; shift 2; OUT=$S/logs/$TAG.out
RAW=https://raw.githubusercontent.com/vllm-project/vllm-torchtpu/cpk/dsv41-mh-decode-main/benchmarks/dsv41_tpu7x/public
k() { kubectl --context "$C" "$@"; }
ready() { [ "$(k get pod $P -o jsonpath='{.status.phase}' 2>/dev/null)" = Running ] && k exec $P -- test -f /dev/shm/SETUP_DONE 2>/dev/null; }
setup() {
  k delete pod $P --ignore-not-found --wait=true >/dev/null 2>&1
  k apply -f $S/pod_smoke.yaml >/dev/null || return 1
  k wait --for=condition=Ready pod/$P --timeout=600s >/dev/null || return 1
  timeout 60 kubectl --context $C exec $P -- bash -c "curl -fsSL $RAW/bootstrap.sh | sed -e '/^# 4. Checkpoint/,/^DSV41_HF_REPO/d' -e '/^n=\$(ls/d' -e '/checkpoint incomplete/d' > /tmp/bootstrap_nockpt.sh; (nohup setsid bash -c 'bash /tmp/bootstrap_nockpt.sh && pip install -q pytest >/dev/null 2>&1; touch /dev/shm/SETUP_DONE' > /dev/shm/bootstrap.log 2>&1 < /dev/null &)" || return 1
  for _ in $(seq 1 40); do sleep 10; k exec $P -- test -f /dev/shm/SETUP_DONE 2>/dev/null && return 0; done; return 1
}
for attempt in 1 2 3 4 5 6; do
  ready || setup || { echo "[v6e8] setup failed (attempt $attempt)"; sleep 30; continue; }
  ( cd $W && git diff --name-only df3f820493 | grep -vE "results/|README.md" | xargs tar czf /tmp/v6e_overlay.tgz )
  k cp /tmp/v6e_overlay.tgz $P:/tmp/v6e_overlay.tgz >/dev/null 2>&1
  for f in "$@"; do k cp "$f" $P:/tmp/$(basename "$f") >/dev/null 2>&1; done
  k exec $P -- bash -c "pkill -9 -f '^VLLM::' 2>/dev/null; tar xzf /tmp/v6e_overlay.tgz -C /workspace/vllm-torchtpu && cd /workspace/vllm-torchtpu && export PYTHONPATH=/workspace/vllm:/workspace/vllm-torchtpu/src VLLM_TPU_SC_LANES=8 VLLM_TPU_SC_TILE_WORDS=65536 && $CMD" > "$OUT" 2>&1; rc=$?
  if [ $rc = 137 ] || ! k get pod $P >/dev/null 2>&1 || [ "$(k get pod $P -o jsonpath='{.status.phase}')" != Running ]; then echo "[v6e8] pod lost (attempt $attempt, rc=$rc)"; continue; fi
  echo "[v6e8] done rc=$rc (attempt $attempt)"; exit $rc
done
echo "[v6e8] gave up"; exit 1
