#!/usr/bin/env bash
# v6e DP32/TP1/EP32 decode bring-up on 8 hosts of one 4x8 block, then sanity + a short sweep.
set -uo pipefail
C=KUBE_CONTEXT
A=LOCAL_PATH
S=$A/scratch/v6e; W=$A/scratch/port/vtt-main; OUT=$S/logs/mh3; mkdir -p "$OUT"
k() { kubectl --context "$C" "$@"; }
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
P() { echo dsv41-v6e-d$1; }
RAW=https://raw.githubusercontent.com/vllm-project/vllm-torchtpu/cpk/dsv41-mh-decode-main/benchmarks/dsv41_tpu7x/public
MNBT=${MNBT:-192}; SEQS=${SEQS:-32}; SIZES=${SIZES:-[16, 64, 192]}

k delete pod dsv41-v6e-dbg --ignore-not-found --wait=false >/dev/null 2>&1
k apply -f $S/pods_mh.yaml >/dev/null || { log "apply failed"; exit 2; }
k wait --for=condition=Ready pod -l role=v6e-decode --timeout=600s >/dev/null || { log "pods not ready"; exit 2; }
log "8 pods ready"
( cd $W && git diff --name-only df3f820493 | grep -vE "results/|README.md" | xargs tar czf /tmp/v6e_overlay.tgz ) || exit 2
for i in 0 1 2 3 4 5 6 7; do ( k cp /tmp/v6e_overlay.tgz $(P $i):/tmp/v6e_overlay.tgz >/dev/null 2>&1; k cp $S/sanity.py $(P $i):/tmp/sanity.py >/dev/null 2>&1; k cp $S/ckpt_watch.sh $(P $i):/tmp/ckpt_watch.sh >/dev/null 2>&1
  timeout 60 kubectl --context $C exec $(P $i) -- bash -c "curl -fsSL $RAW/bootstrap.sh -o /tmp/bootstrap.sh && (nohup setsid bash /tmp/bootstrap.sh > /dev/shm/bootstrap.log 2>&1 < /dev/null &)" ) & done; wait
t0=$SECONDS
while :; do sleep 30; n=0; for i in 0 1 2 3 4 5 6 7; do k exec $(P $i) -- tail -n1 /dev/shm/bootstrap.log 2>/dev/null | grep -q BOOTSTRAP_OK && n=$((n+1)); done
  [ $n = 8 ] && break; [ $((SECONDS-t0)) -gt 1800 ] && { log "bootstrap timeout ($n/8)"; exit 2; }; done
log "bootstrap done in $((SECONDS-t0))s"
HEAD=$(k get pod $(P 0) -o jsonpath='{.status.podIP}')
for i in 0 1 2 3 4 5 6 7; do ( timeout 60 kubectl --context $C exec $(P $i) -- bash -c "tar xzf /tmp/v6e_overlay.tgz -C /workspace/vllm-torchtpu && cat > /tmp/mh_env.sh <<EOF
export HOST_INDEX=$i NUM_HOSTS=8 HEAD_IP=$HEAD DP_LOCAL=4
export DSV41_TPU_GEN=v6e GPU_MEMORY_UTILIZATION=0.92
export DSPARK_TOKENS=5 MAX_NUM_SEQS=$SEQS MNBT=$MNBT COMPILE_SIZES='$SIZES'
export VLLM_DSV41_STREAMIDX_SCHED_GROUPS=0
EOF
: > /dev/shm/mh_decode.log; (nohup setsid bash /tmp/ckpt_watch.sh > /dev/null 2>&1 < /dev/null &)" ) & done; wait
L=/workspace/vllm-torchtpu/benchmarks/dsv41_tpu7x/scripts/mh/launch_dsv41_mh_decode.sh
for i in 0 1 2 3 4 5 6 7; do timeout 60 kubectl --context $C exec $(P $i) -- bash -c "(nohup setsid bash $L > /dev/shm/mh_launch.out 2>&1 < /dev/null &)"; [ $i = 0 ] && sleep 5; done
log "launched (head $HEAD)"; t0=$SECONDS
while :; do sleep 60
  h=$(k exec $(P 0) -- curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:9400/health 2>/dev/null)
  [ "$h" = 200 ] && break
  v=$(k exec $(P 0) -- bash -c 'ps -eo cmd | grep -c "[v]llm serve"' 2>/dev/null)
  [ "$v" = 0 ] && { log "server exited"; k exec $(P 0) -- cat /dev/shm/mh_decode.log > $OUT/d0_failed.log 2>/dev/null; exit 3; }
  [ $((SECONDS-t0)) -gt 4500 ] && { log "health timeout"; exit 3; }
done
log "healthy after $((SECONDS-t0))s"
k exec $(P 0) -- bash -c 'grep -m1 "Memory statistics" /dev/shm/mh_decode.log | grep -oE "total_hbm_used_gb=[0-9.]+GiB|total_hbm_avail_gb=[0-9.]+GiB" | xargs; ls /dev/shm/ckpt_deleted; free -g | sed -n 2p' > $OUT/mem.txt 2>&1
k exec $(P 0) -- bash -c 'cd /tmp && timeout 900 python3 -u /tmp/sanity.py 2>&1 | grep SANITY | cut -c1-400' > $OUT/sanity1.txt 2>&1; log "sanity1: $(grep -oE 'states=[0-9]+/50.*tau=[0-9.]+' $OUT/sanity1.txt)"
k exec $(P 0) -- bash -c 'cd /tmp && timeout 900 python3 -u /tmp/sanity.py 2>&1 | grep SANITY | cut -c1-400' > $OUT/sanity2.txt 2>&1; log "sanity2: $(grep -oE 'states=[0-9]+/50.*tau=[0-9.]+' $OUT/sanity2.txt)"
B=/workspace/vllm-torchtpu/benchmarks/dsv41_tpu7x
for rep in 1 2; do
  k exec $(P 0) -- bash -c "cp $B/scripts/pd/pd_gates.py /tmp/pd_gates.py; timeout 1500 python3 -u $B/scripts/pd/x1_step_anatomy.py --decode http://127.0.0.1:9400 --ctx ${CTX:-2000} --out-len ${OUTLEN:-256} --concs ${CONCS:-256,1024} --dp 32 --k 5 --out /dev/shm/sweep_rep$rep.json > /dev/shm/sweep_rep$rep.log 2>&1; grep '\[X1\]' /dev/shm/sweep_rep$rep.log; tail -n 3 /dev/shm/sweep_rep$rep.log | cut -c1-300" > $OUT/sweep_rep$rep.txt 2>&1
  log "sweep rep$rep: $(grep -c '\[X1\] conc' $OUT/sweep_rep$rep.txt) lines"
done
k exec $(P 0) -- cat /dev/shm/mh_decode.log > $OUT/d0_decode.log 2>/dev/null
log "MH3_DONE"
