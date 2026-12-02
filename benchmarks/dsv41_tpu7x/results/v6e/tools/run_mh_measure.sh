#!/usr/bin/env bash
# v6e DP32/TP1/EP32 decode on 8 hosts: bring-up, then where-does-the-step-go measurements:
#   1. NIC counters idle vs under load (ICI or DCN for the cross-host collectives?)
#   2. step time vs tokens/rank (1, 8, 16, 32 seqs/rank)
#   3. torch/TPU profile of steady-state decode at 8 seqs/rank
set -uo pipefail
C=KUBE_CONTEXT
A=LOCAL_PATH
S=$A/scratch/v6e; W=$A/scratch/port/vtt-main; TAG=${TAG:-mh4}; OUT=$S/logs/$TAG; mkdir -p "$OUT"
k() { kubectl --context "$C" "$@"; }
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
P() { echo dsv41-v6e-d$1; }
RAW=https://raw.githubusercontent.com/vllm-project/vllm-torchtpu/cpk/dsv41-mh-decode-main/benchmarks/dsv41_tpu7x/public
MNBT=${MNBT:-192}; SEQS=${SEQS:-32}; SIZES=${SIZES:-[16, 64, 96, 192]}
B=/workspace/vllm-torchtpu/benchmarks/dsv41_tpu7x

k apply -f $S/pods_mh.yaml >/dev/null || { log "apply failed"; exit 2; }
k wait --for=condition=Ready pod -l role=v6e-decode --timeout=600s >/dev/null || { log "pods not ready"; exit 2; }
log "8 pods ready"
( cd $W && git diff --name-only df3f820493 | grep -vE "results/|README.md" | xargs tar czf /tmp/v6e_overlay.tgz ) || exit 2
for i in 0 1 2 3 4 5 6 7; do ( for f in /tmp/v6e_overlay.tgz $S/sanity.py $S/ckpt_watch.sh; do k cp $f $(P $i):/tmp/$(basename $f) >/dev/null 2>&1; done
  timeout 60 kubectl --context $C exec $(P $i) -- bash -c "curl -fsSL $RAW/bootstrap.sh -o /tmp/bootstrap.sh && (nohup setsid bash /tmp/bootstrap.sh > /dev/shm/bootstrap.log 2>&1 < /dev/null &)" ) & done; wait
t0=$SECONDS
while :; do sleep 30; n=0; for i in 0 1 2 3 4 5 6 7; do k exec $(P $i) -- tail -n1 /dev/shm/bootstrap.log 2>/dev/null | grep -q BOOTSTRAP_OK && n=$((n+1)); done
  [ $n = 8 ] && break; [ $((SECONDS-t0)) -gt 1800 ] && { log "bootstrap timeout ($n/8)"; exit 2; }; done
log "bootstrap done in $((SECONDS-t0))s"
HEAD=$(k get pod $(P 0) -o jsonpath='{.status.podIP}')
for i in 0 1 2 3 4 5 6 7; do
  cat > /tmp/mh_env_$i.sh <<EOF
export HOST_INDEX=$i NUM_HOSTS=8 HEAD_IP=$HEAD DP_LOCAL=4
export DSV41_TPU_GEN=v6e GPU_MEMORY_UTILIZATION=0.92
export DSPARK_TOKENS=5 MAX_NUM_SEQS=$SEQS MNBT=$MNBT COMPILE_SIZES='$SIZES'
export VLLM_DSV41_STREAMIDX_SCHED_GROUPS=0
export DSV41_EXTRA_SERVE_ARGS="--profiler-config '{\"profiler\":\"torch\",\"torch_profiler_dir\":\"/dev/shm/profiles\"}'"
${EXTRA_ENV:-}
EOF
  ( k cp /tmp/mh_env_$i.sh $(P $i):/tmp/mh_env.sh >/dev/null 2>&1
    timeout 60 kubectl --context $C exec $(P $i) -- bash -c "tar xzf /tmp/v6e_overlay.tgz -C /workspace/vllm-torchtpu; : > /dev/shm/mh_decode.log; (nohup setsid bash /tmp/ckpt_watch.sh > /dev/null 2>&1 < /dev/null &)" ) &
done; wait
for i in 0 1 2 3 4 5 6 7; do timeout 60 kubectl --context $C exec $(P $i) -- bash -c "(nohup setsid bash $B/scripts/mh/launch_dsv41_mh_decode.sh > /dev/shm/mh_launch.out 2>&1 < /dev/null &)"; [ $i = 0 ] && sleep 5; done
log "launched (head $HEAD)"; t0=$SECONDS
while :; do sleep 60
  h=$(k exec $(P 0) -- curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:9400/health 2>/dev/null)
  [ "$h" = 200 ] && break
  v=$(k exec $(P 0) -- bash -c 'ps -eo cmd | grep -c "[v]llm serve"' 2>/dev/null)
  [ "$v" = 0 ] && { log "server exited"; k exec $(P 0) -- cat /dev/shm/mh_decode.log > $OUT/d0_failed.log 2>/dev/null; exit 3; }
  [ $((SECONDS-t0)) -gt 4500 ] && { log "health timeout"; exit 3; }
done
log "healthy after $((SECONDS-t0))s"
k exec $(P 0) -- bash -c "cp $B/scripts/pd/pd_gates.py /tmp/pd_gates.py; cd /tmp && timeout 900 python3 -u /tmp/sanity.py 2>&1 | grep SANITY | cut -c1-300" > $OUT/sanity.txt 2>&1; log "sanity: $(grep -oE 'states=[0-9]+/50.*tau=[0-9.]+' $OUT/sanity.txt)"

# 1. NIC counters, idle then under a 32 seqs/rank load
sample() { k exec $(P $1) -- bash -c 'for n in /sys/class/net/*; do d=$(basename $n); [ "$d" = lo ] && continue; echo "$d $(cat $n/statistics/rx_bytes) $(cat $n/statistics/tx_bytes)"; done'; }
rate() { python3 - "$1" "$2" "$3" "$4" <<'EOF'
import sys
def parse(s): return {l.split()[0]: (int(l.split()[1]), int(l.split()[2])) for l in s.strip().splitlines() if len(l.split()) == 3}
x, y, dt = parse(sys.argv[2]), parse(sys.argv[3]), float(sys.argv[4])
r = {k: (round((y[k][0] - x[k][0]) / dt / 1e6, 1), round((y[k][1] - x[k][1]) / dt / 1e6, 1)) for k in y if k in x}
print(sys.argv[1], {k: v for k, v in r.items() if max(v) >= 0.1}, "MB/s (rx,tx)")
EOF
}
{ echo "-- idle 10 s"; a0=$(sample 0); a4=$(sample 4); sleep 10; b0=$(sample 0); b4=$(sample 4); rate host0 "$a0" "$b0" 10; rate host4 "$a4" "$b4" 10; } > $OUT/nic.txt 2>&1
k exec $(P 0) -- bash -c "(nohup setsid python3 -u $B/scripts/pd/x1_step_anatomy.py --decode http://127.0.0.1:9400 --ctx 2000 --out-len 768 --concs 1024 --dp 32 --k 5 --out /dev/shm/x1_nic.json > /dev/shm/x1_nic.log 2>&1 < /dev/null &)"
sleep 200
{ echo "-- under load (1024 conc, 32 seqs/rank), 20 s"; a0=$(sample 0); a4=$(sample 4); sleep 20; b0=$(sample 0); b4=$(sample 4); rate host0 "$a0" "$b0" 20; rate host4 "$a4" "$b4" 20; } >> $OUT/nic.txt 2>&1
log "nic: $(tail -n 2 $OUT/nic.txt | cut -c1-200 | tr '\n' ' ')"
for t in $(seq 1 40); do k exec $(P 0) -- bash -c 'ps -eo cmd | grep -c "[x]1_step_anatomy"' 2>/dev/null | grep -q '^0$' && break; sleep 30; done
k exec $(P 0) -- bash -c "grep '\[X1\]' /dev/shm/x1_nic.log; tail -n 2 /dev/shm/x1_nic.log | cut -c1-300" > $OUT/sweep_c1024.txt 2>&1

# 2. step time vs tokens/rank
k exec $(P 0) -- bash -c "timeout 2400 python3 -u $B/scripts/pd/x1_step_anatomy.py --decode http://127.0.0.1:9400 --ctx 2000 --out-len 384 --concs 32,256,512 --dp 32 --k 5 --out /dev/shm/x1_sweep.json > /dev/shm/x1_sweep.log 2>&1; grep '\[X1\]' /dev/shm/x1_sweep.log; tail -n 2 /dev/shm/x1_sweep.log | cut -c1-300" > $OUT/sweep.txt 2>&1
log "sweep: $(grep -c '\[X1\] conc' $OUT/sweep.txt) lines"

# 3. profile at 8 seqs/rank
k exec $(P 0) -- bash -c "cp $B/scripts/pd/x1_profile.py /tmp/x1_profile.py; cd /tmp && timeout 1500 python3 -u /tmp/x1_profile.py --conc 256 --ctx 2000 --out-len 384 --start-after 60 --dur 3 --tag c256 --dp 32 2>&1 | tail -n 30 | cut -c1-300" > $OUT/profile.txt 2>&1
for i in 0 4; do k exec $(P $i) -- bash -c 'cd /dev/shm && ls -la profiles_c256 profiles 2>/dev/null | head -20; tar czf /dev/shm/prof.tgz profiles_c256 profiles 2>/dev/null; ls -la /dev/shm/prof.tgz' > $OUT/profile_files_d$i.txt 2>&1; k cp $(P $i):/dev/shm/prof.tgz $OUT/prof_d$i.tgz >/dev/null 2>&1; done
log "profile: $(ls -la $OUT/prof_d*.tgz 2>/dev/null | awk '{print $5}' | xargs)"
for r in 1; do k exec $(P 0) -- cat /dev/shm/x1_sweep.json > $OUT/x1_sweep.json 2>/dev/null; done
k exec $(P 0) -- cat /dev/shm/mh_decode.log > $OUT/d0_decode.log 2>/dev/null
k exec $(P 4) -- cat /dev/shm/mh_decode.log > $OUT/d4_decode.log 2>/dev/null
log "MEASURE_DONE"
