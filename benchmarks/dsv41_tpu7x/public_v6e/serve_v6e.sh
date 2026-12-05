#!/usr/bin/env bash
# In-pod launcher wrapper for DeepSeek-V4.1-Flash DP32/TP1/EP32 decode on 8x ct6e-standard-4t (32 TPU v6e chips).
#
# Required env:
#   HOST_INDEX (0..7; 0 is head), HEAD_IP (pod IP of d0)
# Optional env:
#   MODE=bitexact (default; bit-exact high throughput, no accuracy eval needed)
#       |lowlat   (bit-exact low-concurrency latency, cap=256 / MNBT=384)
#       |maxspeed (opt-in VLLM_TPU_MOE_FP4_B11=1; fastest, requires accuracy eval before production default)
set -euo pipefail
: "${HOST_INDEX:?set HOST_INDEX=0..7}" "${HEAD_IP:?set HEAD_IP to d0 pod IP}"
MODE="${MODE:-bitexact}"
B=/workspace/vllm-torchtpu/benchmarks/dsv41_tpu7x
K="$B/public_v6e"

case "$MODE" in
  bitexact)
    CAP=512; MNBT=768; SEQS=128; SIZES='[16, 48, 96, 192, 384, 512, 768]'
    EXTRA_LINES="export VLLM_DSV41_CSA_FUSED_MAX_TOKENS=768 VLLM_TPU_MOE_FP4_B11=0"
    ;;
  lowlat)
    CAP=256; MNBT=384; SEQS=64; SIZES='[16, 48, 96, 192, 256, 384]'
    EXTRA_LINES="export VLLM_TPU_MOE_FP4_B11=0"
    ;;
  maxspeed)
    CAP=512; MNBT=768; SEQS=128; SIZES='[16, 48, 96, 192, 384, 512, 768]'
    EXTRA_LINES="export VLLM_DSV41_CSA_FUSED_MAX_TOKENS=768 VLLM_TPU_MOE_FP4_B11=1"
    ;;
  *)
    echo "Unknown MODE=$MODE (expected bitexact, lowlat, or maxspeed)" >&2
    exit 2
    ;;
esac

cat > /tmp/mh_env.sh <<EOF
export HOST_INDEX=$HOST_INDEX NUM_HOSTS=8 HEAD_IP=$HEAD_IP DP_LOCAL=4
export DSV41_TPU_GEN=v6e GPU_MEMORY_UTILIZATION=0.92
export DSPARK_TOKENS=5 MAX_NUM_SEQS=$SEQS MNBT=$MNBT COMPILE_SIZES='$SIZES'
export VLLM_DSV41_STREAMIDX_SCHED_GROUPS=0
export VLLM_TPU_MOE_MAX_CAPACITY=$CAP VLLM_DSV41_MOE_V2_CAPACITY=$CAP
$EXTRA_LINES
EOF

: > /dev/shm/mh_decode.log
nohup setsid bash "$K/ckpt_watch.sh" > /dev/null 2>&1 < /dev/null &
nohup setsid bash "$B/scripts/mh/launch_dsv41_mh_decode.sh" > /dev/shm/mh_launch.out 2>&1 < /dev/null &
echo "started v6e decode host $HOST_INDEX (MODE=$MODE, HEAD_IP=$HEAD_IP); log: /dev/shm/mh_decode.log"
