#!/bin/bash
# PD decode on one v7x-16: DP16/EP16 over its two hosts with d16.env's decode setup, as the
# Raiden receiver. Runs on both hosts of the dp16 workbench (DSV41_HEAD_ADDRESS, DSV41_HOST_RANK):
#   P_DONE_GLOB=<gs glob of the driving P's done> bash scripts/dsv41_bench/probes/d16_task.sh
# Host 0 publishes d_addr (ip port 16) once D serves; both hosts serve until P writes done.
set -uo pipefail
W=/workspace/vllm-torchtpu P=$W/scripts/dsv41_pd H=$W/scripts/dsv41_bench/probes
: "${P_DONE_GLOB:?}" "${OUT:?}" "${DSV41_HEAD_ADDRESS:?}" "${DSV41_HOST_RANK:?}"
export MODEL_URI=gs://cloud-devkit/ckpt/hf/deepseek-ai/DeepSeek-V4.1-Flash
export VENV= TOKENIZER_DIR=/tmp/dsv41-tokenizer POD_IP
POD_IP="$(hostname -I | awk '{print $1}')"
uv pip install --system -q orjson==3.13.0
python3 "$P/apply_venv_patches.py" || exit 3
mkdir -p "$TOKENIZER_DIR" "$OUT/pd"
gcloud storage ls "$MODEL_URI/" | grep -Ev '/$|\.(safetensors|bin|pt|pth|gguf|pdf)$' \
  | gcloud storage cp -q -I "$TOKENIZER_DIR/"
setsid bash "$H/mem_sample.sh" "$OUT/pd/mem.tsv" < /dev/null > /dev/null 2>&1 &
# torch_tpu executable cache on pod disk: the recipe restores and mirrors tier3 here. A cold D compiles for
# over an hour (s230a).
root=/tmp/dsv41-compile-cache
mkdir -p "$root/tier2" "$root/tier3" /dev/shm/torch_tpu_cache
ln -sfnT "$root/tier2" /dev/shm/torch_tpu_cache/dsv41-bench
export TORCH_TPU_TIER2_COMPILATION_CACHE=dsv41-bench TORCH_TPU_INTERNAL_TIER2_COMPILATION_CACHE=dsv41-bench
export TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT="$root/tier3"
set -a; . "$H/d16.env"; set +a
# decode_dp16's server settings (server_steps/run.py), with both Engram tables in HBM: a table looked up
# on the host holds every step for the slowest of 16 ranks' round trips (~2.9 of 21 ms, s228a trace).
export DP_ADDRESS="$DSV41_HEAD_ADDRESS" HOST_INDEX="$DSV41_HOST_RANK" DP_SIZE=16 \
  TPU_DEEPSEEK_V41_ENGRAM_HBM=all MOE_FUSED_EP_KERNEL_IMPL=push MOE_FUSED_EP_PUSH_SC_PREPUSH=2 \
  MOE_FUSED_EP_PUSH_TC_EXCHANGE=1 TPU_MOE_EPLB_DYNAMIC="$DSV41_EPLB_DYNAMIC" TPU_MOE_EPLB_MODE=decode_only \
  TPU_RECLAIM_COMPILE_MEMORY=1 ENGRAM_CONFIG='{"cpu_offload":true,"dp_shared_memory":false}'
# d16.env's BF16 head (its FP8 LM head needs it); start_1p1d_epic.sh's speculative config is d16.env's.
# Buckets: 6 rows per request (1 + K5) up to 48 per rank, the drafter's own rows not charged. P computes the prompts;
# one that D must compute itself goes through in 288-row steps (the smoke phase checks that path). A 2,048-row program
# kept a cold D compiling 15 minutes longer than all the others, and nothing but the smoke phase used it.
# 128, not 120: the mHC kernel works in multiples of 16 rows, so 120 pads and slices in every layer.
# No 144: warmup halts every chip's sparse cores in the push MoE at 144 rows (s200q).
# vLLM asks all 16 engine cores "any work left?" in a blocking all-reduce, by default every 16 steps;
# every 512 takes 0.21 ms off the mean step (s201d).
# The second table takes 11.8 GiB per rank; 0.93, the colocated recipe's share, gives most of it back to KV.
extra='--hf-overrides {"head_dtype":"bfloat16"} --dp-sync-interval 512 --gpu-memory-utilization 0.93'
# With early pulls (D_PRELOAD) a rank holds more requests than rows; the cap keeps its step at the 128-row program.
(( ${D_PRELOAD:-0} == 0 )) || extra+=" --max-num-active-seqs $SYS_SLOTS"
if [[ -n ${D_TRACE_AT:-} ]]; then  # p_task.sh arms 20 coordinated live steps (server_step_worker.py)
  export PYTHONPATH="$W/scripts/dsv41_bench/server_steps"
  extra+=" --worker-extension-cls server_step_worker.ServerStepWorker --profiler-config {\"profiler\":\"torch\",\"torch_profiler_dir\":\"$OUT/profile\"}"
fi
if [[ -n ${D_TAP:-} ]]; then  # routing-count tap (d_tap/decode_tap.py); not a timing arm
  export PYTHONPATH="$H/d_tap:$W/scripts/dsv41_bench/server_steps" DSV41_ROUTING_TAP_OUT="$OUT/tap"
  extra+=" --worker-extension-cls decode_tap.TapWorker"
fi
# Prompts reach the engine core as one array: decoding, packing and hashing a 300K-token list holds the
# GIL for ~19 ms on the input thread, and the step loop waits for it (s214a: 0.43 ms off the mean step).
export VLLM_TPU_PACKED_PROMPT_IDS=1 VLLM_TPU_ENGINE_ARRAY_PROMPT=1
# An arriving prompt is admitted while the engine core waits for a step, and enters the prefix cache once the step is sent.
export VLLM_TPU_ADMIT_OFF=4 VLLM_TPU_CACHE_LOADED_BLOCKS_AFTER_SEND=1
# An explicit collection stops all 16 ranks for 20 to 60 ms and frees almost nothing; the default is every
# 500 steps (s213a: 0.26 ms off the mean step).
export TPU_GC_COLLECT_EVERY=5000
VLLM_TPU_DSPARK_SLOTS_OUTSIDE_BUDGET=1 MAX_BATCHED_TOKENS=288 DECODE_COMPILE_SIZES='[72,96,128,192,288]' \
  VLLM_HTTP_TIMEOUT_KEEP_ALIVE=330 ASYNC_SCHED=1 MAX_NUM_SEQS=48 \
  EXTRA_ARGS="$extra" \
  setsid bash "$P/start_1p1d_epic.sh" decode > "$OUT/d_server.log" 2>&1 &
SERVER=$!
trap 'kill -- -$SERVER 2>/dev/null; sleep 20; kill -9 -- -$SERVER 2>/dev/null' EXIT
if (( DSV41_HOST_RANK == 0 )); then
  for _ in $(seq 600); do  # a cold cache takes over an hour
    curl -sf localhost:8200/health > /dev/null && break
    kill -0 "$SERVER" 2>/dev/null || break; sleep 10
  done
  curl -sf localhost:8200/health > /dev/null || { echo "D failed to start"; exit 4; }
  echo "$POD_IP 8200 16" > "$OUT/pd/d_addr"
  if [[ -n ${D_TAP:-} ]]; then
    mkdir -p "$OUT/tap"
    ( i=0; while kill -0 "$SERVER" 2>/dev/null; do
        sleep 150; i=$((i + 1))
        curl -sf --max-time 120 -X POST localhost:8200/collective_rpc -H 'Content-Type: application/json' \
          -d "{\"method\": \"rt_dump\", \"kwargs\": {\"label\": \"t$i\"}, \"timeout\": 110}" > "$OUT/tap/dump_t$i.json" \
          || echo "dump t$i rc=$?" >> "$OUT/tap/errors"
      done ) &
  fi
fi
for _ in $(seq 1800); do  # <= 5 h
  gcloud storage ls "$P_DONE_GLOB" > /dev/null 2>&1 && exit 0
  kill -0 "$SERVER" 2>/dev/null || { echo "D exited"; exit 4; }
  sleep 10
done
exit 1
