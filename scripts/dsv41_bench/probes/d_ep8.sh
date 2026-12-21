#!/bin/bash
# Probe BC fallback D (DP16 receiver smoke failed): EP8 decode on one v7x-8 workbench,
# start_1p1d_epic.sh decode as the 12-01 1P1D, 40 slots (verify rows 240, a proven DP8 bucket).
#   P_DONE_GLOB=<gs glob of P's done> bash scripts/dsv41_bench/probes/d_ep8.sh
# Publishes d_addr like the DP16 hold, then serves until P writes done. Phase 2 is dropped.
set -uo pipefail
W=/workspace/vllm-torchtpu P=$W/scripts/dsv41_pd H=$W/scripts/dsv41_bench/probes
: "${P_DONE_GLOB:?}" "${OUT:?}"
export MODEL_URI=gs://cloud-devkit/ckpt/hf/deepseek-ai/DeepSeek-V4.1-Flash
export VENV= TOKENIZER_DIR=/tmp/dsv41-tokenizer POD_IP
POD_IP="$(hostname -I | awk '{print $1}')"
uv pip install --system -q orjson==3.13.0
python3 "$P/apply_venv_patches.py" || exit 3
mkdir -p "$TOKENIZER_DIR" "$OUT/pd"
gcloud storage ls "$MODEL_URI/" | grep -Ev '/$|\.(safetensors|bin|pt|pth|gguf|pdf)$' \
  | gcloud storage cp -q -I "$TOKENIZER_DIR/"
setsid bash "$H/mem_sample.sh" "$OUT/pd/mem.tsv" < /dev/null > /dev/null 2>&1 &
VLLM_HTTP_TIMEOUT_KEEP_ALIVE=330 ASYNC_SCHED=1 MAX_NUM_SEQS=40 DECODE_COMPILE_SIZES='[96,160,240,256,2048]' \
  setsid bash "$P/start_1p1d_epic.sh" decode > "$OUT/d_server.log" 2>&1 &
SERVER=$!
trap 'kill -- -$SERVER 2>/dev/null; sleep 20; kill -9 -- -$SERVER 2>/dev/null' EXIT
for _ in $(seq 270); do curl -sf localhost:8200/health > /dev/null && break; sleep 10; done
curl -sf localhost:8200/health > /dev/null || { echo "D failed to start"; exit 4; }
echo "$POD_IP 8200 8" > "$OUT/pd/d_addr"
for _ in $(seq 840); do  # <= 140 min
  gcloud storage ls "$P_DONE_GLOB" > /dev/null 2>&1 && exit 0
  sleep 10
done
exit 1
