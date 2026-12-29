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

# Serves Tencent Hy4-Flash-FP8 on a TPU v6e-8 (TP=8 with EP) with the `chat`
# profile: DFly at 7 draft tokens per step with the retrained hidden
# correction from OswaldHe123/hy4-flash-drafter (pinned revision). Then runs
# smoke_hy4_flash.py against it. Prints HY4_FLASH_SMOKE_OK or
# HY4_FLASH_SMOKE_FAIL.
set -euo pipefail

MODEL="${MODEL:-tencent/Hy4-flash-FP8}"
PORT="${PORT:-8000}"
STARTUP_TIMEOUT_S="${STARTUP_TIMEOUT_S:-3600}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DRAFTER_REVISION=f29c63b649651561696d35a665a586656225b30a
DFLY_WEIGHTS=$(python3 -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('OswaldHe123/hy4-flash-drafter', 'hidden_correction_k7.safetensors', revision='$DRAFTER_REVISION'))")

export TPU_GREEDY_TOP_TOKENS=1
export TPU_SPARSE_MLA_NOPE_LAYOUT=tensorcore
export TPU_SPARSE_MLA_ROPE_LAYOUT=tensorcore
export USE_MOE_SPARSE_CORE=0
export TPU_MOE_SKIP_PADDED_TOKENS=1
export ONEHOT_MOE_PERMUTE_THRESHOLD=1024
export LIBTPU_INIT_ARGS="${LIBTPU_INIT_ARGS:---xla_tpu_rerun_latency_hiding_scheduler_post_sc_assignment=true}"

vllm serve "$MODEL" \
  --tensor-parallel-size 8 \
  --enable-expert-parallel \
  --enable-ep-weight-filter \
  --kv-cache-dtype fp8 \
  --max-model-len 34816 \
  --max-num-batched-tokens 1024 \
  --max-num-seqs 256 \
  --no-enable-prefix-caching \
  --port "$PORT" \
  --speculative-config '{"method": "dfly", "num_speculative_tokens": 7}' \
  --additional-config "{\"hy4_flash\": {\"profile\": \"chat\", \"dfly_weights\": \"$DFLY_WEIGHTS\"}}" &
SERVER_PID=$!
trap 'kill -TERM "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null' EXIT

deadline=$((SECONDS + STARTUP_TIMEOUT_S))
until curl -sf "localhost:$PORT/health" >/dev/null; do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "HY4_FLASH_SMOKE_FAIL: server exited during startup"
    exit 1
  fi
  if [ "$SECONDS" -ge "$deadline" ]; then
    echo "HY4_FLASH_SMOKE_FAIL: server did not become healthy in time"
    exit 1
  fi
  sleep 10
done

if python3 "$HERE/smoke_hy4_flash.py" --host localhost --port "$PORT" --model "$MODEL"; then
  echo "HY4_FLASH_SMOKE_OK"
else
  echo "HY4_FLASH_SMOKE_FAIL: a check failed"
  exit 1
fi
