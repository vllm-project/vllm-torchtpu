#!/usr/bin/env bash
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
set -euo pipefail

: "${LEADER_ADDR:?set to host 0 address}" "${HOST_RANK:?set to zero-based host index}"
: "${RESULT_DIR:?set to an absolute path for this server session}"
[[ $RESULT_DIR == /* && $HOST_RANK =~ ^[0-9]+$ ]] || exit 2
recipe_dir=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$recipe_dir:$recipe_dir/../../src${PYTHONPATH:+:$PYTHONPATH}"
export TPU_MULTIHOST_BACKEND=mp TPU_SKIP_MDS_QUERY=1 TPU_GLM_DENSE_INDEXER_V2=1
export VLLM_SERVER_DEV_MODE=1 USE_PHASED_PROFILER=0 HOST_TRACER_LEVEL=1
export PYTHON_TRACER_LEVEL=0 DEVICE_TRACER_LEVEL=1 TPU_TRACE_MODE=TRACE_COMPUTE
export TPU_NUM_SPARSE_CORES_TO_TRACE=1
host_dir="$RESULT_DIR/host-$HOST_RANK"
args=("${MODEL_PATH:-/models/GLM-5.2-FP8}" --served-model-name glm52
  --max-model-len 1048576 --max-num-batched-tokens 1024 --max-num-seqs 8
  --kv-cache-dtype fp8 --gpu-memory-utilization 0.90 --enable-prefix-caching
  --enable-expert-parallel --enable-ep-weight-filter --enable-prompt-tokens-details
  --enable-request-id-headers --data-parallel-address "$LEADER_ADDR" --data-parallel-rpc-port 29500
  --worker-extension-cls profile_worker.ProfileWorker
  --profiler-config "$(python3 -c 'import json,sys; print(json.dumps(dict(profiler="torch", torch_profiler_dir=sys.argv[1])))' "$host_dir/profile")")
case "${1:-}" in
  prefill)
    hosts=2; local_dp=2
    export TPU_PRECOMPILE_PEER_REPLAY=0 TPU_PP_EQUAL_COST_CHUNKS=0
    args+=(--pipeline-parallel-size 4 --tensor-parallel-size 1 --data-parallel-size 4 --no-async-scheduling)
    ;;
  decode)
    hosts=4; local_dp=4
    export TPU_DCP_INDEXER_LOCAL_WINDOW=49152 TPU_STREAMIDX_SMALL_BUCKET_BQ=32 TPU_STREAMIDX_SMALL_BUCKET_BKVP=16
    export USE_MOE_FUSED_EP_KERNEL=1 MOE_FUSED_EP_KERNEL_MIN_TOKENS=0 TPU_GLM52_SGL_MOE_DECODE=1
    export TPU_DP_VOCAB_PARALLEL=1 TPU_DP_VOCAB_PARALLEL_LM_HEAD_ONLY=1
    export TPU_GREEDY_TOP_TOKENS=1 VLLM_TPU_FUSED_DRAFT_LOOP=1
    args+=(--tensor-parallel-size 2 --decode-context-parallel-size 2 --cp-kv-cache-interleave-size 4
      --data-parallel-size 16 --async-scheduling --scheduler-cls decode_scheduler.RecordingScheduler
      --speculative-config '{"method":"mtp","num_speculative_tokens":5}'
      --compilation-config '{"compile_sizes":[16,32,48,1024]}')
    ;;
  *) echo 'Usage: serve.sh prefill|decode' >&2; exit 2 ;;
esac
(( HOST_RANK < hosts )) || exit 2
# The reference image has an editable install. Verify that every host will
# import the same checkout as the launcher before loading the checkpoint.
python3 - "$recipe_dir/../../src/vllm_torchtpu" <<'PYTHON'
from importlib.util import find_spec
from pathlib import Path
import sys

spec = find_spec("vllm_torchtpu")
expected = Path(sys.argv[1]).resolve()
if not spec or not spec.origin or Path(spec.origin).resolve().parent != expected:
    raise SystemExit(f"Mount the checkout at /workspace/vllm-torchtpu or install it editable. Expected {expected}, found {spec}")
PYTHON
mkdir -p "$RESULT_DIR"
mkdir "$host_dir"  # Refuse to mix captures from different server processes.
mkdir "$host_dir/profile"
args+=(--data-parallel-size-local "$local_dp")
if (( HOST_RANK == 0 )); then
  args+=(--api-server-count 1 --host 0.0.0.0 --port 8000)
else
  args+=(--headless --data-parallel-start-rank "$((HOST_RANK * local_dp))")
fi
printf '%q ' vllm serve "${args[@]}" > "$host_dir/serve-command.txt"
exec vllm serve "${args[@]}"
