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

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/../../.." && pwd)"

MODEL_PATH="${MODEL_PATH:-${QWEN35_A3B_FP8_MODEL_PATH:-Qwen/Qwen3.5-35B-A3B-FP8}}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3.5-35B-A3B-FP8}"
RUN_ROOT="${RUN_ROOT:-/tmp/qwen35_p4d2_disagg_ci}"
RUN_DIR="${RUN_DIR:-${RUN_ROOT}/run}"
P4D2_BIND_HOST="${P4D2_BIND_HOST:-127.0.0.1}"
PREFILL_PORT="${PREFILL_PORT:-8400}"
DECODE_PORT="${DECODE_PORT:-9400}"
PROXY_PORT="${PROXY_PORT:-8000}"
VLLM_SRC="${VLLM_SRC:-${repo_root}}"
TORCHTPU_VLLM_SRC="${TORCHTPU_VLLM_SRC:-${repo_root}}"
USE_CURRENT_PY_ENV="${USE_CURRENT_PY_ENV:-1}"
TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL="${TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL:-1}"
ASYNC_SCHEDULING="${ASYNC_SCHEDULING:-1}"
PREFILL_TP="${PREFILL_TP:-1}"
PREFILL_PCP="${PREFILL_PCP:-4}"
PREFILL_CP_KV_CACHE_INTERLEAVE_SIZE="${PREFILL_CP_KV_CACHE_INTERLEAVE_SIZE:-256}"
DECODE_TP="${DECODE_TP:-1}"
DECODE_DP="${DECODE_DP:-4}"
# 1: the decode leg serves one API server per DP rank
# (--data-parallel-multi-port-external-lb with the tpu_multiport_dp option),
# on DECODE_PORT + rank; the proxy spreads requests over them.
DECODE_MULTI_PORT_DP="${DECODE_MULTI_PORT_DP:-0}"
PREFILL_BLOCK_SIZE="${PREFILL_BLOCK_SIZE:-768}"
DECODE_BLOCK_SIZE="${DECODE_BLOCK_SIZE:-2304}"
ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-1}"
VLLM_PREFIX_CACHE_RETENTION_INTERVAL="${VLLM_PREFIX_CACHE_RETENTION_INTERVAL:-0}"
TPU_RAIDEN_PREFIX_AWARE_LOAD="${TPU_RAIDEN_PREFIX_AWARE_LOAD:-1}"
# P4D4 uses a smaller per-worker premapped pool than the plugin-wide Raiden
# default to reduce libtpu startup reservation time for this bounded case.
TPU_PREMAPPED_BUFFER_SIZE="${TPU_PREMAPPED_BUFFER_SIZE:-8589934592}"
TPU_PARALLEL_PRECOMPILE="${TPU_PARALLEL_PRECOMPILE:-1}"
# Match the large-cache PCP prefill compilation geometry. An empty override
# makes vLLM derive the block count from available HBM.
NUM_GPU_BLOCKS_OVERRIDE="${NUM_GPU_BLOCKS_OVERRIDE-}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
PREFILL_COMPILE_SIZES="${PREFILL_COMPILE_SIZES:-4096}"
DECODE_COMPILE_SIZES="${DECODE_COMPILE_SIZES:-256}"
default_prefill_speculative_config='{"method":"mtp","num_speculative_tokens":1}'
default_decode_speculative_config='{"method":"mtp","num_speculative_tokens":3}'
PREFILL_SPECULATIVE_CONFIG="${PREFILL_SPECULATIVE_CONFIG-${default_prefill_speculative_config}}"
DECODE_SPECULATIVE_CONFIG="${DECODE_SPECULATIVE_CONFIG-${default_decode_speculative_config}}"
# Candidate regression floor for this fixed PCP4/DP4 workload; configurable
# for other models/geometries. Validate each cold start independently.
MIN_MTP_ACCEPTANCE_RATE="${MIN_MTP_ACCEPTANCE_RATE:-0.50}"

cleanup() {
  local pid_file pid
  if [[ -d "${RUN_DIR}" ]]; then
    for pid_file in "${RUN_DIR}/proxy.pid" "${RUN_DIR}/prefill.pid" "${RUN_DIR}/decode.pid"; do
      if [[ -f "${pid_file}" ]]; then
        pid="$(cat "${pid_file}" 2>/dev/null || true)"
        if [[ "${pid}" =~ ^[0-9]+$ ]]; then
          kill -TERM -- "-${pid}" 2>/dev/null \
            || kill -TERM "${pid}" 2>/dev/null \
            || true
        fi
      fi
    done
    sleep 2
    for pid_file in "${RUN_DIR}/proxy.pid" "${RUN_DIR}/prefill.pid" "${RUN_DIR}/decode.pid"; do
      if [[ -f "${pid_file}" ]]; then
        pid="$(cat "${pid_file}" 2>/dev/null || true)"
        if [[ "${pid}" =~ ^[0-9]+$ ]]; then
          if kill -0 -- "-${pid}" 2>/dev/null; then
            kill -KILL -- "-${pid}" 2>/dev/null || true
          elif kill -0 "${pid}" 2>/dev/null; then
            kill -KILL "${pid}" 2>/dev/null || true
          fi
        fi
      fi
    done
  fi
}
trap cleanup EXIT

if [[ "${MODEL_PATH}" == /* || "${MODEL_PATH}" == ./* || "${MODEL_PATH}" == ../* ]]; then
  if [[ ! -d "${MODEL_PATH}" ]]; then
    echo "MODEL_PATH does not exist: ${MODEL_PATH}" >&2
    exit 2
  fi
fi

mkdir -p "${RUN_ROOT}" "${RUN_DIR}/logs"

# Dynamically extract the exact vLLM version installed in the container
EXPECTED_VLLM_VERSION="${EXPECTED_VLLM_VERSION:-$(python3 -c 'import importlib.metadata as m; print(m.version("vllm"))')}"
export EXPECTED_VLLM_VERSION

export MODEL_PATH
export SERVED_MODEL_NAME
export RUN_ROOT
export RUN_DIR
export P4D2_BIND_HOST
export PREFILL_PORT
export DECODE_PORT
export PROXY_PORT
export VLLM_SRC
export TORCHTPU_VLLM_SRC
export USE_CURRENT_PY_ENV
export TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL
export ASYNC_SCHEDULING
export PREFILL_TP
export PREFILL_PCP
export PREFILL_CP_KV_CACHE_INTERLEAVE_SIZE
export DECODE_TP
export DECODE_DP
export DECODE_MULTI_PORT_DP
export PREFILL_BLOCK_SIZE
export DECODE_BLOCK_SIZE
export ENABLE_PREFIX_CACHING
export VLLM_PREFIX_CACHE_RETENTION_INTERVAL
export TPU_RAIDEN_PREFIX_AWARE_LOAD
export TPU_PREMAPPED_BUFFER_SIZE
export TPU_PARALLEL_PRECOMPILE
export NUM_GPU_BLOCKS_OVERRIDE
export GPU_MEMORY_UTILIZATION
export MAX_MODEL_LEN
export MAX_NUM_SEQS
export PREFILL_COMPILE_SIZES
export DECODE_COMPILE_SIZES
export PREFILL_SPECULATIVE_CONFIG
export DECODE_SPECULATIVE_CONFIG

export P4D2_SHORT_REPEAT_LINES="${P4D2_SHORT_REPEAT_LINES:-32}"
export P4D2_SHORT_REPEAT_COUNT="${P4D2_SHORT_REPEAT_COUNT:-3}"
export P4D2_LONG_REPEAT_LINES="${P4D2_LONG_REPEAT_LINES:-96}"
export P4D2_LONG_REPEAT_COUNT="${P4D2_LONG_REPEAT_COUNT:-3}"
# With the Qwen3.5 chat template this is about 8.7k prompt tokens. Capping the
# prefix hit at prompt_tokens - 1 and aligning down, 768-token alignment lands
# at 8448 (not a 3072-token scheduler boundary), while scheduler alignment lands
# at 6144. This makes the request sensitive to physical-vs-scheduler alignment.
export P4D2_PREFIX_HIT_PROBE_LINES="${P4D2_PREFIX_HIT_PROBE_LINES:-272}"
export P4D2_PREFIX_HIT_PROBE_COUNT="${P4D2_PREFIX_HIT_PROBE_COUNT:-3}"
export P4D2_LONG_SHARED_LINES="${P4D2_LONG_SHARED_LINES:-72}"
export P4D2_LONG_SHARED_ROUNDS="${P4D2_LONG_SHARED_ROUNDS:-2}"
export P4D2_MIXED_LINES="${P4D2_MIXED_LINES:-72}"
export P4D2_MIXED_ROUNDS="${P4D2_MIXED_ROUNDS:-2}"
export P4D2_CONCURRENT_REQUESTS="${P4D2_CONCURRENT_REQUESTS:-1}"
export RUN_PREFIX_CACHE_E2E_DIVERGENCE="${RUN_PREFIX_CACHE_E2E_DIVERGENCE:-1}"

cd "${repo_root}"

bash examples/disagg/launch_qwen35_p4d2_v2_baseline.sh \
  2>&1 | tee "${RUN_DIR}/logs/launch.log"

if ! grep -Fqx \
    "VLLM_PREFIX_CACHE_RETENTION_INTERVAL=${VLLM_PREFIX_CACHE_RETENTION_INTERVAL}" \
    "${RUN_DIR}/launch_params.txt"; then
  echo "Expected VLLM_PREFIX_CACHE_RETENTION_INTERVAL=${VLLM_PREFIX_CACHE_RETENTION_INTERVAL} in launch_params.txt" >&2
  exit 1
fi
echo "PREFIX_CACHE_RETENTION_INTERVAL_OK ${VLLM_PREFIX_CACHE_RETENTION_INTERVAL}"

if ! grep -Fqx \
    "TPU_RAIDEN_PREFIX_AWARE_LOAD=${TPU_RAIDEN_PREFIX_AWARE_LOAD}" \
    "${RUN_DIR}/launch_params.txt"; then
  echo "Expected TPU_RAIDEN_PREFIX_AWARE_LOAD=${TPU_RAIDEN_PREFIX_AWARE_LOAD} in launch_params.txt" >&2
  exit 1
fi
echo "RAIDEN_PREFIX_AWARE_LOAD_OK ${TPU_RAIDEN_PREFIX_AWARE_LOAD}"

expected_prefill_scheduler_block_size=$((PREFILL_BLOCK_SIZE * PREFILL_PCP))
expected_decode_scheduler_block_size="${DECODE_BLOCK_SIZE}"
prefill_resolution="scheduler_block_size=${expected_prefill_scheduler_block_size} hash_block_size=${expected_prefill_scheduler_block_size}"

if ! grep -Fq "${prefill_resolution}" "${RUN_DIR}/logs/prefill.log"; then
  echo "Expected Prefill ${prefill_resolution}, but it was not found in the server log" >&2
  exit 1
fi
if ! grep -Fq "Using KV cache block size: ${DECODE_BLOCK_SIZE}" \
    "${RUN_DIR}/logs/decode.log"; then
  echo "Expected Decode physical/scheduler block size ${DECODE_BLOCK_SIZE}, but it was not found in the server log" >&2
  exit 1
fi
echo "SCHEDULER_BLOCK_SIZE_OK prefill=${expected_prefill_scheduler_block_size} decode=${expected_decode_scheduler_block_size}"

decode_ports=("${DECODE_PORT}")
if [[ "${DECODE_MULTI_PORT_DP}" == "1" ]]; then
  # One API server per rank, each with the slice bootstrap of all ranks and
  # its own engine core bound to its slot on the host.
  decode_ports=()
  for ((rank = 0; rank < DECODE_DP; rank++)); do
    decode_ports+=("$((DECODE_PORT + rank))")
    for expected in \
        "TPU multi-port DP: rank ${rank} of ${DECODE_DP} on this host;" \
        "TPU multi-port DP: engine core dp_rank=${rank} -> local_dp_rank=${rank}, data_parallel_size_local=${DECODE_DP}"; do
      if ! grep -aFq "${expected}" "${RUN_DIR}/logs/decode.log"; then
        echo "Expected '${expected}' in the decode server log" >&2
        exit 1
      fi
    done
    code="$(curl -fsS -o /dev/null -w "%{http_code}" "http://${P4D2_BIND_HOST}:$((DECODE_PORT + rank))/health" || true)"
    if [[ "${code}" != "200" ]]; then
      echo "Decode rank ${rank} on port $((DECODE_PORT + rank)) is not healthy: ${code:-NA}" >&2
      exit 1
    fi
  done
  echo "MULTIPORT_DP_OK ranks=${DECODE_DP} ports=${decode_ports[*]}"
fi

read_prefill_prefix_cache_hits() {
  curl -fsS "http://${P4D2_BIND_HOST}:${PREFILL_PORT}/metrics" |
    awk '/^vllm:prefix_cache_hits_total/ {sum += $2} END {printf "%.0f", sum}'
}

if ((P4D2_PREFIX_HIT_PROBE_COUNT < 2)); then
  echo "P4D2_PREFIX_HIT_PROBE_COUNT must be at least 2" >&2
  exit 2
fi
# The runner starts fresh servers; fixed prompt namespaces make acceptance
# comparable across independent cold starts without reusing a live cache.
prefix_hit_probe_namespace="pcp4-dp4-retention-v1"
if [[ "${VLLM_PREFIX_CACHE_RETENTION_INTERVAL}" == "0" ]]; then
  # Zero retention starts with no periodic Mamba checkpoints. Prime the full
  # attention cache once so the next request discovers the shared-prefix
  # junction and materializes the adaptive Mamba checkpoint. Keep this setup
  # request outside the measured interval: the existing assertion then still
  # requires every repeat after the adaptive request to hit every whole
  # scheduler block below the prompt length.
  python scripts/vllm/integration/smoke_prefix_cache_correctness.py \
    --host "${P4D2_BIND_HOST}" \
    --port "${PROXY_PORT}" \
    --model "${SERVED_MODEL_NAME}" \
    --namespace "${prefix_hit_probe_namespace}" \
    --prefix-hit-probe-only \
    --long-repeat-lines "${P4D2_PREFIX_HIT_PROBE_LINES}" \
    --long-repeat-count 1 \
    2>&1 | tee "${RUN_DIR}/logs/prefix_cache_retention_warmup.log"
  echo "PREFIX_CACHE_RETENTION_WARMUP_OK 1"
fi
prefill_prefix_cache_hits_before="$(read_prefill_prefix_cache_hits)"
python scripts/vllm/integration/smoke_prefix_cache_correctness.py \
  --host "${P4D2_BIND_HOST}" \
  --port "${PROXY_PORT}" \
  --model "${SERVED_MODEL_NAME}" \
  --namespace "${prefix_hit_probe_namespace}" \
  --prefix-hit-probe-only \
  --long-repeat-lines "${P4D2_PREFIX_HIT_PROBE_LINES}" \
  --long-repeat-count "${P4D2_PREFIX_HIT_PROBE_COUNT}" \
  2>&1 | tee "${RUN_DIR}/logs/prefix_cache_hit_probe.log"
prefill_prefix_cache_hits_after="$(read_prefill_prefix_cache_hits)"
prefill_prefix_cache_hits_delta=$((
  prefill_prefix_cache_hits_after - prefill_prefix_cache_hits_before
))
probe_prompt_tokens="$(
  awk '/^REPEAT_PROMPT_TOKENS_MIN / {print $2; exit}' \
    "${RUN_DIR}/logs/prefix_cache_hit_probe.log"
)"
if [[ -z "${probe_prompt_tokens}" ]] || ! [[ "${probe_prompt_tokens}" =~ ^[0-9]+$ ]] || ((probe_prompt_tokens <= expected_prefill_scheduler_block_size)); then
  echo "Expected REPEAT_PROMPT_TOKENS_MIN > ${expected_prefill_scheduler_block_size} from prefix_cache_hit_probe.log, got '${probe_prompt_tokens}'" >&2
  exit 1
fi
expected_prefill_hit_tokens_per_req=$((
  ((probe_prompt_tokens - 1) / expected_prefill_scheduler_block_size) *
  expected_prefill_scheduler_block_size
))
expected_prefill_prefix_cache_hits_delta=$((
  expected_prefill_hit_tokens_per_req * (P4D2_PREFIX_HIT_PROBE_COUNT - 1)
))
expected_warm_prefill_prefix_cache_hits_delta=$((
  expected_prefill_hit_tokens_per_req * P4D2_PREFIX_HIT_PROBE_COUNT
))
echo "PREFILL_PREFIX_CACHE_HITS_DELTA ${prefill_prefix_cache_hits_delta}"
if ((prefill_prefix_cache_hits_delta != expected_prefill_prefix_cache_hits_delta && prefill_prefix_cache_hits_delta != expected_warm_prefill_prefix_cache_hits_delta)); then
  echo "Expected Prefill local prefix-cache hit delta ${expected_prefill_prefix_cache_hits_delta} or ${expected_warm_prefill_prefix_cache_hits_delta}, got ${prefill_prefix_cache_hits_delta}" >&2
  exit 1
fi
echo "PREFILL_PREFIX_CACHE_HIT_OK 1"

python scripts/vllm/integration/smoke_prefix_cache_correctness.py \
  --host "${P4D2_BIND_HOST}" \
  --port "${PROXY_PORT}" \
  --model "${SERVED_MODEL_NAME}" \
  --namespace pcp4-dp4-correctness-v1 \
  2>&1 | tee "${RUN_DIR}/logs/correctness.log"

if [[ "${RUN_PREFIX_CACHE_E2E_DIVERGENCE}" == "1" ]]; then
  python scripts/vllm/integration/smoke_prefix_cache_e2e_divergence.py \
    --host "${P4D2_BIND_HOST}" \
    --port "${PROXY_PORT}" \
    --model "${SERVED_MODEL_NAME}" \
    --max-tokens 1 \
    --run-id pcp4-dp4-v1 \
    --no-logprobs \
    2>&1 | tee "${RUN_DIR}/logs/prefix_cache_e2e_divergence.log"
else
  echo "RUN_PREFIX_CACHE_E2E_DIVERGENCE=${RUN_PREFIX_CACHE_E2E_DIVERGENCE}; skip prefix-cache E2E divergence smoke"
fi

# --- MTP (speculative decoding) health -------------------------------------
if [[ -z "${DECODE_SPECULATIVE_CONFIG}" ]]; then
  echo "DECODE_SPECULATIVE_CONFIG is empty; skip MTP acceptance assertions"
else
  read_spec_counter() {
    # $1 = port, $2 = counter name without the Prometheus _total suffix.
    # Missing counters read as 0, which the draft-token check below rejects.
    curl -fsS "http://${P4D2_BIND_HOST}:$1/metrics" |
      awk -v want="^$2_total" '$0 ~ want { sum += $2 } END { printf "%.0f", sum + 0 }'
  }
  # Summed over the decode ports: each multi-port rank reports its own engine.
  # A failed /metrics fetch fails the function (set -e does not apply inside
  # the caller's command substitution), and so the script.
  read_decode_counter() {
    local port count total=0
    for port in "${decode_ports[@]}"; do
      count="$(read_spec_counter "${port}" "$1")" || return $?
      total=$((total + count))
    done
    echo "${total}"
  }

  decode_draft_tokens="$(read_decode_counter vllm:spec_decode_num_draft_tokens)"
  decode_accepted_tokens="$(read_decode_counter vllm:spec_decode_num_accepted_tokens)"
  echo "MTP_DECODE_DRAFT_TOKENS ${decode_draft_tokens}"
  echo "MTP_DECODE_ACCEPTED_TOKENS ${decode_accepted_tokens}"

  # Observability only: the prefill engine drafts to warm its own draft-layer
  # KV but never verifies (the proxy caps it at max_tokens=1), so this is
  # expected to stay at 0. Printed, not asserted.
  echo "MTP_PREFILL_DRAFT_TOKENS $(read_spec_counter "${PREFILL_PORT}" vllm:spec_decode_num_draft_tokens)"

  if ((decode_draft_tokens <= 0)); then
    echo "Decode engine proposed no draft tokens; MTP never ran" >&2
    exit 1
  fi

  decode_acceptance_rate="$(awk -v a="${decode_accepted_tokens}" \
    -v d="${decode_draft_tokens}" 'BEGIN { printf "%.4f", a / d }')"
  echo "MTP_DECODE_ACCEPTANCE_RATE ${decode_acceptance_rate}"

  if awk -v a="${decode_accepted_tokens}" -v d="${decode_draft_tokens}" \
      -v m="${MIN_MTP_ACCEPTANCE_RATE}" 'BEGIN { exit !(a / d < m) }'; then
    echo "Expected MTP acceptance rate >= ${MIN_MTP_ACCEPTANCE_RATE} on the" \
      "decode engine, got ${decode_acceptance_rate}" >&2
    exit 1
  fi
  echo "MTP_ACCEPTANCE_OK 1"
fi
