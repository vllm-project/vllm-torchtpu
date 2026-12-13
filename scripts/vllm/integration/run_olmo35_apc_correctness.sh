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
#
# OLMo 3.5 prefix caching on the unified pool: cold/warm divergence, state
# contamination and multi-turn recall, plus a hits > 0 check.
#   MODEL=<local dir | HF id | gs:// prefix> ./run_olmo35_apc_correctness.sh
set -uo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC2034  # read by fail() in the sourced helper
FAIL_PREFIX=OLMO35_APC_FAIL
# shellcheck source=scripts/vllm/integration/hybrid_prefix_cache_common.sh
# shellcheck disable=SC1091
source "${script_dir}/hybrid_prefix_cache_common.sh"

# No public OLMo 3.5 checkpoint yet, so there is no default. A gs:// MODEL
# streams through runai; a local directory or an HF id goes through the
# default loader.
MODEL="${MODEL:-}"
[[ -n "${MODEL}" ]] || fail "set MODEL to an OLMo 3.5 checkpoint (a local \
directory, an HF id or a gs:// prefix); there is no public one to default to"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-olmo35}"
# Optional tokenizer path, e.g. a local copy when MODEL is a gs:// prefix.
TOKENIZER="${TOKENIZER:-}"
LOAD_FORMAT_ARGS=(--safetensors-load-strategy=prefetch)
if [[ "${MODEL}" == gs://* ]]; then
  # memory_limit caps each rank's streamer buffer (kimi-k3-tp32-ep.sh).
  LOAD_FORMAT_ARGS=(--load-format runai_streamer
                    --model-loader-extra-config '{"memory_limit":17179869184}')
fi

PORT="${PORT:-8000}"
RUN_ROOT="${RUN_ROOT:-${TMPDIR:-/tmp}/olmo35_apc_ci}"
LOG_DIR="${LOG_DIR:-${RUN_ROOT}/logs}"
SERVER_LOG="${LOG_DIR}/server.log"
STARTUP_TIMEOUT_S="${STARTUP_TIMEOUT_S:-3600}"
BASE="http://127.0.0.1:${PORT}"

TP_SIZE="${TP_SIZE:-8}"
# 1 adds --enable-expert-parallel (on by default, as OLMo 3.5 is served);
# set 0 to run the MoE tensor-parallel instead. The cache does not touch the
# MoE either way.
ENABLE_EP="${ENABLE_EP:-1}"
BLOCK_SIZE="${BLOCK_SIZE:-256}"
# The engine raises the block size to fit one KDA state per block (256 -> 528
# at TP8, 1056 at TP4); the smokes read it from the engine log. 8192 holds
# every prompt here (<= ~5.3k tokens at TP4).
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
# One prefill chunk = one block, so a resumed request and a cold one run the
# same chunk shapes and token equality is a fair gate. Only TP8's block is
# known up front; checked after boot.
if [[ -z "${MAX_NUM_BATCHED_TOKENS:-}" ]]; then
  [[ "${TP_SIZE}" -eq 8 ]] || fail "TP_SIZE=${TP_SIZE}: set \
MAX_NUM_BATCHED_TOKENS to the engine's KV block size at this TP (528 is TP8's; \
the server log's 'Using KV cache block size' line has it)"
  MAX_NUM_BATCHED_TOKENS=528
fi
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
# Decode is one token (max_num_seqs=1); a prefill chunk pads up to the budget.
COMPILE_SIZES="${COMPILE_SIZES:-1,${MAX_NUM_BATCHED_TOKENS}}"
# Empty = let the engine size the pool. Nothing here needs eviction, and an
# immediate repeat of the largest prompt (~10 blocks) fits any sane pool.
NUM_GPU_BLOCKS_OVERRIDE="${NUM_GPU_BLOCKS_OVERRIDE:-}"
# The smokes default to {"enable_thinking": false} (Qwen3.5's switch); OLMo's
# template needs none, so send nothing.
CHAT_TEMPLATE_KWARGS="${CHAT_TEMPLATE_KWARGS:-}"
[[ -n "${CHAT_TEMPLATE_KWARGS}" ]] || CHAT_TEMPLATE_KWARGS='{}'

export TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL=1
export PJRT_DEVICE=TPU
export PYTHONHASHSEED=0
export VLLM_NO_USAGE_STATS=1
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-${STARTUP_TIMEOUT_S}}"
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS="${VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS:-1800}"

# max_num_seqs=1 and synchronous scheduling give every pass the same
# single-request batch geometry, so a cold/warm difference is the cache and
# nothing else. Align mode saves the KDA state at block boundaries only.
serve() {
  local extra=()
  if [[ "${ENABLE_EP}" == "1" ]]; then
    extra+=(--enable-expert-parallel)
  fi
  if [[ -n "${NUM_GPU_BLOCKS_OVERRIDE}" ]]; then
    extra+=(--num-gpu-blocks-override "${NUM_GPU_BLOCKS_OVERRIDE}")
  fi
  if [[ -n "${TOKENIZER}" ]]; then
    extra+=(--tokenizer "${TOKENIZER}")
  fi
  exec vllm serve "${MODEL}" \
    --served-model-name "${SERVED_MODEL_NAME}" \
    "${LOAD_FORMAT_ARGS[@]}" \
    --tensor-parallel-size "${TP_SIZE}" \
    --max-model-len "${MAX_MODEL_LEN}" \
    --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
    --max-num-seqs 1 \
    --no-async-scheduling \
    --gpu-memory-utilization "${GPU_MEM_UTIL}" \
    --block-size "${BLOCK_SIZE}" \
    --enable-prefix-caching \
    --enable-prompt-tokens-details \
    --compilation-config "{\"compile_sizes\":[${COMPILE_SIZES}]}" \
    --port "${PORT}" \
    "${extra[@]}"
}

hpc_install_cleanup

mkdir -p "${LOG_DIR}" || exit 1
echo "===== launching ${SERVED_MODEL_NAME} from ${MODEL} (TP${TP_SIZE}) \
on port ${PORT} ====="
hpc_boot_server serve

# The config hook turns prefix caching off (and says so) unless the unified
# pool is on; every stage would then fail on "no hits" for the wrong reason.
if grep -m1 -E "OLMo 3\.5 on TPU .*prefix caching" "${SERVER_LOG}"; then
  fail "the OLMo config hook turned prefix caching off (is \
TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL=1 reaching the engine?)"
fi

hpc_maybe_hold_server

hpc_read_hit_block_size "the engine never logged its KV cache \
block size; rerun with HIT_BLOCK_SIZE=<block> if the log line has changed"
hpc_check_chunk_is_one_block
echo "hit block size ${HIT_BLOCK_SIZE} tokens"

hpc_warmup

# 120 lines is ~4.2k tokens: seven whole blocks at TP8, three at TP4, so the
# warm pass resumes from a KDA state several boundaries in. The other two
# smokes send prompts of about the same length.
stage apc_divergence "${script_dir}/smoke_prefix_cache_e2e_divergence.py" \
  --host 127.0.0.1 --port "${PORT}" --model "${SERVED_MODEL_NAME}" \
  --chat-template-kwargs "${CHAT_TEMPLATE_KWARGS}" \
  --attempts 3 --line-count 120
stage apc_state_contamination "${script_dir}/smoke_mamba_state_contamination.py" \
  --host 127.0.0.1 --port "${PORT}" --model "${SERVED_MODEL_NAME}" \
  --chat-template-kwargs "${CHAT_TEMPLATE_KWARGS}" --rounds 3
stage apc_multiturn "${script_dir}/smoke_prefix_multiturn_and_eviction_recall.py" multiturn \
  --base "${BASE}" --model "${SERVED_MODEL_NAME}" \
  --hit-block-size "${HIT_BLOCK_SIZE}"

# A run that never hit the cache would pass vacuously.
local_hits="$(curl -sf "${BASE}/metrics" \
  | awk '/^vllm:prefix_cache_hits_total/ {s += $2} END {printf "%d", s}')"
echo "prefix_cache_hits_total=${local_hits}"
[[ "${local_hits:-0}" -gt 0 ]] || failed+=("apc_never_hit")

if [[ "${#failed[@]}" -gt 0 ]]; then
  fail "failed stages: ${failed[*]} (logs in ${LOG_DIR})"
fi
echo "OLMO35_APC_OK"
