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
# OLMo 3.5 prefix caching on the unified block pool, one v7x host, one server
# boot.
#
# OLMo 3.5 Small is hybrid: 35 KDA layers and 5 gated full-attention layers.
# Prefix caching is opt-in for it (TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL=1 plus
# --enable-prefix-caching; without the env var the config hook turns caching
# off), and in align mode a hit resumes from the KDA state saved at the last
# whole block boundary of the cached prefix. So every prompt here spans
# several blocks, and every stage checks that the cache was hit AND that the
# generated tokens equal the uncached run.
#
# Stage 1  cold/warm            smoke_prefix_cache_e2e_divergence.py
#   One ~4.2k-token prompt sent twice, 3 attempts. Pass: the repeat hits the
#   cache; token ids + logprobs equal the first run.
#
# Stage 2  state contamination  smoke_mamba_state_contamination.py
#   Two different prefixes X and Y of equal length, each sent once for a
#   reference, then X, Y, X, Y ... for 3 rounds, so a hit on X resumes into
#   a state block last written by Y. Pass: every X output equals X's
#   reference, same for Y.
#
# Stage 3  multi-turn           smoke_prefix_multiturn_and_eviction_recall.py multiturn
#   Three turns; turn N+1 = turn N prompt + the answer + a new question, each
#   also sent under a different cache_salt as the uncached reference. Pass:
#   turn N+1 hits every whole block of turn N's prompt, the reference hits
#   nothing, tokens equal.
#
# Counter check (in this script) after stages 1-3: prefix_cache_hits_total
#   > 0, so the run cannot pass without ever hitting.
#
# Server geometry:
#   * --max-num-seqs 1, synchronous scheduling: identical single-request
#     batch shapes on every pass.
#   * --max-num-batched-tokens == block size (528 at TP8): see the comment on
#     MAX_NUM_BATCHED_TOKENS below.
#
#   MODEL=/path/to/olmo35-small ./run_olmo35_apc_correctness.sh
#   MODEL=gs://bucket/olmo35-small TP_SIZE=4 MAX_NUM_BATCHED_TOKENS=<block> ...
set -uo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

fail() {
  echo "OLMO35_APC_FAIL: $*"
  exit 1
}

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
# at TP8, ~1040 at TP4), so hits land on multiples of that; the smokes read
# the real value from the engine log. 8192 holds every prompt here (<= ~5.3k
# tokens at TP4).
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
# One prefill chunk = one KV block (checked after boot). Hybrid prefix caching
# cuts chunks at block boundaries, so with this a request resumed from a hit
# and the same request computed from scratch run the identical sequence of
# chunk shapes from the hit onwards, and token equality between them is a fair
# gate. With a larger budget the uncached run covers several blocks per chunk
# and the resumed one starts mid-way, and greedy output can move with chunk
# geometry alone. Only the TP8 block is known up front; at any other TP set it
# to the block that TP gives (the post-boot check prints it).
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

SERVER_PID=""
# shellcheck disable=SC2317  # invoked via the EXIT trap
cleanup() {
  if [[ -n "${SERVER_PID}" ]]; then
    kill -TERM "${SERVER_PID}" 2>/dev/null || true
    sleep 5
    kill -KILL "${SERVER_PID}" 2>/dev/null || true
  fi
  # Retitled workers outlive the parent and keep /dev/vfio open. Match the
  # comm name: a -f pattern would also match this script's command line.
  pkill -TERM '^VLLM' 2>/dev/null || true
  sleep 3
  pkill -KILL '^VLLM' 2>/dev/null || true
}
trap cleanup EXIT

mkdir -p "${LOG_DIR}" || exit 1
echo "===== launching ${SERVED_MODEL_NAME} from ${MODEL} (TP${TP_SIZE}) \
on port ${PORT} ====="
boot_start="${SECONDS}"
( serve ) >"${SERVER_LOG}" 2>&1 &
SERVER_PID=$!

deadline=$((SECONDS + STARTUP_TIMEOUT_S))
until curl -sf --max-time 10 "${BASE}/health" >/dev/null; do
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    tail -80 "${SERVER_LOG}" || true
    fail "server exited during startup (see ${SERVER_LOG})"
  fi
  [[ "${SECONDS}" -lt "${deadline}" ]] \
    || fail "server did not become healthy in ${STARTUP_TIMEOUT_S}s"
  sleep 15
done
echo "server is healthy after $((SECONDS - boot_start))s"

# The config hook turns prefix caching off (and says so) unless the unified
# pool is on; every stage would then fail on "no hits" for the wrong reason.
if grep -m1 -E "OLMo 3\.5 on TPU .*prefix caching" "${SERVER_LOG}"; then
  fail "the OLMo config hook turned prefix caching off (is \
TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL=1 reaching the engine?)"
fi

if [[ "${HOLD_SERVER:-0}" == "1" ]]; then
  echo "HOLD_SERVER=1: leaving the server up on ${BASE}; no smoke is run"
  wait "${SERVER_PID}"
  exit 0
fi

# Hits land on whole blocks of the size the engine settled on, not the one
# asked for; read it from the engine rather than hardcoding the TP8 value.
HIT_BLOCK_SIZE="${HIT_BLOCK_SIZE:-$(grep -oE "Using KV cache block size: [0-9]+" \
  "${SERVER_LOG}" | tail -1 | grep -oE "[0-9]+$")}"
[[ -n "${HIT_BLOCK_SIZE}" ]] || fail "the engine never logged its KV cache \
block size; rerun with HIT_BLOCK_SIZE=<block> if the log line has changed"
if [[ "${HIT_BLOCK_SIZE}" -ne "${MAX_NUM_BATCHED_TOKENS}" ]]; then
  fail "the engine chose a ${HIT_BLOCK_SIZE}-token block but prefill chunks are \
${MAX_NUM_BATCHED_TOKENS} tokens; rerun with MAX_NUM_BATCHED_TOKENS=${HIT_BLOCK_SIZE} \
(see the comment on that variable)"
fi
echo "hit block size ${HIT_BLOCK_SIZE} tokens"

# Two tokens: engine readiness, and far below one block so it caches nothing.
curl -sf --max-time 600 -X POST "${BASE}/v1/completions" \
  -H "Content-Type: application/json" \
  -d "{\"model\": \"${SERVED_MODEL_NAME}\", \"prompt\": \"Hello\", \"max_tokens\": 2}" \
  >/dev/null || fail "warm-up request failed"

failed=()
stage() {
  local name="$1" start="${SECONDS}"
  shift
  echo
  echo "===== ${name} ====="
  python3 "$@" 2>&1 | tee "${LOG_DIR}/${name}.log"
  local rc="${PIPESTATUS[0]}"
  echo "===== ${name}: exit ${rc} in $((SECONDS - start))s ====="
  [[ "${rc}" -eq 0 ]] || failed+=("${name}")
}

# 120 lines is ~4.2k tokens (4,189 at TP8): seven whole 528-token blocks at
# TP8 (3,696 cached tokens on the warm pass), three at TP4, so the
# warm pass resumes from a KDA state several boundaries in. The contamination
# smoke's default 340 ledger lines are about as long; the multiturn smoke
# sizes its own first turn to 4.75 blocks of HIT_BLOCK_SIZE.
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
