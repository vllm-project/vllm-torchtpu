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
# Steps of a hybrid-model prefix-cache correctness script (server boot,
# cleanup, block-size check, warm-up, stages), used by
# run_olmo35_apc_correctness.sh. Sourced; the caller sets FAIL_PREFIX, BASE,
# LOG_DIR, SERVER_LOG and SERVED_MODEL_NAME.

fail() {
  echo "${FAIL_PREFIX}: $*"
  exit 1
}

# shellcheck disable=SC2317  # invoked via the EXIT trap
hpc_cleanup() {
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

hpc_install_cleanup() {
  SERVER_PID=""
  trap hpc_cleanup EXIT
}

# Starts `$1` (a function that execs the server) in the background and waits
# for /health.
hpc_boot_server() {
  local serve_fn="$1" boot_start="${SECONDS}" deadline
  ( "${serve_fn}" ) >"${SERVER_LOG}" 2>&1 &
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
}

hpc_maybe_hold_server() {
  if [[ "${HOLD_SERVER:-0}" == "1" ]]; then
    echo "HOLD_SERVER=1: leaving the server up on ${BASE}; no smoke is run"
    wait "${SERVER_PID}"
    exit 0
  fi
}

# Hits land on whole blocks of the size the engine settled on, not the one
# asked for; read it from the engine rather than hardcoding the TP8 value.
# $1 is the message to fail with when the log line is missing.
hpc_read_hit_block_size() {
  local missing_msg="${1:-the engine never logged its KV cache block size}"
  HIT_BLOCK_SIZE="${HIT_BLOCK_SIZE:-$(grep -oE "Using KV cache block size: [0-9]+" \
    "${SERVER_LOG}" | tail -1 | grep -oE "[0-9]+$")}"
  [[ -n "${HIT_BLOCK_SIZE}" ]] || fail "${missing_msg}"
}

hpc_check_chunk_is_one_block() {
  if [[ "${HIT_BLOCK_SIZE}" -ne "${MAX_NUM_BATCHED_TOKENS}" ]]; then
    fail "the engine chose a ${HIT_BLOCK_SIZE}-token block but prefill chunks are \
${MAX_NUM_BATCHED_TOKENS} tokens; rerun with MAX_NUM_BATCHED_TOKENS=${HIT_BLOCK_SIZE} \
(see the comment on that variable)"
  fi
}

# Two tokens: engine readiness, and far below one block so it caches nothing.
hpc_warmup() {
  curl -sf --max-time 600 -X POST "${BASE}/v1/completions" \
    -H "Content-Type: application/json" \
    -d "{\"model\": \"${SERVED_MODEL_NAME}\", \"prompt\": \"Hello\", \"max_tokens\": 2}" \
    >/dev/null || fail "warm-up request failed"
}

failed=()
# Runs one python smoke, logs it under LOG_DIR and records a failure by name.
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
