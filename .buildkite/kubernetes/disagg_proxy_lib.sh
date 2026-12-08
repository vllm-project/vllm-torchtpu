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

# Shared proxy startup, readiness wait, and run_eval_flow.sh helpers for
# disaggregated 1P1D benchmark client pods (disagg_benchmark.sh,
# k3_agentx_client_pod.sh, and k3_1p1d.sh).

# parse_disagg_perf_suites <var_name> <raw_value>
# Validates a comma-separated --perf-suites value against run_eval_flow.sh's
# allowed items (bench_serve, all, none). Sets DISAGG_EFFECTIVE_PERF_SUITES
# and DISAGG_RUN_BENCH_SERVE (0 or 1); returns 2 on an empty or unknown item.
parse_disagg_perf_suites() {
  local var_name="$1"
  local raw_value="$2"
  # shellcheck disable=SC2034  # read by callers after sourcing this file
  DISAGG_EFFECTIVE_PERF_SUITES="none"
  DISAGG_RUN_BENCH_SERVE=0
  if [ -z "${raw_value//[[:space:]]/}" ]; then
    echo "ERROR: ${var_name} cannot be empty (expected bench_serve, all, or none)" >&2
    return 2
  fi
  local _items=() _raw_item _item
  IFS=',' read -r -a _items <<< "$raw_value"
  for _raw_item in "${_items[@]}"; do
    _item="${_raw_item//[[:space:]]/}"
    case "$_item" in
      none) ;;
      all|bench_serve) DISAGG_RUN_BENCH_SERVE=1 ;;
      *)
        echo "ERROR: unknown ${var_name} item '${_item}' (expected bench_serve, all, or none)" >&2
        return 2
        ;;
    esac
  done
  if [ "$DISAGG_RUN_BENCH_SERVE" -eq 1 ]; then
    # shellcheck disable=SC2034  # read by callers after sourcing this file
    DISAGG_EFFECTIVE_PERF_SUITES="$raw_value"
  fi
}

# Only upload to BigQuery when BQ_UPLOAD=1, not on a PR, and either outside
# Buildkite (BUILDKITE_BRANCH unset) or on main. Shared by publish_result in
# disagg_benchmark.sh and run_disagg_eval_flow so speed cells and unified eval
# rows follow the same gate.
should_upload_bq() {
  [ "${BQ_UPLOAD:-0}" = "1" ] \
    && [ "${BUILDKITE_PULL_REQUEST:-false}" = "false" ] \
    && { [ -z "${BUILDKITE_BRANCH:-}" ] || [ "$BUILDKITE_BRANCH" = "main" ]; }
}

# run_disagg_eval_flow <repo_dir> <config> <baseline_config> <proxy_port> \
#   <perf_suites> [eval_suites]
# Invokes run_eval_flow.sh against http://127.0.0.1:<proxy_port> with shared
# 1P1D flags. Omit eval_suites (or pass empty) to let <config>'s EVAL_SUITES
# decide.
run_disagg_eval_flow() {
  local repo_dir="$1"
  local config="$2"
  local baseline_config="$3"
  local proxy_port="$4"
  local perf_suites="${5:-none}"
  local eval_suites="${6:-}"
  local flow_args=(
    --config "$config"
    --baseline-config "$baseline_config"
    --base-url "http://127.0.0.1:${proxy_port}"
    --perf-suites "$perf_suites"
  )
  if ! should_upload_bq; then
    flow_args+=(--skip-db-upload)
  fi
  if [ -n "$eval_suites" ]; then
    flow_args+=(--eval-suites "$eval_suites")
  fi
  if [ "$perf_suites" != "none" ]; then
    flow_args+=(--skip-perf-check)
  fi
  (
    # set -e is off left of "||", so chain the cd explicitly.
    cd "$repo_dir" &&
    bash "./scripts/vllm/benchmarking/run_eval_flow.sh" "${flow_args[@]}"
  )
}

# start_disagg_proxy <proxy_kind> <repo_dir> <prefill_host> <decode_host> \
#   <engine_port> <proxy_port> <proxy_log> [ready_timeout_secs]
# Starts vllm-router (default) or examples/disagg/toy_proxy_server.py in the
# background, sets proxy_pid for the caller's cleanup and liveness checks, and
# waits up to ready_timeout_secs (default 120 s) using SECONDS for the proxy's
# health endpoint to return 200.
start_disagg_proxy() {
  local proxy_kind="$1"
  local repo_dir="$2"
  local prefill_host="$3"
  local decode_host="$4"
  local engine_port="$5"
  local proxy_port="$6"
  local proxy_log="$7"
  local ready_timeout="${8:-120}"
  local proxy_health=""

  case "$proxy_kind" in
    router)
      # The request timeout covers a full decode; retries off so a failed hop
      # fails the request instead of prefilling it twice.
      vllm-router --host 0.0.0.0 --port "$proxy_port" \
        --vllm-pd-disaggregation \
        --prefill "http://${prefill_host}:${engine_port}" \
        --decode "http://${decode_host}:${engine_port}" \
        --policy consistent_hash \
        --request-timeout-secs 5000 \
        --worker-startup-timeout-secs 300 \
        --health-check-interval-secs 30 \
        --disable-retries \
        --prometheus-host 0.0.0.0 --prometheus-port "$((proxy_port + 1))" \
        >"$proxy_log" 2>&1 &
      proxy_pid=$!
      proxy_health="health"
      ;;
    toy)
      python3 "$repo_dir/examples/disagg/toy_proxy_server.py" \
        --host 0.0.0.0 \
        --port "$proxy_port" \
        --prefiller-hosts "$prefill_host" \
        --prefiller-ports "$engine_port" \
        --decoder-hosts "$decode_host" \
        --decoder-ports "$engine_port" \
        >"$proxy_log" 2>&1 &
      proxy_pid=$!
      proxy_health="healthcheck"
      ;;
    *)
      echo "ERROR: unknown proxy_kind '$proxy_kind' (expected 'router' or 'toy')" >&2
      return 2
      ;;
  esac

  local deadline=$((SECONDS + ready_timeout))
  until curl -fsS -m 5 "http://127.0.0.1:${proxy_port}/${proxy_health}" >/dev/null 2>&1; do
    if ! kill -0 "$proxy_pid" 2>/dev/null; then
      echo "ERROR: $proxy_kind proxy (pid $proxy_pid) exited before becoming healthy." >&2
      tail -50 "$proxy_log" >&2 || true
      return 1
    fi
    if [ "$SECONDS" -ge "$deadline" ]; then
      echo "ERROR: $proxy_kind proxy did not become healthy on port $proxy_port within ${ready_timeout}s." >&2
      tail -50 "$proxy_log" >&2 || true
      kill "$proxy_pid" 2>/dev/null || true
      return 1
    fi
    sleep 2
  done
}
