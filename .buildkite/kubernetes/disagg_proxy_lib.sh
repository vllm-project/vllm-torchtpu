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

# The proxy in front of a 1P1D disaggregated pair and the BigQuery upload gate,
# both sourced by the pair's client pod (disagg_benchmark.sh).
# start_disagg_proxy sets proxy_pid, which require_proxy reads.

# start_disagg_proxy <prefill_host> <decode_host> <engine_port> <proxy_port> \
#   [ready_timeout_secs]
# Starts vllm-router in its prefill/decode mode in the background and waits up
# to ready_timeout_secs (default 120) for its /health to answer. The router
# checks both engines when it starts, so call this once they are healthy.
# Returns 1 if the router exits or does not answer in time; its own output is
# in the pod log above the error.
start_disagg_proxy() {
  local prefill_host="$1"
  local decode_host="$2"
  local engine_port="$3"
  local proxy_port="$4"
  local ready_timeout="${5:-120}"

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
    --prometheus-host 0.0.0.0 --prometheus-port "$((proxy_port + 1))" &
  proxy_pid=$!

  local deadline=$((SECONDS + ready_timeout))
  until curl -fsS -m 5 "http://127.0.0.1:${proxy_port}/health" >/dev/null 2>&1; do
    if ! kill -0 "$proxy_pid" 2>/dev/null; then
      echo "ERROR: vllm-router (pid $proxy_pid) exited before answering /health."
      return 1
    fi
    if [ "$SECONDS" -ge "$deadline" ]; then
      echo "ERROR: vllm-router did not answer /health on port $proxy_port within ${ready_timeout}s."
      kill "$proxy_pid" 2>/dev/null || true
      return 1
    fi
    sleep 2
  done
}

# The proxy is backgrounded, so its death cannot fail the
# script by itself and surfaces hours later as a benchmark
# whose requests all failed.
require_proxy() {
  kill -0 "$proxy_pid" 2>/dev/null && return 0
  echo "ERROR: the proxy (pid $proxy_pid) exited; nothing can reach the engines."
  exit 1
}

# Succeeds only when BQ_UPLOAD=1, the build is not a PR, and it is on main or
# outside Buildkite (BUILDKITE_BRANCH unset, a manual run). The benchmark cells
# and the accuracy rows share it, so both reach BigQuery or neither does.
should_upload_bq() {
  [ "${BQ_UPLOAD:-0}" = "1" ] \
    && [ "${BUILDKITE_PULL_REQUEST:-false}" = "false" ] \
    && { [ -z "${BUILDKITE_BRANCH:-}" ] || [ "$BUILDKITE_BRANCH" = "main" ]; }
}
