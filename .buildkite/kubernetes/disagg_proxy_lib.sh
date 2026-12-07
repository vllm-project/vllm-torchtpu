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

# Shared proxy startup and readiness wait for disaggregated 1P1D benchmark
# client pods (disagg_benchmark.sh and k3_agentx_client_pod.sh).

# start_disagg_proxy <proxy_kind> <repo_dir> <prefill_host> <decode_host> \
#   <engine_port> <proxy_port> <proxy_log>
# Starts vllm-router (default) or examples/disagg/toy_proxy_server.py in the
# background, sets proxy_pid for the caller's cleanup and liveness checks, and
# waits up to 120 s for the proxy's health endpoint to return 200.
start_disagg_proxy() {
  local proxy_kind="$1"
  local repo_dir="$2"
  local prefill_host="$3"
  local decode_host="$4"
  local engine_port="$5"
  local proxy_port="$6"
  local proxy_log="$7"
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

  local proxy_tries=0
  until curl -fsS -m 5 "http://127.0.0.1:${proxy_port}/${proxy_health}" >/dev/null 2>&1; do
    if ! kill -0 "$proxy_pid" 2>/dev/null; then
      echo "ERROR: $proxy_kind proxy (pid $proxy_pid) exited before becoming healthy." >&2
      tail -50 "$proxy_log" >&2 || true
      return 1
    fi
    proxy_tries=$((proxy_tries + 1))
    if [ "$proxy_tries" -gt 60 ]; then
      echo "ERROR: $proxy_kind proxy did not become healthy on port $proxy_port." >&2
      tail -50 "$proxy_log" >&2 || true
      return 1
    fi
    sleep 2
  done
}
