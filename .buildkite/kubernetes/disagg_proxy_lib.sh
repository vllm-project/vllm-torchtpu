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

# The proxy in front of a 1P1D disaggregated pair, sourced by the pair's client
# pod (disagg_benchmark.sh). start_disagg_proxy sets proxy_pid, which
# require_proxy reads.

# start_disagg_proxy <repo_dir> <prefill_host> <decode_host> <engine_port> \
#   <proxy_port>
# Starts examples/disagg/toy_proxy_server.py in the background.
start_disagg_proxy() {
  local repo_dir="$1"
  local prefill_host="$2"
  local decode_host="$3"
  local engine_port="$4"
  local proxy_port="$5"

  python3 "$repo_dir/examples/disagg/toy_proxy_server.py" \
    --host 0.0.0.0 \
    --port "$proxy_port" \
    --prefiller-host "$prefill_host" \
    --prefiller-port "$engine_port" \
    --decoder-host "$decode_host" \
    --decoder-port "$engine_port" &
  proxy_pid=$!
}

# The proxy is backgrounded, so its death cannot fail the
# script by itself and surfaces hours later as a benchmark
# whose requests all failed.
require_proxy() {
  kill -0 "$proxy_pid" 2>/dev/null && return 0
  echo "ERROR: the proxy (pid $proxy_pid) exited; nothing can reach the engines."
  exit 1
}
