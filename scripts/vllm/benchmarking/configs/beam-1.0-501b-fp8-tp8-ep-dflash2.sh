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

# shellcheck disable=SC2034,SC1091  # Variables are sourced by run_benchmarks.sh
# Nightly serving benchmark for Reflection Beam-1.0-501B-A23B-FP8 with
# DFlash2 greedy speculative decoding on TP=8, EP.
source "$(dirname "${BASH_SOURCE[0]}")/beam-1.0-501b-fp8-tp8-ep.sh"

# run_benchmarks.sh passes --async-scheduling by default; TPU rejects async
# scheduling when DFlash2 speculative decoding is enabled.
ASYNC_SCHEDULING="false"

# 7 draft tokens matches the upstream DFlash2 recipe (at most block_size - 1 = 15);
# greedy is the only draft_sample_method Beam admits today, and
# draft_tensor_parallel_size stays unset so it follows TP=8. Keep the JSON
# space-free because run_benchmarks.sh expands $server_cmd unquoted.
EXTRA_SERVE_ARGS+=' --speculative-config={"method":"dflash","model":"reflection/Beam-1.0-501B-A23B-DFlash2","num_speculative_tokens":7,"draft_sample_method":"greedy"}'

# Use real Spec-Bench prompts instead of random tokens so drafter acceptance is
# meaningful; run_benchmarks.sh only auto-passes --sharegpt-output-len, so pass
# --spec-bench-output-len explicitly to keep OSL=1024.
DATASET_NAME="spec_bench"
EXTRA_BENCH_ARGS="${EXTRA_BENCH_ARGS:+$EXTRA_BENCH_ARGS }--spec-bench-output-len 1024"

if [ -z "${DATASET_PATH:-}" ]; then
    if [ -s "/workspace/datasets/spec_bench_question.jsonl" ]; then
        DATASET_PATH="/workspace/datasets/spec_bench_question.jsonl"
    else
        DATASET_PATH="/tmp/spec_bench_question.jsonl"
        if [ ! -s "$DATASET_PATH" ] && [ "${DRY_RUN:-0}" != "1" ]; then
            _spec_bench_url="https://raw.githubusercontent.com/hemingkx/Spec-Bench/main/data/spec_bench/question.jsonl"
            _spec_bench_tmp="${DATASET_PATH}.partial"
            if curl -fsSL --connect-timeout 5 "$_spec_bench_url" -o "$_spec_bench_tmp"; then
                mv "$_spec_bench_tmp" "$DATASET_PATH"
            else
                rm -f "$_spec_bench_tmp"
            fi
            unset _spec_bench_url _spec_bench_tmp
        fi
    fi
fi
