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

# Shared environment isolation for --eval runs so run_eval_flow.sh and
# run_benchmarks.sh cannot drift on which ambient overrides are cleared.
# BENCHMARK_WARMUP_RUNS remains allowed as a harness stability control.
unset_eval_protocol_overrides() {
    unset DATASET_NAME DATASET_PATH BENCHMARK_TEMPERATURE EXTRA_BENCH_ARGS \
        BENCHMARK_EXTRA_BODY EXTRA_LM_EVAL_MODEL_ARGS LM_EVAL_GEN_KWARGS \
        BENCHMARK_MODE MM_EVAL_LIMIT MM_EVAL_BATCH_SIZE
}
