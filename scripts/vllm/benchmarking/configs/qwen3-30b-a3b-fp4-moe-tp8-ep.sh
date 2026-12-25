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

# shellcheck disable=SC2034  # Variables are sourced by run_benchmarks.sh
# Benchmark config: Qwen/Qwen3-30B-A3B (MoE, BF16 checkpoint, TP=8 + EP on
# v7x-8) with only the routed experts requantized to FP4 at load
# (QUANTIZE_ON_LOAD_PREFIXES + MOE_REQUANTIZE_WEIGHT_DTYPE=fp4): native E2M1
# weights with per-channel fp32 scales, run W4A16 through gmm_v2. Attention,
# the router and the embeddings stay BF16. Unset the two exports for the BF16
# baseline of the same checkpoint.
MODEL="Qwen/Qwen3-30B-A3B"
TENSOR_PARALLELISM=8
DATA_PARALLELISM=1
ENABLE_EP=true
QUANTIZATION=""
ISL_OSL_CONFIGS="1024:1024"
CONCURRENCY_OPTIONS="64"
# The most this config ever runs at once is lm-eval's 128 concurrent requests
# (the benchmark runs 64), so the 256 and 512 sequence buckets the default of
# 512 adds are compiled at boot and never used: 30-50s per boot.
MAX_NUM_SEQS=128
RANDOM_RANGE_RATIO="0.8"
EVAL_TOLERANCE="0.02"

export QUANTIZE_ON_LOAD_PREFIXES="experts"
export MOE_REQUANTIZE_WEIGHT_DTYPE=fp4

BENCHMARK_TEMPERATURE=0
