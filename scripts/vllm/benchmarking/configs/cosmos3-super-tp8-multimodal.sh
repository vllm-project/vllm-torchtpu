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
# Benchmark config: nvidia/Cosmos3-Super (its reasoner, a dense Qwen3-VL, TP=8 on
# v7x-8), one 1080p image per request. --enable-shm-tensor-arena passes the
# pixels to the workers through 2 GiB of /dev/shm
# (docs/api_and_code_examples/multi_modal_inference.md).
MODEL="nvidia/Cosmos3-Super"
TENSOR_PARALLELISM=8
DATA_PARALLELISM=1
ENABLE_EP=false
QUANTIZATION=""
DATASET_NAME="random-mm"
# The cell label; the client takes the lengths from EXTRA_BENCH_ARGS.
ISL_OSL_CONFIGS="1000:100"
CONCURRENCY_OPTIONS="1 32"
RANDOM_RANGE_RATIO="0"
EVAL_TOLERANCE="0.03"
GPU_MEMORY_UTILIZATION=0.90
ATTENTION_BACKEND="CUSTOM"
EXTRA_SERVE_ARGS="${EXTRA_SERVE_ARGS:+$EXTRA_SERVE_ARGS }--enable-shm-tensor-arena --compilation-config {\"cudagraph_mm_encoder\":true}"
EXTRA_BENCH_ARGS="${EXTRA_BENCH_ARGS:+$EXTRA_BENCH_ARGS }--backend openai-chat --endpoint /v1/chat/completions --random-input-len 1000 --random-output-len 100 --random-mm-base-items-per-request 1 --random-mm-limit-mm-per-prompt {\"image\":1,\"video\":0} --random-mm-bucket-config {(1080,1920,1):1.0}"
