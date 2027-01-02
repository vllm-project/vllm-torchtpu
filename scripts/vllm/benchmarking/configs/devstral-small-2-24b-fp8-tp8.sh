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
# Benchmark config: Devstral-Small-2-24B-Instruct-2512 (dense 24B, FP8, TP=8).
MODEL="mistralai/Devstral-Small-2-24B-Instruct-2512"
TENSOR_PARALLELISM=8
DATA_PARALLELISM=1
ENABLE_EP=false
# The FP8 checkpoint carries its own quantization config.
QUANTIZATION=""
# FP8 KV cache. HND layout: at one KV head per device (TP=8) the default layout
# pads FP8 pages to the BF16 size; HND stores them unpadded.
KV_CACHE_DTYPE="fp8"
# TODO(#3854): drop once the platform picks HND for padded FP8 pages.
export VLLM_KV_CACHE_LAYOUT=HND
# Batched RPA (CUSTOM); without PCP, its HND kernel takes only 128-token pages.
ATTENTION_BACKEND="CUSTOM"
MAX_MODEL_LEN=131072
MAX_NUM_SEQS=32
MAX_NUM_BATCHED_TOKENS=8192
GPU_MEMORY_UTILIZATION=0.92
# Mistral format: vLLM v0.34.0 reads the llama_4_scaling query-temperature
# scaling (applied past position 8192) only from params.json, not config.json
# (fixed upstream after v0.34.0 by vllm#48629). Text only: the Pixtral vision
# encoder is not validated on TPU. MODEL_URI does not work here: the harness
# then appends --load-format runai_streamer, which replaces mistral.
EXTRA_SERVE_ARGS="${EXTRA_SERVE_ARGS:+$EXTRA_SERVE_ARGS }--block-size 128 --language-model-only --tokenizer-mode mistral --config-format mistral --load-format mistral"
ISL_OSL_CONFIGS="4958:925"
CONCURRENCY_OPTIONS="32"
# Fixed prompt and output lengths, as in the onboarding run.
RANDOM_RANGE_RATIO="0"
BENCHMARK_TEMPERATURE=0
LM_EVAL_TASKS="gsm8k"
# The Mistral tokenizer rejects chat_template_kwargs (HTTP 400), which the
# eval flow's default gsm8k gen_kwargs send.
LM_EVAL_GEN_KWARGS='{"temperature": 0}'
EVAL_TOLERANCE="0.02"
