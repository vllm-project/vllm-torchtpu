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
# Benchmark config: Mamba-Codestral-7B-v0.1 (attention-free Mamba-2 SSM, TP=1).
MODEL="mistralai/Mamba-Codestral-7B-v0.1"
TENSOR_PARALLELISM=1
DATA_PARALLELISM=1
ENABLE_EP=false
ENABLE_PREFIX_CACHING=false
KV_CACHE_DTYPE="auto"
MAX_MODEL_LEN=4096
MAX_NUM_BATCHED_TOKENS=4096
# 64 layers x ~2.12 MiB/slot (conv fp32 + ssm bf16) = ~8.6 GiB state at 65 slots
# plus ~13.6 GiB BF16 weights (~22.2 GiB total), fitting TP=1 on v6e (32 GiB) & v7x.
MAX_NUM_SEQS=64
ISL_OSL_CONFIGS="1024:1024"
CONCURRENCY_OPTIONS="16"
RANDOM_RANGE_RATIO="0.8"
GPU_MEMORY_UTILIZATION=0.9
# Repo ships both Mistral consolidated.safetensors (model.backbone.embedding.weight)
# and HF shards (backbone.embeddings.weight); force HF config + safetensors shards
# because Mamba2ForCausalLM expects HF parameter names.
EXTRA_SERVE_ARGS="${EXTRA_SERVE_ARGS:+$EXTRA_SERVE_ARGS }--config-format hf --load-format safetensors"
BENCHMARK_TEMPERATURE=0
EVAL_TOLERANCE="0.02"
