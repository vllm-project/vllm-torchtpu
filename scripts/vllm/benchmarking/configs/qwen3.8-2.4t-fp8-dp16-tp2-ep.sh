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

# shellcheck disable=SC2034  # Read by benchmark runners as static KEY=VALUE data.
# Serving recipe for Qwen3.8-2.4T-A95B-FP8 with TP=2 x DP=16 and EP=32.
#
# How to activate an opt-in optimization in nightly runs:
#   1. Add its env var (export KEY="VALUE"), ADDITIONAL_CONFIG key, or CLI flag
#      (EXTRA_SERVE_ARGS) below in the same PR (or a small follow-up PR).
#   2. Put a short comment with the PR number and date next to the line.
#   3. Remove the line once the optimization becomes default-on.
#
# Keep every assignment static (plain KEY="VALUE" or single-quoted JSON). Do not
# use shell interpolation, command substitution, or control flow so automated
# runners can parse this file safely without executing it.

MODEL="Qwen/Qwen3.8-2.4T-A95B-FP8"
TENSOR_PARALLELISM=2
DATA_PARALLELISM=16
ENABLE_EP=true
KV_CACHE_DTYPE="fp8"
ATTENTION_BACKEND="CUSTOM"

MAX_MODEL_LEN=40960
MAX_NUM_BATCHED_TOKENS=1024
MAX_NUM_SEQS=93
GPU_MEMORY_UTILIZATION="0.98"
ISL_OSL_CONFIGS="8192:1024"
CONCURRENCY_OPTIONS="1488"
NUM_PROMPTS=1488

# Active serving and kernel optimization flags.
export USE_MOE_FUSED_EP_KERNEL="1"
export MOE_FUSED_EP_V2_SHARDED_PLAN="1"
export USE_MOE_SPARSE_CORE="0"
export TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL="0"
export TPU_SKIP_MAMBA_SCHEDULER_BLOCKS="1"
export TPU_DP_VOCAB_PARALLEL="1"
export TPU_GDN_QKVZ_KERNEL_LAYOUT="1"
export TPU_TOKEN_BUCKET_EXTRA="93"

export LIBTPU_INIT_ARGS="--xla_tpu_offload_gather_to_sparsecore=false --xla_tpu_enable_sparse_core_collective_offload_all_gather=false --xla_tpu_enable_sparse_core_collective_offload_all_reduce=false --xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=false"

# Merged by key into the runner's --additional-config JSON.
ADDITIONAL_CONFIG='{"tpu_online_fp8": {"enabled": true, "weight_scheme": "per_block", "weight_block_size": [1, 512], "targets": ["*.self_attn.qkv_proj", "*.self_attn.o_proj", "*.linear_attn.in_proj_*", "*.linear_attn.out_proj", "*.mlp.shared_expert.gate_up_proj", "*.mlp.shared_expert.down_proj"]}}'

# Space-separated opt-in CLI flags appended to vllm serve (empty by default).
EXTRA_SERVE_ARGS=""
