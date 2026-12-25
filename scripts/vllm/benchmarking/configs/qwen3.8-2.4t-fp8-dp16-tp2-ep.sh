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
# Serving recipe for Qwen3.8-2.4T-A95B-FP8 with TP=2 x DP=16 and EP=32.
#
# Usage (starts vllm serve and runs the 8k/1k benchmark client):
#   ./scripts/vllm/benchmarking/run_benchmarks.sh --config qwen3.8-2.4t-fp8-dp16-tp2-ep
#
# How to activate an opt-in optimization:
#   1. Add its env var (export KEY="VALUE") or CLI flag (in EXTRA_SERVE_ARGS)
#      below with a one-line comment above it on what it enables and when it
#      can be removed, and add any new non-VLLM_* env var to
#      VLLM_RAY_EXTRA_ENV_VARS_TO_COPY.
#   2. Remove the line once the optimization becomes default-on.
#
# Keep every assignment static (plain KEY="VALUE" with comments on separate
# lines, compact no-space JSON in EXTRA_SERVE_ARGS) with no command
# substitution or control flow so both in-repo runners and static config
# parsers can read this file directly.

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
# Cold compile of the 2.4T model on 32 devices can exceed runner defaults.
SERVER_READY_WAIT_MIN=300
# Match SERVER_READY_WAIT_MIN (300 min) for engine-core startup handshake.
export VLLM_ENGINE_READY_TIMEOUT_S="18000"
ISL_OSL_CONFIGS="8192:1024"
CONCURRENCY_OPTIONS="1488"
NUM_PROMPTS=1488
RANDOM_RANGE_RATIO="0.0"
BENCHMARK_TEMPERATURE="0"
EVAL_TOLERANCE="0.02"

# Active serving and kernel optimization flags (each overrides envs.py default).
# Remove each line once its path becomes default-on for this model/topology.
# Enable routing MoE kernel (mutually exclusive with USE_MOE_FUSED_EP_KERNEL).
export TPU_USE_ROUTING_MOE="1"
# Skip padded tokens in MoE dispatch.
export TPU_MOE_SKIP_PADDED_TOKENS="1"
# Keep SparseCore MoE off until validated at DP16xTP2.
export USE_MOE_SPARSE_CORE="0"
# Use compact-mamba KV pool layout (prefix caching is off here).
export TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL="0"
# Shard vocab/lm_head across DP ranks.
export TPU_DP_VOCAB_PARALLEL="1"
# Enable (k, n) layout for GDN in_proj_qkvz.
export TPU_GDN_QKVZ_KERNEL_LAYOUT="1"
# Route GDN layers through tokamax fused_conv1d_gdn (activates once #4696 lands).
export TPU_USE_TOKAMAX_GDN="1"
# Precompile the exact full-batch decode bucket.
export TPU_TOKEN_BUCKET_EXTRA="93"

# Keep SparseCore gather/collective offloads off until A/B validated on this shape.
export LIBTPU_INIT_ARGS="--xla_tpu_offload_gather_to_sparsecore=false --xla_tpu_enable_sparse_core_collective_offload_all_gather=false --xla_tpu_enable_sparse_core_collective_offload_all_reduce=false --xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=false"

# Required on Ray multi-host runs so non-VLLM_* exports reach remote workers
# and DP engine actors instead of being silently dropped.
export VLLM_RAY_EXTRA_ENV_VARS_TO_COPY="TPU_USE_ROUTING_MOE,TPU_MOE_SKIP_PADDED_TOKENS,USE_MOE_SPARSE_CORE,TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL,TPU_DP_VOCAB_PARALLEL,TPU_GDN_QKVZ_KERNEL_LAYOUT,TPU_USE_TOKAMAX_GDN,TPU_TOKEN_BUCKET_EXTRA,LIBTPU_INIT_ARGS"

# Compact no-space JSON so run_benchmarks.sh and multihost_lib.sh word-split cleanly.
# Explicit --block-size 128 avoids falling back to 32-token pages when
# TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL=0 disables preferred hybrid page sizing;
# tpu_moe_remote_scatter uses per-device tokens directly because DP > 1.
EXTRA_SERVE_ARGS="${EXTRA_SERVE_ARGS:+$EXTRA_SERVE_ARGS }--block-size 128 --additional-config {\"tpu_moe_remote_scatter\":true,\"tpu_online_fp8\":{\"enabled\":true,\"weight_scheme\":\"per_block\",\"weight_block_size\":[1,512],\"targets\":[\"*.self_attn.qkv_proj\",\"*.self_attn.o_proj\",\"*.linear_attn.in_proj_*\",\"*.linear_attn.out_proj\",\"*.mlp.shared_expert.gate_up_proj\",\"*.mlp.shared_expert.down_proj\"]}}"
