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
# How to activate an opt-in optimization:
#   1. Add its env var (export KEY="VALUE") or CLI flag (in EXTRA_SERVE_ARGS)
#      below with a one-line note on what it enables and when it can be removed.
#   2. Remove the line once the optimization becomes default-on.
#
# Keep every assignment static (plain KEY="VALUE", compact no-space JSON in
# EXTRA_SERVE_ARGS) with no command substitution or control flow so both
# run_benchmarks.sh and static config parsers can read this file directly.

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
# Cold compile of the 2.4T model on 32 devices can exceed the 90-min default.
SERVER_READY_WAIT_MIN=300
ISL_OSL_CONFIGS="8192:1024"
CONCURRENCY_OPTIONS="1488"
NUM_PROMPTS=1488
RANDOM_RANGE_RATIO="0.0"
EVAL_TOLERANCE="0.02"

# Active serving and kernel optimization flags (each overrides envs.py default).
# Remove each line once its path becomes default-on for this model/topology.
export USE_MOE_FUSED_EP_KERNEL="1"  # Enable fused expert-parallel MoE v2 kernel.
export MOE_FUSED_EP_V2_SHARDED_PLAN="1"  # Shard MoE v2 routing plan across EP ranks.
export USE_MOE_SPARSE_CORE="0"  # Keep SparseCore MoE off until validated at DP16xTP2.
export TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL="0"  # Use compact-mamba KV pool layout.
export TPU_DP_VOCAB_PARALLEL="1"  # Shard vocab/lm_head across DP ranks.
export TPU_GDN_QKVZ_KERNEL_LAYOUT="1"  # Enable (k, n) layout for GDN in_proj_qkvz.
export TPU_TOKEN_BUCKET_EXTRA="93"  # Precompile the exact full-batch decode bucket.

# Keep SparseCore gather/collective offloads off until A/B validated on this shape.
export LIBTPU_INIT_ARGS="--xla_tpu_offload_gather_to_sparsecore=false --xla_tpu_enable_sparse_core_collective_offload_all_gather=false --xla_tpu_enable_sparse_core_collective_offload_all_reduce=false --xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=false"

# Compact no-space JSON so run_benchmarks.sh and multihost_lib.sh word-split cleanly.
EXTRA_SERVE_ARGS="${EXTRA_SERVE_ARGS:+$EXTRA_SERVE_ARGS }--additional-config {\"tpu_online_fp8\":{\"enabled\":true,\"weight_scheme\":\"per_block\",\"weight_block_size\":[1,512],\"targets\":[\"*.self_attn.qkv_proj\",\"*.self_attn.o_proj\",\"*.linear_attn.in_proj_*\",\"*.linear_attn.out_proj\",\"*.mlp.shared_expert.gate_up_proj\",\"*.mlp.shared_expert.down_proj\"]}}"
