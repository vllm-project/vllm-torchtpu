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

# shellcheck disable=SC2034  # Variables are sourced by run_benchmarks.sh and agentx_sweep.sh
# AgentX serving recipe for Qwen3.8-2.4T-A95B-FP8 with TP=32, DCP=8, DP=1, and
# EP=32 (256k context, prefix caching, routing MoE with remote scatter,
# sequence parallelism, and MTP draft length 3).
#
# Usage (starts vllm serve via run_benchmarks.sh and runs AgentX via agentx_client.sh):
#   ./scripts/vllm/benchmark/inferencex/agentx_sweep.sh --chips 16 --config qwen3.8-2.4t-fp8-tp32-dcp8-ep-agentx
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
TENSOR_PARALLELISM=32
DATA_PARALLELISM=1
ENABLE_EP=true
KV_CACHE_DTYPE="fp8"
ATTENTION_BACKEND="CUSTOM"
# Prefix caching derives mamba_cache_mode="align" automatically and requires
# the unified KV block pool (do not set TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL=0).
ENABLE_PREFIX_CACHING=true

MAX_MODEL_LEN=262144
MAX_NUM_BATCHED_TOKENS=2048
# Covers agentx_sweep.sh's 2x scheduler floor (2 x 64 = 128) and matches a
# built-in power-of-two decode bucket.
MAX_NUM_SEQS=128
GPU_MEMORY_UTILIZATION="0.90"
# Cold compile of the 2.4T model at 256k context can exceed runner defaults.
SERVER_READY_WAIT_MIN=300
# Match SERVER_READY_WAIT_MIN (300 min) for engine-core startup handshake.
export VLLM_ENGINE_READY_TIMEOUT_S="18000"

# AgentX sweep cases and InferenceX row labels (read by agentx_sweep.sh).
AGENTX_CONC_LIST="32 64"
AGENTX_MODEL_PREFIX="qwen38"
AGENTX_PRECISION="fp8"
AGENTX_SPEC_METHOD="mtp"
# Matches --decode-context-parallel-size 8 so InferenceX labels DCP=8, not 1.
AGENTX_PREFILL_DCP_SIZE="8"

# Minimal warmup cell for run_benchmarks.sh --keep-alive; AgentX replay ignores it.
ISL_OSL_CONFIGS="8192:1024"
CONCURRENCY_OPTIONS="1"
NUM_PROMPTS=4
RANDOM_RANGE_RATIO="0.0"
BENCHMARK_TEMPERATURE="0"
EVAL_TOLERANCE="0.02"

# Active serving and kernel optimization flags (each overrides envs.py or vLLM
# defaults). Remove each line once its path becomes default-on for this setup.
# Enable routing MoE kernel (mutually exclusive with USE_MOE_FUSED_EP_KERNEL).
export TPU_USE_ROUTING_MOE="1"
# Keep SparseCore MoE off until validated at TP32/DCP8.
export USE_MOE_SPARSE_CORE="0"
# Sequence-parallelize MoE tokens across TP32 ranks (required by remote scatter).
export TPU_MOE_SEQUENCE_PARALLEL="1"
# Skip padded tokens in MoE dispatch.
export TPU_MOE_SKIP_PADDED_TOKENS="1"
# Enable (k, n) layout for GDN in_proj_qkvz.
export TPU_GDN_QKVZ_KERNEL_LAYOUT="1"
# Route GDN layers through tokamax fused_conv1d_gdn (activates once #4696 lands).
export TPU_USE_TOKAMAX_GDN="1"
# Use SEQ_ALONG_LANE KV layout for long-context decode.
export VLLM_KV_CACHE_LAYOUT="HND"

# Keep SparseCore gather/collective offloads off until A/B validated on this shape.
export LIBTPU_INIT_ARGS="--xla_tpu_offload_gather_to_sparsecore=false --xla_tpu_enable_sparse_core_collective_offload_all_gather=false --xla_tpu_enable_sparse_core_collective_offload_all_reduce=false --xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=false"

# Required on Ray multi-host runs so non-VLLM_* exports reach remote workers
# instead of being silently dropped.
export VLLM_RAY_EXTRA_ENV_VARS_TO_COPY="TPU_USE_ROUTING_MOE,USE_MOE_SPARSE_CORE,TPU_MOE_SEQUENCE_PARALLEL,TPU_MOE_SKIP_PADDED_TOKENS,TPU_GDN_QKVZ_KERNEL_LAYOUT,TPU_USE_TOKAMAX_GDN,LIBTPU_INIT_ARGS"

# Compact no-space JSON so run_benchmarks.sh and multihost_lib.sh word-split cleanly.
# Tool-call and reasoning parsers support AgentX tool turns and GSM8K probes;
# MTP draft length 3 accelerates decode; tpu_moe_remote_scatter requires
# TPU_MOE_SEQUENCE_PARALLEL=1 at DP=1; online FP8 omits *.mlp.shared_expert.down_proj
# on TP32 (local K=64 < 512).
EXTRA_SERVE_ARGS="${EXTRA_SERVE_ARGS:+$EXTRA_SERVE_ARGS }--block-size 128 --decode-context-parallel-size 8 --enable-prompt-tokens-details --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 --speculative-config {\"method\":\"mtp\",\"num_speculative_tokens\":3} --additional-config {\"tpu_moe_remote_scatter\":true,\"tpu_online_fp8\":{\"enabled\":true,\"weight_scheme\":\"per_block\",\"weight_block_size\":[1,512],\"targets\":[\"*.self_attn.qkv_proj\",\"*.self_attn.o_proj\",\"*.linear_attn.in_proj_*\",\"*.linear_attn.out_proj\",\"*.mlp.shared_expert.gate_up_proj\"]}}"
