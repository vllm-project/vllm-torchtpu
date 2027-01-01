#!/usr/bin/env bash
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

# Source in the container: source ./env.sh HOST_RANK
HOST_RANK=${1:?Pass the host rank (0 on a single host)}
: "${NATIVE_HOST_IPS:?Set 1, 4, 8 or 16 comma-separated host addresses in rank order}"
: "${MODEL_PATH:?Set the model configuration and tokenizer directory}"
IFS=',' read -r -a HOST_IPS <<< "$NATIVE_HOST_IPS"
NUM_HOSTS=${#HOST_IPS[@]}
# Slice per host count (each host holds 2x2x1 chips): topology and host bounds.
case "$NUM_HOSTS" in
  1|4) SLICE_TOPOLOGY=2x2x$NUM_HOSTS SLICE_HOST_BOUNDS=1,1,$NUM_HOSTS ;;
  8) SLICE_TOPOLOGY=2x4x4 SLICE_HOST_BOUNDS=1,2,4 ;;
  16) SLICE_TOPOLOGY=4x4x4 SLICE_HOST_BOUNDS=2,2,4 ;;
  *) SLICE_TOPOLOGY="" ;;
esac
if [[ -z "$SLICE_TOPOLOGY" || ! "$HOST_RANK" =~ ^[0-9]+$ ]] || (( HOST_RANK >= NUM_HOSTS )); then
  echo 'Expected 1, 4, 8 or 16 host addresses and a host rank below that count' >&2
  return 2
fi
# A 4x4x4 slice may have wraparound links: keep the platform's setting for it.
SLICE_WRAP=false,false,false
if [[ "$SLICE_TOPOLOGY" == 4x4x4 && "${TPU_TOPOLOGY:-}" == 4x4x4 && -n "${TPU_TOPOLOGY_WRAP:-}" ]]; then
  SLICE_WRAP=$TPU_TOPOLOGY_WRAP
fi
export POD_IP=${HOST_IPS[$HOST_RANK]}
export MASTER_ADDRESS=${HOST_IPS[0]}
# vLLM's data-parallel ZMQ sockets take a numeric address: NATIVE_DP_ADDRESS is host 0's when the host list holds names.
export DP_ADDRESS=${NATIVE_DP_ADDRESS:-$MASTER_ADDRESS}
export VLLM_HOST_IP="$POD_IP"
export TORCH_TPU_DP_MASTER_ADDR="$MASTER_ADDRESS"
export PYTHON_BIN=${PYTHON_BIN:-python3}
export VLLM_BIN=${VLLM_BIN:-$(command -v vllm)}
export DP_START_RANK=$((HOST_RANK * 2))
NATIVE_RUN_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export NATIVE_RUN_DIR
# Let the worker launcher assign distributed ranks.
unset RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT
# NATIVE_PRELOAD: libraries the platform needs preloaded next to tcmalloc (e.g. an IPv6 socket shim).
export LD_PRELOAD=${NATIVE_PRELOAD:+$NATIVE_PRELOAD:}${TCMALLOC_LIBRARY:-/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4}
export TZ=Asia/Shanghai
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=224
export MALLOC_ARENA_MAX=16
export LIBTPU_INIT_ARGS='--xla_tpu_use_dynamic_smem_negotiation=true --xla_tpu_sparse_core_all_reduce_offload_min_size_in_bytes=67108864 --xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes=67108864 --xla_tpu_enable_diagnostic_coordinator=false --tpu_core_dump_directory=/dev/shm/tpu_core_dumps --tpu_core_dump_arch_states=TPU_CORE_DUMP_ARCH_STATE_MINIMAL,TPU_CORE_DUMP_ARCH_STATE_TC,TPU_CORE_DUMP_ARCH_STATE_SCS,TPU_CORE_DUMP_ARCH_STATE_SC_TEC,TPU_CORE_DUMP_ARCH_STATE_SC_SGE --xla_tpu_report_hlo_details_in_core_dump=true --xla_tpu_use_enhanced_launch_barrier=true'
export TPU_ACCELERATOR_TYPE=tpu7x-$((NUM_HOSTS * 8))
export TPU_CHIPS_PER_HOST_BOUNDS=2,2,1
export TPU_HOST_BOUNDS=$SLICE_HOST_BOUNDS
export TPU_TOPOLOGY=$SLICE_TOPOLOGY
export TPU_TOPOLOGY_WRAP=$SLICE_WRAP
export TPU_SKIP_MDS_QUERY=true
export TPU_VISIBLE_CHIPS=0,1,2,3,4,5,6,7
export TPU_MULTIHOST_BACKEND=mp
export TPU_PROCESS_PORT=8471
export TPU_SIDE_CHANNEL_PORT=19600
export TPU_PREMAPPED_BUFFER_SIZE=4294967296
export TPU_VLLM_SKIP_DYNAMIC_SMEM_NEGOTIATION_FLAG=1
export TPU_GDN_CONV_STATE_TILE_PAD=1
export TPU_GDN_CONV_QK_PAIR_LAYOUT=1
export TPU_PARALLEL_PRECOMPILE=1
export TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS=false
export XLA_FLAGS=--xla_enable_hlo_sharding_v3=false
export USE_BATCHED_RPA_LONGCTX=1
export TPU_ROPE_CACHE_TRUNCATE=1
# Keep the rotary table row-major on device: the position gather reads it
# that way, and max-model-len 1M leaves truncation nothing to cut.
export TPU_ROPE_CACHE_ROW_MAJOR=${TPU_ROPE_CACHE_ROW_MAJOR:-1}
export VLLM_TARGET_DEVICE=tpu
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_KV_CACHE_LAYOUT=HND
export VLLM_TPU_DISABLE_EAGLE_BLOCK_DROP=1
export VLLM_PLUGINS=torchtpu,torchtpu_layers
export TORCH_TPU_DP_MASTER_PORT=29750
export VLLM_NO_USAGE_STATS=1
export VLLM_DO_NOT_TRACK=1
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S:-1800}
export VLLM_HOST_IP="$POD_IP"
export PYTHONPATH="$NATIVE_RUN_DIR"
# Resolve package locations from the active Python environment.
export TPU_LIBRARY_PATH=${TPU_LIBRARY_PATH:-$("$PYTHON_BIN" -c 'from importlib.metadata import distribution; print(distribution("libtpu").locate_file("libtpu/libtpu.so"))')}
TORCH_LIBRARY_DIR=$("$PYTHON_BIN" -c 'from importlib.metadata import distribution; print(distribution("torch").locate_file("torch/lib"))')
export LD_LIBRARY_PATH="$TORCH_LIBRARY_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$NATIVE_RUN_DIR/compile-cache}
export TORCH_TPU_TIER2_COMPILATION_CACHE="native_decode_${POD_IP}"
