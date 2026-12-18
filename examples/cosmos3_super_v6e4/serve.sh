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
#
# Serve nvidia/Cosmos3-Super on one TPU v6e-4 (2x2) slice: INT8 weights,
# FP8 KV cache, TP=2 x DP=2. See README.md for what each group of flags does.
#
# Usage: bash serve.sh /path/to/Cosmos3-Super [extra vllm serve args]
#
# Expects this branch at $REPO (default /workspace/vllm-torchtpu) on top of
# the vllm/vllm-torchtpu:nightly-20261201-a1000e0-v0.34.0 image.
set -eo pipefail

MODEL_PATH="${1:?usage: serve.sh MODEL_PATH [extra vllm serve args]}"
shift
REPO="${REPO:-/workspace/vllm-torchtpu}"

# Pair each TP group on 1-hop ICI neighbours. The /dev/vfio minor order differs
# between hosts, so pick the device order that yields DP0=(0,1), DP1=(2,3).
if [ -z "${VLLM_TPU_DEVICE_ORDER:-}" ]; then
  VLLM_TPU_DEVICE_ORDER="$(python3 - <<'EOF'
import os
try:
    minors = tuple(os.minor(os.stat(f"/dev/vfio/{i}").st_rdev) for i in range(4))
except OSError:
    minors = None
print("1,3,2,0" if minors in ((1, 0, 2, 3), (0, 1, 3, 2)) else "0,2,1,3")
EOF
)"
fi
export VLLM_TPU_DEVICE_ORDER

export VLLM_PLUGINS=torchtpu
export PYTHONPATH="${REPO}/src:${REPO}${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS=false
export HF_HUB_OFFLINE=1
export TPU_PARALLEL_PRECOMPILE=0

# Weights: INT8 decoder and lm_head, quantized on the host while loading.
export QUANTIZE_ON_LOAD_PREFIXES="${QUANTIZE_ON_LOAD_PREFIXES:-language_model.model.layers,lm_head}"
export REQUANTIZE_WEIGHT_DTYPE=int8
export TPU_STREAMING_INT8_LOAD=1

# Host side: CPU pinning, AOT guard skip, upload reuse, DP prefill balancing.
export TPU_PREMAPPED_BUFFER_SIZE="${TPU_PREMAPPED_BUFFER_SIZE:-2147483648}"
export TPU_WORKER_CPU_PIN=1
export TPU_WORKER_CPU_PIN_SKIP=2
export TPU_AOT_SKIP_GUARD_CHECK=1
export TPU_TOKEN_PADDING_SKIP_UNCHANGED=1
export TPU_COMPILED_TEXT_EMBED=1
export TPU_DP_PREFILL_LB=1

# Vision encoder: replicated ViT, chunk-parallel video, fused v6e ViT blocks.
export MM_ENCODER_FRAME_CHUNK_PATCH_SIZE=11200
export TPU_LOCAL_VIT_NO_COLLECTIVES=1
export TPU_CHUNK_PARALLEL_VIT=1
export TPU_VIT_ASYNC_CHUNK_GATHER=1
export TPU_VIT_SP_LOCAL_HALO=1
export TPU_V6E_VISION_FLASH_1024=1
export TPU_V6E_VISION_FLASH_V2=1
export TPU_V6E_VISION_BACKBONE_FUSION=1
export TPU_SP_VISION=0
export TPU_ZERO_DEEPSTACK_DECODE_CACHE=1
export TPU_TRANSIENT_DEEPSTACK=1

# Structured output + speculative decoding (grammar jump-forward + suffix cache).
export VLLM_TPU_FAST_TOKEN_SUBSTITUTION=1
export TPU_XGRAMMAR_JUMP_SPEC=1
export TPU_XGRAMMAR_SUFFIX_TRIE=1
export TPU_XGRAMMAR_SUFFIX_EXPECTED_DP=1
export TPU_XGRAMMAR_SUFFIX_PER_SCHEMA=1
export TPU_XGRAMMAR_SUFFIX_MAX_NGRAM=6
export TPU_XGRAMMAR_ADAPTIVE_K=1
export TPU_XGRAMMAR_SUFFIX_MIN_PROB=0.20
export TPU_XGRAMMAR_SUFFIX_MIN_COUNT=1
export TPU_XGRAMMAR_SUFFIX_CACHE_SIZE=64
export TPU_SHARDED_STRUCTURED_GREEDY=1
export TPU_SHARDED_STRUCTURED_GREEDY_PALLAS=1
export TPU_SHARDED_STRUCTURED_GREEDY_PALLAS_SINGLE_COPY=1
export TPU_HOST_GREEDY_SPEC_VERIFY=1

# Attention: v6e batched RPA tuning, cascade decode, head-major mixed prefill.
export TPU_DEFER_KV_QUANT=1
export TPU_RPAD_DECODE_BATCH_SIZE=4
export TPU_RPAD_MAX_BKV_SZ=1024
export TPU_RPAD_FULL_BQ_C=1
export TPU_RPAD_M256_MAX_DQ=6
export TPU_CASCADE_DECODE_MIN_TOKENS=256
export TPU_CASCADE_DECODE_MAX_TOKENS=256
export TPU_CASCADE_MIN_DECODE_REQS=4
export TPU_CASCADE_MIN_SHARED_PAGES=2
export TPU_V6E_HEADMAJOR_MIXED_PREFILL=1

# INT8 sequence-parallel prefill (TP=2 ring) and fused prefill kernels.
export TPU_SP_INT8_MIN_TOKENS=4096
export TPU_SP_INT8_RING_V2=1
export TPU_V6E_FUSED_INT8_PREFILL=1
export TPU_V6E_FUSED_SWIGLU_DOWN=1
export TPU_V6E_FUSED_INT8_MLP_V2=1
export TPU_V6E_SPLIT_RING_MLP=1
export TPU_V6E_FUSED_QKV_HEAD_MAJOR=1
export TPU_V6E_FUSED_QK_NORM_ROPE=1
export TPU_V6E_FUSED_QKV_QK_NORM_ROPE=1
export TPU_V6E_FUSED_NORM_QUANT=1
export TPU_V6E_FUSED_ADD3_NORM_QUANT=1
export TPU_FP8_LINEAR_W8A16_MAX_ROWS=256

# Collectives: SparseCore offload, 64 MiB scoped VMEM.
export SC_ALLREDUCE_ALLGATHER_OFFLOAD_MIN_BYTES=33554432
export LIBTPU_INIT_ARGS="--xla_tpu_enable_sparse_core_collective_offload_all_reduce=true \
--xla_tpu_sparse_core_all_reduce_offload_min_size_in_bytes=33554432 \
--xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=true \
--xla_tpu_enable_sparse_core_collective_offload_all_gather=true \
--xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes=1048576 \
--xla_tpu_all_gather_collective_matmul_mode=none \
--xla_tpu_reduce_scatter_collective_matmul_mode=none \
--xla_tpu_scoped_vmem_limit_kib=65536 \
--xla_tpu_use_enhanced_launch_barrier=false \
--xla_jf_emit_global_barrier_at_start=false \
--xla_tpu_buffer_assignment_enable_fast_merge_fallback=false \
--xla_tpu_use_tc_device_shape_on_sc=true"

MM_KWARGS='{"images_kwargs": {"size": {"longest_edge": 1048576, "shortest_edge": 65536}}, "videos_kwargs": {"size": {"longest_edge": 22937600, "shortest_edge": 4096}, "num_frames": 16}}'
COMP_CFG='{"compile_sizes": [32, 64, 128, 256, 1536, 3072, 11520], "cudagraph_mm_encoder": true, "encoder_cudagraph_max_vision_items_per_batch": 4, "encoder_cudagraph_max_frames_per_batch": 8, "encoder_cudagraph_token_budgets": [576, 1280, 1792, 2304, 2816]}'
SPEC_CFG='{"method": "ngram", "num_speculative_tokens": 9, "prompt_lookup_max": 1}'

exec vllm serve "${MODEL_PATH}" \
  --served-model-name nvidia/Cosmos3-Super \
  --host 0.0.0.0 \
  --port 8000 \
  --api-server-count 4 \
  --tensor-parallel-size 2 \
  --data-parallel-size 2 \
  --max-model-len 16384 \
  --max-num-batched-tokens 11520 \
  --max-num-seqs "${MAX_NUM_SEQS:-96}" \
  --renderer-num-workers 2 \
  --kv-cache-dtype fp8_e4m3 \
  --gpu-memory-utilization 0.91 \
  --block-size 256 \
  --limit-mm-per-prompt '{"image": 3, "video": 1}' \
  --mm-processor-kwargs "${MM_KWARGS}" \
  --media-io-kwargs '{"video": {"fps": 30}}' \
  --mm-encoder-tp-mode weights \
  --disable-chunked-mm-input \
  --compilation-config "${COMP_CFG}" \
  --speculative-config "${SPEC_CFG}" \
  --additional-config '{"tpu_rope_in_graph": true}' \
  --structured-outputs-config '{"backend": "xgrammar"}' \
  --attention-backend CUSTOM \
  "$@"
