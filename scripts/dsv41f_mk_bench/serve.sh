#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Serve DeepSeek-V4.1-Flash on one TPU v7x host (4 chips, 8 TensorCores).
#
#   MODEL=/path/to/DeepSeek-V4.1-Flash scripts/dsv41f_mk_bench/serve.sh ENGINE [vllm serve args...]
#
# ENGINE
#   megakernel  TP8; decode and prefill run as megakernels
#   stock       TP1 x DP8 with expert parallelism (reference)
#
# Environment
#   MODEL          checkpoint directory (required)
#   SPEC           real:      DSpark k=5 (default)
#                  synthetic: DSpark k=5 with the acceptance length fixed at 3.51;
#                             for step-time benchmarks only, the served text
#                             is not the model's output
#                  none:      no speculative decoding
#   MAX_NUM_SEQS   request cap (default: megakernel 16, stock 8 per DP rank)
#   PREFILL        megakernel only: 0 runs prompts through the stock TP8 forward
#                  instead of the prefill megakernel (default 1)
#   PORT           default 8000
#   RUST_FRONTEND  path to a vllm-rs binary: serve the API with vLLM's Rust frontend
#
# Extra arguments are passed to vllm serve last and override the settings here,
# e.g. --compilation-config for compile sizes that match a different request cap.
set -euo pipefail

engine=${1:?usage: serve.sh megakernel|stock [vllm serve args...]}
shift
model=${MODEL:?set MODEL to the checkpoint directory}

export OMP_NUM_THREADS=1 VLLM_TARGET_DEVICE=tpu VLLM_USE_AOT_COMPILE=0 TORCHINDUCTOR_AUTOGRAD_CACHE=0
# Startup compiles for up to an hour.
export VLLM_ENGINE_READY_TIMEOUT_S=7200
# Host buffer of the weight streamer: 32 GiB.
export RUNAI_STREAMER_MEMORY_LIMIT=34359738368
# Skips libtpu's cloud metadata query at startup.
export TPU_SKIP_MDS_QUERY=1
# Topology-aware fused-EP MoE preprocessing (docs/developers_guide/moe_preprocessing.md)
# needs the first two flags, the megakernels the second (DMAs between the
# TensorCores of a chip); a fixed TPU clock state (DVFS) keeps runs comparable.
export MOE_FUSED_EP_PREPROCESS_BACKEND=topology
export LIBTPU_INIT_ARGS="${LIBTPU_INIT_ARGS:-} \
--xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes=0 \
--xla_mosaic_unsafe_allow_multicore_remote_dma=true --xla_tpu_dvfs_p_state=7"
case "${SPEC:-real}" in
  synthetic) spec=(--speculative-config "{\"method\":\"dspark\",\"num_speculative_tokens\":5,\"model\":\"$model\",\
\"rejection_sample_method\":\"synthetic\",\"synthetic_acceptance_length\":3.51}") ;;
  real) spec=(--speculative-config "{\"method\":\"dspark\",\"num_speculative_tokens\":5,\"model\":\"$model\"}") ;;
  none) spec=() ;;
  *) echo "SPEC must be synthetic, real or none" >&2; exit 2 ;;
esac

case "$engine" in
  megakernel)
    loader='{"load_format":"runai_streamer","prefill":true}'
    util=0.975
    if [[ "${PREFILL:-1}" == 0 ]]; then
      # The stock prompt path needs more free HBM for its compiled programs.
      loader='{"load_format":"runai_streamer"}'
      util=0.92
    fi
    engine_args=(
      --load-format megakernel --model-loader-extra-config "$loader"
      --tensor-parallel-size 8
      --additional-config '{"deepseek_v41":{"execution":"ced","moe":"gmm"}}'
      --max-num-seqs "${MAX_NUM_SEQS:-16}"
      --gpu-memory-utilization "$util"
      --compilation-config '{"compile_sizes":[128,2048]}'
    )
    ;;
  stock)
    export TPU_CHIPS_PER_PROCESS_BOUNDS=2,2,1 TPU_PROCESS_BOUNDS=1,1,1 TPU_VISIBLE_CHIPS=0,1,2,3
    # Token counts per rank and step at the default cap of 8: 16..48 for DSpark
    # (up to 8 x 6 rows), 16 for plain decode, 2048 for prefill chunks.
    sizes='[16,32,48,2048]'
    [[ "${SPEC:-real}" == none ]] && sizes='[16,2048]'
    engine_args=(
      --load-format runai_streamer
      --tensor-parallel-size 1 --data-parallel-size 8
      --additional-config '{"deepseek_v41":{"execution":"ced","moe":"fused_ep_w4a8"}}'
      --max-num-seqs "${MAX_NUM_SEQS:-8}"
      --gpu-memory-utilization 0.85
      --compilation-config "{\"compile_sizes\":$sizes}"
    )
    ;;
  *) echo "ENGINE must be megakernel or stock" >&2; exit 2 ;;
esac

if [[ -n "${RUST_FRONTEND:-}" ]]; then
  # The frontend's allocator (mimalloc) requests transparent huge pages; on a
  # host with fragmented memory their page faults compact memory inline and
  # stall requests for hundreds of milliseconds.
  export VLLM_USE_RUST_FRONTEND=1 VLLM_RUST_FRONTEND_PATH=$RUST_FRONTEND MIMALLOC_ALLOW_THP=0
fi

exec vllm serve "$model" \
  --served-model-name deepseek-v41 \
  --host 127.0.0.1 --port "${PORT:-8000}" \
  --api-server-count 1 \
  --enable-expert-parallel --enable-ep-weight-filter --language-model-only \
  --async-scheduling --enable-prefix-caching \
  --kv-cache-dtype fp8 --attention-config '{"indexer_kv_dtype":"fp8"}' \
  --engram-config '{"cpu_offload":true}' \
  --block-size 256 --max-num-batched-tokens 2048 --max-model-len 1048576 \
  --enable-prompt-tokens-details \
  "${engine_args[@]}" "${spec[@]}" "$@"
