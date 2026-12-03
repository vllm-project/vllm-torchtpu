#!/usr/bin/env bash
# In the pod, from /workspace/vllm-torchtpu: the engine's MoE env and LIBTPU_INIT_ARGS, then the given command.
L=benchmarks/dsv41_tpu7x/scripts/mh/launch_dsv41_mh_decode.sh
eval "$(grep -E '^export (TPU_MOE_COLLECTION_CHUNK_SIZE|USE_MOE_FUSED_EP_KERNEL|MOE_REQUANTIZE_BLOCK_SIZE|VLLM_TPU_MOE_FP8_DISPATCH|VLLM_DSV41_MOE_EP_V2_MAX_LOCAL_TOKENS|VLLM_DSV41_MOE_FP4_PATH_C_MAX_TOKENS)=' $L)"
eval "$(grep '^export LIBTPU_INIT_ARGS=' $L)"
export VLLM_DSV41_PURE_20L_PREFILL=0 MOE_FUSED_EP_V2_HEIGHT_RUNGS_OVERRIDE=1 VLLM_DSV41_MOE_V2_CAPACITY=128
env | grep -E "MOE|LIBTPU" | sort | cut -c1-200
exec "$@"
