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
# Tencent Hy4-Flash-FP8 on a TPU v6e-8: TP=8 with EP, the `chat` profile of
# models/hy_v4_flash, and DFly at 7 draft tokens per step with the retrained
# hidden correction (OswaldHe123/hy4-flash-drafter, pinned revision below).
# Prompts are 1,024-token sonnet slices (vLLM's create_txt_slices_dataset
# over benchmarks/sonnet.txt at v0.10.0, seed 0), sent without a chat
# template; each request decodes 1,024 tokens with EOS ignored. Greedy, at
# concurrency 1 and 256.
#
# The verify of sampled drafts from the lm_head's vocabulary shards can be
# turned off for a comparison: run BENCHMARK_TEMPERATURE=1 once as is and
# once with HY4_VOCAB_PARALLEL_VERIFY=false. run_benchmarks.sh sets its own
# CONCURRENCY_OPTIONS before it sources this file, so pick other
# concurrencies with a config that sources this one and assigns
# CONCURRENCY_OPTIONS.
MODEL="tencent/Hy4-flash-FP8"
TENSOR_PARALLELISM=8
DATA_PARALLELISM=1
ENABLE_EP=true
QUANTIZATION=""
KV_CACHE_DTYPE="fp8"
MAX_MODEL_LEN=34816
MAX_NUM_BATCHED_TOKENS=1024
MAX_NUM_SEQS=256
# vLLM's default; run_benchmarks.sh's 0.95 leaves too little HBM outside the
# KV cache for the warm-up of 7 draft tokens per step at 256 sequences.
GPU_MEMORY_UTILIZATION=0.92
SERVER_READY_WAIT_MIN=120

export TPU_GREEDY_TOP_TOKENS=1
export TPU_SPARSE_MLA_NOPE_LAYOUT=tensorcore
export TPU_SPARSE_MLA_ROPE_LAYOUT=tensorcore
export USE_MOE_SPARSE_CORE=0
export TPU_MOE_SKIP_PADDED_TOKENS=1
export ONEHOT_MOE_PERMUTE_THRESHOLD=1024
export LIBTPU_INIT_ARGS="${LIBTPU_INIT_ARGS:---xla_tpu_rerun_latency_hiding_scheduler_post_sc_assignment=true}"

DRAFTER_REVISION=f29c63b649651561696d35a665a586656225b30a
DFLY_WEIGHTS=$(python3 -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('OswaldHe123/hy4-flash-drafter', 'hidden_correction_k7.safetensors', revision='$DRAFTER_REVISION'))")
HY4_VOCAB_PARALLEL_VERIFY="${HY4_VOCAB_PARALLEL_VERIFY:-true}"
EXTRA_SERVE_ARGS="${EXTRA_SERVE_ARGS:+$EXTRA_SERVE_ARGS }--enable-ep-weight-filter --no-enable-prefix-caching"
EXTRA_SERVE_ARGS+=' --speculative-config={"method":"dfly","num_speculative_tokens":7}'
EXTRA_SERVE_ARGS+=" --additional-config={\"hy4_flash\":{\"profile\":\"chat\",\"dfly_weights\":\"$DFLY_WEIGHTS\",\"debug\":{\"vocab_parallel_verify\":$HY4_VOCAB_PARALLEL_VERIFY}}}"

SONNET_DIR="${HY4_SONNET_DIR:-$HOME/.cache/hy4_flash_bench}"
DATASET_NAME="custom"
DATASET_PATH="$SONNET_DIR/sonnet_isl1024_osl1024.jsonl"
if [ ! -s "$DATASET_PATH" ]; then
    mkdir -p "$SONNET_DIR"
    curl -fsSL -o "$SONNET_DIR/sonnet.txt" \
        https://raw.githubusercontent.com/vllm-project/vllm/v0.10.0/benchmarks/sonnet.txt
    echo "d58663195ba6780da5f029b920c7ac00cad1e435ee1df7e03bf9ec2470f8dea4  $SONNET_DIR/sonnet.txt" |
        sha256sum -c - >&2
    python3 -m vllm.benchmarks.datasets.create_txt_slices_dataset \
        --input "$SONNET_DIR/sonnet.txt" --output "$DATASET_PATH" \
        --tokenizer "$MODEL" --trust-remote-code \
        --num-prompts 320 --input-len 1024 --output-len 1024 --seed 0 >&2
fi
EXTRA_BENCH_ARGS="${EXTRA_BENCH_ARGS:+$EXTRA_BENCH_ARGS }--skip-chat-template --custom-output-len 1024 --ignore-eos"
ISL_OSL_CONFIGS="1024:1024"
CONCURRENCY_OPTIONS="1 256"
BENCHMARK_TEMPERATURE="${BENCHMARK_TEMPERATURE:-0}"
# The sonnet slices have fixed lengths, so the random-length ratio is unused
# (run_benchmarks.sh passes it only with the random dataset); it must be set.
RANDOM_RANGE_RATIO="0"
LM_EVAL_TASKS="mmlu_pro"
# Hy4-Flash's chat template switches reasoning with `reasoning_effort`
# (`no_think` or `high`; the default is `high`). It ignores the
# `enable_thinking` that run_eval_flow.sh passes. LM_EVAL_GEN_KWARGS replaces
# the flow's gen_kwargs, so it repeats the other two.
LM_EVAL_GEN_KWARGS='{"continue_final_message": true, "add_generation_prompt": false, "chat_template_kwargs": {"reasoning_effort": "no_think"}}'
EVAL_TOLERANCE="0.02"
