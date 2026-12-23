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
# Verify that `vllm_torchtpu.experimental.export --export-mode model` succeeds
# and passes artifact validation across representative nightly model configs.
#
# Usage:
#   bash scripts/vllm/export/verify_nightly_export.sh [config_name ...]
#
# If no config names are passed, runs the default single-host TPU7x matrix.

set -euo pipefail

OUTPUT_ROOT="${EXPORT_VERIFY_DIR:-${TMPDIR:-/tmp}/nightly_export_verify}"
mkdir -p "${OUTPUT_ROOT}"

DEFAULT_CONFIGS=(
  qwen3-0.6b-tp1
  qwen3-coder-30b-fp8-tp8-ep
  qwen3-30b-a3b-nvfp4-tp8-ep
  qwen3-30b-a3b-fp4-moe-tp8-ep
  deepseek-v2-tp8-ep
  qwen3.5-35b-fp8-tp4-ep
  qwen3.5-35b-fp8-dp4-tp2-ep
  qwen3.5-35b-fp8-dp8-ep
  qwen3.5-397b-fp8-tp1-dp8-ep
  beam-1.0-501b-fp8-tp8-ep
  gemma-4-31b-fp8-dp4-tp2-text
)

if [[ $# -gt 0 ]]; then
  CONFIGS=("$@")
else
  CONFIGS=("${DEFAULT_CONFIGS[@]}")
fi

run_export() {
  local name="$1"
  shift
  local out_dir="${OUTPUT_ROOT}/${name}"
  rm -rf "${out_dir}"
  echo "=== [export-gate] Exporting ${name} -> ${out_dir} ==="
  "$@" --export-mode model --output-dir "${out_dir}" \
    --max-model-len 2048 --max-num-seqs 32 --max-num-batched-tokens 256 \
    --token-buckets 16,256 --req-buckets 8,32
  rm -rf "${out_dir}"
  echo "=== [export-gate] PASSED: ${name} ==="
}

failed=()
for cfg in "${CONFIGS[@]}"; do
  case "${cfg}" in
    qwen3-0.6b-tp1)
      run_export "${cfg}" python3 -m vllm_torchtpu.experimental.export \
        --model Qwen/Qwen3-0.6B --tensor-parallel-size 1 \
        --attention-backend CUSTOM || failed+=("${cfg}")
      ;;
    qwen3-coder-30b-fp8-tp8-ep)
      run_export "${cfg}" python3 -m vllm_torchtpu.experimental.export \
        --model Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8 \
        --tensor-parallel-size 8 --enable-expert-parallel \
        --quantization fp8 --attention-backend CUSTOM || failed+=("${cfg}")
      ;;
    qwen3-30b-a3b-nvfp4-tp8-ep)
      run_export "${cfg}" python3 -m vllm_torchtpu.experimental.export \
        --model nvidia/Qwen3-30B-A3B-NVFP4 \
        --tensor-parallel-size 8 --enable-expert-parallel \
        --quantization modelopt_fp4 --attention-backend CUSTOM || failed+=("${cfg}")
      ;;
    qwen3-30b-a3b-fp4-moe-tp8-ep)
      run_export "${cfg}" env QUANTIZE_ON_LOAD_PREFIXES=experts \
        MOE_REQUANTIZE_WEIGHT_DTYPE=fp4 \
        python3 -m vllm_torchtpu.experimental.export \
        --model Qwen/Qwen3-30B-A3B \
        --tensor-parallel-size 8 --enable-expert-parallel || failed+=("${cfg}")
      ;;
    deepseek-v2-tp8-ep)
      run_export "${cfg}" env VLLM_MLA_DISABLE=0 \
        python3 -m vllm_torchtpu.experimental.export \
        --model deepseek-ai/DeepSeek-V2 \
        --tensor-parallel-size 8 --enable-expert-parallel \
        --kv-cache-dtype fp8 --attention-backend CUSTOM || failed+=("${cfg}")
      ;;
    qwen3.5-35b-fp8-tp4-ep)
      run_export "${cfg}" env USE_MOE_SPARSE_CORE=1 \
        python3 -m vllm_torchtpu.experimental.export \
        --model Qwen/Qwen3.5-35B-A3B-FP8 \
        --tensor-parallel-size 4 --enable-expert-parallel \
        --quantization fp8 --block-size 256 \
        --limit-mm-per-prompt '{"image":0,"video":0}' || failed+=("${cfg}")
      ;;
    qwen3.5-35b-fp8-dp4-tp2-ep)
      run_export "${cfg}" env USE_MOE_SPARSE_CORE=1 \
        python3 -m vllm_torchtpu.experimental.export \
        --model Qwen/Qwen3.5-35B-A3B-FP8 \
        --tensor-parallel-size 2 --data-parallel-size 4 --enable-expert-parallel \
        --quantization fp8 --block-size 256 \
        --limit-mm-per-prompt '{"image":0,"video":0}' || failed+=("${cfg}")
      ;;
    qwen3.5-35b-fp8-dp8-ep)
      run_export "${cfg}" env USE_MOE_SPARSE_CORE=1 \
        python3 -m vllm_torchtpu.experimental.export \
        --model Qwen/Qwen3.5-35B-A3B-FP8 \
        --tensor-parallel-size 1 --data-parallel-size 8 --enable-expert-parallel \
        --quantization fp8 --block-size 256 \
        --limit-mm-per-prompt '{"image":0,"video":0}' || failed+=("${cfg}")
      ;;
    qwen3.5-397b-fp8-tp1-dp8-ep)
      run_export "${cfg}" env USE_MOE_SPARSE_CORE=1 \
        ONEHOT_MOE_PERMUTE_THRESHOLD=32768 \
        python3 -m vllm_torchtpu.experimental.export \
        --model Qwen/Qwen3.5-397B-A17B-FP8 \
        --tensor-parallel-size 1 --data-parallel-size 8 --enable-expert-parallel \
        --quantization fp8 --kv-cache-dtype fp8 --attention-backend CUSTOM \
        --block-size 256 --language-model-only \
        --limit-mm-per-prompt '{"image":0,"video":0}' || failed+=("${cfg}")
      ;;
    beam-1.0-501b-fp8-tp8-ep)
      run_export "${cfg}" env VLLM_KV_CACHE_LAYOUT=HND \
        python3 -m vllm_torchtpu.experimental.export \
        --model reflection/Beam-1.0-501B-A23B-FP8 \
        --tensor-parallel-size 8 --enable-expert-parallel \
        --dtype bfloat16 --kv-cache-dtype fp8 --attention-backend CUSTOM \
        --block-size 256 || failed+=("${cfg}")
      ;;
    gemma-4-31b-fp8-dp4-tp2-text)
      run_export "${cfg}" python3 -m vllm_torchtpu.experimental.export \
        --model RedHatAI/gemma-4-31B-it-FP8-Dynamic \
        --tensor-parallel-size 2 --data-parallel-size 4 \
        --attention-backend CUSTOM --block-size 256 \
        --limit-mm-per-prompt '{"image":0,"video":0}' || failed+=("${cfg}")
      ;;
    *)
      echo "Unknown export verification config: ${cfg}" >&2
      failed+=("${cfg}")
      ;;
  esac
done

if [[ ${#failed[@]} -gt 0 ]]; then
  echo "=== [export-gate] FAILED configs (${#failed[@]}): ${failed[*]} ===" >&2
  exit 1
fi
echo "=== [export-gate] ALL ${#CONFIGS[@]} configs PASSED ==="
