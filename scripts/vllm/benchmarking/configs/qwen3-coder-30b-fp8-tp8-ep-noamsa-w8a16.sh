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

# EXPERIMENT (jayen/libtpu-flag-experiment, never merged).
# qwen3-coder-30b-fp8-tp8-ep-noamsa (libtpu flag removed) with the FP8 dense
# linears (attention qkv_proj / o_proj) kept on bf16 activations (W8A16) for
# every token bucket, so they skip the per-call FP8 activation quantization
# that v6e (no FP8 MXU) only converts back. Compared with -noamsa, this sizes
# the share of the remaining FP8-vs-bf16 gap that comes from that quantization.
# 8192 = --max-num-batched-tokens, the largest token bucket. MoE experts are
# not affected: gmm_v2 already runs W8A16 on v6e.

# shellcheck source=scripts/vllm/benchmarking/configs/qwen3-coder-30b-fp8-tp8-ep-noamsa.sh
source "$(dirname "${BASH_SOURCE[0]}")/qwen3-coder-30b-fp8-tp8-ep-noamsa.sh"

export TPU_FP8_LINEAR_W8A16_MAX_ROWS=8192
echo "EXPERIMENT qwen3-coder-30b-fp8-tp8-ep-noamsa-w8a16: TPU_FP8_LINEAR_W8A16_MAX_ROWS=${TPU_FP8_LINEAR_W8A16_MAX_ROWS}"
