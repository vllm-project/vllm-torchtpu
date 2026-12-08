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
# qwen3-coder-30b-tp8-ep (bf16) plus the libtpu flag that only
# qwen3-coder-30b-fp8-tp8-ep sets. If bf16 slows down on v6e by about as much
# as FP8 trails bf16 (TPOT 15.5 vs 11.8 ms, TTFT 199 vs 73 ms), the flag, not
# FP8, is the cost.

# shellcheck source=scripts/vllm/benchmarking/configs/qwen3-coder-30b-tp8-ep.sh
source "$(dirname "${BASH_SOURCE[0]}")/qwen3-coder-30b-tp8-ep.sh"

export LIBTPU_INIT_ARGS="${LIBTPU_INIT_ARGS:-} --xla_tpu_alternate_memory_benefit_scaling_factor_for_large_buffers=0"
echo "EXPERIMENT qwen3-coder-30b-tp8-ep-amsa0: LIBTPU_INIT_ARGS='${LIBTPU_INIT_ARGS}'"
