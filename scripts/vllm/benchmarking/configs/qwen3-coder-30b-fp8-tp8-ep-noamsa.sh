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
# qwen3-coder-30b-fp8-tp8-ep without the libtpu 0.0.42.1 workaround
# --xla_tpu_alternate_memory_benefit_scaling_factor_for_large_buffers=0 (#370).
# If TPOT and TTFT drop to about bf16's (11.8 ms, 73 ms) on v6e, the flag is the
# cost. The flag was added because the batched-RPA kernel halted on 0.0.42.1;
# a hang at startup or on the first request means the bug is still there.

# shellcheck source=scripts/vllm/benchmarking/configs/qwen3-coder-30b-fp8-tp8-ep.sh
source "$(dirname "${BASH_SOURCE[0]}")/qwen3-coder-30b-fp8-tp8-ep.sh"

LIBTPU_INIT_ARGS="${LIBTPU_INIT_ARGS//--xla_tpu_alternate_memory_benefit_scaling_factor_for_large_buffers=0/}"
export LIBTPU_INIT_ARGS
case "$LIBTPU_INIT_ARGS" in
    *alternate_memory_benefit_scaling_factor_for_large_buffers*)
        echo "ERROR: the flag is still in LIBTPU_INIT_ARGS='${LIBTPU_INIT_ARGS}'" >&2
        exit 1
        ;;
esac
echo "EXPERIMENT ${BASH_SOURCE[0]##*/}: LIBTPU_INIT_ARGS='${LIBTPU_INIT_ARGS}'"
