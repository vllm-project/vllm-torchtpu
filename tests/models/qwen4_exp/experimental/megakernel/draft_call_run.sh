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
# Word splitting of the unquoted flag variables is intended.
# shellcheck disable=SC2086,SC2163
cd /workspace/vllm-torchtpu || exit
B=/root/cloud-devkit/vllm-torchtpu/tests/models/qwen4_exp/experimental/megakernel/tpu_bench_draft_call.py
python3 $B --reqs 1,4,16 --T 1 --served-flags --iters 5 --profile /tmp/dprof 2>&1 | grep -E "T=|Error|File \"/(root|workspace)"
python3 $B --reqs 1,4 --T 4 --served-flags --iters 5 --profile /tmp/dprof4 2>&1 | grep -E "T=|Error|File \"/(root|workspace)"
