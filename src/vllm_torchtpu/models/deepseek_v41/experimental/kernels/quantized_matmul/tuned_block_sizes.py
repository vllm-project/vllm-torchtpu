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
# Copied from src/vllm_torchtpu/kernels/quantized_matmul/tuned_block_sizes.py at commit e1f83adb291c56d5a862f172a9c0ff88d3c03039
# (the code the DeepSeek-V4.1 agentx server was measured with). Temporary copy
# of the tables that code added; the rest is used from the shared module.
# Graduation merges it back into src/vllm_torchtpu/kernels/quantized_matmul/tuned_block_sizes.py.

# (TPU generation, tokens, input channels, output channels) ->
# (weight columns per tile, output rows per DMA, compiler VMEM budget).
# The budget includes spill headroom; it is not the device's VMEM capacity.
PROJECTION_ROPE_TUNING = {
    (7, 288, 1280, 32768): (8192, 48, 56 * 1024 * 1024),
}


# (TPU generation, tokens, K, N) -> (weight columns, quant rows, VMEM budget).
# v7 complete-call XPlane A/B: T240 23.419 -> 20.005 us; T288
# 25.288 -> 20.420 us. N=1024 balances weight refill and MXU work with two
# generations; input chunking and earlier refill did not improve the call.
BUFFERED_MATMUL_TUNING = {
    (7, 240, 8192, 5120): (1024, 32, 56 * 1024**2),
    (7, 288, 8192, 5120): (1024, 32, 56 * 1024**2),
    # DSpark main_proj (3 x 5120 target aux hidden -> 5120). v7 single-chip
    # A/B at T288, bitwise equal to xla_quantized_matmul: 48.7 -> 36.4 us;
    # windows 512 / 256 measured 40.1 / 45.7 us. About 44 MiB of scratch.
    (7, 288, 15360, 5120): (1024, 32, 60 * 1024**2),
}
