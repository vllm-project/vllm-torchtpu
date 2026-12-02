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
"""FlashNucleus: fused LM-head projection and certified lane-parallel sampling."""

from vllm_torchtpu.kernels.flash_nucleus.kernel import (
    CERT_PROB_MARGIN,
    DEFAULT_K_LANE,
    INT32_MAX,
    LANE_WIDTH,
    LOG2E,
    NEG_INF,
    SAMPLING_EPS,
    flash_nucleus_exact,
    flash_nucleus_sample_from_monoid,
    flash_nucleus_shard_xla,
    flash_nucleus_single_shard_exact,
    flash_nucleus_tp_shard_exact,
)
from vllm_torchtpu.kernels.flash_nucleus.pallas_kernel import (
    flash_nucleus_shard_pallas,
    is_pallas_supported,
    select_block_sizes,
    tpu_vmem_capacity_bytes,
)

__all__ = [
    "CERT_PROB_MARGIN",
    "DEFAULT_K_LANE",
    "INT32_MAX",
    "LANE_WIDTH",
    "LOG2E",
    "NEG_INF",
    "SAMPLING_EPS",
    "flash_nucleus_exact",
    "flash_nucleus_sample_from_monoid",
    "flash_nucleus_shard_pallas",
    "flash_nucleus_shard_xla",
    "flash_nucleus_single_shard_exact",
    "flash_nucleus_tp_shard_exact",
    "is_pallas_supported",
    "select_block_sizes",
    "tpu_vmem_capacity_bytes",
]
