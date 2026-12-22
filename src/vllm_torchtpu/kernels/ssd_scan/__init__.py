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
"""Pallas TPU kernels for Mamba-2 and Mamba-3 Selective State Space (SSD) scan."""

from vllm_torchtpu.kernels.ssd_scan.ssd3_fused_pallas import (
    TPU_SSD3_BLOCK_LEN,
    PackedSSD3Prefill,
    is_supported_by_ssd3_decode_pallas,
    is_supported_by_ssd3_fused_pallas,
    is_supported_by_ssd3_prefill_pallas,
    ssd3_decode_inplace_pallas,
    ssd3_fused_ragged_prefill_pallas,
)
from vllm_torchtpu.kernels.ssd_scan.ssd_scan import (
    chunk_scan_pallas,
    chunk_state_pallas,
)
from vllm_torchtpu.kernels.ssd_scan.tuned_params import (
    TunableParams,
    TuningKey,
    get_tuned_params,
    tuned_params_mapping,
)

__all__ = [
    "PackedSSD3Prefill",
    "TPU_SSD3_BLOCK_LEN",
    "TunableParams",
    "TuningKey",
    "chunk_scan_pallas",
    "chunk_state_pallas",
    "get_tuned_params",
    "is_supported_by_ssd3_decode_pallas",
    "is_supported_by_ssd3_fused_pallas",
    "is_supported_by_ssd3_prefill_pallas",
    "ssd3_decode_inplace_pallas",
    "ssd3_fused_ragged_prefill_pallas",
    "tuned_params_mapping",
]
