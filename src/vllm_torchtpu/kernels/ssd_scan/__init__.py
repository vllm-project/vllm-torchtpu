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

from vllm_torchtpu.kernels.ssd_scan.mamba2_conv import (
    RaggedConvInput,
    ragged_conv1d_block_tokens,
    ragged_conv1d_pallas,
    ragged_conv1d_supported,
)
from vllm_torchtpu.kernels.ssd_scan.mamba2_decode import (
    mamba2_decode_fits_vmem,
    mamba2_decode_state_fits_resident,
    mamba2_decode_step,
    mamba2_decode_vmem_bytes,
)
from vllm_torchtpu.kernels.ssd_scan.ssd_ragged import (
    RAGGED_SSD_CHUNK_SIZE,
    ragged_conv_ssd_supported,
    ragged_ssd_block_rows,
    ragged_ssd_fits_vmem,
    ragged_ssd_pallas,
    ragged_ssd_supported,
    ragged_ssd_vmem_bytes,
)
from vllm_torchtpu.kernels.ssd_scan.ssd_scan import (
    chunk_recurrence_pallas,
    chunk_scan_pallas,
    chunk_state_pallas,
)

__all__ = [
    "RAGGED_SSD_CHUNK_SIZE",
    "RaggedConvInput",
    "ragged_conv_ssd_supported",
    "ragged_ssd_block_rows",
    "chunk_recurrence_pallas",
    "chunk_scan_pallas",
    "chunk_state_pallas",
    "mamba2_decode_fits_vmem",
    "mamba2_decode_state_fits_resident",
    "mamba2_decode_step",
    "mamba2_decode_vmem_bytes",
    "ragged_conv1d_block_tokens",
    "ragged_conv1d_pallas",
    "ragged_conv1d_supported",
    "ragged_ssd_fits_vmem",
    "ragged_ssd_pallas",
    "ragged_ssd_supported",
    "ragged_ssd_vmem_bytes",
]
