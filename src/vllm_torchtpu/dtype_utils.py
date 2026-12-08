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
"""Pure PyTorch dtype helpers shared across model layers and TPU runtime modules."""

from __future__ import annotations

import torch

from vllm_torchtpu.kv_cache_dtypes import FP4_PER_TOKEN_HEAD

# TPU supports fp8 as a storage dtype, but it does not support converting from
# uint8 to fp32 directly. Because of this, TPU uses a different dtype mapping
# than GPU.
TPU_STR_DTYPE_TO_TORCH_DTYPE: dict[str, torch.dtype] = {
    "half": torch.half,
    "bfloat16": torch.bfloat16,
    "float": torch.float,
    "fp8": torch.float8_e4m3fn,
    "fp8_e4m3": torch.float8_e4m3fn,
    "fp8_e5m2": torch.float8_e5m2,
    "fp8_ds_mla": torch.uint8,
    "int8": torch.int8,
    "uint8": torch.uint8,
    # Per-token FP4 KV cache, packed two e2m1 values per uint8.
    FP4_PER_TOKEN_HEAD: torch.uint8,
}


def to_torch_dtype(dtype: str | torch.dtype) -> torch.dtype:
    """Converts a TPU dtype name or ``torch.dtype`` to a ``torch.dtype``."""
    if isinstance(dtype, torch.dtype):
        return dtype
    resolved = TPU_STR_DTYPE_TO_TORCH_DTYPE.get(dtype.lower().strip())
    if resolved is None:
        raise ValueError(f"Unsupported TPU dtype string: {dtype!r}")
    return resolved
