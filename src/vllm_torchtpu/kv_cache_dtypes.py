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
"""TPU-only ``--kv-cache-dtype`` values, registered with vLLM.

vLLM's ``register_kv_cache_dtype`` adds a value to the ``CacheConfig``
validator and to ``STR_DTYPE_TO_TORCH_DTYPE`` of the calling process, so
``register_kv_cache_dtypes`` runs from the ``vllm.general_plugins`` entry
point, which vLLM loads in the frontend (before the first ``VllmConfig``), the
engine core and every worker. This module itself does not import vLLM, so the
platform module can import the names below.
"""

import torch

from vllm_torchtpu import envs

# Per-token FP4 KV cache of the batched RPA (CUSTOM) backend: K/V packed as
# FP4 (e2m1), two values per uint8, with one bf16 or fp32 scale per token and
# KV head (TPU_KV_CACHE_PER_TOKEN_SCALE_DTYPE) in each token's row. Not
# upstream's "nvfp4", which is NVIDIA's layout with an fp8 scale per 16 values.
FP4_PER_TOKEN_HEAD = "fp4_per_token_head"


def per_token_fp4_scale_dtype() -> torch.dtype:
    """Dtype of the per-token FP4 KV scales (TPU_KV_CACHE_PER_TOKEN_SCALE_DTYPE)."""
    name = str(envs.TPU_KV_CACHE_PER_TOKEN_SCALE_DTYPE).lower()
    return torch.float32 if name in ("float32", "fp32") else torch.bfloat16


def register_kv_cache_dtypes() -> None:
    """Register the TPU-only KV cache dtypes with vLLM. Idempotent."""
    from vllm.config.cache import is_known_kv_cache_dtype, register_kv_cache_dtype
    from vllm.v1.kv_cache_interface import KVQuantMode

    if is_known_kv_cache_dtype(FP4_PER_TOKEN_HEAD):
        return

    @register_kv_cache_dtype(FP4_PER_TOKEN_HEAD)
    class _Fp4PerTokenHeadHandler:
        name = FP4_PER_TOKEN_HEAD

        def torch_dtype(self) -> torch.dtype:
            return torch.uint8

        def quant_mode(self) -> KVQuantMode:
            # The TPU attention backend picks its own kernels, so upstream's
            # generic quantized paths (per-token-head, nvfp4, ...) stay off.
            return KVQuantMode.CUSTOM
