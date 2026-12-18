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
"""Gemma 4 dense FP8 decode megakernel plugin (stdlib-only at import)."""

from __future__ import annotations

from vllm_torchtpu.megakernel.core.runtime.contract import (
    FEATURE_KV_OFFLOAD,
    FEATURE_KV_TRANSFER,
    FEATURE_PREFIX_CACHING,
    FEATURE_SPEC_DECODE,
    PAR_DP,
    PAR_TP,
    TpuMonoSpec,
)

DECLINE_UNSUPPORTED_ARCH = "gemma4_unsupported_arch"
DECLINE_UNSUPPORTED_QUANT = "gemma4_unsupported_quant"
DECLINE_UNSUPPORTED_CONFIG = "gemma4_unsupported_config"

SPEC = TpuMonoSpec(
    name="gemma4",
    version="1",
    create=".adapter:create",
    chips=("TPU7x",),
    tp_sizes=(2, 4, 8),
    parallelism=frozenset({PAR_TP, PAR_DP}),
    features=frozenset(
        {
            FEATURE_KV_TRANSFER,
            FEATURE_PREFIX_CACHING,
            FEATURE_KV_OFFLOAD,
            FEATURE_SPEC_DECODE,
        }
    ),
    requires={"kv_cache_dtype": "fp8"},
    numerics="exact",
    decline_codes=(
        DECLINE_UNSUPPORTED_ARCH,
        DECLINE_UNSUPPORTED_QUANT,
        DECLINE_UNSUPPORTED_CONFIG,
    ),
    top_level_options=frozenset(
        {
            "buckets",
            "act_mode",
            "act_quant_bf16",
            "kv_write_mode",
            "mask_invalid_kv",
            "ar_mode",
            "ar_ici_xors",
            "fast_glb_attn",
            "coalesce_sp2_dma",
            "split_kv_g",
            "attn_btile_s",
            "attn_btile_g",
            "kv_nbuf_g",
            "scopes",
            "profile",
        }
    ),
)

__all__ = [
    "DECLINE_UNSUPPORTED_ARCH",
    "DECLINE_UNSUPPORTED_CONFIG",
    "DECLINE_UNSUPPORTED_QUANT",
    "SPEC",
]
