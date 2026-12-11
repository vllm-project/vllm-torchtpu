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

import torch
from vllm.config.cache import CacheConfig
from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE
from vllm.v1.kv_cache_interface import (
    KVQuantMode,
    get_kv_quant_mode,
    kv_cache_uses_per_token_head_scales,
)

from vllm_torchtpu.kv_cache_dtypes import FP4_PER_TOKEN_HEAD, register_kv_cache_dtypes


def test_fp4_per_token_head_is_a_valid_kv_cache_dtype():
    # Registering twice must not warn or re-append (general plugins and tests
    # can both call it).
    register_kv_cache_dtypes()
    register_kv_cache_dtypes()

    assert CacheConfig(cache_dtype=FP4_PER_TOKEN_HEAD).cache_dtype == (
        FP4_PER_TOKEN_HEAD
    )
    assert STR_DTYPE_TO_TORCH_DTYPE[FP4_PER_TOKEN_HEAD] is torch.uint8
    mode = get_kv_quant_mode(FP4_PER_TOKEN_HEAD)
    assert mode is KVQuantMode.CUSTOM
    # Upstream's generic per-token-head and NVIDIA nvfp4 paths stay off.
    assert not mode.is_nvfp4
    assert not kv_cache_uses_per_token_head_scales(FP4_PER_TOKEN_HEAD)
