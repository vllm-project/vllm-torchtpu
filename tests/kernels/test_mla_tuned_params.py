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

import math
from dataclasses import replace
from unittest.mock import MagicMock

import pytest
from vllm.config import CacheConfig

from vllm_torchtpu.gdn_pool_layout import (
    derive_pooled_gdn_state_layout,
    pooled_gdn_conv_state_bytes,
    pooled_gdn_ssm_state_bytes,
)
from vllm_torchtpu.kernels.mla.kv_cache_utils import get_kv_cache_shape
from vllm_torchtpu.kernels.mla.v2 import tuned_params
from vllm_torchtpu.kernels.mla.v2.tuned_params import (
    TuningKey,
    get_decode_tuned_params,
    get_tuned_params,
)


def _k3_mixed_key() -> TuningKey:
    return TuningKey(
        case="mixed",
        max_num_tokens=4096,
        actual_num_q_heads=12,
        actual_lkv_dim=512,
        actual_r_dim=64,
        q_dtype="bfloat16",
        kv_dtype="bfloat16",
        page_size_per_kv_packing=128,
        kv_packing=2,
        max_num_seqs=8,
        pages_per_seq=128,
    )


def _k3_tp32_fp8_8k_mixed_key() -> TuningKey:
    return TuningKey(
        case="mixed",
        max_num_tokens=8192,
        actual_num_q_heads=3,
        actual_lkv_dim=512,
        actual_r_dim=64,
        q_dtype="bfloat16",
        kv_dtype="float8_e4m3fn",
        page_size_per_kv_packing=4,
        kv_packing=4,
        max_num_seqs=8,
        pages_per_seq=520,
    )


def _k3_tp32_config_decode_key(max_num_tokens: int) -> TuningKey:
    return TuningKey(
        case="batched_decode",
        max_num_tokens=max_num_tokens,
        actual_num_q_heads=3,
        actual_lkv_dim=128,
        actual_r_dim=64,
    )


def _k3_tp32_fp8_8k_page256_mixed_key() -> TuningKey:
    return replace(
        _k3_tp32_fp8_8k_mixed_key(),
        page_size_per_kv_packing=64,
        pages_per_seq=40,
    )


def _k3_tp32_fp8_unified_pool_key(
    max_num_tokens: int, pages_per_seq: int
) -> TuningKey:
    # The unified pool page holds one KDA state slot: 77 SSM + 8 FP32 conv
    # packed rows, i.e. 85 rows x 4 = 340 FP8 tokens at TP32.
    return replace(
        _k3_tp32_fp8_8k_mixed_key(),
        max_num_tokens=max_num_tokens,
        page_size_per_kv_packing=85,
        pages_per_seq=pages_per_seq,
    )


@pytest.mark.parametrize(
    "max_num_tokens,pages_per_seq,kv_pages_per_block",
    [
        (8192, 32, 8),
        (1024, 32, 4),
        (2048, 32, 8),
        (4096, 32, 8),
        (1024, 64, 4),
        (2048, 64, 8),
        (4096, 64, 8),
        (8192, 64, 8),
        (8192, 3104, 8),
        (16384, 64, 8),
    ],
)
def test_k3_tp32_fp8_unified_pool_tuned_params(
    monkeypatch: pytest.MonkeyPatch,
    max_num_tokens: int,
    pages_per_seq: int,
    kv_pages_per_block: int,
) -> None:
    logger = MagicMock()
    monkeypatch.setattr(tuned_params, "logger", logger)

    tuned = get_tuned_params(
        _k3_tp32_fp8_unified_pool_key(max_num_tokens, pages_per_seq)
    )

    logger.warning.assert_not_called()
    assert tuned.num_kv_pages_per_block == kv_pages_per_block
    assert tuned.num_queries_per_block == 512
    assert tuned.q_split == 2


def test_k3_mixed_tuned_params() -> None:
    tuned = get_tuned_params(_k3_mixed_key())

    assert tuned.num_kv_pages_per_block == 4
    assert tuned.num_queries_per_block == 256
    assert tuned.q_split == 1


def test_k3_tp32_fp8_8k_mixed_tuned_params() -> None:
    tuned = get_tuned_params(_k3_tp32_fp8_8k_mixed_key())

    assert tuned.num_kv_pages_per_block == 256
    assert tuned.num_queries_per_block == 512
    assert tuned.q_split == 4
    assert tuned.vmem_limit_bytes == 56 * 1024 * 1024


def test_k3_tp32_fp8_8k_page256_mixed_tuned_params() -> None:
    tuned = get_tuned_params(_k3_tp32_fp8_8k_page256_mixed_key())

    assert tuned.num_kv_pages_per_block == 16
    assert tuned.num_queries_per_block == 512
    assert tuned.q_split == 8
    assert tuned.vmem_limit_bytes == 52 * 1024 * 1024


# K3 TP32 FP8 MLA cache pages, in rows of four packed 576-wide tokens: per-layer
# pages at vLLM's default block size, and unified-pool pages sized to one slot's
# KDA state.
_K3_FP8_PAGE = get_kv_cache_shape(1, CacheConfig.DEFAULT_BLOCK_SIZE, 576, kv_packing=4)
_K3_PER_LAYER_PAGE = _K3_FP8_PAGE[1]
_K3_POOL_PAGE = derive_pooled_gdn_state_layout(
    ssm_bytes=pooled_gdn_ssm_state_bytes(num_v_heads=3, head_k_dim=128, head_v_dim=128),
    conv_bytes=pooled_gdn_conv_state_bytes(kernel_size=4, conv_dim=3 * (2 * 128 + 128)),
    token_bytes=math.prod(_K3_FP8_PAGE[2:]),
).required_tokens


@pytest.mark.parametrize(
    "page,pages_per_seq,max_num_seqs,decode_kv_pages,q_split,mixed_kv_pages",
    [
        (_K3_PER_LAYER_PAGE, 160, 32, 48, 8, 64),
        (_K3_POOL_PAGE, 32, 8, 16, 2, 8),
        (_K3_POOL_PAGE, 32, 32, 16, 2, 8),
    ],
)
def test_k3_tp32_fp8_8k_layout_tuned_params(
    page: int,
    pages_per_seq: int,
    max_num_seqs: int,
    decode_kv_pages: int,
    q_split: int,
    mixed_kv_pages: int,
) -> None:
    mixed_key = replace(
        _k3_tp32_fp8_8k_mixed_key(),
        page_size_per_kv_packing=page,
        max_num_seqs=max_num_seqs,
        pages_per_seq=pages_per_seq,
    )

    mixed = get_tuned_params(mixed_key)
    assert mixed.q_split == q_split
    assert mixed.num_kv_pages_per_block == mixed_kv_pages
    assert mixed.num_queries_per_block == 512

    for max_num_tokens in (1, 3, 64, 8192):
        decode = get_decode_tuned_params(
            replace(mixed_key, case="batched_decode", max_num_tokens=max_num_tokens),
            _k3_tp32_config_decode_key(max_num_tokens),
        )
        assert decode.decode_batch_size == 2
        assert decode.num_kv_pages_per_block == decode_kv_pages


@pytest.mark.parametrize(
    "kv_dtype,kv_packing,page,pages_per_seq,kv_pages",
    [
        ("float8_e4m3fn", 4, 256, 9, 3),
        ("float8_e4m3fn", 4, 256, 2, 3),
        ("float8_e4m3fn", 4, 4, 640, 192),
        ("float8_e4m3fn", 4, 4, 40, 40),
        ("float8_e4m3fn", 4, 85, 32, 10),
        ("bfloat16", 2, 512, 9, 3),
        ("bfloat16", 2, 32, 160, 48),
    ],
)
def test_untuned_decode_block_spans_3072_tokens(
    monkeypatch: pytest.MonkeyPatch,
    kv_dtype: str,
    kv_packing: int,
    page: int,
    pages_per_seq: int,
    kv_pages: int,
) -> None:
    logger = MagicMock()
    monkeypatch.setattr(tuned_params, "logger", logger)
    live_key = replace(
        _k3_tp32_fp8_8k_mixed_key(),
        case="batched_decode",
        max_num_tokens=16,
        kv_dtype=kv_dtype,
        kv_packing=kv_packing,
        page_size_per_kv_packing=page,
        max_num_seqs=16,
        pages_per_seq=pages_per_seq,
    )

    decode = get_decode_tuned_params(live_key, _k3_tp32_config_decode_key(16))

    assert decode.num_kv_pages_per_block == kv_pages
    assert decode.decode_batch_size == 4
    assert logger.warning_once.call_args.args[1] == live_key


def test_decode_uses_config_key_when_live_key_misses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logger = MagicMock()
    monkeypatch.setattr(tuned_params, "logger", logger)
    config_key = TuningKey(
        case="batched_decode",
        max_num_tokens=4,
        actual_num_q_heads=128,
        actual_lkv_dim=512,
        actual_r_dim=64,
    )

    decode = get_decode_tuned_params(
        replace(config_key, page_size_per_kv_packing=128), config_key
    )

    assert decode.decode_batch_size == 8
    logger.warning_once.assert_not_called()


def test_k3_mixed_tuned_params_require_matching_geometry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tuned_params, "logger", MagicMock())
    mismatched_key = replace(_k3_mixed_key(), page_size_per_kv_packing=64)

    tuned = get_tuned_params(mismatched_key)

    assert tuned.num_kv_pages_per_block == 1
    assert tuned.num_queries_per_block == 16
    assert tuned.q_split == 1
