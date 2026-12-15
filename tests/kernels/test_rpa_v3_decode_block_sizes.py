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
"""RPA v3 default decode block sizes on TPU v7 (no TPU needed)."""

import jax.numpy as jnp
import pytest

from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel as K


@pytest.fixture(autouse=True)
def _tpu_v7(monkeypatch):
    monkeypatch.setattr(K, "get_tpu_version", lambda: 7)


def _decode_blocks(
    pages_per_seq,
    sliding_window=None,
    num_kv_heads=1,
    kv_dtype=jnp.float8_e4m3fn,
    page_size=128,
):
    # One fp8 KV head of head_dim 128 per device: min_bkv_sz_to_peak is 32768.
    return K.get_default_block_sizes(
        jnp.bfloat16,
        kv_dtype,
        4 * num_kv_heads,
        num_kv_heads,
        128,
        page_size,
        32,
        32,
        pages_per_seq,
        case=K.RpaCase.DECODE,
        sliding_window=sliding_window,
    )


def test_global_decode_blocks_are_capped():
    bs = _decode_blocks(pages_per_seq=1024)
    assert bs["bkv_sz"] == bs["bkv_csz"] == K._V7_DECODE_MAX_BKV


def test_sliding_decode_blocks_follow_the_window():
    bs = _decode_blocks(pages_per_seq=1024, sliding_window=512)
    assert bs["bkv_sz"] == bs["bkv_csz"] == 512 + 128


@pytest.mark.parametrize("page_size", [16, 64, 128])
@pytest.mark.parametrize("sliding_window", [1, 100, 128, 512, 1000])
def test_sliding_decode_window_fits_one_block(page_size, sliding_window):
    # The decode stage starts a row at the page of its first key in the window.
    bkv_sz = _decode_blocks(1024, sliding_window, page_size=page_size)["bkv_sz"]
    for kv_len in range(1, 4 * sliding_window + 2 * page_size):
        first_page = max(kv_len - sliding_window, 0) // page_size
        assert kv_len - first_page * page_size <= bkv_sz


@pytest.mark.parametrize("pages_per_seq", [1, 3, 40, 48, 1024])
@pytest.mark.parametrize("sliding_window", [None, 100, 512, 4096])
@pytest.mark.parametrize(
    "kv_dtype,num_kv_heads,page_size",
    [
        (jnp.float8_e4m3fn, 1, 128),
        (jnp.bfloat16, 2, 16),  # min_bkv_sz_to_peak 16384: above the cap
        (jnp.bfloat16, 4, 128),  # min_bkv_sz_to_peak 8192: at the cap
        (jnp.bfloat16, 8, 128),  # min_bkv_sz_to_peak 4096: below the cap
        (jnp.bfloat16, 1, 64),
    ],
)
def test_decode_blocks_are_valid(
    pages_per_seq, sliding_window, kv_dtype, num_kv_heads, page_size
):
    bs = _decode_blocks(
        pages_per_seq, sliding_window, num_kv_heads, kv_dtype, page_size
    )
    assert bs["bkv_sz"] % bs["bkv_csz"] == 0
    assert bs["bkv_sz"] % page_size == 0 and bs["bkv_csz"] % page_size == 0
    assert bs["bkv_csz"] <= K._V7_DECODE_MAX_BKV
    assert bs["bkv_sz"] <= max(pages_per_seq * page_size, page_size)


def test_many_kv_heads_keep_the_peak_block():
    # 32 fp8 KV heads: min_bkv_sz_to_peak is 2048 tokens, below the cap.
    bs = _decode_blocks(pages_per_seq=1024, num_kv_heads=32)
    assert bs["bkv_sz"] == bs["bkv_csz"] == 2048
