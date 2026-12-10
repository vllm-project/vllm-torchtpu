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
"""RPA v3 default block sizes: a sliding window caps the KV block (CPU)."""

import functools

import jax.numpy as jnp
import pytest

from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel as rpa


@pytest.mark.parametrize("tpu_version", [6, 7])
@pytest.mark.parametrize("case", [rpa.RpaCase.DECODE, rpa.RpaCase.MIXED])
def test_sliding_window_caps_the_kv_block(monkeypatch, tpu_version, case):
    monkeypatch.setattr(rpa, "get_tpu_version", lambda: tpu_version)
    # Decode blocks start at the window's first page, so they hold one page more.
    extra = 1 if case == rpa.RpaCase.DECODE else 0
    # MiMo-V2 SWA at TP8: 8 q heads per KV head, head dim 192, fp8 KV.
    args = (jnp.bfloat16, jnp.float8_e4m3fn, 8, 1, 192, 128, 8192, 32, 1024)
    full = rpa.get_default_block_sizes(*args, case=case)
    window = rpa.get_default_block_sizes(*args, case=case, sliding_window=128)
    assert full["bkv_sz"] > 128
    assert window["bkv_sz"] == window["bkv_csz"] == 128 * (1 + extra)
    assert (window["bq_sz"], window["bq_csz"]) == (full["bq_sz"], full["bq_csz"])
    # A window that is not a page multiple rounds up to whole pages, and the
    # compute chunks still tile the block.
    odd = rpa.get_default_block_sizes(*args, case=case, sliding_window=200)
    assert odd["bkv_sz"] == 128 * (2 + extra) and odd["bkv_sz"] % odd["bkv_csz"] == 0
    small_pages = (*args[:5], 16, *args[6:8], 1024 * 8)
    odd = rpa.get_default_block_sizes(*small_pages, case=case, sliding_window=600)
    assert odd["bkv_sz"] == 608 + 16 * extra and odd["bkv_sz"] % odd["bkv_csz"] == 0


@pytest.mark.parametrize("max_num_pages", [8, 40, 1024])
def test_tpu7x_decode_computes_the_kv_block_in_chunks(monkeypatch, max_num_pages):
    monkeypatch.setattr(rpa, "get_tpu_version", lambda: 7)
    args = (jnp.bfloat16, jnp.bfloat16, 8, 1, 192, 128, 16, 32, max_num_pages)
    bs = rpa.get_default_block_sizes(*args, case=rpa.RpaCase.DECODE)
    assert bs["bkv_sz"] <= 128 * max_num_pages
    assert bs["bkv_sz"] % bs["bkv_csz"] == 0
    if bs["bkv_sz"] % 2048 == 0:
        assert bs["bkv_csz"] == 2048


@pytest.mark.parametrize("page_size", [16, 128])
def test_only_one_block_sliding_window_decode_prefetches_a_ring(page_size):
    window = 128
    one_block = rpa.align_to(window + page_size, page_size)
    ring = functools.partial(rpa.kv_buffer_count, sliding_window=window)
    assert ring(rpa.RpaCase.DECODE, page_size=page_size, bkv_sz=one_block) > 2
    # A window that can straddle two blocks, a block larger than the window
    # needs, other stages, or no window.
    assert ring(rpa.RpaCase.DECODE, page_size=page_size, bkv_sz=8 * one_block) == 2
    assert ring(rpa.RpaCase.DECODE, page_size=page_size, bkv_sz=window) == 2
    assert ring(rpa.RpaCase.MIXED, page_size=page_size, bkv_sz=one_block) == 2
    assert ring(rpa.RpaCase.PREFILL, page_size=page_size, bkv_sz=one_block) == 2
    assert rpa.kv_buffer_count(rpa.RpaCase.DECODE, None, page_size, one_block) == 2
