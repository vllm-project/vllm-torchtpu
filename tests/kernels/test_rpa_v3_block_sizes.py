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


# One window block of MiMo-V2 SWA at TP8: 256 tokens x (K, V) x head dim 256, bf16.
_MIMO_BLOCK_BYTES = 256 * 2 * 256 * 2


@pytest.mark.parametrize("page_size", [16, 128])
def test_only_one_block_sliding_window_decode_takes_sequence_groups(page_size):
    window = 128
    one_block = rpa.align_to(window + page_size, page_size)
    group = functools.partial(
        rpa.seq_group_size,
        sliding_window=window,
        page_size=page_size,
        kv_block_bytes=_MIMO_BLOCK_BYTES,
    )
    assert group(rpa.RpaCase.DECODE, bq_sz=1, bkv_sz=one_block, bkv_csz=one_block) > 1
    # A window that can straddle two blocks, a block larger than the window
    # needs, a block computed in several chunks, several queries per bq, other
    # stages, or no window.
    for case, bq_sz, bkv_sz, bkv_csz in (
        (rpa.RpaCase.DECODE, 1, 8 * one_block, one_block),
        (rpa.RpaCase.DECODE, 1, window, window),
        (rpa.RpaCase.DECODE, 1, one_block, page_size),
        (rpa.RpaCase.DECODE, 2, one_block, one_block),
        (rpa.RpaCase.MIXED, 1, one_block, one_block),
        (rpa.RpaCase.PREFILL, 1, one_block, one_block),
    ):
        assert group(case, bq_sz=bq_sz, bkv_sz=bkv_sz, bkv_csz=bkv_csz) == 1
    assert (
        rpa.seq_group_size(
            rpa.RpaCase.DECODE, None, page_size, 1, one_block, one_block, 1
        )
        == 1
    )


def test_sequence_groups_shrink_to_fit_their_kv_buffers():
    # Window 4096, page 128, bf16, head dim 128, 2 KV heads (stride 3): ~6 MiB
    # per block, so even two groups of two do not fit and the stage
    # double-buffers single sequences.
    window, page = 4096, 128
    bkv = rpa.align_to(window + page, page)
    case = rpa.RpaCase.DECODE
    big = bkv * 3 * 2 * 128 * 2
    assert rpa.seq_group_size(case, window, page, 1, bkv, bkv, big) == 1
    budget = rpa._DECODE_SEQ_GROUP_KV_VMEM_BYTES
    for block_bytes in (_MIMO_BLOCK_BYTES, budget // 8, budget // 5, budget // 2):
        g = rpa.seq_group_size(case, window, page, 1, bkv, bkv, block_bytes)
        assert g == 1 or 2 * g * block_bytes <= budget
        assert g >= 1 and (g == rpa._DECODE_SEQ_GROUP or 4 * g * block_bytes > budget)
