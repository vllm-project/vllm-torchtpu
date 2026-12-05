# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1's KV binding: each v2 cache layer's native pool, page
geometry and scale companion reach the program as a typed LayerCache, and a
layout that is not the v2 format fails at bind time."""

import pytest
import torch

from vllm_torchtpu.megakernel.deepseek_v41 import kv_binding
from vllm_torchtpu.megakernel.deepseek_v41.kv_binding import CacheKind
from vllm_torchtpu.models.vllm.deepseek_v41.v2.attention import (
    CompressorStateCache,
    DeepseekV41Attention,
    SWACache,
)
from vllm_torchtpu.models.vllm.deepseek_v41.v2.indexer_cache import IndexerCache

pytestmark = pytest.mark.cpu_test

BLOCKS = 4
# One block of the shared pool: two SWA pages, a compressed page (128 FP8
# records), an index page and a compressor ring, as the allocator packs them,
# padded to the v2 block stride alignment (lcm of a SWA page and 256 records).
SWA = 64 * 1024
MAIN = 128 * 512
INDEX = 40 * 512
STATE = 8 * 4096
BLOCK = 2 * 128 * 1024
assert 2 * SWA + MAIN + INDEX + STATE <= BLOCK


def _layer(cls, raw, layout, scale=None, swa_words=False):
    """A bound v2 cache layer (``bind_kv_cache``'s attributes), unbuilt."""
    layer = cls.__new__(cls)
    for name, value in (
        ("_tpu_raw_cache", raw),
        ("_tpu_cache_layout", layout),
        ("_tpu_scale_pool", scale),
        ("_tpu_swa_words", swa_words),
    ):
        object.__setattr__(layer, name, value)
    return layer


def _pool(banks=1):
    rows = BLOCKS * BLOCK // 512
    if banks == 1:
        return torch.zeros((rows, 128), dtype=torch.int32), torch.zeros(rows)
    low = rows // 2
    return (
        (
            torch.zeros((low, 128), dtype=torch.int32),
            torch.zeros((rows - low, 128), dtype=torch.int32),
        ),
        (torch.zeros(low), torch.zeros(rows - low)),
    )


def _layers(banks=1):
    raw, scale = _pool(banks)
    return {
        "layers.0.attn.swa_cache": _layer(
            SWACache, raw, ((BLOCKS, 64, 512), torch.bfloat16, BLOCK, 0), None, True
        ),
        "layers.1.attn.swa_cache": _layer(
            SWACache, raw, ((BLOCKS, 64, 512), torch.bfloat16, BLOCK, SWA), None, True
        ),
        "layers.2.attn": _layer(
            DeepseekV41Attention,
            raw,
            ((BLOCKS, 128, 512), torch.uint8, BLOCK, 2 * SWA),
            scale,
        ),
        "layers.2.attn.indexer.k_cache": _layer(
            IndexerCache,
            raw,
            ((BLOCKS, 128, 132), torch.uint8, BLOCK, 2 * SWA + MAIN),
        ),
        "layers.2.attn.compressor.state_cache": _layer(
            CompressorStateCache,
            raw,
            ((BLOCKS, 8, 1024), torch.float32, BLOCK, 2 * SWA + MAIN + INDEX),
        ),
    }


def test_every_v2_cache_kind_binds_with_its_geometry():
    caches = kv_binding.bind(_layers())
    rows = BLOCK // 512
    swa = caches["layers.1.attn.swa_cache"].geometry
    assert swa.kind is CacheKind.SWA and swa.record_dtype == "bfloat16"
    assert (swa.records_per_block, swa.record_bytes) == (64, 1024)
    assert (swa.block_stride_rows, swa.block_offset_rows) == (rows, SWA // 512)
    assert swa.page_rows == SWA // 512 and swa.banks == 1
    main = caches["layers.2.attn"]
    assert main.geometry.kind is CacheKind.COMPRESSED and main.geometry.scaled
    assert (main.geometry.record_dtype, main.geometry.record_bytes) == ("uint8", 512)
    assert len(main.scales) == 1 and main.scales[0].shape == (BLOCKS * rows,)
    index = caches["layers.2.attn.indexer.k_cache"].geometry
    assert index.kind is CacheKind.INDEX_KEYS and index.records_per_block == 128
    assert (index.block_stride_rows, index.block_offset_rows, index.page_rows) == (
        rows,
        (2 * SWA + MAIN) // 512,
        33,
    )
    state = caches["layers.2.attn.compressor.state_cache"].geometry
    assert state.kind is CacheKind.COMPRESSOR_STATE
    assert (state.record_dtype, state.record_bytes, state.page_rows) == (
        "float32",
        4096,
        STATE // 512,
    )
    # One shared pool: every layer holds the same bank tensors.
    assert len({id(c.banks[0]) for c in caches.values()}) == 1


def test_two_banks_bind_with_the_low_bank_size():
    caches = kv_binding.bind(_layers(banks=2))
    main = caches["layers.2.attn"]
    assert main.geometry.banks == 2 and len(main.scales) == 2
    assert main.geometry.bank_rows == main.banks[0].shape[0]


def test_layouts_that_are_not_the_v2_format_fail_at_bind():
    raw, scale = _pool()
    no_scale = {
        "layers.2.attn": _layer(
            DeepseekV41Attention, raw, ((BLOCKS, 128, 512), torch.uint8, BLOCK, 0)
        )
    }
    with pytest.raises(ValueError, match="CSA2 scale"):
        kv_binding.bind(no_scale)
    swa_32 = {
        "layers.0.attn.swa_cache": _layer(
            SWACache, raw, ((BLOCKS, 32, 512), torch.bfloat16, BLOCK, 0)
        )
    }
    with pytest.raises(NotImplementedError, match="64 tokens"):
        kv_binding.bind(swa_32)
    flat = torch.zeros(BLOCKS * BLOCK, dtype=torch.int8)
    with pytest.raises(NotImplementedError, match=r"int32 \[rows, 128\]"):
        kv_binding.bind(
            {
                "layers.0.attn.swa_cache": _layer(
                    SWACache, flat, ((BLOCKS, 64, 512), torch.bfloat16, BLOCK, 0)
                )
            }
        )
    with pytest.raises(NotImplementedError, match="no native pool bound"):
        kv_binding.bind({"layers.0.attn.swa_cache": _layer(SWACache, None, None)})
    with pytest.raises(NotImplementedError, match="not a DeepSeek-V4.1 v2 cache"):
        kv_binding.bind({"layers.0.attn": object()})
