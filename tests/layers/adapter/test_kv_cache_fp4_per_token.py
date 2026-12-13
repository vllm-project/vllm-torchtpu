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
"""KV cache shape and scale dtype of the per-token FP4 KV cache
(`--kv-cache-dtype fp4_per_token_head`) on the batched RPA backend.

Each token's K (and V) row holds `head_dim / 2` packed FP4 bytes followed by
its per-token scale, padded to the kernel's sublane alignment. At head_dim 128
and 256 the padding absorbs the scale, so bf16 and fp32 scales give the same
row: 96 and 160 bytes.
"""

import pytest
import torch
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.layers.adapter import attention
from vllm_torchtpu.layers.adapter.attention import PallasBatchedRPAAttentionBackend

NUM_BLOCKS = 10
BLOCK_SIZE = 256
NUM_KV_HEADS = 4


@pytest.fixture(autouse=True)
def _tpu7x(monkeypatch):
    # The row padding follows the chip's sublane count; pin it.
    monkeypatch.setattr(attention, "get_chip_version", lambda: pltpu.ChipVersion.TPU_7X)


@pytest.mark.parametrize("scale_dtype", ["bfloat16", "float32"])
@pytest.mark.parametrize(("head_dim", "row_bytes"), [(128, 96), (256, 160)])
def test_kv_cache_shape(monkeypatch, scale_dtype, head_dim, row_bytes):
    monkeypatch.setenv("TPU_KV_CACHE_PER_TOKEN_SCALE_DTYPE", scale_dtype)

    shape = PallasBatchedRPAAttentionBackend.get_kv_cache_shape(
        NUM_BLOCKS, BLOCK_SIZE, NUM_KV_HEADS, head_dim, "fp4_per_token_head"
    )

    # SEQ_ALONG_LANE: (blocks, K and V heads, 32-bit words per row,
    # bytes per word, tokens per block).
    num_blocks, kv_heads_x2, words, packing, block_size = shape
    assert (num_blocks, kv_heads_x2, packing, block_size) == (
        NUM_BLOCKS,
        2 * NUM_KV_HEADS,
        4,
        BLOCK_SIZE,
    )
    assert words * packing == row_bytes


def test_head_dim_64_is_rejected():
    with pytest.raises(NotImplementedError, match="no head_dim==64 variant"):
        PallasBatchedRPAAttentionBackend.get_kv_cache_shape(
            NUM_BLOCKS, BLOCK_SIZE, NUM_KV_HEADS, 64, "fp4_per_token_head"
        )


@pytest.mark.parametrize(
    ("env_value", "expected"),
    [
        (None, torch.bfloat16),
        ("bfloat16", torch.bfloat16),
        ("bf16", torch.bfloat16),
        ("float32", torch.float32),
        ("FP32", torch.float32),
    ],
)
def test_scale_dtype_follows_the_env_var(monkeypatch, env_value, expected):
    if env_value is None:
        monkeypatch.delenv("TPU_KV_CACHE_PER_TOKEN_SCALE_DTYPE", raising=False)
    else:
        monkeypatch.setenv("TPU_KV_CACHE_PER_TOKEN_SCALE_DTYPE", env_value)

    assert attention._per_token_scale_dtype() is expected
