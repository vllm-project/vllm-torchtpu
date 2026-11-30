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
"""CPU unit tests for RPAv3 TPU v7x default block sizes and validation."""

from unittest import mock

import jax.numpy as jnp
import pytest

from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel as rpa_v3


@pytest.mark.parametrize(
    ("kv_dtype", "page_size", "expected_decode", "expected_mixed"),
    [
        (jnp.bfloat16, 800, (1, 8000, 1, 800), (512, 1600, 128, 800)),
        (jnp.bfloat16, 1024, (1, 8192, 1, 1024), (512, 2048, 128, 1024)),
        (jnp.float8_e4m3fn, 1600, (1, 12800, 1, 1600), (256, 3200, 128, 1600)),
        (jnp.float8_e4m3fn, 1664, (1, 13312, 1, 1664), (256, 3328, 128, 1664)),
        (jnp.float8_e4m3fn, 1792, (1, 14336, 1, 1792), (256, 3584, 128, 512)),
    ],
)
def test_v7x_default_block_sizes_valid(
    kv_dtype, page_size, expected_decode, expected_mixed
):
    with mock.patch.object(rpa_v3, "get_tpu_version", return_value=7):
        d = rpa_v3.get_default_block_sizes(
            jnp.bfloat16,
            kv_dtype,
            12,
            2,
            256,
            page_size,
            8,
            32,
            100,
            case=rpa_v3.RpaCase.DECODE,
        )
        m = rpa_v3.get_default_block_sizes(
            jnp.bfloat16,
            kv_dtype,
            12,
            2,
            256,
            page_size,
            8192,
            32,
            100,
            case=rpa_v3.RpaCase.MIXED,
        )
    d_tup = (d["bq_sz"], d["bkv_sz"], d["bq_csz"], d["bkv_csz"])
    m_tup = (m["bq_sz"], m["bkv_sz"], m["bq_csz"], m["bkv_csz"])
    assert d_tup == expected_decode
    assert m_tup == expected_mixed
    assert d_tup[1] % page_size == 0 and d_tup[1] % d_tup[3] == 0
    assert m_tup[1] % page_size == 0 and m_tup[1] % m_tup[3] == 0
    assert (m_tup[3] % page_size == 0) or (m_tup[3] % min(page_size, 128) == 0)
