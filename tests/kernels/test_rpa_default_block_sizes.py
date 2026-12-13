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
"""RPA v3 default block sizes on tpu7x (pure Python: runs without a TPU)."""

from unittest import mock

import jax.numpy as jnp
import pytest

from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel as K


def _blocks(num_kv_heads, max_num_tokens, case):
    with mock.patch.object(K, "get_tpu_version", return_value=7):
        b = K.get_default_block_sizes(
            jnp.bfloat16,
            jnp.bfloat16,
            12 * num_kv_heads,
            num_kv_heads,
            128,
            128,
            max_num_tokens,
            32,
            64,
            case=case,
        )
    return b["bq_sz"], b["bkv_sz"], b["bq_csz"], b["bkv_csz"]


@pytest.mark.parametrize("max_num_tokens", [2048, 8192])
def test_mixed_one_kv_head_large_bucket_takes_larger_q_block(max_num_tokens):
    assert _blocks(1, max_num_tokens, K.RpaCase.MIXED) == (512, 2048, 64, 512)


@pytest.mark.parametrize(
    "num_kv_heads, max_num_tokens, case",
    [
        (2, 8192, K.RpaCase.MIXED),
        (1, 1024, K.RpaCase.MIXED),
        (1, 8192, K.RpaCase.PREFILL),
    ],
)
def test_other_calls_keep_the_q_block(num_kv_heads, max_num_tokens, case):
    assert _blocks(num_kv_heads, max_num_tokens, case)[0] == 128


@pytest.mark.parametrize(("q_heads", "head_dim"), [(32, 128), (12, 256)])
def test_unmeasured_head_geometry_keeps_the_q_block(q_heads, head_dim):
    with mock.patch.object(K, "get_tpu_version", return_value=7):
        b = K.get_default_block_sizes(
            jnp.bfloat16,
            jnp.bfloat16,
            q_heads,
            1,
            head_dim,
            128,
            8192,
            32,
            64,
            case=K.RpaCase.MIXED,
        )
    assert b["bq_sz"] == 2048 // K.next_power_of_2(q_heads)
