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
"""CPU checks for shared prefill tuning and split-Q runahead limits."""

import jax
import jax.numpy as jnp
import pytest

from vllm_torchtpu.kernels.mla.sparse import tuned_block_sizes as tuning


@pytest.mark.parametrize("tokens,heads", [(1024, 64), (1024, 256), (16, 64)])
def test_unified_prefill_blocks(tokens, heads):
    q = jax.ShapeDtypeStruct((tokens, heads, 512), jnp.bfloat16)
    pe = jax.ShapeDtypeStruct((tokens, heads, 64), jnp.bfloat16)
    expected = (
        {"gather_and_attention_chunk_size": 128, "attention_kernel_batch_size": 8}
        if (tokens, heads) == (1024, 64)
        else {}
    )
    assert tuning.unified_prefill_blocks(q, pe, (tokens, 2048)) == expected
    assert not tuning.unified_prefill_blocks(q, pe, (tokens, 1024))


@pytest.mark.parametrize(
    "batch,topk,heads,width,q_bytes,expected",
    [
        (8, 2048, 64, 640, 2, True),
        (8, 2048, 256, 640, 2, False),
        (8, 2048, 64, 640, 4, False),
        (16, 2048, 64, 640, 2, False),
        (8, 4096, 64, 640, 2, False),
        (8, 2048, 64, 768, 2, False),
    ],
)
def test_independent_qk_envelope(batch, topk, heads, width, q_bytes, expected):
    independent = tuning.supports_independent_qk(
        batch_size=batch,
        topk=topk,
        num_q_heads=heads,
        head_dim=width,
        q_bytes=q_bytes,
    )
    assert independent is expected
