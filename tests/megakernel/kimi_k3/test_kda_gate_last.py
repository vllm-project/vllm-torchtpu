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
"""The KDA input projection's gate-last stream order (KDA_GATE_LAST_SHAPES)."""

import jax.numpy as jnp
import pytest

from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as dm

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize("shards", [1, 2])
def test_gate_last_order_puts_each_shard_gate_last(shards):
    """Each held shard's 13 chunks keep their order except the output gate's
    (9..11), which go last; a traced position maps as a static one does."""
    per_shard = 13
    order = dm._gate_last_order(per_shard, 128)
    assert list(dm._kda_gate_chunks(128)) == [9, 10, 11]
    expected = [
        s * per_shard + c for s in range(shards) for c in (*range(9), 12, 9, 10, 11)
    ]
    assert [order(p) for p in range(shards * per_shard)] == expected
    assert [int(order(jnp.int32(p))) for p in range(shards * per_shard)] == expected


def test_gate_chunks_need_whole_gate_columns():
    with pytest.raises(ValueError):
        dm._kda_gate_chunks(256)
