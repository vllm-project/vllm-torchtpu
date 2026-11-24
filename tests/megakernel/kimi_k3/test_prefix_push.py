# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""The pushed table of every arena row (``dsa_prefix_exchange.start_push``):
each rank's local pages land at the arena pages ``prefix_page_order`` reads
them from, and its ``(need, prefix)`` names arena column ``c`` row ``c``."""

import numpy as np
import pytest

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize("count", [1, 2, 4])
def test_arena_pages_invert_the_arena_order(count):
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_prefix_exchange
    from vllm_torchtpu.megakernel.kimi_k3.kernels import prefill_megakernel as k

    n, page, slots, capacity = 8, 512, 12, 8 * 12 * 512
    rng = np.random.default_rng(count)
    pages = rng.integers(0, slots // count + 1, (n, count))
    local = np.concatenate([np.cumsum(pages, axis=1) - pages, pages], axis=1) * page
    mesh = Mesh(np.asarray(jax.devices()[:n]), ("k3_sp",))

    def body(local):
        every = jax.lax.all_gather(local[0], "k3_sp")
        dest = dsa_prefix_exchange.arena_pages(
            every, count=count, page_tokens=page, slots=slots
        )
        order = k.prefix_page_order(
            every, count=count, page_tokens=page, slots=1 + slots, capacity=capacity
        )
        return dest[None], order[None]

    dest, order = jax.jit(
        jax.shard_map(
            body, mesh=mesh, in_specs=P("k3_sp"), out_specs=P("k3_sp"), check_vma=False
        )
    )(jnp.asarray(local, jnp.int32))
    dest, order = np.asarray(dest), np.asarray(order)[0]
    total = order[0]
    assert total == pages.sum()
    landed = np.full(total, -1)
    for rank in range(n):
        for q in range(pages[rank].sum()):
            assert landed[dest[rank, q]] == -1
            landed[dest[rank, q]] = rank * (1 + slots) + 1 + q
    np.testing.assert_array_equal(landed, order[1 : 1 + total])


def test_everything_names_each_column_its_own_row():
    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_prefix_exchange

    need, prefix = (np.asarray(x) for x in dsa_prefix_exchange.everything(4096))
    column = np.arange(4096)
    low = (np.uint32(1) << (column % 32).astype(np.uint32)) - np.uint32(1)
    below = np.vectorize(lambda x: bin(int(x)).count("1"))(
        need.view(np.uint32)[column // 32] & low
    )
    np.testing.assert_array_equal(prefix[column // 32] + below, column)
