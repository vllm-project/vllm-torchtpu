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

import os
import subprocess
import sys
from pathlib import Path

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


def _push_on_8_ranks(count, seed, direct, route=1):
    """start_push, forward_push and finish_push's kernels run back to back in
    one interpreted kernel (interpret mode keeps no semaphore across calls),
    with ``direct`` of every cycle's pages sent straight to every rank where
    ``route`` relays, every page where it does not."""
    import types

    import jax
    import jax.numpy as jnp
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_prefix_exchange as dx
    from vllm_torchtpu.megakernel.kimi_k3.kernels import token_table

    dx.PUSH_DIRECT = direct
    n, page, slots, extra = 8, 64, 11, 64
    capacity = n * slots * page
    rng = np.random.default_rng(seed)
    pages = rng.integers(0, slots // count + 1, (n, count))
    local = np.concatenate([np.cumsum(pages, axis=1) - pages, pages], axis=1) * page
    pool = rng.integers(
        0, 120, (n, slots + 3, 1, page, token_table.LANES), dtype=np.uint8
    )
    ids = np.zeros((n, 1 + slots), np.int32)
    for r in range(n):
        ids[r, 0] = pages[r].sum()
        ids[r, 1:] = rng.permutation(slots + 3)[:slots]
    mesh = Mesh(np.asarray(jax.devices()[:n]), ("k3_sp",))

    class Pages:
        """A ``[pages, page, lanes]`` pool whose pages the push takes as token
        rows without a ref reshape (which interpret mode does not take)."""

        def __init__(self, ref):
            self.ref, self.shape, self.at = ref, ref.shape, self

        def __getitem__(self, index):
            return types.SimpleNamespace(reshape=lambda *_: self.ref.at[index])

    def kernel(
        pages_ref,
        ids_ref,
        dest_ref,
        dests_ref,
        route_ref,
        pool_hbm,
        table_hbm,
        send,
        recv,
        relay,
        done,
        *scratch,
    ):
        dx._push_kernel(
            pages_ref,
            ids_ref,
            dest_ref,
            route_ref,
            Pages(pool_hbm),
            table_hbm,
            send,
            recv,
            relay,
            done,
            *scratch,
            flat=page,
            ranks=n,
        )
        dx._forward_kernel(
            pages_ref,
            dests_ref,
            route_ref,
            table_hbm,
            send,
            recv,
            relay,
            table_hbm,
            flat=page,
            ranks=n,
            slots=slots,
        )
        dx._wait_kernel(
            pages_ref, route_ref, table_hbm, send, recv, table_hbm, flat=page, ranks=n
        )

    def body(local, pool, ids):
        every = jax.lax.all_gather(local[0], "k3_sp")
        fp8 = jax.lax.bitcast_convert_type(pool[0], jnp.float8_e4m3fn).reshape(
            slots + 3, page, token_table.LANES
        )
        sent = jnp.sum(every[:, count:], axis=1).astype(jnp.int32) // page
        dests = jnp.stack(
            [
                dx.arena_pages(
                    every, count=count, page_tokens=page, slots=slots, rank=r
                )
                for r in range(n)
            ]
        )
        hbm = pl.BlockSpec(memory_space=pltpu.HBM)
        table = pl.pallas_call(
            kernel,
            out_shape=jax.ShapeDtypeStruct(
                (token_table.rows_of(capacity + extra), 128), jnp.int32
            ),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=5,
                in_specs=[hbm],
                out_specs=hbm,
                scratch_shapes=(
                    *(pltpu.SemaphoreType.DMA,) * 3,
                    pltpu.SemaphoreType.REGULAR,
                    *token_table.scratch_shapes(page, fp8.dtype),
                ),
            ),
            compiler_params=pltpu.CompilerParams(collective_id=dx.PUSH_COLLECTIVE),
        )(
            sent,
            ids[0],
            dests[jax.lax.axis_index("k3_sp")],
            dests.reshape(-1),
            jnp.full((1,), route, jnp.int32),
            fp8,
        )
        return table[None], dests[None]

    op = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(P("k3_sp"),) * 3,
            out_specs=P("k3_sp"),
            check_vma=False,
        )
    )
    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
        pltpu.reset_tpu_interpret_mode_state()
        table, dests = jax.block_until_ready(
            op(jnp.asarray(local, jnp.int32), jnp.asarray(pool), jnp.asarray(ids))
        )
        assert not interpret_pallas_call.races.races_found
    table, dests = np.asarray(table), np.asarray(dests)[0]
    tokens = capacity + extra
    for s in range(n):
        for q in range(pages[s].sum()):
            a = dests[s, q]
            words = (
                pool[s, ids[s, 1 + q], 0, :, : token_table.USED].copy().view(np.int32)
            )
            for r in range(n):
                np.testing.assert_array_equal(
                    table[r, a * page : (a + 1) * page], words[:, :128]
                )
                np.testing.assert_array_equal(
                    table[r, tokens + a * page // 8 : tokens + (a + 1) * page // 8],
                    words[:, 128:].reshape(page // 8, 128),
                )


@pytest.mark.parametrize("route", [0, 1])
def test_push_counts_every_copy_it_waits_for(monkeypatch, route):
    """Every rank's waits match the copies sent to it and by it, for every
    page count and direct share, relayed or not (a mismatch hangs or leaves a
    count behind)."""
    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_prefix_exchange as dx

    n, cycle = 8, dx.PUSH_CYCLE
    rng = np.random.default_rng(0)
    for direct in range(cycle + 1):
        monkeypatch.setattr(dx, "PUSH_DIRECT", direct)
        for _ in range(20):
            pages = rng.integers(0, 3 * cycle, n)
            sent, recv, relay = np.zeros(n, int), np.zeros(n, int), np.zeros(n, int)
            for s in range(n):
                for q in range(pages[s]):
                    if q % cycle < direct or not dx._relays(n) or not route:
                        sent[s] += n - 1
                        recv[[r for r in range(n) if r != s]] += 1
                        continue
                    sent[s] += n // 2
                    recv[s ^ 1] += 1
                    for r in range(n):
                        if r // 2 != s // 2 and r % 2 == s % 2:
                            relay[r] += 1  # and relayed on to its partner
                            sent[r] += 1
                            recv[r ^ 1] += 1
            for r in range(n):
                relayed = int(dx._relayed(pages[r], n, route))
                relayed_in = sum(
                    int(dx._relayed(pages[s], n, route)) for s in dx._relay_peers(r, n)
                )
                assert relay[r] == relayed_in
                assert (
                    sent[r]
                    == (pages[r] - relayed) * (n - 1) + relayed * (n // 2) + relayed_in
                )
                assert recv[r] == pages.sum() - pages[r] - relayed_in


@pytest.mark.parametrize("direct, route", [(0, 1), (3, 1), (8, 1), (3, 0)])
def test_relayed_push_lands_every_page_on_8_interpreted_ranks(direct, route):
    """Every rank's pages land in every rank's table, relayed or straight, with
    no races."""
    root = Path(__file__).resolve().parents[3]
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": "--xla_force_host_platform_device_count=8",
        "PYTHONPATH": os.pathsep.join(
            [str(root / "src"), str(root), os.environ.get("PYTHONPATH", "")]
        ),
    }
    code = (
        "from tests.megakernel.kimi_k3 import test_prefix_push as t; "
        f"t._push_on_8_ranks(2, 0, {direct}, {route}); "
        f"t._push_on_8_ranks(1, 1, {direct}, {route})"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]


@pytest.mark.parametrize(
    "window, count, context, relays",
    [
        (8192, 1, 139264, 0),
        (4096, 2, 122880, 0),
        (2048, 4, 122880, 1),
        (512, 4, 4608, 1),
    ],
)
def test_push_relays_only_where_its_link_time_outlasts_the_selection(
    window, count, context, relays
):
    """The route from the shape alone: the direct push's bytes grow with the
    sequences' cached tokens, the selection's keys with each row's sequence's,
    so many short windows over long prefixes relay and one long window does
    not, at any prefix (4 sequence slots, as a stage's arena groups)."""
    import jax.numpy as jnp

    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_prefix_exchange as dx

    n, page, slots = 8, 512, 4
    cached = np.zeros(slots, int)
    cached[:count] = context - window
    sizes = np.stack([(cached // page + r) // n * page for r in range(n)])
    every = np.concatenate([np.zeros((n, slots), int), sizes], axis=1)
    lengths = np.where(cached > 0, window, 0)
    for pages in (sizes.sum(axis=1) // page, np.zeros(n, int)):
        route = dx._relay_route(
            jnp.asarray(every, jnp.int32),
            jnp.asarray(pages, jnp.int32),
            jnp.asarray(lengths, jnp.int32),
            count=slots,
            page_tokens=page,
        )
        assert int(route[0]) == (relays if pages.any() else 0)
