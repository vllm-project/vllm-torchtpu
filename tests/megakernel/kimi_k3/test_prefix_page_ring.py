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
"""The prefix page ring run from inside a host kernel
(``prefix_page_ring.PageRing``) on 8 interpreted ranks: every rank gathers
every rank's pages of every arena group at the standalone gather's slots,
whether the host's polls take most steps or ``finish`` takes them all, with no
races. Interpret mode has no semaphore reads, so the polls here take a stream's
step when it is the rank's earliest in ring order (as ``finish`` takes them)
instead of when its chunks have arrived."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_test

# Shares of up to 5 pages a stream: runs of 1, 2 and 4.
PAGES, SLOTS, GROUPS = 32, 26, 3
PAGE = (8, 4, 128)
# A token-owner permutation, as a stage's ring tables may carry.
OWNERS = (3, 0, 5, 1, 7, 2, 6, 4)


def _ring_on_8_ranks():
    import functools
    import types

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.megakernel.kimi_k3.kernels import prefill_megakernel as k
    from vllm_torchtpu.megakernel.kimi_k3.kernels import prefix_page_ring as ring

    n = 8
    chips = [(0, 0), (1, 0), (0, 1), (1, 1)]
    records = [
        types.SimpleNamespace(coords=(*chips[r // 2], 0), core_on_chip=r % 2)
        for r in range(n)
    ]
    tables = k.stage_ring_tables(records, OWNERS)
    mesh = Mesh(np.asarray(jax.devices()[:n]), ("k3_sp",))
    rng = np.random.default_rng(0)
    pool = rng.integers(0, 256, (n, PAGES, *PAGE), np.uint8)
    counts = rng.integers(0, SLOTS, (GROUPS, n)).astype(np.int32)
    counts[-1] = 0  # an unused arena group
    counts[0, 2] = 0
    ids = np.zeros((n, GROUPS, SLOTS), np.int32)
    for rank in range(n):
        for group in range(GROUPS):
            ids[rank, group, 0] = counts[group, rank]
            ids[rank, group, 1 : 1 + counts[group, rank]] = rng.choice(
                PAGES, counts[group, rank], replace=False
            )

    class EarliestFirst(ring.PageRing):
        def _arrived(self, stream):
            def at(s):
                return (self._step(s)[...] - 1) * self.groups + self._group(s)[...]

            earliest = functools.reduce(
                jnp.minimum, [at(s) for s in range(len(self.streams))]
            )
            return (at(stream) == earliest) & (self._live()[...] > 0)

    def gather(polls):
        def kernel(tables_ref, counts_ref, ids_ref, pool_ref, *refs):
            pages = EarliestFirst(
                tables_ref, counts_ref, ids_ref, pool_ref, refs[:GROUPS], refs[GROUPS:]
            )
            pages.start()

            @pl.loop(0, polls)
            def _(_):
                pages.poll()

            pages.finish()

        call = pl.pallas_call(
            kernel,
            out_shape=[
                jax.ShapeDtypeStruct(ring.out_shape(pool[0], n, SLOTS), jnp.uint8)
            ]
            * GROUPS,
            in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM)] * 3
            + [pl.BlockSpec(memory_space=pltpu.HBM)],
            out_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * GROUPS,
            scratch_shapes=ring.scratch_shapes(GROUPS, n),
            compiler_params=pltpu.CompilerParams(collective_id=44),
        )

        def body(ids, pool):
            return jnp.stack(
                call(jnp.asarray(tables), jnp.asarray(counts), ids[0], pool[0])
            )[None]

        return jax.jit(
            jax.shard_map(
                body,
                mesh=mesh,
                in_specs=P("k3_sp"),
                out_specs=P("k3_sp"),
                check_vma=False,
            )
        )

    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
        for polls in (5, 400):
            pltpu.reset_tpu_interpret_mode_state()
            got = np.asarray(
                jax.block_until_ready(
                    gather(polls)(jnp.asarray(ids), jnp.asarray(pool))
                )
            )
            assert not interpret_pallas_call.races.races_found, polls
            for rank in range(n):
                for group in range(GROUPS):
                    for owner in range(n):
                        for q in range(counts[group, owner]):
                            want = pool[owner, ids[owner, group, 1 + q]]
                            assert (
                                got[rank, group, owner * SLOTS + 1 + q] == want
                            ).all(), (polls, rank, group, owner, q)


def test_ring_gathers_every_groups_pages_on_8_interpreted_ranks():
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
        "from tests.megakernel.kimi_k3 import test_prefix_page_ring as t; "
        "t._ring_on_8_ranks()"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
