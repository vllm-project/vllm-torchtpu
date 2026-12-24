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
"""The stage ring all-gather (prefill_megakernel._all_gather_kernel) with its
last hop over the chip pair (``pair_sems``), and its HBM-hop form
(_all_gather_out_kernel), on 8 interpreted ranks: every rank gathers every
owner's rows at the owner's place, as the plain ring does, with no races."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_test

ROWS, WIDTH = 64, 384
# A token-owner permutation, as a stage's ring tables may carry.
OWNERS = (3, 0, 5, 1, 7, 2, 6, 4)


def _gather_on_8_ranks():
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

    n = 8
    chips = [(0, 0), (1, 0), (0, 1), (1, 1)]
    records = [
        types.SimpleNamespace(coords=(*chips[r // 2], 0), core_on_chip=r % 2)
        for r in range(n)
    ]
    tables = k.stage_ring_tables(records, OWNERS)
    regions = k._regions(ROWS, WIDTH)
    streams, buffers = len(regions), 2
    mesh = Mesh(np.asarray(jax.devices()[:n]), ("k3_sp",))

    dma = pltpu.SemaphoreType.DMA

    def gather(pair):
        """``pair``: False, True, or "out" for the HBM-hop ring
        (_all_gather_out_kernel)."""

        def kernel(tables_ref, x, out, *scratch):
            if pair == "out":
                k._all_gather_out_kernel(tables_ref, x, out, *scratch, regions=regions)
                return
            k._all_gather_kernel(
                tables_ref,
                x,
                out,
                *scratch[:7],
                regions=regions,
                buffers=buffers,
                pair_sems=scratch[7] if pair else None,
            )

        call = pl.pallas_call(
            kernel,
            out_shape=jax.ShapeDtypeStruct((n * ROWS, WIDTH), jnp.bfloat16),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                grid=(1, n),
                in_specs=(pl.BlockSpec(memory_space=pltpu.HBM),),
                out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
                scratch_shapes=(dma((streams,)), dma((n - 1, streams)), dma, dma((2,)))
                if pair == "out"
                else (
                    dma((streams,)),
                    dma((streams,)),
                    dma((buffers, streams)),
                    pltpu.SemaphoreType.REGULAR((streams,)),
                    dma((streams,)),
                    pltpu.VMEM((ROWS, WIDTH), jnp.bfloat16),
                    pltpu.VMEM((buffers, ROWS, WIDTH), jnp.bfloat16),
                    dma((2,)),
                ),
            ),
            compiler_params=pltpu.CompilerParams(collective_id=41),
        )

        def body(x):
            return call(jnp.asarray(tables), x[0])[None]

        return jax.jit(
            jax.shard_map(
                body,
                mesh=mesh,
                in_specs=P("k3_sp"),
                out_specs=P("k3_sp"),
                check_vma=False,
            )
        )

    x = jax.random.normal(jax.random.key(0), (n, ROWS, WIDTH), jnp.float32).astype(
        jnp.bfloat16
    )
    want = np.zeros((n, ROWS, WIDTH), np.uint16)
    for rank, owner in enumerate(OWNERS):
        want[owner] = np.asarray(x[rank]).view(np.uint16)
    want = want.reshape(n * ROWS, WIDTH)
    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
        for pair in (False, True, "out"):
            pltpu.reset_tpu_interpret_mode_state()
            got = np.asarray(jax.block_until_ready(gather(pair)(x))).view(np.uint16)
            assert not interpret_pallas_call.races.races_found, pair
            for rank in range(n):
                assert (got[rank] == want).all(), (pair, rank)


def test_pair_hop_gathers_every_owners_rows_on_8_interpreted_ranks():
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
        "from tests.megakernel.kimi_k3 import test_stage_gather_pair_hop as t; "
        "t._gather_on_8_ranks()"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
