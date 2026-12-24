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
"""The v2 ring kernel's shared down drain (``shared.shared_down_overlapped``) on
a chip pair of interpreted ranks, the MXU ops emulated (a latch holds its pushed
weights, each product adds to its accumulator, a pop reads and clears it): with
several row tiles a step it writes the same bits as one row tile a step, both
its own rows' tiles and its partner's, and each tile is the product."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_test

ROWS, INNER, HIDDEN = (
    512,
    768,
    1024,
)  # two 256-row tiles a core, 3 K steps, 2 column pairs


def _emulate_mxu():
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    staged, latched = {}, {}
    run_scoped = pl.run_scoped

    class Accumulator:
        def __init__(self, ref, mxu):
            self.ref, self.mxu = ref, mxu

    def scoped(body, *types):
        mxus = [t[0] if isinstance(t, tuple) else None for t in types]
        shapes = [pltpu.VMEM(t[1], t[2]) if isinstance(t, tuple) else t for t in types]
        return run_scoped(
            lambda *refs: body(
                *(r if m is None else Accumulator(r, m) for r, m in zip(refs, mxus))
            ),
            *shapes,
        )

    def push(rhs, staging, mxu, *, transpose=False):
        staged[mxu, staging] = rhs.T if transpose else rhs

    def product(acc, lhs, load_staged_rhs=None):
        if load_staged_rhs is not None:
            latched[acc.mxu] = staged.pop((acc.mxu, load_staged_rhs))
        acc.ref[...] += jnp.dot(
            lhs.astype(jnp.float32),
            latched[acc.mxu].astype(jnp.float32),
            precision=jax.lax.Precision.HIGHEST,
        )

    def pop(acc):
        value = acc.ref[...]
        acc.ref[...] = jnp.zeros_like(value)
        return value

    pl.run_scoped = scoped
    pltpu.ACC = lambda mxu: lambda shape, dtype: (mxu, shape, dtype)
    pltpu.matmul_push_rhs, pltpu.matmul_acc_lhs, pltpu.matmul_pop = push, product, pop


def _drain_on_a_chip_pair():
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.megakernel.kimi_k3.kernels.prefill_moe import fused
    from vllm_torchtpu.megakernel.kimi_k3.kernels.prefill_moe.v2 import shared

    _emulate_mxu()
    n, layers, layer = 2, 2, 1
    mesh = Mesh(np.asarray(jax.devices()[:n]), ("k3_sp",))
    rng = np.random.default_rng(0)
    mid = jnp.asarray(rng.standard_normal((n, 2 * ROWS, INNER)), jnp.bfloat16)
    down = jnp.asarray(
        rng.standard_normal((n, layers, INNER, HIDDEN)) * 0.05, jnp.bfloat16
    )
    zeros = (
        jnp.zeros((n, 2 * ROWS, HIDDEN), jnp.float32),
        jnp.zeros((n, ROWS, HIDDEN), jnp.float32),
    )

    def drain(start):
        def kernel(
            layer_ref, mid_ref, down_ref, _, __, partial_ref, partner_ref, received
        ):
            fused._enter_pair_exchange(n)
            units = shared.Units(
                mid_ref,
                down_ref.at[layer_ref[0]],
                partial_ref,
                partner_ref,
                received,
                rows=ROWS,
            )

            def reduce(idle, polls):
                pl.loop(0, polls)(idle)

            def looped(
                zero, sem
            ):  # the units a loop ran store zero tiles: the drain awaits the partner's
                zero[...] = jnp.zeros_like(zero)
                for u in range(start):
                    units.store_start(u, zero, sem)
                    units.store_wait(u, zero, sem)

            if start:
                pl.run_scoped(
                    looped,
                    pltpu.VMEM((units.tm, units.CW), jnp.float32),
                    pltpu.SemaphoreType.DMA,
                )
            shared.shared_down_overlapped(reduce, units, start=start)

        hbm = pl.BlockSpec(memory_space=pltpu.HBM)
        call = pl.pallas_call(
            kernel,
            out_shape=(
                jax.ShapeDtypeStruct((2 * ROWS, HIDDEN), jnp.float32),
                jax.ShapeDtypeStruct((ROWS, HIDDEN), jnp.float32),
            ),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                grid=(1,),
                in_specs=(hbm,) * 4,
                out_specs=(hbm, hbm),
                scratch_shapes=(pltpu.SemaphoreType.DMA,),
            ),
            input_output_aliases={3: 0, 4: 1},
            compiler_params=pltpu.CompilerParams(collective_id=45),
        )

        def body(mid, down, partial, partner):
            outs = call(
                jnp.full((1,), layer, jnp.int32),
                mid[0],
                down[0],
                partial[0],
                partner[0],
            )
            return tuple(o[None] for o in outs)

        return jax.jit(
            jax.shard_map(
                body,
                mesh=mesh,
                in_specs=(P("k3_sp"),) * 4,
                out_specs=P("k3_sp"),
                check_vma=False,
            )
        )

    def run(tiles, start):
        shared.DRAIN_TILES = tiles
        pltpu.reset_tpu_interpret_mode_state()
        return [
            np.asarray(o)
            for o in jax.block_until_ready(drain(start)(mid, down, *zeros))
        ]

    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
        for start in (0, 2):  # from the first unit, and after units a loop ran
            one, two = run(1, start), run(2, start)
            for a, b in zip(one, two, strict=True):
                assert a.tobytes() == b.tobytes(), start
            if not start:
                partial, partner = two
    # Every unit from the first: this core's rows' tiles in its half of partial, the
    # partner's in the partner's partner.
    want = np.einsum(
        "rpi,rih->rph",
        np.asarray(mid, np.float32),
        np.asarray(down, np.float32)[:, layer],
    )
    for rank in range(n):
        half = slice(rank % 2 * ROWS, (rank % 2 + 1) * ROWS)
        np.testing.assert_allclose(
            partial[rank, half], want[rank, half], rtol=1e-4, atol=1e-4
        )
        np.testing.assert_allclose(
            partner[rank ^ 1],
            want[rank, slice((1 - rank % 2) * ROWS, (2 - rank % 2) * ROWS)],
            rtol=1e-4,
            atol=1e-4,
        )


def test_drain_steps_of_two_row_tiles_write_one_tile_steps_bits():
    root = Path(__file__).resolve().parents[3]
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": "--xla_force_host_platform_device_count=2",
        "PYTHONPATH": os.pathsep.join(
            [str(root / "src"), str(root), os.environ.get("PYTHONPATH", "")]
        ),
    }
    code = (
        "from tests.megakernel.kimi_k3 import test_prefill_moe_v2_shared_drain as t; "
        "t._drain_on_a_chip_pair()"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
