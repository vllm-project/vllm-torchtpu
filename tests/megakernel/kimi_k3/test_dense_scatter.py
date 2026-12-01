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
"""Layer 0's dense reduce to the row owners (decode_megakernel._dense_scatter_rows)
on 32 interpreted ranks: wider and pipelined rounds, and the 16-row scatter, give
the bits of the barriered 8-row rounds, with no races."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_test

HIDDEN = 1024  # 4 packed rows a token: rounds of 8 rows are 32 rows of a lane


def _interpret(fn, x):
    import jax
    import numpy as np
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.experimental.pallas import tpu as pltpu

    pltpu.reset_tpu_interpret_mode_state()
    out = np.asarray(jax.block_until_ready(fn(x)))
    return out.view(np.uint16), bool(interpret_pallas_call.races.races_found)


def _on_32_ranks(reduce, out_rows, buffer_rows):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    call = pl.pallas_call(
        reduce,
        out_shape=jax.ShapeDtypeStruct((out_rows, HIDDEN), jnp.bfloat16),
        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=[
            pltpu.VMEM((8, buffer_rows, 128), jnp.float32),
            pltpu.VMEM((4, buffer_rows, 128), jnp.float32),
            pltpu.SemaphoreType.DMA((16,)),
            pltpu.SemaphoreType.DMA((16,)),
        ],
        compiler_params=pltpu.CompilerParams(collective_id=0),
    )
    mesh = Mesh(
        np.asarray(sorted(jax.devices("cpu"), key=lambda d: d.id)[:32]), ("tp",)
    )
    return jax.jit(
        jax.shard_map(
            lambda x: call(x[0])[None],
            mesh=mesh,
            in_specs=P("tp"),
            out_specs=P("tp"),
            check_vma=False,
        )
    )


def _scatter_on_32_ranks():
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as dm

    def partials(batch):
        keys = jax.random.split(jax.random.key(batch), 2)
        scale = 1 + 30 * jax.random.uniform(keys[1], (32, batch, 1))
        return jax.random.normal(keys[0], (32, batch, HIDDEN), jnp.float32) * scale

    def scatter(owned, round_rows, pipelined):
        def reduce(partial, output, local, hosts, sends, recvs):
            dm._dense_scatter_rows(
                partial, output, local, hosts, sends, recvs, 4, round_rows, pipelined
            )

        return _on_32_ranks(reduce, owned, 16 * HIDDEN // 256)

    def all_reduce_halves(batch):
        def reduce(partial, output, local, hosts, sends, recvs):
            halves = []
            for first in range(0, batch, 8):
                if first:
                    dm.collectives32.barrier()
                halves.append(
                    dm._all_reduce_rows(
                        partial[first : first + 8], local, hosts, sends, recvs
                    )
                )
            reduced, owned = jnp.concatenate(halves, axis=0), batch // 4
            pair = (jax.lax.axis_index("tp") % 8) // 2
            for owner in range(4):

                @pl.when(pair == owner)
                def _(owner=owner):
                    output[...] = reduced[owner * owned : (owner + 1) * owned].astype(
                        jnp.bfloat16
                    )

        return _on_32_ranks(reduce, batch // 4, 8 * HIDDEN // 256)

    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
        x = partials(16)
        want, _ = _interpret(all_reduce_halves(16), x)
        got, races = _interpret(scatter(4, 8, False), x)
        assert (got == want).all() and not races, "16-row scatter"
        x = partials(96)
        want, _ = _interpret(scatter(24, 8, False), x)
        for round_rows, pipelined in ((12, False), (8, True), (12, True)):
            got, races = _interpret(scatter(24, round_rows, pipelined), x)
            assert (got == want).all() and not races, (round_rows, pipelined)


def test_dense_scatter_rounds_on_32_interpreted_ranks():
    root = Path(__file__).resolve().parents[3]
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": "--xla_force_host_platform_device_count=32",
        "PYTHONPATH": os.pathsep.join(
            [str(root / "src"), str(root), os.environ.get("PYTHONPATH", "")]
        ),
    }
    code = (
        "from tests.megakernel.kimi_k3.test_dense_scatter import _scatter_on_32_ranks; "
        "_scatter_on_32_ranks()"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
