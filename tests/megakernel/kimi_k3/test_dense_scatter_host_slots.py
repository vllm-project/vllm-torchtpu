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
on 32 interpreted ranks: the pipelined rounds, with one and two host slots, and
the pair-split rounds give the bits of the barriered rounds, with no races."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_test

HIDDEN = 1024  # 4 packed rows a token: an 8-row round is 32 rows of a lane
OWNED_ROWS = 32  # four rounds an owner


def _host_slots_on_32_ranks():
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as dm

    round_payload = 8 * HIDDEN // 256
    mesh = Mesh(np.asarray(jax.devices("cpu")[:32]), ("tp",))

    def scatter(pipelined, host_rounds, pair_split=False):
        def reduce(partial, output, local, hosts, sends, recvs):
            dm._dense_scatter_rows(
                partial,
                output,
                local,
                hosts,
                sends,
                recvs,
                4,
                pipelined=pipelined,
                two_host_slots=True,
                pair_split=pair_split,
            )

        call = pl.pallas_call(
            reduce,
            out_shape=jax.ShapeDtypeStruct((OWNED_ROWS, HIDDEN), jnp.bfloat16),
            in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
            scratch_shapes=[
                pltpu.VMEM((8, round_payload, 128), jnp.float32),
                pltpu.VMEM((4, host_rounds * round_payload, 128), jnp.float32),
                pltpu.SemaphoreType.DMA((16,)),
                pltpu.SemaphoreType.DMA((16,)),
            ],
            compiler_params=pltpu.CompilerParams(collective_id=0),
            interpret=pltpu.InterpretParams(
                dma_execution_mode="eager", detect_races=True
            ),
        )
        fn = jax.jit(
            jax.shard_map(
                lambda x: call(x[0])[None],
                mesh=mesh,
                in_specs=P("tp"),
                out_specs=P("tp"),
                check_vma=False,
            )
        )
        pltpu.reset_tpu_interpret_mode_state()
        out = np.asarray(jax.block_until_ready(fn(x)))
        return out.view(np.uint16), bool(interpret_pallas_call.races.races_found)

    keys = jax.random.split(jax.random.key(0), 2)
    scale = 1 + 30 * jax.random.uniform(keys[1], (32, 4 * OWNED_ROWS, 1))
    x = jax.random.normal(keys[0], (32, 4 * OWNED_ROWS, HIDDEN), jnp.float32) * scale
    want, races = scatter(False, 1)
    assert not races, "barriered"
    for host_rounds in (1, 2):
        got, races = scatter(True, host_rounds)
        assert (got == want).all() and not races, host_rounds
    for pipelined, host_rounds in ((False, 1), (True, 1), (True, 2)):
        got, races = scatter(pipelined, host_rounds, pair_split=True)
        assert (got == want).all() and not races, ("pair split", pipelined, host_rounds)


def test_dense_scatter_host_slots_on_32_interpreted_ranks():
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
        "from tests.megakernel.kimi_k3.test_dense_scatter_host_slots import "
        "_host_slots_on_32_ranks; _host_slots_on_32_ranks()"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
