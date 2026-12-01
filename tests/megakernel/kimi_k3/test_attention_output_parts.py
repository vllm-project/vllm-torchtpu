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
"""The own-row attention-output reduction in row parts
(decode_megakernel._OwnRowPartsReduction) on 32 interpreted ranks: every core's own
rows, in two parts, carry the bits of the one-part reduction (the layout, sums and
semaphores of _reduce_attention_output_to_uneven_own_rows), with no races."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_test

HIDDEN = 1024  # a column half of 512: four wire rows a held row
# (held rows of a rank pair, first of core 1's own rows): the B16x4 and B24x4 verifies.
FORMS = ((8, 4), (12, 8))
STAGING_ROWS = 512
HOST_ROWS = 64


def _interpret(fn, x):
    import jax
    import numpy as np
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.experimental.pallas import tpu as pltpu

    pltpu.reset_tpu_interpret_mode_state()
    out = np.asarray(jax.block_until_ready(fn(x)))
    return out.view(np.uint16), bool(interpret_pallas_call.races.races_found)


def _on_32_ranks(reduce, held, host_dtype):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    call = pl.pallas_call(
        reduce,
        out_shape=jax.ShapeDtypeStruct((held, HIDDEN), jnp.bfloat16),
        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=[
            pltpu.VMEM((2, STAGING_ROWS, 128), jnp.bfloat16),
            pltpu.VMEM((4, HOST_ROWS, 128), host_dtype),
            pltpu.SemaphoreType.DMA((16,)),
            pltpu.SemaphoreType.DMA((16,)),
            pltpu.SemaphoreType.DMA((4,)),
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


def _parts_on_32_ranks():
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as dm

    def in_parts(held, own_split, bf16_host, parts):
        def reduce(comm, out, staging, host, sends, recvs, part_semaphores):
            out[...] = jnp.zeros(out.shape, out.dtype)
            reduction = dm._OwnRowPartsReduction(
                staging,
                host,
                sends,
                recvs,
                part_semaphores,
                held,
                own_split,
                parts,
                half=HIDDEN // 2,
            )
            reduction.start(comm)
            for own_lane in range(2):

                @pl.when(jax.lax.axis_index("tp") % 2 == own_lane)
                def _(own_lane=own_lane):
                    for part in range(parts):
                        reduction.finish(part, own_lane, out)

        # The host wire's slots in its dtype, as the stack passes them.
        return _on_32_ranks(reduce, held, jnp.bfloat16 if bf16_host else jnp.float32)

    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
        for held, own_split in FORMS:
            keys = jax.random.split(jax.random.key(held), 2)
            scale = 1 + 30 * jax.random.uniform(keys[1], (32, 4 * held, 1))
            comm = (
                jax.random.normal(keys[0], (32, 4 * held, HIDDEN), jnp.float32) * scale
            )
            # Each core's own rows: core 0 the first own_split, core 1 the rest.
            own = (np.arange(held)[None, :] < own_split) == (
                np.arange(32)[:, None] % 2 == 0
            )
            for bf16_host in (True, False):
                want, _ = _interpret(in_parts(held, own_split, bf16_host, 1), comm)
                got, races = _interpret(in_parts(held, own_split, bf16_host, 2), comm)
                form = (held, own_split, bf16_host)
                # (Zero-initialized outputs: the reductions wrote the own rows.)
                assert (want[own] != 0).mean() > 0.99, form
                assert (got[own] == want[own]).all(), form
                assert not races, form


def test_own_row_parts_on_32_interpreted_ranks():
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
        "from tests.megakernel.kimi_k3 import test_attention_output_parts as t; "
        "t._parts_on_32_ranks()"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
