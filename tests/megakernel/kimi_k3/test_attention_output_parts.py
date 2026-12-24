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
rows, in two parts (part 0 on the whole form's semaphores or on its own; at B64x4's
even split with wires in column blocks), carry the bits of the one-part reduction
(the layout, sums and semaphores of _reduce_attention_output_to_uneven_own_rows),
with no races."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_test

HIDDEN = 1024  # a column half of 512: four wire rows a held row
# (held rows of a rank pair, first of core 1's own rows): the B16x4, B24x4 and B32x4
# verifies.
FORMS = ((8, 4), (12, 8), (16, 8))
# The B64x4 verify (ATTENTION_OUTPUT_BY_CORE_ROW_PARTS): half the rows a core, wires in
# column blocks.
COLUMN_BLOCK_FORMS = ((32, 16),)
STAGING_ROWS = 512
HOST_ROWS = 128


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


def _parts_on_32_ranks():
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as dm

    def in_parts(
        held,
        own_split,
        bf16_host,
        parts,
        own_first_part=False,
        column_blocks=False,
        in_flight=0,
        chunks=1,
        by_chunk=False,
    ):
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
                own_first_part=own_first_part,
                column_blocks=column_blocks,
                in_flight=in_flight,
                chunks=chunks,
            )
            reduction.start(comm)
            for own_lane in range(2):

                @pl.when(jax.lax.axis_index("tp") % 2 == own_lane)
                def _(own_lane=own_lane):
                    for part in range(parts):
                        columns = []
                        reduction.finish(
                            part,
                            own_lane,
                            out,
                            after_columns=columns.extend if by_chunk else None,
                        )
                        # The chunks' column ranges cover the row once.
                        spans = sorted((c.start, c.start + c.size) for c in columns)
                        assert not by_chunk or [a for a, _ in spans] + [HIDDEN] == [
                            0,
                            *(b for _, b in spans),
                        ]

        # The host wire's slots in its dtype, as the stack passes them.
        return _on_32_ranks(reduce, held, jnp.bfloat16 if bf16_host else jnp.float32)

    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
        for held, own_split in (*FORMS, *COLUMN_BLOCK_FORMS):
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
                # (Zero-initialized outputs: the reductions wrote the own rows.)
                assert (want[own] != 0).mean() > 0.99, (held, own_split, bf16_host)
                # B64x4's parts also leave in order
                # (ATTENTION_OUTPUT_ROW_PARTS_IN_FLIGHT), whole or in column chunks
                # (ATTENTION_OUTPUT_ROW_PART_CHUNKS), finished whole or a chunk at a
                # time (ATTENTION_OUTPUT_ROW_PART_CHUNK_FINISH_SHAPES).
                variants = (
                    (
                        (True, True, 0, 1, False),
                        (True, True, 1, 1, False),
                        (True, True, 1, 2, False),
                        (True, True, 1, 2, True),
                    )
                    if (held, own_split) in COLUMN_BLOCK_FORMS
                    else ((False, False, 0, 1, False), (True, False, 0, 1, False))
                )
                for (
                    own_first_part,
                    column_blocks,
                    in_flight,
                    chunks,
                    by_chunk,
                ) in variants:
                    got, races = _interpret(
                        in_parts(
                            held,
                            own_split,
                            bf16_host,
                            2,
                            own_first_part,
                            column_blocks,
                            in_flight,
                            chunks,
                            by_chunk,
                        ),
                        comm,
                    )
                    form = (
                        held,
                        own_split,
                        bf16_host,
                        own_first_part,
                        column_blocks,
                        in_flight,
                        chunks,
                        by_chunk,
                    )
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
