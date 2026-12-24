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
"""A column stream's dot waiting its ring a group of chunks at a time
(decode_megakernel.MLA_WIDE_QUERY_DOWN_DOT_GROUPS), interpreted: the B32x4 q-down
ring's 12 chunks through six slots in groups of three carry the bits of the
one-chunk-a-wait dot, with no races."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_test

ROWS, DEPTH, CHUNKS, COLUMNS, SLOTS = 16, 256, 12, 128, 6


def _query_down(group):
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as dm

    def kernel(hidden, weight, out, slots, pool, semaphores):
        stream = dm.ChunkedWeightStream(
            weight,
            jax.ShapeDtypeStruct((DEPTH, CHUNKS * COLUMNS), jnp.bfloat16),
            semaphores,
            axis="columns",
            sizes=(COLUMNS,) * CHUNKS,
            depth=SLOTS,
            base=dm.DEEP_STREAM_BASE,
            pool=pool,
            offset=0,
        )
        # Interpret mode has no pool reinterpretation: plain slots.
        stream.slots = tuple(slots.at[slot] for slot in range(SLOTS))
        stream.start()
        out[...] = stream.dot(hidden[...], True, group=group)

    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((ROWS, CHUNKS * COLUMNS), jnp.float32),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=[
            pltpu.VMEM((SLOTS, DEPTH, COLUMNS), jnp.bfloat16),
            pltpu.VMEM((SLOTS * DEPTH * COLUMNS * 2 // 128, 128), jnp.uint8),
            pltpu.SemaphoreType.DMA((dm.DEEP_STREAM_BASE + SLOTS,)),
        ],
    )
    return jax.jit(call)


def _run():
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.experimental.pallas import tpu as pltpu

    keys = jax.random.split(jax.random.key(0), 2)
    hidden = jax.random.normal(keys[0], (ROWS, DEPTH), jnp.float32).astype(jnp.bfloat16)
    weight = jax.random.normal(keys[1], (DEPTH, CHUNKS * COLUMNS), jnp.float32).astype(
        jnp.bfloat16
    )
    results = {}
    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
        for group in (1, 3):
            pltpu.reset_tpu_interpret_mode_state()
            output = jax.block_until_ready(_query_down(group)(hidden, weight))
            assert not interpret_pallas_call.races.races_found, group
            results[group] = np.asarray(output).view(np.uint32)
    assert (results[1] != 0).mean() > 0.99
    assert (results[1] == results[3]).all()


def test_query_down_dot_groups_interpreted():
    root = Path(__file__).resolve().parents[3]
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "PYTHONPATH": os.pathsep.join(
            [str(root / "src"), str(root), os.environ.get("PYTHONPATH", "")]
        ),
    }
    code = (
        "from tests.megakernel.kimi_k3 import test_query_down_dot_groups as t; t._run()"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
