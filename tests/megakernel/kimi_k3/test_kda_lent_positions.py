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
"""A KDA input-projection column ring whose last overflow positions are lent
(decode_megakernel.KDA_LENT_POSITIONS: ChunkedWeightStream's lent, in row pieces
outside the ring, their slots loading the positions a ring ahead from the start),
interpreted: every chunk's product carries the bits of the plain ring's, with no
race between the lent pieces, the slots' early loads and the refills."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_test

ROWS, DEPTH, CHUNK, CHUNKS, SLOTS, OVERFLOW = 32, 256, 128, 16, 4, 3
# Lent positions and their pieces' rows: one whole piece, then two.
LENT = {5: (DEPTH,), 6: (DEPTH // 2, DEPTH // 2)}


def _ring(lent):
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as dm

    slot_bytes = DEPTH * CHUNK * 2
    depth = SLOTS + OVERFLOW

    def kernel(hidden, weight, out, ring, pieces, pool, semaphores):
        lent_pieces = {}
        if lent:
            first = 0
            for position, rows in LENT.items():
                lent_pieces[position] = []
                for count in rows:
                    lent_pieces[position].append(pieces.at[pl.ds(first, count)])
                    first += count
        stream = dm.ChunkedWeightStream(
            weight,
            jax.ShapeDtypeStruct((DEPTH, CHUNKS * CHUNK), jnp.bfloat16),
            semaphores,
            axis="columns",
            sizes=(CHUNK,) * CHUNKS,
            depth=SLOTS,
            base=dm.DEEP_STREAM_BASE,
            pool=pool,
            offset=0,
            overflow=(SLOTS * slot_bytes, OVERFLOW),
            lent=lent_pieces,
        )
        # Interpret mode has no pool reinterpretation: plain slots.
        stream.slots = tuple(ring.at[slot] for slot in range(depth))
        stream.start()
        stream.start_overflow()
        stream.start_lent(sorted(lent_pieces))
        stream.start_ahead()
        for position in range(CHUNKS):
            stream.wait(position)
            product = dm._dot(hidden[...], stream.load(position))
            out[:, pl.ds(position * CHUNK, CHUNK)] = product
            stream.release(position, True)

    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((ROWS, CHUNKS * CHUNK), jnp.float32),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=[
            pltpu.VMEM((depth, DEPTH, CHUNK), jnp.bfloat16),
            pltpu.VMEM((len(LENT) * DEPTH, CHUNK), jnp.bfloat16),
            pltpu.VMEM((depth * slot_bytes // 128, 128), jnp.uint8),
            pltpu.SemaphoreType.DMA((dm.DEEP_STREAM_BASE + depth + len(LENT),)),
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
    weight = jax.random.normal(keys[1], (DEPTH, CHUNKS * CHUNK), jnp.float32).astype(
        jnp.bfloat16
    )
    results = {}
    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
        for lent in (False, True):
            pltpu.reset_tpu_interpret_mode_state()
            value = jax.block_until_ready(_ring(lent)(hidden, weight))
            assert not interpret_pallas_call.races.races_found, lent
            results[lent] = np.asarray(value).view(np.uint32)
    assert (results[False] != 0).mean() > 0.99
    assert (results[False] == results[True]).all()


def test_kda_lent_positions_interpreted():
    root = Path(__file__).resolve().parents[3]
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "PYTHONPATH": os.pathsep.join(
            [str(root / "src"), str(root), os.environ.get("PYTHONPATH", "")]
        ),
    }
    code = "from tests.megakernel.kimi_k3 import test_kda_lent_positions as t; t._run()"
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
