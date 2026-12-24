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
"""The MLA q-down column stream with overflow slots over the output gate's slot
(decode_megakernel.MLA_WIDE_QUERY_DOWN_OVER_GATE_SHAPES) and its dots waited in groups
(MLA_WIDE_QUERY_DOWN_DOT_GROUPS), interpreted: its product carries the bits of the
four-slot stream's waited a dot at a time, and the gate copied into its slot after
the products has no race with them, at B48x4's five ring slots
(MLA_QUERY_DOWN_DEPTHS_DP2_VERIFY) with dots waited four at a time too."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_test

ROWS, DEPTH, CHUNK, CHUNKS, OVERFLOW = 96, 256, 128, 12, 3


def _query_down(overflow, group, slots=4):
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as dm

    slot_bytes = DEPTH * CHUNK * 2

    def kernel(
        hidden,
        weight,
        gate_weight,
        latent,
        gate_out,
        ring,
        gate,
        pool,
        semaphores,
        gate_semaphore,
    ):
        stream = dm.ChunkedWeightStream(
            weight,
            jax.ShapeDtypeStruct((DEPTH, CHUNKS * CHUNK), jnp.bfloat16),
            semaphores,
            axis="columns",
            sizes=(CHUNK,) * CHUNKS,
            depth=slots,
            base=dm._stream_base("m_qa", slots + (OVERFLOW if overflow else 0)),
            pool=pool,
            offset=0,
            overflow=(slots * slot_bytes, OVERFLOW) if overflow else None,
        )
        # Interpret mode has no pool reinterpretation: plain slots, the overflow
        # ones over the gate's.
        stream.slots = (
            *(ring.at[slot] for slot in range(slots)),
            *(
                (gate.at[:, pl.ds(slot * CHUNK, CHUNK)] for slot in range(OVERFLOW))
                if overflow
                else ()
            ),
        )
        gate_copy = pltpu.make_async_copy(gate_weight, gate, gate_semaphore.at[0])
        stream.start()
        if overflow:
            stream.start_overflow()
        latent[...] = stream.dot(hidden[...], True, group=group)
        gate_copy.start()
        gate_copy.wait()
        gate_out[...] = gate[...]

    call = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((ROWS, CHUNKS * CHUNK), jnp.float32),
            jax.ShapeDtypeStruct((DEPTH, OVERFLOW * CHUNK), jnp.bfloat16),
        ),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pl.ANY),
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=(pl.BlockSpec(memory_space=pltpu.VMEM),) * 2,
        scratch_shapes=[
            pltpu.VMEM((slots, DEPTH, CHUNK), jnp.bfloat16),
            pltpu.VMEM((DEPTH, OVERFLOW * CHUNK), jnp.bfloat16),
            pltpu.VMEM(((slots + OVERFLOW) * slot_bytes // 128, 128), jnp.uint8),
            pltpu.SemaphoreType.DMA((dm.DEEP_STREAM_BASE + slots + OVERFLOW,)),
            pltpu.SemaphoreType.DMA((1,)),
        ],
    )
    return jax.jit(call)


# (overflow, group, ring slots): the plain four-slot stream first, the reference.
CASES = ((False, 1, 4), (True, 1, 4), (True, 3, 4), (True, 4, 5))


def _run():
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.experimental.pallas import tpu as pltpu

    keys = jax.random.split(jax.random.key(0), 3)
    hidden = jax.random.normal(keys[0], (ROWS, DEPTH), jnp.float32).astype(jnp.bfloat16)
    weight = jax.random.normal(keys[1], (DEPTH, CHUNKS * CHUNK), jnp.float32).astype(
        jnp.bfloat16
    )
    gate_weight = jax.random.normal(
        keys[2], (DEPTH, OVERFLOW * CHUNK), jnp.float32
    ).astype(jnp.bfloat16)
    results = {}
    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
        for overflow, group, slots in CASES:
            pltpu.reset_tpu_interpret_mode_state()
            outputs = jax.block_until_ready(
                _query_down(overflow, group, slots)(hidden, weight, gate_weight)
            )
            assert not interpret_pallas_call.races.races_found, (overflow, group, slots)
            results[overflow, group, slots] = [
                np.asarray(value).view(
                    np.uint16 if value.dtype == jnp.bfloat16 else np.uint32
                )
                for value in outputs
            ]
    want = results[CASES[0]]
    assert (want[0] != 0).mean() > 0.99
    assert (want[1] == np.asarray(gate_weight).view(np.uint16)).all()
    for key in CASES[1:]:
        for expected, got in zip(want, results[key], strict=True):
            assert (expected == got).all(), key


def test_query_down_overflow_interpreted():
    root = Path(__file__).resolve().parents[3]
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "PYTHONPATH": os.pathsep.join(
            [str(root / "src"), str(root), os.environ.get("PYTHONPATH", "")]
        ),
    }
    code = (
        "from tests.megakernel.kimi_k3 import test_query_down_overflow as t; t._run()"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
