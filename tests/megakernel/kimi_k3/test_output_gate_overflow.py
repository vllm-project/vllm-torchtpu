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
"""The MLA output gate's column stream with its second held shard in an overflow slot
(decode_megakernel.MLA_GATE_EARLY_SHAPES), interpreted: the slot lies over a buffer
(the scorer's scores) that is read first, and starts once it has; both shards'
products carry the bits of the one-slot stream's, with no races."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_test

ROWS, DEPTH, COLUMNS = (
    96,
    512,
    384,
)  # a held shard: DEPTH weight rows of COLUMNS columns


def _gates(overflow, early=False):
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as dm

    slot_bytes = DEPTH * COLUMNS * 2

    def kernel(
        hidden, weight, scores_in, gates, scores_sum, slot, scores, pool, semaphores
    ):
        # The gate's semaphores (weight_stream's): the overflow slot's one past its own.
        stream = dm.ChunkedWeightStream(
            weight,
            jax.ShapeDtypeStruct((DEPTH, 2 * COLUMNS), jnp.bfloat16),
            semaphores,
            axis="columns",
            sizes=(COLUMNS,) * 2,
            depth=1,
            base=dm.STREAMED_WEIGHTS["m_gate"][1],
            pool=pool,
            offset=0,
            overflow=(slot_bytes, 1) if overflow else None,
        )
        stream.shards = 2
        # Interpret mode has no pool reinterpretation: plain slots, overflow on scores.
        stream.slots = (slot, *((scores,) if overflow else ()))
        stream.start()
        scores[...] = scores_in[...]
        if overflow and early:  # before the select reads the scores: a race
            stream.start_overflow()
        scores_sum[...] = jnp.sum(
            scores[...].astype(jnp.float32), axis=0, keepdims=True
        )
        if overflow and not early:
            stream.start_overflow()
        gates[...] = jnp.concatenate(
            [dm._shard_dot(stream, hidden[...], shard, True) for shard in range(2)],
            axis=1,
        )

    call = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((ROWS, 2 * COLUMNS), jnp.float32),
            jax.ShapeDtypeStruct((1, COLUMNS), jnp.float32),
        ),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pl.ANY),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ],
        out_specs=(pl.BlockSpec(memory_space=pltpu.VMEM),) * 2,
        scratch_shapes=[
            pltpu.VMEM((DEPTH, COLUMNS), jnp.bfloat16),
            pltpu.VMEM((DEPTH, COLUMNS), jnp.bfloat16),
            pltpu.VMEM((2 * slot_bytes // 128, 128), jnp.uint8),
            pltpu.SemaphoreType.DMA((16,)),
        ],
    )
    return jax.jit(call)


def _run():
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.experimental.pallas import tpu as pltpu

    keys = jax.random.split(jax.random.key(0), 3)
    hidden = jax.random.normal(keys[0], (ROWS, DEPTH), jnp.float32).astype(jnp.bfloat16)
    weight = jax.random.normal(keys[1], (DEPTH, 2 * COLUMNS), jnp.float32).astype(
        jnp.bfloat16
    )
    scores = jax.random.normal(keys[2], (DEPTH, COLUMNS), jnp.float32).astype(
        jnp.bfloat16
    )
    results = {}
    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
        for overflow in (False, True):
            pltpu.reset_tpu_interpret_mode_state()
            outputs = jax.block_until_ready(_gates(overflow)(hidden, weight, scores))
            assert not interpret_pallas_call.races.races_found, overflow
            results[overflow] = [np.asarray(value).view(np.uint32) for value in outputs]
        pltpu.reset_tpu_interpret_mode_state()
        jax.block_until_ready(_gates(True, early=True)(hidden, weight, scores))
        assert interpret_pallas_call.races.races_found
    assert (results[False][0] != 0).mean() > 0.99
    for want, got in zip(results[False], results[True], strict=True):
        assert (want == got).all()


def test_output_gate_overflow_interpreted():
    root = Path(__file__).resolve().parents[3]
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "PYTHONPATH": os.pathsep.join(
            [str(root / "src"), str(root), os.environ.get("PYTHONPATH", "")]
        ),
    }
    code = (
        "from tests.megakernel.kimi_k3 import test_output_gate_overflow as t; t._run()"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
