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
"""The MLA query-up stream's second shard in an overflow slot over the q-down ring's
last overflow slots (decode_megakernel.MLA_WIDE_QUERY_UP_OVER_QUERY_DOWN_SHAPES), or at
the start of the gate's slot with no q-down overflow
(MLA_WIDE_QUERY_UP_OVER_GATE_SHAPES), loaded once the q-down dots are done,
interpreted: the q-down and query-up products carry the bits of the one-slot query-up
stream's, and neither the query-up copy nor the gate copied over it after the query-up
dots races with a product."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_test

ROWS, DEPTH, CHUNK, CHUNKS, SLOTS, OVERFLOW = 96, 256, 128, 12, 4, 3
SHARD = 2 * CHUNK  # a query-up shard spans the q-down ring's last two overflow slots


def _streams(overflow, group, over_gate=False):
    """``over_gate``: the B32x4 layout, the q-down ring without overflow slots and the
    query-up overflow at the gate slot's start."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as dm

    slot_bytes = DEPTH * CHUNK * 2
    gate_offset = SLOTS * slot_bytes
    query_up_offset = (SLOTS + OVERFLOW) * slot_bytes
    query_down_overflow = 0 if over_gate else OVERFLOW
    query_up_first = 0 if over_gate else OVERFLOW - 2  # its overflow slot's first chunk

    def kernel(
        hidden,
        weight,
        query_up_weight,
        gate_weight,
        latent,
        queries,
        gate_out,
        slots,
        query_up_slot,
        gate,
        pool,
        semaphores,
        gate_semaphore,
    ):
        query_down = dm.ChunkedWeightStream(
            weight,
            jax.ShapeDtypeStruct((DEPTH, CHUNKS * CHUNK), jnp.bfloat16),
            semaphores,
            axis="columns",
            sizes=(CHUNK,) * CHUNKS,
            depth=SLOTS,
            base=dm._stream_base("m_qa", SLOTS + query_down_overflow),
            pool=pool,
            offset=0,
            overflow=(gate_offset, query_down_overflow)
            if query_down_overflow
            else None,
        )
        query_up = dm.ChunkedWeightStream(
            query_up_weight,
            jax.ShapeDtypeStruct((DEPTH, SHARD), jnp.bfloat16),
            semaphores,
            axis="columns",
            sizes=(SHARD, SHARD),
            depth=1,
            base=dm._stream_base("m_qb", 1 + overflow),
            pool=pool,
            offset=query_up_offset,
            overflow=(gate_offset + query_up_first * slot_bytes, 1)
            if overflow
            else None,
        )
        # Interpret mode has no pool reinterpretation: plain slots, the overflow
        # ones over the gate's.
        query_down.slots = (
            *(slots.at[slot] for slot in range(SLOTS)),
            *(
                gate.at[:, pl.ds(slot * CHUNK, CHUNK)]
                for slot in range(query_down_overflow)
            ),
        )
        query_up.slots = (
            query_up_slot,
            *((gate.at[:, pl.ds(query_up_first * CHUNK, SHARD)],) if overflow else ()),
        )
        gate_copy = pltpu.make_async_copy(gate_weight, gate, gate_semaphore.at[0])
        query_down.start()
        query_down.start_overflow()
        query_up.start()
        latent[...] = query_down.dot(hidden[...], True, group=group)
        if overflow:
            query_up.start_overflow()
        queries[...] = jnp.concatenate(
            [query_up.dot_position(hidden[...], shard, True) for shard in range(2)],
            axis=1,
        )
        gate_copy.start()
        gate_copy.wait()
        gate_out[...] = gate[...]

    call = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((ROWS, CHUNKS * CHUNK), jnp.float32),
            jax.ShapeDtypeStruct((ROWS, 2 * SHARD), jnp.float32),
            jax.ShapeDtypeStruct((DEPTH, OVERFLOW * CHUNK), jnp.bfloat16),
        ),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pl.ANY),
            pl.BlockSpec(memory_space=pl.ANY),
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=(pl.BlockSpec(memory_space=pltpu.VMEM),) * 3,
        scratch_shapes=[
            pltpu.VMEM((SLOTS, DEPTH, CHUNK), jnp.bfloat16),
            pltpu.VMEM((DEPTH, SHARD), jnp.bfloat16),
            pltpu.VMEM((DEPTH, OVERFLOW * CHUNK), jnp.bfloat16),
            pltpu.VMEM(((SLOTS + OVERFLOW + 2) * slot_bytes // 128, 128), jnp.uint8),
            pltpu.SemaphoreType.DMA((dm.DEEP_STREAM_BASE + SLOTS + OVERFLOW,)),
            pltpu.SemaphoreType.DMA((1,)),
        ],
    )
    return jax.jit(call)


def _run():
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.experimental.pallas import tpu as pltpu

    keys = jax.random.split(jax.random.key(0), 4)
    hidden = jax.random.normal(keys[0], (ROWS, DEPTH), jnp.float32).astype(jnp.bfloat16)
    weight = jax.random.normal(keys[1], (DEPTH, CHUNKS * CHUNK), jnp.float32).astype(
        jnp.bfloat16
    )
    query_up_weight = jax.random.normal(
        keys[2], (DEPTH, 2 * SHARD), jnp.float32
    ).astype(jnp.bfloat16)
    gate_weight = jax.random.normal(
        keys[3], (DEPTH, OVERFLOW * CHUNK), jnp.float32
    ).astype(jnp.bfloat16)
    results = {}
    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
        for key in ((False, 3), (True, 1), (True, 3), (True, 3, True)):
            pltpu.reset_tpu_interpret_mode_state()
            outputs = jax.block_until_ready(
                _streams(*key)(hidden, weight, query_up_weight, gate_weight)
            )
            assert not interpret_pallas_call.races.races_found, key
            results[key] = [
                np.asarray(value).view(
                    np.uint16 if value.dtype == jnp.bfloat16 else np.uint32
                )
                for value in outputs
            ]
    want = results[False, 3]
    assert (want[0] != 0).mean() > 0.99 and (want[1] != 0).mean() > 0.99
    assert (want[2] == np.asarray(gate_weight).view(np.uint16)).all()
    for key in ((True, 1), (True, 3), (True, 3, True)):
        for expected, got in zip(want, results[key], strict=True):
            assert (expected == got).all(), key


def test_query_up_overflow_interpreted():
    root = Path(__file__).resolve().parents[3]
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "PYTHONPATH": os.pathsep.join(
            [str(root / "src"), str(root), os.environ.get("PYTHONPATH", "")]
        ),
    }
    code = "from tests.megakernel.kimi_k3 import test_query_up_overflow as t; t._run()"
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
