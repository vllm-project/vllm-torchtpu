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
"""The attention DP output projection's weight stream with its two peer halves in
overflow slots (decode_megakernel.MLA_WIDE_OUTPUT_PEER_EARLY_SHAPES,
KDA_OUTPUT_PEER_EARLY_SHAPES) on 32 interpreted ranks: the overflow slots lie over a
buffer whose dots read it first and start once they have; the four halves' products,
in _project_attention_dp's order, carry the bits of the two-slot ring's, with no
races."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_test

ROWS, WIDTH, HALF = 32, 128, 512  # a position: WIDTH weight rows of HALF columns


def _projection_on_32_ranks(overflow, early=False):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as dm

    slot_bytes = WIDTH * HALF * 2

    def kernel(
        features,
        weight,
        gate_weight,
        out,
        gate_out,
        ring,
        gate,
        pool,
        semaphores,
        gate_semaphore,
    ):
        lane = jax.lax.axis_index("tp") % 2
        guard = jax.lax.axis_index("tp") >= 0
        copy = pltpu.make_async_copy(gate_weight, gate, gate_semaphore.at[0])
        copy.start()
        # The output projection's semaphores and rank-pair order (weight_stream's).
        stream = dm.ChunkedWeightStream(
            weight,
            jax.ShapeDtypeStruct((4 * WIDTH, HALF), jnp.bfloat16),
            semaphores,
            axis="rows",
            sizes=(WIDTH,) * 4,
            depth=2,
            base=dm.STREAMED_WEIGHTS["m_o"][1],
            pool=pool,
            offset=0,
            order=lambda position: (position % 2) * 2 + (lane ^ (position // 2)),
            overflow=(2 * slot_bytes, 2) if overflow else None,
        )
        # No pool reinterpretation in interpret mode: plain slots, overflow on the gate.
        stream.slots = (
            ring.at[0],
            ring.at[1],
            *((gate.at[0], gate.at[1]) if overflow else ()),
        )
        stream.start()
        copy.wait()
        if overflow and early:  # before the gate's dots read it: a race
            pl.when(guard)(stream.start_overflow)
        gate_out[...] = sum(dm._dot(features[shard], gate[shard]) for shard in range(2))
        if overflow and not early:
            pl.when(guard)(stream.start_overflow)
        out[...] = jnp.zeros(out.shape, jnp.float32)
        for position in range(2):
            stream.wait(position)
            out[...] += dm._dot(features[position], stream.view(position)[...])
            stream.release(position, guard)
        for position in range(2, 4):
            stream.wait(position)
        for position in range(2, 4):
            out[...] += dm._dot(features[position], stream.view(position)[...])
        for position in range(2, 4):
            stream.release(position, guard)

    call = pl.pallas_call(
        kernel,
        out_shape=(jax.ShapeDtypeStruct((ROWS, HALF), jnp.float32),) * 2,
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pl.ANY),
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=(pl.BlockSpec(memory_space=pltpu.VMEM),) * 2,
        scratch_shapes=[
            pltpu.VMEM((2, WIDTH, HALF), jnp.bfloat16),
            pltpu.VMEM((2, WIDTH, HALF), jnp.bfloat16),
            pltpu.VMEM((4 * slot_bytes // 128, 128), jnp.uint8),
            pltpu.SemaphoreType.DMA((16,)),
            pltpu.SemaphoreType.DMA((1,)),
        ],
    )
    mesh = Mesh(
        np.asarray(sorted(jax.devices("cpu"), key=lambda d: d.id)[:32]), ("tp",)
    )
    return jax.jit(
        jax.shard_map(
            lambda features, weight, gate_weight: tuple(
                value[None] for value in call(features[0], weight[0], gate_weight[0])
            ),
            mesh=mesh,
            in_specs=(P("tp"),) * 3,
            out_specs=(P("tp"),) * 2,
            check_vma=False,
        )
    )


def _run():
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.experimental.pallas import tpu as pltpu

    keys = jax.random.split(jax.random.key(0), 3)
    features = jax.random.normal(keys[0], (32, 4, ROWS, WIDTH), jnp.float32).astype(
        jnp.bfloat16
    )
    weight = jax.random.normal(keys[1], (32, 4 * WIDTH, HALF), jnp.float32).astype(
        jnp.bfloat16
    )
    gate_weight = jax.random.normal(keys[2], (32, 2, WIDTH, HALF), jnp.float32).astype(
        jnp.bfloat16
    )
    results = {}
    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
        for overflow in (False, True):
            pltpu.reset_tpu_interpret_mode_state()
            out, gate_out = jax.block_until_ready(
                _projection_on_32_ranks(overflow)(features, weight, gate_weight)
            )
            assert not interpret_pallas_call.races.races_found, overflow
            results[overflow] = (
                np.asarray(out).view(np.uint32),
                np.asarray(gate_out).view(np.uint32),
            )
        pltpu.reset_tpu_interpret_mode_state()
        jax.block_until_ready(
            _projection_on_32_ranks(True, early=True)(features, weight, gate_weight)
        )
        assert interpret_pallas_call.races.races_found
    assert (results[False][0] != 0).mean() > 0.99
    for want, got in zip(results[False], results[True], strict=True):
        assert (want == got).all()


def test_output_projection_overflow_on_32_interpreted_ranks():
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
        "from tests.megakernel.kimi_k3 import test_output_projection_overflow as t; "
        "t._run()"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
