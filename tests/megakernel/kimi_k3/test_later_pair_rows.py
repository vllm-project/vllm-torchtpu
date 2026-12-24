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
"""The pair-split MoE output transport's later rows (decode_megakernel's
_later_pair_rows_copy, _later_pair_rows_forward and _finish_later_pair_rows,
OUTPUT_TRANSPORT_PAIR_PARTS_SHAPES) through the same persistent slots in two layers, on
8 interpreted ranks (one lane each): each rank sends another chip's core its parity's
half and its sibling all of the rows, forwards the halves it receives to its sibling,
then adds every lane's rows. Between the layers every rank waits for each peer's
signal, which a peer sends after it has added the first layer's rows: in the stack, a
peer's next transport needs this rank's MoE contributions, made after this rank's
mixture added them."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.cpu_test

LAYERS = 2
# A lane's later rows of a pair: eight held rows of 1024 columns, two halves of four.
TOKENS = 8
SLOT_ROWS = TOKENS * 1024 // 128


def _code(source, pair, half, layer):
    """What rank ``source`` sends of half ``half`` of pair ``pair``'s rows in ``layer``
    (exact BF16)."""
    return ((source * 4 + pair) * 2 + half) * LAYERS + layer


def _transports(ordered):
    """Every rank's [layer, source lane] later rows as _finish_later_pair_rows handed
    them over, and whether the interpreter found a race."""
    import jax
    import jax.numpy as jnp
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as dm

    def kernel(out, slots, semaphores, added):
        me = jax.lax.axis_index("tp")
        later = (
            slots.at[0, pl.ds(0, 7)],
            slots.at[1],
            semaphores.at[0],
            semaphores.at[1],
        )
        rows = jax.lax.broadcasted_iota(jnp.int32, (SLOT_ROWS, 128), 0)
        half = rows // (SLOT_ROWS // 2)
        for layer in range(LAYERS):
            for offset in range(7, 0, -1):
                value = _code(me, (me ^ offset) // 2, half, layer).astype(jnp.float32)
                slots.at[0, offset - 1][...] = value.astype(jnp.bfloat16)
                dm._later_pair_rows_copy(later, offset).start()
            for offset in range(7, 1, -1):
                dm._later_pair_rows_landed(later, offset).wait()
                dm._later_pair_rows_forward(later, offset).start()

            def output_block(lane, rows, block, layer=layer):
                out.at[layer, lane][rows] = block

            dm._finish_later_pair_rows(later, output_block, pl.ds(0, TOKENS))
            if ordered:
                for offset in range(1, 8):
                    pl.semaphore_signal(
                        added,
                        1,
                        device_id=(me ^ offset,),
                        device_id_type=pl.DeviceIdType.MESH,
                    )
                pl.semaphore_wait(added, 7)

    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((LAYERS, 8, TOKENS, 1024), jnp.bfloat16),
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=[
            pltpu.VMEM((2, 8, SLOT_ROWS, 128), jnp.bfloat16),
            pltpu.SemaphoreType.DMA((2, 8)),
            pltpu.SemaphoreType.REGULAR,
        ],
        interpret=pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        ),
    )
    mesh = Mesh(np.array(jax.devices()[:8]), ("tp",))
    out = jax.shard_map(
        lambda: call()[None], mesh=mesh, in_specs=(), out_specs=P("tp"), check_vma=False
    )()
    return np.asarray(out.astype(jnp.float32)), interpret_pallas_call.races.races_found


def _adds_every_lane(ordered):
    """(8 CPU devices) each rank hands over every other lane's later rows of each layer
    once, both halves the values that lane sent its pair that layer; without the signals
    a peer's next rows race this rank's read of the last."""
    out, races = _transports(ordered)
    assert races == (not ordered), races
    if not ordered:
        return
    for rank in range(8):
        for layer in range(LAYERS):
            for source in range(7):
                if source == rank:
                    continue
                for token in range(TOKENS):
                    np.testing.assert_array_equal(
                        out[rank, layer, source, token],
                        _code(source, rank // 2, token // (TOKENS // 2), layer),
                        err_msg=f"{rank} {layer} {source} {token}",
                    )


def _run_on_8_ranks(ordered):
    root = Path(__file__).resolve().parents[3]
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": "--xla_force_host_platform_device_count=8",
        "PYTHONPATH": os.pathsep.join(
            [str(root / "src"), str(root), os.environ.get("PYTHONPATH", "")]
        ),
    }
    code = (
        "from tests.megakernel.kimi_k3 import test_later_pair_rows as t; "
        f"t._adds_every_lane({ordered!r})"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]


def test_later_pair_rows_land_once_a_layer():
    _run_on_8_ranks(True)


def test_later_pair_rows_race_the_read_without_the_ordering():
    _run_on_8_ranks(False)
