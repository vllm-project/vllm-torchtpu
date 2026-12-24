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
"""The DP2 draft's host gather by chip (dspark_dp2._ChipGather) leaves every
rank of a host with every lane's chunk in its slot, as the seven direct copies
do, on 8 interpreted ranks (one host), for both peer choices and two halves on
their own semaphore slots."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from vllm_torchtpu.megakernel.kimi_k3.kernels import dspark_dp2

pytestmark = pytest.mark.cpu_test

WORDS, CHUNK = 16, 896  # one row half's wire words of a 64-row group
SEMS = 2 * dspark_dp2.SEMS_PER_SLOT


def _gathered(peers):
    """(8 CPU devices) every rank's slots after both halves' chip gathers of
    its own chunk ``chunks[rank]``."""
    import jax
    import jax.numpy as jnp
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    dspark_dp2.CHIP_GATHER_PEERS = peers
    mesh = Mesh(np.array(jax.devices()[:8]), ("tp",))
    rng = np.random.default_rng(sum(peers))
    chunks = rng.standard_normal((8, 2 * WORDS, CHUNK)).astype(np.float32)

    def kernel(chunk_ref, out_ref, slots, sends, recvs):
        rank = jax.lax.axis_index("tp")
        lane = rank % 8

        def remote(src, dst, index, offset):
            return pltpu.make_async_remote_copy(
                src,
                dst,
                sends.at[index],
                recvs.at[index],
                device_id=(rank ^ offset,),
                device_id_type=pl.DeviceIdType.MESH,
            )

        slots[lane] = chunk_ref[...]
        gathers = []
        for h in range(2):
            words = pl.ds(h * WORDS, WORDS)
            item = dspark_dp2._ChipGather(
                remote,
                lambda j, words=words: slots.at[j, words],
                lane,
                h * dspark_dp2.SEMS_PER_SLOT + dspark_dp2.SEM_GATHER,
            )
            item.start()
            gathers.append(item)
        for item in gathers:
            item.relay()
        for item in gathers:
            item.wait()
        out_ref[...] = slots[...]

    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((8, 2 * WORDS, CHUNK), jnp.float32),
        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=[
            pltpu.VMEM((8, 2 * WORDS, CHUNK), jnp.float32),
            pltpu.SemaphoreType.DMA((SEMS,)),
            pltpu.SemaphoreType.DMA((SEMS,)),
        ],
        interpret=pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        ),
    )
    out = jax.shard_map(
        lambda c: call(c[0])[None],
        mesh=mesh,
        in_specs=P("tp"),
        out_specs=P("tp"),
        check_vma=False,
    )(jnp.asarray(chunks))
    out = np.asarray(out)
    assert not interpret_pallas_call.races.races_found
    for r in range(8):
        np.testing.assert_array_equal(
            out[r], chunks, err_msg=f"peers {peers}, rank {r}"
        )


def _run_on_8_ranks(peers):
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
        "from tests.megakernel.kimi_k3 import test_draft_chip_gather as t; "
        f"t._gathered({peers!r})"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]


@pytest.mark.parametrize("peers", [(2, 4, 6), (3, 5, 7)])
def test_chip_gather_fills_every_slot(peers):
    _run_on_8_ranks(peers)
