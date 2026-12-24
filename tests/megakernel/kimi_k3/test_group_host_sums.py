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
"""The parity routed gather's host-sum exchange by DP group
(ROUTED_PARITY_BY_GROUP_SHAPES: decode_megakernel._exchange_group_host_sums) on
32 interpreted ranks: every core's slots hold the bits the lane-parity form
gives a core whose lane parity is its DP group (rank // 16), so it sums its
group's four lanes' four host sums itself, with no races. The slots are a
[host, slot] scratch here (interpret mode cannot copy into the kernel's reshaped
view of its host rows)."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_test

LANE_PAYLOAD = 28  # FP32 rows of a lane's two tokens (B2x8 and B4x4)


def _exchange_on_32_ranks(staging):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as dm

    def kernel(staging_ref, out_ref, staging_vmem, host_vmem, sends, recvs):
        rank = jax.lax.axis_index("tp")
        staging_vmem[...] = staging_ref[...]
        slot = host_vmem.at[rank // 8, (rank % 8) // 2]
        dm._exchange_group_host_sums(staging_vmem, slot, sends, recvs)
        out_ref[...] = host_vmem[...]

    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((4, 4, LANE_PAYLOAD, 128), jnp.float32),
        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=[
            pltpu.VMEM((LANE_PAYLOAD, 128), jnp.float32),
            pltpu.VMEM((4, 4, LANE_PAYLOAD, 128), jnp.float32),
            pltpu.SemaphoreType.DMA((16,)),
            pltpu.SemaphoreType.DMA((16,)),
        ],
        compiler_params=pltpu.CompilerParams(collective_id=0),
    )
    mesh = Mesh(
        np.asarray(sorted(jax.devices("cpu"), key=lambda d: d.id)[:32]), ("tp",)
    )
    exchange = jax.jit(
        jax.shard_map(
            lambda x: call(x[0])[None],
            mesh=mesh,
            in_specs=P("tp"),
            out_specs=P("tp"),
            check_vma=False,
        )
    )
    pltpu.reset_tpu_interpret_mode_state()
    got = np.asarray(jax.block_until_ready(exchange(staging)))
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call

    assert not interpret_pallas_call.races.races_found
    return got.view(np.uint32)


def _run_on_32_ranks():
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental.pallas import tpu as pltpu

    staging = jax.random.normal(jax.random.key(0), (32, LANE_PAYLOAD, 128), jnp.float32)
    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
        got = _exchange_on_32_ranks(staging)
    # Host h's sum of lane 2k + p sits at [h, k, p] (rank 8h + 2k + p).
    sent = np.asarray(staging).view(np.uint32).reshape(4, 4, 2, LANE_PAYLOAD, 128)
    for rank in range(32):
        np.testing.assert_array_equal(got[rank], sent[:, :, rank // 16], f"{rank=}")


def test_group_host_sums_on_32_interpreted_ranks():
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
        "from tests.megakernel.kimi_k3.test_group_host_sums import "
        "_run_on_32_ranks; _run_on_32_ranks()"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
