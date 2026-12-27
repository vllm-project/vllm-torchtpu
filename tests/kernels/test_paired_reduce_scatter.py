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
"""Exercise both rounds of the two-chip BF16 reduce-scatter."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import NamedSharding, PartitionSpec

from vllm_torchtpu.kernels.collectives.paired_reduce_scatter import (
    paired_reduce_scatter,
)


def _require_v7x():
    if (
        jax.default_backend() != "tpu"
        or pltpu.get_tpu_info().chip_version != pltpu.ChipVersion.TPU_7X
    ):
        pytest.skip("Requires TPU7x")


@pytest.mark.tpu_test
def test_reduce_scatter_matches_bf16_tree():
    _require_v7x()
    devices = sorted(
        jax.local_devices(), key=lambda d: (tuple(d.coords), d.core_on_chip)
    )
    if len(devices) < 4:
        pytest.skip("Requires four local ranks")
    mesh = jax.sharding.Mesh(
        np.array(devices[:4]), ("ep",), axis_types=(jax.sharding.AxisType.Auto,)
    )
    spec = PartitionSpec("ep")
    rng = np.random.default_rng(4)
    sharding = NamedSharding(mesh, spec)

    def reduce(values):
        values = jax.lax.optimization_barrier(jnp.broadcast_to(values, (4096, 6144)))
        return paired_reduce_scatter(values, axis_name="ep")

    fn = jax.jit(
        jax.shard_map(reduce, mesh=mesh, in_specs=spec, out_specs=spec, check_vma=False)
    )
    # Queue all rounds before reading any result. Mark every destination
    # block in every round so a stale remote partial sum cannot pass.
    src = rng.standard_normal((6, 4, 4096, 1), dtype=np.float32).astype(jnp.bfloat16)
    for step, rows in enumerate(src):
        rows[:, ::1024, 0] = 4 * step + np.arange(4)[:, None]
    inputs = [jax.device_put(rows.reshape(-1, 1), sharding) for rows in src]
    values = [fn(x) for x in inputs]
    for rows, y in zip(src, values, strict=True):
        expected = (rows[0] + rows[1]) + (rows[2] + rows[3])
        np.testing.assert_array_equal(y, np.broadcast_to(expected, (4096, 6144)))
