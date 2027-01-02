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
"""Deviceless tpu7x AOT compile for kernel tests: Mosaic lowering, VMEM
limits and tiling at the served shapes, without a chip (needs libtpu; the
test skips without it). Numerics on hardware stay with the tpu_test lane."""

import jax
import numpy as np
import pytest


def compile_for_tpu7x(fn, *args):
    """Compile ``jax.jit(fn)`` for one tpu7x core; ``args`` are
    ``(shape, dtype)`` pairs. Returns the compiled executable."""
    from jax.experimental import topologies
    from jax.sharding import SingleDeviceSharding

    try:
        topology = topologies.get_topology_desc("tpu7x:2x2x1", "tpu")
    except Exception as e:  # no libtpu
        pytest.skip(f"no deviceless tpu7x topology: {e}")
    device = topology.devices[0]
    sharding = SingleDeviceSharding(device)
    specs = [jax.ShapeDtypeStruct(s, d, sharding=sharding) for s, d in args]
    # Kernels that ask pltpu.get_tpu_info() while lowering see this device.
    with jax.set_mesh(jax.sharding.Mesh(np.array([device]), ("core",))):
        return jax.jit(fn).lower(*specs).compile()
