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
"""JAX meshes over the ranks that serve Qwen4Exp."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

from torch.tpu import pallas

from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from jax.sharding import Mesh


@functools.cache
def build_mesh(axis_name: str) -> Mesh:
    """Returns a one-axis mesh over all processes in rank order."""
    mesh = pallas.get_pallas_mesh(axis_names=(axis_name,))
    init_logger(__name__).info(
        "%s mesh device ids in rank order: %s",
        axis_name,
        [int(device.id) for device in mesh.devices.flat],
    )
    return mesh
