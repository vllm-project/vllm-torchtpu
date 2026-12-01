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
import logging
from typing import TYPE_CHECKING

from torch.tpu import pallas

if TYPE_CHECKING:
    from jax.sharding import Mesh


@functools.cache
def build_ep_mesh() -> Mesh:
    """Returns the one-axis mesh over every rank of the job, in rank order.

    It is the EP mesh only where the EP group is the whole job, which the
    caller checks. vllm_torchtpu's build_ep_mesh covers other groups and orders
    the devices by id, but it reads envs.py, which the model and its layers
    must not import.

    Call it when the model is constructed, because the compiled forward cannot
    resolve the devices.
    """
    mesh = pallas.get_pallas_mesh(axis_names=("ep",))
    # The name is under vLLM's logger, which this package does not import.
    logging.getLogger(f"vllm.{__name__}").info(
        "EP mesh device ids in rank order: %s",
        [int(device.id) for device in mesh.devices.flat],
    )
    return mesh


@functools.cache
def build_tp_mesh() -> Mesh:
    """Returns the one-axis TP mesh over every rank of the job, in rank order.

    It is the TP mesh only where the TP group is the whole job, which the
    caller checks. Call it when the model is constructed, because the compiled
    forward cannot resolve the devices.
    """
    mesh = pallas.get_pallas_mesh(axis_names=("tp",))
    # The name is under vLLM's logger, which this package does not import.
    logging.getLogger(f"vllm.{__name__}").info(
        "TP mesh device ids in rank order: %s",
        [int(device.id) for device in mesh.devices.flat],
    )
    return mesh
