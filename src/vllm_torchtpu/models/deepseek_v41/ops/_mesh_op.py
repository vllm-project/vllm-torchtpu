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
"""Shared mesh-keyed ``pallas.jax_op`` builder for DeepSeek-V4.1 custom ops."""

from collections.abc import Callable
from typing import Any

from torch_tpu._internal import pallas

from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    get_pallas_op_mesh,
)


def get_mesh_jax_op(
    cache: dict[str, Any],
    base_name: str,
    jax_fn: Callable[..., Any],
    fake_fn: Callable[..., Any],
    *,
    input_partition_specs: tuple[Any, ...],
) -> Any:
    """Return a mesh-keyed cached ``pallas.jax_op`` bound to the wrapper mesh.

    Call outside ``torch.compile`` while ``VllmModelWrapperContext`` is active.
    Multi-device meshes are keyed by per-axis ``mesh.shape.items()`` so distinct
    mesh topologies never collide in PyTorch's global custom-op registry, while
    ``mesh=None`` omits inert ``PartitionSpec`` tuples.
    """
    mesh = get_pallas_op_mesh()
    # Avoid colliding in PyTorch's global custom-op registry across mesh modes:
    # registering a multi-device mesh under the same name would clobber mesh=None.
    op_name = (
        base_name
        if mesh is None
        else (
            f"{base_name}_mesh_"
            f"{'_'.join(f'{axis}{size}' for axis, size in mesh.shape.items())}"
        )
    )
    op = cache.get(op_name)
    if op is None:
        # Avoid inert PartitionSpec tuples on mesh=None calls; attach partition
        # specs only when distributing across a multi-device mesh.
        op = pallas.jax_op(
            op_name,
            jax_fn,
            mesh=mesh,
            input_partition_specs=(input_partition_specs if mesh is not None else None),
        )
        op.register_fake(fake_fn)
        cache[op_name] = op
    return op


__all__ = ["get_mesh_jax_op"]
