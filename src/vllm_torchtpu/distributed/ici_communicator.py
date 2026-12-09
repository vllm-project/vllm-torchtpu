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
"""Model collectives for independently stepping roles on one physical slice."""

from collections.abc import Callable, Sequence
from functools import cache, partial
from typing import Literal

import jax
import jax.numpy as jnp
import torch
from jax.sharding import Mesh, PartitionSpec

from vllm_torchtpu.distributed.tpu_communicator import TpuDeviceCommunicator

_ROLE_AXIS = "ici_role"
_Groups = tuple[tuple[int, ...], ...]
_Kind = Literal["all_reduce", "all_gather", "reduce_scatter", "all_to_all"]


def _replica_groups(ranks: tuple[int, ...], role_size: int) -> _Groups:
    """Complete this TP/DCP, DP, or EP group into a partition of the role.

    XLA needs the same partition on every worker, including the workers in
    other TP lanes. A full EP group may also request a sorted wire order.
    """
    if len(ranks) == role_size and set(ranks) == set(range(role_size)):
        return (ranks,)
    if len(ranks) > 1:
        stride = ranks[1] - ranks[0]
        period = stride * len(ranks)
        if stride > 0 and role_size % period == 0:
            groups = tuple(
                tuple(range(base + lane, base + period, stride))
                for base in range(0, role_size, period)
                for lane in range(stride)
            )
            if ranks in groups:
                return groups
    raise ValueError(f"Unsupported ICI model group {ranks} in role of {role_size}")


def _sharded_collective(
    mesh: Mesh, groups: _Groups, kind: _Kind, wide_dtype: str | None = None
) -> Callable[[jax.Array], jax.Array]:
    """The leading singleton on each worker identifies its role mesh rank."""
    spec = PartitionSpec(_ROLE_AXIS)

    def reduce_or_exchange(x: jax.Array) -> jax.Array:
        dtype = x.dtype
        if dtype == jnp.bool_ and kind in ("all_reduce", "reduce_scatter"):
            x = x.astype(jnp.int32)
        if kind == "all_reduce":
            y = jax.lax.psum(x, _ROLE_AXIS, axis_index_groups=groups)
        elif kind == "all_gather":
            y = jax.lax.all_gather(x, _ROLE_AXIS, axis_index_groups=groups, tiled=True)
        elif kind == "reduce_scatter":
            y = jax.lax.psum_scatter(
                x, _ROLE_AXIS, axis_index_groups=groups, tiled=True
            )
        else:
            y = jax.lax.all_to_all(
                x, _ROLE_AXIS, 0, 0, axis_index_groups=groups, tiled=True
            )
        return y.astype(dtype)

    def local(shard: jax.Array) -> jax.Array:
        x = shard[0]
        if wide_dtype is None:
            return reduce_or_exchange(x)[None]
        # JAX normally narrows 64-bit torch operands when it abstracts the
        # kernel arguments. Cross that boundary as pairs of 32-bit words.
        with jax.enable_x64(True):
            wide = jax.lax.bitcast_convert_type(x, jnp.dtype(wide_dtype))
            return jax.lax.bitcast_convert_type(reduce_or_exchange(wide), jnp.int32)[
                None
            ]

    return jax.shard_map(
        local, mesh=mesh, in_specs=spec, out_specs=spec, check_vma=False
    )


@cache
def _register(
    mesh: Mesh,
    groups: _Groups,
    kind: _Kind,
    wide_dtype: str | None = None,
) -> Callable:
    from torch.tpu.pallas import jax_op

    collective = _sharded_collective(mesh, groups, kind, wide_dtype)
    spec = PartitionSpec(_ROLE_AXIS)
    # Both device assignment and replica ordering are baked into the lowering.
    placement = "_".join(str(d.id) for d in mesh.devices.flat)
    partition = "__".join("_".join(map(str, group)) for group in groups)
    name = f"pallas::ici_{kind}_{wide_dtype or 'native'}_{placement}_g{partition}"

    def kernel(x: jax.Array) -> jax.Array:
        return collective(x)

    op = jax_op(
        name,
        kernel,
        mesh=mesh,
        input_partition_specs=(spec,),
        output_partition_specs=(spec,),
    )

    @op.register_fake
    def fake(x: torch.Tensor) -> torch.Tensor:
        # Preserve the symbolic token dimension in a fullgraph vLLM trace.
        shape = list(x.shape)
        if kind == "all_gather":
            shape[1] *= len(groups[0])
        elif kind == "reduce_scatter":
            shape[1] //= len(groups[0])
        return x.new_empty(shape)

    return op


def _run(
    op: Callable, x: torch.Tensor, wide_ops: dict[torch.dtype, Callable] | None = None
) -> torch.Tensor:
    if x.dtype in (torch.int64, torch.uint64, torch.float64):
        if wide_ops is not None:
            op = wide_ops[x.dtype]
        words = x.unsqueeze(-1).contiguous().view(torch.int32)
        return op(words[None])[0].contiguous().view(x.dtype).squeeze(-1)
    return op(x[None])[0]


class IciDeviceCommunicator(TpuDeviceCommunicator):
    """Run model collectives on the rank-ordered role mesh used by DCP and EP."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from torch.tpu.pallas import get_pallas_mesh

        self.mesh = get_pallas_mesh(axis_names=(_ROLE_AXIS,))
        groups = _replica_groups(tuple(self.ranks), self.mesh.size)
        self._sum = _register(self.mesh, groups, "all_reduce")
        self._gather = _register(self.mesh, groups, "all_gather")
        self._scatter = _register(self.mesh, groups, "reduce_scatter")
        self._exchange = _register(self.mesh, groups, "all_to_all")

        def wide_reductions(kind: _Kind) -> dict[torch.dtype, Callable]:
            # Signed and unsigned 64-bit sums have the same result bits.
            integers = _register(self.mesh, groups, kind, "int64")
            return {
                torch.int64: integers,
                torch.uint64: integers,
                torch.float64: _register(self.mesh, groups, kind, "float64"),
            }

        self._wide_sum = wide_reductions("all_reduce")
        self._wide_scatter = wide_reductions("reduce_scatter")

    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
        return _run(self._sum, input_, self._wide_sum)

    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        rows = input_.movedim(dim, 0)
        return _run(self._gather, rows).movedim(0, dim)

    def reduce_scatter(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        rows = input_.movedim(dim, 0)
        return (
            _run(self._scatter, rows, self._wide_scatter).movedim(0, dim).contiguous()
        )

    def all_to_all(self, x: torch.Tensor) -> torch.Tensor:
        return _run(self._exchange, x)

    def ordered_gather(self, ranks: Sequence[int]) -> Callable:
        """Build the EP MoE's optional device-id ordered gather at weight load."""
        groups = _replica_groups(tuple(ranks), self.mesh.size)
        op = _register(self.mesh, groups, "all_gather")
        return partial(_run, op)
