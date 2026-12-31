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
"""The ops of Hy4-Flash's TP collectives (`all_reduce.PallasAllReduce`).

Each op runs one kernel of `kernels/collectives/all_reduce.py`, or of
`kernels/mla/gated_output.py` for the gated MLA output, under `shard_map`
on the TP mesh.
"""

from __future__ import annotations

import functools
from typing import Any

import jax
import torch
from jax.experimental import pallas as jpl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from torch.tpu import pallas

from vllm_torchtpu.kernels.collectives import all_reduce as all_reduce_kernel
from vllm_torchtpu.kernels.mla import gated_output as mla_gated_output

# Barrier semaphore ids: one step can run all three kernels (the attention
# and MoE outputs differ in width), and no other kernel in the Hy4-Flash
# program uses a barrier.
COLLECTIVE_IDS = {
    "two-shot": 0,
    "ring": 1,
    "one-shot": 2,
    "matmul-two-shot": 3,
    "gated-output-two-shot": 4,
    "ring-scatter": 5,
    "ring-gather": 6,
    "ring-gather-rider": 7,
    "gated-output-ring-scatter": 8,
    "ring-gather-own-rows": 9,
}


def build_op(mesh, kind: str, ring: tuple[int, ...]) -> Any:
    (axis,) = mesh.axis_names
    spec = P(axis)
    common = dict(
        axis_name=axis, num_devices=mesh.size, collective_id=COLLECTIVE_IDS[kind]
    )
    if kind == "matmul-two-shot":
        return _build_matmul_op(mesh, common)
    if kind == "gated-output-two-shot":
        return _build_gated_output_op(mesh, common)
    if kind == "gated-output-ring-scatter":
        return _build_gated_output_op(mesh, common, ring)
    if kind == "ring":
        kernel = functools.partial(
            all_reduce_kernel.all_reduce_ring_shard, ring=ring, **common
        )
    elif kind in ("ring-scatter", "ring-gather"):
        return _build_rows_collective_op(mesh, kind, ring, common)
    elif kind == "ring-gather-rider":
        return _build_gather_rider_op(mesh, ring, common)
    elif kind == "ring-gather-own-rows":
        return _build_own_rows_op(mesh, ring, common)
    else:
        kernel = functools.partial(
            all_reduce_kernel.all_reduce_shard, oneshot=kind == "one-shot", **common
        )

    def run(x: jax.Array) -> jax.Array:
        x = jax.device_put(x, NamedSharding(mesh, spec))
        return jax.shard_map(
            kernel, mesh=mesh, in_specs=spec, out_specs=spec, check_vma=False
        )(x)

    op = pallas.jax_op(
        f"pallas::hy_v4_flash_all_reduce_{kind.replace('-', '_')}_{mesh.size}",
        run,
        mesh=mesh,
        input_partition_specs=(spec,),
        output_partition_specs=spec,
    )
    op.register_fake(lambda x: torch.empty_like(x))
    return op


def _build_rows_collective_op(
    mesh, kind: str, ring: tuple[int, ...], common: dict[str, Any]
) -> Any:
    spec = P(mesh.axis_names[0])
    n = mesh.size
    scatter = kind == "ring-scatter"
    shard = (
        all_reduce_kernel.reduce_scatter_ring_shard
        if scatter
        else all_reduce_kernel.all_gather_ring_shard
    )
    kernel = functools.partial(shard, ring=ring, **common)

    def run(x: jax.Array) -> jax.Array:
        x = jax.device_put(x, NamedSharding(mesh, spec))
        return jax.shard_map(
            kernel, mesh=mesh, in_specs=spec, out_specs=spec, check_vma=False
        )(x)

    op = pallas.jax_op(
        f"pallas::hy_v4_flash_{kind.replace('-', '_')}_{n}",
        run,
        mesh=mesh,
        input_partition_specs=(spec,),
        output_partition_specs=spec,
    )
    if scatter:
        op.register_fake(lambda x: x.new_empty(x.shape[0] // n, x.shape[1]))
    else:
        op.register_fake(lambda x: x.new_empty(x.shape[0] * n, x.shape[1]))
    return op


def _build_gather_rider_op(mesh, ring: tuple[int, ...], common: dict[str, Any]) -> Any:
    spec = P(mesh.axis_names[0])
    n = mesh.size

    def gather(x: jax.Array, rider: jax.Array) -> tuple[jax.Array, jax.Array]:
        return all_reduce_kernel.all_gather_ring_shard(
            x, ring=ring, rider=rider, **common
        )

    def run(x: jax.Array, rider: jax.Array) -> tuple[jax.Array, jax.Array]:
        x = jax.device_put(x, NamedSharding(mesh, spec))
        rider = jax.device_put(rider, NamedSharding(mesh, spec))
        return jax.shard_map(
            gather,
            mesh=mesh,
            in_specs=(spec, spec),
            out_specs=(spec, spec),
            check_vma=False,
        )(x, rider)

    op = pallas.jax_op(
        f"pallas::hy_v4_flash_ring_gather_rider_{n}",
        run,
        mesh=mesh,
        input_partition_specs=(spec, spec),
        output_partition_specs=(spec, spec),
    )
    op.register_fake(
        lambda x, rider: (
            x.new_empty(x.shape[0] * n, x.shape[1]),
            rider.new_empty(rider.shape[0] * n, rider.shape[1]),
        )
    )
    return op


def gather_own_rows_shard(
    x: jax.Array,
    flag: jax.Array,
    axis_name: str,
    num_devices: int,
    *,
    ring: tuple[int, ...],
    collective_id: int,
    interpret: bool = False,
) -> jax.Array:
    """Inside `shard_map`: where `flag[0] > 0`, every device's own rows of its
    `[T, ...]` `x` (`take_ring_rows`) all-gathered; else `x`. Every device must
    hold the same flag, so all of them run the ring or none.

    The ring takes `[T, C]` rows, so a gathering step views `x` that way,
    and a `[T, 1, C]` `x` (the IndexPool's words) comes back through a
    Pallas copy. In xprof traces on a v6e-8, viewed `[T, C]` at the `cond`,
    or reshaped back by XLA, the words took the layout of `[T, C]` rows, and
    every DSA layer copied them back for the MLA kernels."""

    def gathered() -> jax.Array:
        own = all_reduce_kernel.take_ring_rows(
            x.reshape(x.shape[0], -1),
            axis_name,
            num_devices,
            ring=ring,
            interpret=interpret,
        )
        rows = all_reduce_kernel.all_gather_ring_shard(
            own,
            axis_name,
            num_devices,
            ring=ring,
            collective_id=collective_id,
            interpret=interpret,
        )
        if x.ndim == 2:
            return rows
        return _unit_middle(rows, interpret=interpret)

    return jax.lax.cond(flag[0] > 0, gathered, lambda: x)


def _unit_middle_kernel(x_ref, o_ref):
    o_ref[:, 0, :] = x_ref[...]


def _unit_middle(rows: jax.Array, *, interpret: bool = False) -> jax.Array:
    """`[T, C]` `rows` as `[T, 1, C]`, in the layout Pallas kernels read."""
    tokens, cols = rows.shape
    block = 128 if tokens % 128 == 0 else tokens
    return jpl.pallas_call(
        _unit_middle_kernel,
        grid=(tokens // block,),
        in_specs=[jpl.BlockSpec((block, cols), lambda i: (i, 0))],
        out_specs=jpl.BlockSpec((block, 1, cols), lambda i: (i, 0, 0)),
        out_shape=jax.ShapeDtypeStruct((tokens, 1, cols), rows.dtype),
        interpret=pltpu.InterpretParams() if interpret else False,
        name="unit_middle",
    )(rows)


def _build_own_rows_op(mesh, ring: tuple[int, ...], common: dict[str, Any]) -> Any:
    """`PallasAllReduce.gather_own_rows_if`."""
    spec = P(mesh.axis_names[0])
    n = mesh.size
    shard = functools.partial(gather_own_rows_shard, ring=ring, **common)

    def run(x: jax.Array, flag: jax.Array) -> jax.Array:
        x = jax.device_put(x, NamedSharding(mesh, spec))
        flag = jax.device_put(flag, NamedSharding(mesh, spec))
        return jax.shard_map(
            shard, mesh=mesh, in_specs=(spec, spec), out_specs=spec, check_vma=False
        )(x, flag)

    op = pallas.jax_op(
        f"pallas::hy_v4_flash_ring_gather_own_rows_{n}",
        run,
        mesh=mesh,
        input_partition_specs=(spec, spec),
        output_partition_specs=spec,
    )
    op.register_fake(lambda x, flag: torch.empty_like(x))
    return op


def build_rows_op(mesh, ring: tuple[int, ...]) -> Any:
    (axis,) = mesh.axis_names
    spec = P(axis)
    n = mesh.size
    take = functools.partial(
        all_reduce_kernel.take_ring_rows, axis_name=axis, num_devices=n, ring=ring
    )

    def run(x: jax.Array) -> jax.Array:
        x = jax.device_put(x, NamedSharding(mesh, spec))
        return jax.shard_map(
            take, mesh=mesh, in_specs=spec, out_specs=spec, check_vma=False
        )(x)

    op = pallas.jax_op(
        f"pallas::hy_v4_flash_ring_rows_{n}",
        run,
        mesh=mesh,
        input_partition_specs=(spec,),
        output_partition_specs=spec,
    )
    op.register_fake(lambda x: x.new_empty(x.shape[0] // n, *x.shape[1:]))
    return op


def _build_matmul_op(mesh, common: dict[str, Any]) -> Any:
    spec = P(mesh.axis_names[0])
    specs = (spec, P(), spec)  # each rank's x and addend, the shared weight
    kernel = functools.partial(all_reduce_kernel.matmul_all_reduce_shard, **common)

    def run(x: jax.Array, w: jax.Array, addend: jax.Array) -> jax.Array:
        x, w, addend = (
            jax.device_put(a, NamedSharding(mesh, s))
            for a, s in zip((x, w, addend), specs, strict=True)
        )
        return jax.shard_map(
            kernel, mesh=mesh, in_specs=specs, out_specs=spec, check_vma=False
        )(x, w, addend)

    op = pallas.jax_op(
        f"pallas::hy_v4_flash_matmul_all_reduce_two_shot_{mesh.size}",
        run,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=spec,
    )
    op.register_fake(lambda x, w, addend: torch.empty_like(addend))
    return op


def _build_gated_output_op(
    mesh, common: dict[str, Any], ring: tuple[int, ...] | None = None
) -> Any:
    """The gated output all-reduced by the two-shot, or with `ring`
    reduce-scattered by the ring (`[T / n, D]` per rank)."""
    spec = P(mesh.axis_names[0])
    specs = (spec,) * 5  # every rank's own heads, weights and hidden states
    n = mesh.size
    if ring is None:
        kernel = functools.partial(
            mla_gated_output.mla_gated_output_all_reduce_shard, **common
        )
        name, rows = "gated_output_all_reduce_two_shot", 1
    else:
        kernel = functools.partial(
            mla_gated_output.mla_gated_output_reduce_scatter_shard,
            ring=ring,
            **common,
        )
        name, rows = "gated_output_ring_scatter", n

    def run(
        attn: jax.Array,
        x: jax.Array,
        w_uv: jax.Array,
        w_gate: jax.Array,
        w_o: jax.Array,
    ) -> jax.Array:
        args = tuple(
            jax.device_put(a, NamedSharding(mesh, spec))
            for a in (attn, x, w_uv, w_gate, w_o)
        )
        return jax.shard_map(
            kernel, mesh=mesh, in_specs=specs, out_specs=spec, check_vma=False
        )(*args)

    op = pallas.jax_op(
        f"pallas::hy_v4_flash_{name}_{n}",
        run,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=spec,
    )
    op.register_fake(
        lambda attn, x, w_uv, w_gate, w_o: x.new_empty(x.shape[0] // rows, w_o.shape[0])
    )
    return op
