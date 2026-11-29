# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Engram K/V projection column-split over each chip's ranks in decode steps.

With ``TPU_DEEPSEEK_V41_ENGRAM_COLUMN_PARALLEL``, every EP rank also keeps one
column slice of its replicated ``wkv`` weight: the columns are split between
the ranks that share a chip (the chip's TensorCores). In a step of at most
``MAX_SHARDED_ROWS`` tokens per rank, where the projection streams its whole
FP8 weight for a handful of rows, the chip's ranks exchange their
FP8-quantized rows, each multiplies all of them by its slice, and an
all-to-all returns each row's columns to its rank: a chip streams the weight
once instead of once per TensorCore, and the exchanges stay on the chip. Each
output element is the same full-K dot with the same per-row and per-column
scales as ``util.xla_quantized_matmul``. Whether XLA accumulates the slice dot
in the replicated dot's order depends on the shapes: on tpu7x the outputs
match bit for bit up to ``MAX_SHARDED_ROWS``, which
tests/models/vllm/test_dsv41_engram_columns.py checks on TPU. Larger steps
keep the replicated projection.

The op holds collectives, so every rank calls it in the same order with equal
shapes: under DP+EP lockstep every rank runs the same token bucket, as the
Engram HBM lookup (``engram_hbm``) also requires.
"""

from functools import cache

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.quantized_matmul.util import quantize_tensor
from vllm_torchtpu.layers.adapter.linear_common import _quantized_matmul_jax
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Single character: torch_tpu's local-shape helper iterates a spec entry.
_AXIS = "d"
_ROWS = P(_AXIS, None)
# Decode buckets. On tpu7x chip pairs the slice dot reproduced the replicated
# projection's bits up to 32 rows per rank and not at 64.
MAX_SHARDED_ROWS = 32
# Bytes after a row's FP8 values in the row exchange: its float32 scale,
# padded to a whole 128-byte tile.
_ROW_TAIL = 128

Groups = tuple[tuple[int, ...], ...]


def chip_groups(devices) -> Groups:
    """Mesh indices of the devices on each chip, ascending, chips in order."""
    chips: dict[tuple[int, ...], list[int]] = {}
    for index, device in enumerate(devices):
        chips.setdefault(tuple(device.coords), []).append(index)
    groups = tuple(tuple(group) for _, group in sorted(chips.items()))
    if len({len(group) for group in groups}) != 1 or len(groups[0]) < 2:
        raise ValueError(
            "A split over each chip's cores needs >= 2 devices on every chip, "
            f"got {groups}"
        )
    return groups


def _exchange(x: jax.Array, groups: Groups) -> jax.Array:
    """Tiled all-to-all of axis 0 within each group (rank-ordered)."""
    split = list(map(list, groups)) if len(groups) > 1 else None
    return jax.lax.all_to_all(x, _AXIS, 0, 0, tiled=True, axis_index_groups=split)


def sharded_projection(
    x: jax.Array, w_cols: jax.Array, s_cols: jax.Array, groups: Groups
) -> jax.Array:
    """[T, K] BF16 rows and this rank's [K, N / G] FP8 column slice with its
    [N / G] scales -> [T, N]: ``xla_quantized_matmul(x, w, s)`` of the full
    weight, one column slice per rank of each G-rank group."""
    rows, width = x.shape
    size, shard = len(groups[0]), w_cols.shape[1]
    x_q, x_scale = quantize_tensor(x, w_cols.dtype)
    tail = jax.lax.bitcast_convert_type(x_scale, jnp.uint8).reshape(rows, -1)
    tail = jnp.pad(tail, ((0, 0), (0, _ROW_TAIL - tail.shape[1])))
    packed = jnp.concatenate([jax.lax.bitcast_convert_type(x_q, jnp.uint8), tail], 1)
    # Every group member's rows, as an all-to-all of copies.
    every = _exchange(jnp.broadcast_to(packed[None], (size, *packed.shape)), groups)
    every = every.reshape(size * rows, -1)
    every_q = jax.lax.bitcast_convert_type(every[:, :width], w_cols.dtype)
    every_scale = jax.lax.bitcast_convert_type(
        every[:, width : width + 4].reshape(size * rows, 1, 4), jnp.float32
    )
    # The operations and their order of `xla_quantized_matmul`.
    out = jax.lax.dot_general(
        every_q,
        w_cols,
        dimension_numbers=(((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    ).astype(jnp.float32)
    out *= every_scale
    out *= jnp.expand_dims(s_cols, 0)
    out = out.astype(x.dtype).reshape(size, rows, shard)
    # [destination member, T, cols] -> [source slice, T, cols]
    out = _exchange(out, groups)
    return jnp.transpose(out, (1, 0, 2)).reshape(rows, size * shard)


def make_projection(mesh, groups: Groups):
    """The SPMD projection over ``mesh``: (rows [W*T, K] bf16, weights
    [W*K, N] fp8, scales [W, N] f32, column slices [W*K, N / G] fp8, their
    scales [W, N / G] f32), all sharded on axis 0, -> [W*T, N] bf16. The rank
    at position i of its group in ``groups`` holds column slice i.

    ``T`` comes from the rows' shape, so one op serves every token bucket:
    up to ``MAX_SHARDED_ROWS`` it runs on the slices, above it on the
    replicated weight."""

    def local(x, w, s, w_cols, s_cols):
        if x.shape[0] > MAX_SHARDED_ROWS:
            return _quantized_matmul_jax(x, w, s[0])
        return sharded_projection(x, w_cols, s_cols[0], groups)

    def project(
        x: jax.Array,
        w: jax.Array,
        s: jax.Array,
        w_cols: jax.Array,
        s_cols: jax.Array,
    ) -> jax.Array:
        return jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(_ROWS,) * 5,
            out_specs=_ROWS,
            check_vma=False,
        )(x, w, s, w_cols, s_cols)

    return project


@cache
def ep_mesh_and_chip_groups():
    """The EP mesh and ``chip_groups`` of its devices."""
    from vllm_torchtpu.distributed.ep_mesh import build_ep_mesh

    mesh = build_ep_mesh(axis_name=_AXIS)
    if mesh is None:
        raise RuntimeError("A split over each chip's cores needs an EP mesh")
    devices = list(mesh.devices.flat)
    # TorchTPU bridge devices do not expose coordinates; resolve their ids
    # against the runtime's physical devices, as moe_preprocessing does.
    if not hasattr(devices[0], "coords"):
        from torch_tpu._internal.distributed import tpu_distributed

        physical = {d.id: d for d in tpu_distributed.global_device_attributes()}
        devices = [physical[d.id] for d in devices]
    return mesh, chip_groups(devices)


def column_slice(rank: int) -> tuple[int, int]:
    """(slice index, slice count) of the rank at EP mesh index ``rank``."""
    _, groups = ep_mesh_and_chip_groups()
    group = next(group for group in groups if rank in group)
    return group.index(rank), len(group)


# One op for every Engram layer and token bucket; never evicted, or a rebuilt
# op would re-register the same op name while serving.
@cache
def build_projection_op(out_features: int):
    """Torch op for ``make_projection`` over the EP mesh's chip groups."""
    from torch_tpu._internal.pallas import jax_op

    mesh, groups = ep_mesh_and_chip_groups()
    op = jax_op(
        f"pallas::dsv41_engram_column_parallel_wkv_{out_features}",
        make_projection(mesh, groups),
        mesh=mesh,
        input_partition_specs=(_ROWS,) * 5,
        output_partition_specs=_ROWS,
    )
    op.register_fake(lambda x, *_: x.new_empty((x.shape[0], out_features)))
    logger.info(
        "[DSV41] Engram column-parallel K/V projection: chip groups %s, %d "
        "columns per rank, up to %d rows per rank",
        groups,
        out_features // len(groups[0]),
        MAX_SHARDED_ROWS,
    )
    return op
